# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Register-only activation math shared by the SM100 and SM107 block-scaled epilogues."""

import math
from functools import partial
from typing import Optional

import cutlass
import cutlass.cute as cute
from cutlass.cute.typing import Float32

from .moe_kernel_helpers import fmax, fmax_bf16x2, fmin, fmin_bf16x2, sigmoid_f32


def resolve_hadamard_geglu(act_func, geglu_alpha, linear_offset, glu_clamp_min, glu_clamp_max, *, glu_limit=None):
    """Resolve Torch GeGLU options without changing the legacy symmetric glu_limit."""
    if act_func != "geglu" and (geglu_alpha != 1.702 or linear_offset is not None or glu_clamp_min is not None or glu_clamp_max is not None):
        raise ValueError("geglu_alpha, linear_offset and glu_clamp_min/max require act_func='geglu'")
    if not math.isfinite(geglu_alpha) or geglu_alpha <= 0:
        raise ValueError("geglu_alpha must be positive and finite")
    if linear_offset is None:
        linear_offset = 1.0 if act_func == "geglu" else 0.0
    if not math.isfinite(linear_offset):
        raise ValueError("linear_offset must be finite")
    if glu_clamp_max is not None or glu_clamp_min is not None:
        if glu_limit is not None:
            raise ValueError("glu_limit cannot be combined with glu_clamp_min/max")
        if glu_clamp_max is None or not math.isfinite(glu_clamp_max) or glu_clamp_max <= 0:
            raise ValueError("glu_clamp_max must be positive and finite")
        if glu_clamp_min is None:
            glu_clamp_min = -glu_clamp_max
        if not math.isfinite(glu_clamp_min) or glu_clamp_min >= glu_clamp_max:
            raise ValueError("glu_clamp_min must be finite and below glu_clamp_max")
    return float(geglu_alpha), float(linear_offset), glu_clamp_min, glu_clamp_max


class SiTUForwardMixin:
    @cute.jit
    def situglu_act(
        self,
        tCompute: cute.Tensor,
        acc_vec_up: cute.Tensor,
        acc_vec_gate: cute.Tensor,
        mProb: cute.Tensor,
        beta1: cutlass.Float32,
        beta2: cutlass.Float32,
    ):
        beta1_rcp = cutlass.Float32(1.0 / self.situ_beta1)
        beta2_rcp = cute.arch.rcp_approx(beta2)
        beta_product = beta1 * beta2
        for i in cutlass.range_constexpr(cute.size(tCompute)):
            gate = acc_vec_gate[i]
            up = acc_vec_up[i]
            gate_tanh = cute.math.tanh(gate * beta1_rcp, fastmath=True)
            up_tanh = cute.math.tanh(up * beta2_rcp, fastmath=True)
            if cutlass.const_expr(self.situ_beta1 == 4.0):
                # For a = tanh(gate / 4), sigmoid(gate) = 1/2 + a / (1 + a^2).
                sigmoid = cutlass.Float32(0.5) + gate_tanh * cute.arch.rcp_approx(cutlass.Float32(1.0) + gate_tanh * gate_tanh)
            else:
                sigmoid = cute.arch.rcp_approx(cutlass.Float32(1.0) + cute.math.exp(-gate, fastmath=True))
            tCompute[i] = beta_product * gate_tanh * sigmoid * up_tanh
            if cutlass.const_expr(self.has_prob):
                tCompute[i] = tCompute[i] * mProb


class RoutedDgluMixin:
    @cute.jit
    def dsituglu(
        self,
        acc_vec: cute.Tensor,
        gate_vec: cute.Tensor,
        up_vec: cute.Tensor,
        mProb: cute.Tensor,
        beta_val: Float32,
        square_alpha: Float32,
        beta1: cutlass.Constexpr,
        beta2: cutlass.Constexpr,
        dprob_swiglu: Optional[cute.Tensor] = None,
    ):
        h_vec = cute.make_rmem_tensor(acc_vec.shape, cutlass.Float32) if cutlass.const_expr(self.generate_h) else None
        dgate_vec = cute.make_rmem_tensor(acc_vec.shape, cutlass.Float32)
        dup_vec = cute.make_rmem_tensor(acc_vec.shape, cutlass.Float32)
        beta1_f32 = cutlass.Float32(beta1)
        beta2_f32 = cutlass.Float32(beta2)
        beta1_rcp = cutlass.Float32(1.0 / beta1)
        beta2_rcp = cutlass.Float32(1.0 / beta2)
        square_alpha_f32 = cutlass.Float32(square_alpha)
        beta_val_f32 = cutlass.Float32(beta_val)
        mprob_f32 = cutlass.Float32(mProb)

        # The K3-default specialization always uses packed FP32x2 arithmetic. This is an
        # activation-specific optimization and is independent of the generic vectorized_f32 knob.
        if cutlass.const_expr(beta1 == 4.0):
            fmul2 = partial(cute.arch.mul_packed_f32x2, rnd="rn", ftz=False)
            fadd2 = partial(cute.arch.add_packed_f32x2, rnd="rn", ftz=False)
            square_alpha2 = (square_alpha_f32, square_alpha_f32)
            beta_val2 = (beta_val_f32, beta_val_f32)
            beta1_2 = (beta1_f32, beta1_f32)
            beta2_2 = (beta2_f32, beta2_f32)
            beta1_rcp2 = (beta1_rcp, beta1_rcp)
            beta2_rcp2 = (beta2_rcp, beta2_rcp)
            mprob2 = (mprob_f32, mprob_f32)
            ones2 = (cutlass.Float32(1.0), cutlass.Float32(1.0))
            halves2 = (cutlass.Float32(0.5), cutlass.Float32(0.5))
            twos2 = (cutlass.Float32(2.0), cutlass.Float32(2.0))

            for i in cutlass.range(0, cute.size(acc_vec), 2, unroll_full=True):
                grad = fmul2((acc_vec[i], acc_vec[i + 1]), square_alpha2)
                gate = fmul2(
                    (
                        gate_vec[i].to(cutlass.Float32),
                        gate_vec[i + 1].to(cutlass.Float32),
                    ),
                    beta_val2,
                )
                up = fmul2(
                    (
                        up_vec[i].to(cutlass.Float32),
                        up_vec[i + 1].to(cutlass.Float32),
                    ),
                    beta_val2,
                )
                gate_scaled = fmul2(gate, beta1_rcp2)
                up_scaled = fmul2(up, beta2_rcp2)
                gate_tanh = (
                    cute.math.tanh(gate_scaled[0], fastmath=True),
                    cute.math.tanh(gate_scaled[1], fastmath=True),
                )
                up_tanh = (
                    cute.math.tanh(up_scaled[0], fastmath=True),
                    cute.math.tanh(up_scaled[1], fastmath=True),
                )
                gate_tanh_sq = fmul2(gate_tanh, gate_tanh)
                gate_tanh_denom = fadd2(ones2, gate_tanh_sq)
                gate_tanh_denom_rcp = (
                    cute.arch.rcp_approx(gate_tanh_denom[0]),
                    cute.arch.rcp_approx(gate_tanh_denom[1]),
                )
                sigmoid = fadd2(
                    halves2,
                    fmul2(gate_tanh, gate_tanh_denom_rcp),
                )
                gate_value = fmul2(fmul2(beta1_2, gate_tanh), sigmoid)
                up_value = fmul2(beta2_2, up_tanh)
                gate_tanh_denom_rcp_sq = fmul2(
                    gate_tanh_denom_rcp,
                    gate_tanh_denom_rcp,
                )
                gate_grad_inner = fadd2(
                    halves2,
                    fmul2(
                        twos2,
                        fmul2(gate_tanh, gate_tanh_denom_rcp_sq),
                    ),
                )
                one_minus_gate_tanh_sq = fadd2(
                    ones2,
                    (-gate_tanh_sq[0], -gate_tanh_sq[1]),
                )
                gate_grad = fmul2(one_minus_gate_tanh_sq, gate_grad_inner)
                up_tanh_sq = fmul2(up_tanh, up_tanh)
                up_grad = fadd2(ones2, (-up_tanh_sq[0], -up_tanh_sq[1]))
                activation_grad = grad
                if cutlass.const_expr(self.has_prob):
                    activation_grad = fmul2(grad, mprob2)
                dgate = fmul2(fmul2(activation_grad, up_value), gate_grad)
                dup = fmul2(fmul2(activation_grad, gate_value), up_grad)
                dgate_vec[i], dgate_vec[i + 1] = dgate
                dup_vec[i], dup_vec[i + 1] = dup
                if cutlass.const_expr(self.generate_h):
                    h = fmul2(gate_value, up_value)
                    if cutlass.const_expr(self.has_prob):
                        h = fmul2(h, mprob2)
                    h_vec[i], h_vec[i + 1] = h
                if cutlass.const_expr(self.generate_dprob):
                    dprob = fmul2(fmul2(grad, gate_value), up_value)
                    dprob_swiglu[i], dprob_swiglu[i + 1] = dprob

            if cutlass.const_expr(self.generate_dprob):
                dprob_swiglu = dprob_swiglu.load()
            return dgate_vec.load(), dup_vec.load(), dprob_swiglu, h_vec.load() if cutlass.const_expr(self.generate_h) else None

        for i in cutlass.range_constexpr(cute.size(acc_vec)):
            grad = acc_vec[i] * square_alpha_f32
            gate = gate_vec[i].to(cutlass.Float32) * beta_val_f32
            up = up_vec[i].to(cutlass.Float32) * beta_val_f32
            gate_tanh = cute.math.tanh(gate * beta1_rcp, fastmath=True)
            up_tanh = cute.math.tanh(up * beta2_rcp, fastmath=True)
            sigmoid = cute.arch.rcp_approx(cutlass.Float32(1.0) + cute.math.exp(-gate, fastmath=True))
            gate_value = beta1_f32 * gate_tanh * sigmoid
            up_value = beta2_f32 * up_tanh
            gate_grad = (cutlass.Float32(1.0) - gate_tanh * gate_tanh) * sigmoid
            gate_grad = gate_grad + beta1_f32 * gate_tanh * sigmoid * (cutlass.Float32(1.0) - sigmoid)
            up_grad = cutlass.Float32(1.0) - up_tanh * up_tanh
            activation_grad = grad
            if cutlass.const_expr(self.has_prob):
                activation_grad = grad * mprob_f32
            dgate_vec[i] = activation_grad * up_value * gate_grad
            dup_vec[i] = activation_grad * gate_value * up_grad
            if cutlass.const_expr(self.generate_h):
                h = gate_value * up_value
                if cutlass.const_expr(self.has_prob):
                    h = h * mprob_f32
                h_vec[i] = h
            if cutlass.const_expr(self.generate_dprob):
                dprob_swiglu[i] = grad * gate_value * up_value

        if cutlass.const_expr(self.generate_dprob):
            dprob_swiglu = dprob_swiglu.load()
        return dgate_vec.load(), dup_vec.load(), dprob_swiglu, h_vec.load() if cutlass.const_expr(self.generate_h) else None

    @cute.jit
    def dgeglu(
        self,
        acc_vec: cute.Tensor,
        x1_vec_load: cute.Tensor,
        x2_vec_load: cute.Tensor,
        mProb: cute.Tensor,
        square_alpha: Float32,
        linear_offset: Float32,
        alpha: Float32 = cutlass.Float32(1.702),
        glu_clamp_max: Float32 = cutlass.Float32(7.0),
        glu_clamp_min: Float32 = cutlass.Float32(-7.0),
        dprob_swiglu: Optional[cute.Tensor] = None,
    ):
        h_vec = cute.make_rmem_tensor(acc_vec.shape, cutlass.Float32) if cutlass.const_expr(self.generate_h) else None
        LOG2_E = cutlass.Float32(1.4426950408889634)
        x_dtype = x1_vec_load.element_type
        # Clamp limits as the input dtype for the bf16x2 fast path; the same
        # values (cast to f32) drive the gradient mask further down.
        geglu_max_value = x_dtype(glu_clamp_max)
        geglu_min_value = x_dtype(glu_clamp_min)
        geglu_max_value_f32 = cutlass.Float32(glu_clamp_max)
        geglu_min_value_f32 = cutlass.Float32(glu_clamp_min)
        zero_x_dtype = x_dtype(0.0)
        fmul2 = partial(cute.arch.mul_packed_f32x2, rnd="rn", ftz=False)
        fadd2 = partial(cute.arch.add_packed_f32x2, rnd="rn", ftz=False)
        scale_alpha = (alpha, alpha)
        ones2 = (1.0, 1.0)
        mprob2 = (mProb, mProb)
        linear_offset2 = (linear_offset, linear_offset)

        if cutlass.const_expr(self.vectorized_f32):
            dx1_vec = cute.make_rmem_tensor(acc_vec.shape, cutlass.Float32)
            dx2_vec = cute.make_rmem_tensor(acc_vec.shape, cutlass.Float32)
            for i in cutlass.range(0, cute.size(acc_vec), 2, unroll_full=True):
                acc = (acc_vec[i], acc_vec[i + 1])
                acc = fmul2(acc, (square_alpha, square_alpha))
                x1_0 = x1_vec_load[i]
                x1_1 = x1_vec_load[i + 1]
                x2_0 = x2_vec_load[i]
                x2_1 = x2_vec_load[i + 1]

                y1_0 = 0.0
                y1_1 = 0.0
                y2_0 = 0.0
                y2_1 = 0.0
                if cutlass.const_expr(x_dtype == cutlass.BFloat16):
                    y1_0, y1_1 = fmin_bf16x2(x1_0, x1_1, geglu_max_value, geglu_max_value)
                    y2_0, y2_1 = fmax_bf16x2(x2_0, x2_1, geglu_min_value, geglu_min_value)
                    y2_0, y2_1 = fmin_bf16x2(y2_0, y2_1, geglu_max_value, geglu_max_value)
                    y1_0 = Float32(y1_0)
                    y1_1 = Float32(y1_1)
                    y2_0 = Float32(y2_0)
                    y2_1 = Float32(y2_1)
                else:
                    y1_0 = fmin(x1_0, geglu_max_value)
                    y1_1 = fmin(x1_1, geglu_max_value)
                    y2_0 = fmin(x2_0, geglu_max_value)
                    y2_1 = fmin(x2_1, geglu_max_value)
                    y2_0 = fmax(y2_0, geglu_min_value)
                    y2_1 = fmax(y2_1, geglu_min_value)
                    y1_0 = Float32(y1_0)
                    y1_1 = Float32(y1_1)
                    y2_0 = Float32(y2_0)
                    y2_1 = Float32(y2_1)

                y1 = (y1_0, y1_1)
                y2 = (y2_0, y2_1)

                # y1 = alpha * x1
                y1_scaled = fmul2(y1, scale_alpha)

                sigmoid_out_0 = sigmoid_f32(y1_scaled[0], fastmath=True)
                sigmoid_out_1 = sigmoid_f32(y1_scaled[1], fastmath=True)

                # g * sigmoid_out
                acc_mul_sigmoid_out = fmul2(acc, (sigmoid_out_0, sigmoid_out_1))
                acc_mul_sigmoid_prob = acc_mul_sigmoid_out
                if cutlass.const_expr(self.has_prob):
                    acc_mul_sigmoid_prob = fmul2(acc_mul_sigmoid_out, mprob2)

                # y1 = 1 + alpha * y1 * (1 - sigmoid_out)
                one_minus_sigmoid_0, one_minus_sigmoid_1 = fadd2(ones2, (-sigmoid_out_0, -sigmoid_out_1))
                y1_scaled = fadd2(
                    fmul2(y1_scaled, (one_minus_sigmoid_0, one_minus_sigmoid_1)),
                    ones2,
                )

                # y2 + linear_offset
                y2_with_linear_offset_0, y2_with_linear_offset_1 = fadd2(y2, linear_offset2)

                if cutlass.const_expr(self.generate_h):
                    h = fmul2(fmul2(y1, (sigmoid_out_0, sigmoid_out_1)), (y2_with_linear_offset_0, y2_with_linear_offset_1))
                    if cutlass.const_expr(self.has_prob):
                        h = fmul2(h, mprob2)
                    h_vec[i], h_vec[i + 1] = h
                # dy1 = g * sigmoid_out * (y2 + linear_offset)
                dy1_pre_0, dy1_pre_1 = fmul2(
                    (y2_with_linear_offset_0, y2_with_linear_offset_1),
                    acc_mul_sigmoid_out,
                )
                # dy1 = g * sigmoid_out * (y2 + linear_offset) * (1 + alpha * y1 * (1 - sigmoid_out)) * mProb
                dy1_0, dy1_1 = fmul2((dy1_pre_0, dy1_pre_1), y1_scaled)
                if cutlass.const_expr(self.has_prob):
                    dy1_0, dy1_1 = fmul2((dy1_0, dy1_1), mprob2)

                x1_filter_0 = cutlass.Float32(1.0) if x1_0 <= geglu_max_value else cutlass.Float32(0.0)
                x1_filter_1 = cutlass.Float32(1.0) if x1_1 <= geglu_max_value else cutlass.Float32(0.0)

                dx1_vec[i], dx1_vec[i + 1] = fmul2((dy1_0, dy1_1), (cutlass.Float32(x1_filter_0), cutlass.Float32(x1_filter_1)))

                # dy2 = g * y1 * sigmoid_out * mProb
                dy2_0, dy2_1 = fmul2(y1, acc_mul_sigmoid_prob)
                x2_filter_0 = cutlass.Float32(1.0) if (x2_0 >= geglu_min_value and x2_0 <= geglu_max_value) else cutlass.Float32(0.0)
                x2_filter_1 = cutlass.Float32(1.0) if (x2_1 >= geglu_min_value and x2_1 <= geglu_max_value) else cutlass.Float32(0.0)
                dx2_vec[i], dx2_vec[i + 1] = fmul2((dy2_0, dy2_1), (cutlass.Float32(x2_filter_0), cutlass.Float32(x2_filter_1)))

                if cutlass.const_expr(self.generate_dprob):
                    prob_grad, prob_grad_1 = fmul2(
                        (dy1_pre_0, dy1_pre_1),
                        y1,
                    )
                    dprob_swiglu[i] = prob_grad
                    dprob_swiglu[i + 1] = prob_grad_1
            dx1_vec = dx1_vec.load()
            dx2_vec = dx2_vec.load()
            if cutlass.const_expr(self.generate_dprob):
                dprob_swiglu = dprob_swiglu.load()
            return dx1_vec, dx2_vec, dprob_swiglu, h_vec.load() if cutlass.const_expr(self.generate_h) else None
        else:
            element_count = cute.size(x1_vec_load)
            acc_vec = acc_vec.load()
            x1_vec_load = x1_vec_load.load().to(cutlass.Float32)
            x2_vec_load = x2_vec_load.load().to(cutlass.Float32)
            dx1_vec = cute.make_rmem_tensor(acc_vec.shape, cutlass.Float32)
            dx2_vec = cute.make_rmem_tensor(acc_vec.shape, cutlass.Float32)

            # y1 = clamp(x1, max=glu_clamp_max); y2 = clamp(x2, min=glu_clamp_min, max=glu_clamp_max)
            for i in cutlass.range_constexpr(element_count):
                fc2_dgrad = acc_vec[i] * square_alpha
                g = fc2_dgrad
                if cutlass.const_expr(self.has_prob):
                    g = fc2_dgrad * mProb
                y1 = min(x1_vec_load[i], geglu_max_value_f32)
                y2 = min(x2_vec_load[i], geglu_max_value_f32)
                y2 = max(y2, geglu_min_value_f32)

                sigmoid_out = sigmoid_f32(y1 * alpha, fastmath=True)

                if cutlass.const_expr(self.generate_h):
                    h = y1 * sigmoid_out * (y2 + linear_offset)
                    if cutlass.const_expr(self.has_prob):
                        h = h * mProb
                    h_vec[i] = h
                dy1 = g * sigmoid_out * (1 + alpha * y1 * (1 - sigmoid_out)) * (y2 + linear_offset)
                dy2 = g * y1 * sigmoid_out

                x1_filter = 1.0 if x1_vec_load[i] <= geglu_max_value_f32 else 0.0
                x2_filter = 1.0 if (x2_vec_load[i] >= geglu_min_value_f32 and x2_vec_load[i] <= geglu_max_value_f32) else 0.0

                dx1_vec[i] = x1_filter * dy1
                dx2_vec[i] = x2_filter * dy2

                if cutlass.const_expr(self.generate_dprob):
                    prob_grad = y1 * sigmoid_out * (y2 + linear_offset) * fc2_dgrad
                    dprob_swiglu[i] = prob_grad

            if cutlass.const_expr(self.generate_dprob):
                dprob_swiglu = dprob_swiglu.load()
            return dx1_vec.load(), dx2_vec.load(), dprob_swiglu, h_vec.load() if cutlass.const_expr(self.generate_h) else None
