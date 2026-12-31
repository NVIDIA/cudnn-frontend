# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Register-level MoE activations and block-scale quantizers of the training kernels."""

from typing import Optional, Tuple

import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass._mlir.dialects import math as _math
from cutlass.cutlass_dsl import CuTeDSL, Float32, T, dsl_user_op

from .constants import Fp32Max, Fp8E4M3RcpLimit, Fp8E5M2RcpLimit, Log2E
from .ptx_helpers import (
    cvt_f32_to_fp8_to_f32,
    cvt_f32x2_to_fp8x2_to_f32x2,
    cvt_f32_to_ue8m0_raw_i32,
    cvt_f32x4_to_f8x4_pack_i32,
    cvt_f32x4_to_f8x4_scaled4_pack_i32,
    cvt_f32x4_to_f8x4_scaled_pack_i32,
)


def _target_arch() -> Tuple[int, int, str]:
    arch = CuTeDSL._get_dsl().get_arch_enum()
    return int(arch.major), int(arch.minor), getattr(arch, "suffix", "") or ""


def _is_sm107() -> bool:
    """The active cuTeDSL compilation target is Rubin (sm_107); otherwise the Blackwell path."""
    return _target_arch()[:2] == (10, 7)


def _scaled_cvt(sf_dtype) -> bool:
    """Quantize E8M0 blocks with the scaled FP8 conversion (``cvt...scaled::n1::ue8m0``).

    ptxas accepts it only for sm_107a. It replaces the reciprocal + multiply of the plain path
    and is faster in both the GLU forward and the dGLU.
    """
    return _target_arch() == (10, 7, "a") and sf_dtype is cutlass.Float8E8M0FNU


@dsl_user_op
def zero_unless_equal(
    value: Float32,
    raw: Float32,
    clamped: Float32,
    *,
    loc=None,
    ip=None,
) -> Float32:
    """Return ``value`` if ``raw == clamped``, using branch-free PTX."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Float32(value).ir_value(loc=loc, ip=ip),
                Float32(raw).ir_value(loc=loc, ip=ip),
                Float32(clamped).ir_value(loc=loc, ip=ip),
            ],
            "{\n"
            "  .reg .pred in_range;\n"
            "  setp.eq.f32 in_range, $2, $3;\n"
            "  selp.f32 $0, $1, 0f00000000, in_range;\n"
            "}",
            "=f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _bf16x2_fma_f32x2(
    a: Tuple[cutlass.BFloat16, cutlass.BFloat16],
    b: Tuple[Float32, Float32],
    c: Tuple[Float32, Float32],
) -> Tuple[Float32, Float32]:
    """``d = a * b + c`` per lane, ``a`` a bf16 pair, ``b``/``c``/``d`` f32 pairs: one FHFMA2.

    ``fma.rn.f32x2.bf16x2.f32x2.f32x2 d, a, b, c`` (PTX ISA 9.4, sm_107f+) widens the bf16 pair
    and does the per-lane f32 FMA in a single instruction, replacing the per-element
    bf16->f32 unpack (PRMT + IMAD.U32 per pair) plus an FMUL2/FFMA2. The widen is exact, so
    with ``c == (0.0, 0.0)`` the result is bit-identical to cvt + FMUL2 except that an
    exactly-zero product with negative sign comes out as +0.0.

    Caveats (ptxas 13.4-13.6): a zero ``c`` must be +0.0, not -0.0 -- a -0.0 immediate addend
    is mis-encoded (Mercury validator failure at assembly); and ``b == 1.0`` is folded back
    into the two unpack ops, so a plain widen should stay ``.to(Float32)``.
    """
    return cute.arch.fma_packed_f32x2_bf16x2_f32x2_f32x2(a, b, c)


@cute.jit
def swiglu_act(
    t_swiglu: cute.Tensor,
    t_up: cute.Tensor,
    t_gate: cute.Tensor,
    prob: Optional[Float32] = None,
    gate_up_clamp: Optional[Float32] = None,
) -> None:
    """SwiGLU with optional gate-upper/up-symmetric clamp."""
    for i in cutlass.range_constexpr(0, cute.size(t_swiglu), 2):
        gate = (t_gate[i], t_gate[i + 1])
        up = (t_up[i], t_up[i + 1])
        if cutlass.const_expr(gate_up_clamp is not None):
            gate = (
                cute.arch.fmin(gate[0], gate_up_clamp),
                cute.arch.fmin(gate[1], gate_up_clamp),
            )
            up = (
                cute.arch.fmax(cute.arch.fmin(up[0], gate_up_clamp), -gate_up_clamp),
                cute.arch.fmax(cute.arch.fmin(up[1], gate_up_clamp), -gate_up_clamp),
            )
        up_gate = cute.arch.mul_packed_f32x2(
            up,
            gate,
            rnd="rn",
            ftz=False,
        )
        gate_log2e = cute.arch.mul_packed_f32x2(
            gate, (-Log2E, -Log2E), rnd="rn", ftz=False,
        )
        one_plus_exp = cute.arch.add_packed_f32x2(
            (
                cute.math.exp2(gate_log2e[0], fastmath=True),
                cute.math.exp2(gate_log2e[1], fastmath=True),
            ),
            (1.0, 1.0),
        )
        sigmoid = (cute.arch.rcp_approx(one_plus_exp[0]), cute.arch.rcp_approx(one_plus_exp[1]))
        (t_swiglu[i], t_swiglu[i + 1]) = cute.arch.mul_packed_f32x2(
            up_gate, sigmoid, rnd="rn", ftz=False,
        )
        if cutlass.const_expr(prob is not None):
            (t_swiglu[i], t_swiglu[i + 1]) = cute.arch.mul_packed_f32x2(
                (t_swiglu[i], t_swiglu[i + 1]),
                (prob, prob),
                rnd="rn",
                ftz=False,
            )


@cute.jit
def quant_sfd_row(
    src: cute.Tensor,
    dst: cute.Tensor,
    norm_const,
    sf_vec_size,
    sf_dtype,
    d_dtype,
    skip_unit_norm_mul: bool = False,
):
    """Quantize the ``sf_vec_size`` values in ``src`` to ``d_dtype`` with one block scale."""
    rcp_limit = Fp8E4M3RcpLimit if d_dtype == cutlass.Float8E4M3FN else Fp8E5M2RcpLimit
    acc_frg = src.load()
    abs_acc_frg_ir = _math.absf(acc_frg.ir_value())
    abs_acc_frg = type(acc_frg)(abs_acc_frg_ir, acc_frg.shape, acc_frg.dtype)
    # Fuse the two loop-invariant constants into one multiply
    rcp_limit_norm = rcp_limit * norm_const
    avg_fp32 = abs_acc_frg.reduce(cute.ReductionOp.MAX, Float32(0.0), 0) * rcp_limit_norm

    use_scaled_cvt = _scaled_cvt(sf_dtype)
    if cutlass.const_expr(use_scaled_cvt):
        qpvscale_raw = cvt_f32_to_ue8m0_raw_i32(avg_fp32)

        # Preserve the general St contract unless the caller opts out of the unit multiply.
        if cutlass.const_expr(
            not (skip_unit_norm_mul and isinstance(norm_const, (int, float)) and norm_const == 1.0)
        ):
            for ei in cutlass.range_constexpr(0, sf_vec_size, 2):
                src[ei], src[ei + 1] = cute.arch.mul_packed_f32x2(
                    (src[ei], src[ei + 1]),
                    (norm_const, norm_const),
                    rnd="rn",
                    ftz=False,
                )

        dst_i32 = cute.recast_tensor(dst, cutlass.Int32)
        acc_vec = src.load()
        for ei in cutlass.range_constexpr(0, sf_vec_size, 4):
            fp32x4 = cute.make_rmem_tensor(4, Float32)
            fp32x4[0] = acc_vec[ei + 0]
            fp32x4[1] = acc_vec[ei + 1]
            fp32x4[2] = acc_vec[ei + 2]
            fp32x4[3] = acc_vec[ei + 3]
            dst_i32[ei // 4] = cvt_f32x4_to_f8x4_scaled_pack_i32(
                fp32x4, d_dtype, qpvscale_raw
            )

        # The caller stores this to E8M0; the pre-round value produces the
        # same byte without a UE8M0 -> FP32 round trip.
        return avg_fp32

    qpvscale_up = cvt_f32_to_fp8_to_f32(avg_fp32, sf_dtype)
    # E8M0 (MXFP8) block scales leave norm_const out of the data scale.
    if cutlass.const_expr(sf_dtype is cutlass.Float8E8M0FNU):
        acc_scale = cute.arch.rcp_approx(qpvscale_up)
    else:
        acc_scale = norm_const * cute.arch.rcp_approx(qpvscale_up)
    acc_scale = cute.arch.fmin(acc_scale, Fp32Max)
    for ei in cutlass.range_constexpr(0, sf_vec_size, 2):
        src[ei], src[ei + 1] = cute.arch.mul_packed_f32x2(
            (src[ei], src[ei + 1]), (acc_scale, acc_scale), rnd="rn", ftz=False,
        )
    dst_i32 = cute.recast_tensor(dst, cutlass.Int32)
    for ei in cutlass.range_constexpr(0, sf_vec_size, 4):
        fp32x4 = cute.make_rmem_tensor(4, Float32)
        fp32x4[0] = src[ei + 0]
        fp32x4[1] = src[ei + 1]
        fp32x4[2] = src[ei + 2]
        fp32x4[3] = src[ei + 3]
        fp8x4_i32 = cvt_f32x4_to_f8x4_pack_i32(fp32x4, d_dtype)
        dst_i32[ei // 4] = cutlass.Int32(fp8x4_i32)
    return qpvscale_up


@cute.jit
def dswiglu_act(
    t_dgate: cute.Tensor,
    t_dup: cute.Tensor,
    t_acc: cute.Tensor,
    t_gate: cute.Tensor,
    t_up: cute.Tensor,
    beta_val: Float32,
    prob: Float32,
    gate_up_clamp: Optional[Float32] = None,
) -> Float32:
    """SwiGLU backward with optional clamp, beta/prob scaling, and dprob.

    Given upstream gradient ``acc``, per-expert scalar ``beta_val``, per-token routing
    probability ``prob``, and forward pre-activations ``gate``/``up``::

        gate_raw = gate * beta_val
        up_raw   = up   * beta_val
        gate_b   = min(gate_raw, clamp)
        up_b     = clamp(up_raw, -clamp, clamp)
        sig    = sigmoid(gate_b)
        swish  = gate_b * sig

        dprob += acc * up_b * swish            (returned to the caller)
        d_up   = acc * prob * swish * I[-clamp <= up_raw <= clamp]
        d_gate = acc * prob * up_b * silu'(gate_b) * I[gate_raw <= clamp]

    The clamp is skipped when ``gate_up_clamp`` is ``None``. Boundary values retain
    their gradient, matching ``torch.clamp``.
    """
    dprob_acc = Float32(0.0)
    for i in cutlass.range_constexpr(0, cute.size(t_acc), 2):
        # Hardware: FHFMA2 (fma.rn.f32x2.bf16x2) exists from sm_107f; sm100 widens + FMUL2.
        if cutlass.const_expr(_is_sm107() and t_gate.element_type is cutlass.BFloat16):
            # c = +0.0 (not -0.0, see _bf16x2_fma_f32x2): pure widen + beta scale.
            gate_raw = _bf16x2_fma_f32x2((t_gate[i], t_gate[i + 1]), (beta_val, beta_val), (0.0, 0.0))
            up_raw = _bf16x2_fma_f32x2((t_up[i], t_up[i + 1]), (beta_val, beta_val), (0.0, 0.0))
        else:
            gate_raw = cute.arch.mul_packed_f32x2(
                (t_gate[i], t_gate[i + 1]), (beta_val, beta_val), rnd="rn", ftz=False,
            )
            up_raw = cute.arch.mul_packed_f32x2(
                (t_up[i], t_up[i + 1]), (beta_val, beta_val), rnd="rn", ftz=False,
            )
        gate_b = gate_raw
        up_b = up_raw
        if cutlass.const_expr(gate_up_clamp is not None):
            gate_b = (
                cute.arch.fmin(gate_raw[0], gate_up_clamp),
                cute.arch.fmin(gate_raw[1], gate_up_clamp),
            )
            up_b = (
                cute.arch.fmax(cute.arch.fmin(up_raw[0], gate_up_clamp), -gate_up_clamp),
                cute.arch.fmax(cute.arch.fmin(up_raw[1], gate_up_clamp), -gate_up_clamp),
            )

        # sig = 1 / (1 + exp(-gate_b)); exp(-x) = exp2(-Log2E * x)
        sig_rcp = cute.arch.mul_packed_f32x2(
            gate_b, (-Log2E, -Log2E), rnd="rn", ftz=False,
        )
        (sig0, sig1) = cute.arch.add_packed_f32x2(
            (
                cute.math.exp2(sig_rcp[0], fastmath=True),
                cute.math.exp2(sig_rcp[1], fastmath=True),
            ),
            (1.0, 1.0),
        )
        sig0 = cute.arch.rcp_approx(sig0)
        sig1 = cute.arch.rcp_approx(sig1)

        # swish = gate_b * sig
        swish = cute.arch.mul_packed_f32x2(gate_b, (sig0, sig1), rnd="rn", ftz=False)

        # dprob += acc * up_b * swish  (both lanes into the running scalar)
        dp = cute.arch.mul_packed_f32x2(
            (t_acc[i], t_acc[i + 1]), (up_b[0], up_b[1]), rnd="rn", ftz=False,
        )
        dp = cute.arch.mul_packed_f32x2(dp, swish, rnd="rn", ftz=False)
        dprob_acc = dprob_acc + dp[0] + dp[1]

        # acc * prob (shared factor for d_up and d_gate)
        acc_prob = cute.arch.mul_packed_f32x2(
            (t_acc[i], t_acc[i + 1]), (prob, prob), rnd="rn", ftz=False,
        )

        # d_up = acc * prob * swish
        (t_dup[i], t_dup[i + 1]) = cute.arch.mul_packed_f32x2(
            acc_prob, swish, rnd="rn", ftz=False,
        )

        # d_gate = acc * prob * up_b * sig * (1 + gate_b * (1 - sig))
        one_minus_sig = cute.arch.add_packed_f32x2(
            (1.0, 1.0), (-sig0, -sig1), rnd="rn", ftz=False,
        )
        dsig = cute.arch.mul_packed_f32x2(gate_b, one_minus_sig, rnd="rn", ftz=False)
        term = cute.arch.add_packed_f32x2(
            (dsig[0], dsig[1]), (1.0, 1.0), rnd="rn", ftz=False,
        )
        dgate = cute.arch.mul_packed_f32x2(
            acc_prob, (up_b[0], up_b[1]), rnd="rn", ftz=False,
        )
        dgate = cute.arch.mul_packed_f32x2(dgate, (sig0, sig1), rnd="rn", ftz=False)
        (t_dgate[i], t_dgate[i + 1]) = cute.arch.mul_packed_f32x2(
            dgate, term, rnd="rn", ftz=False,
        )
        if cutlass.const_expr(gate_up_clamp is not None):
            t_dgate[i] = zero_unless_equal(t_dgate[i], gate_raw[0], gate_b[0])
            t_dgate[i + 1] = zero_unless_equal(t_dgate[i + 1], gate_raw[1], gate_b[1])
            t_dup[i] = zero_unless_equal(t_dup[i], up_raw[0], up_b[0])
            t_dup[i + 1] = zero_unless_equal(t_dup[i + 1], up_raw[1], up_b[1])

    return dprob_acc


@cute.jit
def dswiglu_act_with_recompute(
    t_dgate: cute.Tensor,
    t_dup: cute.Tensor,
    t_acc: cute.Tensor,
    t_gate: cute.Tensor,
    t_up: cute.Tensor,
    beta_val: Float32,
    prob: Float32,
    gate_up_clamp: Optional[Float32] = None,
) -> Float32:
    """``dswiglu_act`` fused with the forward SwiGLU recompute written into ``t_acc``.

    Valid when ``beta_val == 1.0`` and ``t_gate``/``t_up`` are ``BFloat16``:
    ``fma(x, 1, +0)`` matches the exact bf16 widen up to the sign of zero, which gives
    the identical sigmoid, saving one ``exp2`` + ``rcp`` pair per element while keeping
    recompute outputs bit-identical to running ``swiglu_act``.

    Computes ``term = 1 + gate * (1 - sig)`` with single-rounding FMA
    (``fma.rn.f32x2.bf16x2`` when unclamped, ``fma.rn.f32x2`` when clamped),
    accurate within 0.5 ULP of the exact value.
    """
    dprob_acc = Float32(0.0)
    g_bits = cute.recast_tensor(t_gate, cutlass.Uint32)
    u_bits = cute.recast_tensor(t_up, cutlass.Uint32)
    for i in cutlass.range_constexpr(0, cute.size(t_acc), 2):
        gate_bf = (t_gate[i], t_gate[i + 1])
        up_bf = (t_up[i], t_up[i + 1])
        if cutlass.const_expr(gate_up_clamp is None):
            # Fuse bf16x2 -> f32x2 upconversion directly into every consumer via FHFMA2 (saves 32 pure-widen
            # FHFMA2 + 16 FADD2 per subtile and 32 FP32 registers while keeping 1 - sig high-precision).
            sig_rcp = _bf16x2_fma_f32x2(gate_bf, (-Log2E, -Log2E), (0.0, 0.0))
            (sig0, sig1) = cute.arch.add_packed_f32x2(
                (
                    cute.math.exp2(sig_rcp[0], fastmath=True),
                    cute.math.exp2(sig_rcp[1], fastmath=True),
                ),
                (1.0, 1.0),
            )
            sig0 = cute.arch.rcp_approx(sig0)
            sig1 = cute.arch.rcp_approx(sig1)

            swish = _bf16x2_fma_f32x2(gate_bf, (sig0, sig1), (0.0, 0.0))
            dp = _bf16x2_fma_f32x2(up_bf, (t_acc[i], t_acc[i + 1]), (0.0, 0.0))
            dp = cute.arch.mul_packed_f32x2(dp, swish, rnd="rn", ftz=False)
            dprob_acc = dprob_acc + dp[0] + dp[1]

            acc_prob = cute.arch.mul_packed_f32x2(
                (t_acc[i], t_acc[i + 1]), (prob, prob), rnd="rn", ftz=False,
            )
            (t_dup[i], t_dup[i + 1]) = cute.arch.mul_packed_f32x2(
                acc_prob, swish, rnd="rn", ftz=False,
            )

            one_minus_sig = cute.arch.add_packed_f32x2(
                (1.0, 1.0), (-sig0, -sig1), rnd="rn", ftz=False,
            )
            term = _bf16x2_fma_f32x2(gate_bf, one_minus_sig, (1.0, 1.0))
            dgate = _bf16x2_fma_f32x2(up_bf, acc_prob, (0.0, 0.0))
            dgate = cute.arch.mul_packed_f32x2(dgate, (sig0, sig1), rnd="rn", ftz=False)
            (t_dgate[i], t_dgate[i + 1]) = cute.arch.mul_packed_f32x2(
                dgate, term, rnd="rn", ftz=False,
            )
        else:
            gate_raw = _bf16x2_fma_f32x2(gate_bf, (beta_val, beta_val), (0.0, 0.0))
            up_raw = _bf16x2_fma_f32x2(up_bf, (beta_val, beta_val), (0.0, 0.0))
            gate_b = (
                cute.arch.fmin(gate_raw[0], gate_up_clamp),
                cute.arch.fmin(gate_raw[1], gate_up_clamp),
            )
            up_b = (
                cute.arch.fmax(cute.arch.fmin(up_raw[0], gate_up_clamp), -gate_up_clamp),
                cute.arch.fmax(cute.arch.fmin(up_raw[1], gate_up_clamp), -gate_up_clamp),
            )

            sig_rcp = cute.arch.mul_packed_f32x2(gate_b, (-Log2E, -Log2E), rnd="rn", ftz=False)
            (sig0, sig1) = cute.arch.add_packed_f32x2(
                (
                    cute.math.exp2(sig_rcp[0], fastmath=True),
                    cute.math.exp2(sig_rcp[1], fastmath=True),
                ),
                (1.0, 1.0),
            )
            sig0 = cute.arch.rcp_approx(sig0)
            sig1 = cute.arch.rcp_approx(sig1)

            swish = cute.arch.mul_packed_f32x2(gate_b, (sig0, sig1), rnd="rn", ftz=False)

            dp = cute.arch.mul_packed_f32x2(
                (t_acc[i], t_acc[i + 1]), (up_b[0], up_b[1]), rnd="rn", ftz=False,
            )
            dp = cute.arch.mul_packed_f32x2(dp, swish, rnd="rn", ftz=False)
            dprob_acc = dprob_acc + dp[0] + dp[1]

            acc_prob = cute.arch.mul_packed_f32x2(
                (t_acc[i], t_acc[i + 1]), (prob, prob), rnd="rn", ftz=False,
            )
            (t_dup[i], t_dup[i + 1]) = cute.arch.mul_packed_f32x2(
                acc_prob, swish, rnd="rn", ftz=False,
            )

            one_minus_sig = cute.arch.add_packed_f32x2(
                (1.0, 1.0), (-sig0, -sig1), rnd="rn", ftz=False,
            )
            term = cute.arch.fma_packed_f32x2(gate_b, one_minus_sig, (1.0, 1.0), rnd="rn", ftz=False)
            dgate = cute.arch.mul_packed_f32x2(
                acc_prob, (up_b[0], up_b[1]), rnd="rn", ftz=False,
            )
            dgate = cute.arch.mul_packed_f32x2(dgate, (sig0, sig1), rnd="rn", ftz=False)
            (t_dgate[i], t_dgate[i + 1]) = cute.arch.mul_packed_f32x2(
                dgate, term, rnd="rn", ftz=False,
            )
            t_dgate[i] = zero_unless_equal(t_dgate[i], gate_raw[0], gate_b[0])
            t_dgate[i + 1] = zero_unless_equal(t_dgate[i + 1], gate_raw[1], gate_b[1])
            t_dup[i] = zero_unless_equal(t_dup[i], up_raw[0], up_b[0])
            t_dup[i + 1] = zero_unless_equal(t_dup[i + 1], up_raw[1], up_b[1])

        if cutlass.const_expr(gate_up_clamp is not None):
            pr = cute.make_rmem_tensor(cute.make_layout(2).shape, Float32)
            (pr[0], pr[1]) = cute.arch.mul_packed_f32x2(up_b, gate_b, rnd="rn", ftz=False)
            pr_bits = cute.recast_tensor(pr, cutlass.Uint32)
            sx = g_bits[i // 2] ^ u_bits[i // 2]
            pr_bits[0] = (pr_bits[0] & cutlass.Uint32(0x7FFFFFFF)) | (
                (sx << cutlass.Uint32(16)) & cutlass.Uint32(0x80000000)
            )
            pr_bits[1] = (pr_bits[1] & cutlass.Uint32(0x7FFFFFFF)) | (
                sx & cutlass.Uint32(0x80000000)
            )
            up_gate = (pr[0], pr[1])
        else:
            fw_bits = cute.make_rmem_tensor(cute.make_layout(4).shape, cutlass.Uint32)
            fw_bits[0] = g_bits[i // 2] << cutlass.Uint32(16)
            fw_bits[1] = g_bits[i // 2] & cutlass.Uint32(0xFFFF0000)
            fw_bits[2] = u_bits[i // 2] << cutlass.Uint32(16)
            fw_bits[3] = u_bits[i // 2] & cutlass.Uint32(0xFFFF0000)
            fw = cute.recast_tensor(fw_bits, Float32)
            up_gate = cute.arch.mul_packed_f32x2(
                (fw[2], fw[3]), (fw[0], fw[1]), rnd="rn", ftz=False,
            )

        (t_acc[i], t_acc[i + 1]) = cute.arch.mul_packed_f32x2(
            up_gate, (sig0, sig1), rnd="rn", ftz=False,
        )
        (t_acc[i], t_acc[i + 1]) = cute.arch.mul_packed_f32x2(
            (t_acc[i], t_acc[i + 1]), (prob, prob), rnd="rn", ftz=False,
        )

    return dprob_acc


@cute.jit
def quant_sfd_col(
    src: cute.Tensor,
    dst: cute.Tensor,
    norm_const,
    sf_vec_size,
    sf_dtype,
    d_dtype,
):
    """Column (cross-thread) block-scale quantize: the amax is a warp reduction.

    Returns this lane's column scale (lane ``l`` < ``sf_vec_size`` owns column ``l``; other lanes get 0). The lane's
    value is picked by a select tree on the lane bits (two levels inside each group of 4 columns, then one per group
    bit) rather than ``if lane == column`` per column: ptxas hoisted those loop-invariant lane predicates into a
    general-register mask that stayed live across the caller's loop (it made the 8-warp dFC2 epilogue loop spill).
    """
    if cutlass.const_expr(sf_vec_size % 4 != 0 or (sf_vec_size // 4) & (sf_vec_size // 4 - 1) or sf_vec_size > 32):
        raise ValueError(f"quant_sfd_col supports sf_vec_size 4 x a power of two, at most 32; got {sf_vec_size}")
    use_scaled_cvt = _scaled_cvt(sf_dtype)
    rcp_limit = Fp8E4M3RcpLimit if d_dtype == cutlass.Float8E4M3FN else Fp8E5M2RcpLimit
    acc_frg = src.load()

    qpvscale_up = Float32(0.0)
    tidx, _, _ = cute.arch.thread_idx()
    lane = tidx % cutlass.Int32(32)
    lane_bit0 = (lane & cutlass.Int32(1)) != cutlass.Int32(0)
    lane_bit1 = (lane & cutlass.Int32(2)) != cutlass.Int32(0)
    # group_scale[g]: the scale of column 4 g + (lane & 3), reduced over the group bits after the loop.
    group_scale = cute.make_rmem_tensor((sf_vec_size // 4,), Float32)
    # E8M0 (MXFP8) block scales leave norm_const out.
    if cutlass.const_expr(sf_dtype is cutlass.Float8E8M0FNU):
        scale = Float32(rcp_limit)
    else:
        scale = rcp_limit * norm_const
    dst_i32 = cute.recast_tensor(dst, cutlass.Int32)
    sf_packed = None
    if cutlass.const_expr(use_scaled_cvt):
        sf_packed = cute.make_rmem_tensor((sf_vec_size // 4,), cutlass.Int32)

    for vi in cutlass.range_constexpr(0, sf_vec_size, 4):
        # Warp-wide MAX across the 32 rows for each of the 4 lanes.
        max_value0 = Float32(
            cute.arch.warp_redux_sync(acc_frg[vi], "fmax", abs=True, nan=True)
        )
        max_value1 = Float32(
            cute.arch.warp_redux_sync(acc_frg[vi + 1], "fmax", abs=True, nan=True)
        )
        max_value2 = Float32(
            cute.arch.warp_redux_sync(acc_frg[vi + 2], "fmax", abs=True, nan=True)
        )
        max_value3 = Float32(
            cute.arch.warp_redux_sync(acc_frg[vi + 3], "fmax", abs=True, nan=True)
        )

        (max_value0, max_value1) = cute.arch.mul_packed_f32x2(
            (max_value0, max_value1), (scale, scale), rnd="rn", ftz=False,
        )
        (max_value2, max_value3) = cute.arch.mul_packed_f32x2(
            (max_value2, max_value3), (scale, scale), rnd="rn", ftz=False,
        )

        if cutlass.const_expr(use_scaled_cvt):
            scale_vec = cute.make_rmem_tensor(4, Float32)
            scale_vec[0] = max_value0
            scale_vec[1] = max_value1
            scale_vec[2] = max_value2
            scale_vec[3] = max_value3
            sf_packed[vi // 4] = cvt_f32x4_to_f8x4_pack_i32(scale_vec, sf_dtype)

        # Each lane keeps its own column's pre-round scale; the plain path rounds it after the loop,
        # the scaled path's caller rounds it on the E8M0 store.
        select_low = Float32(cutlass.select_(lane_bit0, max_value1, max_value0))
        select_high = Float32(cutlass.select_(lane_bit0, max_value3, max_value2))
        group_scale[vi // 4] = Float32(cutlass.select_(lane_bit1, select_high, select_low))

        if cutlass.const_expr(not use_scaled_cvt):
            max_value0, max_value1 = cvt_f32x2_to_fp8x2_to_f32x2(
                max_value0, max_value1, sf_dtype
            )
            max_value2, max_value3 = cvt_f32x2_to_fp8x2_to_f32x2(
                max_value2, max_value3, sf_dtype
            )

            max_value_rcp0 = cute.arch.fmin(cute.arch.rcp_approx(max_value0), Fp32Max, nan=True)
            max_value_rcp1 = cute.arch.fmin(cute.arch.rcp_approx(max_value1), Fp32Max, nan=True)
            max_value_rcp2 = cute.arch.fmin(cute.arch.rcp_approx(max_value2), Fp32Max, nan=True)
            max_value_rcp3 = cute.arch.fmin(cute.arch.rcp_approx(max_value3), Fp32Max, nan=True)

            if cutlass.const_expr(sf_dtype is cutlass.Float8E8M0FNU):
                acc_scale_col0 = max_value_rcp0
                acc_scale_col1 = max_value_rcp1
                acc_scale_col2 = max_value_rcp2
                acc_scale_col3 = max_value_rcp3
            else:
                (acc_scale_col0, acc_scale_col1) = cute.arch.mul_packed_f32x2(
                    (norm_const, norm_const), (max_value_rcp0, max_value_rcp1), rnd="rn", ftz=False,
                )
                (acc_scale_col2, acc_scale_col3) = cute.arch.mul_packed_f32x2(
                    (norm_const, norm_const), (max_value_rcp2, max_value_rcp3), rnd="rn", ftz=False,
                )

            (src[vi], src[vi + 1]) = cute.arch.mul_packed_f32x2(
                (acc_frg[vi], acc_frg[vi + 1]), (acc_scale_col0, acc_scale_col1), rnd="rn", ftz=False,
            )
            (src[vi + 2], src[vi + 3]) = cute.arch.mul_packed_f32x2(
                (acc_frg[vi + 2], acc_frg[vi + 3]), (acc_scale_col2, acc_scale_col3), rnd="rn", ftz=False,
            )

    # Group (lane >> 2): one halving level per group bit (lane bits 2, 3, ...).
    for level in cutlass.range_constexpr((sf_vec_size // 4).bit_length() - 1):
        lane_bit = (lane & cutlass.Int32(4 << level)) != cutlass.Int32(0)
        for k in cutlass.range_constexpr((sf_vec_size // 4) >> (level + 1)):
            group_scale[k] = Float32(cutlass.select_(lane_bit, group_scale[2 * k + 1], group_scale[2 * k]))
    qpvscale_up = group_scale[0]
    if cutlass.const_expr(sf_vec_size < 32):
        # Lanes past the last column own no scale.
        qpvscale_up = Float32(cutlass.select_(lane < cutlass.Int32(sf_vec_size), qpvscale_up, Float32(0.0)))
    for ei in cutlass.range_constexpr(0, sf_vec_size, 4):
        fp32x4 = cute.make_rmem_tensor(4, Float32)
        if cutlass.const_expr(use_scaled_cvt):
            scaled01 = cute.arch.mul_packed_f32x2(
                (src[ei + 0], src[ei + 1]),
                (norm_const, norm_const),
                rnd="rn",
                ftz=False,
            )
            scaled23 = cute.arch.mul_packed_f32x2(
                (src[ei + 2], src[ei + 3]),
                (norm_const, norm_const),
                rnd="rn",
                ftz=False,
            )
            fp32x4[0] = scaled01[0]
            fp32x4[1] = scaled01[1]
            fp32x4[2] = scaled23[0]
            fp32x4[3] = scaled23[1]
            fp8x4_i32 = cvt_f32x4_to_f8x4_scaled4_pack_i32(
                fp32x4, d_dtype, sf_packed[ei // 4]
            )
        else:
            fp32x4[0] = src[ei + 0]
            fp32x4[1] = src[ei + 1]
            fp32x4[2] = src[ei + 2]
            fp32x4[3] = src[ei + 3]
            fp8x4_i32 = cvt_f32x4_to_f8x4_pack_i32(fp32x4, d_dtype)
        dst_i32[ei // 4] = cutlass.Int32(fp8x4_i32)
    if cutlass.const_expr(not use_scaled_cvt):
        qpvscale_up = cvt_f32_to_fp8_to_f32(qpvscale_up, sf_dtype)
    return qpvscale_up


@cute.jit
def srelu_act(
    t_srelu: cute.Tensor,
    t_acc: cute.Tensor,
    prob: Optional[Float32] = None,
) -> None:
    """srelu: ``out = square(relu(t_ac))`` """
    t_relu = cute.make_rmem_tensor(t_acc.shape, cutlass.Float32)
    for i in cutlass.range_constexpr(0, cute.size(t_srelu), 2):
        t_relu[i + 0] = cute.arch.fmax(t_acc[i + 0], cutlass.Float32(0.0))
        t_relu[i + 1] = cute.arch.fmax(t_acc[i + 1], cutlass.Float32(0.0))
        t_srelu[i], t_srelu[i + 1] = cute.arch.mul_packed_f32x2(
            (t_relu[i], t_relu[i + 1]),
            (t_relu[i], t_relu[i + 1]),
            rnd="rn",
            ftz=False,
        )
        if cutlass.const_expr(prob is not None):
            (t_srelu[i], t_srelu[i + 1]) = cute.arch.mul_packed_f32x2(
                (t_srelu[i], t_srelu[i + 1]),
                (prob, prob),
                rnd="rn",
                ftz=False,
            )


def validate_tanh_clamp_scale(
    act_func: str, tanh_clamp_scale: Optional[float]
) -> Optional[float]:
    if act_func == "tanh_clamp_srelu_act":
        if tanh_clamp_scale is None or not tanh_clamp_scale > 0.0:
            raise ValueError(
                f"act_func='tanh_clamp_srelu_act' needs a positive tanh_clamp_scale; got {tanh_clamp_scale!r}."
            )
        return float(tanh_clamp_scale)
    if tanh_clamp_scale is not None:
        raise ValueError(
            f"tanh_clamp_scale is only used by act_func='tanh_clamp_srelu_act'; got act_func={act_func!r}."
        )
    return None


def tanh_clamp_t(a0: Float32, a1: Float32, tanh_clamp_scale: float):
    """``t = min(tanh(relu(a) / s), 1)`` for two lanes."""
    one = Float32(1.0)
    s_rcp = Float32(1.0 / tanh_clamp_scale)
    x = cute.arch.mul_packed_f32x2(
        (cute.arch.fmax(a0, Float32(0.0)), cute.arch.fmax(a1, Float32(0.0))),
        (s_rcp, s_rcp),
        rnd="rn",
        ftz=False,
    )
    # tanh.approx can round above 1.
    return (
        cute.arch.fmin(cute.math.tanh(x[0], fastmath=True), one),
        cute.arch.fmin(cute.math.tanh(x[1], fastmath=True), one),
    )


def tanh_clamp_sech2(t):
    """``1 - t^2`` for two lanes as one fma."""
    one = Float32(1.0)
    return cute.arch.fma_packed_f32x2(
        (-t[0], -t[1]), t, (one, one), rnd="rn", ftz=False
    )


@cute.jit
def tanh_srelu_act(
    t_srelu: cute.Tensor,
    t_acc: cute.Tensor,
    tanh_clamp_scale: float,
    prob: Optional[Float32] = None,
) -> None:
    """``out = (s * tanh(relu(t_acc) / s))**2``, ``s = tanh_clamp_scale``."""
    s = Float32(tanh_clamp_scale)
    for i in cutlass.range_constexpr(0, cute.size(t_srelu), 2):
        t = tanh_clamp_t(t_acc[i], t_acc[i + 1], tanh_clamp_scale)
        c = cute.arch.mul_packed_f32x2(t, (s, s), rnd="rn", ftz=False)
        t_srelu[i], t_srelu[i + 1] = cute.arch.mul_packed_f32x2(
            c, c, rnd="rn", ftz=False
        )
        if cutlass.const_expr(prob is not None):
            (t_srelu[i], t_srelu[i + 1]) = cute.arch.mul_packed_f32x2(
                (t_srelu[i], t_srelu[i + 1]),
                (prob, prob),
                rnd="rn",
                ftz=False,
            )


@cute.jit
def dsrelu_act(
    t_dsrelu: cute.Tensor,
    t_acc: cute.Tensor,
    t_preact: cute.Tensor,
    prob: Optional[Float32] = None,
    t_recompute: Optional[cute.Tensor] = None,
) -> Float32:
    """Squared-ReLU backward with an optional routing probability.

    Routed experts pass ``prob`` and produce both ``dpreact`` and ``dprob``.
    Shared experts pass ``None``, which is mathematically ``prob = 1`` and
    disables the routing-probability gradient.

        dpreact = acc * 2 * relu(preact) * (prob if present else 1)
        dprob   = sum(acc * relu(preact)^2) if prob is present else 0

    ``t_recompute``, if given, gets the forward value ``srelu_act(preact, prob)``.
    """
    dprob_acc = (Float32(0.0), Float32(0.0))
    derivative_scale = Float32(2.0)
    if cutlass.const_expr(prob is not None):
        derivative_scale = derivative_scale * prob
    for i in cutlass.range_constexpr(0, cute.size(t_acc), 2):
        relu = (
            cute.arch.fmax(t_preact[i], Float32(0.0)),
            cute.arch.fmax(t_preact[i + 1], Float32(0.0)),
        )
        relu_acc = cute.arch.mul_packed_f32x2(
            relu,
            (t_acc[i], t_acc[i + 1]),
            rnd="rn",
            ftz=False,
        )
        (t_dsrelu[i], t_dsrelu[i + 1]) = cute.arch.mul_packed_f32x2(
            relu_acc,
            (derivative_scale, derivative_scale),
            rnd="rn",
            ftz=False,
        )
        if cutlass.const_expr(prob is not None):
            dprob_acc = cute.arch.fma_packed_f32x2(
                relu_acc,
                relu,
                dprob_acc,
                rnd="rn",
                ftz=False,
            )
        if cutlass.const_expr(t_recompute is not None):
            sq = cute.arch.mul_packed_f32x2(relu, relu, rnd="rn", ftz=False)
            if cutlass.const_expr(prob is not None):
                sq = cute.arch.mul_packed_f32x2(
                    sq, (prob, prob), rnd="rn", ftz=False
                )
            (t_recompute[i], t_recompute[i + 1]) = sq
    if cutlass.const_expr(prob is not None):
        return dprob_acc[0] + dprob_acc[1]
    return Float32(0.0)


@cute.jit
def dtanh_srelu_act(
    t_dsrelu: cute.Tensor,
    t_acc: cute.Tensor,
    t_preact: cute.Tensor,
    tanh_clamp_scale: float,
    prob: Optional[Float32] = None,
    t_recompute: Optional[cute.Tensor] = None,
) -> Float32:
    """``dpreact = (acc * t * (1 - t^2)) * (2s * prob)``; returns ``dprob = sum(acc * t^2) * s^2``.

    ``t_recompute``, if given, gets the forward value ``(t * t) * (s^2 * prob)``.
    """
    s2 = tanh_clamp_scale * tanh_clamp_scale
    dprob_acc = (Float32(0.0), Float32(0.0))
    derivative_scale = Float32(2.0 * tanh_clamp_scale)
    value_scale = Float32(s2)
    if cutlass.const_expr(prob is not None):
        derivative_scale = derivative_scale * prob
        value_scale = value_scale * prob
    for i in cutlass.range_constexpr(0, cute.size(t_acc), 2):
        t = tanh_clamp_t(t_preact[i], t_preact[i + 1], tanh_clamp_scale)
        t_acc_t = cute.arch.mul_packed_f32x2(
            t, (t_acc[i], t_acc[i + 1]), rnd="rn", ftz=False
        )
        grad = cute.arch.mul_packed_f32x2(
            t_acc_t, tanh_clamp_sech2(t), rnd="rn", ftz=False
        )
        (t_dsrelu[i], t_dsrelu[i + 1]) = cute.arch.mul_packed_f32x2(
            grad,
            (derivative_scale, derivative_scale),
            rnd="rn",
            ftz=False,
        )
        if cutlass.const_expr(prob is not None):
            dprob_acc = cute.arch.fma_packed_f32x2(
                t_acc_t, t, dprob_acc, rnd="rn", ftz=False
            )
        if cutlass.const_expr(t_recompute is not None):
            t_sq = cute.arch.mul_packed_f32x2(t, t, rnd="rn", ftz=False)
            (t_recompute[i], t_recompute[i + 1]) = cute.arch.mul_packed_f32x2(
                t_sq, (value_scale, value_scale), rnd="rn", ftz=False
            )
    if cutlass.const_expr(prob is not None):
        return (dprob_acc[0] + dprob_acc[1]) * Float32(s2)
    return Float32(0.0)


__all__ = [
    "dsrelu_act",
    "dswiglu_act",
    "dswiglu_act_with_recompute",
    "dtanh_srelu_act",
    "quant_sfd_col",
    "quant_sfd_row",
    "srelu_act",
    "swiglu_act",
    "tanh_clamp_sech2",
    "tanh_clamp_t",
    "tanh_srelu_act",
    "validate_tanh_clamp_scale",
    "zero_unless_equal",
]
