# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CuTeDSL kernels for SM100+ NVFP4 training quantization:
- Single-kernel zero-memset hardware BF16x2/FP16x2 amax -> [encode_scale, decode_scale]
- 1D rowwise & 128x128 dual (rowwise + colwise transposed) quantizers with hardware SR & 16-pt RHT
- Single-barrier 128x128 2D 16x16 block-scaled weight quantizer emitting bitwise-consistent W and W^T
"""

from __future__ import annotations

import cutlass
from cuda.bindings import driver as cuda
from cutlass import cute
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
from cutlass.cutlass_dsl import Float32, Int32, Int64, Uint32

from .primitives import (
    atomic_add_u32_acq_rel_addr,
    atomic_max_u32_addr,
    bf16x2_abs_max_to_f32,
    f16x2_abs_max_to_f32,
    ld_u32_relaxed_gpu_addr,
    max_abs_bf16x2,
    max_abs_f16x2,
    NVFP4_INVERSE_SPLIT,
    pack_e2m1_16_rn,
    pack_e2m1_16_sr,
    philox4x32_7,
    raw_amax_16,
    redux_max_u32,
    rht16_inplace,
    scale_index_f8_128x4,
    st_global_u32,
    st_global_v4_u32,
    st_u32_relaxed_gpu_addr,
)

BLOCK_SIZE = 16


def _flat_fake(dtype, length, align=16):
    return make_fake_compact_tensor(dtype, (length,), stride_order=(0,), assumed_align=align)


def _cutlass_in_dtype(torch_dtype):
    import torch

    if torch_dtype == torch.bfloat16:
        return cutlass.BFloat16
    if torch_dtype == torch.float16:
        return cutlass.Float16
    if torch_dtype == torch.float32:
        return cutlass.Float32
    raise ValueError(f"Unsupported input dtype for NVFP4 quantization: {torch_dtype}")


@cute.jit
def _compute_scale_and_inv(amax: Float32, encode: Float32):
    """Compute E4M3 block scale and matching FP32 reciprocal for NVFP4 (max=6.0)."""
    scaled = (amax * encode) * cute.arch.rcp_approx(Float32(6.0))
    scale_e4m3 = Float32(cute.math.min(scaled, Float32(448.0))).to(cutlass.Float8E4M3FN)
    widened = scale_e4m3.to(Float32)
    inv = Float32(0.0)
    if widened > Float32(0.0):
        inv = cute.math.min(encode * cute.arch.rcp_approx(widened), Float32(3.402823466e38))
    return scale_e4m3, inv


@cute.jit
def _split_encode(encode: Float32):
    """Split large encode scales (> 0x1.fffffep+118) into (pre_scale, eff_enc) so eff_enc * rcp(scale) never clamps."""
    split = encode > Float32(NVFP4_INVERSE_SPLIT)
    pre_scale = cutlass.select_(split, Float32(512.0), Float32(1.0))
    eff_enc = cutlass.select_(split, encode * Float32(1.0 / 512.0), encode)
    return pre_scale, eff_enc


@cute.jit
def _compute_scale_and_inv_split(amax: Float32, encode: Float32, eff_enc: Float32):
    """Compute E4M3 block scale and matching FP32 reciprocal using split scaling above NVFP4_INVERSE_SPLIT."""
    split = encode > Float32(NVFP4_INVERSE_SPLIT)
    scaled = cutlass.select_(
        split,
        ((amax * Float32(512.0)) * eff_enc) * cute.arch.rcp_approx(Float32(6.0)),
        (amax * encode) * cute.arch.rcp_approx(Float32(6.0)),
    )
    scale_e4m3 = Float32(cute.math.min(scaled, Float32(448.0))).to(cutlass.Float8E4M3FN)
    widened = scale_e4m3.to(Float32)
    inv = Float32(0.0)
    if widened > Float32(0.0):
        inv = cute.math.min(eff_enc * cute.arch.rcp_approx(widened), Float32(3.402823466e38))
    return scale_e4m3, inv


@cute.jit
def _prescale_16(values, pre_scale: Float32):
    """Multiply a 16-element FP32 register vector by `pre_scale` (1.0 in normal range, 512.0 above NVFP4_INVERSE_SPLIT)."""
    out = cute.make_rmem_tensor((16,), Float32)
    for i in cutlass.range_constexpr(0, 16, 2):
        out[i], out[i + 1] = cute.arch.mul_packed_f32x2((values[i], values[i + 1]), (pre_scale, pre_scale), rnd="rn", ftz=False)
    return out


class _FastAmaxScaleKernel:
    """Single-kernel zero-memset 4x-unrolled hardware BF16x2/FP16x2 amax -> [encode_scale, decode_scale]."""

    THREADS = 256
    WARPS = 8

    def __init__(self, *, in_dtype):
        self.in_dtype = in_dtype

    @cute.kernel
    def kernel(self, x: cute.Tensor, scratch: cute.Tensor, scales_out: cute.Tensor, n_groups: Int64):
        tid = cute.arch.thread_idx()[0]
        bid = cute.arch.block_idx()[0]
        lane = tid & 31
        warp = tid >> 5
        sm = cutlass.memory.SmemAllocator().allocate_tensor(Uint32, cute.make_layout(self.WARPS), byte_alignment=16)

        step = Int64(cute.arch.grid_dim()[0]) * Int64(self.THREADS)
        step2 = step + step
        step3 = step2 + step
        step4 = step2 + step2

        if cutlass.const_expr(self.in_dtype == cutlass.BFloat16):
            n_vec8 = n_groups << Int64(1)
            idx = Int64(bid) * Int64(self.THREADS) + Int64(tid)
            limit4 = n_vec8 - step3
            acc0 = Uint32(0)
            acc1 = Uint32(0)
            acc2 = Uint32(0)
            acc3 = Uint32(0)
            while idx < limit4:
                r0 = cute.make_rmem_tensor((8,), self.in_dtype)
                r1 = cute.make_rmem_tensor((8,), self.in_dtype)
                r2 = cute.make_rmem_tensor((8,), self.in_dtype)
                r3 = cute.make_rmem_tensor((8,), self.in_dtype)
                cute.autovec_copy(cute.make_tensor((x.iterator + idx * Int64(8)).align(16), cute.make_layout(8)), r0)
                cute.autovec_copy(cute.make_tensor((x.iterator + (idx + step) * Int64(8)).align(16), cute.make_layout(8)), r1)
                cute.autovec_copy(cute.make_tensor((x.iterator + (idx + step2) * Int64(8)).align(16), cute.make_layout(8)), r2)
                cute.autovec_copy(cute.make_tensor((x.iterator + (idx + step3) * Int64(8)).align(16), cute.make_layout(8)), r3)
                u0 = cute.recast_tensor(r0, Uint32)
                u1 = cute.recast_tensor(r1, Uint32)
                u2 = cute.recast_tensor(r2, Uint32)
                u3 = cute.recast_tensor(r3, Uint32)
                acc0 = max_abs_bf16x2(acc0, u0[0])
                acc1 = max_abs_bf16x2(acc1, u0[1])
                acc2 = max_abs_bf16x2(acc2, u0[2])
                acc3 = max_abs_bf16x2(acc3, u0[3])
                acc0 = max_abs_bf16x2(acc0, u1[0])
                acc1 = max_abs_bf16x2(acc1, u1[1])
                acc2 = max_abs_bf16x2(acc2, u1[2])
                acc3 = max_abs_bf16x2(acc3, u1[3])
                acc0 = max_abs_bf16x2(acc0, u2[0])
                acc1 = max_abs_bf16x2(acc1, u2[1])
                acc2 = max_abs_bf16x2(acc2, u2[2])
                acc3 = max_abs_bf16x2(acc3, u2[3])
                acc0 = max_abs_bf16x2(acc0, u3[0])
                acc1 = max_abs_bf16x2(acc1, u3[1])
                acc2 = max_abs_bf16x2(acc2, u3[2])
                acc3 = max_abs_bf16x2(acc3, u3[3])
                idx += step4
            while idx < n_vec8:
                r0 = cute.make_rmem_tensor((8,), self.in_dtype)
                cute.autovec_copy(cute.make_tensor((x.iterator + idx * Int64(8)).align(16), cute.make_layout(8)), r0)
                u0 = cute.recast_tensor(r0, Uint32)
                acc0 = max_abs_bf16x2(acc0, u0[0])
                acc1 = max_abs_bf16x2(acc1, u0[1])
                acc2 = max_abs_bf16x2(acc2, u0[2])
                acc3 = max_abs_bf16x2(acc3, u0[3])
                idx += step
            best_f32 = bf16x2_abs_max_to_f32(max_abs_bf16x2(max_abs_bf16x2(acc0, acc1), max_abs_bf16x2(acc2, acc3)))
        elif cutlass.const_expr(self.in_dtype == cutlass.Float16):
            n_vec8 = n_groups << Int64(1)
            idx = Int64(bid) * Int64(self.THREADS) + Int64(tid)
            limit4 = n_vec8 - step3
            acc0 = Uint32(0)
            acc1 = Uint32(0)
            acc2 = Uint32(0)
            acc3 = Uint32(0)
            while idx < limit4:
                r0 = cute.make_rmem_tensor((8,), self.in_dtype)
                r1 = cute.make_rmem_tensor((8,), self.in_dtype)
                r2 = cute.make_rmem_tensor((8,), self.in_dtype)
                r3 = cute.make_rmem_tensor((8,), self.in_dtype)
                cute.autovec_copy(cute.make_tensor((x.iterator + idx * Int64(8)).align(16), cute.make_layout(8)), r0)
                cute.autovec_copy(cute.make_tensor((x.iterator + (idx + step) * Int64(8)).align(16), cute.make_layout(8)), r1)
                cute.autovec_copy(cute.make_tensor((x.iterator + (idx + step2) * Int64(8)).align(16), cute.make_layout(8)), r2)
                cute.autovec_copy(cute.make_tensor((x.iterator + (idx + step3) * Int64(8)).align(16), cute.make_layout(8)), r3)
                u0 = cute.recast_tensor(r0, Uint32)
                u1 = cute.recast_tensor(r1, Uint32)
                u2 = cute.recast_tensor(r2, Uint32)
                u3 = cute.recast_tensor(r3, Uint32)
                acc0 = max_abs_f16x2(acc0, u0[0])
                acc1 = max_abs_f16x2(acc1, u0[1])
                acc2 = max_abs_f16x2(acc2, u0[2])
                acc3 = max_abs_f16x2(acc3, u0[3])
                acc0 = max_abs_f16x2(acc0, u1[0])
                acc1 = max_abs_f16x2(acc1, u1[1])
                acc2 = max_abs_f16x2(acc2, u1[2])
                acc3 = max_abs_f16x2(acc3, u1[3])
                acc0 = max_abs_f16x2(acc0, u2[0])
                acc1 = max_abs_f16x2(acc1, u2[1])
                acc2 = max_abs_f16x2(acc2, u2[2])
                acc3 = max_abs_f16x2(acc3, u2[3])
                acc0 = max_abs_f16x2(acc0, u3[0])
                acc1 = max_abs_f16x2(acc1, u3[1])
                acc2 = max_abs_f16x2(acc2, u3[2])
                acc3 = max_abs_f16x2(acc3, u3[3])
                idx += step4
            while idx < n_vec8:
                r0 = cute.make_rmem_tensor((8,), self.in_dtype)
                cute.autovec_copy(cute.make_tensor((x.iterator + idx * Int64(8)).align(16), cute.make_layout(8)), r0)
                u0 = cute.recast_tensor(r0, Uint32)
                acc0 = max_abs_f16x2(acc0, u0[0])
                acc1 = max_abs_f16x2(acc1, u0[1])
                acc2 = max_abs_f16x2(acc2, u0[2])
                acc3 = max_abs_f16x2(acc3, u0[3])
                idx += step
            best_f32 = f16x2_abs_max_to_f32(max_abs_f16x2(max_abs_f16x2(acc0, acc1), max_abs_f16x2(acc2, acc3)))
        else:
            n_vec4 = n_groups << Int64(2)
            idx = Int64(bid) * Int64(self.THREADS) + Int64(tid)
            limit4 = n_vec4 - step3
            b0 = Float32(0.0)
            b1 = Float32(0.0)
            b2 = Float32(0.0)
            b3 = Float32(0.0)
            while idx < limit4:
                r0 = cute.make_rmem_tensor((4,), Float32)
                r1 = cute.make_rmem_tensor((4,), Float32)
                r2 = cute.make_rmem_tensor((4,), Float32)
                r3 = cute.make_rmem_tensor((4,), Float32)
                cute.autovec_copy(cute.make_tensor((x.iterator + idx * Int64(4)).align(16), cute.make_layout(4)), r0)
                cute.autovec_copy(cute.make_tensor((x.iterator + (idx + step) * Int64(4)).align(16), cute.make_layout(4)), r1)
                cute.autovec_copy(cute.make_tensor((x.iterator + (idx + step2) * Int64(4)).align(16), cute.make_layout(4)), r2)
                cute.autovec_copy(cute.make_tensor((x.iterator + (idx + step3) * Int64(4)).align(16), cute.make_layout(4)), r3)
                b0 = cute.math.max(b0, cute.math.abs(r0.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0))
                b1 = cute.math.max(b1, cute.math.abs(r1.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0))
                b2 = cute.math.max(b2, cute.math.abs(r2.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0))
                b3 = cute.math.max(b3, cute.math.abs(r3.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0))
                idx += step4
            while idx < n_vec4:
                r0 = cute.make_rmem_tensor((4,), Float32)
                cute.autovec_copy(cute.make_tensor((x.iterator + idx * Int64(4)).align(16), cute.make_layout(4)), r0)
                b0 = cute.math.max(b0, cute.math.abs(r0.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0))
                idx += step
            best_f32 = cute.math.max(cute.math.max(b0, b1), cute.math.max(b2, b3))

        w_u32 = redux_max_u32(best_f32.bitcast(Uint32))
        if lane == 0:
            sm[warp] = w_u32
        cute.arch.sync_threads()
        if warp == 0:
            v = sm[lane] if lane < self.WARPS else Uint32(0)
            cta_u32 = redux_max_u32(v)
            if lane == 0:
                scratch_addr = scratch.iterator.toint()
                atomic_max_u32_addr(scratch_addr, cta_u32)
                prior = atomic_add_u32_acq_rel_addr(scratch_addr + Int64(4), Uint32(1))
                if prior == Uint32(cute.arch.grid_dim()[0] - 1):
                    final_u32 = ld_u32_relaxed_gpu_addr(scratch_addr)
                    raw_amax = final_u32.bitcast(Float32)
                    if raw_amax == Float32(0.0):
                        scales_out[0] = Float32(1.0)
                        scales_out[1] = Float32(1.0)
                    else:
                        # Preserve exact 2688 / amax down to FP32 representability (2688 / 8e-36 = 3.36e38 < FLT_MAX).
                        safe_amax = cute.math.max(raw_amax, Float32(8.0e-36))
                        scales_out[0] = Float32(2688.0) / safe_amax
                        scales_out[1] = safe_amax / Float32(2688.0)
                    st_u32_relaxed_gpu_addr(scratch_addr, Uint32(0))
                    st_u32_relaxed_gpu_addr(scratch_addr + Int64(4), Uint32(0))

    kernel.set_name_prefix("cudnn")

    @cute.jit
    def __call__(self, x: cute.Tensor, scratch: cute.Tensor, scales_out: cute.Tensor, n_groups: Int64, grid_x: Int32, stream: cuda.CUstream):
        self.kernel(x, scratch, scales_out, n_groups).launch(grid=(grid_x, 1, 1), block=(self.THREADS, 1, 1), stream=stream)


class _Nvfp4RowwiseQuantKernel:
    """High-bandwidth 1D rowwise NVFP4 quantizer with optional RHT16, hardware SR, and F8_128x4 swizzle."""

    def __init__(
        self,
        *,
        in_dtype,
        stochastic_rounding: bool,
        rht: bool,
        rht_sign_mask: int,
        swizzle_scales: bool,
    ):
        self.in_dtype = in_dtype
        self.sr = stochastic_rounding
        self.rht = rht
        self.rht_sign_mask = rht_sign_mask
        self.swizzle_scales = swizzle_scales

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        encode_scale: cute.Tensor,
        packed: cute.Tensor,
        scales: cute.Tensor,
        m_rows: Int32,
        k_groups: Int32,
        k_groups_pad: Int32,
        rng_seed: Uint32,
        rng_offset: Uint32,
    ):
        tid = cute.arch.thread_idx()[0]
        gid = Int64(cute.arch.block_idx()[0]) * Int64(256) + Int64(tid)
        total = Int64(m_rows) * Int64(k_groups)
        step = Int64(cute.arch.grid_dim()[0]) * Int64(256)
        encode = encode_scale[0]
        pre_scale, eff_enc = _split_encode(encode)
        k_g64 = Int64(k_groups)
        k_gp64 = Int64(k_groups_pad)

        step_q = step // k_g64
        step_r = step - step_q * k_g64
        row = gid // k_g64
        grp = gid - row * k_g64

        while gid < total:
            src_off = gid * Int64(16)
            src_ptr = (x.iterator + src_off).align(16)
            raw = cute.make_rmem_tensor((16,), self.in_dtype)
            cute.autovec_copy(cute.make_tensor(src_ptr, cute.make_layout(16)), raw)
            vals = cute.make_rmem_tensor((16,), Float32)
            vals.store(raw.load().to(Float32))

            if cutlass.const_expr(self.rht):
                rht16_inplace(vals, self.rht_sign_mask)
                amax = cute.math.abs(vals.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0)
            else:
                amax = raw_amax_16(raw, self.in_dtype)

            scale_e4m3, inv = _compute_scale_and_inv_split(amax, encode, eff_enc)
            pvals = _prescale_16(vals, pre_scale)

            if cutlass.const_expr(self.sr):
                c0 = (gid & Int64(0xFFFFFFFF)).to(Uint32)
                c1 = (gid >> Int64(32)).to(Uint32)
                r0, r1, r2, r3 = philox4x32_7(c0, c1, rng_offset, Uint32(0), rng_seed, 0xA5A55A5A)
                word = pack_e2m1_16_sr(pvals, inv, r0, r1, r2, r3)
            else:
                word = pack_e2m1_16_rn(pvals, inv)

            packed[gid] = word
            if cutlass.const_expr(self.swizzle_scales):
                s_idx = scale_index_f8_128x4(row, grp, k_gp64)
            else:
                s_idx = gid
            scales[s_idx] = scale_e4m3

            gid += step
            row += step_q
            grp += step_r
            if grp >= k_g64:
                grp -= k_g64
                row += Int64(1)

    kernel.set_name_prefix("cudnn")

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        encode_scale: cute.Tensor,
        packed: cute.Tensor,
        scales: cute.Tensor,
        m_rows: Int32,
        k_groups: Int32,
        k_groups_pad: Int32,
        rng_seed: Uint32,
        rng_offset: Uint32,
        grid_x: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(x, encode_scale, packed, scales, m_rows, k_groups, k_groups_pad, rng_seed, rng_offset).launch(
            grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream
        )


class _Nvfp4DualQuantKernel:
    """Single-pass 128x128 XOR-swizzled SMEM dual (rowwise + colwise transposed) NVFP4 quantizer."""

    def __init__(
        self,
        *,
        in_dtype,
        stochastic_rounding: bool,
        rht_row: bool,
        rht_col: bool,
        rht_sign_mask: int,
        swizzle_scales: bool,
    ):
        self.in_dtype = in_dtype
        self.sr = stochastic_rounding
        self.rht_row = rht_row
        self.rht_col = rht_col
        self.rht_sign_mask = rht_sign_mask
        self.swizzle_scales = swizzle_scales

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        encode_scale: cute.Tensor,
        row_packed: cute.Tensor,
        row_scales: cute.Tensor,
        col_packed: cute.Tensor,
        col_scales: cute.Tensor,
        m_rows: Int32,
        k_cols: Int32,
        m_groups_pad: Int32,
        k_groups_pad: Int32,
        rng_seed: Uint32,
        rng_offset: Uint32,
    ):
        tid = cute.arch.thread_idx()[0]
        rb = Int64(cute.arch.block_idx()[0])
        cb = Int64(cute.arch.block_idx()[1])
        sm = cutlass.memory.SmemAllocator().allocate_tensor(self.in_dtype, cute.make_layout(128 * 128), byte_alignment=16)

        encode = encode_scale[0]
        pre_scale, eff_enc = _split_encode(encode)
        local_r_base = tid >> 3
        local_g = tid & 7
        k_groups = Int64(k_cols) >> Int64(4)
        m_groups = (Int64(m_rows) + Int64(15)) >> Int64(4)
        grp_k = cb * Int64(8) + Int64(local_g)

        for ri in cutlass.range_constexpr(4):
            local_r = ri * 32 + local_r_base
            r_blk = local_r >> 4
            row = rb * Int64(128) + Int64(local_r)
            in_row_bounds = row < Int64(m_rows) and grp_k < k_groups

            if cutlass.const_expr(self.in_dtype != cutlass.Float32):
                c8_0 = (local_g << 1) ^ r_blk
                c8_1 = ((local_g << 1) | 1) ^ r_blk
                raw_lo = cute.make_rmem_tensor((8,), self.in_dtype)
                raw_hi = cute.make_rmem_tensor((8,), self.in_dtype)
                if in_row_bounds:
                    src_off = row * Int64(k_cols) + grp_k * Int64(16)
                    cute.autovec_copy(cute.make_tensor((x.iterator + src_off).align(16), cute.make_layout(8)), raw_lo)
                    cute.autovec_copy(cute.make_tensor((x.iterator + src_off + Int64(8)).align(16), cute.make_layout(8)), raw_hi)
                else:
                    raw_lo.fill(0)
                    raw_hi.fill(0)
                cute.autovec_copy(raw_lo, cute.make_tensor((sm.iterator + local_r * 128 + c8_0 * 8).align(16), cute.make_layout(8)))
                cute.autovec_copy(raw_hi, cute.make_tensor((sm.iterator + local_r * 128 + c8_1 * 8).align(16), cute.make_layout(8)))
                if in_row_bounds:
                    vals = cute.make_rmem_tensor((16,), Float32)
                    f_lo = raw_lo.load().to(Float32)
                    f_hi = raw_hi.load().to(Float32)
                    for j in cutlass.range_constexpr(8):
                        vals[j] = f_lo[j]
                        vals[j + 8] = f_hi[j]
                    if cutlass.const_expr(self.rht_row):
                        rht16_inplace(vals, self.rht_sign_mask)
                        amax_r = cute.math.abs(vals.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0)
                    elif cutlass.const_expr(self.in_dtype == cutlass.BFloat16):
                        ulo = cute.recast_tensor(raw_lo, Uint32)
                        uhi = cute.recast_tensor(raw_hi, Uint32)
                        a0 = max_abs_bf16x2(ulo[0], ulo[1])
                        a1 = max_abs_bf16x2(ulo[2], ulo[3])
                        a2 = max_abs_bf16x2(uhi[0], uhi[1])
                        a3 = max_abs_bf16x2(uhi[2], uhi[3])
                        amax_r = bf16x2_abs_max_to_f32(max_abs_bf16x2(max_abs_bf16x2(a0, a1), max_abs_bf16x2(a2, a3)))
                    else:
                        ulo = cute.recast_tensor(raw_lo, Uint32)
                        uhi = cute.recast_tensor(raw_hi, Uint32)
                        a0 = max_abs_f16x2(ulo[0], ulo[1])
                        a1 = max_abs_f16x2(ulo[2], ulo[3])
                        a2 = max_abs_f16x2(uhi[0], uhi[1])
                        a3 = max_abs_f16x2(uhi[2], uhi[3])
                        amax_r = f16x2_abs_max_to_f32(max_abs_f16x2(max_abs_f16x2(a0, a1), max_abs_f16x2(a2, a3)))
                    scale_r, inv_r = _compute_scale_and_inv_split(amax_r, encode, eff_enc)
                    pvals = _prescale_16(vals, pre_scale)
                    out_r_idx = row * k_groups + grp_k
                    if cutlass.const_expr(self.sr):
                        r0, r1, r2, r3 = philox4x32_7(
                            (out_r_idx & Int64(0xFFFFFFFF)).to(Uint32),
                            (out_r_idx >> Int64(32)).to(Uint32),
                            rng_offset,
                            Uint32(0),
                            rng_seed,
                            0x13579BDF,
                        )
                        word_r = pack_e2m1_16_sr(pvals, inv_r, r0, r1, r2, r3)
                    else:
                        word_r = pack_e2m1_16_rn(pvals, inv_r)
                    row_packed[out_r_idx] = word_r
                    if cutlass.const_expr(self.swizzle_scales):
                        sr_idx = scale_index_f8_128x4(row, grp_k, Int64(k_groups_pad))
                    else:
                        sr_idx = out_r_idx
                    row_scales[sr_idx] = scale_r
            else:
                vals = cute.make_rmem_tensor((16,), Float32)
                if in_row_bounds:
                    src_off = row * Int64(k_cols) + grp_k * Int64(16)
                    cute.autovec_copy(cute.make_tensor((x.iterator + src_off).align(16), cute.make_layout(16)), vals)
                else:
                    vals.fill(0.0)
                for q in cutlass.range_constexpr(4):
                    c4 = (local_g * 4 + q) ^ r_blk
                    raw_q = cute.make_rmem_tensor((4,), Float32)
                    for j in cutlass.range_constexpr(4):
                        raw_q[j] = vals[q * 4 + j]
                    cute.autovec_copy(raw_q, cute.make_tensor((sm.iterator + local_r * 128 + c4 * 4).align(16), cute.make_layout(4)))
                if in_row_bounds:
                    if cutlass.const_expr(self.rht_row):
                        rht16_inplace(vals, self.rht_sign_mask)
                    amax_r = cute.math.abs(vals.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0)
                    scale_r, inv_r = _compute_scale_and_inv_split(amax_r, encode, eff_enc)
                    pvals = _prescale_16(vals, pre_scale)
                    out_r_idx = row * k_groups + grp_k
                    if cutlass.const_expr(self.sr):
                        r0, r1, r2, r3 = philox4x32_7(
                            (out_r_idx & Int64(0xFFFFFFFF)).to(Uint32),
                            (out_r_idx >> Int64(32)).to(Uint32),
                            rng_offset,
                            Uint32(0),
                            rng_seed,
                            0x13579BDF,
                        )
                        word_r = pack_e2m1_16_sr(pvals, inv_r, r0, r1, r2, r3)
                    else:
                        word_r = pack_e2m1_16_rn(pvals, inv_r)
                    row_packed[out_r_idx] = word_r
                    if cutlass.const_expr(self.swizzle_scales):
                        sr_idx = scale_index_f8_128x4(row, grp_k, Int64(k_groups_pad))
                    else:
                        sr_idx = out_r_idx
                    row_scales[sr_idx] = scale_r

        cute.arch.sync_threads()

        local_c_base = tid >> 3
        local_rg = tid & 7
        grp_m = rb * Int64(8) + Int64(local_rg)
        r0_sm = local_rg * 16

        for ci in cutlass.range_constexpr(4):
            local_c = ci * 32 + local_c_base
            col = cb * Int64(128) + Int64(local_c)
            if col < Int64(k_cols) and grp_m < m_groups:
                raw_c = cute.make_rmem_tensor((16,), self.in_dtype)
                if cutlass.const_expr(self.in_dtype != cutlass.Float32):
                    swz_c = ((local_c >> 3) ^ local_rg) * 8 + (local_c & 7)
                else:
                    swz_c = ((local_c >> 2) ^ local_rg) * 4 + (local_c & 3)
                for j in cutlass.range_constexpr(16):
                    raw_c[j] = sm[(r0_sm + j) * 128 + swz_c]

                cvals = cute.make_rmem_tensor((16,), Float32)
                cvals.store(raw_c.load().to(Float32))
                if cutlass.const_expr(self.rht_col):
                    rht16_inplace(cvals, self.rht_sign_mask)
                    amax_c = cute.math.abs(cvals.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0)
                else:
                    amax_c = raw_amax_16(raw_c, self.in_dtype)
                scale_c, inv_c = _compute_scale_and_inv_split(amax_c, encode, eff_enc)
                pcvals = _prescale_16(cvals, pre_scale)
                out_c_idx = col * m_groups + grp_m
                if cutlass.const_expr(self.sr):
                    r0, r1, r2, r3 = philox4x32_7(
                        (out_c_idx & Int64(0xFFFFFFFF)).to(Uint32),
                        (out_c_idx >> Int64(32)).to(Uint32),
                        rng_offset,
                        Uint32(1),
                        rng_seed,
                        0x2468ACE0,
                    )
                    word_c = pack_e2m1_16_sr(pcvals, inv_c, r0, r1, r2, r3)
                else:
                    word_c = pack_e2m1_16_rn(pcvals, inv_c)
                col_packed[out_c_idx] = word_c
                if cutlass.const_expr(self.swizzle_scales):
                    sc_idx = scale_index_f8_128x4(col, grp_m, Int64(m_groups_pad))
                else:
                    sc_idx = out_c_idx
                col_scales[sc_idx] = scale_c

    kernel.set_name_prefix("cudnn")

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        encode_scale: cute.Tensor,
        row_packed: cute.Tensor,
        row_scales: cute.Tensor,
        col_packed: cute.Tensor,
        col_scales: cute.Tensor,
        m_rows: Int32,
        k_cols: Int32,
        m_groups_pad: Int32,
        k_groups_pad: Int32,
        rng_seed: Uint32,
        rng_offset: Uint32,
        grid_x: Int32,
        grid_y: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(x, encode_scale, row_packed, row_scales, col_packed, col_scales, m_rows, k_cols, m_groups_pad, k_groups_pad, rng_seed, rng_offset).launch(
            grid=(grid_x, grid_y, 1), block=(256, 1, 1), stream=stream
        )


class _Nvfp4Weight2DQuantKernel:
    """Single-barrier 128x128 XOR-swizzled 2D 16x16 weight quantizer with 64B packed stores and 16B scale bursts."""

    def __init__(
        self,
        *,
        in_dtype,
        return_transpose: bool,
        swizzle_w_scales: bool,
        swizzle_wt_scales: bool,
        gate_up_interleave: bool = False,
    ):
        self.in_dtype = in_dtype
        self.return_transpose = return_transpose
        self.swizzle_w_scales = swizzle_w_scales
        self.swizzle_wt_scales = swizzle_wt_scales
        self.gate_up_interleave = gate_up_interleave

    @cute.kernel
    def kernel(
        self,
        w: cute.Tensor,
        encode_scale: cute.Tensor,
        w_packed: cute.Tensor,
        w_scales: cute.Tensor,
        wt_packed,
        wt_scales,
        n_rows: Int32,
        k_cols: Int32,
        n_groups_pad: Int32,
        k_groups_pad: Int32,
        w_sf_stride_e: Int64,
        wt_sf_stride_e: Int64,
    ):
        tid = cute.arch.thread_idx()[0]
        warp = tid >> 5
        lane = tid & 31
        sub_r = lane >> 4
        c8 = lane & 15

        nb = Int64(cute.arch.block_idx()[0])
        kb = Int64(cute.arch.block_idx()[1])
        ex = Int64(cute.arch.block_idx()[2])

        alloc = cutlass.memory.SmemAllocator()
        sm = alloc.allocate_tensor(self.in_dtype, cute.make_layout(128 * 128), byte_alignment=16)
        sm_scale = alloc.allocate_tensor(cutlass.Float8E4M3FN, cute.make_layout(64), byte_alignment=16)
        sm_inv = alloc.allocate_tensor(Float32, cute.make_layout(64), byte_alignment=16)

        encode = encode_scale[0]
        pre_scale, eff_enc = _split_encode(encode)
        k_groups = Int64(k_cols) >> Int64(4)
        n_groups = Int64(n_rows) >> Int64(4)
        col_load = kb * Int64(128) + Int64(c8 * 8)
        col_in = col_load < Int64(k_cols)

        amax_val = Float32(0.0)
        if cutlass.const_expr(self.in_dtype == cutlass.BFloat16):
            acc0 = Uint32(0)
            acc1 = Uint32(0)
            acc2 = Uint32(0)
            acc3 = Uint32(0)
            swz_c8 = (c8 ^ warp) * 8
            for it in cutlass.range_constexpr(8):
                r_local = warp * 16 + it * 2 + sub_r
                row = nb * Int64(128) + Int64(r_local)
                raw8 = cute.make_rmem_tensor((8,), self.in_dtype)
                if row < Int64(n_rows) and col_in:
                    src_off = (ex * Int64(n_rows) + row) * Int64(k_cols) + col_load
                    cute.autovec_copy(cute.make_tensor((w.iterator + src_off).align(16), cute.make_layout(8)), raw8)
                else:
                    raw8.fill(0)
                cute.autovec_copy(raw8, cute.make_tensor((sm.iterator + r_local * 128 + swz_c8).align(16), cute.make_layout(8)))
                u = cute.recast_tensor(raw8, Uint32)
                acc0 = max_abs_bf16x2(acc0, u[0])
                acc1 = max_abs_bf16x2(acc1, u[1])
                acc2 = max_abs_bf16x2(acc2, u[2])
                acc3 = max_abs_bf16x2(acc3, u[3])
            amax_val = bf16x2_abs_max_to_f32(max_abs_bf16x2(max_abs_bf16x2(acc0, acc1), max_abs_bf16x2(acc2, acc3)))
        elif cutlass.const_expr(self.in_dtype == cutlass.Float16):
            acc0 = Uint32(0)
            acc1 = Uint32(0)
            acc2 = Uint32(0)
            acc3 = Uint32(0)
            swz_c8 = (c8 ^ warp) * 8
            for it in cutlass.range_constexpr(8):
                r_local = warp * 16 + it * 2 + sub_r
                row = nb * Int64(128) + Int64(r_local)
                raw8 = cute.make_rmem_tensor((8,), self.in_dtype)
                if row < Int64(n_rows) and col_in:
                    src_off = (ex * Int64(n_rows) + row) * Int64(k_cols) + col_load
                    cute.autovec_copy(cute.make_tensor((w.iterator + src_off).align(16), cute.make_layout(8)), raw8)
                else:
                    raw8.fill(0)
                cute.autovec_copy(raw8, cute.make_tensor((sm.iterator + r_local * 128 + swz_c8).align(16), cute.make_layout(8)))
                u = cute.recast_tensor(raw8, Uint32)
                acc0 = max_abs_f16x2(acc0, u[0])
                acc1 = max_abs_f16x2(acc1, u[1])
                acc2 = max_abs_f16x2(acc2, u[2])
                acc3 = max_abs_f16x2(acc3, u[3])
            amax_val = f16x2_abs_max_to_f32(max_abs_f16x2(max_abs_f16x2(acc0, acc1), max_abs_f16x2(acc2, acc3)))
        else:
            swz_c4_0 = ((c8 * 2) ^ warp) * 4
            swz_c4_1 = ((c8 * 2 + 1) ^ warp) * 4
            for it in cutlass.range_constexpr(8):
                r_local = warp * 16 + it * 2 + sub_r
                row = nb * Int64(128) + Int64(r_local)
                raw4_0 = cute.make_rmem_tensor((4,), Float32)
                raw4_1 = cute.make_rmem_tensor((4,), Float32)
                if row < Int64(n_rows) and col_in:
                    src_off = (ex * Int64(n_rows) + row) * Int64(k_cols) + col_load
                    cute.autovec_copy(cute.make_tensor((w.iterator + src_off).align(16), cute.make_layout(4)), raw4_0)
                    cute.autovec_copy(cute.make_tensor((w.iterator + src_off + Int64(4)).align(16), cute.make_layout(4)), raw4_1)
                else:
                    raw4_0.fill(0.0)
                    raw4_1.fill(0.0)
                cute.autovec_copy(raw4_0, cute.make_tensor((sm.iterator + r_local * 128 + swz_c4_0).align(16), cute.make_layout(4)))
                cute.autovec_copy(raw4_1, cute.make_tensor((sm.iterator + r_local * 128 + swz_c4_1).align(16), cute.make_layout(4)))
                m0 = cute.math.abs(raw4_0.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0)
                m1 = cute.math.abs(raw4_1.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0)
                amax_val = cute.math.max(amax_val, cute.math.max(m0, m1))

        amax_val = cute.math.max(amax_val, cute.arch.shuffle_sync_bfly(amax_val, offset=1, mask=-1, mask_and_clamp=31))
        amax_val = cute.math.max(amax_val, cute.arch.shuffle_sync_bfly(amax_val, offset=16, mask=-1, mask_and_clamp=31))
        if sub_r == 0 and (c8 & 1) == 0:
            blk_id = warp * 8 + (c8 >> 1)
            s2d, inv2d = _compute_scale_and_inv_split(amax_val, encode, eff_enc)
            sm_scale[blk_id] = s2d
            sm_inv[blk_id] = inv2d
        cute.arch.sync_threads()

        local_r_base = tid >> 3
        local_g = tid & 7
        grp_k = kb * Int64(8) + Int64(local_g)
        half_n = Int64(n_rows) >> Int64(1)

        for ri in cutlass.range_constexpr(4):
            local_r = ri * 32 + local_r_base
            r_blk = local_r >> 4
            row = nb * Int64(128) + Int64(local_r)
            if row < Int64(n_rows) and grp_k < k_groups:
                vals = cute.make_rmem_tensor((16,), Float32)
                if cutlass.const_expr(self.in_dtype != cutlass.Float32):
                    c8_0 = (local_g << 1) ^ r_blk
                    c8_1 = ((local_g << 1) | 1) ^ r_blk
                    raw_lo = cute.make_rmem_tensor((8,), self.in_dtype)
                    raw_hi = cute.make_rmem_tensor((8,), self.in_dtype)
                    cute.autovec_copy(cute.make_tensor((sm.iterator + local_r * 128 + c8_0 * 8).align(16), cute.make_layout(8)), raw_lo)
                    cute.autovec_copy(cute.make_tensor((sm.iterator + local_r * 128 + c8_1 * 8).align(16), cute.make_layout(8)), raw_hi)
                    f_lo = raw_lo.load().to(Float32)
                    f_hi = raw_hi.load().to(Float32)
                    for j in cutlass.range_constexpr(8):
                        vals[j] = f_lo[j]
                        vals[j + 8] = f_hi[j]
                else:
                    for q in cutlass.range_constexpr(4):
                        c4 = (local_g * 4 + q) ^ r_blk
                        raw_q = cute.make_rmem_tensor((4,), Float32)
                        cute.autovec_copy(cute.make_tensor((sm.iterator + local_r * 128 + c4 * 4).align(16), cute.make_layout(4)), raw_q)
                        for j in cutlass.range_constexpr(4):
                            vals[q * 4 + j] = raw_q[j]
                inv_2d = sm_inv[r_blk * 8 + local_g]
                word_w = pack_e2m1_16_rn(_prescale_16(vals, pre_scale), inv_2d)
                if cutlass.const_expr(self.gate_up_interleave):
                    g_or_u = row // half_n
                    r_in_half = row - g_or_u * half_n
                    dst_row = (((r_in_half >> Int64(4)) << Int64(1)) + g_or_u) * Int64(16) + (r_in_half & Int64(15))
                else:
                    dst_row = row
                w_packed[(ex * Int64(n_rows) + dst_row) * k_groups + grp_k] = word_w

        w_scales_addr = w_scales.iterator.toint()
        sm_scale_u32 = cute.recast_tensor(sm_scale, Uint32)
        full_tile = (nb * Int64(128) + Int64(128) <= Int64(n_rows)) and (kb * Int64(128) + Int64(128) <= Int64(k_cols))

        if cutlass.const_expr(self.swizzle_w_scales and not self.gate_up_interleave):
            if full_tile:
                if tid < 64:
                    gb = tid >> 5
                    r32 = tid & 31
                    br_off = r32 >> 4
                    u0 = sm_scale_u32[(0 + br_off) * 2 + gb]
                    u1 = sm_scale_u32[(2 + br_off) * 2 + gb]
                    u2 = sm_scale_u32[(4 + br_off) * 2 + gb]
                    u3 = sm_scale_u32[(6 + br_off) * 2 + gb]
                    scale_block = nb * (Int64(k_groups_pad) >> Int64(2)) + kb * Int64(2) + Int64(gb)
                    byte_off = ex * w_sf_stride_e + scale_block * Int64(512) + Int64(r32 * 16)
                    st_global_v4_u32(w_scales_addr + byte_off, u0, u1, u2, u3)
            else:
                for ri in cutlass.range_constexpr(4):
                    local_r = ri * 32 + local_r_base
                    row = nb * Int64(128) + Int64(local_r)
                    if row < Int64(n_rows) and grp_k < k_groups:
                        sw_idx = ex * w_sf_stride_e + scale_index_f8_128x4(row, grp_k, Int64(k_groups_pad))
                        w_scales[sw_idx] = sm_scale[(local_r >> 4) * 8 + local_g]
        elif cutlass.const_expr(self.swizzle_w_scales and self.gate_up_interleave):
            lr_s = tid >> 1
            gb_s = tid & 1
            row_s = nb * Int64(128) + Int64(lr_s)
            grp_k0 = kb * Int64(8) + Int64(gb_s * 4)
            if row_s < Int64(n_rows):
                g_or_u = row_s // half_n
                r_in_half = row_s - g_or_u * half_n
                dst_row_s = (((r_in_half >> Int64(4)) << Int64(1)) + g_or_u) * Int64(16) + (r_in_half & Int64(15))
                if grp_k0 + Int64(4) <= k_groups:
                    sw_idx = ex * w_sf_stride_e + scale_index_f8_128x4(dst_row_s, grp_k0, Int64(k_groups_pad))
                    st_global_u32(w_scales_addr + sw_idx, sm_scale_u32[(lr_s >> 4) * 2 + gb_s])
                else:
                    for jj in cutlass.range_constexpr(4):
                        gk = grp_k0 + Int64(jj)
                        if gk < k_groups:
                            sw_idx = ex * w_sf_stride_e + scale_index_f8_128x4(dst_row_s, gk, Int64(k_groups_pad))
                            w_scales[sw_idx] = sm_scale[(lr_s >> 4) * 8 + gb_s * 4 + jj]
        else:
            lr_s = tid >> 1
            gb_s = tid & 1
            row_s = nb * Int64(128) + Int64(lr_s)
            grp_k0 = kb * Int64(8) + Int64(gb_s * 4)
            if row_s < Int64(n_rows):
                if cutlass.const_expr(self.gate_up_interleave):
                    g_or_u = row_s // half_n
                    r_in_half = row_s - g_or_u * half_n
                    dst_row_s = (((r_in_half >> Int64(4)) << Int64(1)) + g_or_u) * Int64(16) + (r_in_half & Int64(15))
                else:
                    dst_row_s = row_s
                base_s = (ex * Int64(n_rows) + dst_row_s) * k_groups + grp_k0
                if grp_k0 + Int64(4) <= k_groups and ((base_s & Int64(3)) == Int64(0)):
                    st_global_u32(w_scales_addr + base_s, sm_scale_u32[(lr_s >> 4) * 2 + gb_s])
                else:
                    for jj in cutlass.range_constexpr(4):
                        gk = grp_k0 + Int64(jj)
                        if gk < k_groups:
                            w_scales[base_s + Int64(jj)] = sm_scale[(lr_s >> 4) * 8 + gb_s * 4 + jj]

        if cutlass.const_expr(self.return_transpose):
            local_c_base = tid >> 3
            local_rg = tid & 7
            grp_n = nb * Int64(8) + Int64(local_rg)
            r0_sm = local_rg * 16

            for ci in cutlass.range_constexpr(4):
                local_c = ci * 32 + local_c_base
                col = kb * Int64(128) + Int64(local_c)
                if col < Int64(k_cols) and grp_n < n_groups:
                    inv_t = sm_inv[local_rg * 8 + (local_c >> 4)]
                    raw_c = cute.make_rmem_tensor((16,), self.in_dtype)
                    if cutlass.const_expr(self.in_dtype != cutlass.Float32):
                        swz_c = ((local_c >> 3) ^ local_rg) * 8 + (local_c & 7)
                    else:
                        swz_c = ((local_c >> 2) ^ local_rg) * 4 + (local_c & 3)
                    for j in cutlass.range_constexpr(16):
                        raw_c[j] = sm[(r0_sm + j) * 128 + swz_c]
                    cvals = cute.make_rmem_tensor((16,), Float32)
                    cvals.store(raw_c.load().to(Float32))
                    word_wt = pack_e2m1_16_rn(_prescale_16(cvals, pre_scale), inv_t)
                    wt_packed[(ex * Int64(k_cols) + col) * n_groups + grp_n] = word_wt

            wt_scales_addr = wt_scales.iterator.toint()
            if cutlass.const_expr(self.swizzle_wt_scales):
                if full_tile:
                    if tid < 64:
                        gb = tid >> 5
                        c32 = tid & 31
                        bc_off = c32 >> 4
                        t4 = cute.make_rmem_tensor((4,), cutlass.Float8E4M3FN)
                        u_arr = cute.make_rmem_tensor((4,), Uint32)
                        for kk in cutlass.range_constexpr(4):
                            bc = kk * 2 + bc_off
                            for jj in cutlass.range_constexpr(4):
                                t4[jj] = sm_scale[(gb * 4 + jj) * 8 + bc]
                            u_arr[kk] = cute.recast_tensor(t4, Uint32)[0]
                        scale_block = kb * (Int64(n_groups_pad) >> Int64(2)) + nb * Int64(2) + Int64(gb)
                        byte_off = ex * wt_sf_stride_e + scale_block * Int64(512) + Int64(c32 * 16)
                        st_global_v4_u32(wt_scales_addr + byte_off, u_arr[0], u_arr[1], u_arr[2], u_arr[3])
                else:
                    for ci in cutlass.range_constexpr(4):
                        local_c = ci * 32 + local_c_base
                        col = kb * Int64(128) + Int64(local_c)
                        if col < Int64(k_cols) and grp_n < n_groups:
                            swt_idx = ex * wt_sf_stride_e + scale_index_f8_128x4(col, grp_n, Int64(n_groups_pad))
                            wt_scales[swt_idx] = sm_scale[local_rg * 8 + (local_c >> 4)]
            else:
                lc_s = tid >> 1
                gb_s = tid & 1
                col_s = kb * Int64(128) + Int64(lc_s)
                grp_n0 = nb * Int64(8) + Int64(gb_s * 4)
                if col_s < Int64(k_cols):
                    base_s = (ex * Int64(k_cols) + col_s) * n_groups + grp_n0
                    bc_s = lc_s >> 4
                    if grp_n0 + Int64(4) <= n_groups and ((base_s & Int64(3)) == Int64(0)):
                        t4 = cute.make_rmem_tensor((4,), cutlass.Float8E4M3FN)
                        for jj in cutlass.range_constexpr(4):
                            t4[jj] = sm_scale[(gb_s * 4 + jj) * 8 + bc_s]
                        st_global_u32(wt_scales_addr + base_s, cute.recast_tensor(t4, Uint32)[0])
                    else:
                        for jj in cutlass.range_constexpr(4):
                            gn = grp_n0 + Int64(jj)
                            if gn < n_groups:
                                wt_scales[base_s + Int64(jj)] = sm_scale[(gb_s * 4 + jj) * 8 + bc_s]

    kernel.set_name_prefix("cudnn")

    @cute.jit
    def __call__(
        self,
        w: cute.Tensor,
        encode_scale: cute.Tensor,
        w_packed: cute.Tensor,
        w_scales: cute.Tensor,
        wt_packed,
        wt_scales,
        n_rows: Int32,
        k_cols: Int32,
        n_groups_pad: Int32,
        k_groups_pad: Int32,
        w_sf_stride_e: Int64,
        wt_sf_stride_e: Int64,
        grid_x: Int32,
        grid_y: Int32,
        grid_z: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            w,
            encode_scale,
            w_packed,
            w_scales,
            wt_packed,
            wt_scales,
            n_rows,
            k_cols,
            n_groups_pad,
            k_groups_pad,
            w_sf_stride_e,
            wt_sf_stride_e,
        ).launch(grid=(grid_x, grid_y, grid_z), block=(256, 1, 1), stream=stream)


class _AutoRowwiseQuantLaunch:
    """Single-call fused launcher: hardware BF16x2/FP16x2 amax -> rowwise NVFP4 quantize."""

    def __init__(self, *, in_dtype, stochastic_rounding: bool, rht: bool, rht_sign_mask: int, swizzle_scales: bool):
        self.amax = _FastAmaxScaleKernel(in_dtype=in_dtype)
        self.quant = _Nvfp4RowwiseQuantKernel(
            in_dtype=in_dtype,
            stochastic_rounding=stochastic_rounding,
            rht=rht,
            rht_sign_mask=rht_sign_mask,
            swizzle_scales=swizzle_scales,
        )

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        scratch: cute.Tensor,
        scales_out: cute.Tensor,
        packed: cute.Tensor,
        scales: cute.Tensor,
        n_groups: Int64,
        amax_grid_x: Int32,
        m_rows: Int32,
        k_groups: Int32,
        k_groups_pad: Int32,
        rng_seed: Uint32,
        rng_offset: Uint32,
        quant_grid_x: Int32,
        stream: cuda.CUstream,
    ):
        self.amax.kernel(x, scratch, scales_out, n_groups).launch(grid=(amax_grid_x, 1, 1), block=(self.amax.THREADS, 1, 1), stream=stream)
        self.quant.kernel(x, scales_out, packed, scales, m_rows, k_groups, k_groups_pad, rng_seed, rng_offset).launch(
            grid=(quant_grid_x, 1, 1), block=(256, 1, 1), stream=stream
        )


class _AutoDualQuantLaunch:
    """Single-call fused launcher: hardware BF16x2/FP16x2 amax -> 128x128 dual row+col NVFP4 quantize."""

    def __init__(self, *, in_dtype, stochastic_rounding: bool, rht_row: bool, rht_col: bool, rht_sign_mask: int, swizzle_scales: bool):
        self.amax = _FastAmaxScaleKernel(in_dtype=in_dtype)
        self.quant = _Nvfp4DualQuantKernel(
            in_dtype=in_dtype,
            stochastic_rounding=stochastic_rounding,
            rht_row=rht_row,
            rht_col=rht_col,
            rht_sign_mask=rht_sign_mask,
            swizzle_scales=swizzle_scales,
        )

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        scratch: cute.Tensor,
        scales_out: cute.Tensor,
        row_packed: cute.Tensor,
        row_scales: cute.Tensor,
        col_packed: cute.Tensor,
        col_scales: cute.Tensor,
        n_groups: Int64,
        amax_grid_x: Int32,
        m_rows: Int32,
        k_cols: Int32,
        m_groups_pad: Int32,
        k_groups_pad: Int32,
        rng_seed: Uint32,
        rng_offset: Uint32,
        grid_x: Int32,
        grid_y: Int32,
        stream: cuda.CUstream,
    ):
        self.amax.kernel(x, scratch, scales_out, n_groups).launch(grid=(amax_grid_x, 1, 1), block=(self.amax.THREADS, 1, 1), stream=stream)
        self.quant.kernel(
            x, scales_out, row_packed, row_scales, col_packed, col_scales, m_rows, k_cols, m_groups_pad, k_groups_pad, rng_seed, rng_offset
        ).launch(grid=(grid_x, grid_y, 1), block=(256, 1, 1), stream=stream)


class _AutoWeight2DQuantLaunch:
    """Single-call fused launcher: hardware BF16x2/FP16x2 amax -> 128x128 2D W/W^T NVFP4 quantize."""

    def __init__(
        self,
        *,
        in_dtype,
        return_transpose: bool,
        swizzle_w_scales: bool,
        swizzle_wt_scales: bool,
        gate_up_interleave: bool = False,
    ):
        self.amax = _FastAmaxScaleKernel(in_dtype=in_dtype)
        self.quant = _Nvfp4Weight2DQuantKernel(
            in_dtype=in_dtype,
            return_transpose=return_transpose,
            swizzle_w_scales=swizzle_w_scales,
            swizzle_wt_scales=swizzle_wt_scales,
            gate_up_interleave=gate_up_interleave,
        )

    @cute.jit
    def __call__(
        self,
        w: cute.Tensor,
        scratch: cute.Tensor,
        scales_out: cute.Tensor,
        w_packed: cute.Tensor,
        w_scales: cute.Tensor,
        wt_packed,
        wt_scales,
        n_groups: Int64,
        amax_grid_x: Int32,
        n_rows: Int32,
        k_cols: Int32,
        n_groups_pad: Int32,
        k_groups_pad: Int32,
        w_sf_stride_e: Int64,
        wt_sf_stride_e: Int64,
        grid_x: Int32,
        grid_y: Int32,
        grid_z: Int32,
        stream: cuda.CUstream,
    ):
        self.amax.kernel(w, scratch, scales_out, n_groups).launch(grid=(amax_grid_x, 1, 1), block=(self.amax.THREADS, 1, 1), stream=stream)
        self.quant.kernel(
            w, scales_out, w_packed, w_scales, wt_packed, wt_scales, n_rows, k_cols, n_groups_pad, k_groups_pad, w_sf_stride_e, wt_sf_stride_e
        ).launch(grid=(grid_x, grid_y, grid_z), block=(256, 1, 1), stream=stream)


_COMPILE_CACHE = {}


def compile_rowwise_quant(
    *,
    torch_dtype,
    stochastic_rounding: bool,
    rht: bool,
    rht_sign_mask: int,
    swizzle_scales: bool,
    use_env_stream: bool = False,
    arch: tuple[int, int] | None = None,
):
    eff_mask = (int(rht_sign_mask) & 0xFFFF) if rht else 0
    key = ("rowwise", arch, torch_dtype, stochastic_rounding, rht, eff_mask, swizzle_scales, use_env_stream)
    fn = _COMPILE_CACHE.get(key)
    if fn is None:
        in_dt = _cutlass_in_dtype(torch_dtype)
        kern = _Nvfp4RowwiseQuantKernel(
            in_dtype=in_dt,
            stochastic_rounding=stochastic_rounding,
            rht=rht,
            rht_sign_mask=eff_mask,
            swizzle_scales=swizzle_scales,
        )
        fn = cute.compile(
            kern,
            _flat_fake(in_dt, cute.sym_int64(), align=16),
            _flat_fake(Float32, 1, align=4),
            _flat_fake(Int64, cute.sym_int64(), align=16),
            _flat_fake(cutlass.Float8E4M3FN, cute.sym_int64(), align=16),
            Int32(0),
            Int32(0),
            Int32(0),
            Uint32(0),
            Uint32(0),
            Int32(1),
            make_fake_stream(use_tvm_ffi_env_stream=use_env_stream),
            options="--enable-tvm-ffi",
        )
        _COMPILE_CACHE[key] = fn
    return fn


def compile_auto_rowwise_quant(
    *,
    torch_dtype,
    stochastic_rounding: bool,
    rht: bool,
    rht_sign_mask: int,
    swizzle_scales: bool,
    use_env_stream: bool = False,
    arch: tuple[int, int] | None = None,
):
    eff_mask = (int(rht_sign_mask) & 0xFFFF) if rht else 0
    key = ("auto_rowwise", arch, torch_dtype, stochastic_rounding, rht, eff_mask, swizzle_scales, use_env_stream)
    fn = _COMPILE_CACHE.get(key)
    if fn is None:
        in_dt = _cutlass_in_dtype(torch_dtype)
        kern = _AutoRowwiseQuantLaunch(
            in_dtype=in_dt,
            stochastic_rounding=stochastic_rounding,
            rht=rht,
            rht_sign_mask=eff_mask,
            swizzle_scales=swizzle_scales,
        )
        fn = cute.compile(
            kern,
            _flat_fake(in_dt, cute.sym_int64(), align=16),
            _flat_fake(Int32, 2, align=8),
            _flat_fake(Float32, 2, align=8),
            _flat_fake(Int64, cute.sym_int64(), align=16),
            _flat_fake(cutlass.Float8E4M3FN, cute.sym_int64(), align=16),
            Int64(0),
            Int32(1),
            Int32(0),
            Int32(0),
            Int32(0),
            Uint32(0),
            Uint32(0),
            Int32(1),
            make_fake_stream(use_tvm_ffi_env_stream=use_env_stream),
            options="--enable-tvm-ffi",
        )
        _COMPILE_CACHE[key] = fn
    return fn


def compile_dual_quant(
    *,
    torch_dtype,
    stochastic_rounding: bool,
    rht_row: bool,
    rht_col: bool,
    rht_sign_mask: int,
    swizzle_scales: bool,
    use_env_stream: bool = False,
    arch: tuple[int, int] | None = None,
):
    eff_mask = (int(rht_sign_mask) & 0xFFFF) if (rht_row or rht_col) else 0
    key = ("dual", arch, torch_dtype, stochastic_rounding, rht_row, rht_col, eff_mask, swizzle_scales, use_env_stream)
    fn = _COMPILE_CACHE.get(key)
    if fn is None:
        in_dt = _cutlass_in_dtype(torch_dtype)
        kern = _Nvfp4DualQuantKernel(
            in_dtype=in_dt,
            stochastic_rounding=stochastic_rounding,
            rht_row=rht_row,
            rht_col=rht_col,
            rht_sign_mask=eff_mask,
            swizzle_scales=swizzle_scales,
        )
        fn = cute.compile(
            kern,
            _flat_fake(in_dt, cute.sym_int64(), align=16),
            _flat_fake(Float32, 1, align=4),
            _flat_fake(Int64, cute.sym_int64(), align=16),
            _flat_fake(cutlass.Float8E4M3FN, cute.sym_int64(), align=16),
            _flat_fake(Int64, cute.sym_int64(), align=16),
            _flat_fake(cutlass.Float8E4M3FN, cute.sym_int64(), align=16),
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(0),
            Uint32(0),
            Uint32(0),
            Int32(1),
            Int32(1),
            make_fake_stream(use_tvm_ffi_env_stream=use_env_stream),
            options="--enable-tvm-ffi",
        )
        _COMPILE_CACHE[key] = fn
    return fn


def compile_auto_dual_quant(
    *,
    torch_dtype,
    stochastic_rounding: bool,
    rht_row: bool,
    rht_col: bool,
    rht_sign_mask: int,
    swizzle_scales: bool,
    use_env_stream: bool = False,
    arch: tuple[int, int] | None = None,
):
    eff_mask = (int(rht_sign_mask) & 0xFFFF) if (rht_row or rht_col) else 0
    key = ("auto_dual", arch, torch_dtype, stochastic_rounding, rht_row, rht_col, eff_mask, swizzle_scales, use_env_stream)
    fn = _COMPILE_CACHE.get(key)
    if fn is None:
        in_dt = _cutlass_in_dtype(torch_dtype)
        kern = _AutoDualQuantLaunch(
            in_dtype=in_dt,
            stochastic_rounding=stochastic_rounding,
            rht_row=rht_row,
            rht_col=rht_col,
            rht_sign_mask=eff_mask,
            swizzle_scales=swizzle_scales,
        )
        fn = cute.compile(
            kern,
            _flat_fake(in_dt, cute.sym_int64(), align=16),
            _flat_fake(Int32, 2, align=8),
            _flat_fake(Float32, 2, align=8),
            _flat_fake(Int64, cute.sym_int64(), align=16),
            _flat_fake(cutlass.Float8E4M3FN, cute.sym_int64(), align=16),
            _flat_fake(Int64, cute.sym_int64(), align=16),
            _flat_fake(cutlass.Float8E4M3FN, cute.sym_int64(), align=16),
            Int64(0),
            Int32(1),
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(0),
            Uint32(0),
            Uint32(0),
            Int32(1),
            Int32(1),
            make_fake_stream(use_tvm_ffi_env_stream=use_env_stream),
            options="--enable-tvm-ffi",
        )
        _COMPILE_CACHE[key] = fn
    return fn


def compile_weight_2d_quant(
    *,
    torch_dtype,
    return_transpose: bool,
    swizzle_scales: bool,
    swizzle_transpose_scales: bool | None = None,
    gate_up_interleave: bool = False,
    use_env_stream: bool = False,
    arch: tuple[int, int] | None = None,
):
    swz_wt = swizzle_scales if swizzle_transpose_scales is None else bool(swizzle_transpose_scales)
    key = ("weight2d", arch, torch_dtype, return_transpose, swizzle_scales, swz_wt, gate_up_interleave, use_env_stream)
    fn = _COMPILE_CACHE.get(key)
    if fn is None:
        in_dt = _cutlass_in_dtype(torch_dtype)
        kern = _Nvfp4Weight2DQuantKernel(
            in_dtype=in_dt,
            return_transpose=return_transpose,
            swizzle_w_scales=swizzle_scales,
            swizzle_wt_scales=swz_wt,
            gate_up_interleave=gate_up_interleave,
        )
        fn = cute.compile(
            kern,
            _flat_fake(in_dt, cute.sym_int64(), align=16),
            _flat_fake(Float32, 1, align=4),
            _flat_fake(Int64, cute.sym_int64(), align=16),
            _flat_fake(cutlass.Float8E4M3FN, cute.sym_int64(), align=16),
            _flat_fake(Int64, cute.sym_int64(), align=16) if return_transpose else None,
            _flat_fake(cutlass.Float8E4M3FN, cute.sym_int64(), align=16) if return_transpose else None,
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(0),
            Int64(0),
            Int64(0),
            Int32(1),
            Int32(1),
            Int32(1),
            make_fake_stream(use_tvm_ffi_env_stream=use_env_stream),
            options="--enable-tvm-ffi",
        )
        _COMPILE_CACHE[key] = fn
    return fn


def compile_auto_weight_2d_quant(
    *,
    torch_dtype,
    return_transpose: bool,
    swizzle_scales: bool,
    swizzle_transpose_scales: bool | None = None,
    gate_up_interleave: bool = False,
    use_env_stream: bool = False,
    arch: tuple[int, int] | None = None,
):
    swz_wt = swizzle_scales if swizzle_transpose_scales is None else bool(swizzle_transpose_scales)
    key = ("auto_weight2d", arch, torch_dtype, return_transpose, swizzle_scales, swz_wt, gate_up_interleave, use_env_stream)
    fn = _COMPILE_CACHE.get(key)
    if fn is None:
        in_dt = _cutlass_in_dtype(torch_dtype)
        kern = _AutoWeight2DQuantLaunch(
            in_dtype=in_dt,
            return_transpose=return_transpose,
            swizzle_w_scales=swizzle_scales,
            swizzle_wt_scales=swz_wt,
            gate_up_interleave=gate_up_interleave,
        )
        fn = cute.compile(
            kern,
            _flat_fake(in_dt, cute.sym_int64(), align=16),
            _flat_fake(Int32, 2, align=8),
            _flat_fake(Float32, 2, align=8),
            _flat_fake(Int64, cute.sym_int64(), align=16),
            _flat_fake(cutlass.Float8E4M3FN, cute.sym_int64(), align=16),
            _flat_fake(Int64, cute.sym_int64(), align=16) if return_transpose else None,
            _flat_fake(cutlass.Float8E4M3FN, cute.sym_int64(), align=16) if return_transpose else None,
            Int64(0),
            Int32(1),
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(0),
            Int64(0),
            Int64(0),
            Int32(1),
            Int32(1),
            Int32(1),
            make_fake_stream(use_tvm_ffi_env_stream=use_env_stream),
            options="--enable-tvm-ffi",
        )
        _COMPILE_CACHE[key] = fn
    return fn
