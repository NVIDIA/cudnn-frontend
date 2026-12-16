# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CuTeDSL kernels for fused SM100+ NVFP4 training operations:
- Fused RMSNorm (+ optional residual add + rstd save) + optional RHT16 + rowwise/dual NVFP4 quantization
- Fused SwiGLU forward & backward directly into rowwise (+ optional colwise) NVFP4 with SR & RHT16
- Single-pass fused FP32 AdamW update + 2D 16x16 NVFP4 weight quantization (W + W^T + next_amax)
"""

from __future__ import annotations

import cutlass
from cuda.bindings import driver as cuda
from cutlass import cute
from cutlass.cute.runtime import make_fake_stream
from cutlass.cutlass_dsl import Float32, Int32, Int64, Uint32

from cudnn._cutlass_compat import SmemAllocator
from cudnn.frost.compiled_cache import compile_cached

from .kernels import _compute_scale_and_inv_split, _cutlass_in_dtype, _flat_fake, _prescale_16, _split_encode
from .primitives import (
    atomic_max_u32_addr,
    pack_e2m1_16_rn,
    pack_e2m1_16_sr,
    philox4x32_7,
    rht16_inplace,
    scale_index_f8_128x4,
    swiglu_bwd_scalar,
    swiglu_fwd_scalar,
)


class _RmsNormRhtNvfp4QuantKernel:
    """Single-read fused RMSNorm (+ optional residual add + rstd save) + optional 16-pt RHT + NVFP4 quantize."""

    THREADS = 256
    WARPS = 8
    SMEM_CAP = 8192

    def __init__(
        self,
        *,
        in_dtype,
        rht: bool,
        rht_sign_mask: int,
        stochastic_rounding: bool,
        swizzle_scales: bool,
        has_residual: bool = False,
        return_rstd: bool = False,
    ):
        self.in_dtype = in_dtype
        self.rht = rht
        self.rht_sign_mask = rht_sign_mask
        self.sr = stochastic_rounding
        self.swizzle_scales = swizzle_scales
        self.has_residual = has_residual
        self.return_rstd = return_rstd

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        encode_scale: cute.Tensor,
        packed: cute.Tensor,
        scales: cute.Tensor,
        residual,
        out_residual,
        rstd_out,
        m_rows: Int32,
        k_cols: Int32,
        k_groups_pad: Int32,
        eps: Float32,
        rng_seed: Uint32,
        rng_offset: Uint32,
    ):
        tid = cute.arch.thread_idx()[0]
        lane = tid & 31
        warp = tid >> 5
        row = Int64(cute.arch.block_idx()[0])
        k_groups = Int64(k_cols) >> Int64(4)
        k_gp64 = Int64(k_groups_pad)
        encode = encode_scale[0]
        pre_scale, eff_enc = _split_encode(encode)
        inv_k = Float32(1.0) / k_cols.to(Float32)
        cache_in_smem = k_cols <= Int32(self.SMEM_CAP)

        alloc = SmemAllocator()
        sm_sum = alloc.allocate_tensor(Float32, cute.make_layout(self.WARPS), byte_alignment=16)
        sm_x = alloc.allocate_tensor(self.in_dtype, cute.make_layout(self.SMEM_CAP), byte_alignment=16)

        while row < Int64(m_rows):
            sq = Float32(0.0)
            g = Int64(tid)
            while g < k_groups:
                src_off = row * Int64(k_cols) + g * Int64(16)
                raw = cute.make_rmem_tensor((16,), self.in_dtype)
                cute.autovec_copy(cute.make_tensor((x.iterator + src_off).align(16), cute.make_layout(16)), raw)
                vals = cute.make_rmem_tensor((16,), Float32)
                vals.store(raw.load().to(Float32))
                if cutlass.const_expr(self.has_residual):
                    raw_r = cute.make_rmem_tensor((16,), self.in_dtype)
                    cute.autovec_copy(cute.make_tensor((residual.iterator + src_off).align(16), cute.make_layout(16)), raw_r)
                    vals.store(vals.load() + raw_r.load().to(Float32))
                    raw.store(vals.load().to(self.in_dtype))
                    cute.autovec_copy(raw, cute.make_tensor((out_residual.iterator + src_off).align(16), cute.make_layout(16)))
                    vals.store(raw.load().to(Float32))
                if cache_in_smem:
                    cute.autovec_copy(raw, cute.make_tensor((sm_x.iterator + g * Int64(16)).align(16), cute.make_layout(16)))
                for j in cutlass.range_constexpr(16):
                    sq = sq + vals[j] * vals[j]
                g += Int64(self.THREADS)

            sq = cute.arch.warp_reduction_sum(sq)
            if lane == 0:
                sm_sum[warp] = sq
            cute.arch.sync_threads()
            if warp == 0:
                v = Float32(0.0)
                if lane < self.WARPS:
                    v = sm_sum[lane]
                total_sq = cute.arch.warp_reduction_sum(v)
                if lane == 0:
                    rstd_val = cute.math.rsqrt(total_sq * inv_k + eps)
                    sm_sum[0] = rstd_val
                    if cutlass.const_expr(self.return_rstd):
                        rstd_out[row] = rstd_val
            cute.arch.sync_threads()
            rstd = sm_sum[0]

            g = Int64(tid)
            while g < k_groups:
                raw_x = cute.make_rmem_tensor((16,), self.in_dtype)
                raw_w = cute.make_rmem_tensor((16,), self.in_dtype)
                if cache_in_smem:
                    cute.autovec_copy(cute.make_tensor((sm_x.iterator + g * Int64(16)).align(16), cute.make_layout(16)), raw_x)
                else:
                    src_off = row * Int64(k_cols) + g * Int64(16)
                    if cutlass.const_expr(self.has_residual):
                        cute.autovec_copy(cute.make_tensor((out_residual.iterator + src_off).align(16), cute.make_layout(16)), raw_x)
                    else:
                        cute.autovec_copy(cute.make_tensor((x.iterator + src_off).align(16), cute.make_layout(16)), raw_x)
                cute.autovec_copy(cute.make_tensor((weight.iterator + g * Int64(16)).align(16), cute.make_layout(16)), raw_w)
                vals = cute.make_rmem_tensor((16,), Float32)
                vals.store((raw_x.load().to(Float32) * rstd) * raw_w.load().to(Float32))

                if cutlass.const_expr(self.rht):
                    rht16_inplace(vals, self.rht_sign_mask)

                amax = cute.math.abs(vals.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0)
                scale_e4m3, inv = _compute_scale_and_inv_split(amax, encode, eff_enc)
                qvals = _prescale_16(vals, pre_scale)
                gid = row * k_groups + g
                if cutlass.const_expr(self.sr):
                    r0, r1, r2, r3 = philox4x32_7(
                        (gid & Int64(0xFFFFFFFF)).to(Uint32),
                        (gid >> Int64(32)).to(Uint32),
                        rng_offset,
                        Uint32(2),
                        rng_seed,
                        0x5A5AA5A5,
                    )
                    word = pack_e2m1_16_sr(qvals, inv, r0, r1, r2, r3)
                else:
                    word = pack_e2m1_16_rn(qvals, inv)
                packed[gid] = word
                if cutlass.const_expr(self.swizzle_scales):
                    s_idx = scale_index_f8_128x4(row, g, k_gp64)
                else:
                    s_idx = gid
                scales[s_idx] = scale_e4m3
                g += Int64(self.THREADS)
            cute.arch.sync_threads()
            row += Int64(cute.arch.grid_dim()[0])

    kernel.set_name_prefix("cudnn")

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        encode_scale: cute.Tensor,
        packed: cute.Tensor,
        scales: cute.Tensor,
        residual,
        out_residual,
        rstd_out,
        m_rows: Int32,
        k_cols: Int32,
        k_groups_pad: Int32,
        eps: Float32,
        rng_seed: Uint32,
        rng_offset: Uint32,
        grid_x: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            x,
            weight,
            encode_scale,
            packed,
            scales,
            residual,
            out_residual,
            rstd_out,
            m_rows,
            k_cols,
            k_groups_pad,
            eps,
            rng_seed,
            rng_offset,
        ).launch(grid=(grid_x, 1, 1), block=(self.THREADS, 1, 1), stream=stream)


class _RmsNormDualNvfp4QuantKernel:
    """Two-stage fused RMSNorm (+ optional residual + rstd) -> 2D 64x64 32B-coalesced dual rowwise + colwise NVFP4."""

    THREADS = 256
    WARPS = 8

    def __init__(
        self,
        *,
        in_dtype,
        rht_row: bool,
        rht_col: bool,
        rht_sign_mask: int,
        stochastic_rounding: bool,
        swizzle_scales: bool,
        has_residual: bool,
    ):
        self.in_dtype = in_dtype
        self.rht_row = rht_row
        self.rht_col = rht_col
        self.rht_sign_mask = rht_sign_mask
        self.sr = stochastic_rounding
        self.swizzle_scales = swizzle_scales
        self.has_residual = has_residual

    @cute.kernel
    def rstd_kernel(
        self,
        x: cute.Tensor,
        residual,
        out_residual,
        rstd_out: cute.Tensor,
        m_rows: Int32,
        k_cols: Int32,
        eps: Float32,
    ):
        tid = cute.arch.thread_idx()[0]
        lane = tid & 31
        warp = tid >> 5
        row = Int64(cute.arch.block_idx()[0])
        k_groups = Int64(k_cols) >> Int64(4)
        inv_k = Float32(1.0) / k_cols.to(Float32)
        sm_sum = SmemAllocator().allocate_tensor(Float32, cute.make_layout(self.WARPS), byte_alignment=16)

        while row < Int64(m_rows):
            sq = Float32(0.0)
            g = Int64(tid)
            while g < k_groups:
                src_off = row * Int64(k_cols) + g * Int64(16)
                raw = cute.make_rmem_tensor((16,), self.in_dtype)
                cute.autovec_copy(cute.make_tensor((x.iterator + src_off).align(16), cute.make_layout(16)), raw)
                vals = cute.make_rmem_tensor((16,), Float32)
                vals.store(raw.load().to(Float32))
                if cutlass.const_expr(self.has_residual):
                    raw_r = cute.make_rmem_tensor((16,), self.in_dtype)
                    cute.autovec_copy(cute.make_tensor((residual.iterator + src_off).align(16), cute.make_layout(16)), raw_r)
                    vals.store(vals.load() + raw_r.load().to(Float32))
                    raw.store(vals.load().to(self.in_dtype))
                    cute.autovec_copy(raw, cute.make_tensor((out_residual.iterator + src_off).align(16), cute.make_layout(16)))
                    vals.store(raw.load().to(Float32))
                for j in cutlass.range_constexpr(16):
                    sq = sq + vals[j] * vals[j]
                g += Int64(self.THREADS)
            sq = cute.arch.warp_reduction_sum(sq)
            if lane == 0:
                sm_sum[warp] = sq
            cute.arch.sync_threads()
            if warp == 0:
                v = Float32(0.0)
                if lane < self.WARPS:
                    v = sm_sum[lane]
                total_sq = cute.arch.warp_reduction_sum(v)
                if lane == 0:
                    rstd_out[row] = cute.math.rsqrt(total_sq * inv_k + eps)
            cute.arch.sync_threads()
            row += Int64(cute.arch.grid_dim()[0])

    rstd_kernel.set_name_prefix("cudnn")

    @cute.kernel
    def tile_kernel(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        rstd_in: cute.Tensor,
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
        mb64 = Int64(cute.arch.block_idx()[0])
        kb = Int64(cute.arch.block_idx()[1])
        k_groups = Int64(k_cols) >> Int64(4)
        m_groups = (Int64(m_rows) + Int64(15)) >> Int64(4)
        encode = encode_scale[0]
        pre_scale, eff_enc = _split_encode(encode)

        sm = SmemAllocator().allocate_tensor(Float32, cute.make_layout(64 * 72), byte_alignment=16)

        local_r = tid // 4
        local_g = tid % 4
        row = mb64 * Int64(64) + Int64(local_r)
        g = kb * Int64(4) + Int64(local_g)
        vals = cute.make_rmem_tensor((16,), Float32)
        in_bounds = row < Int64(m_rows) and g < k_groups
        if in_bounds:
            src_off = row * Int64(k_cols) + g * Int64(16)
            raw_x = cute.make_rmem_tensor((16,), self.in_dtype)
            raw_w = cute.make_rmem_tensor((16,), self.in_dtype)
            cute.autovec_copy(cute.make_tensor((x.iterator + src_off).align(16), cute.make_layout(16)), raw_x)
            cute.autovec_copy(cute.make_tensor((weight.iterator + g * Int64(16)).align(16), cute.make_layout(16)), raw_w)
            rstd_r = rstd_in[row]
            vals.store((raw_x.load().to(Float32) * rstd_r) * raw_w.load().to(Float32))
        else:
            vals.fill(0.0)

        cute.autovec_copy(vals, cute.make_tensor((sm.iterator + local_r * 72 + local_g * 16).align(16), cute.make_layout(16)))

        if in_bounds:
            if cutlass.const_expr(self.rht_row):
                rht16_inplace(vals, self.rht_sign_mask)
            amax_r = cute.math.abs(vals.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0)
            scale_r, inv_r = _compute_scale_and_inv_split(amax_r, encode, eff_enc)
            qvals_r = _prescale_16(vals, pre_scale)
            gid = row * k_groups + g
            if cutlass.const_expr(self.sr):
                r0_rng, r1_rng, r2_rng, r3_rng = philox4x32_7(
                    (gid & Int64(0xFFFFFFFF)).to(Uint32),
                    (gid >> Int64(32)).to(Uint32),
                    rng_offset,
                    Uint32(2),
                    rng_seed,
                    0x5A5AA5A5,
                )
                word_r = pack_e2m1_16_sr(qvals_r, inv_r, r0_rng, r1_rng, r2_rng, r3_rng)
            else:
                word_r = pack_e2m1_16_rn(qvals_r, inv_r)
            row_packed[gid] = word_r
            if cutlass.const_expr(self.swizzle_scales):
                sr_idx = scale_index_f8_128x4(row, g, Int64(k_groups_pad))
            else:
                sr_idx = gid
            row_scales[sr_idx] = scale_r
        cute.arch.sync_threads()

        local_c = tid // 4
        local_rg = tid % 4
        col = kb * Int64(64) + Int64(local_c)
        grp_m = mb64 * Int64(4) + Int64(local_rg)
        if col < Int64(k_cols) and grp_m < m_groups:
            cvals = cute.make_rmem_tensor((16,), Float32)
            r0_sm = local_rg * 16
            for j in cutlass.range_constexpr(16):
                cvals[j] = sm[(r0_sm + j) * 72 + local_c]
            if cutlass.const_expr(self.rht_col):
                rht16_inplace(cvals, self.rht_sign_mask)
            amax_c = cute.math.abs(cvals.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0)
            scale_c, inv_c = _compute_scale_and_inv_split(amax_c, encode, eff_enc)
            qvals_c = _prescale_16(cvals, pre_scale)
            out_c_idx = col * m_groups + grp_m
            if cutlass.const_expr(self.sr):
                r0_rng, r1_rng, r2_rng, r3_rng = philox4x32_7(
                    (out_c_idx & Int64(0xFFFFFFFF)).to(Uint32),
                    (out_c_idx >> Int64(32)).to(Uint32),
                    rng_offset,
                    Uint32(3),
                    rng_seed,
                    0x2468ACE0,
                )
                word_c = pack_e2m1_16_sr(qvals_c, inv_c, r0_rng, r1_rng, r2_rng, r3_rng)
            else:
                word_c = pack_e2m1_16_rn(qvals_c, inv_c)
            col_packed[out_c_idx] = word_c
            if cutlass.const_expr(self.swizzle_scales):
                sc_idx = scale_index_f8_128x4(col, grp_m, Int64(m_groups_pad))
            else:
                sc_idx = out_c_idx
            col_scales[sc_idx] = scale_c

    tile_kernel.set_name_prefix("cudnn")

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        encode_scale: cute.Tensor,
        row_packed: cute.Tensor,
        row_scales: cute.Tensor,
        col_packed: cute.Tensor,
        col_scales: cute.Tensor,
        residual,
        out_residual,
        rstd_buf: cute.Tensor,
        m_rows: Int32,
        k_cols: Int32,
        m_groups_pad: Int32,
        k_groups_pad: Int32,
        eps: Float32,
        rng_seed: Uint32,
        rng_offset: Uint32,
        rstd_grid: Int32,
        tile_grid_x: Int32,
        tile_grid_y: Int32,
        stream: cuda.CUstream,
    ):
        self.rstd_kernel(x, residual, out_residual, rstd_buf, m_rows, k_cols, eps).launch(grid=(rstd_grid, 1, 1), block=(self.THREADS, 1, 1), stream=stream)
        src_x = out_residual if cutlass.const_expr(self.has_residual) else x
        self.tile_kernel(
            src_x,
            weight,
            rstd_buf,
            encode_scale,
            row_packed,
            row_scales,
            col_packed,
            col_scales,
            m_rows,
            k_cols,
            m_groups_pad,
            k_groups_pad,
            rng_seed,
            rng_offset,
        ).launch(grid=(tile_grid_x, tile_grid_y, 1), block=(self.THREADS, 1, 1), stream=stream)


class _FusedAdamWNvfp4Weight2DKernel:
    """Single-pass fused FP32 AdamW + 2D 16x16 NVFP4 weight quantizer (W + W^T + gate/up interleave + next_amax)."""

    def __init__(
        self,
        *,
        grad_dtype,
        return_transpose: bool,
        swizzle_w_scales: bool,
        swizzle_wt_scales: bool,
        gate_up_interleave: bool,
        collect_amax: bool,
        has_step_factors: bool = False,
    ):
        self.grad_dtype = grad_dtype
        self.return_transpose = return_transpose
        self.swizzle_w_scales = swizzle_w_scales
        self.swizzle_wt_scales = swizzle_wt_scales
        self.gate_up_interleave = gate_up_interleave
        self.collect_amax = collect_amax
        self.has_step_factors = has_step_factors

    @cute.kernel
    def kernel(
        self,
        w: cute.Tensor,
        grad: cute.Tensor,
        exp_avg: cute.Tensor,
        exp_avg_sq: cute.Tensor,
        encode_scale: cute.Tensor,
        w_packed: cute.Tensor,
        w_scales: cute.Tensor,
        wt_packed,
        wt_scales,
        out_amax,
        step_factors,
        n_rows: Int32,
        k_cols: Int32,
        n_groups_pad: Int32,
        k_groups_pad: Int32,
        w_sf_stride_e: Int64,
        wt_sf_stride_e: Int64,
        beta1: Float32,
        one_minus_beta1: Float32,
        beta2: Float32,
        one_minus_beta2: Float32,
        step_size: Float32,
        bc2_inv: Float32,
        wd_factor: Float32,
        eps: Float32,
        grad_scale: Float32,
    ):
        tid = cute.arch.thread_idx()[0]
        nb = cute.arch.block_idx()[0]
        kb = cute.arch.block_idx()[1]
        ex = Int64(cute.arch.block_idx()[2])

        alloc = SmemAllocator()
        sm = alloc.allocate_tensor(Float32, cute.make_layout(64 * 72), byte_alignment=16)
        sm_amax = alloc.allocate_tensor(Float32, cute.make_layout(16 * 17), byte_alignment=16)
        sm_blk_amax = alloc.allocate_tensor(Float32, cute.make_layout(16), byte_alignment=16) if cutlass.const_expr(self.collect_amax) else None
        sm_scale = alloc.allocate_tensor(cutlass.Float8E4M3FN, cute.make_layout(16), byte_alignment=16)
        sm_inv = alloc.allocate_tensor(Float32, cute.make_layout(16), byte_alignment=16)

        encode = encode_scale[0]
        pre_scale, eff_enc = _split_encode(encode)
        eff_step_size = step_factors[0] if cutlass.const_expr(self.has_step_factors) else step_size
        eff_bc2_inv = step_factors[1] if cutlass.const_expr(self.has_step_factors) else bc2_inv
        k_groups = Int64(k_cols) >> Int64(4)
        n_groups = Int64(n_rows) >> Int64(4)

        row_in_16 = tid // 16
        col4 = tid % 16
        g_align = 16 if cutlass.const_expr(self.grad_dtype == Float32) else 8
        for blk_r in cutlass.range_constexpr(4):
            lr = blk_r * 16 + row_in_16
            r64 = Int64(nb) * Int64(64) + Int64(lr)
            c64 = Int64(kb) * Int64(64) + Int64(col4 * 4)
            w4 = cute.make_rmem_tensor((4,), Float32)
            a4 = Float32(0.0)
            if r64 < Int64(n_rows) and c64 < Int64(k_cols):
                off = (ex * Int64(n_rows) + r64) * Int64(k_cols) + c64
                m4 = cute.make_rmem_tensor((4,), Float32)
                v4 = cute.make_rmem_tensor((4,), Float32)
                g4 = cute.make_rmem_tensor((4,), self.grad_dtype)
                cute.autovec_copy(cute.make_tensor((w.iterator + off).align(16), cute.make_layout(4)), w4)
                cute.autovec_copy(cute.make_tensor((exp_avg.iterator + off).align(16), cute.make_layout(4)), m4)
                cute.autovec_copy(cute.make_tensor((exp_avg_sq.iterator + off).align(16), cute.make_layout(4)), v4)
                cute.autovec_copy(cute.make_tensor((grad.iterator + off).align(g_align), cute.make_layout(4)), g4)
                for j in cutlass.range_constexpr(4):
                    gj = g4[j].to(Float32) * grad_scale
                    mj = beta1 * m4[j] + one_minus_beta1 * gj
                    vj = beta2 * v4[j] + one_minus_beta2 * (gj * gj)
                    denom = cute.math.sqrt(vj * eff_bc2_inv) + eps
                    wj = w4[j] * wd_factor - eff_step_size * (mj / denom)
                    w4[j] = wj
                    m4[j] = mj
                    v4[j] = vj
                    a4 = cute.math.max(a4, cute.math.abs(wj))
                cute.autovec_copy(w4, cute.make_tensor((w.iterator + off).align(16), cute.make_layout(4)))
                cute.autovec_copy(m4, cute.make_tensor((exp_avg.iterator + off).align(16), cute.make_layout(4)))
                cute.autovec_copy(v4, cute.make_tensor((exp_avg_sq.iterator + off).align(16), cute.make_layout(4)))
            else:
                w4.fill(0.0)
            cute.autovec_copy(w4, cute.make_tensor((sm.iterator + lr * 72 + col4 * 4).align(16), cute.make_layout(4)))
            a4 = cute.math.max(a4, cute.arch.shuffle_sync_bfly(a4, offset=1, mask=-1, mask_and_clamp=31))
            a4 = cute.math.max(a4, cute.arch.shuffle_sync_bfly(a4, offset=2, mask=-1, mask_and_clamp=31))
            if (col4 & 3) == 0:
                sm_amax[row_in_16 * 17 + (blk_r * 4 + (col4 >> 2))] = a4
        cute.arch.sync_threads()

        if tid < 16:
            block_amax = sm_amax[tid]
            for r_idx in cutlass.range_constexpr(1, 16):
                block_amax = cute.math.max(block_amax, sm_amax[r_idx * 17 + tid])
            s2d, inv2d = _compute_scale_and_inv_split(block_amax, encode, eff_enc)
            sm_scale[tid] = s2d
            sm_inv[tid] = inv2d
            if cutlass.const_expr(self.collect_amax):
                sm_blk_amax[tid] = block_amax
        cute.arch.sync_threads()

        if cutlass.const_expr(self.collect_amax):
            if tid == 0:
                cta_amax = sm_blk_amax[0]
                for b_idx in cutlass.range_constexpr(1, 16):
                    cta_amax = cute.math.max(cta_amax, sm_blk_amax[b_idx])
                atomic_max_u32_addr(out_amax.iterator.toint(), cta_amax.bitcast(Uint32))

        local_r = tid // 4
        local_g = tid % 4
        row = Int64(nb) * Int64(64) + Int64(local_r)
        grp_k = Int64(kb) * Int64(4) + Int64(local_g)
        if row < Int64(n_rows) and grp_k < k_groups:
            blk_id = (local_r // 16) * 4 + local_g
            scale_2d = sm_scale[blk_id]
            inv_2d = sm_inv[blk_id]
            vals = cute.make_rmem_tensor((16,), Float32)
            cute.autovec_copy(cute.make_tensor((sm.iterator + local_r * 72 + local_g * 16).align(16), cute.make_layout(16)), vals)
            word_w = pack_e2m1_16_rn(_prescale_16(vals, pre_scale), inv_2d)
            if cutlass.const_expr(self.gate_up_interleave):
                half_n = Int64(n_rows) >> Int64(1)
                g_or_u = row // half_n
                r_in_half = row - g_or_u * half_n
                dst_row = (((r_in_half >> Int64(4)) << Int64(1)) + g_or_u) * Int64(16) + (r_in_half & Int64(15))
            else:
                dst_row = row
            out_w_idx = (ex * Int64(n_rows) + dst_row) * k_groups + grp_k
            w_packed[out_w_idx] = word_w
            if cutlass.const_expr(self.swizzle_w_scales):
                sw_idx = ex * w_sf_stride_e + scale_index_f8_128x4(dst_row, grp_k, Int64(k_groups_pad))
            else:
                sw_idx = out_w_idx
            w_scales[sw_idx] = scale_2d

        if cutlass.const_expr(self.return_transpose):
            local_c = tid // 4
            local_rg = tid % 4
            col = Int64(kb) * Int64(64) + Int64(local_c)
            grp_n = Int64(nb) * Int64(4) + Int64(local_rg)
            if col < Int64(k_cols) and grp_n < n_groups:
                t_blk_id = local_rg * 4 + (local_c // 16)
                scale_t = sm_scale[t_blk_id]
                inv_t = sm_inv[t_blk_id]
                cvals = cute.make_rmem_tensor((16,), Float32)
                r0_sm = local_rg * 16
                for j in cutlass.range_constexpr(16):
                    cvals[j] = sm[(r0_sm + j) * 72 + local_c]
                word_wt = pack_e2m1_16_rn(_prescale_16(cvals, pre_scale), inv_t)
                out_wt_idx = (ex * Int64(k_cols) + col) * n_groups + grp_n
                wt_packed[out_wt_idx] = word_wt
                if cutlass.const_expr(self.swizzle_wt_scales):
                    swt_idx = ex * wt_sf_stride_e + scale_index_f8_128x4(col, grp_n, Int64(n_groups_pad))
                else:
                    swt_idx = out_wt_idx
                wt_scales[swt_idx] = scale_t

    kernel.set_name_prefix("cudnn")

    @cute.jit
    def __call__(
        self,
        w: cute.Tensor,
        grad: cute.Tensor,
        exp_avg: cute.Tensor,
        exp_avg_sq: cute.Tensor,
        encode_scale: cute.Tensor,
        w_packed: cute.Tensor,
        w_scales: cute.Tensor,
        wt_packed,
        wt_scales,
        out_amax,
        step_factors,
        n_rows: Int32,
        k_cols: Int32,
        n_groups_pad: Int32,
        k_groups_pad: Int32,
        w_sf_stride_e: Int64,
        wt_sf_stride_e: Int64,
        beta1: Float32,
        one_minus_beta1: Float32,
        beta2: Float32,
        one_minus_beta2: Float32,
        step_size: Float32,
        bc2_inv: Float32,
        wd_factor: Float32,
        eps: Float32,
        grad_scale: Float32,
        grid_x: Int32,
        grid_y: Int32,
        grid_z: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            w,
            grad,
            exp_avg,
            exp_avg_sq,
            encode_scale,
            w_packed,
            w_scales,
            wt_packed,
            wt_scales,
            out_amax,
            step_factors,
            n_rows,
            k_cols,
            n_groups_pad,
            k_groups_pad,
            w_sf_stride_e,
            wt_sf_stride_e,
            beta1,
            one_minus_beta1,
            beta2,
            one_minus_beta2,
            step_size,
            bc2_inv,
            wd_factor,
            eps,
            grad_scale,
        ).launch(grid=(grid_x, grid_y, grid_z), block=(256, 1, 1), stream=stream)


class _SwiGLUNvfp4QuantKernel:
    """Single-pass fused SwiGLU forward -> rowwise (+ optional colwise) NVFP4 quantizer (zero BF16 round-trip)."""

    def __init__(
        self,
        *,
        in_dtype,
        has_clamp: bool,
        rht_row: bool,
        rht_col: bool,
        rht_sign_mask: int,
        return_colwise: bool,
        swizzle_scales: bool,
    ):
        self.in_dtype = in_dtype
        self.has_clamp = has_clamp
        self.rht_row = rht_row
        self.rht_col = rht_col
        self.rht_sign_mask = rht_sign_mask
        self.return_colwise = return_colwise
        self.swizzle_scales = swizzle_scales

    @cute.kernel
    def kernel(
        self,
        gate_up: cute.Tensor,
        encode_scale: cute.Tensor,
        row_packed: cute.Tensor,
        row_scales: cute.Tensor,
        col_packed,
        col_scales,
        m_rows: Int32,
        inner: Int32,
        m_groups_pad: Int32,
        i_groups_pad: Int32,
        clamp_val: Float32,
    ):
        tid = cute.arch.thread_idx()[0]
        mb = Int64(cute.arch.block_idx()[0])
        ib = Int64(cute.arch.block_idx()[1])
        local_r = tid // 8
        local_g = tid % 8
        row = mb * Int64(16) + Int64(local_r)
        grp_i = ib * Int64(8) + Int64(local_g)
        i_groups = Int64(inner) >> Int64(4)
        m_groups = (Int64(m_rows) + Int64(15)) >> Int64(4)
        encode = encode_scale[0]
        pre_scale, eff_enc = _split_encode(encode)

        alloc = SmemAllocator()
        sm = alloc.allocate_tensor(Float32, cute.make_layout(16 * 132), byte_alignment=16) if cutlass.const_expr(self.return_colwise) else None

        av = cute.make_rmem_tensor((16,), Float32)
        in_bounds = row < Int64(m_rows) and grp_i < i_groups
        if in_bounds:
            row_off = row * (Int64(inner) << Int64(1))
            col_off = grp_i * Int64(16)
            raw_g = cute.make_rmem_tensor((16,), self.in_dtype)
            raw_u = cute.make_rmem_tensor((16,), self.in_dtype)
            cute.autovec_copy(cute.make_tensor((gate_up.iterator + row_off + col_off).align(16), cute.make_layout(16)), raw_g)
            cute.autovec_copy(cute.make_tensor((gate_up.iterator + row_off + Int64(inner) + col_off).align(16), cute.make_layout(16)), raw_u)
            gf = cute.make_rmem_tensor((16,), Float32)
            uf = cute.make_rmem_tensor((16,), Float32)
            gf.store(raw_g.load().to(Float32))
            uf.store(raw_u.load().to(Float32))
            for j in cutlass.range_constexpr(16):
                av[j] = swiglu_fwd_scalar(gf[j], uf[j], self.has_clamp, clamp_val)
        else:
            av.fill(0.0)

        if cutlass.const_expr(self.return_colwise):
            cute.autovec_copy(av, cute.make_tensor((sm.iterator + local_r * 132 + local_g * 16).align(16), cute.make_layout(16)))

        if in_bounds:
            if cutlass.const_expr(self.rht_row):
                rht16_inplace(av, self.rht_sign_mask)
            amax_r = cute.math.abs(av.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0)
            scale_r, inv_r = _compute_scale_and_inv_split(amax_r, encode, eff_enc)
            out_idx = row * i_groups + grp_i
            row_packed[out_idx] = pack_e2m1_16_rn(_prescale_16(av, pre_scale), inv_r)
            if cutlass.const_expr(self.swizzle_scales):
                sr_idx = scale_index_f8_128x4(row, grp_i, Int64(i_groups_pad))
            else:
                sr_idx = out_idx
            row_scales[sr_idx] = scale_r

        if cutlass.const_expr(self.return_colwise):
            cute.arch.sync_threads()
            col = ib * Int64(128) + Int64(tid)
            if col < Int64(inner):
                cvals = cute.make_rmem_tensor((16,), Float32)
                for j in cutlass.range_constexpr(16):
                    cvals[j] = sm[j * 132 + tid]
                if cutlass.const_expr(self.rht_col):
                    rht16_inplace(cvals, self.rht_sign_mask)
                amax_c = cute.math.abs(cvals.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0)
                scale_c, inv_c = _compute_scale_and_inv_split(amax_c, encode, eff_enc)
                out_c = col * m_groups + mb
                col_packed[out_c] = pack_e2m1_16_rn(_prescale_16(cvals, pre_scale), inv_c)
                if cutlass.const_expr(self.swizzle_scales):
                    sc_idx = scale_index_f8_128x4(col, mb, Int64(m_groups_pad))
                else:
                    sc_idx = out_c
                col_scales[sc_idx] = scale_c

    kernel.set_name_prefix("cudnn")

    @cute.jit
    def __call__(
        self,
        gate_up: cute.Tensor,
        encode_scale: cute.Tensor,
        row_packed: cute.Tensor,
        row_scales: cute.Tensor,
        col_packed,
        col_scales,
        m_rows: Int32,
        inner: Int32,
        m_groups_pad: Int32,
        i_groups_pad: Int32,
        clamp_val: Float32,
        grid_x: Int32,
        grid_y: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(gate_up, encode_scale, row_packed, row_scales, col_packed, col_scales, m_rows, inner, m_groups_pad, i_groups_pad, clamp_val).launch(
            grid=(grid_x, grid_y, 1), block=(128, 1, 1), stream=stream
        )


class _SwiGLUBwdNvfp4QuantKernel:
    """Single-pass fused SwiGLU backward -> rowwise (+ optional colwise) NVFP4 dGU quantizer with SR & RHT."""

    def __init__(
        self,
        *,
        in_dtype,
        has_clamp: bool,
        stochastic_rounding: bool,
        rht_row: bool,
        rht_col: bool,
        rht_sign_mask: int,
        return_colwise: bool,
        swizzle_scales: bool,
    ):
        self.in_dtype = in_dtype
        self.has_clamp = has_clamp
        self.sr = stochastic_rounding
        self.rht_row = rht_row
        self.rht_col = rht_col
        self.rht_sign_mask = rht_sign_mask
        self.return_colwise = return_colwise
        self.swizzle_scales = swizzle_scales

    @cute.kernel
    def kernel(
        self,
        gate_up: cute.Tensor,
        grad_act: cute.Tensor,
        encode_scale: cute.Tensor,
        row_packed: cute.Tensor,
        row_scales: cute.Tensor,
        col_packed,
        col_scales,
        m_rows: Int32,
        inner: Int32,
        m_groups_pad: Int32,
        dgu_groups_pad: Int32,
        clamp_val: Float32,
        rng_seed: Uint32,
        rng_offset: Uint32,
    ):
        tid = cute.arch.thread_idx()[0]
        mb = Int64(cute.arch.block_idx()[0])
        ib = Int64(cute.arch.block_idx()[1])
        local_r = tid // 8
        local_g = tid % 8
        row = mb * Int64(16) + Int64(local_r)
        grp_i = ib * Int64(8) + Int64(local_g)
        i_groups = Int64(inner) >> Int64(4)
        dgu_groups = i_groups << Int64(1)
        m_groups = (Int64(m_rows) + Int64(15)) >> Int64(4)
        encode = encode_scale[0]
        pre_scale, eff_enc = _split_encode(encode)

        alloc = SmemAllocator()
        sm_dg = alloc.allocate_tensor(Float32, cute.make_layout(16 * 132), byte_alignment=16) if cutlass.const_expr(self.return_colwise) else None
        sm_du = alloc.allocate_tensor(Float32, cute.make_layout(16 * 132), byte_alignment=16) if cutlass.const_expr(self.return_colwise) else None

        dgv = cute.make_rmem_tensor((16,), Float32)
        duv = cute.make_rmem_tensor((16,), Float32)
        in_bounds = row < Int64(m_rows) and grp_i < i_groups
        if in_bounds:
            gu_off = row * (Int64(inner) << Int64(1))
            da_off = row * Int64(inner)
            col_off = grp_i * Int64(16)
            raw_g = cute.make_rmem_tensor((16,), self.in_dtype)
            raw_u = cute.make_rmem_tensor((16,), self.in_dtype)
            raw_da = cute.make_rmem_tensor((16,), self.in_dtype)
            cute.autovec_copy(cute.make_tensor((gate_up.iterator + gu_off + col_off).align(16), cute.make_layout(16)), raw_g)
            cute.autovec_copy(cute.make_tensor((gate_up.iterator + gu_off + Int64(inner) + col_off).align(16), cute.make_layout(16)), raw_u)
            cute.autovec_copy(cute.make_tensor((grad_act.iterator + da_off + col_off).align(16), cute.make_layout(16)), raw_da)
            gf = cute.make_rmem_tensor((16,), Float32)
            uf = cute.make_rmem_tensor((16,), Float32)
            daf = cute.make_rmem_tensor((16,), Float32)
            gf.store(raw_g.load().to(Float32))
            uf.store(raw_u.load().to(Float32))
            daf.store(raw_da.load().to(Float32))
            for j in cutlass.range_constexpr(16):
                dg, du = swiglu_bwd_scalar(gf[j], uf[j], daf[j], self.has_clamp, clamp_val)
                dgv[j] = dg
                duv[j] = du
        else:
            dgv.fill(0.0)
            duv.fill(0.0)

        if cutlass.const_expr(self.return_colwise):
            sm_off = local_r * 132 + local_g * 16
            cute.autovec_copy(dgv, cute.make_tensor((sm_dg.iterator + sm_off).align(16), cute.make_layout(16)))
            cute.autovec_copy(duv, cute.make_tensor((sm_du.iterator + sm_off).align(16), cute.make_layout(16)))

        if in_bounds:
            if cutlass.const_expr(self.rht_row):
                rht16_inplace(dgv, self.rht_sign_mask)
                rht16_inplace(duv, self.rht_sign_mask)
            amax_g = cute.math.abs(dgv.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0)
            scale_g, inv_g = _compute_scale_and_inv_split(amax_g, encode, eff_enc)
            qdg = _prescale_16(dgv, pre_scale)
            idx_g = row * dgu_groups + grp_i
            if cutlass.const_expr(self.sr):
                r0, r1, r2, r3 = philox4x32_7(
                    (idx_g & Int64(0xFFFFFFFF)).to(Uint32),
                    (idx_g >> Int64(32)).to(Uint32),
                    rng_offset,
                    Uint32(4),
                    rng_seed,
                    0x13579BDF,
                )
                word_g = pack_e2m1_16_sr(qdg, inv_g, r0, r1, r2, r3)
            else:
                word_g = pack_e2m1_16_rn(qdg, inv_g)
            row_packed[idx_g] = word_g
            if cutlass.const_expr(self.swizzle_scales):
                sg_idx = scale_index_f8_128x4(row, grp_i, Int64(dgu_groups_pad))
            else:
                sg_idx = idx_g
            row_scales[sg_idx] = scale_g

            amax_u = cute.math.abs(duv.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0)
            scale_u, inv_u = _compute_scale_and_inv_split(amax_u, encode, eff_enc)
            qdu = _prescale_16(duv, pre_scale)
            grp_u = i_groups + grp_i
            idx_u = row * dgu_groups + grp_u
            if cutlass.const_expr(self.sr):
                r0, r1, r2, r3 = philox4x32_7(
                    (idx_u & Int64(0xFFFFFFFF)).to(Uint32),
                    (idx_u >> Int64(32)).to(Uint32),
                    rng_offset,
                    Uint32(4),
                    rng_seed,
                    0x13579BDF,
                )
                word_u = pack_e2m1_16_sr(qdu, inv_u, r0, r1, r2, r3)
            else:
                word_u = pack_e2m1_16_rn(qdu, inv_u)
            row_packed[idx_u] = word_u
            if cutlass.const_expr(self.swizzle_scales):
                su_idx = scale_index_f8_128x4(row, grp_u, Int64(dgu_groups_pad))
            else:
                su_idx = idx_u
            row_scales[su_idx] = scale_u

        if cutlass.const_expr(self.return_colwise):
            cute.arch.sync_threads()
            col = ib * Int64(128) + Int64(tid)
            if col < Int64(inner):
                cg = cute.make_rmem_tensor((16,), Float32)
                cu = cute.make_rmem_tensor((16,), Float32)
                for j in cutlass.range_constexpr(16):
                    cg[j] = sm_dg[j * 132 + tid]
                    cu[j] = sm_du[j * 132 + tid]
                if cutlass.const_expr(self.rht_col):
                    rht16_inplace(cg, self.rht_sign_mask)
                    rht16_inplace(cu, self.rht_sign_mask)
                amax_cg = cute.math.abs(cg.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0)
                scale_cg, inv_cg = _compute_scale_and_inv_split(amax_cg, encode, eff_enc)
                qcg = _prescale_16(cg, pre_scale)
                out_cg = col * m_groups + mb
                if cutlass.const_expr(self.sr):
                    r0, r1, r2, r3 = philox4x32_7(
                        (out_cg & Int64(0xFFFFFFFF)).to(Uint32),
                        (out_cg >> Int64(32)).to(Uint32),
                        rng_offset,
                        Uint32(5),
                        rng_seed,
                        0x2468ACE0,
                    )
                    word_cg = pack_e2m1_16_sr(qcg, inv_cg, r0, r1, r2, r3)
                else:
                    word_cg = pack_e2m1_16_rn(qcg, inv_cg)
                col_packed[out_cg] = word_cg
                if cutlass.const_expr(self.swizzle_scales):
                    scg_idx = scale_index_f8_128x4(col, mb, Int64(m_groups_pad))
                else:
                    scg_idx = out_cg
                col_scales[scg_idx] = scale_cg

                col_u = Int64(inner) + col
                amax_cu = cute.math.abs(cu.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0)
                scale_cu, inv_cu = _compute_scale_and_inv_split(amax_cu, encode, eff_enc)
                qcu = _prescale_16(cu, pre_scale)
                out_cu = col_u * m_groups + mb
                if cutlass.const_expr(self.sr):
                    r0, r1, r2, r3 = philox4x32_7(
                        (out_cu & Int64(0xFFFFFFFF)).to(Uint32),
                        (out_cu >> Int64(32)).to(Uint32),
                        rng_offset,
                        Uint32(5),
                        rng_seed,
                        0x2468ACE0,
                    )
                    word_cu = pack_e2m1_16_sr(qcu, inv_cu, r0, r1, r2, r3)
                else:
                    word_cu = pack_e2m1_16_rn(qcu, inv_cu)
                col_packed[out_cu] = word_cu
                if cutlass.const_expr(self.swizzle_scales):
                    scu_idx = scale_index_f8_128x4(col_u, mb, Int64(m_groups_pad))
                else:
                    scu_idx = out_cu
                col_scales[scu_idx] = scale_cu

    kernel.set_name_prefix("cudnn")

    @cute.jit
    def __call__(
        self,
        gate_up: cute.Tensor,
        grad_act: cute.Tensor,
        encode_scale: cute.Tensor,
        row_packed: cute.Tensor,
        row_scales: cute.Tensor,
        col_packed,
        col_scales,
        m_rows: Int32,
        inner: Int32,
        m_groups_pad: Int32,
        dgu_groups_pad: Int32,
        clamp_val: Float32,
        rng_seed: Uint32,
        rng_offset: Uint32,
        grid_x: Int32,
        grid_y: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            gate_up,
            grad_act,
            encode_scale,
            row_packed,
            row_scales,
            col_packed,
            col_scales,
            m_rows,
            inner,
            m_groups_pad,
            dgu_groups_pad,
            clamp_val,
            rng_seed,
            rng_offset,
        ).launch(grid=(grid_x, grid_y, 1), block=(128, 1, 1), stream=stream)


_FUSED_CACHE_SYMBOL = "nvfp4_training_fused"
# Cache immutable (cache_key, kernel_op, fake_args) specs so repeat calls skip
# rebuilding symbolic CuTe fake tensors before delegating to compile_cached(),
# which remains the single source of truth for per-device memoization and stats.
_SPEC_CACHE: dict[tuple, tuple[str, object, tuple]] = {}


def _dtype_tag(torch_dtype) -> str:
    return str(torch_dtype).rsplit(".", 1)[-1]


def _compile_options(arch: tuple[int, int] | None) -> str:
    if arch is not None:
        return f"--enable-tvm-ffi --gpu-arch=sm_{arch[0]}{arch[1]}a"
    return "--enable-tvm-ffi"


def compile_rmsnorm_rht_nvfp4(
    *,
    torch_dtype,
    rht: bool,
    rht_sign_mask: int,
    stochastic_rounding: bool,
    swizzle_scales: bool,
    has_residual: bool = False,
    return_rstd: bool = False,
    use_env_stream: bool = False,
    arch: tuple[int, int] | None = None,
):
    sign_key = rht_sign_mask if rht else 0
    spec_key = ("rmsnorm_rht", torch_dtype, rht, sign_key, stochastic_rounding, swizzle_scales, has_residual, return_rstd, use_env_stream, arch)
    spec = _SPEC_CACHE.get(spec_key)
    if spec is None:
        cache_key = (
            f"rmsnorm_rht_v3_{_dtype_tag(torch_dtype)}_r{int(rht)}_m{sign_key:x}_sr{int(stochastic_rounding)}"
            f"_sw{int(swizzle_scales)}_res{int(has_residual)}_rstd{int(return_rstd)}_env{int(use_env_stream)}_a{arch}"
        )
        in_dtype = _cutlass_in_dtype(torch_dtype)
        sym_x = cute.sym_int64(divisibility=16)
        sym_k = cute.sym_int64(divisibility=16)
        sym_p = cute.sym_int64()
        sym_s = cute.sym_int64()
        sym_m = cute.sym_int64()
        op = _RmsNormRhtNvfp4QuantKernel(
            in_dtype=in_dtype,
            rht=rht,
            rht_sign_mask=sign_key,
            stochastic_rounding=stochastic_rounding,
            swizzle_scales=swizzle_scales,
            has_residual=has_residual,
            return_rstd=return_rstd,
        )
        fake_args = (
            _flat_fake(in_dtype, sym_x, align=16),
            _flat_fake(in_dtype, sym_k, align=16),
            _flat_fake(Float32, 1, align=4),
            _flat_fake(Int64, sym_p, align=8),
            _flat_fake(cutlass.Float8E4M3FN, sym_s, align=1),
            _flat_fake(in_dtype, sym_x, align=16) if has_residual else None,
            _flat_fake(in_dtype, sym_x, align=16) if has_residual else None,
            _flat_fake(Float32, sym_m, align=4) if return_rstd else None,
            Int32(0),
            Int32(0),
            Int32(0),
            Float32(1e-5),
            Uint32(0),
            Uint32(0),
            Int32(0),
            make_fake_stream(use_tvm_ffi_env_stream=use_env_stream),
        )
        spec = (cache_key, op, fake_args)
        _SPEC_CACHE[spec_key] = spec
    cache_key, op, fake_args = spec
    return compile_cached(op, *fake_args, cache_key=cache_key, symbol=_FUSED_CACHE_SYMBOL, options=_compile_options(arch))


def compile_rmsnorm_dual_nvfp4(
    *,
    torch_dtype,
    rht_row: bool,
    rht_col: bool,
    rht_sign_mask: int,
    stochastic_rounding: bool,
    swizzle_scales: bool,
    has_residual: bool = False,
    use_env_stream: bool = False,
    arch: tuple[int, int] | None = None,
):
    sign_key = rht_sign_mask if (rht_row or rht_col) else 0
    spec_key = ("rmsnorm_dual", torch_dtype, rht_row, rht_col, sign_key, stochastic_rounding, swizzle_scales, has_residual, use_env_stream, arch)
    spec = _SPEC_CACHE.get(spec_key)
    if spec is None:
        cache_key = (
            f"rmsnorm_dual_v3_{_dtype_tag(torch_dtype)}_rr{int(rht_row)}_rc{int(rht_col)}_m{sign_key:x}"
            f"_sr{int(stochastic_rounding)}_sw{int(swizzle_scales)}_res{int(has_residual)}_env{int(use_env_stream)}_a{arch}"
        )
        in_dtype = _cutlass_in_dtype(torch_dtype)
        sym_x = cute.sym_int64(divisibility=16)
        sym_k = cute.sym_int64(divisibility=16)
        sym_rp = cute.sym_int64()
        sym_rs = cute.sym_int64()
        sym_cp = cute.sym_int64()
        sym_cs = cute.sym_int64()
        sym_m = cute.sym_int64()
        op = _RmsNormDualNvfp4QuantKernel(
            in_dtype=in_dtype,
            rht_row=rht_row,
            rht_col=rht_col,
            rht_sign_mask=sign_key,
            stochastic_rounding=stochastic_rounding,
            swizzle_scales=swizzle_scales,
            has_residual=has_residual,
        )
        fake_args = (
            _flat_fake(in_dtype, sym_x, align=16),
            _flat_fake(in_dtype, sym_k, align=16),
            _flat_fake(Float32, 1, align=4),
            _flat_fake(Int64, sym_rp, align=8),
            _flat_fake(cutlass.Float8E4M3FN, sym_rs, align=1),
            _flat_fake(Int64, sym_cp, align=8),
            _flat_fake(cutlass.Float8E4M3FN, sym_cs, align=1),
            _flat_fake(in_dtype, sym_x, align=16) if has_residual else None,
            _flat_fake(in_dtype, sym_x, align=16) if has_residual else None,
            _flat_fake(Float32, sym_m, align=4),
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(0),
            Float32(1e-5),
            Uint32(0),
            Uint32(0),
            Int32(0),
            Int32(0),
            Int32(0),
            make_fake_stream(use_tvm_ffi_env_stream=use_env_stream),
        )
        spec = (cache_key, op, fake_args)
        _SPEC_CACHE[spec_key] = spec
    cache_key, op, fake_args = spec
    return compile_cached(op, *fake_args, cache_key=cache_key, symbol=_FUSED_CACHE_SYMBOL, options=_compile_options(arch))


def compile_fused_adamw_weight_2d(
    *,
    grad_torch_dtype,
    return_transpose: bool,
    swizzle_w_scales: bool,
    swizzle_wt_scales: bool,
    gate_up_interleave: bool,
    collect_amax: bool,
    has_step_factors: bool = False,
    use_env_stream: bool = False,
    arch: tuple[int, int] | None = None,
):
    eff_swz_wt = swizzle_wt_scales if return_transpose else False
    spec_key = (
        "adamw_w2d",
        grad_torch_dtype,
        return_transpose,
        swizzle_w_scales,
        eff_swz_wt,
        gate_up_interleave,
        collect_amax,
        has_step_factors,
        use_env_stream,
        arch,
    )
    spec = _SPEC_CACHE.get(spec_key)
    if spec is None:
        cache_key = (
            f"adamw_w2d_v3_{_dtype_tag(grad_torch_dtype)}_tr{int(return_transpose)}_sww{int(swizzle_w_scales)}"
            f"_swwt{int(eff_swz_wt)}_gui{int(gate_up_interleave)}_am{int(collect_amax)}"
            f"_sf{int(has_step_factors)}_env{int(use_env_stream)}_a{arch}"
        )
        grad_dtype = _cutlass_in_dtype(grad_torch_dtype)
        sym_w = cute.sym_int64(divisibility=16)
        sym_wp = cute.sym_int64()
        sym_ws = cute.sym_int64()
        sym_wtp = cute.sym_int64()
        sym_wts = cute.sym_int64()
        op = _FusedAdamWNvfp4Weight2DKernel(
            grad_dtype=grad_dtype,
            return_transpose=return_transpose,
            swizzle_w_scales=swizzle_w_scales,
            swizzle_wt_scales=eff_swz_wt,
            gate_up_interleave=gate_up_interleave,
            collect_amax=collect_amax,
            has_step_factors=has_step_factors,
        )
        fake_args = (
            _flat_fake(Float32, sym_w, align=16),
            _flat_fake(grad_dtype, sym_w, align=16 if grad_dtype == Float32 else 8),
            _flat_fake(Float32, sym_w, align=16),
            _flat_fake(Float32, sym_w, align=16),
            _flat_fake(Float32, 1, align=4),
            _flat_fake(Int64, sym_wp, align=8),
            _flat_fake(cutlass.Float8E4M3FN, sym_ws, align=1),
            _flat_fake(Int64, sym_wtp, align=8) if return_transpose else None,
            _flat_fake(cutlass.Float8E4M3FN, sym_wts, align=1) if return_transpose else None,
            _flat_fake(Float32, 1, align=4) if collect_amax else None,
            _flat_fake(Float32, 2, align=4) if has_step_factors else None,
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(0),
            Int64(0),
            Int64(0),
            Float32(0.9),
            Float32(0.1),
            Float32(0.999),
            Float32(0.001),
            Float32(1e-4),
            Float32(1.0),
            Float32(1.0),
            Float32(1e-8),
            Float32(1.0),
            Int32(0),
            Int32(0),
            Int32(0),
            make_fake_stream(use_tvm_ffi_env_stream=use_env_stream),
        )
        spec = (cache_key, op, fake_args)
        _SPEC_CACHE[spec_key] = spec
    cache_key, op, fake_args = spec
    return compile_cached(op, *fake_args, cache_key=cache_key, symbol=_FUSED_CACHE_SYMBOL, options=_compile_options(arch))


def compile_swiglu_nvfp4(
    *,
    torch_dtype,
    has_clamp: bool,
    rht_row: bool,
    rht_col: bool,
    rht_sign_mask: int,
    return_colwise: bool,
    swizzle_scales: bool,
    use_env_stream: bool = False,
    arch: tuple[int, int] | None = None,
):
    eff_rht_col = rht_col if return_colwise else False
    sign_key = rht_sign_mask if (rht_row or eff_rht_col) else 0
    spec_key = ("swiglu_fwd", torch_dtype, has_clamp, rht_row, eff_rht_col, sign_key, return_colwise, swizzle_scales, use_env_stream, arch)
    spec = _SPEC_CACHE.get(spec_key)
    if spec is None:
        cache_key = (
            f"swiglu_fwd_v3_{_dtype_tag(torch_dtype)}_cl{int(has_clamp)}_rr{int(rht_row)}_rc{int(eff_rht_col)}"
            f"_m{sign_key:x}_col{int(return_colwise)}_sw{int(swizzle_scales)}_env{int(use_env_stream)}_a{arch}"
        )
        in_dtype = _cutlass_in_dtype(torch_dtype)
        sym_x = cute.sym_int64(divisibility=16)
        sym_rp = cute.sym_int64()
        sym_rs = cute.sym_int64()
        sym_cp = cute.sym_int64()
        sym_cs = cute.sym_int64()
        op = _SwiGLUNvfp4QuantKernel(
            in_dtype=in_dtype,
            has_clamp=has_clamp,
            rht_row=rht_row,
            rht_col=eff_rht_col,
            rht_sign_mask=sign_key,
            return_colwise=return_colwise,
            swizzle_scales=swizzle_scales,
        )
        fake_args = (
            _flat_fake(in_dtype, sym_x, align=16),
            _flat_fake(Float32, 1, align=4),
            _flat_fake(Int64, sym_rp, align=8),
            _flat_fake(cutlass.Float8E4M3FN, sym_rs, align=1),
            _flat_fake(Int64, sym_cp, align=8) if return_colwise else None,
            _flat_fake(cutlass.Float8E4M3FN, sym_cs, align=1) if return_colwise else None,
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(0),
            Float32(0.0),
            Int32(0),
            Int32(0),
            make_fake_stream(use_tvm_ffi_env_stream=use_env_stream),
        )
        spec = (cache_key, op, fake_args)
        _SPEC_CACHE[spec_key] = spec
    cache_key, op, fake_args = spec
    return compile_cached(op, *fake_args, cache_key=cache_key, symbol=_FUSED_CACHE_SYMBOL, options=_compile_options(arch))


def compile_swiglu_bwd_nvfp4(
    *,
    torch_dtype,
    has_clamp: bool,
    stochastic_rounding: bool,
    rht_row: bool,
    rht_col: bool,
    rht_sign_mask: int,
    return_colwise: bool,
    swizzle_scales: bool,
    use_env_stream: bool = False,
    arch: tuple[int, int] | None = None,
):
    eff_rht_col = rht_col if return_colwise else False
    sign_key = rht_sign_mask if (rht_row or eff_rht_col) else 0
    spec_key = (
        "swiglu_bwd",
        torch_dtype,
        has_clamp,
        stochastic_rounding,
        rht_row,
        eff_rht_col,
        sign_key,
        return_colwise,
        swizzle_scales,
        use_env_stream,
        arch,
    )
    spec = _SPEC_CACHE.get(spec_key)
    if spec is None:
        cache_key = (
            f"swiglu_bwd_v3_{_dtype_tag(torch_dtype)}_cl{int(has_clamp)}_sr{int(stochastic_rounding)}"
            f"_rr{int(rht_row)}_rc{int(eff_rht_col)}_m{sign_key:x}_col{int(return_colwise)}_sw{int(swizzle_scales)}"
            f"_env{int(use_env_stream)}_a{arch}"
        )
        in_dtype = _cutlass_in_dtype(torch_dtype)
        sym_gu = cute.sym_int64(divisibility=16)
        sym_da = cute.sym_int64(divisibility=16)
        sym_rp = cute.sym_int64()
        sym_rs = cute.sym_int64()
        sym_cp = cute.sym_int64()
        sym_cs = cute.sym_int64()
        op = _SwiGLUBwdNvfp4QuantKernel(
            in_dtype=in_dtype,
            has_clamp=has_clamp,
            stochastic_rounding=stochastic_rounding,
            rht_row=rht_row,
            rht_col=eff_rht_col,
            rht_sign_mask=sign_key,
            return_colwise=return_colwise,
            swizzle_scales=swizzle_scales,
        )
        fake_args = (
            _flat_fake(in_dtype, sym_gu, align=16),
            _flat_fake(in_dtype, sym_da, align=16),
            _flat_fake(Float32, 1, align=4),
            _flat_fake(Int64, sym_rp, align=8),
            _flat_fake(cutlass.Float8E4M3FN, sym_rs, align=1),
            _flat_fake(Int64, sym_cp, align=8) if return_colwise else None,
            _flat_fake(cutlass.Float8E4M3FN, sym_cs, align=1) if return_colwise else None,
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(0),
            Float32(0.0),
            Uint32(0),
            Uint32(0),
            Int32(0),
            Int32(0),
            make_fake_stream(use_tvm_ffi_env_stream=use_env_stream),
        )
        spec = (cache_key, op, fake_args)
        _SPEC_CACHE[spec_key] = spec
    cache_key, op, fake_args = spec
    return compile_cached(op, *fake_args, cache_key=cache_key, symbol=_FUSED_CACHE_SYMBOL, options=_compile_options(arch))
