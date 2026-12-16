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
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_fake_stream
from cutlass.cutlass_dsl import Float32, Float64, Int32, Int64, Uint8, Uint32, dsl_user_op

from cudnn._cutlass_compat import SmemAllocator
from cudnn.frost import compiled_cache as _cc
from cudnn.frost.compiled_cache import compile_cached, positional_entry

from .kernels import _compute_scale_and_inv_split, _cutlass_in_dtype, _flat_fake, _split_encode
from .primitives import (
    NVFP4_INVERSE_SPLIT,
    atomic_max_u32_addr,
    pack_e2m1_16_rn,
    pack_e2m1_16_sr,
    philox4x32_7,
    redux_max_u32,
    rht16_inplace,
    scale_index_f8_128x4,
    st_global_u32,
    swiglu_bwd_scalar,
    swiglu_fwd_scalar,
)


@dsl_user_op
def _device_trap(*, loc=None, ip=None) -> None:
    """Trigger an asynchronous device trap on invalid runtime tensor arguments (e.g. step < 1)."""
    llvm.inline_asm(
        None,
        [],
        "trap;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _pow_f64_i64(base: Float64, exp: Int64) -> Float64:
    """Exact IEEE-754 FP64 binary exponentiation base**exp for exp >= 1."""
    res = Float64(1.0)
    b = base
    e = exp
    while e > Int64(0):
        if (e & Int64(1)) != Int64(0):
            res = res * b
        b = b * b
        e = e >> Int64(1)
    return res


@cute.jit
def _maybe_prescale_16_inplace(vals, encode: Float32, pre_scale: Float32):
    """Avoid 8x FMUL2 + temp rmem copy on the 99.9999% normal-scale path."""
    if encode > Float32(NVFP4_INVERSE_SPLIT):
        for i in cutlass.range_constexpr(0, 16, 2):
            v0, v1 = cute.arch.mul_packed_f32x2((vals[i], vals[i + 1]), (pre_scale, pre_scale), rnd="rn", ftz=False)
            vals[i] = v0
            vals[i + 1] = v1


@cute.jit
def _pack_quad_u8(val_u8: Uint32) -> Uint32:
    """Pack 4 consecutive warp lanes' low bytes into one Uint32 on lane (tid & 3) == 0."""
    b1 = cute.arch.shuffle_sync_bfly(val_u8, offset=1, mask=-1, mask_and_clamp=31)
    b2 = cute.arch.shuffle_sync_bfly(val_u8, offset=2, mask=-1, mask_and_clamp=31)
    b3 = cute.arch.shuffle_sync_bfly(b1, offset=2, mask=-1, mask_and_clamp=31)
    return val_u8 | (b1 << Uint32(8)) | (b2 << Uint32(16)) | (b3 << Uint32(24))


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
        has_encode_scale: bool = True,
    ):
        self.in_dtype = in_dtype
        self.rht = rht
        self.rht_sign_mask = rht_sign_mask
        self.sr = stochastic_rounding
        self.swizzle_scales = swizzle_scales
        self.has_residual = has_residual
        self.return_rstd = return_rstd
        self.has_encode_scale = has_encode_scale

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        encode_scale: cute.Tensor,
        decode_scale: cute.Tensor,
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
        bid = cute.arch.block_idx()[0]
        row = Int64(bid)
        k_groups = Int64(k_cols) >> Int64(4)
        k_gp64 = Int64(k_groups_pad)
        if cutlass.const_expr(self.has_encode_scale):
            encode = encode_scale[0]
            if bid == 0 and tid == 0:
                decode_scale[0] = Float32(1.0) / encode
        else:
            encode = Float32(1.0)
            if bid == 0 and tid == 0:
                encode_scale[0] = Float32(1.0)
                decode_scale[0] = Float32(1.0)
        pre_scale, eff_enc = _split_encode(encode)
        inv_k = Float32(1.0) / k_cols.to(Float32)
        cache_in_smem = k_cols <= Int32(self.SMEM_CAP)

        alloc = SmemAllocator()
        sm_sum = alloc.allocate_tensor(Float32, cute.make_layout(self.WARPS), byte_alignment=16)
        sm_x = alloc.allocate_tensor(self.in_dtype, cute.make_layout(self.SMEM_CAP), byte_alignment=16)

        while row < Int64(m_rows):
            sq0 = Float32(0.0)
            sq1 = Float32(0.0)
            sq2 = Float32(0.0)
            sq3 = Float32(0.0)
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
                for j in cutlass.range_constexpr(0, 16, 4):
                    sq0 = sq0 + vals[j] * vals[j]
                    sq1 = sq1 + vals[j + 1] * vals[j + 1]
                    sq2 = sq2 + vals[j + 2] * vals[j + 2]
                    sq3 = sq3 + vals[j + 3] * vals[j + 3]
                g += Int64(self.THREADS)

            sq = cute.arch.warp_reduction_sum((sq0 + sq1) + (sq2 + sq3))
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
                _maybe_prescale_16_inplace(vals, encode, pre_scale)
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
                    word = pack_e2m1_16_sr(vals, inv, r0, r1, r2, r3)
                else:
                    word = pack_e2m1_16_rn(vals, inv)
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
        decode_scale: cute.Tensor,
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
            decode_scale,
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
    """Two-stage fused RMSNorm (+ residual) -> rowwise + colwise NVFP4 quantizer (0-conflict XOR SMEM, 4B scale stores)."""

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
        has_residual: bool = False,
        has_encode_scale: bool = True,
    ):
        self.in_dtype = in_dtype
        self.rht_row = rht_row
        self.rht_col = rht_col
        self.rht_sign_mask = rht_sign_mask
        self.sr = stochastic_rounding
        self.swizzle_scales = swizzle_scales
        self.has_residual = has_residual
        self.has_encode_scale = has_encode_scale

    @cute.kernel
    def rstd_kernel(
        self,
        x: cute.Tensor,
        residual,
        out_residual,
        encode_scale: cute.Tensor,
        decode_scale: cute.Tensor,
        rstd_out: cute.Tensor,
        m_rows: Int32,
        k_cols: Int32,
        eps: Float32,
    ):
        tid = cute.arch.thread_idx()[0]
        lane = tid & 31
        warp = tid >> 5
        bid = cute.arch.block_idx()[0]
        if bid == 0 and tid == 0:
            if cutlass.const_expr(self.has_encode_scale):
                decode_scale[0] = Float32(1.0) / encode_scale[0]
            else:
                encode_scale[0] = Float32(1.0)
                decode_scale[0] = Float32(1.0)
        row = Int64(bid)
        k_groups = Int64(k_cols) >> Int64(4)
        inv_k = Float32(1.0) / k_cols.to(Float32)
        sm_sum = SmemAllocator().allocate_tensor(Float32, cute.make_layout(self.WARPS), byte_alignment=16)

        while row < Int64(m_rows):
            sq0 = Float32(0.0)
            sq1 = Float32(0.0)
            sq2 = Float32(0.0)
            sq3 = Float32(0.0)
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
                for j in cutlass.range_constexpr(0, 16, 4):
                    sq0 = sq0 + vals[j] * vals[j]
                    sq1 = sq1 + vals[j + 1] * vals[j + 1]
                    sq2 = sq2 + vals[j + 2] * vals[j + 2]
                    sq3 = sq3 + vals[j + 3] * vals[j + 3]
                g += Int64(self.THREADS)

            sq = cute.arch.warp_reduction_sum((sq0 + sq1) + (sq2 + sq3))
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
        encode = encode_scale[0] if cutlass.const_expr(self.has_encode_scale) else Float32(1.0)
        pre_scale, eff_enc = _split_encode(encode)

        # Zero-bank-conflict 64x64 FP32 tile (16 KB): c4_p = c4 ^ (c4>>3) ^ ((r&1)<<1) ^ (((r>>4)&3)<<1)
        sm = SmemAllocator().allocate_tensor(Float32, cute.make_layout(64 * 64), byte_alignment=16)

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

        r_swz = ((local_r & 1) << 1) ^ (((local_r >> 4) & 3) << 1)
        for q in cutlass.range_constexpr(4):
            c4 = local_g * 4 + q
            c4_p = c4 ^ (c4 >> 3) ^ r_swz
            cute.autovec_copy(
                cute.make_tensor(vals.iterator + q * 4, cute.make_layout(4)),
                cute.make_tensor((sm.iterator + (local_r * 16 + c4_p) * 4).align(16), cute.make_layout(4)),
            )

        sb_r = Uint32(0)
        if in_bounds:
            if cutlass.const_expr(self.rht_row):
                rht16_inplace(vals, self.rht_sign_mask)
            amax_r = cute.math.abs(vals.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0)
            scale_r, inv_r = _compute_scale_and_inv_split(amax_r, encode, eff_enc)
            _maybe_prescale_16_inplace(vals, encode, pre_scale)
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
                word_r = pack_e2m1_16_sr(vals, inv_r, r0_rng, r1_rng, r2_rng, r3_rng)
            else:
                word_r = pack_e2m1_16_rn(vals, inv_r)
            row_packed[gid] = word_r
            if cutlass.const_expr(self.swizzle_scales):
                sb_r = scale_r.bitcast(Uint8).to(Uint32)
            else:
                row_scales[gid] = scale_r
        if cutlass.const_expr(self.swizzle_scales):
            packed_sr = _pack_quad_u8(sb_r)
            if local_g == 0 and row < Int64(m_rows) and g < k_groups:
                st_global_u32(row_scales.iterator.toint() + scale_index_f8_128x4(row, g, Int64(k_groups_pad)), packed_sr)
        cute.arch.sync_threads()

        local_c = tid // 4
        local_rg = tid % 4
        col = kb * Int64(64) + Int64(local_c)
        grp_m = mb64 * Int64(4) + Int64(local_rg)
        c_in_bounds = col < Int64(k_cols) and grp_m < m_groups
        sb_c = Uint32(0)
        if c_in_bounds:
            cvals = cute.make_rmem_tensor((16,), Float32)
            r0_sm = local_rg * 16
            c4_c = local_c >> 2
            e4_c = local_c & 3
            c4_even = c4_c ^ (c4_c >> 3) ^ (local_rg << 1)
            c4_odd = c4_even ^ 2
            off_even = c4_even * 4 + e4_c
            off_odd = c4_odd * 4 + e4_c
            for j in cutlass.range_constexpr(0, 16, 2):
                cvals[j] = sm[(r0_sm + j) * 64 + off_even]
                cvals[j + 1] = sm[(r0_sm + j + 1) * 64 + off_odd]
            if cutlass.const_expr(self.rht_col):
                rht16_inplace(cvals, self.rht_sign_mask)
            amax_c = cute.math.abs(cvals.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0)
            scale_c, inv_c = _compute_scale_and_inv_split(amax_c, encode, eff_enc)
            _maybe_prescale_16_inplace(cvals, encode, pre_scale)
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
                word_c = pack_e2m1_16_sr(cvals, inv_c, r0_rng, r1_rng, r2_rng, r3_rng)
            else:
                word_c = pack_e2m1_16_rn(cvals, inv_c)
            col_packed[out_c_idx] = word_c
            if cutlass.const_expr(self.swizzle_scales):
                sb_c = scale_c.bitcast(Uint8).to(Uint32)
            else:
                col_scales[out_c_idx] = scale_c
        if cutlass.const_expr(self.swizzle_scales):
            packed_sc = _pack_quad_u8(sb_c)
            if local_rg == 0 and col < Int64(k_cols) and grp_m < m_groups:
                st_global_u32(col_scales.iterator.toint() + scale_index_f8_128x4(col, grp_m, Int64(m_groups_pad)), packed_sc)

    tile_kernel.set_name_prefix("cudnn")

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        encode_scale: cute.Tensor,
        decode_scale: cute.Tensor,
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
        self.rstd_kernel(x, residual, out_residual, encode_scale, decode_scale, rstd_buf, m_rows, k_cols, eps).launch(
            grid=(rstd_grid, 1, 1), block=(self.THREADS, 1, 1), stream=stream
        )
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
        step_mode: str = "scalar",
    ):
        self.grad_dtype = grad_dtype
        self.return_transpose = return_transpose
        self.swizzle_w_scales = swizzle_w_scales
        self.swizzle_wt_scales = swizzle_wt_scales
        self.gate_up_interleave = gate_up_interleave
        self.collect_amax = collect_amax
        self.step_mode = step_mode  # "scalar" | "i64" | "i32" | "factors"

    @cute.kernel
    def kernel(
        self,
        w: cute.Tensor,
        grad: cute.Tensor,
        exp_avg: cute.Tensor,
        exp_avg_sq: cute.Tensor,
        encode_scale: cute.Tensor,
        decode_scale: cute.Tensor,
        w_packed: cute.Tensor,
        w_scales: cute.Tensor,
        wt_packed,
        wt_scales,
        out_amax,
        step_buf,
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
        lr_f64: Float64,
        beta1_f64: Float64,
        beta2_f64: Float64,
    ):
        tid = cute.arch.thread_idx()[0]
        nb = cute.arch.block_idx()[0]
        kb = cute.arch.block_idx()[1]
        ex = Int64(cute.arch.block_idx()[2])

        alloc = SmemAllocator()
        # Zero-bank-conflict 64x64 FP32 tile (16 KB)
        sm = alloc.allocate_tensor(Float32, cute.make_layout(64 * 64), byte_alignment=16)
        sm_amax = alloc.allocate_tensor(Float32, cute.make_layout(16 * 17), byte_alignment=16)
        sm_scale = alloc.allocate_tensor(cutlass.Float8E4M3FN, cute.make_layout(16), byte_alignment=16)
        sm_inv = alloc.allocate_tensor(Float32, cute.make_layout(16), byte_alignment=16)
        sm_step = alloc.allocate_tensor(Float32, cute.make_layout(2), byte_alignment=16) if cutlass.const_expr(self.step_mode in ("i64", "i32")) else None

        encode = encode_scale[0]
        if nb == 0 and kb == 0 and ex == Int64(0) and tid == 0:
            decode_scale[0] = Float32(1.0) / encode
        pre_scale, eff_enc = _split_encode(encode)

        if cutlass.const_expr(self.step_mode in ("i64", "i32")):
            if tid == 0:
                s_val = step_buf[0].to(Int64)
                if s_val < Int64(1):
                    _device_trap()
                bc1 = Float64(1.0) - _pow_f64_i64(beta1_f64, s_val) if beta1_f64 > Float64(0.0) else Float64(1.0)
                bc2 = Float64(1.0) - _pow_f64_i64(beta2_f64, s_val) if beta2_f64 > Float64(0.0) else Float64(1.0)
                sm_step[0] = (lr_f64 / bc1).to(Float32)
                sm_step[1] = (Float64(1.0) / bc2).to(Float32)
            cute.arch.sync_threads()
            eff_step_size = sm_step[0]
            eff_bc2_inv = sm_step[1]
        elif cutlass.const_expr(self.step_mode == "factors"):
            eff_step_size = step_buf[0]
            eff_bc2_inv = step_buf[1]
        else:
            eff_step_size = step_size
            eff_bc2_inv = bc2_inv

        k_groups = Int64(k_cols) >> Int64(4)
        n_groups = Int64(n_rows) >> Int64(4)

        row_in_16 = tid // 16
        col4 = tid % 16
        col4_base = col4 ^ (col4 >> 3) ^ ((row_in_16 & 1) << 1)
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
            c4_p = col4_base ^ (blk_r << 1)
            cute.autovec_copy(w4, cute.make_tensor((sm.iterator + (lr * 16 + c4_p) * 4).align(16), cute.make_layout(4)))
            a4 = cute.math.max(a4, cute.arch.shuffle_sync_bfly(a4, offset=1, mask=-1, mask_and_clamp=31))
            a4 = cute.math.max(a4, cute.arch.shuffle_sync_bfly(a4, offset=2, mask=-1, mask_and_clamp=31))
            if (col4 & 3) == 0:
                sm_amax[row_in_16 * 17 + (blk_r * 4 + (col4 >> 2))] = a4
        cute.arch.sync_threads()

        if tid < 32:
            block_amax = Float32(0.0)
            if tid < 16:
                block_amax = sm_amax[tid]
                for r_idx in cutlass.range_constexpr(1, 16):
                    block_amax = cute.math.max(block_amax, sm_amax[r_idx * 17 + tid])
                s2d, inv2d = _compute_scale_and_inv_split(block_amax, encode, eff_enc)
                sm_scale[tid] = s2d
                sm_inv[tid] = inv2d
            if cutlass.const_expr(self.collect_amax):
                cta_amax_u32 = redux_max_u32(block_amax.bitcast(Uint32))
                if tid == 0:
                    atomic_max_u32_addr(out_amax.iterator.toint(), cta_amax_u32)
        cute.arch.sync_threads()

        local_r = tid // 4
        local_g = tid % 4
        row = Int64(nb) * Int64(64) + Int64(local_r)
        grp_k = Int64(kb) * Int64(4) + Int64(local_g)
        r_swz = ((local_r & 1) << 1) ^ (((local_r >> 4) & 3) << 1)
        if cutlass.const_expr(self.gate_up_interleave):
            half_n = Int64(n_rows) >> Int64(1)
            g_or_u = Int64(1) if row >= half_n else Int64(0)
            r_in_half = row - half_n if row >= half_n else row
            dst_row = (((r_in_half >> Int64(4)) << Int64(1)) + g_or_u) * Int64(16) + (r_in_half & Int64(15))
        else:
            dst_row = row

        w_in_bounds = row < Int64(n_rows) and grp_k < k_groups
        sb_w = Uint32(0)
        if w_in_bounds:
            blk_id = (local_r // 16) * 4 + local_g
            scale_2d = sm_scale[blk_id]
            inv_2d = sm_inv[blk_id]
            vals = cute.make_rmem_tensor((16,), Float32)
            for q in cutlass.range_constexpr(4):
                c4 = local_g * 4 + q
                c4_p = c4 ^ (c4 >> 3) ^ r_swz
                cute.autovec_copy(
                    cute.make_tensor((sm.iterator + (local_r * 16 + c4_p) * 4).align(16), cute.make_layout(4)),
                    cute.make_tensor(vals.iterator + q * 4, cute.make_layout(4)),
                )
            _maybe_prescale_16_inplace(vals, encode, pre_scale)
            word_w = pack_e2m1_16_rn(vals, inv_2d)
            out_w_idx = (ex * Int64(n_rows) + dst_row) * k_groups + grp_k
            w_packed[out_w_idx] = word_w
            if cutlass.const_expr(self.swizzle_w_scales):
                sb_w = scale_2d.bitcast(Uint8).to(Uint32)
            else:
                w_scales[out_w_idx] = scale_2d
        if cutlass.const_expr(self.swizzle_w_scales):
            w_sf_base = w_scales.iterator.toint()
            if (w_sf_base & Int64(3)) == Int64(0):
                packed_sw = _pack_quad_u8(sb_w)
                if local_g == 0 and row < Int64(n_rows) and grp_k < k_groups:
                    sw_idx = ex * w_sf_stride_e + scale_index_f8_128x4(dst_row, grp_k, Int64(k_groups_pad))
                    st_global_u32(w_sf_base + sw_idx, packed_sw)
            elif w_in_bounds:
                sw_idx = ex * w_sf_stride_e + scale_index_f8_128x4(dst_row, grp_k, Int64(k_groups_pad))
                w_scales[sw_idx] = sb_w.to(Uint8).bitcast(cutlass.Float8E4M3FN)

        if cutlass.const_expr(self.return_transpose):
            local_c = tid // 4
            local_rg = tid % 4
            col = Int64(kb) * Int64(64) + Int64(local_c)
            grp_n = Int64(nb) * Int64(4) + Int64(local_rg)
            wt_in_bounds = col < Int64(k_cols) and grp_n < n_groups
            sb_wt = Uint32(0)
            if wt_in_bounds:
                t_blk_id = local_rg * 4 + (local_c // 16)
                scale_t = sm_scale[t_blk_id]
                inv_t = sm_inv[t_blk_id]
                cvals = cute.make_rmem_tensor((16,), Float32)
                r0_sm = local_rg * 16
                c4_c = local_c >> 2
                e4_c = local_c & 3
                c4_even = c4_c ^ (c4_c >> 3) ^ (local_rg << 1)
                c4_odd = c4_even ^ 2
                off_even = c4_even * 4 + e4_c
                off_odd = c4_odd * 4 + e4_c
                for j in cutlass.range_constexpr(0, 16, 2):
                    cvals[j] = sm[(r0_sm + j) * 64 + off_even]
                    cvals[j + 1] = sm[(r0_sm + j + 1) * 64 + off_odd]
                _maybe_prescale_16_inplace(cvals, encode, pre_scale)
                word_wt = pack_e2m1_16_rn(cvals, inv_t)
                out_wt_idx = (ex * Int64(k_cols) + col) * n_groups + grp_n
                wt_packed[out_wt_idx] = word_wt
                if cutlass.const_expr(self.swizzle_wt_scales):
                    sb_wt = scale_t.bitcast(Uint8).to(Uint32)
                else:
                    wt_scales[out_wt_idx] = scale_t
            if cutlass.const_expr(self.swizzle_wt_scales):
                wt_sf_base = wt_scales.iterator.toint()
                if (wt_sf_base & Int64(3)) == Int64(0):
                    packed_swt = _pack_quad_u8(sb_wt)
                    if local_rg == 0 and col < Int64(k_cols) and grp_n < n_groups:
                        swt_idx = ex * wt_sf_stride_e + scale_index_f8_128x4(col, grp_n, Int64(n_groups_pad))
                        st_global_u32(wt_sf_base + swt_idx, packed_swt)
                elif wt_in_bounds:
                    swt_idx = ex * wt_sf_stride_e + scale_index_f8_128x4(col, grp_n, Int64(n_groups_pad))
                    wt_scales[swt_idx] = sb_wt.to(Uint8).bitcast(cutlass.Float8E4M3FN)

    kernel.set_name_prefix("cudnn")

    @cute.jit
    def __call__(
        self,
        w: cute.Tensor,
        grad: cute.Tensor,
        exp_avg: cute.Tensor,
        exp_avg_sq: cute.Tensor,
        encode_scale: cute.Tensor,
        decode_scale: cute.Tensor,
        w_packed: cute.Tensor,
        w_scales: cute.Tensor,
        wt_packed,
        wt_scales,
        out_amax,
        step_buf,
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
        lr_f64: Float64,
        beta1_f64: Float64,
        beta2_f64: Float64,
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
            decode_scale,
            w_packed,
            w_scales,
            wt_packed,
            wt_scales,
            out_amax,
            step_buf,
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
            lr_f64,
            beta1_f64,
            beta2_f64,
        ).launch(grid=(grid_x, grid_y, grid_z), block=(256, 1, 1), stream=stream)


class _SwiGLUNvfp4QuantKernel:
    """Single-pass fused SwiGLU forward -> rowwise (+ optional colwise) NVFP4 quantizer (64x128 coalesced tile)."""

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
        has_encode_scale: bool = True,
    ):
        self.in_dtype = in_dtype
        self.has_clamp = has_clamp
        self.rht_row = rht_row
        self.rht_col = rht_col
        self.rht_sign_mask = rht_sign_mask
        self.return_colwise = return_colwise
        self.swizzle_scales = swizzle_scales
        self.has_encode_scale = has_encode_scale

    @cute.kernel
    def kernel(
        self,
        gate_up: cute.Tensor,
        encode_scale: cute.Tensor,
        decode_scale: cute.Tensor,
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
        mb64 = Int64(cute.arch.block_idx()[0])
        ib = Int64(cute.arch.block_idx()[1])
        i_groups = Int64(inner) >> Int64(4)
        m_groups = (Int64(m_rows) + Int64(15)) >> Int64(4)
        if cutlass.const_expr(self.has_encode_scale):
            encode = encode_scale[0]
            if mb64 == Int64(0) and ib == Int64(0) and tid == 0:
                decode_scale[0] = Float32(1.0) / encode
        else:
            encode = Float32(1.0)
            if mb64 == Int64(0) and ib == Int64(0) and tid == 0:
                encode_scale[0] = Float32(1.0)
                decode_scale[0] = Float32(1.0)
        pre_scale, eff_enc = _split_encode(encode)

        # Zero-bank-conflict 64x128 FP32 tile (32 KB): c4_p = c4 ^ ((c4>>3)&3) ^ (((r>>4)&3)<<1)
        alloc = SmemAllocator()
        sm = alloc.allocate_tensor(Float32, cute.make_layout(64 * 128), byte_alignment=16) if cutlass.const_expr(self.return_colwise) else None

        local_r0 = tid // 8
        local_g = tid % 8
        grp_i = ib * Int64(8) + Int64(local_g)
        col_off = grp_i * Int64(16)

        for r_half in cutlass.range_constexpr(2):
            local_r = r_half * 32 + local_r0
            row = mb64 * Int64(64) + Int64(local_r)
            av = cute.make_rmem_tensor((16,), Float32)
            in_bounds = row < Int64(m_rows) and grp_i < i_groups
            if in_bounds:
                row_off = row * (Int64(inner) << Int64(1))
                raw_g = cute.make_rmem_tensor((16,), self.in_dtype)
                raw_u = cute.make_rmem_tensor((16,), self.in_dtype)
                cute.autovec_copy(cute.make_tensor((gate_up.iterator + row_off + col_off).align(16), cute.make_layout(16)), raw_g)
                cute.autovec_copy(cute.make_tensor((gate_up.iterator + row_off + Int64(inner) + col_off).align(16), cute.make_layout(16)), raw_u)
                for j in cutlass.range_constexpr(16):
                    av[j] = swiglu_fwd_scalar(raw_g[j].to(Float32), raw_u[j].to(Float32), self.has_clamp, clamp_val)
            else:
                av.fill(0.0)

            if cutlass.const_expr(self.return_colwise):
                rg_swz = ((local_r >> 4) & 3) << 1
                for q in cutlass.range_constexpr(4):
                    c4 = local_g * 4 + q
                    c4_p = c4 ^ ((c4 >> 3) & 3) ^ rg_swz
                    cute.autovec_copy(
                        cute.make_tensor(av.iterator + q * 4, cute.make_layout(4)),
                        cute.make_tensor((sm.iterator + (local_r * 32 + c4_p) * 4).align(16), cute.make_layout(4)),
                    )

            sb_r = Uint32(0)
            if in_bounds:
                if cutlass.const_expr(self.rht_row):
                    rht16_inplace(av, self.rht_sign_mask)
                amax_r = cute.math.abs(av.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0)
                scale_r, inv_r = _compute_scale_and_inv_split(amax_r, encode, eff_enc)
                out_idx = row * i_groups + grp_i
                _maybe_prescale_16_inplace(av, encode, pre_scale)
                row_packed[out_idx] = pack_e2m1_16_rn(av, inv_r)
                if cutlass.const_expr(self.swizzle_scales):
                    sb_r = scale_r.bitcast(Uint8).to(Uint32)
                else:
                    row_scales[out_idx] = scale_r
            if cutlass.const_expr(self.swizzle_scales):
                packed_sr = _pack_quad_u8(sb_r)
                if (local_g & 3) == 0 and row < Int64(m_rows) and grp_i < i_groups:
                    st_global_u32(row_scales.iterator.toint() + scale_index_f8_128x4(row, grp_i, Int64(i_groups_pad)), packed_sr)

        if cutlass.const_expr(self.return_colwise):
            cute.arch.sync_threads()
            local_c0 = tid // 4
            local_rg = tid % 4
            grp_m = mb64 * Int64(4) + Int64(local_rg)
            r0_sm = local_rg * 16
            rg_swz = local_rg << 1
            for c_half in cutlass.range_constexpr(2):
                local_c = c_half * 64 + local_c0
                col = ib * Int64(128) + Int64(local_c)
                c_in_bounds = col < Int64(inner) and grp_m < m_groups
                sb_c = Uint32(0)
                if c_in_bounds:
                    cvals = cute.make_rmem_tensor((16,), Float32)
                    c4_c = local_c >> 2
                    e4_c = local_c & 3
                    c4_p = c4_c ^ ((c4_c >> 3) & 3) ^ rg_swz
                    base_c = c4_p * 4 + e4_c
                    for j in cutlass.range_constexpr(16):
                        cvals[j] = sm[(r0_sm + j) * 128 + base_c]
                    if cutlass.const_expr(self.rht_col):
                        rht16_inplace(cvals, self.rht_sign_mask)
                    amax_c = cute.math.abs(cvals.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0)
                    scale_c, inv_c = _compute_scale_and_inv_split(amax_c, encode, eff_enc)
                    out_c = col * m_groups + grp_m
                    _maybe_prescale_16_inplace(cvals, encode, pre_scale)
                    col_packed[out_c] = pack_e2m1_16_rn(cvals, inv_c)
                    if cutlass.const_expr(self.swizzle_scales):
                        sb_c = scale_c.bitcast(Uint8).to(Uint32)
                    else:
                        col_scales[out_c] = scale_c
                if cutlass.const_expr(self.swizzle_scales):
                    packed_sc = _pack_quad_u8(sb_c)
                    if local_rg == 0 and col < Int64(inner) and grp_m < m_groups:
                        st_global_u32(col_scales.iterator.toint() + scale_index_f8_128x4(col, grp_m, Int64(m_groups_pad)), packed_sc)

    kernel.set_name_prefix("cudnn")

    @cute.jit
    def __call__(
        self,
        gate_up: cute.Tensor,
        encode_scale: cute.Tensor,
        decode_scale: cute.Tensor,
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
        self.kernel(
            gate_up,
            encode_scale,
            decode_scale,
            row_packed,
            row_scales,
            col_packed,
            col_scales,
            m_rows,
            inner,
            m_groups_pad,
            i_groups_pad,
            clamp_val,
        ).launch(grid=(grid_x, grid_y, 1), block=(256, 1, 1), stream=stream)


class _SwiGLUBwdNvfp4QuantKernel:
    """Single-pass fused SwiGLU backward -> rowwise (+ optional colwise) NVFP4 dGU quantizer (64x128 coalesced tile)."""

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
        has_encode_scale: bool = True,
    ):
        self.in_dtype = in_dtype
        self.has_clamp = has_clamp
        self.sr = stochastic_rounding
        self.rht_row = rht_row
        self.rht_col = rht_col
        self.rht_sign_mask = rht_sign_mask
        self.return_colwise = return_colwise
        self.swizzle_scales = swizzle_scales
        self.has_encode_scale = has_encode_scale

    @cute.kernel
    def kernel(
        self,
        gate_up: cute.Tensor,
        grad_act: cute.Tensor,
        encode_scale: cute.Tensor,
        decode_scale: cute.Tensor,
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
        mb64 = Int64(cute.arch.block_idx()[0])
        ib = Int64(cute.arch.block_idx()[1])
        i_groups = Int64(inner) >> Int64(4)
        dgu_groups = i_groups << Int64(1)
        m_groups = (Int64(m_rows) + Int64(15)) >> Int64(4)
        u_aligned4 = (i_groups & Int64(3)) == Int64(0)
        if cutlass.const_expr(self.has_encode_scale):
            encode = encode_scale[0]
            if mb64 == Int64(0) and ib == Int64(0) and tid == 0:
                decode_scale[0] = Float32(1.0) / encode
        else:
            encode = Float32(1.0)
            if mb64 == Int64(0) and ib == Int64(0) and tid == 0:
                encode_scale[0] = Float32(1.0)
                decode_scale[0] = Float32(1.0)
        pre_scale, eff_enc = _split_encode(encode)

        # Two zero-bank-conflict 64x128 FP32 tiles (64 KB total)
        alloc = SmemAllocator()
        sm_dg = alloc.allocate_tensor(Float32, cute.make_layout(64 * 128), byte_alignment=16) if cutlass.const_expr(self.return_colwise) else None
        sm_du = alloc.allocate_tensor(Float32, cute.make_layout(64 * 128), byte_alignment=16) if cutlass.const_expr(self.return_colwise) else None

        local_r0 = tid // 8
        local_g = tid % 8
        grp_i = ib * Int64(8) + Int64(local_g)
        col_off = grp_i * Int64(16)

        for r_half in cutlass.range_constexpr(2):
            local_r = r_half * 32 + local_r0
            row = mb64 * Int64(64) + Int64(local_r)
            dgv = cute.make_rmem_tensor((16,), Float32)
            duv = cute.make_rmem_tensor((16,), Float32)
            in_bounds = row < Int64(m_rows) and grp_i < i_groups
            if in_bounds:
                gu_off = row * (Int64(inner) << Int64(1))
                da_off = row * Int64(inner)
                raw_g = cute.make_rmem_tensor((16,), self.in_dtype)
                raw_u = cute.make_rmem_tensor((16,), self.in_dtype)
                raw_da = cute.make_rmem_tensor((16,), self.in_dtype)
                cute.autovec_copy(cute.make_tensor((gate_up.iterator + gu_off + col_off).align(16), cute.make_layout(16)), raw_g)
                cute.autovec_copy(cute.make_tensor((gate_up.iterator + gu_off + Int64(inner) + col_off).align(16), cute.make_layout(16)), raw_u)
                cute.autovec_copy(cute.make_tensor((grad_act.iterator + da_off + col_off).align(16), cute.make_layout(16)), raw_da)
                for j in cutlass.range_constexpr(16):
                    dg, du = swiglu_bwd_scalar(raw_g[j].to(Float32), raw_u[j].to(Float32), raw_da[j].to(Float32), self.has_clamp, clamp_val)
                    dgv[j] = dg
                    duv[j] = du
            else:
                dgv.fill(0.0)
                duv.fill(0.0)

            if cutlass.const_expr(self.return_colwise):
                rg_swz = ((local_r >> 4) & 3) << 1
                for q in cutlass.range_constexpr(4):
                    c4 = local_g * 4 + q
                    c4_p = c4 ^ ((c4 >> 3) & 3) ^ rg_swz
                    sm_off = (local_r * 32 + c4_p) * 4
                    cute.autovec_copy(
                        cute.make_tensor(dgv.iterator + q * 4, cute.make_layout(4)),
                        cute.make_tensor((sm_dg.iterator + sm_off).align(16), cute.make_layout(4)),
                    )
                    cute.autovec_copy(
                        cute.make_tensor(duv.iterator + q * 4, cute.make_layout(4)),
                        cute.make_tensor((sm_du.iterator + sm_off).align(16), cute.make_layout(4)),
                    )

            sb_g = Uint32(0)
            sb_u = Uint32(0)
            grp_u = i_groups + grp_i
            if in_bounds:
                if cutlass.const_expr(self.rht_row):
                    rht16_inplace(dgv, self.rht_sign_mask)
                    rht16_inplace(duv, self.rht_sign_mask)
                amax_g = cute.math.abs(dgv.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0)
                scale_g, inv_g = _compute_scale_and_inv_split(amax_g, encode, eff_enc)
                _maybe_prescale_16_inplace(dgv, encode, pre_scale)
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
                    word_g = pack_e2m1_16_sr(dgv, inv_g, r0, r1, r2, r3)
                else:
                    word_g = pack_e2m1_16_rn(dgv, inv_g)
                row_packed[idx_g] = word_g
                if cutlass.const_expr(self.swizzle_scales):
                    if u_aligned4:
                        sb_g = scale_g.bitcast(Uint8).to(Uint32)
                    else:
                        row_scales[scale_index_f8_128x4(row, grp_i, Int64(dgu_groups_pad))] = scale_g
                else:
                    row_scales[idx_g] = scale_g

                amax_u = cute.math.abs(duv.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0)
                scale_u, inv_u = _compute_scale_and_inv_split(amax_u, encode, eff_enc)
                _maybe_prescale_16_inplace(duv, encode, pre_scale)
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
                    word_u = pack_e2m1_16_sr(duv, inv_u, r0, r1, r2, r3)
                else:
                    word_u = pack_e2m1_16_rn(duv, inv_u)
                row_packed[idx_u] = word_u
                if cutlass.const_expr(self.swizzle_scales):
                    if u_aligned4:
                        sb_u = scale_u.bitcast(Uint8).to(Uint32)
                    else:
                        row_scales[scale_index_f8_128x4(row, grp_u, Int64(dgu_groups_pad))] = scale_u
                else:
                    row_scales[idx_u] = scale_u
            if cutlass.const_expr(self.swizzle_scales):
                if u_aligned4:
                    packed_sg = _pack_quad_u8(sb_g)
                    packed_su = _pack_quad_u8(sb_u)
                    if (local_g & 3) == 0 and row < Int64(m_rows) and grp_i < i_groups:
                        st_global_u32(row_scales.iterator.toint() + scale_index_f8_128x4(row, grp_i, Int64(dgu_groups_pad)), packed_sg)
                        st_global_u32(row_scales.iterator.toint() + scale_index_f8_128x4(row, grp_u, Int64(dgu_groups_pad)), packed_su)

        if cutlass.const_expr(self.return_colwise):
            cute.arch.sync_threads()
            local_c0 = tid // 4
            local_rg = tid % 4
            grp_m = mb64 * Int64(4) + Int64(local_rg)
            r0_sm = local_rg * 16
            rg_swz = local_rg << 1
            for c_half in cutlass.range_constexpr(2):
                local_c = c_half * 64 + local_c0
                col = ib * Int64(128) + Int64(local_c)
                c_in_bounds = col < Int64(inner) and grp_m < m_groups
                c4_c = local_c >> 2
                e4_c = local_c & 3
                c4_p = c4_c ^ ((c4_c >> 3) & 3) ^ rg_swz
                base_c = c4_p * 4 + e4_c

                # Process dG completely before loading dU to halve live register footprint.
                sb_cg = Uint32(0)
                if c_in_bounds:
                    cg = cute.make_rmem_tensor((16,), Float32)
                    for j in cutlass.range_constexpr(16):
                        cg[j] = sm_dg[(r0_sm + j) * 128 + base_c]
                    if cutlass.const_expr(self.rht_col):
                        rht16_inplace(cg, self.rht_sign_mask)
                    amax_cg = cute.math.abs(cg.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0)
                    scale_cg, inv_cg = _compute_scale_and_inv_split(amax_cg, encode, eff_enc)
                    _maybe_prescale_16_inplace(cg, encode, pre_scale)
                    out_cg = col * m_groups + grp_m
                    if cutlass.const_expr(self.sr):
                        r0, r1, r2, r3 = philox4x32_7(
                            (out_cg & Int64(0xFFFFFFFF)).to(Uint32),
                            (out_cg >> Int64(32)).to(Uint32),
                            rng_offset,
                            Uint32(5),
                            rng_seed,
                            0x2468ACE0,
                        )
                        word_cg = pack_e2m1_16_sr(cg, inv_cg, r0, r1, r2, r3)
                    else:
                        word_cg = pack_e2m1_16_rn(cg, inv_cg)
                    col_packed[out_cg] = word_cg
                    if cutlass.const_expr(self.swizzle_scales):
                        sb_cg = scale_cg.bitcast(Uint8).to(Uint32)
                    else:
                        col_scales[out_cg] = scale_cg
                if cutlass.const_expr(self.swizzle_scales):
                    packed_scg = _pack_quad_u8(sb_cg)
                    if local_rg == 0 and col < Int64(inner) and grp_m < m_groups:
                        st_global_u32(col_scales.iterator.toint() + scale_index_f8_128x4(col, grp_m, Int64(m_groups_pad)), packed_scg)

                col_u = Int64(inner) + col
                sb_cu = Uint32(0)
                if c_in_bounds:
                    cu = cute.make_rmem_tensor((16,), Float32)
                    for j in cutlass.range_constexpr(16):
                        cu[j] = sm_du[(r0_sm + j) * 128 + base_c]
                    if cutlass.const_expr(self.rht_col):
                        rht16_inplace(cu, self.rht_sign_mask)
                    amax_cu = cute.math.abs(cu.load()).reduce(cute.ReductionOp.MAX, Float32(0.0), 0)
                    scale_cu, inv_cu = _compute_scale_and_inv_split(amax_cu, encode, eff_enc)
                    _maybe_prescale_16_inplace(cu, encode, pre_scale)
                    out_cu = col_u * m_groups + grp_m
                    if cutlass.const_expr(self.sr):
                        r0, r1, r2, r3 = philox4x32_7(
                            (out_cu & Int64(0xFFFFFFFF)).to(Uint32),
                            (out_cu >> Int64(32)).to(Uint32),
                            rng_offset,
                            Uint32(5),
                            rng_seed,
                            0x2468ACE0,
                        )
                        word_cu = pack_e2m1_16_sr(cu, inv_cu, r0, r1, r2, r3)
                    else:
                        word_cu = pack_e2m1_16_rn(cu, inv_cu)
                    col_packed[out_cu] = word_cu
                    if cutlass.const_expr(self.swizzle_scales):
                        sb_cu = scale_cu.bitcast(Uint8).to(Uint32)
                    else:
                        col_scales[out_cu] = scale_cu
                if cutlass.const_expr(self.swizzle_scales):
                    packed_scu = _pack_quad_u8(sb_cu)
                    if local_rg == 0 and col < Int64(inner) and grp_m < m_groups:
                        st_global_u32(col_scales.iterator.toint() + scale_index_f8_128x4(col_u, grp_m, Int64(m_groups_pad)), packed_scu)

    kernel.set_name_prefix("cudnn")

    @cute.jit
    def __call__(
        self,
        gate_up: cute.Tensor,
        grad_act: cute.Tensor,
        encode_scale: cute.Tensor,
        decode_scale: cute.Tensor,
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
            decode_scale,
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
        ).launch(grid=(grid_x, grid_y, 1), block=(256, 1, 1), stream=stream)


_FUSED_CACHE_SYMBOL = "nvfp4_training_fused"
# Cache immutable (cache_key, kernel_op, fake_args) specs so repeat calls skip
# rebuilding symbolic CuTe fake tensors before delegating to compile_cached(),
# which remains the single source of truth for per-device memoization and stats.
_SPEC_CACHE: dict[tuple, tuple[str, object, tuple]] = {}
# Process-local fast path mapping (device_index, scoped_device, arch_env, spec_key) ->
# (memo_key, compiled_obj, fast_positional_entry). Always checks compiled_cache.memo_enabled()
# and validates membership in compiled_cache._MEMO under compiled_cache._LOCK so clear_memo(),
# CUDNN_FRONTEND_COMPILED_CACHE_INPROCESS_MEMO=0, CUTE_DSL_ARCH, and build_device() stay exact.
_FAST_ENTRY_CACHE: dict[tuple, tuple[tuple, object, object]] = {}


def _dtype_tag(torch_dtype) -> str:
    return str(torch_dtype).rsplit(".", 1)[-1]


def _compile_options(arch: tuple[int, int] | None) -> str:
    if arch is not None:
        return f"--enable-tvm-ffi --gpu-arch=sm_{arch[0]}{arch[1]}a"
    return "--enable-tvm-ffi"


def _resolve_compiled(spec_key: tuple, cache_key: str, op, fake_args: tuple, arch: tuple[int, int] | None, dev_idx: int | None):
    import os
    from cudnn.frost import device as _frost_dev

    memo_on = _cc.memo_enabled()
    scoped_dev = _frost_dev._build_device.get()
    arch_env = os.environ.get("CUTE_DSL_ARCH", "auto")
    if dev_idx is not None and memo_on and not getattr(_cc._RECORDING, "stack", None):
        fast_key = (dev_idx, scoped_dev, arch_env, spec_key)
        hit = _FAST_ENTRY_CACHE.get(fast_key)
        if hit is not None:
            memo_key, compiled_obj, entry = hit
            with _cc._LOCK:
                if _cc._MEMO.get(memo_key) is compiled_obj:
                    _cc._stats["memo_hits"] += 1
                    return compiled_obj, entry
            _FAST_ENTRY_CACHE.pop(fast_key, None)

    options = _compile_options(arch)
    compiled = compile_cached(op, *fake_args, cache_key=cache_key, symbol=_FUSED_CACHE_SYMBOL, options=options)
    entry = positional_entry(compiled) or compiled
    if dev_idx is not None and memo_on:
        memo_key = (*_cc._memo_device(), arch_env, cache_key, _FUSED_CACHE_SYMBOL, options, False)
        with _cc._LOCK:
            in_memo = _cc._MEMO.get(memo_key) is compiled
        if in_memo:
            _FAST_ENTRY_CACHE[(dev_idx, scoped_dev, arch_env, spec_key)] = (memo_key, compiled, entry)
    return compiled, entry


def compile_rmsnorm_rht_nvfp4(
    *,
    torch_dtype,
    rht: bool,
    rht_sign_mask: int,
    stochastic_rounding: bool,
    swizzle_scales: bool,
    has_residual: bool = False,
    return_rstd: bool = False,
    has_encode_scale: bool = True,
    use_env_stream: bool = False,
    arch: tuple[int, int] | None = None,
    dev_idx: int | None = None,
):
    sign_key = rht_sign_mask if rht else 0
    spec_key = (
        "rmsnorm_rht",
        torch_dtype,
        rht,
        sign_key,
        stochastic_rounding,
        swizzle_scales,
        has_residual,
        return_rstd,
        has_encode_scale,
        use_env_stream,
        arch,
    )
    spec = _SPEC_CACHE.get(spec_key)
    if spec is None:
        cache_key = (
            f"rmsnorm_rht_v4_{_dtype_tag(torch_dtype)}_r{int(rht)}_m{sign_key:x}_sr{int(stochastic_rounding)}"
            f"_sw{int(swizzle_scales)}_res{int(has_residual)}_rstd{int(return_rstd)}_he{int(has_encode_scale)}"
            f"_env{int(use_env_stream)}_a{arch}"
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
            has_encode_scale=has_encode_scale,
        )
        fake_args = (
            _flat_fake(in_dtype, sym_x, align=16),
            _flat_fake(in_dtype, sym_k, align=16),
            _flat_fake(Float32, 1, align=4),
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
    return _resolve_compiled(spec_key, cache_key, op, fake_args, arch, dev_idx)


def compile_rmsnorm_dual_nvfp4(
    *,
    torch_dtype,
    rht_row: bool,
    rht_col: bool,
    rht_sign_mask: int,
    stochastic_rounding: bool,
    swizzle_scales: bool,
    has_residual: bool = False,
    has_encode_scale: bool = True,
    use_env_stream: bool = False,
    arch: tuple[int, int] | None = None,
    dev_idx: int | None = None,
):
    sign_key = rht_sign_mask if (rht_row or rht_col) else 0
    spec_key = (
        "rmsnorm_dual",
        torch_dtype,
        rht_row,
        rht_col,
        sign_key,
        stochastic_rounding,
        swizzle_scales,
        has_residual,
        has_encode_scale,
        use_env_stream,
        arch,
    )
    spec = _SPEC_CACHE.get(spec_key)
    if spec is None:
        cache_key = (
            f"rmsnorm_dual_v4_{_dtype_tag(torch_dtype)}_rr{int(rht_row)}_rc{int(rht_col)}_m{sign_key:x}"
            f"_sr{int(stochastic_rounding)}_sw{int(swizzle_scales)}_res{int(has_residual)}_he{int(has_encode_scale)}"
            f"_env{int(use_env_stream)}_a{arch}"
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
            has_encode_scale=has_encode_scale,
        )
        fake_args = (
            _flat_fake(in_dtype, sym_x, align=16),
            _flat_fake(in_dtype, sym_k, align=16),
            _flat_fake(Float32, 1, align=4),
            _flat_fake(Float32, 1, align=4),
            _flat_fake(Int64, sym_rp, align=8),
            _flat_fake(cutlass.Float8E4M3FN, sym_rs, align=4),
            _flat_fake(Int64, sym_cp, align=8),
            _flat_fake(cutlass.Float8E4M3FN, sym_cs, align=4),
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
    return _resolve_compiled(spec_key, cache_key, op, fake_args, arch, dev_idx)


def compile_fused_adamw_weight_2d(
    *,
    grad_torch_dtype,
    return_transpose: bool,
    swizzle_w_scales: bool,
    swizzle_wt_scales: bool,
    gate_up_interleave: bool,
    collect_amax: bool,
    step_mode: str = "scalar",
    use_env_stream: bool = False,
    arch: tuple[int, int] | None = None,
    dev_idx: int | None = None,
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
        step_mode,
        use_env_stream,
        arch,
    )
    spec = _SPEC_CACHE.get(spec_key)
    if spec is None:
        cache_key = (
            f"adamw_w2d_v4_{_dtype_tag(grad_torch_dtype)}_tr{int(return_transpose)}_sww{int(swizzle_w_scales)}"
            f"_swwt{int(eff_swz_wt)}_gui{int(gate_up_interleave)}_am{int(collect_amax)}"
            f"_sm{step_mode}_env{int(use_env_stream)}_a{arch}"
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
            step_mode=step_mode,
        )
        if step_mode == "i64":
            step_fake = _flat_fake(Int64, 1, align=8)
        elif step_mode == "i32":
            step_fake = _flat_fake(Int32, 1, align=4)
        elif step_mode == "factors":
            step_fake = _flat_fake(Float32, 2, align=4)
        else:
            step_fake = None
        fake_args = (
            _flat_fake(Float32, sym_w, align=16),
            _flat_fake(grad_dtype, sym_w, align=16 if grad_dtype == Float32 else 8),
            _flat_fake(Float32, sym_w, align=16),
            _flat_fake(Float32, sym_w, align=16),
            _flat_fake(Float32, 1, align=4),
            _flat_fake(Float32, 1, align=4),
            _flat_fake(Int64, sym_wp, align=8),
            _flat_fake(cutlass.Float8E4M3FN, sym_ws, align=1),
            _flat_fake(Int64, sym_wtp, align=8) if return_transpose else None,
            _flat_fake(cutlass.Float8E4M3FN, sym_wts, align=1) if return_transpose else None,
            _flat_fake(Float32, 1, align=4) if collect_amax else None,
            step_fake,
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
            Float64(1e-4),
            Float64(0.9),
            Float64(0.999),
            Int32(0),
            Int32(0),
            Int32(0),
            make_fake_stream(use_tvm_ffi_env_stream=use_env_stream),
        )
        spec = (cache_key, op, fake_args)
        _SPEC_CACHE[spec_key] = spec
    cache_key, op, fake_args = spec
    return _resolve_compiled(spec_key, cache_key, op, fake_args, arch, dev_idx)


def compile_swiglu_nvfp4(
    *,
    torch_dtype,
    has_clamp: bool,
    rht_row: bool,
    rht_col: bool,
    rht_sign_mask: int,
    return_colwise: bool,
    swizzle_scales: bool,
    has_encode_scale: bool = True,
    use_env_stream: bool = False,
    arch: tuple[int, int] | None = None,
    dev_idx: int | None = None,
):
    eff_rht_col = rht_col if return_colwise else False
    sign_key = rht_sign_mask if (rht_row or eff_rht_col) else 0
    spec_key = (
        "swiglu_fwd",
        torch_dtype,
        has_clamp,
        rht_row,
        eff_rht_col,
        sign_key,
        return_colwise,
        swizzle_scales,
        has_encode_scale,
        use_env_stream,
        arch,
    )
    spec = _SPEC_CACHE.get(spec_key)
    if spec is None:
        cache_key = (
            f"swiglu_fwd_v4_{_dtype_tag(torch_dtype)}_cl{int(has_clamp)}_rr{int(rht_row)}_rc{int(eff_rht_col)}"
            f"_m{sign_key:x}_col{int(return_colwise)}_sw{int(swizzle_scales)}_he{int(has_encode_scale)}"
            f"_env{int(use_env_stream)}_a{arch}"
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
            has_encode_scale=has_encode_scale,
        )
        fake_args = (
            _flat_fake(in_dtype, sym_x, align=16),
            _flat_fake(Float32, 1, align=4),
            _flat_fake(Float32, 1, align=4),
            _flat_fake(Int64, sym_rp, align=8),
            _flat_fake(cutlass.Float8E4M3FN, sym_rs, align=4),
            _flat_fake(Int64, sym_cp, align=8) if return_colwise else None,
            _flat_fake(cutlass.Float8E4M3FN, sym_cs, align=4) if return_colwise else None,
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
    return _resolve_compiled(spec_key, cache_key, op, fake_args, arch, dev_idx)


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
    has_encode_scale: bool = True,
    use_env_stream: bool = False,
    arch: tuple[int, int] | None = None,
    dev_idx: int | None = None,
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
        has_encode_scale,
        use_env_stream,
        arch,
    )
    spec = _SPEC_CACHE.get(spec_key)
    if spec is None:
        cache_key = (
            f"swiglu_bwd_v4_{_dtype_tag(torch_dtype)}_cl{int(has_clamp)}_sr{int(stochastic_rounding)}"
            f"_rr{int(rht_row)}_rc{int(eff_rht_col)}_m{sign_key:x}_col{int(return_colwise)}_sw{int(swizzle_scales)}"
            f"_he{int(has_encode_scale)}_env{int(use_env_stream)}_a{arch}"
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
            has_encode_scale=has_encode_scale,
        )
        fake_args = (
            _flat_fake(in_dtype, sym_gu, align=16),
            _flat_fake(in_dtype, sym_da, align=16),
            _flat_fake(Float32, 1, align=4),
            _flat_fake(Float32, 1, align=4),
            _flat_fake(Int64, sym_rp, align=8),
            _flat_fake(cutlass.Float8E4M3FN, sym_rs, align=4),
            _flat_fake(Int64, sym_cp, align=8) if return_colwise else None,
            _flat_fake(cutlass.Float8E4M3FN, sym_cs, align=4) if return_colwise else None,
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
    return _resolve_compiled(spec_key, cache_key, op, fake_args, arch, dev_idx)
