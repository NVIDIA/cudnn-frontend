# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate both native W4A8 orientations directly from one master-weight tile."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint8, Uint16, Uint32
from cutlass.cute.arch.nvvm_wrappers import inline_ptx

from ...._cutlass_compat import AddressSpace, SmemAllocator


@cute.jit
def _fmax_nan(a: Float32, b: Float32) -> Float32:
    return inline_ptx(
        "max.NaN.f32 $0, $1, $2;",
        write_only_types=[Float32],
        read_only_args=[a, b],
    )


@cute.jit
def _fmax_abs(acc: Float32, v: Float32) -> Float32:
    return inline_ptx(
        "{ .reg .f32 a; abs.f32 a, $2; max.NaN.f32 $0, $1, a; }",
        write_only_types=[Float32],
        read_only_args=[acc, v],
    )


@cute.jit
def _bf16x2_max(a: Uint32, b: Uint32) -> Uint32:
    return inline_ptx(
        "max.NaN.bf16x2 $0, $1, $2;",
        write_only_types=[Uint32],
        read_only_args=[a, b],
    )


@cute.jit
def _bf16x2_absmax4(u0: Uint32, u1: Uint32, u2: Uint32, u3: Uint32) -> Float32:
    # Exact NaN-propagating absmax over 8 BF16 elements packed in 4 Uint32 -> Float32.
    return inline_ptx(
        "{ .reg .b32 m0, m1, m2, hi, lo; "
        "and.b32 m0, $1, 0x7FFF7FFF; "
        "and.b32 m1, $2, 0x7FFF7FFF; "
        "max.NaN.bf16x2 m0, m0, m1; "
        "and.b32 m1, $3, 0x7FFF7FFF; "
        "and.b32 m2, $4, 0x7FFF7FFF; "
        "max.NaN.bf16x2 m1, m1, m2; "
        "max.NaN.bf16x2 m0, m0, m1; "
        "shl.b32 lo, m0, 16; "
        "and.b32 hi, m0, 0xFFFF0000; "
        "max.NaN.f32 $0, lo, hi; }",
        write_only_types=[Float32],
        read_only_args=[u0, u1, u2, u3],
    )


@cute.jit
def _scale2(amax0: Float32, amax1: Float32):
    # Compute two MXFP4 upward E8M0 scales in one cvt.rp.satfinite.ue8m0x2.f32.
    # For NaN (e == 255), preserve 0xFF scale and use 0.0 reciprocal instead of -Inf.
    raw0 = amax0 * Float32(1.0 / 6.0)
    raw1 = amax1 * Float32(1.0 / 6.0)
    bits = inline_ptx(
        "cvt.rp.satfinite.ue8m0x2.f32 $0, $2, $1;",
        write_only_types=[Uint16],
        read_only_args=[raw0, raw1],
    )
    b = Int32(bits)
    e0 = b & 255
    e1 = (b >> 8) & 255
    r0_bits = cutlass.select_(e0 == 254, Int32(0x00400000), cutlass.select_(e0 == 255, Int32(0), (254 - e0) << 23))
    r1_bits = cutlass.select_(e1 == 254, Int32(0x00400000), cutlass.select_(e1 == 255, Int32(0), (254 - e1) << 23))
    return e0.to(Uint8), Int32(r0_bits).bitcast(Float32), e1.to(Uint8), Int32(r1_bits).bitcast(Float32)


@cute.jit
def _pack4(a: Float32, b: Float32, c: Float32, d: Float32):
    return inline_ptx(
        "{ .reg .b8 x, y; cvt.rn.satfinite.e2m1x2.f32 x, $2, $1; cvt.rn.satfinite.e2m1x2.f32 y, $4, $3; mov.b16 $0, {x, y}; }",
        write_only_types=[Uint16],
        read_only_args=[a, b, c, d],
    )


@cute.jit
def _pack8(a0: Float32, a1: Float32, a2: Float32, a3: Float32, a4: Float32, a5: Float32, a6: Float32, a7: Float32):
    return inline_ptx(
        "{ .reg .b8 b0, b1, b2, b3; "
        "cvt.rn.satfinite.e2m1x2.f32 b0, $2, $1; "
        "cvt.rn.satfinite.e2m1x2.f32 b1, $4, $3; "
        "cvt.rn.satfinite.e2m1x2.f32 b2, $6, $5; "
        "cvt.rn.satfinite.e2m1x2.f32 b3, $8, $7; "
        "mov.b32 $0, {b0, b1, b2, b3}; }",
        write_only_types=[Uint32],
        read_only_args=[a0, a1, a2, a3, a4, a5, a6, a7],
    )


class W4A8QuantizeKernel:
    """SMEM-tiled 128x128 dual-orientation MXFP4 quantizer (4 warps / 128 threads)."""

    def __init__(self, interleave: bool, is_bf16: bool = True):
        self.interleave = interleave
        self.is_bf16 = is_bf16

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        w: cute.Pointer,
        sf: cute.Pointer,
        wt: cute.Pointer,
        sft: cute.Pointer,
        experts: Int32,
        rows: Int32,
        cols: Int32,
        stream: cuda.CUstream,
    ):
        self._kernel(x, w, sf, wt, sft, rows, cols).launch(
            grid=[cols // 128, rows // 128, experts],
            block=[128, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def _kernel(
        self,
        x: cute.Pointer,
        w: cute.Pointer,
        sf: cute.Pointer,
        wt: cute.Pointer,
        sft: cute.Pointer,
        rows: Int32,
        cols: Int32,
    ):
        bx, by, expert = cute.arch.block_idx()
        tid = cute.arch.thread_idx()[0]
        warp = tid >> 5  # 0..3 -> destination 32-row strip
        lane = tid & 31
        r_grp = lane >> 2  # 0..7 -> 4 consecutive rows within the 32-row strip
        c_grp = lane & 3  # 0..3 -> 8 consecutive cols within a 32-col block

        src_block = by * 4 + warp
        if cutlass.const_expr(self.interleave):
            half = rows // 64
            src_block = (warp & 1) * half + by * 2 + (warp >> 1)
        src_row_base = src_block * 32 + r_grp * 4

        smem = SmemAllocator()
        s_w = smem.allocate_tensor(Uint32, cute.make_layout((128, 16), stride=(17, 1)), 16)
        s_wt = smem.allocate_tensor(Uint32, cute.make_layout((128, 16), stride=(17, 1)), 16)
        s_sf = smem.allocate_tensor(Uint32, cute.make_layout(128), 16)
        s_sft_b = smem.allocate_tensor(Uint8, cute.make_layout(512), 16)

        base = Int64(expert) * rows * cols
        dest_row_in_tile = warp * 32 + r_grp * 4
        values = cute.make_rmem_tensor((4, 8), Float32)
        sf_words = cute.make_rmem_tensor((4,), Int32)
        for i in cutlass.range_constexpr(4):
            sf_words[i] = Int32(0)

        copy_128_u32 = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Uint32, num_bits_per_copy=128)
        copy_128_f32 = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=128)
        r_u32 = cute.make_rmem_tensor((4,), Uint32)
        r_f32 = cute.make_rmem_tensor((4,), Float32)
        row_amaxes = cute.make_rmem_tensor((4,), Float32)
        col_amaxes = cute.make_rmem_tensor((8,), Float32)
        col_bf16_max = cute.make_rmem_tensor((4,), Uint32)

        for cb in cutlass.range_constexpr(4):
            col_start = bx * 128 + cb * 32 + c_grp * 8
            for i in cutlass.range_constexpr(4):
                row_elem_off = base + Int64(src_row_base + i) * cols + col_start
                if cutlass.const_expr(self.is_bf16):
                    x_u32_ptr = cute.make_ptr(
                        Uint32,
                        x.toint() + row_elem_off * Int64(2),
                        AddressSpace.gmem,
                        assumed_align=16,
                    )
                    cute.copy(copy_128_u32, cute.make_tensor(x_u32_ptr, cute.make_layout(4)), r_u32)
                    amax = _bf16x2_absmax4(r_u32[0], r_u32[1], r_u32[2], r_u32[3])
                    amax = _fmax_nan(amax, cute.arch.shuffle_sync(amax, lane ^ 1))
                    amax = _fmax_nan(amax, cute.arch.shuffle_sync(amax, lane ^ 2))
                    row_amaxes[i] = amax
                    for k in cutlass.range_constexpr(4):
                        pair = Int32(r_u32[k])
                        abs_pair = Uint32(pair & Int32(0x7FFF7FFF))
                        col_bf16_max[k] = abs_pair if cutlass.const_expr(i == 0) else _bf16x2_max(col_bf16_max[k], abs_pair)
                        values[i, k * 2] = (pair << 16).bitcast(Float32)
                        values[i, k * 2 + 1] = (pair & Int32(-65536)).bitcast(Float32)
                else:
                    amax = Float32(0.0)
                    for half_k in cutlass.range_constexpr(2):
                        x_f32_ptr = cute.make_ptr(
                            Float32,
                            x.toint() + (row_elem_off + half_k * 4) * Int64(4),
                            AddressSpace.gmem,
                            assumed_align=16,
                        )
                        cute.copy(copy_128_f32, cute.make_tensor(x_f32_ptr, cute.make_layout(4)), r_f32)
                        for k in cutlass.range_constexpr(4):
                            v = r_f32[k]
                            values[i, half_k * 4 + k] = v
                            amax = _fmax_abs(amax, v)
                    amax = _fmax_nan(amax, cute.arch.shuffle_sync(amax, lane ^ 1))
                    amax = _fmax_nan(amax, cute.arch.shuffle_sync(amax, lane ^ 2))
                    row_amaxes[i] = amax

            for p in cutlass.range_constexpr(2):
                i0 = p * 2
                i1 = i0 + 1
                s0, inv0, s1, inv1 = _scale2(row_amaxes[i0], row_amaxes[i1])
                if c_grp == 0:
                    sf_words[i0] = sf_words[i0] | ((Int32(s0) & 0xFF) << (8 * cb))
                    sf_words[i1] = sf_words[i1] | ((Int32(s1) & 0xFF) << (8 * cb))
                s_w[dest_row_in_tile + i0, cb * 4 + c_grp] = _pack8(
                    values[i0, 0] * inv0,
                    values[i0, 1] * inv0,
                    values[i0, 2] * inv0,
                    values[i0, 3] * inv0,
                    values[i0, 4] * inv0,
                    values[i0, 5] * inv0,
                    values[i0, 6] * inv0,
                    values[i0, 7] * inv0,
                )
                s_w[dest_row_in_tile + i1, cb * 4 + c_grp] = _pack8(
                    values[i1, 0] * inv1,
                    values[i1, 1] * inv1,
                    values[i1, 2] * inv1,
                    values[i1, 3] * inv1,
                    values[i1, 4] * inv1,
                    values[i1, 5] * inv1,
                    values[i1, 6] * inv1,
                    values[i1, 7] * inv1,
                )

            if cutlass.const_expr(self.is_bf16):
                for k in cutlass.range_constexpr(4):
                    m = col_bf16_max[k]
                    for delta in cutlass.range_constexpr(3):
                        other = Uint32(cute.arch.shuffle_sync(Int32(m), lane ^ (4 << delta)))
                        m = _bf16x2_max(m, other)
                    mi = Int32(m)
                    col_amaxes[k * 2] = (mi << 16).bitcast(Float32)
                    col_amaxes[k * 2 + 1] = (mi & Int32(-65536)).bitcast(Float32)
            else:
                for j in cutlass.range_constexpr(8):
                    amax = Float32(0.0)
                    for i in cutlass.range_constexpr(4):
                        amax = _fmax_abs(amax, values[i, j])
                    for delta in cutlass.range_constexpr(3):
                        amax = _fmax_nan(amax, cute.arch.shuffle_sync(amax, lane ^ (4 << delta)))
                    col_amaxes[j] = amax
            for p in cutlass.range_constexpr(4):
                j0 = p * 2
                j1 = j0 + 1
                s0, inv0, s1, inv1 = _scale2(col_amaxes[j0], col_amaxes[j1])
                c0 = cb * 32 + c_grp * 8 + j0
                c1 = c0 + 1
                if r_grp == 0:
                    s_sft_b[(c0 & 31) * 16 + (c0 >> 5) * 4 + warp] = s0
                    s_sft_b[(c1 & 31) * 16 + (c1 >> 5) * 4 + warp] = s1
                p0_lo = _pack4(values[0, j0] * inv0, values[1, j0] * inv0, values[2, j0] * inv0, values[3, j0] * inv0)
                p1_lo = _pack4(values[0, j1] * inv1, values[1, j1] * inv1, values[2, j1] * inv1, values[3, j1] * inv1)
                both_lo = (Int32(p0_lo) & 0xFFFF) | ((Int32(p1_lo) & 0xFFFF) << 16)
                both_hi = cute.arch.shuffle_sync(both_lo, lane ^ 4)
                if (r_grp & 1) == 0:
                    w0 = Uint32((both_lo & 0xFFFF) | ((both_hi & 0xFFFF) << 16))
                    w1 = Uint32(((both_lo >> 16) & 0xFFFF) | (both_hi & Int32(-65536)))
                    col_word = warp * 4 + (r_grp >> 1)
                    s_wt[c0, col_word] = w0
                    s_wt[c1, col_word] = w1

        if c_grp == 0:
            for i in cutlass.range_constexpr(4):
                r_in_strip = r_grp * 4 + i
                s_sf[r_in_strip * 4 + warp] = Uint32(sf_words[i])

        # Synchronize intra-warp s_w writes before cross-lane coalesced flush.
        cute.arch.sync_warp()
        w_base_u32 = base // 8
        w_row_stride_u32 = Int64(cols // 8)
        wt_row_stride_u32 = Int64(rows // 8)
        r_out = cute.make_rmem_tensor((4,), Uint32)
        for step in cutlass.range_constexpr(4):
            r_idx = warp * 32 + step * 8 + r_grp
            for k in cutlass.range_constexpr(4):
                r_out[k] = s_w[r_idx, c_grp * 4 + k]
            w_ptr = cute.make_ptr(
                Uint32,
                w.toint() + (w_base_u32 + Int64(by * 128 + r_idx) * w_row_stride_u32 + Int64(bx * 16 + c_grp * 4)) * Int64(4),
                AddressSpace.gmem,
                assumed_align=16,
            )
            cute.copy(copy_128_u32, r_out, cute.make_tensor(w_ptr, cute.make_layout(4)))

        cute.arch.sync_threads()

        row_lane = tid >> 2  # 0..31
        chunk = tid & 3  # 0..3
        for step in cutlass.range_constexpr(4):
            c_idx = step * 32 + row_lane
            for k in cutlass.range_constexpr(4):
                r_out[k] = s_wt[c_idx, chunk * 4 + k]
            wt_ptr = cute.make_ptr(
                Uint32,
                wt.toint() + (w_base_u32 + Int64(bx * 128 + c_idx) * wt_row_stride_u32 + Int64(by * 16 + chunk * 4)) * Int64(4),
                AddressSpace.gmem,
                assumed_align=16,
            )
            cute.copy(copy_128_u32, r_out, cute.make_tensor(wt_ptr, cute.make_layout(4)))

        sf_base_u32 = base // 128
        atom_sf = Int64(by) * (cols // 128) + bx
        atom_sft = Int64(bx) * (rows // 128) + by
        (sf + sf_base_u32 + atom_sf * 128 + tid).store(s_sf[tid])
        s_sft_u32 = cute.recast_tensor(s_sft_b, Uint32)
        (sft + sf_base_u32 + atom_sft * 128 + tid).store(s_sft_u32[tid])

    _kernel.set_name_prefix("cudnn")
