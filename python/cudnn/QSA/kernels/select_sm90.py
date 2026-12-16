# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hopper (SM90) QSA indexer scorer kernels and top-k wrapper."""

import hashlib
from pathlib import Path

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64
from cutlass.base_dsl.typing import Pointer
from cutlass.cute.runtime import (
    make_fake_compact_tensor,
    make_fake_stream,
    make_fake_tensor,
)
from cutlass.experimental import primitives as prims
from cutlass.experimental.cuda import tensor_map as tmap
from cuda.bindings import driver as cuda

from cudnn.frost.compiled_cache import compile_cached, template_key
from cudnn.frost.tile_dsl.barrier import MBarrier, PipelineState, Producer, advance
from cudnn.frost.tile_dsl.mma import mma_m16n8k16_f32, mma_m16n8k32_f32
from cudnn.frost.tile_dsl.pointwise import opaque_f32_zero
from cudnn.frost.tile_dsl.swizzle import swizzle_xor_128b
from cudnn.frost.tile_dsl.tma import TMA_L2_EVICT_LAST, opaque_i64
from cudnn.frost.tile_dsl.wgmma import wgmma_m64nNk16_f32, wgmma_smem_desc

from . import _sm90_ops
from ._sm90_ops import _cp_async_16_l2_256b, _select_f32, _select_i32

I32, I64, F32 = Int32, Int64, Float32
_D = 128
_TILE_K = 128
_WG_Q = 64
_WG_THREADS = 128

FROST_SOURCE_DIGEST = hashlib.sha256(Path(__file__).read_bytes() + Path(_sm90_ops.__file__).read_bytes()).hexdigest()


@cute.jit
def _word(ptr, offset: I64, ELEMENTS: cutlass.Constexpr[int]):
    return (ptr + offset).load(count=ELEMENTS, alignment=4 // ELEMENTS).bitcast(I32)[0]


@cute.jit
def _words4(ptr, offset: I64, ELEMENTS: cutlass.Constexpr[int]):
    return (ptr + offset).load(count=4 * ELEMENTS, alignment=16).bitcast(I32)


@cute.jit
def _prefix(n: I64, ratio: I32):
    whole = n // I64(ratio)
    tail = n - whole * I64(ratio)
    return I64(ratio) * whole * (whole - 1) // 2 + whole * (tail + 1)


@cute.jit
def _visible_blocks(pos_i64: I64, ratio: I32, n_blocks: I32) -> I32:
    # Compute in Int64 so large q_pos0 + row cannot overflow signed Int32 before division.
    vis = pos_i64 // I64(ratio)
    cap = I64(n_blocks)
    return I32(vis if vis < cap else cap)


def _view(cta_smem, offset, dtype, count, alignment=16):
    ptr = Pointer(cta_smem.data_ptr() + offset, dtype=dtype)
    return cutlass.Array(ptr.ir_value(), shape=count, dtype=dtype, alignment=alignment)


# ---------------------------------------------------------------------------
# Warp-MMA fallback scorer (short decode rows or >65535 batch)
# ---------------------------------------------------------------------------


@cute.kernel
def frost_qsa_select_score_sm90(
    q,
    k,
    w,
    cu,
    pos,
    offsets,
    cand,
    scale: F32,
    ratio: I32,
    HEADS: cutlass.Constexpr[int],
    K_VEC: cutlass.Constexpr[bool],
):
    lane = I32(cute.arch.thread_idx()[0] % 32)
    warp = I32(cute.arch.thread_idx()[0] // 32)
    tile, key_tile_y, batch_z = cute.arch.block_idx()
    grid_y = cute.arch.grid_dim()[1]
    grid_z = cute.arch.grid_dim()[2]
    group, col = lane // 4, lane % 4
    per_tile = cutlass.const_expr(max(1, 16 // HEADS))
    m_tiles = cutlass.const_expr(max(1, HEADS // 16))
    fp8 = cutlass.const_expr(q.element_type == cutlass.Float8E4M3FN)
    elements = cutlass.const_expr(4 if fp8 else 2)
    steps = cutlass.const_expr(4 if fp8 else 8)
    batch = I64(batch_z)
    while batch < k.shape[0]:
        first, end = cu[batch], cu[batch + 1]
        seq_len = end - first
        start = (I32(cute.arch.grid_dim()[0]) - 1 - I32(tile)) * per_tile
        origin = I32(0)
        if cutlass.const_expr(pos is not None):
            origin = pos[batch]
        max_visible = _visible_blocks(
            I64(origin) + cute.math.min(I64(start) + I64(per_tile), I64(seq_len)),
            ratio,
            I32(k.shape[1]),
        )
        if start < seq_len and I32(key_tile_y) * 128 + warp * 32 < max_visible:
            q_ptr, k_ptr = q.iterator.raw_ptr(), k.iterator.raw_ptr()
            a_words, weights = [], []
            for m in cutlass.range_constexpr(m_tiles):
                halves, wh = [], []
                for half in cutlass.range_constexpr(2):
                    mr = m * 16 + group + half * 8
                    local_row = I64(start) + I64(mr // HEADS)
                    live = local_row < I64(seq_len)
                    token = I64(first) + local_row
                    head = mr % HEADS
                    words = []
                    for step in cutlass.range_constexpr(steps):
                        for part in cutlass.range_constexpr(2):
                            d = col * 32 + (step * 2 + part) * elements
                            word = I32(0)
                            if live:
                                offset = token * q.stride[0] + I64(head) * q.stride[1] + d
                                word = _word(q_ptr, offset, elements)
                            words.append(word)
                    halves.append(words)
                    weight = F32(1)
                    if cutlass.const_expr(w is not None):
                        weight = F32(0)
                        if live:
                            weight = w[I32(token), head].to(F32)
                    wh.append(weight)
                a_words.append(halves)
                weights.append(wh)
            rows = []
            for half in cutlass.range_constexpr(2 if HEADS < 16 else 1):
                row_i64 = I64(start) + I64((group + half * 8) // HEADS)
                visible = _visible_blocks(I64(origin) + row_i64 + I64(1), ratio, I32(k.shape[1]))
                if row_i64 >= I64(seq_len):
                    visible = I32(0)
                base = offsets[batch] + _prefix(I64(origin) + row_i64, ratio) - _prefix(I64(origin), ratio)
                rows.append((visible, base))
            for key_tile in cutlass.range(key_tile_y, (max_visible + 127) // 128, grid_y, unroll=1):
                key0 = I32(key_tile) * 128 + warp * 32
                if key0 < max_visible:
                    for n in cutlass.range_constexpr(4):
                        key = cute.math.min(key0 + n * 8 + group, max_visible - 1)
                        k_row = (I64(batch) * k.shape[1] + key) * 128 + col * 32
                        k_words = []
                        if cutlass.const_expr(K_VEC):
                            for c in cutlass.range_constexpr(steps // 2):
                                vec = _words4(k_ptr, k_row + c * 4 * elements, elements)
                                for i in cutlass.range_constexpr(4):
                                    k_words.append(vec[i])
                        else:
                            for i in cutlass.range_constexpr(2 * steps):
                                k_words.append(_word(k_ptr, k_row + i * elements, elements))
                        accum = [[opaque_f32_zero() for _ in range(4)] for _ in range(m_tiles)]
                        for step in cutlass.range_constexpr(steps):
                            kw = [k_words[2 * step], k_words[2 * step + 1]]
                            for m in cutlass.range_constexpr(m_tiles):
                                lo, hi = a_words[m][0], a_words[m][1]
                                if cutlass.const_expr(fp8):
                                    c0, c1, c2, c3 = mma_m16n8k32_f32(
                                        lo[2 * step],
                                        hi[2 * step],
                                        lo[2 * step + 1],
                                        hi[2 * step + 1],
                                        *kw,
                                        *accum[m],
                                        ab_dtype=q.element_type,
                                    )
                                else:
                                    c0, c1, c2, c3 = mma_m16n8k16_f32(
                                        lo[2 * step],
                                        hi[2 * step],
                                        lo[2 * step + 1],
                                        hi[2 * step + 1],
                                        *kw,
                                        *accum[m],
                                        ab_dtype=q.element_type,
                                    )
                                accum[m] = [c0, c1, c2, c3]
                        for half in cutlass.range_constexpr(2 if HEADS < 16 else 1):
                            visible, base = rows[half]
                            for side in cutlass.range_constexpr(2):
                                value = F32(0)
                                for m in cutlass.range_constexpr(m_tiles):
                                    if cutlass.const_expr(HEADS < 16):
                                        value += cute.math.max(accum[m][half * 2 + side], 0.0) * weights[m][half]
                                    else:
                                        value += cute.math.max(accum[m][side], 0.0) * weights[m][0]
                                        value += cute.math.max(accum[m][2 + side], 0.0) * weights[m][1]
                                for shift in cutlass.range_constexpr((min(HEADS, 8)).bit_length() - 1):
                                    value += cute.arch.shuffle_sync_bfly(value, 4 << shift)
                                output_key = key0 + n * 8 + col * 2 + side
                                if group % min(HEADS, 8) == 0 and output_key < visible:
                                    cand[base + output_key] = value * scale
        batch += I64(grid_z)


frost_qsa_select_score_sm90.set_name_prefix("cudnn")


# ---------------------------------------------------------------------------
# TMA + WGMMA scorer (A = Q packed, B = K; zero-SMEM register epilogue)
# ---------------------------------------------------------------------------


@cute.jit
def _store_pair(cand_ptr, base: I64, key_g: I32, vis: I32, even, v0: F32, v1: F32):
    if key_g + 1 < vis:
        if even:
            (cand_ptr + base + key_g).store(cutlass.Vector.from_elements((v0, v1), F32), alignment=8)
        else:
            (cand_ptr + base + key_g).store(v0)
            (cand_ptr + base + key_g + 1).store(v1)
    elif key_g < vis:
        (cand_ptr + base + key_g).store(v0)


@cute.jit
def _reduce_store_wgmma(
    c,
    cand_ptr,
    w0_reg: F32,
    w1_reg: F32,
    base0: I64,
    base1: I64,
    vis0: I32,
    vis1: I32,
    k_base: I32,
    lane: I32,
    lwarp: I32,
    scale: F32,
    red_smem,
    bar_id: I32,
    HEADS: cutlass.Constexpr[int],
    HAS_W: cutlass.Constexpr[bool],
):
    """Reduce ReLU(Q @ K^T) * w across HEADS and store coalesced FP32 scores to cand."""
    if cutlass.const_expr(HEADS == 4):
        # Butterfly reduce-scatter across the 4 head-lanes (h_id = (lane // 4) & 3):
        # each head-lane owns one 8-key sub-group per 32-key block, so 16 lanes store
        # 32 contiguous floats (128 B sector) directly from registers.
        h_id = (lane // 4) & 3
        h_odd = (h_id & 1) != 0
        h_hi = (h_id & 2) != 0
        col_in_32 = h_id * 8 + (lane & 3) * 2
        b0_even = (base0 & I64(1)) == I64(0)
        b1_even = (base1 & I64(1)) == I64(0)
        for blk32 in cutlass.range_constexpr(_TILE_K // 32):
            g0 = blk32 * 4
            outs = []
            for slot_off in cutlass.range_constexpr(4):
                w_mul = w0_reg if cutlass.const_expr(slot_off < 2) else w1_reg
                x0 = cute.math.max(c[4 * (g0 + 0) + slot_off], F32(0.0))
                x1 = cute.math.max(c[4 * (g0 + 1) + slot_off], F32(0.0))
                x2 = cute.math.max(c[4 * (g0 + 2) + slot_off], F32(0.0))
                x3 = cute.math.max(c[4 * (g0 + 3) + slot_off], F32(0.0))
                if cutlass.const_expr(HAS_W):
                    x0, x1, x2, x3 = x0 * w_mul, x1 * w_mul, x2 * w_mul, x3 * w_mul
                sum_lo = _select_f32(h_odd, x1, x0) + cute.arch.shuffle_sync_bfly(_select_f32(h_odd, x0, x1), 4)
                sum_hi = _select_f32(h_odd, x3, x2) + cute.arch.shuffle_sync_bfly(_select_f32(h_odd, x2, x3), 4)
                res = (_select_f32(h_hi, sum_hi, sum_lo) + cute.arch.shuffle_sync_bfly(_select_f32(h_hi, sum_lo, sum_hi), 8)) * scale
                outs.append(res)
            key_g = k_base + blk32 * 32 + col_in_32
            _store_pair(cand_ptr, base0, key_g, vis0, b0_even, outs[0], outs[1])
            _store_pair(cand_ptr, base1, key_g, vis1, b1_even, outs[2], outs[3])
    elif cutlass.const_expr(HEADS == 8):
        # 8 head-lanes (lane // 4 in 0..7) hold one token per row half. Reduce across
        # offsets 4, 8, 16; each head-lane stores its own 8-key group so all 32 lanes
        # write 64 contiguous floats (256 B) per 64-key block.
        h_id = lane // 4
        col_in_64 = h_id * 8 + (lane & 3) * 2
        b0_even = (base0 & I64(1)) == I64(0)
        b1_even = (base1 & I64(1)) == I64(0)
        for blk64 in cutlass.range_constexpr(_TILE_K // 64):
            out0_a, out0_b, out1_a, out1_b = F32(0.0), F32(0.0), F32(0.0), F32(0.0)
            for sub in cutlass.range_constexpr(8):
                g = blk64 * 8 + sub
                v0a = cute.math.max(c[4 * g], F32(0.0))
                v0b = cute.math.max(c[4 * g + 1], F32(0.0))
                v1a = cute.math.max(c[4 * g + 2], F32(0.0))
                v1b = cute.math.max(c[4 * g + 3], F32(0.0))
                if cutlass.const_expr(HAS_W):
                    v0a, v0b = v0a * w0_reg, v0b * w0_reg
                    v1a, v1b = v1a * w1_reg, v1b * w1_reg
                for sh in cutlass.range_constexpr(3):
                    off = 4 << sh
                    v0a = v0a + cute.arch.shuffle_sync_bfly(v0a, off)
                    v0b = v0b + cute.arch.shuffle_sync_bfly(v0b, off)
                    v1a = v1a + cute.arch.shuffle_sync_bfly(v1a, off)
                    v1b = v1b + cute.arch.shuffle_sync_bfly(v1b, off)
                if h_id == sub:
                    out0_a, out0_b = v0a * scale, v0b * scale
                    out1_a, out1_b = v1a * scale, v1b * scale
            key_g = k_base + blk64 * 64 + col_in_64
            _store_pair(cand_ptr, base0, key_g, vis0, b0_even, out0_a, out0_b)
            _store_pair(cand_ptr, base1, key_g, vis1, b1_even, out1_a, out1_b)
    elif cutlass.const_expr(HEADS == 16):
        # One warp owns all 16 heads of one token (row0 = heads 0..7, row1 = heads 8..15).
        h_id = lane // 4
        col_in_64 = h_id * 8 + (lane & 3) * 2
        b0_even = (base0 & I64(1)) == I64(0)
        for blk64 in cutlass.range_constexpr(_TILE_K // 64):
            out_a, out_b = F32(0.0), F32(0.0)
            for sub in cutlass.range_constexpr(8):
                g = blk64 * 8 + sub
                v0a = cute.math.max(c[4 * g], F32(0.0))
                v0b = cute.math.max(c[4 * g + 1], F32(0.0))
                v1a = cute.math.max(c[4 * g + 2], F32(0.0))
                v1b = cute.math.max(c[4 * g + 3], F32(0.0))
                if cutlass.const_expr(HAS_W):
                    va = v0a * w0_reg + v1a * w1_reg
                    vb = v0b * w0_reg + v1b * w1_reg
                else:
                    va = v0a + v1a
                    vb = v0b + v1b
                for sh in cutlass.range_constexpr(3):
                    off = 4 << sh
                    va = va + cute.arch.shuffle_sync_bfly(va, off)
                    vb = vb + cute.arch.shuffle_sync_bfly(vb, off)
                if h_id == sub:
                    out_a, out_b = va * scale, vb * scale
            key_g = k_base + blk64 * 64 + col_in_64
            _store_pair(cand_ptr, base0, key_g, vis0, b0_even, out_a, out_b)
    else:
        # HEADS in (32, 64): each warp reduces its 16 heads into red_smem [4 warps, 128 keys],
        # then the warpgroup sums across warps per token and writes coalesced 128-key rows.
        h_id = lane // 4
        col_in_64 = h_id * 8 + (lane & 3) * 2
        for blk64 in cutlass.range_constexpr(_TILE_K // 64):
            out_a, out_b = F32(0.0), F32(0.0)
            for sub in cutlass.range_constexpr(8):
                g = blk64 * 8 + sub
                v0a = cute.math.max(c[4 * g], F32(0.0))
                v0b = cute.math.max(c[4 * g + 1], F32(0.0))
                v1a = cute.math.max(c[4 * g + 2], F32(0.0))
                v1b = cute.math.max(c[4 * g + 3], F32(0.0))
                if cutlass.const_expr(HAS_W):
                    va = v0a * w0_reg + v1a * w1_reg
                    vb = v0b * w0_reg + v1b * w1_reg
                else:
                    va = v0a + v1a
                    vb = v0b + v1b
                for sh in cutlass.range_constexpr(3):
                    off = 4 << sh
                    va = va + cute.arch.shuffle_sync_bfly(va, off)
                    vb = vb + cute.arch.shuffle_sync_bfly(vb, off)
                if h_id == sub:
                    out_a, out_b = va, vb
            k_slot = blk64 * 64 + col_in_64
            red_smem[lwarp * _TILE_K + k_slot] = out_a
            red_smem[lwarp * _TILE_K + k_slot + 1] = out_b
        prims.barrier_cta_sync(bar_id, thread_count=_WG_THREADS)
        ltid = lwarp * 32 + lane
        if cutlass.const_expr(HEADS == 32):
            # Warps (0, 1) -> token 0; warps (2, 3) -> token 1.
            key_g = k_base + ltid
            t0_v = (red_smem[ltid] + red_smem[_TILE_K + ltid]) * scale
            t1_v = (red_smem[2 * _TILE_K + ltid] + red_smem[3 * _TILE_K + ltid]) * scale
            if key_g < vis0:
                (cand_ptr + base0 + key_g).store(t0_v)
            if key_g < vis1:
                (cand_ptr + base1 + key_g).store(t1_v)
        else:
            # HEADS == 64: all 4 warps -> single token owned by this warpgroup.
            key_g = k_base + ltid
            tv = (red_smem[ltid] + red_smem[_TILE_K + ltid] + red_smem[2 * _TILE_K + ltid] + red_smem[3 * _TILE_K + ltid]) * scale
            if key_g < vis0:
                (cand_ptr + base0 + key_g).store(tv)
        prims.barrier_cta_sync(bar_id, thread_count=_WG_THREADS)


@cute.jit
def _widen_e4m3x8_gmem_to_f16_smem(gmem_src, smem_dst, live_i32: I32):
    """Load 8 E4M3 elements (8 B) from global memory (zero-filled if live==0) and store 8 exact FP16 elements (16 B) to SMEM."""
    prims.inline_ptx(
        "{ .reg .b32 x0, x1, y0, y1, y2, y3; .reg .b16 p0, p1, p2, p3; .reg .pred live;"
        " setp.ne.u32 live, $2, 0; mov.b32 x0, 0; mov.b32 x1, 0;"
        " @live ld.global.nc.v2.b32 {x0, x1}, [$0];"
        " mov.b32 {p0, p1}, x0; mov.b32 {p2, p3}, x1;"
        " cvt.rn.f16x2.e4m3x2 y0, p0; cvt.rn.f16x2.e4m3x2 y1, p1;"
        " cvt.rn.f16x2.e4m3x2 y2, p2; cvt.rn.f16x2.e4m3x2 y3, p3;"
        " st.shared.v4.b32 [$1], {y0, y1, y2, y3}; }",
        read_only_args=[gmem_src.toint(), smem_dst.toint(), live_i32],
    )


@cute.jit
def _widen_chunk_16b_to_f16(raw_base, dst_base, row: I32, ch16: I32):
    src_col_b = (ch16 ^ (row & 7)) << 4
    src_ptr = raw_base + (row * 128 + src_col_b)
    # ch16 in 0..3 -> slab 0 (dst chunks 2*ch16, 2*ch16+1); ch16 in 4..7 -> slab 1.
    slab = ch16 >> 2
    c_lo = ((ch16 & 3) << 1) ^ (row & 7)
    c_hi = (((ch16 & 3) << 1) | 1) ^ (row & 7)
    dst_row = dst_base + (slab * (_TILE_K * 64) + row * 64)
    dst_lo = dst_row + c_lo * 8
    dst_hi = dst_row + c_hi * 8
    prims.inline_ptx(
        "{ .reg .b32 x0, x1, x2, x3, y0, y1, y2, y3; .reg .b16 p0, p1, p2, p3;"
        " ld.shared.v4.b32 {x0, x1, x2, x3}, [$0];"
        " mov.b32 {p0, p1}, x0; mov.b32 {p2, p3}, x1;"
        " cvt.rn.f16x2.e4m3x2 y0, p0; cvt.rn.f16x2.e4m3x2 y1, p1;"
        " cvt.rn.f16x2.e4m3x2 y2, p2; cvt.rn.f16x2.e4m3x2 y3, p3;"
        " st.shared.v4.b32 [$1], {y0, y1, y2, y3};"
        " mov.b32 {p0, p1}, x2; mov.b32 {p2, p3}, x3;"
        " cvt.rn.f16x2.e4m3x2 y0, p0; cvt.rn.f16x2.e4m3x2 y1, p1;"
        " cvt.rn.f16x2.e4m3x2 y2, p2; cvt.rn.f16x2.e4m3x2 y3, p3;"
        " st.shared.v4.b32 [$2], {y0, y1, y2, y3}; }",
        read_only_args=[src_ptr.toint(), dst_lo.toint(), dst_hi.toint()],
    )


@cute.jit
def _widen_e4m3_raw_smem_to_f16_sw128(raw_k_smem, f16_k_smem, wid: I32, lane: I32):
    """Widen a 128x128 E4M3 SW128 SMEM tile into two 128x64 FP16 SW128 slabs using 3 warps (wid in 0, 1, 2)."""
    # Rolled 10-iteration loop + partial tail keeps WG0 within its register budget without spilling,
    # and XORing row bit 0 with ch16>>2 removes 2-way STS.128 bank conflicts across the two slabs.
    w_tid = wid * 32 + lane
    raw_base = raw_k_smem.data_ptr()
    dst_base = f16_k_smem.data_ptr()
    ch16 = w_tid & 7
    row_xor = ch16 >> 2
    row_base = w_tid >> 3
    for it in cutlass.range(10, unroll=1):
        row = (row_base + it * 12) ^ row_xor
        _widen_chunk_16b_to_f16(raw_base, dst_base, row, ch16)
    if w_tid < 64:
        row = (row_base + 120) ^ row_xor
        _widen_chunk_16b_to_f16(raw_base, dst_base, row, ch16)


@cute.jit
def _widen_e4m3_gmem_row_to_f16_sw128(k_ptr, f16_k_smem, batch: I32, k_row0: I32, n_blocks: I32, ltid: I32):
    """Load 128 unaligned E4M3 K rows from GMEM (scalar-safe) and widen to two 128x64 FP16 SW128 slabs using all 128 threads of WG0."""
    for it in cutlass.range(128, unroll=4):
        idx = it * 128 + ltid
        row = idx >> 7
        d = idx & 127
        g_row = k_row0 + row
        val = cutlass.Float16(0.0)
        if g_row < n_blocks:
            val = (k_ptr + ((I64(batch) * I64(n_blocks) + I64(g_row)) * 128 + d)).load().to(cutlass.Float16)
        slab = d >> 6
        swz_col = swizzle_xor_128b(row, d & 63, elem_bytes=2)
        f16_k_smem[slab * (_TILE_K * 64) + row * 64 + swz_col] = val


@cute.jit
def _load_half_gmem_row_to_sw128(k_ptr, k_smem, batch: I32, k_row0: I32, n_blocks: I32, ltid: I32, dtype: cutlass.Constexpr):
    """Load 128 unaligned BF16/FP16 K rows from GMEM (scalar-safe) into two 128x64 SW128 slabs using all 128 threads of WG0."""
    for it in cutlass.range(128, unroll=4):
        idx = it * 128 + ltid
        row = idx >> 7
        d = idx & 127
        g_row = k_row0 + row
        val = dtype(0.0)
        if g_row < n_blocks:
            val = (k_ptr + ((I64(batch) * I64(n_blocks) + I64(g_row)) * 128 + d)).load()
        slab = d >> 6
        swz_col = swizzle_xor_128b(row, d & 63, elem_bytes=2)
        k_smem[slab * (_TILE_K * 64) + row * 64 + swz_col] = val


@cute.jit
def _wgmma_score_body(
    q,
    k,
    k_desc_ptr,
    w,
    cu,
    pos,
    offsets,
    cand,
    scale: F32,
    ratio: I32,
    n_blocks: I32,
    HEADS: cutlass.Constexpr[int],
    NUM_CWG: cutlass.Constexpr[int],
    K_STG: cutlass.Constexpr[int],
    Q_ALIGN16: cutlass.Constexpr[bool],
    K_ALIGN16: cutlass.Constexpr[bool],
):
    dtype = q.element_type
    fp8 = cutlass.const_expr(dtype == cutlass.Float8E4M3FN)
    # Hopper FP8 WGMMA uses ~14-bit internal accumulation; widen E4M3 inputs to exact FP16 in SMEM
    # so every dtype runs IEEE-754 FP32-accumulated m64n128k16 WGMMA with full precision.
    mma_dtype = cutlass.Float16 if fp8 else dtype
    slabs = 2
    slab_cols = 64
    tile_q = cutlass.const_expr(NUM_CWG * _WG_Q)
    threads = cutlass.const_expr((NUM_CWG + 1) * _WG_THREADS)
    tokens_per_cta = cutlass.const_expr(tile_q // HEADS)
    c_slots = cutlass.const_expr(_TILE_K // 2)
    k_steps = 8
    has_w = cutlass.const_expr(w is not None)
    needs_red = cutlass.const_expr(HEADS >= 32)
    use_raw_ring = cutlass.const_expr(fp8 and K_ALIGN16)
    raw_stages = 2 if use_raw_ring else 0

    q_bytes = tile_q * _D * 2
    k_stage_bytes = _TILE_K * _D * 2
    raw_stage_bytes = _TILE_K * _D if use_raw_ring else 0
    w_bytes = tile_q * 4 if has_w else 0
    red_per_wg = 4 * _TILE_K * 4 if needs_red else 0
    off_q = 0
    off_k = off_q + q_bytes
    off_raw = off_k + K_STG * k_stage_bytes
    off_w = off_raw + raw_stages * raw_stage_bytes
    off_red = (off_w + w_bytes + 15) // 16 * 16
    off_bars = (off_red + NUM_CWG * red_per_wg + 15) // 16 * 16
    n_bars = 2 * K_STG + (2 * raw_stages if use_raw_ring else 0)
    smem_bytes = (off_bars + 8 * n_bars + 1023) // 1024 * 1024

    tid = I32(cute.arch.thread_idx()[0])
    wg = cute.arch.make_warp_uniform(tid // _WG_THREADS)
    ltid = tid % _WG_THREADS
    lwarp = cute.arch.make_warp_uniform(ltid // 32)
    lane = ltid % 32
    tile_x, batch_z, _ = cute.arch.block_idx()
    grid_x = I32(cute.arch.grid_dim()[0])

    cta_smem = cutlass.Array(cutlass.Uint8, smem_bytes, alignment=1024, space=cutlass.AddressSpace.smem)
    k_full_init = 96 if use_raw_ring else (1 if K_ALIGN16 else _WG_THREADS)
    k_full_prod = Producer.TMA_LOAD if (K_ALIGN16 and not fp8) else Producer.THREAD
    k_full = MBarrier(
        _view(cta_smem, off_bars, I64, K_STG, alignment=8),
        stages=K_STG,
        init_count=k_full_init,
        producer=k_full_prod,
        try_wait=True,
    )
    k_empty = MBarrier(
        _view(cta_smem, off_bars + 8 * K_STG, I64, K_STG, alignment=8),
        stages=K_STG,
        init_count=NUM_CWG * _WG_THREADS,
        producer=Producer.THREAD,
        try_wait=True,
    )
    if cutlass.const_expr(use_raw_ring):
        raw_full = MBarrier(
            _view(cta_smem, off_bars + 16 * K_STG, I64, raw_stages, alignment=8),
            stages=raw_stages,
            init_count=1,
            producer=Producer.TMA_LOAD,
            try_wait=True,
        )
        raw_empty = MBarrier(
            _view(cta_smem, off_bars + 16 * K_STG + 8 * raw_stages, I64, raw_stages, alignment=8),
            stages=raw_stages,
            init_count=96,
            producer=Producer.THREAD,
            try_wait=True,
        )

    # Launch the latest (heaviest) token tiles first to avoid tail imbalance.
    start_i64 = I64(grid_x - 1 - I32(tile_x)) * I64(tokens_per_cta)
    batch = I32(batch_z)
    first, end = cu[batch], cu[batch + 1]
    seq_len_i64 = I64(end - first)
    origin = I32(0)
    if cutlass.const_expr(pos is not None):
        origin = pos[batch]
    max_visible = _visible_blocks(
        I64(origin) + cute.math.min(start_i64 + I64(tokens_per_cta), seq_len_i64),
        ratio,
        n_blocks,
    )

    if start_i64 < seq_len_i64 and max_visible > 0:
        if tid == 0:
            for st in cutlass.range_constexpr(K_STG):
                k_full[st].init()
                k_empty[st].init()
            if cutlass.const_expr(use_raw_ring):
                for st in cutlass.range_constexpr(raw_stages):
                    raw_full[st].init()
                    raw_empty[st].init()
        prims.fence_mbarrier_init()

        q_smem = _view(cta_smem, off_q, mma_dtype, tile_q * _D, alignment=1024)
        q_ptr = q.iterator.raw_ptr()
        q_s0, q_s1 = q.stride[0], q.stride[1]

        if cutlass.const_expr(fp8):
            if cutlass.const_expr(Q_ALIGN16):
                # 16 chunks of 8 E4M3 elems per row -> widen 8 E4M3 (8B) to 8 FP16 (16B) directly into SW128 slabs.
                total_chunks = cutlass.const_expr(tile_q * 16)
                for it in cutlass.range_constexpr((total_chunks + threads - 1) // threads):
                    c_idx = it * threads + tid
                    if c_idx < total_chunks:
                        r = c_idx >> 4
                        ch = c_idx & 15
                        local_row = start_i64 + I64(r // HEADS)
                        head = r % HEADS
                        live = local_row < seq_len_i64
                        safe_tok = _select_i32(live, I32(I64(first) + local_row), first)
                        src_off = I64(safe_tok) * q_s0 + I64(head) * q_s1 + ch * 8
                        slab = ch >> 3
                        swz_col = swizzle_xor_128b(r, (ch & 7) * 8, elem_bytes=2)
                        dst_off = slab * (tile_q * 64) + r * 64 + swz_col
                        _widen_e4m3x8_gmem_to_f16_smem(q_ptr + src_off, q_smem.data_ptr() + dst_off, _select_i32(live, 1, 0))
            else:
                total_elems = cutlass.const_expr(tile_q * _D)
                for it in cutlass.range_constexpr((total_elems + threads - 1) // threads):
                    idx = it * threads + tid
                    if idx < total_elems:
                        r = idx // _D
                        d = idx - r * _D
                        local_row = start_i64 + I64(r // HEADS)
                        head = r % HEADS
                        val = mma_dtype(0)
                        if local_row < seq_len_i64:
                            val = (q_ptr + ((I64(first) + local_row) * q_s0 + I64(head) * q_s1 + d)).load().to(mma_dtype)
                        slab = d // 64
                        in_slab = d - slab * 64
                        swz_col = swizzle_xor_128b(r, in_slab, elem_bytes=2)
                        q_smem[slab * (tile_q * 64) + r * 64 + swz_col] = val
        elif cutlass.const_expr(Q_ALIGN16):
            total_chunks = cutlass.const_expr(tile_q * slabs * 8)
            for it in cutlass.range_constexpr((total_chunks + threads - 1) // threads):
                c_idx = it * threads + tid
                if c_idx < total_chunks:
                    slab = c_idx // (tile_q * 8)
                    rem = c_idx - slab * (tile_q * 8)
                    r = rem // 8
                    ch = rem - r * 8
                    local_row = start_i64 + I64(r // HEADS)
                    head = r % HEADS
                    live = local_row < seq_len_i64
                    safe_tok = _select_i32(live, I32(I64(first) + local_row), first)
                    copy_bytes = _select_i32(live, 16, 0)
                    src_off = I64(safe_tok) * q_s0 + I64(head) * q_s1 + slab * slab_cols + ch * 8
                    swz_col = swizzle_xor_128b(r, ch * 8, elem_bytes=2)
                    _cp_async_16_l2_256b(q_smem.subview(slab * (tile_q * slab_cols) + r * slab_cols + swz_col), q_ptr + src_off, copy_bytes)
            prims.cp_async_commit_group()
            prims.cp_async_wait_group(0)
        else:
            total_elems = cutlass.const_expr(tile_q * _D)
            for it in cutlass.range_constexpr((total_elems + threads - 1) // threads):
                idx = it * threads + tid
                if idx < total_elems:
                    r = idx // _D
                    d = idx - r * _D
                    local_row = start_i64 + I64(r // HEADS)
                    head = r % HEADS
                    val = mma_dtype(0)
                    if local_row < seq_len_i64:
                        val = (q_ptr + ((I64(first) + local_row) * q_s0 + I64(head) * q_s1 + d)).load()
                    slab = d // slab_cols
                    in_slab = d - slab * slab_cols
                    swz_col = swizzle_xor_128b(r, in_slab, elem_bytes=2)
                    q_smem[slab * (tile_q * slab_cols) + r * slab_cols + swz_col] = val

        if cutlass.const_expr(has_w):
            w_smem = _view(cta_smem, off_w, F32, tile_q, alignment=16)
            if tid < tile_q:
                local_row = start_i64 + I64(tid // HEADS)
                head = tid % HEADS
                w_val = F32(0.0)
                if local_row < seq_len_i64:
                    w_val = w[I32(I64(first) + local_row), head].to(F32)
                w_smem[tid] = w_val

        prims.fence_proxy(prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta)
        prims.barrier_cta_sync(0, thread_count=threads)

        n_k_tiles = (max_visible + _TILE_K - 1) // _TILE_K

        if wg == 0:
            # 3 CWGs: 32 + 3*160 = 512 regs/warpgroup-slot (65536 == SM register file).
            prims.setmaxregister(32 if NUM_CWG == 3 else 40, prims.SetMaxRegisterAction.DECREASE)
            if cutlass.const_expr(not K_ALIGN16):
                # Scalar GMEM load into the exact same SW128 SMEM layout so unaligned kbar matches aligned bitwise.
                k_ptr = k.iterator.raw_ptr()
                k_state = PipelineState.start(phase=1)
                for kt in cutlass.range(n_k_tiles, unroll=1):
                    k_row0 = kt * _TILE_K
                    st = k_state.idx
                    k_empty[st].wait(k_state.phase)
                    k_stage = _view(cta_smem, off_k + st * k_stage_bytes, mma_dtype, _TILE_K * _D, alignment=1024)
                    if cutlass.const_expr(fp8):
                        _widen_e4m3_gmem_row_to_f16_sw128(k_ptr, k_stage, batch, k_row0, n_blocks, ltid)
                    else:
                        _load_half_gmem_row_to_sw128(k_ptr, k_stage, batch, k_row0, n_blocks, ltid, mma_dtype)
                    prims.fence_proxy(prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta)
                    k_full[st].arrive()
                    k_state = advance(k_state, K_STG)
            elif cutlass.const_expr(fp8):
                if lwarp == 0:
                    raw_state = PipelineState.start(phase=1)
                    hint = opaque_i64(TMA_L2_EVICT_LAST)
                    for kt in cutlass.range(n_k_tiles, unroll=1):
                        k_row0 = kt * _TILE_K
                        rst = raw_state.idx
                        raw_empty[rst].wait(raw_state.phase)
                        if prims.elect_sync():
                            prims.mbarrier_arrive_expect_tx(raw_full[rst].smem_ptr, raw_stage_bytes)
                            raw_stage = _view(cta_smem, off_raw + rst * raw_stage_bytes, dtype, _TILE_K * _D, alignment=1024)
                            prims.cp_async_bulk_tensor_shared_cta_global(
                                raw_stage,
                                k_desc_ptr,
                                (I32(0), k_row0, batch),
                                raw_full[rst].smem_ptr,
                                l2_cache_hint=hint,
                            )
                        raw_state = advance(raw_state, raw_stages)
                else:
                    wid = lwarp - 1
                    raw_state = PipelineState.start(phase=0)
                    k_state = PipelineState.start(phase=1)
                    for _kt in cutlass.range(n_k_tiles, unroll=1):
                        rst = raw_state.idx
                        st = k_state.idx
                        raw_full[rst].wait(raw_state.phase)
                        k_empty[st].wait(k_state.phase)
                        raw_stage = _view(cta_smem, off_raw + rst * raw_stage_bytes, dtype, _TILE_K * _D, alignment=1024)
                        k_stage = _view(cta_smem, off_k + st * k_stage_bytes, mma_dtype, _TILE_K * _D, alignment=1024)
                        _widen_e4m3_raw_smem_to_f16_sw128(raw_stage, k_stage, wid, lane)
                        prims.fence_proxy(prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta)
                        raw_empty[rst].arrive()
                        k_full[st].arrive()
                        raw_state = advance(raw_state, raw_stages)
                        k_state = advance(k_state, K_STG)
            elif ltid < 32:
                k_state = PipelineState.start(phase=1)
                hint = opaque_i64(TMA_L2_EVICT_LAST)
                for kt in cutlass.range(n_k_tiles, unroll=1):
                    k_row0 = kt * _TILE_K
                    st = k_state.idx
                    k_empty[st].wait(k_state.phase)
                    if prims.elect_sync():
                        prims.mbarrier_arrive_expect_tx(k_full[st].smem_ptr, k_stage_bytes)
                        k_stage = _view(cta_smem, off_k + st * k_stage_bytes, mma_dtype, _TILE_K * _D, alignment=1024)
                        for s in cutlass.range_constexpr(slabs):
                            prims.cp_async_bulk_tensor_shared_cta_global(
                                k_stage.subview(s * _TILE_K * slab_cols),
                                k_desc_ptr,
                                (s * slab_cols, k_row0, batch),
                                k_full[st].smem_ptr,
                                l2_cache_hint=hint,
                            )
                    k_state = advance(k_state, K_STG)
        else:
            prims.setmaxregister(160 if NUM_CWG == 3 else 232, prims.SetMaxRegisterAction.INCREASE)
            cwg = wg - 1
            q_desc_base = wgmma_smem_desc(q_smem, leading_byte_offset=16, stride_byte_offset=1024) + cwg * (_WG_Q * 8)
            zeros_c = cutlass.Vector.from_elements((F32(0.0),) * c_slots, F32)

            w0_reg, w1_reg = F32(1.0), F32(1.0)
            if cutlass.const_expr(has_w):
                w_smem = _view(cta_smem, off_w, F32, tile_q, alignment=16)
                r0_q = cwg * _WG_Q + lwarp * 16 + lane // 4
                w0_reg = w_smem[r0_q]
                w1_reg = w_smem[r0_q + 8]

            origin_i64 = I64(origin)
            pref_origin = _prefix(origin_i64, ratio)
            batch_off = offsets[batch]

            if cutlass.const_expr(HEADS == 4):
                row_tok0 = start_i64 + I64(cwg * 16 + lwarp * 4 + lane // 16)
                row_tok1 = row_tok0 + I64(2)
            elif cutlass.const_expr(HEADS == 8):
                row_tok0 = start_i64 + I64(cwg * 8 + lwarp * 2)
                row_tok1 = row_tok0 + I64(1)
            elif cutlass.const_expr(HEADS == 16):
                row_tok0 = start_i64 + I64(cwg * 4 + lwarp)
                row_tok1 = row_tok0
            elif cutlass.const_expr(HEADS == 32):
                row_tok0 = start_i64 + I64(cwg * 2)
                row_tok1 = row_tok0 + I64(1)
            else:
                row_tok0 = start_i64 + I64(cwg)
                row_tok1 = row_tok0

            vis0 = _visible_blocks(origin_i64 + row_tok0 + I64(1), ratio, n_blocks)
            if row_tok0 >= seq_len_i64:
                vis0 = I32(0)
            base0 = batch_off + _prefix(origin_i64 + row_tok0, ratio) - pref_origin

            vis1 = _visible_blocks(origin_i64 + row_tok1 + I64(1), ratio, n_blocks)
            if row_tok1 >= seq_len_i64:
                vis1 = I32(0)
            base1 = batch_off + _prefix(origin_i64 + row_tok1, ratio) - pref_origin

            red_smem = _view(cta_smem, off_red + cwg * red_per_wg, F32, 4 * _TILE_K if needs_red else 4, alignment=16)
            bar_id = I32(2) + cwg

            cand_ptr = cand.iterator.raw_ptr()
            k_state = PipelineState.start(phase=0)
            for kt in cutlass.range(n_k_tiles, unroll=1):
                st = k_state.idx
                k_full[st].wait(k_state.phase)
                k_stage = _view(cta_smem, off_k + st * k_stage_bytes, mma_dtype, _TILE_K * _D, alignment=1024)
                k_desc = wgmma_smem_desc(k_stage, leading_byte_offset=16, stride_byte_offset=1024)
                c = zeros_c
                prims.wgmma_fence_aligned()
                for kk in cutlass.range_constexpr(k_steps):
                    q_off = (kk // 4) * (tile_q * 8) + (kk % 4) * 2
                    k_off = (kk // 4) * (_TILE_K * 8) + (kk % 4) * 2
                    c = wgmma_m64nNk16_f32(c, q_desc_base + q_off, k_desc + k_off, mma_dtype, accumulate=kk != 0)
                prims.wgmma_commit_group_sync_aligned()
                prims.wgmma_wait_group_sync_aligned(0)
                k_empty[st].arrive()
                k_state = advance(k_state, K_STG)

                _reduce_store_wgmma(
                    c,
                    cand_ptr,
                    w0_reg,
                    w1_reg,
                    base0,
                    base1,
                    vis0,
                    vis1,
                    kt * _TILE_K,
                    lane,
                    lwarp,
                    scale,
                    red_smem,
                    bar_id,
                    HEADS,
                    has_w,
                )


@cute.kernel
def frost_qsa_select_score_wgmma_sm90(
    q,
    k_desc: cutlass.GridConstant[tmap.TensorMap],
    w,
    cu,
    pos,
    offsets,
    cand,
    scale: F32,
    ratio: I32,
    n_blocks: I32,
    HEADS: cutlass.Constexpr[int],
    NUM_CWG: cutlass.Constexpr[int],
    K_STG: cutlass.Constexpr[int],
    Q_ALIGN16: cutlass.Constexpr[bool],
):
    _wgmma_score_body(
        q,
        None,
        k_desc.get_ptr(),
        w,
        cu,
        pos,
        offsets,
        cand,
        scale,
        ratio,
        n_blocks,
        HEADS,
        NUM_CWG,
        K_STG,
        Q_ALIGN16,
        True,
    )


frost_qsa_select_score_wgmma_sm90.set_name_prefix("cudnn")


@cute.kernel
def frost_qsa_select_score_wgmma_unaligned_sm90(
    q,
    k,
    w,
    cu,
    pos,
    offsets,
    cand,
    scale: F32,
    ratio: I32,
    n_blocks: I32,
    HEADS: cutlass.Constexpr[int],
    NUM_CWG: cutlass.Constexpr[int],
    K_STG: cutlass.Constexpr[int],
    Q_ALIGN16: cutlass.Constexpr[bool],
):
    _wgmma_score_body(
        q,
        k,
        None,
        w,
        cu,
        pos,
        offsets,
        cand,
        scale,
        ratio,
        n_blocks,
        HEADS,
        NUM_CWG,
        K_STG,
        Q_ALIGN16,
        False,
    )


frost_qsa_select_score_wgmma_unaligned_sm90.set_name_prefix("cudnn")


# ---------------------------------------------------------------------------
# Host launchers and cached compilers
# ---------------------------------------------------------------------------


@cute.jit
def _host(
    q,
    k,
    w,
    cu,
    pos,
    offsets,
    cand,
    scale: F32,
    ratio: I32,
    max_q: I32,
    grid_y: I32,
    stream: cuda.CUstream,
    HEADS: cutlass.Constexpr[int],
    K_VEC: cutlass.Constexpr[bool],
):
    frost_qsa_select_score_sm90(q, k, w, cu, pos, offsets, cand, scale, ratio, HEADS, K_VEC).launch(
        grid=(
            cute.ceil_div(max_q, max(1, 16 // HEADS)),
            cute.math.max(cute.math.min(grid_y, cute.math.min((I32(k.shape[1]) + I32(127)) // I32(128), I32(65535))), I32(1)),
            cute.math.min(I32(k.shape[0]), I32(65535)),
        ),
        block=(128, 1, 1),
        stream=stream,
    )


@cute.jit
def _host_wgmma(
    q,
    k,
    w,
    cu,
    pos,
    offsets,
    cand,
    scale: F32,
    ratio: I32,
    max_q: I32,
    stream: cuda.CUstream,
    HEADS: cutlass.Constexpr[int],
    NUM_CWG: cutlass.Constexpr[int],
    K_STG: cutlass.Constexpr[int],
    Q_ALIGN16: cutlass.Constexpr[bool],
    K_ALIGN16: cutlass.Constexpr[bool],
):
    tokens_per_cta = cutlass.const_expr((NUM_CWG * _WG_Q) // HEADS)
    grid = (cute.ceil_div(max_q, tokens_per_cta), I32(k.shape[0]), 1)
    block = ((NUM_CWG + 1) * _WG_THREADS, 1, 1)
    if cutlass.const_expr(K_ALIGN16):
        slab_cols = cutlass.const_expr(128 if k.element_type == cutlass.Float8E4M3FN else 64)
        k_desc = tmap.create_tensor_map_tiled_from_view(
            k,
            box_dims=(1, _TILE_K, slab_cols),
            stride_order=(2, 1, 0),
            swizzle=tmap.TensorMapSwizzle.s128b,
        )
        frost_qsa_select_score_wgmma_sm90(
            q,
            k_desc,
            w,
            cu,
            pos,
            offsets,
            cand,
            scale,
            ratio,
            I32(k.shape[1]),
            HEADS,
            NUM_CWG,
            K_STG,
            Q_ALIGN16,
        ).launch(grid=grid, block=block, stream=stream)
    else:
        frost_qsa_select_score_wgmma_unaligned_sm90(
            q,
            k,
            w,
            cu,
            pos,
            offsets,
            cand,
            scale,
            ratio,
            I32(k.shape[1]),
            HEADS,
            NUM_CWG,
            K_STG,
            Q_ALIGN16,
        ).launch(grid=grid, block=block, stream=stream)


def _compact(dtype, shape, align=4):
    return make_fake_compact_tensor(
        dtype,
        shape,
        stride_order=tuple(reversed(range(len(shape)))),
        assumed_align=align,
    )


def compile_score(heads, dtype, weight_dtype, has_pos, k_vec=False):
    total, batch, blocks, prefixes = (cute.sym_int64() for _ in range(4))
    q = make_fake_tensor(
        dtype,
        (total, heads, 128),
        (cute.sym_int64(), cute.sym_int64(), 1),
        assumed_align=dtype.width // 8,
    )
    w = (
        None
        if weight_dtype is None
        else make_fake_tensor(
            weight_dtype,
            (total, heads),
            (cute.sym_int64(), cute.sym_int64()),
            assumed_align=weight_dtype.width // 8,
        )
    )
    key = template_key(
        globals(),
        dict(heads=heads, dtype=str(dtype), weights=str(weight_dtype), has_pos=has_pos, k_vec=k_vec),
        "compile_score",
    )
    return compile_cached(
        _host,
        q,
        _compact(dtype, (batch, blocks, 128), 16 if k_vec else dtype.width // 8),
        w,
        _compact(I32, (prefixes,)),
        _compact(I32, (batch,)) if has_pos else None,
        _compact(I64, (prefixes,), 8),
        _compact(F32, (cute.sym_int64(),)),
        F32(1),
        I32(4),
        I32(1),
        I32(1),
        make_fake_stream(use_tvm_ffi_env_stream=False),
        heads,
        k_vec,
        options="--enable-tvm-ffi --gpu-arch=sm_90a",
        cache_key=key,
        symbol="qsa_select_score_sm90",
    )


def compile_score_wgmma(heads, dtype, weight_dtype, has_pos, q_align16=True, k_align16=True):
    fp8 = dtype == cutlass.Float8E4M3FN
    num_cwg = 3
    # 3 CWGs: Q (FP16/BF16) = 48 KB; K stage = 32 KB; aligned FP8 adds 2x16 KB raw ring (total 176 KB at 3 stages).
    k_stg = 3 if (fp8 and k_align16) else 4
    total, batch, blocks, prefixes = (cute.sym_int64() for _ in range(4))
    q = make_fake_tensor(
        dtype,
        (total, heads, 128),
        (cute.sym_int64(), cute.sym_int64(), 1),
        assumed_align=16 if q_align16 else dtype.width // 8,
    )
    w = (
        None
        if weight_dtype is None
        else make_fake_tensor(
            weight_dtype,
            (total, heads),
            (cute.sym_int64(), cute.sym_int64()),
            assumed_align=weight_dtype.width // 8,
        )
    )
    key = template_key(
        globals(),
        dict(
            heads=heads,
            dtype=str(dtype),
            weights=str(weight_dtype),
            has_pos=has_pos,
            q_align16=q_align16,
            k_align16=k_align16,
            num_cwg=num_cwg,
            k_stg=k_stg,
        ),
        "compile_score_wgmma",
    )
    return compile_cached(
        _host_wgmma,
        q,
        _compact(dtype, (batch, blocks, 128), 16 if k_align16 else dtype.width // 8),
        w,
        _compact(I32, (prefixes,)),
        _compact(I32, (batch,)) if has_pos else None,
        _compact(I64, (prefixes,), 8),
        _compact(F32, (cute.sym_int64(),), 16),
        F32(1),
        I32(4),
        I32(1),
        make_fake_stream(use_tvm_ffi_env_stream=False),
        heads,
        num_cwg,
        k_stg,
        q_align16,
        k_align16,
        options="--enable-tvm-ffi --gpu-arch=sm_90a",
        cache_key=key,
        symbol="qsa_select_score_wgmma_sm90",
    )


def compile_topk(topk, ratio, has_pos, deterministic):
    from cudnn.deepseek_sparse_attention.indexer_top_k.compress_top_k_sm100 import (
        CompressTopkStage2,
    )

    total, batch, prefixes = (cute.sym_int64() for _ in range(3))
    kernel = CompressTopkStage2(
        topk=topk,
        ratio=ratio,
        block_threads=512,
        is_varlen=True,
        deterministic=deterministic,
    )
    key = template_key(
        globals(),
        dict(topk=topk, ratio=ratio, has_pos=has_pos, deterministic=deterministic),
        "compile_topk",
    )

    def output(dtype):
        return make_fake_tensor(dtype, (total, 1, topk), (cute.sym_int64(), topk, 1), assumed_align=4)

    return compile_cached(
        kernel,
        _compact(F32, (cute.sym_int64(),), 16),
        output(I32),
        output(F32),
        I32(1),
        I32(1),
        make_fake_stream(use_tvm_ffi_env_stream=False),
        _compact(I32, (prefixes,)),
        _compact(I32, (prefixes,)),
        _compact(I64, (prefixes,), 8),
        _compact(I32, (batch,)) if has_pos else None,
        None,
        None,
        options="--enable-tvm-ffi --gpu-arch=sm_90a",
        cache_key=key,
        symbol="qsa_select_topk_sm90_legacy",
    )
