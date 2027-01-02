# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""SM120 MXFP8 backward: SMEM-tiled multi-warp block-scaled MMA with canonical SF reads.

One multi-warp CTA owns a ``TILE_M x D`` gradient tile across the full head
width (no D-chunk grid duplication). Stationary owner tiles (K/V for dK/dV,
Q/dO for dQ) and their canonical UE8M0 scale tiles are staged once before the
mainloop. Each ``(rh, other)`` iteration runs two phases that reuse the same
XOR-swizzled partner SMEM buffers:
- Phase A: cooperative ``cp.async`` loads partner Q/dO (or K/V) and stages
  their rowwise scale factors; warps compute S and dP with
  ``mma.sync.kind::mxf8f6f4.block_scale.m16n8k32``, form P and per-32-key-block
  quantized dS (+ ``sf_ds``), and write ``sdS`` (and ``sP`` for dK/dV).
- Phase B: cooperative ``cp.async`` reloads the transposed partner copies
  (``qt``/``dot`` for dK/dV, ``kt`` for dQ) and stages their columnwise scale
  factors; warps accumulate dK/dV (or dQ) via ``ldmatrix.m16n16.x2.trans.b8``
  (LDSM.8.MT1616) in ascending K32 order.

Fixed row ownership and ascending K32 MMA order preserve bitwise determinism
and batch invariance with only the linear delta buffer as global scratch.

Tile geometry is selected at compile time from ``D_QK``:
- ``D_QK <= 128``:  ``(W_M=2, W_C=4, TILE_N=64)`` -> 32x64 tile, 8 warps.
- ``D_QK <= 256``:  ``(W_M=2, W_C=4, TILE_N=32)`` -> 32x32 tile, 8 warps.
- ``D_QK <= 512``:  ``(W_M=2, W_C=4, TILE_N=32)`` -> 32x32 tile, 8 warps.

Shared-memory buffers and barrier ownership (Rule 11):
- ``sOwnA``, ``sOwnB``, ``sSFOwnA``, ``sSFOwnB``: filled once before the loop,
  synchronized with ``cp_async_wait_group(0)`` + ``bar.sync 0``, read-only.
- ``sOtherA``, ``sOtherB``, ``sSFOtherA``, ``sSFOtherB``: Phase A -> Phase B
  refill gated by ``mb_empty[0]`` via ``consume_then_arrive`` over one final
  word of each independent ``scores`` / ``deriv`` accumulator chain.
- ``sOtherA``, ``sOtherB``, ``sSFOtherA``, ``sSFOtherB``, ``sdS``, ``sP``,
  ``sf_ds``, ``sMax``, ``sLD``: Phase B -> next Phase A refill gated by
  ``mb_empty[1]`` via ``consume_then_arrive`` over one final word of each
  independent ``grad`` (and ``gradv``) accumulator chain (``sLD`` is consumed
  before the post-softmax ``bar.sync 0``).
"""

from typing import Optional

import cutlass
import cutlass.cute as cute
from cuda.bindings import driver as cuda
from cutlass.base_dsl.typing import Pointer
from cutlass.experimental import primitives as nvvm

from cudnn.frost.tile_dsl.consume import consume_then_arrive, release_zero
from cudnn.frost.tile_dsl.mma import mma_m16n8k32_mxf8_f32
from cudnn.frost.tile_dsl.pointwise import amax_to_ue8m0_rp, fmax_f32, fp32_to_fp16, fp32_to_fp8x2
from cudnn.frost.tile_dsl.sf_layout import sf_atom_byte, sf_atom_offset
from cudnn.frost.tile_dsl.swizzle import swizzle_xor
from cudnn.sdpa.bwd.kernels.sm100._fp8_common import _fold_amax

FP8 = cutlass.Float8E4M3FN
SPEC = globals().get("FROST_TEMPLATE_PARAMS", (128, 128, False, True, 0, "sm120"))
WINDOW = int(SPEC[4])


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _tile_cfg(d_qk: int):
    if d_qk <= 128:
        return 2, 4, 64
    return 2, 4, 32


def _chunk_bytes(d_smem: int) -> int:
    if d_smem % 128 == 0:
        return 128
    if d_smem % 64 == 0:
        return 64
    return 32


@cute.jit
def _smem_ptr(slab, rows: cutlass.Constexpr[int], chunk: cutlass.Constexpr[int], row, col):
    c_idx = col // chunk
    c_off = col % chunk
    phys_row = c_idx * rows + row
    return slab.data_ptr() + phys_row * chunk + swizzle_xor(phys_row, c_off, chunk, 1)


@cute.jit
def _copy_chunk_cp_async(
    slab,
    base_ptr,
    row_stride,
    row_base,
    live_rows,
    idx,
    *,
    rows: cutlass.Constexpr[int],
    d_actual: cutlass.Constexpr[int],
    chunk: cutlass.Constexpr[int],
    copy_b: cutlass.Constexpr[int],
    chunks_per_row: cutlass.Constexpr[int],
    cache: cutlass.Constexpr,
):
    r = idx // chunks_per_row
    c = (idx % chunks_per_row) * copy_b
    row_abs = row_base + r
    live = (row_abs < live_rows) & (c < d_actual)
    safe_r = row_abs if row_abs < live_rows else cutlass.Int32(0)
    safe_c = c if c < d_actual else cutlass.Int32(0)
    src = base_ptr + cutlass.Int64(safe_r) * row_stride + cutlass.Int64(safe_c)
    dst = _smem_ptr(slab, rows, chunk, r, c)
    cp_sz = cutlass.Int32(copy_b) if live else cutlass.Int32(0)
    nvvm.cp_async_shared_global(dst, src, copy_b, cache, cp_size=cp_sz)


@cute.jit
def _stage_tile_cp_async(
    slab,
    t,
    batch,
    head,
    row_base,
    *,
    rows: cutlass.Constexpr[int],
    d_smem: cutlass.Constexpr[int],
    d_actual: cutlass.Constexpr[int],
    chunk: cutlass.Constexpr[int],
    num_threads: cutlass.Constexpr[int],
    tid,
):
    copy_b = cutlass.const_expr(16 if d_actual % 16 == 0 else 8)
    cache = nvvm.LoadCacheModifier.CG if cutlass.const_expr(copy_b == 16) else nvvm.LoadCacheModifier.CA
    chunks_per_row = cutlass.const_expr(d_smem // copy_b)
    total_chunks = cutlass.const_expr(rows * chunks_per_row)
    iters = cutlass.const_expr(_ceil_div(total_chunks, num_threads))
    live_rows = t.shape[1]
    base_ptr = t.iterator.raw_ptr() + cutlass.Int64(batch) * t.stride[0] + cutlass.Int64(head) * t.stride[2]
    row_stride = t.stride[1]
    for it in cutlass.range_constexpr(iters):
        idx = it * num_threads + tid
        if cutlass.const_expr(total_chunks % num_threads != 0):
            if idx < total_chunks:
                _copy_chunk_cp_async(
                    slab,
                    base_ptr,
                    row_stride,
                    row_base,
                    live_rows,
                    idx,
                    rows=rows,
                    d_actual=d_actual,
                    chunk=chunk,
                    copy_b=copy_b,
                    chunks_per_row=chunks_per_row,
                    cache=cache,
                )
        else:
            _copy_chunk_cp_async(
                slab,
                base_ptr,
                row_stride,
                row_base,
                live_rows,
                idx,
                rows=rows,
                d_actual=d_actual,
                chunk=chunk,
                copy_b=copy_b,
                chunks_per_row=chunks_per_row,
                cache=cache,
            )


@cute.jit
def _sf_row_byte_off(row, word, *, k_words: cutlass.Constexpr[int]):
    # At k_words == 4 (384 < D <= 512), a 1-bit XOR swizzle avoids 4-word-stride
    # SMEM bank conflicts on 16-row scale loads and linear stores with zero padding.
    if cutlass.const_expr(k_words == 4):
        swiz = word ^ ((row >> 3) & 1)
        return (row * k_words + swiz) * 4
    return (row * k_words + word) * 4


@cute.jit
def _copy_sf_row(
    sSF,
    base_ptr,
    tile_stride,
    row_base,
    live_rows,
    idx,
    *,
    k_blocks: cutlass.Constexpr[int],
    k_words: cutlass.Constexpr[int],
):
    r = idx // k_words
    w = idx % k_words
    blk0 = w * 4
    row_abs = row_base + r
    dst = Pointer(sSF.data_ptr() + _sf_row_byte_off(r, w, k_words=k_words), dtype=cutlass.Uint32)
    val = cutlass.Uint32(0x7F7F7F7F)
    if row_abs < live_rows:
        if cutlass.const_expr(k_blocks % 4 == 0):
            off = cutlass.Int64(row_abs // 128) * tile_stride + sf_atom_offset(row_abs % 128, blk0)
            val = Pointer(base_ptr + off, dtype=cutlass.Uint32).load()
        else:
            if blk0 + 3 < k_blocks:
                off = cutlass.Int64(row_abs // 128) * tile_stride + sf_atom_offset(row_abs % 128, blk0)
                val = Pointer(base_ptr + off, dtype=cutlass.Uint32).load()
            else:
                packed = cutlass.Uint32(0)
                for j in cutlass.range_constexpr(4):
                    bval = cutlass.Uint32(127)
                    if blk0 + j < k_blocks:
                        off = cutlass.Int64(row_abs // 128) * tile_stride + sf_atom_offset(row_abs % 128, blk0 + j)
                        bval = cutlass.Uint32((base_ptr + off).load().bitcast(cutlass.Uint8))
                    packed = packed | (bval << (j * 8))
                val = packed
    dst.store(val)


@cute.jit
def _stage_sf_row_smem(
    sSF,
    sf,
    batch,
    head,
    row_base,
    live_rows,
    *,
    rows: cutlass.Constexpr[int],
    k_blocks: cutlass.Constexpr[int],
    k_pad: cutlass.Constexpr[int],
    num_threads: cutlass.Constexpr[int],
    tid,
):
    k_words = cutlass.const_expr(k_pad // 4)
    total = cutlass.const_expr(rows * k_words)
    iters = cutlass.const_expr(_ceil_div(total, num_threads))
    base_ptr = sf.iterator.raw_ptr() + cutlass.Int64(batch) * sf.stride[0] + cutlass.Int64(head) * sf.stride[1]
    tile_stride = sf.stride[2]
    for it in cutlass.range_constexpr(iters):
        idx = it * num_threads + tid
        if cutlass.const_expr(total % num_threads != 0):
            if idx < total:
                _copy_sf_row(sSF, base_ptr, tile_stride, row_base, live_rows, idx, k_blocks=k_blocks, k_words=k_words)
        else:
            _copy_sf_row(sSF, base_ptr, tile_stride, row_base, live_rows, idx, k_blocks=k_blocks, k_words=k_words)


@cute.jit
def _copy_sf_col(sSF, base_ptr, dtile_stride, row_tile_stride, row_base, live_rows, idx, *, d_smem: cutlass.Constexpr[int], d_actual: cutlass.Constexpr[int]):
    k32 = idx // d_smem
    lin = idx % d_smem
    if cutlass.const_expr(d_smem % 128 == 0):
        # Remap within each 128-col F8_128x4 atom so adjacent lanes read consecutive
        # 4-byte quarters (128 B = 4 sectors per warp instead of 512 B = 16 sectors)
        # while storing to conflict-free SMEM banks.
        atom = lin // 128
        in_atom = lin % 128
        col = atom * 128 + (in_atom % 4) * 32 + (in_atom // 4)
    else:
        col = lin
    row_abs = row_base + k32 * 32
    val = cutlass.Uint8(127)
    if (row_abs < live_rows) & (col < d_actual):
        off = cutlass.Int64(col // 128) * dtile_stride + cutlass.Int64(row_abs // 128) * row_tile_stride + sf_atom_byte(col % 128, (row_abs // 32) % 4)
        val = (base_ptr + off).load().bitcast(cutlass.Uint8)
    sSF[idx] = val


@cute.jit
def _stage_sf_col_smem(
    sSF,
    sf,
    batch,
    head,
    heads,
    row_base,
    live_rows,
    *,
    k32_steps: cutlass.Constexpr[int],
    d_smem: cutlass.Constexpr[int],
    d_actual: cutlass.Constexpr[int],
    num_threads: cutlass.Constexpr[int],
    tid,
):
    total = cutlass.const_expr(k32_steps * d_smem)
    iters = cutlass.const_expr(_ceil_div(total, num_threads))
    base_ptr = sf.iterator.raw_ptr() + (cutlass.Int64(batch) * heads + head) * sf.stride[1]
    dtile_stride = sf.stride[0]
    row_tile_stride = sf.stride[2]
    for it in cutlass.range_constexpr(iters):
        idx = it * num_threads + tid
        if cutlass.const_expr(total % num_threads != 0):
            if idx < total:
                _copy_sf_col(sSF, base_ptr, dtile_stride, row_tile_stride, row_base, live_rows, idx, d_smem=d_smem, d_actual=d_actual)
        else:
            _copy_sf_col(sSF, base_ptr, dtile_stride, row_tile_stride, row_base, live_rows, idx, d_smem=d_smem, d_actual=d_actual)


@cute.jit
def _score_smem_mx(
    sA,
    sB,
    sSFA,
    sSFB,
    wm,
    wc,
    lane,
    *,
    tile_m: cutlass.Constexpr[int],
    tile_n: cutlass.Constexpr[int],
    d_actual: cutlass.Constexpr[int],
    k_pad: cutlass.Constexpr[int],
    chunk: cutlass.Constexpr[int],
    n_w: cutlass.Constexpr[int],
):
    n_frags = cutlass.const_expr(n_w // 8)
    k_steps = cutlass.const_expr(_ceil_div(d_actual, 32))
    k_groups = cutlass.const_expr(k_pad // 4)
    accum = cutlass.Array(cutlass.Float32, n_frags * 4, alignment=16)
    for i in cutlass.range_constexpr(n_frags * 4):
        accum[i] = cutlass.Float32(0.0)
    a_row = wm * 16 + (lane % 16)
    a_col_off = (lane // 16) * 16
    sa_row = wm * 16 + (lane // 4) + 8 * (lane % 2)
    sb_row_base = wc * n_w + (lane // 4)
    if cutlass.const_expr(n_w >= 16):
        b_row_off = (lane // 16) * 8 + (lane % 8)
        b_col_off = ((lane // 8) % 2) * 16
        for kg in cutlass.range_constexpr(k_groups):
            sa_w = Pointer(sSFA.data_ptr() + _sf_row_byte_off(sa_row, kg, k_words=k_groups), dtype=cutlass.Uint32).load().bitcast(cutlass.Int32)
            sb0_w = cutlass.Array(cutlass.Int32, n_frags // 2, alignment=4)
            sb1_w = cutlass.Array(cutlass.Int32, n_frags // 2, alignment=4)
            for np in cutlass.range_constexpr(n_frags // 2):
                sb0_w[np] = (
                    Pointer(sSFB.data_ptr() + _sf_row_byte_off(sb_row_base + (np * 2) * 8, kg, k_words=k_groups), dtype=cutlass.Uint32)
                    .load()
                    .bitcast(cutlass.Int32)
                )
                sb1_w[np] = (
                    Pointer(sSFB.data_ptr() + _sf_row_byte_off(sb_row_base + (np * 2 + 1) * 8, kg, k_words=k_groups), dtype=cutlass.Uint32)
                    .load()
                    .bitcast(cutlass.Int32)
                )
            for sub in cutlass.range_constexpr(4):
                kc = cutlass.const_expr(kg * 4 + sub)
                if cutlass.const_expr(kc < k_steps):
                    a_ptr = _smem_ptr(sA, tile_m, chunk, a_row, kc * 32 + a_col_off)
                    av = nvvm.ldmatrix(a_ptr, 4, nvvm.MMALayout.ROW)
                    for np in cutlass.range_constexpr(n_frags // 2):
                        b_row = wc * n_w + np * 16 + b_row_off
                        b_ptr = _smem_ptr(sB, tile_n, chunk, b_row, kc * 32 + b_col_off)
                        bv = nvvm.ldmatrix(b_ptr, 4, nvvm.MMALayout.ROW)
                        off0 = (np * 2) * 4
                        off1 = off0 + 4
                        v0 = mma_m16n8k32_mxf8_f32(
                            av[0],
                            av[1],
                            av[2],
                            av[3],
                            bv[0],
                            bv[1],
                            accum[off0 + 0],
                            accum[off0 + 1],
                            accum[off0 + 2],
                            accum[off0 + 3],
                            sa_w,
                            sb0_w[np],
                            sub,
                            sub,
                            FP8,
                        )
                        for i in cutlass.range_constexpr(4):
                            accum[off0 + i] = v0[i]
                        v1 = mma_m16n8k32_mxf8_f32(
                            av[0],
                            av[1],
                            av[2],
                            av[3],
                            bv[2],
                            bv[3],
                            accum[off1 + 0],
                            accum[off1 + 1],
                            accum[off1 + 2],
                            accum[off1 + 3],
                            sa_w,
                            sb1_w[np],
                            sub,
                            sub,
                            FP8,
                        )
                        for i in cutlass.range_constexpr(4):
                            accum[off1 + i] = v1[i]
    else:
        b_row_off = lane % 8
        b_col_off = ((lane // 8) % 2) * 16
        for kg in cutlass.range_constexpr(k_groups):
            sa_w = Pointer(sSFA.data_ptr() + _sf_row_byte_off(sa_row, kg, k_words=k_groups), dtype=cutlass.Uint32).load().bitcast(cutlass.Int32)
            sb_w = cutlass.Array(cutlass.Int32, n_frags, alignment=4)
            for nf in cutlass.range_constexpr(n_frags):
                sb_w[nf] = (
                    Pointer(sSFB.data_ptr() + _sf_row_byte_off(sb_row_base + nf * 8, kg, k_words=k_groups), dtype=cutlass.Uint32).load().bitcast(cutlass.Int32)
                )
            for sub in cutlass.range_constexpr(4):
                kc = cutlass.const_expr(kg * 4 + sub)
                if cutlass.const_expr(kc < k_steps):
                    a_ptr = _smem_ptr(sA, tile_m, chunk, a_row, kc * 32 + a_col_off)
                    av = nvvm.ldmatrix(a_ptr, 4, nvvm.MMALayout.ROW)
                    for nf in cutlass.range_constexpr(n_frags):
                        b_row = wc * n_w + nf * 8 + b_row_off
                        b_ptr = _smem_ptr(sB, tile_n, chunk, b_row, kc * 32 + b_col_off)
                        bv = nvvm.ldmatrix(b_ptr, 2, nvvm.MMALayout.ROW)
                        off = nf * 4
                        v = mma_m16n8k32_mxf8_f32(
                            av[0],
                            av[1],
                            av[2],
                            av[3],
                            bv[0],
                            bv[1],
                            accum[off + 0],
                            accum[off + 1],
                            accum[off + 2],
                            accum[off + 3],
                            sa_w,
                            sb_w[nf],
                            sub,
                            sub,
                            FP8,
                        )
                        for i in cutlass.range_constexpr(4):
                            accum[off + i] = v[i]
    return accum


@cute.jit
def _grad_smem_mx(
    accum,
    sA,
    sB,
    sf_ds,
    sSFB,
    wm,
    wc,
    lane,
    *,
    tile_m: cutlass.Constexpr[int],
    tile_n: cutlass.Constexpr[int],
    d_smem: cutlass.Constexpr[int],
    chunk_n: cutlass.Constexpr[int],
    c_slice: cutlass.Constexpr[int],
    chunk_b: cutlass.Constexpr[int],
    probability: cutlass.Constexpr[bool],
):
    a_row = wm * 16 + (lane % 16)
    a_col_off = (lane // 16) * 16
    k32_steps = cutlass.const_expr(tile_n // 32)
    d_pairs = cutlass.const_expr(c_slice // 16)
    sa_row = wm * 16 + (lane // 4) + 8 * (lane % 2)
    for k32 in cutlass.range_constexpr(k32_steps):
        a_ptr = _smem_ptr(sA, tile_m, chunk_n, a_row, k32 * 32 + a_col_off)
        av = nvvm.ldmatrix(a_ptr, 4, nvvm.MMALayout.ROW)
        sa = cutlass.Int32(119)
        if cutlass.const_expr(not probability):
            sa = cutlass.Int32(sf_ds[sa_row * k32_steps + k32])
        b_row = k32 * 32 + lane
        for dp in cutlass.range_constexpr(d_pairs):
            b_col = wc * c_slice + dp * 16
            b_ptr = _smem_ptr(sB, tile_n, chunk_b, b_row, b_col)
            bv = nvvm.ldmatrix(b_ptr, 4, nvvm.MMALayout.COL, shape=nvvm.LoadShape.M16N16, src_format=nvvm.LoadSrcFormat.B8)
            if cutlass.const_expr(d_smem % 128 == 0):
                atom = b_col // 128
                c0_in = (b_col % 32) + (lane // 4)
                c1_in = c0_in + 8
                qtr = (b_col % 128) // 32
                sb0 = cutlass.Int32(sSFB[k32 * d_smem + atom * 128 + c0_in * 4 + qtr])
                sb1 = cutlass.Int32(sSFB[k32 * d_smem + atom * 128 + c1_in * 4 + qtr])
            else:
                sb0 = cutlass.Int32(sSFB[k32 * d_smem + b_col + (lane // 4)])
                sb1 = cutlass.Int32(sSFB[k32 * d_smem + b_col + 8 + (lane // 4)])
            off0 = (dp * 2) * 4
            off1 = off0 + 4
            v0 = mma_m16n8k32_mxf8_f32(
                av[0], av[1], av[2], av[3], bv[0], bv[2], accum[off0 + 0], accum[off0 + 1], accum[off0 + 2], accum[off0 + 3], sa, sb0, 0, 0, FP8
            )
            for i in cutlass.range_constexpr(4):
                accum[off0 + i] = v0[i]
            v1 = mma_m16n8k32_mxf8_f32(
                av[0], av[1], av[2], av[3], bv[1], bv[3], accum[off1 + 0], accum[off1 + 1], accum[off1 + 2], accum[off1 + 3], sa, sb1, 0, 0, FP8
            )
            for i in cutlass.range_constexpr(4):
                accum[off1 + i] = v1[i]


@cute.jit
def _store_slice_mx(
    accum,
    out,
    batch,
    head,
    owner,
    wm,
    wc,
    amax: Optional[cute.Tensor],
    *,
    tile_m: cutlass.Constexpr[int],
    c_slice: cutlass.Constexpr[int],
):
    lane = cute.arch.lane_idx()
    maximum = cutlass.Float32(0.0)
    live_rows = out.shape[1]
    live_cols = out.shape[3]
    base_ptr = out.iterator.raw_ptr() + cutlass.Int64(batch) * out.stride[0] + cutlass.Int64(head) * out.stride[2]
    row_stride = out.stride[1]
    for nf in cutlass.range_constexpr(c_slice // 8):
        for half in cutlass.range_constexpr(2):
            row = owner * tile_m + wm * 16 + lane // 4 + half * 8
            col = wc * c_slice + nf * 8 + (lane % 4) * 2
            if row < live_rows and col < live_cols:
                i = nf * 4 + half * 2
                v0 = accum[i]
                v1 = accum[i + 1]
                maximum = fmax_f32(maximum, fmax_f32(cute.math.abs(v0), cute.math.abs(v1)))
                ptr = base_ptr + cutlass.Int64(row) * row_stride + cutlass.Int64(col)
                Pointer(ptr, dtype=cutlass.Int32).store(fp32_to_fp16(v0, v1, dtype=out.element_type))
    if cutlass.const_expr(amax is not None):
        _fold_amax(maximum, amax)


@cute.kernel
def kernel(
    q,
    k,
    v,
    do,
    lse,
    delta,
    dg,
    dv,
    qt,
    kt,
    dot,
    sf_q,
    sf_k,
    sf_v,
    sf_do,
    sf_qt,
    sf_kt,
    sf_dot,
    amax_g: Optional[cute.Tensor],
    amax_v: Optional[cute.Tensor],
    scale: cutlass.Float32,
    causal: cutlass.Constexpr[bool],
    window: cutlass.Constexpr[int],
    dq: cutlass.Constexpr[bool],
    rz_arg: cutlass.Int32,
):
    rz = release_zero(rz_arg)
    d_qk = cutlass.const_expr(q.shape[3])
    d_v = cutlass.const_expr(v.shape[3])
    w_m, w_c, tile_n = cutlass.const_expr(_tile_cfg(d_qk))
    nw = cutlass.const_expr(w_m * w_c)
    nt = cutlass.const_expr(nw * 32)
    tile_m = cutlass.const_expr(w_m * 16)
    n_w = cutlass.const_expr(tile_n // w_c)
    n_frags = cutlass.const_expr(n_w // 8)
    k32_steps = cutlass.const_expr(tile_n // 32)
    c_qk = cutlass.const_expr(_ceil_div(d_qk, 16 * w_c) * 16)
    c_v = cutlass.const_expr(_ceil_div(d_v, 16 * w_c) * 16)
    d_smem_qk = cutlass.const_expr(max(32, w_c * c_qk))
    d_smem_v = cutlass.const_expr(max(32, w_c * c_v))
    chunk_qk = cutlass.const_expr(_chunk_bytes(d_smem_qk))
    chunk_v = cutlass.const_expr(_chunk_bytes(d_smem_v))
    chunk_n = cutlass.const_expr(_chunk_bytes(tile_n))
    kb_qk = cutlass.const_expr(_ceil_div(d_qk, 32))
    kb_v = cutlass.const_expr(_ceil_div(d_v, 32))
    kp_qk = cutlass.const_expr(_ceil_div(kb_qk, 4) * 4)
    kp_v = cutlass.const_expr(_ceil_div(kb_v, 4) * 4)

    owner, head, batch = cute.arch.block_idx()
    tid = cute.arch.thread_idx()[0]
    warp = tid // 32
    lane = tid % 32
    wm = warp // w_c
    wc = warp % w_c

    sq, skv = q.shape[1], k.shape[1]
    ratio = q.shape[2] // k.shape[2]

    sOwnA = cutlass.Array(cutlass.Uint8, tile_m * d_smem_qk, alignment=128, space=cutlass.AddressSpace.smem)
    sOwnB = cutlass.Array(cutlass.Uint8, tile_m * d_smem_v, alignment=128, space=cutlass.AddressSpace.smem)
    sOtherA = cutlass.Array(cutlass.Uint8, tile_n * d_smem_qk, alignment=128, space=cutlass.AddressSpace.smem)
    sOtherB = cutlass.Array(cutlass.Uint8, tile_n * d_smem_v, alignment=128, space=cutlass.AddressSpace.smem)
    sdS = cutlass.Array(cutlass.Uint8, tile_m * tile_n, alignment=128, space=cutlass.AddressSpace.smem)
    sP = cutlass.Array(cutlass.Uint8, (tile_m * tile_n) if cutlass.const_expr(not dq) else 16, alignment=128, space=cutlass.AddressSpace.smem)
    sSFOwnA = cutlass.Array(cutlass.Uint8, tile_m * kp_qk, alignment=16, space=cutlass.AddressSpace.smem)
    sSFOwnB = cutlass.Array(cutlass.Uint8, tile_m * kp_v, alignment=16, space=cutlass.AddressSpace.smem)
    sf_other_a_sz = cutlass.const_expr(max(tile_n * kp_qk, k32_steps * d_smem_qk))
    sf_other_b_sz = cutlass.const_expr(max(tile_n * kp_v, k32_steps * d_smem_v))
    sSFOtherA = cutlass.Array(cutlass.Uint8, sf_other_a_sz, alignment=16, space=cutlass.AddressSpace.smem)
    sSFOtherB = cutlass.Array(cutlass.Uint8, sf_other_b_sz, alignment=16, space=cutlass.AddressSpace.smem)
    sf_ds = cutlass.Array(cutlass.Uint8, tile_m * k32_steps, alignment=16, space=cutlass.AddressSpace.smem)
    sMax = cutlass.Array(cutlass.Float32, tile_m * w_c, alignment=16, space=cutlass.AddressSpace.smem)
    sLD = cutlass.Array(cutlass.Float32, (tile_n * 2) if cutlass.const_expr(not dq) else 4, alignment=16, space=cutlass.AddressSpace.smem)
    mb_empty = cutlass.Array(cutlass.Int64, 2, alignment=8, space=cutlass.AddressSpace.smem)

    if tid == 0:
        nvvm.mbarrier_init(mb_empty.subview(0), nt)
        nvvm.mbarrier_init(mb_empty.subview(1), nt)
    nvvm.fence_mbarrier_init()

    grad = cutlass.Array(cutlass.Float32, c_qk // 2, alignment=16)
    for i in cutlass.range(c_qk // 2, unroll_full=True):
        grad[i] = cutlass.Float32(0.0)
    gradv = cutlass.Array(cutlass.Float32, (c_v // 2) if cutlass.const_expr(not dq) else 1, alignment=16)
    if cutlass.const_expr(not dq):
        for i in cutlass.range(c_v // 2, unroll_full=True):
            gradv[i] = cutlass.Float32(0.0)
    log2e = cutlass.Float32(1.4426950408889634)
    scale_log2 = scale * log2e

    lo = cutlass.Int32(0)
    hi = (skv + tile_n - 1) // tile_n if cutlass.const_expr(dq) else (sq + tile_n - 1) // tile_n
    if cutlass.const_expr(dq):
        if cutlass.const_expr(window > 0):
            lo = cute.math.max(cutlass.Int32(0), (owner * tile_m - window + 1) // tile_n)
        if cutlass.const_expr(causal):
            hi = cute.math.min(hi, (owner * tile_m + tile_m + tile_n - 1) // tile_n)
    else:
        if cutlass.const_expr(causal):
            lo = owner * tile_m // tile_n
        if cutlass.const_expr(window > 0):
            hi = cute.math.min(hi, (owner * tile_m + tile_m + window - 1 + tile_n - 1) // tile_n)

    if cutlass.const_expr(dq):
        _stage_tile_cp_async(sOwnA, q, batch, head, owner * tile_m, rows=tile_m, d_smem=d_smem_qk, d_actual=d_qk, chunk=chunk_qk, num_threads=nt, tid=tid)
        _stage_tile_cp_async(sOwnB, do, batch, head, owner * tile_m, rows=tile_m, d_smem=d_smem_v, d_actual=d_v, chunk=chunk_v, num_threads=nt, tid=tid)
        _stage_sf_row_smem(sSFOwnA, sf_q, batch, head, owner * tile_m, sq, rows=tile_m, k_blocks=kb_qk, k_pad=kp_qk, num_threads=nt, tid=tid)
        _stage_sf_row_smem(sSFOwnB, sf_do, batch, head, owner * tile_m, sq, rows=tile_m, k_blocks=kb_v, k_pad=kp_v, num_threads=nt, tid=tid)
    else:
        _stage_tile_cp_async(sOwnA, k, batch, head, owner * tile_m, rows=tile_m, d_smem=d_smem_qk, d_actual=d_qk, chunk=chunk_qk, num_threads=nt, tid=tid)
        _stage_tile_cp_async(sOwnB, v, batch, head, owner * tile_m, rows=tile_m, d_smem=d_smem_v, d_actual=d_v, chunk=chunk_v, num_threads=nt, tid=tid)
        _stage_sf_row_smem(sSFOwnA, sf_k, batch, head, owner * tile_m, skv, rows=tile_m, k_blocks=kb_qk, k_pad=kp_qk, num_threads=nt, tid=tid)
        _stage_sf_row_smem(sSFOwnB, sf_v, batch, head, owner * tile_m, skv, rows=tile_m, k_blocks=kb_v, k_pad=kp_v, num_threads=nt, tid=tid)
    nvvm.cp_async_commit_group()
    nvvm.cp_async_wait_group(0)
    nvvm.barrier_cta_sync(0, thread_count=nt)

    nheads = 1 if cutlass.const_expr(dq) else ratio
    iter_idx = cutlass.Int32(0)
    for rh in cutlass.range(nheads, unroll=1):
        hq = head if cutlass.const_expr(dq) else head * ratio + rh
        hk = head // ratio if cutlass.const_expr(dq) else head
        lse_r0 = cutlass.Float32(0.0)
        lse_r1 = cutlass.Float32(0.0)
        del_r0 = cutlass.Float32(0.0)
        del_r1 = cutlass.Float32(0.0)
        if cutlass.const_expr(dq):
            qi0 = owner * tile_m + wm * 16 + lane // 4
            qi1 = qi0 + 8
            if qi0 < sq:
                lse_r0 = lse[batch, hq, qi0] * log2e
                del_r0 = delta[batch, hq, qi0]
            if qi1 < sq:
                lse_r1 = lse[batch, hq, qi1] * log2e
                del_r1 = delta[batch, hq, qi1]
        for other in cutlass.range(lo, hi, unroll=1):
            if iter_idx > 0:
                phase_b = (iter_idx - 1) & cutlass.Int32(1)
                while not nvvm.mbarrier_try_wait_parity(mb_empty.subview(1), phase_b):
                    pass
            # Phase A: load partner Q/dO (or K/V) and rowwise scales.
            if cutlass.const_expr(dq):
                _stage_tile_cp_async(
                    sOtherA, k, batch, hk, other * tile_n, rows=tile_n, d_smem=d_smem_qk, d_actual=d_qk, chunk=chunk_qk, num_threads=nt, tid=tid
                )
                _stage_sf_row_smem(sSFOtherA, sf_k, batch, hk, other * tile_n, skv, rows=tile_n, k_blocks=kb_qk, k_pad=kp_qk, num_threads=nt, tid=tid)
            else:
                _stage_tile_cp_async(
                    sOtherA, q, batch, hq, other * tile_n, rows=tile_n, d_smem=d_smem_qk, d_actual=d_qk, chunk=chunk_qk, num_threads=nt, tid=tid
                )
                _stage_sf_row_smem(sSFOtherA, sf_q, batch, hq, other * tile_n, sq, rows=tile_n, k_blocks=kb_qk, k_pad=kp_qk, num_threads=nt, tid=tid)
            nvvm.cp_async_commit_group()
            if cutlass.const_expr(dq):
                _stage_tile_cp_async(sOtherB, v, batch, hk, other * tile_n, rows=tile_n, d_smem=d_smem_v, d_actual=d_v, chunk=chunk_v, num_threads=nt, tid=tid)
                _stage_sf_row_smem(sSFOtherB, sf_v, batch, hk, other * tile_n, skv, rows=tile_n, k_blocks=kb_v, k_pad=kp_v, num_threads=nt, tid=tid)
            else:
                _stage_tile_cp_async(sOtherB, do, batch, hq, other * tile_n, rows=tile_n, d_smem=d_smem_v, d_actual=d_v, chunk=chunk_v, num_threads=nt, tid=tid)
                _stage_sf_row_smem(sSFOtherB, sf_do, batch, hq, other * tile_n, sq, rows=tile_n, k_blocks=kb_v, k_pad=kp_v, num_threads=nt, tid=tid)
            nvvm.cp_async_commit_group()
            if cutlass.const_expr(not dq):
                if tid < tile_n:
                    qi_ld = other * tile_n + tid
                    lv_ld = cutlass.Float32(0.0)
                    dv_ld = cutlass.Float32(0.0)
                    if qi_ld < sq:
                        lv_ld = lse[batch, hq, qi_ld] * log2e
                        dv_ld = delta[batch, hq, qi_ld]
                    sLD[tid] = lv_ld
                    sLD[tile_n + tid] = dv_ld

            nvvm.cp_async_wait_group(1)
            nvvm.barrier_cta_sync(0, thread_count=nt)
            scores = _score_smem_mx(
                sOwnA, sOtherA, sSFOwnA, sSFOtherA, wm, wc, lane, tile_m=tile_m, tile_n=tile_n, d_actual=d_qk, k_pad=kp_qk, chunk=chunk_qk, n_w=n_w
            )

            nvvm.cp_async_wait_group(0)
            nvvm.barrier_cta_sync(0, thread_count=nt)
            deriv = _score_smem_mx(
                sOwnB, sOtherB, sSFOwnB, sSFOtherB, wm, wc, lane, tile_m=tile_m, tile_n=tile_n, d_actual=d_v, k_pad=kp_v, chunk=chunk_v, n_w=n_w
            )

            # Release Phase A partner buffers once scores/deriv finished reading them (Rule 11).
            # Every lane arrives (init count = nt) so each lane orders its own reads.
            consumed_a = [scores[nf * 4] for nf in range(n_frags)] + [deriv[nf * 4] for nf in range(n_frags)]
            consume_then_arrive(mb_empty.subview(0), tuple(consumed_a), rz)
            phase_a = iter_idx & cutlass.Int32(1)
            while not nvvm.mbarrier_try_wait_parity(mb_empty.subview(0), phase_a):
                pass

            # Phase B prefetch: load transposed partner copies + columnwise scales into reused SMEM.
            if cutlass.const_expr(dq):
                _stage_tile_cp_async(
                    sOtherA, kt, batch, hk, other * tile_n, rows=tile_n, d_smem=d_smem_qk, d_actual=d_qk, chunk=chunk_qk, num_threads=nt, tid=tid
                )
                _stage_sf_col_smem(
                    sSFOtherA, sf_kt, batch, hk, k.shape[2], other * tile_n, skv, k32_steps=k32_steps, d_smem=d_smem_qk, d_actual=d_qk, num_threads=nt, tid=tid
                )
            else:
                _stage_tile_cp_async(
                    sOtherA, qt, batch, hq, other * tile_n, rows=tile_n, d_smem=d_smem_qk, d_actual=d_qk, chunk=chunk_qk, num_threads=nt, tid=tid
                )
                _stage_sf_col_smem(
                    sSFOtherA, sf_qt, batch, hq, q.shape[2], other * tile_n, sq, k32_steps=k32_steps, d_smem=d_smem_qk, d_actual=d_qk, num_threads=nt, tid=tid
                )
                _stage_tile_cp_async(
                    sOtherB, dot, batch, hq, other * tile_n, rows=tile_n, d_smem=d_smem_v, d_actual=d_v, chunk=chunk_v, num_threads=nt, tid=tid
                )
                _stage_sf_col_smem(
                    sSFOtherB, sf_dot, batch, hq, do.shape[2], other * tile_n, sq, k32_steps=k32_steps, d_smem=d_smem_v, d_actual=d_v, num_threads=nt, tid=tid
                )
            nvvm.cp_async_commit_group()

            # Compute P and dS (per-half to keep live registers low), quantize dS per 32-key block.
            for half in cutlass.range_constexpr(2):
                r = wm * 16 + lane // 4 + half * 8
                ds_vals = cutlass.Array(cutlass.Float32, n_frags * 2, alignment=16)
                warp_max = cutlass.Float32(0.0)
                for nf in cutlass.range_constexpr(n_frags):
                    col = wc * n_w + nf * 8 + (lane % 4) * 2
                    p0, p1 = cutlass.Float32(0.0), cutlass.Float32(0.0)
                    for j in cutlass.range_constexpr(2):
                        qi = owner * tile_m + r if cutlass.const_expr(dq) else other * tile_n + col + j
                        ki = other * tile_n + col + j if cutlass.const_expr(dq) else owner * tile_m + r
                        live = (qi < sq) & (ki < skv)
                        if cutlass.const_expr(causal):
                            live = live & (ki <= qi)
                        if cutlass.const_expr(window > 0):
                            live = live & (ki + window > qi)
                        prob, dsval = cutlass.Float32(0.0), cutlass.Float32(0.0)
                        if live:
                            idx = nf * 4 + half * 2 + j
                            if cutlass.const_expr(dq):
                                lv = lse_r0 if cutlass.const_expr(half == 0) else lse_r1
                                dv_s = del_r0 if cutlass.const_expr(half == 0) else del_r1
                            else:
                                lv = sLD[col + j]
                                dv_s = sLD[tile_n + col + j]
                            prob = cute.math.exp2(scores[idx] * scale_log2 - lv, fastmath=True) * cutlass.Float32(256.0)
                            dsval = (deriv[idx] - dv_s) * (scale * cutlass.Float32(1.0 / 256.0)) * prob
                        ds_vals[nf * 2 + j] = dsval
                        warp_max = fmax_f32(warp_max, cute.math.abs(dsval))
                        if cutlass.const_expr(j == 0):
                            p0 = prob
                        else:
                            p1 = prob
                    if cutlass.const_expr(not dq):
                        Pointer(_smem_ptr(sP, tile_m, chunk_n, r, col), dtype=cutlass.Uint16).store(fp32_to_fp8x2(p0, p1))
                for step in cutlass.range_constexpr(2):
                    other_max = nvvm.shfl_sync(thread_mask=0xFFFFFFFF, val=warp_max, offset=1 << step, mask_and_clamp=0x1F, kind=nvvm.Shfl.BFLY)
                    warp_max = fmax_f32(warp_max, other_max)
                warps_per_k32 = cutlass.const_expr(32 // n_w)
                k32_idx = wc // warps_per_k32
                k32_sub = wc % warps_per_k32
                if lane % 4 == 0:
                    sMax[r * w_c + wc] = warp_max
                nvvm.barrier_cta_sync(0, thread_count=nt)
                row_max = cutlass.Float32(0.0)
                for w_i in cutlass.range_constexpr(warps_per_k32):
                    row_max = fmax_f32(row_max, sMax[r * w_c + k32_idx * warps_per_k32 + w_i])
                exponent, inverse = amax_to_ue8m0_rp(row_max)
                if k32_sub == 0 and lane % 4 == 0:
                    sf_ds[r * k32_steps + k32_idx] = cutlass.Uint8(exponent)
                for nf in cutlass.range_constexpr(n_frags):
                    col = wc * n_w + nf * 8 + (lane % 4) * 2
                    Pointer(_smem_ptr(sdS, tile_m, chunk_n, r, col), dtype=cutlass.Uint16).store(
                        fp32_to_fp8x2(ds_vals[nf * 2] * inverse, ds_vals[nf * 2 + 1] * inverse)
                    )

            nvvm.cp_async_wait_group(0)
            nvvm.barrier_cta_sync(0, thread_count=nt)
            _grad_smem_mx(
                grad,
                sdS,
                sOtherA,
                sf_ds,
                sSFOtherA,
                wm,
                wc,
                lane,
                tile_m=tile_m,
                tile_n=tile_n,
                d_smem=d_smem_qk,
                chunk_n=chunk_n,
                c_slice=c_qk,
                chunk_b=chunk_qk,
                probability=False,
            )
            if cutlass.const_expr(not dq):
                _grad_smem_mx(
                    gradv,
                    sP,
                    sOtherB,
                    sf_ds,
                    sSFOtherB,
                    wm,
                    wc,
                    lane,
                    tile_m=tile_m,
                    tile_n=tile_n,
                    d_smem=d_smem_v,
                    chunk_n=chunk_n,
                    c_slice=c_v,
                    chunk_b=chunk_v,
                    probability=True,
                )

            consumed_b = [grad[nf * 4] for nf in range(c_qk // 8)]
            if cutlass.const_expr(not dq):
                consumed_b.extend(gradv[nf * 4] for nf in range(c_v // 8))
            consume_then_arrive(mb_empty.subview(1), tuple(consumed_b), rz)
            iter_idx = iter_idx + cutlass.Int32(1)

    _store_slice_mx(grad, dg, batch, head, owner, wm, wc, amax_g, tile_m=tile_m, c_slice=c_qk)
    if cutlass.const_expr(not dq):
        _store_slice_mx(gradv, dv, batch, head, owner, wm, wc, amax_v, tile_m=tile_m, c_slice=c_v)


kernel.set_name_prefix("cudnn")


@cute.jit
def host(
    q,
    k,
    v,
    do,
    lse,
    delta,
    dg,
    dv,
    qt,
    kt,
    dot,
    sf_q,
    sf_k,
    sf_v,
    sf_do,
    sf_qt,
    sf_kt,
    sf_dot,
    amax_g: Optional[cute.Tensor],
    amax_v: Optional[cute.Tensor],
    scale,
    causal: cutlass.Constexpr[bool],
    window: cutlass.Constexpr[int],
    dq: cutlass.Constexpr[bool],
    stream,
):
    w_m, w_c, _ = cutlass.const_expr(_tile_cfg(q.shape[3]))
    tile_m = cutlass.const_expr(w_m * 16)
    nt = cutlass.const_expr(w_m * w_c * 32)
    rows = q.shape[1] if cutlass.const_expr(dq) else k.shape[1]
    heads = q.shape[2] if cutlass.const_expr(dq) else k.shape[2]
    kernel(
        q, k, v, do, lse, delta, dg, dv, qt, kt, dot, sf_q, sf_k, sf_v, sf_do, sf_qt, sf_kt, sf_dot, amax_g, amax_v, scale, causal, window, dq, cutlass.Int32(0)
    ).launch(grid=((rows + tile_m - 1) // tile_m, heads, q.shape[0]), block=(nt, 1, 1), stream=stream)


@cute.jit
def dkdv_host(
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    do: cute.Tensor,
    lse: cute.Tensor,
    delta: cute.Tensor,
    dk: cute.Tensor,
    dv: cute.Tensor,
    descale_q: Optional[cute.Tensor],
    descale_k: Optional[cute.Tensor],
    descale_v: Optional[cute.Tensor],
    descale_s: Optional[cute.Tensor],
    scale_s: Optional[cute.Tensor],
    descale_do: Optional[cute.Tensor],
    descale_dp: Optional[cute.Tensor],
    scale_dk: Optional[cute.Tensor],
    scale_dv: Optional[cute.Tensor],
    scale_dp: Optional[cute.Tensor],
    amax_dk: Optional[cute.Tensor],
    amax_dv: Optional[cute.Tensor],
    amax_dp: Optional[cute.Tensor],
    scale: cutlass.Float32,
    causal: cutlass.Constexpr[bool],
    stream: cuda.CUstream,
    ratio: cutlass.Constexpr[int] = 1,
    qt: Optional[cute.Tensor] = None,
    dot: Optional[cute.Tensor] = None,
    sf_q: Optional[cute.Tensor] = None,
    sf_qt: Optional[cute.Tensor] = None,
    sf_k: Optional[cute.Tensor] = None,
    sf_v: Optional[cute.Tensor] = None,
    sf_do: Optional[cute.Tensor] = None,
    sf_dot: Optional[cute.Tensor] = None,
):
    host(q, k, v, do, lse, delta, dk, dv, qt, k, dot, sf_q, sf_k, sf_v, sf_do, sf_qt, sf_k, sf_dot, amax_dk, amax_dv, scale, causal, WINDOW, False, stream)


@cute.jit
def dq_host(
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    do: cute.Tensor,
    lse: cute.Tensor,
    delta: cute.Tensor,
    dq: cute.Tensor,
    descale_q: Optional[cute.Tensor],
    descale_k: Optional[cute.Tensor],
    descale_v: Optional[cute.Tensor],
    descale_s: Optional[cute.Tensor],
    scale_s: Optional[cute.Tensor],
    descale_do: Optional[cute.Tensor],
    descale_dp: Optional[cute.Tensor],
    scale_dq: Optional[cute.Tensor],
    scale_dp: Optional[cute.Tensor],
    amax_dq: Optional[cute.Tensor],
    amax_dp: Optional[cute.Tensor],
    scale: cutlass.Float32,
    causal: cutlass.Constexpr[bool],
    stream: cuda.CUstream,
    ratio: cutlass.Constexpr[int] = 1,
    kt: Optional[cute.Tensor] = None,
    sf_q: Optional[cute.Tensor] = None,
    sf_do: Optional[cute.Tensor] = None,
    sf_k: Optional[cute.Tensor] = None,
    sf_kt: Optional[cute.Tensor] = None,
    sf_v: Optional[cute.Tensor] = None,
):
    host(q, k, v, do, lse, delta, dq, dq, q, kt, do, sf_q, sf_k, sf_v, sf_do, sf_q, sf_kt, sf_do, amax_dq, None, scale, causal, WINDOW, True, stream)
