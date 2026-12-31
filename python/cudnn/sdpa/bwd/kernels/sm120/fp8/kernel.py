# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""SM120 per-tensor FP8 mma.sync backward with SMEM tiling and fixed row ownership.

One multi-warp CTA owns a ``TILE_M x D`` gradient tile across the full head
width (no D-chunk grid duplication). Stationary owner tiles (K/V for dK/dV,
Q/dO for dQ) are staged once via ``cp.async`` into XOR-swizzled shared memory.
Partner tiles (Q/dO for dK/dV, K/V for dQ) stream through a single shared-memory
stage with overlapped ``cp.async`` groups, ``ldmatrix`` for QK/dP, and
``ldmatrix.m16n16.x2.trans.b8`` (LDSM.8.MT1616) for dQ/dK/dV. Only the linear
delta buffer is global scratch; fixed row ownership and ascending K32 MMA
order preserve bitwise determinism and batch invariance.

Tile geometry is selected at compile time from ``D_QK``:
- ``D_QK <= 128``:  ``(W_M=2, W_C=4, TILE_N=64)`` -> 32x64 tile, 8 warps.
- ``D_QK <= 256``:  ``(W_M=2, W_C=4, TILE_N=32)`` -> 32x32 tile, 8 warps.
- ``D_QK <= 512``:  ``(W_M=2, W_C=4, TILE_N=32)`` -> 32x32 tile, 8 warps.

Shared-memory buffers and barrier ownership (Rule 11):
- ``sOwnA``, ``sOwnB``: written once by cooperative ``cp.async`` before the
  loop, drained by ``cp_async_wait_group(0)`` + ``bar.sync 0``, read-only in
  the mainloop.
- ``sOtherA``, ``sOtherB``: refilled once per ``(rh, other)`` iteration by
  cooperative ``cp.async`` (group 0 for A, group 1 for B), made visible by
  ``cp_async_wait_group`` + ``bar.sync 0``, released before the next refill by
  ``consume_then_arrive`` on ``mb_empty`` using one final word of each
  independent ``grad`` (and ``gradv``) accumulator chain fed by the stage.
- ``sdS`` (and ``sP``, ``sLD`` for dK/dV): written by warps
  before ``bar.sync 0``, read by all warps before the next refill
  (``sLD`` holds staged ``lse``/``delta`` and is consumed before the
  post-softmax ``bar.sync 0``; ``sdS``/``sP`` are consumed by ``ldmatrix``
  into ``grad``/``gradv`` and released by ``mb_empty`` ``consume_then_arrive``).
"""

from typing import Optional

import cutlass
import cutlass.cute as cute
from cuda.bindings import driver as cuda
from cutlass.base_dsl.typing import Pointer
from cutlass.experimental import primitives as nvvm

from cudnn.frost.tile_dsl.consume import consume_then_arrive, release_zero
from cudnn.frost.tile_dsl.mma import mma_m16n8k32_f32
from cudnn.frost.tile_dsl.pointwise import fmax_f32, fp32_to_fp16, fp32_to_fp8x2
from cudnn.frost.tile_dsl.swizzle import swizzle_xor
from cudnn.sdpa.bwd.kernels.sm100._fp8_common import _fold_amax, _scalar

FP8 = cutlass.Float8E4M3FN
SPEC = globals().get("FROST_TEMPLATE_PARAMS", (128, 128, False, False, 0, "sm120"))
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
def _score_smem(
    sA,
    sB,
    wm,
    wc,
    lane,
    *,
    tile_m: cutlass.Constexpr[int],
    tile_n: cutlass.Constexpr[int],
    d_actual: cutlass.Constexpr[int],
    chunk: cutlass.Constexpr[int],
    n_w: cutlass.Constexpr[int],
):
    n_frags = cutlass.const_expr(n_w // 8)
    k_steps = cutlass.const_expr(_ceil_div(d_actual, 32))
    accum = cutlass.Array(cutlass.Float32, n_frags * 4, alignment=16)
    for i in cutlass.range_constexpr(n_frags * 4):
        accum[i] = cutlass.Float32(0.0)
    a_row = wm * 16 + (lane % 16)
    a_col_off = (lane // 16) * 16
    if cutlass.const_expr(n_w >= 16):
        b_row_off = (lane // 16) * 8 + (lane % 8)
        b_col_off = ((lane // 8) % 2) * 16
        for kc in cutlass.range_constexpr(k_steps):
            a_ptr = _smem_ptr(sA, tile_m, chunk, a_row, kc * 32 + a_col_off)
            av = nvvm.ldmatrix(a_ptr, 4, nvvm.MMALayout.ROW)
            for np in cutlass.range_constexpr(n_frags // 2):
                b_row = wc * n_w + np * 16 + b_row_off
                b_ptr = _smem_ptr(sB, tile_n, chunk, b_row, kc * 32 + b_col_off)
                bv = nvvm.ldmatrix(b_ptr, 4, nvvm.MMALayout.ROW)
                off0 = (np * 2) * 4
                off1 = off0 + 4
                v0 = mma_m16n8k32_f32(av[0], av[1], av[2], av[3], bv[0], bv[1], accum[off0 + 0], accum[off0 + 1], accum[off0 + 2], accum[off0 + 3], FP8)
                for i in cutlass.range_constexpr(4):
                    accum[off0 + i] = v0[i]
                v1 = mma_m16n8k32_f32(av[0], av[1], av[2], av[3], bv[2], bv[3], accum[off1 + 0], accum[off1 + 1], accum[off1 + 2], accum[off1 + 3], FP8)
                for i in cutlass.range_constexpr(4):
                    accum[off1 + i] = v1[i]
    else:
        b_row_off = lane % 8
        b_col_off = ((lane // 8) % 2) * 16
        for kc in cutlass.range_constexpr(k_steps):
            a_ptr = _smem_ptr(sA, tile_m, chunk, a_row, kc * 32 + a_col_off)
            av = nvvm.ldmatrix(a_ptr, 4, nvvm.MMALayout.ROW)
            for nf in cutlass.range_constexpr(n_frags):
                b_row = wc * n_w + nf * 8 + b_row_off
                b_ptr = _smem_ptr(sB, tile_n, chunk, b_row, kc * 32 + b_col_off)
                bv = nvvm.ldmatrix(b_ptr, 2, nvvm.MMALayout.ROW)
                off = nf * 4
                v = mma_m16n8k32_f32(av[0], av[1], av[2], av[3], bv[0], bv[1], accum[off + 0], accum[off + 1], accum[off + 2], accum[off + 3], FP8)
                for i in cutlass.range_constexpr(4):
                    accum[off + i] = v[i]
    return accum


@cute.jit
def _grad_smem(
    accum,
    sA,
    sB,
    wm,
    wc,
    lane,
    *,
    tile_m: cutlass.Constexpr[int],
    tile_n: cutlass.Constexpr[int],
    chunk_n: cutlass.Constexpr[int],
    c_slice: cutlass.Constexpr[int],
    chunk_b: cutlass.Constexpr[int],
):
    a_row = wm * 16 + (lane % 16)
    a_col_off = (lane // 16) * 16
    k32_steps = cutlass.const_expr(tile_n // 32)
    d_pairs = cutlass.const_expr(c_slice // 16)
    for k32 in cutlass.range_constexpr(k32_steps):
        a_ptr = _smem_ptr(sA, tile_m, chunk_n, a_row, k32 * 32 + a_col_off)
        av = nvvm.ldmatrix(a_ptr, 4, nvvm.MMALayout.ROW)
        b_row = k32 * 32 + lane
        for dp in cutlass.range_constexpr(d_pairs):
            b_col = wc * c_slice + dp * 16
            b_ptr = _smem_ptr(sB, tile_n, chunk_b, b_row, b_col)
            bv = nvvm.ldmatrix(b_ptr, 4, nvvm.MMALayout.COL, shape=nvvm.LoadShape.M16N16, src_format=nvvm.LoadSrcFormat.B8)
            off0 = (dp * 2) * 4
            off1 = off0 + 4
            v0 = mma_m16n8k32_f32(av[0], av[1], av[2], av[3], bv[0], bv[2], accum[off0 + 0], accum[off0 + 1], accum[off0 + 2], accum[off0 + 3], FP8)
            for i in cutlass.range_constexpr(4):
                accum[off0 + i] = v0[i]
            v1 = mma_m16n8k32_f32(av[0], av[1], av[2], av[3], bv[1], bv[3], accum[off1 + 0], accum[off1 + 1], accum[off1 + 2], accum[off1 + 3], FP8)
            for i in cutlass.range_constexpr(4):
                accum[off1 + i] = v1[i]


@cute.jit
def _store_slice(
    accum,
    out,
    batch,
    head,
    owner,
    wm,
    wc,
    factor,
    out_scale,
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
                v0 = accum[i] * factor
                v1 = accum[i + 1] * factor
                maximum = fmax_f32(maximum, fmax_f32(cute.math.abs(v0), cute.math.abs(v1)))
                ptr = base_ptr + cutlass.Int64(row) * row_stride + cutlass.Int64(col)
                if cutlass.const_expr(out.element_type == FP8):
                    Pointer(ptr, dtype=cutlass.Uint16).store(fp32_to_fp8x2(v0 * out_scale, v1 * out_scale))
                else:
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
    scales: tuple,
    amax_g: Optional[cute.Tensor],
    amax_v: Optional[cute.Tensor],
    amax_p: Optional[cute.Tensor],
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
    c_qk = cutlass.const_expr(_ceil_div(d_qk, 16 * w_c) * 16)
    c_v = cutlass.const_expr(_ceil_div(d_v, 16 * w_c) * 16)
    d_smem_qk = cutlass.const_expr(max(32, w_c * c_qk))
    d_smem_v = cutlass.const_expr(max(32, w_c * c_v))
    chunk_qk = cutlass.const_expr(_chunk_bytes(d_smem_qk))
    chunk_v = cutlass.const_expr(_chunk_bytes(d_smem_v))
    chunk_n = cutlass.const_expr(_chunk_bytes(tile_n))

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
    sLD = cutlass.Array(cutlass.Float32, (tile_n * 2) if cutlass.const_expr(not dq) else 4, alignment=16, space=cutlass.AddressSpace.smem)
    mb_empty = cutlass.Array(cutlass.Int64, 1, alignment=8, space=cutlass.AddressSpace.smem)

    if tid == 0:
        nvvm.mbarrier_init(mb_empty, nt)
    nvvm.fence_mbarrier_init()

    grad = cutlass.Array(cutlass.Float32, c_qk // 2, alignment=16)
    for i in cutlass.range(c_qk // 2, unroll_full=True):
        grad[i] = cutlass.Float32(0.0)
    gradv = cutlass.Array(cutlass.Float32, (c_v // 2) if cutlass.const_expr(not dq) else 1, alignment=16)
    if cutlass.const_expr(not dq):
        for i in cutlass.range(c_v // 2, unroll_full=True):
            gradv[i] = cutlass.Float32(0.0)

    log2e = cutlass.Float32(1.4426950408889634)
    score_scale_log2 = (scale * _scalar(scales[0]) * _scalar(scales[1])) * log2e
    # Delta and P are unscaled; the P scale is applied only for the dV product.
    s_scale = _scalar(scales[4])
    delta_scale = scale * _scalar(scales[9])
    dp_factor = delta_scale * _scalar(scales[2]) * _scalar(scales[5])
    maximum = cutlass.Float32(0.0)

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
    else:
        _stage_tile_cp_async(sOwnA, k, batch, head, owner * tile_m, rows=tile_m, d_smem=d_smem_qk, d_actual=d_qk, chunk=chunk_qk, num_threads=nt, tid=tid)
        _stage_tile_cp_async(sOwnB, v, batch, head, owner * tile_m, rows=tile_m, d_smem=d_smem_v, d_actual=d_v, chunk=chunk_v, num_threads=nt, tid=tid)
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
                del_r0 = delta[batch, hq, qi0] * delta_scale
            if qi1 < sq:
                lse_r1 = lse[batch, hq, qi1] * log2e
                del_r1 = delta[batch, hq, qi1] * delta_scale
        for other in cutlass.range(lo, hi, unroll=1):
            if iter_idx > 0:
                phase = (iter_idx - 1) & cutlass.Int32(1)
                while not nvvm.mbarrier_try_wait_parity(mb_empty, phase):
                    pass
            if cutlass.const_expr(dq):
                _stage_tile_cp_async(
                    sOtherA, k, batch, hk, other * tile_n, rows=tile_n, d_smem=d_smem_qk, d_actual=d_qk, chunk=chunk_qk, num_threads=nt, tid=tid
                )
            else:
                _stage_tile_cp_async(
                    sOtherA, q, batch, hq, other * tile_n, rows=tile_n, d_smem=d_smem_qk, d_actual=d_qk, chunk=chunk_qk, num_threads=nt, tid=tid
                )
            nvvm.cp_async_commit_group()
            if cutlass.const_expr(dq):
                _stage_tile_cp_async(sOtherB, v, batch, hk, other * tile_n, rows=tile_n, d_smem=d_smem_v, d_actual=d_v, chunk=chunk_v, num_threads=nt, tid=tid)
            else:
                _stage_tile_cp_async(sOtherB, do, batch, hq, other * tile_n, rows=tile_n, d_smem=d_smem_v, d_actual=d_v, chunk=chunk_v, num_threads=nt, tid=tid)
            nvvm.cp_async_commit_group()
            if cutlass.const_expr(not dq):
                if tid < tile_n:
                    qi_ld = other * tile_n + tid
                    lv_ld = cutlass.Float32(0.0)
                    dv_ld = cutlass.Float32(0.0)
                    if qi_ld < sq:
                        lv_ld = lse[batch, hq, qi_ld] * log2e
                        dv_ld = delta[batch, hq, qi_ld] * delta_scale
                    sLD[tid] = lv_ld
                    sLD[tile_n + tid] = dv_ld

            nvvm.cp_async_wait_group(1)
            nvvm.barrier_cta_sync(0, thread_count=nt)
            scores = _score_smem(sOwnA, sOtherA, wm, wc, lane, tile_m=tile_m, tile_n=tile_n, d_actual=d_qk, chunk=chunk_qk, n_w=n_w)

            nvvm.cp_async_wait_group(0)
            nvvm.barrier_cta_sync(0, thread_count=nt)
            deriv = _score_smem(sOwnB, sOtherB, wm, wc, lane, tile_m=tile_m, tile_n=tile_n, d_actual=d_v, chunk=chunk_v, n_w=n_w)

            for nf in cutlass.range_constexpr(n_frags):
                for half in cutlass.range_constexpr(2):
                    r = wm * 16 + lane // 4 + half * 8
                    col = wc * n_w + nf * 8 + (lane % 4) * 2
                    p0, p1 = cutlass.Float32(0.0), cutlass.Float32(0.0)
                    d0, d1 = cutlass.Float32(0.0), cutlass.Float32(0.0)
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
                            prob = cute.math.exp2(scores[idx] * score_scale_log2 - lv, fastmath=True)
                            dsval = (deriv[idx] * dp_factor - dv_s) * prob
                        maximum = fmax_f32(maximum, cute.math.abs(dsval))
                        if cutlass.const_expr(j == 0):
                            p0, d0 = prob, dsval
                        else:
                            p1, d1 = prob, dsval
                    ds_dst = _smem_ptr(sdS, tile_m, chunk_n, r, col)
                    Pointer(ds_dst, dtype=cutlass.Uint16).store(fp32_to_fp8x2(d0, d1))
                    if cutlass.const_expr(not dq):
                        p_dst = _smem_ptr(sP, tile_m, chunk_n, r, col)
                        Pointer(p_dst, dtype=cutlass.Uint16).store(fp32_to_fp8x2(p0 * s_scale, p1 * s_scale))
            nvvm.barrier_cta_sync(0, thread_count=nt)
            _grad_smem(grad, sdS, sOtherA, wm, wc, lane, tile_m=tile_m, tile_n=tile_n, chunk_n=chunk_n, c_slice=c_qk, chunk_b=chunk_qk)
            if cutlass.const_expr(not dq):
                _grad_smem(gradv, sP, sOtherB, wm, wc, lane, tile_m=tile_m, tile_n=tile_n, chunk_n=chunk_n, c_slice=c_v, chunk_b=chunk_v)

            # One final accumulator word per independent m16n8 chain proves every
            # LDSM/ldmatrix read from sOtherA/sOtherB/sdS/sP finished before refill.
            # Every lane arrives (init count = nt) so each lane orders its own reads.
            consumed = [grad[nf * 4] for nf in range(c_qk // 8)]
            if cutlass.const_expr(not dq):
                consumed.extend(gradv[nf * 4] for nf in range(c_v // 8))
            consume_then_arrive(mb_empty, tuple(consumed), rz)
            iter_idx = iter_idx + cutlass.Int32(1)

    # Defer epilogue-only scalar loads until after the mainloop to minimize register pressure.
    factor = _scalar(scales[6]) * _scalar(scales[1] if cutlass.const_expr(dq) else scales[0])
    _store_slice(grad, dg, batch, head, owner, wm, wc, factor, _scalar(scales[7]), amax_g, tile_m=tile_m, c_slice=c_qk)
    if cutlass.const_expr(not dq):
        _store_slice(gradv, dv, batch, head, owner, wm, wc, _scalar(scales[3]) * _scalar(scales[5]), _scalar(scales[8]), amax_v, tile_m=tile_m, c_slice=c_v)
    if cutlass.const_expr(amax_p is not None):
        _fold_amax(maximum / _scalar(scales[9]), amax_p)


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
    scales,
    amax_g,
    amax_v,
    amax_p,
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
    kernel(q, k, v, do, lse, delta, dg, dv, scales, amax_g, amax_v, amax_p, scale, causal, window, dq, cutlass.Int32(0)).launch(
        grid=((rows + tile_m - 1) // tile_m, heads, q.shape[0]), block=(nt, 1, 1), stream=stream
    )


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
    descale_q: cute.Tensor,
    descale_k: cute.Tensor,
    descale_v: cute.Tensor,
    descale_s: cute.Tensor,
    scale_s: cute.Tensor,
    descale_do: cute.Tensor,
    descale_dp: cute.Tensor,
    scale_dk: cute.Tensor,
    scale_dv: cute.Tensor,
    scale_dp: cute.Tensor,
    amax_dk: Optional[cute.Tensor],
    amax_dv: Optional[cute.Tensor],
    amax_dp: Optional[cute.Tensor],
    scale: cutlass.Float32,
    causal: cutlass.Constexpr[bool],
    stream: cuda.CUstream,
    ratio: cutlass.Constexpr[int] = 1,
):
    scales = (descale_q, descale_k, descale_v, descale_s, scale_s, descale_do, descale_dp, scale_dk, scale_dv, scale_dp)
    host(q, k, v, do, lse, delta, dk, dv, scales, amax_dk, amax_dv, amax_dp, scale, causal, WINDOW, False, stream)


@cute.jit
def dq_host(
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    do: cute.Tensor,
    lse: cute.Tensor,
    delta: cute.Tensor,
    dq: cute.Tensor,
    descale_q: cute.Tensor,
    descale_k: cute.Tensor,
    descale_v: cute.Tensor,
    descale_s: cute.Tensor,
    scale_s: cute.Tensor,
    descale_do: cute.Tensor,
    descale_dp: cute.Tensor,
    scale_dq: cute.Tensor,
    scale_dp: cute.Tensor,
    amax_dq: Optional[cute.Tensor],
    amax_dp: Optional[cute.Tensor],
    scale: cutlass.Float32,
    causal: cutlass.Constexpr[bool],
    stream: cuda.CUstream,
    ratio: cutlass.Constexpr[int] = 1,
):
    scales = (descale_q, descale_k, descale_v, descale_s, scale_s, descale_do, descale_dp, scale_dq, scale_dq, scale_dp)
    host(q, k, v, do, lse, delta, dq, dq, scales, amax_dq, None, amax_dp, scale, causal, WINDOW, True, stream)
