# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM120 8-warp FP16/BF16 wide backward (256 < max(D_QK, D_V) <= 576/512, dense).

Replaces the 2-warp 16x16 SM80 two-subgroup fallback on dense SM120 wide graphs
(0 < D_QK <= 576, 0 < D_V <= 512, 8-aligned, no bias/sink/RoPE) with an 8-warp
(2x4) CTA owning a 32xD gradient tile across full head width using a 3-stage
d_chunk=64 SMEM ring buffer (<= 94,464 B at D=512, <= 98,560 B at 576x512, zero
spills).

Shared-memory buffers and synchronization:
- ``sOwnA``, ``sOwnB``: stationary owner tiles staged once via ``cp.async``
  before the loop, drained by ``cp_async_wait_group(0)`` + ``bar.sync 0``, and
  read-only throughout the mainloop.
- ``sOtherA``, ``sOtherB``: 3-stage ring buffer (3 x 4,096 B per buffer). Phase A
  walks ``dc = 0 .. d_chunks - 1``, prefetching ``(dc + 1) % 3`` while draining
  ``dc % 3`` with ``cp_async_wait_group(1)`` + ``bar.sync 0``. Phase B walks
  each buffer in reverse so the last ``min(3, d_chunks)`` chunks left hot in
  SMEM by Phase A are consumed with zero global/L1 reload while prefetching
  ``step + 2`` two iterations ahead into the slot retired by ``step - 1``'s
  ``bar.sync 0``.
- ``sLD``: staged ``lse * log2e`` and ``delta`` for dK/dV, written before
  Phase A ``dc = 0``'s ``bar.sync 0`` and retired by Phase B's trailing
  ``bar.sync 0``.
- ``sdS`` (and ``sP`` for dK/dV): written after Phase A, made visible by the
  pre-Phase-B ``bar.sync 0``, and retired by Phase B's trailing ``bar.sync 0``.

Fixed row ownership and ascending (rh, other, K-step) MMA order make every run
bitwise deterministic without atomics or split reductions.
"""

import hashlib
from pathlib import Path
from typing import Optional

import cutlass
import cutlass.cute as cute
from cutlass.base_dsl.typing import Pointer
from cutlass.experimental import primitives as nvvm

from cudnn.frost.tile_dsl.mma import mma_m16n8k16_f32
from cudnn.frost.tile_dsl.pointwise import fp32_to_fp16
from cudnn.frost.tile_dsl.swizzle import swizzle_xor

FROST_SOURCE_DIGEST = hashlib.sha256(Path(__file__).read_bytes() + (Path(__file__).parent / "host.py").read_bytes()).hexdigest()[:16]


_THREADS = 256
_TILE = 32
_N_W = 8
_D_CHUNK = 64
_CHUNK_B = 128
_CHUNK_N_B = 64
_STAGE_B = _TILE * _D_CHUNK * 2  # 4,096 B per ring stage


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


@cute.jit
def _smem_ptr_b(slab, chunk_b: cutlass.Constexpr[int], row, col_b):
    c_idx = col_b // chunk_b
    c_off = col_b % chunk_b
    phys_row = c_idx * _TILE + row
    return slab.data_ptr() + phys_row * chunk_b + swizzle_xor(phys_row, c_off, chunk_b, 1)


@cute.jit
def _stage_half_cp_async(
    slab,
    t,
    batch,
    head,
    row_base,
    live_rows,
    col_elem_base,
    tid,
    *,
    cols_elems: cutlass.Constexpr[int],
    d_actual: cutlass.Constexpr[int],
    cache: cutlass.Constexpr,
    stage_byte_off: cutlass.Constexpr[int] = 0,
):
    copy_b = 16
    chunks_per_row = (cols_elems * 2) // copy_b
    total_chunks = _TILE * chunks_per_row
    assert total_chunks % _THREADS == 0
    iters = total_chunks // _THREADS
    base_ptr = (
        t.iterator.raw_ptr()
        + cutlass.Int64(batch) * cutlass.Int64(t.stride[0])
        + cutlass.Int64(head) * cutlass.Int64(t.stride[2])
        + cutlass.Int64(col_elem_base)
    )
    row_stride = cutlass.Int64(t.stride[1])
    for it in cutlass.range_constexpr(iters):
        idx = it * _THREADS + tid
        r = idx // chunks_per_row
        cb = (idx % chunks_per_row) * copy_b
        row_abs = row_base + r
        col_elem = col_elem_base + (cb // 2)
        live = (row_abs < live_rows) & (col_elem < d_actual)
        safe_r = row_abs if (row_abs < live_rows) else cutlass.Int32(0)
        safe_cb = cb if (col_elem < d_actual) else cutlass.Int32(0)
        src = base_ptr + cutlass.Int64(safe_r) * row_stride + cutlass.Int64(safe_cb // 2)
        dst = _smem_ptr_b(slab, _CHUNK_B, r, cb) + stage_byte_off
        nvvm.cp_async_shared_global(dst, src, copy_b, cache, cp_size=cutlass.Int32(copy_b) if live else cutlass.Int32(0))


@cute.jit
def _score_chunk_half(accum, sA, sB, a_col_elem_base, wm, wc, lane, *, ab_dtype: cutlass.Constexpr, b_stage_off: cutlass.Constexpr[int]):
    a_row = wm * 16 + (lane % 16)
    a_col_b_off = (lane // 16) * 16
    b_row = wc * _N_W + (lane % 8)
    b_col_b_off = ((lane // 8) % 2) * 16
    for kc in cutlass.range_constexpr(_D_CHUNK // 16):
        av = nvvm.ldmatrix(_smem_ptr_b(sA, _CHUNK_B, a_row, a_col_elem_base * 2 + kc * 32 + a_col_b_off), 4, nvvm.MMALayout.ROW)
        bv = nvvm.ldmatrix(_smem_ptr_b(sB, _CHUNK_B, b_row, kc * 32 + b_col_b_off) + b_stage_off, 2, nvvm.MMALayout.ROW)
        v = mma_m16n8k16_f32(av[0], av[1], av[2], av[3], bv[0], bv[1], accum[0], accum[1], accum[2], accum[3], ab_dtype)
        for i in cutlass.range_constexpr(4):
            accum[i] = v[i]


@cute.jit
def _grad_chunk64_half(accum, dc_off: cutlass.Constexpr[int], sA, sB, wm, wc, lane, *, ab_dtype: cutlass.Constexpr, b_stage_off: cutlass.Constexpr[int]):
    a_row = wm * 16 + (lane % 16)
    a_col_b_off = (lane // 16) * 16
    b_col_elems = wc * 16 + (lane // 16) * 8
    for k16 in cutlass.range_constexpr(_TILE // 16):
        av = nvvm.ldmatrix(_smem_ptr_b(sA, _CHUNK_N_B, a_row, k16 * 32 + a_col_b_off), 4, nvvm.MMALayout.ROW)
        bv = nvvm.ldmatrix(_smem_ptr_b(sB, _CHUNK_B, k16 * 16 + (lane % 16), b_col_elems * 2) + b_stage_off, 4, nvvm.MMALayout.COL)
        off0, off1 = dc_off, dc_off + 4
        v0 = mma_m16n8k16_f32(av[0], av[1], av[2], av[3], bv[0], bv[1], accum[off0], accum[off0 + 1], accum[off0 + 2], accum[off0 + 3], ab_dtype)
        v1 = mma_m16n8k16_f32(av[0], av[1], av[2], av[3], bv[2], bv[3], accum[off1], accum[off1 + 1], accum[off1 + 2], accum[off1 + 3], ab_dtype)
        for i in cutlass.range_constexpr(4):
            accum[off0 + i] = v0[i]
            accum[off1 + i] = v1[i]


@cute.jit
def _store_wide_half(
    accum,
    out,
    batch,
    head,
    owner,
    live_rows,
    wm,
    wc,
    factor,
    *,
    d_chunks: cutlass.Constexpr[int],
    d_actual: cutlass.Constexpr[int],
    io_dtype: cutlass.Constexpr,
    write_zero: cutlass.Constexpr[bool] = False,
):
    lane = cute.arch.lane_idx()
    cap_rows = out.shape[1]
    base_ptr = out.iterator.raw_ptr() + cutlass.Int64(batch) * cutlass.Int64(out.stride[0]) + cutlass.Int64(head) * cutlass.Int64(out.stride[2])
    row_stride = cutlass.Int64(out.stride[1])
    zero_pair = fp32_to_fp16(cutlass.Float32(0.0), cutlass.Float32(0.0), dtype=io_dtype)
    zero_factor = factor == cutlass.Float32(0.0)
    for dc in cutlass.range_constexpr(d_chunks):
        for nf in cutlass.range_constexpr(2):
            for half in cutlass.range_constexpr(2):
                row = owner * _TILE + wm * 16 + lane // 4 + half * 8
                col = dc * 64 + wc * 16 + nf * 8 + (lane % 4) * 2
                if (row < cap_rows) & (col < d_actual):
                    ptr = base_ptr + cutlass.Int64(row) * row_stride + cutlass.Int64(col)
                    if cutlass.const_expr(write_zero):
                        Pointer(ptr, dtype=cutlass.Int32).store(zero_pair)
                    elif (row < live_rows) & (not zero_factor):
                        i = dc * 8 + nf * 4 + half * 2
                        Pointer(ptr, dtype=cutlass.Int32).store(fp32_to_fp16(accum[i] * factor, accum[i + 1] * factor, dtype=io_dtype))
                    else:
                        Pointer(ptr, dtype=cutlass.Int32).store(zero_pair)


@cute.jit
def _load_stats_elem(t, batch, head, row):
    ptr = (
        t.iterator.raw_ptr()
        + cutlass.Int64(batch) * cutlass.Int64(t.stride[0])
        + cutlass.Int64(head) * cutlass.Int64(t.stride[1])
        + cutlass.Int64(row) * cutlass.Int64(t.stride[2])
    )
    return ptr.load()


@cute.jit
def _clamp_len(len_tensor: Optional[cute.Tensor], batch, cap):
    if cutlass.const_expr(len_tensor is None):
        return cap
    raw = (len_tensor.iterator.raw_ptr() + cutlass.Int64(batch)).load()
    return cute.math.min(cute.math.max(raw, cutlass.Int32(0)), cap)


@cute.kernel
def delta_half_kernel(
    o,
    do,
    delta,
    seq_q: Optional[cute.Tensor],
    d_v: cutlass.Constexpr[int],
):
    row, head, batch = cute.arch.block_idx()
    tid = cute.arch.thread_idx()[0]
    sq_b = _clamp_len(seq_q, batch, o.shape[1])
    if row < sq_b:
        acc = cutlass.Float32(0.0)
        base_o = (
            o.iterator.raw_ptr()
            + cutlass.Int64(batch) * cutlass.Int64(o.stride[0])
            + cutlass.Int64(row) * cutlass.Int64(o.stride[1])
            + cutlass.Int64(head) * cutlass.Int64(o.stride[2])
        )
        base_d = (
            do.iterator.raw_ptr()
            + cutlass.Int64(batch) * cutlass.Int64(do.stride[0])
            + cutlass.Int64(row) * cutlass.Int64(do.stride[1])
            + cutlass.Int64(head) * cutlass.Int64(do.stride[2])
        )
        iters = cutlass.const_expr(_ceil_div(d_v, 128))
        for it in cutlass.range_constexpr(iters):
            col = tid + it * 128
            if cutlass.const_expr(d_v % 128 != 0):
                if col < d_v:
                    ov = cutlass.Float32((base_o + cutlass.Int64(col)).load())
                    dv = cutlass.Float32((base_d + cutlass.Int64(col)).load())
                    acc = acc + ov * dv
            else:
                ov = cutlass.Float32((base_o + cutlass.Int64(col)).load())
                dv = cutlass.Float32((base_d + cutlass.Int64(col)).load())
                acc = acc + ov * dv
        for step in cutlass.range_constexpr(5):
            acc = acc + nvvm.shfl_sync(thread_mask=0xFFFFFFFF, val=acc, offset=1 << (4 - step), mask_and_clamp=0x1F, kind=nvvm.Shfl.BFLY)
        sW = cutlass.Array(cutlass.Float32, 4, alignment=16, space=cutlass.AddressSpace.smem)
        if tid % 32 == 0:
            sW[tid // 32] = acc
        nvvm.barrier_cta_sync(0, thread_count=128)
        if tid == 0:
            (
                delta.iterator.raw_ptr()
                + cutlass.Int64(batch) * cutlass.Int64(delta.stride[0])
                + cutlass.Int64(head) * cutlass.Int64(delta.stride[1])
                + cutlass.Int64(row)
            ).store(sW[0] + sW[1] + sW[2] + sW[3])


delta_half_kernel.set_name_prefix("cudnn")


@cute.kernel
def bwd_wide_8warp_kernel(
    q,
    k,
    v,
    do,
    lse,
    delta,
    dg,
    dv,
    seq_q: Optional[cute.Tensor],
    seq_kv: Optional[cute.Tensor],
    scale: cutlass.Float32,
    scale_log2: cutlass.Float32,
    causal: cutlass.Constexpr[bool],
    bottom_right: cutlass.Constexpr[bool],
    has_swa: cutlass.Constexpr[bool],
    swa_window: cutlass.Constexpr[int],
    right_bound: cutlass.Constexpr[int],
    dq: cutlass.Constexpr[bool],
    d_qk: cutlass.Constexpr[int],
    d_v: cutlass.Constexpr[int],
    io_dtype: cutlass.Constexpr,
):
    d_chunks_qk = cutlass.const_expr(_ceil_div(d_qk, _D_CHUNK))
    d_chunks_v = cutlass.const_expr(_ceil_div(d_v, _D_CHUNK))
    d_chunks_max = cutlass.const_expr(max(d_chunks_qk, d_chunks_v))
    d_smem_qk = cutlass.const_expr(d_chunks_qk * _D_CHUNK)
    d_smem_v = cutlass.const_expr(d_chunks_v * _D_CHUNK)

    owner, head, batch = cute.arch.block_idx()
    tid = cute.arch.thread_idx()[0]
    warp = tid // 32
    lane = tid % 32
    wm = warp // 4
    wc = warp % 4

    sq_cap, skv_cap = q.shape[1], k.shape[1]
    sq_b = _clamp_len(seq_q, batch, sq_cap)
    skv_b = _clamp_len(seq_kv, batch, skv_cap)
    own_live = sq_b if cutlass.const_expr(dq) else skv_b
    other_live = skv_b if cutlass.const_expr(dq) else sq_b

    own_a, own_b = (q, do) if cutlass.const_expr(dq) else (k, v)
    oth_a, oth_b = (k, v) if cutlass.const_expr(dq) else (q, do)
    oth_cache_b = nvvm.LoadCacheModifier.CG if cutlass.const_expr(dq) else nvvm.LoadCacheModifier.CA

    # 3-stage ring buffer: max 32K + 32K + 3*4K + 3*4K + 2K + 2K + 256B = 94,464 B at D=512
    # (36K + 32K + ... = 98,560 B at 576x512; SM120 opt-in limit is 101,376 B).
    sOwnA = cutlass.Array(cutlass.Uint8, _TILE * d_smem_qk * 2, alignment=128, space=cutlass.AddressSpace.smem)
    sOwnB = cutlass.Array(cutlass.Uint8, _TILE * d_smem_v * 2, alignment=128, space=cutlass.AddressSpace.smem)
    sOtherA = cutlass.Array(cutlass.Uint8, 3 * _STAGE_B, alignment=128, space=cutlass.AddressSpace.smem)
    sOtherB = cutlass.Array(cutlass.Uint8, 3 * _STAGE_B, alignment=128, space=cutlass.AddressSpace.smem)
    sdS = cutlass.Array(cutlass.Uint8, _TILE * _TILE * 2, alignment=128, space=cutlass.AddressSpace.smem)
    sP = cutlass.Array(cutlass.Uint8, (_TILE * _TILE * 2) if cutlass.const_expr(not dq) else 16, alignment=128, space=cutlass.AddressSpace.smem)
    sLD = cutlass.Array(cutlass.Float32, (_TILE * 2) if cutlass.const_expr(not dq) else 4, alignment=16, space=cutlass.AddressSpace.smem)

    # Fast exit for wholly padded owner tiles while still zero-filling declared gradient rows.
    if owner * _TILE >= own_live:
        _store_wide_half(
            None, dg, batch, head, owner, own_live, wm, wc, cutlass.Float32(0.0), d_chunks=d_chunks_qk, d_actual=d_qk, io_dtype=io_dtype, write_zero=True
        )
        if cutlass.const_expr(not dq):
            _store_wide_half(
                None, dv, batch, head, owner, own_live, wm, wc, cutlass.Float32(0.0), d_chunks=d_chunks_v, d_actual=d_v, io_dtype=io_dtype, write_zero=True
            )
    else:
        ratio = q.shape[2] // k.shape[2]

        grad_elems = cutlass.const_expr(d_chunks_qk * 8)
        gradv_elems = cutlass.const_expr((d_chunks_v * 8) if cutlass.const_expr(not dq) else 1)
        grad = cutlass.Array(cutlass.Float32, grad_elems, alignment=16)
        for i in cutlass.range(grad_elems, unroll_full=True):
            grad[i] = cutlass.Float32(0.0)
        gradv = cutlass.Array(cutlass.Float32, gradv_elems, alignment=16)
        if cutlass.const_expr(not dq):
            for i in cutlass.range(gradv_elems, unroll_full=True):
                gradv[i] = cutlass.Float32(0.0)

        log2e = cutlass.Float32(1.4426950408889634)
        zero_scale = scale == cutlass.Float32(0.0)

        diag = (cutlass.Int64(skv_b) - cutlass.Int64(sq_b)) if cutlass.const_expr(bottom_right) else cutlass.Int64(0)
        lo = cutlass.Int32(0)
        hi = (other_live + _TILE - 1) // _TILE
        if other_live <= cutlass.Int32(0):
            hi = cutlass.Int32(0)
        elif cutlass.const_expr(dq):
            q_lo = cutlass.Int64(owner * _TILE)
            q_hi = cute.math.min(cutlass.Int64(sq_b - 1), q_lo + cutlass.Int64(_TILE - 1))
            if cutlass.const_expr(has_swa):
                min_k = q_lo + diag - cutlass.Int64(swa_window)
                if min_k > cutlass.Int64(0):
                    lo = cute.math.min(hi, cutlass.Int32(min_k // cutlass.Int64(_TILE)))
            if cutlass.const_expr(causal):
                max_k = q_hi + diag + cutlass.Int64(right_bound)
                if max_k < cutlass.Int64(0):
                    hi = cutlass.Int32(0)
                else:
                    hi = cute.math.min(hi, cutlass.Int32(max_k // cutlass.Int64(_TILE)) + cutlass.Int32(1))
        else:
            k_lo = cutlass.Int64(owner * _TILE)
            k_hi = cute.math.min(cutlass.Int64(skv_b - 1), k_lo + cutlass.Int64(_TILE - 1))
            if cutlass.const_expr(causal):
                min_q = k_lo - diag - cutlass.Int64(right_bound)
                if min_q > cutlass.Int64(0):
                    lo = cute.math.min(hi, cutlass.Int32(min_q // cutlass.Int64(_TILE)))
            if cutlass.const_expr(has_swa):
                max_q = k_hi - diag + cutlass.Int64(swa_window)
                if max_q < cutlass.Int64(0):
                    hi = cutlass.Int32(0)
                else:
                    hi = cute.math.min(hi, cutlass.Int32(max_q // cutlass.Int64(_TILE)) + cutlass.Int32(1))

        if hi > lo:
            _stage_half_cp_async(
                sOwnA, own_a, batch, head, owner * _TILE, own_live, 0, tid, cols_elems=d_smem_qk, d_actual=d_qk, cache=nvvm.LoadCacheModifier.CG
            )
            _stage_half_cp_async(sOwnB, own_b, batch, head, owner * _TILE, own_live, 0, tid, cols_elems=d_smem_v, d_actual=d_v, cache=nvvm.LoadCacheModifier.CG)
            nvvm.cp_async_commit_group()
            nvvm.cp_async_wait_group(0)
            nvvm.barrier_cta_sync(0, thread_count=_THREADS)

            nheads = 1 if cutlass.const_expr(dq) else ratio
            for rh in cutlass.range(nheads, unroll=1):
                hq = head if cutlass.const_expr(dq) else head * ratio + rh
                hk = head // ratio if cutlass.const_expr(dq) else head
                oth_head = hk if cutlass.const_expr(dq) else hq
                lse_r0 = cutlass.Float32(0.0)
                lse_r1 = cutlass.Float32(0.0)
                del_r0 = cutlass.Float32(0.0)
                del_r1 = cutlass.Float32(0.0)
                if cutlass.const_expr(dq):
                    qi0 = owner * _TILE + wm * 16 + lane // 4
                    qi1 = qi0 + 8
                    if qi0 < sq_b:
                        lse_r0 = _load_stats_elem(lse, batch, hq, qi0) * log2e
                        del_r0 = _load_stats_elem(delta, batch, hq, qi0)
                    if qi1 < sq_b:
                        lse_r1 = _load_stats_elem(lse, batch, hq, qi1) * log2e
                        del_r1 = _load_stats_elem(delta, batch, hq, qi1)

                for other in cutlass.range(lo, hi, unroll=1):
                    if cutlass.const_expr(not dq):
                        if tid < _TILE:
                            qi_ld = other * _TILE + tid
                            lv_ld = cutlass.Float32(0.0)
                            dv_ld = cutlass.Float32(0.0)
                            if qi_ld < sq_b:
                                lv_ld = _load_stats_elem(lse, batch, hq, qi_ld) * log2e
                                dv_ld = _load_stats_elem(delta, batch, hq, qi_ld)
                            sLD[tid] = lv_ld
                            sLD[_TILE + tid] = dv_ld

                    scores = cutlass.Array(cutlass.Float32, 4, alignment=16)
                    deriv = cutlass.Array(cutlass.Float32, 4, alignment=16)
                    for i in cutlass.range_constexpr(4):
                        scores[i] = cutlass.Float32(0.0)
                        deriv[i] = cutlass.Float32(0.0)

                    # Phase A prologue: stage chunk 0 into ring slot 0.
                    _stage_half_cp_async(
                        sOtherA,
                        oth_a,
                        batch,
                        oth_head,
                        other * _TILE,
                        other_live,
                        0,
                        tid,
                        cols_elems=_D_CHUNK,
                        d_actual=d_qk,
                        cache=nvvm.LoadCacheModifier.CA,
                    )
                    _stage_half_cp_async(
                        sOtherB,
                        oth_b,
                        batch,
                        oth_head,
                        other * _TILE,
                        other_live,
                        0,
                        tid,
                        cols_elems=_D_CHUNK,
                        d_actual=d_v,
                        cache=oth_cache_b,
                    )
                    nvvm.cp_async_commit_group()

                    for dc in cutlass.range_constexpr(d_chunks_max):
                        cur_off = cutlass.const_expr((dc % 3) * _STAGE_B)
                        nxt_off = cutlass.const_expr(((dc + 1) % 3) * _STAGE_B)
                        if cutlass.const_expr(dc + 1 < d_chunks_max):
                            nxt_d = cutlass.const_expr((dc + 1) * _D_CHUNK)
                            if cutlass.const_expr(dc + 1 < d_chunks_qk):
                                _stage_half_cp_async(
                                    sOtherA,
                                    oth_a,
                                    batch,
                                    oth_head,
                                    other * _TILE,
                                    other_live,
                                    nxt_d,
                                    tid,
                                    cols_elems=_D_CHUNK,
                                    d_actual=d_qk,
                                    cache=nvvm.LoadCacheModifier.CA,
                                    stage_byte_off=nxt_off,
                                )
                            if cutlass.const_expr(dc + 1 < d_chunks_v):
                                _stage_half_cp_async(
                                    sOtherB,
                                    oth_b,
                                    batch,
                                    oth_head,
                                    other * _TILE,
                                    other_live,
                                    nxt_d,
                                    tid,
                                    cols_elems=_D_CHUNK,
                                    d_actual=d_v,
                                    cache=oth_cache_b,
                                    stage_byte_off=nxt_off,
                                )
                            nvvm.cp_async_commit_group()
                            nvvm.cp_async_wait_group(1)
                        else:
                            nvvm.cp_async_wait_group(0)
                        nvvm.barrier_cta_sync(0, thread_count=_THREADS)
                        cur_d = cutlass.const_expr(dc * _D_CHUNK)
                        if cutlass.const_expr(dc < d_chunks_qk):
                            _score_chunk_half(scores, sOwnA, sOtherA, cur_d, wm, wc, lane, ab_dtype=io_dtype, b_stage_off=cur_off)
                        if cutlass.const_expr(dc < d_chunks_v):
                            _score_chunk_half(deriv, sOwnB, sOtherB, cur_d, wm, wc, lane, ab_dtype=io_dtype, b_stage_off=cur_off)

                    # Softmax VJP -> sdS (+ sP for dK/dV)
                    for half in cutlass.range_constexpr(2):
                        r = wm * 16 + lane // 4 + half * 8
                        col = wc * _N_W + (lane % 4) * 2
                        p0, p1 = cutlass.Float32(0.0), cutlass.Float32(0.0)
                        d0, d1 = cutlass.Float32(0.0), cutlass.Float32(0.0)
                        for j in cutlass.range_constexpr(2):
                            qi = owner * _TILE + r if cutlass.const_expr(dq) else other * _TILE + col + j
                            ki = other * _TILE + col + j if cutlass.const_expr(dq) else owner * _TILE + r
                            live = (qi < sq_b) & (ki < skv_b)
                            if cutlass.const_expr(causal or has_swa):
                                q_lim = (cutlass.Int64(qi) + diag) if cutlass.const_expr(bottom_right) else cutlass.Int64(qi)
                                if cutlass.const_expr(causal):
                                    live = live & (cutlass.Int64(ki) <= q_lim + cutlass.Int64(right_bound))
                                if cutlass.const_expr(has_swa):
                                    live = live & (cutlass.Int64(ki) >= q_lim - cutlass.Int64(swa_window))
                            prob, dsval = cutlass.Float32(0.0), cutlass.Float32(0.0)
                            if live:
                                idx = half * 2 + j
                                if cutlass.const_expr(dq):
                                    lv = lse_r0 if cutlass.const_expr(half == 0) else lse_r1
                                    dv_s = del_r0 if cutlass.const_expr(half == 0) else del_r1
                                else:
                                    lv = sLD[col + j]
                                    dv_s = sLD[_TILE + col + j]
                                scaled = cutlass.Float32(0.0) if zero_scale else (scores[idx] * scale_log2)
                                prob = cute.math.exp2(scaled - lv, fastmath=True)
                                dsval = (deriv[idx] - dv_s) * prob
                            if cutlass.const_expr(j == 0):
                                p0, d0 = prob, dsval
                            else:
                                p1, d1 = prob, dsval
                        Pointer(_smem_ptr_b(sdS, _CHUNK_N_B, r, col * 2), dtype=cutlass.Int32).store(fp32_to_fp16(d0, d1, dtype=io_dtype))
                        if cutlass.const_expr(not dq):
                            Pointer(_smem_ptr_b(sP, _CHUNK_N_B, r, col * 2), dtype=cutlass.Int32).store(fp32_to_fp16(p0, p1, dtype=io_dtype))

                    # Publish sdS/sP and retire Phase A reads before Phase B starts.
                    nvvm.barrier_cta_sync(0, thread_count=_THREADS)

                    # Phase B walks chunks in reverse so the last min(3, d_chunks) chunks left hot in
                    # sOtherA/sOtherB by Phase A are consumed directly from SMEM while prefetching
                    # step+2 into the slot retired by step-1's bar.sync.
                    pb_chunks = cutlass.const_expr(d_chunks_qk if dq else d_chunks_max)
                    for step in cutlass.range_constexpr(pb_chunks):
                        if cutlass.const_expr(step >= 1 and step + 2 < pb_chunks):
                            pf_step = cutlass.const_expr(step + 2)
                            pf_a = cutlass.const_expr(d_chunks_qk - 1 - pf_step)
                            pf_b = cutlass.const_expr(d_chunks_v - 1 - pf_step)
                            if cutlass.const_expr(pf_a >= 0):
                                _stage_half_cp_async(
                                    sOtherA,
                                    oth_a,
                                    batch,
                                    oth_head,
                                    other * _TILE,
                                    other_live,
                                    pf_a * _D_CHUNK,
                                    tid,
                                    cols_elems=_D_CHUNK,
                                    d_actual=d_qk,
                                    cache=nvvm.LoadCacheModifier.CA,
                                    stage_byte_off=(pf_a % 3) * _STAGE_B,
                                )
                            if cutlass.const_expr((not dq) and (pf_b >= 0)):
                                _stage_half_cp_async(
                                    sOtherB,
                                    do,
                                    batch,
                                    hq,
                                    other * _TILE,
                                    other_live,
                                    pf_b * _D_CHUNK,
                                    tid,
                                    cols_elems=_D_CHUNK,
                                    d_actual=d_v,
                                    cache=nvvm.LoadCacheModifier.CA,
                                    stage_byte_off=(pf_b % 3) * _STAGE_B,
                                )
                            nvvm.cp_async_commit_group()

                        cur_a = cutlass.const_expr(d_chunks_qk - 1 - step)
                        cur_b = cutlass.const_expr(d_chunks_v - 1 - step)
                        if cutlass.const_expr(cur_a >= 0):
                            _grad_chunk64_half(grad, cur_a * 8, sdS, sOtherA, wm, wc, lane, ab_dtype=io_dtype, b_stage_off=(cur_a % 3) * _STAGE_B)
                        if cutlass.const_expr((not dq) and (cur_b >= 0)):
                            _grad_chunk64_half(gradv, cur_b * 8, sP, sOtherB, wm, wc, lane, ab_dtype=io_dtype, b_stage_off=(cur_b % 3) * _STAGE_B)

                        if cutlass.const_expr(step + 1 < pb_chunks and step + 1 >= 3):
                            nvvm.cp_async_wait_group(1 if cutlass.const_expr(step + 2 < pb_chunks) else 0)
                        # Retires slot(step) on intermediate steps, and all slots/sdS/sP/sLD on the last step.
                        nvvm.barrier_cta_sync(0, thread_count=_THREADS)

        _store_wide_half(grad, dg, batch, head, owner, own_live, wm, wc, scale, d_chunks=d_chunks_qk, d_actual=d_qk, io_dtype=io_dtype)
        if cutlass.const_expr(not dq):
            _store_wide_half(gradv, dv, batch, head, owner, own_live, wm, wc, cutlass.Float32(1.0), d_chunks=d_chunks_v, d_actual=d_v, io_dtype=io_dtype)


bwd_wide_8warp_kernel.set_name_prefix("cudnn")
