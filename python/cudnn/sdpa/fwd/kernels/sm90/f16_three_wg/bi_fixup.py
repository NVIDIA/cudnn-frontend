# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ordered fixup of the SM90 batch-invariant class's split placement.

A split plan runs one absolute 512-key chunk per CTA (``kernel.py``, ``bi_split``) and stores the chunk's merged state
raw: O in FP32, ``ms = M * c`` in the Stats slab and ``L`` in a second slab right after it (``c = scale * log2(e)``). An
empty chunk stores the init state ``(-inf, 0, 0)``. This pass folds the slots of each row in the fused walk's chunk order
(DESCENDING for SM90; ``ascending`` for the SM100 class, ``sm100/d128_f16_single_q/batch_invariant.py``) with the class's merge, then finalizes as the fused kernel does (``kernel.bi_normalize``): the sink
merge, ``inv = rcp.rn(L)``, ``O * inv + 0`` and the Stats in the plan's base. Every operation is explicitly rounded, so a
row's bits equal the fused plan's: merging an empty slot is an identity, and ``ms`` carries the scaled maximum losslessly
(``mul(max(a, b), c) = max(mul(a, c), mul(b, c))`` and ``mul(x, -c) = -mul(x, c)`` under round-to-nearest, ``c > 0``).

The pointer entries keep ``sm100/split_combine.compile_ptr``'s dense positional ABI (with and without a sink, and the
sink with padded-Q lengths), so the native binder calls this pass where it calls the combine. A THD-Q split traces
:func:`launch_thd` inside its host entry, in place of the packed combine: one warp per packed row, final rows placed at the
sequence's origins as the packed combine places them.

Both passes fold with ``bi_class.merge`` and finalize with ``bi_class.normalize`` at ``c = 1``: the slots already hold
``M * c``, and multiplying by 1 or -1 is exact.
"""

import hashlib
from pathlib import Path
from typing import Optional, Tuple

import cuda.bindings.driver as _cuda_driver
import cutlass
import cutlass.cute as cute
from cutlass.cute.arch.nvvm_wrappers import inline_ptx
from cutlass.experimental import primitives as nvvm

from cudnn.frost.compiled_cache import compile_cached as _compile_cached, template_key as _template_key
from cudnn.frost.device import current_device, multiprocessor_count
from cudnn.frost.tile_dsl import fp_rn
from cudnn.frost.tile_dsl.barrier import launch_dependent_grids, wait_on_dependent_grids
from cudnn.sdpa.fwd.kernels.sm90 import bi_class

# Imported directly, not through the template loader: without this digest template_key() is None and the compiled
# cache neither memoizes nor persists the fixup, so a serialized split plan cannot be restored precompiled. The traced
# arithmetic is bi_class's, so its source is part of the digest.
FROST_SOURCE_DIGEST = hashlib.sha256(Path(__file__).read_bytes() + Path(bi_class.__file__).read_bytes()).hexdigest()[:16]

THREADS = 128
# Partial slots the descending fold loads together before it folds them in order.
GROUP = 8
# The block fold's O prefetch depth (its factors come from a parallel pass, see _fold_ascending).
GROUP_ASCENDING = 32
# Slots the lane fold runs straight through between its uniform count tests.
FOLD_GROUP = 8
_ELEM = {"f16": cutlass.Float16, "bf16": cutlass.BFloat16}


@cute.jit
def _load_warp_segment(o_slots, dst, live, cols: cutlass.Constexpr[int], tid, d_v):
    """This thread's O columns of slots ``[0, live)``: a slot past the last live one may never have been stored."""
    seg = cute.make_tensor(o_slots.iterator + cute.crd2idx((0, tid), o_slots.layout), o_slots.layout)
    for kk in cutlass.range_constexpr(32):
        if kk < live:
            for i in cutlass.range_constexpr(cols):
                if tid + i * THREADS < d_v:
                    dst[kk * cols + i] = seg[kk, i * THREADS]


@cute.jit
def _add_s64(a, b):
    """``a + b`` in 64 bits, opaque to the compiler: a running slot address stays one add per slot instead of a product
    per slot rematerialized from the base."""
    return inline_ptx("add.s64 $0, $1, $2;", write_only_types=[cutlass.Int64], read_only_args=[a, b])


@cute.jit
def _ld_f32(addr, offset: cutlass.Constexpr[int]):
    """One FP32 global load at byte address ``addr + offset``."""
    return inline_ptx(f"ld.global.f32 $0, [$1+{offset}];", write_only_types=[cutlass.Float32], read_only_args=[addr])


@cute.jit
def _lane_slot_ml(ml_partial, ml0, ml_step, l_off, slot, n_splits):
    """Slot ``slot``'s ``(m, l)``, or the empty state ``(-inf, 0)`` past the last slot."""
    m, l = cutlass.Float32(-cutlass.Float32.inf), cutlass.Float32(0.0)
    if slot < n_splits:
        ml = cute.make_tensor(ml_partial.iterator + (ml0 + cutlass.Int64(slot) * ml_step), cute.make_layout((2,), stride=(l_off,)))
        m, l = ml[0], ml[1]
    return m, l


@cute.jit
def _live_count(l_k, lane):
    """The segment's slots through its last live one (L > 0), one uniform value per warp."""
    live = cutlass.Int32(0)
    if l_k != cutlass.Float32(0.0):
        live = lane + 1
    return cute.arch.warp_redux_sync(live, "max")


@cute.jit
def _load_segment(loaded_o, slot_addr, o_step, count, cols: cutlass.Constexpr[int], last_col_live):
    """This thread's O columns (THREADS apart) of the segment's first ``count`` slots, slot 0 at byte address
    ``slot_addr``. Each group :func:`_fold_segment` runs is set to +0 first, so a slot past ``count`` does not keep an
    earlier segment's partial: an overflowed one (+-inf) would turn that slot's identity merge into NaN. Every column but
    the thread's last is inside ``d_v`` by the column count's definition."""
    group_step = cutlass.Int64(FOLD_GROUP) * o_step
    for g in cutlass.range_constexpr(32 // FOLD_GROUP):
        if g * FOLD_GROUP < count:
            for j in cutlass.range_constexpr(g * FOLD_GROUP * cols, (g + 1) * FOLD_GROUP * cols):
                loaded_o[j] = cutlass.Float32(0.0)
            addr = slot_addr
            for kk in cutlass.range_constexpr(g * FOLD_GROUP, (g + 1) * FOLD_GROUP):
                if kk < count:
                    for i in cutlass.range_constexpr(cols):
                        if cutlass.const_expr(i < cols - 1):
                            loaded_o[kk * cols + i] = _ld_f32(addr, 4 * i * THREADS)
                        else:
                            if last_col_live:
                                loaded_o[kk * cols + i] = _ld_f32(addr, 4 * i * THREADS)
                addr = _add_s64(addr, o_step)
        slot_addr = _add_s64(slot_addr, group_step)


@cute.jit
def _fold_segment(loaded_o, acc, m_k, l_k, count, big_m, big_l, lane, cols: cutlass.Constexpr[int]):
    """Fold one segment's first ``count`` slots (lane ``k`` holds slot ``k``'s ``(m, l)``) into ``(M, L)`` and ``acc``."""
    neg_inf, zero = cutlass.Float32(-cutlass.Float32.inf), cutlass.Float32(0.0)
    if count > 0:
        # Inclusive prefix max over the segment, then the carried max.
        top = m_k
        for off in cutlass.range_constexpr(5):
            y = cutlass.Float32(nvvm.shfl_sync(0xFFFFFFFF, top, 1 << off, 0, kind=nvvm.Shfl.UP))
            if lane >= (1 << off):
                top = cute.arch.fmax(top, y)
        top = cute.arch.fmax(big_m, top)
        prev = cutlass.Float32(nvvm.shfl_sync(0xFFFFFFFF, top, 1, 0, kind=nvvm.Shfl.UP))
        if lane == 0:
            prev = big_m
        a1, a2 = zero, zero
        if prev != neg_inf:
            a1 = fp_rn.ex2(fp_rn.add(prev, -top))
        if m_k != neg_inf:
            a2 = fp_rn.ex2(fp_rn.add(m_k, -top))
        # Groups of FOLD_GROUP slots run straight through, so the factor shuffles can issue ahead of the chains; a slot past
        # ``count`` in the last group merges as an exact identity (a1 = 1, a2 = 0) on the +0 _load_segment left in it.
        for g in cutlass.range_constexpr(32 // FOLD_GROUP):
            if g * FOLD_GROUP < count:
                for kk in cutlass.range_constexpr(g * FOLD_GROUP, (g + 1) * FOLD_GROUP):
                    f1 = cutlass.Float32(nvvm.shfl_sync(0xFFFFFFFF, a1, kk, 0x1F, kind=nvvm.Shfl.IDX))
                    f2 = cutlass.Float32(nvvm.shfl_sync(0xFFFFFFFF, a2, kk, 0x1F, kind=nvvm.Shfl.IDX))
                    lk = cutlass.Float32(nvvm.shfl_sync(0xFFFFFFFF, l_k, kk, 0x1F, kind=nvvm.Shfl.IDX))
                    big_l = fp_rn.fma(lk, f2, fp_rn.mul(big_l, f1))
                    for i in cutlass.range_constexpr(cols):
                        acc[i] = fp_rn.fma(loaded_o[kk * cols + i], f2, fp_rn.mul(acc[i], f1))
        # The last lane holds the running max through the segment's last live slot (later slots have m = -inf).
        big_m = cutlass.Float32(nvvm.shfl_sync(0xFFFFFFFF, top, 31, 0x1F, kind=nvvm.Shfl.IDX))
    return big_m, big_l


@cute.jit
def _fold_ascending_lanes(o_partial, ml_partial, acc, n_splits, cols: cutlass.Constexpr[int], token, head, batch, tid, d_v, b_count, planes):
    """The ascending fold (the SM100 class) in segments of 32 slots, one slot per lane, with the sequential fold's bits.

    Each warp scans a segment's maxima in its lanes (the running max is a prefix max, exact and associative), forms every
    slot's ``a1 = ex2(M_prev - M)`` and ``a2 = ex2(m - M)`` in parallel and passes them to the ``l`` and O chains by shuffle,
    ``fma(x, a2, mul(acc, a1))`` per slot in chunk order: no shared memory, no block barrier. The chains run through the
    segment's last live slot (L > 0), a count the warp reduces to one uniform value: a later slot's O may never have been
    stored, and an empty slot after it merges as an exact identity (``m = -inf``: ``a1 = 1``, ``a2 = 0``).

    Two register buffers alternate: a segment's O loads are in flight while the previous segment folds, and each segment's
    ``(m, l)`` two segments ahead. Returns ``(M, L)``."""
    neg_inf, zero = cutlass.Float32(-cutlass.Float32.inf), cutlass.Float32(0.0)
    lane = tid % 32
    buf_a = cutlass.Array(cutlass.Float32, 32 * cols, alignment=4)
    buf_b = cutlass.Array(cutlass.Float32, 32 * cols, alignment=4)
    # Slot k's (m, l) at ml0 + k * ml_step and + l_off (elements); its O column tid + i * THREADS at byte address
    # o_addr + k * o_step + 4 * i * THREADS.
    ml0 = cute.crd2idx((batch, head, token), ml_partial.layout)
    ml_step = cutlass.Int64(b_count) * cutlass.Int64(ml_partial.layout.stride[0])
    l_off = cutlass.Int64(planes) * cutlass.Int64(ml_partial.layout.stride[0])
    o_addr = (o_partial.iterator + cute.crd2idx((batch, token, head, tid), o_partial.layout)).toint()
    o_step = cutlass.Int64(4) * cutlass.Int64(b_count) * cutlass.Int64(o_partial.layout.stride[0])
    last_col_live = tid + (cols - 1) * THREADS < d_v
    big_m, big_l = neg_inf, zero
    m_a, l_a = _lane_slot_ml(ml_partial, ml0, ml_step, l_off, lane, n_splits)
    count_a = _live_count(l_a, lane)
    _load_segment(buf_a, o_addr, o_step, count_a, cols, last_col_live)
    m_b, l_b = _lane_slot_ml(ml_partial, ml0, ml_step, l_off, lane + 32, n_splits)
    for pair in cutlass.range((n_splits + 63) // 64, unroll=1):
        base = pair * 64
        count_b = _live_count(l_b, lane)
        _load_segment(buf_b, _add_s64(o_addr, cutlass.Int64(base + 32) * o_step), o_step, count_b, cols, last_col_live)
        m_c, l_c = _lane_slot_ml(ml_partial, ml0, ml_step, l_off, base + 64 + lane, n_splits)
        big_m, big_l = _fold_segment(buf_a, acc, m_a, l_a, count_a, big_m, big_l, lane, cols)
        count_a = _live_count(l_c, lane)
        _load_segment(buf_a, _add_s64(o_addr, cutlass.Int64(base + 64) * o_step), o_step, count_a, cols, last_col_live)
        m_a, l_a = m_c, l_c
        m_d, l_d = _lane_slot_ml(ml_partial, ml0, ml_step, l_off, base + 96 + lane, n_splits)
        big_m, big_l = _fold_segment(buf_b, acc, m_b, l_b, count_b, big_m, big_l, lane, cols)
        m_b, l_b = m_d, l_d
    return big_m, big_l


@cute.jit
def _fold_ascending_warp(
    o_partial,
    ml_partial,
    acc,
    n_splits,
    cols: cutlass.Constexpr[int],
    token,
    head,
    batch,
    tid,
    d_v,
    b_count,
    planes,
):
    """:func:`_fold_ascending` over at most 32 slots, one per lane: each warp scans the slots' maxima by shuffle and
    broadcasts every slot's factors through its own shared-memory row, with no block barrier. The operations are the
    segment fold's, so the bits are the same. The shuffles and broadcasts all issue before the chain, so the chain is the
    two rounded operations per slot and column."""
    neg_inf, zero = cutlass.Float32(-cutlass.Float32.inf), cutlass.Float32(0.0)
    lane = tid % 32
    o_slots = cute.make_tensor(
        o_partial.iterator + cute.crd2idx((batch, token, head, 0), o_partial.layout),
        cute.make_layout((n_splits, d_v), stride=(cutlass.Int64(b_count) * o_partial.stride[0], 1)),
    )
    ml_slots = cute.make_tensor(
        ml_partial.iterator + cute.crd2idx((batch, head, token), ml_partial.layout),
        cute.make_layout((2, n_splits), stride=(cutlass.Int64(planes) * ml_partial.stride[0], cutlass.Int64(b_count) * ml_partial.stride[0])),
    )
    loaded_o = cutlass.Array(cutlass.Float32, 32 * cols, alignment=4)
    f1 = cutlass.Array(cutlass.Float32, 32, alignment=4)
    f2 = cutlass.Array(cutlass.Float32, 32, alignment=4)
    lk = cutlass.Array(cutlass.Float32, 32, alignment=4)
    # Each warp's (a1, a2, l) per slot: one store per lane, then a broadcast read per slot in place of three shuffles.
    s_f = cutlass.Array(cutlass.Float32, THREADS * 4, alignment=16, space=cutlass.AddressSpace.smem)
    row = (tid // 32) * 128
    big_m, big_l = neg_inf, zero
    m_k, l_k = neg_inf, zero
    if lane < n_splits:
        m_k, l_k = ml_slots[0, lane], ml_slots[1, lane]
    count = _live_count(l_k, lane)
    _load_warp_segment(o_slots, loaded_o, count, cols, tid, d_v)
    # Inclusive prefix max over the segment, then the carried max.
    x = m_k
    for off in cutlass.range_constexpr(5):
        y = cutlass.Float32(nvvm.shfl_sync(0xFFFFFFFF, x, 1 << off, 0, kind=nvvm.Shfl.UP))
        if lane >= (1 << off):
            x = cute.arch.fmax(x, y)
    top = cute.arch.fmax(big_m, x)
    prev = cutlass.Float32(nvvm.shfl_sync(0xFFFFFFFF, top, 1, 0, kind=nvvm.Shfl.UP))
    if lane == 0:
        prev = big_m
    a1, a2 = zero, zero
    if prev != neg_inf:
        a1 = fp_rn.ex2(fp_rn.add(prev, -top))
    if m_k != neg_inf:
        a2 = fp_rn.ex2(fp_rn.add(m_k, -top))
    cute.arch.sync_warp()
    s_f[row + lane * 4], s_f[row + lane * 4 + 1], s_f[row + lane * 4 + 2] = a1, a2, l_k
    cute.arch.sync_warp()
    for kk in cutlass.range_constexpr(32):
        f1[kk], f2[kk], lk[kk] = s_f[row + kk * 4], s_f[row + kk * 4 + 1], s_f[row + kk * 4 + 2]
    last_top = cutlass.Float32(nvvm.shfl_sync(0xFFFFFFFF, top, count - 1, 0x1F, kind=nvvm.Shfl.IDX))
    # A slot past the last live one has a1 = 1 (0 before any live slot) and a2 = l = 0: it merges as an identity that can
    # only flip a zero's sign, which the final "+ 0" erases. Its O may never have been stored, so it enters as 0.
    for kk in cutlass.range_constexpr(32):
        big_l = fp_rn.fma(lk[kk], f2[kk], fp_rn.mul(big_l, f1[kk]))
        for i in cutlass.range_constexpr(cols):
            o_k = cutlass.select_(kk < count, loaded_o[kk * cols + i], zero)
            acc[i] = fp_rn.fma(o_k, f2[kk], fp_rn.mul(acc[i], f1[kk]))
    if count > 0:
        big_m = last_top
    return big_m, big_l


@cute.jit
def _fold_ascending(o_partial, ml_partial, acc, n_splits, cols: cutlass.Constexpr[int], token, head, batch, tid, d_v, b_count, planes):
    """The ascending fold (the SM100 class) in segments of THREADS slots, with the sequential fold's exact bits.

    The fold's running max is a prefix max, exact and associative, so a scan computes it; each slot's factors
    ``a1 = ex2(M_prev - M)`` and ``a2 = ex2(m - M)`` then depend only on known values and are computed in parallel. Only
    the ``l`` and O chains, ``fma(x, a2, mul(acc, a1))`` per slot in chunk order, stay sequential. Returns ``(M, L)``."""
    neg_inf, zero = cutlass.Float32(-cutlass.Float32.inf), cutlass.Float32(0.0)
    s_l = cutlass.Array(cutlass.Float32, THREADS, alignment=16, space=cutlass.AddressSpace.smem)
    s_top = cutlass.Array(cutlass.Float32, THREADS, alignment=16, space=cutlass.AddressSpace.smem)
    s_a1 = cutlass.Array(cutlass.Float32, THREADS, alignment=16, space=cutlass.AddressSpace.smem)
    s_a2 = cutlass.Array(cutlass.Float32, THREADS, alignment=16, space=cutlass.AddressSpace.smem)
    s_warp = cutlass.Array(cutlass.Float32, THREADS // 32, alignment=16, space=cutlass.AddressSpace.smem)
    lane, warp = tid % 32, tid // 32
    big_m, big_l = neg_inf, zero
    loaded_o = cutlass.Array(cutlass.Float32, GROUP_ASCENDING * cols, alignment=4)
    # Each segment folds only through its last live slot (L > 0): an empty slot after it merges as an exact identity (a1 = 1,
    # a2 = 0), and a split sized by a graph's capacity carries whole segments of them.
    s_last = cutlass.Array(cutlass.Int32, THREADS // 32, alignment=16, space=cutlass.AddressSpace.smem)
    for seg in cutlass.range((n_splits + THREADS - 1) // THREADS, unroll=1):
        base = seg * THREADS
        k = base + tid
        m_k, l_k = neg_inf, zero
        if k < n_splits:
            plane = batch + k * b_count
            m_k, l_k = ml_partial[plane, head, token], ml_partial[plane + planes, head, token]
        last = cutlass.Int32(-1)
        if l_k != zero:
            last = tid
        for off in cutlass.range_constexpr(5):
            last = cute.math.max(
                last, cutlass.Int32(nvvm.shfl_sync(thread_mask=0xFFFFFFFF, val=last, offset=16 >> off, mask_and_clamp=0x1F, kind=nvvm.Shfl.BFLY))
            )
        # Inclusive prefix max over the segment (warp scan, then the earlier warps' totals), then the carried max.
        x = m_k
        for off in cutlass.range_constexpr(5):
            y = cutlass.Float32(nvvm.shfl_sync(0xFFFFFFFF, x, 1 << off, 0, kind=nvvm.Shfl.UP))
            if lane >= (1 << off):
                x = cute.arch.fmax(x, y)
        if lane == 31:
            s_warp[warp] = x
            s_last[warp] = last
        cute.arch.barrier()
        for w in cutlass.range_constexpr(THREADS // 32):
            if w < warp:
                x = cute.arch.fmax(x, s_warp[w])
        top = cute.arch.fmax(big_m, x)
        s_top[tid] = top
        cute.arch.barrier()
        prev = big_m
        if tid > 0:
            prev = s_top[tid - 1]
        a1, a2 = zero, zero
        if prev != neg_inf:
            a1 = fp_rn.ex2(fp_rn.add(prev, -top))
        if m_k != neg_inf:
            a2 = fp_rn.ex2(fp_rn.add(m_k, -top))
        s_a1[tid], s_a2[tid], s_l[tid] = a1, a2, l_k
        cute.arch.barrier()
        count = cutlass.Int32(0)
        for w in cutlass.range_constexpr(THREADS // 32):
            count = cute.math.max(count, s_last[w] + 1)
        for g in cutlass.range((count + GROUP_ASCENDING - 1) // GROUP_ASCENDING, unroll=1):
            for kk in cutlass.range_constexpr(GROUP_ASCENDING):
                idx = g * GROUP_ASCENDING + kk
                if idx < count:
                    plane = batch + (base + idx) * b_count
                    for i in cutlass.range_constexpr(cols):
                        d = tid + i * THREADS
                        if d < d_v:
                            loaded_o[kk * cols + i] = o_partial[plane, token, head, d]
            for kk in cutlass.range_constexpr(GROUP_ASCENDING):
                idx = g * GROUP_ASCENDING + kk
                if idx < count:
                    f1, f2 = s_a1[idx], s_a2[idx]
                    big_l = fp_rn.fma(s_l[idx], f2, fp_rn.mul(big_l, f1))
                    for i in cutlass.range_constexpr(cols):
                        d = tid + i * THREADS
                        if d < d_v:
                            acc[i] = fp_rn.fma(loaded_o[kk * cols + i], f2, fp_rn.mul(acc[i], f1))
        if count > 0:
            big_m = s_top[count - 1]
        cute.arch.barrier()
    return big_m, big_l


@cute.kernel
def _fixup_kernel(
    o_partial: cute.Tensor,
    ml_partial: cute.Tensor,
    o_out: cute.Tensor,
    lse_out: Optional[cute.Tensor],
    sinks: Optional[cute.Tensor],
    q_lens: Optional[cute.Tensor],
    n_splits: cutlass.Int32,
    cols: cutlass.Constexpr[int],
    stats_log2: cutlass.Constexpr[bool],
    ascending: cutlass.Constexpr[bool] = False,
    o_scale: Optional[cutlass.Float32] = None,
    use_pdl: cutlass.Constexpr[bool] = False,
    warp_segments: cutlass.Constexpr[bool] = False,
):
    if cutlass.const_expr(use_pdl):
        # Every read of the split's partials is below this wait; the release lets the next grid on the stream start early.
        wait_on_dependent_grids()
        launch_dependent_grids()
    token, head, batch = cute.arch.block_idx()
    tid = cute.arch.thread_idx()[0]
    b_count, d_v = o_out.shape[0], o_out.shape[3]
    planes = b_count * n_splits
    neg_inf, zero, one = cutlass.Float32(-cutlass.Float32.inf), cutlass.Float32(0.0), cutlass.Float32(1.0)
    big_m, big_l = neg_inf, zero
    acc = cutlass.Array(cutlass.Float32, cols, alignment=4)
    for i in cutlass.range_constexpr(cols):
        acc[i] = zero
    if cutlass.const_expr(ascending):
        if cutlass.const_expr(warp_segments):
            # Compiled alone: the one-segment and block folds beside it slow it down.
            big_m, big_l = _fold_ascending_lanes(o_partial, ml_partial, acc, n_splits, cols, token, head, batch, tid, d_v, b_count, planes)
        else:
            if n_splits <= 32:
                big_m, big_l = _fold_ascending_warp(o_partial, ml_partial, acc, n_splits, cols, token, head, batch, tid, d_v, b_count, planes)
            else:
                big_m, big_l = _fold_ascending(o_partial, ml_partial, acc, n_splits, cols, token, head, batch, tid, d_v, b_count, planes)
    else:
        G = GROUP
        # Slots load G at a time so their latencies overlap; the fold below still visits them one by one in the walk's
        # chunk order, so the bits are the sequential fold's.
        loaded_m = cutlass.Array(cutlass.Float32, G, alignment=4)
        loaded_l = cutlass.Array(cutlass.Float32, G, alignment=4)
        loaded_o = cutlass.Array(cutlass.Float32, G * cols, alignment=4)
        for group in cutlass.range((n_splits + G - 1) // G, unroll=1):
            for k in cutlass.range_constexpr(G):
                chunk = n_splits - 1 - group * G - k
                loaded_m[k], loaded_l[k] = neg_inf, zero
                if (chunk >= 0) & (chunk < n_splits):
                    plane = batch + chunk * b_count
                    loaded_m[k], loaded_l[k] = ml_partial[plane, head, token], ml_partial[plane + planes, head, token]
                    for i in cutlass.range_constexpr(cols):
                        d = tid + i * THREADS
                        if d < d_v:
                            loaded_o[k * cols + i] = o_partial[plane, token, head, d]
            for k in cutlass.range_constexpr(G):
                if group * G + k < n_splits:
                    big_m, big_l, a1, a2 = bi_class.merge(big_m, big_l, loaded_m[k], loaded_l[k], one, -one)
                    for i in cutlass.range_constexpr(cols):
                        d = tid + i * THREADS
                        if d < d_v:
                            acc[i] = fp_rn.fma(loaded_o[k * cols + i], a2, fp_rn.mul(acc[i], a1))
    inv, lse = bi_class.normalize(big_m, big_l, one, sinks[head] if cutlass.const_expr(sinks is not None) else None, stats_log2=stats_log2)
    if cutlass.const_expr(q_lens is not None):
        # A padded query row keeps O = 0 and Stats = -inf whatever the sink, as the fused kernel stores it.
        if token >= q_lens[batch]:
            inv, lse = zero, neg_inf
    for i in cutlass.range_constexpr(cols):
        d = tid + i * THREADS
        if d < d_v:
            o_val = fp_rn.mul(acc[i], inv)
            if cutlass.const_expr(o_scale is not None):
                o_val = fp_rn.mul(o_val, o_scale)  # FP8 K/V's V descale, before the one rounding
            o_out[batch, token, head, d] = o_out.element_type(fp_rn.add(o_val, zero))
    if cutlass.const_expr(lse_out is not None):
        if tid == 0:
            lse_out[batch, head, token] = lse


_fixup_kernel.set_name_prefix("cudnn")


def _operands(o_partial_ptr, ml_partial_ptr, o_out_ptr, lse_out_ptr, problem_size, n_splits, o_strides, lse_strides):
    """The split-major FP32 O slab, the ``(ms, L)`` slabs (``2 * B * splits`` planes) and the strided final views."""
    B, H, SQ, D = problem_size
    b64, h64, sq64, d64 = cutlass.Int64(B), cutlass.Int64(H), cutlass.Int64(SQ), cutlass.Int64(D)
    planes = b64 * cutlass.Int64(n_splits)
    o_partial = cute.make_tensor(o_partial_ptr, cute.make_layout((planes, SQ, H, D), stride=(sq64 * h64 * d64, h64 * d64, d64, 1)))
    ml_partial = cute.make_tensor(ml_partial_ptr, cute.make_layout((planes * 2, H, SQ), stride=(h64 * sq64, sq64, 1)))
    o_out = cute.make_tensor(o_out_ptr, cute.make_layout((B, SQ, H, D), stride=o_strides))
    lse_out = None
    if cutlass.const_expr(lse_out_ptr is not None):
        lse_out = cute.make_tensor(lse_out_ptr, cute.make_layout((B, H, SQ), stride=lse_strides))
    return o_partial, ml_partial, o_out, lse_out


@cute.jit
def _host_ptr(
    o_partial_ptr: cute.Pointer,
    ml_partial_ptr: cute.Pointer,
    o_out_ptr: cute.Pointer,
    lse_out_ptr: Optional[cute.Pointer],
    problem_size: Tuple[int, int, int, int],
    n_splits: cutlass.Int32,
    o_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64, cutlass.Int64],
    lse_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    stats_log2: cutlass.Constexpr[bool],
    cols: cutlass.Constexpr[int],
    ascending: cutlass.Constexpr[bool] = False,
    stream: _cuda_driver.CUstream = None,
    o_scale: Optional[cutlass.Float32] = None,
    use_pdl: cutlass.Constexpr[bool] = False,
    warp_segments: cutlass.Constexpr[bool] = False,
) -> None:
    o_partial, ml_partial, o_out, lse_out = _operands(o_partial_ptr, ml_partial_ptr, o_out_ptr, lse_out_ptr, problem_size, n_splits, o_strides, lse_strides)
    B, H, SQ, _ = problem_size
    _fixup_kernel(o_partial, ml_partial, o_out, lse_out, None, None, n_splits, cols, stats_log2, ascending, o_scale, use_pdl, warp_segments).launch(
        grid=(SQ, H, B), block=(THREADS, 1, 1), stream=stream, use_pdl=use_pdl
    )


@cute.jit
def _host_ptr_sink(
    o_partial_ptr: cute.Pointer,
    ml_partial_ptr: cute.Pointer,
    o_out_ptr: cute.Pointer,
    lse_out_ptr: Optional[cute.Pointer],
    problem_size: Tuple[int, int, int, int],
    n_splits: cutlass.Int32,
    o_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64, cutlass.Int64],
    lse_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    sinks_ptr: cute.Pointer,
    stats_log2: cutlass.Constexpr[bool],
    cols: cutlass.Constexpr[int],
    ascending: cutlass.Constexpr[bool] = False,
    stream: _cuda_driver.CUstream = None,
    o_scale: Optional[cutlass.Float32] = None,
    use_pdl: cutlass.Constexpr[bool] = False,
    warp_segments: cutlass.Constexpr[bool] = False,
) -> None:
    o_partial, ml_partial, o_out, lse_out = _operands(o_partial_ptr, ml_partial_ptr, o_out_ptr, lse_out_ptr, problem_size, n_splits, o_strides, lse_strides)
    B, H, SQ, _ = problem_size
    sinks = cute.make_tensor(sinks_ptr, cute.make_layout((H,), stride=(1,)))
    _fixup_kernel(o_partial, ml_partial, o_out, lse_out, sinks, None, n_splits, cols, stats_log2, ascending, o_scale, use_pdl, warp_segments).launch(
        grid=(SQ, H, B), block=(THREADS, 1, 1), stream=stream, use_pdl=use_pdl
    )


@cute.jit
def _host_ptr_sink_q_lens(
    o_partial_ptr: cute.Pointer,
    ml_partial_ptr: cute.Pointer,
    o_out_ptr: cute.Pointer,
    lse_out_ptr: Optional[cute.Pointer],
    problem_size: Tuple[int, int, int, int],
    n_splits: cutlass.Int32,
    o_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64, cutlass.Int64],
    lse_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    sinks_ptr: cute.Pointer,
    q_lens_ptr: cute.Pointer,
    stats_log2: cutlass.Constexpr[bool],
    cols: cutlass.Constexpr[int],
    ascending: cutlass.Constexpr[bool] = False,
    stream: _cuda_driver.CUstream = None,
    o_scale: Optional[cutlass.Float32] = None,
    use_pdl: cutlass.Constexpr[bool] = False,
    warp_segments: cutlass.Constexpr[bool] = False,
) -> None:
    o_partial, ml_partial, o_out, lse_out = _operands(o_partial_ptr, ml_partial_ptr, o_out_ptr, lse_out_ptr, problem_size, n_splits, o_strides, lse_strides)
    B, H, SQ, _ = problem_size
    sinks = cute.make_tensor(sinks_ptr, cute.make_layout((H,), stride=(1,)))
    q_lens = cute.make_tensor(q_lens_ptr, cute.make_layout((B,), stride=(1,)))
    _fixup_kernel(o_partial, ml_partial, o_out, lse_out, sinks, q_lens, n_splits, cols, stats_log2, ascending, o_scale, use_pdl, warp_segments).launch(
        grid=(SQ, H, B), block=(THREADS, 1, 1), stream=stream, use_pdl=use_pdl
    )


@cute.kernel
def _fixup_thd_kernel(
    o_partial: cute.Tensor,
    ml_partial: cute.Tensor,
    o_out: cute.Tensor,
    lse_out: Optional[cute.Tensor],
    total_q: cute.Tensor,
    sinks: Optional[cute.Tensor],
    n_splits: cutlass.Int32,
    cols: cutlass.Constexpr[int],
    stats_log2: cutlass.Constexpr[bool],
    cu_q: Optional[cute.Tensor] = None,
    origin_offsets=None,
    origin_specs: cutlass.Constexpr = None,
    origin_caps=None,
    o_scale: Optional[cutlass.Float32] = None,
):
    """THD-Q split: compact partials ``[split, token, head, D]`` and ``(ms, L)`` slabs ``[2 * split, head, token]``; one
    warp folds one packed row (four rows per CTA), lane ``l`` owning columns ``l + 32 i``."""
    lane = cute.arch.thread_idx()[0] % 32
    row = cute.arch.block_idx()[0] * 4 + cute.arch.thread_idx()[0] // 32
    head = cute.arch.block_idx()[1]
    d_v = o_partial.shape[3]
    neg_inf, zero, one = cutlass.Float32(-cutlass.Float32.inf), cutlass.Float32(0.0), cutlass.Float32(1.0)
    if (row < o_partial.shape[1]) & (row < cutlass.make_array_view(total_q)[0]):
        # Final placement: the packed combine's (``split_combine._combine_packed_kernel``).
        o_row, stats_row = cutlass.Int64(row), cutlass.Int64(row)
        if cutlass.const_expr(cu_q is not None):
            prefix = cutlass.make_array_view(cu_q)
            lo, hi = cutlass.Int32(0), cutlass.Int32(cu_q.shape[0] - 1)
            while lo < hi:
                mid = (lo + hi) // 2
                if prefix[mid + 1] <= row:
                    lo = mid + 1
                else:
                    hi = mid
            local_row = cutlass.Int64(row) - cutlass.Int64(prefix[lo])
            if cutlass.const_expr(origin_specs[3] is not None):
                o_row = (
                    cutlass.Int64(cutlass.make_array_view(origin_offsets[3])[lo]) * cutlass.Int64(origin_specs[3][1]) // cutlass.Int64(o_out.stride[1])
                    + local_row
                )
            if cutlass.const_expr(origin_specs[4] is not None):
                stats_row = (
                    cutlass.Int64(cutlass.make_array_view(origin_offsets[4])[lo]) * cutlass.Int64(origin_specs[4][1]) // cutlass.Int64(origin_specs[4][2])
                    + local_row
                )
        o_live = o_row >= cutlass.Int64(0)
        stats_live = stats_row >= cutlass.Int64(0)
        if cutlass.const_expr(origin_caps is not None):
            o_live = o_live & (o_row < cutlass.Int64(origin_caps[0]))
            stats_live = stats_live & (stats_row < cutlass.Int64(origin_caps[1]))
        big_m, big_l = neg_inf, zero
        acc = cutlass.Array(cutlass.Float32, cols, alignment=4)
        for i in cutlass.range_constexpr(cols):
            acc[i] = zero
        # GROUP slots load together; the fold visits them one by one in descending chunk order, the fused walk's.
        loaded_m = cutlass.Array(cutlass.Float32, GROUP, alignment=4)
        loaded_l = cutlass.Array(cutlass.Float32, GROUP, alignment=4)
        loaded_o = cutlass.Array(cutlass.Float32, GROUP * cols, alignment=4)
        for group in cutlass.range((n_splits + GROUP - 1) // GROUP, unroll=1):
            for k in cutlass.range_constexpr(GROUP):
                chunk = n_splits - 1 - group * GROUP - k
                loaded_m[k], loaded_l[k] = neg_inf, zero
                if chunk >= 0:
                    loaded_m[k], loaded_l[k] = ml_partial[chunk, head, row], ml_partial[chunk + n_splits, head, row]
                    for i in cutlass.range_constexpr(cols):
                        d = lane + 32 * i
                        if d < d_v:
                            loaded_o[k * cols + i] = o_partial[chunk, row, head, d]
            for k in cutlass.range_constexpr(GROUP):
                if n_splits - 1 - group * GROUP - k >= 0:
                    big_m, big_l, a1, a2 = bi_class.merge(big_m, big_l, loaded_m[k], loaded_l[k], one, -one)
                    for i in cutlass.range_constexpr(cols):
                        d = lane + 32 * i
                        if d < d_v:
                            acc[i] = fp_rn.fma(loaded_o[k * cols + i], a2, fp_rn.mul(acc[i], a1))
        inv, lse = bi_class.normalize(big_m, big_l, one, sinks[head] if cutlass.const_expr(sinks is not None) else None, stats_log2=stats_log2)
        if o_live:
            for i in cutlass.range_constexpr(cols):
                d = lane + 32 * i
                if d < d_v:
                    o_val = fp_rn.mul(acc[i], inv)
                    if cutlass.const_expr(o_scale is not None):
                        o_val = fp_rn.mul(o_val, o_scale)  # FP8 K/V's V descale, before the one rounding
                    o_out[0, o_row, head, d] = o_out.element_type(fp_rn.add(o_val, zero))
        if cutlass.const_expr(lse_out is not None):
            if (lane == 0) & stats_live:
                lse_out[0, head, stats_row] = lse


_fixup_thd_kernel.set_name_prefix("cudnn")


def launch_thd(
    o_partial_ptr,
    ml_partial_ptr,
    o_out_ptr,
    lse_out_ptr,
    problem_size,
    n_splits: int,
    partial_o_strides,
    o_strides,
    lse_strides,
    total_q_ptr,
    stats_log2: bool,
    stream,
    sinks_ptr=None,
    cu_q_ptr=None,
    origin_ptrs=None,
    origin_specs=None,
    n_batch=0,
    origin_caps=None,
    o_scale=None,
):
    """Trace the THD fixup inside a THD split host entry; the packed combine's arguments (``split_combine._launch_packed``)
    plus the partial O strides ``(split, token, head)`` and FP8 K/V's ``o_scale`` (None when compiled out). ``problem_size`` is ``(1, H, T, D_v)`` with ``T`` the partial
    token capacity."""
    _, H, T, D = problem_size
    h64, t64 = cutlass.Int64(H), cutlass.Int64(T)
    bs, ss, hs = partial_o_strides
    o_partial = cute.make_tensor(o_partial_ptr, cute.make_layout((n_splits, T, H, D), stride=(bs, ss, hs, 1)))
    ml_partial = cute.make_tensor(ml_partial_ptr, cute.make_layout((2 * n_splits, H, T), stride=(h64 * t64, t64, 1)))
    o_out = cute.make_tensor(o_out_ptr, cute.make_layout((1, T, H, D), stride=o_strides))
    lse_out = cute.make_tensor(lse_out_ptr, cute.make_layout((1, H, T), stride=lse_strides)) if cutlass.const_expr(lse_out_ptr is not None) else None
    total_q = cute.make_tensor(total_q_ptr, cute.make_layout((1,), stride=(1,)))
    sinks = cute.make_tensor(sinks_ptr, cute.make_layout((H,), stride=(1,))) if cutlass.const_expr(sinks_ptr is not None) else None
    cu_q = cute.make_tensor(cu_q_ptr, cute.make_layout((n_batch + 1,), stride=(1,))) if cutlass.const_expr(cu_q_ptr is not None) else None
    offsets = (
        tuple(cute.make_tensor(ptr, cute.make_layout((n_batch + 1,), stride=(1,))) if ptr is not None else None for ptr in origin_ptrs)
        if cutlass.const_expr(origin_ptrs is not None)
        else None
    )
    _fixup_thd_kernel(
        o_partial,
        ml_partial,
        o_out,
        lse_out,
        total_q,
        sinks,
        cutlass.Int32(n_splits),
        -(-D // 32),
        stats_log2,
        cu_q=cu_q,
        origin_offsets=offsets,
        origin_specs=origin_specs,
        origin_caps=origin_caps,
        o_scale=o_scale,
    ).launch(grid=((T + 3) // 4, H, 1), block=[128, 1, 1], stream=stream)


# No argument-only cache in front: compile_cached keys the artifact by device and context.
def compile_ptr(
    dtype_o: str,
    d_v: int,
    has_lse: bool = False,
    stats_log2: bool = False,
    has_sink: bool = False,
    has_q_lens: bool = False,
    ascending: bool = False,
    has_o_scale: bool = False,
    use_pdl: bool = False,
    fixup_ctas: int = 0,
    max_splits: int = 0,
):
    """Compile the fixup's pointer entry for O dtype ``dtype_o`` ("f16" / "bf16") and V width ``d_v``.

    The positional frame is the dense split combine's: partial O (FP32), the ``(ms, L)`` slabs, O, optional Stats,
    ``(B, H, S_q, D_v)``, the split count, O strides (BSHD) and Stats strides (BHS); the sink entries append the FP32
    ``[H]`` sink logits and, with ``has_q_lens``, the int32 ``(B,)`` padded-Q lengths; then the stream; with ``has_o_scale``,
    the FP32 V descale O is multiplied by before its rounding. ``use_pdl`` launches the pass as a programmatic dependent of
    the split kernel in front of it: it waits before its first read and releases the next grid at once. ``fixup_ctas`` (the
    plan's ``B * H * S_q``) and ``max_splits`` (its split capacity), 0 when unknown, are performance hints: an ascending
    fold whose grid fits one wave and whose splits pass 32 folds one slot per lane, in segments of 32 slots (same bits).
    """
    if dtype_o not in _ELEM:
        raise ValueError(f"the batch-invariant fixup stores f16 or bf16 O; got {dtype_o!r}")
    if has_q_lens and not has_sink:
        raise ValueError("has_q_lens is a sink specialization")
    # Every warp of the lane fold scans the whole segment: that wins on a latency-bound one-wave grid, while a grid of several
    # waves keeps the block fold, which splits the scan across the block.
    device = current_device()
    # The SMs the plan may use (a green-context partition's), not the physical count.
    warp_segments = ascending and max_splits > 32 and 0 < fixup_ctas <= multiprocessor_count(device)
    key_args = {k: v for k, v in locals().items() if k not in ("fixup_ctas", "max_splits", "device")}
    _cache_key = _template_key(globals(), key_args, "compile_ptr")
    gmem = cute.AddressSpace.gmem

    def P(dtype):
        return cute.runtime.make_ptr(dtype, 16, gmem, assumed_align=dtype.width // 8)

    common = (
        P(cutlass.Float32),
        P(cutlass.Float32),
        P(_ELEM[dtype_o]),
        P(cutlass.Float32) if has_lse else None,
        (0, 0, 0, 0),
        cutlass.Int32(0),
        (cutlass.Int64(0),) * 4,
        (cutlass.Int64(0),) * 3,
    )
    if has_q_lens:
        entry, extra = _host_ptr_sink_q_lens, (P(cutlass.Float32), P(cutlass.Int32))
    elif has_sink:
        entry, extra = _host_ptr_sink, (P(cutlass.Float32),)
    else:
        entry, extra = _host_ptr, ()
    return _compile_cached(
        entry,
        *common,
        *extra,
        bool(stats_log2),
        -(-d_v // THREADS),
        bool(ascending),
        stream=cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False),
        o_scale=cutlass.Float32(1.0) if has_o_scale else None,
        use_pdl=bool(use_pdl),
        warp_segments=bool(warp_segments),
        options="--enable-tvm-ffi",
        cache_key=_cache_key,
        symbol="frost_sdpa_fwd_bi_fixup_ptr",
    )
