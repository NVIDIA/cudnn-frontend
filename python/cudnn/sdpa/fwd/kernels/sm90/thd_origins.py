# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""THD setup for SM90 plans that read the graph's bound ragged offsets (caller-buffer origins).

A ragged port's sequence ``b`` starts at element ``ro[b] * M`` of the caller's buffer, which
TE-style padded THD (``cu_seqlens_padded``) puts somewhere other than ``prefix(lengths)``. This
launch writes the shared metadata (lengths and compact prefixes, which still define every
sequence's LENGTH), the per-port token origins, and one map per sequence for O, K and V, based at
that sequence's own origin and clipped to its own length. K/V tile tails past a sequence end are
then TMA-OOB zeros instead of the next sequence's rows or the gap after it, which may hold NaN
(``0 * NaN`` in P @ V would poison the row), and O tile stores never reach a gap.

Origins are runtime data, so every one is clamped into its buffer: a bad offset addresses
garbage rows of the bound buffer, never memory outside it. Persistent launches also publish the
work prefix and seed the device claim counter.
"""

from typing import Optional

import cutlass
import cutlass.cute as cute
from cutlass.base_dsl.typing import Pointer
from cutlass.experimental import primitives as nvvm
from cutlass.experimental.cuda import tensor_map as tmap

from cudnn.frost.tile_dsl.barrier import launch_dependent_grids
from cudnn.frost.tile_dsl.thd import (
    TENSOR_MAP_QWORDS,
    THD_SETUP_THREADS,
    set_tensor_map_bit21,
    thd_port_origin,
    write_thd_batch_remap,
    write_thd_meta,
    write_thd_prefix_warp,
    write_thd_small_batch_meta,
    write_thd_work_prefix,
)

# Origin rows, in TemplateParams.thd_origins order.
ROW_Q, ROW_K, ROW_V, ROW_O, ROW_STATS = range(5)


def origin_row(specs, row: int) -> int:
    """The origins row a port reads, or -1 for a port without offsets (compact prefix)."""
    return row if specs is not None and specs[row] is not None else -1


@cute.jit
def write_clamped_origins(
    org, ro, row: cutlass.Constexpr[int], mult: cutlass.Constexpr[int], ts: cutlass.Int64, cap: cutlass.Int64, n_batch, tid, nthreads
) -> None:
    """``org[row, b] = clamp(ro[b] * mult // ts, 0, cap)`` for this thread's batches.

    ``ts`` is the port's runtime token stride in elements; FROST takes whole-token offsets as a
    supported-input precondition. The clamp keeps a bad offset inside the bound buffer."""
    org_p = cutlass.make_array_view(org).data_ptr() + cutlass.Int64(row) * cutlass.Int64(org.stride[0])
    ro_p = cutlass.make_array_view(ro).data_ptr()
    for b in cutlass.range(tid, n_batch, nthreads, unroll=1):
        v = (cutlass.Int64(Pointer(ro_p + b, dtype=ro.element_type).load()) * cutlass.Int64(mult)) // ts
        Pointer(org_p + b, dtype=cutlass.Int64).store(cute.math.min(cute.math.max(v, cutlass.Int64(0)), cap))


@cute.jit
def patch_and_store_map_smem(
    tmpl_word: cutlass.Int64,
    dst_ptr,
    slot_smem,
    lane: cutlass.Int32,
    base,
    origin: cutlass.Int64,
    extent: cutlass.Int32,
    row_stride: cutlass.Int64,
    elem_bytes: cutlass.Int64,
) -> None:
    """Patch one descriptor in warp-local SMEM and emit a 16-lane coalesced global store."""
    if lane < cutlass.Int32(TENSOR_MAP_QWORDS):
        (slot_smem + lane).store(tmpl_word)
    nvvm.bar_warp_sync(cute.arch.FULL_MASK)
    if lane == cutlass.Int32(0):
        nvvm.tensormap_replace(nvvm.TensormapField.GLOBAL_ADDRESS, slot_smem, new_value=(base + origin * row_stride).toint(cutlass.Int64))
        nvvm.tensormap_replace(nvvm.TensormapField.GLOBAL_DIM, slot_smem, new_value=extent, ord=2)
        set_tensor_map_bit21(slot_smem, cutlass.Int64(extent) * row_stride * elem_bytes)
    nvvm.bar_warp_sync(cute.arch.FULL_MASK)
    if lane < cutlass.Int32(TENSOR_MAP_QWORDS):
        (dst_ptr + lane).store((slot_smem + lane).load())
    nvvm.bar_warp_sync(cute.arch.FULL_MASK)


@cute.jit
def emit_origin_maps_smem(
    base_desc,
    maps,
    meta,
    cu0: cutlass.Int32,
    base_tensor,
    n_batch: cutlass.Int32,
    row_stride: cutlass.Int64,
    cap: cutlass.Int64,
    slot_base: cutlass.Int32,
    first_batch,
    batch_step,
    lane,
    origins,
    row: cutlass.Constexpr[int],
    slot_smem,
) -> None:
    """One map per sequence over a ``(H, T, D)`` port, patched in SMEM and written with plain global stores."""
    desc_base = maps.iterator.raw_ptr()
    src_words = Pointer(base_desc.get_ptr(), dtype=cutlass.Int64)
    base = base_tensor.iterator.raw_ptr()
    tmpl_word = cutlass.Int64(0)
    if lane < cutlass.Int32(TENSOR_MAP_QWORDS):
        tmpl_word = (src_words + lane).load()
    max_origin = cute.math.max(cap - cutlass.Int64(1), cutlass.Int64(0))
    elem_bytes = cutlass.Int64(base_tensor.element_type.width // 8)
    for b in cutlass.range(first_batch, n_batch, batch_step, unroll=1):
        origin = cutlass.Int64(0)
        extent = cutlass.Int32(1)
        if lane == cutlass.Int32(0):
            cu_b = cutlass.Int32(meta[cu0 + b])
            s_b = cutlass.Int64(cutlass.Int32(meta[cu0 + b + cutlass.Int32(1)]) - cu_b)
            origin = cute.math.min(thd_port_origin(origins, row, b, cu_b), max_origin)
            extent = cutlass.Int32(cute.math.max(cute.math.min(s_b, cap - origin), cutlass.Int64(1)))
        dst_ptr = desc_base + (b + slot_base) * cutlass.Int32(TENSOR_MAP_QWORDS)
        patch_and_store_map_smem(tmpl_word, dst_ptr, slot_smem, lane, base, origin, extent, row_stride, elem_bytes)


@cute.jit
def emit_origin_maps(
    base_desc,
    maps,
    meta,
    cu0: cutlass.Int32,
    base_tensor,
    n_batch: cutlass.Int32,
    row_stride: cutlass.Int64,
    cap: cutlass.Int64,
    slot_base: cutlass.Int32,
    first_batch,
    batch_step,
    origins,
    row: cutlass.Constexpr[int],
) -> None:
    """One map per sequence over a ``(H, T, D)`` port, written in parallel across all setup threads."""
    desc_base = maps.iterator.raw_ptr()
    src_words = Pointer(base_desc.get_ptr(), dtype=cutlass.Int64)
    base = base_tensor.iterator.raw_ptr()
    max_origin = cute.math.max(cap - cutlass.Int64(1), cutlass.Int64(0))
    elem_bytes = cutlass.Int64(base_tensor.element_type.width // 8)
    for b in cutlass.range(first_batch, n_batch, batch_step, unroll=1):
        cu_b = cutlass.Int32(meta[cu0 + b])
        s_b = cutlass.Int64(cutlass.Int32(meta[cu0 + b + cutlass.Int32(1)]) - cu_b)
        dst_ptr = desc_base + (b + slot_base) * cutlass.Int32(TENSOR_MAP_QWORDS)
        for i in cutlass.range_constexpr(TENSOR_MAP_QWORDS):
            (dst_ptr + i).store((src_words + i).load())
        origin = cute.math.min(thd_port_origin(origins, row, b, cu_b), max_origin)
        extent = cutlass.Int32(cute.math.max(cute.math.min(s_b, cap - origin), cutlass.Int64(1)))
        nvvm.tensormap_replace(nvvm.TensormapField.GLOBAL_ADDRESS, dst_ptr, new_value=(base + origin * row_stride).toint(cutlass.Int64))
        nvvm.tensormap_replace(nvvm.TensormapField.GLOBAL_DIM, dst_ptr, new_value=extent, ord=2)
        set_tensor_map_bit21(dst_ptr, cutlass.Int64(extent) * row_stride * elem_bytes)


@cute.kernel
def build_thd_origin_setup_kernel(
    k: cute.Tensor,
    v: cute.Tensor,
    o: cute.Tensor,
    base_o_desc: cutlass.GridConstant[tmap.TensorMap],
    base_k_desc: cutlass.GridConstant[tmap.TensorMap],
    base_v_desc: cutlass.GridConstant[tmap.TensorMap],
    maps: cute.Tensor,
    origins: cute.Tensor,
    meta_t: cute.Tensor,
    q_lens_t: cute.Tensor,
    kv_lens_t: cute.Tensor,
    lens_form: cutlass.Int32,
    n_batch: cutlass.Int32,
    ro_q: Optional[cute.Tensor],
    ro_k: Optional[cute.Tensor],
    ro_v: Optional[cute.Tensor],
    ro_o: Optional[cute.Tensor],
    ro_stats: Optional[cute.Tensor],
    token_strides,
    caps,
    specs: cutlass.Constexpr,
    paged_kv: cutlass.Constexpr[bool] = False,
    o_compact: cutlass.Constexpr[bool] = False,
    schedule=None,
    release_dependents: cutlass.Constexpr[bool] = False,
    single_kv_tile: cutlass.Constexpr[int] = 0,
) -> None:
    """Metadata, clamped token origins, then the per-sequence O/K/V maps (or single clamped K/V maps when compact)."""
    tid = cutlass.Int32(cute.arch.thread_idx()[0])
    if cutlass.const_expr(release_dependents):
        if tid == cutlass.Int32(0):
            launch_dependent_grids()
    warp, lane = tid // 32, tid % 32
    maps_smem = cutlass.Array(cutlass.Int64, (THD_SETUP_THREADS // 32) * TENSOR_MAP_QWORDS, alignment=128, space=cutlass.AddressSpace.smem)
    kv_compact_smem = cutlass.Array(cutlass.Int32, THD_SETUP_THREADS // 32, alignment=16, space=cutlass.AddressSpace.smem)
    slot_smem = maps_smem.data_ptr() + warp * cutlass.Int32(TENSOR_MAP_QWORDS)
    meta = cutlass.make_array_view(meta_t)
    ql = cutlass.make_array_view(q_lens_t)
    kl = cutlass.make_array_view(kv_lens_t)
    small_sched = cutlass.Boolean(False)
    if cutlass.const_expr(schedule is not None):
        heads, rows, grid = schedule
        small_sched = (n_batch >= cutlass.Int32(1)) & (n_batch <= cutlass.Int32(32))
        if small_sched:
            if warp == cutlass.Int32(0):
                write_thd_small_batch_meta(meta, ql, kl, lens_form, n_batch, heads, rows, grid, lane, 1, rank_by_kv=True)
    if not small_sched:
        if n_batch <= cutlass.Int32(1):
            if tid == cutlass.Int32(0):
                write_thd_meta(meta, ql, kl, lens_form, n_batch)
        else:
            if warp == cutlass.Int32(0):
                write_thd_prefix_warp(meta, ql, n_batch, n_batch, (lens_form & 1) != 0, lane, store_lengths=False)
            if warp == cutlass.Int32(1):
                write_thd_prefix_warp(meta, kl, n_batch, 2 * n_batch + 1, (lens_form & 2) != 0, lane, store_lengths=True)
    offsets = (ro_q, ro_k, ro_v, ro_o, ro_stats)
    for row in cutlass.range_constexpr(5):
        if cutlass.const_expr(specs[row] is not None):
            origin_tid = (tid + (row + 1) * 32) % THD_SETUP_THREADS
            write_clamped_origins(
                origins, offsets[row], row, specs[row][1], token_strides[row], cutlass.Int64(caps[row]), n_batch, origin_tid, cutlass.Int32(THD_SETUP_THREADS)
            )
    cute.arch.barrier()
    cu_k = 2 * n_batch + 1
    if cutlass.const_expr(schedule is not None):
        heads, rows, grid = schedule
        if not small_sched:
            write_thd_batch_remap(meta, n_batch, tid, cutlass.Int32(THD_SETUP_THREADS), rank_by_kv=True)
            cute.arch.barrier()
            write_thd_work_prefix(meta, n_batch, heads, rows, grid, tid, 1)
    if cutlass.const_expr(single_kv_tile > 0 and not paged_kv):
        if n_batch > cutlass.Int32(8):
            total_kv_end = cutlass.Int32(meta[cu_k + n_batch])
            total_kv_check = cutlass.Int64(total_kv_end)
            lane_ok = (total_kv_check <= cutlass.Int64(caps[ROW_K])) & (total_kv_check <= cutlass.Int64(caps[ROW_V]))
            for b in cutlass.range(tid, n_batch, cutlass.Int32(THD_SETUP_THREADS), unroll=1):
                cu_k_b = cutlass.Int32(meta[cu_k + b])
                cu_k_next = cutlass.Int32(meta[cu_k + b + cutlass.Int32(1)])
                kv_len_b = cu_k_next - cu_k_b
                if kv_len_b > cutlass.Int32(0):
                    ok_k = thd_port_origin(origins, origin_row(specs, ROW_K), b, cu_k_b) == cutlass.Int64(cu_k_b)
                    ok_v = thd_port_origin(origins, origin_row(specs, ROW_V), b, cu_k_b) == cutlass.Int64(cu_k_b)
                    ok_tail = (cu_k_next == total_kv_end) | ((kv_len_b % cutlass.Int32(single_kv_tile)) == cutlass.Int32(0))
                    lane_ok = lane_ok & ok_k & ok_v & ok_tail
            warp_bad = cute.arch.vote_ballot_sync(~lane_ok) != 0
            if lane == cutlass.Int32(0):
                kv_compact_smem[warp] = cutlass.Int32(0) if warp_bad else cutlass.Int32(1)
            cute.arch.barrier()

    step = cutlass.Int32(THD_SETUP_THREADS // 32)
    nthr = cutlass.Int32(THD_SETUP_THREADS)
    desc_base = maps.iterator.raw_ptr()
    o_row = -1 if o_compact else origin_row(specs, ROW_O)
    if cutlass.const_expr(paged_kv):
        if n_batch <= cutlass.Int32(8):
            emit_origin_maps_smem(
                base_o_desc,
                maps,
                meta,
                n_batch,
                o,
                n_batch,
                token_strides[ROW_O],
                cutlass.Int64(caps[ROW_O]),
                cutlass.Int32(0),
                warp,
                step,
                lane,
                origins,
                o_row,
                slot_smem,
            )
        else:
            emit_origin_maps(
                base_o_desc, maps, meta, n_batch, o, n_batch, token_strides[ROW_O], cutlass.Int64(caps[ROW_O]), cutlass.Int32(0), tid, nthr, origins, o_row
            )
    else:
        compact_kv = cutlass.Boolean(False)
        if cutlass.const_expr(single_kv_tile > 0):
            if n_batch > cutlass.Int32(8):
                nwarps = cutlass.Int32(THD_SETUP_THREADS // 32)
                slot_ok = (cutlass.Int32(kv_compact_smem[lane]) != cutlass.Int32(0)) if lane < nwarps else cutlass.Boolean(True)
                compact_kv = cute.arch.vote_ballot_sync(~slot_ok) == 0
            if tid == cutlass.Int32(0):
                (desc_base + n_batch * cutlass.Int32(TENSOR_MAP_QWORDS)).store(cutlass.Int64(1) if compact_kv else cutlass.Int64(0))
        if cutlass.const_expr(single_kv_tile > 0) and compact_kv:
            emit_origin_maps(
                base_o_desc, maps, meta, n_batch, o, n_batch, token_strides[ROW_O], cutlass.Int64(caps[ROW_O]), cutlass.Int32(0), tid, nthr, origins, o_row
            )
            total_kv = cute.math.max(cutlass.Int32(meta[cu_k + n_batch]), cutlass.Int32(1))
            if warp == cutlass.Int32(6):
                src_k = Pointer(base_k_desc.get_ptr(), dtype=cutlass.Int64)
                tk = (src_k + lane).load() if lane < cutlass.Int32(TENSOR_MAP_QWORDS) else cutlass.Int64(0)
                dptr_k = desc_base + (n_batch + cutlass.Int32(1)) * cutlass.Int32(TENSOR_MAP_QWORDS)
                patch_and_store_map_smem(
                    tk,
                    dptr_k,
                    slot_smem,
                    lane,
                    k.iterator.raw_ptr(),
                    cutlass.Int64(0),
                    total_kv,
                    token_strides[ROW_K],
                    cutlass.Int64(k.element_type.width // 8),
                )
            elif warp == cutlass.Int32(7):
                src_v = Pointer(base_v_desc.get_ptr(), dtype=cutlass.Int64)
                tv_w = (src_v + lane).load() if lane < cutlass.Int32(TENSOR_MAP_QWORDS) else cutlass.Int64(0)
                dptr_v = desc_base + (2 * n_batch + cutlass.Int32(1)) * cutlass.Int32(TENSOR_MAP_QWORDS)
                patch_and_store_map_smem(
                    tv_w,
                    dptr_v,
                    slot_smem,
                    lane,
                    v.iterator.raw_ptr(),
                    cutlass.Int64(0),
                    total_kv,
                    token_strides[ROW_V],
                    cutlass.Int64(v.element_type.width // 8),
                )
        elif n_batch <= cutlass.Int32(8):
            if warp < cutlass.Int32(3):
                emit_origin_maps_smem(
                    base_o_desc,
                    maps,
                    meta,
                    n_batch,
                    o,
                    n_batch,
                    token_strides[ROW_O],
                    cutlass.Int64(caps[ROW_O]),
                    cutlass.Int32(0),
                    warp,
                    cutlass.Int32(3),
                    lane,
                    origins,
                    o_row,
                    slot_smem,
                )
            elif warp < cutlass.Int32(6):
                emit_origin_maps_smem(
                    base_k_desc,
                    maps,
                    meta,
                    cu_k,
                    k,
                    n_batch,
                    token_strides[ROW_K],
                    cutlass.Int64(caps[ROW_K]),
                    n_batch + 1,
                    warp - cutlass.Int32(3),
                    cutlass.Int32(3),
                    lane,
                    origins,
                    origin_row(specs, ROW_K),
                    slot_smem,
                )
            else:
                emit_origin_maps_smem(
                    base_v_desc,
                    maps,
                    meta,
                    cu_k,
                    v,
                    n_batch,
                    token_strides[ROW_V],
                    cutlass.Int64(caps[ROW_V]),
                    2 * n_batch + 1,
                    warp - cutlass.Int32(6),
                    cutlass.Int32(2),
                    lane,
                    origins,
                    origin_row(specs, ROW_V),
                    slot_smem,
                )
        else:
            emit_origin_maps(
                base_o_desc, maps, meta, n_batch, o, n_batch, token_strides[ROW_O], cutlass.Int64(caps[ROW_O]), cutlass.Int32(0), tid, nthr, origins, o_row
            )
            emit_origin_maps(
                base_k_desc,
                maps,
                meta,
                cu_k,
                k,
                n_batch,
                token_strides[ROW_K],
                cutlass.Int64(caps[ROW_K]),
                n_batch + 1,
                tid,
                nthr,
                origins,
                origin_row(specs, ROW_K),
            )
            emit_origin_maps(
                base_v_desc,
                maps,
                meta,
                cu_k,
                v,
                n_batch,
                token_strides[ROW_V],
                cutlass.Int64(caps[ROW_V]),
                2 * n_batch + 1,
                tid,
                nthr,
                origins,
                origin_row(specs, ROW_V),
            )
    nvvm.fence_proxy_release(nvvm.MemScope.GPU, from_proxy=nvvm.Proxy.GENERIC, to_proxy=nvvm.Proxy.TENSORMAP)


build_thd_origin_setup_kernel.set_name_prefix("cudnn")
