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

from cudnn.frost.tile_dsl.thd import (
    TENSOR_MAP_QWORDS,
    THD_SETUP_THREADS,
    set_tensor_map_bit21,
    thd_port_origin,
    write_thd_batch_remap,
    write_thd_work_prefix,
    write_thd_meta,
    write_thd_small_batch_meta,
    write_thd_prefix_warp,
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
    """One map per sequence over a ``(H, T, D)`` port, based at its origin and clipped.

    ``emit_seq_descs`` with the extent clipped to the room left in the buffer after the origin as
    well as to the sequence length (``meta[cu0 + b + 1] - meta[cu0 + b]``). The extent stays >= 1:
    a zero-extent map is invalid, and the scheduler hands out no tile of an empty sequence.

    Each thread copies and patches whole maps for its own sequences (``first_batch``,
    ``first_batch + batch_step``, ...), so all ``3B + 1`` maps are written in parallel."""
    desc_base = maps.iterator.raw_ptr()
    src_words = Pointer(base_desc.get_ptr(), dtype=cutlass.Int64)
    base = base_tensor.iterator.raw_ptr()
    for b in cutlass.range(first_batch, n_batch, batch_step, unroll=1):
        cu_b = cutlass.Int32(meta[cu0 + b])
        s_b = cutlass.Int64(cutlass.Int32(meta[cu0 + b + cutlass.Int32(1)]) - cu_b)
        dptr = desc_base + (b + slot_base) * cutlass.Int32(TENSOR_MAP_QWORDS)
        for i in cutlass.range_constexpr(TENSOR_MAP_QWORDS):
            (dptr + i).store((src_words + i).load())
        # Compact prefixes are bounded by the binder's capacity; origins are clamped by the writer.
        origin = cute.math.min(thd_port_origin(origins, row, b, cu_b), cute.math.max(cap - cutlass.Int64(1), cutlass.Int64(0)))
        extent = cutlass.Int32(cute.math.max(cute.math.min(s_b, cap - origin), cutlass.Int64(1)))
        nvvm.tensormap_replace(nvvm.TensormapField.GLOBAL_ADDRESS, dptr, new_value=(base + origin * row_stride).toint(cutlass.Int64))
        nvvm.tensormap_replace(nvvm.TensormapField.GLOBAL_DIM, dptr, new_value=extent, ord=2)
        set_tensor_map_bit21(dptr, cutlass.Int64(extent) * row_stride * cutlass.Int64(base_tensor.element_type.width // 8))


@cute.jit
def lane_extent(lens, is_cu, n_batch, lane):
    """(start, length) of sequence ``lane`` along a port's compact prefix, for ``1 <= B <= 32``.

    Every lane of the warp calls it (the scan shuffles); a lane past the batch gets length 0. The integer arithmetic
    matches :func:`write_thd_small_batch_meta`, so these prefixes equal the published ones."""
    length, end = cutlass.Int32(0), cutlass.Int32(0)
    if lane < n_batch:
        if is_cu:
            nxt = cutlass.Int32(lens[lane + 1])
            length = nxt - cutlass.Int32(lens[lane])
            end = nxt - cutlass.Int32(lens[0])
        else:
            length = cutlass.Int32(lens[lane])
            end = length
    if not is_cu:
        for bit in cutlass.range_constexpr(5):
            delta = 1 << bit
            prior = cute.arch.shuffle_sync_up(end, offset=delta, mask_and_clamp=0)
            if lane >= delta:
                end = end + prior
    return end - length, length


@cute.jit
def lane_origin(offsets, specs, row: cutlass.Constexpr[int], token_strides, caps, b, compact) -> cutlass.Int64:
    """Sequence ``b``'s token origin in port ``row``: the clamped value :func:`write_clamped_origins` stores, computed
    from the caller's offsets directly, or ``compact`` for a port without offsets (``row < 0``)."""
    origin = cutlass.Int64(compact)
    if cutlass.const_expr(row >= 0):
        ro = offsets[row]
        v = (cutlass.Int64(Pointer(cutlass.make_array_view(ro).data_ptr() + b, dtype=ro.element_type).load()) * cutlass.Int64(specs[row][1])) // token_strides[
            row
        ]
        origin = cute.math.min(cute.math.max(v, cutlass.Int64(0)), cutlass.Int64(caps[row]))
    return origin


@cute.jit
def write_lane_origins(org, offsets, specs, token_strides, caps, n_batch, lane) -> None:
    """:func:`write_clamped_origins` for every row at once, one lane per sequence (``B <= 32``): every load issues
    before the first store."""
    if lane < n_batch:
        org_p = cutlass.make_array_view(org).data_ptr()
        rows = [row for row in range(5) if specs[row] is not None]
        values = [lane_origin(offsets, specs, row, token_strides, caps, lane, 0) for row in rows]
        for row, value in zip(rows, values):
            Pointer(org_p + cutlass.Int64(row) * cutlass.Int64(org.stride[0]) + lane, dtype=cutlass.Int64).store(value)


@cute.jit
def emit_lane_map(
    base_desc,
    maps,
    base_tensor,
    slot,
    row_stride,
    cap: cutlass.Int64,
    offsets,
    specs,
    row: cutlass.Constexpr[int],
    token_strides,
    caps,
    start,
    length,
    n_batch,
    lane,
) -> None:
    """:func:`emit_origin_maps` for sequence ``lane`` at map ``slot``, from the lane's own prefix ``start`` / ``length``."""
    if lane < n_batch:
        dptr = maps.iterator.raw_ptr() + slot * cutlass.Int32(TENSOR_MAP_QWORDS)
        src_words = Pointer(base_desc.get_ptr(), dtype=cutlass.Int64)
        for i in cutlass.range_constexpr(TENSOR_MAP_QWORDS):
            (dptr + i).store((src_words + i).load())
        origin = cute.math.min(lane_origin(offsets, specs, row, token_strides, caps, lane, start), cute.math.max(cap - cutlass.Int64(1), cutlass.Int64(0)))
        extent = cutlass.Int32(cute.math.max(cute.math.min(cutlass.Int64(length), cap - origin), cutlass.Int64(1)))
        base = base_tensor.iterator.raw_ptr()
        nvvm.tensormap_replace(nvvm.TensormapField.GLOBAL_ADDRESS, dptr, new_value=(base + origin * row_stride).toint(cutlass.Int64))
        nvvm.tensormap_replace(nvvm.TensormapField.GLOBAL_DIM, dptr, new_value=extent, ord=2)
        set_tensor_map_bit21(dptr, cutlass.Int64(extent) * row_stride * cutlass.Int64(base_tensor.element_type.width // 8))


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
) -> None:
    """Metadata, clamped token origins, then the per-sequence O/K/V maps.

    ``token_strides`` and ``caps`` are each port's (Q, K, V, O, Stats) token stride in elements
    and token capacity. Two warps build the prefixes for B > 1, as in the shared setup launches;
    every thread writes origins; after the block barrier each thread builds disjoint sequences'
    maps and releases them to the tensor-map proxy. Callers launch
    ``THD_SETUP_THREADS`` threads."""
    tid = cutlass.Int32(cute.arch.thread_idx()[0])
    warp, lane = tid // 32, tid % 32
    meta = cutlass.make_array_view(meta_t)
    offsets = (ro_q, ro_k, ro_v, ro_o, ro_stats)
    small = cutlass.Boolean(False)
    if cutlass.const_expr(schedule is not None):
        small = (n_batch >= cutlass.Int32(1)) & (n_batch <= cutlass.Int32(32))
    if small:
        if cutlass.const_expr(schedule is not None):
            # One warp per job, nothing read back from global memory and no block barrier: the metadata warp keeps every
            # request in a lane, and each map warp rescans the lengths and recomputes its origins from the offsets.
            heads, rows, grid = schedule
            q_lens, kv_lens = cutlass.make_array_view(q_lens_t), cutlass.make_array_view(kv_lens_t)
            if warp == cutlass.Int32(0):
                write_thd_small_batch_meta(meta, q_lens, kv_lens, lens_form, n_batch, heads, rows, grid, lane, 1, rank_by_kv=True)
            if warp == cutlass.Int32(1):
                write_lane_origins(origins, offsets, specs, token_strides, caps, n_batch, lane)
            if warp == cutlass.Int32(2):
                q_start, q_len = lane_extent(q_lens, (lens_form & 1) != 0, n_batch, lane)
                row_o = -1 if o_compact else origin_row(specs, ROW_O)
                emit_lane_map(
                    base_o_desc, maps, o, lane, token_strides[ROW_O], cutlass.Int64(caps[ROW_O]), offsets, specs, row_o, token_strides, caps, q_start, q_len,
                    n_batch, lane,
                )  # fmt: skip
            if cutlass.const_expr(not paged_kv):
                if (warp == cutlass.Int32(3)) | (warp == cutlass.Int32(4)):
                    kv_start, kv_len = lane_extent(kv_lens, (lens_form & 2) != 0, n_batch, lane)
                    if warp == cutlass.Int32(3):
                        emit_lane_map(
                            base_k_desc, maps, k, n_batch + 1 + lane, token_strides[ROW_K], cutlass.Int64(caps[ROW_K]), offsets, specs, origin_row(specs, ROW_K),
                            token_strides, caps, kv_start, kv_len, n_batch, lane,
                        )  # fmt: skip
                    else:
                        emit_lane_map(
                            base_v_desc, maps, v, 2 * n_batch + 1 + lane, token_strides[ROW_V], cutlass.Int64(caps[ROW_V]), offsets, specs, origin_row(specs, ROW_V),
                            token_strides, caps, kv_start, kv_len, n_batch, lane,
                        )  # fmt: skip
    else:
        if n_batch <= cutlass.Int32(1):
            if tid == cutlass.Int32(0):
                write_thd_meta(meta, cutlass.make_array_view(q_lens_t), cutlass.make_array_view(kv_lens_t), lens_form, n_batch)
        else:
            if warp == cutlass.Int32(0):
                write_thd_prefix_warp(meta, cutlass.make_array_view(q_lens_t), n_batch, n_batch, (lens_form & 1) != 0, lane, store_lengths=False)
            if warp == cutlass.Int32(1):
                write_thd_prefix_warp(meta, cutlass.make_array_view(kv_lens_t), n_batch, 2 * n_batch + 1, (lens_form & 2) != 0, lane, store_lengths=True)
        for row in cutlass.range_constexpr(5):
            if cutlass.const_expr(specs[row] is not None):
                write_clamped_origins(
                    origins, offsets[row], row, specs[row][1], token_strides[row], cutlass.Int64(caps[row]), n_batch, tid, cutlass.Int32(THD_SETUP_THREADS)
                )
        cute.arch.barrier()
        if cutlass.const_expr(schedule is not None):
            heads, rows, grid = schedule
            write_thd_batch_remap(meta, n_batch, tid, cutlass.Int32(THD_SETUP_THREADS), rank_by_kv=True)
            cute.arch.barrier()
            write_thd_work_prefix(meta, n_batch, heads, rows, grid, tid, 1)
        step = cutlass.Int32(THD_SETUP_THREADS)
        emit_origin_maps(
            base_o_desc,
            maps,
            meta,
            n_batch,
            o,
            n_batch,
            token_strides[ROW_O],
            cutlass.Int64(caps[ROW_O]),
            cutlass.Int32(0),
            tid,
            step,
            origins,
            # Split partials sit at compact prefixes; the combine places final O rows.
            -1 if o_compact else origin_row(specs, ROW_O),
        )
        if cutlass.const_expr(not paged_kv):
            # Paged K/V pools keep their pool-shaped maps; the page tables address them.
            cu_k = 2 * n_batch + 1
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
                step,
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
                step,
                origins,
                origin_row(specs, ROW_V),
            )
    nvvm.fence_proxy_release(nvvm.MemScope.GPU, from_proxy=nvvm.Proxy.GENERIC, to_proxy=nvvm.Proxy.TENSORMAP)


build_thd_origin_setup_kernel.set_name_prefix("cudnn")
