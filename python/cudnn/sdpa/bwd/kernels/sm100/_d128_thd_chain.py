# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Shared packed delta/cast/setup kernels; no attention main body."""

from typing import Optional
import cutlass
import cutlass.cute as cute
from cutlass.base_dsl.typing import Pointer
from cutlass.experimental import primitives as nvvm
from cutlass.experimental.cuda import tensor_map as tmap
from cudnn.frost.tile_dsl.pointwise import fp32_to_fp16
from cudnn.frost.tile_dsl.thd import (
    TENSOR_MAP_QWORDS,
    THD_CU_K_TOTAL_OFF,
    THD_CU_Q_TOTAL_OFF,
    THD_REMAP_OFF,
    THD_SETUP_THREADS,
    THD_WORK_PREFIX_OFF,
    emit_seq_descs,
    thd_token_batch,
    thd_port_origin,
    write_thd_meta,
    write_thd_port_origins,
    write_thd_prefix_warp,
    write_thd_work_prefix,
)
from cudnn.sdpa.bwd.kernels.sm100._d128_chain import ELEMENTS_PER_LANE, LANES_PER_ROW, RN, ROWS_PER_CTA

MAP_Q_THD, MAP_K_THD, MAP_V_THD, MAP_DO_THD, MAP_DQ_THD, MAP_DK_THD, MAP_DV_THD = range(7)
MAP_COUNT_THD = 7


def _origin_row(specs, port):
    return -1 if specs[port] is None else specs[port][0]


@cute.jit
def _zero_group_vector(acc, token, head, column):
    """One lane's eight fp32 of a per-KV-head accumulator row (``acc`` = ``[1, rounded_k, Hkv, 128]`` fp32) set to exact zero (two 16-B stores)."""
    zero4 = cutlass.Vector.from_elements(tuple(cutlass.Float32(0.0) for _ in range(4)), cutlass.Float32)
    offset = token * cutlass.Int64(acc.stride[1]) + cutlass.Int64(head) * cutlass.Int64(acc.stride[2]) + column
    (acc.iterator.raw_ptr() + offset).store(zero4, alignment=16)
    (acc.iterator.raw_ptr() + offset + 4).store(zero4, alignment=16)


@cute.jit
def _cast_group_vector(acc, out, origins, origin: cutlass.Constexpr[int], batch, start, row, head, column, io_dtype: cutlass.Constexpr):
    """One lane's eight fp32 of a per-KV-head accumulator row -> eight ``io_dtype`` values of the output's own ragged-origin row (the cast_dq
    form: the group's ONE rounding at the output)."""
    src_token = cutlass.Int64(start) + cutlass.Int64(row)
    dst_token = thd_port_origin(origins, origin, batch, start) + cutlass.Int64(row)
    src_offset = src_token * cutlass.Int64(acc.stride[1]) + cutlass.Int64(head) * cutlass.Int64(acc.stride[2]) + column
    dst_offset = dst_token * cutlass.Int64(out.stride[1]) + cutlass.Int64(head) * cutlass.Int64(out.stride[2]) + column
    lo = (acc.iterator.raw_ptr() + src_offset).load(count=4, alignment=16)
    hi = (acc.iterator.raw_ptr() + src_offset + 4).load(count=4, alignment=16)
    packed = cutlass.Vector.from_elements(
        (
            fp32_to_fp16(lo[0], lo[1], dtype=io_dtype),
            fp32_to_fp16(lo[2], lo[3], dtype=io_dtype),
            fp32_to_fp16(hi[0], hi[1], dtype=io_dtype),
            fp32_to_fp16(hi[2], hi[3], dtype=io_dtype),
        ),
        cutlass.Int32,
    )
    Pointer(cutlass.make_array_view(out).data_ptr() + dst_offset, dtype=cutlass.Int32).store(packed, alignment=16)


@cute.kernel
def setup_thd_d128_kernel(
    q_desc: cutlass.GridConstant[tmap.TensorMap],
    k_desc: cutlass.GridConstant[tmap.TensorMap],
    v_desc: cutlass.GridConstant[tmap.TensorMap],
    do_desc: cutlass.GridConstant[tmap.TensorMap],
    dq_desc: cutlass.GridConstant[tmap.TensorMap],
    dk_desc: cutlass.GridConstant[tmap.TensorMap],
    dv_desc: cutlass.GridConstant[tmap.TensorMap],
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    do: cute.Tensor,
    dq_accum: cute.Tensor,
    dk: cute.Tensor,
    dv: cute.Tensor,
    meta: cute.Tensor,
    origins: cute.Tensor,
    maps: cute.Tensor,
    q_lens: cute.Tensor,
    kv_lens: cute.Tensor,
    ro_q: Optional[cute.Tensor],
    ro_k: Optional[cute.Tensor],
    ro_v: Optional[cute.Tensor],
    ro_o: Optional[cute.Tensor],
    ro_do: Optional[cute.Tensor],
    ro_dq: Optional[cute.Tensor],
    ro_dk: Optional[cute.Tensor],
    ro_dv: Optional[cute.Tensor],
    ro_stats: Optional[cute.Tensor],
    origin_specs: cutlass.Constexpr,
    lens_form: cutlass.Int32,
    n_batch: cutlass.Int32,
    partial_dkv: cutlass.Constexpr[bool] = False,
    dq_origin: cutlass.Constexpr[bool] = False,
    work_heads: cutlass.Constexpr[int] = 0,
    work_rows: cutlass.Constexpr[int] = 128,
):
    """Publish prefixes/origins, then seven sequence-local map arrays.

    Prefix lengths and port origins are separate facts. The full block barrier
    publishes both to the elected, disjoint per-sequence descriptor writers.
    Every map writer releases to the tensor-map proxy; the consuming main
    kernel acquires before use. Descriptor sequence ordinal is one for this
    body's explicit (D, sequence, head, batch) coordinate order. Grouped
    partials use compact KV origins while retaining all external origin rows
    for the final fold; the default MHA specialization is unchanged.
    ``dq_origin``: ``dq_accum`` is the caller's dQ written in place (the FP8
    pair), so its maps start at the dQ port's own origins.

    ``work_heads`` > 0 also publishes the main kernel's unit prefix (identity remap, ``work_rows``-row KV blocks x ``work_heads`` heads per
    sequence, at ``THD_WORK_PREFIX_OFF``; metadata of ``THD_WORK_META_WORDS`` words).
    """
    tid = cutlass.Int32(cute.arch.thread_idx()[0])
    warp, lane = tid // 32, tid % 32
    data = cutlass.make_array_view(meta)
    if n_batch <= 1:
        if tid == 0:
            write_thd_meta(data, cutlass.make_array_view(q_lens), cutlass.make_array_view(kv_lens), lens_form, n_batch)
    else:
        if warp == 0:
            write_thd_prefix_warp(data, cutlass.make_array_view(q_lens), n_batch, n_batch, (lens_form & 1) != 0, lane, store_lengths=False)
        if warp == 1:
            write_thd_prefix_warp(data, cutlass.make_array_view(kv_lens), n_batch, 2 * n_batch + 1, (lens_form & 2) != 0, lane, store_lengths=True)
    offsets = (ro_q, ro_k, ro_v, ro_o, ro_do, ro_dq, ro_dk, ro_dv, ro_stats)
    for port in cutlass.range_constexpr(9):
        if cutlass.const_expr(origin_specs[port] is not None):
            spec = origin_specs[port]
            write_thd_port_origins(origins, offsets[port], spec[0], spec[1], spec[2], n_batch, tid, cutlass.Int32(THD_SETUP_THREADS))
    if cutlass.const_expr(work_heads > 0):
        for b in cutlass.range(tid, n_batch, THD_SETUP_THREADS, unroll=1):
            data[THD_REMAP_OFF(n_batch) + b] = b
    cute.arch.barrier()
    if cutlass.const_expr(work_heads > 0):
        write_thd_work_prefix(
            data,
            n_batch,
            cutlass.Int32(work_heads),
            cutlass.Int32(work_rows),
            cutlass.Int32(0),
            tid,
            1,
            cu0=2 * n_batch + 1,
            prefix0=THD_WORK_PREFIX_OFF(n_batch),
        )
    if nvvm.elect_sync():
        cu_k = 2 * n_batch + 1
        batch_step = cutlass.Int32(THD_SETUP_THREADS // 32)
        emit_seq_descs(
            q_desc,
            maps,
            data,
            n_batch,
            q,
            n_batch,
            cutlass.Int64(q.stride[1]),
            1,
            slot_base=MAP_Q_THD * n_batch,
            first_batch=warp,
            batch_step=batch_step,
            origins=origins,
            origin_row=_origin_row(origin_specs, 0),
        )
        emit_seq_descs(
            k_desc,
            maps,
            data,
            cu_k,
            k,
            n_batch,
            cutlass.Int64(k.stride[1]),
            1,
            slot_base=MAP_K_THD * n_batch,
            first_batch=warp,
            batch_step=batch_step,
            origins=origins,
            origin_row=_origin_row(origin_specs, 1),
        )
        emit_seq_descs(
            v_desc,
            maps,
            data,
            cu_k,
            v,
            n_batch,
            cutlass.Int64(v.stride[1]),
            1,
            slot_base=MAP_V_THD * n_batch,
            first_batch=warp,
            batch_step=batch_step,
            origins=origins,
            origin_row=_origin_row(origin_specs, 2),
        )
        emit_seq_descs(
            do_desc,
            maps,
            data,
            n_batch,
            do,
            n_batch,
            cutlass.Int64(do.stride[1]),
            1,
            slot_base=MAP_DO_THD * n_batch,
            first_batch=warp,
            batch_step=batch_step,
            origins=origins,
            origin_row=_origin_row(origin_specs, 4),
        )
        emit_seq_descs(
            dq_desc,
            maps,
            data,
            n_batch,
            dq_accum,
            n_batch,
            cutlass.Int64(dq_accum.stride[1]),
            1,
            slot_base=MAP_DQ_THD * n_batch,
            first_batch=warp,
            batch_step=batch_step,
            origins=origins,
            origin_row=_origin_row(origin_specs, 5) if dq_origin else -1,
        )
        emit_seq_descs(
            dk_desc,
            maps,
            data,
            cu_k,
            dk,
            n_batch,
            cutlass.Int64(dk.stride[1]),
            1,
            slot_base=MAP_DK_THD * n_batch,
            first_batch=warp,
            batch_step=batch_step,
            origins=origins,
            origin_row=-1 if partial_dkv else _origin_row(origin_specs, 6),
        )
        emit_seq_descs(
            dv_desc,
            maps,
            data,
            cu_k,
            dv,
            n_batch,
            cutlass.Int64(dv.stride[1]),
            1,
            slot_base=MAP_DV_THD * n_batch,
            first_batch=warp,
            batch_step=batch_step,
            origins=origins,
            origin_row=-1 if partial_dkv else _origin_row(origin_specs, 7),
        )
        nvvm.fence_proxy_release(nvvm.MemScope.GPU, from_proxy=nvvm.Proxy.GENERIC, to_proxy=nvvm.Proxy.TENSORMAP)


setup_thd_d128_kernel.set_name_prefix("cudnn", remove_cutlass_symbol=True)


@cute.jit
def _delta_zero_rows(o, do, delta, dq_accum, data, origins, n_batch, origin_specs: cutlass.Constexpr, dk_acc, dv_acc, head, tid, column, row_block):
    """One ROWS_PER_CTA-row block of ``delta_zero_thd_d128_kernel``; rows at or past the live total are no-ops."""
    ptoken = row_block * ROWS_PER_CTA + cutlass.Int32(tid // LANES_PER_ROW)
    batch = thd_token_batch(data, n_batch, n_batch, ptoken)
    start = cutlass.Int32(data[n_batch + batch])
    row = ptoken - start
    live = batch < n_batch
    do_values = cutlass.Vector.from_elements(tuple(do.element_type(0.0) for _ in range(ELEMENTS_PER_LANE)), do.element_type)
    o_values = cutlass.Vector.from_elements(tuple(o.element_type(0.0) for _ in range(ELEMENTS_PER_LANE)), o.element_type)
    if live:
        token = cutlass.Int64(start) + cutlass.Int64(row)
        dq_offset = token * cutlass.Int64(dq_accum.stride[1]) + cutlass.Int64(head) * cutlass.Int64(dq_accum.stride[2]) + column
        zero4 = cutlass.Vector.from_elements(tuple(cutlass.Float32(0.0) for _ in range(4)), cutlass.Float32)
        (dq_accum.iterator.raw_ptr() + dq_offset).store(zero4, alignment=16)
        (dq_accum.iterator.raw_ptr() + dq_offset + 4).store(zero4, alignment=16)
        o_token = thd_port_origin(origins, _origin_row(origin_specs, 3), batch, start) + cutlass.Int64(row)
        do_token = thd_port_origin(origins, _origin_row(origin_specs, 4), batch, start) + cutlass.Int64(row)
        o_offset = o_token * cutlass.Int64(o.stride[1]) + cutlass.Int64(head) * cutlass.Int64(o.stride[2]) + column
        do_offset = do_token * cutlass.Int64(do.stride[1]) + cutlass.Int64(head) * cutlass.Int64(do.stride[2]) + column
        do_values = (do.iterator.raw_ptr() + do_offset).load(count=ELEMENTS_PER_LANE, alignment=16)
        o_values = (o.iterator.raw_ptr() + o_offset).load(count=ELEMENTS_PER_LANE, alignment=16)
    pairs = []
    for j in cutlass.range_constexpr(ELEMENTS_PER_LANE // 2):
        high = cute.math.mul(do_values[2 * j + 1].to(cutlass.Float32), o_values[2 * j + 1].to(cutlass.Float32), rounding=RN, ftz=True)
        pairs.append(cute.math.fma(do_values[2 * j].to(cutlass.Float32), o_values[2 * j].to(cutlass.Float32), high, rounding=RN, ftz=True))
    dot = cute.math.add(pairs[0], pairs[1], rounding=RN, ftz=True)
    dot = cute.math.add(dot, pairs[2], rounding=RN, ftz=True)
    dot = cute.math.add(dot, pairs[3], rounding=RN, ftz=True)
    # XOR distances 8,4,2,1 never cross a 16-lane row. Inactive row lanes
    # carry zeros but remain active for the full-warp shuffle mask.
    for step in cutlass.range_constexpr(4):
        peer = nvvm.shfl_sync(thread_mask=0xFFFFFFFF, val=dot, offset=1 << (3 - step), mask_and_clamp=0x1F, kind=nvvm.Shfl.BFLY)
        dot = cute.math.add(dot, peer, rounding=RN, ftz=True)
    dot = cute.math.mul(dot, cutlass.Float32(1.0), rounding=RN, ftz=True)
    if live and tid % LANES_PER_ROW == 0:
        token = cutlass.Int64(start) + cutlass.Int64(row)
        delta_offset = cutlass.Int64(head) * cutlass.Int64(delta.stride[1]) + token * cutlass.Int64(delta.stride[2])
        (delta.iterator.raw_ptr() + delta_offset).store(dot)
    if cutlass.const_expr(dk_acc is not None):
        # dkv_accum = fp32_reduce: an exact-zero fp32 image for the main kernel's reduce-adds; kv rows past the sequence are never written.
        # fill dk/dv_acc (token_k, head) for head < Hkv (one CTA per kv head and row block)
        kv_batch = thd_token_batch(data, 2 * n_batch + 1, n_batch, ptoken)
        if head < dk_acc.shape[2] and kv_batch < n_batch:
            _zero_group_vector(dk_acc, cutlass.Int64(ptoken), head, column)
            _zero_group_vector(dv_acc, cutlass.Int64(ptoken), head, column)


@cute.kernel
def delta_zero_thd_d128_kernel(
    o: cute.Tensor,
    do: cute.Tensor,
    delta: cute.Tensor,
    dq_accum: cute.Tensor,
    meta: cute.Tensor,
    origins: cute.Tensor,
    n_batch: cutlass.Int32,
    origin_specs: cutlass.Constexpr,
    dk_acc: Optional[cute.Tensor] = None,
    dv_acc: Optional[cute.Tensor] = None,
):
    """Eight packed rows per CTA over grid (ceil(T / 8), 1, Hq), T the declared packed total; all lanes participate in the unchanged FP32 dot
    tree.

    ``dk_acc`` / ``dv_acc`` (dkv_accum = fp32_reduce; ``None`` = dropped, the shipping rendering): the per-KV-head fp32 accumulators are
    zero-filled over the live kv rows by the blocks whose head index is a kv head (T covers both packed totals)."""
    block, _, head = cute.arch.block_idx()
    tid = cute.arch.thread_idx()[0]
    column = cutlass.Int64(tid % LANES_PER_ROW) * ELEMENTS_PER_LANE
    data = cutlass.make_array_view(meta)
    # The CTA's own row block first, with no wait on the live total. Only a grid capped below the token extent (``dq_accum`` / ``dk_acc``
    # row extents) reads it and strides over the remaining LIVE rows; a full grid is the unchanged launch.
    _delta_zero_rows(o, do, delta, dq_accum, data, origins, n_batch, origin_specs, dk_acc, dv_acc, head, tid, column, cutlass.Int32(block))
    grid_x = cutlass.Int32(cute.arch.grid_dim()[0])
    extent = cutlass.Int32(dq_accum.shape[1])
    if cutlass.const_expr(dk_acc is not None):
        extent = cute.math.max(extent, cutlass.Int32(dk_acc.shape[1]))
    live_blocks = cutlass.Int32(0)
    if grid_x * ROWS_PER_CTA < extent:
        live_rows = cute.math.min(cutlass.Int32(data[THD_CU_Q_TOTAL_OFF(n_batch)]), cutlass.Int32(dq_accum.shape[1]))
        if cutlass.const_expr(dk_acc is not None):
            live_rows = cute.math.max(live_rows, cute.math.min(cutlass.Int32(data[THD_CU_K_TOTAL_OFF(n_batch)]), cutlass.Int32(dk_acc.shape[1])))
        live_blocks = (live_rows + ROWS_PER_CTA - 1) // ROWS_PER_CTA
    for row_block in cutlass.range(cutlass.Int32(block) + grid_x, live_blocks, grid_x, unroll=1):
        _delta_zero_rows(o, do, delta, dq_accum, data, origins, n_batch, origin_specs, dk_acc, dv_acc, head, tid, column, row_block)


delta_zero_thd_d128_kernel.set_name_prefix("cudnn", remove_cutlass_symbol=True)


@cute.jit
def _cast_dq_rows(
    dq_accum,
    dq_out,
    data,
    origins,
    n_batch,
    dq_origin: cutlass.Constexpr,
    io_dtype: cutlass.Constexpr,
    dk_acc,
    dv_acc,
    dk_out,
    dv_out,
    dk_origin: cutlass.Constexpr,
    dv_origin: cutlass.Constexpr,
    head,
    tid,
    column,
    row_block,
):
    """One ROWS_PER_CTA-row block of ``cast_dq_thd_d128_kernel``; rows at or past the live total are no-ops."""
    ptoken = row_block * ROWS_PER_CTA + cutlass.Int32(tid // LANES_PER_ROW)
    batch = thd_token_batch(data, n_batch, n_batch, ptoken)
    start = cutlass.Int32(data[n_batch + batch])
    row = ptoken - start
    if batch < n_batch:
        src_token = cutlass.Int64(start) + cutlass.Int64(row)
        dst_token = thd_port_origin(origins, dq_origin, batch, start) + cutlass.Int64(row)
        src_offset = src_token * cutlass.Int64(dq_accum.stride[1]) + cutlass.Int64(head) * cutlass.Int64(dq_accum.stride[2]) + column
        dst_offset = dst_token * cutlass.Int64(dq_out.stride[1]) + cutlass.Int64(head) * cutlass.Int64(dq_out.stride[2]) + column
        lo = (dq_accum.iterator.raw_ptr() + src_offset).load(count=4, alignment=16)
        hi = (dq_accum.iterator.raw_ptr() + src_offset + 4).load(count=4, alignment=16)
        packed = cutlass.Vector.from_elements(
            (
                fp32_to_fp16(lo[0], lo[1], dtype=io_dtype),
                fp32_to_fp16(lo[2], lo[3], dtype=io_dtype),
                fp32_to_fp16(hi[0], hi[1], dtype=io_dtype),
                fp32_to_fp16(hi[2], hi[3], dtype=io_dtype),
            ),
            cutlass.Int32,
        )
        Pointer(cutlass.make_array_view(dq_out).data_ptr() + dst_offset, dtype=cutlass.Int32).store(packed, alignment=16)
    if cutlass.const_expr(dk_acc is not None):
        # convert 2x512 B fp32 -> 2x256 B bf16 per (token_k, kv head) at the fold's origins
        kv_batch = thd_token_batch(data, 2 * n_batch + 1, n_batch, ptoken)
        if head < dk_acc.shape[2] and kv_batch < n_batch:
            kv_start = cutlass.Int32(data[2 * n_batch + 1 + kv_batch])
            _cast_group_vector(dk_acc, dk_out, origins, dk_origin, kv_batch, kv_start, ptoken - kv_start, head, column, io_dtype)
            _cast_group_vector(dv_acc, dv_out, origins, dv_origin, kv_batch, kv_start, ptoken - kv_start, head, column, io_dtype)


@cute.kernel
def cast_dq_thd_d128_kernel(
    dq_accum: cute.Tensor,
    dq_out: cute.Tensor,
    meta: cute.Tensor,
    origins: cute.Tensor,
    n_batch: cutlass.Int32,
    dq_origin: cutlass.Constexpr[int],
    io_dtype: cutlass.Constexpr,
    dk_acc: Optional[cute.Tensor] = None,
    dv_acc: Optional[cute.Tensor] = None,
    dk_out: Optional[cute.Tensor] = None,
    dv_out: Optional[cute.Tensor] = None,
    dk_origin: cutlass.Constexpr[int] = -1,
    dv_origin: cutlass.Constexpr[int] = -1,
):
    """Cast compact FP32 dQ once into each external sequence's own native rows.

    ``dk_acc`` / ``dv_acc`` -> ``dk_out`` / ``dv_out`` (dkv_accum = fp32_reduce; ``None`` = dropped, the shipping rendering): the per-KV-head fp32
    dK / dV accumulators are converted ONCE to the IO dtype into each output's own ragged-origin rows in the same streaming pass (the blocks
    whose head index is a kv head) -- the fold launch's job without its read of 2 x Hq / Hkv partials. Grid as ``delta_zero_thd_d128_kernel``."""
    block, _, head = cute.arch.block_idx()
    tid = cute.arch.thread_idx()[0]
    column = cutlass.Int64(tid % LANES_PER_ROW) * ELEMENTS_PER_LANE
    data = cutlass.make_array_view(meta)
    # The CTA's own row block first, with no wait on the live total. Only a grid capped below the token extent (``dq_accum`` / ``dk_acc``
    # row extents) reads it and strides over the remaining LIVE rows; a full grid is the unchanged launch.
    _cast_dq_rows(
        dq_accum,
        dq_out,
        data,
        origins,
        n_batch,
        dq_origin,
        io_dtype,
        dk_acc,
        dv_acc,
        dk_out,
        dv_out,
        dk_origin,
        dv_origin,
        head,
        tid,
        column,
        cutlass.Int32(block),
    )
    grid_x = cutlass.Int32(cute.arch.grid_dim()[0])
    extent = cutlass.Int32(dq_accum.shape[1])
    if cutlass.const_expr(dk_acc is not None):
        extent = cute.math.max(extent, cutlass.Int32(dk_acc.shape[1]))
    live_blocks = cutlass.Int32(0)
    if grid_x * ROWS_PER_CTA < extent:
        live_rows = cute.math.min(cutlass.Int32(data[THD_CU_Q_TOTAL_OFF(n_batch)]), cutlass.Int32(dq_accum.shape[1]))
        if cutlass.const_expr(dk_acc is not None):
            live_rows = cute.math.max(live_rows, cute.math.min(cutlass.Int32(data[THD_CU_K_TOTAL_OFF(n_batch)]), cutlass.Int32(dk_acc.shape[1])))
        live_blocks = (live_rows + ROWS_PER_CTA - 1) // ROWS_PER_CTA
    for row_block in cutlass.range(cutlass.Int32(block) + grid_x, live_blocks, grid_x, unroll=1):
        _cast_dq_rows(
            dq_accum, dq_out, data, origins, n_batch, dq_origin, io_dtype, dk_acc, dv_acc, dk_out, dv_out, dk_origin, dv_origin, head, tid, column, row_block
        )


cast_dq_thd_d128_kernel.set_name_prefix("cudnn", remove_cutlass_symbol=True)


@cute.jit
def launch_thd_setup(
    templates,
    q,
    k,
    v,
    do,
    dq,
    dk,
    dv,
    meta,
    origins,
    maps,
    q_lens,
    kv_lens,
    ro,
    origin_specs: cutlass.Constexpr,
    lens_form,
    batch: cutlass.Constexpr[int],
    stream,
    dq_origin: cutlass.Constexpr[bool] = False,
):
    """The one-CTA setup launch over the seven template maps ``templates`` (Q, K, V, dO, dQ, dK, dV)."""
    setup_thd_d128_kernel(
        *templates, q, k, v, do, dq, dk, dv, meta, origins, maps, q_lens, kv_lens, *ro, origin_specs, lens_form, cutlass.Int32(batch), False, dq_origin
    ).launch(grid=(1, 1, 1), block=(THD_SETUP_THREADS, 1, 1), stream=stream)


@cute.jit
def _map_ptr(maps, batch, n_batch, slot: cutlass.Constexpr[int]):
    """Sequence ``batch``'s map in array ``slot`` (``MAP_*_THD``) of the setup's map buffer."""
    return (maps.iterator.raw_ptr() + (cutlass.Int64(slot) * n_batch + batch) * TENSOR_MAP_QWORDS).tospace(cutlass.AddressSpace.generic)


@cute.jit
def seq_extents(meta, n_batch, batch):
    """(compact Q start, S_q, S_kv) of sequence ``batch`` from the setup's ``4B+4`` metadata."""
    data = cutlass.make_array_view(meta)
    q_start = cutlass.Int32(data[n_batch + batch])
    seq_q = cutlass.Int32(data[n_batch + batch + 1]) - q_start
    seq_k = cutlass.Int32(data[batch])
    return q_start, seq_q, seq_k


@cute.jit
def stats_row(lse, origins, stats_origin: cutlass.Constexpr[int], batch, q_start, head, row):
    """LSE of local query ``row`` at the Stats port's origin: token-major ``[T, H]`` or head-major ``[1, H, pitch]``."""
    token = thd_port_origin(origins, stats_origin, batch, q_start) + cutlass.Int64(row)
    if cutlass.const_expr(len(lse.shape) == 2):
        return cutlass.Float32(lse[token, head])
    return cutlass.Float32(lse[0, head, token])


@cute.jit
def delta_row(delta, head, q_start, row):
    """Delta of local query ``row`` from the compact ``[1, H, T]`` carrier."""
    return cutlass.Float32(delta[0, head, cutlass.Int64(q_start) + row])
