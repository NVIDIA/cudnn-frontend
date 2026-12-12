# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 AND MIT
# Modifications Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Modifications are licensed under Apache-2.0. Pre-existing code retains
# its MIT terms; see LICENSING.md and THIRD_PARTY_LICENSES.txt.

"""Arch-neutral launch-chain kernels shared by the FROST SDPA backward engines.

Three small elementwise / reduction kernels that every large-head-dim backward
chain needs around its main pass, none of which touches an MMA or an
architecture-specific instruction:

* ``dot_do_o_kernel`` / ``dot_do_o_host`` -- the ``delta = rowsum(dO * O)``
  preprocess (plus the optional ``dq_accum`` / ``dq_sem`` zeroing the SM120
  fused kernel relies on);
* ``dkv_reduce_kernel`` / ``dkv_reduce_host`` -- the GQA fold of per-q-head
  dK / dV partials onto the KV heads (fixed-order fp32 accumulation, so it is
  deterministic); ``dkv_reduce_bounded_host`` is the same fold stopping at a
  device row limit (a packed THD chain's live kv total, so the caller's
  capacity tail is never written);
* ``dsink_kernel`` / ``dsink_host`` -- the attention-sink gradient;
* ``dot_do_o_scaled_host`` -- the per-tensor FP8 arm of the preprocess: O and
  dO are FP8 payloads, so ``delta`` is the raw fp8 dot product scaled by the
  device scalars ``descale_o * descale_dO`` (true units, never a host fold);
* ``fold_quant_kernel`` / ``fold_quant_host`` -- the quantized chain's tail:
  the GQA fold of per-q-head partials (fixed order, like ``dkv_reduce``) fused
  with the per-tensor FP8 epilogue -- ``* descale`` (an operand's descale the
  bf16 GEMM did not apply), the ``amax`` fold (a per-CTA max of the fp32
  pre-quantization values, ONE int32-bit-pattern ``atomicMax`` per CTA), ``* scale``
  and the cast to the gradient dtype.  ``group == 1`` makes it a plain quantize
  pass (dQ).  A persistent, 128-bit-load streaming pass (its measured geometry is
  documented at its constants).

They were written for the SM120 chain (``sm120/bprop_chain_f16.py``, which
re-exports them so its public names are unchanged) and are consumed unchanged
by the SM100 and SM107 adapters; a module at THIS level names the shared
ownership, per the ``kernels/__init__.py`` layout rule.  The ``dot`` /
``reduce`` / ``dsink`` bodies are byte-identical to their pre-move form apart
from the two trailing ``None``-specialized descale operands of the ``dot``
kernel (``None`` on every half-precision caller: the branch folds out), the
large-grid block decoder and widened delta addressing. Ordinary launch grids
and each row's reduction order remain unchanged.
"""

from typing import Optional, Type

import cuda.bindings.driver as cuda_driver
import cutlass
import cutlass.cute as cute
from cutlass.experimental import primitives as prims

from cudnn.frost.tile_dsl.thd import thd_port_origin
from cudnn.frost.tile_dsl.pointwise import atomic_max_f32_bits, fmax_f32, warp_abs_max_f32_shfl
from cudnn.sdpa.bwd.config_sm120 import ROW_ROUND
from cudnn.sdpa.bwd.kernels.sm120._common import _COPY_ELEMS, _LOG2E, ceil_div, wide_index

# ---------------------------------------------------------------------------
# Preprocess kernel: delta = rowsum(dO * O) + dq_accum / dq_sem zeroing
# ---------------------------------------------------------------------------

# The ``dot_do_o`` launch geometry every large-head chain uses: a 128-row q tile per block and
# 64-element (128 B) chunks per thread group.  The SM100 pointer host passes these as literals
# (``sm100/prepared_host.py``); the SM107 host reads them from here.
DOT_Q_TILE = 128
DOT_CHUNK_ELEMS = 64


def _dot_launch_grid(q_blocks: int, heads: int, batch: int):
    """Keep existing grids; flatten only when CUDA's y/z limits require it."""
    if heads <= 65535 and batch <= 65535:
        return (q_blocks, heads, batch), 0
    work = q_blocks * heads * batch
    if work > 2**31 - 1:
        raise ValueError("backward delta launch exceeds the flat grid.x limit")
    return (work, 1, 1), q_blocks


def bshd_strided(shape, strides, d) -> bool:
    """A ``[B, S, H, D]`` operand whose batch / sequence / head strides are not the compact ``(S*H*d, H*d, d)``.  Plan ints at
    trace time, or ``runtime_extent.Extent`` values when the extents are runtime (a template is compact for every plan
    sharing it, or it is not)."""
    return tuple(strides)[:3] != (shape[1] * shape[2] * d, shape[2] * d, d)


def dot_io_strided(o_shape, o_strides, do_strides, d_v) -> bool:
    """``dot_do_o``'s O / dO take the strided path: a padded head dim or a non-compact layout of either."""
    return o_shape[3] != d_v or bshd_strided(o_shape, o_strides, d_v) or bshd_strided(o_shape, do_strides, d_v)


def _dot_layout(o, do, d_v, thd, facts):
    """Trace-time ``(io_strided, rows_aligned8, wide)`` of ``dot_do_o``'s O / dO: derived from their static layouts, or
    ``facts`` -- ``(strided, rows_aligned8, wide)`` -- from a host whose extents are runtime.  ``wide`` None = per tensor
    (``wide_index``)."""
    if facts is not None:
        return thd or facts[0], facts[1], facts[2]
    strided = thd or dot_io_strided(tuple(o.shape), tuple(o.stride), tuple(do.stride), d_v)
    aligned8 = all(isinstance(st, int) and st % 8 == 0 for st in tuple(o.stride)[:3] + tuple(do.stride)[:3])
    return strided, aligned8, None


def _wi(index, tensor, wide):
    """``wide_index``, or the host's ``wide`` fact when it supplies one."""
    if wide is None:
        return wide_index(index, tensor)
    return cutlass.Int64(index) if wide else index


def _fp8_rows_aligned(o, do, D_V) -> bool:
    """Trace-time: both FP8 payloads keep every eight-element lane chunk 8-byte aligned (base alignment and every stride)."""
    strides = tuple(o.stride)[:3] + tuple(do.stride)[:3]
    return (
        o.element_type.width == 8
        and do.element_type.width == 8
        and D_V % _COPY_ELEMS == 0
        and o.iterator.alignment >= 8
        and do.iterator.alignment >= 8
        and all(isinstance(st, int) and st % _COPY_ELEMS == 0 for st in strides)
    )


@cute.kernel
def dot_do_o_kernel(
    o: cute.Tensor,  # [B, S_Q, H, D_V]
    do: cute.Tensor,  # [B, S_Q, H, D_V]
    delta: cute.Tensor,  # [B, H, S_Q_r128] fp32 out
    dq_accum: Optional[cute.Tensor],  # [B*S_Q_r128*H*D_QK] fp32 (zeroed here); None on the two-kernel dQ path
    dq_sem: Optional[cute.Tensor],  # [B*H*num_q_tiles] int32 relay turn counters (zeroed here when deterministic)
    q_tile: cutlass.Constexpr[int],
    D_QK: cutlass.Constexpr[int],  # dq_accum's head dim
    D_V: cutlass.Constexpr[int],  # O/dO's head dim
    chunk_elems: cutlass.Constexpr[int],
    use_pdl: cutlass.Constexpr[bool],
    deterministic: cutlass.Constexpr[bool],
    descale_o: Optional[cute.Tensor],  # fp32 [1] device scalar (FP8 O payload); None = half-precision O
    descale_do: Optional[cute.Tensor],  # fp32 [1] device scalar (FP8 dO payload); paired with descale_o
    thd_meta=None,
    thd_origins=None,
    thd_origin_rows: cutlass.Constexpr = (-1, -1),
    thd_n_batch: cutlass.Int32 = 0,
    flat_q_blocks: cutlass.Constexpr[int] = 0,
    layout_facts: cutlass.Constexpr = None,
):
    if cutlass.const_expr(use_pdl):
        cute.arch.griddepcontrol_launch_dependents()
        # Before any global access: O / dO are the predecessor's output and delta may still be read by it.
        cute.arch.griddepcontrol_wait()
    # Per-tensor FP8 O / dO: the row sum is of the RAW fp8 codes, so delta's true
    # value is the product with the two descales -- read once per thread from the
    # device scalars (never folded on the host).  None (the half chains) traces no
    # multiply at all, so their bodies are unchanged.
    dsc_o_do = descale_o.iterator.raw_ptr().load() * descale_do.iterator.raw_ptr().load() if cutlass.const_expr(descale_o is not None) else cutlass.Float32(1.0)
    q_block, head, batch = cute.arch.block_idx()
    tidx, _, _ = cute.arch.thread_idx()
    S_Q = o.shape[1]
    H = o.shape[2]
    if cutlass.const_expr(flat_q_blocks > 0):
        owner = q_block // flat_q_blocks
        q_block = q_block % flat_q_blocks
        head = owner % H
        batch = owner // H
    S_Q_R = ceil_div(S_Q, ROW_ROUND) * ROW_ROUND
    Q_TILE = q_tile

    o_ptr = o.iterator.raw_ptr()
    do_ptr = do.iterator.raw_ptr()
    delta_ptr = delta.iterator.raw_ptr()
    if cutlass.const_expr(dq_accum is not None):
        dq_accum_ptr = dq_accum.iterator.raw_ptr()

    o_batch_stride, o_seq_stride, o_head_stride, _ = o.stride
    do_batch_stride, do_seq_stride, do_head_stride, _ = do.stride
    io_strided, rows_aligned8, wide = _dot_layout(o, do, D_V, thd_meta is not None, layout_facts)
    if cutlass.const_expr(io_strided):
        o_base = _wi(batch, o, wide) * o_batch_stride + _wi(q_block, o, wide) * Q_TILE * o_seq_stride + _wi(head, o, wide) * o_head_stride
        do_base = _wi(batch, do, wide) * do_batch_stride + _wi(q_block, do, wide) * Q_TILE * do_seq_stride + _wi(head, do, wide) * do_head_stride
    else:
        row_stride = H * D_V
        # Rule S7: this compact base is a 32-bit product chain (block indices x static extents) that the DSL
        # sign-extends only at the byte multiply (`mul.wide.s32 ..., 2`), so it wraps once the tensor's linear offset
        # passes 2^31 elements -- B x S_Q x H x D_V >= 2^31 (d512: B2 S32K H128 at batch 1, B1 S64K H72+ for rows
        # >= 58K): those rows read 8 GiB below the tensor -- a silently wrong delta (B1 S64K H72 / H96), an illegal
        # address at 2^32 elements (B1 S64K H128, B32 S2K H128).  Promote the block indices BEFORE the multiply when
        # the declared span needs Int64 (`wide_index` is the identity below it: smaller shapes render unchanged).
        base = ((_wi(batch, o, wide) * S_Q + _wi(q_block, o, wide) * Q_TILE) * H + _wi(head, o, wide)) * D_V
    delta_base = (_wi(batch, delta, wide) * H + _wi(head, delta, wide)) * S_Q_R + _wi(q_block, delta, wide) * Q_TILE
    q_left = S_Q - q_block * Q_TILE
    if cutlass.const_expr(thd_meta is not None):
        meta = cutlass.make_array_view(thd_meta)
        start = cutlass.Int32(meta[thd_n_batch + batch])
        length = cutlass.Int32(meta[thd_n_batch + batch + 1]) - start
        o_token = thd_port_origin(thd_origins, thd_origin_rows[0], batch, start)
        do_token = thd_port_origin(thd_origins, thd_origin_rows[1], batch, start)
        o_base = (o_token + cutlass.Int64(q_block) * Q_TILE) * cutlass.Int64(o_seq_stride) + cutlass.Int64(head) * o_head_stride
        do_base = (do_token + cutlass.Int64(q_block) * Q_TILE) * cutlass.Int64(do_seq_stride) + cutlass.Int64(head) * do_head_stride
        delta_base = cutlass.Int64(head) * cutlass.Int64(delta.stride[1]) + cutlass.Int64(start) + cutlass.Int64(q_block) * Q_TILE
        q_left = length - q_block * Q_TILE

    threads_per_row = chunk_elems // _COPY_ELEMS
    rows_per_pass = 256 // threads_per_row
    col0 = (tidx % threads_per_row) * _COPY_ELEMS
    row0 = tidx // threads_per_row
    n_chunks = D_V // chunk_elems
    for rp in cutlass.range_constexpr(Q_TILE // rows_per_pass):
        row = row0 + rp * rows_per_pass
        acc = cutlass.Float32(0.0)
        if row < q_left:
            if cutlass.const_expr(io_strided):
                o_off = o_base + _wi(row, o, wide) * o_seq_stride + col0
                do_off = do_base + _wi(row, do, wide) * do_seq_stride + col0
                for chunk in cutlass.range_constexpr(n_chunks):
                    if cutlass.const_expr(o.shape[3] != D_V):
                        # Head dim is padded: gmem rows are only o.shape[3] wide.
                        if col0 + chunk * chunk_elems < o.shape[3]:
                            ov = (o_ptr + o_off + chunk * chunk_elems).load(count=_COPY_ELEMS)
                            dov = (do_ptr + do_off + chunk * chunk_elems).load(count=_COPY_ELEMS)
                            for kk in cutlass.range_constexpr(_COPY_ELEMS):
                                acc = acc + ov[kk].to(cutlass.Float32) * dov[kk].to(cutlass.Float32)
                    else:
                        if cutlass.const_expr(
                            (D_V == 256 and o.element_type == cutlass.BFloat16 and do.element_type == cutlass.BFloat16)
                            and (o.iterator.alignment >= 16 and do.iterator.alignment >= 16)
                            and rows_aligned8
                        ):
                            # Pitched BF16 rows retain 16-byte alignment when
                            # every physical origin and eight-element lane
                            # offset does. Keep the original arithmetic order.
                            ov = (o_ptr + o_off + chunk * chunk_elems).load(alignment=16, count=_COPY_ELEMS)
                            dov = (do_ptr + do_off + chunk * chunk_elems).load(alignment=16, count=_COPY_ELEMS)
                        elif cutlass.const_expr(_fp8_rows_aligned(o, do, D_V)):
                            # The FP8 twin: eight one-byte elements per lane are one 8-byte load (without the hint the strided
                            # path splits it).
                            ov = (o_ptr + o_off + chunk * chunk_elems).load(alignment=8, count=_COPY_ELEMS)
                            dov = (do_ptr + do_off + chunk * chunk_elems).load(alignment=8, count=_COPY_ELEMS)
                        else:
                            ov = (o_ptr + o_off + chunk * chunk_elems).load(count=_COPY_ELEMS)
                            dov = (do_ptr + do_off + chunk * chunk_elems).load(count=_COPY_ELEMS)
                        for kk in cutlass.range_constexpr(_COPY_ELEMS):
                            acc = acc + ov[kk].to(cutlass.Float32) * dov[kk].to(cutlass.Float32)
            else:
                g_off = base + row * row_stride + col0
                for chunk in cutlass.range_constexpr(n_chunks):
                    if cutlass.const_expr(
                        D_V == 256
                        and o.element_type == cutlass.BFloat16
                        and do.element_type == cutlass.BFloat16
                        and o.iterator.alignment >= 16
                        and do.iterator.alignment >= 16
                    ):
                        # Compact D256 BF16 rows and eight-element lane offsets
                        # preserve each input's declared 16-byte base alignment.
                        ov = (o_ptr + g_off + chunk * chunk_elems).load(alignment=16, count=_COPY_ELEMS)
                        dov = (do_ptr + g_off + chunk * chunk_elems).load(alignment=16, count=_COPY_ELEMS)
                    elif cutlass.const_expr(_fp8_rows_aligned(o, do, D_V)):
                        ov = (o_ptr + g_off + chunk * chunk_elems).load(alignment=8, count=_COPY_ELEMS)
                        dov = (do_ptr + g_off + chunk * chunk_elems).load(alignment=8, count=_COPY_ELEMS)
                    else:
                        ov = (o_ptr + g_off + chunk * chunk_elems).load(count=_COPY_ELEMS)
                        dov = (do_ptr + g_off + chunk * chunk_elems).load(count=_COPY_ELEMS)
                    for kk in cutlass.range_constexpr(_COPY_ELEMS):
                        acc = acc + ov[kk].to(cutlass.Float32) * dov[kk].to(cutlass.Float32)
        # Allreduce over the threads sharing the row (lane-contiguous).
        n_sh = 3 if cutlass.const_expr(threads_per_row == 8) else 2
        for sh in cutlass.range_constexpr(n_sh):
            acc = acc + prims.shfl_sync(
                thread_mask=0xFFFFFFFF,
                val=acc,
                offset=1 << (n_sh - 1 - sh),
                mask_and_clamp=0x1F,
                kind=prims.Shfl.BFLY,
            )
        if cutlass.const_expr(descale_o is not None):
            acc = acc * dsc_o_do
        if tidx % threads_per_row == 0:
            if cutlass.const_expr(thd_meta is not None):
                # Compact scratch has no padding between sequences. Overshooting
                # rows must never erase the next sequence's live delta.
                if row < q_left:
                    (delta_ptr + delta_base + row).store(acc)
            else:
                (delta_ptr + delta_base + row).store(acc)

    if cutlass.const_expr(dq_accum is not None):
        zero_rows_per_pass = 32 if cutlass.const_expr(D_QK == 32) else 16
        zero_threads_per_row = 256 // zero_rows_per_pass
        zero_row0 = tidx // zero_threads_per_row
        zero_col0 = (tidx % zero_threads_per_row) * 4
        zero4 = cutlass.Vector.from_elements(
            (
                cutlass.Float32(0.0),
                cutlass.Float32(0.0),
                cutlass.Float32(0.0),
                cutlass.Float32(0.0),
            ),
            cutlass.Float32,
        )
        # Rule S7 (same product chain as `base` above, over the fp32 accumulator's B x S_Q_R x H x D_QK span).
        dq_accum_base = ((wide_index(batch, dq_accum) * S_Q_R + wide_index(q_block, dq_accum) * Q_TILE) * H + wide_index(head, dq_accum)) * D_QK
        for im in cutlass.range_constexpr(Q_TILE // zero_rows_per_pass):
            for jn in cutlass.range_constexpr(D_QK // (zero_threads_per_row * 4)):
                addr = dq_accum_base + (zero_row0 + im * zero_rows_per_pass) * (H * D_QK) + zero_col0 + jn * zero_threads_per_row * 4
                (dq_accum_ptr + addr).store(zero4, alignment=16)

    if cutlass.const_expr(deterministic and dq_sem is not None):
        # Reset this q-tile's relay turn counter (PDL-ordered before the main
        # kernel's first acquire, like the dq_accum zeroing above).
        if tidx == 0:
            num_q_tiles = ceil_div(S_Q, Q_TILE)
            dq_sem_ptr = dq_sem.iterator.raw_ptr()
            (dq_sem_ptr + (batch * H + head) * num_q_tiles + q_block).store(cutlass.Int32(0))


dot_do_o_kernel.set_name_prefix("cudnn", remove_cutlass_symbol=True)


@cute.jit
def dot_do_o_host(
    o: cute.Tensor,
    do: cute.Tensor,
    delta: cute.Tensor,
    dq_accum: Optional[cute.Tensor],
    dq_sem: Optional[cute.Tensor],
    q_tile: cutlass.Constexpr[int],
    D_QK: cutlass.Constexpr[int],
    D_V: cutlass.Constexpr[int],
    chunk_elems: cutlass.Constexpr[int],
    use_pdl: cutlass.Constexpr[bool],
    deterministic: cutlass.Constexpr[bool],
    stream: cuda_driver.CUstream,
    layout_facts: cutlass.Constexpr = None,
):
    """``layout_facts`` (appended): ``(strided, rows_aligned8, wide)`` from a host whose O / dO extents are runtime
    (``dot_io_strided`` on its layout template); None = derived from the static layouts."""
    q_blocks = ceil_div(o.shape[1], q_tile)
    grid, flat_q_blocks = _dot_launch_grid(q_blocks, o.shape[2], o.shape[0])
    dot_do_o_kernel(
        o,
        do,
        delta,
        dq_accum,
        dq_sem,
        q_tile,
        D_QK,
        D_V,
        chunk_elems,
        use_pdl,
        deterministic,
        None,
        None,
        flat_q_blocks=flat_q_blocks,
        layout_facts=layout_facts,
    ).launch(
        grid=grid,
        block=(256, 1, 1),
        stream=stream,
        use_pdl=use_pdl,
    )


@cute.jit
def dot_do_o_scaled_host(
    o: cute.Tensor,  # [B, S_Q, H, D_V] FP8 payload
    do: cute.Tensor,  # [B, S_Q, H, D_V] FP8 payload
    delta: cute.Tensor,  # [B, H, S_Q_r128] fp32 out, TRUE units
    descale_o: cute.Tensor,  # fp32 [1] device scalar
    descale_do: cute.Tensor,  # fp32 [1] device scalar
    q_tile: cutlass.Constexpr[int],
    D_V: cutlass.Constexpr[int],
    chunk_elems: cutlass.Constexpr[int],
    stream: cuda_driver.CUstream,
):
    """``delta = rowsum(dO * O) * descale_o * descale_dO`` for the per-tensor FP8
    backward (cuDNN ``sdpa_fp8_backward``: O and dO are fp8 payloads with scalar
    descales).  The dQ accumulator / relay slots of the SM120 chain do not exist
    here, so they are not in the signature."""
    q_blocks = ceil_div(o.shape[1], q_tile)
    grid, flat_q_blocks = _dot_launch_grid(q_blocks, o.shape[2], o.shape[0])
    dot_do_o_kernel(o, do, delta, None, None, q_tile, D_V, D_V, chunk_elems, False, False, descale_o, descale_do, flat_q_blocks=flat_q_blocks).launch(
        grid=grid,
        block=(256, 1, 1),
        stream=stream,
    )


@cute.jit
def dot_do_o_thd_origins_host(
    o, do, delta, meta, origins, n_batch: cutlass.Constexpr[int], max_sq: cutlass.Constexpr[int], origin_rows: cutlass.Constexpr, D: cutlass.Constexpr, stream
):
    """Stream caller O/dO at independent origins into compact delta scratch."""
    grid, flat_q_blocks = _dot_launch_grid(ceil_div(max_sq, DOT_Q_TILE), o.shape[2], n_batch)
    dot_do_o_kernel(
        o,
        do,
        delta,
        None,
        None,
        DOT_Q_TILE,
        D,
        D,
        DOT_CHUNK_ELEMS,
        False,
        False,
        None,
        None,
        meta,
        origins,
        origin_rows,
        cutlass.Int32(n_batch),
        flat_q_blocks,
    ).launch(grid=grid, block=(256, 1, 1), stream=stream)


@cute.jit
def dot_do_o_scaled_thd_origins_host(
    o,
    do,
    delta,
    descale_o,
    descale_do,
    meta,
    origins,
    n_batch: cutlass.Constexpr[int],
    max_sq: cutlass.Constexpr[int],
    origin_rows: cutlass.Constexpr,
    D: cutlass.Constexpr,
    stream,
):
    """:func:`dot_do_o_thd_origins_host` over per-tensor FP8 O / dO: the row sums times the two device descales (TRUE units)."""
    grid, flat_q_blocks = _dot_launch_grid(ceil_div(max_sq, DOT_Q_TILE), o.shape[2], n_batch)
    dot_do_o_kernel(
        o,
        do,
        delta,
        None,
        None,
        DOT_Q_TILE,
        D,
        D,
        DOT_CHUNK_ELEMS,
        False,
        False,
        descale_o,
        descale_do,
        meta,
        origins,
        origin_rows,
        cutlass.Int32(n_batch),
        flat_q_blocks,
    ).launch(grid=grid, block=(256, 1, 1), stream=stream)


# ---------------------------------------------------------------------------
# Reduce kernel: per-q-head dk_ws/dv_ws partials (each in ITS OWN dtype: fp32 or the io dtype) -> dK/dV (io dtype) over the group
# ---------------------------------------------------------------------------


@cute.jit
def _reduce_group_vec(
    ws_ptr,
    out_ptr,
    idx,
    h_kv,
    h_q,
    *,
    D: cutlass.Constexpr[int],
    group: cutlass.Constexpr[int],
    io_dtype: cutlass.Constexpr[Type[cutlass.Numeric]],
    out_batch_stride: cutlass.Constexpr[int] = 0,
    out_seq_stride: cutlass.Constexpr[int] = 0,
    out_head_stride: cutlass.Constexpr[int] = 0,
    out_strided: cutlass.Constexpr[bool] = False,
    skv: cutlass.Constexpr[int] = 0,
    wide: cutlass.Constexpr[bool] = False,
):
    """Sum one 16 B output vector over the group's q-head partials (fp32,
    fixed order -> deterministic) and store it in the io dtype.  Each partial is
    loaded in the POINTER's dtype -- fp32 partials (the fp8 and MXFP8 rows' dK
    under GQA) take two 16-B loads per 8-element vector, bf16 ones take one --
    and ``.to(Float32)`` is the identity on fp32, so an fp32 partial is rounded
    exactly once, by the final cast.  ``wide``: the partials' or the output's span
    passes 2^31 elements, so the vector index is promoted to Int64 BEFORE the
    element multiply (Rule S7); off, the Int32 math renders unchanged."""
    VEC = 8  # 8 elements per vector (16 bytes)
    pos = (cutlass.Int64(idx) if cutlass.const_expr(wide) else idx) * VEC
    col = pos % D
    row = pos // D  # (b*S_KV + s)*H_KV + kv_head
    kv_head = row % h_kv
    b_seq = row // h_kv
    ws_base = (b_seq * h_q + kv_head * group) * D + col
    acc = cutlass.Array(cutlass.Float32, VEC)
    for e in cutlass.range_constexpr(VEC):
        acc[e] = cutlass.Float32(0.0)
    for g in cutlass.range_constexpr(group):
        if cutlass.const_expr(D == 256 and io_dtype == cutlass.BFloat16):
            # The workspace is aligned; D256 rows and eight-element vectors
            # preserve 16-byte alignment for both BF16 and FP32 partials.
            part = (ws_ptr + ws_base + g * D).load(alignment=16, count=VEC)
        else:
            part = (ws_ptr + ws_base + g * D).load(count=VEC)
        for e in cutlass.range_constexpr(VEC):
            acc[e] = acc[e] + part[e].to(cutlass.Float32)
    vec = cutlass.Vector.from_elements(tuple(acc[e].to(io_dtype) for e in range(VEC)), io_dtype)
    if cutlass.const_expr(out_strided):
        s_row = b_seq % skv
        b_idx = b_seq // skv
        (out_ptr + cutlass.Int64(b_idx) * out_batch_stride + cutlass.Int64(s_row) * out_seq_stride + cutlass.Int64(kv_head) * out_head_stride + col).store(
            vec, alignment=16
        )
    else:
        (out_ptr + pos).store(vec, alignment=16)


@cute.jit
def _reduce_group_vec_guarded(
    ws_ptr,
    out_ptr,
    idx,
    h_kv,
    h_q,
    *,
    D: cutlass.Constexpr[int],
    D_OUT: cutlass.Constexpr[int],
    group: cutlass.Constexpr[int],
    io_dtype: cutlass.Constexpr[Type[cutlass.Numeric]],
    out_batch_stride: cutlass.Constexpr[int],
    out_seq_stride: cutlass.Constexpr[int],
    out_head_stride: cutlass.Constexpr[int],
    out_strided: cutlass.Constexpr[bool],
    skv: cutlass.Constexpr[int],
    wide: cutlass.Constexpr[bool] = False,
):
    """``_reduce_group_vec``, skipping the pad-column vectors when the output
    head dim is narrower than the padded workspace rows (those columns are
    zero)."""
    if cutlass.const_expr(D_OUT != D):
        if ((cutlass.Int64(idx) if cutlass.const_expr(wide) else idx) * 8) % D < D_OUT:
            _reduce_group_vec(
                ws_ptr,
                out_ptr,
                idx,
                h_kv,
                h_q,
                D=D,
                group=group,
                io_dtype=io_dtype,
                out_batch_stride=out_batch_stride,
                out_seq_stride=out_seq_stride,
                out_head_stride=out_head_stride,
                out_strided=out_strided,
                skv=skv,
                wide=wide,
            )
    else:
        _reduce_group_vec(
            ws_ptr,
            out_ptr,
            idx,
            h_kv,
            h_q,
            D=D,
            group=group,
            io_dtype=io_dtype,
            out_batch_stride=out_batch_stride,
            out_seq_stride=out_seq_stride,
            out_head_stride=out_head_stride,
            out_strided=out_strided,
            skv=skv,
            wide=wide,
        )


@cute.jit
def _row_limit_value(row_limit: cute.Tensor):
    """The device row limit word (``row_limit[0]``) as an Int32."""
    return cutlass.Int32(cutlass.make_array_view(row_limit)[cutlass.Int32(0)])


def _span_exceeds_int32(*tensors) -> bool:
    """Trace-time (static layouts): does any tensor's declared span need Int64 indices?  The `wide_index` test, over
    several tensors."""
    return any(1 + sum((n - 1) * st for n, st in zip(t.shape, t.stride)) > 2**31 - 1 for t in tensors)


def _reduce_layout(dk, dv, dk_ws, dv_ws, d_qk, d_v, facts):
    """Trace-time ``(dk_strided, dv_strided, wide)`` of ``dkv_reduce``: derived from the static layouts, or ``facts`` from a
    host whose extents are runtime."""
    if facts is not None:
        return facts
    return (
        bshd_strided(tuple(dk.shape), tuple(dk.stride), d_qk),
        bshd_strided(tuple(dv.shape), tuple(dv.stride), d_v),
        _span_exceeds_int32(dk_ws, dv_ws, dk, dv),
    )


@cute.kernel
def dkv_reduce_kernel(
    dk_ws: cute.Tensor,  # [B, S_KV, H_Q, D] one dK partial per q head, in the PARTIAL's own dtype (fp32 or the io dtype; the load is typed by the pointer)
    dv_ws: cute.Tensor,  # [B, S_KV, H_Q, DV] one dV partial per q head, likewise (``io_dtype`` types the OUTPUT only)
    dk: cute.Tensor,  # [B, S_KV, H_KV, D] io dtype out
    dv: cute.Tensor,  # [B, S_KV, H_KV, DV] io dtype out
    D_QK: cutlass.Constexpr[int],
    D_V: cutlass.Constexpr[int],
    group: cutlass.Constexpr[int],
    io_dtype: cutlass.Constexpr[Type[cutlass.Numeric]],
    use_pdl: cutlass.Constexpr[bool],
    row_limit: Optional[cute.Tensor],  # int32 [1]: fold the kv rows [0, row_limit) of every batch only (a packed THD chain's live
    # total cu_k[B], read on device); None = every row of the extent.  The rows past the limit hold partials no kernel wrote.
    layout_facts: cutlass.Constexpr = None,  # (dk_strided, dv_strided, wide) from a runtime-extent host; None = derived
):
    # One thread per 16 B output vector; serial fp32 accumulation over the
    # group's q-head slices (fixed order -> deterministic).
    if cutlass.const_expr(use_pdl):
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
    bidx, _, _ = cute.arch.block_idx()
    tidx, _, _ = cute.arch.thread_idx()
    B = dk.shape[0]
    S_KV = dk.shape[1]
    H_KV = dk.shape[2]
    H_Q = H_KV * group
    VEC = 8  # 8 elements per vector (16 bytes)
    dk_ws_ptr = dk_ws.iterator.raw_ptr()
    dv_ws_ptr = dv_ws.iterator.raw_ptr()
    dk_ptr = dk.iterator.raw_ptr()
    dv_ptr = dv.iterator.raw_ptr()
    dk_batch_stride, dk_seq_stride, dk_head_stride, _ = dk.stride
    dv_batch_stride, dv_seq_stride, dv_head_stride, _ = dv.stride
    # Rule S7: the per-q-head partials hold B x S_KV x H_Q x D elements (the io count of q / dq) -- past 2^31 the
    # Int32 vector index wraps exactly like dot_do_o's compact base; promote it inside the reducer when any span needs it.
    dk_strided, dv_strided, wide = _reduce_layout(dk, dv, dk_ws, dv_ws, D_QK, D_V, layout_facts)
    gidx = bidx * 256 + tidx  # host launch 256 threads
    # The THD row-limit guard decodes the vector's kv row from the ELEMENT index, so it is widened with the address path
    # (an Int32 ``gidx * VEC`` wraps at the same 2^31 the reducer promotes for); the Int32 form renders unchanged below it.
    gvec = (cutlass.Int64(gidx) if cutlass.const_expr(wide) else gidx) * VEC
    if cutlass.const_expr(D_QK == D_V):
        OUT_VECS = B * S_KV * H_KV * D_QK // VEC
        in_range = gidx < OUT_VECS
        if cutlass.const_expr(row_limit is not None):
            # The vector's kv row, decoded as _reduce_group_vec does: pos // D = (b * S_KV + s) * H_KV + kv_head.
            in_range = in_range & (cutlass.Int32(((gvec // D_QK) // H_KV) % S_KV) < _row_limit_value(row_limit))
        if in_range:
            _reduce_group_vec_guarded(
                dk_ws_ptr,
                dk_ptr,
                gidx,
                H_KV,
                H_Q,
                D=D_QK,
                D_OUT=dk.shape[3],
                group=group,
                io_dtype=io_dtype,
                out_batch_stride=dk_batch_stride,
                out_seq_stride=dk_seq_stride,
                out_head_stride=dk_head_stride,
                out_strided=dk_strided,
                skv=S_KV,
                wide=wide,
            )
            _reduce_group_vec_guarded(
                dv_ws_ptr,
                dv_ptr,
                gidx,
                H_KV,
                H_Q,
                D=D_QK,
                D_OUT=dv.shape[3],
                group=group,
                io_dtype=io_dtype,
                out_batch_stride=dv_batch_stride,
                out_seq_stride=dv_seq_stride,
                out_head_stride=dv_head_stride,
                out_strided=dv_strided,
                skv=S_KV,
                wide=wide,
            )
    else:
        # Unequal head dims: dK and dV vectors index different row widths, so
        # the flat thread range covers dK's vectors first, then dV's.
        K_VECS = B * S_KV * H_KV * D_QK // VEC
        V_VECS = B * S_KV * H_KV * D_V // VEC
        k_in_range = gidx < K_VECS
        if cutlass.const_expr(row_limit is not None):
            k_in_range = k_in_range & (cutlass.Int32(((gvec // D_QK) // H_KV) % S_KV) < _row_limit_value(row_limit))
        if k_in_range:
            _reduce_group_vec_guarded(
                dk_ws_ptr,
                dk_ptr,
                gidx,
                H_KV,
                H_Q,
                D=D_QK,
                D_OUT=dk.shape[3],
                group=group,
                io_dtype=io_dtype,
                out_batch_stride=dk_batch_stride,
                out_seq_stride=dk_seq_stride,
                out_head_stride=dk_head_stride,
                out_strided=dk_strided,
                skv=S_KV,
                wide=wide,
            )
        else:
            # A dK vector rejected by row_limit still belongs to the dK
            # interval. It must not become a negative-index dV vector.
            v_in_range = (gidx >= K_VECS) & (gidx < K_VECS + V_VECS)
            if cutlass.const_expr(row_limit is not None):
                v_in_range = v_in_range & (cutlass.Int32((((gvec - K_VECS * VEC) // D_V) // H_KV) % S_KV) < _row_limit_value(row_limit))
            if v_in_range:
                _reduce_group_vec_guarded(
                    dv_ws_ptr,
                    dv_ptr,
                    gidx - K_VECS,
                    H_KV,
                    H_Q,
                    D=D_V,
                    D_OUT=dv.shape[3],
                    group=group,
                    io_dtype=io_dtype,
                    out_batch_stride=dv_batch_stride,
                    out_seq_stride=dv_seq_stride,
                    out_head_stride=dv_head_stride,
                    out_strided=dv_strided,
                    skv=S_KV,
                    wide=wide,
                )


dkv_reduce_kernel.set_name_prefix("cudnn", remove_cutlass_symbol=True)


@cute.jit
def dkv_reduce_host(
    dk_ws: cute.Tensor,
    dv_ws: cute.Tensor,
    dk: cute.Tensor,
    dv: cute.Tensor,
    D_QK: cutlass.Constexpr[int],
    D_V: cutlass.Constexpr[int],
    group: cutlass.Constexpr[int],
    io_dtype: cutlass.Constexpr[Type[cutlass.Numeric]],
    use_pdl: cutlass.Constexpr[bool],
    stream: cuda_driver.CUstream,
    layout_facts: cutlass.Constexpr = None,
):
    """``layout_facts`` (appended): ``(dk_strided, dv_strided, wide)`` from a host whose extents are runtime; None = derived
    from the static layouts."""
    if cutlass.const_expr(D_QK == D_V):
        out_vecs = ceil_div(dk.shape[0] * dk.shape[1] * dk.shape[2] * D_QK, 8)
    else:
        # Split index space: one thread per dK vector plus one per dV vector.
        out_vecs = ceil_div(dk.shape[0] * dk.shape[1] * dk.shape[2] * (D_QK + D_V), 8)
    dkv_reduce_kernel(dk_ws, dv_ws, dk, dv, D_QK, D_V, group, io_dtype, use_pdl, None, layout_facts).launch(
        grid=(ceil_div(out_vecs, 256), 1, 1),
        block=(256, 1, 1),
        stream=stream,
        use_pdl=use_pdl,
    )


@cute.jit
def dkv_reduce_bounded_host(
    dk_ws: cute.Tensor,
    dv_ws: cute.Tensor,
    dk: cute.Tensor,
    dv: cute.Tensor,
    D_QK: cutlass.Constexpr[int],
    D_V: cutlass.Constexpr[int],
    group: cutlass.Constexpr[int],
    io_dtype: cutlass.Constexpr[Type[cutlass.Numeric]],
    use_pdl: cutlass.Constexpr[bool],
    row_limit: cute.Tensor,
    stream: cuda_driver.CUstream,
):
    """:func:`dkv_reduce_host` folding only the kv rows below ``row_limit[0]`` (an int32 device word: a packed THD chain's
    live kv total ``cu_k[B]``).  The rows between the live total and the declared capacity hold partials no kernel wrote
    (dV and dK store through per-sequence clipped descriptors), so the fold must neither read them (a 0xFF-poisoned
    workspace is NaN there) nor write the caller's dK / dV at them: nothing past the packed total is written into the
    caller's gradients.  The grid is sized on the capacity (the limit is a device value, so a rebind with new lengths
    needs no host work); the vectors past the limit exit before their first load."""
    if cutlass.const_expr(D_QK == D_V):
        out_vecs = ceil_div(dk.shape[0] * dk.shape[1] * dk.shape[2] * D_QK, 8)
    else:
        out_vecs = ceil_div(dk.shape[0] * dk.shape[1] * dk.shape[2] * (D_QK + D_V), 8)
    dkv_reduce_kernel(dk_ws, dv_ws, dk, dv, D_QK, D_V, group, io_dtype, use_pdl, row_limit).launch(
        grid=(ceil_div(out_vecs, 256), 1, 1),
        block=(256, 1, 1),
        stream=stream,
        use_pdl=use_pdl,
    )


# ---------------------------------------------------------------------------
# Fold + quantize: per-q-head partials (fp32 under GQA, bf16 at MHA / on the bf16-dS twin) -> KV-head gradient in the io dtype
# with the per-tensor FP8 epilogue (descale, amax, scale, cast) -- one or two operand sets per launch
# ---------------------------------------------------------------------------

# The fold pass streams the partials (2 x 256 MiB of fp32 for the dV + dK pair at B=1, H_q=32, S_kv=8K, D=256), so its geometry
# is a bandwidth decision, MEASURED on Rubin (cc 10.7, 204 SMs, SM clock locked at 2376 MHz; CUDA events over 3 x 50 launches, the
# outputs and both amax words bitwise across every form tried):
# * ONE 16-byte load per partial per thread (``FOLD_QUANT_LOAD_BYTES``: 4 fp32 or 8 bf16 elements), 16-byte ALIGNED.  The previous
#   form read 8 contiguous elements per thread through a pointer whose arithmetic had dropped the tensor's alignment, and ptxas
#   scalarized every partial read into 32-bit loads (258 LDG.E per thread, no LDG.128): a warp-level load at a 32-byte per-thread
#   stride touched 8 lines for 128 bytes of data, and the pass ran at 41-56 % of the HBM pin whatever else changed.  Aligned
#   128-bit loads alone took S=8K from 51 % to 68 % of the pin; four contiguous elements per thread (every warp-level load 512
#   contiguous bytes) beat eight by 1-6 %.
# * A PERSISTENT grid-stride walk capped at ``FOLD_QUANT_CTAS_PER_SM`` CTAs of ``FOLD_QUANT_THREADS`` threads per SM in the GRID
#   (8 x 256 = 2048 threads per SM requested, not resident: the fp32 group-16 pair kernel compiles to 64 registers per thread, so at
#   most 4 such CTAs = 1024 threads are resident per SM and the grid's second half starts as the first drains): once the loads are
#   vectorized a one-item-per-CTA grid LOSES 7-41 % at S=32K, and a cap of 4 CTAs per SM loses 5-8 % against the 8 here.
# * The amax as a per-thread running max, a warp butterfly, the warp maxima through SMEM and ONE ``atomicMax`` per CTA -- at most the
#   cap (SMs x 8) per operand set per launch.  Measured against a plain-store per-CTA partial reduced by the last CTA: the atomic
#   form is faster at every S (the last CTA's serial reduce is a tail nothing hides), and removing every atomic from the previous
#   form was worth only +1.7..+5.2 % -- the atomics were never this pass's limit.
# Together: the dV + dK pair 0.0835 -> 0.0549 ms at S=8K (6.5 -> 9.9 TB/s, 77 % of the 12.85 TB/s pin), 0.305 -> 0.211 ms at
# S=32K (80 %), 0.0259 -> 0.0155 ms at S=2K.  The per-element arithmetic (the fixed g-order fp32 sum, the descale, the scale, the
# cast) and the max are unchanged, so the gradients and the amax words are bitwise the previous form's.
FOLD_QUANT_THREADS = 256
FOLD_QUANT_CTAS_PER_SM = 8
FOLD_QUANT_LOAD_BYTES = 16


def fold_quant_vec(ws_dtype) -> int:
    """Output elements per thread per item: one ``FOLD_QUANT_LOAD_BYTES`` load of the partials' dtype (4 fp32, 8 bf16)."""
    return FOLD_QUANT_LOAD_BYTES // (ws_dtype.width // 8)


def fold_quant_items(out_shape, D: int, vec: int) -> int:
    """Work items of ``FOLD_QUANT_THREADS x vec`` contiguous output elements covering the output's extent (host arithmetic over
    the static shape; the last item's tail threads exit before their first load)."""
    return ceil_div(out_shape[0] * out_shape[1] * out_shape[2] * D, vec * FOLD_QUANT_THREADS)


def fold_quant_ctas(items: int, sm_count: int) -> int:
    """Persistent CTAs for ONE operand set: the device's cap (``sm_count x FOLD_QUANT_CTAS_PER_SM``), never more than the items."""
    return max(1, min(items, sm_count * FOLD_QUANT_CTAS_PER_SM))


def fold_quant_pair_ctas(items_a: int, items_b: int, sm_count: int):
    """The pair launch's CTA split: the cap shared in proportion to the two sets' items (equal halves for dV + dK), each set at
    least one CTA and never more CTAs than items."""
    cap = sm_count * FOLD_QUANT_CTAS_PER_SM
    ctas_a = max(1, min(items_a, cap * items_a // max(1, items_a + items_b)))
    ctas_b = max(1, min(items_b, cap - ctas_a))
    return ctas_a, ctas_b


@cute.jit
def _thd_physical_span(meta, origins, row: cutlass.Constexpr[int], s):
    """``(start, end, shift)`` of the sequence holding packed kv row ``s`` (``s < cu_k[B]``): its packed rows ``[start, end)`` land
    at ``row + shift`` in the output port (``shift = origins[row, b] - cu_k[b]``; binary search over the non-decreasing prefix, an
    empty sequence shares its neighbour's prefix and is skipped)."""
    n_batch = origins.shape[1]
    data = cutlass.make_array_view(meta)
    cu0 = cutlass.Int32(2 * n_batch + 1)
    lo = cutlass.Int32(0)
    hi = cutlass.Int32(n_batch)
    while hi - lo > cutlass.Int32(1):
        mid = (lo + hi) // cutlass.Int32(2)
        if cutlass.Int32(data[cu0 + mid]) <= s:
            lo = mid
        else:
            hi = mid
    start = cutlass.Int32(data[cu0 + lo])
    end = cutlass.Int32(data[cu0 + lo + cutlass.Int32(1)])
    return cutlass.Int64(start), cutlass.Int64(end), thd_port_origin(origins, row, lo, start) - cutlass.Int64(start)


@cute.jit
def _fold_quant_set(
    ws: cute.Tensor,  # [B, S_WS, H_OUT * group, D] compact, the per-q-head partials (S_WS >= S_OUT: a padded extent); bf16 or fp32
    out: cute.Tensor,  # [B, S_OUT, H_OUT, D] the gradient in the graph's dtype: compact, or a packed THD gradient at its own token stride
    descale: Optional[cute.Tensor],  # fp32 [1]: the operand descale the bf16 GEMM did not apply (None = 1)
    scale: Optional[cute.Tensor],  # fp32 [1]: the gradient's FP8 scale (None = 1; 1.0 on half gradients)
    amax: Optional[cute.Tensor],  # fp32 [1]: max |value * descale| over the whole tensor, atomicMax'd (caller zeroes)
    D: cutlass.Constexpr[int],
    group: cutlass.Constexpr[int],
    out_dtype: cutlass.Constexpr[Type[cutlass.Numeric]],
    row_limit: Optional[cute.Tensor],  # int32 [1]: fold the rows [0, row_limit) of every batch only (a packed THD chain's live
    # total cu_k[B] / cu_q[B], read on device); None = every row of the output's extent.  The rows past the limit hold partials
    # no kernel wrote (per-sequence clipped stores), so they must reach neither the output nor the amax.
    cta,  # this CTA's index INTO THIS OPERAND SET (the pair kernel rebases set B's)
    n_ctas: cutlass.Constexpr[int],  # the set's persistent CTAs (``fold_quant_ctas`` / ``fold_quant_pair_ctas``)
    n_items: cutlass.Constexpr[int],  # the set's work items (``fold_quant_items``)
    out_meta: Optional[cute.Tensor] = None,  # THD metadata (cu_k at 2B+1): with ``out_origins``, the packed kv row's sequence
    out_origins: Optional[cute.Tensor] = None,  # Int64 [9, B] physical origins; the output row is origin[seq] + (row - cu_k[seq])
    out_origin_row: cutlass.Constexpr[int] = -1,
):
    """ONE operand set, CTA ``cta`` of ``n_ctas``: the items ``cta, cta + n_ctas, ...`` of ``n_items``, each ``FOLD_QUANT_THREADS``
    threads x ``VEC`` contiguous output elements, one aligned 16-byte load per partial per thread -- the body of
    :func:`fold_quant_kernel`, shared with the pair kernel.

    Per element ``acc = sum_g ws[b, s, h * group + g, :]`` in fp32, FIXED order (deterministic, like ``dkv_reduce``);
    ``true = acc * descale``; ``out = (true * scale).to(out_dtype)``; ``amax = max |true|`` as a per-thread running max over the
    CTA's items, a warp butterfly, the warp maxima through SMEM and ONE int32-bit-pattern ``atomicMax`` per CTA (the values are
    non-negative fp32, so the integer order is the float order; a zero maximum is skipped -- the caller zeroed the slot).  The
    partials are read in the WORKSPACE'S dtype: fp32 under GQA on the fp8 row (``.to(Float32)`` is the identity, so the group is
    summed from unrounded values and the gradient is rounded ONCE, here), bf16 at MHA and on the bf16-dS twin.  The output's
    extent bounds the walk, so a padded ``ws`` (rows past ``S_OUT``) is never read.  ``row_limit`` (None = the extent) bounds it
    further on device, the ``dkv_reduce_kernel`` pattern: a vector whose row is at or past the limit exits before its first load,
    so it contributes 0 to the amax and leaves the output row untouched (sdpa-invariants s5: an amax folds the live region only
    -- a 0xFF-poisoned unwritten partial is NaN, and NaN wins an integer-ordered atomicMax).  Every thread reaches the CTA
    barrier of the amax reduce: the item count is CTA-uniform and the row guard sits inside the loop.
    """
    tidx, _, _ = cute.arch.thread_idx()
    THREADS = FOLD_QUANT_THREADS
    WARPS = THREADS // 32
    VEC = fold_quant_vec(ws.element_type)
    B = out.shape[0]
    S_OUT = out.shape[1]
    H_OUT = out.shape[2]
    S_WS = ws.shape[1]
    H_WS = ws.shape[2]
    TOTAL = B * S_OUT * H_OUT * D
    ws_ptr = ws.iterator.raw_ptr()
    out_ptr = out.iterator.raw_ptr()
    # The OUTPUT may be a caller's tensor with a padded token stride (a packed THD gradient: token stride >= H * D, a multiple of 8
    # elements); the partials ``ws`` are always a compact workspace region.  Static strides (a plan fact), decided at trace time as
    # ``dkv_reduce_kernel`` does, so a compact output traces the plain linear store.
    out_batch_stride, out_seq_stride, out_head_stride, _ = out.stride
    out_physical = cutlass.const_expr(out_origins is not None and out_origin_row >= 0)
    out_strided = out_physical or (out_batch_stride, out_seq_stride, out_head_stride) != (S_OUT * H_OUT * D, H_OUT * D, D)
    # The partials span ``group`` x the output: their element offset is promoted to Int64 when the span exceeds Int32 (the
    # output's own offset is the smaller one; ``wide_index``'s rule).
    ws_wide = cutlass.const_expr(ws.shape[0] * S_WS * H_WS * ws.shape[3] > 2**31 - 1)
    dsc = descale.iterator.raw_ptr().load() if cutlass.const_expr(descale is not None) else cutlass.Float32(1.0)
    sc = scale.iterator.raw_ptr().load() if cutlass.const_expr(scale is not None) else cutlass.Float32(1.0)
    limit = _row_limit_value(row_limit) if cutlass.const_expr(row_limit is not None) else cutlass.Int32(0)
    m = cutlass.Float32(0.0)
    # Rule S7: the OUTPUT'S element offset is promoted to Int64 once its own span passes 2^31 elements (at MHA the partials'
    # span IS the output's, so ``ws_wide`` on ``b`` alone leaves ``pos`` wrapping); the Int32 form renders unchanged below it.
    # The THD row-limit guard decodes the vector's row from this same (widened) element index.
    out_wide = cutlass.const_expr(TOTAL > 2**31 - 1)
    n_iters = (cutlass.Int32(n_items) - cta + cutlass.Int32(n_ctas) - 1) // cutlass.Int32(n_ctas)
    if cutlass.const_expr(out_physical):
        # A contiguous run of items per CTA, so a thread's rows advance in order and its cached sequence (start, end, origin
        # shift) is refreshed only at a sequence boundary rather than searched per vector.
        per_cta = (cutlass.Int32(n_items) + cutlass.Int32(n_ctas) - 1) // cutlass.Int32(n_ctas)
        n_iters = cute.math.max(cute.math.min(per_cta, cutlass.Int32(n_items) - cta * per_cta), cutlass.Int32(0))
    seq_start = cutlass.Int64(1)
    seq_end = cutlass.Int64(0)
    seq_shift = cutlass.Int64(0)
    for it in cutlass.range(n_iters):
        item = cta + it * cutlass.Int32(n_ctas)
        if cutlass.const_expr(out_physical):
            item = cta * per_cta + it
        item_tid = item * THREADS + tidx
        pos = (cutlass.Int64(item_tid) if cutlass.const_expr(out_wide) else item_tid) * VEC
        live = pos < TOTAL
        if cutlass.const_expr(row_limit is not None):
            # The vector's row, decoded as below: pos // D = (b * S_OUT + s) * H_OUT + h.
            live = live & (cutlass.Int32(((pos // D) // H_OUT) % S_OUT) < limit)
        if live:
            col = pos % D
            row = pos // D  # (b * S_OUT + s) * H_OUT + h
            h = row % H_OUT
            bs = row // H_OUT
            s = bs % S_OUT
            b = bs // S_OUT
            b_ws = cutlass.Int64(b) if cutlass.const_expr(ws_wide) else b
            ws_base = ((b_ws * S_WS + s) * H_WS + h * group) * D + col
            acc = cutlass.Array(cutlass.Float32, VEC)
            for e in cutlass.range_constexpr(VEC):
                acc[e] = cutlass.Float32(0.0)
            for g in cutlass.range_constexpr(group):
                part = (ws_ptr + ws_base + g * D).load(alignment=FOLD_QUANT_LOAD_BYTES, count=VEC)
                for e in cutlass.range_constexpr(VEC):
                    acc[e] = acc[e] + part[e].to(cutlass.Float32)
            for e in cutlass.range_constexpr(VEC):
                acc[e] = acc[e] * dsc
                m = fmax_f32(m, cute.math.abs(acc[e]))
            vec = cutlass.Vector.from_elements(tuple((acc[e] * sc).to(out_dtype) for e in range(VEC)), out_dtype)
            if cutlass.const_expr(out_strided):
                s_out = cutlass.Int64(s)
                if cutlass.const_expr(out_physical):
                    s64 = cutlass.Int64(s)
                    if (s64 < seq_start) | (s64 >= seq_end):
                        seq_start, seq_end, seq_shift = _thd_physical_span(out_meta, out_origins, out_origin_row, s)
                    s_out = cutlass.Int64(s) + seq_shift
                # Int64 like _reduce_group_vec's strided store: a packed gradient with a padded token stride can push
                # ``s * out_seq_stride`` past 2^31 before the compact index does.
                (out_ptr + cutlass.Int64(b) * out_batch_stride + s_out * out_seq_stride + cutlass.Int64(h) * out_head_stride + col).store(
                    vec, alignment=min(FOLD_QUANT_LOAD_BYTES, VEC * (out_dtype.width // 8))
                )
            else:
                (out_ptr + pos).store(vec, alignment=min(FOLD_QUANT_LOAD_BYTES, VEC * (out_dtype.width // 8)))
    if cutlass.const_expr(amax is not None):
        # Every lane of every warp takes part (the guarded lanes hold 0), then the warp maxima meet in SMEM and lane 0 of warp 0
        # publishes the CTA's maximum once.
        m = warp_abs_max_f32_shfl(m)
        sRed = cutlass.Array(cutlass.Float32, WARPS, alignment=16, space=cutlass.AddressSpace.smem)
        if tidx % 32 == 0:
            sRed.subview(tidx // 32).store(m)
        prims.barrier_cta_sync()
        if tidx == 0:
            mm = sRed.subview(0).load()
            for w in cutlass.range_constexpr(1, WARPS):
                mm = fmax_f32(mm, sRed.subview(w).load())
            if mm > cutlass.Float32(0.0):
                atomic_max_f32_bits(amax, mm)


@cute.kernel
def fold_quant_kernel(
    ws: cute.Tensor,
    out: cute.Tensor,
    descale: Optional[cute.Tensor],
    scale: Optional[cute.Tensor],
    amax: Optional[cute.Tensor],
    D: cutlass.Constexpr[int],
    group: cutlass.Constexpr[int],
    out_dtype: cutlass.Constexpr[Type[cutlass.Numeric]],
    row_limit: Optional[cute.Tensor],
    n_ctas: cutlass.Constexpr[int],
    n_items: cutlass.Constexpr[int],
    out_meta: Optional[cute.Tensor] = None,
    out_origins: Optional[cute.Tensor] = None,
    out_origin_row: cutlass.Constexpr[int] = -1,
):
    """ONE operand set: :func:`_fold_quant_set` on every CTA (the dV fold at MHA; the twin's dQ fold)."""
    bidx, _, _ = cute.arch.block_idx()
    _fold_quant_set(ws, out, descale, scale, amax, D, group, out_dtype, row_limit, bidx, n_ctas, n_items, out_meta, out_origins, out_origin_row)


fold_quant_kernel.set_name_prefix("cudnn", remove_cutlass_symbol=True)


@cute.kernel
def fold_quant_pair_kernel(
    ws_a: cute.Tensor,
    out_a: cute.Tensor,
    descale_a: Optional[cute.Tensor],
    scale_a: Optional[cute.Tensor],
    amax_a: Optional[cute.Tensor],
    ws_b: cute.Tensor,
    out_b: cute.Tensor,
    descale_b: Optional[cute.Tensor],
    scale_b: Optional[cute.Tensor],
    amax_b: Optional[cute.Tensor],
    D: cutlass.Constexpr[int],
    group: cutlass.Constexpr[int],
    out_dtype: cutlass.Constexpr[Type[cutlass.Numeric]],
    row_limit: Optional[cute.Tensor],
    n_ctas_a: cutlass.Constexpr[int],
    n_items_a: cutlass.Constexpr[int],
    n_ctas_b: cutlass.Constexpr[int],
    n_items_b: cutlass.Constexpr[int],
    D_b: cutlass.Constexpr[int] = 0,
    out_meta: Optional[cute.Tensor] = None,
    out_origins: Optional[cute.Tensor] = None,
    out_origin_row_a: cutlass.Constexpr[int] = -1,
    out_origin_row_b: cutlass.Constexpr[int] = -1,
):
    """TWO operand sets in ONE launch -- the fp8 row's dV and dK folds, which used to be two back-to-back launches of
    :func:`fold_quant_kernel`: CTAs ``[0, n_ctas_a)`` walk set A (dV), the rest set B (dK) with their index rebased.  The dispatch
    is CTA-uniform (every warp of a CTA takes the same arm, so the amax butterfly and the CTA barrier stay complete) and both arms
    are the single-set body, so the gradients and both amax values are bitwise what the two launches produced.  The sets share the
    group, the output dtype and the row limit (both are kv-row tensors of one chain); each has its own descale / scale / amax."""
    bidx, _, _ = cute.arch.block_idx()
    if bidx < n_ctas_a:
        _fold_quant_set(
            ws_a, out_a, descale_a, scale_a, amax_a, D, group, out_dtype, row_limit, bidx, n_ctas_a, n_items_a, out_meta, out_origins, out_origin_row_a
        )
    else:
        _fold_quant_set(
            ws_b,
            out_b,
            descale_b,
            scale_b,
            amax_b,
            D if cutlass.const_expr(D_b == 0) else D_b,
            group,
            out_dtype,
            row_limit,
            bidx - n_ctas_a,
            n_ctas_b,
            n_items_b,
            out_meta,
            out_origins,
            out_origin_row_b,
        )


fold_quant_pair_kernel.set_name_prefix("cudnn", remove_cutlass_symbol=True)


@cute.jit
def fold_quant_host(
    ws: cute.Tensor,
    out: cute.Tensor,
    descale: Optional[cute.Tensor],
    scale: Optional[cute.Tensor],
    amax: Optional[cute.Tensor],
    D: cutlass.Constexpr[int],
    group: cutlass.Constexpr[int],
    out_dtype: cutlass.Constexpr[Type[cutlass.Numeric]],
    sm_count: cutlass.Constexpr[int],
    stream: cuda_driver.CUstream,
    row_limit: Optional[cute.Tensor] = None,
    out_meta: Optional[cute.Tensor] = None,
    out_origins: Optional[cute.Tensor] = None,
    out_origin_row: cutlass.Constexpr[int] = -1,
):
    """Launch :func:`fold_quant_kernel` over the output's extent: ``fold_quant_ctas(items, sm_count)`` persistent CTAs of
    ``FOLD_QUANT_THREADS`` threads (``sm_count`` = the device's multiprocessors, a plan fact; a trace-time Constexpr, so it sits
    with the other Constexpr parameters ahead of ``stream`` -- both fold hosts are internal to the chain's prepared hosts, whose
    calls all carry it).  ``row_limit`` (appended, default None = dense) is an int32 ``[1]`` device word bounding the rows folded
    per batch -- a packed THD chain's live token total (``cu_k[B]`` for dV / dK, ``cu_q[B]`` for the bf16-dS twin's dQ): the grid
    stays sized on the capacity (a rebind with new lengths needs no host work) and the vectors past the limit exit before their
    first load.  ``out_meta`` / ``out_origins`` / ``out_origin_row`` (appended, default off) store each packed row at the output
    port's physical origin (a THD gradient bound with ragged offsets); ``row_limit`` must then be set."""
    items = fold_quant_items(out.shape, D, fold_quant_vec(ws.element_type))
    ctas = fold_quant_ctas(items, sm_count)
    fold_quant_kernel(ws, out, descale, scale, amax, D, group, out_dtype, row_limit, ctas, items, out_meta, out_origins, out_origin_row).launch(
        grid=(ctas, 1, 1),
        block=(FOLD_QUANT_THREADS, 1, 1),
        stream=stream,
    )


@cute.jit
def fold_quant_pair_host(
    ws_a: cute.Tensor,
    out_a: cute.Tensor,
    descale_a: Optional[cute.Tensor],
    scale_a: Optional[cute.Tensor],
    amax_a: Optional[cute.Tensor],
    ws_b: cute.Tensor,
    out_b: cute.Tensor,
    descale_b: Optional[cute.Tensor],
    scale_b: Optional[cute.Tensor],
    amax_b: Optional[cute.Tensor],
    D: cutlass.Constexpr[int],
    group: cutlass.Constexpr[int],
    out_dtype: cutlass.Constexpr[Type[cutlass.Numeric]],
    sm_count: cutlass.Constexpr[int],
    stream: cuda_driver.CUstream,
    row_limit: Optional[cute.Tensor] = None,
    D_b: cutlass.Constexpr[int] = 0,
    out_meta: Optional[cute.Tensor] = None,
    out_origins: Optional[cute.Tensor] = None,
    out_origin_row_a: cutlass.Constexpr[int] = -1,
    out_origin_row_b: cutlass.Constexpr[int] = -1,
):
    """Launch :func:`fold_quant_pair_kernel`: set A's persistent CTAs then set B's, one grid (``fold_quant_pair_ctas``: the
    device's cap split in proportion to the sets' items -- the fp8 row's dV + dK folds; the same ``row_limit`` bounds both -- a
    packed THD chain's live kv total). ``D_b`` appends an independent second width; zero retains the first width."""
    items_a = fold_quant_items(out_a.shape, D, fold_quant_vec(ws_a.element_type))
    second_dim = D if cutlass.const_expr(D_b == 0) else D_b
    items_b = fold_quant_items(out_b.shape, second_dim, fold_quant_vec(ws_b.element_type))
    ctas_a, ctas_b = fold_quant_pair_ctas(items_a, items_b, sm_count)
    fold_quant_pair_kernel(
        ws_a,
        out_a,
        descale_a,
        scale_a,
        amax_a,
        ws_b,
        out_b,
        descale_b,
        scale_b,
        amax_b,
        D,
        group,
        out_dtype,
        row_limit,
        ctas_a,
        items_a,
        ctas_b,
        items_b,
        second_dim,
        out_meta,
        out_origins,
        out_origin_row_a,
        out_origin_row_b,
    ).launch(
        grid=(ctas_a + ctas_b, 1, 1),
        block=(FOLD_QUANT_THREADS, 1, 1),
        stream=stream,
    )


@cute.kernel
def dsink_kernel(
    lse: cute.Tensor,  # [B, H_Q, S_Q] fp32 (natural log, sink folded in by the forward pass)
    delta: cute.Tensor,  # [B, H_Q, S_Q_r128] fp32 (dot_do_o output)
    sink: cute.Tensor,  # [H_Q] fp32 sink logits
    dsink: cute.Tensor,  # [H_Q] fp32 out
    seq_q_lens: Optional[cute.Tensor],  # [B] int32; None unless seq_q_lens_present
    use_pdl: cutlass.Constexpr[bool],
):
    """dsink[h] = -sum_{b,q} exp(sink[h] - lse[b,h,q]) * delta[b,h,q].

    One warp per query head, fixed reduction order -> bitwise deterministic."""
    if cutlass.const_expr(use_pdl):
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()
    head, _, _ = cute.arch.block_idx()
    tidx, _, _ = cute.arch.thread_idx()
    B = lse.shape[0]
    H_Q = lse.shape[1]
    S_Q = lse.shape[2]
    S_Q_R = delta.shape[2]
    lse_batch_stride, lse_head_stride, lse_seq_stride = lse.stride
    lse_ptr = lse.iterator.raw_ptr()
    delta_ptr = delta.iterator.raw_ptr()
    s_val = (sink.iterator.raw_ptr() + head).load()
    inf = cutlass.Float32(float("inf"))
    acc = cutlass.Float32(0.0)
    batch = cutlass.Int32(0)
    while batch < B:
        lse_base = wide_index(batch, lse) * lse_batch_stride + wide_index(head, lse) * lse_head_stride
        delta_base = (batch * H_Q + head) * S_Q_R
        q_bound = S_Q
        if cutlass.const_expr(seq_q_lens is not None):
            q_bound = cute.math.max(cutlass.Int32(0), cute.math.min(seq_q_lens[batch], cutlass.Int32(S_Q)))
        q = cutlass.Int32(tidx)
        while q < q_bound:
            lv = (lse_ptr + lse_base + wide_index(q, lse) * lse_seq_stride).load()
            # Padded / trimmed rows carry LSE = -inf: skip them (exp(sink - lse) overflows and inf * 0 = NaN).
            if lv > -inf and lv < inf:
                dd = (delta_ptr + delta_base + q).load()
                acc = acc + cute.math.exp2((s_val - lv) * cutlass.Float32(_LOG2E), fastmath=True) * dd
            q = q + 32
        batch = batch + 1
    for sh in cutlass.range_constexpr(5):
        acc = acc + prims.shfl_sync(
            thread_mask=0xFFFFFFFF,
            val=acc,
            offset=1 << (4 - sh),
            mask_and_clamp=0x1F,
            kind=prims.Shfl.BFLY,
        )
    if tidx == 0:
        (dsink.iterator.raw_ptr() + head).store(-acc)


dsink_kernel.set_name_prefix("cudnn", remove_cutlass_symbol=True)


@cute.jit
def dsink_host(
    lse: cute.Tensor,
    delta: cute.Tensor,
    sink: cute.Tensor,
    dsink: cute.Tensor,
    seq_q_lens: Optional[cute.Tensor],
    use_pdl: cutlass.Constexpr[bool],
    stream: cuda_driver.CUstream,
):
    dsink_kernel(lse, delta, sink, dsink, seq_q_lens, use_pdl).launch(
        grid=(lse.shape[1], 1, 1),
        block=(32, 1, 1),
        stream=stream,
        use_pdl=use_pdl,
    )
