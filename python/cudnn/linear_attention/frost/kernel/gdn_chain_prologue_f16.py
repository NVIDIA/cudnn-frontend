# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Chunked Gated Delta Net (GDN / GDP) piece-chain prologue for SM100 / SM103 / SM107 (Cutlass primitives): the one launch that
builds every table the chain's kernels read, so each consumer keeps its body and skips its own prologue.

Phases (one block owns the piece table and builds the work-item tables followed by the descriptor arrays):
  piece table        : the flat piece slots of every sequence from cu_seqlens
  work-item tables   : the LPT order of the main and summary work-item tables, the scheduler rings, the
                       checkpoint-seeded series items where the backward reads a coarse series, the T pass row table
  descriptor arrays  : the per-piece TMA descriptor arrays of every chain kernel, the T pass's K / tinv included

The bprop summary's q and dO arrays address the compact token timeline (summary_q_step > 1 reads the phase rows of an
expanded q buffer).

Warp assignments (descriptor phase, one warp per array):
  warp  0       : T pass K / tinv
  warps 1-2     : fused summary K / V
  warps 3-4     : recompute H K / V
  warps 5-6     : recompute M K / V (both from k)
  warps 7-9     : series recompute K / V / series out
  warps 10-14   : prefill Q / K / V / O / checkpoints out
  warps 15-17   : bprop summary Q / K / dO
  warps 18-25   : bprop Q / K / V / dO / series in / dQ / dK / dV
  warp  26      : T pass row table (one entry per valid chunk row)
  (every consumer's tinv array rides its K warp; the block has no warp to spare)
"""

from typing import Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.experimental.cuda.tensor_map as tma
import cutlass.experimental.primitives as nvvm

from cudnn.frost.tile_dsl.barrier import wait_on_dependent_grids

from ..common.piece_chain import CHAIN_MIN_PIECES, piece_table_body, split_views
from ..common.thd import expanded_view
from ..common.split_k import ORDER_CAPACITY, ORDER_ELEMENTS, ORDER_THREADS, expanded_cu_seqlen, gen_interval_items, order_body
from . import gdn_bprop_f16, gdn_bprop_summary_f16, gdn_prefill_f16, gdn_recompute_f16, gdn_summary_f16, gdn_tinv_f16, gdp_bprop_v64_f16
from cudnn.frost.pdl import graph_pdl_default

USE_PDL = graph_pdl_default()


@cute.kernel
def frost_gdn_chain_prologue(
    pieces: cutlass.Int32,
    unit_chunks: cutlass.Constexpr[int],
    b_t: cutlass.Constexpr[int],
    expand_num: cutlass.Constexpr[int],
    length_rule: cutlass.Constexpr[bool],
    num_ctas: cutlass.Constexpr[int],
    heads_out: cutlass.Int32,
    compact_qdo: cutlass.Constexpr[bool],
    summary_q_step: cutlass.Constexpr[int],
    base_q: cutlass.GridConstant[tma.TensorMap],
    base_k: cutlass.GridConstant[tma.TensorMap],
    base_v: cutlass.GridConstant[tma.TensorMap],
    base_vk: cutlass.GridConstant[tma.TensorMap],
    base_o: cutlass.GridConstant[tma.TensorMap],
    base_do: cutlass.GridConstant[tma.TensorMap],
    base_checkpoint: cutlass.GridConstant[tma.TensorMap],
    base_dq: cutlass.GridConstant[tma.TensorMap],
    base_dk: cutlass.GridConstant[tma.TensorMap],
    base_dv: cutlass.GridConstant[tma.TensorMap],
    base_summary_q: cutlass.GridConstant[tma.TensorMap],
    base_summary_do: cutlass.GridConstant[tma.TensorMap],
    base_tinv: cutlass.GridConstant[tma.TensorMap],
    num_seqs: cutlass.Int32,
    series_span_chunks: cutlass.Int32,
    checkpoint_every_n: cutlass.Int32,
    cu_seqlens: cute.Tensor,
    cu_pieces: cute.Tensor,
    main_rows: cute.Tensor,
    summary_rows: cute.Tensor,
    main_count: cute.Tensor,
    summary_count: cute.Tensor,
    work_items: cute.Tensor,
    work_items_summary: Optional[cute.Tensor],
    scheduler: cute.Tensor,
    series_items: Optional[cute.Tensor],
    series_count: Optional[cute.Tensor],
    tinv_words: Optional[cute.Tensor],
    tinv_rows: Optional[cute.Tensor],
    tinv_row_count: Optional[cute.Tensor],
    summary_words: Optional[cute.Tensor],
    recompute_h_words: Optional[cute.Tensor],
    recompute_m_words: Optional[cute.Tensor],
    series_words: Optional[cute.Tensor],
    prefill_words: Optional[cute.Tensor],
    bprop_summary_words: Optional[cute.Tensor],
    bprop_words: Optional[cute.Tensor],
    q: Optional[cute.Tensor],
    k: cute.Tensor,
    v: Optional[cute.Tensor],
    o: Optional[cute.Tensor],
    do_: Optional[cute.Tensor],
    checkpoints: Optional[cute.Tensor],
    dq: Optional[cute.Tensor],
    dk: Optional[cute.Tensor],
    dv: Optional[cute.Tensor],
    summary_q: Optional[cute.Tensor],
    summary_do: Optional[cute.Tensor],
    tinv: Optional[cute.Tensor],
    k_slots: cutlass.Constexpr[int] = 1,
    v_slots: cutlass.Constexpr[int] = 1,
    checkpoint_after_block: cutlass.Constexpr[bool] = False,
    tail: cutlass.Constexpr[bool] = False,
    first_head_lo: cutlass.Int32 = 0,
    cu_full: Optional[cute.Tensor] = None,
    batch_base: cutlass.Int32 = 0,
    seed_every_n: cutlass.Int32 = 0,
    seed_row_base: Optional[cute.Tensor] = None,
    tail_enable: Optional[cute.Tensor] = None,
    m_count: Optional[cute.Tensor] = None,
    summary_skip: cutlass.Constexpr[int] = 0,
    anchored: cutlass.Constexpr[bool] = False,
    positions: Optional[cute.Tensor] = None,
    seq_plan: Optional[cute.Tensor] = None,
    place: Optional[cute.Tensor] = None,
    split_tables: Optional[cute.Tensor] = None,
    work_items_first: Optional[cute.Tensor] = None,
    seed_indices: Optional[cute.Tensor] = None,
    first_stores: cutlass.Constexpr[bool] = True,
    apart_end: cutlass.Constexpr[int] = 0,
) -> None:
    if cutlass.const_expr(USE_PDL):
        wait_on_dependent_grids()
    tidx = cutlass.Int32(cute.arch.thread_idx()[0])
    widx = tidx // cutlass.Int32(32)
    n_heads_out = cutlass.Int32(heads_out)
    head_floor = None
    if cutlass.const_expr(tail):
        head_floor = first_head_lo

    enabled = True
    if cutlass.const_expr(tail_enable is not None):
        enabled = cutlass.Int32(tail_enable[0]) != cutlass.Int32(0)
    first_rows = None
    rest_rows = None
    first_x = None
    first_count = None
    slot_seeds = None
    chain_seqs = None
    if cutlass.const_expr(split_tables is not None):
        first_rows, rest_rows, first_x, first_count, slot_seeds, chain_seqs = split_views(
            split_tables, num_seqs, cutlass.Int32(cu_pieces.shape[0]) - cutlass.Int32(1)
        )
    if enabled:
        # ---- piece table -----------------------------------------------------------------
        piece_table_body(
            ORDER_THREADS,
            pieces,
            unit_chunks,
            b_t,
            expand_num,
            length_rule,
            heads_out,
            tidx,
            num_seqs,
            cu_seqlens,
            cu_pieces,
            main_rows,
            summary_rows,
            summary_skip,
            CHAIN_MIN_PIECES if cutlass.const_expr(tail and length_rule) else 2,
            anchored,
            positions,
            seq_plan,
            place,
            first_rows,
            rest_rows,
            slot_seeds,
            first_x,
            chain_seqs,
            seed_indices,
            cutlass.Int32(k.shape[0]) * cutlass.Int32(k_slots) // cutlass.Int32(expand_num) if cutlass.const_expr(anchored and place is None) else None,
        )
        if tidx == cutlass.Int32(0):
            main_count[0] = cutlass.Int32(main_rows[num_seqs]) - first_head_lo * (cutlass.Int32(main_rows[1]) // n_heads_out)
            if cutlass.const_expr(split_tables is not None):
                first_count[0] = cutlass.Int32(first_rows[num_seqs])
                if cutlass.const_expr(place is None):
                    main_count[0] = cutlass.Int32(rest_rows[num_seqs])
            summary_count[0] = cutlass.Int32(summary_rows[num_seqs]) - first_head_lo * (cutlass.Int32(summary_rows[1]) // n_heads_out)
        nvvm.barrier_cta_sync()
        if cutlass.const_expr(m_count is not None):
            # ---- M item count ------------------------------------------------------------
            sMiddle = cutlass.Array(cutlass.Int32, 1, space=cutlass.AddressSpace.smem, alignment=4)
            if tidx == cutlass.Int32(0):
                sMiddle[0] = cutlass.Int32(0)
            nvvm.barrier_cta_sync()
            middle_b = tidx
            while middle_b < num_seqs:
                if cutlass.Int32(main_rows[middle_b + 1]) - cutlass.Int32(main_rows[middle_b]) > cutlass.Int32(2) * n_heads_out:
                    sMiddle[0] = cutlass.Int32(1)
                middle_b = middle_b + cutlass.Int32(ORDER_THREADS)
            nvvm.barrier_cta_sync()
            if tidx == cutlass.Int32(0):
                m_count[0] = cutlass.Int32(summary_count[0]) if sMiddle[0] != cutlass.Int32(0) else cutlass.Int32(0)
            nvvm.barrier_cta_sync()
        n_pieces = cutlass.Int32(cu_pieces.shape[0]) - cutlass.Int32(1)
        n_items = n_heads_out * n_pieces
        if cutlass.const_expr(tail and seed_row_base is not None):
            if tidx == cutlass.Int32(0):
                seed_rows = cutlass.Int32(0)
                seed_b = cutlass.Int32(0)
                while seed_b < batch_base:
                    seed_len = expanded_cu_seqlen(expand_num, cu_full, seed_b + 1) - expanded_cu_seqlen(expand_num, cu_full, seed_b)
                    seed_rows = seed_rows + (seed_len + seed_every_n - cutlass.Int32(1)) // seed_every_n
                    seed_b = seed_b + cutlass.Int32(1)
                seed_row_base[0] = seed_rows

        # ---- work-item tables --------------------------------------------------------
        sKey = cutlass.Array(cutlass.Int32, ORDER_CAPACITY, space=cutlass.AddressSpace.smem, alignment=16)
        sIdx = cutlass.Array(cutlass.Int32, ORDER_CAPACITY, space=cutlass.AddressSpace.smem, alignment=16)
        sSpread = cutlass.Array(cutlass.Int32, 2, space=cutlass.AddressSpace.smem, alignment=8)
        order_body(
            False,
            b_t,
            ORDER_THREADS,
            ORDER_ELEMENTS,
            tidx,
            n_heads_out,
            n_items,
            cu_pieces,
            None,
            main_count,
            work_items,
            scheduler,
            sKey,
            sIdx,
            sSpread,
            num_ctas=num_ctas,
            expand_num=expand_num,
            chain=True,
            mRowBase=main_rows if cutlass.const_expr(split_tables is None or place is not None) else rest_rows,
            mSlotRows=None if cutlass.const_expr(split_tables is None or place is not None) else main_rows,
            first_head_lo=head_floor,
            first_slot=0 if cutlass.const_expr(split_tables is None or place is not None) else 1,
            mSeqPlan=seq_plan if cutlass.const_expr(place is not None and split_tables is not None) else None,
            table_slot=5 if cutlass.const_expr(place is not None and split_tables is not None) else 0,
            apart_end=apart_end,
        )
        if cutlass.const_expr(split_tables is not None):
            nvvm.barrier_cta_sync()
            order_body(
                False,
                b_t,
                ORDER_THREADS,
                ORDER_ELEMENTS,
                tidx,
                n_heads_out,
                n_items,
                cu_pieces,
                None,
                first_count,
                work_items_first,
                None,
                sKey,
                sIdx,
                sSpread,
                num_ctas=num_ctas,
                expand_num=expand_num,
                chain=True,
                mRowBase=first_rows,
                mSlotRows=main_rows,
                first_head_lo=head_floor,
                mSeqPlan=seq_plan if cutlass.const_expr(place is not None) else None,
                table_slot=6 if cutlass.const_expr(place is not None) else 0 if cutlass.const_expr(first_stores) else 3,
                apart_end=apart_end,
            )
        if cutlass.const_expr(work_items_summary is not None):
            nvvm.barrier_cta_sync()
            order_body(
                False,
                b_t,
                ORDER_THREADS,
                ORDER_ELEMENTS,
                tidx,
                n_heads_out,
                n_items,
                cu_pieces,
                None,
                summary_count,
                work_items_summary,
                None,
                sKey,
                sIdx,
                sSpread,
                num_ctas=num_ctas,
                expand_num=expand_num,
                chain=True,
                mRowBase=summary_rows,
                mSlotRows=main_rows,
                first_head_lo=head_floor,
                first_slot=int(summary_skip < 0 or summary_skip == 2),
                mSeqPlan=seq_plan if cutlass.const_expr(place is not None and split_tables is not None) else None,
                table_slot=((4 if split_tables is not None else 2) if place is not None else 1) if anchored else 0,
                apart_end=apart_end,
            )
        if cutlass.const_expr(series_items is not None):
            gen_interval_items(
                b_t,
                ORDER_THREADS,
                tidx,
                n_heads_out,
                n_items,
                series_span_chunks,
                cu_pieces,
                series_count,
                series_items,
                None,
                expand_num,
                first_head_lo=head_floor,
                first_head_slots=cutlass.Int32(main_rows[1]) // n_heads_out if cutlass.const_expr(tail) else None,
            )
        # ---- descriptor arrays -------------------------------------------------------
        piece_seq = None
        if cutlass.const_expr(tail and tinv_rows is None):
            piece_seq = cutlass.Array(cutlass.Int32, ORDER_CAPACITY, space=cutlass.AddressSpace.smem, alignment=16)
            seq_starts = cutlass.make_array_view(cu_full)
            for p in cutlass.range(tidx, n_pieces, ORDER_THREADS, unroll=1):
                seq_lo = cutlass.Int32(0)
                seq_hi = cutlass.Int32(cu_full.shape[0]) - cutlass.Int32(1)
                while seq_lo + cutlass.Int32(1) < seq_hi:
                    seq_mid = (seq_lo + seq_hi) // cutlass.Int32(2)
                    below = cutlass.Int32(seq_starts[seq_mid]) <= cutlass.Int32(cu_pieces[p])
                    seq_lo = seq_mid if below else seq_lo
                    seq_hi = seq_hi if below else seq_mid
                piece_seq[p] = seq_lo
            nvvm.barrier_cta_sync()
        checkpoint_row_base = None
        if cutlass.const_expr(tail and checkpoints is not None):
            checkpoint_row_base = cutlass.Int32(0)
            seq_b = cutlass.Int32(0)
            while seq_b < batch_base:
                seq_len = expanded_cu_seqlen(expand_num, cu_full, seq_b + 1) - expanded_cu_seqlen(expand_num, cu_full, seq_b)
                if cutlass.const_expr(checkpoint_after_block):
                    checkpoint_row_base = checkpoint_row_base + seq_len // checkpoint_every_n
                else:
                    checkpoint_row_base = checkpoint_row_base + (seq_len + checkpoint_every_n - cutlass.Int32(1)) // checkpoint_every_n
                seq_b = seq_b + cutlass.Int32(1)
        if cutlass.const_expr(tinv_words is not None):
            gdn_tinv_f16.build_descs_body(widx, base_k, base_tinv, tinv_words, cu_pieces, k, tinv, n_pieces, b_t, expand_num, k_slots=k_slots, place=place)
        if cutlass.const_expr(tinv_rows is not None):
            if widx == 26:
                gdn_tinv_f16.emit_tinv_rows(b_t, expand_num, cu_pieces, tinv_rows, tinv_row_count, tidx % cutlass.Int32(32))
        if cutlass.const_expr(summary_words is not None):
            gdn_summary_f16.build_descs_body(
                widx - cutlass.Int32(1),
                base_k,
                base_v,
                base_tinv,
                summary_words,
                cu_pieces,
                k,
                v,
                tinv,
                n_pieces,
                b_t,
                expand_num,
                k_slots=k_slots,
                v_slots=v_slots,
                piece_seq=piece_seq,
                place=place,
            )
        if cutlass.const_expr(recompute_h_words is not None):
            gdn_recompute_f16.build_descs_body(
                widx - cutlass.Int32(3),
                base_k,
                base_v,
                base_k,
                base_tinv,
                recompute_h_words,
                cu_pieces,
                k,
                v,
                None,
                tinv,
                n_pieces,
                cutlass.Int32(0),
                b_t,
                expand_num,
                k_slots=k_slots,
                v_slots=v_slots,
                piece_seq=piece_seq,
            )
        if cutlass.const_expr(recompute_m_words is not None):
            gdn_recompute_f16.build_descs_body(
                widx - cutlass.Int32(5),
                base_k,
                base_vk,
                base_k,
                base_tinv,
                recompute_m_words,
                cu_pieces,
                k,
                k,
                None,
                tinv,
                n_pieces,
                cutlass.Int32(0),
                b_t,
                expand_num,
                k_slots=k_slots,
                v_slots=k_slots,
                piece_seq=piece_seq,
            )
        if cutlass.const_expr(series_words is not None):
            gdn_recompute_f16.build_descs_body(
                widx - cutlass.Int32(7),
                base_k,
                base_v,
                base_checkpoint,
                base_tinv,
                series_words,
                cu_pieces,
                k,
                v,
                checkpoints,
                tinv,
                n_pieces,
                checkpoint_every_n,
                b_t,
                expand_num,
                k_slots=k_slots,
                v_slots=v_slots,
                checkpoint_row_base=checkpoint_row_base,
                piece_seq=piece_seq,
            )
        if cutlass.const_expr(prefill_words is not None):
            gdn_prefill_f16.build_descs_body(
                widx - cutlass.Int32(10),
                base_q,
                base_k,
                base_v,
                base_o,
                base_checkpoint,
                base_tinv,
                prefill_words,
                cu_pieces,
                q,
                k,
                v,
                o,
                checkpoints,
                tinv,
                n_pieces,
                checkpoint_every_n,
                b_t,
                expand_num,
                k_slots=k_slots,
                v_slots=v_slots,
                checkpoint_after_block=checkpoint_after_block,
                checkpoint_row_base=checkpoint_row_base,
                place=place,
            )
        if cutlass.const_expr(bprop_summary_words is not None):
            gdn_bprop_summary_f16.build_descs_body(
                widx - cutlass.Int32(15),
                base_summary_q,
                base_k,
                base_summary_do,
                base_tinv,
                bprop_summary_words,
                cu_pieces,
                summary_q,
                k,
                summary_do,
                tinv,
                n_pieces,
                b_t,
                expand_num,
                summary_q_step,
                k_slots=k_slots,
                piece_seq=piece_seq,
            )
        if cutlass.const_expr(bprop_words is not None):
            if cutlass.const_expr(compact_qdo):
                gdp_bprop_v64_f16.build_descs_body(
                    widx - cutlass.Int32(18),
                    base_q,
                    base_k,
                    base_v,
                    base_do,
                    base_checkpoint,
                    base_dq,
                    base_dk,
                    base_dv,
                    base_tinv,
                    bprop_words,
                    cu_pieces,
                    q,
                    k,
                    v,
                    do_,
                    checkpoints,
                    dq,
                    dk,
                    dv,
                    tinv,
                    n_pieces,
                    checkpoint_every_n,
                    expand_num,
                    k_slots=k_slots,
                    v_slots=v_slots,
                    checkpoint_row_base=checkpoint_row_base,
                    piece_seq=piece_seq,
                )
            else:
                gdn_bprop_f16.build_descs_body(
                    widx - cutlass.Int32(18),
                    base_q,
                    base_k,
                    base_v,
                    base_do,
                    base_checkpoint,
                    base_dq,
                    base_dk,
                    base_dv,
                    base_tinv,
                    bprop_words,
                    cu_pieces,
                    q,
                    k,
                    v,
                    do_,
                    checkpoints,
                    dq,
                    dk,
                    dv,
                    tinv,
                    n_pieces,
                    checkpoint_every_n,
                    b_t,
                    expand_num,
                    k_slots=k_slots,
                    v_slots=v_slots,
                    checkpoint_row_base=checkpoint_row_base,
                    piece_seq=piece_seq,
                )
    else:
        if tidx == cutlass.Int32(0):
            main_count[0] = cutlass.Int32(0)
            summary_count[0] = cutlass.Int32(0)
            if cutlass.const_expr(m_count is not None):
                m_count[0] = cutlass.Int32(0)
            if cutlass.const_expr(series_items is not None):
                series_count[0] = cutlass.Int32(0)
            if cutlass.const_expr(tinv_rows is not None):
                tinv_row_count[0] = cutlass.Int32(0)
            if cutlass.const_expr(split_tables is not None):
                first_count[0] = cutlass.Int32(0)
            si = cutlass.Int32(0)
            while si < scheduler.shape[0]:
                scheduler[si] = cutlass.Int32(0)
                si = si + cutlass.Int32(1)


@cute.jit
def chain_prologue(
    pieces: cutlass.Int32,
    unit_chunks: cutlass.Constexpr[int],
    b_t: cutlass.Constexpr[int],
    expand_num: cutlass.Constexpr[int],
    length_rule: cutlass.Constexpr[bool],
    num_ctas: cutlass.Constexpr[int],
    heads_out: cutlass.Int32,
    compact_qdo: cutlass.Constexpr[bool],
    summary_q_step: cutlass.Constexpr[int],
    series_span_chunks: cutlass.Int32,
    checkpoint_every_n: cutlass.Int32,
    cu_seqlens: cute.Tensor,
    cu_pieces: cute.Tensor,
    main_rows: cute.Tensor,
    summary_rows: cute.Tensor,
    main_count: cute.Tensor,
    summary_count: cute.Tensor,
    work_items: cute.Tensor,
    work_items_summary: Optional[cute.Tensor],
    scheduler: cute.Tensor,
    series_items: Optional[cute.Tensor],
    series_count: Optional[cute.Tensor],
    tinv_words: Optional[cute.Tensor],
    tinv_rows: Optional[cute.Tensor],
    tinv_row_count: Optional[cute.Tensor],
    summary_words: Optional[cute.Tensor],
    recompute_h_words: Optional[cute.Tensor],
    recompute_m_words: Optional[cute.Tensor],
    series_words: Optional[cute.Tensor],
    prefill_words: Optional[cute.Tensor],
    bprop_summary_words: Optional[cute.Tensor],
    bprop_words: Optional[cute.Tensor],
    q: Optional[cute.Tensor],
    k: cute.Tensor,
    v: Optional[cute.Tensor],
    o: Optional[cute.Tensor],
    do_: Optional[cute.Tensor],
    checkpoints: Optional[cute.Tensor],
    dq: Optional[cute.Tensor],
    dk: Optional[cute.Tensor],
    dv: Optional[cute.Tensor],
    summary_q: Optional[cute.Tensor],
    summary_do: Optional[cute.Tensor],
    tinv: Optional[cute.Tensor],
    stream: cuda.CUstream,
    k_slots: cutlass.Constexpr[int] = 1,
    v_slots: cutlass.Constexpr[int] = 1,
    checkpoint_after_block: cutlass.Constexpr[bool] = False,
    checkpoint_box_elems: cutlass.Constexpr[int] = 0,
    tail: cutlass.Constexpr[bool] = False,
    first_head_lo=None,
    cu_full=None,
    batch_base=None,
    seed_every_n=None,
    seed_row_base=None,
    tail_enable=None,
    m_count=None,
    summary_skip: cutlass.Constexpr[int] = 0,
    anchored: cutlass.Constexpr[bool] = False,
    positions=None,
    seq_plan=None,
    place=None,
    split_tables=None,
    work_items_first=None,
    seed_indices=None,
    first_stores: cutlass.Constexpr[bool] = True,
    apart_end: cutlass.Constexpr[int] = 0,
) -> None:
    swizzle_128b = tma.TensorMapSwizzle.s128b
    head_floor = cutlass.Int32(0)
    base_seq = cutlass.Int32(0)
    seed_n = cutlass.Int32(0)
    if cutlass.const_expr(tail):
        head_floor = first_head_lo
        base_seq = batch_base
        if cutlass.const_expr(seed_every_n is not None):
            seed_n = seed_every_n
    # K / V (token, slot, head, dim) views, base maps (dim, head, slot, token) with the full-token-run box; recompute reads K as V
    k = expanded_view(k, k_slots, expand_num)
    if cutlass.const_expr(k_slots == 1):
        k_rows = cute.make_tensor(k.iterator, cute.make_layout((k.shape[0], k.shape[2], k.shape[3]), stride=(k.stride[0], k.stride[2], 1)))
        base_k = tma.create_tensor_map_tiled_from_view(
            k_rows, box_dims=(b_t, 1, 128 // (k.element_type.width // 8)), stride_order=(2, 1, 0), swizzle=swizzle_128b
        )
    else:
        k_headed = cute.make_tensor(
            k.iterator, cute.make_layout((k.shape[0], k_slots, k.shape[2], k.shape[3]), stride=(k.stride[0], k.stride[1], k.stride[2], 1))
        )
        base_k = tma.create_tensor_map_tiled_from_view(
            k_headed, box_dims=(b_t // k_slots, k_slots, 1, 128 // (k.element_type.width // 8)), stride_order=(3, 2, 1, 0), swizzle=swizzle_128b
        )
    base_vk = base_k
    base_q = base_k
    base_v = base_k
    base_o = base_k
    base_do = base_k
    base_checkpoint = base_k
    base_dq = base_k
    base_dk = base_k
    base_dv = base_k
    base_summary_q = base_k
    base_summary_do = base_k
    base_tinv = base_k
    if cutlass.const_expr(q is not None):
        q_headed = cute.make_tensor(q.iterator, cute.make_layout((q.shape[0], q.shape[1], q.shape[2]), stride=(q.stride[0], q.stride[1], 1)))
        base_q = tma.create_tensor_map_tiled_from_view(
            q_headed, box_dims=(b_t, 1, 128 // (q.element_type.width // 8)), stride_order=(2, 1, 0), swizzle=swizzle_128b
        )
    if cutlass.const_expr(v is not None):
        v = expanded_view(v, v_slots, expand_num)
        if cutlass.const_expr(v_slots == 1):
            v_rows = cute.make_tensor(v.iterator, cute.make_layout((v.shape[0], v.shape[2], v.shape[3]), stride=(v.stride[0], v.stride[2], 1)))
            base_v = tma.create_tensor_map_tiled_from_view(
                v_rows, box_dims=(b_t, 1, 128 // (v.element_type.width // 8)), stride_order=(2, 1, 0), swizzle=swizzle_128b
            )
        else:
            v_headed = cute.make_tensor(
                v.iterator, cute.make_layout((v.shape[0], v_slots, v.shape[2], v.shape[3]), stride=(v.stride[0], v.stride[1], v.stride[2], 1))
            )
            base_v = tma.create_tensor_map_tiled_from_view(
                v_headed, box_dims=(b_t // v_slots, v_slots, 1, 128 // (v.element_type.width // 8)), stride_order=(3, 2, 1, 0), swizzle=swizzle_128b
            )
    if cutlass.const_expr(o is not None):
        o_headed = cute.make_tensor(o.iterator, cute.make_layout((o.shape[2], o.shape[1], o.shape[0]), stride=(1, o.stride[1], o.stride[0])))
        base_o = tma.create_tensor_map_tiled_from_view(
            o_headed, box_dims=(128 // (o.element_type.width // 8), 1, b_t), stride_order=(0, 1, 2), swizzle=swizzle_128b
        )
    if cutlass.const_expr(do_ is not None):
        do_headed = cute.make_tensor(do_.iterator, cute.make_layout((do_.shape[2], do_.shape[1], do_.shape[0]), stride=(1, do_.stride[1], do_.stride[0])))
        base_do = tma.create_tensor_map_tiled_from_view(
            do_headed, box_dims=(128 // (do_.element_type.width // 8), 1, b_t), stride_order=(0, 1, 2), swizzle=swizzle_128b
        )
    if cutlass.const_expr(checkpoints is not None):
        checkpoint_elem_bytes = checkpoints.element_type.width // 8
        checkpoint_box_width = checkpoint_box_elems
        if cutlass.const_expr(checkpoint_box_elems == 0):
            checkpoint_box_width = 128 // checkpoint_elem_bytes
        if cutlass.const_expr(checkpoint_box_width * checkpoint_elem_bytes == 64):
            checkpoint_swizzle_mode = tma.TensorMapSwizzle.s64b
        else:
            checkpoint_swizzle_mode = swizzle_128b
        checkpoint_view = cute.make_tensor(
            checkpoints.iterator,
            cute.make_layout(
                (checkpoints.shape[3], checkpoints.shape[2], checkpoints.shape[0], checkpoints.shape[1]),
                stride=(checkpoints.stride[3], checkpoints.stride[2], checkpoints.stride[0], checkpoints.stride[1]),
            ),
        )
        base_checkpoint = tma.create_tensor_map_tiled_from_view(
            checkpoint_view,
            box_dims=(checkpoint_box_width, checkpoints.shape[2], 1, 1),
            stride_order=(0, 1, 2, 3),
            swizzle=checkpoint_swizzle_mode,
        )
    if cutlass.const_expr(dq is not None):
        dq_headed = cute.make_tensor(dq.iterator, cute.make_layout((dq.shape[2], dq.shape[1], dq.shape[0]), stride=(1, dq.stride[1], dq.stride[0])))
        base_dq = tma.create_tensor_map_tiled_from_view(
            dq_headed, box_dims=(128 // (dq.element_type.width // 8), 1, b_t), stride_order=(0, 1, 2), swizzle=swizzle_128b
        )
    if cutlass.const_expr(dk is not None):
        dk_headed = cute.make_tensor(dk.iterator, cute.make_layout((dk.shape[2], dk.shape[1], dk.shape[0]), stride=(1, dk.stride[1], dk.stride[0])))
        base_dk = tma.create_tensor_map_tiled_from_view(
            dk_headed, box_dims=(128 // (dk.element_type.width // 8), 1, b_t), stride_order=(0, 1, 2), swizzle=swizzle_128b
        )
    if cutlass.const_expr(dv is not None):
        dv_headed = cute.make_tensor(dv.iterator, cute.make_layout((dv.shape[2], dv.shape[1], dv.shape[0]), stride=(1, dv.stride[1], dv.stride[0])))
        base_dv = tma.create_tensor_map_tiled_from_view(
            dv_headed, box_dims=(128 // (dv.element_type.width // 8), 1, b_t), stride_order=(0, 1, 2), swizzle=swizzle_128b
        )
    if cutlass.const_expr(summary_q is not None):
        if cutlass.const_expr(summary_q_step > 1):
            summary_q_headed = cute.make_tensor(
                summary_q.iterator + cutlass.Int32(summary_q_step - 1) * summary_q.stride[0],
                cute.make_layout(
                    (summary_q.shape[0] // cutlass.Int32(summary_q_step), summary_q.shape[1], summary_q.shape[2]),
                    stride=(summary_q.stride[0] * cutlass.Int32(summary_q_step), summary_q.stride[1], 1),
                ),
            )
        else:
            summary_q_headed = cute.make_tensor(
                summary_q.iterator,
                cute.make_layout((summary_q.shape[0], summary_q.shape[1], summary_q.shape[2]), stride=(summary_q.stride[0], summary_q.stride[1], 1)),
            )
        base_summary_q = tma.create_tensor_map_tiled_from_view(
            summary_q_headed, box_dims=(b_t, 1, 128 // (summary_q.element_type.width // 8)), stride_order=(2, 1, 0), swizzle=swizzle_128b
        )
    if cutlass.const_expr(summary_do is not None):
        summary_do_headed = cute.make_tensor(
            summary_do.iterator,
            cute.make_layout((summary_do.shape[2], summary_do.shape[1], summary_do.shape[0]), stride=(1, summary_do.stride[1], summary_do.stride[0])),
        )
        base_summary_do = tma.create_tensor_map_tiled_from_view(
            summary_do_headed, box_dims=(128 // (summary_do.element_type.width // 8), 1, b_t), stride_order=(0, 1, 2), swizzle=swizzle_128b
        )
    if cutlass.const_expr(tinv is not None):
        tinv_tiles = cute.make_tensor(
            tinv.iterator,
            cute.make_layout((tinv.shape[0], tinv.shape[1], tinv.shape[2], tinv.shape[3]), stride=(tinv.stride[0], tinv.stride[1], tinv.stride[2], 1)),
        )
        base_tinv = tma.create_tensor_map_tiled_from_view(tinv_tiles, box_dims=(1, 1, b_t, b_t), stride_order=(3, 2, 1, 0), swizzle=swizzle_128b)
    frost_gdn_chain_prologue(
        pieces,
        unit_chunks,
        b_t,
        expand_num,
        length_rule,
        num_ctas,
        heads_out,
        compact_qdo,
        summary_q_step,
        base_q,
        base_k,
        base_v,
        base_vk,
        base_o,
        base_do,
        base_checkpoint,
        base_dq,
        base_dk,
        base_dv,
        base_summary_q,
        base_summary_do,
        base_tinv,
        cutlass.Int32(cu_seqlens.shape[0] - 1),
        series_span_chunks,
        checkpoint_every_n,
        cu_seqlens,
        cu_pieces,
        main_rows,
        summary_rows,
        main_count,
        summary_count,
        work_items,
        work_items_summary,
        scheduler,
        series_items,
        series_count,
        tinv_words,
        tinv_rows,
        tinv_row_count,
        summary_words,
        recompute_h_words,
        recompute_m_words,
        series_words,
        prefill_words,
        bprop_summary_words,
        bprop_words,
        q,
        k,
        v,
        o,
        do_,
        checkpoints,
        dq,
        dk,
        dv,
        summary_q,
        summary_do,
        tinv,
        k_slots,
        v_slots,
        checkpoint_after_block,
        tail,
        head_floor,
        cu_full,
        base_seq,
        seed_n,
        seed_row_base,
        tail_enable,
        m_count,
        summary_skip,
        anchored,
        positions,
        seq_plan,
        place,
        split_tables,
        work_items_first,
        seed_indices if cutlass.const_expr(split_tables is not None) else None,
        first_stores,
        apart_end,
    ).launch(grid=(1, 1, 1), block=(ORDER_THREADS, 1, 1), stream=stream, use_pdl=USE_PDL)


frost_gdn_chain_prologue.set_name_prefix("cudnn", remove_cutlass_symbol=False)
