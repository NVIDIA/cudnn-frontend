# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Optimized with ADAPT (https://gitlab-master.nvidia.com/gkwasniewski/adapt)
#
# This kernel is derived from cuDNN, NVIDIA Corporation.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""One compiled launch for the KDA uncut backward: the recompute prologue and the checkpoint-series recompute (unless the
forward's per-chunk series is passed back), the bprop prologue and the bprop, issued from a single host at ``--opt-level
2``, the level of every KDA module and its prologues, so every nested kernel is the standalone one.  Every kernel, its host
and the tensor placeholder each host was compiled with are the standalone modules' own; a buffer two hosts read through
different placeholder types is passed twice (the gate when the bprop reads it as a linear alpha)."""

from typing import Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack

import cutlass.experimental.cuda.tensor_map as tma
from cudnn import cpp_launcher
from cudnn.frost.buffers import DeviceView
from cudnn.frost.compiled_cache import compile_cached
from cudnn.frost.tile_dsl.barrier import wait_on_dependent_grids

from ..common import gate_bwd, head_reduce
from ..common.host import get_dtype
from ..common.piece_chain import chain_rows_per_cta, dtype_name, launch_state_chain
from ..common.split_k import ORDER_CAPACITY, ORDER_ELEMENTS, ORDER_THREADS, gen_interval_items, order_body
from ..common.tail import gate_body
from ..common.state_snapshot import snapshot_states
from . import kda_bprop_f16, kda_bprop_summary_f16, kda_chain_backward_f16, kda_recompute_f16
from cudnn.frost.pdl import graph_pdl_default

USE_PDL = graph_pdl_default()

TAIL_BUFFERS = (
    "cu_pieces",
    "cu_pieces_main",
    "main_rows",
    "summary_rows",
    "main_count",
    "summary_count",
    "work_items",
    "work_items_summary",
    "series_items",
    "series_count",
    "recompute_items",
    "recompute_count",
    "scheduler_all",
    "scheduler_recompute",
    "scheduler_m",
    "scheduler_series",
    "scheduler_summary",
    "scheduler_bwd",
    "summary_words",
    "recompute_m_words",
    "series_words",
    "bprop_summary_words",
    "bprop_words",
    "state_h_summary",
    "state_m_main",
    "state_h_chain",
    "state_m_chain",
    "state_x_chain",
    "seed",
    "state_x_series",
    "state_g",
    "state_g_chain",
    "state_dx_end_chain",
    "state_dx_end",
    "dseed",
    "dcomposed",
    "dstate0",
    "seed_row_base",
)

uncut_backward_cache = {}


@cute.kernel
def frost_kda_regenerate_prologue(
    recompute_orders: cutlass.Constexpr[bool],
    coarse: cutlass.Constexpr[bool],
    bwd_orders: cutlass.Constexpr[bool],
    b_t: cutlass.Constexpr[int],
    recompute_base_k: cutlass.GridConstant[tma.TensorMap],
    recompute_base_v: cutlass.GridConstant[tma.TensorMap],
    recompute_base_gate: cutlass.GridConstant[tma.TensorMap],
    recompute_base_checkpoint: cutlass.GridConstant[tma.TensorMap],
    base_q: cutlass.GridConstant[tma.TensorMap],
    base_k: cutlass.GridConstant[tma.TensorMap],
    base_v: cutlass.GridConstant[tma.TensorMap],
    base_gate: cutlass.GridConstant[tma.TensorMap],
    base_do: cutlass.GridConstant[tma.TensorMap],
    base_dq: cutlass.GridConstant[tma.TensorMap],
    base_dk: cutlass.GridConstant[tma.TensorMap],
    base_dv: cutlass.GridConstant[tma.TensorMap],
    base_dgate: cutlass.GridConstant[tma.TensorMap],
    base_checkpoint: cutlass.GridConstant[tma.TensorMap],
    recompute_workspace: cute.Tensor,
    bprop_workspace: cute.Tensor,
    cu_seqlens: cute.Tensor,
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    gate: cute.Tensor,
    do: cute.Tensor,
    dq: cute.Tensor,
    dk: cute.Tensor,
    dv: cute.Tensor,
    dgate: cute.Tensor,
    checkpoints: cute.Tensor,
    series_count: cute.Tensor,
    series_items: cute.Tensor,
    scheduler_recompute: Optional[cute.Tensor],
    work_count: cute.Tensor,
    work_items: cute.Tensor,
    scheduler_bprop: Optional[cute.Tensor],
    n_batch: cutlass.Int32,
    checkpoint_every_n: cutlass.Int32,
    seed_span_chunks: cutlass.Int32,
    mItemLimit: Optional[cute.Tensor] = None,
    gate_sms: cutlass.Constexpr[int] = 0,
    gate_chain_pieces: cutlass.Constexpr[int] = 0,
    gate_tail: cutlass.Constexpr[bool] = True,
) -> None:
    """Four-CTA prologue of the regenerate path, the recompute's and the bprop's prologues in one launch: block 0 the
    recompute's item phase (the interval items under ``coarse``, the uncut table under ``recompute_orders``), block 1
    the bprop's (under ``bwd_orders``), block 2 the recompute's per-batch TMA-descriptor arrays, block 3 the bprop's,
    one warp per array."""
    if cutlass.const_expr(USE_PDL):
        wait_on_dependent_grids()
    tidx, _, _ = cute.arch.thread_idx()
    tidx = cutlass.Int32(tidx)
    widx = tidx // cutlass.Int32(32)
    bidx = cutlass.Int32(cute.arch.block_idx()[0])
    n_heads_out = cutlass.Int32(gate.shape[1])
    n_items = n_heads_out * n_batch
    if cutlass.const_expr(mItemLimit is not None):
        if cutlass.const_expr(gate_sms > 0):
            gate_body(ORDER_THREADS, tidx, n_heads_out, gate_sms, cu_seqlens, mItemLimit, gate_chain_pieces, gate_tail)
        n_items = cutlass.Int32(mItemLimit[1])
    if bidx == cutlass.Int32(0):
        if cutlass.const_expr(coarse):
            gen_interval_items(b_t, ORDER_THREADS, tidx, n_heads_out, n_items, seed_span_chunks, cu_seqlens, series_count, series_items, scheduler_recompute)
        if cutlass.const_expr(recompute_orders):
            sKey = cutlass.Array(cutlass.Int32, ORDER_CAPACITY, space=cutlass.AddressSpace.smem, alignment=16)
            sIdx = cutlass.Array(cutlass.Int32, ORDER_CAPACITY, space=cutlass.AddressSpace.smem, alignment=16)
            sSpread = cutlass.Array(cutlass.Int32, 2, space=cutlass.AddressSpace.smem, alignment=8)
            order_body(
                True,
                b_t,
                ORDER_THREADS,
                ORDER_ELEMENTS,
                tidx,
                n_heads_out,
                n_items,
                cu_seqlens,
                None,
                series_count,
                series_items,
                scheduler_recompute,
                sKey,
                sIdx,
                sSpread,
            )
    elif bidx == cutlass.Int32(1):
        if cutlass.const_expr(bwd_orders):
            sKey = cutlass.Array(cutlass.Int32, ORDER_CAPACITY, space=cutlass.AddressSpace.smem, alignment=16)
            sIdx = cutlass.Array(cutlass.Int32, ORDER_CAPACITY, space=cutlass.AddressSpace.smem, alignment=16)
            sSpread = cutlass.Array(cutlass.Int32, 2, space=cutlass.AddressSpace.smem, alignment=8)
            order_body(
                True,
                b_t,
                ORDER_THREADS,
                ORDER_ELEMENTS,
                tidx,
                n_heads_out,
                n_items,
                cu_seqlens,
                None,
                work_count,
                work_items,
                scheduler_bprop,
                sKey,
                sIdx,
                sSpread,
            )
    elif bidx == cutlass.Int32(2):
        kda_recompute_f16.build_descs_body(
            widx,
            recompute_base_k,
            recompute_base_v,
            recompute_base_gate,
            recompute_base_checkpoint,
            recompute_workspace,
            cu_seqlens,
            k,
            v,
            gate,
            checkpoints,
            n_batch,
            checkpoint_every_n,
        )
    else:
        kda_bprop_f16.build_descs_body(
            widx,
            base_q,
            base_k,
            base_v,
            base_gate,
            base_do,
            base_dq,
            base_dk,
            base_dv,
            base_dgate,
            base_checkpoint,
            bprop_workspace,
            cu_seqlens,
            q,
            k,
            v,
            gate,
            do,
            dq,
            dk,
            dv,
            dgate,
            checkpoints,
            n_batch,
            cutlass.Int32(b_t),
        )


@cute.jit
def uncut_backward_host(
    b_t: cutlass.Constexpr[int],
    io_dtype: cutlass.Constexpr,
    recompute: cutlass.Constexpr[bool],
    recompute_orders: cutlass.Constexpr[bool],
    coarse: cutlass.Constexpr[bool],
    bwd_orders: cutlass.Constexpr[bool],
    recompute_cfg: cutlass.Constexpr,
    bprop_cfg: cutlass.Constexpr,
    checkpoint_every_n: cutlass.Int32,
    seed_span_chunks: cutlass.Int32,
    seed_every_n: cutlass.Int32,
    scale: cutlass.Float32,
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    do: cute.Tensor,
    dq: cute.Tensor,
    dk: cute.Tensor,
    dv: cute.Tensor,
    gate: cute.Tensor,
    gate_main: Optional[cute.Tensor],
    beta: cute.Tensor,
    a_log: Optional[cute.Tensor],
    dt_bias: Optional[cute.Tensor],
    cu_seqlens: cute.Tensor,
    checkpoints: cute.Tensor,
    seed_checkpoints: Optional[cute.Tensor],
    state_in: Optional[cute.Tensor],
    composed: Optional[cute.Tensor],
    dgate: cute.Tensor,
    dbeta: cute.Tensor,
    dstate0: Optional[cute.Tensor],
    dstate_in: Optional[cute.Tensor],
    dcomposed: Optional[cute.Tensor],
    work_items: cute.Tensor,
    work_count: cute.Tensor,
    series_items: Optional[cute.Tensor],
    series_count: Optional[cute.Tensor],
    scheduler_all: cute.Tensor,
    scheduler_all_recompute: Optional[cute.Tensor],
    scheduler_all_bprop: Optional[cute.Tensor],
    scheduler_recompute: cute.Tensor,
    scheduler_bwd: cute.Tensor,
    recompute_words: Optional[cute.Tensor],
    bprop_words: cute.Tensor,
    dstate_scratch: cute.Tensor,
    dstate_snapshot: Optional[cute.Tensor],
    stream: cuda.CUstream,
    item_limit_word: Optional[cute.Tensor] = None,
    gate_lower_bound: cutlass.Constexpr[float] = 0.0,
    gate_bwd_dgate: Optional[cute.Tensor] = None,
    gate_bwd_gate: Optional[cute.Tensor] = None,
    gate_bwd_a_log: Optional[cute.Tensor] = None,
    gate_bwd_dt_bias: Optional[cute.Tensor] = None,
    gate_part_a: Optional[cute.Tensor] = None,
    gate_part_dt: Optional[cute.Tensor] = None,
    d_a_log: Optional[cute.Tensor] = None,
    d_dt_bias: Optional[cute.Tensor] = None,
    reduce_dq_src: Optional[cute.Tensor] = None,
    reduce_dq: Optional[cute.Tensor] = None,
    reduce_dk_src: Optional[cute.Tensor] = None,
    reduce_dk: Optional[cute.Tensor] = None,
    reduce_dv_src: Optional[cute.Tensor] = None,
    reduce_dv: Optional[cute.Tensor] = None,
    fold_rows: cutlass.Constexpr[int] = 0,
    fold_update: Optional[cute.Tensor] = None,
    fold_transition: Optional[cute.Tensor] = None,
    fold_seed: Optional[cute.Tensor] = None,
    fold_composed: Optional[cute.Tensor] = None,
    tail_unit_chunks: cutlass.Constexpr[int] = 0,
    tail_chain_rows: cutlass.Constexpr[int] = 0,
    tail_has_piece_transitions: cutlass.Constexpr[bool] = False,
    tail_summary_cfg: cutlass.Constexpr = None,
    tail_transition_cfg: cutlass.Constexpr = None,
    tail_bwd_summary_cfg: cutlass.Constexpr = None,
    tail_series_cfg: cutlass.Constexpr = None,
    tail_bprop_cfg: cutlass.Constexpr = None,
    tail_pieces: cutlass.Int32 = 0,
    tail_num_seqs: cutlass.Int32 = 0,
    tail_series_span_chunks: cutlass.Int32 = 0,
    tail_batch_base: cutlass.Int32 = 0,
    tail_first_head_lo: cutlass.Int32 = 0,
    tail_cu_pieces: Optional[cute.Tensor] = None,
    tail_cu_pieces_main: Optional[cute.Tensor] = None,
    tail_main_rows: Optional[cute.Tensor] = None,
    tail_summary_rows: Optional[cute.Tensor] = None,
    tail_main_count: Optional[cute.Tensor] = None,
    tail_summary_count: Optional[cute.Tensor] = None,
    tail_work_items: Optional[cute.Tensor] = None,
    tail_work_items_summary: Optional[cute.Tensor] = None,
    tail_series_items: Optional[cute.Tensor] = None,
    tail_series_count: Optional[cute.Tensor] = None,
    tail_recompute_items: Optional[cute.Tensor] = None,
    tail_recompute_count: Optional[cute.Tensor] = None,
    tail_scheduler_all: Optional[cute.Tensor] = None,
    tail_scheduler_recompute: Optional[cute.Tensor] = None,
    tail_scheduler_m: Optional[cute.Tensor] = None,
    tail_scheduler_series: Optional[cute.Tensor] = None,
    tail_scheduler_summary: Optional[cute.Tensor] = None,
    tail_scheduler_bwd: Optional[cute.Tensor] = None,
    tail_summary_words: Optional[cute.Tensor] = None,
    tail_recompute_m_words: Optional[cute.Tensor] = None,
    tail_series_words: Optional[cute.Tensor] = None,
    tail_bprop_summary_words: Optional[cute.Tensor] = None,
    tail_bprop_words: Optional[cute.Tensor] = None,
    tail_state_h_summary: Optional[cute.Tensor] = None,
    tail_state_m_main: Optional[cute.Tensor] = None,
    tail_state_h_chain: Optional[cute.Tensor] = None,
    tail_state_m_chain: Optional[cute.Tensor] = None,
    tail_state_x_chain: Optional[cute.Tensor] = None,
    tail_seed: Optional[cute.Tensor] = None,
    tail_state_x_series: Optional[cute.Tensor] = None,
    tail_state_g: Optional[cute.Tensor] = None,
    tail_state_g_chain: Optional[cute.Tensor] = None,
    tail_state_dx_end_chain: Optional[cute.Tensor] = None,
    tail_state_dx_end: Optional[cute.Tensor] = None,
    tail_dseed: Optional[cute.Tensor] = None,
    tail_dcomposed: Optional[cute.Tensor] = None,
    tail_dstate0: Optional[cute.Tensor] = None,
    tail_seed_row_base: Optional[cute.Tensor] = None,
    ragged_unit_chunks: cutlass.Constexpr[int] = 0,
    ragged_chain_rows: cutlass.Constexpr[int] = 0,
    ragged_has_piece_transitions: cutlass.Constexpr[bool] = False,
    ragged_summary_cfg: cutlass.Constexpr = None,
    ragged_transition_cfg: cutlass.Constexpr = None,
    ragged_bwd_summary_cfg: cutlass.Constexpr = None,
    ragged_series_cfg: cutlass.Constexpr = None,
    ragged_bprop_cfg: cutlass.Constexpr = None,
    ragged_pieces: cutlass.Int32 = 0,
    ragged_num_seqs: cutlass.Int32 = 0,
    ragged_series_span_chunks: cutlass.Int32 = 0,
    ragged_batch_base: cutlass.Int32 = 0,
    ragged_first_head_lo: cutlass.Int32 = 0,
    ragged_cu_pieces: Optional[cute.Tensor] = None,
    ragged_cu_pieces_main: Optional[cute.Tensor] = None,
    ragged_main_rows: Optional[cute.Tensor] = None,
    ragged_summary_rows: Optional[cute.Tensor] = None,
    ragged_main_count: Optional[cute.Tensor] = None,
    ragged_summary_count: Optional[cute.Tensor] = None,
    ragged_work_items: Optional[cute.Tensor] = None,
    ragged_work_items_summary: Optional[cute.Tensor] = None,
    ragged_series_items: Optional[cute.Tensor] = None,
    ragged_series_count: Optional[cute.Tensor] = None,
    ragged_recompute_items: Optional[cute.Tensor] = None,
    ragged_recompute_count: Optional[cute.Tensor] = None,
    ragged_scheduler_all: Optional[cute.Tensor] = None,
    ragged_scheduler_recompute: Optional[cute.Tensor] = None,
    ragged_scheduler_m: Optional[cute.Tensor] = None,
    ragged_scheduler_series: Optional[cute.Tensor] = None,
    ragged_scheduler_summary: Optional[cute.Tensor] = None,
    ragged_scheduler_bwd: Optional[cute.Tensor] = None,
    ragged_summary_words: Optional[cute.Tensor] = None,
    ragged_recompute_m_words: Optional[cute.Tensor] = None,
    ragged_series_words: Optional[cute.Tensor] = None,
    ragged_bprop_summary_words: Optional[cute.Tensor] = None,
    ragged_bprop_words: Optional[cute.Tensor] = None,
    ragged_state_h_summary: Optional[cute.Tensor] = None,
    ragged_state_m_main: Optional[cute.Tensor] = None,
    ragged_state_h_chain: Optional[cute.Tensor] = None,
    ragged_state_m_chain: Optional[cute.Tensor] = None,
    ragged_state_x_chain: Optional[cute.Tensor] = None,
    ragged_seed: Optional[cute.Tensor] = None,
    ragged_state_x_series: Optional[cute.Tensor] = None,
    ragged_state_g: Optional[cute.Tensor] = None,
    ragged_state_g_chain: Optional[cute.Tensor] = None,
    ragged_state_dx_end_chain: Optional[cute.Tensor] = None,
    ragged_state_dx_end: Optional[cute.Tensor] = None,
    ragged_dseed: Optional[cute.Tensor] = None,
    ragged_dcomposed: Optional[cute.Tensor] = None,
    ragged_dstate0: Optional[cute.Tensor] = None,
    ragged_seed_row_base: Optional[cute.Tensor] = None,
    ragged_gate_pieces: cutlass.Constexpr[int] = 0,
    ragged_enable: Optional[cute.Tensor] = None,
) -> None:
    if cutlass.const_expr(fold_update is not None):
        if cutlass.const_expr(fold_seed is not None):
            fold_seed = cute.make_tensor(fold_seed.iterator + (cutlass.Int32(fold_seed.shape[0]) - cutlass.Int32(1)) * fold_seed.stride[0], fold_seed.layout)
        launch_state_chain(
            cutlass.Int32(gate.shape[1]),
            bprop_cfg.d_v,
            bprop_cfg.d_k,
            fold_rows,
            cutlass.Int32(fold_update.shape[0]),
            True,
            False,
            fold_seed is not None,
            True,
            False,
            False,
            cutlass.Int32(1),
            fold_update,
            fold_transition,
            None,
            fold_seed,
            fold_composed,
            None,
            None,
            None,
            None,
            stream,
        )
    gate_sms = bprop_cfg.max_active_clusters if cutlass.const_expr(item_limit_word is not None) else 0
    dstate_seed = dstate_in
    if cutlass.const_expr(dstate_snapshot is not None):
        # d_initial_state overwrites the d_final_state the bprop's exact twin would reread: read it from a copy.
        snapshot_states(dstate_in, dstate_snapshot, None, stream)
        dstate_seed = dstate_snapshot
    heads_out = cutlass.Int32(gate.shape[1])
    q_ratio = heads_out // cutlass.Int32(q.shape[1])
    k_ratio = heads_out // cutlass.Int32(k.shape[1])
    v_ratio = heads_out // cutlass.Int32(v.shape[1])
    if cutlass.const_expr(recompute):
        recompute_base_k, recompute_base_v, recompute_base_gate, recompute_base_checkpoint = kda_recompute_f16.base_descriptors(
            io_dtype, b_t, k, v, gate, checkpoints
        )
        base_q, base_k, base_v, base_gate, base_do, base_dq, base_dk, base_dv, base_dgate, base_checkpoint = kda_bprop_f16.base_descriptors(
            io_dtype, b_t, q, k, v, gate, do, dq, dk, dv, dgate, checkpoints
        )
        frost_kda_regenerate_prologue(
            recompute_orders,
            coarse,
            bwd_orders,
            b_t,
            recompute_base_k,
            recompute_base_v,
            recompute_base_gate,
            recompute_base_checkpoint,
            base_q,
            base_k,
            base_v,
            base_gate,
            base_do,
            base_dq,
            base_dk,
            base_dv,
            base_dgate,
            base_checkpoint,
            recompute_words,
            bprop_words,
            cu_seqlens,
            q,
            k,
            v,
            gate,
            do,
            dq,
            dk,
            dv,
            dgate,
            checkpoints,
            series_count,
            series_items,
            scheduler_all_recompute,
            work_count,
            work_items,
            scheduler_all_bprop,
            cutlass.Int32(cu_seqlens.shape[0] - 1),
            checkpoint_every_n,
            seed_span_chunks,
            item_limit_word,
            gate_sms,
            ragged_gate_pieces,
            tail_bprop_cfg is not None,
        ).launch(grid=(4, 1, 1), block=(ORDER_THREADS, 1, 1), stream=stream, use_pdl=USE_PDL)
        kda_recompute_f16.host(
            recompute_cfg,
            k,
            v,
            gate,
            a_log,
            dt_bias,
            beta,
            cu_seqlens,
            state_in,
            composed,
            None,
            seed_checkpoints,
            series_items,
            series_count,
            scheduler_recompute,
            recompute_words,
            checkpoint_every_n,
            seed_every_n,
            stream,
        )
    else:
        kda_bprop_f16.prologue(
            io_dtype,
            b_t,
            bwd_orders,
            q,
            k,
            v,
            gate,
            do,
            dq,
            dk,
            dv,
            dgate,
            checkpoints,
            cu_seqlens,
            work_count,
            work_items,
            scheduler_all_bprop,
            bprop_words,
            stream,
            item_limit_word=item_limit_word,
            gate_sms=gate_sms,
            gate_chain_pieces=ragged_gate_pieces,
            gate_tail=tail_bprop_cfg is not None,
        )
    kda_bprop_f16.host(
        bprop_cfg,
        q_ratio,
        k_ratio,
        v_ratio,
        a_log,
        dt_bias,
        beta,
        gate_main,
        checkpoints,
        dgate,
        dbeta,
        cu_seqlens,
        dstate0,
        dstate_seed,
        dcomposed,
        work_items,
        work_count,
        scheduler_bwd,
        bprop_words,
        dstate_scratch,
        scale,
        stream,
    )
    if cutlass.const_expr(tail_bprop_cfg is not None):
        kda_chain_backward_f16.chain_backward_host(
            tail_unit_chunks,
            b_t,
            False,
            tail_summary_cfg is not None,
            tail_series_cfg is not None,
            tail_has_piece_transitions,
            False,
            tail_summary_cfg,
            tail_transition_cfg,
            tail_bwd_summary_cfg,
            tail_series_cfg,
            tail_bprop_cfg,
            tail_bprop_cfg.d_v,
            tail_bprop_cfg.d_k,
            tail_chain_rows,
            tail_seed is not None,
            tail_dseed is not None,
            True,
            tail_pieces,
            heads_out,
            tail_num_seqs,
            tail_series_span_chunks,
            checkpoint_every_n,
            seed_every_n,
            scale,
            tail_batch_base,
            tail_first_head_lo,
            q,
            k,
            v,
            do,
            gate,
            gate_main,
            beta,
            a_log,
            dt_bias,
            cu_seqlens,
            tail_cu_pieces,
            tail_cu_pieces_main,
            tail_main_rows,
            tail_summary_rows,
            tail_main_count,
            tail_summary_count,
            tail_work_items,
            tail_work_items_summary,
            tail_series_items,
            tail_series_count,
            tail_recompute_items,
            tail_recompute_count,
            tail_scheduler_all,
            tail_scheduler_recompute,
            tail_scheduler_m,
            tail_scheduler_series,
            tail_scheduler_summary,
            tail_scheduler_bwd,
            tail_summary_words,
            tail_recompute_m_words,
            tail_series_words,
            tail_bprop_summary_words,
            tail_bprop_words,
            dstate_scratch,
            checkpoints,
            seed_checkpoints,
            dq,
            dk,
            dv,
            dgate,
            dbeta,
            tail_state_h_summary,
            tail_state_m_main,
            tail_state_h_chain,
            tail_state_m_chain,
            tail_state_x_chain,
            tail_seed,
            None,
            tail_state_x_series,
            tail_state_g,
            tail_state_g_chain,
            tail_state_dx_end_chain,
            tail_state_dx_end,
            tail_dseed,
            tail_dcomposed,
            tail_dstate0,
            tail_seed_row_base,
            stream,
            item_limit_word,
        )
    if cutlass.const_expr(ragged_bprop_cfg is not None):
        kda_chain_backward_f16.chain_backward_host(
            ragged_unit_chunks,
            b_t,
            True,
            ragged_summary_cfg is not None,
            ragged_series_cfg is not None,
            ragged_has_piece_transitions,
            False,
            ragged_summary_cfg,
            ragged_transition_cfg,
            ragged_bwd_summary_cfg,
            ragged_series_cfg,
            ragged_bprop_cfg,
            ragged_bprop_cfg.d_v,
            ragged_bprop_cfg.d_k,
            ragged_chain_rows,
            ragged_seed is not None,
            ragged_dseed is not None,
            True,
            ragged_pieces,
            heads_out,
            ragged_num_seqs,
            ragged_series_span_chunks,
            checkpoint_every_n,
            seed_every_n,
            scale,
            ragged_batch_base,
            ragged_first_head_lo,
            q,
            k,
            v,
            do,
            gate,
            gate_main,
            beta,
            a_log,
            dt_bias,
            cu_seqlens,
            ragged_cu_pieces,
            ragged_cu_pieces_main,
            ragged_main_rows,
            ragged_summary_rows,
            ragged_main_count,
            ragged_summary_count,
            ragged_work_items,
            ragged_work_items_summary,
            ragged_series_items,
            ragged_series_count,
            ragged_recompute_items,
            ragged_recompute_count,
            ragged_scheduler_all,
            ragged_scheduler_recompute,
            ragged_scheduler_m,
            ragged_scheduler_series,
            ragged_scheduler_summary,
            ragged_scheduler_bwd,
            ragged_summary_words,
            ragged_recompute_m_words,
            ragged_series_words,
            ragged_bprop_summary_words,
            ragged_bprop_words,
            dstate_scratch,
            checkpoints,
            seed_checkpoints,
            dq,
            dk,
            dv,
            dgate,
            dbeta,
            ragged_state_h_summary,
            ragged_state_m_main,
            ragged_state_h_chain,
            ragged_state_m_chain,
            ragged_state_x_chain,
            ragged_seed,
            None,
            ragged_state_x_series,
            ragged_state_g,
            ragged_state_g_chain,
            ragged_state_dx_end_chain,
            ragged_state_dx_end,
            ragged_dseed,
            ragged_dcomposed,
            ragged_dstate0,
            ragged_seed_row_base,
            stream,
            ragged_enable,
        )
    if cutlass.const_expr(gate_bwd_dgate is not None):
        gate_tokens = cutlass.Int32(gate_bwd_dgate.shape[0])
        gate_bwd.channel_gate_bwd_launch(
            bprop_cfg.d_k,
            gate_bwd_dgate,
            gate_bwd_gate,
            gate_bwd_a_log,
            gate_bwd_dt_bias,
            gate_part_a,
            gate_part_dt,
            d_a_log,
            d_dt_bias,
            gate_tokens,
            cutlass.Int32(gate_bwd_dgate.shape[1]),
            (gate_tokens + cutlass.Int32(gate_bwd.GATE_BWD_BLOCKS - 1)) // cutlass.Int32(gate_bwd.GATE_BWD_BLOCKS),
            cutlass.Float32(gate_lower_bound),
            stream,
        )
    if cutlass.const_expr(reduce_dq is not None):
        dq_words = cutlass.Int64(reduce_dq.shape[0]) * cutlass.Int64(reduce_dq.shape[1]) * cutlass.Int64(bprop_cfg.d_k // 2)
        head_reduce.launch(
            reduce_dq_src,
            reduce_dq,
            dq_words,
            cutlass.Int64(reduce_dq.stride[0]) // cutlass.Int64(2),
            cutlass.Int64(reduce_dq.stride[1]) // cutlass.Int64(2),
            cutlass.Int32((dq_words + cutlass.Int64(head_reduce.BLOCK - 1)) // cutlass.Int64(head_reduce.BLOCK)),
            cutlass.Int32(reduce_dq.shape[1]),
            cutlass.Int32(reduce_dq_src.shape[1]) // cutlass.Int32(reduce_dq.shape[1]),
            bprop_cfg.d_k // 2,
            bprop_cfg.io_dtype,
            stream,
        )
    if cutlass.const_expr(reduce_dk is not None):
        dk_words = cutlass.Int64(reduce_dk.shape[0]) * cutlass.Int64(reduce_dk.shape[1]) * cutlass.Int64(bprop_cfg.d_k // 2)
        head_reduce.launch(
            reduce_dk_src,
            reduce_dk,
            dk_words,
            cutlass.Int64(reduce_dk.stride[0]) // cutlass.Int64(2),
            cutlass.Int64(reduce_dk.stride[1]) // cutlass.Int64(2),
            cutlass.Int32((dk_words + cutlass.Int64(head_reduce.BLOCK - 1)) // cutlass.Int64(head_reduce.BLOCK)),
            cutlass.Int32(reduce_dk.shape[1]),
            cutlass.Int32(reduce_dk_src.shape[1]) // cutlass.Int32(reduce_dk.shape[1]),
            bprop_cfg.d_k // 2,
            bprop_cfg.io_dtype,
            stream,
        )
    if cutlass.const_expr(reduce_dv is not None):
        dv_words = cutlass.Int64(reduce_dv.shape[0]) * cutlass.Int64(reduce_dv.shape[1]) * cutlass.Int64(bprop_cfg.d_v // 2)
        head_reduce.launch(
            reduce_dv_src,
            reduce_dv,
            dv_words,
            cutlass.Int64(reduce_dv.stride[0]) // cutlass.Int64(2),
            cutlass.Int64(reduce_dv.stride[1]) // cutlass.Int64(2),
            cutlass.Int32((dv_words + cutlass.Int64(head_reduce.BLOCK - 1)) // cutlass.Int64(head_reduce.BLOCK)),
            cutlass.Int32(reduce_dv.shape[1]),
            cutlass.Int32(reduce_dv_src.shape[1]) // cutlass.Int32(reduce_dv.shape[1]),
            bprop_cfg.d_v // 2,
            bprop_cfg.io_dtype,
            stream,
        )


def build_configs(
    io_dtype,
    state_dtype,
    gate_dtype,
    *,
    recompute,
    coarse,
    has_state_in,
    use_initial_state,
    use_dstate_in,
    use_dstate0,
    has_composed=False,
    dstate_table=None,
    has_composed_dstate=False,
    **flags,
):
    recompute_cfg = None
    if recompute:
        recompute_cfg = kda_recompute_f16.build_cfg(
            io_dtype,
            state_dtype,
            gate_dtype,
            use_initial_state=has_state_in or has_composed,
            state_table=has_state_in,
            has_composed=has_composed,
            store_final_state=False,
            enable_checkpoints=True,
            seed_checkpoints=coarse,
            **flags,
        )
    bprop_cfg = kda_bprop_f16.build_cfg(
        io_dtype,
        gate_dtype,
        use_dstate_in=use_dstate_in,
        dstate_table=dstate_table,
        has_composed_dstate=has_composed_dstate,
        use_dstate0=use_dstate0,
        use_initial_state=use_initial_state,
        **flags,
    )
    return recompute_cfg, bprop_cfg


def build_uncut_backward(
    *,
    q,
    k,
    v,
    do,
    dq,
    dk,
    dv,
    gate,
    beta,
    a_log,
    dt_bias,
    cu_seqlens,
    checkpoints,
    seed_checkpoints,
    state_in,
    composed=None,
    use_initial_state,
    dgate,
    dbeta,
    dstate0,
    dstate_in,
    dcomposed=None,
    work_items,
    work_count,
    series_items,
    series_count,
    scheduler_all,
    scheduler_recompute,
    scheduler_bwd,
    recompute_words,
    bprop_words,
    dstate_scratch,
    num_sm,
    b_t,
    recompute,
    recompute_orders,
    coarse,
    bwd_orders,
    seed_span_tokens,
    seed_every_n_tokens,
    log_gate,
    safe_gate,
    gate_lower_bound,
    use_qk_l2norm,
    use_beta_sigmoid,
    allow_neg_eigval,
    scale,
    device,
    stream,
    item_limit_word=None,
    dstate_snapshot=None,
    tail=None,
    tail_chain_rows=0,
    tail_has_piece_transitions=False,
    tail_scalars=(),
    tail_buffers=(),
    post_buffers=(None,) * 14,
    fold_buffers=(None,) * 4,
    ragged_pieces=0,
    ragged_unit_chunks=0,
    ragged_chain_rows=0,
    ragged_has_piece_transitions=False,
    ragged_enable=None,
    ragged_scalars=(),
    ragged_buffers=(),
    compile_host=None,
):
    """Compile (cached per static config) the uncut backward launch over the buffers of one plan.  The placeholders
    repeat the marks of the standalone builds so every kernel compiles as it does there; the recompute or the bprop
    prologue orders the uncut table (``recompute_orders`` / ``bwd_orders``)."""
    _HQ, DK = q.shape[1], q.shape[2]
    k.shape[1]
    _HV, DV = v.shape[1], v.shape[2]
    gate.shape[1]
    if not safe_gate:
        a_log = None
        dt_bias = None
    io_dtype = get_dtype(q.dtype)
    gate_dtype = get_dtype(gate.dtype)
    gate_scale_log2 = float(gate_lower_bound) * kda_bprop_f16.LOG2_E
    gate_main = not log_gate and not safe_gate
    fold_rows = chain_rows_per_cta(DV, DK, 1, gate.shape[1], num_sm) if fold_buffers[0] is not None else 0
    disk_key = (
        str(q.dtype),
        str(seed_checkpoints.dtype) if coarse else "none",
        str(cu_seqlens.dtype),
        str(gate.dtype),
        str(beta.dtype),
        str(a_log.dtype) if a_log is not None else "none",
        str(dt_bias.dtype) if dt_bias is not None else "none",
        str(state_in.dtype) if state_in is not None else "none",
        str(dstate0.dtype) if dstate0 is not None else "none",
        str(dstate_in.dtype) if dstate_in is not None else "none",
        composed is not None,
        dcomposed is not None,
        int(num_sm),
        DK,
        DV,
        int(b_t),
        bool(recompute),
        bool(recompute_orders),
        bool(coarse),
        bool(bwd_orders),
        bool(use_initial_state),
        bool(log_gate),
        bool(safe_gate),
        float(gate_lower_bound),
        bool(use_qk_l2norm),
        bool(use_beta_sigmoid),
        bool(allow_neg_eigval),
        item_limit_word is not None,
        dstate_snapshot is not None,
        (
            (
                int(tail.unit_chunks),
                int(tail_chain_rows),
                bool(tail_has_piece_transitions),
                *(str(buffer.dtype) if buffer is not None else None for buffer in tail_buffers),
            )
            if tail is not None
            else None
        ),
        tuple(str(buffer.dtype) if buffer is not None else None for buffer in post_buffers),
        (int(fold_rows), tuple(str(buffer.dtype) if buffer is not None else None for buffer in fold_buffers)),
        (
            (
                int(ragged_pieces),
                int(ragged_unit_chunks),
                int(ragged_chain_rows),
                bool(ragged_has_piece_transitions),
                *(str(buffer.dtype) if buffer is not None else None for buffer in ragged_buffers),
            )
            if ragged_pieces
            else None
        ),
    )
    key = (*disk_key, int(device))
    if compile_host is not None or key not in uncut_backward_cache:
        recompute_cfg, bprop_cfg = build_configs(
            io_dtype,
            get_dtype(state_in.dtype) if state_in is not None else cutlass.Float32,
            gate_dtype,
            recompute=recompute,
            coarse=coarse,
            has_state_in=state_in is not None,
            has_composed=composed is not None,
            use_dstate_in=dstate_in is not None or dcomposed is not None,
            dstate_table=dstate_in is not None,
            has_composed_dstate=dcomposed is not None,
            use_dstate0=dstate0 is not None,
            use_initial_state=use_initial_state,
            l2norm=use_qk_l2norm,
            safe_gate=safe_gate,
            gate_scale_log2=gate_scale_log2,
            log_gate=log_gate,
            beta_sigmoid=use_beta_sigmoid,
            allow_neg_eigval=allow_neg_eigval,
            max_active_clusters=num_sm,
            d_k=DK,
            d_v=DV,
        )
        work_items_placeholder = from_dlpack(work_items, assumed_align=16)
        work_items_placeholder.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1), divisibility=1)
        series_items_placeholder = None
        if recompute:
            series_items_placeholder = from_dlpack(series_items, assumed_align=16)
            series_items_placeholder.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1), divisibility=1)
        tail_constexprs = ()
        tail_placeholders = ()
        if tail is not None:
            buffers = dict(zip(TAIL_BUFFERS, tail_buffers))
            HO = gate.shape[1]
            tail_cfgs = kda_chain_backward_f16.build_configs(
                io_dtype,
                get_dtype(buffers["state_x_series"].dtype) if buffers["state_x_series"] is not None else cutlass.Float32,
                get_dtype(buffers["state_m_main"].dtype),
                gate_dtype,
                fused_h_m=buffers["state_h_summary"] is not None,
                series=buffers["recompute_items"] is not None,
                coarse=coarse,
                use_dstate0=buffers["dstate0"] is not None,
                l2norm=use_qk_l2norm,
                safe_gate=safe_gate,
                gate_scale_log2=gate_scale_log2,
                log_gate=log_gate,
                beta_sigmoid=use_beta_sigmoid,
                allow_neg_eigval=allow_neg_eigval,
                max_active_clusters=num_sm,
                d_k=DK,
                d_v=DV,
            )
            tail_summary_cfg, tail_transition_cfg, tail_series_cfg, tail_bwd_summary_cfg, tail_bprop_cfg = tail_cfgs
            tail_constexprs = (
                int(tail.unit_chunks),
                int(tail_chain_rows),
                bool(tail_has_piece_transitions),
                tail_summary_cfg,
                tail_transition_cfg,
                tail_bwd_summary_cfg,
                tail_series_cfg,
                tail_bprop_cfg,
            )
            tail_items = {}
            for name in ("work_items", "work_items_summary", "series_items"):
                tail_items[name] = None
                if buffers[name] is not None:
                    tail_items[name] = from_dlpack(buffers[name], assumed_align=16)
                    tail_items[name].mark_compact_shape_dynamic(mode=0, stride_order=(0, 1), divisibility=1)
            chain_states = [
                from_dlpack(DeviceView(256, (1, HO, DV, DK), "float32", int(device)), assumed_align=16).mark_layout_dynamic(leading_dim=3) for _ in range(5)
            ]
            tail_placeholders = [
                *(cutlass.Int32(int(value)) for value in tail_scalars),
                from_dlpack(buffers["cu_pieces"], assumed_align=4).mark_layout_dynamic(),
                from_dlpack(buffers["cu_pieces_main"], assumed_align=8).mark_layout_dynamic(),
                from_dlpack(buffers["main_rows"], assumed_align=16).mark_layout_dynamic(),
                from_dlpack(buffers["summary_rows"], assumed_align=16).mark_layout_dynamic(),
                from_dlpack(buffers["main_count"], assumed_align=4).mark_layout_dynamic(),
                from_dlpack(buffers["summary_count"], assumed_align=4).mark_layout_dynamic(),
                tail_items["work_items"],
                tail_items["work_items_summary"],
                tail_items["series_items"],
                from_dlpack(buffers["series_count"], assumed_align=4).mark_layout_dynamic() if buffers["series_count"] is not None else None,
                (tail_items["series_items"] if coarse else tail_items["work_items"]) if buffers["recompute_items"] is not None else None,
                from_dlpack(buffers["recompute_count"], assumed_align=4).mark_layout_dynamic() if buffers["recompute_count"] is not None else None,
                *(
                    from_dlpack(buffers[name], assumed_align=4).mark_layout_dynamic()
                    for name in ("scheduler_all", "scheduler_recompute", "scheduler_m", "scheduler_series", "scheduler_summary", "scheduler_bwd")
                ),
                *(
                    from_dlpack(buffers[name], assumed_align=128).mark_layout_dynamic() if buffers[name] is not None else None
                    for name in ("summary_words", "recompute_m_words", "series_words", "bprop_summary_words", "bprop_words")
                ),
                (
                    from_dlpack(buffers["state_h_summary"], assumed_align=16).mark_layout_dynamic(leading_dim=3)
                    if buffers["state_h_summary"] is not None
                    else None
                ),
                from_dlpack(buffers["state_m_main"], assumed_align=16).mark_layout_dynamic(leading_dim=3),
                chain_states[0] if buffers["state_h_chain"] is not None else None,
                from_dlpack(DeviceView(256, (1, HO, DK, DK), "float32", int(device)), assumed_align=16).mark_layout_dynamic(leading_dim=3),
                chain_states[1] if buffers["state_x_chain"] is not None else None,
                (
                    from_dlpack(DeviceView(256, (1, HO, DV, DK), dtype_name(buffers["seed"].dtype), int(device)), assumed_align=4).mark_layout_dynamic(
                        leading_dim=3
                    )
                    if buffers["seed"] is not None
                    else None
                ),
                from_dlpack(buffers["state_x_series"], assumed_align=16).mark_layout_dynamic(leading_dim=3) if buffers["state_x_series"] is not None else None,
                from_dlpack(buffers["state_g"], assumed_align=16).mark_layout_dynamic(leading_dim=3),
                chain_states[2],
                chain_states[3],
                from_dlpack(buffers["state_dx_end"], assumed_align=16).mark_layout_dynamic(leading_dim=3),
                (
                    from_dlpack(DeviceView(256, (1, HO, DV, DK), dtype_name(buffers["dseed"].dtype), int(device)), assumed_align=4).mark_layout_dynamic(
                        leading_dim=3
                    )
                    if buffers["dseed"] is not None
                    else None
                ),
                chain_states[4] if buffers["dcomposed"] is not None else None,
                from_dlpack(buffers["dstate0"], assumed_align=16).mark_layout_dynamic(leading_dim=3) if buffers["dstate0"] is not None else None,
                from_dlpack(buffers["seed_row_base"], assumed_align=4).mark_layout_dynamic() if buffers["seed_row_base"] is not None else None,
            ]
        ragged_constexprs = ()
        ragged_placeholders = ()
        if ragged_pieces:
            if tail is None:
                tail_constexprs = (0, 0, False, None, None, None, None, None)
                tail_placeholders = [*(cutlass.Int32(0) for _ in range(5)), *([None] * len(TAIL_BUFFERS))]
            buffers = dict(zip(TAIL_BUFFERS, ragged_buffers))
            HO = gate.shape[1]
            ragged_cfgs = kda_chain_backward_f16.build_configs(
                io_dtype,
                get_dtype(buffers["state_x_series"].dtype) if buffers["state_x_series"] is not None else cutlass.Float32,
                get_dtype(buffers["state_m_main"].dtype),
                gate_dtype,
                fused_h_m=buffers["state_h_summary"] is not None,
                series=buffers["recompute_items"] is not None,
                coarse=coarse,
                use_dstate0=buffers["dstate0"] is not None,
                l2norm=use_qk_l2norm,
                safe_gate=safe_gate,
                gate_scale_log2=gate_scale_log2,
                log_gate=log_gate,
                beta_sigmoid=use_beta_sigmoid,
                allow_neg_eigval=allow_neg_eigval,
                max_active_clusters=num_sm,
                d_k=DK,
                d_v=DV,
            )
            ragged_summary_cfg, ragged_transition_cfg, ragged_series_cfg, ragged_bwd_summary_cfg, ragged_bprop_cfg = ragged_cfgs
            ragged_constexprs = (
                int(ragged_unit_chunks),
                int(ragged_chain_rows),
                bool(ragged_has_piece_transitions),
                ragged_summary_cfg,
                ragged_transition_cfg,
                ragged_bwd_summary_cfg,
                ragged_series_cfg,
                ragged_bprop_cfg,
            )
            ragged_items = {}
            for name in ("work_items", "work_items_summary", "series_items"):
                ragged_items[name] = None
                if buffers[name] is not None:
                    ragged_items[name] = from_dlpack(buffers[name], assumed_align=16)
                    ragged_items[name].mark_compact_shape_dynamic(mode=0, stride_order=(0, 1), divisibility=1)
            chain_states = [
                from_dlpack(DeviceView(256, (1, HO, DV, DK), "float32", int(device)), assumed_align=16).mark_layout_dynamic(leading_dim=3) for _ in range(5)
            ]
            ragged_placeholders = [
                *(cutlass.Int32(int(value)) for value in ragged_scalars),
                from_dlpack(buffers["cu_pieces"], assumed_align=4).mark_layout_dynamic(),
                from_dlpack(buffers["cu_pieces_main"], assumed_align=8).mark_layout_dynamic(),
                from_dlpack(buffers["main_rows"], assumed_align=16).mark_layout_dynamic(),
                from_dlpack(buffers["summary_rows"], assumed_align=16).mark_layout_dynamic(),
                from_dlpack(buffers["main_count"], assumed_align=4).mark_layout_dynamic(),
                from_dlpack(buffers["summary_count"], assumed_align=4).mark_layout_dynamic(),
                ragged_items["work_items"],
                ragged_items["work_items_summary"],
                ragged_items["series_items"],
                from_dlpack(buffers["series_count"], assumed_align=4).mark_layout_dynamic() if buffers["series_count"] is not None else None,
                (ragged_items["series_items"] if coarse else ragged_items["work_items"]) if buffers["recompute_items"] is not None else None,
                from_dlpack(buffers["recompute_count"], assumed_align=4).mark_layout_dynamic() if buffers["recompute_count"] is not None else None,
                *(
                    from_dlpack(buffers[name], assumed_align=4).mark_layout_dynamic()
                    for name in ("scheduler_all", "scheduler_recompute", "scheduler_m", "scheduler_series", "scheduler_summary", "scheduler_bwd")
                ),
                *(
                    from_dlpack(buffers[name], assumed_align=128).mark_layout_dynamic() if buffers[name] is not None else None
                    for name in ("summary_words", "recompute_m_words", "series_words", "bprop_summary_words", "bprop_words")
                ),
                (
                    from_dlpack(buffers["state_h_summary"], assumed_align=16).mark_layout_dynamic(leading_dim=3)
                    if buffers["state_h_summary"] is not None
                    else None
                ),
                from_dlpack(buffers["state_m_main"], assumed_align=16).mark_layout_dynamic(leading_dim=3),
                chain_states[0] if buffers["state_h_chain"] is not None else None,
                from_dlpack(DeviceView(256, (1, HO, DK, DK), "float32", int(device)), assumed_align=16).mark_layout_dynamic(leading_dim=3),
                chain_states[1] if buffers["state_x_chain"] is not None else None,
                (
                    from_dlpack(DeviceView(256, (1, HO, DV, DK), dtype_name(buffers["seed"].dtype), int(device)), assumed_align=4).mark_layout_dynamic(
                        leading_dim=3
                    )
                    if buffers["seed"] is not None
                    else None
                ),
                from_dlpack(buffers["state_x_series"], assumed_align=16).mark_layout_dynamic(leading_dim=3) if buffers["state_x_series"] is not None else None,
                from_dlpack(buffers["state_g"], assumed_align=16).mark_layout_dynamic(leading_dim=3),
                chain_states[2],
                chain_states[3],
                from_dlpack(buffers["state_dx_end"], assumed_align=16).mark_layout_dynamic(leading_dim=3),
                (
                    from_dlpack(DeviceView(256, (1, HO, DV, DK), dtype_name(buffers["dseed"].dtype), int(device)), assumed_align=4).mark_layout_dynamic(
                        leading_dim=3
                    )
                    if buffers["dseed"] is not None
                    else None
                ),
                chain_states[4] if buffers["dcomposed"] is not None else None,
                from_dlpack(buffers["dstate0"], assumed_align=16).mark_layout_dynamic(leading_dim=3) if buffers["dstate0"] is not None else None,
                from_dlpack(buffers["seed_row_base"], assumed_align=4).mark_layout_dynamic() if buffers["seed_row_base"] is not None else None,
            ]
            ragged_placeholders += [int(ragged_pieces), from_dlpack(ragged_enable, assumed_align=4).mark_layout_dynamic()]
        gate_align = 4 * (gate_dtype.width // 8)
        post_placeholders = [
            from_dlpack(buffer, assumed_align=gate_align).mark_layout_dynamic(leading_dim=2) if buffer is not None else None for buffer in post_buffers[:2]
        ] + [
            from_dlpack(buffer, assumed_align=4).mark_layout_dynamic(leading_dim=len(buffer.shape) - 1) if buffer is not None else None
            for buffer in post_buffers[2:]
        ]
        fold_update, fold_transition, fold_seed, fold_composed = fold_buffers
        fold_placeholders = [None] * 4
        if fold_update is not None:
            fold_placeholders = [
                from_dlpack(DeviceView(256, (1, gate.shape[1], DV, DK), "float32", int(device)), assumed_align=16).mark_layout_dynamic(leading_dim=3),
                from_dlpack(DeviceView(256, (1, gate.shape[1], DK, DK), "float32", int(device)), assumed_align=16).mark_layout_dynamic(leading_dim=3),
                (
                    from_dlpack(DeviceView(256, (1, gate.shape[1], DV, DK), dtype_name(fold_seed.dtype), int(device)), assumed_align=4).mark_layout_dynamic(
                        leading_dim=3
                    )
                    if fold_seed is not None
                    else None
                ),
                from_dlpack(DeviceView(256, (1, gate.shape[1], DV, DK), dtype_name(fold_composed.dtype), int(device)), assumed_align=4).mark_layout_dynamic(
                    leading_dim=3
                ),
            ]
        compiled = (compile_cached if compile_host is None else compile_host)(
            uncut_backward_host,
            int(b_t),
            io_dtype,
            bool(recompute),
            bool(recompute_orders),
            bool(coarse),
            bool(bwd_orders),
            recompute_cfg,
            bprop_cfg,
            cutlass.Int32(int(b_t)),
            cutlass.Int32(int(seed_span_tokens or seed_every_n_tokens) // int(b_t)),
            cutlass.Int32(int(seed_every_n_tokens)),
            float(scale),
            from_dlpack(q, assumed_align=16).mark_layout_dynamic(leading_dim=2),
            from_dlpack(k, assumed_align=16).mark_layout_dynamic(leading_dim=2),
            from_dlpack(v, assumed_align=16).mark_layout_dynamic(leading_dim=2),
            from_dlpack(do, assumed_align=16).mark_layout_dynamic(leading_dim=2),
            from_dlpack(dq, assumed_align=16).mark_layout_dynamic(leading_dim=2),
            from_dlpack(dk, assumed_align=16).mark_layout_dynamic(leading_dim=2),
            from_dlpack(dv, assumed_align=16).mark_layout_dynamic(leading_dim=2),
            from_dlpack(gate, assumed_align=16).mark_layout_dynamic(leading_dim=2),
            from_dlpack(gate, assumed_align=4).mark_layout_dynamic(leading_dim=2) if gate_main else None,
            from_dlpack(beta, assumed_align=4).mark_layout_dynamic(leading_dim=1),
            from_dlpack(a_log, assumed_align=4).mark_layout_dynamic() if a_log is not None else None,
            from_dlpack(dt_bias, assumed_align=16).mark_layout_dynamic(leading_dim=len(dt_bias.shape) - 1) if dt_bias is not None else None,
            from_dlpack(cu_seqlens, assumed_align=8 if str(cu_seqlens.dtype).endswith("int64") else 4).mark_layout_dynamic(),
            from_dlpack(checkpoints, assumed_align=16).mark_layout_dynamic(leading_dim=3),
            from_dlpack(seed_checkpoints, assumed_align=16).mark_layout_dynamic(leading_dim=3) if coarse else None,
            from_dlpack(state_in, assumed_align=16).mark_layout_dynamic(leading_dim=3) if state_in is not None else None,
            from_dlpack(composed, assumed_align=16).mark_layout_dynamic(leading_dim=3) if composed is not None else None,
            from_dlpack(dgate, assumed_align=16).mark_layout_dynamic(leading_dim=2),
            from_dlpack(dbeta, assumed_align=4).mark_layout_dynamic(leading_dim=1),
            from_dlpack(dstate0, assumed_align=16).mark_layout_dynamic(leading_dim=3) if dstate0 is not None else None,
            from_dlpack(dstate_in, assumed_align=16).mark_layout_dynamic(leading_dim=3) if dstate_in is not None else None,
            from_dlpack(dcomposed, assumed_align=16).mark_layout_dynamic(leading_dim=3) if dcomposed is not None else None,
            work_items_placeholder,
            from_dlpack(work_count, assumed_align=4).mark_layout_dynamic(),
            series_items_placeholder,
            from_dlpack(series_count, assumed_align=4).mark_layout_dynamic() if recompute else None,
            from_dlpack(scheduler_all, assumed_align=4).mark_layout_dynamic(),
            from_dlpack(scheduler_all, assumed_align=4).mark_layout_dynamic() if recompute and (recompute_orders or coarse) else None,
            from_dlpack(scheduler_all, assumed_align=4).mark_layout_dynamic() if bwd_orders else None,
            from_dlpack(scheduler_recompute, assumed_align=4).mark_layout_dynamic(),
            from_dlpack(scheduler_bwd, assumed_align=4).mark_layout_dynamic(),
            from_dlpack(recompute_words, assumed_align=128).mark_layout_dynamic() if recompute else None,
            from_dlpack(bprop_words, assumed_align=128).mark_layout_dynamic(),
            from_dlpack(dstate_scratch, assumed_align=16).mark_layout_dynamic(),
            from_dlpack(dstate_snapshot, assumed_align=16).mark_layout_dynamic(leading_dim=3) if dstate_snapshot is not None else None,
            cuda.CUstream(int(stream)),
            from_dlpack(item_limit_word, assumed_align=16).mark_layout_dynamic() if item_limit_word is not None else None,
            float(gate_lower_bound),
            *post_placeholders,
            fold_rows,
            *fold_placeholders,
            *tail_constexprs,
            *tail_placeholders,
            *ragged_constexprs,
            *ragged_placeholders,
            cache_key=repr((__name__, disk_key)),
            symbol="frost_la_kda_uncut_backward_f16",
            options="--enable-tvm-ffi --opt-level 2",
        )
        if compile_host is None:
            uncut_backward_cache[key] = compiled
        return compiled
    return uncut_backward_cache[key]


def run_uncut_backward(
    compiled,
    *,
    log_gate,
    safe_gate,
    q,
    k,
    v,
    do,
    dq,
    dk,
    dv,
    gate,
    beta,
    a_log,
    dt_bias,
    cu_seqlens,
    checkpoints,
    seed_checkpoints,
    state_in,
    composed=None,
    dgate,
    dbeta,
    dstate0,
    dstate_in,
    dcomposed=None,
    work_items,
    work_count,
    series_items,
    series_count,
    scheduler_all,
    scheduler_recompute,
    scheduler_bwd,
    recompute_words,
    bprop_words,
    dstate_scratch,
    b_t,
    recompute,
    recompute_orders,
    coarse,
    bwd_orders,
    seed_span_tokens,
    seed_every_n_tokens,
    scale,
    stream,
    item_limit_word=None,
    dstate_snapshot=None,
    tail_scalars=(),
    tail_buffers=(),
    post_buffers=(None,) * 14,
    fold_buffers=(None,) * 4,
    ragged_enable=None,
    ragged_scalars=(),
    ragged_buffers=(),
) -> None:
    """Replay the uncut backward: one crossing into the DSL.  The plan validated the contract at build, so nothing here
    raises."""
    cpp_launcher.launch(
        compiled,
        int(b_t),
        int(seed_span_tokens or seed_every_n_tokens) // int(b_t),
        int(seed_every_n_tokens),
        float(scale),
        q,
        k,
        v,
        do,
        dq,
        dk,
        dv,
        gate,
        gate if not log_gate and not safe_gate else None,
        beta,
        a_log,
        dt_bias,
        cu_seqlens,
        checkpoints,
        seed_checkpoints if coarse else None,
        state_in,
        composed,
        dgate,
        dbeta,
        dstate0,
        dstate_in,
        dcomposed,
        work_items,
        work_count,
        series_items if recompute else None,
        series_count if recompute else None,
        scheduler_all,
        scheduler_all if recompute and (recompute_orders or coarse) else None,
        scheduler_all if bwd_orders else None,
        scheduler_recompute,
        scheduler_bwd,
        recompute_words if recompute else None,
        bprop_words,
        dstate_scratch,
        dstate_snapshot,
        cuda.CUstream(int(stream)),
        item_limit_word,
        *post_buffers,
        *fold_buffers,
        *tail_scalars,
        *tail_buffers,
        *((*ragged_scalars, *ragged_buffers, ragged_enable) if ragged_buffers else ()),
    )


SUMMARY_TAIL_BUFFERS = (
    "cu_pieces",
    "main_rows",
    "summary_rows",
    "main_count",
    "summary_count",
    "work_items",
    "scheduler_all",
    "scheduler_m",
    "scheduler_summary",
    "recompute_m_words",
    "bprop_summary_words",
    "state_m_main",
    "state_m_chain",
    "state_g",
    "state_g_chain",
    "dstate_in",
    "dstate0",
)

uncut_summary_backward_cache = {}
SUMMARY_BWD_PROLOGUE_ONLY = 1
SUMMARY_BWD_RECURRENCE_ONLY = 2


@cute.jit
def uncut_summary_backward_host(
    io_dtype: cutlass.Constexpr,
    b_t: cutlass.Constexpr[int],
    num_sms: cutlass.Constexpr[int],
    bprop_summary_cfg: cutlass.Constexpr,
    transition_cfg: cutlass.Constexpr,
    transition_rows: cutlass.Constexpr[int],
    scale: cutlass.Float32,
    q: cute.Tensor,
    k: cute.Tensor,
    do: cute.Tensor,
    gate: cute.Tensor,
    beta: cute.Tensor,
    a_log: Optional[cute.Tensor],
    dt_bias: Optional[cute.Tensor],
    cu_seqlens: cute.Tensor,
    dstate0: cute.Tensor,
    dstate_in: Optional[cute.Tensor],
    work_items: cute.Tensor,
    work_count: cute.Tensor,
    scheduler: cute.Tensor,
    scheduler_all: cute.Tensor,
    workspace: cute.Tensor,
    dstate_scratch: cute.Tensor,
    transition_m: Optional[cute.Tensor],
    transition_m_chain: Optional[cute.Tensor],
    transition: Optional[cute.Tensor],
    scheduler_transition: Optional[cute.Tensor],
    transition_words: Optional[cute.Tensor],
    stream: cuda.CUstream,
    item_limit_word: Optional[cute.Tensor] = None,
    proof_phase: cutlass.Int32 = cutlass.Int32(0),
    proof_offsets: Optional[cute.Tensor] = None,
    tail_unit_chunks: cutlass.Constexpr[int] = 0,
    tail_chain_rows: cutlass.Constexpr[int] = 0,
    tail_transition_cfg: cutlass.Constexpr = None,
    tail_bprop_summary_cfg: cutlass.Constexpr = None,
    tail_pieces: cutlass.Int32 = 0,
    tail_num_seqs: cutlass.Int32 = 0,
    tail_batch_base: cutlass.Int32 = 0,
    tail_first_head_lo: cutlass.Int32 = 0,
    tail_cu_pieces: Optional[cute.Tensor] = None,
    tail_main_rows: Optional[cute.Tensor] = None,
    tail_summary_rows: Optional[cute.Tensor] = None,
    tail_main_count: Optional[cute.Tensor] = None,
    tail_summary_count: Optional[cute.Tensor] = None,
    tail_work_items: Optional[cute.Tensor] = None,
    tail_scheduler_all: Optional[cute.Tensor] = None,
    tail_scheduler_m: Optional[cute.Tensor] = None,
    tail_scheduler_summary: Optional[cute.Tensor] = None,
    tail_recompute_m_words: Optional[cute.Tensor] = None,
    tail_bprop_summary_words: Optional[cute.Tensor] = None,
    tail_state_m_main: Optional[cute.Tensor] = None,
    tail_state_m_chain: Optional[cute.Tensor] = None,
    tail_state_g: Optional[cute.Tensor] = None,
    tail_state_g_chain: Optional[cute.Tensor] = None,
    tail_dstate_in: Optional[cute.Tensor] = None,
    tail_dstate0: Optional[cute.Tensor] = None,
) -> None:
    """One compiled launch of the backward summary node without a chain of its own."""
    gate_sms = num_sms if cutlass.const_expr(item_limit_word is not None) else 0
    heads_out = cutlass.Int32(gate.shape[1])
    run_prologue = cutlass.Boolean(True)
    run_recurrence = cutlass.Boolean(True)
    if cutlass.const_expr(bprop_summary_cfg.proof_one_wave):
        run_prologue = proof_phase != cutlass.Int32(SUMMARY_BWD_RECURRENCE_ONLY)
        run_recurrence = proof_phase != cutlass.Int32(SUMMARY_BWD_PROLOGUE_ONLY)
    if run_prologue:
        proof_state = None
        if cutlass.const_expr(bprop_summary_cfg.proof_chunk):
            proof_state = dstate_scratch
        if cutlass.const_expr(bprop_summary_cfg.joined_proof_chunks):
            proof_state = dstate0
        kda_bprop_summary_f16.prologue(
            io_dtype,
            b_t,
            True,
            q,
            k,
            gate,
            do,
            cu_seqlens,
            work_count,
            work_items,
            scheduler_all,
            workspace,
            stream,
            item_limit_word,
            gate_sms,
            num_ctas=num_sms if cutlass.const_expr(bprop_summary_cfg.proof_one_wave) else 0,
            skip_empty_prefix=bprop_summary_cfg.skip_empty_prefix,
            proof_state=proof_state,
            proof_signal_slot=bprop_summary_cfg.proof_signal_slot,
            end_pad=bprop_summary_cfg.joined_proof_chunks * b_t,
            screen_proof_gates=bprop_summary_cfg.screen_proof_gates,
            finite_scan_blocks=bprop_summary_cfg.finite_scan_blocks,
            proof_offsets=proof_offsets,
            proof_context=bprop_summary_cfg.proof_context_chunks * b_t,
        )
    if run_recurrence:
        kda_bprop_summary_f16.host(
            bprop_summary_cfg,
            heads_out // cutlass.Int32(q.shape[1]),
            heads_out // cutlass.Int32(k.shape[1]),
            a_log,
            dt_bias,
            beta,
            cu_seqlens,
            dstate0,
            dstate_in,
            None,
            work_items,
            work_count,
            scheduler,
            workspace,
            dstate_scratch,
            scale,
            stream,
        )
    if cutlass.const_expr(transition_m is not None):
        kda_recompute_f16.prologue(
            io_dtype,
            b_t,
            True,
            False,
            k,
            k,
            gate,
            None,
            cu_seqlens,
            work_count,
            work_items,
            scheduler_all,
            transition_words,
            cutlass.Int32(0),
            cutlass.Int32(0),
            stream,
            item_limit_word,
            gate_sms,
        )
        kda_recompute_f16.host(
            transition_cfg,
            k,
            k,
            gate,
            a_log,
            dt_bias,
            beta,
            cu_seqlens,
            None,
            None,
            transition_m,
            None,
            work_items,
            work_count,
            scheduler_transition,
            transition_words,
            cutlass.Int32(0),
            cutlass.Int32(0),
            stream,
        )
        launch_state_chain(
            heads_out,
            bprop_summary_cfg.d_v,
            bprop_summary_cfg.d_k,
            transition_rows,
            cutlass.Int32(1),
            True,
            True,
            False,
            False,
            True,
            True,
            cutlass.Int32(cu_seqlens.shape[0] - 1),
            None,
            transition_m_chain,
            None,
            None,
            None,
            transition,
            None,
            None,
            None,
            stream,
            None,
            item_limit_word,
        )
    if cutlass.const_expr(tail_bprop_summary_cfg is not None):
        kda_chain_backward_f16.chain_summary_backward_host(
            tail_unit_chunks,
            b_t,
            False,
            tail_transition_cfg,
            tail_bprop_summary_cfg,
            tail_bprop_summary_cfg.d_v,
            tail_bprop_summary_cfg.d_k,
            tail_chain_rows,
            tail_dstate_in is not None,
            transition is not None,
            True,
            tail_pieces,
            heads_out,
            tail_num_seqs,
            scale,
            tail_batch_base,
            tail_first_head_lo,
            q,
            k,
            do,
            gate,
            beta,
            a_log,
            dt_bias,
            cu_seqlens,
            tail_cu_pieces,
            tail_main_rows,
            tail_summary_rows,
            tail_main_count,
            tail_summary_count,
            tail_work_items,
            tail_scheduler_all,
            tail_scheduler_m,
            tail_scheduler_summary,
            tail_recompute_m_words,
            tail_bprop_summary_words,
            dstate_scratch,
            tail_state_m_main,
            tail_state_m_chain,
            tail_state_g,
            tail_state_g_chain,
            tail_dstate_in,
            tail_dstate0,
            transition,
            stream,
            item_limit_word,
        )


def build_uncut_summary_backward(
    *,
    q,
    k,
    do,
    gate,
    beta,
    a_log,
    dt_bias,
    cu_seqlens,
    dstate0,
    dstate_in,
    work_items,
    work_count,
    scheduler,
    scheduler_all,
    workspace,
    dstate_scratch,
    transition_m,
    transition,
    scheduler_transition,
    transition_words,
    transition_rows,
    num_sm,
    b_t,
    log_gate,
    safe_gate,
    gate_lower_bound,
    use_qk_l2norm,
    use_beta_sigmoid,
    allow_neg_eigval,
    scale,
    device,
    stream,
    item_limit_word=None,
    tail=None,
    tail_chain_rows=0,
    tail_scalars=(),
    tail_buffers=(),
    compile_host=None,
    publish_reverse_certificate=False,
    skip_empty_prefix=False,
    split_dstate_input=False,
    beta_loader=False,
    carry_transfer_width=64,
    prefetch_decay=False,
    late_stage_credit=False,
    proof_chunk=0,
    proof_signal_slot=0,
    proof_one_wave=False,
    publish_resident_certificate=False,
    proposal_chunks=0,
    retain_resident_inputs=False,
    contiguous_du=False,
    contiguous_dy=False,
    carry_read_ahead=False,
    joined_proof_chunks=0,
    q_state_before_a=False,
    proof_offsets=None,
    proof_context_chunks=0,
    screen_proof_gates=False,
    finite_scan_blocks=0,
):
    """Compile (cached per static config) the uncut backward summary launch over the buffers of one plan."""
    DK, DV = q.shape[2], do.shape[2]
    HO = gate.shape[1]
    if publish_reverse_certificate and (
        tail is not None
        or transition_m is not None
        or transition is not None
        or dstate_in is None
        or tuple(dstate0.shape) != tuple(dstate_in.shape)
        or dstate0.shape[0] < 2
        or DK != 128
        or DV != 128
        or get_dtype(dstate0.dtype) != cutlass.Float32
        or get_dtype(dstate_in.dtype) != cutlass.Float32
        or tuple(dstate_in.stride()[-2:]) != (DK, 1)
    ):
        raise ValueError("Reverse certificate requires matched FP32 piece states and a contiguous seed for every 128-wide piece")
    if skip_empty_prefix and (dstate_in is None or cu_seqlens.shape[0] != 2 or tail is not None or transition_m is not None or transition is not None):
        raise ValueError("Skipping an empty ordered prefix requires one internal seeded continuation without a transition")
    proof_one_wave = proof_one_wave or bool(proof_chunk) or publish_resident_certificate
    if proposal_chunks and (
        proposal_chunks < 1 or not proof_one_wave or dstate_in is not None or proof_chunk or publish_reverse_certificate
    ):
        raise ValueError("Shortened guesses belong to the seedless proposal sweep")
    if proof_one_wave and (
        tail is not None or transition_m is not None or transition is not None
        or item_limit_word is not None or work_items.shape[0] > num_sm or work_items.shape[0] != (cu_seqlens.shape[0] - 1) * HO
    ):
        raise ValueError("The reverse proof requires an ordinary work table that fits in one wave")
    if proof_chunk and (
        proof_chunk < 2 or proof_chunk % 2 != 0 or proof_chunk >= q.shape[0] // b_t or publish_reverse_certificate
        or dstate_in is not None or cu_seqlens.shape[0] != 2 or DK != 128 or DV != 128
        or tuple(dstate_scratch.shape[1:]) != (HO, DV, DK) or not 1 <= proof_signal_slot < dstate_scratch.shape[0]
        or tuple(dstate0.stride()[-2:]) != (DK, 1) or get_dtype(dstate0.dtype) != cutlass.Float32
    ):
        raise ValueError("Reverse proof retirement needs a single seedless 128-wide state and a matching proof workspace")
    if publish_resident_certificate and (
        not publish_reverse_certificate or not 2 <= dstate0.shape[0] <= 9
        or cu_seqlens.shape[0] != dstate0.shape[0] + 1
        or proof_signal_slot != dstate0.shape[0] or tuple(dstate_scratch.shape) != (proof_signal_slot + 1, HO, DV, DK)
    ):
        raise ValueError("The verifier needs a complete proof workspace with one additional verdict slot")
    if (proof_chunk or publish_resident_certificate) and (
        tuple(dstate_scratch.stride()[-2:]) != (DK, 1) or get_dtype(dstate_scratch.dtype) != cutlass.Float32
    ):
        raise ValueError("Reverse proof uses contiguous FP32 state rows")
    if joined_proof_chunks and (
        joined_proof_chunks < 1 or not proof_one_wave or proof_chunk or proposal_chunks or publish_reverse_certificate
        or dstate_in is not None or DK != 128 or DV != 128
        or not 2 <= proof_signal_slot <= 8 or proof_signal_slot != cu_seqlens.shape[0] - 1
        or tuple(dstate0.shape) != (proof_signal_slot + 1, HO, DV, DK)
        or tuple(dstate_scratch.shape) != (proof_signal_slot, HO, DV, DK)
        or any(tuple(view.stride()[-2:]) != (DK, 1) or get_dtype(view.dtype) != cutlass.Float32 for view in (dstate0, dstate_scratch))
    ):
        raise ValueError("The joined proof needs a seedless one-wave table, FP32 snapshots and an extra verdict slot")
    if screen_proof_gates and (not joined_proof_chunks or not safe_gate or not log_gate):
        raise ValueError("Gate screening applies to the joined proof's bounded log gates")
    if finite_scan_blocks and (
        not joined_proof_chunks or finite_scan_blocks not in (32, 64, 96, 128) or dtype_name(do.dtype) != "bfloat16"
        or tuple(do.stride()) != (HO * DV, DV, 1)
    ):
        raise ValueError("The finite scan uses the joined proof's contiguous BF16 dO image")
    if proof_offsets is not None and (
        not proof_chunk or not 0 < proof_context_chunks < q.shape[0] // (2 * b_t)
        or q.shape[0] % b_t or tuple(proof_offsets.shape) != (proof_signal_slot + 1,)
        or dtype_name(proof_offsets.dtype) != dtype_name(cu_seqlens.dtype)
    ):
        raise ValueError("The resident reverse proof needs a matching internal offset table and context length")
    if not safe_gate:
        a_log = None
        dt_bias = None
    io_dtype = get_dtype(q.dtype)
    gate_dtype = get_dtype(gate.dtype)
    disk_key = (
        str(q.dtype),
        str(gate.dtype),
        str(beta.dtype),
        str(a_log.dtype) if a_log is not None else "none",
        str(dt_bias.dtype) if dt_bias is not None else "none",
        str(cu_seqlens.dtype),
        str(dstate0.dtype),
        str(dstate_in.dtype) if dstate_in is not None else "none",
        str(transition.dtype) if transition is not None else "none",
        transition_m is not None,
        int(transition_rows),
        int(num_sm),
        DK,
        DV,
        int(b_t),
        bool(log_gate),
        bool(safe_gate),
        float(gate_lower_bound),
        bool(use_qk_l2norm),
        bool(use_beta_sigmoid),
        bool(allow_neg_eigval),
        item_limit_word is not None,
        (int(tail.unit_chunks), int(tail_chain_rows)) if tail is not None else None,
        bool(publish_reverse_certificate),
        bool(skip_empty_prefix),
        bool(split_dstate_input),
        bool(beta_loader),
        int(carry_transfer_width) if split_dstate_input or carry_read_ahead else 32,
        bool(prefetch_decay),
        bool(late_stage_credit),
        int(proof_chunk),
        int(proof_signal_slot),
        bool(proof_one_wave),
        bool(publish_resident_certificate),
        int(proposal_chunks),
        bool(retain_resident_inputs),
        bool(contiguous_du),
        bool(contiguous_dy),
        bool(carry_read_ahead),
        int(joined_proof_chunks),
        bool(q_state_before_a),
        proof_offsets is not None,
        int(proof_context_chunks),
        bool(screen_proof_gates),
        int(finite_scan_blocks),
    )
    key = (*disk_key, int(device))
    if compile_host is not None or key not in uncut_summary_backward_cache:
        flags = dict(
            l2norm=use_qk_l2norm,
            safe_gate=safe_gate,
            gate_scale_log2=float(gate_lower_bound) * kda_bprop_f16.LOG2_E,
            log_gate=log_gate,
            beta_sigmoid=use_beta_sigmoid,
            allow_neg_eigval=allow_neg_eigval,
            max_active_clusters=num_sm,
            d_k=DK,
        )
        bprop_summary_cfg = kda_bprop_summary_f16.build_cfg(
            io_dtype, gate_dtype, use_dstate_in=dstate_in is not None, dstate_table=dstate_in is not None, d_v=DV, **flags
        )
        bprop_summary_cfg.publish_reverse_certificate = publish_reverse_certificate
        bprop_summary_cfg.skip_empty_prefix = skip_empty_prefix
        if proof_one_wave and bprop_summary_cfg.steep_mode != kda_bprop_summary_f16.STEEP_OFF:
            raise ValueError("The reverse proof uses a fixed work table with no steep-gate relaunch")
        bprop_summary_cfg.proof_chunk = proof_chunk
        bprop_summary_cfg.proof_signal_slot = proof_signal_slot
        bprop_summary_cfg.proof_one_wave = proof_one_wave
        bprop_summary_cfg.publish_resident_certificate = publish_resident_certificate
        bprop_summary_cfg.proposal_chunks = proposal_chunks
        bprop_summary_cfg.retain_resident_inputs = retain_resident_inputs
        if (contiguous_du or contiguous_dy) and (DV != 128 or bprop_summary_cfg.steep_mode != kda_bprop_summary_f16.STEEP_OFF):
            raise ValueError("Contiguous dU transfer requires the ordinary 128-value state layout")
        bprop_summary_cfg.contiguous_du = contiguous_du
        bprop_summary_cfg.contiguous_dy = contiguous_dy
        if carry_read_ahead and bprop_summary_cfg.steep_mode != kda_bprop_summary_f16.STEEP_OFF:
            raise ValueError("KDA carry read-ahead requires ordinary gate arithmetic")
        bprop_summary_cfg.carry_read_ahead = carry_read_ahead
        bprop_summary_cfg.joined_proof_chunks = joined_proof_chunks
        bprop_summary_cfg.q_state_before_a = q_state_before_a
        bprop_summary_cfg.proof_context_chunks = proof_context_chunks
        bprop_summary_cfg.screen_proof_gates = screen_proof_gates
        bprop_summary_cfg.finite_scan_blocks = finite_scan_blocks
        if split_dstate_input and (DK != 128 or DV != 128 or bprop_summary_cfg.steep_mode != kda_bprop_summary_f16.STEEP_OFF):
            raise ValueError("The split reverse carry requires a 128-wide ordinary state")
        if (split_dstate_input or carry_read_ahead) and carry_transfer_width not in (32, 64):
            raise ValueError("The split reverse carry requires a 32- or 64-column tensor-memory transfer")
        bprop_summary_cfg.split_dstate_input = split_dstate_input
        bprop_summary_cfg.carry_transfer_width = int(carry_transfer_width) if split_dstate_input or carry_read_ahead else 32
        bprop_summary_cfg.beta_loader = beta_loader
        bprop_summary_cfg.prefetch_decay = prefetch_decay
        if late_stage_credit and bprop_summary_cfg.steep_mode != kda_bprop_summary_f16.STEEP_OFF:
            raise ValueError("Moving the decay-stage write credit requires ordinary gate operands")
        bprop_summary_cfg.late_stage_credit = late_stage_credit
        transition_cfg = kda_recompute_f16.build_cfg(
            io_dtype,
            cutlass.Float32,
            gate_dtype,
            use_initial_state=False,
            store_final_state=True,
            enable_checkpoints=False,
            seed_checkpoints=False,
            seed_identity=True,
            v_is_zero=True,
            d_v=DK,
            **flags,
        )
        transition_placeholders = [None] * 5
        if transition_m is not None:
            transition_placeholders = [
                from_dlpack(transition_m, assumed_align=16).mark_layout_dynamic(leading_dim=3),
                from_dlpack(DeviceView(256, (1, HO, DK, DK), "float32", int(device)), assumed_align=16).mark_layout_dynamic(leading_dim=3),
                from_dlpack(DeviceView(256, (1, HO, DK, DK), dtype_name(transition.dtype), int(device)), assumed_align=16).mark_layout_dynamic(leading_dim=3),
                from_dlpack(scheduler_transition, assumed_align=4).mark_layout_dynamic(),
                from_dlpack(transition_words, assumed_align=128).mark_layout_dynamic(),
            ]
        tail_constexprs = ()
        tail_placeholders = ()
        if tail is not None:
            buffers = dict(zip(SUMMARY_TAIL_BUFFERS, tail_buffers))
            tail_items = from_dlpack(buffers["work_items"], assumed_align=16)
            tail_items.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1), divisibility=1)
            tail_bprop_summary_cfg = kda_bprop_summary_f16.build_cfg(io_dtype, gate_dtype, use_dstate_in=False, d_v=DV, **flags)
            tail_constexprs = (int(tail.unit_chunks), int(tail_chain_rows), transition_cfg, tail_bprop_summary_cfg)
            tail_placeholders = [
                *(cutlass.Int32(int(value)) for value in tail_scalars),
                from_dlpack(buffers["cu_pieces"], assumed_align=4).mark_layout_dynamic(),
                from_dlpack(buffers["main_rows"], assumed_align=16).mark_layout_dynamic(),
                from_dlpack(buffers["summary_rows"], assumed_align=16).mark_layout_dynamic(),
                from_dlpack(buffers["main_count"], assumed_align=4).mark_layout_dynamic(),
                from_dlpack(buffers["summary_count"], assumed_align=4).mark_layout_dynamic(),
                tail_items,
                from_dlpack(buffers["scheduler_all"], assumed_align=4).mark_layout_dynamic(),
                from_dlpack(buffers["scheduler_m"], assumed_align=4).mark_layout_dynamic(),
                from_dlpack(buffers["scheduler_summary"], assumed_align=4).mark_layout_dynamic(),
                from_dlpack(buffers["recompute_m_words"], assumed_align=128).mark_layout_dynamic(),
                from_dlpack(buffers["bprop_summary_words"], assumed_align=128).mark_layout_dynamic(),
                from_dlpack(buffers["state_m_main"], assumed_align=16).mark_layout_dynamic(leading_dim=3),
                from_dlpack(DeviceView(256, (1, HO, DK, DK), "float32", int(device)), assumed_align=16).mark_layout_dynamic(leading_dim=3),
                from_dlpack(buffers["state_g"], assumed_align=16).mark_layout_dynamic(leading_dim=3),
                from_dlpack(DeviceView(256, (1, HO, DV, DK), "float32", int(device)), assumed_align=16).mark_layout_dynamic(leading_dim=3),
                (
                    from_dlpack(DeviceView(256, (1, HO, DV, DK), dtype_name(buffers["dstate_in"].dtype), int(device)), assumed_align=4).mark_layout_dynamic(
                        leading_dim=3
                    )
                    if buffers["dstate_in"] is not None
                    else None
                ),
                from_dlpack(DeviceView(256, (1, HO, DV, DK), dtype_name(buffers["dstate0"].dtype), int(device)), assumed_align=4).mark_layout_dynamic(
                    leading_dim=3
                ),
            ]
        work_items_placeholder = from_dlpack(work_items, assumed_align=16)
        work_items_placeholder.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1), divisibility=1)
        compiled = (compile_cached if compile_host is None else compile_host)(
            uncut_summary_backward_host,
            io_dtype,
            int(b_t),
            int(num_sm),
            bprop_summary_cfg,
            transition_cfg,
            int(transition_rows),
            float(scale),
            from_dlpack(q, assumed_align=16).mark_layout_dynamic(leading_dim=2),
            from_dlpack(k, assumed_align=16).mark_layout_dynamic(leading_dim=2),
            from_dlpack(do, assumed_align=16).mark_layout_dynamic(leading_dim=2),
            from_dlpack(gate, assumed_align=16).mark_layout_dynamic(leading_dim=2),
            from_dlpack(beta, assumed_align=4).mark_layout_dynamic(leading_dim=len(beta.shape) - 1),
            from_dlpack(a_log, assumed_align=4).mark_layout_dynamic() if a_log is not None else None,
            from_dlpack(dt_bias, assumed_align=16).mark_layout_dynamic(leading_dim=len(dt_bias.shape) - 1) if dt_bias is not None else None,
            from_dlpack(cu_seqlens, assumed_align=8 if str(cu_seqlens.dtype).endswith("int64") else 4).mark_layout_dynamic(),
            from_dlpack(dstate0, assumed_align=16).mark_layout_dynamic(leading_dim=3),
            from_dlpack(dstate_in, assumed_align=16).mark_layout_dynamic(leading_dim=3) if dstate_in is not None else None,
            work_items_placeholder,
            from_dlpack(work_count, assumed_align=4).mark_layout_dynamic(),
            from_dlpack(scheduler, assumed_align=4).mark_layout_dynamic(),
            from_dlpack(scheduler_all, assumed_align=4).mark_layout_dynamic(),
            from_dlpack(workspace, assumed_align=128).mark_layout_dynamic(),
            from_dlpack(dstate_scratch, assumed_align=16).mark_layout_dynamic(),
            *transition_placeholders,
            cuda.CUstream(int(stream)),
            from_dlpack(item_limit_word, assumed_align=16).mark_layout_dynamic() if item_limit_word is not None else None,
            cutlass.Int32(0),
            from_dlpack(proof_offsets, assumed_align=4).mark_layout_dynamic() if proof_offsets is not None else None,
            *tail_constexprs,
            *tail_placeholders,
            cache_key=repr((__name__, "summary_proof_phases", disk_key)),
            symbol="frost_la_kda_uncut_summary_backward_f16",
            options="--enable-tvm-ffi --opt-level 2",
        )
        if compile_host is None:
            uncut_summary_backward_cache[key] = compiled
        return compiled
    return uncut_summary_backward_cache[key]


def run_uncut_summary_backward(
    compiled,
    *,
    q,
    k,
    do,
    gate,
    beta,
    a_log,
    dt_bias,
    cu_seqlens,
    dstate0,
    dstate_in,
    work_items,
    work_count,
    scheduler,
    scheduler_all,
    workspace,
    dstate_scratch,
    transition_m,
    transition,
    scheduler_transition,
    transition_words,
    scale,
    stream,
    item_limit_word=None,
    tail_scalars=(),
    tail_buffers=(),
    proof_phase=0,
    proof_offsets=None,
) -> None:
    """Replay the uncut backward summary: one crossing into the DSL."""
    cpp_launcher.launch(
        compiled,
        float(scale),
        q,
        k,
        do,
        gate,
        beta,
        a_log,
        dt_bias,
        cu_seqlens,
        dstate0,
        dstate_in,
        work_items,
        work_count,
        scheduler,
        scheduler_all,
        workspace,
        dstate_scratch,
        transition_m,
        transition_m,
        transition,
        scheduler_transition,
        transition_words,
        cuda.CUstream(int(stream)),
        item_limit_word,
        proof_phase,
        proof_offsets,
        *tail_scalars,
        *tail_buffers,
    )


def prepare_dense_uncut_summary_backward(scratch, buffers, reference, *, stream, **compile_args):
    """Prepare the captured dense KDA reverse summary for an implicit token extent."""
    from .kda_certified_reverse_f16 import PreparedCertifiedReverse

    return PreparedCertifiedReverse.prepare(scratch, buffers, reference, stream=stream, **compile_args)


frost_kda_regenerate_prologue.set_name_prefix("cudnn", remove_cutlass_symbol=False)
