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

"""One compiled launch for the GDN chain backward.  The head (``--opt-level 2``, the option of the T pass, the summary and
the recompute) runs the chain prologue, the T pass, the fused H and M summary and the forward state chain (M alone from the
recompute when the forward's series is passed back) and the seeded series recompute and calls the tail (``--opt-level 2``, the option
of the bprop summary and the bprop), which runs the G summary, the reverse state chain and the bprop.  The series recompute moves
ahead of the G summary (it depends only on the forward chain); the reverse chain is the one GDN kernel compiled at 2
while GDN's standalone level is 3 (same instruction count, one runtime division per CTA folded differently).  The bprop module is a constexpr argument: GDP at d_v = 64
runs the gdp_bprop_v64_f16 fork.  Every kernel, its host and the tensor placeholder each host
was compiled with are the standalone modules' own; a buffer two hosts read through different placeholder types is passed
twice, once per type (H, M and X: the summary's and recompute's mode-3 compact views against the state chain's ``(1, HO, V,
K)`` device views)."""

from typing import Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack

from cudnn import cpp_launcher
from cudnn.frost.buffers import DeviceView, probe
from cudnn.frost.compiled_cache import compile_cached

from ..common import expand, gate_bwd, head_reduce, l2norm
from ..common.host import get_dtype, family_slots
from ..common.piece_chain import chain_rows_per_cta, dtype_name, launch_state_chain
from . import gdn_bprop_summary_f16, gdn_chain_prologue_f16, gdn_recompute_f16, gdn_summary_f16, gdn_tinv_f16

from .gdn_reverse_fold_f16 import launch_fold as launch_reverse_tensor_fold

chain_backward_cache = {}

# The prepared client binds the buffers, lengths and stream dependency once.
METADATA_DYNAMIC = 0
METADATA_PREPARE = 1
METADATA_REPLAY = 2


@cute.jit
def chain_backward_head_host(
    unit_chunks: cutlass.Constexpr[int],
    b_t: cutlass.Constexpr[int],
    expand_num: cutlass.Constexpr[int],
    length_rule: cutlass.Constexpr[bool],
    compact_qdo: cutlass.Constexpr[bool],
    summary_q_step: cutlass.Constexpr[int],
    fused_h_m: cutlass.Constexpr[bool],
    series: cutlass.Constexpr[bool],
    has_chunk_factors: cutlass.Constexpr[bool],
    has_piece_transitions: cutlass.Constexpr[bool],
    tinv_cfg: cutlass.Constexpr,
    summary_cfg: cutlass.Constexpr,
    transition_cfg: cutlass.Constexpr,
    series_cfg: cutlass.Constexpr,
    dim_v: cutlass.Constexpr[int],
    dim_k: cutlass.Constexpr[int],
    chain_rows: cutlass.Constexpr[int],
    has_seed: cutlass.Constexpr[bool],
    tail: cutlass.Constexpr[bool],
    pieces: cutlass.Int32,
    heads_out: cutlass.Int32,
    num_seqs: cutlass.Int32,
    series_span_chunks: cutlass.Int32,
    checkpoint_every_n: cutlass.Int32,
    seed_every_n: cutlass.Int32,
    batch_base: cutlass.Int32,
    first_head_lo: cutlass.Int32,
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    do: cute.Tensor,
    gate: cute.Tensor,
    beta: cute.Tensor,
    a_log: Optional[cute.Tensor],
    dt_bias: Optional[cute.Tensor],
    cu_seqlens: cute.Tensor,
    cu_pieces: cute.Tensor,
    main_rows: cute.Tensor,
    summary_rows: cute.Tensor,
    main_count: cute.Tensor,
    summary_count: cute.Tensor,
    work_items: cute.Tensor,
    work_items_summary: cute.Tensor,
    series_items: Optional[cute.Tensor],
    series_count: Optional[cute.Tensor],
    recompute_items: Optional[cute.Tensor],
    recompute_count: Optional[cute.Tensor],
    scheduler_all: cute.Tensor,
    scheduler_recompute: cute.Tensor,
    scheduler_m: cute.Tensor,
    scheduler_series: cute.Tensor,
    tinv_words: Optional[cute.Tensor],
    tinv_rows: Optional[cute.Tensor],
    tinv_row_count: Optional[cute.Tensor],
    summary_words: Optional[cute.Tensor],
    recompute_m_words: cute.Tensor,
    series_words: Optional[cute.Tensor],
    bprop_summary_words: cute.Tensor,
    bprop_words: cute.Tensor,
    checkpoints: cute.Tensor,
    dq: cute.Tensor,
    dk: cute.Tensor,
    dv: cute.Tensor,
    summary_q: cute.Tensor,
    summary_do: cute.Tensor,
    tinv: cute.Tensor,
    state_h_summary: Optional[cute.Tensor],
    state_m_main: cute.Tensor,
    state_h_chain: Optional[cute.Tensor],
    state_m_chain: Optional[cute.Tensor],
    state_x_chain: Optional[cute.Tensor],
    seed: Optional[cute.Tensor],
    composed: Optional[cute.Tensor],
    state_x_series: Optional[cute.Tensor],
    seed_checkpoints: Optional[cute.Tensor],
    seed_row_base: Optional[cute.Tensor],
    stream: cuda.CUstream,
    k_slots: cutlass.Constexpr[int] = 1,
    v_slots: cutlass.Constexpr[int] = 1,
    tail_enable: Optional[cute.Tensor] = None,
    bprop: cutlass.Constexpr = None,
    has_piece_state_grads: cutlass.Constexpr[bool] = False,
    bwd_summary_cfg: cutlass.Constexpr = None,
    bprop_cfg: cutlass.Constexpr = None,
    has_dseed: cutlass.Constexpr[bool] = False,
    scale: cutlass.Float32 = 0.0,
    state_g: Optional[cute.Tensor] = None,
    state_dx_end: Optional[cute.Tensor] = None,
    dseed: Optional[cute.Tensor] = None,
    dcomposed: Optional[cute.Tensor] = None,
    dgate: Optional[cute.Tensor] = None,
    dbeta: Optional[cute.Tensor] = None,
    dstate0: Optional[cute.Tensor] = None,
    inv_q: Optional[cute.Tensor] = None,
    inv_k: Optional[cute.Tensor] = None,
    scheduler_summary: Optional[cute.Tensor] = None,
    scheduler_bwd: Optional[cute.Tensor] = None,
    fold_rows: cutlass.Constexpr[int] = 0,
    fold_update: Optional[cute.Tensor] = None,
    fold_transition: Optional[cute.Tensor] = None,
    fold_seed: Optional[cute.Tensor] = None,
    fold_composed: Optional[cute.Tensor] = None,
    pack_q: Optional[cute.Tensor] = None,
    pack_q_x: Optional[cute.Tensor] = None,
    pack_do: Optional[cute.Tensor] = None,
    pack_do_x: Optional[cute.Tensor] = None,
    l2norm_k_slots: cutlass.Constexpr[int] = 1,
    l2norm_k_expand_num: cutlass.Constexpr[int] = 1,
    l2norm_q: Optional[cute.Tensor] = None,
    l2norm_k: Optional[cute.Tensor] = None,
    l2norm_inv_q: Optional[cute.Tensor] = None,
    l2norm_inv_k: Optional[cute.Tensor] = None,
    l2norm_eps: cutlass.Float32 = l2norm.L2_NORM_EPS,
    gate_blocks: cutlass.Int32 = 0,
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
    gather_dq_src: Optional[cute.Tensor] = None,
    gather_dq: Optional[cute.Tensor] = None,
    m_count: Optional[cute.Tensor] = None,
) -> None:
    if cutlass.const_expr(fold_update is not None):
        if cutlass.const_expr(fold_seed is not None):
            fold_seed = cute.make_tensor(
                fold_seed.iterator + (cutlass.Int32(fold_seed.shape[0]) - cutlass.Int32(1)) * fold_seed.stride[0],
                cute.make_layout((fold_composed.shape[0], fold_seed.shape[1], fold_seed.shape[2], fold_seed.shape[3]), stride=fold_seed.stride),
            )
        launch_state_chain(
            heads_out,
            dim_v,
            dim_k,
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
    if cutlass.const_expr(pack_do is not None):
        pack_chunks = cutlass.Int64(pack_do_x.shape[0]) * cutlass.Int64(pack_do.shape[1]) * cutlass.Int64(bprop_cfg.d_v // 2) // cutlass.Int64(4)
        if cutlass.const_expr(pack_q is not None):
            q_chunks = cutlass.Int64(pack_q_x.shape[0]) * cutlass.Int64(pack_q.shape[1]) * cutlass.Int64(bprop_cfg.d_k // 2) // cutlass.Int64(4)
            pack_chunks = pack_chunks + q_chunks
        expand.pack_bwd_launch(
            pack_q is not None,
            expand_num,
            cutlass.Int32(pack_q.shape[1]) if cutlass.const_expr(pack_q is not None) else cutlass.Int32(1),
            bprop_cfg.d_k // 2 if cutlass.const_expr(pack_q is not None) else 4,
            cutlass.Int32(pack_do.shape[1]),
            bprop_cfg.d_v // 2,
            pack_q if cutlass.const_expr(pack_q is not None) else pack_do,
            pack_q_x if cutlass.const_expr(pack_q is not None) else pack_do_x,
            pack_do,
            pack_do_x,
            cutlass.Int32((pack_chunks + cutlass.Int64(expand.BLOCK - 1)) // cutlass.Int64(expand.BLOCK)),
            stream,
        )
    if cutlass.const_expr(l2norm_q is not None):
        cta_rows = l2norm.THREADS_PER_CTA // l2norm.FWD_LANES * l2norm.FWD_ROWS_PER_GROUP
        q_rows = cutlass.Int32(q.shape[0]) * cutlass.Int32(q.shape[1])
        qk_rows = q_rows + cutlass.Int32(k.shape[0]) * cutlass.Int32(k.shape[1])
        l2norm.l2norm_qk_launch(
            l2norm_q,
            l2norm_k,
            q,
            k,
            l2norm_inv_q,
            l2norm_inv_k,
            q_rows,
            qk_rows,
            cutlass.Int32(q.shape[1]),
            cutlass.Int32(k.shape[1]),
            (qk_rows + cutlass.Int32(cta_rows - 1)) // cutlass.Int32(cta_rows),
            bprop_cfg.d_k,
            expand_num if cutlass.const_expr(pack_do is not None) else 1,
            expand_num - 1 if cutlass.const_expr(pack_do is not None) else 0,
            pack_do is not None,
            l2norm_k_slots,
            l2norm_k_expand_num,
            stream,
            l2norm_eps,
        )
    cu_full = None
    if cutlass.const_expr(tail):
        cu_full = cu_seqlens
        cu_seqlens = cute.make_tensor(cu_seqlens.iterator + batch_base, cute.make_layout((num_seqs + cutlass.Int32(1),), stride=(1,)))
        if cutlass.const_expr(seed is not None):
            seed = cute.make_tensor(
                seed.iterator + batch_base * seed.stride[0], cute.make_layout((num_seqs, seed.shape[1], seed.shape[2], seed.shape[3]), stride=seed.stride)
            )
    gdn_chain_prologue_f16.chain_prologue(
        pieces,
        unit_chunks,
        b_t,
        expand_num,
        length_rule,
        tinv_cfg.num_sm,
        heads_out,
        compact_qdo,
        summary_q_step,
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
        scheduler_all,
        series_items,
        series_count,
        tinv_words,
        tinv_rows,
        tinv_row_count,
        summary_words,
        None,
        recompute_m_words,
        series_words,
        None,
        bprop_summary_words,
        bprop_words,
        q,
        k,
        v,
        None,
        do,
        checkpoints,
        dq,
        dk,
        dv,
        summary_q,
        summary_do,
        tinv,
        stream,
        k_slots,
        v_slots,
        tail=tail,
        first_head_lo=first_head_lo,
        cu_full=cu_full,
        batch_base=batch_base,
        seed_every_n=seed_every_n,
        seed_row_base=seed_row_base,
        tail_enable=tail_enable,
        m_count=m_count,
        summary_skip=0 if cutlass.const_expr(fused_h_m) else -1,
    )
    if cutlass.const_expr(not has_chunk_factors):
        gdn_tinv_f16.host(tinv_cfg, False, k, tinv_words, gate, a_log, dt_bias, beta, cu_pieces, tinv, tinv_rows, tinv_row_count, stream)
    if cutlass.const_expr(fused_h_m):
        gdn_summary_f16.host(
            summary_cfg,
            k,
            v,
            gate,
            a_log,
            dt_bias,
            cu_pieces,
            tinv,
            None,
            None,
            state_h_summary,
            state_m_main,
            work_items_summary,
            summary_count,
            scheduler_recompute,
            summary_words,
            stream,
        )
        launch_state_chain(
            heads_out,
            dim_v,
            dim_k,
            chain_rows,
            pieces,
            False,
            False,
            has_seed,
            False,
            False,
            True,
            num_seqs,
            state_h_chain,
            state_m_chain,
            state_x_chain,
            seed,
            None,
            None,
            main_rows,
            None,
            composed,
            stream,
            mTailEnable=tail_enable,
            first_head_lo=first_head_lo,
        )
    else:
        if cutlass.const_expr(not has_piece_transitions):
            gdn_recompute_f16.host(
                transition_cfg,
                k,
                k,
                gate,
                a_log,
                dt_bias,
                cu_pieces,
                None,
                None,
                state_m_main,
                None,
                tinv,
                work_items_summary,
                m_count if cutlass.const_expr(m_count is not None) else summary_count,
                scheduler_m,
                cutlass.Int32(0),
                cutlass.Int32(0),
                recompute_m_words,
                stream,
            )
    if cutlass.const_expr(series):
        gdn_recompute_f16.host(
            series_cfg,
            k,
            v,
            gate,
            a_log,
            dt_bias,
            cu_pieces,
            state_x_series,
            None,
            None,
            seed_checkpoints,
            tinv,
            recompute_items,
            recompute_count,
            scheduler_series,
            checkpoint_every_n,
            seed_every_n,
            series_words,
            stream,
            seed_row_base,
        )
    if cutlass.const_expr(bprop_cfg is not None):
        chain_backward_tail_host(
            bprop,
            has_piece_state_grads,
            bwd_summary_cfg,
            bprop_cfg,
            dim_v,
            dim_k,
            chain_rows,
            has_dseed,
            tail,
            pieces,
            heads_out,
            num_seqs,
            scale,
            batch_base,
            first_head_lo,
            summary_q,
            k,
            gate,
            a_log,
            dt_bias,
            summary_do,
            cu_pieces,
            main_rows,
            state_g,
            state_m_chain,
            state_dx_end,
            dseed,
            dcomposed,
            q,
            v,
            beta,
            do,
            dq,
            dk,
            dv,
            dgate,
            dbeta,
            dstate0,
            inv_q,
            inv_k,
            tinv,
            work_items_summary,
            summary_count,
            scheduler_summary,
            bprop_summary_words,
            work_items,
            main_count,
            scheduler_bwd,
            bprop_words,
            stream,
            tail_enable,
        )
    if cutlass.const_expr(gate_bwd_dgate is not None):
        gate_tokens = cutlass.Int32(gate_bwd_dgate.shape[0])
        gate_heads = cutlass.Int32(gate_bwd_dgate.shape[1])
        gate_bwd.scalar_gate_bwd_launch(
            gate_bwd_dgate,
            gate_bwd_gate,
            gate_bwd_a_log,
            gate_bwd_dt_bias,
            gate_part_a,
            gate_part_dt,
            d_a_log,
            d_dt_bias,
            gate_tokens,
            gate_heads,
            (gate_tokens + gate_blocks - cutlass.Int32(1)) // gate_blocks,
            gate_blocks,
            (gate_heads + cutlass.Int32(gate_bwd.SCALAR_HEAD_TILE - 1)) // cutlass.Int32(gate_bwd.SCALAR_HEAD_TILE),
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
    if cutlass.const_expr(gather_dq is not None):
        gather_chunks = cutlass.Int64(gather_dq.shape[0]) * cutlass.Int64(gather_dq.shape[1]) * cutlass.Int64(bprop_cfg.d_k // 2) // cutlass.Int64(4)
        expand.gather_dq_launch(
            expand_num,
            cutlass.Int32(gather_dq.shape[1]),
            bprop_cfg.d_k // 2,
            gather_dq_src,
            gather_dq,
            cutlass.Int32((gather_chunks + cutlass.Int64(expand.BLOCK - 1)) // cutlass.Int64(expand.BLOCK)),
            stream,
        )


@cute.jit
def chain_backward_tail_host(
    bprop: cutlass.Constexpr,
    has_piece_state_grads: cutlass.Constexpr[bool],
    summary_cfg: cutlass.Constexpr,
    bprop_cfg: cutlass.Constexpr,
    dim_v: cutlass.Constexpr[int],
    dim_k: cutlass.Constexpr[int],
    chain_rows: cutlass.Constexpr[int],
    has_seed: cutlass.Constexpr[bool],
    tail: cutlass.Constexpr[bool],
    pieces: cutlass.Int32,
    heads_out: cutlass.Int32,
    num_seqs: cutlass.Int32,
    scale: cutlass.Float32,
    batch_base: cutlass.Int32,
    first_head_lo: cutlass.Int32,
    summary_q: cute.Tensor,
    k: cute.Tensor,
    gate: cute.Tensor,
    a_log: Optional[cute.Tensor],
    dt_bias: Optional[cute.Tensor],
    summary_do: cute.Tensor,
    cu_pieces: cute.Tensor,
    main_rows: cute.Tensor,
    state_g: cute.Tensor,
    state_m_chain: cute.Tensor,
    state_dx_end: cute.Tensor,
    seed: Optional[cute.Tensor],
    dcomposed: Optional[cute.Tensor],
    q: cute.Tensor,
    v: cute.Tensor,
    beta: cute.Tensor,
    do: cute.Tensor,
    dq: cute.Tensor,
    dk: cute.Tensor,
    dv: cute.Tensor,
    dgate: cute.Tensor,
    dbeta: cute.Tensor,
    dstate0: Optional[cute.Tensor],
    inv_q: Optional[cute.Tensor],
    inv_k: Optional[cute.Tensor],
    tinv: cute.Tensor,
    work_items_summary: cute.Tensor,
    summary_count: cute.Tensor,
    scheduler_summary: cute.Tensor,
    bprop_summary_words: cute.Tensor,
    work_items: cute.Tensor,
    main_count: cute.Tensor,
    scheduler_bwd: cute.Tensor,
    bprop_words: cute.Tensor,
    stream: cuda.CUstream,
    tail_enable: Optional[cute.Tensor] = None,
) -> None:
    if cutlass.const_expr(tail):
        if cutlass.const_expr(seed is not None):
            seed = cute.make_tensor(
                seed.iterator + batch_base * seed.stride[0], cute.make_layout((num_seqs, seed.shape[1], seed.shape[2], seed.shape[3]), stride=seed.stride)
            )
        if cutlass.const_expr(dstate0 is not None):
            dstate0 = cute.make_tensor(
                dstate0.iterator + batch_base * dstate0.stride[0],
                cute.make_layout((num_seqs, dstate0.shape[1], dstate0.shape[2], dstate0.shape[3]), stride=dstate0.stride),
            )
    if cutlass.const_expr(not has_piece_state_grads):
        gdn_bprop_summary_f16.host(
            summary_cfg,
            summary_q,
            k,
            gate,
            a_log,
            dt_bias,
            summary_do,
            cu_pieces,
            state_g,
            None,
            None,
            tinv,
            work_items_summary,
            summary_count,
            scheduler_summary,
            scale,
            bprop_summary_words,
            stream,
        )
    launch_state_chain(
        heads_out,
        dim_v,
        dim_k,
        chain_rows,
        pieces,
        True,
        True,
        has_seed,
        False,
        False,
        True,
        num_seqs,
        state_g,
        state_m_chain,
        state_dx_end,
        seed,
        None,
        None,
        main_rows,
        None,
        dcomposed,
        stream,
        mTailEnable=tail_enable,
        first_head_lo=first_head_lo,
    )
    bprop.host(
        bprop_cfg,
        q,
        k,
        v,
        gate,
        a_log,
        dt_bias,
        beta,
        dgate,
        dbeta,
        do,
        dq,
        dk,
        dv,
        cu_pieces,
        dstate0,
        state_dx_end,
        None,
        inv_q,
        inv_k,
        tinv,
        work_items,
        main_count,
        scheduler_bwd,
        scale,
        bprop_words,
        stream,
    )


def build_configs(
    bprop_module,
    io_dtype,
    summary_dtype,
    transition_dtype,
    series_dtype,
    *,
    fused_h_m,
    series,
    coarse,
    use_dstate0,
    fused_l2norm,
    num_sm,
    log_gate,
    safe_gate,
    beta_sigmoid,
    allow_neg_eigval,
    d_k,
    d_v,
    expand_num,
    k_slots,
    v_slots,
    beta_slots,
    skip_first_m=False,
):
    tinv_cfg = gdn_tinv_f16.build_cfg(
        io_dtype,
        num_sm=num_sm,
        log_gate=log_gate,
        safe_gate=safe_gate,
        beta_sigmoid=beta_sigmoid,
        allow_neg_eigval=allow_neg_eigval,
        d_k=d_k,
        expand_num=expand_num,
        k_slots=k_slots,
        beta_slots=beta_slots,
    )
    summary_cfg = None
    transition_cfg = None
    if fused_h_m:
        summary_cfg = gdn_summary_f16.build_cfg(
            io_dtype,
            summary_dtype,
            max_active_clusters=num_sm,
            use_initial_state=False,
            log_gate=log_gate,
            safe_gate=safe_gate,
            d_k=d_k,
            d_v=d_v,
            expand_num=expand_num,
            k_slots=k_slots,
            v_slots=v_slots,
            skip_first_m=skip_first_m,
        )
    else:
        transition_cfg = gdn_recompute_f16.build_cfg(
            io_dtype,
            transition_dtype,
            max_active_clusters=num_sm,
            use_initial_state=False,
            store_final_state=True,
            enable_checkpoints=False,
            seed_checkpoints=False,
            log_gate=log_gate,
            safe_gate=safe_gate,
            seed_identity=True,
            v_is_zero=True,
            d_k=d_k,
            d_v=d_k,
            expand_num=expand_num,
            k_slots=k_slots,
            v_slots=v_slots,
        )
    series_cfg = None
    if series:
        series_cfg = gdn_recompute_f16.build_cfg(
            io_dtype,
            series_dtype,
            max_active_clusters=num_sm,
            use_initial_state=not coarse,
            store_final_state=False,
            enable_checkpoints=True,
            seed_checkpoints=coarse,
            log_gate=log_gate,
            safe_gate=safe_gate,
            d_k=d_k,
            d_v=d_v,
            expand_num=expand_num,
            k_slots=k_slots,
            v_slots=v_slots,
        )
    bwd_summary_cfg = gdn_bprop_summary_f16.build_cfg(
        io_dtype,
        max_active_clusters=num_sm,
        use_dstate_in=False,
        log_gate=log_gate,
        safe_gate=safe_gate,
        d_k=d_k,
        d_v=d_v,
        expand_num=expand_num,
        k_slots=k_slots,
    )
    bprop_cfg = bprop_module.build_cfg(
        io_dtype,
        max_active_clusters=num_sm,
        use_initial_state=True,
        use_dstate_in=True,
        use_dstate0=use_dstate0,
        log_gate=log_gate,
        safe_gate=safe_gate,
        beta_sigmoid=beta_sigmoid,
        allow_neg_eigval=allow_neg_eigval,
        fused_l2norm=fused_l2norm,
        d_k=d_k,
        d_v=d_v,
        expand_num=expand_num,
        tinv_source="gmem",
        k_slots=k_slots,
        v_slots=v_slots,
        beta_slots=beta_slots,
    )
    return tinv_cfg, summary_cfg, transition_cfg, series_cfg, bwd_summary_cfg, bprop_cfg


def build_chain_backward(
    *,
    bprop_module,
    q,
    k,
    v,
    do,
    gate,
    beta,
    a_log,
    dt_bias,
    cu_seqlens,
    cu_pieces,
    main_rows,
    summary_rows,
    main_count,
    summary_count,
    work_items,
    work_items_summary,
    series_items,
    series_count,
    scheduler_all,
    scheduler_recompute,
    scheduler_m,
    scheduler_series,
    scheduler_summary,
    scheduler_bwd,
    tinv_words,
    tinv_rows,
    tinv_row_count,
    summary_words,
    recompute_m_words,
    series_words,
    bprop_summary_words,
    bprop_words,
    checkpoints,
    seed_checkpoints,
    dq,
    dk,
    dv,
    dgate,
    dbeta,
    summary_q,
    summary_do,
    tinv,
    state_h,
    state_m,
    state_x,
    state_g,
    state_dx_end,
    seed,
    dseed,
    composed=None,
    dcomposed=None,
    dstate0,
    inv_q,
    inv_k,
    pieces,
    heads_out,
    num_seqs,
    unit_chunks,
    b_t,
    expand_num,
    length_rule,
    compact_qdo,
    summary_q_step,
    fused_h_m,
    series,
    coarse,
    series_span_tokens,
    seed_every_n_tokens,
    log_gate,
    safe_gate,
    use_beta_sigmoid,
    allow_neg_eigval,
    scale,
    chain_rows,
    device,
    num_sm,
    stream,
    tail=False,
    seed_row_base=None,
    tail_enable=None,
    has_chunk_factors=False,
    has_piece_transitions=False,
    has_piece_state_grads=False,
    lead_buffers=(None,) * 12,
    gate_blocks=0,
    post_buffers=(None,) * 16,
    m_count=None,
    l2norm_eps=l2norm.L2_NORM_EPS,
    compile_host=None,
):
    """Compile (cached per static config) the chain backward launch over the buffers of one plan;
    ``pieces``, ``heads_out``, ``num_seqs`` and ``l2norm_eps`` (the q/k normalize's additive epsilon) are launch arguments.
    The placeholders repeat the marks of the standalone modules' builds so every kernel compiles as it does there.
    ``has_chunk_factors`` / ``has_piece_transitions`` / ``has_piece_state_grads``: the T pass, the transition arm and the leaf
    summary are skipped, their buffers the context's."""
    DK = q.shape[2]
    DV = v.shape[-1]
    HO = gate.shape[1]
    if not safe_gate:
        a_log = None
        dt_bias = None
    io_dtype = get_dtype(q.dtype)
    has_seed = seed is not None
    has_dseed = dseed is not None
    seed_name = dtype_name(seed.dtype) if has_seed else "float32"
    dseed_name = dtype_name(dseed.dtype) if has_dseed else "float32"
    cu_align = 8 if str(cu_seqlens.dtype).endswith("int64") else 4
    k_slots = family_slots(k, expand_num, 3)
    v_slots = family_slots(v, expand_num, 3)
    beta_slots = family_slots(beta, expand_num, 2)
    fold_update, fold_transition, fold_seed, fold_composed = lead_buffers[:4]
    l2norm_k = lead_buffers[9]
    fold_rows = chain_rows_per_cta(DV, DK, 1, gate.shape[1], num_sm) if fold_update is not None else 0
    l2norm_k_slots = family_slots(l2norm_k, expand_num, 3) if l2norm_k is not None else 1
    l2norm_k_expand_num = int(l2norm_k.shape[1]) if l2norm_k is not None and len(l2norm_k.shape) == 4 else 1
    disk_key = (
        str(q.dtype),
        str(seed_checkpoints.dtype) if coarse else "none",
        str(cu_seqlens.dtype),
        str(gate.dtype),
        str(beta.dtype),
        str(a_log.dtype) if a_log is not None else "none",
        str(dt_bias.dtype) if dt_bias is not None else "none",
        str(state_x.dtype) if state_x is not None else "none",
        str(dstate0.dtype) if dstate0 is not None else "none",
        seed_name,
        dseed_name,
        composed is not None,
        dcomposed is not None,
        int(num_sm),
        DK,
        DV,
        summary_q.shape[1],
        summary_do.shape[1],
        int(unit_chunks),
        int(b_t),
        int(expand_num),
        bool(length_rule),
        bool(compact_qdo),
        int(summary_q_step),
        bool(fused_h_m),
        bool(series),
        bool(coarse),
        bool(log_gate),
        bool(safe_gate),
        bool(use_beta_sigmoid),
        bool(allow_neg_eigval),
        inv_q is not None,
        has_seed,
        has_dseed,
        int(chain_rows),
        bool(has_chunk_factors),
        bool(has_piece_transitions),
        bool(has_piece_state_grads),
        bprop_module.__name__,
        len(k.shape),
        len(v.shape),
        len(beta.shape),
        k_slots,
        v_slots,
        beta_slots,
        bool(tail),
        seed_row_base is not None,
        tail_enable is not None,
        tuple(str(buffer.dtype) if buffer is not None else None for buffer in (*lead_buffers, *post_buffers)),
        fold_rows,
        len(l2norm_k.shape) if l2norm_k is not None else 0,
        l2norm_k_slots,
        l2norm_k_expand_num,
        m_count is not None,
    )
    key = (*disk_key, int(device))
    if compile_host is not None or key not in chain_backward_cache:
        tinv_cfg, summary_cfg, transition_cfg, series_cfg, bwd_summary_cfg, bprop_cfg = build_configs(
            bprop_module,
            io_dtype,
            get_dtype(state_h.dtype) if fused_h_m else None,
            get_dtype(state_m.dtype),
            get_dtype(state_x.dtype) if series and not coarse else cutlass.Float32,
            fused_h_m=fused_h_m,
            series=series,
            coarse=coarse,
            use_dstate0=dstate0 is not None,
            fused_l2norm=inv_q is not None,
            num_sm=num_sm,
            log_gate=log_gate,
            safe_gate=safe_gate,
            beta_sigmoid=use_beta_sigmoid,
            allow_neg_eigval=allow_neg_eigval,
            d_k=DK,
            d_v=DV,
            expand_num=expand_num,
            k_slots=k_slots,
            v_slots=v_slots,
            beta_slots=beta_slots,
            skip_first_m=not has_seed and composed is None,
        )

        work_items_placeholder = from_dlpack(work_items, assumed_align=16)
        work_items_placeholder.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1), divisibility=1)
        work_items_summary_placeholder = from_dlpack(work_items_summary, assumed_align=16)
        work_items_summary_placeholder.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1), divisibility=1)
        series_items_placeholder = None
        if series_items is not None:
            series_items_placeholder = from_dlpack(series_items, assumed_align=16)
            series_items_placeholder.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1), divisibility=1)
        state_h_placeholder = None
        if fused_h_m:
            state_h_placeholder = from_dlpack(state_h, assumed_align=16)
            state_h_placeholder.mark_layout_dynamic().mark_compact_shape_dynamic(mode=3, stride_order=(0, 1, 2, 3), divisibility=DK)
        state_m_placeholder = from_dlpack(state_m, assumed_align=16)
        state_m_placeholder.mark_layout_dynamic().mark_compact_shape_dynamic(mode=3, stride_order=(0, 1, 2, 3), divisibility=DK)
        state_x_placeholder = None
        if series and not coarse:
            state_x_placeholder = from_dlpack(state_x, assumed_align=16)
            state_x_placeholder.mark_layout_dynamic().mark_compact_shape_dynamic(mode=3, stride_order=(0, 1, 2, 3), divisibility=DK)
        fold_placeholders = [None] * 4
        if fold_update is not None:
            fold_placeholders = [
                from_dlpack(DeviceView(256, (1, HO, DV, DK), "float32", int(device)), assumed_align=16).mark_layout_dynamic(leading_dim=3),
                from_dlpack(DeviceView(256, (1, HO, DK, DK), "float32", int(device)), assumed_align=16).mark_layout_dynamic(leading_dim=3),
                (
                    from_dlpack(DeviceView(256, (1, HO, DV, DK), dtype_name(fold_seed.dtype), int(device)), assumed_align=4).mark_layout_dynamic(leading_dim=3)
                    if fold_seed is not None
                    else None
                ),
                from_dlpack(DeviceView(256, (1, HO, DV, DK), dtype_name(fold_composed.dtype), int(device)), assumed_align=4).mark_layout_dynamic(leading_dim=3),
            ]
        pack_placeholders = [
            from_dlpack(buffer, assumed_align=4).mark_layout_dynamic(leading_dim=len(buffer.shape) - 1) if buffer is not None else None
            for buffer in lead_buffers[4:8]
        ]
        l2norm_placeholders = [
            from_dlpack(buffer, assumed_align=16).mark_layout_dynamic(leading_dim=len(buffer.shape) - 1) if buffer is not None else None
            for buffer in lead_buffers[8:]
        ]
        post_placeholders = [
            from_dlpack(buffer, assumed_align=4).mark_layout_dynamic(leading_dim=len(buffer.shape) - 1) if buffer is not None else None
            for buffer in post_buffers
        ]
        compiled = (compile_cached if compile_host is None else compile_host)(
            chain_backward_head_host,
            int(unit_chunks),
            int(b_t),
            int(expand_num),
            bool(length_rule),
            bool(compact_qdo),
            int(summary_q_step),
            bool(fused_h_m),
            bool(series),
            bool(has_chunk_factors),
            bool(has_piece_transitions),
            tinv_cfg,
            summary_cfg,
            transition_cfg,
            series_cfg,
            DV,
            DK,
            int(chain_rows),
            has_seed,
            bool(tail),
            cutlass.Int32(int(pieces)),
            cutlass.Int32(int(heads_out)),
            cutlass.Int32(int(num_seqs)),
            cutlass.Int32(int(series_span_tokens) // int(b_t)),
            cutlass.Int32(int(b_t)),
            cutlass.Int32(int(seed_every_n_tokens)),
            cutlass.Int32(0),
            cutlass.Int32(0),
            from_dlpack(q, assumed_align=16).mark_layout_dynamic(leading_dim=2),
            from_dlpack(k, assumed_align=16).mark_layout_dynamic(leading_dim=len(k.shape) - 1),
            from_dlpack(v, assumed_align=16).mark_layout_dynamic(leading_dim=len(v.shape) - 1),
            from_dlpack(do, assumed_align=16).mark_layout_dynamic(leading_dim=2),
            from_dlpack(gate, assumed_align=16).mark_layout_dynamic(leading_dim=1),
            from_dlpack(beta, assumed_align=16).mark_layout_dynamic(leading_dim=len(beta.shape) - 1),
            from_dlpack(a_log, assumed_align=4).mark_layout_dynamic() if a_log is not None else None,
            from_dlpack(dt_bias, assumed_align=4).mark_layout_dynamic(leading_dim=len(dt_bias.shape) - 1) if dt_bias is not None else None,
            from_dlpack(cu_seqlens, assumed_align=cu_align).mark_layout_dynamic(),
            from_dlpack(cu_pieces, assumed_align=4).mark_layout_dynamic(),
            from_dlpack(main_rows, assumed_align=16).mark_layout_dynamic(),
            from_dlpack(summary_rows, assumed_align=16).mark_layout_dynamic(),
            from_dlpack(main_count, assumed_align=4).mark_layout_dynamic(),
            from_dlpack(summary_count, assumed_align=4).mark_layout_dynamic(),
            work_items_placeholder,
            work_items_summary_placeholder,
            series_items_placeholder,
            from_dlpack(series_count, assumed_align=4).mark_layout_dynamic() if series_count is not None else None,
            (series_items_placeholder if coarse else work_items_placeholder) if series else None,
            from_dlpack(series_count if coarse else main_count, assumed_align=4).mark_layout_dynamic() if series else None,
            from_dlpack(scheduler_all, assumed_align=4).mark_layout_dynamic(),
            from_dlpack(scheduler_recompute, assumed_align=4).mark_layout_dynamic(),
            from_dlpack(scheduler_m, assumed_align=4).mark_layout_dynamic(),
            from_dlpack(scheduler_series, assumed_align=4).mark_layout_dynamic(),
            from_dlpack(tinv_words, assumed_align=128).mark_layout_dynamic() if tinv_words is not None else None,
            from_dlpack(tinv_rows, assumed_align=16).mark_layout_dynamic(leading_dim=1) if tinv_rows is not None else None,
            from_dlpack(tinv_row_count, assumed_align=4).mark_layout_dynamic() if tinv_row_count is not None else None,
            from_dlpack(summary_words, assumed_align=128).mark_layout_dynamic() if summary_words is not None else None,
            from_dlpack(recompute_m_words, assumed_align=128).mark_layout_dynamic(),
            from_dlpack(series_words, assumed_align=128).mark_layout_dynamic() if series_words is not None else None,
            from_dlpack(bprop_summary_words, assumed_align=128).mark_layout_dynamic(),
            from_dlpack(bprop_words, assumed_align=128).mark_layout_dynamic(),
            from_dlpack(checkpoints, assumed_align=16).mark_layout_dynamic(leading_dim=3),
            from_dlpack(dq, assumed_align=16).mark_layout_dynamic(leading_dim=2),
            from_dlpack(dk, assumed_align=16).mark_layout_dynamic(leading_dim=2),
            from_dlpack(dv, assumed_align=16).mark_layout_dynamic(leading_dim=2),
            from_dlpack(summary_q, assumed_align=16).mark_layout_dynamic(leading_dim=2),
            from_dlpack(summary_do, assumed_align=16).mark_layout_dynamic(leading_dim=2),
            from_dlpack(tinv, assumed_align=128).mark_layout_dynamic(leading_dim=3),
            state_h_placeholder,
            state_m_placeholder,
            from_dlpack(DeviceView(256, (1, HO, DV, DK), "float32", int(device)), assumed_align=16).mark_layout_dynamic(leading_dim=3) if fused_h_m else None,
            from_dlpack(DeviceView(256, (1, HO, DK, DK), "float32", int(device)), assumed_align=16).mark_layout_dynamic(leading_dim=3),
            from_dlpack(DeviceView(256, (1, HO, DV, DK), "float32", int(device)), assumed_align=16).mark_layout_dynamic(leading_dim=3) if fused_h_m else None,
            from_dlpack(DeviceView(256, (1, HO, DV, DK), seed_name, int(device)), assumed_align=4).mark_layout_dynamic(leading_dim=3) if has_seed else None,
            (
                from_dlpack(DeviceView(256, (1, HO, DV, DK), "float32", int(device)), assumed_align=16).mark_layout_dynamic(leading_dim=3)
                if composed is not None
                else None
            ),
            state_x_placeholder,
            from_dlpack(seed_checkpoints, assumed_align=16).mark_layout_dynamic(leading_dim=3) if coarse else None,
            from_dlpack(seed_row_base, assumed_align=4).mark_layout_dynamic() if seed_row_base is not None else None,
            cuda.CUstream(int(stream)),
            k_slots,
            v_slots,
            from_dlpack(tail_enable, assumed_align=16).mark_layout_dynamic() if tail_enable is not None else None,
            bprop_module,
            bool(has_piece_state_grads),
            bwd_summary_cfg,
            bprop_cfg,
            has_dseed,
            float(scale),
            from_dlpack(state_g, assumed_align=16).mark_layout_dynamic(leading_dim=3),
            from_dlpack(state_dx_end, assumed_align=16).mark_layout_dynamic(leading_dim=3),
            from_dlpack(DeviceView(256, (1, HO, DV, DK), dseed_name, int(device)), assumed_align=4).mark_layout_dynamic(leading_dim=3) if has_dseed else None,
            (
                from_dlpack(DeviceView(256, (1, HO, DV, DK), "float32", int(device)), assumed_align=16).mark_layout_dynamic(leading_dim=3)
                if dcomposed is not None
                else None
            ),
            from_dlpack(dgate, assumed_align=16).mark_layout_dynamic(leading_dim=1),
            from_dlpack(dbeta, assumed_align=16).mark_layout_dynamic(leading_dim=1),
            from_dlpack(dstate0, assumed_align=16).mark_layout_dynamic(leading_dim=3) if dstate0 is not None else None,
            from_dlpack(inv_q, assumed_align=4).mark_layout_dynamic(leading_dim=1) if inv_q is not None else None,
            from_dlpack(inv_k, assumed_align=4).mark_layout_dynamic(leading_dim=1) if inv_k is not None else None,
            from_dlpack(scheduler_summary, assumed_align=4).mark_layout_dynamic(),
            from_dlpack(scheduler_bwd, assumed_align=4).mark_layout_dynamic(),
            fold_rows,
            *fold_placeholders,
            *pack_placeholders,
            l2norm_k_slots,
            l2norm_k_expand_num,
            *l2norm_placeholders,
            float(l2norm_eps),
            cutlass.Int32(int(gate_blocks)),
            *post_placeholders,
            from_dlpack(m_count, assumed_align=4).mark_layout_dynamic() if m_count is not None else None,
            cache_key=repr((__name__, disk_key)),
            symbol="frost_la_gdn_chain_backward_f16",
            options="--enable-tvm-ffi --opt-level 2",
        )
        if compile_host is None:
            chain_backward_cache[key] = compiled
        return compiled
    return chain_backward_cache[key]


def run_chain_backward(
    compiled,
    *,
    q,
    k,
    v,
    do,
    gate,
    beta,
    a_log,
    dt_bias,
    cu_seqlens,
    cu_pieces,
    main_rows,
    summary_rows,
    main_count,
    summary_count,
    work_items,
    work_items_summary,
    series_items,
    series_count,
    scheduler_all,
    scheduler_recompute,
    scheduler_m,
    scheduler_series,
    scheduler_summary,
    scheduler_bwd,
    tinv_words,
    tinv_rows,
    tinv_row_count,
    summary_words,
    recompute_m_words,
    series_words,
    bprop_summary_words,
    bprop_words,
    checkpoints,
    seed_checkpoints,
    dq,
    dk,
    dv,
    dgate,
    dbeta,
    summary_q,
    summary_do,
    tinv,
    state_h,
    state_m,
    state_x,
    state_g,
    state_dx_end,
    seed,
    dseed,
    composed=None,
    dcomposed=None,
    dstate0,
    inv_q,
    inv_k,
    pieces,
    heads_out,
    num_seqs,
    b_t,
    compact_qdo,
    fused_h_m,
    series,
    coarse,
    series_span_tokens,
    seed_every_n_tokens,
    scale,
    stream,
    batch_base=0,
    first_head_lo=0,
    seed_row_base=None,
    tail_enable=None,
    has_chunk_factors=False,
    has_piece_transitions=False,
    has_piece_state_grads=False,
    lead_buffers=(None,) * 12,
    gate_blocks=0,
    post_buffers=(None,) * 16,
    m_count=None,
    l2norm_eps=l2norm.L2_NORM_EPS,
) -> None:
    """Replay the chain backward: one crossing into the DSL for its launches (the passes the summary's intermediates replace compiled out).  The
    plan validated the contract at build, so nothing here raises."""
    cu_stream = cuda.CUstream(int(stream))
    cpp_launcher.launch(
        compiled,
        int(pieces),
        int(heads_out),
        int(num_seqs),
        int(series_span_tokens) // int(b_t),
        int(b_t),
        int(seed_every_n_tokens),
        int(batch_base),
        int(first_head_lo),
        q,
        k,
        v,
        do,
        gate,
        beta,
        a_log,
        dt_bias,
        cu_seqlens,
        cu_pieces,
        main_rows,
        summary_rows,
        main_count,
        summary_count,
        work_items,
        work_items_summary,
        series_items,
        series_count,
        (series_items if coarse else work_items) if series else None,
        (series_count if coarse else main_count) if series else None,
        scheduler_all,
        scheduler_recompute,
        scheduler_m,
        scheduler_series,
        tinv_words,
        tinv_rows,
        tinv_row_count,
        summary_words,
        recompute_m_words,
        series_words,
        bprop_summary_words,
        bprop_words,
        checkpoints,
        dq,
        dk,
        dv,
        summary_q,
        summary_do,
        tinv,
        state_h if fused_h_m else None,
        state_m,
        state_h if fused_h_m else None,
        state_m,
        state_x if fused_h_m else None,
        seed,
        composed,
        state_x if series and not coarse else None,
        seed_checkpoints if coarse else None,
        seed_row_base,
        cu_stream,
        tail_enable,
        float(scale),
        state_g,
        state_dx_end,
        dseed,
        dcomposed,
        dgate,
        dbeta,
        dstate0,
        inv_q,
        inv_k,
        scheduler_summary,
        scheduler_bwd,
        *lead_buffers,
        float(l2norm_eps),
        int(gate_blocks),
        *post_buffers,
        m_count,
    )


CHAIN_SUMMARY_BACKWARD_BUFFERS = (
    "q",
    "k",
    "do",
    "gate",
    "beta",
    "a_log",
    "dt_bias",
    "cu_seqlens",
    "cu_pieces",
    "main_rows",
    "summary_rows",
    "main_count",
    "summary_count",
    "work_items",
    "scheduler_all",
    "scheduler_m",
    "scheduler_summary",
    "tinv_words",
    "tinv_rows",
    "tinv_row_count",
    "recompute_m_words",
    "bprop_summary_words",
    "tinv",
    "state_m",
    "state_m",
    "state_g",
    "state_g",
    "dstate_in",
    "dstate0",
    "transition",
)

chain_summary_backward_cache = {}


@cute.jit
def chain_summary_backward_host(
    unit_chunks: cutlass.Constexpr[int],
    b_t: cutlass.Constexpr[int],
    expand_num: cutlass.Constexpr[int],
    length_rule: cutlass.Constexpr[bool],
    tinv_cfg: cutlass.Constexpr,
    transition_cfg: cutlass.Constexpr,
    bprop_summary_cfg: cutlass.Constexpr,
    dim_v: cutlass.Constexpr[int],
    dim_k: cutlass.Constexpr[int],
    chain_rows: cutlass.Constexpr[int],
    has_seed: cutlass.Constexpr[bool],
    tail: cutlass.Constexpr[bool],
    emit_summary: cutlass.Constexpr[bool],
    pieces: cutlass.Int32,
    heads_out: cutlass.Int32,
    num_seqs: cutlass.Int32,
    scale: cutlass.Float32,
    batch_base: cutlass.Int32,
    first_head_lo: cutlass.Int32,
    q: cute.Tensor,
    k: cute.Tensor,
    do: cute.Tensor,
    gate: cute.Tensor,
    beta: cute.Tensor,
    a_log: Optional[cute.Tensor],
    dt_bias: Optional[cute.Tensor],
    cu_seqlens: cute.Tensor,
    cu_pieces: cute.Tensor,
    main_rows: cute.Tensor,
    summary_rows: cute.Tensor,
    main_count: cute.Tensor,
    summary_count: cute.Tensor,
    work_items: cute.Tensor,
    scheduler_all: cute.Tensor,
    scheduler_m: cute.Tensor,
    scheduler_summary: cute.Tensor,
    tinv_words: Optional[cute.Tensor],
    tinv_rows: Optional[cute.Tensor],
    tinv_row_count: Optional[cute.Tensor],
    recompute_m_words: cute.Tensor,
    bprop_summary_words: cute.Tensor,
    tinv: cute.Tensor,
    state_m_main: cute.Tensor,
    state_m_chain: cute.Tensor,
    state_g: cute.Tensor,
    state_g_chain: cute.Tensor,
    dstate_in: Optional[cute.Tensor],
    dstate0: cute.Tensor,
    transition: Optional[cute.Tensor],
    stream: cuda.CUstream,
    k_slots: cutlass.Constexpr[int] = 1,
    tail_enable: Optional[cute.Tensor] = None,
    l2norm_k_slots: cutlass.Constexpr[int] = 1,
    l2norm_k_expand_num: cutlass.Constexpr[int] = 1,
    l2norm_q: Optional[cute.Tensor] = None,
    l2norm_k: Optional[cute.Tensor] = None,
    l2norm_inv_q: Optional[cute.Tensor] = None,
    l2norm_inv_k: Optional[cute.Tensor] = None,
    l2norm_eps: cutlass.Float32 = l2norm.L2_NORM_EPS,
    metadata_mode: cutlass.Constexpr[int] = METADATA_DYNAMIC,
) -> None:
    """The chain of the backward summary node."""
    if cutlass.const_expr(l2norm_q is not None):
        cta_rows = l2norm.THREADS_PER_CTA // l2norm.FWD_LANES * l2norm.FWD_ROWS_PER_GROUP
        q_rows = cutlass.Int32(q.shape[0]) * cutlass.Int32(q.shape[1])
        qk_rows = q_rows + cutlass.Int32(k.shape[0]) * cutlass.Int32(k.shape[1])
        l2norm.l2norm_qk_launch(
            l2norm_q,
            l2norm_k,
            q,
            k,
            l2norm_inv_q,
            l2norm_inv_k,
            q_rows,
            qk_rows,
            cutlass.Int32(q.shape[1]),
            cutlass.Int32(k.shape[1]),
            (qk_rows + cutlass.Int32(cta_rows - 1)) // cutlass.Int32(cta_rows),
            dim_k,
            1,
            0,
            False,
            l2norm_k_slots,
            l2norm_k_expand_num,
            stream,
            l2norm_eps,
        )
    cu_full = None
    if cutlass.const_expr(tail):
        cu_full = cu_seqlens
        cu_seqlens = cute.make_tensor(cu_seqlens.iterator + batch_base, cute.make_layout((num_seqs + cutlass.Int32(1),), stride=(1,)))
        if cutlass.const_expr(dstate_in is not None):
            dstate_in = cute.make_tensor(
                dstate_in.iterator + batch_base * dstate_in.stride[0],
                cute.make_layout((num_seqs, dstate_in.shape[1], dstate_in.shape[2], dstate_in.shape[3]), stride=dstate_in.stride),
            )
        dstate0 = cute.make_tensor(
            dstate0.iterator + batch_base * dstate0.stride[0],
            cute.make_layout((num_seqs, dstate0.shape[1], dstate0.shape[2], dstate0.shape[3]), stride=dstate0.stride),
        )
        if cutlass.const_expr(transition is not None):
            transition = cute.make_tensor(
                transition.iterator + batch_base * transition.stride[0],
                cute.make_layout((num_seqs, transition.shape[1], transition.shape[2], transition.shape[3]), stride=transition.stride),
            )
    if cutlass.const_expr(metadata_mode != METADATA_REPLAY):
        gdn_chain_prologue_f16.chain_prologue(
            pieces,
            unit_chunks,
            b_t,
            expand_num,
            length_rule,
            bprop_summary_cfg.max_active_clusters,
            heads_out,
            False,
            1,
            cutlass.Int32(0),
            cutlass.Int32(0),
            cu_seqlens,
            cu_pieces,
            main_rows,
            summary_rows,
            main_count,
            summary_count,
            work_items,
            None,
            scheduler_all,
            None,
            None,
            tinv_words,
            tinv_rows,
            tinv_row_count,
            None,
            None,
            recompute_m_words,
            None,
            None,
            bprop_summary_words,
            None,
            None,
            k,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            q,
            do,
            tinv,
            stream,
            k_slots,
            tail=tail,
            first_head_lo=first_head_lo,
            cu_full=cu_full,
            batch_base=batch_base,
            tail_enable=tail_enable,
        )
        if cutlass.const_expr(tinv_rows is not None):
            gdn_tinv_f16.host(tinv_cfg, False, k, tinv_words, gate, a_log, dt_bias, beta, cu_pieces, tinv, tinv_rows, tinv_row_count, stream)
    if cutlass.const_expr(metadata_mode != METADATA_PREPARE):
        gdn_recompute_f16.host(
            transition_cfg,
            k,
            k,
            gate,
            a_log,
            dt_bias,
            cu_pieces,
            None,
            None,
            state_m_main,
            None,
            tinv,
            work_items,
            main_count,
            scheduler_m,
            cutlass.Int32(0),
            cutlass.Int32(0),
            recompute_m_words,
            stream,
        )
        gdn_bprop_summary_f16.host(
            bprop_summary_cfg,
            q,
            k,
            gate,
            a_log,
            dt_bias,
            do,
            cu_pieces,
            state_g,
            None,
            None,
            tinv,
            work_items,
            main_count,
            scheduler_summary,
            scale,
            bprop_summary_words,
            stream,
        )
        if cutlass.const_expr(metadata_mode == METADATA_REPLAY):
            launch_reverse_tensor_fold(state_g, state_m_main, main_rows, dstate0, num_seqs, heads_out, first_head_lo, stream)
        else:
            head_floor = None
            if cutlass.const_expr(tail):
                head_floor = first_head_lo
            launch_state_chain(
                heads_out,
                dim_v,
                dim_k,
                chain_rows,
                pieces,
                True,
                True,
                has_seed,
                True,
                emit_summary,
                False,
                num_seqs,
                state_g_chain,
                state_m_chain,
                None,
                dstate_in,
                dstate0,
                transition,
                main_rows,
                None,
                None,
                stream,
                mTailEnable=tail_enable,
                first_head_lo=head_floor,
            )


def build_chain_summary_backward(
    *,
    q,
    k,
    do,
    gate,
    beta,
    a_log,
    dt_bias,
    cu_seqlens,
    cu_pieces,
    main_rows,
    summary_rows,
    main_count,
    summary_count,
    work_items,
    scheduler_all,
    scheduler_m,
    scheduler_summary,
    tinv_words,
    tinv_rows,
    tinv_row_count,
    recompute_m_words,
    bprop_summary_words,
    tinv,
    state_m,
    state_g,
    dstate_in,
    dstate0,
    transition,
    pieces,
    heads_out,
    num_seqs,
    unit_chunks,
    b_t,
    expand_num,
    length_rule,
    log_gate,
    safe_gate,
    use_beta_sigmoid,
    allow_neg_eigval,
    scale,
    chain_rows,
    device,
    num_sm,
    stream,
    tail=False,
    tail_enable=None,
    l2norm_buffers=(None,) * 4,
    l2norm_eps=l2norm.L2_NORM_EPS,
    compile_host=None,
    metadata_mode=METADATA_DYNAMIC,
):
    """Compile a backward summary chain for the buffers of one plan.

    A fixed-address prepared client runs METADATA_PREPARE once and orders
    METADATA_REPLAY after it on the same buffers and sequence lengths. Query
    and upstream output gradients may change in place. If keys, gates, beta,
    or gate parameters change, refresh the supplied inverse factors in their
    bound storage before replay. The prepared transition workspace has BF16
    elements with a unit inner stride and 16-byte aligned outer strides.
    """
    DK = q.shape[2]
    DV = do.shape[2]
    HO = gate.shape[1]
    if not safe_gate:
        a_log = None
        dt_bias = None
    io_dtype = get_dtype(q.dtype)
    has_seed = dstate_in is not None
    emit_summary = transition is not None
    seed_name = dtype_name(dstate_in.dtype) if has_seed else "float32"
    tail_name = dtype_name(dstate0.dtype)
    summary_name = dtype_name(transition.dtype) if emit_summary else "float32"
    k_slots = family_slots(k, expand_num, 3)
    beta_slots = family_slots(beta, expand_num, 2)
    l2norm_k = l2norm_buffers[1]
    l2norm_k_slots = family_slots(l2norm_k, expand_num, 3) if l2norm_k is not None else 1
    l2norm_k_expand_num = int(l2norm_k.shape[1]) if l2norm_k is not None and len(l2norm_k.shape) == 4 else 1
    if metadata_mode not in (METADATA_DYNAMIC, METADATA_PREPARE, METADATA_REPLAY):
        raise ValueError("Invalid backward summary metadata mode")
    fixed_metadata = metadata_mode != METADATA_DYNAMIC
    if fixed_metadata and (
        not tail
        or tail_enable is not None
        or has_seed
        or emit_summary
        or any(buffer is not None for buffer in l2norm_buffers)
        or tinv_words is not None
        or tinv_rows is not None
        or work_items.shape[0] > num_sm
        or DK != 128
        or DV != 128
        or get_dtype(state_m.dtype) != cutlass.BFloat16
    ):
        raise ValueError("Fixed metadata requires a one-wave, zero-seeded GDN summary tail with BF16 transitions and supplied factors")
    if fixed_metadata:
        pointer, shape, strides, _, _ = probe(state_m)
        if (
            pointer % 16
            or shape[1:] != (heads_out, DK, DK)
            or (
                strides is not None
                and (strides[-1] != 1 or any(outer % 8 or outer < inner * extent for outer, inner, extent in zip(strides[:-1], strides[1:], shape[1:])))
            )
        ):
            raise ValueError("Prepared state_m needs aligned BF16 storage with shape [pieces, heads, 128, 128] and unit inner stride")
    disk_key = (
        metadata_mode,
        str(state_m.dtype),
        str(q.dtype),
        str(cu_seqlens.dtype),
        str(gate.dtype),
        str(beta.dtype),
        str(a_log.dtype) if a_log is not None else "none",
        str(dt_bias.dtype) if dt_bias is not None else "none",
        seed_name,
        tail_name,
        summary_name,
        int(num_sm),
        DK,
        DV,
        int(unit_chunks),
        int(b_t),
        int(expand_num),
        bool(length_rule),
        bool(log_gate),
        bool(safe_gate),
        bool(use_beta_sigmoid),
        bool(allow_neg_eigval),
        has_seed,
        emit_summary,
        int(chain_rows),
        len(k.shape),
        len(beta.shape),
        k_slots,
        beta_slots,
        bool(tail),
        tail_enable is not None,
        tuple(str(buffer.dtype) if buffer is not None else None for buffer in l2norm_buffers),
        len(l2norm_k.shape) if l2norm_k is not None else 0,
        l2norm_k_slots,
        l2norm_k_expand_num,
    )
    key = (*disk_key, int(device))
    if compile_host is not None or key not in chain_summary_backward_cache:
        tinv_cfg = gdn_tinv_f16.build_cfg(
            io_dtype,
            num_sm=num_sm,
            log_gate=log_gate,
            safe_gate=safe_gate,
            beta_sigmoid=use_beta_sigmoid,
            allow_neg_eigval=allow_neg_eigval,
            d_k=DK,
            expand_num=expand_num,
            k_slots=k_slots,
            beta_slots=beta_slots,
        )
        transition_cfg = gdn_recompute_f16.build_cfg(
            io_dtype,
            get_dtype(state_m.dtype),
            max_active_clusters=num_sm,
            use_initial_state=False,
            store_final_state=True,
            enable_checkpoints=False,
            seed_checkpoints=False,
            log_gate=log_gate,
            safe_gate=safe_gate,
            seed_identity=True,
            v_is_zero=True,
            d_k=DK,
            d_v=DK,
            expand_num=expand_num,
            k_slots=k_slots,
            v_slots=k_slots,
        )
        bprop_summary_cfg = gdn_bprop_summary_f16.build_cfg(
            io_dtype,
            max_active_clusters=num_sm,
            use_dstate_in=False,
            log_gate=log_gate,
            safe_gate=safe_gate,
            d_k=DK,
            d_v=DV,
            expand_num=expand_num,
            k_slots=k_slots,
        )
        transition_cfg.single_wave = fixed_metadata
        bprop_summary_cfg.single_wave = fixed_metadata
        work_items_placeholder = from_dlpack(work_items, assumed_align=16)
        work_items_placeholder.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1), divisibility=1)
        state_m_placeholder = from_dlpack(state_m, assumed_align=16)
        if fixed_metadata:
            state_m_placeholder.mark_layout_dynamic(leading_dim=3)
        else:
            state_m_placeholder.mark_layout_dynamic().mark_compact_shape_dynamic(mode=3, stride_order=(0, 1, 2, 3), divisibility=DK)
        compiled = (compile_cached if compile_host is None else compile_host)(
            chain_summary_backward_host,
            int(unit_chunks),
            int(b_t),
            int(expand_num),
            bool(length_rule),
            tinv_cfg,
            transition_cfg,
            bprop_summary_cfg,
            DV,
            DK,
            int(chain_rows),
            has_seed,
            bool(tail),
            emit_summary,
            cutlass.Int32(int(pieces)),
            cutlass.Int32(int(heads_out)),
            cutlass.Int32(int(num_seqs)),
            float(scale),
            cutlass.Int32(0),
            cutlass.Int32(0),
            from_dlpack(q, assumed_align=16).mark_layout_dynamic(leading_dim=2),
            from_dlpack(k, assumed_align=16).mark_layout_dynamic(leading_dim=len(k.shape) - 1),
            from_dlpack(do, assumed_align=16).mark_layout_dynamic(leading_dim=2),
            from_dlpack(gate, assumed_align=16).mark_layout_dynamic(leading_dim=1),
            from_dlpack(beta, assumed_align=16).mark_layout_dynamic(leading_dim=len(beta.shape) - 1),
            from_dlpack(a_log, assumed_align=4).mark_layout_dynamic() if a_log is not None else None,
            from_dlpack(dt_bias, assumed_align=4).mark_layout_dynamic(leading_dim=len(dt_bias.shape) - 1) if dt_bias is not None else None,
            from_dlpack(cu_seqlens, assumed_align=8 if str(cu_seqlens.dtype).endswith("int64") else 4).mark_layout_dynamic(),
            from_dlpack(cu_pieces, assumed_align=4).mark_layout_dynamic(),
            from_dlpack(main_rows, assumed_align=16).mark_layout_dynamic(),
            from_dlpack(summary_rows, assumed_align=16).mark_layout_dynamic(),
            from_dlpack(main_count, assumed_align=4).mark_layout_dynamic(),
            from_dlpack(summary_count, assumed_align=4).mark_layout_dynamic(),
            work_items_placeholder,
            from_dlpack(scheduler_all, assumed_align=4).mark_layout_dynamic(),
            from_dlpack(scheduler_m, assumed_align=4).mark_layout_dynamic(),
            from_dlpack(scheduler_summary, assumed_align=4).mark_layout_dynamic(),
            from_dlpack(tinv_words, assumed_align=128).mark_layout_dynamic() if tinv_words is not None else None,
            from_dlpack(tinv_rows, assumed_align=16).mark_layout_dynamic(leading_dim=1) if tinv_rows is not None else None,
            from_dlpack(tinv_row_count, assumed_align=4).mark_layout_dynamic() if tinv_row_count is not None else None,
            from_dlpack(recompute_m_words, assumed_align=128).mark_layout_dynamic(),
            from_dlpack(bprop_summary_words, assumed_align=128).mark_layout_dynamic(),
            from_dlpack(tinv, assumed_align=128).mark_layout_dynamic(leading_dim=3),
            state_m_placeholder,
            (
                state_m_placeholder
                if fixed_metadata
                else from_dlpack(DeviceView(256, (1, HO, DK, DK), "float32", int(device)), assumed_align=16).mark_layout_dynamic(leading_dim=3)
            ),
            from_dlpack(state_g, assumed_align=16).mark_layout_dynamic(leading_dim=3),
            from_dlpack(DeviceView(256, (1, HO, DV, DK), "float32", int(device)), assumed_align=16).mark_layout_dynamic(leading_dim=3),
            from_dlpack(DeviceView(256, (1, HO, DV, DK), seed_name, int(device)), assumed_align=4).mark_layout_dynamic(leading_dim=3) if has_seed else None,
            from_dlpack(DeviceView(256, (1, HO, DV, DK), tail_name, int(device)), assumed_align=4).mark_layout_dynamic(leading_dim=3),
            (
                from_dlpack(DeviceView(256, (1, HO, DK, DK), summary_name, int(device)), assumed_align=16).mark_layout_dynamic(leading_dim=3)
                if emit_summary
                else None
            ),
            cuda.CUstream(int(stream)),
            k_slots,
            from_dlpack(tail_enable, assumed_align=16).mark_layout_dynamic() if tail_enable is not None else None,
            l2norm_k_slots,
            l2norm_k_expand_num,
            *(
                from_dlpack(buffer, assumed_align=16).mark_layout_dynamic(leading_dim=len(buffer.shape) - 1) if buffer is not None else None
                for buffer in l2norm_buffers
            ),
            float(l2norm_eps),
            int(metadata_mode),
            cache_key=repr((__name__, disk_key)),
            symbol="frost_la_gdn_chain_summary_backward_f16",
            options="--enable-tvm-ffi --opt-level 2",
        )
        if compile_host is None:
            chain_summary_backward_cache[key] = compiled
        return compiled
    return chain_summary_backward_cache[key]


def run_chain_summary_backward(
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
    cu_pieces,
    main_rows,
    summary_rows,
    main_count,
    summary_count,
    work_items,
    scheduler_all,
    scheduler_m,
    scheduler_summary,
    tinv_words,
    tinv_rows,
    tinv_row_count,
    recompute_m_words,
    bprop_summary_words,
    tinv,
    state_m,
    state_g,
    dstate_in,
    dstate0,
    transition,
    pieces,
    heads_out,
    num_seqs,
    scale,
    stream,
    batch_base=0,
    first_head_lo=0,
    tail_enable=None,
    l2norm_buffers=(None,) * 4,
    l2norm_eps=l2norm.L2_NORM_EPS,
) -> None:
    """Replay the backward summary chain: one crossing into the DSL for its launches."""
    buffers = locals()
    cpp_launcher.launch(
        compiled,
        int(pieces),
        int(heads_out),
        int(num_seqs),
        float(scale),
        int(batch_base),
        int(first_head_lo),
        *(buffers[name] for name in CHAIN_SUMMARY_BACKWARD_BUFFERS),
        cuda.CUstream(int(stream)),
        tail_enable,
        *l2norm_buffers,
        float(l2norm_eps),
    )
