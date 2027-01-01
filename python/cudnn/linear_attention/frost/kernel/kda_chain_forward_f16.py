# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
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

"""One compiled KDA forward host: prologue, H/M summary, FP32 chain and prefill.

The prologue constructs immutable piece metadata once. Bounded independent-head
waves reuse private H/M/X storage; each wave regenerates its queues and owns two
counts separate from the row tables. The next queue launch waits for completion
of the preceding prefill before reusing storage. Caller seeds, final states and
checkpoints retain their full-head layout and per-head arithmetic is unchanged.

Buffers consumed through different placeholder types are passed twice: H/M/X as
summary/prefill views and state-chain device views, and the piece prefixes with
the alignments required by their consumers. Compile keys include the bounded
head divisor; head count, piece count, addresses and stream remain runtime data.
"""

from typing import Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.experimental.primitives as nvvm
from cutlass.cute.runtime import from_dlpack

from cudnn import cpp_launcher
from cudnn.frost.buffers import DeviceView

from cudnn.frost.compiled_cache import compile_cached

from ..common.host import get_dtype
from ..common.head_wave import state_wave_items
from ..common.piece_chain import chain_rows_per_cta, dtype_name, launch_state_chain
from . import kda_chain_prologue_f16, kda_prefill_f16, kda_summary_f16
from cudnn.frost.pdl import graph_pdl_default

CHAIN_FORWARD_BUFFERS = (
    "q",
    "k",
    "v",
    "gate",
    "beta",
    "a_log",
    "dt_bias",
    "o",
    "cu_seqlens",
    "cu_pieces",
    "cu_pieces",
    "main_rows",
    "summary_rows",
    "main_count",
    "summary_count",
    "work_items",
    "work_items_summary",
    "scheduler_all",
    "scheduler_summary",
    "scheduler_prefill",
    "summary_words",
    "prefill_words",
    "state_h",
    "state_m",
    "state_h",
    "state_m",
    "state_x",
    "seed",
    "composed",
    "seed_indices",
    "state_x",
    "final_state",
    "final_indices",
    "checkpoints",
)

chain_forward_cache = {}


@cute.kernel
def prune_summary_prefix(
    cfg: cutlass.Constexpr, gate: cute.Tensor, a_log: Optional[cute.Tensor], dt_bias: Optional[cute.Tensor], items: cute.Tensor, count: cute.Tensor
):
    """Write the first retained chunk into eligible summary rows. A positive start seeds both H and M with zero.

    A cut needs sum_t max_d log2(alpha[t,d]) <= -300. This budgets the norm of the discarded state,
    not the magnitude of individual channels after their keys have mixed them.
    """
    row = cute.arch.block_idx()[0]
    tid = cute.arch.thread_idx()[0]
    warp, lane = tid // 32, tid % 32
    # Give each four-chunk group its own row so the next iteration never overwrites pending shared loads.
    max_chunks = 64
    partial = cutlass.Array(cutlass.Float32, (max_chunks // 4) * 16, space=cutlass.AddressSpace.smem, alignment=16)
    if row < count[0]:
        head = items[row, 1]
        begin, end = items[row, 6], items[row, 7]
        chunks = (end - begin) // 16
        if chunks > 4 and (end - begin) % 16 == 0:
            rate = cutlass.Float32(1)
            if cutlass.const_expr(a_log is not None):
                rate = cute.math.exp2(a_log[head].to(cutlass.Float32) * kda_summary_f16.LOG2_E, fastmath=True)
            remaining = chunks
            log_bound = cutlass.Float32(0)
            # Four chunks per probe. A bounded probe leaves long-memory inputs on the exact path.
            worthwhile = cutlass.Boolean(True)
            while worthwhile and remaining > 4 and chunks - remaining < max_chunks and log_bound > -300.0:
                partial_base = ((chunks - remaining) // 4) * 16
                remaining -= 4
                local = cutlass.Float32(0)
                for j in cutlass.range_constexpr(4):
                    token = cutlass.Int64(begin) + remaining * 16 + warp + 16 * j
                    smallest = cutlass.Float32(3.4028234e38)
                    for col in cutlass.range_constexpr(cfg.d_k // 32):
                        d = lane + 32 * col
                        raw = gate[token, head, d].to(cutlass.Float32)
                        if cutlass.const_expr(dt_bias is not None):
                            raw += dt_bias[head, d].to(cutlass.Float32)
                        smallest = cutlass.min(smallest, raw)
                    for step in cutlass.range_constexpr(5):
                        smallest = cutlass.min(smallest, cute.arch.shuffle_sync_bfly(smallest, offset=1 << step))
                    # The negative safe-gate scale maps the least logit to the largest log gate.
                    local += kda_summary_f16.gate_scale(cfg, rate * smallest)
                if lane == 0:
                    partial[partial_base + warp] = local
                nvvm.barrier_cta_sync()
                for w in cutlass.range_constexpr(16):
                    log_bound += partial[partial_base + w]
                if chunks - remaining == 4:
                    # Decline early when this sample would need most of the piece or
                    # exceed the probe budget. Only the observed sum authorizes a cut.
                    budget = cutlass.min(chunks // 2, max_chunks)
                    worthwhile = log_bound * cutlass.Float32(budget) <= -1200.0
            # Each token's normalized delta update is non-expansive. With at most 128
            # key channels, 2^-300 * sqrt(128) * max_f32 is below the fp32 subnormal floor.
            if tid == 0 and log_bound <= -300.0:
                items[row, 4] = remaining


prune_summary_prefix.set_name_prefix("cudnn")


@cute.jit
def chain_forward_host(
    unit_chunks: cutlass.Constexpr[int],
    b_t: cutlass.Constexpr[int],
    length_rule: cutlass.Constexpr[bool],
    summary_cfg: cutlass.Constexpr,
    prefill_cfg: cutlass.Constexpr,
    dim_v: cutlass.Constexpr[int],
    dim_k: cutlass.Constexpr[int],
    chain_rows: cutlass.Constexpr[int],
    has_seed: cutlass.Constexpr[bool],
    tail: cutlass.Constexpr[bool],
    pieces: cutlass.Int32,
    heads_out: cutlass.Int32,
    num_seqs: cutlass.Int32,
    checkpoint_every_n: cutlass.Int32,
    scale: cutlass.Float32,
    batch_base: cutlass.Int32,
    first_head_lo: cutlass.Int32,
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    gate: cute.Tensor,
    beta: cute.Tensor,
    a_log: Optional[cute.Tensor],
    dt_bias: Optional[cute.Tensor],
    o: cute.Tensor,
    cu_seqlens: cute.Tensor,
    cu_pieces: cute.Tensor,
    cu_pieces_main: cute.Tensor,
    main_rows: cute.Tensor,
    summary_rows: cute.Tensor,
    main_count: cute.Tensor,
    summary_count: cute.Tensor,
    work_items: cute.Tensor,
    work_items_summary: cute.Tensor,
    scheduler_all: cute.Tensor,
    scheduler_summary: cute.Tensor,
    scheduler_prefill: cute.Tensor,
    summary_words: cute.Tensor,
    prefill_words: cute.Tensor,
    state_h_summary: cute.Tensor,
    state_m_summary: cute.Tensor,
    state_h_chain: cute.Tensor,
    state_m_chain: cute.Tensor,
    state_x_chain: cute.Tensor,
    seed: Optional[cute.Tensor],
    composed: Optional[cute.Tensor],
    seed_indices: Optional[cute.Tensor],
    state_x_prefill: cute.Tensor,
    final_state: Optional[cute.Tensor],
    final_indices: Optional[cute.Tensor],
    checkpoints: Optional[cute.Tensor],
    stream: cuda.CUstream,
    tail_enable: Optional[cute.Tensor] = None,
    fold_rows: cutlass.Constexpr[int] = 0,
    fold_update: Optional[cute.Tensor] = None,
    fold_transition: Optional[cute.Tensor] = None,
    fold_seed: Optional[cute.Tensor] = None,
    fold_composed: Optional[cute.Tensor] = None,
    state_head_divisor: cutlass.Constexpr[int] = 1,
    state_wave_counts: Optional[cute.Tensor] = None,
) -> None:
    if cutlass.const_expr(fold_update is not None):
        launch_state_chain(
            heads_out,
            dim_v,
            dim_k,
            fold_rows,
            cutlass.Int32(fold_update.shape[0]),
            False,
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
    cu_full = None
    if cutlass.const_expr(tail):
        cu_full = cu_seqlens
        cu_seqlens = cute.make_tensor(cu_seqlens.iterator + batch_base, cute.make_layout((num_seqs + cutlass.Int32(1),), stride=(1,)))
        if cutlass.const_expr(seed is not None and seed_indices is None):
            seed = cute.make_tensor(
                seed.iterator + batch_base * seed.stride[0], cute.make_layout((num_seqs, seed.shape[1], seed.shape[2], seed.shape[3]), stride=seed.stride)
            )
        if cutlass.const_expr(seed_indices is not None):
            seed_indices = cute.make_tensor(seed_indices.iterator + batch_base, cute.make_layout((num_seqs,), stride=(1,)))
        if cutlass.const_expr(final_state is not None and final_indices is None):
            final_state = cute.make_tensor(
                final_state.iterator + batch_base * final_state.stride[0],
                cute.make_layout((num_seqs, final_state.shape[1], final_state.shape[2], final_state.shape[3]), stride=final_state.stride),
            )
        if cutlass.const_expr(final_indices is not None):
            final_indices = cute.make_tensor(final_indices.iterator + batch_base, cute.make_layout((num_seqs,), stride=(1,)))
    kda_chain_prologue_f16.chain_prologue(
        pieces,
        unit_chunks,
        b_t,
        length_rule,
        prefill_cfg.max_active_clusters,
        heads_out,
        cutlass.Int32(0),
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
        None,
        None,
        summary_words,
        None,
        None,
        None,
        prefill_words,
        None,
        None,
        q,
        k,
        v,
        gate,
        o,
        None,
        checkpoints,
        None,
        None,
        None,
        None,
        stream,
        checkpoint_after_block=prefill_cfg.checkpoint_after_block,
        checkpoint_box_elems=prefill_cfg.checkpoint_box_elems,
        tail=tail,
        first_head_lo=first_head_lo,
        cu_full=cu_full,
        batch_base=batch_base,
        tail_enable=tail_enable,
        summary_skip=1,
    )
    if cutlass.const_expr(summary_cfg.prune_prefix):
        prune_summary_prefix(summary_cfg, gate, a_log, dt_bias, work_items_summary, summary_count).launch(
            grid=(work_items_summary.shape[0], 1, 1), block=(512, 1, 1), stream=stream
        )
    for state_phase in cutlass.range(state_head_divisor):
        active_main_count = main_count
        active_summary_count = summary_count
        if cutlass.const_expr(state_head_divisor > 1):
            active_main_count = cute.make_tensor(state_wave_counts.iterator, cute.make_layout((1,)))
            active_summary_count = cute.make_tensor(state_wave_counts.iterator + 1, cute.make_layout((1,)))
            state_wave_items(
                state_head_divisor,
                b_t,
                state_phase,
                heads_out,
                cu_pieces,
                main_rows,
                summary_rows,
                work_items,
                work_items_summary,
                active_main_count,
                active_summary_count,
                scheduler_all,
            ).launch(grid=(1, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=graph_pdl_default())
        kda_summary_f16.host(
            summary_cfg,
            k,
            v,
            gate,
            a_log,
            dt_bias,
            beta,
            cu_pieces_main,
            None,
            None,
            state_h_summary,
            state_m_summary,
            work_items_summary,
            active_summary_count,
            scheduler_summary,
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
            seed_indices,
            composed,
            stream,
            mTailEnable=tail_enable,
            first_head_lo=first_head_lo,
            head_divisor=state_head_divisor,
            head_phase=state_phase,
        )
        kda_prefill_f16.host(
            prefill_cfg,
            q,
            k,
            v,
            gate,
            a_log,
            dt_bias,
            beta,
            cu_pieces_main,
            state_x_prefill,
            None,
            o,
            final_state,
            None,
            final_indices,
            work_items,
            active_main_count,
            scheduler_prefill,
            prefill_words,
            checkpoint_every_n,
            scale,
            stream,
        )


def build_configs(io_dtype, state_dtype, gate_dtype, *, store_final_state, enable_checkpoints, checkpoint_dtype=None, checkpoint_after_block=False, **flags):
    summary_cfg = kda_summary_f16.build_cfg(io_dtype, gate_dtype, use_initial_state=False, **flags)
    prefill_cfg = kda_prefill_f16.build_cfg(
        io_dtype,
        state_dtype,
        gate_dtype,
        use_initial_state=True,
        store_final_state=store_final_state,
        enable_checkpoints=enable_checkpoints,
        checkpoint_dtype=checkpoint_dtype,
        checkpoint_after_block=checkpoint_after_block,
        **flags,
    )
    return summary_cfg, prefill_cfg


def build_chain_forward(
    *,
    q,
    k,
    v,
    gate,
    beta,
    a_log,
    dt_bias,
    o,
    cu_seqlens,
    cu_pieces,
    main_rows,
    summary_rows,
    main_count,
    summary_count,
    work_items,
    work_items_summary,
    scheduler_all,
    scheduler_summary,
    scheduler_prefill,
    summary_words,
    prefill_words,
    state_h,
    state_m,
    state_x,
    seed,
    composed=None,
    seed_indices,
    final_state,
    final_indices,
    checkpoints,
    pieces,
    heads_out,
    num_seqs,
    unit_chunks,
    b_t,
    length_rule,
    log_gate,
    safe_gate,
    gate_lower_bound,
    use_qk_l2norm,
    use_beta_sigmoid,
    allow_neg_eigval,
    checkpoint_every_n_tokens,
    checkpoint_after_block=False,
    scale,
    chain_rows,
    device,
    num_sm,
    stream,
    tail=False,
    tail_enable=None,
    fold_buffers=(None,) * 4,
    state_head_divisor=1,
    state_wave_counts=None,
    prune_prefix=False,
    compile_host=None,
):
    """Compile a forward chain for static dtypes, dimensions, gates, output presence and head divisor.

    Piece/head/sequence counts and buffer addresses are runtime data. A divisor
    greater than one requires compact H/M/X views and two caller-owned wave
    counters; public states and checkpoints retain the original head count.
    With prune_prefix, a separate grid sets compute_start only on private summaries whose suffix meets the decay bound.
    The prepared host launches on the supplied stream without allocating.
    """
    _HQ, DK = q.shape[1], q.shape[2]
    k.shape[1]
    _HV, DV = v.shape[1], v.shape[2]
    HO = gate.shape[1]
    if not safe_gate:
        a_log = None
        dt_bias = None
    io_dtype = get_dtype(q.dtype)
    gate_dtype = get_dtype(gate.dtype)
    state_dtype = get_dtype(state_x.dtype)
    has_seed = seed is not None
    seed_name = dtype_name(seed.dtype) if has_seed else "float32"
    gate_scale_log2 = float(gate_lower_bound) * kda_summary_f16.LOG2_E
    fold_rows = chain_rows_per_cta(DV, DK, 1, gate.shape[1], num_sm) if fold_buffers[0] is not None else 0
    disk_key = (
        str(q.dtype),
        str(state_x.dtype),
        str(final_state.dtype) if final_state is not None else "none",
        str(cu_seqlens.dtype),
        str(gate.dtype),
        str(a_log.dtype) if a_log is not None else "none",
        str(dt_bias.dtype) if dt_bias is not None else "none",
        str(beta.dtype),
        seed_name,
        int(num_sm),
        DK,
        DV,
        int(unit_chunks),
        int(b_t),
        bool(length_rule),
        bool(log_gate),
        bool(safe_gate),
        float(gate_lower_bound),
        bool(use_qk_l2norm),
        bool(use_beta_sigmoid),
        bool(allow_neg_eigval),
        int(checkpoint_every_n_tokens) > 0,
        str(checkpoints.dtype) if int(checkpoint_every_n_tokens) > 0 else "none",
        bool(checkpoint_after_block),
        final_state is not None,
        has_seed,
        composed is not None,
        str(seed_indices.dtype) if seed_indices is not None else "none",
        str(final_indices.dtype) if final_indices is not None else "none",
        int(chain_rows),
        bool(tail),
        tail_enable is not None,
        (int(fold_rows), tuple(str(buffer.dtype) if buffer is not None else None for buffer in fold_buffers)),
        int(state_head_divisor),
    )
    if prune_prefix:
        disk_key += ("prune_summary_prefix",)
    key = (*disk_key, int(device))
    if compile_host is not None or key not in chain_forward_cache:
        summary_cfg, prefill_cfg = build_configs(
            io_dtype,
            state_dtype,
            gate_dtype,
            store_final_state=final_state is not None,
            enable_checkpoints=int(checkpoint_every_n_tokens) > 0,
            checkpoint_dtype=get_dtype(checkpoints.dtype) if int(checkpoint_every_n_tokens) > 0 else None,
            checkpoint_after_block=bool(checkpoint_after_block),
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

        summary_cfg.prune_prefix = prune_prefix
        summary_cfg.state_head_divisor = state_head_divisor
        prefill_cfg.state_head_divisor = state_head_divisor

        work_items_placeholder = from_dlpack(work_items, assumed_align=16)
        work_items_placeholder.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1), divisibility=1)
        work_items_summary_placeholder = from_dlpack(work_items_summary, assumed_align=16)
        work_items_summary_placeholder.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1), divisibility=1)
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
            chain_forward_host,
            int(unit_chunks),
            int(b_t),
            bool(length_rule),
            summary_cfg,
            prefill_cfg,
            DV,
            DK,
            int(chain_rows),
            has_seed,
            bool(tail),
            cutlass.Int32(int(pieces)),
            cutlass.Int32(int(heads_out)),
            cutlass.Int32(int(num_seqs)),
            cutlass.Int32(int(checkpoint_every_n_tokens)),
            float(scale),
            cutlass.Int32(0),
            cutlass.Int32(0),
            from_dlpack(q, assumed_align=16).mark_layout_dynamic(leading_dim=2),
            from_dlpack(k, assumed_align=16).mark_layout_dynamic(leading_dim=2),
            from_dlpack(v, assumed_align=16).mark_layout_dynamic(leading_dim=2),
            from_dlpack(gate, assumed_align=16).mark_layout_dynamic(leading_dim=2),
            from_dlpack(beta, assumed_align=4).mark_layout_dynamic(leading_dim=1),
            from_dlpack(a_log, assumed_align=4).mark_layout_dynamic() if a_log is not None else None,
            from_dlpack(dt_bias, assumed_align=16).mark_layout_dynamic(leading_dim=len(dt_bias.shape) - 1) if dt_bias is not None else None,
            from_dlpack(o, assumed_align=16).mark_layout_dynamic(leading_dim=2),
            from_dlpack(cu_seqlens, assumed_align=8 if str(cu_seqlens.dtype).endswith("int64") else 4).mark_layout_dynamic(),
            from_dlpack(cu_pieces, assumed_align=4).mark_layout_dynamic(),
            from_dlpack(cu_pieces, assumed_align=8).mark_layout_dynamic(),
            from_dlpack(main_rows, assumed_align=16).mark_layout_dynamic(),
            from_dlpack(summary_rows, assumed_align=16).mark_layout_dynamic(),
            from_dlpack(main_count, assumed_align=4).mark_layout_dynamic(),
            from_dlpack(summary_count, assumed_align=4).mark_layout_dynamic(),
            work_items_placeholder,
            work_items_summary_placeholder,
            from_dlpack(scheduler_all, assumed_align=4).mark_layout_dynamic(),
            from_dlpack(scheduler_summary, assumed_align=4).mark_layout_dynamic(),
            from_dlpack(scheduler_prefill, assumed_align=4).mark_layout_dynamic(),
            from_dlpack(summary_words, assumed_align=128).mark_layout_dynamic(),
            from_dlpack(prefill_words, assumed_align=128).mark_layout_dynamic(),
            from_dlpack(state_h, assumed_align=16).mark_layout_dynamic(leading_dim=3),
            from_dlpack(state_m, assumed_align=16).mark_layout_dynamic(leading_dim=3),
            from_dlpack(DeviceView(256, (1, HO, DV, DK), "float32", int(device)), assumed_align=16).mark_layout_dynamic(leading_dim=3),
            from_dlpack(DeviceView(256, (1, HO, DK, DK), "float32", int(device)), assumed_align=16).mark_layout_dynamic(leading_dim=3),
            from_dlpack(DeviceView(256, (1, HO, DV, DK), "float32", int(device)), assumed_align=16).mark_layout_dynamic(leading_dim=3),
            from_dlpack(DeviceView(256, (1, HO, DV, DK), seed_name, int(device)), assumed_align=4).mark_layout_dynamic(leading_dim=3) if has_seed else None,
            (
                from_dlpack(DeviceView(256, (1, HO, DV, DK), "float32", int(device)), assumed_align=16).mark_layout_dynamic(leading_dim=3)
                if composed is not None
                else None
            ),
            from_dlpack(seed_indices, assumed_align=4).mark_layout_dynamic() if seed_indices is not None else None,
            from_dlpack(state_x, assumed_align=16).mark_layout_dynamic(leading_dim=3),
            from_dlpack(final_state, assumed_align=16).mark_layout_dynamic(leading_dim=3) if final_state is not None else None,
            from_dlpack(final_indices, assumed_align=4).mark_layout_dynamic() if final_indices is not None else None,
            from_dlpack(checkpoints, assumed_align=16).mark_layout_dynamic(leading_dim=3) if checkpoints is not None else None,
            cuda.CUstream(int(stream)),
            from_dlpack(tail_enable, assumed_align=16).mark_layout_dynamic() if tail_enable is not None else None,
            fold_rows,
            *fold_placeholders,
            int(state_head_divisor),
            from_dlpack(state_wave_counts, assumed_align=4).mark_layout_dynamic() if state_wave_counts is not None else None,
            cache_key=repr((__name__, disk_key)),
            symbol="frost_la_kda_chain_forward_f16",
            options="--enable-tvm-ffi --opt-level 2",
        )
        if compile_host is None:
            chain_forward_cache[key] = compiled
        return compiled
    return chain_forward_cache[key]


def run_chain_forward(
    compiled,
    *,
    q,
    k,
    v,
    gate,
    beta,
    a_log,
    dt_bias,
    o,
    cu_seqlens,
    cu_pieces,
    main_rows,
    summary_rows,
    main_count,
    summary_count,
    work_items,
    work_items_summary,
    scheduler_all,
    scheduler_summary,
    scheduler_prefill,
    summary_words,
    prefill_words,
    state_h,
    state_m,
    state_x,
    seed,
    composed=None,
    seed_indices,
    final_state,
    final_indices,
    checkpoints,
    pieces,
    heads_out,
    num_seqs,
    checkpoint_every_n_tokens,
    scale,
    stream,
    batch_base=0,
    first_head_lo=0,
    tail_enable=None,
    fold_buffers=(None,) * 4,
    state_wave_counts=None,
) -> None:
    """Launch the compiled chain with the current buffers and stream."""
    buffers = locals()
    cpp_launcher.launch(
        compiled,
        int(pieces),
        int(heads_out),
        int(num_seqs),
        int(checkpoint_every_n_tokens),
        float(scale),
        int(batch_base),
        int(first_head_lo),
        *(buffers[name] for name in CHAIN_FORWARD_BUFFERS),
        cuda.CUstream(int(stream)),
        tail_enable,
        *fold_buffers,
        state_wave_counts,
    )


CHAIN_SUMMARY_BUFFERS = (
    "k",
    "v",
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
    "scheduler_summary",
    "summary_words",
    "state_h",
    "state_m",
    "state_h",
    "state_m",
    "state_x",
    "seed",
    "final_state",
    "transition",
)

chain_summary_cache = {}


@cute.jit
def chain_summary_host(
    unit_chunks: cutlass.Constexpr[int],
    b_t: cutlass.Constexpr[int],
    length_rule: cutlass.Constexpr[bool],
    summary_cfg: cutlass.Constexpr,
    dim_v: cutlass.Constexpr[int],
    dim_k: cutlass.Constexpr[int],
    chain_rows: cutlass.Constexpr[int],
    has_seed: cutlass.Constexpr[bool],
    emit_summary: cutlass.Constexpr[bool],
    tail: cutlass.Constexpr[bool],
    pieces: cutlass.Int32,
    heads_out: cutlass.Int32,
    num_seqs: cutlass.Int32,
    batch_base: cutlass.Int32,
    first_head_lo: cutlass.Int32,
    k: cute.Tensor,
    v: cute.Tensor,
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
    scheduler_summary: cute.Tensor,
    summary_words: cute.Tensor,
    state_h_summary: cute.Tensor,
    state_m_summary: cute.Tensor,
    state_h_chain: cute.Tensor,
    state_m_chain: cute.Tensor,
    state_x_chain: cute.Tensor,
    seed: Optional[cute.Tensor],
    final_state: cute.Tensor,
    transition: Optional[cute.Tensor],
    stream: cuda.CUstream,
    tail_enable: Optional[cute.Tensor] = None,
) -> None:
    """The chain of the summary node: the chain forward without its main pass."""
    cu_full = None
    if cutlass.const_expr(tail):
        cu_full = cu_seqlens
        cu_seqlens = cute.make_tensor(cu_seqlens.iterator + batch_base, cute.make_layout((num_seqs + cutlass.Int32(1),), stride=(1,)))
        if cutlass.const_expr(seed is not None):
            seed = cute.make_tensor(
                seed.iterator + batch_base * seed.stride[0], cute.make_layout((num_seqs, seed.shape[1], seed.shape[2], seed.shape[3]), stride=seed.stride)
            )
        final_state = cute.make_tensor(
            final_state.iterator + batch_base * final_state.stride[0],
            cute.make_layout((num_seqs, final_state.shape[1], final_state.shape[2], final_state.shape[3]), stride=final_state.stride),
        )
        if cutlass.const_expr(transition is not None):
            transition = cute.make_tensor(
                transition.iterator + batch_base * transition.stride[0],
                cute.make_layout((num_seqs, transition.shape[1], transition.shape[2], transition.shape[3]), stride=transition.stride),
            )
    kda_chain_prologue_f16.chain_prologue(
        pieces,
        unit_chunks,
        b_t,
        length_rule,
        summary_cfg.max_active_clusters,
        heads_out,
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
        summary_words,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        k,
        v,
        gate,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        stream,
        tail=tail,
        first_head_lo=first_head_lo,
        cu_full=cu_full,
        batch_base=batch_base,
        tail_enable=tail_enable,
    )
    kda_summary_f16.host(
        summary_cfg,
        k,
        v,
        gate,
        a_log,
        dt_bias,
        beta,
        cu_pieces,
        None,
        None,
        state_h_summary,
        state_m_summary,
        work_items,
        main_count,
        scheduler_summary,
        summary_words,
        stream,
    )
    head_floor = None
    if cutlass.const_expr(tail):
        head_floor = first_head_lo
    launch_state_chain(
        heads_out,
        dim_v,
        dim_k,
        chain_rows,
        pieces,
        False,
        False,
        has_seed,
        True,
        emit_summary,
        True,
        num_seqs,
        state_h_chain,
        state_m_chain,
        state_x_chain,
        seed,
        final_state,
        transition,
        main_rows,
        None,
        None,
        stream,
        mTailEnable=tail_enable,
        first_head_lo=head_floor,
    )


def build_chain_summary(
    *,
    k,
    v,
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
    scheduler_summary,
    summary_words,
    state_h,
    state_m,
    state_x,
    seed,
    final_state,
    transition,
    pieces,
    heads_out,
    num_seqs,
    unit_chunks,
    b_t,
    length_rule,
    log_gate,
    safe_gate,
    gate_lower_bound,
    use_qk_l2norm,
    use_beta_sigmoid,
    allow_neg_eigval,
    chain_rows,
    device,
    num_sm,
    stream,
    tail=False,
    tail_enable=None,
    compile_host=None,
):
    """Compile (cached per static config) the summary chain launch over the buffers of one plan; ``pieces``, ``heads_out``
    and ``num_seqs`` are launch arguments."""
    DK = k.shape[2]
    DV = v.shape[2]
    HO = gate.shape[1]
    if not safe_gate:
        a_log = None
        dt_bias = None
    io_dtype = get_dtype(k.dtype)
    gate_dtype = get_dtype(gate.dtype)
    has_seed = seed is not None
    emit_summary = transition is not None
    seed_name = dtype_name(seed.dtype) if has_seed else "float32"
    tail_name = dtype_name(final_state.dtype)
    summary_name = dtype_name(transition.dtype) if emit_summary else "float32"
    gate_scale_log2 = float(gate_lower_bound) * kda_summary_f16.LOG2_E
    disk_key = (
        str(k.dtype),
        str(cu_seqlens.dtype),
        str(gate.dtype),
        str(a_log.dtype) if a_log is not None else "none",
        str(dt_bias.dtype) if dt_bias is not None else "none",
        str(beta.dtype),
        seed_name,
        tail_name,
        summary_name,
        int(num_sm),
        DK,
        DV,
        int(unit_chunks),
        int(b_t),
        bool(length_rule),
        bool(log_gate),
        bool(safe_gate),
        float(gate_lower_bound),
        bool(use_qk_l2norm),
        bool(use_beta_sigmoid),
        bool(allow_neg_eigval),
        has_seed,
        emit_summary,
        int(chain_rows),
        bool(tail),
        tail_enable is not None,
    )
    key = (*disk_key, int(device))
    if compile_host is not None or key not in chain_summary_cache:
        summary_cfg = kda_summary_f16.build_cfg(
            io_dtype,
            gate_dtype,
            use_initial_state=False,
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
        compiled = (compile_cached if compile_host is None else compile_host)(
            chain_summary_host,
            int(unit_chunks),
            int(b_t),
            bool(length_rule),
            summary_cfg,
            DV,
            DK,
            int(chain_rows),
            has_seed,
            emit_summary,
            bool(tail),
            cutlass.Int32(int(pieces)),
            cutlass.Int32(int(heads_out)),
            cutlass.Int32(int(num_seqs)),
            cutlass.Int32(0),
            cutlass.Int32(0),
            from_dlpack(k, assumed_align=16).mark_layout_dynamic(leading_dim=2),
            from_dlpack(v, assumed_align=16).mark_layout_dynamic(leading_dim=2),
            from_dlpack(gate, assumed_align=16).mark_layout_dynamic(leading_dim=2),
            from_dlpack(beta, assumed_align=4).mark_layout_dynamic(leading_dim=1),
            from_dlpack(a_log, assumed_align=4).mark_layout_dynamic() if a_log is not None else None,
            from_dlpack(dt_bias, assumed_align=16).mark_layout_dynamic(leading_dim=len(dt_bias.shape) - 1) if dt_bias is not None else None,
            from_dlpack(cu_seqlens, assumed_align=8 if str(cu_seqlens.dtype).endswith("int64") else 4).mark_layout_dynamic(),
            from_dlpack(cu_pieces, assumed_align=4).mark_layout_dynamic(),
            from_dlpack(main_rows, assumed_align=16).mark_layout_dynamic(),
            from_dlpack(summary_rows, assumed_align=16).mark_layout_dynamic(),
            from_dlpack(main_count, assumed_align=4).mark_layout_dynamic(),
            from_dlpack(summary_count, assumed_align=4).mark_layout_dynamic(),
            work_items_placeholder,
            from_dlpack(scheduler_all, assumed_align=4).mark_layout_dynamic(),
            from_dlpack(scheduler_summary, assumed_align=4).mark_layout_dynamic(),
            from_dlpack(summary_words, assumed_align=128).mark_layout_dynamic(),
            from_dlpack(state_h, assumed_align=16).mark_layout_dynamic(leading_dim=3),
            from_dlpack(state_m, assumed_align=16).mark_layout_dynamic(leading_dim=3),
            from_dlpack(DeviceView(256, (1, HO, DV, DK), "float32", int(device)), assumed_align=16).mark_layout_dynamic(leading_dim=3),
            from_dlpack(DeviceView(256, (1, HO, DK, DK), "float32", int(device)), assumed_align=16).mark_layout_dynamic(leading_dim=3),
            from_dlpack(DeviceView(256, (1, HO, DV, DK), "float32", int(device)), assumed_align=16).mark_layout_dynamic(leading_dim=3),
            from_dlpack(DeviceView(256, (1, HO, DV, DK), seed_name, int(device)), assumed_align=4).mark_layout_dynamic(leading_dim=3) if has_seed else None,
            from_dlpack(DeviceView(256, (1, HO, DV, DK), tail_name, int(device)), assumed_align=4).mark_layout_dynamic(leading_dim=3),
            (
                from_dlpack(DeviceView(256, (1, HO, DK, DK), summary_name, int(device)), assumed_align=16).mark_layout_dynamic(leading_dim=3)
                if emit_summary
                else None
            ),
            cuda.CUstream(int(stream)),
            from_dlpack(tail_enable, assumed_align=16).mark_layout_dynamic() if tail_enable is not None else None,
            cache_key=repr((__name__, disk_key)),
            symbol="frost_la_kda_chain_summary_f16",
            options="--enable-tvm-ffi --opt-level 2",
        )
        if compile_host is None:
            chain_summary_cache[key] = compiled
        return compiled
    return chain_summary_cache[key]


def run_chain_summary(
    compiled,
    *,
    k,
    v,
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
    scheduler_summary,
    summary_words,
    state_h,
    state_m,
    state_x,
    seed,
    final_state,
    transition,
    pieces,
    heads_out,
    num_seqs,
    stream,
    batch_base=0,
    first_head_lo=0,
    tail_enable=None,
) -> None:
    """Replay the summary chain: one crossing into the DSL for the three launches."""
    buffers = locals()
    cpp_launcher.launch(
        compiled,
        int(pieces),
        int(heads_out),
        int(num_seqs),
        int(batch_base),
        int(first_head_lo),
        *(buffers[name] for name in CHAIN_SUMMARY_BUFFERS),
        cuda.CUstream(int(stream)),
        tail_enable,
    )
