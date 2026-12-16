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

"""
Chunked Kimi Delta Attention (KDA) recompute (state/checkpoint-only) kernel for SM100 / SM103 / SM107 (Cutlass primitives):
the BT = 16 schedule with a per-key-channel decay, the recurrent state and its checkpoint series, with no Q or O path.

Algorithm overview (per chunk c, tokens [cC, (c+1)C)):
  Inputs : K[BT,DK], V[BT,DV], Gate[BT,DK] (per-channel gate), Beta[BT] (scalar LR)
  State  : S_prev[DK,DV]  (recurrent state, held in TMEM, fp32 carry; seeded from zero, initial_state, the identity
           (chain M) or a coarse checkpoint row (series recompute))

  Preprocessing (compute group 0, two ping-pong groups of four warps):
    g[t,d]           = sum_{l=0}^{t} log2(Gate_ld)             per-channel cumulative log2 of gates (safe-gate / log)
    K decay[t,d]     = K[t,d] * exp2(+g[t,d])                    (KK A operand, K*state B operand)
    K inv[t,d]       = K[t,d] * exp2(-g[t,d])                    (KK / A tile B operand)
    K restore[t,d]   = K[t,d] * exp2(g[BT-1,d] - g[t,d])         (state update B operand)
    (optional in-kernel Q/K L2-norm folds 1/|q|, 1/|k| into the operands)

  KK (register MMA) : W_kk[BT,BT] = K decay @ K inv^T;  L = Beta * tril(W_kk, -1)
  T_inv (register MMA) : T_inv = (I + L)^-1 blockwise, 4x4 diagonal blocks then the 4 -> 8 and 8 -> 16 corrections
  K*state GEMM   : KS[BT,DV] = K decay @ S_prev    (key applied to state)
  U GEMM         : U[BT,DV]  = T_inv @ Y,  Y = Beta * (V - KS) (BF16: fp32 residual and Beta multiply, then one Y rounding)
  KV update GEMM : S_upd[DK,DV] = K restore^T @ U   (state update, BT contraction, left then right key half)

  Epilogue:
    S_next    = exp2(g[BT-1,:]) .* S_prev + S_upd      (per-channel decay of the state in TMEM, then the update)
    checkpoint rows every checkpoint_every_n_tokens; the final state at write_end == batch_num_chunks

SMEM layout (stage counts live in kda_recompute_config.py; enable_checkpoints compiles trim the raw stages to 6 and add
the checkpoint buffer; sizes at DK = DV = 128, bf16 io, fp32 Gate):
  Buffer                       Size (B)  Stages
  K / V (raw)                  2 x 4096       8
  Gate (raw)                       8192       8    <-- bf16 Gate: 4096 plus a 4-stage fp32 exchange ring
  Beta                               64       8
  K decay / K inv / K restore  3 x 4096       2
  T_inv (intermediate)             1024       2
  checkpoint staging              32768       2    <-- enable_checkpoints only (aliases V otherwise)
  scheduler ticket ring               4       8    <-- next-tile publish ring
  state scratch (per CG1 warp)     2048       1    <-- fp32 states: the coalesced state I/O of common/state_io.py (checkpoint rows in their own dtype over it)
  steep ballot words                 64       -    <-- STEEP_FAST / STEEP_EXACT only; one element per array under STEEP_OFF
  steep last-token decay factors      1024       -
  steep k inverse norms             128       -
  steep tile words                   16       2
  steep correction tiles           2048       2

TMEM layout (512 columns allocated):
  Buffer                  Cols
  state                   128     <-- DKxDV fp32 (doubles as the final state acc)
  state input              64     <-- f16 state staging (K*state A operand)
  K*state acc              16
  U acc                    16
  Y input                   8     <-- f16 packed
  U input                   8

Warp assignments (16 warps = 512 threads):
  warps 0-7     : compute group 0 - Gate prefix scan, decay/restore operands, left state halves (two ping-pong groups)
  warps 8-11    : compute group 1 - state seed, right state halves, Y / U staging, checkpoint rows, final state store
  warp  12      : register-MMA warp - KK and the blockwise T_inv
  warp  13      : MMA warp       - every tcgen05 GEMM; TMEM lifecycle
  warp  14      : TMA load warp  - loads K, V, Gate; stages Beta
  warp  15      : epilogue warp  - checkpoint TMA stores
"""

import dataclasses
from dataclasses import dataclass
import functools
from typing import NamedTuple, Optional, Type

import cuda.bindings.driver as cuda_driver
from cudnn.frost.tile_dsl.consume import consume_then_arrive, consumed_zero, release_zero

import cutlass
import cutlass.experimental.cuda as cuda
import cutlass.experimental.primitives as nvvm
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack

from ..common.split_k import ORDER_CAPACITY, ORDER_ELEMENTS, ORDER_THREADS, decode_work_item, gen_interval_items, expanded_cu_seqlen, order_body, write_piece_item
from ..common.state_io import (
    STATE_XFER_COLS,
    STATE_XFER_PIECES,
    STATE_XFER_PIECE_BYTES,
    STATE_XFER_ROWS,
    coalesced_state_from_tmem,
    coalesced_state_loads,
    scratch_put,
    scratch_take,
    state_scratch_maps,
)
from ..common.tail import gate_body
from ..common.host import get_dtype
from ..common.blockwise_inverse import invert_unit_lower_16x16_fragments
from ..common.steep_decay import (
    STEEP_EXACT,
    STEEP_FAST,
    STEEP_OFF,
    add_steep_corrections,
    encode_gate_exchange,
    lane_steep_bits,
    row_operand_scales,
    steep_mode_for,
    steep_exit_unless_flagged,
    steep_row_corrections,
    steep_ticket,
    steep_tile_mask,
)
from ..common.thd import TENSOR_MAP_QWORDS, emit_checkpoint_seq_descs, emit_seq_descs
from .kda_recompute_config import CFG

from cudnn.frost.tile_dsl.barrier import (
    wait_on_dependent_grids,
    advance,
    MBarrier,
    PipelineState,
    Producer,
)
from cudnn.frost.tile_dsl.handles import MmaDesc, SmemTile, tma_slice_runtime_desc
from cudnn.frost.tile_dsl.mma import desc_opaque, mma_step, mma_ts_step
from cudnn.frost.tile_dsl.swizzle import swizzle_xor_128b, swizzle_xor_32b
from cudnn.frost.tile_dsl.tma import ld_global_v4, tma_load_tile, tma_store_commit, tma_store_tile, tma_store_wait, tma_tensormap_acquire
from cudnn.frost.tile_dsl.pointwise import (
    opaque_i32,
    sigmoid,
    opaque_f32_zero,
    opaque_i32_zero,
    fadd2,
    fmul2,
    ffma2,
    fp32_to_fp16,
)

from ..common.residual import residual_operand
from cudnn.frost.pdl import graph_pdl_default

USE_PDL = graph_pdl_default()

LOG2_E: float = 1.4426950408889634
DEFAULT_GATE_LOWER_BOUND: float = -5.0
L2_NORM_EPS: float = 1.0e-6


class KdaRecomputeBars(NamedTuple):
    """Every inter-warp handoff as an ``MBarrier`` over its ring."""

    mb_raw_ready: MBarrier
    mb_raw_done: MBarrier
    mb_gate_exchange_ready: MBarrier

    mb_beta_ready: MBarrier
    mb_beta_done: MBarrier

    mb_state_k_acc_ready: MBarrier
    mb_u_acc_ready: MBarrier

    mb_state_input_cg1_ready: MBarrier
    mb_state_input_cg0_ready: MBarrier
    mb_y_input_ready: MBarrier
    mb_u_input_ready: MBarrier

    mb_t_inv_ready: MBarrier
    mb_t_inv_done: MBarrier
    mb_qk_scale_ready: MBarrier
    mb_k_decay_inv_cg0_ready: MBarrier
    mb_decay_tcgen05_done: MBarrier
    mb_decay_register_mma_done: MBarrier
    mb_k_restore_done: MBarrier

    mb_state_acc_cg0_done: MBarrier
    mb_state_acc_cg1_done: MBarrier
    mb_tmem_done: MBarrier

    mb_checkpoint_tmastg_ready: MBarrier
    mb_checkpoint_tmastg_done: MBarrier

    mb_scheduler_ready: MBarrier
    mb_scheduler_done: MBarrier
    mb_proof_decision: MBarrier | None
    proof_decision: object


def make_bars(cfg) -> KdaRecomputeBars:
    """KdaRecomputeBars constructor."""

    def alloc(n):
        return cutlass.Array(cutlass.Int64, n, space=cutlass.AddressSpace.smem, alignment=8)

    CG0_GROUP_WARPS = cfg.cg0_warps_per_group
    CG1_WARPS = len(cfg.compute_group_1_warp_ids)

    # Generic shared-memory readers/writers each return their own credit.
    # TMEM/TMA completion retains its warp-granular contract.
    restore_done = MBarrier(alloc(cfg.smem_decay_stages), try_wait=True, stages=cfg.smem_decay_stages, init_count=1, producer=Producer.MMA_COMMIT)
    left_done = right_done = restore_done
    if cutlass.const_expr(not cfg.proof_one_wave):
        left_done = MBarrier(alloc(cfg.smem_decay_stages), try_wait=True, stages=cfg.smem_decay_stages, init_count=1, producer=Producer.MMA_COMMIT)
        right_done = MBarrier(alloc(cfg.smem_decay_stages), try_wait=True, stages=cfg.smem_decay_stages, init_count=1, producer=Producer.MMA_COMMIT)

    return KdaRecomputeBars(
        mb_raw_ready=MBarrier(alloc(cfg.smem_raw_stages), try_wait=True, stages=cfg.smem_raw_stages, init_count=1, producer=Producer.TMA_LOAD),
        mb_raw_done=MBarrier(
            alloc(cfg.smem_raw_stages),
            try_wait=True,
            stages=cfg.smem_raw_stages,
            init_count=(CG0_GROUP_WARPS + CG1_WARPS) * cfg.threads_per_warp,
            producer=Producer.THREAD,
        ),
        mb_gate_exchange_ready=MBarrier(
            alloc(cfg.smem_raw_stages), try_wait=True, stages=cfg.smem_raw_stages, init_count=CG0_GROUP_WARPS * cfg.threads_per_warp, producer=Producer.THREAD
        ),
        mb_beta_ready=MBarrier(
            alloc(cfg.smem_raw_stages), try_wait=True, stages=cfg.smem_raw_stages, init_count=cfg.threads_per_warp, producer=Producer.THREAD
        ),
        mb_beta_done=MBarrier(
            alloc(cfg.smem_raw_stages), try_wait=True, stages=cfg.smem_raw_stages, init_count=(1 + CG1_WARPS) * cfg.threads_per_warp, producer=Producer.THREAD
        ),
        mb_state_k_acc_ready=MBarrier(alloc(1), try_wait=True, stages=1, init_count=1, producer=Producer.MMA_COMMIT),
        mb_u_acc_ready=MBarrier(alloc(1), try_wait=True, stages=1, init_count=1, producer=Producer.MMA_COMMIT),
        mb_state_input_cg1_ready=MBarrier(alloc(1), try_wait=True, stages=1, init_count=CG1_WARPS * cfg.threads_per_warp, producer=Producer.THREAD),
        mb_state_input_cg0_ready=MBarrier(alloc(1), try_wait=True, stages=1, init_count=CG0_GROUP_WARPS * cfg.threads_per_warp, producer=Producer.THREAD),
        mb_y_input_ready=MBarrier(alloc(1), try_wait=True, stages=1, init_count=CG1_WARPS * cfg.threads_per_warp, producer=Producer.THREAD),
        mb_u_input_ready=MBarrier(alloc(1), try_wait=True, stages=1, init_count=(CG1_WARPS + CG0_GROUP_WARPS) * cfg.threads_per_warp, producer=Producer.THREAD),
        mb_t_inv_ready=MBarrier(
            alloc(cfg.smem_intermediate_stages), try_wait=True, stages=cfg.smem_intermediate_stages, init_count=cfg.threads_per_warp, producer=Producer.THREAD
        ),
        mb_t_inv_done=MBarrier(
            alloc(cfg.smem_intermediate_stages), try_wait=True, stages=cfg.smem_intermediate_stages, init_count=1, producer=Producer.MMA_COMMIT
        ),
        mb_qk_scale_ready=MBarrier(
            alloc(cfg.qk_scale_ready_stages),
            try_wait=True,
            stages=cfg.qk_scale_ready_stages,
            init_count=CG0_GROUP_WARPS * cfg.threads_per_warp,
            producer=Producer.THREAD,
        ),
        mb_k_decay_inv_cg0_ready=MBarrier(
            alloc(cfg.smem_decay_stages),
            try_wait=True,
            stages=cfg.smem_decay_stages,
            init_count=CG0_GROUP_WARPS * cfg.threads_per_warp,
            producer=Producer.THREAD,
        ),
        mb_decay_tcgen05_done=MBarrier(alloc(cfg.smem_decay_stages), try_wait=True, stages=cfg.smem_decay_stages, init_count=1, producer=Producer.MMA_COMMIT),
        mb_decay_register_mma_done=MBarrier(
            alloc(cfg.smem_decay_stages), try_wait=True, stages=cfg.smem_decay_stages, init_count=cfg.threads_per_warp, producer=Producer.THREAD
        ),
        mb_k_restore_done=restore_done,
        mb_state_acc_cg0_done=left_done,
        mb_state_acc_cg1_done=right_done,
        mb_tmem_done=MBarrier(alloc(1), try_wait=True, stages=1, init_count=CG1_WARPS * cfg.threads_per_warp, producer=Producer.THREAD),
        mb_checkpoint_tmastg_ready=MBarrier(
            alloc(cfg.smem_checkpoint_stages),
            try_wait=True,
            stages=cfg.smem_checkpoint_stages,
            init_count=(CG0_GROUP_WARPS + CG1_WARPS) * cfg.threads_per_warp,
            producer=Producer.THREAD,
        ),
        mb_checkpoint_tmastg_done=MBarrier(
            alloc(cfg.smem_checkpoint_stages), try_wait=True, stages=cfg.smem_checkpoint_stages, init_count=1, producer=Producer.THREAD
        ),
        mb_scheduler_ready=MBarrier(alloc(cfg.scheduler_stages), try_wait=True, stages=cfg.scheduler_stages, init_count=1, producer=Producer.THREAD),
        mb_scheduler_done=MBarrier(
            alloc(cfg.scheduler_stages), try_wait=True, stages=cfg.scheduler_stages, init_count=15 * cfg.threads_per_warp, producer=Producer.THREAD
        ),
        mb_proof_decision=(MBarrier(alloc(1), stages=1, try_wait=True, init_count=1, producer=Producer.THREAD) if cfg.proof_chunk else None),
        proof_decision=(cutlass.Array(cutlass.Int32, 1, space=cutlass.AddressSpace.smem, alignment=4) if cfg.proof_chunk else None),
    )


@cute.jit
def proof_available(bars):
    bars.mb_proof_decision.wait(0)
    return bars.proof_decision[0] == cutlass.Int32(1)


@cute.jit
def proof_piece_start(chunks, piece, pieces: cutlass.Constexpr[int]):
    # The ordered CTA covers the longer prefix while the proof CTAs work.
    prefix = (chunks * 3) // 16
    later_start = prefix + ((chunks - prefix) * (piece - 1)) // (pieces - 1)
    return cutlass.Int32(0) if piece == 0 else later_start


@cute.jit
def publish_proof_decision(cfg, bars, mProofState, head, elect_one):
    # Read the completion word once. An absent proof cannot delay the reference.
    if elect_one:
        address = (mProofState.iterator + mProofState.layout((1, 0, 8, head))).raw_ptr().toint(cutlass.Int64)
        bars.proof_decision[0] = nvvm.inline_ptx(
            "ld.acquire.gpu.global.b32 $0, [$1];",
            write_only_types=[cutlass.Int32], read_only_args=[address],
        )
        if cutlass.const_expr(cfg.anchor_pieces):
            anchor_flag = (mProofState.iterator + mProofState.layout((1, 0, 11, head))).raw_ptr().toint(cutlass.Int64)
            anchor_match = nvvm.inline_ptx("ld.acquire.gpu.global.b32 $0, [$1];", write_only_types=[cutlass.Int32], read_only_args=[anchor_flag])
            bars.proof_decision[0] = bars.proof_decision[0] & cutlass.Int32(anchor_match == 8)
        bars.mb_proof_decision.arrive()


@cute.jit
def copy_proven_state(cfg, state, output, output_slot, head, thread, threads: cutlass.Constexpr[int]):
    source = (state.iterator + state.layout((0, head, 0, 0))).raw_ptr()
    dest = (output.iterator + output.layout((output_slot, head, 0, 0))).raw_ptr()
    for vector in cutlass.range_constexpr((cfg.d_v * cfg.d_k) // (4 * threads)):
        offset = 4 * (vector * threads + thread)
        (dest + offset).store((source + offset).load(count=4, alignment=16), alignment=16)



@cute.jit
def finish_proof(cfg, table, slot, head, warp, lane, rz):
    # Each CTA arrives after the complete FP32 output or all four comparisons.
    # The last CTA acquires every preceding release through this head's counter.
    nvvm.barrier_cta_sync(4, thread_count=len(cfg.compute_group_1_warp_ids) * cfg.threads_per_warp)
    if warp == 0:
        counter = (table.iterator + table.layout((slot, 0, 10, head))).raw_ptr().toint(cutlass.Int64)
        old = cutlass.Int32(-1)
        if lane == 0:
            old = nvvm.inline_ptx(
                "atom.acq_rel.gpu.global.add.u32 $0, [$1], 1;",
                write_only_types=[cutlass.Int32], read_only_args=[counter],
            )
        old = cute.arch.shuffle_sync(old, 0)
        if old == slot - 1:
            # The shuffle carries the winning lane's decision. The warp barrier
            # makes its acquire visible to the lanes loading the verdicts.
            nvvm.bar_warp_sync(cute.arch.FULL_MASK)
            checked_head = head + consumed_zero(old, rz)
            valid = cutlass.Boolean(True)
            if lane < (slot - 1) * 4:
                valid = table[slot, checked_head, lane // 4, lane % 4] == cutlass.Float32(1)
            passed = nvvm.vote_sync(0xFFFFFFFF, valid, "all")
            if lane == 0 and passed:
                signal = (table.iterator + table.layout((slot, 0, 8, head))).raw_ptr().toint(cutlass.Int64)
                nvvm.inline_ptx("st.release.gpu.global.b32 [$0], $1;", read_only_args=[signal, cutlass.Int32(1)])


@cute.jit
def scheduler_publish_next(cfg, bars, sScheduler, mScheduler, scheduler_state, num_ctas, elect_one):
    """TMA-LDG-warp side: pull the next tile off the global ticket, publish it."""
    if cutlass.const_expr(cfg.proof_one_wave):
        return num_ctas, scheduler_state
    bars.mb_scheduler_done[scheduler_state.idx].wait(scheduler_state.phase)
    if elect_one:
        fetched = steep_ticket(cfg, mScheduler)
        sScheduler[scheduler_state.idx] = num_ctas + fetched
    nvvm.bar_warp_sync(cute.arch.FULL_MASK)
    next_tile = sScheduler[scheduler_state.idx]
    if elect_one:
        bars.mb_scheduler_ready[scheduler_state.idx].arrive()
    return next_tile, advance(scheduler_state, cfg.scheduler_stages)


@cute.jit
def scheduler_next_tile(cfg, bars, sScheduler, scheduler_state, elect_one, rz):
    """Consumer side: read the TMA-LDG warp's published next tile."""
    if cutlass.const_expr(cfg.proof_one_wave):
        return cutlass.Int32(cfg.max_active_clusters), scheduler_state
    bars.mb_scheduler_ready[scheduler_state.idx].wait(scheduler_state.phase)
    next_tile = sScheduler[scheduler_state.idx]
    consume_then_arrive(bars.mb_scheduler_done[scheduler_state.idx], next_tile, rz)
    return next_tile, advance(scheduler_state, cfg.scheduler_stages)


@cute.jit
def stage_beta(cfg, mBeta, sBeta_raw, bars, stage, free_phase, lane_idx, chunk_idx, batch_start, batch_seqlen, head):
    bars.mb_beta_done[stage].wait(free_phase)
    if lane_idx < cfg.b_t:
        token_idx = chunk_idx * cfg.b_t + lane_idx
        beta_value = cutlass.Float32(0.0)
        if token_idx < batch_seqlen:
            beta_value = mBeta[batch_start + token_idx, head].to(cutlass.Float32)
            if cutlass.const_expr(cfg.beta_sigmoid):
                beta_value = (sigmoid(beta_value) * (2.0 if cfg.allow_neg_eigval else 1.0)).to(mBeta.element_type).to(cutlass.Float32)
        sBeta_raw[stage * cfg.b_t + lane_idx] = beta_value
    bars.mb_beta_ready[stage].arrive()


@cute.jit
def epilogue_warp(
    cfg,
    total_tiles,
    bidx,
    num_ctas,
    cu_seqlens,
    mWorkItems,
    sScheduler,
    mBeta,
    sBeta_raw,
    lane_idx,
    sCheckpoint_raw,
    desc_checkpoint_base,
    checkpoint_every_n_tokens,
    bars,
    rz,
) -> None:
    """Issue checkpoint stores or stage beta for state-only one-wave plans."""
    elect_one = nvvm.elect_sync()
    nvvm.setmaxregister(cfg.num_regs_other, nvvm.SetMaxRegisterAction.DECREASE)
    if cutlass.const_expr(cfg.enable_checkpoints):
        sCheckpoint_tma = SmemTile(
            base=sCheckpoint_raw,
            elems_per_stage=(cfg.d_k * cfg.d_v),
            stages=cfg.smem_checkpoint_stages,
            leading_byte_offset=0,
            stride_byte_offset=0,
            layout=0,
            tma_loads_per_tile=(cfg.d_k // 64),
            tma_granu_elems=64,
            tma_subtile_stride_elems=cfg.d_v * 64,
        )
    checkpoint_ready_index = PipelineState.start(phase=0)
    beta_stage = PipelineState.start(phase=1)
    scheduler_state = PipelineState.start(phase=0)
    tile_idx = cutlass.Int32(bidx)
    while tile_idx < total_tiles:
        batch_idx, head_idx, batch_start, batch_end, batch_seqlen, batch_num_chunks, write_start, write_end, compute_start, compute_end = decode_work_item(
            cfg, tile_idx, mWorkItems
        )
        if cutlass.const_expr(cfg.proof_one_wave):
            trial_length = write_end - compute_start
            for window in cutlass.range(2 if cfg.proof_chunk else 1, unroll=1):
                first = cutlass.Int32(0)
                limit = trial_length
                if cutlass.const_expr(cfg.proof_chunk):
                    cut = cutlass.Int32(cfg.proof_chunk)
                    if window == 0:
                        limit = cutlass.min(trial_length, cut)
                    elif trial_length > cut:
                        first = cut
                        if proof_available(bars):
                            limit = cut
                    else:
                        first = trial_length
                for chunk in cutlass.range(compute_start + first, compute_start + limit, unroll=1):
                    stage_beta(cfg, mBeta, sBeta_raw, bars, beta_stage.idx, beta_stage.phase, lane_idx, chunk, batch_start, batch_seqlen, head_idx)
                    beta_stage = advance(beta_stage, cfg.smem_raw_stages)
        if cutlass.const_expr(cfg.enable_checkpoints):
            head_o = head_idx
            checkpoint_slot = batch_idx * cutlass.Int32(TENSOR_MAP_QWORDS)
            desc_checkpoint_slot = (desc_checkpoint_base + checkpoint_slot).tospace(cutlass.AddressSpace.generic)
            checkpoint_chunks = checkpoint_every_n_tokens // cutlass.Int32(cfg.b_t)
            checkpoint_quotient = (compute_start + cutlass.Int32(1)) // checkpoint_chunks
            checkpoint_remainder = (compute_start + cutlass.Int32(1)) % checkpoint_chunks
            if elect_one:
                tma_tensormap_acquire(desc_checkpoint_slot)
            num_chunks_tile = write_end - compute_start
            first_row_store = num_chunks_tile > 0 and write_start == 0
            if cutlass.const_expr(cfg.seed_checkpoints):
                first_row_store = num_chunks_tile > 0
            if first_row_store:
                checkpoint_stage = checkpoint_ready_index.idx
                bars.mb_checkpoint_tmastg_ready[checkpoint_stage].wait(checkpoint_ready_index.phase)
                checkpoint_ready_index = advance(checkpoint_ready_index, cfg.smem_checkpoint_stages)
                checkpoint_slice = tma_slice_runtime_desc(
                    desc_checkpoint_slot, cutlass.Int32(0), cutlass.Int32(0), write_start, head_o // cfg.checkpoint_head_divisor
                )
                tma_store_tile(sCheckpoint_tma[checkpoint_stage], checkpoint_slice, acquire=False)
                tma_store_commit()
                tma_store_wait(0)
                if nvvm.elect_sync():
                    bars.mb_checkpoint_tmastg_done[checkpoint_stage].arrive()
            for local_chunk_idx in cutlass.range(num_chunks_tile, unroll=1):
                chunk_idx = compute_start + local_chunk_idx
                if local_chunk_idx > 0:
                    # ---- checkpoint store --------------------------------------------
                    do_checkpoint = checkpoint_remainder == 0
                    do_checkpoint = do_checkpoint and chunk_idx >= write_start
                    if do_checkpoint:
                        checkpoint_stage = checkpoint_ready_index.idx
                        bars.mb_checkpoint_tmastg_ready[checkpoint_stage].wait(checkpoint_ready_index.phase)
                        checkpoint_ready_index = advance(checkpoint_ready_index, cfg.smem_checkpoint_stages)
                        checkpoint_entry = checkpoint_quotient
                        checkpoint_slice = tma_slice_runtime_desc(
                            desc_checkpoint_slot, cutlass.Int32(0), cutlass.Int32(0), checkpoint_entry, head_o // cfg.checkpoint_head_divisor
                        )
                        tma_store_tile(sCheckpoint_tma[checkpoint_stage], checkpoint_slice, acquire=False)
                        tma_store_commit()
                        tma_store_wait(0)
                        if nvvm.elect_sync():
                            bars.mb_checkpoint_tmastg_done[checkpoint_stage].arrive()
                    checkpoint_remainder = checkpoint_remainder + cutlass.Int32(1)
                    if checkpoint_remainder == checkpoint_chunks:
                        checkpoint_remainder = cutlass.Int32(0)
                        checkpoint_quotient = checkpoint_quotient + cutlass.Int32(1)
        tile_idx, scheduler_state = scheduler_next_tile(cfg, bars, sScheduler, scheduler_state, elect_one, rz)


@cute.jit
def register_mma_warp(
    cfg,
    total_tiles,
    bidx,
    num_ctas,
    cu_seqlens,
    mWorkItems,
    sScheduler,
    lane_idx,
    sK_inv_raw,
    sIntermediate_raw,
    sBeta_raw,
    sK_decay_raw,
    sSteepTile,
    sSteepCorr,
    bars,
    rz,
) -> None:
    """Register-MMA warp role (warp 12): persistent scheduler loop computing the
    register-MMA blockwise T_inv."""
    nvvm.setmaxregister(cfg.num_regs_other, nvvm.SetMaxRegisterAction.DECREASE)
    elect_one = nvvm.elect_sync()

    # ---- ldmatrix/stmatrix lane decode -----------------------------------------------
    k_inv_row_coord = lane_idx % 8 + (cutlass.Int32(8) if (lane_idx // 16) else cutlass.Int32(0))
    k_inv_col_offset = cutlass.Int32(8) if ((lane_idx // 8) % 2) else cutlass.Int32(0)
    k_decay_row_coord = lane_idx % 8 + (cutlass.Int32(8) if ((lane_idx // 8) % 2) else cutlass.Int32(0))
    k_decay_col_offset = cutlass.Int32(8) if ((lane_idx // 8) // 2) else cutlass.Int32(0)
    t_inv_row_coord = lane_idx & 7
    t_inv_col_coord = cutlass.Int32(0)
    if (lane_idx // 8) & 1:
        t_inv_row_coord = t_inv_row_coord + cutlass.Int32(8)
    if lane_idx // 8 >= 2:
        t_inv_col_coord = cutlass.Int32(8)
    t_inv_idx = t_inv_row_coord * cfg.b_t + swizzle_xor_32b(t_inv_row_coord, t_inv_col_coord)
    k_inv_frag_offsets = [opaque_i32(k_inv_row_coord * 64 + swizzle_xor_128b(k_inv_row_coord, i * 16 + k_inv_col_offset, elem_bytes=2)) for i in range(4)]
    k_decay_frag_offsets = [
        opaque_i32(swizzle_xor_128b(k_decay_row_coord, k_decay_row_coord * 64 + i * 16 + k_decay_col_offset, elem_bytes=2)) for i in range(4)
    ]
    cum_chunk_base = cutlass.Int32(0)
    scheduler_state = PipelineState.start(phase=0)
    tile_idx = cutlass.Int32(bidx)
    while tile_idx < total_tiles:
        batch_idx, head_idx, batch_start, batch_end, batch_seqlen, batch_num_chunks, write_start, write_end, compute_start, compute_end = decode_work_item(
            cfg, tile_idx, mWorkItems
        )
        num_chunks_tile = write_end - compute_start
        trial_length = num_chunks_tile
        accepted = cutlass.Boolean(False)
        for window in cutlass.range(2 if cfg.proof_chunk else 1, unroll=1):
            first = cutlass.Int32(0)
            limit = trial_length
            if cutlass.const_expr(cfg.proof_chunk):
                cut = cutlass.Int32(cfg.proof_chunk)
                if window == 0:
                    limit = cutlass.min(trial_length, cut)
                elif trial_length > cut:
                    first = cut
                    accepted = proof_available(bars)
                    if accepted:
                        limit = cut
                else:
                    first = trial_length
            for local_chunk_idx in cutlass.range(first, limit, 1, unroll=1):
                cum_chunk = cum_chunk_base + local_chunk_idx
                chunk_count = cutlass.Uint32(cum_chunk)
                decay_stage = cutlass.Int32(chunk_count % cfg.smem_decay_stages)
                decay_parity = cutlass.Int32((chunk_count // cfg.smem_decay_stages) % 2)
                intermediate_stage = cutlass.Int32(chunk_count % cfg.smem_intermediate_stages)
                intermediate_free_parity = cutlass.Int32(((chunk_count // cfg.smem_intermediate_stages) + 1) % 2)
                raw_stage = cutlass.Int32(chunk_count % cfg.smem_raw_stages)
                raw_parity = cutlass.Int32((chunk_count // cfg.smem_raw_stages) % 2)
                sBeta_ptr = sBeta_raw.data_ptr() + raw_stage * cfg.b_t
                sK_inv_ptr = sK_inv_raw.data_ptr() + decay_stage * (cfg.b_t * cfg.d_k)
                sK_decay_ptr = sK_decay_raw.data_ptr() + decay_stage * (cfg.d_k * cfg.b_t)
                sIntermediate_ptr = sIntermediate_raw.data_ptr() + intermediate_stage * (2 * cfg.b_t * cfg.b_t)

                bars.mb_k_decay_inv_cg0_ready[decay_stage].wait(decay_parity)
                steep_tile_ptr = sSteepTile.data_ptr() + decay_stage * cfg.cg0_warps_per_group
                steep_tile = steep_tile_mask(cfg, steep_tile_ptr)

                # ---- KK = K decay @ K inv^T ----------------------------------------------
                kk_acc = cutlass.Array(cutlass.Float32, 8, alignment=16)
                for accum_idx in cutlass.range_constexpr(8):
                    kk_acc[accum_idx] = cutlass.Float32(0.0)

                for i in cutlass.range_constexpr((cfg.d_k // 16)):
                    k_inv_frag = nvvm.ldmatrix(sK_inv_ptr + k_inv_frag_offsets[i % 4] + (i // 4) * (cfg.b_t * 64), 4, nvvm.MMALayout.ROW)
                    k_decay_frag = nvvm.ldmatrix(sK_decay_ptr + k_decay_frag_offsets[i % 4] + (i // 4) * (cfg.b_t * 64), 4, nvvm.MMALayout.ROW)

                    mma_step(
                        kk_acc,
                        (k_decay_frag[0], k_decay_frag[1], k_decay_frag[2], k_decay_frag[3]),
                        (k_inv_frag[0], k_inv_frag[1], k_inv_frag[2], k_inv_frag[3]),
                        k_step=0,
                        M=16,
                        N=16,
                        ab_dtype=cfg.io_dtype,
                    )

                # ---- steep key channels: exact KK entries (common/steep_decay.py) ------
                if steep_tile != 0:
                    add_steep_corrections(cfg, kk_acc, sSteepCorr.data_ptr() + decay_stage * (2 * cfg.b_t * cfg.b_t), lane_idx)

                # ---- L = Beta * tril(KK, -1) ---------------------------------------------
                bars.mb_beta_ready[raw_stage].wait(raw_parity)
                row_lo = lane_idx // 4
                row_hi = row_lo + cutlass.Int32(8)
                beta_lo = (sBeta_ptr + row_lo).load().to(cutlass.Float32)
                beta_hi = (sBeta_ptr + row_hi).load().to(cutlass.Float32)
                l_regs = cutlass.Array(cutlass.Float32, 8, alignment=16)
                for accum_idx in cutlass.range_constexpr(8):
                    row_coord = row_hi if cutlass.const_expr(accum_idx % 4 >= 2) else row_lo
                    col_coord = (accum_idx // 4) * 8 + 2 * (lane_idx % 4)
                    if cutlass.const_expr(accum_idx % 2 == 1):
                        col_coord = col_coord + cutlass.Int32(1)
                    l_regs[accum_idx] = kk_acc[accum_idx] if row_coord > col_coord else cutlass.Float32(0.0)
                for pair in cutlass.range_constexpr(4):
                    beta_scale = beta_hi if cutlass.const_expr(pair % 2 == 1) else beta_lo
                    l_regs[2 * pair], l_regs[2 * pair + 1] = fmul2(l_regs[2 * pair], l_regs[2 * pair + 1], beta_scale, beta_scale)

                # ---- T_inv = (I + L)^-1 --------------------------------------------------
                tinv_acc = cutlass.Array(cutlass.Float32, 8, alignment=16)
                invert_unit_lower_16x16_fragments(cfg, l_regs, tinv_acc, lane_idx)

                bars.mb_t_inv_done[intermediate_stage].wait(intermediate_free_parity)
                nvvm.stmatrix(
                    sIntermediate_ptr + (cfg.b_t * cfg.b_t) + t_inv_idx,
                    [
                        fp32_to_fp16(tinv_acc[0], tinv_acc[1], dtype=cfg.io_dtype),
                        fp32_to_fp16(tinv_acc[2], tinv_acc[3], dtype=cfg.io_dtype),
                        fp32_to_fp16(tinv_acc[4], tinv_acc[5], dtype=cfg.io_dtype),
                        fp32_to_fp16(tinv_acc[6], tinv_acc[7], dtype=cfg.io_dtype),
                    ],
                    nvvm.MMALayout.ROW,
                    shape=nvvm.StoreShape.M8N8,
                )
                nvvm.fence_proxy("async.shared", space="cta")
                bars.mb_t_inv_ready[intermediate_stage].arrive()
                # The stored inverse consumes both beta loads before their shared slot is reused.
                bars.mb_beta_done[raw_stage].arrive()
                bars.mb_decay_register_mma_done[decay_stage].arrive()
        if cutlass.const_expr(cfg.proof_chunk):
            if accepted:
                num_chunks_tile = cutlass.Int32(cfg.proof_chunk)
        cum_chunk_base += num_chunks_tile
        tile_idx, scheduler_state = scheduler_next_tile(cfg, bars, sScheduler, scheduler_state, elect_one, rz)


@cute.jit
def tcgen05_mma_warp(
    cfg,
    total_tiles,
    bidx,
    num_ctas,
    cu_seqlens,
    mWorkItems,
    sScheduler,
    sTmem_base,
    sIntermediate,
    sK_decay,
    sK_restore_trans,
    bars,
    rz,
) -> None:
    """tcgen05-MMA warp role (warp 13): persistent scheduler loop issuing
    every state GEMM and owning the TMEM lifecycle."""
    elect_one = nvvm.elect_sync()
    nvvm.setmaxregister(cfg.num_regs_other, nvvm.SetMaxRegisterAction.DECREASE)
    nvvm.tcgen05_alloc(sTmem_base, cutlass.Int32(512), group=nvvm.CTAGroup.CTA_1)
    nvvm.barrier_cta_sync(cfg.tmem_lifecycle_barrier_id, thread_count=cfg.tmem_user_threads)
    tmem_base = sTmem_base.load()
    state_input_ptr = nvvm.make_tmem_ptr(tmem_base + cfg.tmem_state_input_offset, cutlass.Int8)
    state_k_acc_ptr = nvvm.make_tmem_ptr(tmem_base + cfg.tmem_state_k_acc_offset, cutlass.Float32)
    u_acc_ptr = nvvm.make_tmem_ptr(tmem_base + cfg.tmem_u_acc_offset, cutlass.Float32)
    y_input_ptr = nvvm.make_tmem_ptr(tmem_base + cfg.tmem_y_input_offset, cutlass.Int8)
    u_input_ptr = nvvm.make_tmem_ptr(tmem_base + cfg.tmem_u_input_offset, cutlass.Int8)
    state_dst_cg0_ptr = nvvm.make_tmem_ptr(tmem_base + cfg.tmem_state_acc_offset, cutlass.Float32)
    state_update_n = cutlass.const_expr(cfg.d_k // 2 if cfg.d_k // 2 >= 64 and not cfg.proof_one_wave else cfg.d_k)
    state_update_split = cutlass.const_expr(state_update_n < cfg.d_k)
    k_restore_right_bytes = cutlass.const_expr(cfg.b_t * 128)
    state_dst_cg1_ptr = nvvm.make_tmem_ptr(tmem_base + cfg.tmem_state_acc_offset + state_update_n, cutlass.Float32)
    state_input_cg1_index = PipelineState.start(phase=0)
    state_input_cg0_index = PipelineState.start(phase=0)
    y_input_index = PipelineState.start(phase=0)
    u_input_index = PipelineState.start(phase=0)
    qk_scale_index = PipelineState.start(phase=0)
    k_decay_ready = PipelineState.start(phase=0)
    t_inv_ready = PipelineState.start(phase=0)

    # ---- chunk-invariant GEMM descriptors --------------------------------------------
    bytes_per_element = cfg.io_dtype.width // 8
    instruction_descriptor_acc = nvvm.Tcgen05InstrDesc.build(
        c_dtype=cutlass.Float32,
        a_dtype=cfg.io_dtype,
        b_dtype=cfg.io_dtype,
        n_dim=cfg.b_t,
        m_dim=cfg.d_v,
        b_major=0,
    )
    instruction_descriptor_final_state = nvvm.Tcgen05InstrDesc.build(
        c_dtype=cutlass.Float32,
        a_dtype=cfg.io_dtype,
        b_dtype=cfg.io_dtype,
        n_dim=state_update_n,
        m_dim=cfg.d_v,
        b_major=1,
    )
    bmm_state_k_decay_desc = MmaDesc(
        M=cfg.d_v,
        N=cfg.b_t,
        K=cfg.d_k,
        bpe_a=bytes_per_element,
        bpe_b=bytes_per_element,
        tile_k_hw=16,
        btranspose=False,
        cta_group=1,
        idesc=instruction_descriptor_acc,
        kind=nvvm.Tcgen05MMAKind.F16,
    )
    bmm_y_t_inv_desc = MmaDesc(
        M=cfg.d_v,
        N=cfg.b_t,
        K=cfg.b_t,
        bpe_a=bytes_per_element,
        bpe_b=bytes_per_element,
        tile_k_hw=16,
        btranspose=False,
        cta_group=1,
        idesc=instruction_descriptor_acc,
        kind=nvvm.Tcgen05MMAKind.F16,
    )
    bmm_u_k_restore_desc = MmaDesc(
        M=cfg.d_v,
        N=state_update_n,
        K=cfg.b_t,
        bpe_a=bytes_per_element,
        bpe_b=bytes_per_element,
        tile_k_hw=16,
        btranspose=True,
        cta_group=1,
        idesc=instruction_descriptor_final_state,
        kind=nvvm.Tcgen05MMAKind.F16,
    )
    STATE_A_SEG = bmm_state_k_decay_desc.sps_B * bmm_state_k_decay_desc.tmem_advance_A
    STATE_B_SEG = bmm_state_k_decay_desc.smem_subtile_B >> 4
    STATE_K_STEPS_CG0 = bmm_state_k_decay_desc.num_k_steps // 2
    cum_chunk_base = cutlass.Int32(0)
    scheduler_state = PipelineState.start(phase=0)
    tile_idx = cutlass.Int32(bidx)
    while tile_idx < total_tiles:
        batch_idx, head_idx, batch_start, batch_end, batch_seqlen, batch_num_chunks, write_start, write_end, compute_start, compute_end = decode_work_item(
            cfg, tile_idx, mWorkItems
        )
        num_chunks_tile = write_end - compute_start
        if cutlass.const_expr(cfg.use_initial_state or cfg.seed_identity):
            seed_state = compute_start == 0
        trial_length = num_chunks_tile
        accepted = cutlass.Boolean(False)
        for window in cutlass.range(2 if cfg.proof_chunk else 1, unroll=1):
            first = cutlass.Int32(0)
            limit = trial_length
            if cutlass.const_expr(cfg.proof_chunk):
                cut = cutlass.Int32(cfg.proof_chunk)
                if window == 0:
                    limit = cutlass.min(trial_length, cut)
                elif trial_length > cut:
                    first = cut
                    accepted = proof_available(bars)
                    if accepted:
                        limit = cut
                else:
                    first = trial_length
            for local_chunk_idx in cutlass.range(first, limit, 1, unroll=1):
                cum_chunk_base + local_chunk_idx
                if cutlass.const_expr(cfg.seed_checkpoints):
                    have_state = cutlass.Boolean(True)
                elif cutlass.const_expr(cfg.use_initial_state or cfg.seed_identity):
                    have_state = local_chunk_idx > 0 or seed_state
                else:
                    have_state = local_chunk_idx > 0
                decay_stage = k_decay_ready.idx
                intermediate_stage = t_inv_ready.idx
                sK_decay_stage = sK_decay[decay_stage]
                sK_restore_stage = sK_restore_trans[decay_stage]
                sIntermediate_stage = sIntermediate[intermediate_stage]
                desc_k_decay = desc_opaque(sK_decay_stage.desc())
                desc_k_restore = desc_opaque(sK_restore_stage.desc())
                if cutlass.const_expr(state_update_split):
                    desc_k_restore_right = desc_k_restore.advance_start_address(k_restore_right_bytes)
                desc_t_inv = desc_opaque(sIntermediate_stage.shifted((cfg.b_t * cfg.b_t)).desc())

                # ---- k state = state(T) @ K decay^T --------------------------------------
                bars.mb_k_decay_inv_cg0_ready[decay_stage].wait(k_decay_ready.phase)
                k_decay_ready = advance(k_decay_ready, cfg.smem_decay_stages)
                if have_state:
                    bars.mb_state_input_cg0_ready.wait(state_input_cg0_index.phase)
                    state_input_cg0_index = advance(state_input_cg0_index, 1)

                    for f in cutlass.range_constexpr(bmm_state_k_decay_desc.num_k_steps):
                        if cutlass.const_expr(f == STATE_K_STEPS_CG0):
                            bars.mb_state_input_cg1_ready.wait(state_input_cg1_index.phase)
                            state_input_cg1_index = advance(state_input_cg1_index, 1)
                        s = f // bmm_state_k_decay_desc.sps_B
                        k = f - s * bmm_state_k_decay_desc.sps_B
                        mma_ts_step(
                            bmm_state_k_decay_desc,
                            state_input_ptr.subview(s * STATE_A_SEG),
                            desc_k_decay + s * STATE_B_SEG,
                            state_k_acc_ptr,
                            k,
                            cutlass.Boolean(f > 0),
                            issue_mma=elect_one,
                        )

                    if elect_one:
                        bars.mb_state_k_acc_ready.arrive(cta_group=1)

                if elect_one:
                    bars.mb_decay_tcgen05_done[decay_stage].arrive(cta_group=1)

                bars.mb_qk_scale_ready[qk_scale_index.idx].wait(qk_scale_index.phase)

                # ---- U = Y(T) @ T^-1 -----------------------------------------------------
                bars.mb_t_inv_ready[intermediate_stage].wait(t_inv_ready.phase)
                bars.mb_y_input_ready.wait(y_input_index.phase)
                y_input_index = advance(y_input_index, 1)
                mma_ts_step(bmm_y_t_inv_desc, y_input_ptr, desc_t_inv, u_acc_ptr, 0, cutlass.Boolean(False), issue_mma=elect_one)
                if elect_one:
                    bars.mb_t_inv_done[intermediate_stage].arrive(cta_group=1)
                    bars.mb_u_acc_ready.arrive(cta_group=1)

                # ---- final state += U(T) @ K restore, left then right key half -----------
                bars.mb_u_input_ready.wait(u_input_index.phase)
                u_input_index = advance(u_input_index, 1)
                mma_ts_step(bmm_u_k_restore_desc, u_input_ptr, desc_k_restore, state_dst_cg0_ptr, 0, have_state, issue_mma=elect_one)
                if cutlass.const_expr(not cfg.proof_one_wave):
                    if elect_one:
                        bars.mb_state_acc_cg0_done[decay_stage].arrive(cta_group=1)
                if cutlass.const_expr(state_update_split):
                    mma_ts_step(bmm_u_k_restore_desc, u_input_ptr, desc_k_restore_right, state_dst_cg1_ptr, 0, have_state, issue_mma=elect_one)
                if elect_one:
                    bars.mb_k_restore_done[decay_stage].arrive(cta_group=1)
                    if cutlass.const_expr(not cfg.proof_one_wave):
                        bars.mb_state_acc_cg1_done[decay_stage].arrive(cta_group=1)

                t_inv_ready = advance(t_inv_ready, cfg.smem_intermediate_stages)
                qk_scale_index = advance(qk_scale_index, cfg.qk_scale_ready_stages)

        if cutlass.const_expr(cfg.proof_chunk):
            if accepted:
                num_chunks_tile = cutlass.Int32(cfg.proof_chunk)
        cum_chunk_base += num_chunks_tile
        tile_idx, scheduler_state = scheduler_next_tile(cfg, bars, sScheduler, scheduler_state, elect_one, rz)
    bars.mb_tmem_done[0].wait(0)
    nvvm.tcgen05_relinquish_alloc_permit(group=nvvm.CTAGroup.CTA_1)
    nvvm.tcgen05_dealloc(
        nvvm.make_tmem_ptr(tmem_base, cutlass.Int8),
        cutlass.Int32(512),
        group=nvvm.CTAGroup.CTA_1,
    )


@cute.jit
def tmaldg_warp(
    cfg,
    total_tiles,
    bidx,
    num_ctas,
    cu_seqlens,
    mWorkItems,
    mScheduler,
    sScheduler,
    lane_idx,
    sK_raw,
    sV_raw,
    sGate_raw,
    desc_k_base,
    desc_v_base,
    desc_gate_base,
    bars,
    k_ratio,
    v_ratio,
    mProofState=None,
    parent_offsets=None,
) -> None:
    """TMA-LDG warp role (warp 14): persistent scheduler loop issuing the
    per-chunk K/V/Gate G->S loads."""
    nvvm.setmaxregister(cfg.num_regs_other, nvvm.SetMaxRegisterAction.DECREASE)

    raw_index = PipelineState.start(phase=1)
    scheduler_state = PipelineState.start(phase=1)

    elect_one = nvvm.elect_sync()
    sK_tma = SmemTile(
        base=sK_raw,
        elems_per_stage=(cfg.d_k * cfg.b_t),
        stages=cfg.smem_raw_stages,
        leading_byte_offset=0,
        stride_byte_offset=0,
        layout=0,
        tma_loads_per_tile=(cfg.d_k // 64),
        tma_granu_elems=64,
        tma_subtile_stride_elems=(cfg.b_t * 64),
    )
    sV_tma = SmemTile(
        base=sV_raw,
        elems_per_stage=(cfg.d_v * cfg.b_t),
        stages=cfg.smem_raw_stages,
        leading_byte_offset=0,
        stride_byte_offset=0,
        layout=0,
        tma_loads_per_tile=(cfg.d_v // 64),
        tma_granu_elems=64,
        tma_subtile_stride_elems=(cfg.b_t * 64),
    )
    gate_box_elems = cutlass.const_expr(128 // (cfg.gate_dtype.width // 8))
    sGate_tma = SmemTile(
        base=sGate_raw,
        elems_per_stage=(cfg.gate_cosize // cfg.smem_raw_stages),
        stages=cfg.smem_raw_stages,
        leading_byte_offset=0,
        stride_byte_offset=0,
        layout=0,
        tma_loads_per_tile=(cfg.d_k // gate_box_elems),
        tma_granu_elems=gate_box_elems,
        tma_subtile_stride_elems=(cfg.b_t * 32),
    )
    tile_idx = cutlass.Int32(bidx)
    l2_hint = None
    if cutlass.const_expr(cfg.proof_chunk):
        # Keep the ordered recurrence's inputs resident during the parallel proof.
        l2_hint = nvvm.inline_ptx(
            "createpolicy.fractional.L2::evict_last.b64 $0, 1.0;",
            write_only_types=[cutlass.Int64], read_only_args=[],
        )
    while tile_idx < total_tiles:
        batch_idx, head_idx, batch_start, batch_end, batch_seqlen, batch_num_chunks, write_start, write_end, compute_start, compute_end = decode_work_item(
            cfg, tile_idx, mWorkItems
        )
        head_o = head_idx
        head_k = head_idx // k_ratio
        head_v = head_idx // v_ratio
        slot = batch_idx * cutlass.Int32(TENSOR_MAP_QWORDS)
        token_origin = cutlass.Int32(0)
        if cutlass.const_expr(parent_offsets is not None):
            slot = cutlass.Int32(0)
            token_origin = batch_start - cutlass.Int32(parent_offsets[0])
        desc_k_slot = (desc_k_base + slot).tospace(cutlass.AddressSpace.generic)
        desc_v_slot = (desc_v_base + slot).tospace(cutlass.AddressSpace.generic)
        desc_gate_slot = (desc_gate_base + slot).tospace(cutlass.AddressSpace.generic)
        if elect_one:
            tma_tensormap_acquire(desc_k_slot)
            if cutlass.const_expr(not cfg.v_is_zero):
                tma_tensormap_acquire(desc_v_slot)
            tma_tensormap_acquire(desc_gate_slot)
        trial_length = write_end - compute_start
        accepted = cutlass.Boolean(False)
        for window in cutlass.range(2 if cfg.proof_chunk else 1, unroll=1):
            first = cutlass.Int32(0)
            limit = trial_length
            if cutlass.const_expr(cfg.proof_chunk):
                cut = cutlass.Int32(cfg.proof_chunk)
                if window == 0:
                    limit = cutlass.min(trial_length, cut)
                elif trial_length > cut:
                    first = cut
                    publish_proof_decision(cfg, bars, mProofState, head_o, elect_one)
                    accepted = proof_available(bars)
                    if accepted:
                        limit = cut
                else:
                    first = trial_length
            for chunk_idx in cutlass.range(compute_start + first, compute_start + limit, 1, unroll=1):
                chunk_start = token_origin + chunk_idx * cfg.b_t

                # ---- K / Gate / V loads: one transaction barrier per stage ---------------
                bars.mb_raw_done[raw_index.idx].wait(raw_index.phase)
                if elect_one:
                    bars.mb_raw_ready[raw_index.idx].arrive(n_bytes=cfg.tma_k_bytes + cfg.tma_gate_bytes + (0 if cfg.v_is_zero else cfg.tma_v_bytes))
                raw_ready_ptr = bars.mb_raw_ready[raw_index.idx].smem_ptr
                k_slice = tma_slice_runtime_desc(desc_k_slot, cutlass.Int32(0), head_k, chunk_start)
                tma_load_tile(sK_tma[raw_index.idx], k_slice, raw_ready_ptr, acquire=False, l2_cache_hint=l2_hint)
                gate_slice = tma_slice_runtime_desc(desc_gate_slot, cutlass.Int32(0), head_o, chunk_start)
                tma_load_tile(sGate_tma[raw_index.idx], gate_slice, raw_ready_ptr, acquire=False, l2_cache_hint=l2_hint)
                if cutlass.const_expr(not cfg.v_is_zero):
                    v_slice = tma_slice_runtime_desc(desc_v_slot, cutlass.Int32(0), head_v, chunk_start)
                    tma_load_tile(sV_tma[raw_index.idx], v_slice, raw_ready_ptr, acquire=False, l2_cache_hint=l2_hint)

                raw_index = advance(raw_index, cfg.smem_raw_stages)
        tile_idx, scheduler_state = scheduler_publish_next(cfg, bars, sScheduler, mScheduler, scheduler_state, num_ctas, elect_one)


@cute.jit
def gate_scale(cfg, raw_gate: cutlass.Float32) -> cutlass.Float32:
    """Map raw gate to the log2-domain decay increment used by KDA."""

    if cutlass.const_expr(cfg.safe_gate):
        return cfg.gate_scale_log2 * sigmoid(raw_gate)
    if cutlass.const_expr(cfg.log_gate):
        return raw_gate * cutlass.Float32(LOG2_E)
    return cute.math.log2(raw_gate + cutlass.Float32(1e-10), fastmath=True)


@cute.jit
def verify_anchor(output, proposal, head, row, first_col, panels, panel_cols: cutlass.Constexpr[int], elect_one):
    flag = (output.iterator + output.layout((1, 0, 12, head))).raw_ptr().toint(cutlass.Int64)
    ready = nvvm.inline_ptx("ld.acquire.gpu.global.b32 $0, [$1];", write_only_types=[cutlass.Int32], read_only_args=[flag])
    equal = nvvm.vote_sync(cute.arch.FULL_MASK, ready == 1, "all")
    if equal:
        expected = (proposal.iterator + proposal.layout((0, head, row, first_col))).raw_ptr().toint(cutlass.Int64)
        expected += 4 * cutlass.Int64(ready - 1)
        sample = ld_global_v4(expected, cutlass.Int32)
        mismatch = cutlass.Int32(0)
        for word in cutlass.range_constexpr(4):
            mismatch = mismatch | (panels[0][word].bitcast(cutlass.Int32) ^ sample[word])
        equal = nvvm.vote_sync(cute.arch.FULL_MASK, mismatch == 0, "all")
        for panel in cutlass.range_constexpr(len(panels)):
            if equal:
                mismatch = cutlass.Int32(0)
                for group in cutlass.range_constexpr(1 if panel == 0 else 0, panel_cols // 4):
                    words = ld_global_v4(expected + 4 * (panel * panel_cols + group * 4), cutlass.Int32)
                    for word in cutlass.range_constexpr(4):
                        mismatch = mismatch | (panels[panel][4 * group + word].bitcast(cutlass.Int32) ^ words[word])
                equal = nvvm.vote_sync(cute.arch.FULL_MASK, mismatch == 0, "all")
    if elect_one:
        counter = (output.iterator + output.layout((1, 0, 11, head))).raw_ptr().toint(cutlass.Int64)
        nvvm.inline_ptx("atom.acq_rel.gpu.global.add.u32 _, [$0], $1;", read_only_args=[counter, cutlass.Int32(1 if equal else 256)])


@cute.jit
def compute0_warp_group(
    cfg,
    total_tiles,
    bidx,
    num_ctas,
    cu_seqlens,
    mWorkItems,
    sScheduler,
    lane_idx,
    warp_idx,
    mA_log,
    mDt_bias,
    sK_inv_raw,
    sGate_exchange_raw,
    sGate_load_ptr,
    mBeta,
    sBeta_raw,
    sK_raw,
    sK_decay_raw,
    sK_restore_raw,
    sCheckpoint_raw,
    sSteepScan,
    sSteepLast,
    sSteepNorm,
    sSteepTile,
    sSteepCorr,
    mSteepSlot,
    mState_out,
    mAnchorState,
    sTmem_base,
    checkpoint_every_n_tokens,
    bars,
    rz,
) -> None:
    """CG0 warp-group role (warps 0-7): persistent scheduler loop running the
    Gate prefix scan and staging the decay/restore operands."""
    nvvm.setmaxregister(
        cfg.num_regs_compute_group_0,
        nvvm.SetMaxRegisterAction.INCREASE if cfg.num_regs_compute_group_0 >= 65536 // cfg.threads_per_cta else nvvm.SetMaxRegisterAction.DECREASE,
    )
    elect_one = nvvm.elect_sync()
    nvvm.barrier_cta_sync(cfg.tmem_lifecycle_barrier_id, thread_count=cfg.tmem_user_threads)
    tmem_base = sTmem_base.load()
    tmem_col = tmem_base & 0xFFFF
    row_lo_addr = (tmem_base >> 16) << 16
    state_col_id = tmem_col + cfg.tmem_state_acc_offset
    packed_col_id = tmem_col + cfg.tmem_state_input_offset

    scheduler_state = PipelineState.start(phase=0)

    cg0_warp = warp_idx - cfg.compute_group_0_warp_ids[0]
    cg0_local_warp = cg0_warp % cfg.cg0_warps_per_group
    dk_halves = cutlass.const_expr(cfg.d_k // 64)
    channel_rows = cutlass.const_expr(cfg.d_k // cfg.cg0_warps_per_group)
    store_rows = cutlass.const_expr(cfg.b_t * channel_rows // cfg.threads_per_warp)
    store_row_base = (lane_idx // cutlass.Int32(channel_rows)) * cutlass.Int32(store_rows)

    cg0_group_id = cg0_warp // cfg.cg0_warps_per_group
    channel_dim = cg0_local_warp * cfg.threads_per_warp + lane_idx
    if cutlass.const_expr(channel_rows < cfg.threads_per_warp):
        channel_dim = cg0_local_warp * channel_rows + lane_idx % channel_rows
    cg0_a_log_exp = cutlass.Float32(1.0)
    cg0_dt_bias_value = cutlass.Float32(0.0)
    if cutlass.const_expr(cfg.enable_checkpoints):
        checkpoint_chunks = checkpoint_every_n_tokens // cutlass.Int32(cfg.b_t)
        checkpoint_row_base = cutlass.Int32(0)
        sCheckpoint_ptr = sCheckpoint_raw.data_ptr()
        if cutlass.const_expr(cfg.d_v == 128):
            checkpoint_row_dim = cg0_local_warp * cfg.threads_per_warp + lane_idx
            checkpoint_row_valid = cutlass.Boolean(True)
        else:
            checkpoint_row_dim = cg0_local_warp * 16 + lane_idx % 16
            checkpoint_row_valid = lane_idx < 16
    prefix_segment = channel_dim // 32
    prefix_seg_base = prefix_segment * (cfg.b_t * 32)
    prefix_col = channel_dim - prefix_segment * 32
    prefix_row_offsets = [opaque_i32(prefix_seg_base + swizzle_xor_128b(j ^ prefix_segment, prefix_col, elem_bytes=4)) for j in range(8)]
    if cutlass.const_expr(cfg.gate_dtype == cutlass.Float32):
        gate_row_offsets = [opaque_i32(prefix_seg_base + swizzle_xor_128b(j, prefix_col, elem_bytes=4)) for j in range(8)]
    else:
        raw_segment = channel_dim // 64
        raw_seg_base = raw_segment * (cfg.b_t * 64)
        raw_col = channel_dim - raw_segment * 64
        gate_row_offsets = [opaque_i32(raw_seg_base + swizzle_xor_128b(j, raw_col, elem_bytes=2)) for j in range(8)]
    cum_chunk_base = cutlass.Int32(0)
    tile_idx = cutlass.Int32(bidx)
    opaque_one = opaque_f32_zero() + cutlass.Float32(1.0)
    while tile_idx < total_tiles:
        batch_idx, head_idx, batch_start, batch_end, batch_seqlen, batch_num_chunks, write_start, write_end, compute_start, compute_end = decode_work_item(
            cfg, tile_idx, mWorkItems
        )
        head_o = head_idx
        num_chunks_tile = write_end - compute_start
        if cutlass.const_expr(cfg.enable_checkpoints):
            checkpoint_lo = compute_start + cutlass.Int32(1)
            checkpoint_lo = write_start if write_start > checkpoint_lo else checkpoint_lo
            checkpoint_seed_rows = cutlass.Int32(1) if write_start == 0 else cutlass.Int32(0)
            if cutlass.const_expr(cfg.seed_checkpoints):
                checkpoint_seed_rows = cutlass.Int32(1)
            checkpoint_lo_quotient = (checkpoint_lo - cutlass.Int32(1)) // checkpoint_chunks
        if cutlass.const_expr(mA_log is not None):
            if num_chunks_tile > 0:
                cg0_a_log_exp = cute.math.exp2(mA_log[head_o].to(cutlass.Float32) * LOG2_E, fastmath=True)
        if cutlass.const_expr(mDt_bias is not None):
            if num_chunks_tile > 0:
                cg0_dt_bias_value = mDt_bias[head_o, channel_dim].to(cutlass.Float32)
        nvvm.barrier_cta_sync(cfg.cg0_tile_entry_barrier_id, thread_count=cfg.cg0_group_count * cfg.cg0_threads_per_group)
        trial_length = num_chunks_tile
        accepted = cutlass.Boolean(False)
        for window in cutlass.range(2 if cfg.proof_chunk else 1, unroll=1):
            first = cutlass.Int32(0)
            limit = trial_length
            if cutlass.const_expr(cfg.proof_chunk):
                cut = cutlass.Int32(cfg.proof_chunk)
                if window == 0:
                    limit = cutlass.min(trial_length, cut)
                elif trial_length > cut:
                    first = cut
                    accepted = proof_available(bars)
                    if accepted:
                        limit = cut
                else:
                    first = trial_length
            for local_chunk_idx in cutlass.range(first + cg0_group_id, limit, cfg.cg0_group_count, unroll=1):
                chunk_idx = compute_start + local_chunk_idx
                cum_chunk = cum_chunk_base + local_chunk_idx
                chunk_count = cutlass.Uint32(cum_chunk)
                chunk_start = chunk_idx * cfg.b_t
                decay_stage = cutlass.Int32(chunk_count % cfg.smem_decay_stages)
                raw_stage = cutlass.Int32(chunk_count % cfg.smem_raw_stages)
                raw_parity = cutlass.Int32((chunk_count // cfg.smem_raw_stages) % 2)
                raw_free_parity = cutlass.Int32(((chunk_count // cfg.smem_raw_stages) + 1) % 2)
                qk_scale_ready_stage = cutlass.Int32(chunk_count % cfg.qk_scale_ready_stages)
                decay_free_parity = cutlass.Int32(((chunk_count // cfg.smem_decay_stages) + 1) % 2)
                exchange_stage = cutlass.Int32(chunk_count % cfg.gate_exchange_stages)
                sK_ptr = sK_raw.data_ptr() + raw_stage * (cfg.d_k * cfg.b_t)
                sGate_ptr = sGate_load_ptr + raw_stage * cfg.gate_stage_elems
                sGate_exchange_ptr = sGate_exchange_raw.data_ptr() + exchange_stage * (cfg.d_k * cfg.b_t)
                sK_inv_ptr = sK_inv_raw.data_ptr() + decay_stage * (cfg.b_t * cfg.d_k)
                sK_decay_ptr = sK_decay_raw.data_ptr() + decay_stage * (cfg.d_k * cfg.b_t)
                sK_restore_ptr = sK_restore_raw.data_ptr() + decay_stage * (cfg.d_k * cfg.b_t)

                # ---- Beta scalars --------------------------------------------------------
                if cutlass.const_expr(not cfg.proof_one_wave):
                    if cg0_local_warp == 0:
                        stage_beta(cfg, mBeta, sBeta_raw, bars, raw_stage, raw_free_parity, lane_idx, chunk_idx, batch_start, batch_seqlen, head_o)
                bars.mb_raw_ready[raw_stage].wait(raw_parity)

                row_group_start = cg0_local_warp * (cfg.b_t // cfg.cg0_warps_per_group)
                lane_row_group = lane_idx // 8
                lane_in_row_group = lane_idx - lane_row_group * 8
                decay_row = row_group_start + lane_row_group

                # ---- Gate prefix scan ----------------------------------------------------
                gate_raw = cutlass.Array(cutlass.Float32, cfg.b_t, alignment=16)
                if cutlass.const_expr(cfg.gate_dtype == cutlass.Float32):
                    for row in cutlass.range_constexpr(cfg.b_t):
                        gate_raw[row] = (sGate_ptr + (gate_row_offsets[row % 8] + row * 32)).load()
                else:
                    for row in cutlass.range_constexpr(cfg.b_t):
                        gate_raw[row] = (sGate_ptr + (gate_row_offsets[row % 8] + row * 64)).load().to(cutlass.Float32)
                g_prefix_regs = cutlass.Array(cutlass.Float32, cfg.b_t, alignment=16)
                if cutlass.const_expr(cfg.safe_gate):
                    for row in cutlass.range_constexpr(cfg.b_t):
                        g_prefix_regs[row] = gate_scale(cfg, cg0_a_log_exp * (gate_raw[row] + cg0_dt_bias_value))
                else:
                    for row in cutlass.range_constexpr(cfg.b_t):
                        g_prefix_regs[row] = gate_scale(cfg, gate_raw[row])

                # ---- ragged tail chunk: padded rows carry no decay -----------------------
                if chunk_start + cutlass.Int32(cfg.b_t) > batch_seqlen:
                    for row in cutlass.range_constexpr(cfg.b_t):
                        g_prefix_regs[row] = cutlass.Float32(0.0) if chunk_start + cutlass.Int32(row) >= batch_seqlen else g_prefix_regs[row]

                if cutlass.const_expr(cfg.steep_mode == STEEP_EXACT):
                    for row in cutlass.range_constexpr(cfg.b_t):
                        gate_raw[row] = g_prefix_regs[row]

                prefix_acc = cutlass.Float32(0.0)
                for row_pair in cutlass.range_constexpr(cfg.b_t // 2):
                    row0 = row_pair * 2
                    row1 = row0 + 1
                    gate0 = g_prefix_regs[row0]
                    gate1 = g_prefix_regs[row1]
                    prefix0, row_pair_sum = fadd2(prefix_acc, gate0, gate0, gate1)
                    prefix1 = prefix_acc + row_pair_sum
                    g_prefix_regs[row0] = prefix0
                    g_prefix_regs[row1] = prefix1
                    prefix_acc = prefix1

                # ---- exp2(g): stage prefixes + final-token decay -------------------------
                # Alternate scan words: a mild tile has no final group barrier, so
                # another warp may start the next scan while this tile still reads them.
                steep_scan_stage = (local_chunk_idx // cfg.cg0_group_count) % 2
                steep_scan_ptr = sSteepScan.data_ptr() + (cg0_group_id * 2 + steep_scan_stage) * cfg.cg0_warps_per_group
                steep_last_ptr = sSteepLast.data_ptr() + cg0_group_id * cfg.d_k
                encode_gate_exchange(
                    cfg,
                    prefix_acc,
                    sK_ptr,
                    channel_dim,
                    channel_rows,
                    mSteepSlot,
                    lane_idx,
                    cg0_local_warp,
                    gate_raw,
                    g_prefix_regs,
                    steep_scan_ptr,
                    steep_last_ptr,
                )

                # Raw FP32 gates and prefixes alias, but their lane mappings differ.
                # Finish every lane's raw loads before any lane overwrites the tile.
                if cutlass.const_expr(cfg.gate_dtype == cutlass.Float32):
                    nvvm.bar_warp_sync(cute.arch.FULL_MASK)
                for row_off in cutlass.range_constexpr(store_rows):
                    if cutlass.const_expr(channel_rows < cfg.threads_per_warp):
                        row = store_row_base + cutlass.Int32(row_off)
                        value = g_prefix_regs[row_off + cfg.b_t // 2] if lane_idx >= cutlass.Int32(channel_rows) else g_prefix_regs[row_off]
                        prefix_idx = prefix_seg_base + swizzle_xor_128b(row ^ prefix_segment, row * 32 + prefix_col, elem_bytes=4)
                    else:
                        value = g_prefix_regs[row_off]
                        prefix_idx = prefix_row_offsets[row_off % 8] + row_off * 32
                    (sGate_exchange_ptr + prefix_idx).store(value)
                nvvm.barrier_cta_sync(cfg.cg0_group_sync_barrier_base_id + cg0_group_id, thread_count=cfg.cg0_threads_per_group)
                bars.mb_gate_exchange_ready[raw_stage].arrive()
                steep_any = steep_tile_mask(cfg, steep_scan_ptr)
                steep_bits = cutlass.Int32(0)
                if steep_any != 0:
                    steep_bits = lane_steep_bits(cfg, steep_scan_ptr, lane_in_row_group, channel_rows)

                k_inv_pack = cutlass.Array(cutlass.Int32, dk_halves * 4, alignment=16)
                k_restore_pack = cutlass.Array(cutlass.Int32, dk_halves * 4, alignment=16)
                raw_k_regs = cutlass.Array(cutlass.Float32, dk_halves * 8, alignment=16)

                # ---- optional K L2-norm + K inv stage ------------------------------------
                if cutlass.const_expr(cfg.l2norm):
                    kk_lo = opaque_f32_zero()
                    kk_hi = opaque_f32_zero()
                for dim_half in cutlass.range_constexpr(dk_halves):
                    dim_base = dim_half * 64 + lane_in_row_group * 8
                    reg_base = dim_half * 8
                    f16_segment = dim_base // 64
                    f16_segment_dim = dim_base - f16_segment * 64
                    raw_f16_idx = f16_segment * (cfg.b_t * 64) + decay_row * 64 + swizzle_xor_128b(decay_row, f16_segment_dim, elem_bytes=2)
                    raw_k_frag = (sK_ptr + raw_f16_idx).load(count=8, alignment=16)
                    raw_k_vec_f32 = raw_k_frag.to(cutlass.Float32)
                    for dim_offset in cutlass.range_constexpr(8):
                        k_val = raw_k_vec_f32[dim_offset]
                        raw_k_regs[reg_base + dim_offset] = k_val
                    if cutlass.const_expr(cfg.l2norm):
                        for dim_pair in cutlass.range_constexpr(4):
                            k_even = raw_k_vec_f32[2 * dim_pair]
                            k_odd = raw_k_vec_f32[2 * dim_pair + 1]
                            kk_lo, kk_hi = ffma2(k_even, k_odd, k_even, k_odd, kk_lo, kk_hi)

                k_inv_norm = opaque_one
                if cutlass.const_expr(cfg.l2norm):
                    k_sum_sq = kk_lo + kk_hi
                    k_sum_sq = k_sum_sq + cutlass.Float32(nvvm.shfl_sync(0xFFFFFFFF, k_sum_sq, 4, 31, kind=nvvm.Shfl.BFLY))
                    k_sum_sq = k_sum_sq + cutlass.Float32(nvvm.shfl_sync(0xFFFFFFFF, k_sum_sq, 2, 31, kind=nvvm.Shfl.BFLY))
                    k_sum_sq = k_sum_sq + cutlass.Float32(nvvm.shfl_sync(0xFFFFFFFF, k_sum_sq, 1, 31, kind=nvvm.Shfl.BFLY))
                    k_inv_norm = cute.math.rsqrt(k_sum_sq + cutlass.Float32(L2_NORM_EPS), fastmath=True)
                    if steep_any != 0:
                        if lane_in_row_group == 0:
                            (sSteepNorm.data_ptr() + cg0_group_id * cfg.b_t + decay_row).store(k_inv_norm)

                # ---- decay/restore operands: exp2(+-g) applied per key channel -----------
                exp_g_regs = cutlass.Array(cutlass.Float32, dk_halves * 8, alignment=16)
                for dim_half in cutlass.range_constexpr(dk_halves):
                    dim_base = dim_half * 64 + lane_in_row_group * 8
                    reg_base = dim_half * 8
                    for f32_group in cutlass.range_constexpr(2):
                        f32_dim_base = dim_base + f32_group * 4
                        f32_segment = f32_dim_base // 32
                        f32_segment_dim = f32_dim_base - f32_segment * 32
                        g_prefix_idx = f32_segment * (cfg.b_t * 32) + decay_row * 32 + swizzle_xor_128b(decay_row ^ f32_segment, f32_segment_dim, elem_bytes=4)
                        exp_g_frag = (sGate_exchange_ptr + g_prefix_idx).load(count=4, alignment=16)
                        f32_reg_base = reg_base + f32_group * 4
                        for j in cutlass.range_constexpr(4):
                            exp_g_regs[f32_reg_base + j] = exp_g_frag[j]

                for dim_half in cutlass.range_constexpr(dk_halves):
                    dim_base = dim_half * 64 + lane_in_row_group * 8
                    reg_base = dim_half * 8

                    # ---- K decay + K inv + K restore operands: K * exp2(+g), K * exp2(-g), K * exp2(g last - g) ----
                    exp_g_last_half = cutlass.Array(cutlass.Float32, 8, alignment=16)
                    for f32_group in cutlass.range_constexpr(2):
                        f32_dim_base = dim_base + f32_group * 4
                        f32_segment = f32_dim_base // 32
                        f32_segment_dim = f32_dim_base - f32_segment * 32
                        exp_g_last_idx = (
                            f32_segment * (cfg.b_t * 32) + (cfg.b_t - 1) * 32 + swizzle_xor_128b(cfg.b_t - 1 ^ f32_segment, f32_segment_dim, elem_bytes=4)
                        )
                        exp_g_last_frag = (sGate_exchange_ptr + exp_g_last_idx).load(count=4, alignment=16)
                        for j in cutlass.range_constexpr(4):
                            exp_g_last_half[f32_group * 4 + j] = exp_g_last_frag[j]
                    k_decay_pack = cutlass.Array(cutlass.Int32, 4, alignment=16)
                    for pair_idx in cutlass.range_constexpr(4):
                        dim0 = pair_idx * 2
                        dim1 = dim0 + 1
                        raw_reg_idx0 = reg_base + dim0
                        raw_reg_idx1 = reg_base + dim1
                        exp_g0, exp_neg_g0, exp_g_last0 = row_operand_scales(
                            cfg,
                            steep_bits,
                            raw_reg_idx0,
                            decay_row,
                            dim_base + dim0,
                            exp_g_regs[raw_reg_idx0],
                            exp_g_last_half[dim0],
                            sGate_exchange_ptr,
                            steep_last_ptr,
                        )
                        exp_g1, exp_neg_g1, exp_g_last1 = row_operand_scales(
                            cfg,
                            steep_bits,
                            raw_reg_idx1,
                            decay_row,
                            dim_base + dim1,
                            exp_g_regs[raw_reg_idx1],
                            exp_g_last_half[dim1],
                            sGate_exchange_ptr,
                            steep_last_ptr,
                        )
                        k_value0, k_value1 = fmul2(raw_k_regs[raw_reg_idx0], raw_k_regs[raw_reg_idx1], k_inv_norm, k_inv_norm)
                        k_decay0, k_decay1 = fmul2(k_value0, k_value1, exp_g0, exp_g1)
                        k_decay_pack[pair_idx] = fp32_to_fp16(k_decay0, k_decay1, dtype=cfg.io_dtype)
                        k_inv0, k_inv1 = fmul2(k_value0, k_value1, exp_neg_g0, exp_neg_g1)
                        k_inv_pack[dim_half * 4 + pair_idx] = fp32_to_fp16(k_inv0, k_inv1, dtype=cfg.io_dtype)
                        k_restore0, k_restore1 = fmul2(k_inv0, k_inv1, exp_g_last0, exp_g_last1)
                        k_restore_pack[dim_half * 4 + pair_idx] = fp32_to_fp16(k_restore0, k_restore1, dtype=cfg.io_dtype)

                    k_inv_vec = cutlass.Vector.from_elements(
                        (
                            k_inv_pack[dim_half * 4],
                            k_inv_pack[dim_half * 4 + 1],
                            k_inv_pack[dim_half * 4 + 2],
                            k_inv_pack[dim_half * 4 + 3],
                        ),
                        cutlass.Int32,
                    ).bitcast(cfg.io_dtype)
                    k_decay_vec = cutlass.Vector.from_elements(
                        (
                            k_decay_pack[0],
                            k_decay_pack[1],
                            k_decay_pack[2],
                            k_decay_pack[3],
                        ),
                        cutlass.Int32,
                    ).bitcast(cfg.io_dtype)
                    if cutlass.const_expr(dim_half == 0):
                        bars.mb_decay_register_mma_done[decay_stage].wait(decay_free_parity)
                        bars.mb_decay_tcgen05_done[decay_stage].wait(decay_free_parity)
                    f16_segment = dim_base // 64
                    f16_segment_dim = dim_base - f16_segment * 64
                    k_inv_swizzled_idx = f16_segment * (cfg.b_t * 64) + decay_row * 64 + swizzle_xor_128b(decay_row, f16_segment_dim, elem_bytes=2)
                    (sK_inv_ptr + k_inv_swizzled_idx).store(k_inv_vec, alignment=16)
                    decay_col = dim_base
                    decay_segment = decay_col // 64
                    decay_swizzled_idx = decay_segment * (cfg.b_t * 64) + swizzle_xor_128b(decay_row, decay_row * 64 + decay_col - decay_segment * 64, elem_bytes=2)
                    (sK_decay_ptr + decay_swizzled_idx).store(k_decay_vec, alignment=16)

                # ---- steep key channels: publish the tile flags, exact KK corrections --------------
                if cutlass.const_expr(cfg.steep_mode == STEEP_EXACT):
                    if lane_idx == 0:
                        (sSteepTile.data_ptr() + decay_stage * cfg.cg0_warps_per_group + cg0_local_warp).store((steep_scan_ptr + cg0_local_warp).load())
                if steep_any == 0:
                    nvvm.fence_proxy("async.shared", space="cta")
                    if cutlass.const_expr(cfg.steep_mode == STEEP_EXACT):
                        nvvm.bar_warp_sync(cute.arch.FULL_MASK)
                    bars.mb_k_decay_inv_cg0_ready[decay_stage].arrive()

                # ---- K restore operand store ---------------------------------------------
                bars.mb_k_restore_done[decay_stage].wait(decay_free_parity)
                for dim_half in cutlass.range_constexpr(dk_halves):
                    dim_base = dim_half * 64 + lane_in_row_group * 8
                    f16_segment = dim_base // 64
                    f16_segment_dim = dim_base - f16_segment * 64
                    k_restore_idx = f16_segment * (cfg.b_t * 64) + decay_row * 64 + swizzle_xor_128b(decay_row, f16_segment_dim, elem_bytes=2)
                    k_restore_vec = cutlass.Vector.from_elements(
                        (
                            k_restore_pack[dim_half * 4],
                            k_restore_pack[dim_half * 4 + 1],
                            k_restore_pack[dim_half * 4 + 2],
                            k_restore_pack[dim_half * 4 + 3],
                        ),
                        cutlass.Int32,
                    ).bitcast(cfg.io_dtype)
                    (sK_restore_ptr + k_restore_idx).store(k_restore_vec, alignment=16)
                # ---- steep key channels (common/steep_decay.py): compute exact KK corrections;
                # a steep tile publishes its K operands here instead of above ----
                if steep_any != 0:
                    nvvm.barrier_cta_sync(cfg.cg0_group_sync_barrier_base_id + cg0_group_id, thread_count=cfg.cg0_threads_per_group)
                    steep_norm_ptr = None
                    if cutlass.const_expr(cfg.l2norm):
                        steep_norm_ptr = sSteepNorm.data_ptr() + cg0_group_id * cfg.b_t
                    steep_row_corrections(
                        cfg,
                        steep_bits,
                        decay_row,
                        lane_in_row_group,
                        k_inv_norm,
                        k_inv_norm,
                        sGate_exchange_ptr,
                        steep_last_ptr,
                        sK_ptr,
                        None,
                        None,
                        steep_norm_ptr,
                        sK_inv_ptr,
                        sK_decay_ptr,
                        None,
                        sSteepCorr.data_ptr() + decay_stage * (2 * cfg.b_t * cfg.b_t),
                    )
                    # Finish reading the per-group scratch before the next chunk can reuse it.
                    # Each correction writer publishes its own stores below.
                    nvvm.barrier_cta_sync(cfg.cg0_group_sync_barrier_base_id + cg0_group_id, thread_count=cfg.cg0_threads_per_group)
                    nvvm.fence_proxy("async.shared", space="cta")
                    if cutlass.const_expr(cfg.steep_mode == STEEP_EXACT):
                        nvvm.bar_warp_sync(cute.arch.FULL_MASK)
                    bars.mb_k_decay_inv_cg0_ready[decay_stage].arrive()
                nvvm.fence_proxy("async.shared", space="cta")
                if cutlass.const_expr(cfg.steep_mode == STEEP_EXACT):
                    nvvm.bar_warp_sync(cute.arch.FULL_MASK)
                bars.mb_qk_scale_ready[qk_scale_ready_stage].arrive()

                # ---- state stage, left key half: pack, publish, fp32 decay ---------------
                if cum_chunk > 0:
                    update_count = chunk_count - cutlass.Uint32(1)
                    bars.mb_state_acc_cg0_done[cutlass.Int32(update_count % cfg.smem_decay_stages)].wait(cutlass.Int32((update_count // cfg.smem_decay_stages) % 2))
                if local_chunk_idx > 0:
                    l_state_vecs = []
                    for b in cutlass.range_constexpr(dk_halves):
                        l_state_vecs.append(nvvm.tcgen05_ld("32x32b", nvvm.make_tmem_ptr(row_lo_addr + state_col_id + b * 32, cutlass.Float32), num=32))
                    if cutlass.const_expr(cfg.anchor_pieces):
                        if chunk_idx == proof_piece_start(batch_num_chunks, cutlass.Int32(cfg.anchor_pieces + 1), cfg.proof_pieces):
                            row = cg0_local_warp * cfg.threads_per_warp + lane_idx
                            verify_anchor(mState_out, mAnchorState, head_o, row, cutlass.Int32(0), l_state_vecs, 32, elect_one)
                    l_packed_blocks = []
                    for b in cutlass.range_constexpr(dk_halves):
                        l_packed = cutlass.Array(cutlass.Int32, 16, alignment=16)
                        for packed_col in cutlass.range_constexpr(16):
                            l_packed[packed_col] = fp32_to_fp16(l_state_vecs[b][2 * packed_col], l_state_vecs[b][2 * packed_col + 1], dtype=cfg.io_dtype)
                        nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(row_lo_addr + packed_col_id + b * 16, cutlass.Int8), l_packed[0:16])
                        l_packed_blocks.append(l_packed)
                    nvvm.tcgen05_wait("store")
                    bars.mb_state_input_cg0_ready.arrive()

                    # ---- fp32 decay of the left key half: state *= exp2(g last) ----------
                    for b in cutlass.range_constexpr(dk_halves):
                        l_scaled = []
                        for scale_group in cutlass.range_constexpr(8):
                            scale_dim = b * 32 + scale_group * 4
                            scale_segment = scale_dim // 32
                            scale_idx = (
                                scale_segment * (cfg.b_t * 32)
                                + (cfg.b_t - 1) * 32
                                + swizzle_xor_128b(cfg.b_t - 1 ^ scale_segment, scale_dim - scale_segment * 32, elem_bytes=4)
                            )
                            l_scale_frag = (sGate_exchange_ptr + scale_idx).load(count=4, alignment=16)
                            for t in cutlass.range_constexpr(2):
                                l_s0, l_s1 = fmul2(
                                    l_state_vecs[b][scale_group * 4 + 2 * t],
                                    l_state_vecs[b][scale_group * 4 + 2 * t + 1],
                                    l_scale_frag[2 * t],
                                    l_scale_frag[2 * t + 1],
                                )
                                l_scaled += [l_s0, l_s1]
                        nvvm.tcgen05_st(
                            "32x32b",
                            nvvm.make_tmem_ptr(row_lo_addr + state_col_id + b * 32, cutlass.Float32),
                            cutlass.Vector.from_elements(tuple(l_scaled), cutlass.Float32),
                        )
                    nvvm.tcgen05_wait("store")

                    # ---- checkpoint row, left key half: the packed operand words ---------
                    if cutlass.const_expr(cfg.enable_checkpoints):
                        checkpoint_row = chunk_idx % checkpoint_chunks == 0
                        checkpoint_row = checkpoint_row and chunk_idx >= write_start
                        if checkpoint_row:
                            checkpoint_row_idx = (
                                checkpoint_row_base + checkpoint_seed_rows + (chunk_idx - cutlass.Int32(1)) // checkpoint_chunks - checkpoint_lo_quotient
                            )
                            checkpoint_row_stage = checkpoint_row_idx % cutlass.Int32(cfg.smem_checkpoint_stages)
                            bars.mb_checkpoint_tmastg_done[checkpoint_row_stage].wait(
                                (checkpoint_row_idx // cutlass.Int32(cfg.smem_checkpoint_stages) + cutlass.Int32(1)) % 2
                            )
                            checkpoint_row_addr = checkpoint_row_stage * (cfg.d_k * cfg.d_v)
                            if checkpoint_row_valid:
                                for b in cutlass.range_constexpr(dk_halves):
                                    for word_group in cutlass.range_constexpr(4):
                                        dk = b * 32 + word_group * 8
                                        row_addr = (
                                            checkpoint_row_addr
                                            + (dk // 64) * (cfg.d_v * 64)
                                            + checkpoint_row_dim * 64
                                            + swizzle_xor_128b(checkpoint_row_dim, dk % 64, elem_bytes=2)
                                        )
                                        (sCheckpoint_ptr + row_addr).store(
                                            cutlass.Vector.from_elements(tuple(l_packed_blocks[b][word_group * 4 + t] for t in range(4)), cutlass.Int32).bitcast(
                                                cfg.io_dtype
                                            ),
                                            alignment=16,
                                        )
                            nvvm.fence_proxy("async.shared", space="cta")
                            bars.mb_checkpoint_tmastg_ready[checkpoint_row_stage].arrive()
                bars.mb_u_input_ready.arrive()
                bars.mb_raw_done[raw_stage].arrive()
        if cutlass.const_expr(cfg.proof_chunk):
            if accepted:
                num_chunks_tile = cutlass.Int32(cfg.proof_chunk)
        if cutlass.const_expr(cfg.enable_checkpoints):
            if num_chunks_tile > 0:
                checkpoint_row_base = checkpoint_row_base + checkpoint_seed_rows + (write_end - cutlass.Int32(1)) // checkpoint_chunks - checkpoint_lo_quotient
        cum_chunk_base += num_chunks_tile
        tile_idx, scheduler_state = scheduler_next_tile(cfg, bars, sScheduler, scheduler_state, elect_one, rz)


@cute.jit
def compare_terminal_state(cfg, mState_out, seq, head, row, lane, row_group, state_address, certificate_slot):
    # Intermediate seeded pieces read the proposed next seed without modifying it.
    # Every warp certifies its 32 independent value rows, including every FP32 bit.
    expected = (mState_out.iterator + mState_out.layout((seq, head, row, 0))).raw_ptr().toint(cutlass.Int64)
    mismatch = cutlass.Int32(0)
    for start in cutlass.range_constexpr(0, cfg.d_k, 32):
        state = nvvm.tcgen05_ld("32x32b", nvvm.make_tmem_ptr(state_address + start, cutlass.Float32), num=32)
        for group in cutlass.range_constexpr(8):
            words = ld_global_v4(expected + (start + group * 4) * 4, cutlass.Int32)
            for col in cutlass.range_constexpr(4):
                mismatch = mismatch | (state[group * 4 + col].bitcast(cutlass.Int32) ^ words[col])
    same = nvvm.vote_sync(0xFFFFFFFF, mismatch == 0, "all")
    if lane == 0:
        mState_out[certificate_slot, head, seq, row_group] = cutlass.Float32(1.0) if same else cutlass.Float32(0.0)


@cute.jit
def compute1_warp_group(
    cfg,
    total_tiles,
    bidx,
    num_ctas,
    cu_seqlens,
    mWorkItems,
    sScheduler,
    lane_idx,
    sTmem_base,
    warp_idx,
    mState_out,
    mAnchorState,
    mPublicState,
    mState_init,
    mComposed,
    mSeedCheckpoints,
    sBeta_raw,
    sV_raw,
    sCheckpoint_raw,
    sGate_exchange_raw,
    sStateXfer_raw,
    sCkptXfer_raw,
    checkpoint_every_n_tokens,
    seed_every_n_tokens,
    bars,
    rz,
    mSeedRowBase=None,
) -> None:
    """CG1 warp-group role (warps 8-11): persistent scheduler loop staging the
    value-side TMEM operands and storing the checkpoint/final states.

    Rebuild Y with forward's precision rule: BF16 projection subtraction and
    beta scaling stay FP32 until packing; FP16 retains packed arithmetic.
    State-mode and identity-seeded M paths use the same rule without changing
    checkpoint representation, projection waits or Y publication barriers.
    """
    nvvm.setmaxregister(
        cfg.num_regs_compute_group_1,
        nvvm.SetMaxRegisterAction.INCREASE if cfg.num_regs_compute_group_1 >= 65536 // cfg.threads_per_cta else nvvm.SetMaxRegisterAction.DECREASE,
    )
    elect_one = nvvm.elect_sync()

    if cutlass.const_expr(cfg.enable_checkpoints):
        checkpoint_chunks = checkpoint_every_n_tokens // cutlass.Int32(cfg.b_t)
        checkpoint_row_count = cutlass.Int32(0)

    sCheckpoint_ptr = sCheckpoint_raw.data_ptr() if cutlass.const_expr(cfg.enable_checkpoints) else sV_raw.data_ptr()
    nvvm.barrier_cta_sync(cfg.tmem_lifecycle_barrier_id, thread_count=cfg.tmem_user_threads)
    tmem_base = sTmem_base.load()
    tmem_col = tmem_base & 0xFFFF
    tmem_row = tmem_base >> 16

    # ---- ldmatrix.x4 COL lane decode for the V loads ---------------------------------
    ov_row_coord = (lane_idx // 16) * 8 + (lane_idx & 7)
    ov_col_offset = ((lane_idx // 8) & 1) * 8
    if cutlass.const_expr(cfg.d_v == 128):
        tmem_subpartition = warp_idx % (cfg.d_v // cfg.threads_per_warp)
        value_dim = tmem_subpartition * cfg.threads_per_warp + lane_idx
        value_dim_base = tmem_subpartition * cfg.threads_per_warp
        state_row_valid = cutlass.Boolean(True)
    else:
        cg1_warp = warp_idx % len(cfg.compute_group_1_warp_ids)
        value_dim = cg1_warp * 16 + lane_idx % 16
        value_dim_base = cg1_warp * 16
        state_row_valid = lane_idx < 16
    row_lo_addr = tmem_row << 16
    row_hi_addr = (tmem_row + 16) << 16
    state_col_id = tmem_col + cfg.tmem_state_acc_offset
    packed_col_id = tmem_col + cfg.tmem_state_input_offset
    statek_col_id = tmem_col + cfg.tmem_state_k_acc_offset
    y_input_col_id = tmem_col + cfg.tmem_y_input_offset
    u_acc_addr = row_lo_addr + tmem_col + cfg.tmem_u_acc_offset
    u_input_addr = row_lo_addr + tmem_col + cfg.tmem_u_input_offset
    v_swizzle_off_lo = (
        (value_dim_base + ov_col_offset) // 64 * (cfg.b_t * 64)
        + ov_row_coord * 64
        + swizzle_xor_128b(ov_row_coord, (value_dim_base + ov_col_offset) % 64, elem_bytes=2)
    )
    v_swizzle_off_hi = (
        (value_dim_base + 16 + ov_col_offset) // 64 * (cfg.b_t * 64)
        + ov_row_coord * 64
        + swizzle_xor_128b(ov_row_coord, (value_dim_base + 16 + ov_col_offset) % 64, elem_bytes=2)
    )
    state_k_acc_index = PipelineState.start(phase=0)
    u_acc_index = PipelineState.start(phase=0)
    state_update_index = PipelineState.start(phase=0)
    raw_index = PipelineState.start(phase=0)
    state_blocks_per_half = cutlass.const_expr(cfg.d_k // 32)
    if cutlass.const_expr(cfg.state_io_coalesced):
        xfer_warp = warp_idx - cfg.compute_group_1_warp_ids[0]
        xfer_pieces = cutlass.const_expr(STATE_XFER_PIECES[cfg.state_dtype.width // 8])
        xfer_rows = cutlass.const_expr(STATE_XFER_ROWS // xfer_pieces)
        xfer_base = sStateXfer_raw.data_ptr() + xfer_warp * STATE_XFER_ROWS * STATE_XFER_COLS[cfg.state_dtype.width // 8]
        xfer_gmem_row = xfer_warp * cfg.state_live_lanes + lane_idx // xfer_pieces
        xfer_gmem_col = (lane_idx % xfer_pieces) * (STATE_XFER_PIECE_BYTES // (cfg.state_dtype.width // 8))
        xfer_co_off, xfer_row_off = state_scratch_maps(lane_idx, cfg.state_dtype.width // 8, cfg.state_live_lanes)
        if cutlass.const_expr(cfg.seed_checkpoints):
            ckpt_bytes = cutlass.const_expr(mSeedCheckpoints.element_type.width // 8)
            coalesced_ckpt = ckpt_bytes in (2, 4)
            if cutlass.const_expr(coalesced_ckpt):
                ckpt_pieces = cutlass.const_expr(STATE_XFER_PIECES[ckpt_bytes])
                ckpt_rows = cutlass.const_expr(STATE_XFER_ROWS // ckpt_pieces)
                ckpt_base = sStateXfer_raw.data_ptr() + xfer_warp * STATE_XFER_ROWS * STATE_XFER_COLS[cfg.state_dtype.width // 8]
                if cutlass.const_expr(ckpt_bytes != cfg.state_dtype.width // 8):
                    ckpt_base = sCkptXfer_raw.data_ptr() + xfer_warp * STATE_XFER_ROWS * STATE_XFER_COLS[ckpt_bytes]
                ckpt_gmem_row = xfer_warp * cfg.state_live_lanes + lane_idx // ckpt_pieces
                ckpt_gmem_col = (lane_idx % ckpt_pieces) * (STATE_XFER_PIECE_BYTES // ckpt_bytes)
                ckpt_co_off, ckpt_row_off = state_scratch_maps(lane_idx, ckpt_bytes, cfg.state_live_lanes)
    else:
        coalesced_ckpt = False
    cum_chunk_base = cutlass.Int32(0)
    scheduler_state = PipelineState.start(phase=0)
    tile_idx = cutlass.Int32(bidx)
    ahead = (cutlass.Int32(0),) * 10
    if tile_idx < total_tiles:
        ahead = decode_work_item(cfg, tile_idx, mWorkItems)
    while tile_idx < total_tiles:
        batch_idx, head_idx, batch_start, batch_end, batch_seqlen, batch_num_chunks, write_start, write_end, compute_start, compute_end = ahead
        head_o = head_idx
        num_chunks_tile = write_end - compute_start
        if cutlass.const_expr(cfg.enable_checkpoints):
            checkpoint_phase = compute_start % checkpoint_chunks
            checkpoint_stage = checkpoint_row_count % cutlass.Int32(cfg.smem_checkpoint_stages)
            checkpoint_stage_parity = (checkpoint_row_count // cutlass.Int32(cfg.smem_checkpoint_stages) + cutlass.Int32(1)) % 2

        if num_chunks_tile > 0:
            # ---- first chunk: seed state TMEM from mState init -----------------------
            seed_from_initial_state = compute_start == 0
            if cutlass.const_expr(cfg.seed_checkpoints):
                seed_from_initial_state = cutlass.Boolean(True)
            sV_ptr = sV_raw.data_ptr() + raw_index.idx * (cfg.d_v * cfg.b_t)
            sBeta_ptr = sBeta_raw.data_ptr() + raw_index.idx * cfg.b_t

            # ---- state seed: coarse checkpoint GMEM -> packed b16 TMEM + fp32 state TMEM ----
            if cutlass.const_expr(cfg.seed_checkpoints):
                seed_row = write_start // (seed_every_n_tokens // cutlass.Int32(cfg.b_t))
                if cutlass.const_expr(mSeedRowBase is not None):
                    seed_row = seed_row + cutlass.Int32(mSeedRowBase[0])
                seed_b = cutlass.Int32(0)
                while seed_b < batch_idx:
                    seed_len = expanded_cu_seqlen(1, cu_seqlens, seed_b + 1) - expanded_cu_seqlen(1, cu_seqlens, seed_b)
                    seed_row = seed_row + (seed_len + seed_every_n_tokens - cutlass.Int32(1)) // seed_every_n_tokens
                    seed_b = seed_b + cutlass.Int32(1)
                seed_width = 16 // (mSeedCheckpoints.element_type.width // 8)
                seed_ptr = (mSeedCheckpoints.iterator + mSeedCheckpoints.layout((seed_row, head_o, value_dim, 0))).raw_ptr()
                bars.mb_gate_exchange_ready[raw_index.idx].wait(raw_index.phase)
                seed_exchange_ptr = sGate_exchange_raw.data_ptr() + (cum_chunk_base % cfg.gate_exchange_stages) * (cfg.d_k * cfg.b_t)
                seed_stage_base = checkpoint_stage * (cfg.d_k * cfg.d_v)
                if cutlass.const_expr(coalesced_ckpt):
                    gSeed = mSeedCheckpoints[seed_row, head_o, None, None]
                for seed_half in cutlass.range_constexpr(2):
                    seed_blocks_lo = seed_half * state_blocks_per_half
                    seed_blocks_hi = seed_blocks_lo + state_blocks_per_half
                    seed_vecs = []
                    if cutlass.const_expr(coalesced_ckpt):
                        ckpt_half_pieces = coalesced_state_loads(
                            gSeed,
                            ckpt_gmem_row,
                            ckpt_rows,
                            ckpt_gmem_col,
                            cutlass.Int32(0),
                            state_blocks_per_half // 2,
                            32,
                            ckpt_bytes,
                            cfg.state_live_lanes,
                            seed_blocks_lo * 16,
                        )
                    for i in cutlass.range_constexpr(seed_blocks_lo, seed_blocks_hi):
                        seed_words = []
                        if cutlass.const_expr(coalesced_ckpt):
                            scratch_put(ckpt_base, ckpt_co_off, ckpt_half_pieces[(i - seed_blocks_lo) // 2][(i - seed_blocks_lo) % 2])
                            ckpt_row_pieces = scratch_take(ckpt_base, ckpt_row_off, STATE_XFER_PIECE_BYTES // ckpt_bytes)
                            for ckpt_piece in cutlass.range_constexpr(len(ckpt_row_off)):
                                for t in cutlass.range_constexpr(STATE_XFER_PIECE_BYTES // ckpt_bytes):
                                    seed_words.append(ckpt_row_pieces[ckpt_piece][t].to(cutlass.Float32))
                        else:
                            for g in cutlass.range_constexpr(16 // seed_width):
                                seed_load = (seed_ptr + i * 16 + g * seed_width).load(count=seed_width, alignment=16)
                                for t in cutlass.range_constexpr(seed_width):
                                    seed_words.append(seed_load[t].to(cutlass.Float32))
                        seed_vecs.append(seed_words)

                    seed_packed_blocks = []
                    for i in cutlass.range_constexpr(seed_blocks_lo, seed_blocks_hi):
                        seed_pack = cutlass.Array(cutlass.Int32, 8, alignment=16)
                        for packed_col in cutlass.range_constexpr(8):
                            seed_pack[packed_col] = fp32_to_fp16(
                                seed_vecs[i - seed_blocks_lo][2 * packed_col], seed_vecs[i - seed_blocks_lo][2 * packed_col + 1], dtype=cfg.io_dtype
                            )
                        nvvm.tcgen05_st(
                            "32x32b",
                            nvvm.make_tmem_ptr(row_lo_addr + packed_col_id + i * 8, cutlass.Int8),
                            seed_pack[0:8],
                        )
                        seed_packed_blocks.append(seed_pack)
                    nvvm.tcgen05_wait("store")
                    if cutlass.const_expr(seed_half == 0):
                        bars.mb_state_input_cg0_ready.arrive()
                    else:
                        bars.mb_state_input_cg1_ready.arrive()

                    # ---- fp32 decay of the seed half: state = seed * exp2(g last) ----
                    for i in cutlass.range_constexpr(seed_blocks_lo, seed_blocks_hi):
                        seed_scaled = []
                        for seed_scale_group in cutlass.range_constexpr(4):
                            seed_scale_dim = i * 16 + seed_scale_group * 4
                            seed_scale_segment = seed_scale_dim // 32
                            seed_scale_idx = (
                                seed_scale_segment * (cfg.b_t * 32)
                                + (cfg.b_t - 1) * 32
                                + swizzle_xor_128b(cfg.b_t - 1 ^ seed_scale_segment, seed_scale_dim - seed_scale_segment * 32, elem_bytes=4)
                            )
                            seed_scale_frag = (seed_exchange_ptr + seed_scale_idx).load(count=4, alignment=16)
                            for t in cutlass.range_constexpr(2):
                                seed_s0, seed_s1 = fmul2(
                                    seed_vecs[i - seed_blocks_lo][seed_scale_group * 4 + 2 * t],
                                    seed_vecs[i - seed_blocks_lo][seed_scale_group * 4 + 2 * t + 1],
                                    seed_scale_frag[2 * t],
                                    seed_scale_frag[2 * t + 1],
                                )
                                seed_scaled += [seed_s0, seed_s1]
                        nvvm.tcgen05_st(
                            "32x32b",
                            nvvm.make_tmem_ptr(row_lo_addr + state_col_id + i * 16, cutlass.Float32),
                            cutlass.Vector.from_elements(tuple(seed_scaled), cutlass.Float32),
                        )

                    # ---- seed checkpoint row half: the packed operand words ----------
                    if cutlass.const_expr(seed_half == 0):
                        bars.mb_checkpoint_tmastg_done[checkpoint_stage].wait(checkpoint_stage_parity)
                    if state_row_valid:
                        for i in cutlass.range_constexpr(seed_blocks_lo, seed_blocks_hi):
                            for word_group in cutlass.range_constexpr(2):
                                dk = i * 16 + word_group * 8
                                seed_row_addr = (
                                    seed_stage_base + (dk // 64) * (cfg.d_v * 64) + value_dim * 64 + swizzle_xor_128b(value_dim, dk % 64, elem_bytes=2)
                                )
                                (sCheckpoint_ptr + seed_row_addr).store(
                                    cutlass.Vector.from_elements(
                                        tuple(seed_packed_blocks[i - seed_blocks_lo][word_group * 4 + t] for t in range(4)), cutlass.Int32
                                    ).bitcast(cfg.io_dtype),
                                    alignment=16,
                                )
                nvvm.tcgen05_wait("store")
                nvvm.fence_proxy("async.shared", space="cta")
                bars.mb_checkpoint_tmastg_ready[checkpoint_stage].arrive()
                bars.mb_checkpoint_tmastg_ready[checkpoint_stage].arrive()
                checkpoint_row_count = checkpoint_row_count + cutlass.Int32(1)

            # ---- state seed: initial state GMEM -> packed b16 TMEM + fp32 state TMEM ----
            if cutlass.const_expr(cfg.use_initial_state or cfg.seed_identity):
                if seed_from_initial_state:
                    bars.mb_gate_exchange_ready[raw_index.idx].wait(raw_index.phase)
                    init_exchange_ptr = sGate_exchange_raw.data_ptr() + (cum_chunk_base % cfg.gate_exchange_stages) * (cfg.d_k * cfg.b_t)
                    if cutlass.const_expr(cfg.enable_checkpoints):
                        init_stage_base = checkpoint_stage * (cfg.d_k * cfg.d_v)
                    for init_half in cutlass.range_constexpr(2):
                        init_blocks_lo = init_half * state_blocks_per_half
                        init_blocks_hi = init_blocks_lo + state_blocks_per_half
                        if cutlass.const_expr(cfg.seed_identity):
                            init_state_vecs = []
                            for i in cutlass.range_constexpr(init_blocks_lo, init_blocks_hi):
                                init_state_block = []
                                for j in cutlass.range_constexpr(16):
                                    init_state_block.append(cutlass.Float32(1.0) if value_dim == i * 16 + j else cutlass.Float32(0.0))
                                init_state_vecs.append(init_state_block)
                        else:
                            if cutlass.const_expr(cfg.state_table):
                                seed_vw = 16 // (mState_init.element_type.width // 8)
                                seed_src = (mState_init.iterator + mState_init.layout((batch_idx, head_o // cfg.state_head_divisor, value_dim, 0))).raw_ptr()
                            if cutlass.const_expr(cfg.has_composed):
                                is_boundary = batch_idx == cutlass.Int32(0)
                                composed_src = (mComposed.iterator + mComposed.layout((cutlass.Int32(0), head_o, value_dim, 0))).raw_ptr()
                            coalesced_init = cfg.state_io_coalesced and cfg.state_table and not cfg.has_composed and mState_init.element_type == cutlass.Float32
                            if cutlass.const_expr(coalesced_init):
                                half_pieces = coalesced_state_loads(
                                    mState_init[batch_idx, head_o // cfg.state_head_divisor, None, None],
                                    xfer_gmem_row,
                                    xfer_rows,
                                    xfer_gmem_col,
                                    cutlass.Int32(0),
                                    state_blocks_per_half // 2,
                                    32,
                                    4,
                                    cfg.state_live_lanes,
                                    init_blocks_lo * 16,
                                )
                            init_state_vecs = []
                            for i in cutlass.range_constexpr(init_blocks_lo, init_blocks_hi):
                                init_state_block = []
                                if cutlass.const_expr(coalesced_init):
                                    scratch_put(xfer_base, xfer_co_off, half_pieces[(i - init_blocks_lo) // 2][(i - init_blocks_lo) % 2])
                                    row_pieces = scratch_take(xfer_base, xfer_row_off, 4)
                                    for piece in cutlass.range_constexpr(4):
                                        for t in cutlass.range_constexpr(4):
                                            init_state_block.append(row_pieces[piece][t])
                                elif cutlass.const_expr(cfg.state_table):
                                    for g in cutlass.range_constexpr(16 // seed_vw):
                                        seed_chunk = (seed_src + i * 16 + g * seed_vw).load(count=seed_vw, alignment=16)
                                        for t in cutlass.range_constexpr(seed_vw):
                                            init_state_block.append(seed_chunk[t].to(cutlass.Float32))
                                else:
                                    for _ in cutlass.range_constexpr(16):
                                        init_state_block.append(cutlass.Float32(0.0))
                                if cutlass.const_expr(cfg.has_composed):
                                    for g in cutlass.range_constexpr(4):
                                        composed_chunk = (composed_src + i * 16 + g * 4).load(count=4, alignment=16)
                                        for t in cutlass.range_constexpr(4):
                                            init_state_block[g * 4 + t] = composed_chunk[t] if is_boundary else init_state_block[g * 4 + t]
                                init_state_vecs.append(init_state_block)

                        init_packed_blocks = []
                        for i in cutlass.range_constexpr(init_blocks_lo, init_blocks_hi):
                            init_state_pack = cutlass.Array(cutlass.Int32, 8, alignment=16)
                            for packed_col in cutlass.range_constexpr(8):
                                init_state_pack[packed_col] = fp32_to_fp16(
                                    init_state_vecs[i - init_blocks_lo][2 * packed_col],
                                    init_state_vecs[i - init_blocks_lo][2 * packed_col + 1],
                                    dtype=cfg.io_dtype,
                                )
                            nvvm.tcgen05_st(
                                "32x32b",
                                nvvm.make_tmem_ptr(row_lo_addr + packed_col_id + i * 8, cutlass.Int8),
                                init_state_pack[0:8],
                            )
                            init_packed_blocks.append(init_state_pack)
                        nvvm.tcgen05_wait("store")
                        if cutlass.const_expr(init_half == 0):
                            bars.mb_state_input_cg0_ready.arrive()
                        else:
                            bars.mb_state_input_cg1_ready.arrive()

                        # ---- fp32 decay of the seed half: state = seed * exp2(g last) ----
                        for i in cutlass.range_constexpr(init_blocks_lo, init_blocks_hi):
                            init_state_scaled = []
                            for init_scale_group in cutlass.range_constexpr(4):
                                init_scale_dim = i * 16 + init_scale_group * 4
                                init_scale_segment = init_scale_dim // 32
                                init_scale_idx = (
                                    init_scale_segment * (cfg.b_t * 32)
                                    + (cfg.b_t - 1) * 32
                                    + swizzle_xor_128b(cfg.b_t - 1 ^ init_scale_segment, init_scale_dim - init_scale_segment * 32, elem_bytes=4)
                                )
                                init_scale_frag = (init_exchange_ptr + init_scale_idx).load(count=4, alignment=16)
                                for t in cutlass.range_constexpr(2):
                                    init_s0, init_s1 = fmul2(
                                        init_state_vecs[i - init_blocks_lo][init_scale_group * 4 + 2 * t],
                                        init_state_vecs[i - init_blocks_lo][init_scale_group * 4 + 2 * t + 1],
                                        init_scale_frag[2 * t],
                                        init_scale_frag[2 * t + 1],
                                    )
                                    init_state_scaled += [init_s0, init_s1]
                            nvvm.tcgen05_st(
                                "32x32b",
                                nvvm.make_tmem_ptr(row_lo_addr + state_col_id + i * 16, cutlass.Float32),
                                cutlass.Vector.from_elements(tuple(init_state_scaled), cutlass.Float32),
                            )

                        # ---- seed checkpoint row half: the packed operand words ------
                        if cutlass.const_expr(cfg.enable_checkpoints):
                            if write_start == 0:
                                if cutlass.const_expr(init_half == 0):
                                    bars.mb_checkpoint_tmastg_done[checkpoint_stage].wait(checkpoint_stage_parity)
                                if state_row_valid:
                                    for i in cutlass.range_constexpr(init_blocks_lo, init_blocks_hi):
                                        for word_group in cutlass.range_constexpr(2):
                                            dk = i * 16 + word_group * 8
                                            init_row_addr = (
                                                init_stage_base
                                                + (dk // 64) * (cfg.d_v * 64)
                                                + value_dim * 64
                                                + swizzle_xor_128b(value_dim, dk % 64, elem_bytes=2)
                                            )
                                            (sCheckpoint_ptr + init_row_addr).store(
                                                cutlass.Vector.from_elements(
                                                    tuple(init_packed_blocks[i - init_blocks_lo][word_group * 4 + t] for t in range(4)), cutlass.Int32
                                                ).bitcast(cfg.io_dtype),
                                                alignment=16,
                                            )
                    nvvm.tcgen05_wait("store")
                    if cutlass.const_expr(cfg.enable_checkpoints):
                        if write_start == 0:
                            nvvm.fence_proxy("async.shared", space="cta")
                            bars.mb_checkpoint_tmastg_ready[checkpoint_stage].arrive()
                            bars.mb_checkpoint_tmastg_ready[checkpoint_stage].arrive()
                            checkpoint_row_count = checkpoint_row_count + cutlass.Int32(1)

            if cutlass.const_expr(cfg.enable_checkpoints and not cfg.use_initial_state and not cfg.seed_checkpoints and not cfg.seed_identity):
                if write_start == 0:
                    bars.mb_checkpoint_tmastg_done[checkpoint_stage].wait(checkpoint_stage_parity)
                    checkpoint_stage_base = checkpoint_stage * (cfg.d_k * cfg.d_v)
                    zero_packs = tuple(cutlass.Int32(0) for _ in range(4))
                    if state_row_valid:
                        for i in cutlass.range_constexpr(cfg.d_k // 16):
                            for g in cutlass.range_constexpr(2):
                                dk = i * 16 + g * 8
                                checkpoint_addr = (
                                    checkpoint_stage_base + (dk // 64) * (cfg.d_v * 64) + value_dim * 64 + swizzle_xor_128b(value_dim, dk % 64, elem_bytes=2)
                                )
                                (sCheckpoint_ptr + checkpoint_addr).store(
                                    cutlass.Vector.from_elements(zero_packs, cutlass.Int32).bitcast(cfg.io_dtype), alignment=16
                                )
                    nvvm.fence_proxy("async.shared", space="cta")
                    bars.mb_checkpoint_tmastg_ready[checkpoint_stage].arrive()
                    bars.mb_checkpoint_tmastg_ready[checkpoint_stage].arrive()
                    checkpoint_row_count = checkpoint_row_count + cutlass.Int32(1)

            # ---- Y stage: Y = Beta * (V - k state) -----------------------------------
            if cutlass.const_expr(cfg.v_is_zero):
                zero_word = opaque_i32_zero()
                raw_v_frag_lo = [zero_word for _ in range(4)]
                if cutlass.const_expr(cfg.d_v == 128):
                    raw_v_frag_hi = [zero_word for _ in range(4)]
            else:
                bars.mb_raw_ready[raw_index.idx].wait(raw_index.phase)
                raw_v_frag_lo = nvvm.ldmatrix(
                    sV_ptr + v_swizzle_off_lo,
                    4,
                    nvvm.MMALayout.COL,
                )
                if cutlass.const_expr(cfg.d_v == 128):
                    raw_v_frag_hi = nvvm.ldmatrix(
                        sV_ptr + v_swizzle_off_hi,
                        4,
                        nvvm.MMALayout.COL,
                    )
            bars.mb_beta_ready[raw_index.idx].wait(raw_index.phase)
            beta_fp32 = cutlass.Array(cutlass.Float32, 8, space=cutlass.AddressSpace.rmem)
            for reg_idx in cutlass.range_constexpr(4):
                token0 = ((reg_idx // 2) * 4 + (lane_idx & 3)) * 2
                beta0 = (sBeta_ptr + token0).load().to(cutlass.Float32)
                beta1 = (sBeta_ptr + token0 + 1).load().to(cutlass.Float32)
                beta_fp32[2 * reg_idx], beta_fp32[2 * reg_idx + 1] = beta0, beta1

            y_lo = [cutlass.Int32(0) for _ in range(4)]
            y_hi = [cutlass.Int32(0) for _ in range(4)]
            if cutlass.const_expr(cfg.use_initial_state or cfg.seed_checkpoints or cfg.seed_identity):
                if seed_from_initial_state:
                    bars.mb_state_k_acc_ready.wait(state_k_acc_index.phase)
                    state_k_acc_index = advance(state_k_acc_index, 1)
                    state_k_vec_lo = nvvm.tcgen05_ld("16x256b", nvvm.make_tmem_ptr(row_lo_addr + statek_col_id, cutlass.Float32), num=2)
                    for reg_idx in cutlass.range_constexpr(4):
                        frag_pair = reg_idx * 2
                        y_lo[reg_idx] = residual_operand(
                            raw_v_frag_lo[reg_idx],
                            state_k_vec_lo[frag_pair],
                            state_k_vec_lo[frag_pair + 1],
                            beta_fp32[2 * reg_idx],
                            beta_fp32[2 * reg_idx + 1],
                            dtype=cfg.io_dtype,
                        )
                    if cutlass.const_expr(cfg.d_v == 128):
                        state_k_vec_hi = nvvm.tcgen05_ld("16x256b", nvvm.make_tmem_ptr(row_hi_addr + statek_col_id, cutlass.Float32), num=2)
                        for reg_idx in cutlass.range_constexpr(4):
                            frag_pair = reg_idx * 2
                            y_hi[reg_idx] = residual_operand(
                                raw_v_frag_hi[reg_idx],
                                state_k_vec_hi[frag_pair],
                                state_k_vec_hi[frag_pair + 1],
                                beta_fp32[2 * reg_idx],
                                beta_fp32[2 * reg_idx + 1],
                                dtype=cfg.io_dtype,
                            )
                else:
                    for reg_idx in cutlass.range_constexpr(4):
                        y_lo[reg_idx] = residual_operand(
                            raw_v_frag_lo[reg_idx], None, None, beta_fp32[2 * reg_idx], beta_fp32[2 * reg_idx + 1], dtype=cfg.io_dtype
                        )
                        if cutlass.const_expr(cfg.d_v == 128):
                            y_hi[reg_idx] = residual_operand(
                                raw_v_frag_hi[reg_idx], None, None, beta_fp32[2 * reg_idx], beta_fp32[2 * reg_idx + 1], dtype=cfg.io_dtype
                            )
            else:
                for reg_idx in cutlass.range_constexpr(4):
                    y_lo[reg_idx] = residual_operand(raw_v_frag_lo[reg_idx], None, None, beta_fp32[2 * reg_idx], beta_fp32[2 * reg_idx + 1], dtype=cfg.io_dtype)
                    if cutlass.const_expr(cfg.d_v == 128):
                        y_hi[reg_idx] = residual_operand(
                            raw_v_frag_hi[reg_idx], None, None, beta_fp32[2 * reg_idx], beta_fp32[2 * reg_idx + 1], dtype=cfg.io_dtype
                        )

            y_input_pack_lo = cutlass.Array(cutlass.Int32, 4, space=cutlass.AddressSpace.rmem)
            y_input_pack_hi = cutlass.Array(cutlass.Int32, 4, space=cutlass.AddressSpace.rmem)
            for reg_idx in cutlass.range_constexpr(4):
                y_input_pack_lo[reg_idx] = y_lo[reg_idx]
                y_input_pack_hi[reg_idx] = y_hi[reg_idx]
            nvvm.tcgen05_st("16x128b", nvvm.make_tmem_ptr(row_lo_addr + y_input_col_id, cutlass.Int8), y_input_pack_lo[0:4])
            if cutlass.const_expr(cfg.d_v == 128):
                nvvm.tcgen05_st("16x128b", nvvm.make_tmem_ptr(row_hi_addr + y_input_col_id, cutlass.Int8), y_input_pack_hi[0:4])
            nvvm.tcgen05_wait("store")
            bars.mb_y_input_ready.arrive()
            bars.mb_beta_done[raw_index.idx].arrive()
            bars.mb_raw_done[raw_index.idx].arrive()

            # ---- U stage: u acc TMEM -> packed b16 U input TMEM ----------------------
            bars.mb_u_acc_ready.wait(u_acc_index.phase)
            u_acc_vals = nvvm.tcgen05_ld(
                "32x32b",
                nvvm.make_tmem_ptr(u_acc_addr, cutlass.Float32),
                num=cfg.b_t,
            )

            u_input_pack = cutlass.Array(cutlass.Int32, (cfg.b_t // 2), alignment=16)
            for packed_col in cutlass.range_constexpr((cfg.b_t // 2)):
                token0 = packed_col * 2
                token1 = token0 + 1
                u_input_pack[packed_col] = fp32_to_fp16(u_acc_vals[token0], u_acc_vals[token1], dtype=cfg.io_dtype)

            nvvm.tcgen05_st(
                "32x32b",
                nvvm.make_tmem_ptr(u_input_addr, cutlass.Int8),
                u_input_pack[0 : (cfg.b_t // 2)],
            )
            nvvm.tcgen05_wait("store")
            u_acc_index = advance(u_acc_index, 1)
            bars.mb_u_input_ready.arrive()

            if cutlass.const_expr(cfg.enable_checkpoints):
                checkpoint_phase = checkpoint_phase + cutlass.Int32(1)
                if checkpoint_phase == checkpoint_chunks:
                    checkpoint_phase = cutlass.Int32(0)
            raw_index = advance(raw_index, cfg.smem_raw_stages)

        trial_length = num_chunks_tile
        accepted = cutlass.Boolean(False)
        for window in cutlass.range(2 if cfg.proof_chunk else 1, unroll=1):
            first = cutlass.Int32(1)
            limit = trial_length
            if cutlass.const_expr(cfg.proof_chunk):
                cut = cutlass.Int32(cfg.proof_chunk)
                if window == 0:
                    limit = cutlass.min(trial_length, cut)
                elif trial_length > cut:
                    first = cut
                    accepted = proof_available(bars)
                    if accepted:
                        limit = cut
                else:
                    first = trial_length
            for local_chunk_idx in cutlass.range(first, limit, 1, unroll=1):
                chunk_idx = compute_start + local_chunk_idx
                cum_chunk = cum_chunk_base + local_chunk_idx
                raw_stage = raw_index.idx
                raw_phase = raw_index.phase
                sV_ptr = sV_raw.data_ptr() + raw_stage * (cfg.d_v * cfg.b_t)
                sBeta_ptr = sBeta_raw.data_ptr() + raw_stage * cfg.b_t
                if cutlass.const_expr(not cfg.v_is_zero):
                    bars.mb_raw_ready[raw_stage].wait(raw_phase)
                bars.mb_beta_ready[raw_stage].wait(raw_phase)
                raw_index = advance(raw_index, cfg.smem_raw_stages)

                # ---- state stage, right key half: pack, publish, fp32 decay --------------
                bars.mb_state_acc_cg1_done[state_update_index.idx].wait(state_update_index.phase)
                state_update_index = advance(state_update_index, cfg.smem_decay_stages)
                state_vecs = []
                for i in cutlass.range_constexpr(state_blocks_per_half, cfg.d_k // 16):
                    state_vecs.append(nvvm.tcgen05_ld("32x32b", nvvm.make_tmem_ptr(row_lo_addr + state_col_id + i * 16, cutlass.Float32), num=16))
                if cutlass.const_expr(cfg.anchor_pieces):
                    if chunk_idx == proof_piece_start(batch_num_chunks, cutlass.Int32(cfg.anchor_pieces + 1), cfg.proof_pieces):
                        verify_anchor(mState_out, mAnchorState, head_o, value_dim, cutlass.Int32(64), state_vecs, 16, elect_one)

                packed_blocks = []
                for i in cutlass.range_constexpr(state_blocks_per_half, cfg.d_k // 16):
                    packed_state = cutlass.Array(cutlass.Int32, 8, alignment=16)
                    for packed_col in cutlass.range_constexpr(8):
                        packed_state[packed_col] = fp32_to_fp16(
                            state_vecs[i - state_blocks_per_half][2 * packed_col], state_vecs[i - state_blocks_per_half][2 * packed_col + 1], dtype=cfg.io_dtype
                        )
                    nvvm.tcgen05_st(
                        "32x32b",
                        nvvm.make_tmem_ptr(row_lo_addr + packed_col_id + i * 8, cutlass.Int8),
                        packed_state[0:8],
                    )
                    packed_blocks.append(packed_state)

                # ---- fp32 decay of the right key half: state *= exp2(g last) -------------
                bars.mb_gate_exchange_ready[raw_stage].wait(raw_phase)
                sGate_exchange_ptr = sGate_exchange_raw.data_ptr() + (cum_chunk % cfg.gate_exchange_stages) * (cfg.d_k * cfg.b_t)
                scaled_blocks = []
                for i in cutlass.range_constexpr(state_blocks_per_half, cfg.d_k // 16):
                    scaled = []
                    for scale_group in cutlass.range_constexpr(4):
                        scale_dim = i * 16 + scale_group * 4
                        scale_segment = scale_dim // 32
                        scale_idx = (
                            scale_segment * (cfg.b_t * 32)
                            + (cfg.b_t - 1) * 32
                            + swizzle_xor_128b(cfg.b_t - 1 ^ scale_segment, scale_dim - scale_segment * 32, elem_bytes=4)
                        )
                        scale_frag = (sGate_exchange_ptr + scale_idx).load(count=4, alignment=16)
                        for t in cutlass.range_constexpr(2):
                            s0, s1 = fmul2(
                                state_vecs[i - state_blocks_per_half][scale_group * 4 + 2 * t],
                                state_vecs[i - state_blocks_per_half][scale_group * 4 + 2 * t + 1],
                                scale_frag[2 * t],
                                scale_frag[2 * t + 1],
                            )
                            scaled += [s0, s1]
                    scaled_blocks.append(scaled)
                nvvm.tcgen05_wait("store")
                bars.mb_state_input_cg1_ready.arrive()
                for i in cutlass.range_constexpr(state_blocks_per_half, cfg.d_k // 16):
                    nvvm.tcgen05_st(
                        "32x32b",
                        nvvm.make_tmem_ptr(row_lo_addr + state_col_id + i * 16, cutlass.Float32),
                        cutlass.Vector.from_elements(tuple(scaled_blocks[i - state_blocks_per_half]), cutlass.Float32),
                    )

                # ---- checkpoint row, right key half: the packed operand words ------------
                if cutlass.const_expr(cfg.enable_checkpoints):
                    checkpoint_row = checkpoint_phase == 0
                    checkpoint_row = checkpoint_row and chunk_idx >= write_start
                    if checkpoint_row:
                        checkpoint_row_idx = checkpoint_row_count
                        checkpoint_row_stage = checkpoint_row_idx % cutlass.Int32(cfg.smem_checkpoint_stages)
                        bars.mb_checkpoint_tmastg_done[checkpoint_row_stage].wait(
                            (checkpoint_row_idx // cutlass.Int32(cfg.smem_checkpoint_stages) + cutlass.Int32(1)) % 2
                        )
                        checkpoint_row_addr = checkpoint_row_stage * (cfg.d_k * cfg.d_v)
                        if state_row_valid:
                            for i in cutlass.range_constexpr(state_blocks_per_half, cfg.d_k // 16):
                                for word_group in cutlass.range_constexpr(2):
                                    dk = i * 16 + word_group * 8
                                    row_addr = (
                                        checkpoint_row_addr + (dk // 64) * (cfg.d_v * 64) + value_dim * 64 + swizzle_xor_128b(value_dim, dk % 64, elem_bytes=2)
                                    )
                                    (sCheckpoint_ptr + row_addr).store(
                                        cutlass.Vector.from_elements(
                                            tuple(packed_blocks[i - state_blocks_per_half][word_group * 4 + t] for t in range(4)), cutlass.Int32
                                        ).bitcast(cfg.io_dtype),
                                        alignment=16,
                                    )
                        nvvm.fence_proxy("async.shared", space="cta")
                        bars.mb_checkpoint_tmastg_ready[checkpoint_row_stage].arrive()
                        checkpoint_row_count = checkpoint_row_count + cutlass.Int32(1)
                    checkpoint_phase = checkpoint_phase + cutlass.Int32(1)
                    if checkpoint_phase == checkpoint_chunks:
                        checkpoint_phase = cutlass.Int32(0)

                # ---- Y stage: Y = Beta * (V - k state) -----------------------------------
                if cutlass.const_expr(cfg.v_is_zero):
                    zero_word = opaque_i32_zero()
                    raw_v_frag_lo = [zero_word for _ in range(4)]
                    if cutlass.const_expr(cfg.d_v == 128):
                        raw_v_frag_hi = [zero_word for _ in range(4)]
                else:
                    raw_v_frag_lo = nvvm.ldmatrix(
                        sV_ptr + v_swizzle_off_lo,
                        4,
                        nvvm.MMALayout.COL,
                    )
                    if cutlass.const_expr(cfg.d_v == 128):
                        raw_v_frag_hi = nvvm.ldmatrix(
                            sV_ptr + v_swizzle_off_hi,
                            4,
                            nvvm.MMALayout.COL,
                        )

                # ---- read k state acc ----------------------------------------------------
                bars.mb_state_k_acc_ready.wait(state_k_acc_index.phase)
                state_k_vec_lo = nvvm.tcgen05_ld("16x256b", nvvm.make_tmem_ptr(row_lo_addr + statek_col_id, cutlass.Float32), num=2)
                if cutlass.const_expr(cfg.d_v == 128):
                    state_k_vec_hi = nvvm.tcgen05_ld("16x256b", nvvm.make_tmem_ptr(row_hi_addr + statek_col_id, cutlass.Float32), num=2)

                beta_fp32 = cutlass.Array(cutlass.Float32, 8, space=cutlass.AddressSpace.rmem)
                for reg_idx in cutlass.range_constexpr(4):
                    token0 = ((reg_idx // 2) * 4 + (lane_idx & 3)) * 2
                    beta0 = (sBeta_ptr + token0).load().to(cutlass.Float32)
                    beta1 = (sBeta_ptr + token0 + 1).load().to(cutlass.Float32)
                    beta_fp32[2 * reg_idx], beta_fp32[2 * reg_idx + 1] = beta0, beta1
                y_input_pack_lo = cutlass.Array(cutlass.Int32, 4, space=cutlass.AddressSpace.rmem)
                for reg_idx in cutlass.range_constexpr(4):
                    frag_pair = reg_idx * 2
                    state_k_val0, state_k_val1 = state_k_vec_lo[frag_pair], state_k_vec_lo[frag_pair + 1]
                    y_input_pack_lo[reg_idx] = residual_operand(
                        raw_v_frag_lo[reg_idx], state_k_val0, state_k_val1, beta_fp32[2 * reg_idx], beta_fp32[2 * reg_idx + 1], dtype=cfg.io_dtype
                    )

                y_input_pack_hi = cutlass.Array(cutlass.Int32, 4, space=cutlass.AddressSpace.rmem)
                if cutlass.const_expr(cfg.d_v == 128):
                    for reg_idx in cutlass.range_constexpr(4):
                        frag_pair = reg_idx * 2
                        state_k_val0, state_k_val1 = state_k_vec_hi[frag_pair], state_k_vec_hi[frag_pair + 1]
                        y_input_pack_hi[reg_idx] = residual_operand(
                            raw_v_frag_hi[reg_idx], state_k_val0, state_k_val1, beta_fp32[2 * reg_idx], beta_fp32[2 * reg_idx + 1], dtype=cfg.io_dtype
                        )

                nvvm.tcgen05_st("16x128b", nvvm.make_tmem_ptr(row_lo_addr + y_input_col_id, cutlass.Int8), y_input_pack_lo[0:4])
                if cutlass.const_expr(cfg.d_v == 128):
                    nvvm.tcgen05_st("16x128b", nvvm.make_tmem_ptr(row_hi_addr + y_input_col_id, cutlass.Int8), y_input_pack_hi[0:4])
                nvvm.tcgen05_wait("store")
                state_k_acc_index = advance(state_k_acc_index, 1)
                bars.mb_y_input_ready.arrive()
                bars.mb_beta_done[raw_stage].arrive()
                bars.mb_raw_done[raw_stage].arrive()

                # ---- U stage: u acc TMEM -> packed b16 U input TMEM ----------------------
                bars.mb_u_acc_ready.wait(u_acc_index.phase)
                u_acc_vals = nvvm.tcgen05_ld(
                    "32x32b",
                    nvvm.make_tmem_ptr(u_acc_addr, cutlass.Float32),
                    num=cfg.b_t,
                )

                u_input_pack = cutlass.Array(cutlass.Int32, (cfg.b_t // 2), alignment=16)
                for packed_col in cutlass.range_constexpr((cfg.b_t // 2)):
                    token0 = packed_col * 2
                    token1 = token0 + 1
                    u_input_pack[packed_col] = fp32_to_fp16(u_acc_vals[token0], u_acc_vals[token1], dtype=cfg.io_dtype)

                nvvm.tcgen05_st(
                    "32x32b",
                    nvvm.make_tmem_ptr(u_input_addr, cutlass.Int8),
                    u_input_pack[0 : (cfg.b_t // 2)],
                )
                nvvm.tcgen05_wait("store")
                u_acc_index = advance(u_acc_index, 1)
                bars.mb_u_input_ready.arrive()

        if cutlass.const_expr(cfg.proof_chunk):
            if accepted:
                num_chunks_tile = cutlass.Int32(cfg.proof_chunk)
        if num_chunks_tile > 0:
            bars.mb_state_acc_cg1_done[state_update_index.idx].wait(state_update_index.phase)
            state_update_index = advance(state_update_index, cfg.smem_decay_stages)

        owns_final = write_end == batch_num_chunks
        # ---- the next item, ahead of this item's final-state store: its ticket and its row ----
        next_tile, scheduler_state = scheduler_next_tile(cfg, bars, sScheduler, scheduler_state, elect_one, rz)
        ahead = decode_work_item(cfg, next_tile if next_tile < total_tiles else tile_idx, mWorkItems)

        # ---- final state store: TMEM -> GMEM -----------------------------------------
        if cutlass.const_expr(mState_out is not None):
            output = mPublicState if cutlass.const_expr(mPublicState is not None) else mState_out
            output_slot = cutlass.Int32(2) if cutlass.const_expr(cfg.proof_chunk and mPublicState is None) else batch_idx
            if accepted:
                if cutlass.const_expr(cfg.proof_chunk):
                    copy_threads = cutlass.const_expr(len(cfg.compute_group_1_warp_ids) * cfg.threads_per_warp)
                    checked_head = head_o + consumed_zero(bars.proof_decision[0], rz)
                    copy_proven_state(cfg, mState_out, output, output_slot, checked_head, value_dim, copy_threads)
            elif batch_seqlen > 0:
                if owns_final:
                    compare_exit = cutlass.Boolean(False)
                    certificate_slot = cutlass.Int32(0)
                    if cutlass.const_expr(cfg.certify_exits):
                        certificate_slot = cutlass.Int32(mState_out.shape[0]) - cutlass.Int32(1)
                        compare_exit = batch_idx + cutlass.Int32(1) < certificate_slot
                    if compare_exit:
                        compare_terminal_state(
                            cfg, mState_out, batch_idx, head_o, value_dim, lane_idx, tmem_subpartition,
                            row_lo_addr + state_col_id, certificate_slot,
                        )
                    else:
                        if cutlass.const_expr(cfg.state_io_coalesced and mState_out.element_type == cutlass.Float32):
                            final_rows = [
                                (output.iterator + output.layout((output_slot, head_o, xfer_gmem_row + g * xfer_rows, 0))).raw_ptr()
                                for g in range(len(xfer_co_off))
                            ]
                            coalesced_state_from_tmem(
                                row_lo_addr + state_col_id,
                                xfer_base,
                                xfer_co_off,
                                xfer_row_off,
                                final_rows,
                                xfer_gmem_col,
                                cfg.d_k // 32,
                                32,
                                cfg.state_dtype.width // 8,
                                mState_out.element_type,
                            )
                        else:
                            state_vw = 16 // (mState_out.element_type.width // 8)
                            state_dst = (output.iterator + output.layout((output_slot, head_o, value_dim, 0))).raw_ptr()
                            for key_block_start in cutlass.range_constexpr(0, cfg.d_k, 32):
                                loaded = nvvm.tcgen05_ld(
                                    "32x32b",
                                    nvvm.make_tmem_ptr(row_lo_addr + (tmem_col + cfg.tmem_state_acc_offset + key_block_start), cutlass.Float32),
                                    num=32,
                                )

                                if state_row_valid:
                                    for g in cutlass.range_constexpr(32 // state_vw):
                                        (state_dst + key_block_start + g * state_vw).store(
                                            cutlass.Vector.from_elements(
                                                tuple(loaded[g * state_vw + t].to(mState_out.element_type) for t in range(state_vw)),
                                                mState_out.element_type,
                                            ),
                                            alignment=16,
                                        )
                    if cutlass.const_expr(cfg.certify_exits):
                        finish_proof(cfg, mState_out, certificate_slot, head_o, tmem_subpartition, lane_idx, rz)
                    if cutlass.const_expr(cfg.publish_anchor):
                        if batch_idx == 0:
                            nvvm.barrier_cta_sync(4, thread_count=len(cfg.compute_group_1_warp_ids) * cfg.threads_per_warp)
                            if value_dim == 0:
                                flag = (mAnchorState.iterator + mAnchorState.layout((1, 0, 12, head_o))).raw_ptr().toint(cutlass.Int64)
                                nvvm.inline_ptx("st.release.gpu.global.b32 [$0], $1;", read_only_args=[flag, cutlass.Int32(1)])
            else:
                if state_row_valid:
                    for key_block_start in cutlass.range_constexpr(0, cfg.d_k, 32):
                        for col in cutlass.range_constexpr(32):
                            key_dim = key_block_start + col
                            if cutlass.const_expr(cfg.has_composed):
                                if cutlass.const_expr(cfg.state_table):
                                    pass_val = mState_init[batch_idx, head_o // cfg.state_head_divisor, value_dim, key_dim].to(cutlass.Float32)
                                else:
                                    pass_val = cutlass.Float32(0.0)
                                composed_val = mComposed[cutlass.Int32(0), head_o, value_dim, key_dim]
                                pass_val = composed_val if batch_idx == cutlass.Int32(0) else pass_val
                                output[output_slot, head_o, value_dim, key_dim] = pass_val.to(mState_out.element_type)
                            elif cutlass.const_expr(cfg.use_initial_state):
                                output[output_slot, head_o, value_dim, key_dim] = mState_init[batch_idx, head_o // cfg.state_head_divisor, value_dim, key_dim]
                            elif cutlass.const_expr(cfg.seed_identity):
                                diag = cutlass.Float32(1.0) if value_dim == key_dim else cutlass.Float32(0.0)
                                output[output_slot, head_o, value_dim, key_dim] = diag.to(mState_out.element_type)
                            else:
                                output[output_slot, head_o, value_dim, key_dim] = cutlass.Float32(0.0).to(mState_out.element_type)
        cum_chunk_base += num_chunks_tile
        tile_idx = next_tile

    bars.mb_tmem_done[0].arrive()


@cute.jit
def build_descs_body(
    widx,
    base_k,
    base_v,
    base_gate,
    base_checkpoint,
    desc_workspace: cute.Tensor,
    cu_seqlens: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    gate: cute.Tensor,
    state_checkpoints: cute.Tensor | None,
    n_batch: cutlass.Int32,
    checkpoint_every_n: cutlass.Int32,
    checkpoint_row_base=None,
) -> None:
    """Per-batch descriptor-array build, one warp per array. Runs inside the
    prologue kernel after its order pass; warps past the array count fall
    through the widx guards."""
    arr_words = n_batch * cutlass.Int32(TENSOR_MAP_QWORDS)
    desc_words_k = cute.make_tensor(desc_workspace.iterator, cute.make_layout((arr_words,), stride=(1,)))
    desc_words_v = cute.make_tensor(desc_workspace.iterator + arr_words, cute.make_layout((arr_words,), stride=(1,)))
    desc_words_gate = cute.make_tensor(desc_workspace.iterator + 2 * arr_words, cute.make_layout((arr_words,), stride=(1,)))
    desc_words_checkpoint = cute.make_tensor(desc_workspace.iterator + 3 * arr_words, cute.make_layout((arr_words,), stride=(1,)))

    if widx == 0:
        emit_seq_descs(base_k, desc_words_k, cu_seqlens, k, n_batch, 2, lanes=32)
        nvvm.fence_proxy_release(nvvm.MemScope.GPU, from_proxy=nvvm.Proxy.GENERIC, to_proxy=nvvm.Proxy.TENSORMAP)
    if widx == 1:
        emit_seq_descs(base_v, desc_words_v, cu_seqlens, v, n_batch, 2, lanes=32)
        nvvm.fence_proxy_release(nvvm.MemScope.GPU, from_proxy=nvvm.Proxy.GENERIC, to_proxy=nvvm.Proxy.TENSORMAP)
    if widx == 2:
        emit_seq_descs(base_gate, desc_words_gate, cu_seqlens, gate, n_batch, 2, lanes=32)
        nvvm.fence_proxy_release(nvvm.MemScope.GPU, from_proxy=nvvm.Proxy.GENERIC, to_proxy=nvvm.Proxy.TENSORMAP)
    if cutlass.const_expr(state_checkpoints is not None):
        if widx == 3:
            emit_checkpoint_seq_descs(
                base_checkpoint, desc_words_checkpoint, cu_seqlens, state_checkpoints, n_batch, checkpoint_every_n, 2, lanes=32, row_base=checkpoint_row_base
            )
            nvvm.fence_proxy_release(nvvm.MemScope.GPU, from_proxy=nvvm.Proxy.GENERIC, to_proxy=nvvm.Proxy.TENSORMAP)


@cute.kernel
def frost_kda_recompute_prologue(
    run_order: cutlass.Constexpr[bool],
    gen_intervals: cutlass.Constexpr[bool],
    b_t: cutlass.Constexpr[int],
    base_k: cutlass.GridConstant[cuda.tensor_map.TensorMap],
    base_v: cutlass.GridConstant[cuda.tensor_map.TensorMap],
    base_gate: cutlass.GridConstant[cuda.tensor_map.TensorMap],
    base_checkpoint: cutlass.GridConstant[cuda.tensor_map.TensorMap],
    desc_workspace: cute.Tensor,
    cu_seqlens: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    gate: cute.Tensor,
    state_checkpoints: cute.Tensor | None,
    mCount: cute.Tensor,
    mWorkItems: cute.Tensor | None,
    mScheduler: cute.Tensor | None,
    n_batch: cutlass.Int32,
    checkpoint_every_n: cutlass.Int32,
    seed_span_chunks: cutlass.Int32,
    mItemLimit: Optional[cute.Tensor] = None,
    gate_sms: cutlass.Constexpr[int] = 0,
    num_ctas: cutlass.Constexpr[int] = 0,
    proof_state: Optional[cute.Tensor] = None,
    proof_offsets: Optional[cute.Tensor] = None,
    proof_items: Optional[cute.Tensor] = None,
    proof_counts: Optional[cute.Tensor] = None,
    dense_tokens: cutlass.Constexpr[int] = 0,
    anchor_pieces: cutlass.Constexpr[int] = 0,
    proof_heads: cutlass.Constexpr[int] = 0,
    proof_pieces: cutlass.Constexpr[int] = 0,
) -> None:
    """Two-CTA prologue. Block 0 owns the item phase: under ``run_order`` this
    kernel is the first work-item-table consumer, so it synthesizes and LPT-orders the uncut table
    and zeroes both consumers' scheduler rings via :func:`order_body`; under
    ``gen_intervals`` it synthesizes one checkpoint-seeded work item per
    ``seed_span_chunks`` chunks (a whole number of checkpoint intervals) of
    every (batch, head) tile.  Block 1 builds the per-batch TMA-descriptor
    arrays via :func:`build_descs_body`, one warp per array."""
    if cutlass.const_expr(USE_PDL):
        wait_on_dependent_grids()
    tidx, _, _ = cute.arch.thread_idx()
    tidx = cutlass.Int32(tidx)
    widx = tidx // cutlass.Int32(32)
    bidx = cutlass.Int32(cute.arch.block_idx()[0])
    if cutlass.const_expr(proof_state is not None):
        heads = cutlass.const_expr(proof_heads)
        piece_count = cutlass.const_expr(proof_pieces)
        origin = cutlass.Int32(0)
        end = cutlass.Int32(dense_tokens)
        chunks = cute.ceil_div(end, b_t)
        if bidx < 2:
            rows = heads * (piece_count - 1 - anchor_pieces)
            if tidx < rows:
                piece = tidx // heads
                head = tidx - piece * heads
                start_piece = piece + anchor_pieces + bidx
                c0 = proof_piece_start(chunks, start_piece, piece_count)
                c1 = proof_piece_start(chunks, start_piece + 1, piece_count)
                start = origin + b_t * c0
                stop = end if start_piece + 1 == piece_count else origin + b_t * c1
                write_piece_item(proof_items[bidx, None, None], tidx, piece, head, start, stop, c1 - c0, piece, piece)
            if tidx == 0:
                proof_counts[bidx, 0] = rows
        elif bidx == 2:
            if tidx <= piece_count:
                offset = end if tidx == piece_count else b_t * proof_piece_start(chunks, tidx, piece_count)
                proof_offsets[tidx] = offset.to(proof_offsets.element_type)
            if tidx < heads:
                zero = cutlass.Int32(0)
                write_piece_item(mWorkItems, tidx, zero, tidx, origin, end, chunks, zero, zero)
                for row in cutlass.range_constexpr(4 if anchor_pieces else 2):
                    word = cutlass.const_expr((8, 10, 11, 12)[row])
                    proof_state[1, 0, word, tidx] = cutlass.Float32(0.0)
            if tidx == 0:
                mCount[0] = heads
        else:
            # This CTA owns the offsets used by the descriptor builder. The
            # other three CTAs derive their piece rows from the dense extent.
            if tidx < 2:
                cu_seqlens[tidx] = (tidx * dense_tokens).to(cu_seqlens.element_type)
            nvvm.barrier_cta_sync()
            build_descs_body(widx, base_k, base_v, base_gate, base_checkpoint, desc_workspace, cu_seqlens,
                             k, v, gate, state_checkpoints, n_batch, checkpoint_every_n)
    elif bidx == cutlass.Int32(0):
        if cutlass.const_expr(gen_intervals):
            n_heads_out = cutlass.Int32(gate.shape[1])
            gen_interval_items(
                b_t,
                ORDER_THREADS,
                tidx,
                n_heads_out,
                n_heads_out * n_batch,
                seed_span_chunks,
                cu_seqlens,
                mCount,
                mWorkItems,
                mScheduler,
            )
        if cutlass.const_expr(run_order):
            sKey = cutlass.Array(cutlass.Int32, ORDER_CAPACITY, space=cutlass.AddressSpace.smem, alignment=16)
            sIdx = cutlass.Array(cutlass.Int32, ORDER_CAPACITY, space=cutlass.AddressSpace.smem, alignment=16)
            sSpread = cutlass.Array(cutlass.Int32, 2, space=cutlass.AddressSpace.smem, alignment=8)
            n_heads_out = cutlass.Int32(gate.shape[1])
            n_items = n_heads_out * n_batch
            if cutlass.const_expr(mItemLimit is not None):
                if cutlass.const_expr(gate_sms > 0):
                    gate_body(ORDER_THREADS, tidx, n_heads_out, gate_sms, cu_seqlens, mItemLimit)
                n_items = cutlass.Int32(mItemLimit[1])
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
                mCount,
                mWorkItems,
                mScheduler,
                sKey,
                sIdx,
                sSpread,
                num_ctas=num_ctas,
            )
    else:
        build_descs_body(
            widx,
            base_k,
            base_v,
            base_gate,
            base_checkpoint,
            desc_workspace,
            cu_seqlens,
            k,
            v,
            gate,
            state_checkpoints,
            n_batch,
            checkpoint_every_n,
        )


@cute.jit
def base_descriptors(
    io_dtype: cutlass.Constexpr, b_t: cutlass.Constexpr[int], k: cute.Tensor, v: cute.Tensor, gate: cute.Tensor, state_checkpoints: cute.Tensor | None
):
    """The whole-tensor TMA descriptors (K, V, the gate, checkpoints) the prologue's per-batch arrays are built from."""
    h_k = k.shape[1]
    h_v = v.shape[1]
    ho = gate.shape[1]
    d_k = k.shape[2]
    d_v = v.shape[2]
    bytes_per_element = io_dtype.width // 8
    box_elems = 128 // bytes_per_element
    seqlen = k.shape[0]

    k_headed = cute.make_tensor(k.iterator, cute.make_layout((d_k, h_k, seqlen), stride=(1, k.stride[1], k.stride[0])))
    v_headed = cute.make_tensor(v.iterator, cute.make_layout((d_v, h_v, seqlen), stride=(1, v.stride[1], v.stride[0])))
    gate_headed = cute.make_tensor(gate.iterator, cute.make_layout((d_k, ho, seqlen), stride=(1, gate.stride[1], gate.stride[0])))

    swizzle = cuda.TensorMapSwizzle.s128b
    base_k = cuda.create_tensor_map_tiled_from_view(k_headed, box_dims=(box_elems, 1, b_t), stride_order=(0, 1, 2), swizzle=swizzle)
    base_v = cuda.create_tensor_map_tiled_from_view(v_headed, box_dims=(box_elems, 1, b_t), stride_order=(0, 1, 2), swizzle=swizzle)
    gate_box_elems = 128 // (gate.element_type.width // 8)
    base_gate = cuda.create_tensor_map_tiled_from_view(gate_headed, box_dims=(gate_box_elems, 1, b_t), stride_order=(0, 1, 2), swizzle=swizzle)

    base_checkpoint = base_gate
    if cutlass.const_expr(state_checkpoints is not None):
        d_v_state = state_checkpoints.shape[2]
        d_k_state = state_checkpoints.shape[3]
        checkpoint_view = cute.make_tensor(
            state_checkpoints.iterator,
            cute.make_layout(
                (d_k_state, d_v_state, state_checkpoints.shape[0], ho),
                stride=(state_checkpoints.stride[3], state_checkpoints.stride[2], state_checkpoints.stride[0], state_checkpoints.stride[1]),
            ),
        )
        base_checkpoint = cuda.create_tensor_map_tiled_from_view(
            checkpoint_view, box_dims=(box_elems, d_v_state, 1, 1), stride_order=(0, 1, 2, 3), swizzle=swizzle
        )
    return base_k, base_v, base_gate, base_checkpoint


@cute.jit
def prologue(
    io_dtype: cutlass.Constexpr,
    b_t: cutlass.Constexpr[int],
    run_order: cutlass.Constexpr[bool],
    gen_intervals: cutlass.Constexpr[bool],
    k: cute.Tensor,
    v: cute.Tensor,
    gate: cute.Tensor,
    state_checkpoints: cute.Tensor | None,
    cu_seqlens: cute.Tensor,
    work_count: cute.Tensor,
    work_items: cute.Tensor | None,
    scheduler_all: cute.Tensor | None,
    tensormap_workspace: cute.Tensor,
    checkpoint_every_n: cutlass.Int32,
    seed_span_chunks: cutlass.Int32,
    stream: cuda_driver.CUstream,
    item_limit_word=None,
    gate_sms: cutlass.Constexpr[int] = 0,
    num_ctas: cutlass.Constexpr[int] = 0,
    proof_state: Optional[cute.Tensor] = None,
    proof_offsets: Optional[cute.Tensor] = None,
    proof_items: Optional[cute.Tensor] = None,
    proof_counts: Optional[cute.Tensor] = None,
    dense_tokens: cutlass.Constexpr[int] = 0,
    anchor_pieces: cutlass.Constexpr[int] = 0,
    proof_heads: cutlass.Constexpr[int] = 0,
    proof_pieces: cutlass.Constexpr[int] = 0,
):
    """One-launch prologue: synthesize and LPT-order the uncut work items (when ``run_order``) and
    build the per-batch K/V/Gate/checkpoint TMA-descriptor arrays into
    ``tensormap_workspace``."""
    batch_size = cu_seqlens.shape[0] - 1
    base_k, base_v, base_gate, base_checkpoint = base_descriptors(io_dtype, b_t, k, v, gate, state_checkpoints)
    frost_kda_recompute_prologue(
        run_order,
        gen_intervals,
        b_t,
        base_k,
        base_v,
        base_gate,
        base_checkpoint,
        tensormap_workspace,
        cu_seqlens,
        k,
        v,
        gate,
        state_checkpoints,
        work_count,
        work_items,
        scheduler_all,
        cutlass.Int32(batch_size),
        checkpoint_every_n,
        seed_span_chunks,
        item_limit_word,
        gate_sms,
        num_ctas,
        proof_state,
        proof_offsets,
        proof_items,
        proof_counts,
        dense_tokens,
        anchor_pieces,
        proof_heads,
        proof_pieces,
    ).launch(
        grid=(4 if proof_state is not None else 2, 1, 1),
        block=(32 * cute.ceil_div(max(96, proof_heads * (proof_pieces - 1 - anchor_pieces)), 32) if proof_state is not None else ORDER_THREADS, 1, 1),
        stream=stream,
        use_pdl=USE_PDL,
    )


@cute.jit
def host(
    cfg: cutlass.Constexpr,
    k: cute.Tensor,
    v: cute.Tensor,
    raw_gate: cute.Tensor,
    a_log: cute.Tensor | None,
    dt_bias: cute.Tensor | None,
    beta: cute.Tensor,
    cu_seqlens: cute.Tensor,
    initial_state: cute.Tensor | None,
    composed: cute.Tensor | None,
    final_state: cute.Tensor | None,
    seed_state_checkpoints: cute.Tensor | None,
    work_items: cute.Tensor | None,
    work_count: cute.Tensor | None,
    scheduler_counter: cute.Tensor,
    tensormap_workspace: cute.Tensor,
    checkpoint_every_n_tokens: cutlass.Int32,
    seed_every_n_tokens: cutlass.Int32,
    stream,
    seed_row_base: cute.Tensor | None = None,
    parent_offsets: cute.Tensor | None = None,
    anchor_state: cute.Tensor | None = None,
    public_state: cute.Tensor | None = None,
) -> None:
    heads_out = cutlass.Int32(raw_gate.shape[1])
    k_ratio = cute.FastDivmodDivisorV2(heads_out // cutlass.Int32(k.shape[1]))
    v_ratio = cute.FastDivmodDivisorV2(heads_out // cutlass.Int32(v.shape[1]))
    if cutlass.const_expr(cfg.v_is_zero):
        v_ratio = cute.FastDivmodDivisorV2(cutlass.Int32(1))
    num_sequences = (parent_offsets.shape[0] if parent_offsets is not None else cu_seqlens.shape[0]) - 1

    # ---- launch ----------------------------------------------------------------------
    grid_shape = (cutlass.min(cutlass.Int32(cfg.max_active_clusters), cutlass.max(cutlass.Int32(work_items.shape[0]), cutlass.Int32(1))), 1, 1)
    for launch_idx in cutlass.range_constexpr(2 if cfg.steep_mode == STEEP_FAST else 1):
        frost_kda_recompute(
            cfg if launch_idx == 0 else dataclasses.replace(cfg, steep_mode=STEEP_EXACT),
            k_ratio,
            v_ratio,
            tensormap_workspace,
            cutlass.Int32(num_sequences),
            k,
            v,
            raw_gate,
            a_log,
            dt_bias,
            beta,
            cu_seqlens,
            initial_state,
            composed,
            final_state,
            seed_state_checkpoints,
            work_items,
            work_count,
            scheduler_counter,
            checkpoint_every_n_tokens,
            seed_every_n_tokens,
            cutlass.Int32(0),
            seed_row_base,
            parent_offsets,
            anchor_state,
            public_state,
        ).launch(
            grid=grid_shape,
            block=(cfg.threads_per_cta, 1, 1),
            stream=stream,
            use_pdl=USE_PDL,
            min_blocks_per_mp=1,
        )


@cute.kernel
def frost_kda_recompute(
    cfg: cutlass.Constexpr,
    k_ratio: cute.FastDivmodDivisorV2,
    v_ratio: cute.FastDivmodDivisorV2,
    tensormap_workspace: cute.Tensor,
    n_desc: cutlass.Int32,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mGate: cute.Tensor,
    mA_log: cute.Tensor | None,
    mDt_bias: cute.Tensor | None,
    mBeta: cute.Tensor,
    cu_seqlens: cute.Tensor,
    mState_init: cute.Tensor | None,
    mComposed: cute.Tensor | None,
    mState_out: cute.Tensor | None,
    mSeedCheckpoints: cute.Tensor | None,
    mWorkItems: cute.Tensor,
    mCount: cute.Tensor,
    mScheduler: cute.Tensor,
    checkpoint_every_n_tokens: cutlass.Int32,
    seed_every_n_tokens: cutlass.Int32,
    rz_arg: cutlass.Int32,
    mSeedRowBase: cute.Tensor | None,
    mParentOffsets: cute.Tensor | None = None,
    mAnchorState: cute.Tensor | None = None,
    mPublicState: cute.Tensor | None = None,
) -> None:
    """BT=16 KDA recompute (state/checkpoints-only) persistent kernel body: every warp
    role runs a tile-scheduler loop over the tiles."""
    rz = release_zero(rz_arg)
    if cutlass.const_expr(USE_PDL):
        wait_on_dependent_grids()
    steep_exit_unless_flagged(cfg, mScheduler)

    tidx, _, _ = cute.arch.thread_idx()
    bidx = cute.arch.block_idx()[0]
    num_ctas = cute.arch.grid_dim()[0]
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane_idx = tidx % cfg.threads_per_warp

    total_tiles = mCount[0]
    if cutlass.const_expr(cfg.proof_one_wave):
        if bidx >= total_tiles:
            nvvm.exit()
    desc_base_words = tensormap_workspace.iterator.raw_ptr()
    arr_words = n_desc * cutlass.Int32(TENSOR_MAP_QWORDS)
    desc_k_base = desc_base_words
    desc_v_base = desc_base_words + arr_words
    desc_gate_base = desc_base_words + cutlass.Int32(2) * arr_words
    desc_checkpoint_base = desc_base_words + cutlass.Int32(3) * arr_words

    SMEM = cutlass.AddressSpace.smem
    bars = make_bars(cfg)
    sTmem_base = cutlass.Array(cutlass.Int32, 1, space=SMEM, alignment=4)
    sScheduler = cutlass.Array(cutlass.Int32, cfg.scheduler_stages, space=SMEM, alignment=16)
    # steep key channels (common/steep_decay.py): per CG0 group the scan's ballot words, last-token decay factors and
    # k inverse norms; per decay stage the tile's ballot words and the KK corrections
    sSteepScan = cutlass.Array(cutlass.Int32, cfg.steep_scan_cosize, space=SMEM, alignment=16)
    sSteepLast = cutlass.Array(cutlass.Float32, cfg.steep_last_cosize, space=SMEM, alignment=16)
    sSteepNorm = cutlass.Array(cutlass.Float32, cfg.steep_norm_cosize, space=SMEM, alignment=16)
    sSteepTile = cutlass.Array(cutlass.Int32, cfg.steep_tile_cosize, space=SMEM, alignment=16)
    sSteepCorr = cutlass.Array(cutlass.Float32, cfg.steep_corr_cosize, space=SMEM, alignment=16)
    sK_decay_raw = cutlass.Array(cfg.io_dtype, cfg.k_decay_cosize, space=SMEM, alignment=cfg.buffer_align_bytes)
    sK_restore_raw = cutlass.Array(cfg.io_dtype, cfg.k_restore_cosize, space=SMEM, alignment=cfg.buffer_align_bytes)
    sIntermediate_raw = cutlass.Array(cfg.io_dtype, cfg.intermediate_cosize, space=SMEM, alignment=cfg.buffer_align_bytes)
    sK_raw = cutlass.Array(mK.element_type, cfg.k_cosize, space=SMEM, alignment=cfg.buffer_align_bytes)
    sV_raw = cutlass.Array(mV.element_type, cfg.v_cosize, space=SMEM, alignment=cfg.buffer_align_bytes)
    sGate_raw = cutlass.Array(cutlass.Float32, cfg.gate_cosize, space=SMEM, alignment=1024)
    if cutlass.const_expr(cfg.gate_dtype == cutlass.Float32):
        sGate_load_ptr = sGate_raw.data_ptr()
        sGate_exchange_raw = sGate_raw
    else:
        sGate_load_ptr = cute.make_ptr(cfg.gate_dtype, sGate_raw.data_ptr().toint(), mem_space=SMEM, assumed_align=1024)
        sGate_exchange_raw = cutlass.Array(cutlass.Float32, cfg.gate_exchange_cosize, space=SMEM, alignment=1024)
    sK_inv_raw = cutlass.Array(cfg.io_dtype, cfg.k_inv_cosize, space=SMEM, alignment=cfg.buffer_align_bytes)
    sBeta_raw = cutlass.Array(cutlass.Float32, cfg.beta_cosize, space=SMEM, alignment=cfg.buffer_align_bytes)
    if cutlass.const_expr(cfg.state_io_coalesced):
        sStateXfer_raw = cutlass.Array(
            cfg.state_dtype,
            len(cfg.compute_group_1_warp_ids) * STATE_XFER_ROWS * STATE_XFER_COLS[cfg.state_dtype.width // 8],
            space=SMEM,
            alignment=cfg.buffer_align_bytes,
        )
    else:
        sStateXfer_raw = None
    if cutlass.const_expr(
        cfg.state_io_coalesced
        and cfg.seed_checkpoints
        and mSeedCheckpoints.element_type.width // 8 in (2, 4)
        and mSeedCheckpoints.element_type != cfg.state_dtype
    ):
        sCkptXfer_raw = cutlass.Array(
            mSeedCheckpoints.element_type,
            len(cfg.compute_group_1_warp_ids) * STATE_XFER_ROWS * STATE_XFER_COLS[mSeedCheckpoints.element_type.width // 8],
            space=SMEM,
            alignment=cfg.buffer_align_bytes,
        )
    else:
        sCkptXfer_raw = None
    sCheckpoint_raw = (
        cutlass.Array(cfg.io_dtype, cfg.smem_checkpoint_stages * cfg.d_k * cfg.d_v, space=SMEM, alignment=cfg.buffer_align_bytes)
        if cutlass.const_expr(cfg.enable_checkpoints)
        else sV_raw
    )
    sK_decay = SmemTile(
        base=sK_decay_raw,
        elems_per_stage=(cfg.d_k * cfg.b_t),
        stages=cfg.smem_decay_stages,
        leading_byte_offset=16,
        stride_byte_offset=1024,
        layout=nvvm.Tcgen05SmemSwizzle.SWIZZLE_128B,
    )
    sK_restore_trans = SmemTile(
        base=sK_restore_raw,
        elems_per_stage=(cfg.d_k * cfg.b_t),
        stages=cfg.smem_decay_stages,
        leading_byte_offset=(cfg.b_t * 128),
        stride_byte_offset=(8 * 128),
        layout=nvvm.Tcgen05SmemSwizzle.SWIZZLE_128B,
    )
    sIntermediate = SmemTile(
        base=sIntermediate_raw,
        elems_per_stage=(2 * cfg.b_t * cfg.b_t),
        stages=cfg.smem_intermediate_stages,
        leading_byte_offset=16,
        stride_byte_offset=(8 * cfg.b_t * 2),
        layout=nvvm.Tcgen05SmemSwizzle.SWIZZLE_32B,
    )

    elect_one = nvvm.elect_sync()

    # ---- mbarrier init (one lane per owning role) ------------------------------------
    if warp_idx == cfg.tma_warp_id:
        if elect_one:
            for stage in cutlass.range_constexpr(cfg.smem_raw_stages):
                bars.mb_raw_ready[stage].init()
                bars.mb_beta_ready[stage].init()
                bars.mb_beta_done[stage].init()
                bars.mb_raw_done[stage].init()
                bars.mb_gate_exchange_ready[stage].init()
            if cutlass.const_expr(cfg.proof_chunk):
                bars.mb_proof_decision.init()
    elif warp_idx == cfg.tcgen05_mma_warp_id:
        if elect_one:
            bars.mb_state_k_acc_ready.init()
            bars.mb_u_acc_ready.init()
            if cutlass.const_expr(not cfg.proof_one_wave):
                for stage in cutlass.range_constexpr(cfg.smem_decay_stages):
                    bars.mb_state_acc_cg0_done[stage].init()
                    bars.mb_state_acc_cg1_done[stage].init()
            bars.mb_state_input_cg1_ready.init()
            bars.mb_state_input_cg0_ready.init()
            for stage in cutlass.range_constexpr(cfg.smem_decay_stages):
                bars.mb_decay_tcgen05_done[stage].init()
                bars.mb_decay_register_mma_done[stage].init()
                bars.mb_k_restore_done[stage].init()
            bars.mb_y_input_ready.init()
            bars.mb_u_input_ready.init()
            bars.mb_tmem_done[0].init()
    elif warp_idx == cfg.register_mma_warp_id:
        if elect_one:
            for stage in cutlass.range_constexpr(cfg.smem_intermediate_stages):
                bars.mb_t_inv_ready[stage].init()
                bars.mb_t_inv_done[stage].init()
            for stage in cutlass.range_constexpr(cfg.qk_scale_ready_stages):
                bars.mb_qk_scale_ready[stage].init()
            for stage in cutlass.range_constexpr(cfg.smem_decay_stages):
                bars.mb_k_decay_inv_cg0_ready[stage].init()
    elif warp_idx == cfg.epilogue_warp_id:
        if elect_one:
            for stage in cutlass.range_constexpr(cfg.scheduler_stages):
                bars.mb_scheduler_ready[stage].init()
                bars.mb_scheduler_done[stage].init()
            if cutlass.const_expr(cfg.enable_checkpoints):
                for stage in cutlass.range_constexpr(cfg.smem_checkpoint_stages):
                    bars.mb_checkpoint_tmastg_ready[stage].init()
                    bars.mb_checkpoint_tmastg_done[stage].init()

    nvvm.fence_mbarrier_init()
    nvvm.barrier_cta_sync(0, thread_count=cfg.threads_per_cta)

    # ---- warp specialization ---------------------------------------------------------
    if warp_idx == cfg.tma_warp_id:
        tmaldg_warp(
            cfg,
            total_tiles,
            bidx,
            num_ctas,
            cu_seqlens,
            mWorkItems,
            mScheduler,
            sScheduler,
            lane_idx,
            sK_raw,
            sV_raw,
            sGate_raw,
            desc_k_base,
            desc_v_base,
            desc_gate_base,
            bars,
            k_ratio=k_ratio,
            v_ratio=v_ratio,
            mProofState=mState_out if cutlass.const_expr(cfg.proof_chunk) else None,
            parent_offsets=mParentOffsets,
        )
    elif warp_idx == cfg.register_mma_warp_id:
        register_mma_warp(
            cfg,
            total_tiles,
            bidx,
            num_ctas,
            cu_seqlens,
            mWorkItems,
            sScheduler,
            lane_idx,
            sK_inv_raw,
            sIntermediate_raw,
            sBeta_raw,
            sK_decay_raw,
            sSteepTile,
            sSteepCorr,
            bars,
            rz,
        )
    elif warp_idx == cfg.tcgen05_mma_warp_id:
        tcgen05_mma_warp(
            cfg,
            total_tiles,
            bidx,
            num_ctas,
            cu_seqlens,
            mWorkItems,
            sScheduler,
            sTmem_base,
            sIntermediate,
            sK_decay,
            sK_restore_trans,
            bars,
            rz,
        )
    elif warp_idx == cfg.epilogue_warp_id:
        epilogue_warp(
            cfg,
            total_tiles,
            bidx,
            num_ctas,
            cu_seqlens,
            mWorkItems,
            sScheduler,
            mBeta,
            sBeta_raw,
            lane_idx,
            sCheckpoint_raw,
            desc_checkpoint_base,
            checkpoint_every_n_tokens,
            bars,
            rz,
        )
    elif warp_idx >= cfg.compute_group_0_warp_ids[0] and warp_idx <= cfg.compute_group_0_warp_ids[-1]:
        compute0_warp_group(
            cfg,
            total_tiles,
            bidx,
            num_ctas,
            cu_seqlens,
            mWorkItems,
            sScheduler,
            lane_idx,
            warp_idx,
            mA_log,
            mDt_bias,
            sK_inv_raw,
            sGate_exchange_raw,
            sGate_load_ptr,
            mBeta,
            sBeta_raw,
            sK_raw,
            sK_decay_raw,
            sK_restore_raw,
            sCheckpoint_raw,
            sSteepScan,
            sSteepLast,
            sSteepNorm,
            sSteepTile,
            sSteepCorr,
            mScheduler,
            mState_out,
            mAnchorState,
            sTmem_base,
            checkpoint_every_n_tokens,
            bars,
            rz,
        )
    elif warp_idx >= cfg.compute_group_1_warp_ids[0] and warp_idx <= cfg.compute_group_1_warp_ids[-1]:
        compute1_warp_group(
            cfg,
            total_tiles,
            bidx,
            num_ctas,
            cu_seqlens,
            mWorkItems,
            sScheduler,
            lane_idx,
            sTmem_base,
            warp_idx,
            mState_out,
            mAnchorState,
            mPublicState,
            mState_init,
            mComposed,
            mSeedCheckpoints,
            sBeta_raw,
            sV_raw,
            sCheckpoint_raw,
            sGate_exchange_raw,
            sStateXfer_raw,
            sCkptXfer_raw,
            checkpoint_every_n_tokens,
            seed_every_n_tokens,
            bars,
            rz,
            mSeedRowBase=mSeedRowBase,
        )


@dataclass
class KdaRecomputeCfg:
    """Kernel cfg (fixed BT=16 schedule constants; derived TMEM column offsets
    and SMEM buffer cosizes are stamped by ``build_cfg``; per-stage sizes are
    inlined at the use sites).  Passed ``cfg``-first (a ``cutlass.Constexpr``)
    into ``host`` / ``kernel`` and every warp body."""

    io_dtype: Type[cutlass.Numeric]
    state_dtype: Type[cutlass.Numeric]
    gate_dtype: Type[cutlass.Numeric]
    use_initial_state: bool
    store_final_state: bool
    enable_checkpoints: bool
    seed_checkpoints: bool
    l2norm: bool
    safe_gate: bool
    gate_scale_log2: float
    log_gate: bool
    beta_sigmoid: bool
    allow_neg_eigval: bool
    max_active_clusters: int
    d_k: int
    d_v: int
    proof_chunk: int = 0
    certify_exits: bool = False
    proof_one_wave: bool = False
    anchor_pieces: int = 0
    proof_heads: int = 0
    proof_pieces: int = 0
    publish_anchor: bool = False
    state_head_divisor: int = 1
    checkpoint_head_divisor: int = 1
    seed_identity: bool = False
    v_is_zero: bool = False
    state_table: bool = True
    has_composed: bool = False
    state_io_coalesced: bool = False
    state_live_lanes: int = 32
    scheduler_stages: int = CFG.SMEM_SCHEDULER_STAGES

    compute_group_0_warp_ids: tuple[int, ...] = CFG.COMPUTE_GROUP_0_WARP_IDS
    compute_group_1_warp_ids: tuple[int, ...] = CFG.COMPUTE_GROUP_1_WARP_IDS
    register_mma_warp_id: int = CFG.REGISTER_MMA_WARP_ID
    tcgen05_mma_warp_id: int = CFG.TCGEN05_MMA_WARP_ID
    tma_warp_id: int = CFG.TMA_WARP_ID
    epilogue_warp_id: int = CFG.EPILOGUE_WARP_ID
    b_t: int = CFG.B_T
    threads_per_warp: int = CFG.THREADS_PER_WARP
    buffer_align_bytes: int = CFG.BUFFER_ALIGN_BYTES
    threads_per_cta: int = 0
    cg0_group_count: int = 2
    cg0_warps_per_group: int = 4
    cg0_threads_per_group: int = 0
    cg0_group_sync_barrier_base_id: int = 1  # CG0 group g syncs on named-barrier id 1 + g
    cg0_tile_entry_barrier_id: int = 5  # CG0-wide (both groups) work-item entry sync
    tmem_user_threads: int = 0
    tmem_lifecycle_barrier_id: int = 3
    num_regs_compute_group_0: int = CFG.NUM_REGS_COMPUTE_GROUP_0
    num_regs_compute_group_1: int = CFG.NUM_REGS_COMPUTE_GROUP_1
    num_regs_other: int = CFG.NUM_REGS_OTHER

    # ---- SMEM / TMEM ring stage counts -----------------------------------------------
    smem_raw_stages: int = CFG.SMEM_RAW_STAGES
    smem_checkpoint_stages: int = 1
    smem_decay_stages: int = CFG.SMEM_DECAY_STAGES
    smem_intermediate_stages: int = CFG.SMEM_INTERMEDIATE_STAGES
    qk_scale_ready_stages: int = CFG.QK_SCALE_READY_STAGES

    # ---- TMEM column offsets (state doubles as the final state acc) ------------------
    tmem_state_acc_offset: int = 0
    tmem_state_input_offset: int = 0
    tmem_state_k_acc_offset: int = 0
    tmem_u_acc_offset: int = 0
    tmem_y_input_offset: int = 0
    tmem_u_input_offset: int = 0

    # ---- SMEM buffer cosizes ---------------------------------------------------------
    k_cosize: int = 0
    v_cosize: int = 0
    gate_cosize: int = 0
    gate_stage_elems: int = 0
    gate_exchange_stages: int = 0
    gate_exchange_cosize: int = 0
    beta_cosize: int = 0
    k_inv_cosize: int = 0
    k_decay_cosize: int = 0
    k_restore_cosize: int = 0

    # ---- TMA transaction bytes per stage ---------------------------------------------
    tma_k_bytes: int = 0
    tma_v_bytes: int = 0
    tma_gate_bytes: int = 0
    intermediate_cosize: int = 0
    steep_mode: int = STEEP_FAST  # common/steep_decay.py: STEEP_OFF / STEEP_FAST / STEEP_EXACT
    steep_scan_cosize: int = 0
    steep_last_cosize: int = 0
    steep_norm_cosize: int = 0
    steep_tile_cosize: int = 0
    steep_corr_cosize: int = 0


def build_cfg(
    io_dtype: Type[cutlass.Numeric],
    state_dtype: Type[cutlass.Numeric],
    gate_dtype: Type[cutlass.Numeric],
    *,
    use_initial_state: bool,
    store_final_state: bool,
    enable_checkpoints: bool,
    seed_checkpoints: bool = False,
    l2norm: bool,
    safe_gate: bool,
    gate_scale_log2: float,
    log_gate: bool = True,
    beta_sigmoid: bool,
    allow_neg_eigval: bool,
    max_active_clusters: int,
    seed_identity: bool = False,
    v_is_zero: bool = False,
    d_k: int,
    d_v: int,
    state_table: bool | None = None,
    has_composed: bool = False,
    proof_raw_stages: int | None = None,
) -> KdaRecomputeCfg:
    """Build the per-compile ``KdaRecomputeCfg`` (io_dtype in {Float16, BFloat16});
    fills the derived TMEM column offsets and SMEM buffer cosizes."""
    state_table = use_initial_state if state_table is None else bool(state_table)
    has_composed = bool(has_composed)
    cfg = KdaRecomputeCfg(
        io_dtype=io_dtype,
        state_dtype=state_dtype,
        gate_dtype=gate_dtype,
        use_initial_state=use_initial_state,
        state_table=state_table,
        has_composed=has_composed,
        store_final_state=store_final_state,
        enable_checkpoints=enable_checkpoints,
        seed_checkpoints=seed_checkpoints,
        l2norm=l2norm,
        safe_gate=safe_gate,
        gate_scale_log2=gate_scale_log2,
        log_gate=log_gate,
        beta_sigmoid=beta_sigmoid,
        allow_neg_eigval=allow_neg_eigval,
        max_active_clusters=max_active_clusters,
        seed_identity=seed_identity,
        v_is_zero=v_is_zero,
        d_k=d_k,
        d_v=d_v,
    )
    if enable_checkpoints:
        cfg.smem_raw_stages = 6
        cfg.smem_checkpoint_stages = 2
    if proof_raw_stages is not None:
        cfg.smem_raw_stages = proof_raw_stages
    if cfg.smem_raw_stages % 2 != 0:
        raise ValueError("smem_raw_stages must be even: the CG0 ping-pong groups alias parity waits on odd rings")
    cfg.state_live_lanes = 32 if d_v == 128 else 16
    cfg.state_io_coalesced = bool(state_dtype == cutlass.Float32 and d_k % 32 == 0 and d_v in (64, 128))
    cfg.threads_per_cta = 16 * cfg.threads_per_warp
    cfg.cg0_threads_per_group = cfg.cg0_warps_per_group * cfg.threads_per_warp
    cfg.tmem_user_threads = (1 + len(cfg.compute_group_1_warp_ids) + len(cfg.compute_group_0_warp_ids)) * cfg.threads_per_warp
    if cfg.cg0_warps_per_group != len(cfg.compute_group_1_warp_ids):
        raise ValueError("the state halves are packed by one CG0 group and by CG1: their warp counts must match")

    cfg.tmem_state_input_offset = cfg.tmem_state_acc_offset + cfg.d_k
    cfg.tmem_state_k_acc_offset = cfg.tmem_state_input_offset + (cfg.d_k // 2)
    cfg.tmem_u_acc_offset = cfg.tmem_state_k_acc_offset + cfg.b_t
    cfg.tmem_y_input_offset = cfg.tmem_u_acc_offset + cfg.b_t
    cfg.tmem_u_input_offset = cfg.tmem_y_input_offset + (cfg.b_t // 2)
    assert (cfg.tmem_u_input_offset + (cfg.b_t // 2)) <= 512

    cfg.k_cosize = cfg.smem_raw_stages * cfg.d_k * cfg.b_t
    cfg.v_cosize = cfg.smem_raw_stages * cfg.d_v * cfg.b_t
    cfg.gate_cosize = cfg.smem_raw_stages * cfg.d_k * cfg.b_t * (cfg.gate_dtype.width // 8) // 4
    cfg.gate_stage_elems = cfg.d_k * cfg.b_t
    if gate_dtype == cutlass.Float32:
        cfg.gate_exchange_stages = cfg.smem_raw_stages
        cfg.gate_exchange_cosize = 0
    else:
        cfg.gate_exchange_stages = 4
        cfg.gate_exchange_cosize = cfg.gate_exchange_stages * cfg.d_k * cfg.b_t
    cfg.beta_cosize = cfg.smem_raw_stages * cfg.b_t
    cfg.k_inv_cosize = cfg.smem_decay_stages * cfg.b_t * cfg.d_k
    cfg.k_decay_cosize = cfg.smem_decay_stages * cfg.d_k * cfg.b_t
    cfg.k_restore_cosize = cfg.smem_decay_stages * cfg.d_k * cfg.b_t
    cfg.intermediate_cosize = cfg.smem_intermediate_stages * 2 * cfg.b_t * cfg.b_t
    cfg.tma_k_bytes = cfg.d_k * cfg.b_t * (cfg.io_dtype.width // 8)
    cfg.tma_v_bytes = cfg.d_v * cfg.b_t * (cfg.io_dtype.width // 8)
    cfg.tma_gate_bytes = cfg.d_k * cfg.b_t * (cfg.gate_dtype.width // 8)
    cfg.steep_mode = steep_mode_for(cfg.io_dtype, cfg.l2norm, cfg.safe_gate, cfg.gate_scale_log2, cfg.b_t)
    steep = cfg.steep_mode != STEEP_OFF
    cfg.steep_scan_cosize = cfg.cg0_group_count * 2 * cfg.cg0_warps_per_group if steep else 1
    cfg.steep_last_cosize = cfg.cg0_group_count * cfg.d_k if steep else 1
    cfg.steep_norm_cosize = cfg.cg0_group_count * cfg.b_t if steep else 1
    cfg.steep_tile_cosize = cfg.smem_decay_stages * cfg.cg0_warps_per_group if steep else 1
    cfg.steep_corr_cosize = cfg.smem_decay_stages * 2 * cfg.b_t * cfg.b_t if steep else 1
    return cfg


TENSORMAP_DESC_ARRAYS = 4  # per-batch runtime TMA descriptors: K, V, Gate, state_checkpoints


# ---------------------------------------------------------------------------


@functools.cache
def get_compiled_cache(
    io_dtype_str: str,
    state_dtype_str: str,
    gate_dtype_str: str,
    a_log_dtype_str: str,
    dt_bias_dtype_str: str,
    cu_dtype_str: str,
    beta_dtype_str: str,
    device: int,
    num_sm: int,
    DK: int,
    DV: int,
    use_initial_state: bool,
    store_final_state: bool,
    enable_checkpoints: bool,
    seed_checkpoints: bool,
    l2norm: bool,
    safe_gate: bool,
    gate_lower_bound: float,
    log_gate: bool,
    beta_sigmoid: bool,
    allow_neg_eigval: bool,
    seed_identity: bool,
    v_is_zero: bool,
    run_order: bool,
    has_composed: bool = False,
    state_table: bool = False,
    has_item_limit: bool = False,
):
    """Return a mutable dict that lazily stores the compiled kernel."""
    return {}


def compile(
    io_dtype,
    state_dtype,
    gate_dtype,
    use_initial_state: bool,
    store_final_state: bool,
    enable_checkpoints: bool,
    seed_checkpoints: bool,
    l2norm: bool,
    safe_gate: bool,
    gate_scale_log2: float,
    beta_sigmoid: bool,
    allow_neg_eigval: bool,
    seed_identity: bool = False,
    v_is_zero: bool = False,
    *,
    d_k: int,
    d_v: int,
    num_sm: int,
    log_gate: bool = True,
    k_cute,
    v_cute,
    gate_cute,
    a_log_cute,
    dt_bias_cute,
    beta_cute,
    cu_seqlens_cute,
    state_in_cute,
    state_out_cute,
    seed_checkpoints_cute=None,
    composed_cute=None,
    state_table=None,
    has_composed=False,
    work_items_cute=None,
    work_count_cute=None,
    scheduler_counter_cute=None,
    tensormap_workspace_cute,
    checkpoint_every_n_tokens,
    seed_every_n_tokens,
    stream,
):
    """JIT-compile the chunked KDA recompute kernel for one static config."""
    cfg = build_cfg(
        io_dtype,
        state_dtype,
        gate_dtype,
        use_initial_state=use_initial_state,
        state_table=state_table,
        has_composed=has_composed,
        store_final_state=store_final_state,
        enable_checkpoints=enable_checkpoints,
        seed_checkpoints=seed_checkpoints,
        l2norm=l2norm,
        safe_gate=safe_gate,
        gate_scale_log2=gate_scale_log2,
        log_gate=log_gate,
        beta_sigmoid=beta_sigmoid,
        allow_neg_eigval=allow_neg_eigval,
        max_active_clusters=num_sm,
        seed_identity=seed_identity,
        v_is_zero=v_is_zero,
        d_k=d_k,
        d_v=d_v,
    )

    return cute.compile(
        host,
        cfg,
        k_cute,
        v_cute,
        gate_cute,
        a_log_cute,
        dt_bias_cute,
        beta_cute,
        cu_seqlens_cute,
        state_in_cute,
        composed_cute,
        state_out_cute,
        seed_checkpoints_cute,
        work_items_cute,
        work_count_cute,
        scheduler_counter_cute,
        tensormap_workspace_cute,
        checkpoint_every_n_tokens,
        seed_every_n_tokens,
        stream,
        options="--enable-tvm-ffi --opt-level 2",
    )


def chunk_kda_recompute(
    k,
    v,
    gate,
    beta,
    cu_seqlens,
    initial_state,
    output_state,
    checkpoint_every_n_tokens: int = 0,
    output_state_checkpoints=None,
    seed_state_checkpoints=None,
    seed_every_n_tokens: int = 0,
    seed_span_tokens: int = 0,
    use_qk_l2norm_in_kernel: bool = False,
    safe_gate: bool = False,
    gate_lower_bound: float = DEFAULT_GATE_LOWER_BOUND,
    a_log=None,
    dt_bias=None,
    use_beta_sigmoid: bool = False,
    allow_neg_eigval: bool = False,
    work_items=None,
    work_count=None,
    scheduler_counter=None,
    scheduler_all=None,
    order_in_prologue: bool = False,
    seed_identity: bool = False,
    v_is_zero: bool = False,
    *,
    log_gate: bool = True,
    tensormap_workspace,
    device: int,
    num_sm: int,
    stream,
    own_prologue: bool = True,
    composed=None,
    item_limit_word=None,
) -> None:
    """Execute the BT=16 chunked KDA recompute (state/checkpoints-only)
    kernel.

    All tensors must be on the same CUDA device with a stride-1 innermost
    dim; outer strides are free (padded / permuted views are read through
    the TMA descriptors and dynamic layouts).

    Args:
        k: ``(total_tokens, HK, DK)`` float16/bfloat16
        v: ``(total_tokens, HV, DV)`` float16/bfloat16, or None with ``v_is_zero``
        gate: ``(total_tokens, HO, DK)`` float32/bfloat16/float16 (16-bit is widened to fp32 on the SMEM read).
              Natural-log decay unless
              ``safe_gate``, which applies the safe-gate transform
              ``lower_bound * sigmoid(exp(a_log) * (gate + dt_bias))``.
        log_gate: ``gate`` holds the natural-log decay (``True``) or alpha in
            ``(0, 1]`` floored at 1e-10 (``False``); ignored under ``safe_gate``
        beta: ``(total_tokens, HO)``.  Post-sigmoid float32, or io-dtype
              logits when ``use_beta_sigmoid``
        cu_seqlens: ``(num_seqs + 1,)`` int32
        initial_state: ``(num_seqs, HO, DV, DK)`` float32/bfloat16, or None
        output_state: ``(num_seqs, HO, DV, DK)`` float32/bfloat16, or None
        checkpoint_every_n_tokens: emit a state checkpoint every N tokens (0 = off).
            state_checkpoints[j] is the state AT token boundary ``j * N`` per
            sequence (row 0 is the state entering the sequence); the
            end-of-sequence state is only ``output_state``.  With ``N == B_T``
            this is the per-chunk checkpoint series the backward pass consumes.
        output_state_checkpoints: ``(total_checkpoints, HO, DV, DK)`` io-dtype (VK, K
            contiguous); the per-sequence entry offsets
            are derived on device from ``cu_seqlens`` ((seqlen-1)//N,
            prefix-summed), so there is no cu_checkpoints array
        use_qk_l2norm_in_kernel: L2-normalize k rows inside the kernel
        safe_gate: interpret ``gate`` through the safe-gate transform
        a_log: ``(HO,)`` float32/bf16/fp16 safe-gate per-head log-amplitude, or None for unit amplitude
        dt_bias: ``(HO, DK)`` float32/bf16/fp16 safe-gate channel bias, or None for zero bias
        use_beta_sigmoid: ``beta`` holds logits; sigmoid in-kernel
        seed_identity: seed the chunk-0 state with the identity matrix
            in-kernel (no ``initial_state`` tensor; requires DK == DV).  With
            ``v_is_zero`` the run returns the span transition matrix
            ``M_buf = M^T`` (stored so that ``X_final = X_init @ M_buf + X_H``).
        v_is_zero: treat the value tensor as identically zero.  ``v`` is never
            read (pass None; any same-io-dtype tensor is accepted for replay
            plumbing), the V TMA loads and SMEM reads are compiled out, and
            the residual becomes ``Y = -(Beta * k state)``.  Every GEMM still
            runs; the state is (HO, DK, DK)-shaped.
        work_items: ``(max_items, 8)`` int32 work-item table from
            ``common/split_k.py`` (REQUIRED; an uncut table row is the whole
            (b, h) sequence).  Each item computes chunks ``[compute_start, write_end)``
            and writes checkpoints only for ``[write_start, write_end)``.
        work_count: ``(1,)`` int32 device-side item count (REQUIRED)
        scheduler_counter: ``(2,)`` int32 device scratch ``[ticket, done]`` of the
            work-stealing tile scheduler (REQUIRED); must be zeroed before every
            launch (the split-table stage and the order-generating prologue both
            zero it when passed as ``scheduler_counter``).
    """
    k.shape[1]
    gate.shape[1]
    DK = k.shape[2]
    if v_is_zero:
        if checkpoint_every_n_tokens > 0 or seed_state_checkpoints is not None:
            raise ValueError("v_is_zero does not support checkpoint staging")
        v = k if v is None else v
        DV = DK
    else:
        v.shape[1]
        DV = v.shape[2]
    if seed_identity:
        if initial_state is not None or composed is not None:
            raise ValueError("seed_identity replaces initial_state / composed; pass one or the other")
        if DK != DV:
            raise ValueError("seed_identity requires a square (DK, DK) state")
        if checkpoint_every_n_tokens > 0 or seed_state_checkpoints is not None:
            raise ValueError("seed_identity does not support checkpoint staging")
    state_table = initial_state is not None
    has_composed = composed is not None
    use_initial_state = state_table or has_composed
    store_final_state = output_state is not None
    enable_checkpoints = checkpoint_every_n_tokens > 0
    seed_checkpoints = seed_state_checkpoints is not None
    gen_intervals = seed_checkpoints
    if seed_checkpoints and scheduler_all is None:
        raise ValueError("seed_state_checkpoints requires scheduler_all (the prologue zeroes both consumers' scheduler rings)")
    if seed_checkpoints and not enable_checkpoints:
        raise ValueError("seed_state_checkpoints requires checkpoint staging (checkpoint_every_n_tokens > 0)")
    if seed_checkpoints and (seed_every_n_tokens < CFG.B_T or (seed_span_tokens or seed_every_n_tokens) < CFG.B_T):
        raise ValueError("seed_state_checkpoints requires seed_every_n_tokens (and any seed_span_tokens) of at least one chunk (B_T tokens)")
    if scheduler_counter is None:
        raise ValueError("scheduler_counter is required")
    run_order = order_in_prologue
    if run_order and scheduler_all is None:
        raise ValueError("order in the prologue requires scheduler_all (the prologue zeroes both consumers' scheduler rings)")

    if initial_state is not None:
        state_dtype_src = initial_state.dtype
    elif output_state is not None:
        state_dtype_src = output_state.dtype
    else:
        state_dtype_src = "float32"

    gate_scale_log2 = gate_lower_bound * LOG2_E

    if not safe_gate:
        a_log = None
        dt_bias = None
    cu_stream = cuda_driver.CUstream(int(stream))

    cache = get_compiled_cache(
        str(k.dtype),
        str(state_dtype_src),
        str(gate.dtype),
        str(a_log.dtype) if a_log is not None else "none",
        str(dt_bias.dtype) if dt_bias is not None else "none",
        str(cu_seqlens.dtype),
        str(beta.dtype),
        device,
        num_sm,
        DK,
        DV,
        use_initial_state,
        store_final_state,
        enable_checkpoints,
        seed_checkpoints,
        use_qk_l2norm_in_kernel,
        safe_gate,
        gate_lower_bound,
        log_gate,
        use_beta_sigmoid,
        allow_neg_eigval,
        seed_identity,
        v_is_zero,
        run_order,
        has_composed=has_composed,
        state_table=state_table,
        has_item_limit=item_limit_word is not None,
    )

    if "compiled" not in cache:
        io_dtype = get_dtype(k.dtype)
        state_dtype = get_dtype(state_dtype_src)
        gate_dtype = get_dtype(gate.dtype)
        k_cute = from_dlpack(k, assumed_align=16).mark_layout_dynamic(leading_dim=2)
        v_cute = from_dlpack(v, assumed_align=16).mark_layout_dynamic(leading_dim=2)
        gate_cute = from_dlpack(gate, assumed_align=16).mark_layout_dynamic(leading_dim=2)
        a_log_cute = from_dlpack(a_log, assumed_align=4).mark_layout_dynamic() if a_log is not None else None
        dt_bias_cute = from_dlpack(dt_bias, assumed_align=16).mark_layout_dynamic(leading_dim=len(dt_bias.shape) - 1) if dt_bias is not None else None
        beta_cute = from_dlpack(beta, assumed_align=4).mark_layout_dynamic(leading_dim=1)
        cu_seqlens_cute = from_dlpack(cu_seqlens, assumed_align=8 if str(cu_seqlens.dtype).endswith("int64") else 4).mark_layout_dynamic()

        state_in_cute = None
        if state_table:
            state_in_cute = from_dlpack(initial_state, assumed_align=16).mark_layout_dynamic(leading_dim=3)
        composed_cute = None
        if has_composed:
            composed_cute = from_dlpack(composed, assumed_align=16).mark_layout_dynamic(leading_dim=3)

        state_out_cute = None
        if store_final_state:
            state_out_cute = from_dlpack(output_state, assumed_align=16).mark_layout_dynamic(leading_dim=3)

        seed_checkpoints_cute = None
        if seed_checkpoints:
            seed_checkpoints_cute = from_dlpack(seed_state_checkpoints, assumed_align=16).mark_layout_dynamic(leading_dim=3)

        work_items_cute = from_dlpack(work_items, assumed_align=16)
        work_items_cute.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1), divisibility=1)
        work_count_cute = from_dlpack(work_count, assumed_align=4).mark_layout_dynamic()

        scheduler_counter_cute = from_dlpack(scheduler_counter, assumed_align=4).mark_layout_dynamic()

        tensormap_workspace_cute = from_dlpack(tensormap_workspace, assumed_align=128).mark_layout_dynamic()

        cache["compiled"] = compile(
            io_dtype,
            state_dtype,
            gate_dtype,
            use_initial_state,
            store_final_state,
            enable_checkpoints,
            seed_checkpoints,
            use_qk_l2norm_in_kernel,
            safe_gate,
            gate_scale_log2,
            use_beta_sigmoid,
            allow_neg_eigval,
            seed_identity,
            v_is_zero,
            d_k=DK,
            d_v=DV,
            log_gate=log_gate,
            num_sm=num_sm,
            k_cute=k_cute,
            v_cute=v_cute,
            gate_cute=gate_cute,
            a_log_cute=a_log_cute,
            dt_bias_cute=dt_bias_cute,
            beta_cute=beta_cute,
            cu_seqlens_cute=cu_seqlens_cute,
            state_in_cute=state_in_cute,
            composed_cute=composed_cute,
            state_table=state_table,
            has_composed=has_composed,
            state_out_cute=state_out_cute,
            seed_checkpoints_cute=seed_checkpoints_cute,
            work_items_cute=work_items_cute,
            work_count_cute=work_count_cute,
            scheduler_counter_cute=scheduler_counter_cute,
            tensormap_workspace_cute=tensormap_workspace_cute,
            checkpoint_every_n_tokens=checkpoint_every_n_tokens,
            seed_every_n_tokens=seed_every_n_tokens,
            stream=cu_stream,
        )

    compiled = cache["compiled"]
    state_checkpoints_for_descs = output_state_checkpoints if enable_checkpoints else None
    if own_prologue and "prologue" not in cache:
        io_dtype = get_dtype(k.dtype)
        k_placeholder = from_dlpack(k, assumed_align=16).mark_layout_dynamic(leading_dim=2)
        v_placeholder = from_dlpack(v, assumed_align=16).mark_layout_dynamic(leading_dim=2)
        gate_placeholder = from_dlpack(gate, assumed_align=16).mark_layout_dynamic(leading_dim=2)
        cu_placeholder = from_dlpack(cu_seqlens, assumed_align=8 if str(cu_seqlens.dtype).endswith("int64") else 4).mark_layout_dynamic()
        workspace_placeholder = from_dlpack(tensormap_workspace, assumed_align=128).mark_layout_dynamic()
        state_checkpoints_placeholder = None
        if state_checkpoints_for_descs is not None:
            state_checkpoints_placeholder = from_dlpack(state_checkpoints_for_descs, assumed_align=16).mark_layout_dynamic(leading_dim=3)
        work_items_placeholder = from_dlpack(work_items, assumed_align=16)
        work_items_placeholder.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1), divisibility=1)
        work_count_placeholder = from_dlpack(work_count, assumed_align=4).mark_layout_dynamic()
        cache["prologue_scheduler_all"] = run_order or gen_intervals
        scheduler_placeholder = None
        if run_order or gen_intervals:
            scheduler_placeholder = from_dlpack(scheduler_all, assumed_align=4).mark_layout_dynamic()
        cache["prologue"] = cute.compile(
            prologue,
            io_dtype,
            CFG.B_T,
            run_order,
            gen_intervals,
            k_placeholder,
            v_placeholder,
            gate_placeholder,
            state_checkpoints_placeholder,
            cu_placeholder,
            work_count_placeholder,
            work_items_placeholder,
            scheduler_placeholder,
            workspace_placeholder,
            cutlass.Int32(checkpoint_every_n_tokens),
            cutlass.Int32((seed_span_tokens or seed_every_n_tokens) // CFG.B_T),
            cu_stream,
            from_dlpack(item_limit_word, assumed_align=16).mark_layout_dynamic() if item_limit_word is not None else None,
            options="--enable-tvm-ffi --opt-level 2",
        )
    if own_prologue:
        cache["prologue"](
            k,
            v,
            gate,
            state_checkpoints_for_descs,
            cu_seqlens,
            work_count,
            work_items,
            scheduler_all if (run_order or gen_intervals) else None,
            tensormap_workspace,
            checkpoint_every_n_tokens,
            (seed_span_tokens or seed_every_n_tokens) // CFG.B_T,
            cu_stream,
            item_limit_word,
        )
    compiled(
        k,
        v,
        gate,
        a_log,
        dt_bias,
        beta,
        cu_seqlens,
        initial_state if state_table else None,
        composed if has_composed else None,
        output_state if store_final_state else None,
        seed_state_checkpoints,
        work_items,
        work_count,
        scheduler_counter,
        tensormap_workspace,
        checkpoint_every_n_tokens,
        seed_every_n_tokens,
        cu_stream,
    )
    return cache


def run_recompute(
    cache,
    k,
    v,
    gate,
    a_log,
    dt_bias,
    beta,
    cu_seqlens,
    initial_state,
    output_state,
    output_state_checkpoints,
    work_items,
    work_count,
    scheduler_counter,
    scheduler_all,
    tensormap_workspace,
    checkpoint_every_n_tokens,
    stream,
    seed_state_checkpoints=None,
    seed_every_n_tokens=0,
    seed_span_tokens=0,
    own_prologue=True,
    composed=None,
    item_limit_word=None,
) -> None:
    """Replay the compiled plan: the prologue launch, then the main launch.
    The caller owns the contract, which the plan validated at build, so
    nothing here raises."""
    cu_stream = cuda_driver.CUstream(int(stream))
    if own_prologue:
        cache["prologue"](
            k,
            v,
            gate,
            output_state_checkpoints,
            cu_seqlens,
            work_count,
            work_items,
            scheduler_all if cache["prologue_scheduler_all"] else None,
            tensormap_workspace,
            checkpoint_every_n_tokens,
            (seed_span_tokens or seed_every_n_tokens) // CFG.B_T,
            cu_stream,
            item_limit_word,
        )
    cache["compiled"](
        k,
        v,
        gate,
        a_log,
        dt_bias,
        beta,
        cu_seqlens,
        initial_state,
        composed,
        output_state,
        seed_state_checkpoints,
        work_items,
        work_count,
        scheduler_counter,
        tensormap_workspace,
        checkpoint_every_n_tokens,
        seed_every_n_tokens,
        cu_stream,
    )


frost_kda_recompute_prologue.set_name_prefix("cudnn", remove_cutlass_symbol=False)
frost_kda_recompute.set_name_prefix("cudnn", remove_cutlass_symbol=False)
