# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ADAPT provenance https://gitlab-master.nvidia.com/gkwasniewski/adapt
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
Chunked Gated Delta Net 2 (GDN-2) prefill kernel for SM100 / SM103 / SM107 (Cutlass primitives): the BT = 16 schedule with a
per-key-channel decay, a per-key erase gate Beta and a per-value write gate W, with optional per-chunk state-checkpoint
output.

Algorithm overview (per chunk c, tokens [cC, (c+1)C)):
  Inputs : Q[BT,DK], K[BT,DK], V[BT,DV], Gate[BT,DK] (per-channel gate), Beta[BT,DK] (erase gate), W[BT,DV] (write gate)
  State  : S_prev[DK,DV]  (recurrent state, held in TMEM, fp32 carry)

  Preprocessing (compute group 0, two ping-pong groups of four warps):
    g[t,d]           = sum_{l=0}^{t} log2(Gate_ld)             per-channel cumulative log2 of gates (safe-gate / log)
    K decay[t,d]     = Beta[t,d] * K[t,d] * exp2(+g[t,d])        (KK A operand, K*state B operand, carries Beta)
    K inv[t,d]       = K[t,d] * exp2(-g[t,d])                    (KK / A tile B operand)
    K restore[t,d]   = K[t,d] * exp2(g[BT-1,d] - g[t,d])         (state update B operand)
    (optional in-kernel Q/K L2-norm folds 1/|q|, 1/|k| into the operands; the optional Beta guard of
    common/beta_guard.py shrinks erase rows that would expand under the decay budget, bitwise-identical across kernels)
    Q decay[t,d]     = Q[t,d] * exp2(+g[t,d])                    (Q*state / A tile A operand)

  KK (register MMA) : W_kk[BT,BT] = K decay @ K inv^T;  L = tril(W_kk, -1)
  T_inv (register MMA) : (I + L)^-1 blockwise, 4x4 diagonal blocks then the 4 -> 8 and 8 -> 16 corrections (C <- -D^-1 C A^-1)
  A (register MMA)  : A[BT,BT] = tril(Q decay @ K inv^T)
  K*state GEMM   : KS[BT,DV] = K decay @ S_prev    (erase-gated key applied to state)
  Q*state GEMM   : QS[BT,DV] = Q decay @ S_prev    (inter-chunk output)
  U GEMM         : U[BT,DV]  = T_inv @ Y,  Y = W .* V - KS (BF16: fp32 residual, then one Y rounding)
  KV update GEMM : S_upd[DK,DV] = K restore^T @ U   (state update, BT contraction, left then right key half)
  QKV GEMM       : O_acc[BT,DV] = QS + A @ U        (intra + inter output)

  Epilogue:
    O[BT,DV]  = scale * O_acc                          (drained to SMEM, TMA-stored)
    S_next    = exp2(g[BT-1,:]) .* S_prev + S_upd      (per-channel decay of the state in TMEM, then the update)

The levelled plan (``cfg.level_plan``) is the chunked GDN prefill's (``gdn_prefill_f16.py``): a tile across a share
border runs as two work items, the second started from the row the first stored.

SMEM layout (stage counts live in gdn2_prefill_config.py; enable_checkpoints compiles trim the raw stages to 3 and add
the checkpoint buffer; sizes at DK = DV = 128, bf16 io, fp32 Gate):
  Buffer                       Size (B)  Stages
  Q / K / V / Beta / W (raw)   5 x 4096       5
  Gate (raw)                       8192       5    <-- bf16 Gate: 4096 plus a 4-stage fp32 exchange ring
  K decay / K inv / K restore  3 x 4096       2
  Q decay                          4096       2
  T_inv + A (intermediate)         1024       2
  O store                          4096       2
  checkpoint staging              32768       2    <-- enable_checkpoints only
  scheduler ticket ring               4       8    <-- next-tile publish ring
  steep ballot words                 64       -    <-- STEEP_FAST / STEEP_EXACT only; one element per array under STEEP_OFF
  steep last-token decay factors      1024       -
  steep k inverse norms             128       -
  steep tile words                   16       2
  steep KK / A corrections         2048       2

TMEM layout (512 columns allocated):
  Buffer                  Cols
  state                   128     <-- DKxDV fp32 (doubles as the final state acc)
  state input              64     <-- f16 state staging (K*state / Q*state A operand)
  Q*state / O acc      2 x 16     <-- BTxDV fp32, 2-stage ring
  K*state acc              16
  U acc                    16
  Y input                   8     <-- f16 packed
  U input                   8

Warp assignments (16 warps = 512 threads):
  warps 0-7     : compute group 0 - Gate prefix scan, decay/restore operands, left state halves (two ping-pong groups)
  warps 8-11    : compute group 1 - state seed, right state halves, Y / U staging, O drain, state / checkpoint rows
  warp  12      : register-MMA warp - KK and the blockwise T_inv
  warp  13      : MMA warp       - every tcgen05 GEMM; TMEM lifecycle
  warp  14      : TMA load warp  - loads Q, K, V, Beta, W, Gate
  warp  15      : epilogue warp  - register-MMA A tile, O and checkpoint TMA stores
"""

import dataclasses
from dataclasses import dataclass
from typing import NamedTuple, Optional, Type

import cuda.bindings.driver as cuda_driver
from cudnn.frost.tile_dsl.consume import consume_then_arrive, release_zero

import cutlass
import cutlass.experimental.cuda as cuda
import cutlass.experimental.primitives as nvvm
import cutlass.cute as cute

from ..common.beta_guard import beta_guard
from ..common.gdn2_operands import scan_gate_prefixes, load_qk_beta_row, load_operand_scales, key_operand_half, query_operand_half
from ..common.split_k import (
    ORDER_CAPACITY,
    ORDER_ELEMENTS,
    ORDER_THREADS,
    WORK_ITEM_FINAL_DST,
    decode_head,
    decode_work_item,
    level_closing_body,
    level_hold,
    level_order_body,
    level_order_entry,
    level_set,
    order_body,
)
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
from ..common.blockwise_inverse import invert_unit_lower_16x16_fragments
from ..common.steep_decay import (
    STEEP_EXACT,
    STEEP_FAST,
    STEEP_OFF,
    add_steep_corrections,
    encode_gate_exchange,
    lane_steep_bits,
    steep_mode_for,
    steep_exit_unless_flagged,
    steep_row_corrections,
    steep_ticket,
    steep_tile_mask,
    store_steep_beta,
)
from ..common.thd import TENSOR_MAP_QWORDS, emit_checkpoint_seq_descs, emit_seq_descs
from .gdn2_prefill_config import CFG

from cudnn.frost.tile_dsl.barrier import (
    wait_on_dependent_grids,
    advance,
    MBarrier,
    PipelineState,
    Producer,
)
from cudnn.frost.tile_dsl.handles import MmaDesc, SmemTile, tma_slice_runtime_desc
from cudnn.frost.tile_dsl.mma import desc_opaque, mma_step, mma_ts_step
from cudnn.frost.tile_dsl.swizzle import swizzle_xor, swizzle_xor_128b, swizzle_xor_32b
from cudnn.frost.tile_dsl.tma import tma_load_tile, tma_store_commit, tma_store_tile, tma_store_wait, tma_tensormap_acquire
from cudnn.frost.tile_dsl.pointwise import (
    opaque_i32,
    fmul2,
    opaque_f32_zero,
    fp32_to_fp16,
    fp32_to_fp8_pack,
    fp32_to_fp8x2,
)

from ..common.residual import residual_operand
from cudnn.frost.pdl import graph_pdl_default

USE_PDL = graph_pdl_default()

LOG2_E: float = 1.4426950408889634
DEFAULT_GATE_LOWER_BOUND: float = -5.0


class Gdn2PrefillBars(NamedTuple):
    """Every inter-warp handoff as an ``MBarrier`` over its ring."""

    mb_raw_ready: MBarrier
    mb_raw_done: MBarrier

    mb_gate_exchange_ready: MBarrier

    mb_o_acc_ready: MBarrier
    mb_o_acc_done: MBarrier
    mb_state_k_acc_ready: MBarrier
    mb_u_acc_ready: MBarrier

    mb_state_input_cg1_ready: MBarrier
    mb_state_input_cg0_ready: MBarrier
    mb_y_input_ready: MBarrier
    mb_u_input_ready: MBarrier

    mb_t_inv_ready: MBarrier
    mb_intermediate_done: MBarrier
    mb_a_ready: MBarrier
    mb_k_decay_inv_cg0_ready: MBarrier
    mb_decay_tcgen05_done: MBarrier
    mb_decay_register_mma_done: MBarrier
    mb_qk_scale_ready: MBarrier
    mb_k_restore_acc_done: MBarrier
    mb_state_acc_cg0_done: MBarrier

    mb_tmem_done: MBarrier

    mb_o_tmastg_ready: MBarrier
    mb_o_tmastg_done: MBarrier

    mb_checkpoint_tmastg_ready: MBarrier
    mb_checkpoint_tmastg_done: MBarrier

    mb_scheduler_ready: MBarrier
    mb_scheduler_done: MBarrier


def make_bars(cfg) -> Gdn2PrefillBars:
    """Gdn2PrefillBars constructor."""

    def alloc(n):
        return cutlass.Array(cutlass.Int64, n, space=cutlass.AddressSpace.smem, alignment=8)

    CG0_GROUP_WARPS = cfg.cg0_warps_per_group
    CG1_WARPS = len(cfg.compute_group_1_warp_ids)

    return Gdn2PrefillBars(
        mb_raw_ready=MBarrier(alloc(cfg.smem_raw_bar_stages), try_wait=True, stages=cfg.smem_raw_bar_stages, init_count=1, producer=Producer.TMA_LOAD),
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
        mb_o_acc_ready=MBarrier(alloc(1), try_wait=True, stages=1, init_count=1, producer=Producer.MMA_COMMIT),
        mb_o_acc_done=MBarrier(
            alloc(cfg.tmem_q_state_acc_stages),
            try_wait=True,
            stages=cfg.tmem_q_state_acc_stages,
            init_count=CG1_WARPS * cfg.threads_per_warp,
            producer=Producer.THREAD,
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
        mb_intermediate_done=MBarrier(
            alloc(cfg.smem_intermediate_stages), try_wait=True, stages=cfg.smem_intermediate_stages, init_count=1, producer=Producer.MMA_COMMIT
        ),
        mb_a_ready=MBarrier(
            alloc(cfg.smem_intermediate_stages), try_wait=True, stages=cfg.smem_intermediate_stages, init_count=cfg.threads_per_warp, producer=Producer.THREAD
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
            alloc(cfg.smem_decay_stages), try_wait=True, stages=cfg.smem_decay_stages, init_count=2 * cfg.threads_per_warp, producer=Producer.THREAD
        ),
        mb_qk_scale_ready=MBarrier(
            alloc(cfg.qk_scale_ready_stages),
            try_wait=True,
            stages=cfg.qk_scale_ready_stages,
            init_count=CG0_GROUP_WARPS * cfg.threads_per_warp,
            producer=Producer.THREAD,
        ),
        mb_k_restore_acc_done=MBarrier(alloc(cfg.smem_decay_stages), try_wait=True, stages=cfg.smem_decay_stages, init_count=1, producer=Producer.MMA_COMMIT),
        mb_state_acc_cg0_done=MBarrier(alloc(cfg.smem_decay_stages), try_wait=True, stages=cfg.smem_decay_stages, init_count=1, producer=Producer.MMA_COMMIT),
        mb_tmem_done=MBarrier(alloc(1), try_wait=True, stages=1, init_count=CG1_WARPS * cfg.threads_per_warp, producer=Producer.THREAD),
        mb_o_tmastg_ready=MBarrier(
            alloc(cfg.smem_o_stages), try_wait=True, stages=cfg.smem_o_stages, init_count=CG1_WARPS * cfg.threads_per_warp, producer=Producer.THREAD
        ),
        mb_o_tmastg_done=MBarrier(alloc(cfg.smem_o_stages), try_wait=True, stages=cfg.smem_o_stages, init_count=1, producer=Producer.THREAD),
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
    )


LEVEL_TEST = False
LEVEL_FORCE = False


def level_plan_form(io_dtype: Type[cutlass.Numeric], d_k: int, d_v: int) -> bool:
    """Whether a level plan can be built at this geometry: a build with an fp32 state table that is stored back takes the
    coalesced state I/O, the row form the hand-over is read and written in."""
    return build_cfg(
        io_dtype,
        cutlass.Float32,
        cutlass.Float32,
        use_initial_state=True,
        store_final_state=True,
        enable_checkpoints=False,
        l2norm=True,
        safe_gate=False,
        gate_scale_log2=0.0,
        beta_sigmoid=False,
        allow_neg_eigval=False,
        max_active_clusters=1,
        d_k=d_k,
        d_v=d_v,
    ).state_io_coalesced


@cute.jit
def scheduler_publish_next(cfg, bars, sScheduler, mScheduler, scheduler_state, num_ctas, elect_one, total_tiles=None, mLevelOrder=None):
    """TMA-LDG-warp side: pull the next tile off the global ticket, publish it.  Level plan: the slot holds the ticket
    itself, and a row that continues a cut tile is held back (``level_hold``) in front of the arrive that releases the
    consumers."""
    if cutlass.const_expr(cfg.single_wave):
        return cutlass.Int32(num_ctas), scheduler_state
    bars.mb_scheduler_done[scheduler_state.idx].wait(scheduler_state.phase)
    if elect_one:
        fetched = steep_ticket(cfg, mScheduler)
        sScheduler[scheduler_state.idx] = fetched if cutlass.const_expr(cfg.level_plan) else num_ctas + fetched
    nvvm.bar_warp_sync(cute.arch.FULL_MASK)
    next_tile = sScheduler[scheduler_state.idx]
    if cutlass.const_expr(cfg.level_plan):
        hold = cutlass.Int32(0)
        if next_tile < total_tiles:
            hold = level_hold(
                cfg.threads_per_warp * len(cfg.compute_group_1_warp_ids),
                next_tile,
                mLevelOrder,
                mScheduler,
                cfg.max_active_clusters if cfg.steep_mode == STEEP_EXACT else 0,
            )
        next_tile = next_tile + hold
        nvvm.bar_warp_sync(cute.arch.FULL_MASK)
        if elect_one:
            sScheduler[scheduler_state.idx] = next_tile
            bars.mb_scheduler_ready[scheduler_state.idx].arrive()
    else:
        if elect_one:
            bars.mb_scheduler_ready[scheduler_state.idx].arrive()
    return next_tile, advance(scheduler_state, cfg.scheduler_stages)


@cute.jit
def scheduler_next_tile(cfg, bars, sScheduler, scheduler_state, elect_one, rz):
    """Consumer side: read the TMA-LDG warp's published next tile."""
    if cutlass.const_expr(cfg.single_wave):
        return cutlass.Int32(cute.arch.grid_dim()[0]), scheduler_state
    bars.mb_scheduler_ready[scheduler_state.idx].wait(scheduler_state.phase)
    next_tile = sScheduler[scheduler_state.idx]
    consume_then_arrive(bars.mb_scheduler_done[scheduler_state.idx], next_tile, rz)
    return next_tile, advance(scheduler_state, cfg.scheduler_stages)


@cute.jit
def scheduler_publish_first(cfg, bars, sScheduler, mScheduler, scheduler_state, bidx, num_ctas, elect_one, total_tiles=None, mLevelOrder=None):
    """TMA-LDG-warp side: the CTA's first tile, its own index or, in a level plan, the first ticket it publishes (one
    ring step in front of the tile loop: no row of the levelled table belongs to a CTA)."""
    if cutlass.const_expr(cfg.level_plan):
        first_tile, scheduler_state = scheduler_publish_next(cfg, bars, sScheduler, mScheduler, scheduler_state, num_ctas, elect_one, total_tiles, mLevelOrder)
    else:
        first_tile = cutlass.Int32(bidx)
    return first_tile, scheduler_state


@cute.jit
def scheduler_first_tile(cfg, bars, sScheduler, scheduler_state, bidx, elect_one, rz):
    """Consumer side: the CTA's first tile, its own index or, in a level plan, the first published ticket (the ring step
    every consumer warp owes ``scheduler_publish_first``'s publication, on every path)."""
    if cutlass.const_expr(cfg.level_plan):
        first_tile, scheduler_state = scheduler_next_tile(cfg, bars, sScheduler, scheduler_state, elect_one, rz)
    else:
        first_tile = cutlass.Int32(bidx)
    return first_tile, scheduler_state


@cute.jit
def epilogue_warp(
    cfg,
    total_tiles,
    bidx,
    num_ctas,
    cu_seqlens,
    mWorkItems,
    sScheduler,
    lane_idx,
    mO,
    sK_inv_raw,
    sO_raw,
    sIntermediate_raw,
    sQ_decay_raw,
    sCheckpoint_raw,
    sSteepTile,
    sSteepCorr,
    desc_o_base,
    desc_checkpoint_base,
    checkpoint_every_n_tokens,
    bars,
    rz,
) -> None:
    """Epilogue warp role (warp 15). Register-MMA A (causal) and the O TMA
    store drain."""
    elect_one = nvvm.elect_sync()
    nvvm.setmaxregister(cfg.num_regs_other, nvvm.SetMaxRegisterAction.DECREASE)
    if cutlass.const_expr(cfg.enable_checkpoints):
        sCheckpoint_tma = SmemTile(
            base=sCheckpoint_raw,
            elems_per_stage=cfg.checkpoint_stage_elems,
            stages=cfg.smem_checkpoint_stages,
            leading_byte_offset=0,
            stride_byte_offset=0,
            layout=0,
            tma_loads_per_tile=(cfg.d_k // cfg.checkpoint_box_elems),
            tma_granu_elems=cfg.checkpoint_box_elems,
            tma_subtile_stride_elems=cfg.d_v * cfg.checkpoint_box_elems,
        )
    checkpoint_ready_index = PipelineState.start(phase=0)
    sO_tma = SmemTile(
        base=sO_raw,
        elems_per_stage=(cfg.b_t * cfg.d_v),
        stages=cfg.smem_o_stages,
        leading_byte_offset=0,
        stride_byte_offset=0,
        layout=0,
        tma_loads_per_tile=(cfg.d_v // 64),
        tma_granu_elems=64,
        tma_subtile_stride_elems=cfg.b_t * 64,
    )

    # ---- ldmatrix/stmatrix lane decode -----------------------------------------------
    k_inv_row_coord = lane_idx % 8 + (cutlass.Int32(8) if (lane_idx // 16) else cutlass.Int32(0))
    k_inv_col_offset = cutlass.Int32(8) if ((lane_idx // 8) % 2) else cutlass.Int32(0)
    q_decay_row_coord = lane_idx % 8 + (cutlass.Int32(8) if ((lane_idx // 8) % 2) else cutlass.Int32(0))
    q_decay_col_offset = cutlass.Int32(8) if ((lane_idx // 8) // 2) else cutlass.Int32(0)
    a_row_coord = lane_idx & 7
    a_col_coord = cutlass.Int32(0)
    if (lane_idx // 8) & 1:
        a_row_coord = a_row_coord + cutlass.Int32(8)
    if lane_idx // 8 >= 2:
        a_col_coord = cutlass.Int32(8)
    a_idx = a_row_coord * cfg.b_t + swizzle_xor_32b(a_row_coord, a_col_coord)
    k_inv_frag_offsets = [opaque_i32(k_inv_row_coord * 64 + swizzle_xor_128b(k_inv_row_coord, i * 16 + k_inv_col_offset, elem_bytes=2)) for i in range(4)]
    q_decay_frag_offsets = [
        opaque_i32(swizzle_xor_128b(q_decay_row_coord, q_decay_row_coord * 64 + i * 16 + q_decay_col_offset, elem_bytes=2)) for i in range(4)
    ]
    global_chunk_base = cutlass.Int32(0)
    scheduler_state = PipelineState.start(phase=0)
    tile_idx, scheduler_state = scheduler_first_tile(cfg, bars, sScheduler, scheduler_state, bidx, elect_one, rz)
    while tile_idx < total_tiles:
        batch_idx, head_idx, batch_start, batch_end, batch_seqlen, batch_num_chunks, write_start, write_end, compute_start, compute_end = decode_work_item(cfg, tile_idx, mWorkItems, cu_seqlens if cutlass.const_expr(cfg.implicit_piece_heads) else None, cfg.implicit_piece_heads)
        head_o, v_offset = decode_head(cfg, head_idx)
        o_slot = batch_idx * cutlass.Int32(TENSOR_MAP_QWORDS)
        token_origin = cutlass.Int32(0)
        if cutlass.const_expr(cfg.sequence_tensormap):
            o_slot = cutlass.Int32(0)
            token_origin = batch_start - cutlass.Int32(cu_seqlens[0])
        desc_o_slot = (desc_o_base + o_slot).tospace(cutlass.AddressSpace.generic)
        if cutlass.const_expr(cfg.enable_checkpoints):
            desc_checkpoint_slot = (desc_checkpoint_base + o_slot).tospace(cutlass.AddressSpace.generic)
            checkpoint_chunks = checkpoint_every_n_tokens // cutlass.Int32(cfg.b_t)
            checkpoint_quotient = (compute_start + cutlass.Int32(1)) // checkpoint_chunks
            checkpoint_remainder = (compute_start + cutlass.Int32(1)) % checkpoint_chunks
            if elect_one:
                tma_tensormap_acquire(desc_checkpoint_slot)
        if elect_one:
            tma_tensormap_acquire(desc_o_slot)
        num_tile_chunks = write_end - compute_start
        has_pending_o = cutlass.Int32(0)
        pending_o_stage = cutlass.Int32(0)
        if cutlass.const_expr(cfg.enable_checkpoints and not cfg.checkpoint_after_block):
            if num_tile_chunks > 0 and write_start == 0:
                checkpoint_stage = checkpoint_ready_index.idx
                bars.mb_checkpoint_tmastg_ready[checkpoint_stage].wait(checkpoint_ready_index.phase)
                checkpoint_ready_index = advance(checkpoint_ready_index, cfg.smem_checkpoint_stages)
                checkpoint_slice = tma_slice_runtime_desc(desc_checkpoint_slot, cutlass.Int32(0), v_offset, cutlass.Int32(0), head_o)
                tma_store_tile(sCheckpoint_tma[checkpoint_stage], checkpoint_slice, acquire=False)
                tma_store_commit()
                tma_store_wait(0)
                if nvvm.elect_sync():
                    bars.mb_checkpoint_tmastg_done[checkpoint_stage].arrive()
        for local_chunk in cutlass.range(num_tile_chunks, unroll=1):
            chunk_idx = compute_start + local_chunk
            global_chunk = global_chunk_base + local_chunk
            chunk_count = cutlass.Uint32(global_chunk)
            decay_stage = cutlass.Int32(chunk_count % cfg.smem_decay_stages)
            intermediate_stage = cutlass.Int32(chunk_count % cfg.smem_intermediate_stages)
            sK_inv_ptr = sK_inv_raw.data_ptr() + decay_stage * (cfg.b_t * cfg.d_k)
            sQ_decay_ptr = sQ_decay_raw.data_ptr() + decay_stage * (cfg.d_k * cfg.b_t * cutlass.const_expr(2 if cfg.joint_state_projection else 1)) + cutlass.const_expr(cfg.b_t * 64 if cfg.joint_state_projection else 0)
            sIntermediate_ptr = sIntermediate_raw.data_ptr() + intermediate_stage * (2 * cfg.b_t * cfg.b_t)

            bars.mb_qk_scale_ready[cutlass.Int32(chunk_count % cfg.qk_scale_ready_stages)].wait(cutlass.Int32((chunk_count // cfg.qk_scale_ready_stages) % 2))
            steep_tile_ptr = sSteepTile.data_ptr() + decay_stage * cfg.cg0_warps_per_group
            steep_tile = steep_tile_mask(cfg, steep_tile_ptr)

            # ---- A = Q decay @ K inv^T -----------------------------------------------
            a_acc = cutlass.Array(cutlass.Float32, 8, alignment=16)
            for accum_idx in cutlass.range_constexpr(8):
                a_acc[accum_idx] = cutlass.Float32(0.0)

            for i in cutlass.range_constexpr((cfg.d_k // 16)):
                k_inv_frag = nvvm.ldmatrix(sK_inv_ptr + k_inv_frag_offsets[i % 4] + (i // 4) * (cfg.b_t * 64), 4, nvvm.MMALayout.ROW)
                q_decay_frag = nvvm.ldmatrix(sQ_decay_ptr + q_decay_frag_offsets[i % 4] + (i // 4) * (cfg.b_t * 64 * cutlass.const_expr(2 if cfg.joint_state_projection else 1)), 4, nvvm.MMALayout.ROW)

                mma_step(
                    a_acc,
                    (q_decay_frag[0], q_decay_frag[1], q_decay_frag[2], q_decay_frag[3]),
                    (k_inv_frag[0], k_inv_frag[1], k_inv_frag[2], k_inv_frag[3]),
                    k_step=0,
                    M=16,
                    N=16,
                    ab_dtype=cfg.io_dtype,
                )

            # ---- steep key channels: exact A entries (common/steep_decay.py) -------
            if steep_tile != 0:
                add_steep_corrections(cfg, a_acc, sSteepCorr.data_ptr() + decay_stage * (2 * cfg.b_t * cfg.b_t) + cfg.b_t * cfg.b_t, lane_idx)

            for accum_idx in cutlass.range_constexpr(8):
                row_coord = lane_idx // 4
                if cutlass.const_expr(accum_idx % 4 >= 2):
                    row_coord = row_coord + cutlass.Int32(8)
                col_coord = (accum_idx // 4) * 8 + 2 * (lane_idx % 4)
                if cutlass.const_expr(accum_idx % 2 == 1):
                    col_coord = col_coord + cutlass.Int32(1)
                a_acc[accum_idx] = a_acc[accum_idx] if row_coord >= col_coord else cutlass.Float32(0.0)

            bars.mb_intermediate_done[intermediate_stage].wait(cutlass.Int32(((chunk_count // cfg.smem_intermediate_stages) + 1) % 2))
            nvvm.stmatrix(
                sIntermediate_ptr + a_idx,
                [
                    fp32_to_fp16(a_acc[0], a_acc[1], dtype=cfg.io_dtype),
                    fp32_to_fp16(a_acc[2], a_acc[3], dtype=cfg.io_dtype),
                    fp32_to_fp16(a_acc[4], a_acc[5], dtype=cfg.io_dtype),
                    fp32_to_fp16(a_acc[6], a_acc[7], dtype=cfg.io_dtype),
                ],
                nvvm.MMALayout.ROW,
                shape=nvvm.StoreShape.M8N8,
            )
            nvvm.fence_proxy("async.shared", space="cta")
            bars.mb_a_ready[intermediate_stage].arrive()
            bars.mb_decay_register_mma_done[decay_stage].arrive()

            # ---- checkpoint + O store: checkpoint first ------------------------------
            if local_chunk > 0:
                output_chunk = chunk_idx - cutlass.Int32(1)
                output_chunk_start = output_chunk * cfg.b_t + token_origin
                o_stage = cutlass.Int32((chunk_count - cutlass.Uint32(1)) % cfg.smem_o_stages)
                did_checkpoint = cutlass.Int32(0)
                checkpoint_stage = cutlass.Int32(0)
                if cutlass.const_expr(cfg.enable_checkpoints):
                    # ---- checkpoint store --------------------------------------------
                    do_checkpoint = checkpoint_remainder == 0
                    if cutlass.const_expr(cfg.checkpoint_after_block):
                        do_checkpoint = do_checkpoint and chunk_idx > write_start
                    else:
                        do_checkpoint = do_checkpoint and chunk_idx >= write_start
                    checkpoint_stage = checkpoint_ready_index.idx
                    if do_checkpoint:
                        checkpoint_entry = checkpoint_quotient
                        if cutlass.const_expr(cfg.checkpoint_after_block):
                            checkpoint_entry = checkpoint_quotient - cutlass.Int32(1)
                        bars.mb_checkpoint_tmastg_ready[checkpoint_ready_index.idx].wait(checkpoint_ready_index.phase)
                        checkpoint_ready_index = advance(checkpoint_ready_index, cfg.smem_checkpoint_stages)
                        checkpoint_slice = tma_slice_runtime_desc(desc_checkpoint_slot, cutlass.Int32(0), v_offset, checkpoint_entry, head_o)
                        tma_store_tile(sCheckpoint_tma[checkpoint_stage], checkpoint_slice, acquire=False)
                        tma_store_commit()
                        did_checkpoint = cutlass.Int32(1)
                    checkpoint_remainder = checkpoint_remainder + cutlass.Int32(1)
                    if checkpoint_remainder == checkpoint_chunks:
                        checkpoint_remainder = cutlass.Int32(0)
                        checkpoint_quotient = checkpoint_quotient + cutlass.Int32(1)
                bars.mb_o_tmastg_ready[o_stage].wait(cutlass.Int32(((chunk_count - cutlass.Uint32(1)) // cfg.smem_o_stages) % 2))
                o_slice = tma_slice_runtime_desc(desc_o_slot, v_offset, head_o, output_chunk_start)
                did_o = cutlass.Int32(0)
                if output_chunk >= write_start:
                    tma_store_tile(sO_tma[o_stage], o_slice, acquire=False)
                    tma_store_commit()
                    did_o = cutlass.Int32(1)
                if cutlass.const_expr(cfg.enable_checkpoints):
                    if did_checkpoint == 1 and did_o == 1:
                        tma_store_wait(1)
                        if nvvm.elect_sync():
                            bars.mb_checkpoint_tmastg_done[checkpoint_stage].arrive()
                        tma_store_wait(0)
                        if nvvm.elect_sync():
                            bars.mb_o_tmastg_done[o_stage].arrive()
                    if did_checkpoint == 1 and did_o == 0:
                        tma_store_wait(0)
                        if nvvm.elect_sync():
                            bars.mb_checkpoint_tmastg_done[checkpoint_stage].arrive()
                            bars.mb_o_tmastg_done[o_stage].arrive()
                    if did_checkpoint == 0:
                        if did_o == 1:
                            tma_store_wait(0)
                        if nvvm.elect_sync():
                            bars.mb_o_tmastg_done[o_stage].arrive()
                else:
                    if did_o == 1:
                        if has_pending_o == 1:
                            tma_store_wait(1)
                            if nvvm.elect_sync():
                                bars.mb_o_tmastg_done[pending_o_stage].arrive()
                        pending_o_stage = o_stage
                        has_pending_o = cutlass.Int32(1)
                    else:
                        if nvvm.elect_sync():
                            bars.mb_o_tmastg_done[o_stage].arrive()

        # ---- last computed chunk store -----------------------------------------------
        if num_tile_chunks > 0:
            output_chunk = write_end - cutlass.Int32(1)
            last_global_chunk = global_chunk_base + num_tile_chunks - cutlass.Int32(1)
            output_chunk_start = output_chunk * cfg.b_t + token_origin
            o_stage = last_global_chunk % cfg.smem_o_stages
            bars.mb_o_tmastg_ready[o_stage].wait((last_global_chunk // cfg.smem_o_stages) % 2)
            o_slice = tma_slice_runtime_desc(desc_o_slot, v_offset, head_o, output_chunk_start)
            tma_store_tile(sO_tma[o_stage], o_slice, acquire=False)
            tma_store_commit()
            tma_store_wait(0)
            if nvvm.elect_sync():
                if cutlass.const_expr(not cfg.enable_checkpoints):
                    if has_pending_o == 1:
                        bars.mb_o_tmastg_done[pending_o_stage].arrive()
                bars.mb_o_tmastg_done[o_stage].arrive()
            if cutlass.const_expr(cfg.enable_checkpoints and cfg.checkpoint_after_block):
                if (write_end % checkpoint_chunks == 0) and (write_end * cutlass.Int32(cfg.b_t) <= batch_seqlen):
                    checkpoint_stage = checkpoint_ready_index.idx
                    bars.mb_checkpoint_tmastg_ready[checkpoint_stage].wait(checkpoint_ready_index.phase)
                    checkpoint_ready_index = advance(checkpoint_ready_index, cfg.smem_checkpoint_stages)
                    checkpoint_slice = tma_slice_runtime_desc(
                        desc_checkpoint_slot, cutlass.Int32(0), v_offset, write_end // checkpoint_chunks - cutlass.Int32(1), head_o
                    )
                    tma_store_tile(sCheckpoint_tma[checkpoint_stage], checkpoint_slice, acquire=False)
                    tma_store_commit()
                    tma_store_wait(0)
                    if nvvm.elect_sync():
                        bars.mb_checkpoint_tmastg_done[checkpoint_stage].arrive()
        global_chunk_base += num_tile_chunks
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
    sK_decay_raw,
    sSteepTile,
    sSteepCorr,
    bars,
    rz,
) -> None:
    """Register-MMA warp role (warp 12). Persistent scheduler loop computing the
    blockwise T_inv by register MMA."""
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
    global_chunk_base = cutlass.Int32(0)
    scheduler_state = PipelineState.start(phase=0)
    tile_idx, scheduler_state = scheduler_first_tile(cfg, bars, sScheduler, scheduler_state, bidx, elect_one, rz)
    while tile_idx < total_tiles:
        batch_idx, head_idx, batch_start, batch_end, batch_seqlen, batch_num_chunks, write_start, write_end, compute_start, compute_end = decode_work_item(cfg, tile_idx, mWorkItems, cu_seqlens if cutlass.const_expr(cfg.implicit_piece_heads) else None, cfg.implicit_piece_heads)
        num_tile_chunks = write_end - compute_start
        for local_chunk in cutlass.range(num_tile_chunks, unroll=1):
            global_chunk = global_chunk_base + local_chunk
            chunk_count = cutlass.Uint32(global_chunk)
            decay_stage = cutlass.Int32(chunk_count % cfg.smem_decay_stages)
            intermediate_stage = cutlass.Int32(chunk_count % cfg.smem_intermediate_stages)
            sK_inv_ptr = sK_inv_raw.data_ptr() + decay_stage * (cfg.b_t * cfg.d_k)
            sK_decay_ptr = sK_decay_raw.data_ptr() + decay_stage * (cfg.d_k * cfg.b_t * cutlass.const_expr(2 if cfg.joint_state_projection else 1))
            sIntermediate_ptr = sIntermediate_raw.data_ptr() + intermediate_stage * (2 * cfg.b_t * cfg.b_t)

            bars.mb_k_decay_inv_cg0_ready[decay_stage].wait(cutlass.Int32((chunk_count // cfg.smem_decay_stages) % 2))
            steep_tile_ptr = sSteepTile.data_ptr() + decay_stage * cfg.cg0_warps_per_group
            steep_tile = steep_tile_mask(cfg, steep_tile_ptr)

            # ---- KK = K decay @ K inv^T ----------------------------------------------
            kk_acc = cutlass.Array(cutlass.Float32, 8, alignment=16)
            for accum_idx in cutlass.range_constexpr(8):
                kk_acc[accum_idx] = cutlass.Float32(0.0)

            for i in cutlass.range_constexpr((cfg.d_k // 16)):
                k_inv_frag = nvvm.ldmatrix(sK_inv_ptr + k_inv_frag_offsets[i % 4] + (i // 4) * (cfg.b_t * 64), 4, nvvm.MMALayout.ROW)
                k_decay_frag = nvvm.ldmatrix(sK_decay_ptr + k_decay_frag_offsets[i % 4] + (i // 4) * (cfg.b_t * 64 * cutlass.const_expr(2 if cfg.joint_state_projection else 1)), 4, nvvm.MMALayout.ROW)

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

            # ---- L = tril(KK, -1) ----------------------------------------------------
            row_lo = lane_idx // 4
            row_hi = row_lo + cutlass.Int32(8)
            l_regs = cutlass.Array(cutlass.Float32, 8, alignment=16)
            for accum_idx in cutlass.range_constexpr(8):
                row_coord = row_lo
                if cutlass.const_expr(accum_idx % 4 >= 2):
                    row_coord = row_hi
                col_coord = (accum_idx // 4) * 8 + 2 * (lane_idx % 4)
                if cutlass.const_expr(accum_idx % 2 == 1):
                    col_coord = col_coord + cutlass.Int32(1)
                l_regs[accum_idx] = kk_acc[accum_idx] if row_coord > col_coord else cutlass.Float32(0.0)

            # ---- T_inv = (I + L)^-1 --------------------------------------------------
            tinv_acc = cutlass.Array(cutlass.Float32, 8, alignment=16)
            invert_unit_lower_16x16_fragments(cfg, l_regs, tinv_acc, lane_idx)

            bars.mb_intermediate_done[intermediate_stage].wait(cutlass.Int32(((chunk_count // cfg.smem_intermediate_stages) + 1) % 2))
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
            bars.mb_decay_register_mma_done[decay_stage].arrive()
        global_chunk_base += num_tile_chunks
        tile_idx, scheduler_state = scheduler_next_tile(cfg, bars, sScheduler, scheduler_state, elect_one, rz)


@cute.jit
def project_query_from_packed_state(cfg, bars, decay_stage, qk_scale_index, q_state_acc_stage,
                                   o_acc_free, have_state, projection, input_ptr,
                                   operand, accumulator, segment_a, segment_b, elect_one):
    # ---- q state = state(T) @ Q decay^T --------------------------------------
    bars.mb_qk_scale_ready[qk_scale_index.idx].wait(qk_scale_index.phase)
    bars.mb_o_acc_done[q_state_acc_stage].wait(o_acc_free.phase)
    o_acc_free = advance(o_acc_free, cfg.tmem_q_state_acc_stages)
    if have_state:
        for s in cutlass.range_constexpr(projection.num_subtiles_B):
            for k in cutlass.range_constexpr(projection.sps_B):
                mma_ts_step(
                    projection,
                    input_ptr.subview(s * segment_a),
                    operand + s * segment_b,
                    accumulator,
                    k,
                    cutlass.Boolean(s + k > 0),
                    issue_mma=elect_one,
                )

    if elect_one:
        bars.mb_decay_tcgen05_done[decay_stage].arrive(cta_group=1)

    return o_acc_free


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
    sQ_decay,
    bars,
    rz,
) -> None:
    """tcgen05-MMA warp role (warp 13). Persistent scheduler loop issuing
    every tcgen05 GEMM."""
    elect_one = nvvm.elect_sync()
    nvvm.setmaxregister(cfg.num_regs_other, nvvm.SetMaxRegisterAction.DECREASE)
    nvvm.tcgen05_alloc(sTmem_base, cutlass.Int32(512), group=nvvm.CTAGroup.CTA_1)
    nvvm.barrier_cta_sync(cfg.tmem_lifecycle_barrier_id, thread_count=cfg.tmem_user_threads)
    tmem_base = sTmem_base.load()
    u_acc_ptr = nvvm.make_tmem_ptr(tmem_base + cfg.tmem_u_acc_offset, cutlass.Float32)
    y_input_ptr = nvvm.make_tmem_ptr(tmem_base + cfg.tmem_y_input_offset, cutlass.Int8)
    u_input_ptr = nvvm.make_tmem_ptr(tmem_base + cfg.tmem_u_input_offset, cutlass.Int8)
    state_dst_cg0_ptr = nvvm.make_tmem_ptr(tmem_base + cfg.tmem_state_acc_offset, cutlass.Float32)
    state_update_n = cutlass.const_expr(cfg.d_k // 2 if cfg.d_k // 2 >= 64 else cfg.d_k)
    state_update_split = cutlass.const_expr(state_update_n < cfg.d_k)
    k_restore_right_bytes = cutlass.const_expr(cfg.b_t * 128)
    state_dst_cg1_ptr = nvvm.make_tmem_ptr(tmem_base + cfg.tmem_state_acc_offset + state_update_n, cutlass.Float32)
    state_input_cg1_index = PipelineState.start(phase=0)
    state_input_cg0_index = PipelineState.start(phase=0)
    y_input_index = PipelineState.start(phase=0)
    u_input_index = PipelineState.start(phase=0)
    qk_scale_index = PipelineState.start(phase=0)
    k_decay_ready = PipelineState.start(phase=0)
    intermediate_ready = PipelineState.start(phase=0)
    o_acc_free = PipelineState.start(phase=1)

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
    projection_cols = cutlass.const_expr(cfg.b_t * (2 if cfg.joint_state_projection else 1))
    projection_desc = instruction_descriptor_acc
    if cutlass.const_expr(cfg.joint_state_projection):
        projection_desc = nvvm.Tcgen05InstrDesc.build(
            c_dtype=cutlass.Float32, a_dtype=cfg.io_dtype, b_dtype=cfg.io_dtype,
            n_dim=projection_cols, m_dim=cfg.d_v, b_major=0,
        )
    bmm_state_k_decay_desc = MmaDesc(
        M=cfg.d_v,
        N=projection_cols,
        K=cfg.d_k,
        bpe_a=bytes_per_element,
        bpe_b=bytes_per_element,
        tile_k_hw=16,
        btranspose=False,
        cta_group=1,
        idesc=projection_desc,
        kind=nvvm.Tcgen05MMAKind.F16,
    )
    bmm_state_q_decay_desc = bmm_state_k_decay_desc
    bmm_u_a_desc = MmaDesc(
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
    bmm_y_t_inv_desc = bmm_u_a_desc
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
    global_chunk_base = cutlass.Int32(0)
    scheduler_state = PipelineState.start(phase=0)
    tile_idx, scheduler_state = scheduler_first_tile(cfg, bars, sScheduler, scheduler_state, bidx, elect_one, rz)
    while tile_idx < total_tiles:
        batch_idx, head_idx, batch_start, batch_end, batch_seqlen, batch_num_chunks, write_start, write_end, compute_start, compute_end = decode_work_item(cfg, tile_idx, mWorkItems, cu_seqlens if cutlass.const_expr(cfg.implicit_piece_heads) else None, cfg.implicit_piece_heads)
        num_tile_chunks = write_end - compute_start
        if cutlass.const_expr(cfg.use_initial_state):
            seed_state = cutlass.Boolean(True) if cutlass.const_expr(cfg.level_plan) else compute_start == 0
        terminal_start = cutlass.max(0, num_tile_chunks - 1)
        for phase in cutlass.range_constexpr(2 if cfg.joint_state_projection else 1):
            first_chunk = cutlass.Int32(0) if cutlass.const_expr(phase == 0) else terminal_start
            limit = terminal_start if cutlass.const_expr(cfg.joint_state_projection and phase == 0) else num_tile_chunks
            for local_chunk in cutlass.range(first_chunk, limit, unroll=1):
                global_chunk = global_chunk_base + local_chunk
                packed_slot = (global_chunk % cfg.state_input_stages) * (cfg.d_k // 2)
                state_input_ptr = nvvm.make_tmem_ptr(tmem_base + cfg.tmem_state_input_offset + packed_slot, cutlass.Int8)
                if cutlass.const_expr(cfg.use_initial_state):
                    have_state = local_chunk > 0 or seed_state
                else:
                    have_state = local_chunk > 0
                q_state_acc_stage = o_acc_free.idx
                decay_stage = k_decay_ready.idx
                intermediate_stage = intermediate_ready.idx
                sK_decay_stage = sK_decay[decay_stage]
                sQ_decay_stage = sQ_decay[decay_stage]
                sK_restore_stage = sK_restore_trans[decay_stage]
                sIntermediate_stage = sIntermediate[intermediate_stage]
                desc_k_decay = desc_opaque(sK_decay_stage.desc())
                desc_q_decay = desc_opaque(sQ_decay_stage.desc())
                desc_k_restore = desc_opaque(sK_restore_stage.desc())
                if cutlass.const_expr(state_update_split):
                    desc_k_restore_right = desc_k_restore.advance_start_address(k_restore_right_bytes)
                desc_t_inv = desc_opaque(sIntermediate_stage.shifted((cfg.b_t * cfg.b_t)).desc())
                desc_a = desc_opaque(sIntermediate_stage.desc())
                q_state_acc_ptr = nvvm.make_tmem_ptr(tmem_base + cfg.tmem_q_state_acc_offset + q_state_acc_stage * projection_cols, cutlass.Float32)
                k_state_col = cfg.tmem_state_k_acc_offset
                if cutlass.const_expr(cfg.joint_state_projection):
                    k_state_col = k_state_col + q_state_acc_stage * projection_cols
                    bars.mb_qk_scale_ready[qk_scale_index.idx].wait(qk_scale_index.phase)
                    bars.mb_o_acc_done[q_state_acc_stage].wait(o_acc_free.phase)
                    o_acc_free = advance(o_acc_free, cfg.tmem_q_state_acc_stages)
                state_k_acc_ptr = nvvm.make_tmem_ptr(tmem_base + k_state_col, cutlass.Float32)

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

                if cutlass.const_expr(cfg.joint_state_projection):
                    if elect_one:
                        bars.mb_decay_tcgen05_done[decay_stage].arrive(cta_group=1)
                elif cutlass.const_expr(not cfg.defer_query):
                    o_acc_free = project_query_from_packed_state(
                        cfg, bars, decay_stage, qk_scale_index, q_state_acc_stage, o_acc_free, have_state,
                        bmm_state_q_decay_desc, state_input_ptr, desc_q_decay, q_state_acc_ptr,
                        STATE_A_SEG, STATE_B_SEG, elect_one,
                    )

                # ---- u acc = Y(T) @ T^-1 -------------------------------------------------
                bars.mb_t_inv_ready[intermediate_stage].wait(intermediate_ready.phase)
                bars.mb_y_input_ready.wait(y_input_index.phase)
                y_input_index = advance(y_input_index, 1)
                mma_ts_step(bmm_y_t_inv_desc, y_input_ptr, desc_t_inv, u_acc_ptr, 0, cutlass.Boolean(False), issue_mma=elect_one)
                if elect_one:
                    bars.mb_u_acc_ready.arrive(cta_group=1)

                # ---- final state += U(T) @ K restore, left then right key half -----------
                bars.mb_u_input_ready.wait(u_input_index.phase)
                u_input_index = advance(u_input_index, 1)
                if cutlass.const_expr(phase == 0):
                    mma_ts_step(bmm_u_k_restore_desc, u_input_ptr, desc_k_restore, state_dst_cg0_ptr, 0, have_state, issue_mma=elect_one)
                    if elect_one:
                        bars.mb_state_acc_cg0_done[decay_stage].arrive(cta_group=1)
                    if cutlass.const_expr(state_update_split):
                        mma_ts_step(bmm_u_k_restore_desc, u_input_ptr, desc_k_restore_right, state_dst_cg1_ptr, 0, have_state, issue_mma=elect_one)
                    if elect_one:
                        bars.mb_k_restore_acc_done[decay_stage].arrive(cta_group=1)

                if cutlass.const_expr(cfg.defer_query and not cfg.joint_state_projection):
                    o_acc_free = project_query_from_packed_state(
                        cfg, bars, decay_stage, qk_scale_index, q_state_acc_stage, o_acc_free, have_state,
                        bmm_state_q_decay_desc, state_input_ptr, desc_q_decay, q_state_acc_ptr,
                        STATE_A_SEG, STATE_B_SEG, elect_one,
                    )

                # ---- O += U(T) @ A -------------------------------------------------------
                bars.mb_a_ready[intermediate_stage].wait(intermediate_ready.phase)
                intermediate_ready = advance(intermediate_ready, cfg.smem_intermediate_stages)
                mma_ts_step(bmm_u_a_desc, u_input_ptr, desc_a, q_state_acc_ptr, 0, have_state, issue_mma=elect_one)
                if elect_one:
                    bars.mb_o_acc_ready.arrive(cta_group=1)
                    bars.mb_intermediate_done[intermediate_stage].arrive(cta_group=1)
                qk_scale_index = advance(qk_scale_index, cfg.qk_scale_ready_stages)

        global_chunk_base += num_tile_chunks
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
    sBeta_raw,
    sGate_raw,
    sK_raw,
    sQ_raw,
    sV_raw,
    sW_raw,
    desc_q_base,
    desc_k_base,
    desc_v_base,
    desc_gate_base,
    desc_beta_base,
    desc_w_base,
    bars,
    q_ratio,
    k_ratio,
    v_ratio,
    mLevelOrder=None,
) -> None:
    """TMA-LDG warp role (warp 14). Persistent scheduler loop issuing the
    per-chunk Q/K/V/Beta/W/Gate G->S loads."""
    nvvm.setmaxregister(cfg.num_regs_other, nvvm.SetMaxRegisterAction.DECREASE)

    raw_index = PipelineState.start(phase=1)
    raw_bar_index = PipelineState.start(phase=0)
    scheduler_state = PipelineState.start(phase=1)

    elect_one = nvvm.elect_sync()
    tma_issuer = elect_one if cutlass.const_expr(cfg.defer_query) else None
    sQ_tma = SmemTile(
        base=sQ_raw,
        elems_per_stage=(cfg.d_k * cfg.b_t),
        stages=cfg.smem_raw_stages,
        leading_byte_offset=0,
        stride_byte_offset=0,
        layout=0,
        tma_loads_per_tile=(cfg.d_k // 64),
        tma_granu_elems=64,
        tma_subtile_stride_elems=(cfg.b_t * 64),
    )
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
    sBeta_tma = SmemTile(
        base=sBeta_raw,
        elems_per_stage=(cfg.d_k * cfg.b_t),
        stages=cfg.smem_raw_stages,
        leading_byte_offset=0,
        stride_byte_offset=0,
        layout=0,
        tma_loads_per_tile=(cfg.d_k // 64),
        tma_granu_elems=64,
        tma_subtile_stride_elems=(cfg.b_t * 64),
    )
    sW_tma = SmemTile(
        base=sW_raw,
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
    tile_idx, scheduler_state = scheduler_publish_first(cfg, bars, sScheduler, mScheduler, scheduler_state, bidx, num_ctas, elect_one, total_tiles, mLevelOrder)
    while tile_idx < total_tiles:
        batch_idx, head_idx, batch_start, batch_end, batch_seqlen, batch_num_chunks, write_start, write_end, compute_start, compute_end = decode_work_item(cfg, tile_idx, mWorkItems, cu_seqlens if cutlass.const_expr(cfg.implicit_piece_heads) else None, cfg.implicit_piece_heads)
        head_o, v_offset = decode_head(cfg, head_idx)
        head_q = head_idx // q_ratio
        head_k = head_idx // k_ratio
        head_v = head_idx // v_ratio
        slot = batch_idx * cutlass.Int32(TENSOR_MAP_QWORDS)
        token_origin = cutlass.Int32(0)
        if cutlass.const_expr(cfg.sequence_tensormap):
            slot = cutlass.Int32(0)
            token_origin = batch_start - cutlass.Int32(cu_seqlens[0])
        desc_q_slot = (desc_q_base + slot).tospace(cutlass.AddressSpace.generic)
        desc_k_slot = (desc_k_base + slot).tospace(cutlass.AddressSpace.generic)
        desc_v_slot = (desc_v_base + slot).tospace(cutlass.AddressSpace.generic)
        desc_gate_slot = (desc_gate_base + slot).tospace(cutlass.AddressSpace.generic)
        desc_beta_slot = (desc_beta_base + slot).tospace(cutlass.AddressSpace.generic)
        desc_w_slot = (desc_w_base + slot).tospace(cutlass.AddressSpace.generic)
        if elect_one:
            tma_tensormap_acquire(desc_q_slot)
            tma_tensormap_acquire(desc_k_slot)
            tma_tensormap_acquire(desc_v_slot)
            tma_tensormap_acquire(desc_gate_slot)
            tma_tensormap_acquire(desc_beta_slot)
            tma_tensormap_acquire(desc_w_slot)
        for chunk_idx in cutlass.range(compute_start, write_end, 1, unroll=1):
            chunk_start = chunk_idx * cfg.b_t + token_origin

            # ---- Q / K / V / Beta / W / Gate loads: one transaction barrier per stage -
            bars.mb_raw_done[raw_index.idx].wait(raw_index.phase)
            if elect_one:
                bars.mb_raw_ready[raw_bar_index.idx].arrive(
                    n_bytes=cfg.tma_q_bytes + cfg.tma_k_bytes + cfg.tma_v_bytes + cfg.tma_beta_bytes + cfg.tma_w_bytes + cfg.tma_gate_bytes
                )
            raw_ready_ptr = bars.mb_raw_ready[raw_bar_index.idx].smem_ptr
            q_slice = tma_slice_runtime_desc(desc_q_slot, cutlass.Int32(0), head_q, chunk_start)
            tma_load_tile(sQ_tma[raw_index.idx], q_slice, raw_ready_ptr, acquire=False, issuer=tma_issuer)
            k_slice = tma_slice_runtime_desc(desc_k_slot, cutlass.Int32(0), head_k, chunk_start)
            tma_load_tile(sK_tma[raw_index.idx], k_slice, raw_ready_ptr, acquire=False, issuer=tma_issuer)
            v_slice = tma_slice_runtime_desc(desc_v_slot, v_offset, head_v, chunk_start)
            tma_load_tile(sV_tma[raw_index.idx], v_slice, raw_ready_ptr, acquire=False, issuer=tma_issuer)
            beta_slice = tma_slice_runtime_desc(desc_beta_slot, cutlass.Int32(0), head_o, chunk_start)
            tma_load_tile(sBeta_tma[raw_index.idx], beta_slice, raw_ready_ptr, acquire=False, issuer=tma_issuer)
            w_slice = tma_slice_runtime_desc(desc_w_slot, v_offset, head_o, chunk_start)
            tma_load_tile(sW_tma[raw_index.idx], w_slice, raw_ready_ptr, acquire=False, issuer=tma_issuer)
            gate_slice = tma_slice_runtime_desc(desc_gate_slot, cutlass.Int32(0), head_o, chunk_start)
            tma_load_tile(sGate_tma[raw_index.idx], gate_slice, raw_ready_ptr, acquire=False, issuer=tma_issuer)

            raw_index = advance(raw_index, cfg.smem_raw_stages)
            raw_bar_index = advance(raw_bar_index, cfg.smem_raw_bar_stages)
        tile_idx, scheduler_state = scheduler_publish_next(cfg, bars, sScheduler, mScheduler, scheduler_state, num_ctas, elect_one, total_tiles, mLevelOrder)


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
    mQ,
    mA_log,
    mDt_bias,
    sK_inv_raw,
    sBeta_raw,
    sGate_exchange_raw,
    sGate_load_ptr,
    sK_raw,
    sQ_raw,
    sK_decay_raw,
    sK_restore_raw,
    sQ_decay_raw,
    sCheckpoint_raw,
    sSteepScan,
    sSteepLast,
    sSteepNorm,
    sSteepTile,
    sSteepCorr,
    mSteepSlot,
    sTmem_base,
    checkpoint_every_n_tokens,
    bars,
    rz,
) -> None:
    """CG0 warp role (warps 0-7, two ping-pong groups). Gate prefix scan and
    the decay/restore operand materialization."""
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
    packed_col_base = tmem_col + cfg.tmem_state_input_offset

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
    cg0_a_log_exp = opaque_f32_zero() + cutlass.Float32(1.0)
    cg0_dt_bias_value = opaque_f32_zero()
    if cutlass.const_expr(cfg.enable_checkpoints):
        checkpoint_chunks = checkpoint_every_n_tokens // cutlass.Int32(cfg.b_t)
        checkpoint_row_base = cutlass.Int32(0)
        sCheckpoint_ptr = sCheckpoint_raw.data_ptr()
        if cutlass.const_expr(cfg.d_v == 128):
            checkpoint_row_dim = cg0_local_warp * cfg.threads_per_warp + lane_idx
            checkpoint_row_valid = cutlass.Boolean(True)
        else:
            checkpoint_row_dim = cg0_local_warp * 16 + lane_idx // 4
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
    if cutlass.const_expr(cfg.d_v != 128):
        pack_col = opaque_i32(2 * (lane_idx % 4))
        pack_col_x = opaque_i32(2 * (lane_idx % 4) ^ 4)
    global_chunk_base = cutlass.Int32(0)
    tile_idx, scheduler_state = scheduler_first_tile(cfg, bars, sScheduler, scheduler_state, bidx, elect_one, rz)
    opaque_one = opaque_f32_zero() + cutlass.Float32(1.0)
    while tile_idx < total_tiles:
        batch_idx, head_idx, batch_start, batch_end, batch_seqlen, batch_num_chunks, write_start, write_end, compute_start, compute_end = decode_work_item(cfg, tile_idx, mWorkItems, cu_seqlens if cutlass.const_expr(cfg.implicit_piece_heads) else None, cfg.implicit_piece_heads)
        head_o, v_offset = decode_head(cfg, head_idx)
        num_tile_chunks = write_end - compute_start
        if cutlass.const_expr(cfg.enable_checkpoints):
            checkpoint_lo = compute_start + cutlass.Int32(1)
            if cutlass.const_expr(cfg.checkpoint_after_block):
                checkpoint_lo = write_start + cutlass.Int32(1) if write_start + cutlass.Int32(1) > checkpoint_lo else checkpoint_lo
                checkpoint_seed_rows = cutlass.Int32(0)
            else:
                checkpoint_lo = write_start if write_start > checkpoint_lo else checkpoint_lo
                checkpoint_seed_rows = cutlass.Int32(1) if write_start == 0 else cutlass.Int32(0)
            checkpoint_lo_quotient = (checkpoint_lo - cutlass.Int32(1)) // checkpoint_chunks
        if cutlass.const_expr(cfg.safe_gate and (mA_log is not None or mDt_bias is not None)):
            if num_tile_chunks > 0:
                if cutlass.const_expr(mA_log is not None):
                    cg0_a_log_exp = cute.math.exp2(mA_log[head_o].to(cutlass.Float32) * LOG2_E, fastmath=True)
                if cutlass.const_expr(mDt_bias is not None):
                    cg0_dt_bias_value = mDt_bias[head_o, channel_dim].to(cutlass.Float32)
        nvvm.barrier_cta_sync(cfg.cg0_tile_entry_barrier_id, thread_count=cfg.cg0_group_count * cfg.cg0_threads_per_group)
        for local_chunk in cutlass.range(cg0_group_id, num_tile_chunks, cfg.cg0_group_count, unroll=1):
            chunk_idx = compute_start + local_chunk
            global_chunk = global_chunk_base + local_chunk
            packed_col_id = packed_col_base + (global_chunk % cfg.state_input_stages) * (cfg.d_k // 2)
            chunk_count = cutlass.Uint32(global_chunk)
            chunk_start = chunk_idx * cfg.b_t
            decay_stage = cutlass.Int32(chunk_count % cfg.smem_decay_stages)
            raw_stage = cutlass.Int32(chunk_count % cfg.smem_raw_stages)
            raw_bar_stage = cutlass.Int32(chunk_count % cfg.smem_raw_bar_stages)
            raw_bar_parity = cutlass.Int32((chunk_count // cfg.smem_raw_bar_stages) % 2)
            qk_scale_ready_stage = cutlass.Int32(chunk_count % cfg.qk_scale_ready_stages)
            decay_free_parity = cutlass.Int32(((chunk_count // cfg.smem_decay_stages) + 1) % 2)
            exchange_stage = cutlass.Int32(chunk_count % cfg.gate_exchange_stages)
            sQ_ptr = sQ_raw.data_ptr() + raw_stage * (cfg.d_k * cfg.b_t)
            sK_ptr = sK_raw.data_ptr() + raw_stage * (cfg.d_k * cfg.b_t)
            sGate_ptr = sGate_load_ptr + raw_stage * cfg.gate_stage_elems
            sGate_exchange_ptr = sGate_exchange_raw.data_ptr() + exchange_stage * (cfg.d_k * cfg.b_t)
            sBeta_ptr = sBeta_raw.data_ptr() + raw_stage * (cfg.d_k * cfg.b_t)
            sK_inv_ptr = sK_inv_raw.data_ptr() + decay_stage * (cfg.b_t * cfg.d_k)
            sK_decay_ptr = sK_decay_raw.data_ptr() + decay_stage * (cfg.d_k * cfg.b_t * cutlass.const_expr(2 if cfg.joint_state_projection else 1))
            sQ_decay_ptr = sQ_decay_raw.data_ptr() + decay_stage * (cfg.d_k * cfg.b_t * cutlass.const_expr(2 if cfg.joint_state_projection else 1)) + cutlass.const_expr(cfg.b_t * 64 if cfg.joint_state_projection else 0)
            sK_restore_ptr = sK_restore_raw.data_ptr() + decay_stage * (cfg.d_k * cfg.b_t)

            bars.mb_raw_ready[raw_bar_stage].wait(raw_bar_parity)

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
            prefix_acc, g_prefix_regs = scan_gate_prefixes(cfg, gate_raw, chunk_start, batch_seqlen, cg0_a_log_exp, cg0_dt_bias_value)

            # ---- steep channels: an in-tile log2 prefix below the steep threshold (a gate in (0, 1] never raises the
            # prefix, so the last row holds its minimum) ----
            # Alternate scan words: a mild tile has no final group barrier, so
            # another warp may start the next scan while this tile still reads them.
            steep_scan_stage = (local_chunk // cfg.cg0_group_count) % 2
            steep_scan_ptr = sSteepScan.data_ptr() + (cg0_group_id * 2 + steep_scan_stage) * cfg.cg0_warps_per_group
            steep_last_ptr = sSteepLast.data_ptr() + cg0_group_id * cfg.d_k
            steep_word = encode_gate_exchange(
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
            # FP32 exchange stores reuse the raw gate tile with a different lane permutation.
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

            k_restore_pack = cutlass.Array(cutlass.Int32, dk_halves * 4, alignment=16)
            raw_q_regs, raw_k_regs, raw_beta_regs, q_inv_norm, k_inv_norm = load_qk_beta_row(
                cfg, sQ_ptr, sK_ptr, sBeta_ptr, decay_row, lane_in_row_group, opaque_one
            )
            if cutlass.const_expr(cfg.l2norm):
                if steep_any != 0:
                    if lane_in_row_group == 0:
                        (sSteepNorm.data_ptr() + cg0_group_id * cfg.b_t + decay_row).store(k_inv_norm)

            # ---- Beta guard ----------------------------------------------------------
            if cutlass.const_expr(cfg.beta_guard):
                beta_guard(
                    cfg,
                    raw_beta_regs,
                    raw_k_regs,
                    k_inv_norm,
                    sGate_exchange_ptr,
                    decay_row,
                    lane_in_row_group,
                    steep_bits=steep_bits,
                    log_last_ptr=steep_last_ptr,
                )

            # ---- decay/restore operands ---------------------------------------------
            exp_g_halves = [None] * dk_halves
            for dim_half in cutlass.range_constexpr(dk_halves):
                dim_base = dim_half * 64 + lane_in_row_group * 8
                exp_g_regs, inverse_g_regs, restore_g_regs = load_operand_scales(
                    cfg, decay_row, lane_in_row_group, steep_bits, sGate_exchange_ptr, steep_last_ptr, True, only_half=dim_half
                )
                exp_g_halves[dim_half] = exp_g_regs
                k_inv_vec, k_decay_vec, k_restore_half = key_operand_half(
                    cfg, dim_half, raw_k_regs, raw_beta_regs, k_inv_norm, exp_g_regs, inverse_g_regs, restore_g_regs
                )
                for j in cutlass.range_constexpr(4):
                    k_restore_pack[dim_half * 4 + j] = k_restore_half[j]
                if cutlass.const_expr(dim_half == 0):
                    bars.mb_decay_register_mma_done[decay_stage].wait(decay_free_parity)
                    bars.mb_decay_tcgen05_done[decay_stage].wait(decay_free_parity)
                f16_segment = dim_base // 64
                f16_segment_dim = dim_base - f16_segment * 64
                k_inv_swizzled_idx = f16_segment * (cfg.b_t * 64) + decay_row * 64 + swizzle_xor_128b(decay_row, f16_segment_dim, elem_bytes=2)
                (sK_inv_ptr + k_inv_swizzled_idx).store(k_inv_vec, alignment=16)
                decay_col = dim_base
                decay_segment = decay_col // 64
                decay_swizzled_idx = decay_segment * (cfg.b_t * 64 * cutlass.const_expr(2 if cfg.joint_state_projection else 1)) + swizzle_xor_128b(decay_row, decay_row * 64 + decay_col - decay_segment * 64, elem_bytes=2)
                (sK_decay_ptr + decay_swizzled_idx).store(k_decay_vec, alignment=16)

            # ---- steep key channels: publish the tile flags, exact KK / A corrections ---------
            if cutlass.const_expr(cfg.steep_mode == STEEP_EXACT):
                if lane_idx == 0:
                    (sSteepTile.data_ptr() + decay_stage * cfg.cg0_warps_per_group + cg0_local_warp).store((steep_scan_ptr + cg0_local_warp).load())
            if steep_any == 0:
                nvvm.fence_proxy("async.shared", space="cta")
                if cutlass.const_expr(cfg.steep_mode == STEEP_EXACT):
                    nvvm.bar_warp_sync(cute.arch.FULL_MASK)
                bars.mb_k_decay_inv_cg0_ready[decay_stage].arrive()

            # ---- Q decay operand: Q * q inv norm -------------------------------------
            for dim_half in cutlass.range_constexpr(dk_halves):
                dim_base = dim_half * 64 + lane_in_row_group * 8
                reg_base = dim_half * 8
                q_decay_vec = query_operand_half(cfg, dim_half, raw_q_regs, q_inv_norm, exp_g_halves[dim_half])
                decay_col = dim_base
                decay_segment = decay_col // 64
                decay_swizzled_idx = decay_segment * (cfg.b_t * 64 * cutlass.const_expr(2 if cfg.joint_state_projection else 1)) + swizzle_xor_128b(decay_row, decay_row * 64 + decay_col - decay_segment * 64, elem_bytes=2)
                (sQ_decay_ptr + decay_swizzled_idx).store(q_decay_vec, alignment=16)

            # ---- K restore operand store ---------------------------------------------
            bars.mb_k_restore_acc_done[decay_stage].wait(decay_free_parity)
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
            # ---- steep key channels (common/steep_decay.py): compute exact KK / A corrections;
            # a steep tile publishes its K operands here instead of above ----
            if steep_any != 0:
                if cutlass.const_expr(cfg.beta_guard):
                    store_steep_beta(cfg, steep_bits, raw_beta_regs, sBeta_ptr, decay_row, lane_in_row_group)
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
                    q_inv_norm,
                    sGate_exchange_ptr,
                    steep_last_ptr,
                    sK_ptr,
                    sQ_ptr,
                    sBeta_ptr,
                    steep_norm_ptr,
                    sK_inv_ptr,
                    sK_decay_ptr,
                    sQ_decay_ptr,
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
            if global_chunk > 0:
                update_count = chunk_count - cutlass.Uint32(1)
                bars.mb_state_acc_cg0_done[cutlass.Int32(update_count % cfg.smem_decay_stages)].wait(cutlass.Int32((update_count // cfg.smem_decay_stages) % 2))
            if local_chunk > 0:
                if cutlass.const_expr(cfg.d_v == 128):
                    l_state_vecs = []
                    for b in cutlass.range_constexpr(dk_halves):
                        l_state_vecs.append(nvvm.tcgen05_ld("32x32b", nvvm.make_tmem_ptr(row_lo_addr + state_col_id + b * 32, cutlass.Float32), num=32))
                    l_packed_blocks = []
                    for b in cutlass.range_constexpr(dk_halves):
                        l_packed = cutlass.Array(cutlass.Int32, 16, alignment=16)
                        for packed_col in cutlass.range_constexpr(16):
                            l_packed[packed_col] = fp32_to_fp16(l_state_vecs[b][2 * packed_col], l_state_vecs[b][2 * packed_col + 1], dtype=cfg.io_dtype)
                        nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(row_lo_addr + packed_col_id + b * 16, cutlass.Int8), l_packed[0:16])
                        l_packed_blocks.append(l_packed)
                else:
                    l_state = nvvm.tcgen05_ld("16x256b", nvvm.make_tmem_ptr(row_lo_addr + state_col_id, cutlass.Float32), num=cfg.d_k // 16)
                    l_packed = cutlass.Array(cutlass.Int32, cfg.d_k // 8, alignment=16)
                    for m in cutlass.range_constexpr(cfg.d_k // 16):
                        l_packed[2 * m] = fp32_to_fp16(l_state[4 * m], l_state[4 * m + 1], dtype=cfg.io_dtype)
                        l_packed[2 * m + 1] = fp32_to_fp16(l_state[4 * m + 2], l_state[4 * m + 3], dtype=cfg.io_dtype)
                    nvvm.tcgen05_st("16x128b", nvvm.make_tmem_ptr(row_lo_addr + packed_col_id, cutlass.Int8), l_packed[0 : cfg.d_k // 8])
                nvvm.tcgen05_wait("store")
                bars.mb_state_input_cg0_ready.arrive()

                # ---- fp32 decay of the left key half: state *= exp2(g last) ----------
                if cutlass.const_expr(cfg.d_v == 128):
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
                else:
                    l_scaled = []
                    for m in cutlass.range_constexpr(cfg.d_k // 16):
                        scale_dim = 8 * m
                        scale_segment = scale_dim // 32
                        scale_xor = (7 ^ (scale_segment & 7)) * 4
                        scale_base = scale_segment * (cfg.b_t * 32) + (cfg.b_t - 1) * 32 + ((scale_dim % 32) ^ (scale_xor & 0x18))
                        l_scale_frag = (sGate_exchange_ptr + scale_base + (pack_col_x if cutlass.const_expr(scale_xor & 4) else pack_col)).load(
                            count=2, alignment=8
                        )
                        l_s0, l_s1 = fmul2(l_state[4 * m], l_state[4 * m + 1], l_scale_frag[0], l_scale_frag[1])
                        l_s2, l_s3 = fmul2(l_state[4 * m + 2], l_state[4 * m + 3], l_scale_frag[0], l_scale_frag[1])
                        l_scaled += [l_s0, l_s1, l_s2, l_s3]
                    nvvm.tcgen05_st(
                        "16x256b",
                        nvvm.make_tmem_ptr(row_lo_addr + state_col_id, cutlass.Float32),
                        cutlass.Vector.from_elements(tuple(l_scaled), cutlass.Float32),
                    )
                nvvm.tcgen05_wait("store")

                # ---- checkpoint row, left key half: the packed operand words ---------
                if cutlass.const_expr(cfg.enable_checkpoints):
                    checkpoint_row = chunk_idx % checkpoint_chunks == 0
                    if cutlass.const_expr(cfg.checkpoint_after_block):
                        checkpoint_row = checkpoint_row and chunk_idx > write_start
                    else:
                        checkpoint_row = checkpoint_row and chunk_idx >= write_start
                    if checkpoint_row:
                        checkpoint_row_idx = (
                            checkpoint_row_base + checkpoint_seed_rows + (chunk_idx - cutlass.Int32(1)) // checkpoint_chunks - checkpoint_lo_quotient
                        )
                        checkpoint_row_stage = checkpoint_row_idx % cutlass.Int32(cfg.smem_checkpoint_stages)
                        bars.mb_checkpoint_tmastg_done[checkpoint_row_stage].wait(
                            (checkpoint_row_idx // cutlass.Int32(cfg.smem_checkpoint_stages) + cutlass.Int32(1)) % 2
                        )
                        checkpoint_row_addr = checkpoint_row_stage * cfg.checkpoint_stage_elems
                        if cutlass.const_expr(cfg.d_v == 128):
                            if checkpoint_row_valid:
                                for b in cutlass.range_constexpr(dk_halves):
                                    for g in cutlass.range_constexpr(32 // cfg.checkpoint_store_elems):
                                        dk = b * 32 + g * cfg.checkpoint_store_elems
                                        row_addr = (
                                            checkpoint_row_addr
                                            + (dk // cfg.checkpoint_box_elems) * (cfg.d_v * cfg.checkpoint_box_elems)
                                            + checkpoint_row_dim * cfg.checkpoint_box_elems
                                            + swizzle_xor(
                                                checkpoint_row_dim,
                                                dk % cfg.checkpoint_box_elems,
                                                row_stride=cfg.checkpoint_box_elems,
                                                elem_bytes=cfg.checkpoint_elem_bytes,
                                            )
                                        )
                                        if cutlass.const_expr(cfg.checkpoint_dtype.width == 16):
                                            row_vec = cutlass.Vector.from_elements(
                                                tuple(l_packed_blocks[b][g * 4 + t] for t in range(4)), cutlass.Int32
                                            ).bitcast(cfg.io_dtype)
                                        elif cutlass.const_expr(cfg.checkpoint_dtype.width == 8):
                                            row_vec = fp32_to_fp8_pack([l_state_vecs[b][g * 16 + t] for t in range(16)], dtype=cfg.checkpoint_dtype).bitcast(
                                                cfg.checkpoint_dtype
                                            )
                                        else:
                                            row_vec = cutlass.Vector.from_elements(tuple(l_state_vecs[b][g * 4 + t] for t in range(4)), cutlass.Float32)
                                        (sCheckpoint_ptr + row_addr).store(row_vec, alignment=16)
                        else:
                            for m in cutlass.range_constexpr(cfg.d_k // 16):
                                dk = 8 * m
                                for h in cutlass.range_constexpr(2):
                                    row_addr = (
                                        checkpoint_row_addr
                                        + (dk // cfg.checkpoint_box_elems) * (cfg.d_v * cfg.checkpoint_box_elems)
                                        + (checkpoint_row_dim + 8 * h) * cfg.checkpoint_box_elems
                                        + swizzle_xor(
                                            (checkpoint_row_dim + 8 * h),
                                            dk % cfg.checkpoint_box_elems + 2 * (lane_idx % 4),
                                            row_stride=cfg.checkpoint_box_elems,
                                            elem_bytes=cfg.checkpoint_elem_bytes,
                                        )
                                    )
                                    if cutlass.const_expr(cfg.checkpoint_dtype.width == 16):
                                        row_vec = cutlass.Vector.from_elements((l_packed[2 * m + h],), cutlass.Int32).bitcast(cfg.io_dtype)
                                    elif cutlass.const_expr(cfg.checkpoint_dtype.width == 8):
                                        row_vec = cutlass.Vector.from_elements(
                                            (fp32_to_fp8x2(l_state[4 * m + 2 * h], l_state[4 * m + 2 * h + 1], dtype=cfg.checkpoint_dtype).to(cutlass.Int16),),
                                            cutlass.Int16,
                                        ).bitcast(cfg.checkpoint_dtype)
                                    else:
                                        row_vec = cutlass.Vector.from_elements((l_state[4 * m + 2 * h], l_state[4 * m + 2 * h + 1]), cutlass.Float32)
                                    (sCheckpoint_ptr + row_addr).store(row_vec, alignment=2 * cfg.checkpoint_elem_bytes)
                        nvvm.fence_proxy("async.shared", space="cta")
                        bars.mb_checkpoint_tmastg_ready[checkpoint_row_stage].arrive()
            bars.mb_raw_done[raw_stage].arrive()
            bars.mb_u_input_ready.arrive()
        if cutlass.const_expr(cfg.enable_checkpoints):
            if num_tile_chunks > 0:
                checkpoint_row_base = checkpoint_row_base + checkpoint_seed_rows + (write_end - cutlass.Int32(1)) // checkpoint_chunks - checkpoint_lo_quotient
                if cutlass.const_expr(cfg.checkpoint_after_block):
                    if (write_end % checkpoint_chunks == 0) and (write_end * cutlass.Int32(cfg.b_t) <= batch_seqlen):
                        checkpoint_row_base = checkpoint_row_base + cutlass.Int32(1)
        global_chunk_base += num_tile_chunks
        tile_idx, scheduler_state = scheduler_next_tile(cfg, bars, sScheduler, scheduler_state, elect_one, rz)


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
    mState_init,
    mComposed,
    mSeedIndices,
    mFinalIndices,
    mO,
    sO_raw,
    sV_raw,
    sW_raw,
    sCheckpoint_raw,
    sGate_exchange_raw,
    sStateXfer_raw,
    checkpoint_every_n_tokens,
    scale,
    bars,
    rz,
    mScheduler=None,
    mLevelOrder=None,
    mEntryGuardWords=None,
) -> None:
    """CG1 warp role (warps 8-11). Persistent scheduler loop running the
    value-side TMEM staging, O drain, and checkpoint/final-state stores."""
    nvvm.setmaxregister(
        cfg.num_regs_compute_group_1,
        nvvm.SetMaxRegisterAction.INCREASE if cfg.num_regs_compute_group_1 >= 65536 // cfg.threads_per_cta else nvvm.SetMaxRegisterAction.DECREASE,
    )
    elect_one = nvvm.elect_sync()

    if cutlass.const_expr(cfg.enable_checkpoints):
        checkpoint_chunks = checkpoint_every_n_tokens // cutlass.Int32(cfg.b_t)
        checkpoint_row_count = cutlass.Int32(0)

    sO_ptr = sO_raw.data_ptr()
    sCheckpoint_ptr = sCheckpoint_raw.data_ptr() if cutlass.const_expr(cfg.enable_checkpoints) else sO_raw.data_ptr()
    nvvm.barrier_cta_sync(cfg.tmem_lifecycle_barrier_id, thread_count=cfg.tmem_user_threads)
    tmem_base = sTmem_base.load()
    tmem_col = tmem_base & 0xFFFF
    tmem_row = tmem_base >> 16
    row_lo_addr = tmem_row << 16
    row_hi_addr = (tmem_row + 16) << 16
    tmem_subpartition = warp_idx % len(cfg.compute_group_1_warp_ids)
    ov_row_coord = (lane_idx // 16) * 8 + (lane_idx & 7)
    ov_col_offset = ((lane_idx // 8) & 1) * 8
    dv_halves = cutlass.const_expr(cfg.d_v // 64)
    if cutlass.const_expr(cfg.d_v == 128):
        value_dim_base = tmem_subpartition * cfg.threads_per_warp
        state_gmem_row = tmem_subpartition * cfg.threads_per_warp + lane_idx
        state_row_valid = cutlass.Boolean(True)
    else:
        value_dim_base = tmem_subpartition * 16
        state_gmem_row = tmem_subpartition * 16 + lane_idx % 16
        state_row_valid = lane_idx < 16
        pack_row = tmem_subpartition * 16 + lane_idx // 4
    state_k_acc_index = PipelineState.start(phase=0)
    u_acc_index = PipelineState.start(phase=0)
    o_acc_index = PipelineState.start(phase=0)
    o_drain_index = PipelineState.start(phase=1)
    q_state_drain_index = PipelineState.start(phase=0)
    state_update_index = PipelineState.start(phase=0)
    raw_index = PipelineState.start(phase=0)  # raw-ring slot for the sV/sW reads + inputs_done arrives
    raw_bar_index = PipelineState.start(phase=0)  # even-depth ready-ring slot
    state_blocks_per_half = cutlass.const_expr(cfg.d_k // 32)
    if cutlass.const_expr(cfg.d_v != 128):
        pack_col = opaque_i32(2 * (lane_idx % 4))
        pack_col_x = opaque_i32(2 * (lane_idx % 4) ^ 4)
    state_col_id = tmem_col + cfg.tmem_state_acc_offset
    packed_col_id = tmem_col + cfg.tmem_state_input_offset
    state_k_col_id = tmem_col + cfg.tmem_state_k_acc_offset
    y_input_col_id = tmem_col + cfg.tmem_y_input_offset
    if cutlass.const_expr(cfg.state_io_coalesced):
        xfer_pieces = cutlass.const_expr(STATE_XFER_PIECES[cfg.state_dtype.width // 8])
        xfer_rows = cutlass.const_expr(STATE_XFER_ROWS // xfer_pieces)
        xfer_base = sStateXfer_raw.data_ptr() + (warp_idx - cfg.compute_group_1_warp_ids[0]) * STATE_XFER_ROWS * STATE_XFER_COLS[cfg.state_dtype.width // 8]
        xfer_gmem_row = (warp_idx - cfg.compute_group_1_warp_ids[0]) * cfg.state_live_lanes + lane_idx // xfer_pieces
        xfer_gmem_col = (lane_idx % xfer_pieces) * (STATE_XFER_PIECE_BYTES // (cfg.state_dtype.width // 8))
        xfer_co_off, xfer_row_off = state_scratch_maps(lane_idx, cfg.state_dtype.width // 8, cfg.state_live_lanes)
    global_chunk_base = cutlass.Int32(0)
    scheduler_state = PipelineState.start(phase=0)
    tile_idx, scheduler_state = scheduler_first_tile(cfg, bars, sScheduler, scheduler_state, bidx, elect_one, rz)
    ahead = (cutlass.Int32(0),) * 10
    if tile_idx < total_tiles:
        ahead = decode_work_item(cfg, tile_idx, mWorkItems, cu_seqlens if cutlass.const_expr(cfg.implicit_piece_heads) else None, cfg.implicit_piece_heads)
    while tile_idx < total_tiles:
        batch_idx, head_idx, batch_start, batch_end, batch_seqlen, batch_num_chunks, write_start, write_end, compute_start, compute_end = ahead
        head_o, v_offset = decode_head(cfg, head_idx)
        num_tile_chunks = write_end - compute_start
        if cutlass.const_expr(cfg.enable_checkpoints):
            checkpoint_phase = compute_start % checkpoint_chunks
            checkpoint_stage = checkpoint_row_count % cutlass.Int32(cfg.smem_checkpoint_stages)
            checkpoint_stage_parity = (checkpoint_row_count // cutlass.Int32(cfg.smem_checkpoint_stages) + cutlass.Int32(1)) % 2

        if num_tile_chunks > 0:
            # ---- first chunk: seed state TMEM from mState init -----------------------
            seed_from_initial_state = cutlass.Boolean(True) if cutlass.const_expr(cfg.level_plan) else compute_start == 0
            sV_ptr = sV_raw.data_ptr() + raw_index.idx * (cfg.d_v * cfg.b_t)
            sW_ptr = sW_raw.data_ptr() + raw_index.idx * (cfg.d_v * cfg.b_t)

            # ---- state seed: initial state GMEM -> packed b16 TMEM + fp32 state TMEM ----
            if cutlass.const_expr(cfg.use_initial_state):
                if seed_from_initial_state:
                    seed_row = batch_idx
                    if cutlass.const_expr(mSeedIndices is not None):
                        seed_row = cutlass.Int32(mSeedIndices[batch_idx])
                    if cutlass.const_expr(cfg.state_table):
                        seed_vw = 16 // (mState_init.element_type.width // 8)
                        seed_src = (
                            mState_init.iterator + mState_init.layout((seed_row, head_o // cfg.state_head_divisor, state_gmem_row + v_offset, 0))
                        ).raw_ptr()
                    coalesced_seed = cfg.state_io_coalesced and cfg.state_table and mState_init.element_type == cutlass.Float32
                    if cutlass.const_expr(coalesced_seed):
                        gState_init = mState_init[seed_row, head_o // cfg.state_head_divisor, None, None]
                        if cutlass.const_expr(mEntryGuardWords is not None):
                            # ADAPT https://gitlab-master.nvidia.com/gkwasniewski/adapt
                            # A certified head leaves H in the aliased entry-state workspace.
                            heads = cutlass.Int64(mEntryGuardWords.shape[1])
                            pieces = cutlass.Int64(mEntryGuardWords.shape[0])
                            tail = mEntryGuardWords.iterator + (pieces - 1) * heads * 16384
                            flags = tail + pieces * heads * 4 * 3
                            seed_stride = cutlass.Int64(mState_init.stride[2])
                            seed_base = (mState_init.iterator + mState_init.layout((seed_row, head_o, 0, 0))).toint()
                            if (flags + head_o).load() != cutlass.Float32(0.0):
                                if seed_row > 0:
                                    seed_base = (mState_init.iterator + mState_init.layout((seed_row - 1, head_o, 0, 0))).toint()
                                else:
                                    seed_base = (flags + ((heads + 3) // 4) * 4).toint()
                                    seed_stride = cutlass.Int64(0)
                            gState_init = cute.make_tensor(
                                cute.make_ptr(cutlass.Float32, seed_base, cute.AddressSpace.gmem, assumed_align=16),
                                cute.make_layout((mState_init.shape[2], mState_init.shape[3]), stride=(seed_stride, 1)),
                            )
                    if cutlass.const_expr(cfg.level_plan):
                        seed_dst = cutlass.Int32(mWorkItems[tile_idx, WORK_ITEM_FINAL_DST])
                        if cutlass.const_expr(mFinalIndices is not None):
                            seed_dst = cutlass.Int32(mFinalIndices[seed_dst])
                        second_part = compute_start > cutlass.Int32(0)
                        seed_base = (mState_init.iterator + mState_init.layout((seed_row, head_o // cfg.state_head_divisor, 0, 0))).toint()
                        seed_base = (mState_out.iterator + mState_out.layout((seed_dst, head_o, 0, 0))).toint() if second_part else seed_base
                        seed_stride = cutlass.Int64(mState_out.stride[2]) if second_part else cutlass.Int64(mState_init.stride[2])
                        gState_init = cute.make_tensor(
                            cute.make_ptr(cutlass.Float32, seed_base, cute.AddressSpace.gmem, assumed_align=16),
                            cute.make_layout((mState_out.shape[2], mState_out.shape[3]), stride=(seed_stride, 1)),
                        )
                    if cutlass.const_expr(cfg.has_composed):
                        is_boundary = batch_idx == cutlass.Int32(0)
                        composed_src = (mComposed.iterator + mComposed.layout((cutlass.Int32(0), head_o, state_gmem_row + v_offset, 0))).raw_ptr()
                    early_seed_pack = cutlass.const_expr(mEntryGuardWords is not None and cfg.defer_query and cfg.steep_mode == STEEP_OFF)
                    if cutlass.const_expr(not early_seed_pack):
                        bars.mb_gate_exchange_ready[raw_index.idx].wait(raw_index.phase)
                    seed_exchange_ptr = sGate_exchange_raw.data_ptr() + (global_chunk_base % cfg.gate_exchange_stages) * (cfg.d_k * cfg.b_t)
                    packed_seed_col = packed_col_id + (global_chunk_base % cfg.state_input_stages) * (cfg.d_k // 2)
                    if cutlass.const_expr(cfg.enable_checkpoints):
                        seed_stage_base = checkpoint_stage * (cfg.d_k * cfg.d_v)
                    for init_half in cutlass.range_constexpr(2):
                        init_blocks_lo = init_half * state_blocks_per_half
                        init_blocks_hi = init_blocks_lo + state_blocks_per_half
                        seed_vecs = []
                        if cutlass.const_expr(coalesced_seed):
                            half_pieces = coalesced_state_loads(
                                gState_init,
                                xfer_gmem_row,
                                xfer_rows,
                                xfer_gmem_col,
                                v_offset,
                                state_blocks_per_half // 2,
                                32,
                                4,
                                cfg.state_live_lanes,
                                init_blocks_lo * 16,
                            )
                        for i in cutlass.range_constexpr(init_blocks_lo, init_blocks_hi):
                            seed_block = []
                            if cutlass.const_expr(coalesced_seed):
                                scratch_put(xfer_base, xfer_co_off, half_pieces[(i - init_blocks_lo) // 2][(i - init_blocks_lo) % 2])
                                row_pieces = scratch_take(xfer_base, xfer_row_off, 4)
                                for piece in cutlass.range_constexpr(4):
                                    for t in cutlass.range_constexpr(4):
                                        seed_block.append(row_pieces[piece][t])
                            elif cutlass.const_expr(cfg.state_table):
                                for g in cutlass.range_constexpr(16 // seed_vw):
                                    seed_chunk = (seed_src + i * 16 + g * seed_vw).load(count=seed_vw, alignment=16)
                                    for t in cutlass.range_constexpr(seed_vw):
                                        seed_block.append(seed_chunk[t].to(cutlass.Float32))
                            else:
                                for _ in cutlass.range_constexpr(16):
                                    seed_block.append(cutlass.Float32(0.0))
                            if cutlass.const_expr(cfg.has_composed):
                                for g in cutlass.range_constexpr(4):
                                    composed_chunk = (composed_src + i * 16 + g * 4).load(count=4, alignment=16)
                                    for t in cutlass.range_constexpr(4):
                                        seed_block[g * 4 + t] = composed_chunk[t] if is_boundary else seed_block[g * 4 + t]
                            seed_vecs.append(seed_block)

                        seed_packed_blocks = []
                        for i in cutlass.range_constexpr(init_blocks_lo, init_blocks_hi):
                            seed_pack = cutlass.Array(cutlass.Int32, 8, alignment=16)
                            for packed_col in cutlass.range_constexpr(8):
                                seed_pack[packed_col] = fp32_to_fp16(
                                    seed_vecs[i - init_blocks_lo][2 * packed_col], seed_vecs[i - init_blocks_lo][2 * packed_col + 1], dtype=cfg.io_dtype
                                )
                            nvvm.tcgen05_st(
                                "32x32b",
                                nvvm.make_tmem_ptr(row_lo_addr + packed_seed_col + i * 8, cutlass.Int8),
                                seed_pack[0:8],
                            )
                            seed_packed_blocks.append(seed_pack)
                        nvvm.tcgen05_wait("store")
                        if cutlass.const_expr(init_half == 0):
                            bars.mb_state_input_cg0_ready.arrive()
                        else:
                            bars.mb_state_input_cg1_ready.arrive()

                        # ---- fp32 decay of the seed half: state = seed * exp2(g last) ----
                        if cutlass.const_expr(early_seed_pack and init_half == 0):
                            bars.mb_gate_exchange_ready[raw_index.idx].wait(raw_index.phase)
                        for i in cutlass.range_constexpr(init_blocks_lo, init_blocks_hi):
                            seed_scaled = []
                            for scale_group in cutlass.range_constexpr(4):
                                scale_dim = i * 16 + scale_group * 4
                                scale_segment = scale_dim // 32
                                scale_idx = (
                                    scale_segment * (cfg.b_t * 32)
                                    + (cfg.b_t - 1) * 32
                                    + swizzle_xor_128b(cfg.b_t - 1 ^ scale_segment, scale_dim - scale_segment * 32, elem_bytes=4)
                                )
                                seed_scale_frag = (seed_exchange_ptr + scale_idx).load(count=4, alignment=16)
                                for t in cutlass.range_constexpr(2):
                                    seed_s0, seed_s1 = fmul2(
                                        seed_vecs[i - init_blocks_lo][scale_group * 4 + 2 * t],
                                        seed_vecs[i - init_blocks_lo][scale_group * 4 + 2 * t + 1],
                                        seed_scale_frag[2 * t],
                                        seed_scale_frag[2 * t + 1],
                                    )
                                    seed_scaled += [seed_s0, seed_s1]
                            nvvm.tcgen05_st(
                                "32x32b",
                                nvvm.make_tmem_ptr(row_lo_addr + state_col_id + i * 16, cutlass.Float32),
                                cutlass.Vector.from_elements(tuple(seed_scaled), cutlass.Float32),
                            )

                        # ---- seed checkpoint row half: the packed operand words ------
                        if cutlass.const_expr(cfg.enable_checkpoints and not cfg.checkpoint_after_block):
                            if write_start == 0:
                                if cutlass.const_expr(init_half == 0):
                                    bars.mb_checkpoint_tmastg_done[checkpoint_stage].wait(checkpoint_stage_parity)
                                if state_row_valid:
                                    for i in cutlass.range_constexpr(init_blocks_lo, init_blocks_hi):
                                        for g in cutlass.range_constexpr(16 // cfg.checkpoint_store_elems):
                                            dk = i * 16 + g * cfg.checkpoint_store_elems
                                            seed_row_addr = (
                                                seed_stage_base
                                                + (dk // cfg.checkpoint_box_elems) * (cfg.d_v * cfg.checkpoint_box_elems)
                                                + state_gmem_row * cfg.checkpoint_box_elems
                                                + swizzle_xor(
                                                    state_gmem_row,
                                                    dk % cfg.checkpoint_box_elems,
                                                    row_stride=cfg.checkpoint_box_elems,
                                                    elem_bytes=cfg.checkpoint_elem_bytes,
                                                )
                                            )
                                            if cutlass.const_expr(cfg.checkpoint_dtype.width == 16):
                                                seed_vec = cutlass.Vector.from_elements(
                                                    tuple(seed_packed_blocks[i - init_blocks_lo][g * 4 + t] for t in range(4)), cutlass.Int32
                                                ).bitcast(cfg.io_dtype)
                                            elif cutlass.const_expr(cfg.checkpoint_dtype.width == 8):
                                                seed_vec = fp32_to_fp8_pack(
                                                    [seed_vecs[i - init_blocks_lo][g * 16 + t] for t in range(16)], dtype=cfg.checkpoint_dtype
                                                ).bitcast(cfg.checkpoint_dtype)
                                            else:
                                                seed_vec = cutlass.Vector.from_elements(
                                                    tuple(seed_vecs[i - init_blocks_lo][g * 4 + t] for t in range(4)), cutlass.Float32
                                                )
                                            (sCheckpoint_ptr + seed_row_addr).store(seed_vec, alignment=16)
                    nvvm.tcgen05_wait("store")
                    if cutlass.const_expr(cfg.enable_checkpoints and not cfg.checkpoint_after_block):
                        if write_start == 0:
                            nvvm.fence_proxy("async.shared", space="cta")
                            bars.mb_checkpoint_tmastg_ready[checkpoint_stage].arrive()
                            bars.mb_checkpoint_tmastg_ready[checkpoint_stage].arrive()
                            checkpoint_row_count = checkpoint_row_count + cutlass.Int32(1)

            if cutlass.const_expr(cfg.enable_checkpoints and not cfg.use_initial_state and not cfg.checkpoint_after_block):
                if write_start == 0:
                    bars.mb_checkpoint_tmastg_done[checkpoint_stage].wait(checkpoint_stage_parity)
                    checkpoint_stage_base = checkpoint_stage * cfg.checkpoint_stage_elems
                    if cutlass.const_expr(cfg.checkpoint_dtype.width == 16):
                        zero_vec = cutlass.Vector.from_elements(tuple(cutlass.Int32(0) for _ in range(4)), cutlass.Int32).bitcast(cfg.io_dtype)
                    elif cutlass.const_expr(cfg.checkpoint_dtype.width == 8):
                        zero_vec = cutlass.Vector.from_elements(tuple(cutlass.Int32(0) for _ in range(4)), cutlass.Int32).bitcast(cfg.checkpoint_dtype)
                    else:
                        zero_vec = cutlass.Vector.from_elements(tuple(cutlass.Float32(0.0) for _ in range(4)), cutlass.Float32)
                    for c in cutlass.range_constexpr(cfg.d_k // cfg.checkpoint_store_elems):
                        dk = c * cfg.checkpoint_store_elems
                        checkpoint_addr = (
                            checkpoint_stage_base
                            + (dk // cfg.checkpoint_box_elems) * (cfg.d_v * cfg.checkpoint_box_elems)
                            + state_gmem_row * cfg.checkpoint_box_elems
                            + swizzle_xor(
                                state_gmem_row, dk % cfg.checkpoint_box_elems, row_stride=cfg.checkpoint_box_elems, elem_bytes=cfg.checkpoint_elem_bytes
                            )
                        )
                        if state_row_valid:
                            (sCheckpoint_ptr + checkpoint_addr).store(zero_vec, alignment=16)
                    nvvm.fence_proxy("async.shared", space="cta")
                    bars.mb_checkpoint_tmastg_ready[checkpoint_stage].arrive()
                    bars.mb_checkpoint_tmastg_ready[checkpoint_stage].arrive()
                    checkpoint_row_count = checkpoint_row_count + cutlass.Int32(1)

            # ---- Y stage: Y = W*V - state*(Beta*K) -----------------------------------
            bars.mb_raw_ready[raw_bar_index.idx].wait(raw_bar_index.phase)
            projection_col_id = tmem_col + cfg.tmem_state_k_acc_offset
            input_col_id = tmem_col + cfg.tmem_y_input_offset

            # ---- raw V fragments, then W, then the k state acc read ------------------
            raw_v_frag_lo = nvvm.ldmatrix(
                sV_ptr
                + (value_dim_base + ov_col_offset) // 64 * (cfg.b_t * 64)
                + ov_row_coord * 64
                + swizzle_xor_128b(ov_row_coord, (value_dim_base + ov_col_offset) % 64, elem_bytes=2),
                4,
                nvvm.MMALayout.COL,
            )
            if cutlass.const_expr(dv_halves == 2):
                raw_v_frag_hi = nvvm.ldmatrix(
                    sV_ptr
                    + (value_dim_base + 16 + ov_col_offset) // 64 * (cfg.b_t * 64)
                    + ov_row_coord * 64
                    + swizzle_xor_128b(ov_row_coord, (value_dim_base + 16 + ov_col_offset) % 64, elem_bytes=2),
                    4,
                    nvvm.MMALayout.COL,
                )
            raw_w_frag_lo = nvvm.ldmatrix(
                sW_ptr
                + (value_dim_base + ov_col_offset) // 64 * (cfg.b_t * 64)
                + ov_row_coord * 64
                + swizzle_xor_128b(ov_row_coord, (value_dim_base + ov_col_offset) % 64, elem_bytes=2),
                4,
                nvvm.MMALayout.COL,
            )
            if cutlass.const_expr(dv_halves == 2):
                raw_w_frag_hi = nvvm.ldmatrix(
                    sW_ptr
                    + (value_dim_base + 16 + ov_col_offset) // 64 * (cfg.b_t * 64)
                    + ov_row_coord * 64
                    + swizzle_xor_128b(ov_row_coord, (value_dim_base + 16 + ov_col_offset) % 64, elem_bytes=2),
                    4,
                    nvvm.MMALayout.COL,
                )
            state_k_fp32_lo = cutlass.Array(cutlass.Float32, 8, space=cutlass.AddressSpace.rmem)
            state_k_fp32_hi = cutlass.Array(cutlass.Float32, 8, space=cutlass.AddressSpace.rmem)
            state_k_zero = opaque_f32_zero()
            for reg_idx in cutlass.range_constexpr(8):
                state_k_fp32_lo[reg_idx] = state_k_zero
                state_k_fp32_hi[reg_idx] = state_k_zero
            if cutlass.const_expr(cfg.use_initial_state):
                if seed_from_initial_state:
                    bars.mb_state_k_acc_ready.wait(state_k_acc_index.phase)
                    state_k_acc_index = advance(state_k_acc_index, 1)
                    state_k_vec_lo = nvvm.tcgen05_ld("16x256b", nvvm.make_tmem_ptr(row_lo_addr + projection_col_id, cutlass.Float32), num=2)
                    if cutlass.const_expr(dv_halves == 2):
                        state_k_vec_hi = nvvm.tcgen05_ld("16x256b", nvvm.make_tmem_ptr(row_hi_addr + projection_col_id, cutlass.Float32), num=2)
                    for reg_idx in cutlass.range_constexpr(8):
                        state_k_fp32_lo[reg_idx] = state_k_vec_lo[reg_idx]
                        if cutlass.const_expr(dv_halves == 2):
                            state_k_fp32_hi[reg_idx] = state_k_vec_hi[reg_idx]

            y_input_pack_lo = cutlass.Array(cutlass.Int32, 4, space=cutlass.AddressSpace.rmem)
            y_input_pack_hi = cutlass.Array(cutlass.Int32, 4, space=cutlass.AddressSpace.rmem)
            for reg_idx in cutlass.range_constexpr(4):
                frag_pair = reg_idx * 2
                y_input_pack_lo[reg_idx] = residual_operand(
                    raw_v_frag_lo[reg_idx], state_k_fp32_lo[frag_pair], state_k_fp32_lo[frag_pair + 1], w_word=raw_w_frag_lo[reg_idx], dtype=cfg.io_dtype
                )
                if cutlass.const_expr(dv_halves == 2):
                    y_input_pack_hi[reg_idx] = residual_operand(
                        raw_v_frag_hi[reg_idx], state_k_fp32_hi[frag_pair], state_k_fp32_hi[frag_pair + 1], w_word=raw_w_frag_hi[reg_idx], dtype=cfg.io_dtype
                    )
            nvvm.tcgen05_st("16x128b", nvvm.make_tmem_ptr(row_lo_addr + input_col_id, cutlass.Int8), y_input_pack_lo[0:4])
            if cutlass.const_expr(dv_halves == 2):
                nvvm.tcgen05_st("16x128b", nvvm.make_tmem_ptr(row_hi_addr + input_col_id, cutlass.Int8), y_input_pack_hi[0:4])
            nvvm.tcgen05_wait("store")
            bars.mb_raw_done[raw_index.idx].arrive()
            bars.mb_y_input_ready.arrive()

            # ---- U stage: acc TMEM -> packed b16 TMEM --------------------------------
            bars.mb_u_acc_ready.wait(u_acc_index.phase)
            u_acc_vals = nvvm.tcgen05_ld(
                "32x32b",
                nvvm.make_tmem_ptr(row_lo_addr + (tmem_col + cfg.tmem_u_acc_offset), cutlass.Float32),
                num=cfg.b_t,
            )

            u_input_pack = cutlass.Array(cutlass.Int32, (cfg.b_t // 2), alignment=16)
            for packed_col in cutlass.range_constexpr((cfg.b_t // 2)):
                token0 = packed_col * 2
                token1 = token0 + 1
                u_input_pack[packed_col] = fp32_to_fp16(u_acc_vals[token0], u_acc_vals[token1], dtype=cfg.io_dtype)

            nvvm.tcgen05_st(
                "32x32b",
                nvvm.make_tmem_ptr(row_lo_addr + (tmem_col + cfg.tmem_u_input_offset), cutlass.Int8),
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
            raw_bar_index = advance(raw_bar_index, cfg.smem_raw_bar_stages)

        for local_chunk in cutlass.range(1, num_tile_chunks, 1, unroll=1):
            chunk_idx = compute_start + local_chunk
            global_chunk = global_chunk_base + local_chunk
            packed_chunk_col = packed_col_id + (global_chunk % cfg.state_input_stages) * (cfg.d_k // 2)
            raw_stage = raw_index.idx
            raw_phase = raw_index.phase
            raw_bar_stage = raw_bar_index.idx
            sV_ptr = sV_raw.data_ptr() + raw_stage * (cfg.d_v * cfg.b_t)
            sW_ptr = sW_raw.data_ptr() + raw_stage * (cfg.d_v * cfg.b_t)
            bars.mb_raw_ready[raw_bar_stage].wait(raw_bar_index.phase)
            raw_index = advance(raw_index, cfg.smem_raw_stages)
            raw_bar_index = advance(raw_bar_index, cfg.smem_raw_bar_stages)
            drain_o_stage = o_drain_index.idx
            drain_o_parity = o_drain_index.phase
            drain_o_stage_base = drain_o_stage * (cfg.b_t * cfg.d_v)
            drain_q_state_stage = q_state_drain_index.idx
            drain_col_id = tmem_col + cfg.tmem_q_state_acc_offset + drain_q_state_stage * (cfg.b_t * cutlass.const_expr(2 if cfg.joint_state_projection else 1))
            o_drain_index = advance(o_drain_index, cfg.smem_o_stages)
            q_state_drain_index = advance(q_state_drain_index, cfg.tmem_q_state_acc_stages)

            # ---- state stage, right key half: pack, publish, fp32 decay --------------
            bars.mb_k_restore_acc_done[state_update_index.idx].wait(state_update_index.phase)
            state_update_index = advance(state_update_index, cfg.smem_decay_stages)
            if cutlass.const_expr(cfg.d_v == 128):
                state_vecs = []
                for i in cutlass.range_constexpr(state_blocks_per_half, cfg.d_k // 16):
                    state_vecs.append(nvvm.tcgen05_ld("32x32b", nvvm.make_tmem_ptr(row_lo_addr + state_col_id + i * 16, cutlass.Float32), num=16))
            else:
                state_right = nvvm.tcgen05_ld("16x256b", nvvm.make_tmem_ptr(row_lo_addr + state_col_id + cfg.d_k // 2, cutlass.Float32), num=cfg.d_k // 16)
            bars.mb_o_tmastg_done[drain_o_stage].wait(drain_o_parity)

            if cutlass.const_expr(cfg.d_v == 128):
                for i in cutlass.range_constexpr(state_blocks_per_half, cfg.d_k // 16):
                    state_pack = cutlass.Array(cutlass.Int32, 8, alignment=16)
                    for packed_col in cutlass.range_constexpr(8):
                        state_pack[packed_col] = fp32_to_fp16(
                            state_vecs[i - state_blocks_per_half][2 * packed_col], state_vecs[i - state_blocks_per_half][2 * packed_col + 1], dtype=cfg.io_dtype
                        )
                    nvvm.tcgen05_st(
                        "32x32b",
                        nvvm.make_tmem_ptr(row_lo_addr + packed_chunk_col + i * 8, cutlass.Int8),
                        state_pack[0:8],
                    )
            else:
                packed_right = cutlass.Array(cutlass.Int32, cfg.d_k // 8, alignment=16)
                for m in cutlass.range_constexpr(cfg.d_k // 16):
                    packed_right[2 * m] = fp32_to_fp16(state_right[4 * m], state_right[4 * m + 1], dtype=cfg.io_dtype)
                    packed_right[2 * m + 1] = fp32_to_fp16(state_right[4 * m + 2], state_right[4 * m + 3], dtype=cfg.io_dtype)
                nvvm.tcgen05_st("16x128b", nvvm.make_tmem_ptr(row_lo_addr + packed_chunk_col + cfg.d_k // 4, cutlass.Int8), packed_right[0 : cfg.d_k // 8])

            # ---- fp32 decay of the right key half: state *= exp2(g last) -------------
            bars.mb_gate_exchange_ready[raw_stage].wait(raw_phase)
            sGate_exchange_ptr = sGate_exchange_raw.data_ptr() + (global_chunk % cfg.gate_exchange_stages) * (cfg.d_k * cfg.b_t)
            if cutlass.const_expr(cfg.d_v == 128):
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
            else:
                scaled_right = []
                for m in cutlass.range_constexpr(cfg.d_k // 16):
                    scale_dim = cfg.d_k // 2 + 8 * m
                    scale_segment = scale_dim // 32
                    scale_xor = (7 ^ (scale_segment & 7)) * 4
                    scale_base = scale_segment * (cfg.b_t * 32) + (cfg.b_t - 1) * 32 + ((scale_dim % 32) ^ (scale_xor & 0x18))
                    scale_frag = (sGate_exchange_ptr + scale_base + (pack_col_x if cutlass.const_expr(scale_xor & 4) else pack_col)).load(count=2, alignment=8)
                    s0, s1 = fmul2(state_right[4 * m], state_right[4 * m + 1], scale_frag[0], scale_frag[1])
                    s2, s3 = fmul2(state_right[4 * m + 2], state_right[4 * m + 3], scale_frag[0], scale_frag[1])
                    scaled_right += [s0, s1, s2, s3]
            nvvm.tcgen05_wait("store")
            bars.mb_state_input_cg1_ready.arrive()
            bars.mb_o_acc_ready.wait(o_acc_index.phase)
            o_acc_index = advance(o_acc_index, 1)
            loaded_vec_lo = nvvm.tcgen05_ld("16x256b", nvvm.make_tmem_ptr(row_lo_addr + drain_col_id, cutlass.Float32), num=2)
            if cutlass.const_expr(dv_halves == 2):
                loaded_vec_hi = nvvm.tcgen05_ld("16x256b", nvvm.make_tmem_ptr(row_hi_addr + drain_col_id, cutlass.Float32), num=2)
            if cutlass.const_expr(cfg.d_v == 128):
                for i in cutlass.range_constexpr(state_blocks_per_half, cfg.d_k // 16):
                    nvvm.tcgen05_st(
                        "32x32b",
                        nvvm.make_tmem_ptr(row_lo_addr + state_col_id + i * 16, cutlass.Float32),
                        cutlass.Vector.from_elements(tuple(scaled_blocks[i - state_blocks_per_half]), cutlass.Float32),
                    )
            else:
                nvvm.tcgen05_st(
                    "16x256b",
                    nvvm.make_tmem_ptr(row_lo_addr + state_col_id + cfg.d_k // 2, cutlass.Float32),
                    cutlass.Vector.from_elements(tuple(scaled_right), cutlass.Float32),
                )

            # ---- output drain: O acc -> scaled b16 SMEM ------------------------------
            o_pack_lo = cutlass.Array(cutlass.Int32, 4, space=cutlass.AddressSpace.rmem)
            o_pack_hi = cutlass.Array(cutlass.Int32, 4, space=cutlass.AddressSpace.rmem)
            for reg_idx in cutlass.range_constexpr(4):
                scaled0_0, scaled0_1 = fmul2(loaded_vec_lo[2 * reg_idx], loaded_vec_lo[2 * reg_idx + 1], scale, scale)
                o_pack_lo[reg_idx] = fp32_to_fp16(scaled0_0, scaled0_1, dtype=mO.element_type)
                if cutlass.const_expr(dv_halves == 2):
                    scaled1_0, scaled1_1 = fmul2(loaded_vec_hi[2 * reg_idx], loaded_vec_hi[2 * reg_idx + 1], scale, scale)
                    o_pack_hi[reg_idx] = fp32_to_fp16(scaled1_0, scaled1_1, dtype=mO.element_type)

            nvvm.stmatrix(
                sO_ptr
                + drain_o_stage_base
                + (value_dim_base + ov_col_offset) // 64 * (cfg.b_t * 64)
                + ov_row_coord * 64
                + swizzle_xor_128b(ov_row_coord, (value_dim_base + ov_col_offset) % 64, elem_bytes=2),
                o_pack_lo.data_ptr().load(count=4, alignment=4),
                nvvm.MMALayout.COL,
                shape=nvvm.StoreShape.M8N8,
            )
            if cutlass.const_expr(dv_halves == 2):
                nvvm.stmatrix(
                    sO_ptr
                    + drain_o_stage_base
                    + (value_dim_base + 16 + ov_col_offset) // 64 * (cfg.b_t * 64)
                    + ov_row_coord * 64
                    + swizzle_xor_128b(ov_row_coord, (value_dim_base + 16 + ov_col_offset) % 64, elem_bytes=2),
                    o_pack_hi.data_ptr().load(count=4, alignment=4),
                    nvvm.MMALayout.COL,
                    shape=nvvm.StoreShape.M8N8,
                )
            nvvm.fence_proxy("async.shared", space="cta")
            bars.mb_o_acc_done[drain_q_state_stage].arrive()
            bars.mb_o_tmastg_ready[drain_o_stage].arrive()

            # ---- Y stage: Y = W*V - state*(Beta*K) -----------------------------------
            projection_col_id = state_k_col_id
            if cutlass.const_expr(cfg.joint_state_projection):
                projection_col_id = projection_col_id + q_state_drain_index.idx * (2 * cfg.b_t)
            input_col_id = y_input_col_id

            # ---- raw V fragments, then W, then the k state acc read ------------------
            raw_v_frag_lo = nvvm.ldmatrix(
                sV_ptr
                + (value_dim_base + ov_col_offset) // 64 * (cfg.b_t * 64)
                + ov_row_coord * 64
                + swizzle_xor_128b(ov_row_coord, (value_dim_base + ov_col_offset) % 64, elem_bytes=2),
                4,
                nvvm.MMALayout.COL,
            )
            if cutlass.const_expr(dv_halves == 2):
                raw_v_frag_hi = nvvm.ldmatrix(
                    sV_ptr
                    + (value_dim_base + 16 + ov_col_offset) // 64 * (cfg.b_t * 64)
                    + ov_row_coord * 64
                    + swizzle_xor_128b(ov_row_coord, (value_dim_base + 16 + ov_col_offset) % 64, elem_bytes=2),
                    4,
                    nvvm.MMALayout.COL,
                )
            raw_w_frag_lo = nvvm.ldmatrix(
                sW_ptr
                + (value_dim_base + ov_col_offset) // 64 * (cfg.b_t * 64)
                + ov_row_coord * 64
                + swizzle_xor_128b(ov_row_coord, (value_dim_base + ov_col_offset) % 64, elem_bytes=2),
                4,
                nvvm.MMALayout.COL,
            )
            if cutlass.const_expr(dv_halves == 2):
                raw_w_frag_hi = nvvm.ldmatrix(
                    sW_ptr
                    + (value_dim_base + 16 + ov_col_offset) // 64 * (cfg.b_t * 64)
                    + ov_row_coord * 64
                    + swizzle_xor_128b(ov_row_coord, (value_dim_base + 16 + ov_col_offset) % 64, elem_bytes=2),
                    4,
                    nvvm.MMALayout.COL,
                )

            bars.mb_state_k_acc_ready.wait(state_k_acc_index.phase)
            state_k_vec_lo = nvvm.tcgen05_ld("16x256b", nvvm.make_tmem_ptr(row_lo_addr + projection_col_id, cutlass.Float32), num=2)
            if cutlass.const_expr(dv_halves == 2):
                state_k_vec_hi = nvvm.tcgen05_ld("16x256b", nvvm.make_tmem_ptr(row_hi_addr + projection_col_id, cutlass.Float32), num=2)

            y_input_pack_lo = cutlass.Array(cutlass.Int32, 4, space=cutlass.AddressSpace.rmem)
            for reg_idx in cutlass.range_constexpr(4):
                frag_pair = reg_idx * 2
                state_k_val0, state_k_val1 = state_k_vec_lo[frag_pair], state_k_vec_lo[frag_pair + 1]
                y_input_pack_lo[reg_idx] = residual_operand(
                    raw_v_frag_lo[reg_idx], state_k_val0, state_k_val1, w_word=raw_w_frag_lo[reg_idx], dtype=cfg.io_dtype
                )

            y_input_pack_hi = cutlass.Array(cutlass.Int32, 4, space=cutlass.AddressSpace.rmem)
            if cutlass.const_expr(dv_halves == 2):
                for reg_idx in cutlass.range_constexpr(4):
                    frag_pair = reg_idx * 2
                    state_k_val0, state_k_val1 = state_k_vec_hi[frag_pair], state_k_vec_hi[frag_pair + 1]
                    y_input_pack_hi[reg_idx] = residual_operand(
                        raw_v_frag_hi[reg_idx], state_k_val0, state_k_val1, w_word=raw_w_frag_hi[reg_idx], dtype=cfg.io_dtype
                    )

            nvvm.tcgen05_st("16x128b", nvvm.make_tmem_ptr(row_lo_addr + input_col_id, cutlass.Int8), y_input_pack_lo[0:4])
            if cutlass.const_expr(dv_halves == 2):
                nvvm.tcgen05_st("16x128b", nvvm.make_tmem_ptr(row_hi_addr + input_col_id, cutlass.Int8), y_input_pack_hi[0:4])
            nvvm.tcgen05_wait("store")
            state_k_acc_index = advance(state_k_acc_index, 1)
            bars.mb_y_input_ready.arrive()
            bars.mb_raw_done[raw_stage].arrive()

            # ---- U stage: acc TMEM -> packed b16 TMEM --------------------------------
            bars.mb_u_acc_ready.wait(u_acc_index.phase)
            u_acc_vals = nvvm.tcgen05_ld(
                "32x32b",
                nvvm.make_tmem_ptr(row_lo_addr + (tmem_col + cfg.tmem_u_acc_offset), cutlass.Float32),
                num=cfg.b_t,
            )

            u_input_pack = cutlass.Array(cutlass.Int32, (cfg.b_t // 2), alignment=16)
            for packed_col in cutlass.range_constexpr((cfg.b_t // 2)):
                token0 = packed_col * 2
                token1 = token0 + 1
                u_input_pack[packed_col] = fp32_to_fp16(u_acc_vals[token0], u_acc_vals[token1], dtype=cfg.io_dtype)

            nvvm.tcgen05_st(
                "32x32b",
                nvvm.make_tmem_ptr(row_lo_addr + (tmem_col + cfg.tmem_u_input_offset), cutlass.Int8),
                u_input_pack[0 : (cfg.b_t // 2)],
            )
            nvvm.tcgen05_wait("store")
            u_acc_index = advance(u_acc_index, 1)
            bars.mb_u_input_ready.arrive()

            # ---- checkpoint row, right key half: the packed operand words ------------
            if cutlass.const_expr(cfg.enable_checkpoints):
                checkpoint_row = checkpoint_phase == 0
                if cutlass.const_expr(cfg.checkpoint_after_block):
                    checkpoint_row = checkpoint_row and chunk_idx > write_start
                else:
                    checkpoint_row = checkpoint_row and chunk_idx >= write_start
                if checkpoint_row:
                    checkpoint_row_idx = checkpoint_row_count
                    checkpoint_row_stage = checkpoint_row_idx % cutlass.Int32(cfg.smem_checkpoint_stages)
                    bars.mb_checkpoint_tmastg_done[checkpoint_row_stage].wait(
                        (checkpoint_row_idx // cutlass.Int32(cfg.smem_checkpoint_stages) + cutlass.Int32(1)) % 2
                    )
                    checkpoint_row_addr = checkpoint_row_stage * cfg.checkpoint_stage_elems
                    if cutlass.const_expr(cfg.d_v == 128):
                        if cutlass.const_expr(cfg.checkpoint_dtype.width == 16):
                            right_words = []
                            for i in cutlass.range_constexpr(state_blocks_per_half, cfg.d_k // 16):
                                right_words.append(nvvm.tcgen05_ld("32x32b", nvvm.make_tmem_ptr(row_lo_addr + packed_chunk_col + i * 8, cutlass.Int32), num=8))
                        if state_row_valid:
                            for i in cutlass.range_constexpr(state_blocks_per_half, cfg.d_k // 16):
                                for g in cutlass.range_constexpr(16 // cfg.checkpoint_store_elems):
                                    dk = i * 16 + g * cfg.checkpoint_store_elems
                                    row_addr = (
                                        checkpoint_row_addr
                                        + (dk // cfg.checkpoint_box_elems) * (cfg.d_v * cfg.checkpoint_box_elems)
                                        + state_gmem_row * cfg.checkpoint_box_elems
                                        + swizzle_xor(
                                            state_gmem_row,
                                            dk % cfg.checkpoint_box_elems,
                                            row_stride=cfg.checkpoint_box_elems,
                                            elem_bytes=cfg.checkpoint_elem_bytes,
                                        )
                                    )
                                    if cutlass.const_expr(cfg.checkpoint_dtype.width == 16):
                                        row_vec = cutlass.Vector.from_elements(
                                            tuple(right_words[i - state_blocks_per_half][g * 4 + t] for t in range(4)), cutlass.Int32
                                        ).bitcast(cfg.io_dtype)
                                    elif cutlass.const_expr(cfg.checkpoint_dtype.width == 8):
                                        row_vec = fp32_to_fp8_pack(
                                            [state_vecs[i - state_blocks_per_half][g * 16 + t] for t in range(16)], dtype=cfg.checkpoint_dtype
                                        ).bitcast(cfg.checkpoint_dtype)
                                    else:
                                        row_vec = cutlass.Vector.from_elements(
                                            tuple(state_vecs[i - state_blocks_per_half][g * 4 + t] for t in range(4)), cutlass.Float32
                                        )
                                    (sCheckpoint_ptr + row_addr).store(row_vec, alignment=16)
                    else:
                        for m in cutlass.range_constexpr(cfg.d_k // 16):
                            dk = cfg.d_k // 2 + 8 * m
                            for h in cutlass.range_constexpr(2):
                                row_addr = (
                                    checkpoint_row_addr
                                    + (dk // cfg.checkpoint_box_elems) * (cfg.d_v * cfg.checkpoint_box_elems)
                                    + (pack_row + 8 * h) * cfg.checkpoint_box_elems
                                    + swizzle_xor(
                                        (pack_row + 8 * h),
                                        dk % cfg.checkpoint_box_elems + 2 * (lane_idx % 4),
                                        row_stride=cfg.checkpoint_box_elems,
                                        elem_bytes=cfg.checkpoint_elem_bytes,
                                    )
                                )
                                if cutlass.const_expr(cfg.checkpoint_dtype.width == 16):
                                    row_vec = cutlass.Vector.from_elements((packed_right[2 * m + h],), cutlass.Int32).bitcast(cfg.io_dtype)
                                elif cutlass.const_expr(cfg.checkpoint_dtype.width == 8):
                                    row_vec = cutlass.Vector.from_elements(
                                        (
                                            fp32_to_fp8x2(state_right[4 * m + 2 * h], state_right[4 * m + 2 * h + 1], dtype=cfg.checkpoint_dtype).to(
                                                cutlass.Int16
                                            ),
                                        ),
                                        cutlass.Int16,
                                    ).bitcast(cfg.checkpoint_dtype)
                                else:
                                    row_vec = cutlass.Vector.from_elements((state_right[4 * m + 2 * h], state_right[4 * m + 2 * h + 1]), cutlass.Float32)
                                (sCheckpoint_ptr + row_addr).store(row_vec, alignment=2 * cfg.checkpoint_elem_bytes)
                    nvvm.fence_proxy("async.shared", space="cta")
                    bars.mb_checkpoint_tmastg_ready[checkpoint_row_stage].arrive()
                    checkpoint_row_count = checkpoint_row_count + cutlass.Int32(1)
                checkpoint_phase = checkpoint_phase + cutlass.Int32(1)
                if checkpoint_phase == checkpoint_chunks:
                    checkpoint_phase = cutlass.Int32(0)

        if num_tile_chunks > 0:
            if cutlass.const_expr(not cfg.joint_state_projection):
                bars.mb_k_restore_acc_done[state_update_index.idx].wait(state_update_index.phase)
                state_update_index = advance(state_update_index, cfg.smem_decay_stages)
            final_o_stage = o_drain_index.idx
            final_o_stage_base = final_o_stage * (cfg.b_t * cfg.d_v)
            final_q_state_acc_stage = q_state_drain_index.idx

            bars.mb_o_acc_ready.wait(o_acc_index.phase)
            o_acc_index = advance(o_acc_index, 1)
            projection_col_id = tmem_col + cfg.tmem_q_state_acc_offset + final_q_state_acc_stage * (cfg.b_t * cutlass.const_expr(2 if cfg.joint_state_projection else 1))

            loaded_vec_lo = nvvm.tcgen05_ld("16x256b", nvvm.make_tmem_ptr(row_lo_addr + projection_col_id, cutlass.Float32), num=2)
            if cutlass.const_expr(dv_halves == 2):
                loaded_vec_hi = nvvm.tcgen05_ld("16x256b", nvvm.make_tmem_ptr(row_hi_addr + projection_col_id, cutlass.Float32), num=2)

            # ---- output store: O acc TMEM -> scaled b16 SMEM -------------------------
            o_pack_lo = cutlass.Array(cutlass.Int32, 4, space=cutlass.AddressSpace.rmem)
            o_pack_hi = cutlass.Array(cutlass.Int32, 4, space=cutlass.AddressSpace.rmem)
            for reg_idx in cutlass.range_constexpr(4):
                scaled0_0, scaled0_1 = fmul2(loaded_vec_lo[2 * reg_idx], loaded_vec_lo[2 * reg_idx + 1], scale, scale)
                o_pack_lo[reg_idx] = fp32_to_fp16(scaled0_0, scaled0_1, dtype=mO.element_type)
                if cutlass.const_expr(dv_halves == 2):
                    scaled1_0, scaled1_1 = fmul2(loaded_vec_hi[2 * reg_idx], loaded_vec_hi[2 * reg_idx + 1], scale, scale)
                    o_pack_hi[reg_idx] = fp32_to_fp16(scaled1_0, scaled1_1, dtype=mO.element_type)

            bars.mb_o_tmastg_done[final_o_stage].wait(o_drain_index.phase)
            nvvm.stmatrix(
                sO_ptr
                + final_o_stage_base
                + (value_dim_base + ov_col_offset) // 64 * (cfg.b_t * 64)
                + ov_row_coord * 64
                + swizzle_xor_128b(ov_row_coord, (value_dim_base + ov_col_offset) % 64, elem_bytes=2),
                o_pack_lo.data_ptr().load(count=4, alignment=4),
                nvvm.MMALayout.COL,
                shape=nvvm.StoreShape.M8N8,
            )
            if cutlass.const_expr(dv_halves == 2):
                nvvm.stmatrix(
                    sO_ptr
                    + final_o_stage_base
                    + (value_dim_base + 16 + ov_col_offset) // 64 * (cfg.b_t * 64)
                    + ov_row_coord * 64
                    + swizzle_xor_128b(ov_row_coord, (value_dim_base + 16 + ov_col_offset) % 64, elem_bytes=2),
                    o_pack_hi.data_ptr().load(count=4, alignment=4),
                    nvvm.MMALayout.COL,
                    shape=nvvm.StoreShape.M8N8,
                )
            nvvm.fence_proxy("async.shared", space="cta")
            bars.mb_o_acc_done[final_q_state_acc_stage].arrive()
            bars.mb_o_tmastg_ready[final_o_stage].arrive()
            o_drain_index = advance(o_drain_index, cfg.smem_o_stages)
            q_state_drain_index = advance(q_state_drain_index, cfg.tmem_q_state_acc_stages)

        if cutlass.const_expr(cfg.enable_checkpoints and cfg.checkpoint_after_block):
            if num_tile_chunks > 0:
                if (write_end % checkpoint_chunks == 0) and (write_end * cutlass.Int32(cfg.b_t) <= batch_seqlen):
                    checkpoint_row_stage = checkpoint_row_count % cutlass.Int32(cfg.smem_checkpoint_stages)
                    bars.mb_checkpoint_tmastg_done[checkpoint_row_stage].wait(
                        (checkpoint_row_count // cutlass.Int32(cfg.smem_checkpoint_stages) + cutlass.Int32(1)) % 2
                    )
                    checkpoint_row_addr = checkpoint_row_stage * cfg.checkpoint_stage_elems
                    for key_block_start in cutlass.range_constexpr(0, cfg.d_k, 32):
                        loaded = nvvm.tcgen05_ld("32x32b", nvvm.make_tmem_ptr(row_lo_addr + state_col_id + key_block_start, cutlass.Float32), num=32)
                        nvvm.tcgen05_wait("load")
                        if state_row_valid:
                            for g in cutlass.range_constexpr(32 // cfg.checkpoint_store_elems):
                                dk = key_block_start + g * cfg.checkpoint_store_elems
                                row_addr = (
                                    checkpoint_row_addr
                                    + (dk // cfg.checkpoint_box_elems) * (cfg.d_v * cfg.checkpoint_box_elems)
                                    + state_gmem_row * cfg.checkpoint_box_elems
                                    + swizzle_xor(
                                        state_gmem_row, dk % cfg.checkpoint_box_elems, row_stride=cfg.checkpoint_box_elems, elem_bytes=cfg.checkpoint_elem_bytes
                                    )
                                )
                                if cutlass.const_expr(cfg.checkpoint_dtype.width == 16):
                                    row_vec = cutlass.Vector.from_elements(
                                        tuple(fp32_to_fp16(loaded[g * 8 + 2 * t], loaded[g * 8 + 2 * t + 1], dtype=cfg.io_dtype) for t in range(4)),
                                        cutlass.Int32,
                                    ).bitcast(cfg.io_dtype)
                                elif cutlass.const_expr(cfg.checkpoint_dtype.width == 8):
                                    row_vec = fp32_to_fp8_pack([loaded[g * 16 + t] for t in range(16)], dtype=cfg.checkpoint_dtype).bitcast(
                                        cfg.checkpoint_dtype
                                    )
                                else:
                                    row_vec = cutlass.Vector.from_elements(tuple(loaded[g * 4 + t] for t in range(4)), cutlass.Float32)
                                (sCheckpoint_ptr + row_addr).store(row_vec, alignment=16)
                    nvvm.fence_proxy("async.shared", space="cta")
                    bars.mb_checkpoint_tmastg_ready[checkpoint_row_stage].arrive()
                    bars.mb_checkpoint_tmastg_ready[checkpoint_row_stage].arrive()
                    checkpoint_row_count = checkpoint_row_count + cutlass.Int32(1)

        final_dst = cutlass.Int32(-1) if cutlass.const_expr(cfg.implicit_piece_heads) else mWorkItems[tile_idx, WORK_ITEM_FINAL_DST]
        # ---- the next item, ahead of this item's final-state store: its ticket and its row ----
        if cutlass.const_expr(cfg.implicit_piece_heads):
            # The one-wave chain assigns exactly one piece/head pair to each CTA.
            next_tile = total_tiles
        elif cutlass.const_expr(cfg.level_plan):
            level_entry = level_order_entry(tile_idx, mLevelOrder)
            hands_over = level_entry > cutlass.Int32(0)
            next_tile = tile_idx
            if not hands_over:
                next_tile, scheduler_state = scheduler_next_tile(cfg, bars, sScheduler, scheduler_state, elect_one, rz)
                ahead = decode_work_item(cfg, next_tile if next_tile < total_tiles else tile_idx, mWorkItems)
        else:
            next_tile, scheduler_state = scheduler_next_tile(cfg, bars, sScheduler, scheduler_state, elect_one, rz)
            ahead = decode_work_item(cfg, next_tile if next_tile < total_tiles else tile_idx, mWorkItems)

        # ---- final state store: TMEM -> GMEM -----------------------------------------
        if cutlass.const_expr(mState_out is not None):
            if batch_seqlen > 0:
                if final_dst >= 0:
                    final_row = final_dst
                    if cutlass.const_expr(mFinalIndices is not None):
                        final_row = cutlass.Int32(mFinalIndices[final_dst])
                    if cutlass.const_expr(cfg.state_io_coalesced and mState_out.element_type == cutlass.Float32):
                        final_rows = [
                            (mState_out.iterator + mState_out.layout((final_row, head_o, xfer_gmem_row + g * xfer_rows + v_offset, 0))).raw_ptr()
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
                        if cutlass.const_expr(cfg.level_plan):
                            if hands_over:
                                level_set(level_entry, mScheduler, False, cfg.max_active_clusters if cfg.steep_mode == STEEP_EXACT else 0)
                    else:
                        state_vw = 16 // (mState_out.element_type.width // 8)
                        state_dst = (mState_out.iterator + mState_out.layout((final_row, head_o, state_gmem_row + v_offset, 0))).raw_ptr()
                        for key_block_start in cutlass.range_constexpr(0, cfg.d_k, 32):
                            loaded = nvvm.tcgen05_ld(
                                "32x32b",
                                nvvm.make_tmem_ptr(row_lo_addr + (tmem_col + cfg.tmem_state_acc_offset + key_block_start), cutlass.Float32),
                                num=32,
                            )

                            for g in cutlass.range_constexpr(32 // state_vw):
                                if state_row_valid:
                                    (state_dst + key_block_start + g * state_vw).store(
                                        cutlass.Vector.from_elements(
                                            tuple(loaded[g * state_vw + t].to(mState_out.element_type) for t in range(state_vw)),
                                            mState_out.element_type,
                                        ),
                                        alignment=16,
                                    )
            else:
                if state_row_valid and final_dst >= 0:
                    final_row = final_dst
                    if cutlass.const_expr(mFinalIndices is not None):
                        final_row = cutlass.Int32(mFinalIndices[final_dst])
                    seed_row = batch_idx
                    if cutlass.const_expr(mSeedIndices is not None):
                        seed_row = cutlass.Int32(mSeedIndices[batch_idx])
                    if cutlass.const_expr(cfg.has_composed):
                        is_boundary = batch_idx == cutlass.Int32(0)
                    for key_block_start in cutlass.range_constexpr(0, cfg.d_k, 32):
                        for col in cutlass.range_constexpr(32):
                            key_dim = key_block_start + col
                            if cutlass.const_expr(cfg.has_composed):
                                value = cutlass.Float32(0.0)
                                if cutlass.const_expr(cfg.state_table):
                                    value = mState_init[seed_row, head_o // cfg.state_head_divisor, state_gmem_row + v_offset, key_dim].to(cutlass.Float32)
                                value = mComposed[cutlass.Int32(0), head_o, state_gmem_row + v_offset, key_dim] if is_boundary else value
                                mState_out[final_row, head_o, state_gmem_row + v_offset, key_dim] = value.to(mState_out.element_type)
                            elif cutlass.const_expr(cfg.use_initial_state):
                                mState_out[final_row, head_o, state_gmem_row + v_offset, key_dim] = mState_init[
                                    seed_row, head_o // cfg.state_head_divisor, state_gmem_row + v_offset, key_dim
                                ].to(mState_out.element_type)
                            else:
                                mState_out[final_row, head_o, state_gmem_row + v_offset, key_dim] = cutlass.Float32(0.0).to(mState_out.element_type)
        if cutlass.const_expr(cfg.level_plan):
            # ---- the ticket of an item that handed its state over: behind its set ----
            if hands_over:
                next_tile, scheduler_state = scheduler_next_tile(cfg, bars, sScheduler, scheduler_state, elect_one, rz)
                ahead = decode_work_item(cfg, next_tile if next_tile < total_tiles else tile_idx, mWorkItems, cu_seqlens if cutlass.const_expr(cfg.implicit_piece_heads) else None, cfg.implicit_piece_heads)
        global_chunk_base += num_tile_chunks
        tile_idx = next_tile

    bars.mb_tmem_done[0].arrive()


@cute.jit
def build_descs_body(
    widx,
    base_q,
    base_k,
    base_v,
    base_gate,
    base_beta,
    base_w,
    base_o,
    base_checkpoint,
    desc_workspace: cute.Tensor,
    cu_seqlens: cute.Tensor,
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    gate: cute.Tensor,
    beta: cute.Tensor,
    w: cute.Tensor,
    o: cute.Tensor,
    state_checkpoints: cute.Tensor | None,
    n_batch: cutlass.Int32,
    checkpoint_every_n: cutlass.Int32,
    checkpoint_after_block: cutlass.Constexpr[bool] = False,
    checkpoint_row_base=None,
    reuse_full_extent: cutlass.Constexpr[bool] = False,
) -> None:
    """Per-batch descriptor-array build, one warp per array (warp ``i``
    emits array ``i`` and release-fences its slots; heads are load
    coordinates, so only the sequence base and token extent are patched per
    slot). Runs inside the prologue kernel after its order pass; warps past
    the array count fall through the widx guards."""
    arr_words = n_batch * cutlass.Int32(TENSOR_MAP_QWORDS)
    sub0 = cute.make_tensor(desc_workspace.iterator, cute.make_layout((arr_words,), stride=(1,)))
    sub1 = cute.make_tensor(desc_workspace.iterator + arr_words, cute.make_layout((arr_words,), stride=(1,)))
    sub2 = cute.make_tensor(desc_workspace.iterator + 2 * arr_words, cute.make_layout((arr_words,), stride=(1,)))
    sub3 = cute.make_tensor(desc_workspace.iterator + 3 * arr_words, cute.make_layout((arr_words,), stride=(1,)))
    sub4 = cute.make_tensor(desc_workspace.iterator + 4 * arr_words, cute.make_layout((arr_words,), stride=(1,)))
    sub5 = cute.make_tensor(desc_workspace.iterator + 5 * arr_words, cute.make_layout((arr_words,), stride=(1,)))
    sub6 = cute.make_tensor(desc_workspace.iterator + 6 * arr_words, cute.make_layout((arr_words,), stride=(1,)))
    sub7 = cute.make_tensor(desc_workspace.iterator + 7 * arr_words, cute.make_layout((arr_words,), stride=(1,)))

    if widx == 0:
        emit_seq_descs(base_q, sub0, cu_seqlens, q, n_batch, 2, lanes=32, reuse_full_extent=reuse_full_extent)
        nvvm.fence_proxy_release(nvvm.MemScope.GPU, from_proxy=nvvm.Proxy.GENERIC, to_proxy=nvvm.Proxy.TENSORMAP)
    if widx == 1:
        emit_seq_descs(base_k, sub1, cu_seqlens, k, n_batch, 2, lanes=32, reuse_full_extent=reuse_full_extent)
        nvvm.fence_proxy_release(nvvm.MemScope.GPU, from_proxy=nvvm.Proxy.GENERIC, to_proxy=nvvm.Proxy.TENSORMAP)
    if widx == 2:
        emit_seq_descs(base_v, sub2, cu_seqlens, v, n_batch, 2, lanes=32, reuse_full_extent=reuse_full_extent)
        nvvm.fence_proxy_release(nvvm.MemScope.GPU, from_proxy=nvvm.Proxy.GENERIC, to_proxy=nvvm.Proxy.TENSORMAP)
    if widx == 3:
        emit_seq_descs(base_gate, sub3, cu_seqlens, gate, n_batch, 2, lanes=32, reuse_full_extent=reuse_full_extent)
        nvvm.fence_proxy_release(nvvm.MemScope.GPU, from_proxy=nvvm.Proxy.GENERIC, to_proxy=nvvm.Proxy.TENSORMAP)
    if widx == 4:
        emit_seq_descs(base_beta, sub4, cu_seqlens, beta, n_batch, 2, lanes=32, reuse_full_extent=reuse_full_extent)
        nvvm.fence_proxy_release(nvvm.MemScope.GPU, from_proxy=nvvm.Proxy.GENERIC, to_proxy=nvvm.Proxy.TENSORMAP)
    if widx == 5:
        emit_seq_descs(base_w, sub5, cu_seqlens, w, n_batch, 2, lanes=32, reuse_full_extent=reuse_full_extent)
        nvvm.fence_proxy_release(nvvm.MemScope.GPU, from_proxy=nvvm.Proxy.GENERIC, to_proxy=nvvm.Proxy.TENSORMAP)
    if widx == 6:
        emit_seq_descs(base_o, sub6, cu_seqlens, o, n_batch, 2, lanes=32, reuse_full_extent=reuse_full_extent)
        nvvm.fence_proxy_release(nvvm.MemScope.GPU, from_proxy=nvvm.Proxy.GENERIC, to_proxy=nvvm.Proxy.TENSORMAP)
    if cutlass.const_expr(state_checkpoints is not None):
        if widx == 7:
            emit_checkpoint_seq_descs(
                base_checkpoint,
                sub7,
                cu_seqlens,
                state_checkpoints,
                n_batch,
                checkpoint_every_n,
                2,
                lanes=32,
                after_block=checkpoint_after_block,
                row_base=checkpoint_row_base,
            )
            nvvm.fence_proxy_release(nvvm.MemScope.GPU, from_proxy=nvvm.Proxy.GENERIC, to_proxy=nvvm.Proxy.TENSORMAP)


@cute.kernel
def frost_gdn2_prefill_prologue(
    b_t: cutlass.Constexpr[int],
    tiles_per_head: cutlass.Constexpr[int],
    base_q: cutlass.GridConstant[cuda.tensor_map.TensorMap],
    base_k: cutlass.GridConstant[cuda.tensor_map.TensorMap],
    base_v: cutlass.GridConstant[cuda.tensor_map.TensorMap],
    base_gate: cutlass.GridConstant[cuda.tensor_map.TensorMap],
    base_beta: cutlass.GridConstant[cuda.tensor_map.TensorMap],
    base_w: cutlass.GridConstant[cuda.tensor_map.TensorMap],
    base_o: cutlass.GridConstant[cuda.tensor_map.TensorMap],
    base_checkpoint: cutlass.GridConstant[cuda.tensor_map.TensorMap],
    desc_workspace: cute.Tensor,
    cu_seqlens: cute.Tensor,
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    gate: cute.Tensor,
    beta: cute.Tensor,
    w: cute.Tensor,
    o: cute.Tensor,
    state_checkpoints: cute.Tensor | None,
    mCount: cute.Tensor,
    mWorkItems: cute.Tensor,
    mScheduler: cute.Tensor,
    n_batch: cutlass.Int32,
    checkpoint_every_n: cutlass.Int32,
    n_items: cutlass.Int32,
    item_base: cutlass.Int32,
    mItemLimit: Optional[cute.Tensor] = None,
    mTailEnable: Optional[cute.Tensor] = None,
    checkpoint_after_block: cutlass.Constexpr[bool] = False,
    gate_sms: cutlass.Constexpr[int] = 0,
    gate_chain_pieces: cutlass.Constexpr[int] = 0,
    gate_tail: cutlass.Constexpr[bool] = True,
    level_blocks: cutlass.Constexpr[int] = 0,
    mLevelOrder: Optional[cute.Tensor] = None,
    level_group: cutlass.Constexpr[int] = 1,
    mPoolRows: Optional[cute.Tensor] = None,
) -> None:
    """Two-CTA prologue. Block 0 synthesizes and LPT-orders the uncut work-item table and zeroes the
    scheduler rings via :func:`order_body`; block 1 builds the per-batch
    TMA-descriptor arrays via :func:`build_descs_body`, one warp per array.  With ``level_blocks`` > 0 block 0 writes the levelled table
    (:func:`level_order_body`) and a third CTA its closing parts (:func:`level_closing_body`)."""
    if cutlass.const_expr(USE_PDL):
        wait_on_dependent_grids()
    tidx, _, _ = cute.arch.thread_idx()
    tidx = cutlass.Int32(tidx)
    widx = tidx // cutlass.Int32(32)
    bidx = cutlass.Int32(cute.arch.block_idx()[0])
    if bidx == cutlass.Int32(0):
        sKey = cutlass.Array(cutlass.Int32, ORDER_CAPACITY, space=cutlass.AddressSpace.smem, alignment=16)
        sIdx = cutlass.Array(cutlass.Int32, ORDER_CAPACITY, space=cutlass.AddressSpace.smem, alignment=16)
        sSpread = cutlass.Array(cutlass.Int32, 2, space=cutlass.AddressSpace.smem, alignment=8)
        n_heads_out = cutlass.Int32(gate.shape[1])
        if cutlass.const_expr(tiles_per_head > 1):
            n_heads_out = n_heads_out * cutlass.Int32(tiles_per_head)
        if cutlass.const_expr(mItemLimit is not None):
            if cutlass.const_expr(gate_sms > 0):
                gate_body(ORDER_THREADS, tidx, n_heads_out, gate_sms, cu_seqlens, mItemLimit, gate_chain_pieces, gate_tail)
            n_items = cutlass.Int32(mItemLimit[1])
        if cutlass.const_expr(mTailEnable is not None):
            n_items = n_items if cutlass.Int32(mTailEnable[0]) != cutlass.Int32(0) else cutlass.Int32(0)
        if cutlass.const_expr(level_blocks > 0):
            sVerdict = cutlass.Array(cutlass.Int32, 1, space=cutlass.AddressSpace.smem, alignment=8)
            level_order_body(
                b_t,
                ORDER_THREADS,
                ORDER_ELEMENTS,
                level_blocks,
                level_group,
                tidx,
                n_heads_out,
                n_items,
                n_batch,
                cutlass.Int32(q.shape[0]),
                cu_seqlens,
                mCount,
                mWorkItems,
                mScheduler,
                sKey,
                sIdx,
                sSpread,
                sVerdict,
                mLevelOrder=mLevelOrder,
                mPoolRows=mPoolRows,
            )
        else:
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
                item_base=item_base,
            )
    else:
        if cutlass.const_expr(level_blocks > 0):
            if bidx != cutlass.Int32(1):
                sRank = cutlass.Array(cutlass.Int32, level_blocks, space=cutlass.AddressSpace.smem, alignment=16)
                sVerdict = cutlass.Array(cutlass.Int32, 1, space=cutlass.AddressSpace.smem, alignment=8)
                n_heads_out = cutlass.Int32(gate.shape[1])
                if cutlass.const_expr(tiles_per_head > 1):
                    n_heads_out = n_heads_out * cutlass.Int32(tiles_per_head)
                level_closing_body(
                    b_t,
                    ORDER_THREADS,
                    level_blocks,
                    level_group,
                    tidx,
                    n_heads_out,
                    n_items,
                    n_batch,
                    cutlass.Int32(q.shape[0]),
                    cu_seqlens,
                    mCount,
                    mWorkItems,
                    sRank,
                    sVerdict,
                    mLevelOrder=mLevelOrder,
                    mPoolRows=mPoolRows,
                )
                widx = cutlass.Int32(ORDER_THREADS)
        build_descs_body(
            widx,
            base_q,
            base_k,
            base_v,
            base_gate,
            base_beta,
            base_w,
            base_o,
            base_checkpoint,
            desc_workspace,
            cu_seqlens,
            q,
            k,
            v,
            gate,
            beta,
            w,
            o,
            state_checkpoints,
            n_batch,
            checkpoint_every_n,
            checkpoint_after_block=checkpoint_after_block,
        )


@cute.jit
def prologue(
    io_dtype: cutlass.Constexpr,
    b_t: cutlass.Constexpr[int],
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    gate: cute.Tensor,
    beta: cute.Tensor,
    w: cute.Tensor,
    o: cute.Tensor,
    state_checkpoints: cute.Tensor | None,
    cu_seqlens: cute.Tensor,
    work_count: cute.Tensor,
    work_items: cute.Tensor,
    scheduler_counter: cute.Tensor,
    tensormap_workspace: cute.Tensor,
    checkpoint_every_n: cutlass.Int32,
    stream: cuda_driver.CUstream,
    tiles_per_head: cutlass.Constexpr[int] = 1,
    item_limit=None,
    item_base=None,
    item_limit_word=None,
    tail_enable=None,
    checkpoint_after_block: cutlass.Constexpr[bool] = False,
    checkpoint_box_elems: cutlass.Constexpr[int] = 0,
    gate_sms: cutlass.Constexpr[int] = 0,
    gate_chain_pieces: cutlass.Constexpr[int] = 0,
    gate_tail: cutlass.Constexpr[bool] = True,
    level_blocks: cutlass.Constexpr[int] = 0,
    level_order: Optional[cute.Tensor] = None,
    level_group: cutlass.Constexpr[int] = 1,
    level_pool_rows: Optional[cute.Tensor] = None,
):
    """One-launch prologue. Synthesizes and LPT-orders the uncut work items and builds the 8
    per-batch TMA-descriptor arrays (q, k, v, gate, beta, w, o,
    state_checkpoints) into ``tensormap_workspace``.

    Launched on every execute.  Each descriptor folds the sequence base
    (from ``cu_seqlens``) and the head offset into GLOBAL_ADDRESS (Int64)
    and caps the token GLOBAL_DIM to the sequence length, so the main
    kernel's coordinates are sequence-relative and tail chunks clip in
    hardware.  The checkpoint descriptor is 3-D ``(dv, dk, entry)`` over the
    packed ``[total_checkpoints, HO, DV, DK]`` series; its per-sequence entry
    offsets ((seqlen-1)//N, prefix-summed) are derived on device and its
    entry extent is capped per sequence, so checkpoint store coordinates are
    sequence-local."""
    h_q = q.shape[1]
    h_k = k.shape[1]
    h_v = v.shape[1]
    n_heads_out = gate.shape[1]
    batch_size = cu_seqlens.shape[0] - 1
    d_k = q.shape[2]
    d_v = v.shape[2]
    bytes_per_element = io_dtype.width // 8
    box_elems = 128 // bytes_per_element
    seqlen = q.shape[0]

    q_headed = cute.make_tensor(q.iterator, cute.make_layout((d_k, h_q, seqlen), stride=(1, q.stride[1], q.stride[0])))
    k_headed = cute.make_tensor(k.iterator, cute.make_layout((d_k, h_k, seqlen), stride=(1, k.stride[1], k.stride[0])))
    v_headed = cute.make_tensor(v.iterator, cute.make_layout((d_v, h_v, seqlen), stride=(1, v.stride[1], v.stride[0])))
    gate_headed = cute.make_tensor(gate.iterator, cute.make_layout((d_k, n_heads_out, seqlen), stride=(1, gate.stride[1], gate.stride[0])))
    beta_headed = cute.make_tensor(beta.iterator, cute.make_layout((d_k, n_heads_out, seqlen), stride=(1, beta.stride[1], beta.stride[0])))
    w_headed = cute.make_tensor(w.iterator, cute.make_layout((d_v, n_heads_out, seqlen), stride=(1, w.stride[1], w.stride[0])))
    o_headed = cute.make_tensor(o.iterator, cute.make_layout((d_v, n_heads_out, seqlen), stride=(1, o.stride[1], o.stride[0])))

    swizzle = cuda.TensorMapSwizzle.s128b
    base_q = cuda.create_tensor_map_tiled_from_view(q_headed, box_dims=(box_elems, 1, b_t), stride_order=(0, 1, 2), swizzle=swizzle)
    base_k = cuda.create_tensor_map_tiled_from_view(k_headed, box_dims=(box_elems, 1, b_t), stride_order=(0, 1, 2), swizzle=swizzle)
    base_v = cuda.create_tensor_map_tiled_from_view(v_headed, box_dims=(box_elems, 1, b_t), stride_order=(0, 1, 2), swizzle=swizzle)
    gate_box_elems = 128 // (gate.element_type.width // 8)
    base_gate = cuda.create_tensor_map_tiled_from_view(gate_headed, box_dims=(gate_box_elems, 1, b_t), stride_order=(0, 1, 2), swizzle=swizzle)
    base_beta = cuda.create_tensor_map_tiled_from_view(beta_headed, box_dims=(box_elems, 1, b_t), stride_order=(0, 1, 2), swizzle=swizzle)
    base_w = cuda.create_tensor_map_tiled_from_view(w_headed, box_dims=(box_elems, 1, b_t), stride_order=(0, 1, 2), swizzle=swizzle)
    base_o = cuda.create_tensor_map_tiled_from_view(o_headed, box_dims=(box_elems, 1, b_t), stride_order=(0, 1, 2), swizzle=swizzle)

    base_checkpoint = base_o
    if cutlass.const_expr(state_checkpoints is not None):
        checkpoint_view = cute.make_tensor(
            state_checkpoints.iterator,
            cute.make_layout(
                (state_checkpoints.shape[3], state_checkpoints.shape[2], state_checkpoints.shape[0], n_heads_out),
                stride=(state_checkpoints.stride[3], state_checkpoints.stride[2], state_checkpoints.stride[0], state_checkpoints.stride[1]),
            ),
        )
        checkpoint_elem_bytes = state_checkpoints.element_type.width // 8
        checkpoint_box_width = checkpoint_box_elems
        if cutlass.const_expr(checkpoint_box_elems == 0):
            checkpoint_box_width = 128 // checkpoint_elem_bytes
        if cutlass.const_expr(checkpoint_box_width * checkpoint_elem_bytes == 64):
            checkpoint_swizzle_mode = cuda.TensorMapSwizzle.s64b
        else:
            checkpoint_swizzle_mode = swizzle
        base_checkpoint = cuda.create_tensor_map_tiled_from_view(
            checkpoint_view,
            box_dims=(checkpoint_box_width, d_v // tiles_per_head, 1, 1),
            stride_order=(0, 1, 2, 3),
            swizzle=checkpoint_swizzle_mode,
        )
    n_items = cutlass.Int32(n_heads_out * tiles_per_head) * cutlass.Int32(batch_size)
    if cutlass.const_expr(item_limit is not None):
        n_items = item_limit
    base_item = cutlass.Int32(0)
    if cutlass.const_expr(item_base is not None):
        base_item = item_base
    frost_gdn2_prefill_prologue(
        b_t,
        tiles_per_head,
        base_q,
        base_k,
        base_v,
        base_gate,
        base_beta,
        base_w,
        base_o,
        base_checkpoint,
        tensormap_workspace,
        cu_seqlens,
        q,
        k,
        v,
        gate,
        beta,
        w,
        o,
        state_checkpoints,
        work_count,
        work_items,
        scheduler_counter,
        cutlass.Int32(batch_size),
        checkpoint_every_n,
        n_items,
        base_item,
        item_limit_word,
        tail_enable,
        checkpoint_after_block,
        gate_sms,
        gate_chain_pieces,
        gate_tail,
        level_blocks,
        level_order,
        level_group,
        level_pool_rows,
    ).launch(grid=(3 if cutlass.const_expr(level_blocks > 0) else 2, 1, 1), block=(ORDER_THREADS, 1, 1), stream=stream, use_pdl=USE_PDL)


@cute.jit
def host(
    cfg: cutlass.Constexpr,
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    raw_gate: cute.Tensor,
    a_log: cute.Tensor | None,
    dt_bias: cute.Tensor | None,
    beta: cute.Tensor,
    w: cute.Tensor,
    cu_seqlens: cute.Tensor,
    initial_state: cute.Tensor | None,
    composed: cute.Tensor | None,
    out: cute.Tensor,
    final_state: cute.Tensor | None,
    seed_indices: cute.Tensor | None,
    final_indices: cute.Tensor | None,
    work_items: cute.Tensor | None,
    work_count: cute.Tensor | None,
    scheduler_counter: cute.Tensor,
    tensormap_workspace: cute.Tensor,
    checkpoint_every_n_tokens: cutlass.Int32,
    scale: cutlass.Float32,
    stream,
    level_order: cute.Tensor | None = None,
    entry_guard_words: cute.Tensor | None = None,
) -> None:
    heads_out = cutlass.Int32(raw_gate.shape[1])
    if cutlass.const_expr(cfg.tiles_per_head > 1):
        heads_out = heads_out * cutlass.Int32(cfg.tiles_per_head)
    k_ratio = cute.FastDivmodDivisorV2(heads_out // cutlass.Int32(k.shape[1]))
    q_ratio = cute.FastDivmodDivisorV2(heads_out // cutlass.Int32(q.shape[1]))
    v_ratio = cute.FastDivmodDivisorV2(heads_out // cutlass.Int32(v.shape[1]))
    num_sequences = 1 if cutlass.const_expr(cfg.sequence_tensormap) else cu_seqlens.shape[0] - 1

    # ---- launch ----------------------------------------------------------------------
    grid_shape = (cutlass.min(cutlass.Int32(cfg.max_active_clusters), cutlass.max(cutlass.Int32(work_items.shape[0]), cutlass.Int32(1))), 1, 1)
    for launch_idx in cutlass.range_constexpr(2 if cfg.steep_mode == STEEP_FAST else 1):
        frost_gdn2_prefill(
            cfg if launch_idx == 0 else dataclasses.replace(cfg, steep_mode=STEEP_EXACT),
            q_ratio,
            k_ratio,
            v_ratio,
            tensormap_workspace,
            cutlass.Int32(num_sequences),
            q,
            k,
            v,
            raw_gate,
            a_log,
            dt_bias,
            beta,
            w,
            cu_seqlens,
            initial_state,
            composed,
            out,
            final_state,
            seed_indices,
            final_indices,
            work_items,
            work_count,
            scheduler_counter,
            scale,
            checkpoint_every_n_tokens,
            cutlass.Int32(0),
            level_order if cutlass.const_expr(cfg.level_plan) else None,
            entry_guard_words,
        ).launch(
            grid=grid_shape,
            block=(cfg.threads_per_cta, 1, 1),
            stream=stream,
            use_pdl=USE_PDL,
            min_blocks_per_mp=1,
        )


@cute.kernel
def frost_gdn2_prefill(
    cfg: cutlass.Constexpr,
    q_ratio: cute.FastDivmodDivisorV2,
    k_ratio: cute.FastDivmodDivisorV2,
    v_ratio: cute.FastDivmodDivisorV2,
    tensormap_workspace: cute.Tensor,
    n_desc: cutlass.Int32,
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mGate: cute.Tensor,
    mA_log: cute.Tensor | None,
    mDt_bias: cute.Tensor | None,
    mBeta: cute.Tensor,
    mW: cute.Tensor,
    cu_seqlens: cute.Tensor,
    mState_init: cute.Tensor | None,
    mComposed: cute.Tensor | None,
    mO: cute.Tensor,
    mState_out: cute.Tensor | None,
    mSeedIndices: cute.Tensor | None,
    mFinalIndices: cute.Tensor | None,
    mWorkItems: cute.Tensor,
    mCount: cute.Tensor,
    mScheduler: cute.Tensor,
    scale: cutlass.Float32,
    checkpoint_every_n_tokens: cutlass.Int32,
    rz_arg: cutlass.Int32,
    mLevelOrder: cute.Tensor | None,
    mEntryGuardWords: cute.Tensor | None = None,
) -> None:
    """BT=16 GDN-2 forward kernel (persistent); grid
    `(min(tiles, SM count), 1, 1)`.  Every warp role runs a tile-scheduler
    loop over the tiles (one packed sequence/head each, or one split-K work
    item), iterating its chunks in order.  Source heads follow
    repeat_interleave, head_x = head_idx // X_RATIO.
    """
    rz = release_zero(rz_arg)
    early_setup = cutlass.const_expr(USE_PDL and cfg.defer_query and cfg.steep_mode == STEEP_OFF)
    if cutlass.const_expr(not early_setup):
        if cutlass.const_expr(USE_PDL):
            wait_on_dependent_grids()
        steep_exit_unless_flagged(cfg, mScheduler)

    tidx, _, _ = cute.arch.thread_idx()
    bidx = cute.arch.block_idx()[0]
    num_ctas = cute.arch.grid_dim()[0]
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane_idx = tidx % cfg.threads_per_warp

    if cutlass.const_expr(not early_setup):
        total_tiles = mCount[0]
        if total_tiles == 0:
            nvvm.exit()
    # per-batch TMA-descriptor arrays (heads are load coordinates): [Q, K, V, Gate, Beta, W, O]
    desc_base_words = tensormap_workspace.iterator.raw_ptr()
    arr_words = n_desc * cutlass.Int32(TENSOR_MAP_QWORDS)
    desc_q_base = desc_base_words
    desc_k_base = desc_base_words + arr_words
    desc_v_base = desc_base_words + cutlass.Int32(2) * arr_words
    desc_gate_base = desc_base_words + cutlass.Int32(3) * arr_words
    desc_beta_base = desc_base_words + cutlass.Int32(4) * arr_words
    desc_w_base = desc_base_words + cutlass.Int32(5) * arr_words
    desc_o_base = desc_base_words + cutlass.Int32(6) * arr_words
    desc_checkpoint_base = desc_base_words + cutlass.Int32(7) * arr_words

    SMEM = cutlass.AddressSpace.smem
    bars = make_bars(cfg)
    sTmem_base = cutlass.Array(cutlass.Int32, 1, space=SMEM, alignment=4)
    sScheduler = cutlass.Array(cutlass.Int32, cfg.scheduler_stages, space=SMEM, alignment=16)
    # steep key channels (common/steep_decay.py): per CG0 group the scan's ballot words, last-token decay factors and
    # k inverse norms; per decay stage the tile's ballot words and the KK / A corrections
    sSteepScan = cutlass.Array(cutlass.Int32, cfg.steep_scan_cosize, space=SMEM, alignment=16)
    sSteepLast = cutlass.Array(cutlass.Float32, cfg.steep_last_cosize, space=SMEM, alignment=16)
    sSteepNorm = cutlass.Array(cutlass.Float32, cfg.steep_norm_cosize, space=SMEM, alignment=16)
    sSteepTile = cutlass.Array(cutlass.Int32, cfg.steep_tile_cosize, space=SMEM, alignment=16)
    sSteepCorr = cutlass.Array(cutlass.Float32, cfg.steep_corr_cosize, space=SMEM, alignment=16)
    sK_decay_raw = cutlass.Array(cfg.io_dtype, cfg.k_decay_cosize * cutlass.const_expr(2 if cfg.joint_state_projection else 1), space=SMEM, alignment=cfg.buffer_align_bytes)
    if cutlass.const_expr(cfg.joint_state_projection):
        sQ_decay_raw = sK_decay_raw
    else:
        sQ_decay_raw = cutlass.Array(cfg.io_dtype, cfg.q_decay_cosize, space=SMEM, alignment=cfg.buffer_align_bytes)
    sK_restore_raw = cutlass.Array(cfg.io_dtype, cfg.k_restore_cosize, space=SMEM, alignment=cfg.buffer_align_bytes)
    sIntermediate_raw = cutlass.Array(cfg.io_dtype, cfg.intermediate_cosize, space=SMEM, alignment=cfg.buffer_align_bytes)
    sQ_raw = cutlass.Array(mQ.element_type, cfg.q_cosize, space=SMEM, alignment=cfg.buffer_align_bytes)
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
    sO_raw = cutlass.Array(
        mO.element_type,
        cfg.o_cosize,
        space=SMEM,
        alignment=cfg.buffer_align_bytes,
    )
    sBeta_raw = cutlass.Array(mBeta.element_type, cfg.beta_cosize, space=SMEM, alignment=cfg.buffer_align_bytes)
    sW_raw = cutlass.Array(mW.element_type, cfg.w_cosize, space=SMEM, alignment=cfg.buffer_align_bytes)
    if cutlass.const_expr(cfg.state_io_coalesced):
        sStateXfer_raw = cutlass.Array(
            cfg.state_dtype,
            len(cfg.compute_group_1_warp_ids) * STATE_XFER_ROWS * STATE_XFER_COLS[cfg.state_dtype.width // 8],
            space=SMEM,
            alignment=cfg.buffer_align_bytes,
        )
    else:
        sStateXfer_raw = None
    sCheckpoint_raw = (
        cutlass.Array(cfg.checkpoint_dtype, cfg.smem_checkpoint_stages * cfg.checkpoint_stage_elems, space=SMEM, alignment=cfg.buffer_align_bytes)
        if cutlass.const_expr(cfg.enable_checkpoints)
        else sO_raw
    )
    sK_decay = SmemTile(
        base=sK_decay_raw,
        elems_per_stage=(cfg.d_k * cfg.b_t * cutlass.const_expr(2 if cfg.joint_state_projection else 1)),
        stages=cfg.smem_decay_stages,
        leading_byte_offset=16,
        stride_byte_offset=1024,
        layout=nvvm.Tcgen05SmemSwizzle.SWIZZLE_128B,
    )
    sQ_decay = SmemTile(
        base=sQ_decay_raw,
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
            for stage in cutlass.range_constexpr(cfg.smem_raw_bar_stages):
                bars.mb_raw_ready[stage].init()
            for stage in cutlass.range_constexpr(cfg.smem_raw_stages):
                bars.mb_raw_done[stage].init()
                bars.mb_gate_exchange_ready[stage].init()
    elif warp_idx == cfg.tcgen05_mma_warp_id:
        if elect_one:
            bars.mb_o_acc_ready.init()
            for stage in cutlass.range_constexpr(cfg.tmem_q_state_acc_stages):
                bars.mb_o_acc_done[stage].init()
            bars.mb_state_k_acc_ready.init()
            bars.mb_u_acc_ready.init()
            bars.mb_state_input_cg1_ready.init()
            bars.mb_state_input_cg0_ready.init()
            for stage in cutlass.range_constexpr(cfg.smem_decay_stages):
                bars.mb_decay_tcgen05_done[stage].init()
                bars.mb_decay_register_mma_done[stage].init()
                bars.mb_k_restore_acc_done[stage].init()
                bars.mb_state_acc_cg0_done[stage].init()
            bars.mb_y_input_ready.init()
            bars.mb_u_input_ready.init()
            bars.mb_tmem_done[0].init()
    elif warp_idx == cfg.register_mma_warp_id:
        if elect_one:
            for stage in cutlass.range_constexpr(cfg.smem_intermediate_stages):
                bars.mb_t_inv_ready[stage].init()
                bars.mb_a_ready[stage].init()
                bars.mb_intermediate_done[stage].init()
            for stage in cutlass.range_constexpr(cfg.qk_scale_ready_stages):
                bars.mb_qk_scale_ready[stage].init()
            for stage in cutlass.range_constexpr(cfg.smem_decay_stages):
                bars.mb_k_decay_inv_cg0_ready[stage].init()
    elif warp_idx == cfg.epilogue_warp_id:
        if elect_one:
            for stage in cutlass.range_constexpr(cfg.smem_o_stages):
                bars.mb_o_tmastg_ready[stage].init()
                bars.mb_o_tmastg_done[stage].init()
            if cutlass.const_expr(not cfg.single_wave):
                for stage in cutlass.range_constexpr(cfg.scheduler_stages):
                    bars.mb_scheduler_ready[stage].init()
                    bars.mb_scheduler_done[stage].init()
            if cutlass.const_expr(cfg.enable_checkpoints):
                for stage in cutlass.range_constexpr(cfg.smem_checkpoint_stages):
                    bars.mb_checkpoint_tmastg_ready[stage].init()
                    bars.mb_checkpoint_tmastg_done[stage].init()
    nvvm.fence_mbarrier_init()
    nvvm.barrier_cta_sync(0, thread_count=cfg.threads_per_cta)

    if cutlass.const_expr(early_setup):
        wait_on_dependent_grids()
        steep_exit_unless_flagged(cfg, mScheduler)
        total_tiles = mCount[0]
        if total_tiles == 0:
            nvvm.exit()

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
            sBeta_raw,
            sGate_raw,
            sK_raw,
            sQ_raw,
            sV_raw,
            sW_raw,
            desc_q_base,
            desc_k_base,
            desc_v_base,
            desc_gate_base,
            desc_beta_base,
            desc_w_base,
            bars,
            q_ratio=q_ratio,
            k_ratio=k_ratio,
            v_ratio=v_ratio,
            mLevelOrder=mLevelOrder,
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
            sQ_decay,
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
            lane_idx,
            mO,
            sK_inv_raw,
            sO_raw,
            sIntermediate_raw,
            sQ_decay_raw,
            sCheckpoint_raw,
            sSteepTile,
            sSteepCorr,
            desc_o_base,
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
            mQ,
            mA_log,
            mDt_bias,
            sK_inv_raw,
            sBeta_raw,
            sGate_exchange_raw,
            sGate_load_ptr,
            sK_raw,
            sQ_raw,
            sK_decay_raw,
            sK_restore_raw,
            sQ_decay_raw,
            sCheckpoint_raw,
            sSteepScan,
            sSteepLast,
            sSteepNorm,
            sSteepTile,
            sSteepCorr,
            mScheduler,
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
            mState_init,
            mComposed,
            mSeedIndices,
            mFinalIndices,
            mO,
            sO_raw,
            sV_raw,
            sW_raw,
            sCheckpoint_raw,
            sGate_exchange_raw,
            sStateXfer_raw,
            checkpoint_every_n_tokens,
            scale,
            bars,
            rz,
            mScheduler=mScheduler,
            mLevelOrder=mLevelOrder,
            mEntryGuardWords=mEntryGuardWords,
        )


@dataclass
class Gdn2PrefillCfg:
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
    l2norm: bool
    safe_gate: bool
    gate_scale_log2: float
    beta_sigmoid: bool
    allow_neg_eigval: bool
    beta_guard: bool
    max_active_clusters: int
    d_k: int
    d_v: int
    state_head_divisor: int = 1
    log_gate: bool = True
    tiles_per_head: int = 1
    state_table: bool = True
    has_composed: bool = False
    state_io_coalesced: bool = False
    state_live_lanes: int = 32
    level_plan: bool = False
    level_group: int = 1
    single_wave: bool = False
    sequence_tensormap: bool = False
    implicit_piece_heads: int = 0
    joint_state_projection: bool = False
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
    smem_raw_bar_stages: int = 0  # ready-ring mbar depth: raw rounded up to even
    smem_checkpoint_stages: int = 1
    checkpoint_dtype: Type[cutlass.Numeric] = None
    checkpoint_box_elems: int = 64
    checkpoint_stage_elems: int = 0
    checkpoint_elem_bytes: int = 2
    checkpoint_store_elems: int = 8
    checkpoint_after_block: bool = False
    smem_o_stages: int = CFG.SMEM_O_STAGES
    smem_decay_stages: int = CFG.SMEM_DECAY_STAGES
    smem_intermediate_stages: int = CFG.SMEM_INTERMEDIATE_STAGES
    qk_scale_ready_stages: int = CFG.QK_SCALE_READY_STAGES
    tmem_q_state_acc_stages: int = CFG.TMEM_Q_STATE_ACC_STAGES

    # ---- TMEM column offsets (state doubles as the final state acc) ------------------
    tmem_state_acc_offset: int = 0
    tmem_state_input_offset: int = 0
    defer_query: bool = False
    state_input_stages: int = 1
    tmem_q_state_acc_offset: int = 0
    tmem_state_k_acc_offset: int = 0
    tmem_u_acc_offset: int = 0
    tmem_y_input_offset: int = 0
    tmem_u_input_offset: int = 0

    # ---- SMEM buffer cosizes ---------------------------------------------------------
    q_cosize: int = 0
    k_cosize: int = 0
    v_cosize: int = 0
    gate_cosize: int = 0
    gate_stage_elems: int = 0
    gate_exchange_stages: int = 0
    gate_exchange_cosize: int = 0
    beta_cosize: int = 0
    w_cosize: int = 0
    k_inv_cosize: int = 0
    k_decay_cosize: int = 0
    q_decay_cosize: int = 0
    k_restore_cosize: int = 0
    o_cosize: int = 0

    # ---- TMA transaction bytes per stage ---------------------------------------------
    tma_q_bytes: int = 0
    tma_k_bytes: int = 0
    tma_gate_bytes: int = 0
    tma_beta_bytes: int = 0
    tma_v_bytes: int = 0
    tma_w_bytes: int = 0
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
    checkpoint_dtype=None,
    checkpoint_after_block: bool = False,
    l2norm: bool,
    safe_gate: bool,
    gate_scale_log2: float,
    beta_sigmoid: bool,
    allow_neg_eigval: bool,
    beta_guard: bool = False,
    max_active_clusters: int,
    d_k: int,
    d_v: int,
    log_gate: bool = True,
    tiles_per_head: int = 1,
    state_table: bool | None = None,
    has_composed: bool = False,
    level_plan: bool = False,
    level_group: int = 1,
    single_wave: bool = False,
    defer_query: bool = False,
) -> Gdn2PrefillCfg:
    """Build the per-compile ``Gdn2PrefillCfg`` (io_dtype in {Float16, BFloat16});
    fills the derived TMEM column offsets and SMEM buffer cosizes.  ``tiles_per_head`` > 1 runs every gate head as
    ``tiles_per_head`` tiles of ``d_v`` value columns each (the d_v split)."""
    cfg = Gdn2PrefillCfg(
        io_dtype=io_dtype,
        state_dtype=state_dtype,
        gate_dtype=gate_dtype,
        use_initial_state=use_initial_state,
        state_table=use_initial_state if state_table is None else bool(state_table),
        has_composed=bool(has_composed),
        store_final_state=store_final_state,
        enable_checkpoints=enable_checkpoints,
        l2norm=l2norm,
        safe_gate=safe_gate,
        log_gate=log_gate,
        gate_scale_log2=gate_scale_log2,
        beta_sigmoid=beta_sigmoid,
        allow_neg_eigval=allow_neg_eigval,
        beta_guard=beta_guard,
        max_active_clusters=max_active_clusters,
        d_k=d_k,
        d_v=d_v,
        tiles_per_head=tiles_per_head,
        level_plan=bool(level_plan),
        level_group=int(level_group) if level_plan else 1,
        single_wave=bool(single_wave),
    )
    cfg.checkpoint_dtype = io_dtype if checkpoint_dtype is None else checkpoint_dtype
    cfg.checkpoint_after_block = bool(enable_checkpoints and checkpoint_after_block)
    cfg.checkpoint_box_elems = min(128 // (cfg.checkpoint_dtype.width // 8), d_k)
    cfg.checkpoint_elem_bytes = cfg.checkpoint_dtype.width // 8
    cfg.checkpoint_store_elems = 16 // cfg.checkpoint_elem_bytes
    cfg.checkpoint_stage_elems = cfg.d_k * cfg.d_v
    if enable_checkpoints:
        cfg.smem_raw_stages = 3
        cfg.smem_checkpoint_stages = 1 if cfg.checkpoint_dtype.width == 32 else 2
    cfg.smem_raw_bar_stages = cfg.smem_raw_stages + (cfg.smem_raw_stages % 2)
    cfg.state_live_lanes = 32 if d_v == 128 else 16
    cfg.state_io_coalesced = bool(state_dtype == cutlass.Float32 and d_k % 32 == 0 and d_v in (64, 128) and (use_initial_state or store_final_state))
    if level_plan and not (
        cfg.state_io_coalesced
        and use_initial_state
        and cfg.state_table
        and store_final_state
        and not has_composed
        and not enable_checkpoints
        and tiles_per_head == 1
    ):
        raise ValueError(
            "level_plan runs a tile as two items that hand the fp32 state over through its stored row: it needs a build with an fp32 "
            "state table that is stored back in the coalesced order (d_k a multiple of 32, d_v 64 or 128), no composed state, no "
            "checkpoints, one tile per head"
        )
    cfg.threads_per_cta = 16 * cfg.threads_per_warp
    cfg.cg0_threads_per_group = cfg.cg0_warps_per_group * cfg.threads_per_warp
    cfg.tmem_user_threads = (1 + len(cfg.compute_group_1_warp_ids) + len(cfg.compute_group_0_warp_ids)) * cfg.threads_per_warp
    if cfg.cg0_warps_per_group != len(cfg.compute_group_1_warp_ids):
        raise ValueError("the state halves are packed by one CG0 group and by CG1: their warp counts must match")

    cfg.tmem_state_input_offset = cfg.tmem_state_acc_offset + cfg.d_k
    cfg.defer_query = defer_query and d_k == d_v == 128 and single_wave and not (enable_checkpoints or store_final_state or has_composed or level_plan)
    cfg.state_input_stages = 2 if cfg.defer_query else 1
    cfg.tmem_q_state_acc_offset = cfg.tmem_state_input_offset + cfg.state_input_stages * (cfg.d_k // 2)
    cfg.tmem_state_k_acc_offset = cfg.tmem_q_state_acc_offset + cfg.tmem_q_state_acc_stages * cfg.b_t
    cfg.tmem_u_acc_offset = cfg.tmem_state_k_acc_offset + cfg.b_t
    cfg.tmem_y_input_offset = cfg.tmem_u_acc_offset + cfg.b_t
    cfg.tmem_u_input_offset = cfg.tmem_y_input_offset + (cfg.b_t // 2)
    assert (cfg.tmem_u_input_offset + (cfg.b_t // 2)) <= 512

    cfg.q_cosize = cfg.smem_raw_stages * cfg.d_k * cfg.b_t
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
    cfg.beta_cosize = cfg.smem_raw_stages * cfg.d_k * cfg.b_t
    cfg.w_cosize = cfg.smem_raw_stages * cfg.d_v * cfg.b_t
    cfg.k_inv_cosize = cfg.smem_decay_stages * cfg.b_t * cfg.d_k
    cfg.k_decay_cosize = cfg.smem_decay_stages * cfg.d_k * cfg.b_t
    cfg.q_decay_cosize = cfg.smem_decay_stages * cfg.d_k * cfg.b_t
    cfg.k_restore_cosize = cfg.smem_decay_stages * cfg.d_k * cfg.b_t
    cfg.o_cosize = cfg.smem_o_stages * cfg.b_t * cfg.d_v
    cfg.intermediate_cosize = cfg.smem_intermediate_stages * 2 * cfg.b_t * cfg.b_t
    cfg.tma_q_bytes = cfg.d_k * cfg.b_t * (cfg.io_dtype.width // 8)
    cfg.tma_k_bytes = cfg.d_k * cfg.b_t * (cfg.io_dtype.width // 8)
    cfg.tma_gate_bytes = cfg.d_k * cfg.b_t * (cfg.gate_dtype.width // 8)
    cfg.tma_beta_bytes = cfg.d_k * cfg.b_t * (cfg.io_dtype.width // 8)
    cfg.tma_v_bytes = cfg.d_v * cfg.b_t * (cfg.io_dtype.width // 8)
    cfg.tma_w_bytes = cfg.d_v * cfg.b_t * (cfg.io_dtype.width // 8)
    cfg.steep_mode = steep_mode_for(cfg.io_dtype, cfg.l2norm, cfg.safe_gate, cfg.gate_scale_log2, cfg.b_t)
    steep = cfg.steep_mode != STEEP_OFF
    cfg.steep_scan_cosize = cfg.cg0_group_count * 2 * cfg.cg0_warps_per_group if steep else 1
    cfg.steep_last_cosize = cfg.cg0_group_count * cfg.d_k if steep else 1
    cfg.steep_norm_cosize = cfg.cg0_group_count * cfg.b_t if steep else 1
    cfg.steep_tile_cosize = cfg.smem_decay_stages * cfg.cg0_warps_per_group if steep else 1
    cfg.steep_corr_cosize = cfg.smem_decay_stages * 2 * cfg.b_t * cfg.b_t if steep else 1
    return cfg


TENSORMAP_DESC_ARRAYS = 8  # per-batch runtime TMA descriptors: Q, K, V, Gate, Beta, W, O, Checkpoint


# ---------------------------------------------------------------------------


frost_gdn2_prefill_prologue.set_name_prefix("cudnn", remove_cutlass_symbol=False)
frost_gdn2_prefill.set_name_prefix("cudnn", remove_cutlass_symbol=False)
