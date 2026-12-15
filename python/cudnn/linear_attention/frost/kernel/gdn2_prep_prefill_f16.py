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
Prep-fed chunked Gated Delta Net 2 (GDN-2) prefill for SM100 / SM103 / SM107: the BT = 16 recurrence over the records of
gdn2_prep_f16 (K decay k_decay with the erase gate folded in, Q decay q_decay, T, A, diag), one
CTA per (sequence, head, d_v half) at the tile counts where the slot budget is 2, with optional per-chunk state-checkpoint output.

Algorithm overview (per chunk c, tokens [cC, (c+1)C); the erase gate Beta and the chunk inverse are folded into the
records; W is the per-value write gate):
  Inputs : k_decay[BT,DK], q_decay[BT,DK], T[BT,DK], A[BT,BT], diag[DK] = exp2(g[BT-1,:]), V[BT,DV], W[BT,DV]
  State  : S_prev[DK,DV]  (recurrent state, held in TMEM, fp32 carry; a b16 copy is the state GEMMs' A operand)
  K*state GEMM   : KS[BT,DV]  = k_decay @ S_prev
  Q*state GEMM   : QS[BT,DV]  = q_decay @ S_prev
  Y              : Y = W .* V - KS                                (b16, the U input slot; BF16: fp32 residual, then one Y rounding)
  KV update GEMM : S_upd[DK,DV] = T^T @ Y                         (the T record in the K restore slot; left then right key half)
  QKV GEMM       : O_acc[BT,DV] = QS + A @ Y
  Epilogue:
    O[BT,DV]  = scale * O_acc                          (drained to SMEM, TMA-stored)
    S_next    = diag .* S_prev + S_upd                 (per-channel decay of the state in TMEM, then the update)

SMEM layout (stage counts live in gdn2_prefill_config.py and build_cfg; sizes at DK = 128, DV = 64, bf16 io):
  Buffer                       Size (B)  Stages
  V / W (raw)                  2 x 2048       8
  diag (fp32)                       512       8
  k_decay / q_decay / T records  3 x 4096       4
  A (intermediate)               1024       4
  O store                          2048       2
  checkpoint staging              16384       2    <-- enable_checkpoints only
  scheduler ticket ring               4       8    <-- next-tile publish ring
  state scratch (per CG2 warp)     2048       1    <-- fp32 states: the coalesced state I/O of common/state_io.py

TMEM layout (512 columns allocated):
  Buffer                  Cols
  state                   128     <-- DKxDV fp32 (doubles as the final state acc)
  state input              64     <-- b16 state staging (K*state / Q*state A operand)
  Q*state / O acc      2 x 16     <-- BTxDV fp32, 2-stage ring
  K*state acc              16
  U input                   8     <-- b16 packed Y

Warp assignments (16 warps = 512 threads):
  warps 0-3     : CG0 - left state half of every chunk: b16 pack, fp32 decay, checkpoint rows
  warps 4-7     : CG1 - the O drain: O acc -> scaled b16 SMEM
  warps 8-11    : CG2 - state seed, right state half, Y = W .* V - KS, checkpoint rows, final state
  warp  12      : scheduler warp - the scheduler protocol only
  warp  13      : MMA warp       - every tcgen05 GEMM; TMEM lifecycle
  warp  14      : TMA load warp  - V, W and the five records
  warp  15      : epilogue warp  - O and checkpoint TMA stores
"""

from dataclasses import dataclass
from typing import NamedTuple, Optional, Type

import cuda.bindings.driver as cuda_driver
from cudnn.frost.tile_dsl.consume import consume_then_arrive, release_zero

import cutlass
import cutlass.experimental.cuda as cuda
import cutlass.experimental.primitives as nvvm
import cutlass.cute as cute

from ..common.split_k import ORDER_CAPACITY, ORDER_ELEMENTS, ORDER_THREADS, WORK_ITEM_FINAL_DST, decode_head, decode_work_item, order_body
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
from ..common.thd import TENSOR_MAP_QWORDS, emit_checkpoint_seq_descs, emit_seq_descs, emit_tile_seq_descs
from . import gdn2_prep_f16
from .gdn_tinv_f16 import emit_tinv_rows
from .gdn2_prefill_config import CFG

from cudnn.frost.tile_dsl.barrier import (
    wait_on_dependent_grids,
    advance,
    MBarrier,
    PipelineState,
    Producer,
)
from cudnn.frost.tile_dsl.handles import MmaDesc, SmemTile, tma_slice_runtime_desc
from cudnn.frost.tile_dsl.mma import desc_opaque, mma_ts_step
from cudnn.frost.tile_dsl.swizzle import swizzle_xor, swizzle_xor_128b
from cudnn.frost.tile_dsl.tma import tma_load_tile, tma_store_commit, tma_store_tile, tma_store_wait, tma_tensormap_acquire
from cudnn.frost.tile_dsl.pointwise import opaque_i32, fmul2, opaque_f32_zero, fp32_to_fp16, fp32_to_fp8_pack, fp32_to_fp8x2

from ..common.residual import residual_operand
from cudnn.frost.pdl import graph_pdl_default

USE_PDL = graph_pdl_default()

DEFAULT_GATE_LOWER_BOUND: float = -5.0


class Gdn2PrefillBars(NamedTuple):
    """Every inter-warp handoff as an ``MBarrier`` over its ring."""

    mb_raw_ready: MBarrier
    mb_raw_done: MBarrier

    mb_o_acc_ready: MBarrier
    mb_o_acc_done: MBarrier
    mb_state_k_acc_ready: MBarrier

    mb_state_input_cg2_ready: MBarrier
    mb_state_input_cg0_ready: MBarrier
    mb_u_input_ready: MBarrier

    mb_intermediate_done: MBarrier
    mb_k_decay_inv_cg0_ready: MBarrier
    mb_decay_tcgen05_done: MBarrier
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

    CG0_WARPS = len(cfg.compute_group_0_warp_ids)
    CG2_WARPS = len(cfg.compute_group_2_warp_ids)
    CG1_WARPS = len(cfg.compute_group_1_warp_ids)

    return Gdn2PrefillBars(
        mb_raw_ready=MBarrier(alloc(cfg.smem_raw_bar_stages), try_wait=True, stages=cfg.smem_raw_bar_stages, init_count=1, producer=Producer.TMA_LOAD),
        mb_raw_done=MBarrier(
            alloc(cfg.smem_raw_stages),
            try_wait=True,
            stages=cfg.smem_raw_stages,
            init_count=(CG0_WARPS + CG2_WARPS) * cfg.threads_per_warp,
            producer=Producer.THREAD,
        ),
        mb_o_acc_ready=MBarrier(
            alloc(cfg.tmem_q_state_acc_stages), try_wait=True, stages=cfg.tmem_q_state_acc_stages, init_count=1, producer=Producer.MMA_COMMIT
        ),
        mb_o_acc_done=MBarrier(
            alloc(cfg.tmem_q_state_acc_stages),
            try_wait=True,
            stages=cfg.tmem_q_state_acc_stages,
            init_count=CG1_WARPS * cfg.threads_per_warp,
            producer=Producer.THREAD,
        ),
        mb_state_k_acc_ready=MBarrier(alloc(1), try_wait=True, stages=1, init_count=1, producer=Producer.MMA_COMMIT),
        mb_state_input_cg2_ready=MBarrier(alloc(1), try_wait=True, stages=1, init_count=CG2_WARPS * cfg.threads_per_warp, producer=Producer.THREAD),
        mb_state_input_cg0_ready=MBarrier(alloc(1), try_wait=True, stages=1, init_count=CG0_WARPS * cfg.threads_per_warp, producer=Producer.THREAD),
        mb_u_input_ready=MBarrier(alloc(1), try_wait=True, stages=1, init_count=(CG2_WARPS + CG0_WARPS) * cfg.threads_per_warp, producer=Producer.THREAD),
        mb_intermediate_done=MBarrier(
            alloc(cfg.smem_intermediate_stages), try_wait=True, stages=cfg.smem_intermediate_stages, init_count=1, producer=Producer.MMA_COMMIT
        ),
        mb_k_decay_inv_cg0_ready=MBarrier(alloc(cfg.smem_decay_stages), try_wait=True, stages=cfg.smem_decay_stages, init_count=1, producer=Producer.TMA_LOAD),
        mb_decay_tcgen05_done=MBarrier(alloc(cfg.smem_decay_stages), try_wait=True, stages=cfg.smem_decay_stages, init_count=1, producer=Producer.MMA_COMMIT),
        mb_k_restore_acc_done=MBarrier(alloc(cfg.smem_decay_stages), try_wait=True, stages=cfg.smem_decay_stages, init_count=1, producer=Producer.MMA_COMMIT),
        mb_state_acc_cg0_done=MBarrier(alloc(cfg.smem_decay_stages), try_wait=True, stages=cfg.smem_decay_stages, init_count=1, producer=Producer.MMA_COMMIT),
        mb_tmem_done=MBarrier(alloc(1), try_wait=True, stages=1, init_count=(CG2_WARPS + CG1_WARPS) * cfg.threads_per_warp, producer=Producer.THREAD),
        mb_o_tmastg_ready=MBarrier(
            alloc(cfg.smem_o_stages), try_wait=True, stages=cfg.smem_o_stages, init_count=CG1_WARPS * cfg.threads_per_warp, producer=Producer.THREAD
        ),
        mb_o_tmastg_done=MBarrier(alloc(cfg.smem_o_stages), try_wait=True, stages=cfg.smem_o_stages, init_count=1, producer=Producer.THREAD),
        mb_checkpoint_tmastg_ready=MBarrier(
            alloc(cfg.smem_checkpoint_stages),
            try_wait=True,
            stages=cfg.smem_checkpoint_stages,
            init_count=(CG0_WARPS + CG2_WARPS) * cfg.threads_per_warp,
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


@cute.jit
def scheduler_publish_next(cfg, bars, sScheduler, mScheduler, scheduler_state, num_ctas, elect_one):
    """TMA-LDG-warp side: pull the next tile off the global ticket, publish it."""
    bars.mb_scheduler_done[scheduler_state.idx].wait(scheduler_state.phase)
    if elect_one:
        fetched = cutlass.Int32(nvvm.atomicrmw("add", mScheduler.iterator, cutlass.Int32(1), mem_order="relaxed", syncscope="gpu"))
        sScheduler[scheduler_state.idx] = num_ctas + fetched
    nvvm.bar_warp_sync(cute.arch.FULL_MASK)
    next_tile = sScheduler[scheduler_state.idx]
    if elect_one:
        bars.mb_scheduler_ready[scheduler_state.idx].arrive()
    return next_tile, advance(scheduler_state, cfg.scheduler_stages)


@cute.jit
def scheduler_next_tile(cfg, bars, sScheduler, scheduler_state, elect_one, rz):
    """Consumer side: read the TMA-LDG warp's published next tile."""
    bars.mb_scheduler_ready[scheduler_state.idx].wait(scheduler_state.phase)
    next_tile = sScheduler[scheduler_state.idx]
    consume_then_arrive(bars.mb_scheduler_done[scheduler_state.idx], next_tile, rz)
    return next_tile, advance(scheduler_state, cfg.scheduler_stages)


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
    sO_raw,
    sCheckpoint_raw,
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

    global_chunk_base = cutlass.Int32(0)
    scheduler_state = PipelineState.start(phase=0)
    tile_idx = cutlass.Int32(bidx)
    while tile_idx < total_tiles:
        batch_idx, head_idx, batch_start, batch_end, batch_seqlen, batch_num_chunks, write_start, write_end, compute_start, compute_end = decode_work_item(
            cfg, tile_idx, mWorkItems
        )
        head_o, v_offset = decode_head(cfg, head_idx)
        o_slot = batch_idx * cutlass.Int32(TENSOR_MAP_QWORDS)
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

            # ---- checkpoint + O store: checkpoint first ------------------------------
            if local_chunk > 0:
                output_chunk = chunk_idx - cutlass.Int32(1)
                output_chunk_start = output_chunk * cfg.b_t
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
                    tma_store_wait(0)
                    if nvvm.elect_sync():
                        bars.mb_o_tmastg_done[o_stage].arrive()

        # ---- last computed chunk store -----------------------------------------------
        if num_tile_chunks > 0:
            output_chunk = write_end - cutlass.Int32(1)
            last_global_chunk = global_chunk_base + num_tile_chunks - cutlass.Int32(1)
            output_chunk_start = output_chunk * cfg.b_t
            o_stage = last_global_chunk % cfg.smem_o_stages
            bars.mb_o_tmastg_ready[o_stage].wait((last_global_chunk // cfg.smem_o_stages) % 2)
            o_slice = tma_slice_runtime_desc(desc_o_slot, v_offset, head_o, output_chunk_start)
            tma_store_tile(sO_tma[o_stage], o_slice, acquire=False)
            tma_store_commit()
            tma_store_wait(0)
            if nvvm.elect_sync():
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
def scheduler_warp(
    cfg,
    total_tiles,
    bidx,
    cu_seqlens,
    mWorkItems,
    sScheduler,
    bars,
    rz,
) -> None:
    """Scheduler warp role (warp 12): the scheduler protocol only."""
    nvvm.setmaxregister(cfg.num_regs_other, nvvm.SetMaxRegisterAction.DECREASE)
    elect_one = nvvm.elect_sync()
    scheduler_state = PipelineState.start(phase=0)
    tile_idx = cutlass.Int32(bidx)
    while tile_idx < total_tiles:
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
    state_input_ptr = nvvm.make_tmem_ptr(tmem_base + cfg.tmem_state_input_offset, cutlass.Int8)
    state_k_acc_ptr = nvvm.make_tmem_ptr(tmem_base + cfg.tmem_state_k_acc_offset, cutlass.Float32)
    u_input_ptr = nvvm.make_tmem_ptr(tmem_base + cfg.tmem_u_input_offset, cutlass.Int8)
    state_dst_cg0_ptr = nvvm.make_tmem_ptr(tmem_base + cfg.tmem_state_acc_offset, cutlass.Float32)
    state_update_n = cutlass.const_expr(cfg.d_k // 2 if cfg.d_k // 2 >= 64 else cfg.d_k)
    state_update_split = cutlass.const_expr(state_update_n < cfg.d_k)
    k_restore_right_bytes = cutlass.const_expr(cfg.b_t * 128)
    state_dst_cg2_ptr = nvvm.make_tmem_ptr(tmem_base + cfg.tmem_state_acc_offset + state_update_n, cutlass.Float32)
    state_input_cg2_index = PipelineState.start(phase=0)
    state_input_cg0_index = PipelineState.start(phase=0)
    u_input_index = PipelineState.start(phase=0)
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
    tile_idx = cutlass.Int32(bidx)
    while tile_idx < total_tiles:
        batch_idx, head_idx, batch_start, batch_end, batch_seqlen, batch_num_chunks, write_start, write_end, compute_start, compute_end = decode_work_item(
            cfg, tile_idx, mWorkItems
        )
        num_tile_chunks = write_end - compute_start
        if cutlass.const_expr(cfg.use_initial_state):
            seed_state = compute_start == 0
        for local_chunk in cutlass.range(num_tile_chunks, unroll=1):
            global_chunk_base + local_chunk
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
            desc_a = desc_opaque(sIntermediate_stage.desc())
            q_state_acc_ptr = nvvm.make_tmem_ptr(tmem_base + cfg.tmem_q_state_acc_offset + q_state_acc_stage * cfg.b_t, cutlass.Float32)

            # ---- k state = state(T) @ K decay^T --------------------------------------
            bars.mb_k_decay_inv_cg0_ready[decay_stage].wait(k_decay_ready.phase)
            k_decay_ready = advance(k_decay_ready, cfg.smem_decay_stages)
            if have_state:
                bars.mb_state_input_cg0_ready.wait(state_input_cg0_index.phase)
                state_input_cg0_index = advance(state_input_cg0_index, 1)

                for f in cutlass.range_constexpr(bmm_state_k_decay_desc.num_k_steps):
                    if cutlass.const_expr(f == STATE_K_STEPS_CG0):
                        bars.mb_state_input_cg2_ready.wait(state_input_cg2_index.phase)
                        state_input_cg2_index = advance(state_input_cg2_index, 1)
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

            # ---- q state = state(T) @ Q decay^T --------------------------------------
            bars.mb_o_acc_done[q_state_acc_stage].wait(o_acc_free.phase)
            o_acc_free = advance(o_acc_free, cfg.tmem_q_state_acc_stages)
            if have_state:
                for s in cutlass.range_constexpr(bmm_state_q_decay_desc.num_subtiles_B):
                    for k in cutlass.range_constexpr(bmm_state_q_decay_desc.sps_B):
                        mma_ts_step(
                            bmm_state_q_decay_desc,
                            state_input_ptr.subview(s * STATE_A_SEG),
                            desc_q_decay + s * STATE_B_SEG,
                            q_state_acc_ptr,
                            k,
                            cutlass.Boolean(s + k > 0),
                            issue_mma=elect_one,
                        )

            if elect_one:
                bars.mb_decay_tcgen05_done[decay_stage].arrive(cta_group=1)

            # ---- final state += U(T) @ K restore, left then right key half -----------
            bars.mb_u_input_ready.wait(u_input_index.phase)
            u_input_index = advance(u_input_index, 1)
            mma_ts_step(bmm_u_k_restore_desc, u_input_ptr, desc_k_restore, state_dst_cg0_ptr, 0, have_state, issue_mma=elect_one)
            if elect_one:
                bars.mb_state_acc_cg0_done[decay_stage].arrive(cta_group=1)
            if cutlass.const_expr(state_update_split):
                mma_ts_step(bmm_u_k_restore_desc, u_input_ptr, desc_k_restore_right, state_dst_cg2_ptr, 0, have_state, issue_mma=elect_one)
            if elect_one:
                bars.mb_k_restore_acc_done[decay_stage].arrive(cta_group=1)

            # ---- O += U(T) @ A -------------------------------------------------------
            mma_ts_step(bmm_u_a_desc, u_input_ptr, desc_a, q_state_acc_ptr, 0, have_state, issue_mma=elect_one)
            intermediate_ready = advance(intermediate_ready, cfg.smem_intermediate_stages)
            if elect_one:
                bars.mb_o_acc_ready[q_state_acc_stage].arrive(cta_group=1)
                bars.mb_intermediate_done[intermediate_stage].arrive(cta_group=1)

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
    sGate_raw,
    sV_raw,
    sW_raw,
    desc_v_base,
    desc_gate_base,
    desc_w_base,
    desc_k_decay_base,
    desc_q_decay_base,
    desc_t_base,
    desc_a_base,
    desc_diag_base,
    sK_decay_raw,
    sQ_decay_raw,
    sK_restore_raw,
    sIntermediate_raw,
    bars,
    v_ratio,
) -> None:
    """TMA-LDG warp role (warp 14). Persistent scheduler loop issuing the per-chunk V and W loads and the five records of
    gdn2_prep_f16 (k_decay -> K decay, q_decay -> Q decay, T -> K restore, A -> the A slot, diag -> the gate stage)."""
    nvvm.setmaxregister(cfg.num_regs_other, nvvm.SetMaxRegisterAction.DECREASE)

    raw_index = PipelineState.start(phase=1)
    raw_bar_index = PipelineState.start(phase=0)
    scheduler_state = PipelineState.start(phase=1)

    elect_one = nvvm.elect_sync()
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
    cutlass.const_expr(128 // (cfg.gate_dtype.width // 8))
    sGate_tma = SmemTile(
        base=sGate_raw,
        elems_per_stage=(cfg.gate_cosize // cfg.smem_raw_stages),
        stages=cfg.smem_raw_stages,
        leading_byte_offset=0,
        stride_byte_offset=0,
        layout=0,
        tma_loads_per_tile=(1),
        tma_granu_elems=(cfg.d_k),
        tma_subtile_stride_elems=(cfg.b_t * 32),
    )
    bytes_per_element = cfg.io_dtype.width // 8
    sK_decay_tma = SmemTile(
        base=sK_decay_raw,
        elems_per_stage=(cfg.d_k * cfg.b_t),
        stages=cfg.smem_decay_stages,
        leading_byte_offset=0,
        stride_byte_offset=0,
        layout=0,
        tma_loads_per_tile=(cfg.d_k // 64),
        tma_granu_elems=64,
        tma_subtile_stride_elems=(cfg.b_t * 64),
    )
    sQ_decay_tma = SmemTile(
        base=sQ_decay_raw,
        elems_per_stage=(cfg.d_k * cfg.b_t),
        stages=cfg.smem_decay_stages,
        leading_byte_offset=0,
        stride_byte_offset=0,
        layout=0,
        tma_loads_per_tile=(cfg.d_k // 64),
        tma_granu_elems=64,
        tma_subtile_stride_elems=(cfg.b_t * 64),
    )
    sK_restore_tma = SmemTile(
        base=sK_restore_raw,
        elems_per_stage=(cfg.d_k * cfg.b_t),
        stages=cfg.smem_decay_stages,
        leading_byte_offset=0,
        stride_byte_offset=0,
        layout=0,
        tma_loads_per_tile=(cfg.d_k // 64),
        tma_granu_elems=64,
        tma_subtile_stride_elems=(cfg.b_t * 64),
    )
    sA_tma = SmemTile(
        base=sIntermediate_raw,
        elems_per_stage=(2 * cfg.b_t * cfg.b_t),
        stages=cfg.smem_intermediate_stages,
        leading_byte_offset=0,
        stride_byte_offset=0,
        layout=0,
        tma_loads_per_tile=1,
        tma_granu_elems=(cfg.b_t * cfg.b_t),
        tma_subtile_stride_elems=0,
    )
    cum_chunk_base = cutlass.Int32(0)
    tile_idx = cutlass.Int32(bidx)
    while tile_idx < total_tiles:
        batch_idx, head_idx, batch_start, batch_end, batch_seqlen, batch_num_chunks, write_start, write_end, compute_start, compute_end = decode_work_item(
            cfg, tile_idx, mWorkItems
        )
        head_o, v_offset = decode_head(cfg, head_idx)
        head_v = head_idx // v_ratio
        slot = batch_idx * cutlass.Int32(TENSOR_MAP_QWORDS)
        desc_v_slot = (desc_v_base + slot).tospace(cutlass.AddressSpace.generic)
        (desc_gate_base + slot).tospace(cutlass.AddressSpace.generic)
        desc_w_slot = (desc_w_base + slot).tospace(cutlass.AddressSpace.generic)
        desc_k_decay_slot = (desc_k_decay_base + slot).tospace(cutlass.AddressSpace.generic)
        desc_q_decay_slot = (desc_q_decay_base + slot).tospace(cutlass.AddressSpace.generic)
        desc_t_slot = (desc_t_base + slot).tospace(cutlass.AddressSpace.generic)
        desc_a_slot = (desc_a_base + slot).tospace(cutlass.AddressSpace.generic)
        desc_diag_slot = (desc_diag_base + slot).tospace(cutlass.AddressSpace.generic)
        if elect_one:
            tma_tensormap_acquire(desc_k_decay_slot)
            tma_tensormap_acquire(desc_q_decay_slot)
            tma_tensormap_acquire(desc_t_slot)
            tma_tensormap_acquire(desc_a_slot)
            tma_tensormap_acquire(desc_diag_slot)
            tma_tensormap_acquire(desc_v_slot)
            tma_tensormap_acquire(desc_w_slot)
        for chunk_idx in cutlass.range(compute_start, write_end, 1, unroll=1):
            chunk_start = chunk_idx * cfg.b_t

            # ---- V + W + diag record: one transaction barrier per stage --------------
            bars.mb_raw_done[raw_index.idx].wait(raw_index.phase)
            if elect_one:
                bars.mb_raw_ready[raw_bar_index.idx].arrive(n_bytes=cfg.tma_v_bytes + cfg.tma_w_bytes + cfg.tma_gate_bytes)
            raw_ready_ptr = bars.mb_raw_ready[raw_bar_index.idx].smem_ptr
            v_slice = tma_slice_runtime_desc(desc_v_slot, v_offset, head_v, chunk_start)
            tma_load_tile(sV_tma[raw_index.idx], v_slice, raw_ready_ptr, acquire=False)
            w_slice = tma_slice_runtime_desc(desc_w_slot, v_offset, head_o, chunk_start)
            tma_load_tile(sW_tma[raw_index.idx], w_slice, raw_ready_ptr, acquire=False)

            chunk_count = cutlass.Uint32(cum_chunk_base + (chunk_idx - compute_start))
            decay_stage = cutlass.Int32(chunk_count % cfg.smem_decay_stages)
            decay_free_parity = cutlass.Int32(((chunk_count // cfg.smem_decay_stages) + 1) % 2)
            intermediate_stage = cutlass.Int32(chunk_count % cfg.smem_intermediate_stages)
            intermediate_free_parity = cutlass.Int32(((chunk_count // cfg.smem_intermediate_stages) + 1) % 2)

            # ---- diag record into the gate stage -------------------------------------
            diag_slice = tma_slice_runtime_desc(desc_diag_slot, cutlass.Int32(0), head_o, chunk_idx)
            tma_load_tile(sGate_tma[raw_index.idx], diag_slice, raw_ready_ptr, acquire=False)

            # ---- k_decay, q_decay, T, A records on the decay stage's one barrier -------------
            bars.mb_decay_tcgen05_done[decay_stage].wait(decay_free_parity)
            bars.mb_k_restore_acc_done[decay_stage].wait(decay_free_parity)
            bars.mb_intermediate_done[intermediate_stage].wait(intermediate_free_parity)
            if elect_one:
                bars.mb_k_decay_inv_cg0_ready[decay_stage].arrive(n_bytes=3 * cfg.tma_k_bytes + cfg.b_t * cfg.b_t * bytes_per_element)
            k_decay_slice = tma_slice_runtime_desc(desc_k_decay_slot, cutlass.Int32(0), cutlass.Int32(0), head_o, chunk_idx)
            tma_load_tile(sK_decay_tma[decay_stage], k_decay_slice, bars.mb_k_decay_inv_cg0_ready[decay_stage].smem_ptr, acquire=False)
            q_decay_slice = tma_slice_runtime_desc(desc_q_decay_slot, cutlass.Int32(0), cutlass.Int32(0), head_o, chunk_idx)
            tma_load_tile(sQ_decay_tma[decay_stage], q_decay_slice, bars.mb_k_decay_inv_cg0_ready[decay_stage].smem_ptr, acquire=False)
            k_restore_slice = tma_slice_runtime_desc(desc_t_slot, cutlass.Int32(0), cutlass.Int32(0), head_o, chunk_idx)
            tma_load_tile(sK_restore_tma[decay_stage], k_restore_slice, bars.mb_k_decay_inv_cg0_ready[decay_stage].smem_ptr, acquire=False)
            a_slice = tma_slice_runtime_desc(desc_a_slot, cutlass.Int32(0), head_o, chunk_idx)
            tma_load_tile(sA_tma[intermediate_stage], a_slice, bars.mb_k_decay_inv_cg0_ready[decay_stage].smem_ptr, acquire=False)

            raw_index = advance(raw_index, cfg.smem_raw_stages)
            raw_bar_index = advance(raw_bar_index, cfg.smem_raw_bar_stages)
        cum_chunk_base += write_end - compute_start
        tile_idx, scheduler_state = scheduler_publish_next(cfg, bars, sScheduler, mScheduler, scheduler_state, num_ctas, elect_one)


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
    sGate_exchange_raw,
    sCheckpoint_raw,
    sTmem_base,
    checkpoint_every_n_tokens,
    bars,
    rz,
) -> None:
    """CG0 warp role (warps 0-3): the left state half of every chunk, b16 pack, fp32 decay and checkpoint rows."""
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
    dk_halves = cutlass.const_expr(cfg.d_k // 64)
    if cutlass.const_expr(cfg.enable_checkpoints):
        checkpoint_chunks = checkpoint_every_n_tokens // cutlass.Int32(cfg.b_t)
        checkpoint_row_base = cutlass.Int32(0)
        sCheckpoint_ptr = sCheckpoint_raw.data_ptr()
        if cutlass.const_expr(cfg.d_v == 128):
            checkpoint_row_dim = cg0_warp * cfg.threads_per_warp + lane_idx
            checkpoint_row_valid = cutlass.Boolean(True)
        else:
            checkpoint_row_dim = cg0_warp * 16 + lane_idx // 4
    if cutlass.const_expr(cfg.d_v != 128):
        pack_col = opaque_i32(2 * (lane_idx % 4))
        opaque_i32(2 * (lane_idx % 4) ^ 4)
    global_chunk_base = cutlass.Int32(0)
    tile_idx = cutlass.Int32(bidx)
    opaque_f32_zero() + cutlass.Float32(1.0)
    while tile_idx < total_tiles:
        batch_idx, head_idx, batch_start, batch_end, batch_seqlen, batch_num_chunks, write_start, write_end, compute_start, compute_end = decode_work_item(
            cfg, tile_idx, mWorkItems
        )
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
        for local_chunk in cutlass.range(num_tile_chunks, unroll=1):
            chunk_idx = compute_start + local_chunk
            global_chunk = global_chunk_base + local_chunk
            chunk_count = cutlass.Uint32(global_chunk)
            cutlass.Int32(chunk_count % cfg.smem_decay_stages)
            raw_stage = cutlass.Int32(chunk_count % cfg.smem_raw_stages)
            raw_bar_stage = cutlass.Int32(chunk_count % cfg.smem_raw_bar_stages)
            raw_bar_parity = cutlass.Int32((chunk_count // cfg.smem_raw_bar_stages) % 2)
            sGate_exchange_ptr = sGate_exchange_raw.data_ptr() + raw_stage * cfg.d_k

            bars.mb_raw_ready[raw_bar_stage].wait(raw_bar_parity)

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
                            (
                                scale_segment * (cfg.b_t * 32)
                                + (cfg.b_t - 1) * 32
                                + swizzle_xor_128b(cfg.b_t - 1 ^ scale_segment, scale_dim - scale_segment * 32, elem_bytes=4)
                            )
                            l_scale_frag = (sGate_exchange_ptr + scale_dim).load(count=4, alignment=16)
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
                        l_scale_frag = (sGate_exchange_ptr + scale_dim + pack_col).load(count=2, alignment=8)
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
    warp_idx,
    sTmem_base,
    mO,
    sO_raw,
    scale,
    bars,
    rz,
) -> None:
    """CG1 warp role (warps 4-7): the O drain, every chunk's O accumulator scaled into the b16 O staging tile."""
    nvvm.setmaxregister(
        cfg.num_regs_compute_group_1,
        nvvm.SetMaxRegisterAction.INCREASE if cfg.num_regs_compute_group_1 >= 65536 // cfg.threads_per_cta else nvvm.SetMaxRegisterAction.DECREASE,
    )
    elect_one = nvvm.elect_sync()
    nvvm.barrier_cta_sync(cfg.tmem_lifecycle_barrier_id, thread_count=cfg.tmem_user_threads)
    tmem_base = sTmem_base.load()
    tmem_col = tmem_base & 0xFFFF
    tmem_row = tmem_base >> 16
    row_lo_addr = tmem_row << 16
    row_hi_addr = (tmem_row + 16) << 16
    sO_ptr = sO_raw.data_ptr()
    ov_row_coord = (lane_idx // 16) * 8 + (lane_idx & 7)
    ov_col_offset = ((lane_idx // 8) & 1) * 8
    cg1_warp = warp_idx % len(cfg.compute_group_1_warp_ids)
    if cutlass.const_expr(cfg.d_v == 128):
        value_dim_base = cg1_warp * cfg.threads_per_warp
    else:
        value_dim_base = cg1_warp * 16
    q_state_col_base = tmem_col + cfg.tmem_q_state_acc_offset
    ov_swizzle_off_lo = (
        (value_dim_base + ov_col_offset) // 64 * (cfg.b_t * 64)
        + ov_row_coord * 64
        + swizzle_xor_128b(ov_row_coord, (value_dim_base + ov_col_offset) % 64, elem_bytes=2)
    )
    ov_swizzle_off_hi = (
        (value_dim_base + 16 + ov_col_offset) // 64 * (cfg.b_t * 64)
        + ov_row_coord * 64
        + swizzle_xor_128b(ov_row_coord, (value_dim_base + 16 + ov_col_offset) % 64, elem_bytes=2)
    )
    cg1_index = PipelineState.start(phase=1)
    q_state_drain_index = PipelineState.start(phase=0)
    scheduler_state = PipelineState.start(phase=0)
    tile_idx = cutlass.Int32(bidx)
    while tile_idx < total_tiles:
        batch_idx, head_idx, batch_start, batch_end, batch_seqlen, batch_num_chunks, write_start, write_end, compute_start, compute_end = decode_work_item(
            cfg, tile_idx, mWorkItems
        )
        num_tile_chunks = write_end - compute_start
        for local_chunk in cutlass.range(num_tile_chunks, unroll=1):
            drain_o_stage = cg1_index.idx
            drain_o_parity = cg1_index.phase
            drain_q_state_stage = q_state_drain_index.idx
            drain_q_state_parity = q_state_drain_index.phase
            cg1_index = advance(cg1_index, cfg.smem_o_stages)
            q_state_drain_index = advance(q_state_drain_index, cfg.tmem_q_state_acc_stages)
            drain_col_id = q_state_col_base + drain_q_state_stage * cfg.b_t
            bars.mb_o_tmastg_done[drain_o_stage].wait(drain_o_parity)
            bars.mb_o_acc_ready[drain_q_state_stage].wait(drain_q_state_parity)
            loaded_vec_lo = nvvm.tcgen05_ld("16x256b", nvvm.make_tmem_ptr(row_lo_addr + drain_col_id, cutlass.Float32), num=2)
            if cutlass.const_expr(cfg.d_v == 128):
                loaded_vec_hi = nvvm.tcgen05_ld("16x256b", nvvm.make_tmem_ptr(row_hi_addr + drain_col_id, cutlass.Float32), num=2)

            # ---- output drain: O acc -> scaled b16 SMEM ------------------------------
            o_pack_lo = cutlass.Array(cutlass.Int32, 4, space=cutlass.AddressSpace.rmem)
            o_pack_hi = cutlass.Array(cutlass.Int32, 4, space=cutlass.AddressSpace.rmem)
            for reg_idx in cutlass.range_constexpr(4):
                scaled0_0, scaled0_1 = fmul2(loaded_vec_lo[2 * reg_idx], loaded_vec_lo[2 * reg_idx + 1], scale, scale)
                o_pack_lo[reg_idx] = fp32_to_fp16(scaled0_0, scaled0_1, dtype=mO.element_type)
                if cutlass.const_expr(cfg.d_v == 128):
                    scaled1_0, scaled1_1 = fmul2(loaded_vec_hi[2 * reg_idx], loaded_vec_hi[2 * reg_idx + 1], scale, scale)
                    o_pack_hi[reg_idx] = fp32_to_fp16(scaled1_0, scaled1_1, dtype=mO.element_type)
            nvvm.stmatrix(
                sO_ptr + drain_o_stage * (cfg.b_t * cfg.d_v) + ov_swizzle_off_lo,
                o_pack_lo.data_ptr().load(count=4, alignment=4),
                nvvm.MMALayout.COL,
                shape=nvvm.StoreShape.M8N8,
            )
            if cutlass.const_expr(cfg.d_v == 128):
                nvvm.stmatrix(
                    sO_ptr + drain_o_stage * (cfg.b_t * cfg.d_v) + ov_swizzle_off_hi,
                    o_pack_hi.data_ptr().load(count=4, alignment=4),
                    nvvm.MMALayout.COL,
                    shape=nvvm.StoreShape.M8N8,
                )
            nvvm.fence_proxy("async.shared", space="cta")
            bars.mb_o_acc_done[drain_q_state_stage].arrive()
            bars.mb_o_tmastg_ready[drain_o_stage].arrive()
        tile_idx, scheduler_state = scheduler_next_tile(cfg, bars, sScheduler, scheduler_state, elect_one, rz)

    bars.mb_tmem_done[0].arrive()


@cute.jit
def compute2_warp_group(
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
) -> None:
    """CG2 warp role (warps 8-11): the state seed, the right state half, Y = W .* V - KS, checkpoint rows and the final state."""
    nvvm.setmaxregister(
        cfg.num_regs_compute_group_2,
        nvvm.SetMaxRegisterAction.INCREASE if cfg.num_regs_compute_group_2 >= 65536 // cfg.threads_per_cta else nvvm.SetMaxRegisterAction.DECREASE,
    )
    elect_one = nvvm.elect_sync()

    if cutlass.const_expr(cfg.enable_checkpoints):
        checkpoint_chunks = checkpoint_every_n_tokens // cutlass.Int32(cfg.b_t)
        checkpoint_row_count = cutlass.Int32(0)

    sO_raw.data_ptr()
    sCheckpoint_ptr = sCheckpoint_raw.data_ptr() if cutlass.const_expr(cfg.enable_checkpoints) else sO_raw.data_ptr()
    nvvm.barrier_cta_sync(cfg.tmem_lifecycle_barrier_id, thread_count=cfg.tmem_user_threads)
    tmem_base = sTmem_base.load()
    tmem_col = tmem_base & 0xFFFF
    tmem_row = tmem_base >> 16
    row_lo_addr = tmem_row << 16
    row_hi_addr = (tmem_row + 16) << 16
    tmem_subpartition = warp_idx % len(cfg.compute_group_2_warp_ids)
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
    PipelineState.start(phase=0)
    state_update_index = PipelineState.start(phase=0)
    raw_index = PipelineState.start(phase=0)  # raw-ring slot for the sV/sW reads + inputs_done arrives
    raw_bar_index = PipelineState.start(phase=0)  # even-depth ready-ring slot
    state_blocks_per_half = cutlass.const_expr(cfg.d_k // 32)
    if cutlass.const_expr(cfg.d_v != 128):
        pack_col = opaque_i32(2 * (lane_idx % 4))
        opaque_i32(2 * (lane_idx % 4) ^ 4)
    state_col_id = tmem_col + cfg.tmem_state_acc_offset
    packed_col_id = tmem_col + cfg.tmem_state_input_offset
    state_k_col_id = tmem_col + cfg.tmem_state_k_acc_offset
    y_dst_col_id = tmem_col + (cfg.tmem_u_input_offset)
    if cutlass.const_expr(cfg.state_io_coalesced):
        xfer_pieces = cutlass.const_expr(STATE_XFER_PIECES[cfg.state_dtype.width // 8])
        xfer_rows = cutlass.const_expr(STATE_XFER_ROWS // xfer_pieces)
        xfer_base = sStateXfer_raw.data_ptr() + (warp_idx - cfg.compute_group_2_warp_ids[0]) * STATE_XFER_ROWS * STATE_XFER_COLS[cfg.state_dtype.width // 8]
        xfer_gmem_row = (warp_idx - cfg.compute_group_2_warp_ids[0]) * cfg.state_live_lanes + lane_idx // xfer_pieces
        xfer_gmem_col = (lane_idx % xfer_pieces) * (STATE_XFER_PIECE_BYTES // (cfg.state_dtype.width // 8))
        xfer_co_off, xfer_row_off = state_scratch_maps(lane_idx, cfg.state_dtype.width // 8, cfg.state_live_lanes)
    global_chunk_base = cutlass.Int32(0)
    scheduler_state = PipelineState.start(phase=0)
    tile_idx = cutlass.Int32(bidx)
    ahead = (cutlass.Int32(0),) * 10
    if tile_idx < total_tiles:
        ahead = decode_work_item(cfg, tile_idx, mWorkItems)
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
            seed_from_initial_state = compute_start == 0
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
                        seed_src = (mState_init.iterator + mState_init.layout((seed_row, head_o, state_gmem_row + v_offset, 0))).raw_ptr()
                    coalesced_seed = cfg.state_io_coalesced and cfg.state_table and mState_init.element_type == cutlass.Float32
                    if cutlass.const_expr(coalesced_seed):
                        gState_init = mState_init[seed_row, head_o, None, None]
                    if cutlass.const_expr(cfg.has_composed):
                        is_boundary = batch_idx == cutlass.Int32(0)
                        composed_src = (mComposed.iterator + mComposed.layout((cutlass.Int32(0), head_o, state_gmem_row + v_offset, 0))).raw_ptr()
                    bars.mb_raw_ready[raw_bar_index.idx].wait(raw_bar_index.phase)
                    seed_exchange_ptr = sGate_exchange_raw.data_ptr() + raw_index.idx * cfg.d_k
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
                                nvvm.make_tmem_ptr(row_lo_addr + packed_col_id + i * 8, cutlass.Int8),
                                seed_pack[0:8],
                            )
                            seed_packed_blocks.append(seed_pack)
                        nvvm.tcgen05_wait("store")
                        if cutlass.const_expr(init_half == 0):
                            bars.mb_state_input_cg0_ready.arrive()
                        else:
                            bars.mb_state_input_cg2_ready.arrive()

                        # ---- fp32 decay of the seed half: state = seed * exp2(g last) ----
                        for i in cutlass.range_constexpr(init_blocks_lo, init_blocks_hi):
                            seed_scaled = []
                            for scale_group in cutlass.range_constexpr(4):
                                scale_dim = i * 16 + scale_group * 4
                                scale_segment = scale_dim // 32
                                (
                                    scale_segment * (cfg.b_t * 32)
                                    + (cfg.b_t - 1) * 32
                                    + swizzle_xor_128b(cfg.b_t - 1 ^ scale_segment, scale_dim - scale_segment * 32, elem_bytes=4)
                                )
                                seed_scale_frag = (seed_exchange_ptr + scale_dim).load(count=4, alignment=16)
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
            input_col_id = y_dst_col_id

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
            bars.mb_u_input_ready.arrive()

            if cutlass.const_expr(cfg.enable_checkpoints):
                checkpoint_phase = checkpoint_phase + cutlass.Int32(1)
                if checkpoint_phase == checkpoint_chunks:
                    checkpoint_phase = cutlass.Int32(0)
            raw_index = advance(raw_index, cfg.smem_raw_stages)
            raw_bar_index = advance(raw_bar_index, cfg.smem_raw_bar_stages)

        for local_chunk in cutlass.range(1, num_tile_chunks, 1, unroll=1):
            chunk_idx = compute_start + local_chunk
            global_chunk_base + local_chunk
            raw_stage = raw_index.idx
            raw_bar_stage = raw_bar_index.idx
            sV_ptr = sV_raw.data_ptr() + raw_stage * (cfg.d_v * cfg.b_t)
            sW_ptr = sW_raw.data_ptr() + raw_stage * (cfg.d_v * cfg.b_t)
            raw_bar_phase = raw_bar_index.phase
            bars.mb_raw_ready[raw_bar_stage].wait(raw_bar_phase)
            raw_index = advance(raw_index, cfg.smem_raw_stages)
            raw_bar_index = advance(raw_bar_index, cfg.smem_raw_bar_stages)

            # ---- state stage, right key half: pack, publish, fp32 decay --------------
            bars.mb_k_restore_acc_done[state_update_index.idx].wait(state_update_index.phase)
            state_update_index = advance(state_update_index, cfg.smem_decay_stages)
            if cutlass.const_expr(cfg.d_v == 128):
                state_vecs = []
                for i in cutlass.range_constexpr(state_blocks_per_half, cfg.d_k // 16):
                    state_vecs.append(nvvm.tcgen05_ld("32x32b", nvvm.make_tmem_ptr(row_lo_addr + state_col_id + i * 16, cutlass.Float32), num=16))
            else:
                state_right = nvvm.tcgen05_ld("16x256b", nvvm.make_tmem_ptr(row_lo_addr + state_col_id + cfg.d_k // 2, cutlass.Float32), num=cfg.d_k // 16)

            if cutlass.const_expr(cfg.d_v == 128):
                for i in cutlass.range_constexpr(state_blocks_per_half, cfg.d_k // 16):
                    state_pack = cutlass.Array(cutlass.Int32, 8, alignment=16)
                    for packed_col in cutlass.range_constexpr(8):
                        state_pack[packed_col] = fp32_to_fp16(
                            state_vecs[i - state_blocks_per_half][2 * packed_col], state_vecs[i - state_blocks_per_half][2 * packed_col + 1], dtype=cfg.io_dtype
                        )
                    nvvm.tcgen05_st(
                        "32x32b",
                        nvvm.make_tmem_ptr(row_lo_addr + packed_col_id + i * 8, cutlass.Int8),
                        state_pack[0:8],
                    )
            else:
                packed_right = cutlass.Array(cutlass.Int32, cfg.d_k // 8, alignment=16)
                for m in cutlass.range_constexpr(cfg.d_k // 16):
                    packed_right[2 * m] = fp32_to_fp16(state_right[4 * m], state_right[4 * m + 1], dtype=cfg.io_dtype)
                    packed_right[2 * m + 1] = fp32_to_fp16(state_right[4 * m + 2], state_right[4 * m + 3], dtype=cfg.io_dtype)
                nvvm.tcgen05_st("16x128b", nvvm.make_tmem_ptr(row_lo_addr + packed_col_id + cfg.d_k // 4, cutlass.Int8), packed_right[0 : cfg.d_k // 8])

            # ---- fp32 decay of the right key half: state *= exp2(g last) -------------
            sGate_exchange_ptr = sGate_exchange_raw.data_ptr() + raw_stage * cfg.d_k
            if cutlass.const_expr(cfg.d_v == 128):
                scaled_blocks = []
                for i in cutlass.range_constexpr(state_blocks_per_half, cfg.d_k // 16):
                    scaled = []
                    for scale_group in cutlass.range_constexpr(4):
                        scale_dim = i * 16 + scale_group * 4
                        scale_segment = scale_dim // 32
                        (
                            scale_segment * (cfg.b_t * 32)
                            + (cfg.b_t - 1) * 32
                            + swizzle_xor_128b(cfg.b_t - 1 ^ scale_segment, scale_dim - scale_segment * 32, elem_bytes=4)
                        )
                        scale_frag = (sGate_exchange_ptr + scale_dim).load(count=4, alignment=16)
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
                    scale_frag = (sGate_exchange_ptr + scale_dim + pack_col).load(count=2, alignment=8)
                    s0, s1 = fmul2(state_right[4 * m], state_right[4 * m + 1], scale_frag[0], scale_frag[1])
                    s2, s3 = fmul2(state_right[4 * m + 2], state_right[4 * m + 3], scale_frag[0], scale_frag[1])
                    scaled_right += [s0, s1, s2, s3]
            nvvm.tcgen05_wait("store")
            bars.mb_state_input_cg2_ready.arrive()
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

            # ---- Y stage: Y = W*V - state*(Beta*K) -----------------------------------
            projection_col_id = state_k_col_id
            input_col_id = y_dst_col_id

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
            bars.mb_u_input_ready.arrive()
            bars.mb_raw_done[raw_stage].arrive()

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
                                right_words.append(nvvm.tcgen05_ld("32x32b", nvvm.make_tmem_ptr(row_lo_addr + packed_col_id + i * 8, cutlass.Int32), num=8))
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
            bars.mb_k_restore_acc_done[state_update_index.idx].wait(state_update_index.phase)
            state_update_index = advance(state_update_index, cfg.smem_decay_stages)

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

        final_dst = mWorkItems[tile_idx, WORK_ITEM_FINAL_DST]
        # ---- the next item, ahead of this item's final-state store: its ticket and its row ----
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
                                    value = mState_init[seed_row, head_o, state_gmem_row + v_offset, key_dim].to(cutlass.Float32)
                                value = mComposed[cutlass.Int32(0), head_o, state_gmem_row + v_offset, key_dim] if is_boundary else value
                                mState_out[final_row, head_o, state_gmem_row + v_offset, key_dim] = value.to(mState_out.element_type)
                            elif cutlass.const_expr(cfg.use_initial_state):
                                mState_out[final_row, head_o, state_gmem_row + v_offset, key_dim] = mState_init[
                                    seed_row, head_o, state_gmem_row + v_offset, key_dim
                                ].to(mState_out.element_type)
                            else:
                                mState_out[final_row, head_o, state_gmem_row + v_offset, key_dim] = cutlass.Float32(0.0).to(mState_out.element_type)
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
    base_k_decay,
    base_q_decay,
    base_t,
    base_a,
    base_diag,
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
    prep_k_decay: cute.Tensor | None,
    prep_q_decay: cute.Tensor | None,
    prep_t: cute.Tensor | None,
    prep_a: cute.Tensor | None,
    prep_diag: cute.Tensor | None,
    n_batch: cutlass.Int32,
    checkpoint_every_n: cutlass.Int32,
    b_t: cutlass.Constexpr[int],
    checkpoint_after_block: cutlass.Constexpr[bool] = False,
) -> None:
    """Per-batch descriptor-array build, one warp per array (warp ``i``
    emits array ``i`` and release-fences its slots; heads are load
    coordinates, so only the sequence base and token extent are patched per
    slot). Runs inside the prologue kernel after its order pass; warps past
    the array count fall through the widx guards."""
    arr_words = n_batch * cutlass.Int32(TENSOR_MAP_QWORDS)
    desc_q_arr = cute.make_tensor(desc_workspace.iterator, cute.make_layout((arr_words,), stride=(1,)))
    desc_k_arr = cute.make_tensor(desc_workspace.iterator + arr_words, cute.make_layout((arr_words,), stride=(1,)))
    desc_v_arr = cute.make_tensor(desc_workspace.iterator + 2 * arr_words, cute.make_layout((arr_words,), stride=(1,)))
    desc_gate_arr = cute.make_tensor(desc_workspace.iterator + 3 * arr_words, cute.make_layout((arr_words,), stride=(1,)))
    desc_beta_arr = cute.make_tensor(desc_workspace.iterator + 4 * arr_words, cute.make_layout((arr_words,), stride=(1,)))
    desc_w_arr = cute.make_tensor(desc_workspace.iterator + 5 * arr_words, cute.make_layout((arr_words,), stride=(1,)))
    desc_o_arr = cute.make_tensor(desc_workspace.iterator + 6 * arr_words, cute.make_layout((arr_words,), stride=(1,)))
    desc_checkpoint_arr = cute.make_tensor(desc_workspace.iterator + 7 * arr_words, cute.make_layout((arr_words,), stride=(1,)))
    desc_k_decay_arr = cute.make_tensor(desc_workspace.iterator + 8 * arr_words, cute.make_layout((arr_words,), stride=(1,)))
    desc_q_decay_arr = cute.make_tensor(desc_workspace.iterator + 9 * arr_words, cute.make_layout((arr_words,), stride=(1,)))
    desc_t_arr = cute.make_tensor(desc_workspace.iterator + 10 * arr_words, cute.make_layout((arr_words,), stride=(1,)))
    desc_a_arr = cute.make_tensor(desc_workspace.iterator + 11 * arr_words, cute.make_layout((arr_words,), stride=(1,)))
    desc_diag_arr = cute.make_tensor(desc_workspace.iterator + 12 * arr_words, cute.make_layout((arr_words,), stride=(1,)))

    if widx == 0:
        emit_seq_descs(base_q, desc_q_arr, cu_seqlens, q, n_batch, 2, lanes=32)
        nvvm.fence_proxy_release(nvvm.MemScope.GPU, from_proxy=nvvm.Proxy.GENERIC, to_proxy=nvvm.Proxy.TENSORMAP)
    if widx == 1:
        emit_seq_descs(base_k, desc_k_arr, cu_seqlens, k, n_batch, 2, lanes=32)
        nvvm.fence_proxy_release(nvvm.MemScope.GPU, from_proxy=nvvm.Proxy.GENERIC, to_proxy=nvvm.Proxy.TENSORMAP)
    if widx == 2:
        emit_seq_descs(base_v, desc_v_arr, cu_seqlens, v, n_batch, 2, lanes=32)
        nvvm.fence_proxy_release(nvvm.MemScope.GPU, from_proxy=nvvm.Proxy.GENERIC, to_proxy=nvvm.Proxy.TENSORMAP)
    if widx == 3:
        emit_seq_descs(base_gate, desc_gate_arr, cu_seqlens, gate, n_batch, 2, lanes=32)
        nvvm.fence_proxy_release(nvvm.MemScope.GPU, from_proxy=nvvm.Proxy.GENERIC, to_proxy=nvvm.Proxy.TENSORMAP)
    if widx == 4:
        emit_seq_descs(base_beta, desc_beta_arr, cu_seqlens, beta, n_batch, 2, lanes=32)
        nvvm.fence_proxy_release(nvvm.MemScope.GPU, from_proxy=nvvm.Proxy.GENERIC, to_proxy=nvvm.Proxy.TENSORMAP)
    if widx == 5:
        emit_seq_descs(base_w, desc_w_arr, cu_seqlens, w, n_batch, 2, lanes=32)
        nvvm.fence_proxy_release(nvvm.MemScope.GPU, from_proxy=nvvm.Proxy.GENERIC, to_proxy=nvvm.Proxy.TENSORMAP)
    if widx == 6:
        emit_seq_descs(base_o, desc_o_arr, cu_seqlens, o, n_batch, 2, lanes=32)
        nvvm.fence_proxy_release(nvvm.MemScope.GPU, from_proxy=nvvm.Proxy.GENERIC, to_proxy=nvvm.Proxy.TENSORMAP)
    if cutlass.const_expr(state_checkpoints is not None):
        if widx == 7:
            emit_checkpoint_seq_descs(
                base_checkpoint,
                desc_checkpoint_arr,
                cu_seqlens,
                state_checkpoints,
                n_batch,
                checkpoint_every_n,
                2,
                lanes=32,
                after_block=checkpoint_after_block,
            )
            nvvm.fence_proxy_release(nvvm.MemScope.GPU, from_proxy=nvvm.Proxy.GENERIC, to_proxy=nvvm.Proxy.TENSORMAP)
    if widx == 8:
        emit_tile_seq_descs(base_k_decay, desc_k_decay_arr, cu_seqlens, prep_k_decay, n_batch, b_t, 3, lanes=32)
        nvvm.fence_proxy_release(nvvm.MemScope.GPU, from_proxy=nvvm.Proxy.GENERIC, to_proxy=nvvm.Proxy.TENSORMAP)
    if widx == 9:
        emit_tile_seq_descs(base_q_decay, desc_q_decay_arr, cu_seqlens, prep_q_decay, n_batch, b_t, 3, lanes=32)
        nvvm.fence_proxy_release(nvvm.MemScope.GPU, from_proxy=nvvm.Proxy.GENERIC, to_proxy=nvvm.Proxy.TENSORMAP)
    if widx == 10:
        emit_tile_seq_descs(base_t, desc_t_arr, cu_seqlens, prep_t, n_batch, b_t, 3, lanes=32)
        nvvm.fence_proxy_release(nvvm.MemScope.GPU, from_proxy=nvvm.Proxy.GENERIC, to_proxy=nvvm.Proxy.TENSORMAP)
    if widx == 11:
        emit_tile_seq_descs(base_a, desc_a_arr, cu_seqlens, prep_a, n_batch, b_t, 2, lanes=32)
        nvvm.fence_proxy_release(nvvm.MemScope.GPU, from_proxy=nvvm.Proxy.GENERIC, to_proxy=nvvm.Proxy.TENSORMAP)
    if widx == 12:
        emit_tile_seq_descs(base_diag, desc_diag_arr, cu_seqlens, prep_diag, n_batch, b_t, 2, lanes=32)
        nvvm.fence_proxy_release(nvvm.MemScope.GPU, from_proxy=nvvm.Proxy.GENERIC, to_proxy=nvvm.Proxy.TENSORMAP)


@cute.kernel
def frost_gdn2_prep_prefill_prologue(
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
    base_k_decay: cutlass.GridConstant[cuda.tensor_map.TensorMap],
    base_q_decay: cutlass.GridConstant[cuda.tensor_map.TensorMap],
    base_t: cutlass.GridConstant[cuda.tensor_map.TensorMap],
    base_a: cutlass.GridConstant[cuda.tensor_map.TensorMap],
    base_diag: cutlass.GridConstant[cuda.tensor_map.TensorMap],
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
    prep_k_decay: cute.Tensor | None,
    prep_q_decay: cute.Tensor | None,
    prep_t: cute.Tensor | None,
    prep_a: cute.Tensor | None,
    prep_diag: cute.Tensor | None,
    mCount: cute.Tensor,
    mWorkItems: cute.Tensor,
    mScheduler: cute.Tensor,
    n_batch: cutlass.Int32,
    checkpoint_every_n: cutlass.Int32,
    prep_base_q: cutlass.GridConstant[cuda.tensor_map.TensorMap],
    prep_base_k: cutlass.GridConstant[cuda.tensor_map.TensorMap],
    prep_base_gate: cutlass.GridConstant[cuda.tensor_map.TensorMap],
    prep_base_k_decay: cutlass.GridConstant[cuda.tensor_map.TensorMap],
    prep_base_q_decay: cutlass.GridConstant[cuda.tensor_map.TensorMap],
    prep_base_t: cutlass.GridConstant[cuda.tensor_map.TensorMap],
    prep_base_beta: cutlass.GridConstant[cuda.tensor_map.TensorMap],
    prep_desc_words: cute.Tensor,
    prep_beta: cute.Tensor,
    prep_rows: cute.Tensor,
    prep_count: cute.Tensor,
    n_items: cutlass.Int32,
    item_base: cutlass.Int32,
    row_seq_lo: cutlass.Int32,
    mItemLimit: Optional[cute.Tensor] = None,
    mTailEnable: Optional[cute.Tensor] = None,
    checkpoint_after_block: cutlass.Constexpr[bool] = False,
    gate_sms: cutlass.Constexpr[int] = 0,
    gate_chain_pieces: cutlass.Constexpr[int] = 0,
    gate_tail: cutlass.Constexpr[bool] = True,
) -> None:
    """Three-CTA prologue (block 2 emits gdn2_prep's descriptor arrays and its row table, so the prep launches without a
    prologue of its own). Block 0 synthesizes and LPT-orders the uncut work-item table and zeroes the
    scheduler rings via :func:`order_body`; block 1 builds the per-batch
    TMA-descriptor arrays via :func:`build_descs_body`, one warp per array."""
    if cutlass.const_expr(USE_PDL):
        wait_on_dependent_grids()
    tidx, _, _ = cute.arch.thread_idx()
    tidx = cutlass.Int32(tidx)
    widx = tidx // cutlass.Int32(32)
    lane_idx = tidx % cutlass.Int32(32)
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
    elif bidx == cutlass.Int32(1):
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
            base_k_decay,
            base_q_decay,
            base_t,
            base_a,
            base_diag,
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
            prep_k_decay,
            prep_q_decay,
            prep_t,
            prep_a,
            prep_diag,
            n_batch,
            checkpoint_every_n,
            b_t,
            checkpoint_after_block=checkpoint_after_block,
        )
    else:
        gdn2_prep_f16.build_descs_body(
            widx,
            prep_base_q,
            prep_base_k,
            prep_base_gate,
            prep_base_k_decay,
            prep_base_q_decay,
            prep_base_t,
            prep_base_beta,
            prep_desc_words,
            cu_seqlens,
            q,
            k,
            gate,
            prep_k_decay,
            prep_q_decay,
            prep_t,
            prep_beta,
            n_batch,
            b_t,
        )
        if widx == cutlass.Int32(0):
            emit_tinv_rows(b_t, 1, cu_seqlens, prep_rows, prep_count, lane_idx, seq_lo=row_seq_lo)
            if cutlass.const_expr(mTailEnable is not None):
                if lane_idx == cutlass.Int32(0):
                    if cutlass.Int32(mTailEnable[0]) == cutlass.Int32(0):
                        prep_count[0] = cutlass.Int32(0)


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
    prep_k_decay: cute.Tensor | None = None,
    prep_q_decay: cute.Tensor | None = None,
    prep_t: cute.Tensor | None = None,
    prep_a: cute.Tensor | None = None,
    prep_diag: cute.Tensor | None = None,
    prep_cfg: cutlass.Constexpr = None,
    prep_beta: cute.Tensor | None = None,
    prep_desc_words: cute.Tensor | None = None,
    prep_rows: cute.Tensor | None = None,
    prep_row_count: cute.Tensor | None = None,
    item_limit=None,
    item_base=None,
    row_seq_lo=None,
    item_limit_word=None,
    tail_enable=None,
    checkpoint_after_block: cutlass.Constexpr[bool] = False,
    checkpoint_box_elems: cutlass.Constexpr[int] = 0,
    gate_sms: cutlass.Constexpr[int] = 0,
    gate_chain_pieces: cutlass.Constexpr[int] = 0,
    gate_tail: cutlass.Constexpr[bool] = True,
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
    base_k_decay = base_o
    base_q_decay = base_o
    base_t = base_o
    base_a = base_o
    base_diag = base_o
    rows = prep_k_decay.shape[0]
    record_maps = []
    for rec in (prep_k_decay, prep_q_decay, prep_t):
        rec_view = cute.make_tensor(rec.iterator, cute.make_layout((d_k, b_t, n_heads_out, rows), stride=(1, rec.stride[2], rec.stride[1], rec.stride[0])))
        record_maps.append(cuda.create_tensor_map_tiled_from_view(rec_view, box_dims=(box_elems, b_t, 1, 1), stride_order=(0, 1, 2, 3), swizzle=swizzle))
    base_k_decay, base_q_decay, base_t = record_maps
    a_view = cute.make_tensor(prep_a.iterator, cute.make_layout((b_t * b_t // 2, n_heads_out, rows), stride=(1, prep_a.stride[1], prep_a.stride[0])))
    base_a = cuda.create_tensor_map_tiled_from_view(a_view, box_dims=(b_t * b_t // 2, 1, 1), stride_order=(0, 1, 2), swizzle=cuda.TensorMapSwizzle.none)
    diag_view = cute.make_tensor(prep_diag.iterator, cute.make_layout((d_k, n_heads_out, rows), stride=(1, prep_diag.stride[1], prep_diag.stride[0])))
    base_diag = cuda.create_tensor_map_tiled_from_view(diag_view, box_dims=(d_k, 1, 1), stride_order=(0, 1, 2), swizzle=cuda.TensorMapSwizzle.none)
    prep_base_q, prep_base_k, prep_base_gate, prep_base_beta, prep_record_maps = gdn2_prep_f16.prep_base_maps(
        prep_cfg, q, k, gate, prep_beta, prep_k_decay, prep_q_decay, prep_t
    )
    n_items = cutlass.Int32(n_heads_out * tiles_per_head) * cutlass.Int32(batch_size)
    if cutlass.const_expr(item_limit is not None):
        n_items = item_limit
    base_item = cutlass.Int32(0)
    if cutlass.const_expr(item_base is not None):
        base_item = item_base
    seq_lo = cutlass.Int32(0)
    if cutlass.const_expr(row_seq_lo is not None):
        seq_lo = row_seq_lo
    frost_gdn2_prep_prefill_prologue(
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
        base_k_decay,
        base_q_decay,
        base_t,
        base_a,
        base_diag,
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
        prep_k_decay,
        prep_q_decay,
        prep_t,
        prep_a,
        prep_diag,
        work_count,
        work_items,
        scheduler_counter,
        cutlass.Int32(batch_size),
        checkpoint_every_n,
        prep_base_q,
        prep_base_k,
        prep_base_gate,
        prep_record_maps[0],
        prep_record_maps[1],
        prep_record_maps[2],
        prep_base_beta,
        prep_desc_words,
        prep_beta,
        prep_rows,
        prep_row_count,
        n_items,
        base_item,
        seq_lo,
        item_limit_word,
        tail_enable,
        checkpoint_after_block,
        gate_sms,
        gate_chain_pieces,
        gate_tail,
    ).launch(grid=(3, 1, 1), block=(ORDER_THREADS, 1, 1), stream=stream, use_pdl=USE_PDL)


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
) -> None:
    heads_out = cutlass.Int32(raw_gate.shape[1])
    if cutlass.const_expr(cfg.tiles_per_head > 1):
        heads_out = heads_out * cutlass.Int32(cfg.tiles_per_head)
    v_ratio = cute.FastDivmodDivisorV2(heads_out // cutlass.Int32(v.shape[1]))
    num_sequences = cu_seqlens.shape[0] - 1

    # ---- launch ----------------------------------------------------------------------
    grid_shape = (cutlass.min(cutlass.Int32(cfg.max_active_clusters), cutlass.max(cutlass.Int32(work_items.shape[0]), cutlass.Int32(1))), 1, 1)
    frost_gdn2_prep_prefill(
        cfg,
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
    ).launch(
        grid=grid_shape,
        block=(cfg.threads_per_cta, 1, 1),
        stream=stream,
        use_pdl=USE_PDL,
        min_blocks_per_mp=1,
    )


@cute.kernel
def frost_gdn2_prep_prefill(
    cfg: cutlass.Constexpr,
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
) -> None:
    """BT=16 GDN-2 forward kernel (persistent); grid
    `(min(tiles, SM count), 1, 1)`.  Every warp role runs a tile-scheduler
    loop over the tiles (one packed sequence/head each, or one split-K work
    item), iterating its chunks in order.  Source heads follow
    repeat_interleave, head_x = head_idx // X_RATIO.
    """
    rz = release_zero(rz_arg)
    if cutlass.const_expr(USE_PDL):
        wait_on_dependent_grids()

    tidx, _, _ = cute.arch.thread_idx()
    bidx = cute.arch.block_idx()[0]
    num_ctas = cute.arch.grid_dim()[0]
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane_idx = tidx % cfg.threads_per_warp

    total_tiles = mCount[0]
    # per-batch TMA-descriptor arrays (heads are load coordinates): [Q, K, V, Gate, Beta, W, O]
    desc_base_words = tensormap_workspace.iterator.raw_ptr()
    arr_words = n_desc * cutlass.Int32(TENSOR_MAP_QWORDS)
    desc_v_base = desc_base_words + cutlass.Int32(2) * arr_words
    desc_gate_base = desc_base_words + cutlass.Int32(3) * arr_words
    desc_w_base = desc_base_words + cutlass.Int32(5) * arr_words
    desc_o_base = desc_base_words + cutlass.Int32(6) * arr_words
    desc_checkpoint_base = desc_base_words + cutlass.Int32(7) * arr_words
    desc_k_decay_base = desc_base_words + cutlass.Int32(8) * arr_words
    desc_q_decay_base = desc_base_words + cutlass.Int32(9) * arr_words
    desc_t_base = desc_base_words + cutlass.Int32(10) * arr_words
    desc_a_base = desc_base_words + cutlass.Int32(11) * arr_words
    desc_diag_base = desc_base_words + cutlass.Int32(12) * arr_words

    SMEM = cutlass.AddressSpace.smem
    bars = make_bars(cfg)
    sTmem_base = cutlass.Array(cutlass.Int32, 1, space=SMEM, alignment=4)
    sScheduler = cutlass.Array(cutlass.Int32, cfg.scheduler_stages, space=SMEM, alignment=16)
    sK_decay_raw = cutlass.Array(cfg.io_dtype, cfg.k_decay_cosize, space=SMEM, alignment=cfg.buffer_align_bytes)
    sQ_decay_raw = cutlass.Array(cfg.io_dtype, cfg.q_decay_cosize, space=SMEM, alignment=cfg.buffer_align_bytes)
    sK_restore_raw = cutlass.Array(cfg.io_dtype, cfg.k_restore_cosize, space=SMEM, alignment=cfg.buffer_align_bytes)
    sIntermediate_raw = cutlass.Array(cfg.io_dtype, cfg.intermediate_cosize, space=SMEM, alignment=cfg.buffer_align_bytes)
    sV_raw = cutlass.Array(mV.element_type, cfg.v_cosize, space=SMEM, alignment=cfg.buffer_align_bytes)
    sGate_raw = cutlass.Array(cutlass.Float32, cfg.gate_cosize, space=SMEM, alignment=1024)
    sGate_raw.data_ptr()
    sGate_exchange_raw = sGate_raw
    sO_raw = cutlass.Array(
        mO.element_type,
        cfg.o_cosize,
        space=SMEM,
        alignment=cfg.buffer_align_bytes,
    )
    sW_raw = cutlass.Array(mW.element_type, cfg.w_cosize, space=SMEM, alignment=cfg.buffer_align_bytes)
    if cutlass.const_expr(cfg.state_io_coalesced):
        sStateXfer_raw = cutlass.Array(
            cfg.state_dtype,
            len(cfg.compute_group_2_warp_ids) * STATE_XFER_ROWS * STATE_XFER_COLS[cfg.state_dtype.width // 8],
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
        elems_per_stage=(cfg.d_k * cfg.b_t),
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
    elif warp_idx == cfg.tcgen05_mma_warp_id:
        if elect_one:
            for stage in cutlass.range_constexpr(cfg.tmem_q_state_acc_stages):
                bars.mb_o_acc_ready[stage].init()
                bars.mb_o_acc_done[stage].init()
            bars.mb_state_k_acc_ready.init()
            bars.mb_state_input_cg2_ready.init()
            bars.mb_state_input_cg0_ready.init()
            for stage in cutlass.range_constexpr(cfg.smem_decay_stages):
                bars.mb_decay_tcgen05_done[stage].init()
                bars.mb_k_restore_acc_done[stage].init()
                bars.mb_state_acc_cg0_done[stage].init()
            bars.mb_u_input_ready.init()
            bars.mb_tmem_done[0].init()
    elif warp_idx == cfg.scheduler_warp_id:
        if elect_one:
            for stage in cutlass.range_constexpr(cfg.smem_intermediate_stages):
                bars.mb_intermediate_done[stage].init()
            for stage in cutlass.range_constexpr(cfg.smem_decay_stages):
                bars.mb_k_decay_inv_cg0_ready[stage].init()
    elif warp_idx == cfg.epilogue_warp_id:
        if elect_one:
            for stage in cutlass.range_constexpr(cfg.smem_o_stages):
                bars.mb_o_tmastg_ready[stage].init()
                bars.mb_o_tmastg_done[stage].init()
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
            sGate_raw,
            sV_raw,
            sW_raw,
            desc_v_base,
            desc_gate_base,
            desc_w_base,
            desc_k_decay_base,
            desc_q_decay_base,
            desc_t_base,
            desc_a_base,
            desc_diag_base,
            sK_decay_raw,
            sQ_decay_raw,
            sK_restore_raw,
            sIntermediate_raw,
            bars,
            v_ratio=v_ratio,
        )
    elif warp_idx == cfg.scheduler_warp_id:
        scheduler_warp(
            cfg,
            total_tiles,
            bidx,
            cu_seqlens,
            mWorkItems,
            sScheduler,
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
            sO_raw,
            sCheckpoint_raw,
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
            sGate_exchange_raw,
            sCheckpoint_raw,
            sTmem_base,
            checkpoint_every_n_tokens,
            bars,
            rz,
        )
    elif warp_idx >= cfg.compute_group_2_warp_ids[0] and warp_idx <= cfg.compute_group_2_warp_ids[-1]:
        compute2_warp_group(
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
            warp_idx,
            sTmem_base,
            mO,
            sO_raw,
            scale,
            bars,
            rz,
        )


@dataclass
class Gdn2PrepPrefillCfg:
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
    log_gate: bool = True
    tiles_per_head: int = 1
    state_table: bool = True
    has_composed: bool = False
    state_io_coalesced: bool = False
    state_live_lanes: int = 32
    scheduler_stages: int = CFG.SMEM_SCHEDULER_STAGES

    compute_group_0_warp_ids: tuple[int, ...] = (0, 1, 2, 3)
    compute_group_2_warp_ids: tuple[int, ...] = CFG.COMPUTE_GROUP_1_WARP_IDS
    compute_group_1_warp_ids: tuple[int, ...] = (4, 5, 6, 7)
    scheduler_warp_id: int = CFG.REGISTER_MMA_WARP_ID
    tcgen05_mma_warp_id: int = CFG.TCGEN05_MMA_WARP_ID
    tma_warp_id: int = CFG.TMA_WARP_ID
    epilogue_warp_id: int = CFG.EPILOGUE_WARP_ID
    b_t: int = CFG.B_T
    threads_per_warp: int = CFG.THREADS_PER_WARP
    buffer_align_bytes: int = CFG.BUFFER_ALIGN_BYTES
    threads_per_cta: int = 0
    tmem_user_threads: int = 0
    tmem_lifecycle_barrier_id: int = 3
    num_regs_compute_group_0: int = CFG.NUM_REGS_COMPUTE_GROUP_0
    num_regs_compute_group_1: int = CFG.NUM_REGS_COMPUTE_GROUP_0
    num_regs_compute_group_2: int = CFG.NUM_REGS_COMPUTE_GROUP_1
    num_regs_other: int = CFG.NUM_REGS_OTHER

    # ---- SMEM / TMEM ring stage counts -----------------------------------------------
    smem_raw_stages: int = 8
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
    tmem_q_state_acc_stages: int = CFG.TMEM_Q_STATE_ACC_STAGES

    # ---- TMEM column offsets (state doubles as the final state acc) ------------------
    tmem_state_acc_offset: int = 0
    tmem_state_input_offset: int = 0
    tmem_q_state_acc_offset: int = 0
    tmem_state_k_acc_offset: int = 0
    tmem_u_input_offset: int = 0

    # ---- SMEM buffer cosizes ---------------------------------------------------------
    v_cosize: int = 0
    gate_cosize: int = 0
    gate_stage_elems: int = 0
    w_cosize: int = 0
    k_decay_cosize: int = 0
    q_decay_cosize: int = 0
    k_restore_cosize: int = 0
    o_cosize: int = 0

    # ---- TMA transaction bytes per stage ---------------------------------------------
    tma_k_bytes: int = 0
    tma_gate_bytes: int = 0
    tma_v_bytes: int = 0
    tma_w_bytes: int = 0
    intermediate_cosize: int = 0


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
) -> Gdn2PrepPrefillCfg:
    """Build the per-compile ``Gdn2PrepPrefillCfg`` (io_dtype in {Float16, BFloat16}); fills the derived TMEM column
    offsets and SMEM buffer cosizes.  ``tiles_per_head`` > 1 runs every gate head as ``tiles_per_head`` tiles of ``d_v`` value
    columns each (the d_v split)."""
    cfg = Gdn2PrepPrefillCfg(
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
    )
    cfg.checkpoint_dtype = io_dtype if checkpoint_dtype is None else checkpoint_dtype
    cfg.checkpoint_after_block = bool(enable_checkpoints and checkpoint_after_block)
    cfg.checkpoint_box_elems = min(128 // (cfg.checkpoint_dtype.width // 8), d_k)
    cfg.checkpoint_elem_bytes = cfg.checkpoint_dtype.width // 8
    cfg.checkpoint_store_elems = 16 // cfg.checkpoint_elem_bytes
    cfg.checkpoint_stage_elems = cfg.d_k * cfg.d_v
    if enable_checkpoints:
        cfg.smem_checkpoint_stages = 1 if cfg.checkpoint_dtype.width == 32 else 2
    cfg.smem_raw_bar_stages = cfg.smem_raw_stages + (cfg.smem_raw_stages % 2)
    cfg.state_live_lanes = 32 if d_v == 128 else 16
    cfg.state_io_coalesced = bool(state_dtype == cutlass.Float32 and d_k % 32 == 0 and d_v in (64, 128) and (use_initial_state or store_final_state))
    cfg.threads_per_cta = 16 * cfg.threads_per_warp
    cfg.tmem_user_threads = (
        1 + len(cfg.compute_group_2_warp_ids) + len(cfg.compute_group_0_warp_ids) + len(cfg.compute_group_1_warp_ids)
    ) * cfg.threads_per_warp
    if len(cfg.compute_group_0_warp_ids) != len(cfg.compute_group_2_warp_ids):
        raise ValueError("the state halves are packed by CG0 and by CG2: their warp counts must match")

    cfg.tmem_state_input_offset = cfg.tmem_state_acc_offset + cfg.d_k
    cfg.tmem_q_state_acc_offset = cfg.tmem_state_input_offset + (cfg.d_k // 2)
    cfg.tmem_state_k_acc_offset = cfg.tmem_q_state_acc_offset + cfg.tmem_q_state_acc_stages * cfg.b_t
    cfg.tmem_u_input_offset = cfg.tmem_state_k_acc_offset + cfg.b_t
    assert (cfg.tmem_u_input_offset + (cfg.b_t // 2)) <= 512

    cfg.v_cosize = cfg.smem_raw_stages * cfg.d_v * cfg.b_t
    cfg.gate_cosize = cfg.smem_raw_stages * cfg.d_k * cfg.b_t * (cfg.gate_dtype.width // 8) // 4
    cfg.gate_stage_elems = cfg.d_k * cfg.b_t
    cfg.w_cosize = cfg.smem_raw_stages * cfg.d_v * cfg.b_t
    cfg.k_decay_cosize = cfg.smem_decay_stages * cfg.d_k * cfg.b_t
    cfg.q_decay_cosize = cfg.smem_decay_stages * cfg.d_k * cfg.b_t
    cfg.k_restore_cosize = cfg.smem_decay_stages * cfg.d_k * cfg.b_t
    cfg.o_cosize = cfg.smem_o_stages * cfg.b_t * cfg.d_v
    cfg.intermediate_cosize = cfg.smem_intermediate_stages * 2 * cfg.b_t * cfg.b_t
    cfg.tma_k_bytes = cfg.d_k * cfg.b_t * (cfg.io_dtype.width // 8)
    cfg.tma_gate_bytes = cfg.d_k * cfg.b_t * (cfg.gate_dtype.width // 8)
    cfg.tma_v_bytes = cfg.d_v * cfg.b_t * (cfg.io_dtype.width // 8)
    cfg.tma_w_bytes = cfg.d_v * cfg.b_t * (cfg.io_dtype.width // 8)
    cfg.gate_cosize = cfg.smem_raw_stages * cfg.d_k
    cfg.gate_stage_elems = cfg.d_k
    cfg.tma_gate_bytes = cfg.d_k * 4
    cfg.smem_decay_stages = 4
    cfg.smem_intermediate_stages = 4
    cfg.k_decay_cosize = cfg.smem_decay_stages * cfg.d_k * cfg.b_t
    cfg.q_decay_cosize = cfg.smem_decay_stages * cfg.d_k * cfg.b_t
    cfg.k_restore_cosize = cfg.smem_decay_stages * cfg.d_k * cfg.b_t
    cfg.intermediate_cosize = cfg.smem_intermediate_stages * 2 * cfg.b_t * cfg.b_t
    return cfg


TENSORMAP_DESC_ARRAYS = 13  # per-batch runtime TMA descriptors: Q, K, V, Gate, Beta, W, O, Checkpoint, k_decay, q_decay, t, a, diag


# ---------------------------------------------------------------------------


frost_gdn2_prep_prefill_prologue.set_name_prefix("cudnn", remove_cutlass_symbol=False)
frost_gdn2_prep_prefill.set_name_prefix("cudnn", remove_cutlass_symbol=False)
