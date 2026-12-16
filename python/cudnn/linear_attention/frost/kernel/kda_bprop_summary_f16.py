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
Chunked Kimi Delta Attention (KDA) bprop state-summary kernel for SM100 / SM103 / SM107 (Cutlass primitives): the BT = 16
reverse state-gradient recurrence alone over q, k, Gate (+ a_log / dt_bias under safe_gate), Beta, dO and an optional
d_final_state seed (zero when absent); the single output is d_initial_state.

Algorithm overview (per chunk c, iterated c = compute_end-1 .. write_start):
  Inputs : Q[BT,DK], K[BT,DK], dO[BT,DV], Gate[BT,DK] (per-channel gate), Beta[BT] (scalar LR)
  State  : dstate[DK,DV]  (state gradient, held in TMEM, seeded from d_final_state or zero, accumulated backward)

  Preprocessing (compute group 0): g, K decay, K inv, Q decay as in the prefill, the decay scale exp2(g[BT-1,:]).
  Register MMA (warp 12): KK = K decay @ K inv^T; L = Beta * tril(KK, -1); T_inv by the blockwise inverse.
  Register MMA (warp 15): A = tril(Q decay @ K inv^T, 0).

  MMA order (tcgen05, warp 13; (S) = SMEM operand, (T) = TMEM operand):
  dU inter      : dU inter = dstate input(T) @ K inv
  dU intra      : dU intra += dO^T(S) @ A
  dstate Q-term : dstate Q-term += dO^T(S) @ Q decay
  dY            : dY = dU(T) @ T^-1
  dstate K-term : dstate K-term += -Beta.dY(T) @ K decay

  Epilogue (compute group 1): dstate captured for the next chunk (f16 pack); the item owning chunk 0 stores
  d_initial_state.

SMEM layout (stage counts live in kda_bprop_config.py and the kernel cfg; sizes at DK = DV = 128, bf16 io, fp32 Gate):
  Buffer                       Size (B)  Stages
  Q / K (raw)                  2 x 4096       2
  dO (raw)                         4096       2
  Gate (raw)                       8192       2
  Beta                               64       4
  K decay / K inv / Q decay    3 x 4096       2
  decay scale                       512       2
  T_inv + A (intermediate)         1024       2
  scheduler ticket ring               4       8    <-- next-tile publish ring
  steep scratch                    ~5.2 KB       -    <-- after every other buffer (STEEP_FAST / STEEP_EXACT; one element per
                                                      array under STEEP_OFF): KK / A corrections 2 x 2048, last-token decay
                                                      factors 2 x 512, ballot words 2 x 16 + 2 x 16, k inverse norms 64

TMEM layout (512 columns allocated):
  Buffer                  Cols
  dstate acc              128     <-- DKxDV fp32
  dstate input             64     <-- f16 packed
  dU acc                   16
  dY acc                   16
  -Beta.dY input            8     <-- f16 packed
  dU input                  8

Warp assignments (16 warps = 512 threads):
  warps 0-3     : compute group 0 - Gate prefix scan, decay operands
  warps 4-7     : compute group 1 - dstate seed, dU / -Beta.dY stagings, dstate capture, d_initial_state store
  warps 8-11    : exit after init
  warp  12      : register-MMA warp - KK and T_inv
  warp  13      : MMA warp       - every tcgen05 GEMM; TMEM lifecycle
  warp  14      : TMA load warp  - loads Q, K, Gate, dO
  warp  15      : epilogue warp  - register-MMA A tile
"""

import dataclasses
from dataclasses import dataclass
import functools
from typing import NamedTuple, Optional, Type

import cuda.bindings.driver as cuda_driver
from cudnn.frost.tile_dsl.consume import consume_then_arrive, release_zero
from ..common.state_io import tmem_row_matches
from .gdn2_recompute_f16 import copy_proven_state, finish_proof, proof_available, publish_proof_decision

import cutlass
import cutlass.experimental.cuda as cuda
import cutlass.experimental.primitives as nvvm
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack

from ..common.split_k import ORDER_CAPACITY, ORDER_ELEMENTS, ORDER_THREADS, decode_work_item, order_body
from ..common.tail import gate_body
from ..common.host import get_dtype
from ..common.blockwise_inverse import invert_unit_lower_16x16_fragments
from ..common.gdn2_state_grad import pack_dstate_operand, store_steep_keys, add_steep_du
from ..common.steep_decay import (
    encode_gate_exchange,
    STEEP_EXACT,
    STEEP_FAST,
    STEEP_OFF,
    exchange_offset,
    add_steep_corrections,
    classify_steep_channel,
    lane_steep_bits,
    row_operand_scales,
    steep_mode_for,
    steep_exit_unless_flagged,
    steep_row_corrections,
    steep_ticket,
    steep_tile_mask,
)
from ..common.thd import TENSOR_MAP_QWORDS, emit_seq_descs
from .kda_bprop_config import CFG

from cudnn.frost.tile_dsl.barrier import (
    wait_on_dependent_grids,
    advance,
    MBarrier,
    PipelineState,
    Producer,
)
from cudnn.frost.tile_dsl.handles import MmaDesc, SmemTile, tma_slice_runtime_desc
from cudnn.frost.tile_dsl.mma import mma_ss, mma_step, mma_ts_step
from cudnn.frost.tile_dsl.swizzle import swizzle_xor_128b, swizzle_xor_32b
from cudnn.frost.tile_dsl.tma import ld_global_v4, tma_load_tile, tma_tensormap_acquire
from cudnn.frost.tile_dsl.pointwise import (
    fadd2,
    sigmoid2,
    sigmoid,
    ffma2,
    fmul2,
    fp32_to_fp16,
    opaque_f32_zero,
)
from cudnn.frost.pdl import graph_pdl_default

USE_PDL = graph_pdl_default()

LOG2_E: float = 1.4426950408889634
DEFAULT_GATE_LOWER_BOUND: float = -5.0
L2_NORM_EPS: float = 1.0e-6


class KdaBpropSummaryBars(NamedTuple):
    """Every inter-warp handoff as an ``MBarrier`` over its ring."""

    mb_raw_ready: MBarrier
    mb_raw_done: MBarrier
    mb_do_ready: MBarrier
    mb_do_done: MBarrier

    mb_beta_ready: MBarrier
    mb_beta_done: MBarrier

    mb_du_acc_ready: MBarrier
    mb_dy_acc_ready: MBarrier

    mb_du_input_ready: MBarrier
    mb_neg_beta_dy_input_ready: MBarrier

    mb_k_decay_inv_ready: MBarrier
    mb_q_decay_ready: MBarrier
    mb_decay_done: MBarrier
    mb_decay_scale_ready: MBarrier
    mb_decay_scale_done: MBarrier
    mb_t_inv_ready: MBarrier
    mb_t_inv_done: MBarrier
    mb_a_ready: MBarrier
    mb_a_done: MBarrier

    mb_dstate_acc_ready: MBarrier
    mb_dstate_input_ready: MBarrier
    mb_dstate_acc_scaled: MBarrier

    mb_dstate0_acc_stored: MBarrier
    mb_tmem_done: MBarrier

    mb_scheduler_ready: MBarrier
    mb_scheduler_done: MBarrier
    mb_proof_decision: MBarrier | None
    proof_decision: object


def make_bars(cfg) -> KdaBpropSummaryBars:
    """KdaBpropSummaryBars constructor."""

    def alloc(n):
        return cutlass.Array(cutlass.Int64, n, space=cutlass.AddressSpace.smem, alignment=8)

    WARP = cfg.threads_per_warp
    CG0 = len(cfg.compute_group_0_warp_ids) * WARP
    CG1 = len(cfg.compute_group_1_warp_ids) * WARP
    MMA = 1
    SP = cfg.spin_waits
    TW = not SP

    return KdaBpropSummaryBars(
        mb_raw_ready=MBarrier(alloc(cfg.smem_raw_stages), try_wait=TW, spin=SP, stages=cfg.smem_raw_stages, init_count=1, producer=Producer.TMA_LOAD),
        mb_raw_done=MBarrier(alloc(cfg.smem_raw_stages), try_wait=TW, spin=SP, stages=cfg.smem_raw_stages, init_count=CG0, producer=Producer.THREAD),
        mb_do_ready=MBarrier(alloc(cfg.smem_raw_stages), try_wait=TW, spin=SP, stages=cfg.smem_raw_stages, init_count=1, producer=Producer.TMA_LOAD),
        mb_do_done=MBarrier(alloc(cfg.smem_raw_stages), try_wait=TW, spin=SP, stages=cfg.smem_raw_stages, init_count=MMA, producer=Producer.MMA_COMMIT),
        mb_beta_ready=MBarrier(alloc(cfg.smem_beta_stages), try_wait=TW, spin=SP, stages=cfg.smem_beta_stages, init_count=WARP, producer=Producer.THREAD),
        mb_beta_done=MBarrier(alloc(cfg.smem_beta_stages), try_wait=TW, spin=SP, stages=cfg.smem_beta_stages, init_count=WARP + CG1, producer=Producer.THREAD),
        mb_du_acc_ready=MBarrier(alloc(1), try_wait=TW, spin=SP, stages=1, init_count=MMA, producer=Producer.MMA_COMMIT),
        mb_dy_acc_ready=MBarrier(alloc(1), try_wait=TW, spin=SP, stages=1, init_count=MMA, producer=Producer.MMA_COMMIT),
        mb_du_input_ready=MBarrier(alloc(1), try_wait=TW, spin=SP, stages=1, init_count=CG1, producer=Producer.THREAD),
        mb_neg_beta_dy_input_ready=MBarrier(alloc(1), try_wait=TW, spin=SP, stages=1, init_count=CG1, producer=Producer.THREAD),
        mb_k_decay_inv_ready=MBarrier(
            alloc(cfg.smem_decay_stages), try_wait=TW, spin=SP, stages=cfg.smem_decay_stages, init_count=CG0, producer=Producer.THREAD
        ),
        mb_q_decay_ready=MBarrier(alloc(cfg.smem_decay_stages), try_wait=TW, spin=SP, stages=cfg.smem_decay_stages, init_count=CG0, producer=Producer.THREAD),
        mb_decay_done=MBarrier(alloc(cfg.smem_decay_stages), try_wait=TW, spin=SP, stages=cfg.smem_decay_stages, init_count=MMA, producer=Producer.MMA_COMMIT),
        mb_decay_scale_ready=MBarrier(
            alloc(cfg.smem_decay_stages), try_wait=TW, spin=SP, stages=cfg.smem_decay_stages, init_count=CG0, producer=Producer.THREAD
        ),
        mb_decay_scale_done=MBarrier(
            alloc(cfg.smem_decay_stages), try_wait=TW, spin=SP, stages=cfg.smem_decay_stages, init_count=CG1, producer=Producer.THREAD
        ),
        mb_t_inv_ready=MBarrier(
            alloc(cfg.smem_intermediate_stages), try_wait=TW, spin=SP, stages=cfg.smem_intermediate_stages, init_count=WARP, producer=Producer.THREAD
        ),
        mb_t_inv_done=MBarrier(
            alloc(cfg.smem_intermediate_stages), try_wait=TW, spin=SP, stages=cfg.smem_intermediate_stages, init_count=MMA, producer=Producer.MMA_COMMIT
        ),
        mb_a_ready=MBarrier(
            alloc(cfg.smem_intermediate_stages), try_wait=TW, spin=SP, stages=cfg.smem_intermediate_stages, init_count=WARP, producer=Producer.THREAD
        ),
        mb_a_done=MBarrier(
            alloc(cfg.smem_intermediate_stages), try_wait=TW, spin=SP, stages=cfg.smem_intermediate_stages, init_count=MMA, producer=Producer.MMA_COMMIT
        ),
        mb_dstate_acc_ready=MBarrier(alloc(1), try_wait=TW, spin=SP, stages=1, init_count=MMA, producer=Producer.MMA_COMMIT),
        mb_dstate_input_ready=MBarrier(alloc(1), try_wait=TW, spin=SP, stages=1, init_count=CG1, producer=Producer.THREAD),
        mb_dstate_acc_scaled=MBarrier(alloc(1), try_wait=TW, spin=SP, stages=1, init_count=CG1, producer=Producer.THREAD),
        mb_dstate0_acc_stored=MBarrier(alloc(1), try_wait=TW, spin=SP, stages=1, init_count=CG1, producer=Producer.THREAD),
        mb_tmem_done=MBarrier(alloc(1), try_wait=TW, spin=SP, stages=1, init_count=CG1, producer=Producer.THREAD),
        mb_scheduler_ready=MBarrier(alloc(cfg.scheduler_stages), try_wait=True, stages=cfg.scheduler_stages, init_count=1, producer=Producer.THREAD),
        mb_scheduler_done=MBarrier(
            alloc(cfg.scheduler_stages), try_wait=True, stages=cfg.scheduler_stages, init_count=15 * cfg.threads_per_warp, producer=Producer.THREAD
        ),
        mb_proof_decision=MBarrier(alloc(1), stages=1, try_wait=True, init_count=1, producer=Producer.THREAD) if cfg.proof_chunk else None,
        proof_decision=cutlass.Array(cutlass.Int32, 1, space=cutlass.AddressSpace.smem, alignment=4) if cfg.proof_chunk else None,
    )


@cute.jit
def scheduler_publish_next(cfg, bars, sScheduler, mScheduler, scheduler_state, num_ctas, elect_one):
    """TMA-LDG-warp side: pull the next tile off the global ticket, publish it."""
    if cutlass.const_expr(cfg.proof_one_wave):
        return cutlass.Int32(0x7fffffff), scheduler_state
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
        return cutlass.Int32(0x7fffffff), scheduler_state
    bars.mb_scheduler_ready[scheduler_state.idx].wait(scheduler_state.phase)
    next_tile = sScheduler[scheduler_state.idx]
    consume_then_arrive(bars.mb_scheduler_done[scheduler_state.idx], next_tile, rz)
    return next_tile, advance(scheduler_state, cfg.scheduler_stages)


@cute.jit
def proof_window(cfg, bars, num_chunks, window):
    """The second counted window may retire once the loader has sampled proof."""
    begin = cutlass.Int32(0)
    end = num_chunks
    if cutlass.const_expr(cfg.proof_chunk):
        boundary = cutlass.min(num_chunks, cutlass.Int32(cfg.proof_chunk))
        if window == 0:
            end = boundary
        else:
            begin = boundary
            if num_chunks > boundary:
                if proof_available(bars):
                    end = boundary
    return begin, end


@cute.jit
def proposal_end(cfg, batch, cu_seqlens, write_start, compute_end):
    """Shorten intermediate guesses while keeping the terminal zero-seeded piece exact."""
    if cutlass.const_expr(cfg.proposal_chunks):
        if batch + cutlass.Int32(2) < cu_seqlens.shape[0]:
            compute_end = cutlass.min(compute_end, write_start + cutlass.Int32(cfg.proposal_chunks))
    return compute_end


@cute.jit
def reverse_work_item(cfg, tile, items):
    batch, head, begin, end, tokens, chunks, write_start, write_end, compute_start, compute_end = decode_work_item(cfg, tile, items)
    if cutlass.const_expr(cfg.joined_proof_chunks):
        extra = cutlass.Int32(cfg.joined_proof_chunks)
        extra_tokens = extra * cfg.b_t
        return batch, head, begin, end + extra_tokens, tokens + extra_tokens, chunks + extra, write_start, write_end + extra, compute_start, compute_end + extra
    return batch, head, begin, end, tokens, chunks, write_start, write_end, compute_start, compute_end


@cute.jit
def proof_snapshot_flag(table, slot, head, batch):
    return (table.iterator + table.layout((slot, head, 11, batch))).raw_ptr().toint(cutlass.Int64)


@cute.jit
def proof_snapshot_lane(cfg, table, batch, head, warp, lane):
    # The 16-byte pieces of a warp's 32 value rows are contiguous in each
    # memory instruction. Tensor-memory rows keep their original lane order.
    state = (table.iterator + table.layout((batch, head, 0, 0))).raw_ptr()
    return state + warp * cfg.threads_per_warp * cfg.d_k + 4 * lane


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
    sK_inv_raw,
    sQ_decay_raw,
    sIntermediate_raw,
    sSteepTile_ptr,
    sSteepCorr_ptr,
    bars,
    rz,
) -> None:
    """Epilogue warp role (warp 15): the register-MMA A tile per chunk."""
    nvvm.setmaxregister(cfg.num_regs_other, nvvm.SetMaxRegisterAction.DECREASE)

    elect_one = nvvm.elect_sync()

    # ---- ldmatrix/stmatrix lane decode -----------------------------------------------
    b_row_coord = lane_idx % 8 + (cutlass.Int32(8) if (lane_idx // 16) else cutlass.Int32(0))
    b_col_offset = cutlass.Int32(8) if ((lane_idx // 8) % 2) else cutlass.Int32(0)
    a_row_coord = lane_idx % 8 + (cutlass.Int32(8) if ((lane_idx // 8) % 2) else cutlass.Int32(0))
    a_col_offset = cutlass.Int32(8) if ((lane_idx // 8) // 2) else cutlass.Int32(0)
    intermediate_row_coord = lane_idx & 7
    intermediate_col_coord = cutlass.Int32(0)
    if (lane_idx // 8) & 1:
        intermediate_row_coord = intermediate_row_coord + cutlass.Int32(8)
    if lane_idx // 8 >= 2:
        intermediate_col_coord = cutlass.Int32(8)
    intermediate_idx = intermediate_row_coord * cfg.b_t + swizzle_xor_32b(intermediate_row_coord, intermediate_col_coord)
    row_lo = lane_idx // 4
    row_hi = row_lo + cutlass.Int32(8)

    tril_incl_mask = cutlass.Int32(0)
    for accum_idx in cutlass.range_constexpr(8):
        row_coord = row_hi if cutlass.const_expr(accum_idx % 4 >= 2) else row_lo
        col_coord = (accum_idx // 4) * 8 + 2 * (lane_idx % 4)
        if cutlass.const_expr(accum_idx % 2 == 1):
            col_coord = col_coord + cutlass.Int32(1)
        tril_incl_mask = tril_incl_mask | (cutlass.Int32(1 << accum_idx) if row_coord >= col_coord else cutlass.Int32(0))
    chunk_serial_base = cutlass.Int32(0)

    scheduler_state = PipelineState.start(phase=0)
    tile_idx = cutlass.Int32(bidx)
    while tile_idx < total_tiles:
        batch_idx, head_idx, batch_start, batch_end, batch_seqlen, batch_num_chunks, write_start, write_end, compute_start, compute_end = reverse_work_item(
            cfg, tile_idx, mWorkItems
        )
        compute_end = proposal_end(cfg, batch_idx, cu_seqlens, write_start, compute_end)
        num_compute_chunks = compute_end - write_start
        for window in cutlass.range(2 if cfg.proof_chunk else 1, unroll=1):
            begin_rev, end_rev = proof_window(cfg, bars, num_compute_chunks, window)
            for rev_idx in cutlass.range(begin_rev, end_rev, unroll=1):
                chunk_serial = chunk_serial_base + rev_idx
                decay_stage = chunk_serial % cfg.smem_decay_stages
                intermediate_stage = chunk_serial % cfg.smem_intermediate_stages
                sK_inv_ptr = sK_inv_raw.data_ptr() + decay_stage * (cfg.b_t * cfg.d_k)
                sQ_decay_ptr = sQ_decay_raw.data_ptr() + decay_stage * (cfg.b_t * cfg.d_k)
                sIntermediate_ptr = sIntermediate_raw.data_ptr() + intermediate_stage * (cfg.intermediate_tiles * cfg.b_t * cfg.b_t)

                # ---- A = tril(Q decay @ K inv^T, 0) --------------------------------------
                output_phase = ((chunk_serial // cfg.smem_intermediate_stages) + 1) % 2
                if cutlass.const_expr(not cfg.late_stage_credit):
                    bars.mb_a_done[intermediate_stage].wait(output_phase)
                bars.mb_q_decay_ready[decay_stage].wait((chunk_serial // cfg.smem_decay_stages) % 2)
                steep_tile_ptr = sSteepTile_ptr + decay_stage * len(cfg.compute_group_0_warp_ids)
                steep_tile = steep_tile_mask(cfg, steep_tile_ptr)
                a_acc = cutlass.Array(cutlass.Float32, 8, alignment=16)
                for accum_idx in cutlass.range_constexpr(8):
                    a_acc[accum_idx] = cutlass.Float32(0.0)
                for i in cutlass.range_constexpr(cfg.d_k // 16):
                    a_col = i * 16 + a_col_offset
                    a_seg = a_col // 64
                    q_decay_frag = nvvm.ldmatrix(
                        sQ_decay_ptr + a_seg * (cfg.b_t * 64) + a_row_coord * 64 + swizzle_xor_128b(a_row_coord, a_col - a_seg * 64, elem_bytes=2),
                        4,
                        nvvm.MMALayout.ROW,
                    )
                    b_col = i * 16 + b_col_offset
                    b_seg = b_col // 64
                    k_inv_frag = nvvm.ldmatrix(
                        sK_inv_ptr + b_seg * (cfg.b_t * 64) + b_row_coord * 64 + swizzle_xor_128b(b_row_coord, b_col - b_seg * 64, elem_bytes=2),
                        4,
                        nvvm.MMALayout.ROW,
                    )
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
                    add_steep_corrections(cfg, a_acc, sSteepCorr_ptr + decay_stage * (2 * cfg.b_t * cfg.b_t) + cfg.b_t * cfg.b_t, lane_idx)
                for accum_idx in cutlass.range_constexpr(8):
                    a_acc[accum_idx] = a_acc[accum_idx] if (tril_incl_mask >> accum_idx) & 1 else cutlass.Float32(0.0)
                if cutlass.const_expr(cfg.late_stage_credit):
                    bars.mb_a_done[intermediate_stage].wait(output_phase)
                nvvm.stmatrix(
                    sIntermediate_ptr + intermediate_idx,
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

        chunk_serial_base += num_compute_chunks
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
    sK_decay_raw,
    sK_inv_raw,
    sIntermediate_raw,
    sBeta_raw,
    sSteepTile_ptr,
    sSteepCorr_ptr,
    bars,
    rz,
) -> None:
    """Register-MMA warp role (warp 12): the blockwise T_inv register MMAs in
    chunk order."""
    nvvm.setmaxregister(cfg.num_regs_other, nvvm.SetMaxRegisterAction.DECREASE)
    elect_one = nvvm.elect_sync()

    # ---- ldmatrix/stmatrix lane decode -----------------------------------------------
    b_row_coord = lane_idx % 8 + (cutlass.Int32(8) if (lane_idx // 16) else cutlass.Int32(0))
    b_col_offset = cutlass.Int32(8) if ((lane_idx // 8) % 2) else cutlass.Int32(0)
    a_row_coord = lane_idx % 8 + (cutlass.Int32(8) if ((lane_idx // 8) % 2) else cutlass.Int32(0))
    a_col_offset = cutlass.Int32(8) if ((lane_idx // 8) // 2) else cutlass.Int32(0)
    intermediate_row_coord = lane_idx & 7
    intermediate_col_coord = cutlass.Int32(0)
    if (lane_idx // 8) & 1:
        intermediate_row_coord = intermediate_row_coord + cutlass.Int32(8)
    if lane_idx // 8 >= 2:
        intermediate_col_coord = cutlass.Int32(8)
    intermediate_idx = intermediate_row_coord * cfg.b_t + swizzle_xor_32b(intermediate_row_coord, intermediate_col_coord)
    row_lo = lane_idx // 4
    row_hi = row_lo + cutlass.Int32(8)

    # tril bitmask: bit i = row > col for accum index i
    tril_strict_mask = cutlass.Int32(0)
    for accum_idx in cutlass.range_constexpr(8):
        row_coord = row_hi if cutlass.const_expr(accum_idx % 4 >= 2) else row_lo
        col_coord = (accum_idx // 4) * 8 + 2 * (lane_idx % 4)
        if cutlass.const_expr(accum_idx % 2 == 1):
            col_coord = col_coord + cutlass.Int32(1)
        tril_strict_mask = tril_strict_mask | (cutlass.Int32(1 << accum_idx) if row_coord > col_coord else cutlass.Int32(0))

    chunk_serial_base = cutlass.Int32(0)
    scheduler_state = PipelineState.start(phase=0)
    tile_idx = cutlass.Int32(bidx)
    while tile_idx < total_tiles:
        batch_idx, head_idx, batch_start, batch_end, batch_seqlen, batch_num_chunks, write_start, write_end, compute_start, compute_end = reverse_work_item(
            cfg, tile_idx, mWorkItems
        )
        compute_end = proposal_end(cfg, batch_idx, cu_seqlens, write_start, compute_end)
        num_compute_chunks = compute_end - write_start
        for window in cutlass.range(2 if cfg.proof_chunk else 1, unroll=1):
            begin_rev, end_rev = proof_window(cfg, bars, num_compute_chunks, window)
            for rev_idx in cutlass.range(begin_rev, end_rev, unroll=1):
                chunk_serial = chunk_serial_base + rev_idx
                decay_stage = chunk_serial % cfg.smem_decay_stages
                intermediate_stage = chunk_serial % cfg.smem_intermediate_stages
                sBeta_ptr = sBeta_raw.data_ptr() + (chunk_serial % cfg.smem_beta_stages) * cfg.b_t
                sK_inv_ptr = sK_inv_raw.data_ptr() + decay_stage * (cfg.b_t * cfg.d_k)
                sK_decay_ptr = sK_decay_raw.data_ptr() + decay_stage * (cfg.b_t * cfg.d_k)
                sIntermediate_ptr = sIntermediate_raw.data_ptr() + intermediate_stage * (cfg.intermediate_tiles * cfg.b_t * cfg.b_t)

                output_phase = ((chunk_serial // cfg.smem_intermediate_stages) + 1) % 2
                if cutlass.const_expr(not cfg.late_stage_credit):
                    bars.mb_t_inv_done[intermediate_stage].wait(output_phase)

                # ---- KK = K decay @ K inv^T ----------------------------------------------
                bars.mb_k_decay_inv_ready[decay_stage].wait((chunk_serial // cfg.smem_decay_stages) % 2)
                steep_tile_ptr = sSteepTile_ptr + decay_stage * len(cfg.compute_group_0_warp_ids)
                steep_tile = steep_tile_mask(cfg, steep_tile_ptr)
                kk_a_row = a_row_coord
                kk_acc = cutlass.Array(cutlass.Float32, 8, alignment=16)
                for accum_idx in cutlass.range_constexpr(8):
                    kk_acc[accum_idx] = cutlass.Float32(0.0)
                for i in cutlass.range_constexpr(cfg.d_k // 16):
                    a_col = i * 16 + a_col_offset
                    a_seg = a_col // 64
                    k_decay_frag = nvvm.ldmatrix(
                        sK_decay_ptr + a_seg * (cfg.b_t * 64) + kk_a_row * 64 + swizzle_xor_128b(kk_a_row, a_col - a_seg * 64, elem_bytes=2),
                        4,
                        nvvm.MMALayout.ROW,
                    )
                    b_col = i * 16 + b_col_offset
                    b_seg = b_col // 64
                    k_inv_frag = nvvm.ldmatrix(
                        sK_inv_ptr + b_seg * (cfg.b_t * 64) + b_row_coord * 64 + swizzle_xor_128b(b_row_coord, b_col - b_seg * 64, elem_bytes=2),
                        4,
                        nvvm.MMALayout.ROW,
                    )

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
                    add_steep_corrections(cfg, kk_acc, sSteepCorr_ptr + decay_stage * (2 * cfg.b_t * cfg.b_t), lane_idx)

                # ---- L = Beta * tril(KK, -1) ---------------------------------------------
                bars.mb_beta_ready[chunk_serial % cfg.smem_beta_stages].wait((chunk_serial // cfg.smem_beta_stages) % 2)
                beta_lo = (sBeta_ptr + row_lo).load().to(cutlass.Float32)
                beta_hi = (sBeta_ptr + row_hi).load().to(cutlass.Float32)
                bars.mb_beta_done[chunk_serial % cfg.smem_beta_stages].arrive()
                l_regs = cutlass.Array(cutlass.Float32, 8, alignment=16)
                for accum_idx in cutlass.range_constexpr(8):
                    beta_scale = beta_lo if accum_idx % 4 < 2 else beta_hi
                    lower = kk_acc[accum_idx] if (tril_strict_mask >> accum_idx) & 1 else cutlass.Float32(0.0)
                    l_regs[accum_idx] = lower * beta_scale

                # ---- T_inv = (I + L)^-1 --------------------------------------------------
                tinv_acc = cutlass.Array(cutlass.Float32, 8, alignment=16)
                invert_unit_lower_16x16_fragments(cfg, l_regs, tinv_acc, lane_idx)

                if cutlass.const_expr(cfg.late_stage_credit):
                    bars.mb_t_inv_done[intermediate_stage].wait(output_phase)
                nvvm.stmatrix(
                    sIntermediate_ptr + 1 * (cfg.b_t * cfg.b_t) + intermediate_idx,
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
        chunk_serial_base += num_compute_chunks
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
    tmem_base_holder,
    sK_decay,
    sK_inv,
    sK_inv_trans,
    sDo,
    sDo_trans,
    sQ_decay_trans,
    sK_decay_trans,
    sIntermediate,
    bars,
    rz,
) -> None:
    """tcgen05-MMA warp role (warp 13): issues every tcgen05 GEMM and owns
    the TMEM lifecycle."""
    elect_one = nvvm.elect_sync()

    nvvm.setmaxregister(cfg.num_regs_other, nvvm.SetMaxRegisterAction.DECREASE)
    nvvm.tcgen05_alloc(tmem_base_holder, cutlass.Int32(512), group=nvvm.CTAGroup.CTA_1)
    nvvm.barrier_cta_sync(cfg.tmem_lifecycle_barrier_id, thread_count=cfg.tmem_user_threads)
    tmem_base = tmem_base_holder.load()
    bytes_per_element = cfg.io_dtype.width // 8

    # ---- chunk-invariant GEMM descriptors --------------------------------------------
    instruction_descriptor_mv_nt = nvvm.Tcgen05InstrDesc.build(
        c_dtype=cutlass.Float32,
        a_dtype=cfg.io_dtype,
        b_dtype=cfg.io_dtype,
        n_dim=cfg.b_t,
        m_dim=cfg.d_v,
    )
    bmm_dstate_k_inv_desc = MmaDesc(
        M=cfg.d_v,
        N=cfg.b_t,
        K=cfg.d_k,
        bpe_a=bytes_per_element,
        bpe_b=bytes_per_element,
        tile_k_hw=16,
        btranspose=False,
        cta_group=1,
        idesc=instruction_descriptor_mv_nt,
        kind=nvvm.Tcgen05MMAKind.F16,
    )
    instruction_descriptor_du_at = nvvm.Tcgen05InstrDesc.build(
        c_dtype=cutlass.Float32,
        a_dtype=cfg.io_dtype,
        b_dtype=cfg.io_dtype,
        n_dim=cfg.b_t,
        m_dim=cfg.d_v,
        a_major=1,
        b_major=1,
    )
    bmm_do_a_desc = MmaDesc(
        M=cfg.d_v,
        N=cfg.b_t,
        K=cfg.b_t,
        bpe_a=bytes_per_element,
        bpe_b=bytes_per_element,
        tile_k_hw=16,
        btranspose=True,
        atranspose=True,
        cta_group=1,
        idesc=instruction_descriptor_du_at,
        kind=nvvm.Tcgen05MMAKind.F16,
    )
    instruction_descriptor_dstate_q_at = nvvm.Tcgen05InstrDesc.build(
        c_dtype=cutlass.Float32,
        a_dtype=cfg.io_dtype,
        b_dtype=cfg.io_dtype,
        n_dim=cfg.d_k,
        m_dim=cfg.d_v,
        a_major=1,
        b_major=1,
    )
    bmm_do_q_decay_desc = MmaDesc(
        M=cfg.d_v,
        N=cfg.d_k,
        K=cfg.b_t,
        bpe_a=bytes_per_element,
        bpe_b=bytes_per_element,
        tile_k_hw=16,
        btranspose=True,
        atranspose=True,
        cta_group=1,
        idesc=instruction_descriptor_dstate_q_at,
        kind=nvvm.Tcgen05MMAKind.F16,
    )
    instruction_descriptor_mv_nt_t = nvvm.Tcgen05InstrDesc.build(
        c_dtype=cutlass.Float32,
        a_dtype=cfg.io_dtype,
        b_dtype=cfg.io_dtype,
        n_dim=cfg.b_t,
        m_dim=cfg.d_v,
        b_major=1,
    )
    bmm_du_t_inv_trans_desc = MmaDesc(
        M=cfg.d_v,
        N=cfg.b_t,
        K=cfg.b_t,
        bpe_a=bytes_per_element,
        bpe_b=bytes_per_element,
        tile_k_hw=16,
        btranspose=True,
        cta_group=1,
        idesc=instruction_descriptor_mv_nt_t,
        kind=nvvm.Tcgen05MMAKind.F16,
    )
    instruction_descriptor_dstate_k = nvvm.Tcgen05InstrDesc.build(
        c_dtype=cutlass.Float32,
        a_dtype=cfg.io_dtype,
        b_dtype=cfg.io_dtype,
        n_dim=cfg.d_k,
        m_dim=cfg.d_v,
        b_major=1,
    )
    bmm_dy_k_decay_desc = MmaDesc(
        M=cfg.d_v,
        N=cfg.d_k,
        K=cfg.b_t,
        bpe_a=bytes_per_element,
        bpe_b=bytes_per_element,
        tile_k_hw=16,
        btranspose=True,
        cta_group=1,
        idesc=instruction_descriptor_dstate_k,
        kind=nvvm.Tcgen05MMAKind.F16,
    )

    dstate_input_index = PipelineState.start(phase=0)
    du_input_index = PipelineState.start(phase=0)
    neg_beta_dy_index = PipelineState.start(phase=0)

    do_seg = (cfg.b_t * cfg.d_v * (cfg.io_dtype.width // 8)) >> 4
    op_seg = (cfg.b_t * cfg.d_k * (cfg.io_dtype.width // 8)) >> 4
    intermediate_seg = (cfg.intermediate_tiles * cfg.b_t * cfg.b_t * (cfg.io_dtype.width // 8)) >> 4
    intermediate_slot = (cfg.b_t * cfg.b_t * (cfg.io_dtype.width // 8)) >> 4
    d_do_trans0 = sDo_trans[0].desc()
    d_qd_trans0 = sQ_decay_trans[0].desc()
    d_kd_trans0 = sK_decay_trans[0].desc()
    d_ki_trans0 = sK_inv_trans[0].desc()
    d_int0 = sIntermediate[0].desc()
    sK_decay[0].desc()
    sDo[0].desc()
    d_ki0 = sK_inv[0].desc()
    dstate0_index = PipelineState.start(phase=0)

    chunk_serial_base = cutlass.Int32(0)
    scheduler_state = PipelineState.start(phase=0)
    tile_idx = cutlass.Int32(bidx)
    while tile_idx < total_tiles:
        batch_idx, head_idx, batch_start, batch_end, batch_seqlen, batch_num_chunks, write_start, write_end, compute_start, compute_end = reverse_work_item(
            cfg, tile_idx, mWorkItems
        )
        compute_end = proposal_end(cfg, batch_idx, cu_seqlens, write_start, compute_end)
        num_compute_chunks = compute_end - write_start
        for window in cutlass.range(2 if cfg.proof_chunk else 1, unroll=1):
            begin_rev, end_rev = proof_window(cfg, bars, num_compute_chunks, window)
            for rev_idx in cutlass.range(begin_rev, end_rev, unroll=1):
                chunk_serial = chunk_serial_base + rev_idx
                decay_stage = chunk_serial % cfg.smem_decay_stages
                intermediate_stage = chunk_serial % cfg.smem_intermediate_stages
                decay_phase = (chunk_serial // cfg.smem_decay_stages) % 2
                intermediate_phase = (chunk_serial // cfg.smem_intermediate_stages) % 2
                has_dstate = cutlass.Boolean(rev_idx > 0)
                if cutlass.const_expr(cfg.use_dstate_in):
                    has_dstate = cutlass.Boolean(True)
                raw_stage_idx = chunk_serial % cfg.smem_raw_stages

                # ---- stage-derived operand descriptors -----------------------------------
                decay_op_off = decay_stage * op_seg
                d_do_trans = d_do_trans0 + raw_stage_idx * do_seg
                d_qd_trans = d_qd_trans0 + decay_op_off
                d_kd_trans = d_kd_trans0 + decay_op_off
                d_ki_trans0 + decay_op_off
                d_int = d_int0 + intermediate_stage * intermediate_seg
                d_int_tinv = d_int + intermediate_slot

                # ---- decay + dO operand guards -------------------------------------------
                bars.mb_k_decay_inv_ready[decay_stage].wait(decay_phase)
                if cutlass.const_expr(not cfg.split_dstate_input):
                    bars.mb_do_ready[raw_stage_idx].wait((chunk_serial // cfg.smem_raw_stages) % 2)

                # ---- dU inter = dstate input(T) @ K inv ----------------------------------
                if has_dstate:
                    bars.mb_dstate_input_ready.wait(dstate_input_index.phase)
                    a_ptr = nvvm.make_tmem_ptr((tmem_base + cfg.tmem_dstate_input_offset), cutlass.Int8)
                    b_desc = d_ki0 + decay_op_off
                    c_ptr = nvvm.make_tmem_ptr((tmem_base + cfg.tmem_du_acc_offset), cutlass.Float32)
                    for i in cutlass.range_constexpr(bmm_dstate_k_inv_desc.num_subtiles_B):
                        for k in cutlass.range_constexpr(bmm_dstate_k_inv_desc.sps_B):
                            if cutlass.const_expr(
                                cfg.split_dstate_input and i * bmm_dstate_k_inv_desc.sps_B + k == bmm_dstate_k_inv_desc.num_k_steps // 2
                            ):
                                bars.mb_dstate_acc_scaled.wait(dstate_input_index.phase)
                            mma_ts_step(
                                bmm_dstate_k_inv_desc,
                                a_ptr.subview(i * bmm_dstate_k_inv_desc.sps_B * bmm_dstate_k_inv_desc.tmem_advance_A),
                                b_desc + i * (bmm_dstate_k_inv_desc.smem_subtile_B >> 4),
                                c_ptr,
                                k,
                                cutlass.Boolean(i + k > 0),
                            )
                    dstate_input_index = advance(dstate_input_index, 1)

                # ---- dU intra += dO^T(S) @ A ---------------------------------------------
                if cutlass.const_expr(cfg.split_dstate_input):
                    bars.mb_do_ready[raw_stage_idx].wait((chunk_serial // cfg.smem_raw_stages) % 2)
                if cutlass.const_expr(cfg.q_state_before_a):
                    bars.mb_q_decay_ready[decay_stage].wait(decay_phase)
                    mma_ss(
                        bmm_do_q_decay_desc,
                        d_do_trans,
                        d_qd_trans,
                        nvvm.make_tmem_ptr((tmem_base + cfg.tmem_dstate_acc_offset), cutlass.Float32),
                        accumulate=has_dstate,
                    )
                bars.mb_a_ready[intermediate_stage].wait(intermediate_phase)
                mma_ss(
                    bmm_do_a_desc,
                    d_do_trans,
                    d_int,
                    nvvm.make_tmem_ptr((tmem_base + cfg.tmem_du_acc_offset), cutlass.Float32),
                    accumulate=has_dstate,
                )
                if elect_one:
                    bars.mb_du_acc_ready.arrive(cta_group=1)
                    bars.mb_a_done[intermediate_stage].arrive(cta_group=1)

                # ---- dstate Q-term += dO^T(S) @ Q decay ----------------------------------
                if cutlass.const_expr(not cfg.q_state_before_a):
                    bars.mb_q_decay_ready[decay_stage].wait(decay_phase)
                    mma_ss(
                        bmm_do_q_decay_desc,
                        d_do_trans,
                        d_qd_trans,
                        nvvm.make_tmem_ptr((tmem_base + cfg.tmem_dstate_acc_offset), cutlass.Float32),
                        accumulate=has_dstate,
                    )
                if elect_one:
                    bars.mb_do_done[raw_stage_idx].arrive(cta_group=1)

                # ---- dY = dU(T) @ T^-1 ---------------------------------------------------
                bars.mb_t_inv_ready[intermediate_stage].wait(intermediate_phase)
                bars.mb_du_input_ready.wait(du_input_index.phase)
                du_input_index = advance(du_input_index, 1)
                a_ptr = nvvm.make_tmem_ptr((tmem_base + cfg.tmem_du_input_offset), cutlass.Int8)
                dy_b_desc = d_int_tinv
                c_ptr = nvvm.make_tmem_ptr((tmem_base + cfg.tmem_dy_acc_offset), cutlass.Float32)
                for i in cutlass.range_constexpr(bmm_du_t_inv_trans_desc.num_subtiles_B):
                    for k in cutlass.range_constexpr(bmm_du_t_inv_trans_desc.sps_B):
                        mma_ts_step(
                            bmm_du_t_inv_trans_desc,
                            a_ptr.subview(i * bmm_du_t_inv_trans_desc.sps_B * bmm_du_t_inv_trans_desc.tmem_advance_A),
                            dy_b_desc + i * (bmm_du_t_inv_trans_desc.smem_subtile_B >> 4),
                            c_ptr,
                            k,
                            cutlass.Boolean(i + k > 0),
                        )
                if elect_one:
                    bars.mb_dy_acc_ready.arrive(cta_group=1)
                    bars.mb_t_inv_done[intermediate_stage].arrive(cta_group=1)

                # ---- dstate K-term += -Beta.dY(T) @ K decay ------------------------------
                bars.mb_neg_beta_dy_input_ready.wait(neg_beta_dy_index.phase)
                neg_beta_dy_index = advance(neg_beta_dy_index, 1)
                a_ptr = nvvm.make_tmem_ptr((tmem_base + cfg.tmem_neg_beta_dy_input_offset), cutlass.Int8)
                b_desc = d_kd_trans
                c_ptr = nvvm.make_tmem_ptr((tmem_base + cfg.tmem_dstate_acc_offset), cutlass.Float32)
                for i in cutlass.range_constexpr(bmm_dy_k_decay_desc.num_subtiles_B):
                    for k in cutlass.range_constexpr(bmm_dy_k_decay_desc.sps_B):
                        mma_ts_step(
                            bmm_dy_k_decay_desc,
                            a_ptr.subview(i * bmm_dy_k_decay_desc.sps_B * bmm_dy_k_decay_desc.tmem_advance_A),
                            b_desc + i * (bmm_dy_k_decay_desc.smem_subtile_B >> 4),
                            c_ptr,
                            k,
                            cutlass.Boolean(True),
                        )
                if elect_one:
                    bars.mb_dstate_acc_ready.arrive(cta_group=1)
                    bars.mb_decay_done[decay_stage].arrive(cta_group=1)

        # ---- tile end: dstate0 store wait --------------------------------------------
        if cutlass.const_expr(not cfg.proof_one_wave):
            if num_compute_chunks > 0:
                bars.mb_dstate0_acc_stored.wait(dstate0_index.phase)
                dstate0_index = advance(dstate0_index, 1)
        chunk_serial_base += num_compute_chunks
        tile_idx, scheduler_state = scheduler_next_tile(cfg, bars, sScheduler, scheduler_state, elect_one, rz)
    bars.mb_tmem_done[0].wait(0)
    nvvm.tcgen05_relinquish_alloc_permit(group=nvvm.CTAGroup.CTA_1)
    nvvm.tcgen05_dealloc(
        nvvm.make_tmem_ptr(tmem_base, cutlass.Int8),
        cutlass.Int32(512),
        group=nvvm.CTAGroup.CTA_1,
    )


@cute.jit
def stage_beta(cfg, bars, mBeta, sBeta_raw, chunk_serial, chunk_start, batch_start, batch_seqlen, head_idx, lane_idx):
    beta_stage = chunk_serial % cfg.smem_beta_stages
    bars.mb_beta_done[beta_stage].wait(((chunk_serial // cfg.smem_beta_stages) + 1) % 2)
    if lane_idx < cfg.b_t:
        token_idx = chunk_start + lane_idx
        beta_value = cutlass.Float32(0.0)
        if token_idx < batch_seqlen:
            beta_value = mBeta[batch_start + token_idx, head_idx].to(cutlass.Float32)
            if cutlass.const_expr(cfg.beta_sigmoid):
                beta_value = (sigmoid(beta_value) * (2.0 if cfg.allow_neg_eigval else 1.0)).to(mBeta.element_type).to(cutlass.Float32)
        sBeta_raw[beta_stage * cfg.b_t + lane_idx] = beta_value
    bars.mb_beta_ready[beta_stage].arrive()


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
    sQ_raw,
    sK_raw,
    sGate_raw,
    sDo_raw,
    desc_q_base,
    desc_k_base,
    desc_gate_base,
    desc_do_base,
    bars,
    q_ratio,
    k_ratio,
    mBeta,
    sBeta_raw,
    mProofState,
) -> None:
    """TMA-LDG warp role (warp 14): persistent tile-scheduler loop issuing
    every G->S TMA load."""
    nvvm.setmaxregister(cfg.num_regs_other, nvvm.SetMaxRegisterAction.DECREASE)

    raw_index = PipelineState.start(phase=1)
    scheduler_state = PipelineState.start(phase=1)

    elect_one = nvvm.elect_sync()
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
    gate_box_elems = cutlass.const_expr(128 // (cfg.gate_dtype.width // 8))
    sGate_tma = SmemTile(
        base=sGate_raw,
        elems_per_stage=(cfg.d_k * cfg.b_t),
        stages=cfg.smem_raw_stages,
        leading_byte_offset=0,
        stride_byte_offset=0,
        layout=0,
        tma_loads_per_tile=(cfg.d_k // gate_box_elems),
        tma_granu_elems=gate_box_elems,
        tma_subtile_stride_elems=(cfg.b_t * 32),
    )
    sDo_tma = SmemTile(
        base=sDo_raw,
        elems_per_stage=(cfg.d_v * cfg.b_t),
        stages=cfg.smem_raw_stages,
        leading_byte_offset=0,
        stride_byte_offset=0,
        layout=0,
        tma_loads_per_tile=(cfg.d_v // 64),
        tma_granu_elems=64,
        tma_subtile_stride_elems=(cfg.b_t * 64),
    )
    l2_hint = None
    if cutlass.const_expr(cfg.proof_chunk and cfg.retain_resident_inputs):
        l2_hint = nvvm.inline_ptx(
            "createpolicy.fractional.L2::evict_last.b64 $0, 1.0;",
            write_only_types=[cutlass.Int64], read_only_args=[],
        )
    chunk_serial_base = cutlass.Int32(0)
    tile_idx = cutlass.Int32(bidx)
    while tile_idx < total_tiles:
        batch_idx, head_idx, batch_start, batch_end, batch_seqlen, batch_num_chunks, write_start, write_end, compute_start, compute_end = reverse_work_item(
            cfg, tile_idx, mWorkItems
        )
        head_o = head_idx
        head_q = head_idx // q_ratio
        head_k = head_idx // k_ratio
        slot = batch_idx * cutlass.Int32(TENSOR_MAP_QWORDS)
        desc_q_slot = (desc_q_base + slot).tospace(cutlass.AddressSpace.generic)
        desc_k_slot = (desc_k_base + slot).tospace(cutlass.AddressSpace.generic)
        desc_gate_slot = (desc_gate_base + slot).tospace(cutlass.AddressSpace.generic)
        desc_do_slot = (desc_do_base + slot).tospace(cutlass.AddressSpace.generic)
        if elect_one:
            tma_tensormap_acquire(desc_q_slot)
            tma_tensormap_acquire(desc_k_slot)
            tma_tensormap_acquire(desc_gate_slot)
            tma_tensormap_acquire(desc_do_slot)
        compute_end = proposal_end(cfg, batch_idx, cu_seqlens, write_start, compute_end)
        num_compute_chunks = compute_end - write_start
        for window in cutlass.range(2 if cfg.proof_chunk else 1, unroll=1):
            if cutlass.const_expr(cfg.proof_chunk):
                if window != 0 and num_compute_chunks > cutlass.Int32(cfg.proof_chunk):
                    publish_proof_decision(cfg, bars, mProofState, head_o, elect_one, cutlass.Int32(cfg.proof_signal_slot))
            begin_rev, end_rev = proof_window(cfg, bars, num_compute_chunks, window)
            for rev_idx in cutlass.range(begin_rev, end_rev, unroll=1):
                chunk_idx = compute_end - cutlass.Int32(1) - rev_idx
                chunk_start = chunk_idx * cfg.b_t

                # ---- Q / K / Gate loads: one transaction barrier per stage ---------------
                bars.mb_raw_done[raw_index.idx].wait(raw_index.phase)
                if elect_one:
                    bars.mb_raw_ready[raw_index.idx].arrive(n_bytes=cfg.tma_q_bytes + cfg.tma_k_bytes + cfg.tma_gate_bytes)
                raw_ready_ptr = bars.mb_raw_ready[raw_index.idx].smem_ptr
                issuer = elect_one if cutlass.const_expr(cfg.proof_one_wave) else None
                q_slice = tma_slice_runtime_desc(desc_q_slot, cutlass.Int32(0), head_q, chunk_start)
                tma_load_tile(sQ_tma[raw_index.idx], q_slice, raw_ready_ptr, acquire=False, issuer=issuer, l2_cache_hint=l2_hint)
                k_slice = tma_slice_runtime_desc(desc_k_slot, cutlass.Int32(0), head_k, chunk_start)
                tma_load_tile(sK_tma[raw_index.idx], k_slice, raw_ready_ptr, acquire=False, issuer=issuer, l2_cache_hint=l2_hint)
                gate_slice = tma_slice_runtime_desc(desc_gate_slot, cutlass.Int32(0), head_o, chunk_start)
                tma_load_tile(sGate_tma[raw_index.idx], gate_slice, raw_ready_ptr, acquire=False, issuer=issuer, l2_cache_hint=l2_hint)

                # ---- dO load -------------------------------------------------------------
                bars.mb_do_done[raw_index.idx].wait(raw_index.phase)
                if elect_one:
                    bars.mb_do_ready[raw_index.idx].arrive(n_bytes=cfg.tma_do_bytes)
                do_slice = tma_slice_runtime_desc(desc_do_slot, cutlass.Int32(0), head_o, chunk_start)
                tma_load_tile(sDo_tma[raw_index.idx], do_slice, bars.mb_do_ready[raw_index.idx].smem_ptr, acquire=False, issuer=issuer, l2_cache_hint=l2_hint)
                if cutlass.const_expr(cfg.beta_loader):
                    stage_beta(cfg, bars, mBeta, sBeta_raw, chunk_serial_base + rev_idx, chunk_start, batch_start, batch_seqlen, head_idx, lane_idx)
                raw_index = advance(raw_index, cfg.smem_raw_stages)
        if cutlass.const_expr(cfg.beta_loader):
            chunk_serial_base += num_compute_chunks
        next_tile, scheduler_state = scheduler_publish_next(cfg, bars, sScheduler, mScheduler, scheduler_state, num_ctas, elect_one)
        tile_idx = next_tile


@cute.jit
def gate_scale(cfg, raw_gate: cutlass.Float32) -> cutlass.Float32:
    """Map raw gate to the log2-domain decay increment used by KDA."""

    if cutlass.const_expr(cfg.safe_gate):
        return cfg.gate_scale_log2 * sigmoid(raw_gate)
    if cutlass.const_expr(cfg.log_gate):
        return raw_gate * cutlass.Float32(LOG2_E)
    return cute.math.log2(raw_gate + cutlass.Float32(1e-10), fastmath=True)


@cute.jit
def compute0_warp_group(
    cfg,
    cg0_group: cutlass.Constexpr[int],
    total_tiles,
    bidx,
    num_ctas,
    cu_seqlens,
    mWorkItems,
    sScheduler,
    lane_idx,
    warp_idx,
    scale,
    mA_log,
    mDt_bias,
    mBeta,
    sBeta_raw,
    sK_inv_raw,
    sGate_raw,
    sGate_load_ptr,
    sK_raw,
    sQ_raw,
    sK_decay_raw,
    sQ_decay_raw,
    sDecay_scale_raw,
    sSteepScan_ptr,
    sSteepLast_ptr,
    sSteepTile_ptr,
    sSteepCorr_ptr,
    mSteepSlot,
    mDstateScratch,
    sSteepNorm_ptr,
    bars,
    rz,
) -> None:
    """WG0 warp role (warps 0-3): persistent tile-scheduler loop running the gate prefix scan and materializing the decay
    operands into tcgen05 SMEM for every chunk."""
    nvvm.setmaxregister(
        cfg.num_regs_compute_group_0,
        nvvm.SetMaxRegisterAction.INCREASE if cfg.num_regs_compute_group_0 >= 65536 // cfg.threads_per_cta else nvvm.SetMaxRegisterAction.DECREASE,
    )
    elect_one = nvvm.elect_sync()
    cg0_warp = warp_idx - (cfg.compute_group_0_warp_ids[0] if cutlass.const_expr(cg0_group == 0) else cfg.compute_group_0b_warp_ids[0])
    cg0_sync_id = cfg.cg0_sync_barrier_id if cutlass.const_expr(cg0_group == 0) else cfg.cg0_sync_barrier_id_b
    steep_norm_base = sSteepNorm_ptr + cg0_group * cfg.b_t
    dk_halves = cutlass.const_expr(cfg.d_k // 64)
    channel_rows = cutlass.const_expr(cfg.d_k // len(cfg.compute_group_0_warp_ids))
    channel_active = cutlass.Boolean(True)
    channel_dim = cg0_warp * cfg.threads_per_warp + lane_idx
    if cutlass.const_expr(channel_rows < cfg.threads_per_warp):
        channel_active = lane_idx < cutlass.Int32(channel_rows)
        channel_dim = cg0_warp * channel_rows + lane_idx % channel_rows
    # Keep the gate defaults and scale in registers for packed PTX.
    gate_zero = opaque_f32_zero()
    gate_one = gate_zero + cutlass.Float32(1.0)
    gate_scale_log2 = gate_one * cutlass.Float32(cfg.gate_scale_log2)
    cg0_a_log_exp = gate_one
    cg0_dt_bias_value = gate_zero
    chunk_serial_base = cutlass.Int32(0)
    scheduler_state = PipelineState.start(phase=0)
    tile_idx = cutlass.Int32(bidx)
    while tile_idx < total_tiles:
        batch_idx, head_idx, batch_start, batch_end, batch_seqlen, batch_num_chunks, write_start, write_end, compute_start, compute_end = reverse_work_item(
            cfg, tile_idx, mWorkItems
        )
        compute_end = proposal_end(cfg, batch_idx, cu_seqlens, write_start, compute_end)
        num_compute_chunks = compute_end - write_start
        if cutlass.const_expr(mA_log is not None):
            if num_compute_chunks > 0:
                cg0_a_log_exp = cute.math.exp2(mA_log[head_idx].to(cutlass.Float32) * LOG2_E, fastmath=True)
        if cutlass.const_expr(mDt_bias is not None):
            if num_compute_chunks > 0:
                cg0_dt_bias_value = mDt_bias[head_idx, channel_dim].to(cutlass.Float32)
        first_rev = (cutlass.Int32(cg0_group) - chunk_serial_base) & cutlass.Int32(1)
        for window in cutlass.range(2 if cfg.proof_chunk else 1, unroll=1):
            begin_rev, end_rev = proof_window(cfg, bars, num_compute_chunks, window)
            for rev_idx in cutlass.range(begin_rev + first_rev, end_rev, 2, unroll=1):
                chunk_idx = compute_end - cutlass.Int32(1) - rev_idx
                chunk_serial = chunk_serial_base + rev_idx
                chunk_start = chunk_idx * cfg.b_t
                decay_stage = chunk_serial % cfg.smem_decay_stages
                raw_stage = chunk_serial % cfg.smem_raw_stages
                sQ_ptr = sQ_raw.data_ptr() + raw_stage * (cfg.d_k * cfg.b_t)
                sK_ptr = sK_raw.data_ptr() + raw_stage * (cfg.d_k * cfg.b_t)
                sGate_ptr = sGate_load_ptr + raw_stage * cfg.gate_stage_elems
                sGate_exchange_ptr = sGate_raw.data_ptr() + raw_stage * (cfg.d_k * cfg.b_t)
                sK_inv_ptr = sK_inv_raw.data_ptr() + decay_stage * (cfg.b_t * cfg.d_k)
                sK_decay_ptr = sK_decay_raw.data_ptr() + decay_stage * (cfg.d_k * cfg.b_t)
                sQ_decay_ptr = sQ_decay_raw.data_ptr() + decay_stage * (cfg.d_k * cfg.b_t)
                sDecay_scale_ptr = sDecay_scale_raw.data_ptr() + decay_stage * cfg.d_k

                # ---- Beta scalars --------------------------------------------------------
                if cutlass.const_expr(not cfg.beta_loader):
                    if cg0_warp == 0:
                        stage_beta(cfg, bars, mBeta, sBeta_raw, chunk_serial, chunk_start, batch_start, batch_seqlen, head_idx, lane_idx)

                bars.mb_raw_ready[raw_stage].wait((chunk_serial // cfg.smem_raw_stages) % 2)

                row_group_start = cg0_warp * (cfg.b_t // len(cfg.compute_group_0_warp_ids))
                lane_row_group = lane_idx // 8
                lane_in_row_group = lane_idx - lane_row_group * 8
                decay_row = row_group_start + lane_row_group

                # ---- Gate prefix scan: cumulative log-gate per key channel ---------------
                f32_segment = channel_dim // 32
                f32_segment_dim = channel_dim - f32_segment * 32
                if cutlass.const_expr(cfg.gate_dtype != cutlass.Float32):
                    raw_segment = channel_dim // 64
                    raw_seg_base = raw_segment * (cfg.b_t * 64)
                    raw_col = channel_dim - raw_segment * 64
                gate_raw = cutlass.Array(cutlass.Float32, cfg.b_t, alignment=16)
                prefix_acc = cutlass.Float32(0.0)
                exp_g_last = cutlass.Float32(0.0)
                for row_pair in cutlass.range_constexpr(cfg.b_t // 2):
                    row0 = row_pair * 2
                    row1 = row0 + 1
                    if cutlass.const_expr(cfg.gate_dtype == cutlass.Float32):
                        prefix_idx0 = f32_segment * (cfg.b_t * 32) + row0 * 32 + swizzle_xor_128b(row0, f32_segment_dim, elem_bytes=4)
                        prefix_idx1 = f32_segment * (cfg.b_t * 32) + row1 * 32 + swizzle_xor_128b(row1, f32_segment_dim, elem_bytes=4)
                        gate0 = (sGate_ptr + prefix_idx0).load()
                        gate1 = (sGate_ptr + prefix_idx1).load()
                    else:
                        raw_idx0 = raw_seg_base + swizzle_xor_128b(row0, row0 * 64 + raw_col, elem_bytes=2)
                        raw_idx1 = raw_seg_base + swizzle_xor_128b(row1, row1 * 64 + raw_col, elem_bytes=2)
                        gate0 = (sGate_ptr + raw_idx0).load().to(cutlass.Float32)
                        gate1 = (sGate_ptr + raw_idx1).load().to(cutlass.Float32)
                    token_idx0 = chunk_idx * cutlass.Int32(cfg.b_t) + row0
                    token_idx1 = chunk_idx * cutlass.Int32(cfg.b_t) + row1
                    if cutlass.const_expr(cfg.safe_gate):
                        y0, y1 = fadd2(gate0, gate1, cg0_dt_bias_value, cg0_dt_bias_value)
                        z0, z1 = fmul2(cg0_a_log_exp, cg0_a_log_exp, y0, y1)
                        sig0, sig1 = sigmoid2(z0, z1)
                        g_log0, g_log1 = fmul2(sig0, sig1, gate_scale_log2, gate_scale_log2)
                        gate0 = g_log0 if token_idx0 < batch_seqlen else cutlass.Float32(0.0)
                        gate1 = g_log1 if token_idx1 < batch_seqlen else cutlass.Float32(0.0)
                    else:
                        if token_idx0 < batch_seqlen:
                            gate0 = gate_scale(cfg, gate0)
                        else:
                            gate0 = cutlass.Float32(0.0)
                        if token_idx1 < batch_seqlen:
                            gate1 = gate_scale(cfg, gate1)
                        else:
                            gate1 = cutlass.Float32(0.0)
                    gate_raw[row0] = gate0
                    gate_raw[row1] = gate1

                # sGate_ptr and sGate_exchange_ptr alias.  Finish every lane's
                # input loads before any lane writes the in-place swizzled prefix.
                nvvm.barrier_cta_sync(cg0_sync_id, thread_count=cfg.cg0_threads)
                steep_scan_ptr = sSteepScan_ptr + raw_stage * len(cfg.compute_group_0_warp_ids)
                steep_last_ptr = sSteepLast_ptr + raw_stage * cfg.d_k
                if cutlass.const_expr(cfg.steep_mode != STEEP_EXACT):
                    for row_pair in cutlass.range_constexpr(cfg.b_t // 2):
                        row0 = row_pair * 2
                        row1 = row0 + 1
                        prefix_idx0 = f32_segment * (cfg.b_t * 32) + row0 * 32 + swizzle_xor_128b(row0 ^ f32_segment, f32_segment_dim, elem_bytes=4)
                        prefix_idx1 = f32_segment * (cfg.b_t * 32) + row1 * 32 + swizzle_xor_128b(row1 ^ f32_segment, f32_segment_dim, elem_bytes=4)
                        gate0 = gate_raw[row0]
                        gate1 = gate_raw[row1]
                        pair_vec = nvvm.add_packed_f32x2(
                            cutlass.Vector.from_elements((prefix_acc, gate0), cutlass.Float32),
                            cutlass.Vector.from_elements((gate0, gate1), cutlass.Float32),
                            ftz=False,
                            rnd="rn",
                        )
                        prefix0, row_pair_sum = cutlass.Float32(pair_vec[0]), cutlass.Float32(pair_vec[1])
                        prefix1 = prefix_acc + row_pair_sum
                        exp_g0 = cute.math.exp2(prefix0, fastmath=True)
                        exp_g1 = cute.math.exp2(prefix1, fastmath=True)
                        if channel_active:
                            (sGate_exchange_ptr + prefix_idx0).store(exp_g0)
                            (sGate_exchange_ptr + prefix_idx1).store(exp_g1)
                        prefix_acc = prefix1
                        exp_g_last = exp_g1
                    steep_word = classify_steep_channel(cfg, prefix_acc, sK_ptr, channel_dim, channel_rows, mSteepSlot, lane_idx)[1]
                else:
                    # ---- steep channels keep their token decay factors on the exchange rows (common/steep_decay.py) ----
                    g_prefix_regs = cutlass.Array(cutlass.Float32, cfg.b_t, alignment=16)
                    for row_pair in cutlass.range_constexpr(cfg.b_t // 2):
                        row0 = row_pair * 2
                        row1 = row0 + 1
                        gate0 = gate_raw[row0]
                        gate1 = gate_raw[row1]
                        pair_vec = nvvm.add_packed_f32x2(
                            cutlass.Vector.from_elements((prefix_acc, gate0), cutlass.Float32),
                            cutlass.Vector.from_elements((gate0, gate1), cutlass.Float32),
                            ftz=False,
                            rnd="rn",
                        )
                        prefix0, row_pair_sum = cutlass.Float32(pair_vec[0]), cutlass.Float32(pair_vec[1])
                        prefix1 = prefix_acc + row_pair_sum
                        g_prefix_regs[row0] = prefix0
                        g_prefix_regs[row1] = prefix1
                        prefix_acc = prefix1
                    steep_word = encode_gate_exchange(
                        cfg,
                        prefix_acc,
                        sK_ptr,
                        channel_dim,
                        channel_rows,
                        mSteepSlot,
                        lane_idx,
                        cg0_warp,
                        gate_raw,
                        g_prefix_regs,
                        steep_scan_ptr,
                        steep_last_ptr,
                        channel_active,
                    )
                    exp_g_last = g_prefix_regs[cfg.b_t - 1]
                    for row in cutlass.range_constexpr(cfg.b_t):
                        if channel_active:
                            (sGate_exchange_ptr + exchange_offset(cfg, row, channel_dim)).store(g_prefix_regs[row])

                # ---- decay-slot guard ----------------------------------------------------
                operand_done_phase = ((chunk_serial // cfg.smem_decay_stages) + 1) % 2
                if cutlass.const_expr(not cfg.late_stage_credit):
                    bars.mb_decay_done[decay_stage].wait(operand_done_phase)
                bars.mb_decay_scale_done[decay_stage].wait(operand_done_phase)

                # ---- decay scale: exp2(g last) per key channel ---------------------------
                if channel_active:
                    (sDecay_scale_ptr + channel_dim).store(exp_g_last)
                if cutlass.const_expr(cfg.steep_mode == STEEP_EXACT):
                    if lane_idx == 0:
                        (sSteepTile_ptr + decay_stage * len(cfg.compute_group_0_warp_ids) + cg0_warp).store(steep_word)
                bars.mb_decay_scale_ready[decay_stage].arrive()

                nvvm.barrier_cta_sync(cg0_sync_id, thread_count=cfg.cg0_threads)
                steep_any = steep_tile_mask(cfg, steep_scan_ptr)
                steep_bits = cutlass.Int32(0)
                if steep_any != 0:
                    steep_bits = lane_steep_bits(cfg, steep_scan_ptr, lane_in_row_group, channel_rows)

                k_inv_pack = cutlass.Array(cutlass.Int32, dk_halves * 4, alignment=16)
                raw_q_regs = cutlass.Array(cutlass.Float32, dk_halves * 8, alignment=16)
                raw_k_regs = cutlass.Array(cutlass.Float32, dk_halves * 8, alignment=16)

                # ---- optional Q/K L2-norm ------------------------------------------------
                if cutlass.const_expr(cfg.l2norm):
                    qk0_lo = opaque_f32_zero()
                    qk0_hi = opaque_f32_zero()
                    qk1_lo = opaque_f32_zero()
                    qk1_hi = opaque_f32_zero()
                for dim_half in cutlass.range_constexpr(dk_halves):
                    dim_base = dim_half * 64 + lane_in_row_group * 8
                    reg_base = dim_half * 8
                    f16_segment = dim_base // 64
                    f16_segment_dim = dim_base - f16_segment * 64
                    raw_f16_idx = f16_segment * (cfg.b_t * 64) + decay_row * 64 + swizzle_xor_128b(decay_row, f16_segment_dim, elem_bytes=2)
                    raw_q_frag = (sQ_ptr + raw_f16_idx).load(count=8, alignment=16)
                    raw_k_frag = (sK_ptr + raw_f16_idx).load(count=8, alignment=16)
                    raw_q_frag_f32 = raw_q_frag.to(cutlass.Float32)
                    raw_k_frag_f32 = raw_k_frag.to(cutlass.Float32)
                    for dim_offset in cutlass.range_constexpr(8):
                        q_val = raw_q_frag_f32[dim_offset]
                        k_val = raw_k_frag_f32[dim_offset]
                        raw_q_regs[reg_base + dim_offset] = q_val
                        raw_k_regs[reg_base + dim_offset] = k_val
                        if cutlass.const_expr(cfg.l2norm):
                            if cutlass.const_expr(dim_offset % 2 == 0):
                                qk0_lo, qk0_hi = ffma2(q_val, k_val, q_val, k_val, qk0_lo, qk0_hi)
                            else:
                                qk1_lo, qk1_hi = ffma2(q_val, k_val, q_val, k_val, qk1_lo, qk1_hi)

                nvvm.fence_proxy("async.shared", space="cta")

                q_inv_norm = opaque_f32_zero() + cutlass.Float32(1.0)
                k_inv_norm = opaque_f32_zero() + cutlass.Float32(1.0)
                if cutlass.const_expr(cfg.l2norm):
                    q_sum_sq = qk0_lo + qk1_lo
                    k_sum_sq = qk0_hi + qk1_hi
                    q_sum_sq = q_sum_sq + cutlass.Float32(nvvm.shfl_sync(0xFFFFFFFF, q_sum_sq, 4, 31, kind=nvvm.Shfl.BFLY))
                    q_sum_sq = q_sum_sq + cutlass.Float32(nvvm.shfl_sync(0xFFFFFFFF, q_sum_sq, 2, 31, kind=nvvm.Shfl.BFLY))
                    q_sum_sq = q_sum_sq + cutlass.Float32(nvvm.shfl_sync(0xFFFFFFFF, q_sum_sq, 1, 31, kind=nvvm.Shfl.BFLY))
                    k_sum_sq = k_sum_sq + cutlass.Float32(nvvm.shfl_sync(0xFFFFFFFF, k_sum_sq, 4, 31, kind=nvvm.Shfl.BFLY))
                    k_sum_sq = k_sum_sq + cutlass.Float32(nvvm.shfl_sync(0xFFFFFFFF, k_sum_sq, 2, 31, kind=nvvm.Shfl.BFLY))
                    k_sum_sq = k_sum_sq + cutlass.Float32(nvvm.shfl_sync(0xFFFFFFFF, k_sum_sq, 1, 31, kind=nvvm.Shfl.BFLY))
                    q_inv_norm = cute.math.rsqrt(q_sum_sq + cutlass.Float32(L2_NORM_EPS), fastmath=True)
                    k_inv_norm = cute.math.rsqrt(k_sum_sq + cutlass.Float32(L2_NORM_EPS), fastmath=True)
                    if steep_any != 0:
                        if lane_in_row_group == 0:
                            (steep_norm_base + decay_row).store(k_inv_norm)
                q_stage_norm = q_inv_norm * scale

                # ---- decay operands: exp2(+-g) applied per key channel -------------------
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
                        exp_g_regs[f32_reg_base] = exp_g_frag[0]
                        exp_g_regs[f32_reg_base + 1] = exp_g_frag[1]
                        exp_g_regs[f32_reg_base + 2] = exp_g_frag[2]
                        exp_g_regs[f32_reg_base + 3] = exp_g_frag[3]
                if cutlass.const_expr(cfg.steep_mode == STEEP_EXACT):
                    inverse_g_regs = cutlass.Array(cutlass.Float32, dk_halves * 8, alignment=16)
                    for dim_half in cutlass.range_constexpr(dk_halves):
                        for j in cutlass.range_constexpr(8):
                            reg_idx = dim_half * 8 + j
                            channel = dim_half * 64 + lane_in_row_group * 8 + j
                            exp_g_regs[reg_idx], inverse_g_regs[reg_idx], _ = row_operand_scales(
                                cfg, steep_bits, reg_idx, decay_row, channel, exp_g_regs[reg_idx], cutlass.Float32(1.0), sGate_exchange_ptr, steep_last_ptr
                            )
                    keys = mDstateScratch.iterator + bidx * cfg.dstate_scratch_cosize + cfg.d_v * cfg.d_k
                    store_steep_keys(cfg, raw_k_regs, k_inv_norm, inverse_g_regs, steep_bits, decay_row, lane_in_row_group, keys + decay_stage * cfg.b_t * cfg.d_k)
                nvvm.fence_proxy("async.shared", space="cta")
                # a steep tile's correction still reads the raw stage: it arrives after the Q decay store instead
                if steep_any == 0:
                    bars.mb_raw_done[raw_stage].arrive()

                for dim_half in cutlass.range_constexpr(dk_halves):
                    dim_base = dim_half * 64 + lane_in_row_group * 8
                    reg_base = dim_half * 8

                    # ---- K decay + K inv operands: exp2(+g) * K, exp2(-g) * K ------------
                    k_decay_pack = cutlass.Array(cutlass.Int32, 4, alignment=16)
                    for pair_idx in cutlass.range_constexpr(4):
                        dim0 = pair_idx * 2
                        dim1 = dim0 + 1
                        raw_reg_idx0 = reg_base + dim0
                        raw_reg_idx1 = reg_base + dim1
                        k_value0, k_value1 = fmul2(raw_k_regs[raw_reg_idx0], raw_k_regs[raw_reg_idx1], k_inv_norm, k_inv_norm)
                        k_decay0, k_decay1 = fmul2(k_value0, k_value1, exp_g_regs[raw_reg_idx0], exp_g_regs[raw_reg_idx1])
                        k_decay_pack[pair_idx] = fp32_to_fp16(k_decay0, k_decay1, dtype=cfg.io_dtype)
                        if cutlass.const_expr(cfg.steep_mode == STEEP_EXACT):
                            exp_neg_g0 = inverse_g_regs[raw_reg_idx0]
                            exp_neg_g1 = inverse_g_regs[raw_reg_idx1]
                        else:
                            exp_neg_g0 = cute.math.rcp(exp_g_regs[raw_reg_idx0], approx=True, ftz=True)
                            exp_neg_g1 = cute.math.rcp(exp_g_regs[raw_reg_idx1], approx=True, ftz=True)
                        k_inv0, k_inv1 = fmul2(k_value0, k_value1, exp_neg_g0, exp_neg_g1)
                        k_inv_pack[dim_half * 4 + pair_idx] = fp32_to_fp16(k_inv0, k_inv1, dtype=cfg.io_dtype)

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
                        (k_decay_pack[0], k_decay_pack[1], k_decay_pack[2], k_decay_pack[3]),
                        cutlass.Int32,
                    ).bitcast(cfg.io_dtype)
                    f16_segment = dim_base // 64
                    f16_segment_dim = dim_base - f16_segment * 64
                    op_idx = f16_segment * (cfg.b_t * 64) + decay_row * 64 + swizzle_xor_128b(decay_row, f16_segment_dim, elem_bytes=2)
                    if cutlass.const_expr(cfg.late_stage_credit and dim_half == 0):
                        bars.mb_decay_done[decay_stage].wait(operand_done_phase)
                    (sK_inv_ptr + op_idx).store(k_inv_vec, alignment=16)
                    (sK_decay_ptr + op_idx).store(k_decay_vec, alignment=16)
                if steep_any == 0:
                    nvvm.fence_proxy("async.shared", space="cta")
                    bars.mb_k_decay_inv_ready[decay_stage].arrive()

                # ---- Q decay operand -----------------------------------------------------
                for dim_half in cutlass.range_constexpr(dk_halves):
                    dim_base = dim_half * 64 + lane_in_row_group * 8
                    reg_base = dim_half * 8
                    q_decay_pack = cutlass.Array(cutlass.Int32, 4, alignment=16)
                    for pair_idx in cutlass.range_constexpr(4):
                        dim0 = pair_idx * 2
                        dim1 = dim0 + 1
                        raw_reg_idx0 = reg_base + dim0
                        raw_reg_idx1 = reg_base + dim1
                        q_value0, q_value1 = fmul2(raw_q_regs[raw_reg_idx0], raw_q_regs[raw_reg_idx1], q_stage_norm, q_stage_norm)
                        q_decay0, q_decay1 = fmul2(q_value0, q_value1, exp_g_regs[raw_reg_idx0], exp_g_regs[raw_reg_idx1])
                        q_decay_pack[pair_idx] = fp32_to_fp16(q_decay0, q_decay1, dtype=cfg.io_dtype)

                    q_decay_vec = cutlass.Vector.from_elements(
                        (q_decay_pack[0], q_decay_pack[1], q_decay_pack[2], q_decay_pack[3]),
                        cutlass.Int32,
                    ).bitcast(cfg.io_dtype)
                    f16_segment = dim_base // 64
                    f16_segment_dim = dim_base - f16_segment * 64
                    op_idx = f16_segment * (cfg.b_t * 64) + decay_row * 64 + swizzle_xor_128b(decay_row, f16_segment_dim, elem_bytes=2)
                    (sQ_decay_ptr + op_idx).store(q_decay_vec, alignment=16)
                # ---- steep key channels (common/steep_decay.py): compute exact KK / A corrections;
                # a steep tile publishes its K operands here instead of above ----
                if steep_any != 0:
                    nvvm.barrier_cta_sync(cg0_sync_id, thread_count=cfg.cg0_threads)
                    steep_norm_ptr = None
                    if cutlass.const_expr(cfg.l2norm):
                        steep_norm_ptr = steep_norm_base
                    steep_row_corrections(
                        cfg,
                        steep_bits,
                        decay_row,
                        lane_in_row_group,
                        k_inv_norm,
                        q_stage_norm,
                        sGate_exchange_ptr,
                        steep_last_ptr,
                        sK_ptr,
                        sQ_ptr,
                        None,
                        steep_norm_ptr,
                        sK_inv_ptr,
                        sK_decay_ptr,
                        sQ_decay_ptr,
                        sSteepCorr_ptr + decay_stage * (2 * cfg.b_t * cfg.b_t),
                    )
                    nvvm.fence_proxy("async.shared", space="cta")
                    bars.mb_k_decay_inv_ready[decay_stage].arrive()
                    # the next chunk rewrites the single-copy k inverse norms: no warp leaves before all have read them
                    nvvm.barrier_cta_sync(cg0_sync_id, thread_count=cfg.cg0_threads)
                nvvm.fence_proxy("async.shared", space="cta")
                bars.mb_q_decay_ready[decay_stage].arrive()
                if steep_any != 0:
                    bars.mb_raw_done[raw_stage].arrive()
        chunk_serial_base += num_compute_chunks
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
    tmem_base_holder,
    warp_idx,
    mDstate0,
    mDstate_in,
    mDcomposed,
    mDstateScratch,
    sBeta_raw,
    sDecay_scale_raw,
    sSteepTile_ptr,
    bars,
    rz,
) -> None:
    """WG1 warp role (warps 4-7): the value-side TMEM staging for the reverse
    dstate recurrence, the d_final_state seed, and the d_initial_state store."""
    nvvm.setmaxregister(
        cfg.num_regs_compute_group_1,
        nvvm.SetMaxRegisterAction.INCREASE if cfg.num_regs_compute_group_1 >= 65536 // cfg.threads_per_cta else nvvm.SetMaxRegisterAction.DECREASE,
    )
    elect_one = nvvm.elect_sync()
    nvvm.barrier_cta_sync(cfg.tmem_lifecycle_barrier_id, thread_count=cfg.tmem_user_threads)
    tmem_base = tmem_base_holder.load()
    tmem_col = tmem_base & 0xFFFF
    tmem_row = tmem_base >> 16
    if cutlass.const_expr(cfg.d_v == 128):
        tmem_subpartition = warp_idx % (cfg.d_v // cfg.threads_per_warp)
        value_dim = tmem_subpartition * cfg.threads_per_warp + lane_idx
        state_row_valid = cutlass.Boolean(True)
    else:
        cg1_warp = warp_idx % len(cfg.compute_group_1_warp_ids)
        value_dim = cg1_warp * 16 + lane_idx % 16
        state_row_valid = lane_idx < 16

    dstate_scratch = mDstateScratch.iterator + bidx * cfg.dstate_scratch_cosize
    scratch_row = dstate_scratch + value_dim * cfg.d_k
    dstate_acquire_index = PipelineState.start(phase=0)

    raw_index = PipelineState.start(phase=0)
    du_acc_index = PipelineState.start(phase=0)
    dy_acc_index = PipelineState.start(phase=0)
    dstate_ready_index = PipelineState.start(phase=0)

    chunk_serial_base = cutlass.Int32(0)
    scheduler_state = PipelineState.start(phase=0)
    tile_idx = cutlass.Int32(bidx)
    while tile_idx < total_tiles:
        batch_idx, head_idx, batch_start, batch_end, batch_seqlen, batch_num_chunks, write_start, write_end, compute_start, compute_end = reverse_work_item(
            cfg, tile_idx, mWorkItems
        )
        compute_end = proposal_end(cfg, batch_idx, cu_seqlens, write_start, compute_end)
        num_compute_chunks = compute_end - write_start

        # ---- dstate seed: GMEM -> TMEM -----------------------------------------------
        if num_compute_chunks > 0:
            seed_stage = chunk_serial_base % cfg.smem_decay_stages
            bars.mb_decay_scale_ready[seed_stage].wait((chunk_serial_base // cfg.smem_decay_stages) % 2)
            if cutlass.const_expr(cfg.use_dstate_in):
                seed_true = compute_end == batch_num_chunks
                seed_scale_ptr = sDecay_scale_raw.data_ptr() + seed_stage * cfg.d_k
                seed_steep_ptr = sSteepTile_ptr + seed_stage * len(cfg.compute_group_0_warp_ids)
                seed_steep_any = steep_tile_mask(cfg, seed_steep_ptr)
                row_lo_addr = tmem_row << 16
                if cutlass.const_expr(cfg.dstate_table):
                    seed_vw = 16 // (mDstate_in.element_type.width // 8)
                    dstate_src = (mDstate_in.iterator + mDstate_in.layout((batch_idx, head_idx, value_dim, 0))).raw_ptr()
                if cutlass.const_expr(cfg.has_composed_dstate):
                    is_boundary = batch_idx == cutlass.Int32(cu_seqlens.shape[0]) - cutlass.Int32(2)
                    composed_src = (mDcomposed.iterator + mDcomposed.layout((cutlass.Int32(0), head_idx, value_dim, 0))).raw_ptr()
                for i in cutlass.range(cfg.d_k // 16, unroll=1):
                    seed_block = cutlass.Array(cutlass.Float32, 16, alignment=16)
                    if cutlass.const_expr(cfg.dstate_table):
                        for g in cutlass.range_constexpr(16 // seed_vw):
                            seed_chunk = (dstate_src + i * 16 + g * seed_vw).load(count=seed_vw, alignment=16)
                            for t in cutlass.range_constexpr(seed_vw):
                                dval = seed_chunk[t].to(cutlass.Float32)
                                seed_block[g * seed_vw + t] = dval if seed_true else cutlass.Float32(0.0)
                    else:
                        for t in cutlass.range_constexpr(16):
                            seed_block[t] = cutlass.Float32(0.0)
                    if cutlass.const_expr(cfg.has_composed_dstate):
                        for g in cutlass.range_constexpr(4):
                            composed_chunk = (composed_src + i * 16 + g * 4).load(count=4, alignment=16)
                            for t in cutlass.range_constexpr(4):
                                cval = composed_chunk[t] if seed_true else cutlass.Float32(0.0)
                                seed_block[g * 4 + t] = cval if is_boundary else seed_block[g * 4 + t]
                    seed_undecayed = cutlass.Array(cutlass.Float32, 16, alignment=16)
                    for j in cutlass.range_constexpr(16):
                        seed_undecayed[j] = seed_block[j]
                    for g in cutlass.range_constexpr(4):
                        seed_frag = (seed_scale_ptr + i * 16 + g * 4).load(count=4, alignment=16)
                        for t in cutlass.range_constexpr(2):
                            seed_block[g * 4 + 2 * t], seed_block[g * 4 + 2 * t + 1] = fmul2(
                                seed_block[g * 4 + 2 * t], seed_block[g * 4 + 2 * t + 1], seed_frag[2 * t], seed_frag[2 * t + 1]
                            )
                    nvvm.tcgen05_st(
                        "32x32b",
                        nvvm.make_tmem_ptr(row_lo_addr + (tmem_col + cfg.tmem_dstate_acc_offset + i * 16), cutlass.Float32),
                        seed_block[0:16],
                    )
                    seed_pack = pack_dstate_operand(
                        cfg, seed_undecayed, seed_block, i * 16, seed_steep_ptr, seed_steep_any, scratch_row, state_row_valid, width=16
                    )
                    nvvm.tcgen05_st(
                        "32x32b",
                        nvvm.make_tmem_ptr(row_lo_addr + (tmem_col + cfg.tmem_dstate_input_offset + i * 8), cutlass.Int8),
                        seed_pack[0:8],
                    )
                    if cutlass.const_expr(cfg.split_dstate_input):
                        if i + 1 == cfg.d_k // 32:
                            nvvm.tcgen05_wait("store")
                            bars.mb_dstate_input_ready.arrive()
                nvvm.tcgen05_wait("store")
                bars.mb_decay_scale_done[seed_stage].arrive()
                if cutlass.const_expr(cfg.split_dstate_input):
                    bars.mb_dstate_acc_scaled.arrive()
                else:
                    bars.mb_dstate_input_ready.arrive()
            else:
                # Even without a seed, acknowledge the ready phase before this
                # stage can be reused; PTX requires one successful wait per phase.
                bars.mb_decay_scale_done[seed_stage].arrive()

        for window in cutlass.range(2 if cfg.proof_chunk else 1, unroll=1):
            begin_rev, end_rev = proof_window(cfg, bars, num_compute_chunks, window)
            for rev_idx in cutlass.range(begin_rev, end_rev, unroll=1):
                chunk_serial = chunk_serial_base + rev_idx
                sBeta_ptr = sBeta_raw.data_ptr() + (chunk_serial % cfg.smem_beta_stages) * cfg.b_t
                row_lo_addr = tmem_row << 16
                row_hi_addr = (tmem_row + 16) << 16

                # ---- dU stage: dU acc -> TMEM f16 ----------------------------------------
                bars.mb_du_acc_ready.wait(du_acc_index.phase)
                du_acc_index = advance(du_acc_index, 1)
                du_col_id = tmem_col + cfg.tmem_du_acc_offset
                if cutlass.const_expr(cfg.contiguous_du):
                    du = nvvm.tcgen05_ld("32x32b", nvvm.make_tmem_ptr(row_lo_addr + du_col_id, cutlass.Float32), num=16)
                    nvvm.tcgen05_wait("load")
                    pack = cutlass.Array(cutlass.Int32, 8, space=cutlass.AddressSpace.rmem)
                    for word in cutlass.range_constexpr(8):
                        pack[word] = fp32_to_fp16(du[2 * word], du[2 * word + 1], dtype=cfg.io_dtype)
                    nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(row_lo_addr + tmem_col + cfg.tmem_du_input_offset, cutlass.Int8), pack[0:8])
                else:
                    du_vec_lo = nvvm.tcgen05_ld("16x256b", nvvm.make_tmem_ptr(row_lo_addr + du_col_id, cutlass.Float32), num=2)
                    if cutlass.const_expr(cfg.d_v == 128):
                        du_vec_hi = nvvm.tcgen05_ld("16x256b", nvvm.make_tmem_ptr(row_hi_addr + du_col_id, cutlass.Float32), num=2)
                    if cutlass.const_expr(cfg.split_dstate_input):
                        nvvm.tcgen05_wait("load")

                    if cutlass.const_expr(cfg.steep_mode == STEEP_EXACT):
                        has_dstate = cutlass.Boolean(rev_idx > 0)
                        if cutlass.const_expr(cfg.use_dstate_in):
                            has_dstate = cutlass.Boolean(True)
                        if has_dstate:
                            decay_stage = chunk_serial % cfg.smem_decay_stages
                            words = sSteepTile_ptr + decay_stage * len(cfg.compute_group_0_warp_ids)
                            steep_tile = steep_tile_mask(cfg, words)
                            if steep_tile != 0:
                                # Acquire generic-memory writes directly, independently of MMA completion.
                                bars.mb_dstate_input_ready.wait(dstate_acquire_index.phase)
                                bars.mb_k_decay_inv_ready[decay_stage].wait((chunk_serial // cfg.smem_decay_stages) % 2)
                            dstate_acquire_index = advance(dstate_acquire_index, 1)
                            keys = dstate_scratch + cfg.d_v * cfg.d_k + decay_stage * cfg.b_t * cfg.d_k
                            value_base = (warp_idx % len(cfg.compute_group_1_warp_ids)) * (cfg.d_v // 4)
                            du_vec_lo = add_steep_du(cfg, du_vec_lo, dstate_scratch, keys, words, value_base, lane_idx)
                            if cutlass.const_expr(cfg.d_v == 128):
                                du_vec_hi = add_steep_du(cfg, du_vec_hi, dstate_scratch, keys, words, value_base + 16, lane_idx)

                    du_pack_lo = cutlass.Array(cutlass.Int32, 4, space=cutlass.AddressSpace.rmem)
                    du_pack_hi = cutlass.Array(cutlass.Int32, 4, space=cutlass.AddressSpace.rmem)
                    for reg_idx in cutlass.range_constexpr(4):
                        frag_pair = reg_idx * 2
                        du_pack_lo[reg_idx] = fp32_to_fp16(du_vec_lo[frag_pair], du_vec_lo[frag_pair + 1], dtype=cfg.io_dtype)
                        if cutlass.const_expr(cfg.d_v == 128):
                            du_pack_hi[reg_idx] = fp32_to_fp16(du_vec_hi[frag_pair], du_vec_hi[frag_pair + 1], dtype=cfg.io_dtype)
                    nvvm.tcgen05_st("16x128b", nvvm.make_tmem_ptr(row_lo_addr + (tmem_col + cfg.tmem_du_input_offset), cutlass.Int8), du_pack_lo[0:4])
                    if cutlass.const_expr(cfg.d_v == 128):
                        nvvm.tcgen05_st("16x128b", nvvm.make_tmem_ptr(row_hi_addr + (tmem_col + cfg.tmem_du_input_offset), cutlass.Int8), du_pack_hi[0:4])
                nvvm.tcgen05_wait("store")
                bars.mb_du_input_ready.arrive()

                # ---- Pre-load Beta scalars while MMA runs dY = dU @ T^-1 -----------------
                bars.mb_beta_ready[chunk_serial % cfg.smem_beta_stages].wait((chunk_serial // cfg.smem_beta_stages) % 2)
                if cutlass.const_expr(cfg.contiguous_dy):
                    # One lane owns the 16 token contributions for one value row.
                    beta = [(sBeta_ptr + 4 * group).load(count=4, alignment=16) for group in range(4)]
                    bars.mb_beta_done[chunk_serial % cfg.smem_beta_stages].arrive()
                    bars.mb_dy_acc_ready.wait(dy_acc_index.phase)
                    dy_acc_index = advance(dy_acc_index, 1)
                    dy_col_id = tmem_col + cfg.tmem_dy_acc_offset
                    dy = nvvm.tcgen05_ld("32x32b", nvvm.make_tmem_ptr(row_lo_addr + dy_col_id, cutlass.Float32), num=16)
                    nvvm.tcgen05_wait("load")
                    packed = cutlass.Array(cutlass.Int32, 8, space=cutlass.AddressSpace.rmem)
                    for pair in cutlass.range_constexpr(8):
                        beta_pair = pair % 2 * 2
                        b0, b1 = -beta[pair // 2][beta_pair], -beta[pair // 2][beta_pair + 1]
                        dy0, dy1 = fmul2(dy[2 * pair], dy[2 * pair + 1], b0, b1)
                        packed[pair] = fp32_to_fp16(dy0, dy1, dtype=cfg.io_dtype)
                    dy_input = tmem_col + cfg.tmem_neg_beta_dy_input_offset
                    nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(row_lo_addr + dy_input, cutlass.Int8), packed[0:8])
                else:
                    neg_beta_c0 = -(sBeta_ptr + (lane_idx % 4) * 2).load().to(cutlass.Float32)
                    neg_beta_c1 = -(sBeta_ptr + (lane_idx % 4) * 2 + 1).load().to(cutlass.Float32)
                    neg_beta_c8 = -(sBeta_ptr + (lane_idx % 4) * 2 + 8).load().to(cutlass.Float32)
                    neg_beta_c9 = -(sBeta_ptr + (lane_idx % 4) * 2 + 9).load().to(cutlass.Float32)
                    bars.mb_beta_done[chunk_serial % cfg.smem_beta_stages].arrive()

                    # ---- dY read -------------------------------------------------------------
                    bars.mb_dy_acc_ready.wait(dy_acc_index.phase)
                    dy_acc_index = advance(dy_acc_index, 1)
                    dy_col_id = tmem_col + cfg.tmem_dy_acc_offset
                    dy_vec_lo = nvvm.tcgen05_ld("16x256b", nvvm.make_tmem_ptr(row_lo_addr + dy_col_id, cutlass.Float32), num=2)
                    if cutlass.const_expr(cfg.d_v == 128):
                        dy_vec_hi = nvvm.tcgen05_ld("16x256b", nvvm.make_tmem_ptr(row_hi_addr + dy_col_id, cutlass.Float32), num=2)
                    if cutlass.const_expr(cfg.split_dstate_input):
                        nvvm.tcgen05_wait("load")

                    neg_beta_dy_pack_lo = cutlass.Array(cutlass.Int32, 4, space=cutlass.AddressSpace.rmem)
                    neg_beta_dy_pack_hi = cutlass.Array(cutlass.Int32, 4, space=cutlass.AddressSpace.rmem)
                    for e2 in cutlass.range_constexpr(4):
                        e = 2 * e2
                        b_lo = neg_beta_c8 if cutlass.const_expr(e >= 4) else neg_beta_c0
                        b_hi = neg_beta_c9 if cutlass.const_expr(e >= 4) else neg_beta_c1
                        lo0, lo1 = fmul2(dy_vec_lo[e], dy_vec_lo[e + 1], b_lo, b_hi)
                        neg_beta_dy_pack_lo[e2] = fp32_to_fp16(lo0, lo1, dtype=cfg.io_dtype)
                        if cutlass.const_expr(cfg.d_v == 128):
                            hi0, hi1 = fmul2(dy_vec_hi[e], dy_vec_hi[e + 1], b_lo, b_hi)
                            neg_beta_dy_pack_hi[e2] = fp32_to_fp16(hi0, hi1, dtype=cfg.io_dtype)
                    nvvm.tcgen05_st("16x128b", nvvm.make_tmem_ptr(row_lo_addr + (tmem_col + cfg.tmem_neg_beta_dy_input_offset), cutlass.Int8), neg_beta_dy_pack_lo[0:4])
                    if cutlass.const_expr(cfg.d_v == 128):
                        nvvm.tcgen05_st(
                            "16x128b", nvvm.make_tmem_ptr(row_hi_addr + (tmem_col + cfg.tmem_neg_beta_dy_input_offset), cutlass.Int8), neg_beta_dy_pack_hi[0:4]
                        )
                nvvm.tcgen05_wait("store")
                bars.mb_neg_beta_dy_input_ready.arrive()

                # ---- Pre-wait decay_scale for next chunk while MMA runs dstate K-term ----
                has_next_chunk = rev_idx + cutlass.Int32(1) < num_compute_chunks
                if cutlass.const_expr(cfg.proof_chunk):
                    if has_next_chunk and rev_idx + cutlass.Int32(1) == cutlass.Int32(cfg.proof_chunk):
                        has_next_chunk = not proof_available(bars)
                next_stage = (chunk_serial + cutlass.Int32(1)) % cfg.smem_decay_stages
                # ---- dstate capture for the next chunk -----------------------------------
                if cutlass.const_expr(not cfg.prefetch_decay):
                    if has_next_chunk:
                        bars.mb_decay_scale_ready[next_stage].wait(((chunk_serial + cutlass.Int32(1)) // cfg.smem_decay_stages) % 2)
                    bars.mb_dstate_acc_ready.wait(dstate_ready_index.phase)
                    dstate_ready_index = advance(dstate_ready_index, 1)
                if has_next_chunk:
                    next_scale_ptr = sDecay_scale_raw.data_ptr() + next_stage * cfg.d_k
                    if cutlass.const_expr(cfg.prefetch_decay):
                        bars.mb_decay_scale_ready[next_stage].wait(((chunk_serial + cutlass.Int32(1)) // cfg.smem_decay_stages) % 2)
                        first_decay = [(next_scale_ptr + group * 4).load(count=4, alignment=16) for group in range(8)]
                        bars.mb_dstate_acc_ready.wait(dstate_ready_index.phase)
                    if cutlass.const_expr(cfg.joined_proof_chunks):
                        if rev_idx + 1 == cfg.joined_proof_chunks and batch_idx < cfg.proof_signal_slot - 1:
                            # Save the undecayed boundary that seeds our next chunk and
                            # must match the later recurrence of the following CTA.
                            snapshot = proof_snapshot_lane(cfg, mDstateScratch, batch_idx, head_idx, tmem_subpartition, lane_idx)
                            carry_address = row_lo_addr + tmem_col + cfg.tmem_dstate_acc_offset
                            for offset in cutlass.range_constexpr(0, cfg.d_k, 32):
                                words = nvvm.tcgen05_ld(
                                    "32x32b", nvvm.make_tmem_ptr(carry_address + offset, cutlass.Float32), num=32
                                )
                                nvvm.tcgen05_wait("load")
                                for group in cutlass.range_constexpr(8):
                                    (snapshot + (offset + 4 * group) * cfg.threads_per_warp).store(
                                        words[4 * group : 4 * group + 4], alignment=16,
                                    )
                            nvvm.barrier_cta_sync(4, thread_count=len(cfg.compute_group_1_warp_ids) * cfg.threads_per_warp)
                            if value_dim == 0:
                                address = proof_snapshot_flag(mDstate0, cfg.proof_signal_slot, head_idx, batch_idx)
                                nvvm.inline_ptx("st.release.gpu.global.b32 [$0], $1;", read_only_args=[address, cutlass.Int32(1)])
                    next_steep_ptr = sSteepTile_ptr + next_stage * len(cfg.compute_group_0_warp_ids)
                    next_steep_any = steep_tile_mask(cfg, next_steep_ptr)
                    row_lo_addr = tmem_row << 16
                    panel_width = cutlass.const_expr(cfg.carry_transfer_width)
                    if cutlass.const_expr(cfg.carry_read_ahead):
                        dstate_column = row_lo_addr + tmem_col + cfg.tmem_dstate_acc_offset
                        next_panel = nvvm.tcgen05_ld("32x32b", nvvm.make_tmem_ptr(dstate_column, cutlass.Float32), num=panel_width)
                    for i in cutlass.range_constexpr(cfg.d_k // panel_width):
                        channel = i * panel_width
                        if cutlass.const_expr(cfg.carry_read_ahead):
                            nvvm.tcgen05_wait("load")
                            dstate_vec = next_panel
                            if cutlass.const_expr(i + 1 < cfg.d_k // panel_width):
                                next_address = dstate_column + channel + panel_width
                                next_panel = nvvm.tcgen05_ld("32x32b", nvvm.make_tmem_ptr(next_address, cutlass.Float32), num=panel_width)
                        else:
                            dstate_vec = nvvm.tcgen05_ld(
                                "32x32b", nvvm.make_tmem_ptr(row_lo_addr + (tmem_col + cfg.tmem_dstate_acc_offset + channel), cutlass.Float32), num=panel_width
                            )
                            if cutlass.const_expr(cfg.split_dstate_input or cfg.prefetch_decay):
                                nvvm.tcgen05_wait("load")
                        dstate_scaled = cutlass.Array(cutlass.Float32, panel_width, alignment=16)
                        for g in cutlass.range_constexpr(panel_width // 4):
                            if cutlass.const_expr(cfg.prefetch_decay and i == 0 and g < 8):
                                scale_frag = first_decay[g]
                            else:
                                scale_frag = (next_scale_ptr + channel + g * 4).load(count=4, alignment=16)
                            for t in cutlass.range_constexpr(2):
                                dstate_scaled[g * 4 + 2 * t], dstate_scaled[g * 4 + 2 * t + 1] = fmul2(
                                    dstate_vec[g * 4 + 2 * t], dstate_vec[g * 4 + 2 * t + 1], scale_frag[2 * t], scale_frag[2 * t + 1]
                                )
                        dstate_pack = pack_dstate_operand(
                            cfg, dstate_vec, dstate_scaled, channel, next_steep_ptr, next_steep_any, scratch_row, state_row_valid, width=panel_width
                        )
                        nvvm.tcgen05_st(
                            "32x32b",
                            nvvm.make_tmem_ptr(row_lo_addr + (tmem_col + cfg.tmem_dstate_input_offset + i * (panel_width // 2)), cutlass.Int8),
                            dstate_pack[0 : panel_width // 2],
                        )
                        nvvm.tcgen05_st(
                            "32x32b",
                            nvvm.make_tmem_ptr(row_lo_addr + (tmem_col + cfg.tmem_dstate_acc_offset + channel), cutlass.Float32),
                            dstate_scaled[0:panel_width],
                        )
                        if cutlass.const_expr(cfg.split_dstate_input and (i + 1) * panel_width == cfg.d_k // 2):
                            nvvm.tcgen05_wait("store")
                            bars.mb_dstate_input_ready.arrive()
                    nvvm.tcgen05_wait("store")
                    bars.mb_decay_scale_done[next_stage].arrive()
                    if cutlass.const_expr(cfg.split_dstate_input):
                        bars.mb_dstate_acc_scaled.arrive()
                    else:
                        bars.mb_dstate_input_ready.arrive()
                else:
                    if cutlass.const_expr(cfg.prefetch_decay):
                        bars.mb_dstate_acc_ready.wait(dstate_ready_index.phase)
                if cutlass.const_expr(cfg.prefetch_decay):
                    dstate_ready_index = advance(dstate_ready_index, 1)
                raw_index = advance(raw_index, cfg.smem_raw_stages)

        # ---- tile end: dstate0 store / zero-length pass-through ----------------------
        use_proof = cutlass.Boolean(False)
        if cutlass.const_expr(cfg.proof_chunk):
            if num_compute_chunks > cutlass.Int32(cfg.proof_chunk):
                use_proof = proof_available(bars)
            if value_dim == 0:
                mDstateScratch[cfg.proof_signal_slot, head_idx, 9, 0] = cutlass.Float32(1.0) if use_proof else cutlass.Float32(0.0)
        compare_boundary = cutlass.Boolean(False)
        if cutlass.const_expr(cfg.publish_reverse_certificate or cfg.joined_proof_chunks):
            compare_boundary = batch_idx > 0
        if use_proof:
            if cutlass.const_expr(cfg.proof_chunk):
                copy_proven_state(cfg, mDstateScratch, mDstate0, batch_idx, head_idx, value_dim, 128)
        elif compare_boundary:
            if cutlass.const_expr(cfg.joined_proof_chunks):
                flag = proof_snapshot_flag(mDstate0, cfg.proof_signal_slot, head_idx, batch_idx - 1)
                present = cutlass.Int32(0)
                if lane_idx == 0:
                    present = nvvm.inline_ptx("ld.acquire.gpu.global.b32 $0, [$1];", write_only_types=[cutlass.Int32], read_only_args=[flag])
                present = cute.arch.shuffle_sync(present, 0)
                same = cutlass.Boolean(False)
                if present == 1:
                    nvvm.bar_warp_sync(cute.arch.FULL_MASK)
                    expected = proof_snapshot_lane(cfg, mDstateScratch, batch_idx - 1, head_idx, tmem_subpartition, lane_idx)
                    state_address = (tmem_row << 16) + tmem_col + cfg.tmem_dstate_acc_offset
                    same = tmem_row_matches(expected.toint(cutlass.Int64), state_address, cfg.d_k, wait_for_load=True, piece_stride=cfg.threads_per_warp)
                if lane_idx == 0:
                    mDstate0[cfg.proof_signal_slot, head_idx, batch_idx - 1, tmem_subpartition] = cutlass.Float32(1.0) if same else cutlass.Float32(0.0)
            elif cutlass.const_expr(cfg.publish_reverse_certificate):
                same = cutlass.Boolean(False)
                if num_compute_chunks > 0 and write_start == 0:
                    expected_row = mDstate_in.iterator + mDstate_in.layout((batch_idx - 1, head_idx, value_dim, 0))
                    state_address = (tmem_row << 16) + tmem_col + cfg.tmem_dstate_acc_offset
                    same = tmem_row_matches(expected_row.raw_ptr().toint(cutlass.Int64), state_address, cfg.d_k, wait_for_load=True)
                if lane_idx == 0:
                    verdict = cutlass.Float32(1.0) if same else cutlass.Float32(0.0)
                    if cutlass.const_expr(cfg.publish_resident_certificate):
                        mDstateScratch[cfg.proof_signal_slot, head_idx, batch_idx - 1, tmem_subpartition] = verdict
                    else:
                        mDstate0[batch_idx, head_idx, 0, tmem_subpartition] = verdict
        elif num_compute_chunks > 0:
            if write_start == 0:
                row_lo_addr = tmem_row << 16
                dstate0_vw = 16 // (mDstate0.element_type.width // 8)
                dstate0_dst = (mDstate0.iterator + mDstate0.layout((batch_idx, head_idx // cfg.state_head_divisor, value_dim, 0))).raw_ptr()
                for i in cutlass.range_constexpr(cfg.d_k // 32):
                    dstate0_vec = nvvm.tcgen05_ld(
                        "32x32b", nvvm.make_tmem_ptr(row_lo_addr + (tmem_col + cfg.tmem_dstate_acc_offset + i * 32), cutlass.Float32), num=32
                    )
                    if state_row_valid:
                        for g in cutlass.range_constexpr(32 // dstate0_vw):
                            (dstate0_dst + i * 32 + g * dstate0_vw).store(
                                cutlass.Vector.from_elements(
                                    tuple(dstate0_vec[g * dstate0_vw + t].to(mDstate0.element_type) for t in range(dstate0_vw)),
                                    mDstate0.element_type,
                                ),
                                alignment=16,
                            )
        else:
            if state_row_valid:
                for key_dim_base in cutlass.range_constexpr(0, cfg.d_k, 32):
                    for kk_i in cutlass.range_constexpr(32):
                        kd = key_dim_base + kk_i
                        if cutlass.const_expr(cfg.has_composed_dstate):
                            if cutlass.const_expr(cfg.dstate_table):
                                pass_val = mDstate_in[batch_idx, head_idx, value_dim, kd].to(cutlass.Float32)
                            else:
                                pass_val = cutlass.Float32(0.0)
                            composed_val = mDcomposed[cutlass.Int32(0), head_idx, value_dim, kd]
                            pass_val = composed_val if batch_idx == cutlass.Int32(cu_seqlens.shape[0]) - cutlass.Int32(2) else pass_val
                            mDstate0[batch_idx, head_idx // cfg.state_head_divisor, value_dim, kd] = pass_val.to(mDstate0.element_type)
                        elif cutlass.const_expr(cfg.use_dstate_in):
                            mDstate0[batch_idx, head_idx // cfg.state_head_divisor, value_dim, kd] = mDstate_in[batch_idx, head_idx, value_dim, kd]
                        else:
                            mDstate0[batch_idx, head_idx // cfg.state_head_divisor, value_dim, kd] = cutlass.Float32(0.0).to(mDstate0.element_type)
        if cutlass.const_expr(cfg.publish_resident_certificate):
            finish_proof(cfg, mDstateScratch, cutlass.Int32(cfg.proof_signal_slot), head_idx, tmem_subpartition, lane_idx, rz, value_tiles=1)
        if cutlass.const_expr(cfg.joined_proof_chunks):
            finish_proof(cfg, mDstate0, cutlass.Int32(cfg.proof_signal_slot), head_idx, tmem_subpartition, lane_idx, rz, value_tiles=1)
        if cutlass.const_expr(not cfg.proof_one_wave):
            if num_compute_chunks > 0:
                bars.mb_dstate0_acc_stored.arrive()
        chunk_serial_base += num_compute_chunks
        tile_idx, scheduler_state = scheduler_next_tile(cfg, bars, sScheduler, scheduler_state, elect_one, rz)

    bars.mb_tmem_done[0].arrive()


@cute.jit
def build_descs_body(
    widx,
    base_q,
    base_k,
    base_gate,
    base_do,
    desc_workspace: cute.Tensor,
    cu_seqlens: cute.Tensor,
    q: cute.Tensor,
    k: cute.Tensor,
    gate: cute.Tensor,
    do: cute.Tensor,
    n_batch: cutlass.Int32,
    end_pad: cutlass.Constexpr[int] = 0,
) -> None:
    """Per-batch descriptor-array build inside the prologue kernel after its order pass, one warp per array; warps past
    the array count fall through the widx guards."""
    arr_words = n_batch * cutlass.Int32(TENSOR_MAP_QWORDS)
    sub0 = cute.make_tensor(desc_workspace.iterator, cute.make_layout((arr_words,), stride=(1,)))
    sub1 = cute.make_tensor(desc_workspace.iterator + arr_words, cute.make_layout((arr_words,), stride=(1,)))
    sub2 = cute.make_tensor(desc_workspace.iterator + 2 * arr_words, cute.make_layout((arr_words,), stride=(1,)))
    sub3 = cute.make_tensor(desc_workspace.iterator + 3 * arr_words, cute.make_layout((arr_words,), stride=(1,)))

    if widx == 0:
        emit_seq_descs(base_q, sub0, cu_seqlens, q, n_batch, 2, lanes=32, end_pad=end_pad)
        nvvm.fence_proxy_release(nvvm.MemScope.GPU, from_proxy=nvvm.Proxy.GENERIC, to_proxy=nvvm.Proxy.TENSORMAP)
    if widx == 1:
        emit_seq_descs(base_k, sub1, cu_seqlens, k, n_batch, 2, lanes=32, end_pad=end_pad)
        nvvm.fence_proxy_release(nvvm.MemScope.GPU, from_proxy=nvvm.Proxy.GENERIC, to_proxy=nvvm.Proxy.TENSORMAP)
    if widx == 2:
        emit_seq_descs(base_gate, sub2, cu_seqlens, gate, n_batch, 2, lanes=32, end_pad=end_pad)
        nvvm.fence_proxy_release(nvvm.MemScope.GPU, from_proxy=nvvm.Proxy.GENERIC, to_proxy=nvvm.Proxy.TENSORMAP)
    if widx == 3:
        emit_seq_descs(base_do, sub3, cu_seqlens, do, n_batch, 2, lanes=32, end_pad=end_pad)
        nvvm.fence_proxy_release(nvvm.MemScope.GPU, from_proxy=nvvm.Proxy.GENERIC, to_proxy=nvvm.Proxy.TENSORMAP)


@cute.kernel
def frost_kda_bprop_summary_prologue(
    run_order: cutlass.Constexpr[bool],
    b_t: cutlass.Constexpr[int],
    base_q: cutlass.GridConstant[cuda.tensor_map.TensorMap],
    base_k: cutlass.GridConstant[cuda.tensor_map.TensorMap],
    base_gate: cutlass.GridConstant[cuda.tensor_map.TensorMap],
    base_do: cutlass.GridConstant[cuda.tensor_map.TensorMap],
    desc_workspace: cute.Tensor,
    cu_seqlens: cute.Tensor,
    q: cute.Tensor,
    k: cute.Tensor,
    gate: cute.Tensor,
    do: cute.Tensor,
    mCount: cute.Tensor,
    mWorkItems: cute.Tensor | None,
    mScheduler: cute.Tensor | None,
    n_batch: cutlass.Int32,
    mItemLimit: Optional[cute.Tensor] = None,
    gate_sms: cutlass.Constexpr[int] = 0,
    num_ctas: cutlass.Constexpr[int] = 0,
    skip_empty_prefix: cutlass.Constexpr[bool] = False,
    proof_state: Optional[cute.Tensor] = None,
    proof_signal_slot: cutlass.Constexpr[int] = 0,
    end_pad: cutlass.Constexpr[int] = 0,
    proof_offsets: Optional[cute.Tensor] = None,
    screen_proof_gates: cutlass.Constexpr[bool] = False,
    finite_scan_blocks: cutlass.Constexpr[int] = 0,
    proof_context: cutlass.Constexpr[int] = 0,
) -> None:
    """Two-CTA prologue: under ``run_order`` block 0 synthesizes and LPT-orders the uncut work-item table and zeroes both consumers' scheduler
    rings (:func:`order_body`); block 1 builds the per-batch TMA-descriptor arrays (:func:`build_descs_body`), one warp per array."""
    if cutlass.const_expr(USE_PDL):
        wait_on_dependent_grids()
    tidx, _, _ = cute.arch.thread_idx()
    tidx = cutlass.Int32(tidx)
    widx = tidx // cutlass.Int32(32)
    bidx = cutlass.Int32(cute.arch.block_idx()[0])
    if cutlass.const_expr(finite_scan_blocks):
        if bidx >= 2:
            # Partition the dense dO byte image into disjoint vector loads.
            # BF16 exponent bits all set covers both infinities and NaNs.
            first = (bidx - 2) * ORDER_THREADS + tidx
            count = (do.shape[0] * do.shape[1] * do.shape[2]) // 8
            source = do.iterator.raw_ptr().toint(cutlass.Int64)
            bad = cutlass.Boolean(False)
            for vector in cutlass.range(first, count, finite_scan_blocks * ORDER_THREADS, unroll=1):
                words = ld_global_v4(source + cutlass.Int64(16) * vector, cutlass.Uint32)
                for word in cutlass.range_constexpr(4):
                    low = (words[word] & cutlass.Uint32(0x00007F80)) == cutlass.Uint32(0x00007F80)
                    high = (words[word] & cutlass.Uint32(0x7F800000)) == cutlass.Uint32(0x7F800000)
                    bad = bad | low | high
            warp_flags = cutlass.Array(cutlass.Int32, ORDER_THREADS // 32, space=cutlass.AddressSpace.smem, alignment=16)
            warp_bad = nvvm.vote_sync(0xFFFFFFFF, bad, "any")
            if tidx % 32 == 0:
                warp_flags[widx] = cutlass.Int32(warp_bad)
            nvvm.barrier_cta_sync()
            if widx == 0:
                block_bad = nvvm.vote_sync(0xFFFFFFFF, warp_flags[tidx] != 0, "any")
                if tidx == 0:
                    proof_state[proof_signal_slot, 0, 13, bidx - 2] = cutlass.Float32(1.0) if block_bad else cutlass.Float32(0.0)
            nvvm.exit()
    if bidx == cutlass.Int32(0):
        if cutlass.const_expr(run_order):
            sKey = cutlass.Array(cutlass.Int32, ORDER_CAPACITY, space=cutlass.AddressSpace.smem, alignment=16)
            sIdx = cutlass.Array(cutlass.Int32, ORDER_CAPACITY, space=cutlass.AddressSpace.smem, alignment=16)
            sSpread = cutlass.Array(cutlass.Int32, 2, space=cutlass.AddressSpace.smem, alignment=8)
            n_heads_out = cutlass.Int32(gate.shape[1])
            n_items = n_heads_out * n_batch
            if cutlass.const_expr(proof_state is not None):
                if tidx < n_heads_out:
                    if cutlass.const_expr(end_pad):
                        for slot in cutlass.range_constexpr(proof_signal_slot - 1):
                            proof_state[proof_signal_slot, tidx, 11, slot] = cutlass.Float32(0)
                        if cutlass.const_expr(screen_proof_gates):
                            # Screen for sequences where the gate passes nearly all of
                            # the carry. The numerical proof is still required to retire.
                            try_proof = cutlass.Boolean(True)
                            for sample in cutlass.range_constexpr(8):
                                token = sample * (gate.shape[0] - 1) // 7
                                channel = sample * 17
                                try_proof = try_proof & (gate[token, tidx, channel].to(cutlass.Float32) > -8.0)
                            proof_state[proof_signal_slot, tidx, 12, 0] = cutlass.Float32(1.0) if try_proof else cutlass.Float32(0.0)
                    else:
                        proof_state[proof_signal_slot, tidx, 8, 0] = cutlass.Float32(0)
                        proof_state[proof_signal_slot, tidx, 9, 0] = cutlass.Float32(0)
                        proof_state[proof_signal_slot, tidx, 10, 0] = cutlass.Float32(0)
            if cutlass.const_expr(proof_offsets is not None):
                if tidx < proof_offsets.shape[0]:
                    total = cutlass.Int32(q.shape[0])
                    dense = (cu_seqlens[0] == 0) and (cu_seqlens[1] == total)
                    piece_chunks = (total - proof_context) // b_t
                    offset = b_t * ((tidx * piece_chunks) // proof_signal_slot) if dense else cutlass.Int32(0)
                    proof_offsets[tidx] = offset.to(proof_offsets.element_type)
            if cutlass.const_expr(end_pad):
                if cu_seqlens[0] == cu_seqlens[n_batch]:
                    n_items = cutlass.Int32(0)
            if cutlass.const_expr(mItemLimit is not None):
                if cutlass.const_expr(gate_sms > 0):
                    gate_body(ORDER_THREADS, tidx, n_heads_out, gate_sms, cu_seqlens, mItemLimit)
                n_items = cutlass.Int32(mItemLimit[1])
            if cutlass.const_expr(skip_empty_prefix):
                if cu_seqlens[0] == cu_seqlens[n_batch]:
                    n_items = cutlass.Int32(0)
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
            base_q,
            base_k,
            base_gate,
            base_do,
            desc_workspace,
            cu_seqlens,
            q,
            k,
            gate,
            do,
            n_batch,
            end_pad,
        )


@cute.jit
def prologue(
    io_dtype: cutlass.Constexpr,
    b_t: cutlass.Constexpr[int],
    run_order: cutlass.Constexpr[bool],
    q: cute.Tensor,
    k: cute.Tensor,
    gate: cute.Tensor,
    do: cute.Tensor,
    cu_seqlens: cute.Tensor,
    work_count: cute.Tensor,
    work_items: cute.Tensor | None,
    scheduler_all: cute.Tensor | None,
    tensormap_workspace: cute.Tensor,
    stream: cuda_driver.CUstream,
    item_limit_word=None,
    gate_sms: cutlass.Constexpr[int] = 0,
    num_ctas: cutlass.Constexpr[int] = 0,
    skip_empty_prefix: cutlass.Constexpr[bool] = False,
    proof_state: Optional[cute.Tensor] = None,
    proof_signal_slot: cutlass.Constexpr[int] = 0,
    end_pad: cutlass.Constexpr[int] = 0,
    proof_offsets: Optional[cute.Tensor] = None,
    screen_proof_gates: cutlass.Constexpr[bool] = False,
    finite_scan_blocks: cutlass.Constexpr[int] = 0,
    proof_context: cutlass.Constexpr[int] = 0,
):
    """One-launch prologue: synthesize and LPT-order the uncut work items (``run_order``) and build the 4 per-(batch, head) capped TMA-descriptor
    arrays into ``tensormap_workspace`` (sequence-relative coordinates; tail loads zero-fill in hardware)."""
    h_q = q.shape[1]
    h_k = k.shape[1]
    ho = gate.shape[1]
    batch_size = cu_seqlens.shape[0] - 1
    d_k = q.shape[2]
    d_v = do.shape[2]
    bytes_per_element = io_dtype.width // 8
    box_elems = 128 // bytes_per_element
    seqlen = q.shape[0]

    q_headed = cute.make_tensor(q.iterator, cute.make_layout((d_k, h_q, seqlen), stride=(1, q.stride[1], q.stride[0])))
    k_headed = cute.make_tensor(k.iterator, cute.make_layout((d_k, h_k, seqlen), stride=(1, k.stride[1], k.stride[0])))
    gate_headed = cute.make_tensor(gate.iterator, cute.make_layout((d_k, ho, seqlen), stride=(1, gate.stride[1], gate.stride[0])))
    do_headed = cute.make_tensor(do.iterator, cute.make_layout((d_v, ho, seqlen), stride=(1, do.stride[1], do.stride[0])))

    swizzle = cuda.TensorMapSwizzle.s128b
    base_q = cuda.create_tensor_map_tiled_from_view(q_headed, box_dims=(box_elems, 1, b_t), stride_order=(0, 1, 2), swizzle=swizzle)
    base_k = cuda.create_tensor_map_tiled_from_view(k_headed, box_dims=(box_elems, 1, b_t), stride_order=(0, 1, 2), swizzle=swizzle)
    gate_box_elems = 128 // (gate.element_type.width // 8)
    base_gate = cuda.create_tensor_map_tiled_from_view(gate_headed, box_dims=(gate_box_elems, 1, b_t), stride_order=(0, 1, 2), swizzle=swizzle)
    base_do = cuda.create_tensor_map_tiled_from_view(do_headed, box_dims=(box_elems, 1, b_t), stride_order=(0, 1, 2), swizzle=swizzle)

    frost_kda_bprop_summary_prologue(
        run_order,
        b_t,
        base_q,
        base_k,
        base_gate,
        base_do,
        tensormap_workspace,
        cu_seqlens,
        q,
        k,
        gate,
        do,
        work_count,
        work_items,
        scheduler_all,
        cutlass.Int32(batch_size),
        item_limit_word,
        gate_sms,
        num_ctas,
        skip_empty_prefix,
        proof_state,
        proof_signal_slot,
        end_pad,
        proof_offsets,
        screen_proof_gates,
        finite_scan_blocks,
        proof_context,
    ).launch(grid=(2 + finite_scan_blocks, 1, 1), block=(ORDER_THREADS, 1, 1), stream=stream, use_pdl=USE_PDL)


@cute.jit
def host(
    cfg: cutlass.Constexpr,
    q_ratio: cutlass.Int32,
    k_ratio: cutlass.Int32,
    a_log: cute.Tensor | None,
    dt_bias: cute.Tensor | None,
    beta: cute.Tensor,
    cu_seqlens: cute.Tensor,
    d_initial_state: cute.Tensor,
    d_final_state: cute.Tensor | None,
    dcomposed: cute.Tensor | None,
    work_items: cute.Tensor | None,
    work_count: cute.Tensor | None,
    scheduler_counter: cute.Tensor,
    tensormap_workspace: cute.Tensor,
    dstate_scratch: cute.Tensor,
    scale: cutlass.Float32,
    stream,
) -> None:
    q_ratio = cute.FastDivmodDivisorV2(q_ratio)
    k_ratio = cute.FastDivmodDivisorV2(k_ratio)
    num_sequences = cu_seqlens.shape[0] - 1

    # ---- launch ----------------------------------------------------------------------
    n_desc = num_sequences
    grid_shape = (cutlass.min(cutlass.Int32(cfg.max_active_clusters), cutlass.max(cutlass.Int32(work_items.shape[0]), cutlass.Int32(1))), 1, 1)
    for launch_idx in cutlass.range_constexpr(2 if cfg.steep_mode == STEEP_FAST else 1):
        frost_kda_bprop_summary(
            cfg if launch_idx == 0 else dataclasses.replace(cfg, steep_mode=STEEP_EXACT),
            q_ratio,
            k_ratio,
            tensormap_workspace,
            n_desc,
            a_log,
            dt_bias,
            beta,
            cu_seqlens,
            d_initial_state,
            d_final_state,
            dcomposed,
            work_items,
            work_count,
            scheduler_counter,
            dstate_scratch,
            scale,
            cutlass.Int32(0),
        ).launch(
            grid=grid_shape,
            block=(cfg.threads_per_cta, 1, 1),
            stream=stream,
            use_pdl=USE_PDL,
            min_blocks_per_mp=1,
        )


@cute.kernel
def frost_kda_bprop_summary(
    cfg: cutlass.Constexpr,
    q_ratio: cute.FastDivmodDivisorV2,
    k_ratio: cute.FastDivmodDivisorV2,
    tensormap_workspace: cute.Tensor,
    n_desc: cutlass.Int32,
    mA_log: cute.Tensor | None,
    mDt_bias: cute.Tensor | None,
    mBeta: cute.Tensor,
    cu_seqlens: cute.Tensor,
    mDstate0: cute.Tensor,
    mDstate_in: cute.Tensor | None,
    mDcomposed: cute.Tensor | None,
    mWorkItems: cute.Tensor,
    mCount: cute.Tensor,
    mScheduler: cute.Tensor,
    mDstateScratch: cute.Tensor,
    scale: cutlass.Float32,
    rz_arg: cutlass.Int32,
) -> None:
    """BT=16 KDA reverse state-gradient summary kernel (persistent, 16 warps;
    warps 8-11 exit after init)."""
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
    if cutlass.const_expr(cfg.skip_empty_prefix or cfg.joined_proof_chunks):
        if total_tiles == 0:
            nvvm.exit()
    if cutlass.const_expr(cfg.screen_proof_gates):
        head_idx = mWorkItems[bidx, 1]
        if mDstate0[cfg.proof_signal_slot, head_idx, 12, 0] == cutlass.Float32(0.0):
            nvvm.exit()
    if cutlass.const_expr(cfg.finite_scan_blocks):
        bad = cutlass.Boolean(False)
        for group in cutlass.range_constexpr(cfg.finite_scan_blocks // 32):
            bad = bad | (mDstate0[cfg.proof_signal_slot, 0, 13, 32 * group + lane_idx] != cutlass.Float32(0.0))
        if nvvm.vote_sync(0xFFFFFFFF, bad, "any"):
            nvvm.exit()
    desc_base_words = tensormap_workspace.iterator.raw_ptr()
    arr_words = n_desc * cutlass.Int32(TENSOR_MAP_QWORDS)
    desc_q_base = desc_base_words
    desc_k_base = desc_base_words + arr_words
    desc_gate_base = desc_base_words + cutlass.Int32(2) * arr_words
    desc_do_base = desc_base_words + cutlass.Int32(3) * arr_words

    SMEM = cutlass.AddressSpace.smem
    bars = make_bars(cfg)
    tmem_base_holder = cutlass.Array(cutlass.Int32, 1, space=SMEM, alignment=4)
    sScheduler = cutlass.Array(cutlass.Int32, cfg.scheduler_stages, space=SMEM, alignment=16)
    bytes_per_element = cfg.io_dtype.width // 8
    SWZ = 2
    LEAD = 16
    STRIDE = 8 * 128

    sBeta_raw = cutlass.Array(cutlass.Float32, cfg.smem_beta_stages * cfg.b_t, space=SMEM, alignment=64)
    sK_decay_raw = cutlass.Array(cfg.io_dtype, cfg.operand_cosize, space=SMEM, alignment=cfg.buffer_align_bytes)
    sK_inv_raw = cutlass.Array(cfg.io_dtype, cfg.operand_cosize, space=SMEM, alignment=cfg.buffer_align_bytes)
    sQ_decay_raw = cutlass.Array(cfg.io_dtype, cfg.operand_cosize, space=SMEM, alignment=cfg.buffer_align_bytes)
    sDecay_scale_raw = cutlass.Array(cutlass.Float32, cfg.decay_scale_cosize, space=SMEM, alignment=16)
    sIntermediate_raw = cutlass.Array(cfg.io_dtype, cfg.intermediate_cosize, space=SMEM, alignment=cfg.buffer_align_bytes)
    sDo_raw = cutlass.Array(cfg.io_dtype, cfg.raw_v_cosize, space=SMEM, alignment=cfg.buffer_align_bytes)
    sQ_raw = cutlass.Array(cfg.io_dtype, cfg.raw_qk_cosize, space=SMEM, alignment=cfg.buffer_align_bytes)
    sK_raw = cutlass.Array(cfg.io_dtype, cfg.raw_qk_cosize, space=SMEM, alignment=cfg.buffer_align_bytes)
    sGate_raw = cutlass.Array(cutlass.Float32, cfg.raw_gate_cosize, space=SMEM, alignment=1024)
    if cutlass.const_expr(cfg.gate_dtype == cutlass.Float32):
        sGate_load_ptr = sGate_raw.data_ptr()
    else:
        sGate_load_ptr = cute.make_ptr(cfg.gate_dtype, sGate_raw.data_ptr().toint(), mem_space=SMEM, assumed_align=1024)
    # steep key channels (common/steep_decay.py), after every other buffer so they move none of them: per decay stage the
    # KK / A corrections and the tile's ballot words, per raw stage the scan's ballot words and last-token decay factors, and
    # the chunk's k inverse norms
    sSteepCorr_ptr = cutlass.Array(cutlass.Float32, cfg.steep_corr_cosize, space=SMEM, alignment=16).data_ptr()
    sSteepLast_ptr = cutlass.Array(cutlass.Float32, cfg.steep_last_cosize, space=SMEM, alignment=16).data_ptr()
    sSteepScan_ptr = cutlass.Array(cutlass.Int32, cfg.steep_scan_cosize, space=SMEM, alignment=16).data_ptr()
    sSteepTile_ptr = cutlass.Array(cutlass.Int32, cfg.steep_tile_cosize, space=SMEM, alignment=16).data_ptr()
    sSteepNorm_ptr = cutlass.Array(cutlass.Float32, cfg.steep_norm_cosize, space=SMEM, alignment=16).data_ptr()

    sK_decay = SmemTile(
        base=sK_decay_raw.data_ptr().toint(),
        elems_per_stage=((cfg.operand_cosize) // (cfg.smem_decay_stages)) * bytes_per_element,
        stages=cfg.smem_decay_stages,
        leading_byte_offset=LEAD,
        stride_byte_offset=STRIDE,
        layout=SWZ,
    )
    sK_inv = SmemTile(
        base=sK_inv_raw.data_ptr().toint(),
        elems_per_stage=((cfg.operand_cosize) // (cfg.smem_decay_stages)) * bytes_per_element,
        stages=cfg.smem_decay_stages,
        leading_byte_offset=LEAD,
        stride_byte_offset=STRIDE,
        layout=SWZ,
    )
    sDo = SmemTile(
        base=sDo_raw.data_ptr().toint(),
        elems_per_stage=((cfg.raw_v_cosize) // (cfg.smem_raw_stages)) * bytes_per_element,
        stages=cfg.smem_raw_stages,
        leading_byte_offset=LEAD,
        stride_byte_offset=STRIDE,
        layout=SWZ,
    )
    sDo_trans = SmemTile(
        base=sDo_raw.data_ptr().toint(),
        elems_per_stage=((cfg.raw_v_cosize) // (cfg.smem_raw_stages)) * bytes_per_element,
        stages=cfg.smem_raw_stages,
        leading_byte_offset=cfg.b_t * 128,
        stride_byte_offset=STRIDE,
        layout=SWZ,
    )

    sQ_decay_trans = SmemTile(
        base=sQ_decay_raw.data_ptr().toint(),
        elems_per_stage=((cfg.operand_cosize) // (cfg.smem_decay_stages)) * bytes_per_element,
        stages=cfg.smem_decay_stages,
        leading_byte_offset=cfg.b_t * 128,
        stride_byte_offset=STRIDE,
        layout=SWZ,
    )
    sK_inv_trans = SmemTile(
        base=sK_inv_raw.data_ptr().toint(),
        elems_per_stage=((cfg.operand_cosize) // (cfg.smem_decay_stages)) * bytes_per_element,
        stages=cfg.smem_decay_stages,
        leading_byte_offset=cfg.b_t * 128,
        stride_byte_offset=STRIDE,
        layout=SWZ,
    )
    sK_decay_trans = SmemTile(
        base=sK_decay_raw.data_ptr().toint(),
        elems_per_stage=((cfg.operand_cosize) // (cfg.smem_decay_stages)) * bytes_per_element,
        stages=cfg.smem_decay_stages,
        leading_byte_offset=cfg.b_t * 128,
        stride_byte_offset=STRIDE,
        layout=SWZ,
    )
    sIntermediate = SmemTile(
        base=sIntermediate_raw,
        elems_per_stage=(cfg.intermediate_tiles * cfg.b_t * cfg.b_t),
        stages=cfg.smem_intermediate_stages,
        leading_byte_offset=16,
        stride_byte_offset=(8 * cfg.b_t * 2),
        layout=nvvm.Tcgen05SmemSwizzle.SWIZZLE_32B,
    )

    elect_one = nvvm.elect_sync()

    # ---- mbarrier init (one lane per owning role) ------------------------------------
    if warp_idx == cfg.tma_warp_id:
        if elect_one:
            if cutlass.const_expr(cfg.proof_chunk):
                bars.mb_proof_decision.init()
            for stage in cutlass.range_constexpr(cfg.smem_raw_stages):
                bars.mb_raw_ready[stage].init()
                bars.mb_raw_done[stage].init()
                bars.mb_do_ready[stage].init()
                bars.mb_do_done[stage].init()
            for stage in cutlass.range_constexpr(cfg.smem_beta_stages):
                bars.mb_beta_ready[stage].init()
                bars.mb_beta_done[stage].init()
    elif warp_idx == cfg.tcgen05_mma_warp_id:
        if elect_one:
            bars.mb_du_acc_ready.init()
            bars.mb_du_input_ready.init()
            bars.mb_dy_acc_ready.init()
            bars.mb_neg_beta_dy_input_ready.init()
            bars.mb_dstate_acc_ready.init()
            bars.mb_dstate_input_ready.init()
            bars.mb_dstate_acc_scaled.init()
            bars.mb_dstate0_acc_stored.init()
            bars.mb_tmem_done[0].init()
    elif warp_idx == cfg.register_mma_warp_id:
        if elect_one:
            for stage in cutlass.range_constexpr(cfg.smem_decay_stages):
                bars.mb_k_decay_inv_ready[stage].init()
                bars.mb_q_decay_ready[stage].init()
                bars.mb_decay_done[stage].init()
                bars.mb_decay_scale_ready[stage].init()
                bars.mb_decay_scale_done[stage].init()
            for stage in cutlass.range_constexpr(cfg.smem_intermediate_stages):
                bars.mb_t_inv_ready[stage].init()
                bars.mb_a_ready[stage].init()
                bars.mb_a_done[stage].init()
                bars.mb_t_inv_done[stage].init()
    elif warp_idx == cfg.epilogue_warp_id:
        if elect_one:
            for stage in cutlass.range_constexpr(cfg.scheduler_stages):
                bars.mb_scheduler_ready[stage].init()
                bars.mb_scheduler_done[stage].init()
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
            sQ_raw,
            sK_raw,
            sGate_raw,
            sDo_raw,
            desc_q_base,
            desc_k_base,
            desc_gate_base,
            desc_do_base,
            bars,
            q_ratio=q_ratio,
            k_ratio=k_ratio,
            mBeta=mBeta,
            sBeta_raw=sBeta_raw,
            mProofState=mDstateScratch if cutlass.const_expr(cfg.proof_chunk) else None,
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
            sK_decay_raw,
            sK_inv_raw,
            sIntermediate_raw,
            sBeta_raw,
            sSteepTile_ptr,
            sSteepCorr_ptr,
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
            tmem_base_holder,
            sK_decay,
            sK_inv,
            sK_inv_trans,
            sDo,
            sDo_trans,
            sQ_decay_trans,
            sK_decay_trans,
            sIntermediate,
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
            sK_inv_raw,
            sQ_decay_raw,
            sIntermediate_raw,
            sSteepTile_ptr,
            sSteepCorr_ptr,
            bars,
            rz,
        )
    elif warp_idx >= cfg.compute_group_0_warp_ids[0] and warp_idx <= cfg.compute_group_0_warp_ids[-1]:
        compute0_warp_group(
            cfg,
            0,
            total_tiles,
            bidx,
            num_ctas,
            cu_seqlens,
            mWorkItems,
            sScheduler,
            lane_idx,
            warp_idx,
            scale,
            mA_log,
            mDt_bias,
            mBeta,
            sBeta_raw,
            sK_inv_raw,
            sGate_raw,
            sGate_load_ptr,
            sK_raw,
            sQ_raw,
            sK_decay_raw,
            sQ_decay_raw,
            sDecay_scale_raw,
            sSteepScan_ptr,
            sSteepLast_ptr,
            sSteepTile_ptr,
            sSteepCorr_ptr,
            mScheduler,
            mDstateScratch,
            sSteepNorm_ptr,
            bars,
            rz,
        )
    elif warp_idx >= cfg.compute_group_0b_warp_ids[0] and warp_idx <= cfg.compute_group_0b_warp_ids[-1]:
        compute0_warp_group(
            cfg,
            1,
            total_tiles,
            bidx,
            num_ctas,
            cu_seqlens,
            mWorkItems,
            sScheduler,
            lane_idx,
            warp_idx,
            scale,
            mA_log,
            mDt_bias,
            mBeta,
            sBeta_raw,
            sK_inv_raw,
            sGate_raw,
            sGate_load_ptr,
            sK_raw,
            sQ_raw,
            sK_decay_raw,
            sQ_decay_raw,
            sDecay_scale_raw,
            sSteepScan_ptr,
            sSteepLast_ptr,
            sSteepTile_ptr,
            sSteepCorr_ptr,
            mScheduler,
            mDstateScratch,
            sSteepNorm_ptr,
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
            tmem_base_holder,
            warp_idx,
            mDstate0,
            mDstate_in,
            mDcomposed,
            mDstateScratch,
            sBeta_raw,
            sDecay_scale_raw,
            sSteepTile_ptr,
            bars,
            rz,
        )


@dataclass
class KdaBpropSummaryCfg:
    """Kernel cfg (fixed BT=16 schedule constants; derived TMEM column offsets
    and SMEM buffer cosizes are stamped by ``build_cfg``)."""

    io_dtype: Type[cutlass.Numeric]
    gate_dtype: Type[cutlass.Numeric]
    use_dstate_in: bool
    l2norm: bool
    safe_gate: bool
    gate_scale_log2: float
    log_gate: bool
    beta_sigmoid: bool
    allow_neg_eigval: bool
    max_active_clusters: int
    d_k: int
    d_v: int
    state_head_divisor: int = 1
    dstate_table: bool = True
    has_composed_dstate: bool = False
    scheduler_stages: int = 8
    publish_reverse_certificate: bool = False
    publish_resident_certificate: bool = False
    proof_chunk: int = 0
    proof_signal_slot: int = 0
    proof_one_wave: bool = False
    proposal_chunks: int = 0
    skip_empty_prefix: bool = False
    split_dstate_input: bool = False
    beta_loader: bool = False
    carry_transfer_width: int = 32
    prefetch_decay: bool = False
    late_stage_credit: bool = False
    retain_resident_inputs: bool = False
    contiguous_du: bool = False
    contiguous_dy: bool = False
    carry_read_ahead: bool = False
    joined_proof_chunks: int = 0
    q_state_before_a: bool = False
    proof_context_chunks: int = 0
    screen_proof_gates: bool = False
    finite_scan_blocks: int = 0

    # ---- fixed constants stamped from CFG at build time ------------------------------
    compute_group_0_warp_ids: tuple = CFG.COMPUTE_GROUP_0_WARP_IDS
    compute_group_0b_warp_ids: tuple = CFG.COMPUTE_GROUP_2_WARP_IDS
    compute_group_1_warp_ids: tuple = CFG.COMPUTE_GROUP_1_WARP_IDS
    register_mma_warp_id: int = CFG.REGISTER_MMA_WARP_ID
    tcgen05_mma_warp_id: int = CFG.TCGEN05_MMA_WARP_ID
    tma_warp_id: int = CFG.TMA_WARP_ID
    epilogue_warp_id: int = CFG.EPILOGUE_WARP_ID
    b_t: int = CFG.B_T
    threads_per_warp: int = CFG.THREADS_PER_WARP
    threads_per_cta: int = 0
    num_regs_compute_group_0: int = CFG.NUM_REGS_COMPUTE_GROUP_0
    num_regs_compute_group_1: int = CFG.NUM_REGS_COMPUTE_GROUP_1
    num_regs_other: int = CFG.NUM_REGS_OTHER

    # ---- named barrier slots (0 is the CTA-wide sync) --------------------------------
    cg0_sync_barrier_id: int = 1
    cg0_sync_barrier_id_b: int = 2
    cg0_threads: int = 0
    tmem_lifecycle_barrier_id: int = 3
    tmem_user_threads: int = 0

    # ---- SMEM / TMEM stage counts + TMEM column offsets ------------------------------
    smem_raw_stages: int = 4
    smem_decay_stages: int = 4
    smem_intermediate_stages: int = 4
    smem_beta_stages: int = 8
    spin_waits: bool = True
    intermediate_tiles: int = 2
    tmem_dstate_acc_offset: int = 0
    tmem_dstate_input_offset: int = 0
    tmem_du_acc_offset: int = 0
    tmem_dy_acc_offset: int = 0
    tmem_neg_beta_dy_input_offset: int = 0
    tmem_du_input_offset: int = 0
    buffer_align_bytes: int = CFG.BUFFER_ALIGN_BYTES

    # ---- buffer cosizes / TMA bytes stamped at build time ----------------------------
    raw_qk_cosize: int = 0
    raw_v_cosize: int = 0
    raw_gate_cosize: int = 0
    gate_stage_elems: int = 0
    operand_cosize: int = 0
    decay_scale_cosize: int = 0
    intermediate_cosize: int = 0

    # ---- TMA transaction bytes per stage ---------------------------------------------
    tma_q_bytes: int = 0
    tma_k_bytes: int = 0
    tma_gate_bytes: int = 0
    tma_do_bytes: int = 0
    steep_mode: int = STEEP_FAST  # common/steep_decay.py: STEEP_OFF / STEEP_FAST / STEEP_EXACT
    steep_corr_cosize: int = 0
    steep_last_cosize: int = 0
    steep_scan_cosize: int = 0
    steep_tile_cosize: int = 0
    steep_norm_cosize: int = 0
    dstate_scratch_cosize: int = 0


def build_cfg(
    io_dtype: Type[cutlass.Numeric],
    gate_dtype: Type[cutlass.Numeric],
    *,
    use_dstate_in: bool,
    l2norm: bool,
    safe_gate: bool,
    gate_scale_log2: float,
    log_gate: bool = True,
    beta_sigmoid: bool,
    allow_neg_eigval: bool,
    max_active_clusters: int,
    d_k: int,
    d_v: int,
    dstate_table: bool | None = None,
    has_composed_dstate: bool = False,
) -> KdaBpropSummaryCfg:
    dstate_table = use_dstate_in if dstate_table is None else bool(dstate_table)
    has_composed_dstate = bool(has_composed_dstate)
    cfg = KdaBpropSummaryCfg(
        io_dtype=io_dtype,
        gate_dtype=gate_dtype,
        use_dstate_in=use_dstate_in,
        dstate_table=dstate_table,
        has_composed_dstate=has_composed_dstate,
        l2norm=l2norm,
        safe_gate=safe_gate,
        gate_scale_log2=gate_scale_log2,
        log_gate=log_gate,
        beta_sigmoid=beta_sigmoid,
        allow_neg_eigval=allow_neg_eigval,
        max_active_clusters=max_active_clusters,
        d_k=d_k,
        d_v=d_v,
    )
    cfg.threads_per_cta = 16 * cfg.threads_per_warp
    cfg.num_regs_compute_group_0 = 128
    cfg.num_regs_compute_group_1 = 200
    cfg.num_regs_other = 56
    cfg.smem_raw_stages = 4
    cfg.smem_decay_stages = 4
    cfg.smem_intermediate_stages = 4
    cfg.smem_beta_stages = 8
    cfg.spin_waits = True
    cfg.cg0_threads = len(cfg.compute_group_0_warp_ids) * cfg.threads_per_warp
    cfg.tmem_user_threads = (1 + len(cfg.compute_group_1_warp_ids)) * cfg.threads_per_warp

    cfg.tmem_dstate_acc_offset = 0
    cfg.tmem_dstate_input_offset = cfg.d_k
    cfg.tmem_du_acc_offset = cfg.tmem_dstate_input_offset + cfg.d_k // 2
    cfg.tmem_dy_acc_offset = cfg.tmem_du_acc_offset + cfg.b_t
    cfg.tmem_neg_beta_dy_input_offset = cfg.tmem_dy_acc_offset + cfg.b_t
    cfg.tmem_du_input_offset = cfg.tmem_neg_beta_dy_input_offset + cfg.b_t // 2
    assert cfg.tmem_du_input_offset + cfg.b_t // 2 <= 512

    cfg.raw_qk_cosize = cfg.smem_raw_stages * cfg.d_k * cfg.b_t
    cfg.raw_v_cosize = cfg.smem_raw_stages * cfg.d_v * cfg.b_t
    cfg.raw_gate_cosize = cfg.smem_raw_stages * cfg.d_k * cfg.b_t
    cfg.gate_stage_elems = (cfg.d_k * cfg.b_t) * (4 // (cfg.gate_dtype.width // 8))
    cfg.operand_cosize = cfg.smem_decay_stages * cfg.b_t * cfg.d_k
    cfg.decay_scale_cosize = cfg.smem_decay_stages * cfg.d_k
    cfg.intermediate_cosize = cfg.smem_intermediate_stages * cfg.intermediate_tiles * cfg.b_t * cfg.b_t
    cfg.tma_q_bytes = cfg.d_k * cfg.b_t * (cfg.io_dtype.width // 8)
    cfg.tma_k_bytes = cfg.d_k * cfg.b_t * (cfg.io_dtype.width // 8)
    cfg.tma_gate_bytes = cfg.d_k * cfg.b_t * (cfg.gate_dtype.width // 8)
    cfg.tma_do_bytes = cfg.d_v * cfg.b_t * (cfg.io_dtype.width // 8)
    # one FP32 state plus the bounded-key ring per persistent CTA (common/gdn2_state_grad.py)
    cfg.dstate_scratch_cosize = cfg.d_v * cfg.d_k + cfg.smem_decay_stages * cfg.b_t * cfg.d_k
    cfg.steep_mode = steep_mode_for(cfg.io_dtype, cfg.l2norm, cfg.safe_gate, cfg.gate_scale_log2, cfg.b_t)
    steep = cfg.steep_mode != STEEP_OFF
    scan_warps = len(cfg.compute_group_0_warp_ids)
    cfg.steep_corr_cosize = cfg.smem_decay_stages * 2 * cfg.b_t * cfg.b_t if steep else 1
    cfg.steep_last_cosize = cfg.smem_raw_stages * cfg.d_k if steep else 1
    cfg.steep_scan_cosize = cfg.smem_raw_stages * scan_warps if steep else 1
    cfg.steep_tile_cosize = cfg.smem_decay_stages * scan_warps if steep else 1
    cfg.steep_norm_cosize = 2 * cfg.b_t if steep else 1
    return cfg


TENSORMAP_DESC_ARRAYS = 4  # per-batch runtime TMA descriptors: Q, K, Gate, dO


# ---------------------------------------------------------------------------


@functools.cache
def get_compiled_cache(
    io_dtype_str: str,
    dstate_in_dtype_str: str,
    dstate0_dtype_str: str,
    gate_dtype_str: str,
    a_log_dtype_str: str,
    dt_bias_dtype_str: str,
    cu_dtype_str: str,
    beta_dtype_str: str,
    device: int,
    num_sm: int,
    DK: int,
    DV: int,
    use_dstate_in: bool,
    l2norm: bool,
    safe_gate: bool,
    gate_lower_bound: float,
    log_gate: bool,
    beta_sigmoid: bool,
    allow_neg_eigval: bool,
    run_order: bool,
    has_composed_dstate: bool = False,
    has_item_limit: bool = False,
):
    return {}


def compile(
    io_dtype,
    gate_dtype,
    use_dstate_in: bool,
    l2norm: bool,
    safe_gate: bool,
    gate_scale_log2: float,
    log_gate: bool,
    beta_sigmoid: bool,
    allow_neg_eigval: bool,
    q_ratio: int,
    k_ratio: int,
    *,
    d_k: int,
    d_v: int,
    num_sm: int,
    a_log_cute,
    dt_bias_cute,
    beta_cute,
    cu_seqlens_cute,
    dstate0_cute,
    dstate_in_cute,
    dcomposed_cute=None,
    dstate_table=None,
    has_composed_dstate=False,
    work_items_cute,
    work_count_cute,
    scheduler_counter_cute,
    tensormap_workspace_cute,
    dstate_scratch_cute,
    scale,
    stream,
):
    """JIT-compile the chunked KDA bprop summary kernel for one static config."""
    cfg = build_cfg(
        io_dtype,
        gate_dtype,
        use_dstate_in=use_dstate_in,
        dstate_table=dstate_table,
        has_composed_dstate=has_composed_dstate,
        l2norm=l2norm,
        safe_gate=safe_gate,
        gate_scale_log2=gate_scale_log2,
        log_gate=log_gate,
        beta_sigmoid=beta_sigmoid,
        allow_neg_eigval=allow_neg_eigval,
        max_active_clusters=num_sm,
        d_k=d_k,
        d_v=d_v,
    )

    return cute.compile(
        host,
        cfg,
        cutlass.Int32(q_ratio),
        cutlass.Int32(k_ratio),
        a_log_cute,
        dt_bias_cute,
        beta_cute,
        cu_seqlens_cute,
        dstate0_cute,
        dstate_in_cute,
        dcomposed_cute,
        work_items_cute,
        work_count_cute,
        scheduler_counter_cute,
        tensormap_workspace_cute,
        dstate_scratch_cute,
        scale,
        stream,
        options="--enable-tvm-ffi --opt-level 2",
    )


def chunk_kda_bwd_summary(
    q,
    k,
    gate,
    beta,
    do,
    d_initial_state,
    cu_seqlens,
    scale: float,
    *,
    d_final_state=None,
    dcomposed=None,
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
    log_gate: bool = True,
    tensormap_workspace,
    dstate_scratch,
    device: int,
    num_sm: int,
    stream,
    own_prologue: bool = True,
    item_limit_word=None,
) -> None:
    """BT=16 chunked KDA reverse state-gradient summary: writes ``d_initial_state`` (fp32 / bf16, same dtype as
    ``d_final_state``) for every work item; contiguous tensors on one CUDA device.  d_final_state: dL/d(final state) seed, zero
    when None.  log_gate: ``gate`` is the natural-log decay, else alpha in (0, 1] floored at 1e-10; safe_gate overrides with
    ``lower_bound * sigmoid(exp(a_log) * (gate + dt_bias))``.  use_beta_sigmoid: ``beta`` holds io-dtype logits, else fp32
    post-sigmoid.  use_qk_l2norm_in_kernel: q / k arrive raw and are normalized for the recurrence math.  work_items /
    work_count: REQUIRED; an item computes chunks ``[write_start, compute_end)`` backward and writes ``d_initial_state`` only
    when ``write_start == 0``.  scheduler_counter: ``(2,)`` zeroed scratch enabling the work-stealing scheduler.
    tensormap_workspace: ``tensormap_workspace_bytes(module, B)`` bytes, 128-byte aligned.  own_prologue: launch the prologue here."""
    HQ = q.shape[1]
    HK = k.shape[1]
    HV = do.shape[1]
    HO = max(HQ, HV)
    DK = q.shape[2]
    DV = do.shape[2]
    dstate_table = d_final_state is not None
    has_composed_dstate = dcomposed is not None
    use_dstate_in = dstate_table or has_composed_dstate
    if scheduler_counter is None:
        raise ValueError("scheduler_counter is required")
    run_order = order_in_prologue
    if run_order and scheduler_all is None:
        raise ValueError("order in the prologue requires scheduler_all (the prologue zeroes both consumers' scheduler rings)")
    cu_seqlens.shape[0] - 1
    gate_scale_log2 = gate_lower_bound * LOG2_E

    if not safe_gate:
        a_log = None
        dt_bias = None

    cu_stream = cuda_driver.CUstream(int(stream))
    cache = get_compiled_cache(
        str(q.dtype),
        str(d_final_state.dtype) if d_final_state is not None else "none",
        str(d_initial_state.dtype),
        str(gate.dtype),
        str(a_log.dtype) if a_log is not None else "none",
        str(dt_bias.dtype) if dt_bias is not None else "none",
        str(cu_seqlens.dtype),
        str(beta.dtype),
        device,
        num_sm,
        DK,
        DV,
        use_dstate_in,
        use_qk_l2norm_in_kernel,
        safe_gate,
        gate_lower_bound,
        log_gate,
        use_beta_sigmoid,
        allow_neg_eigval,
        run_order,
        has_composed_dstate=has_composed_dstate,
        has_item_limit=item_limit_word is not None,
    )

    if "compiled" not in cache:
        io_dtype = get_dtype(q.dtype)
        gate_dtype = get_dtype(gate.dtype)

        dstate0_cute = from_dlpack(d_initial_state, assumed_align=16).mark_layout_dynamic(leading_dim=3)
        dstate_in_cute = None
        if dstate_table:
            dstate_in_cute = from_dlpack(d_final_state, assumed_align=16).mark_layout_dynamic(leading_dim=3)
        dcomposed_cute = None
        if has_composed_dstate:
            dcomposed_cute = from_dlpack(dcomposed, assumed_align=16).mark_layout_dynamic(leading_dim=3)
        work_items_cute = from_dlpack(work_items, assumed_align=16)
        work_items_cute.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1), divisibility=1)
        work_count_cute = from_dlpack(work_count, assumed_align=4).mark_layout_dynamic()
        scheduler_counter_cute = from_dlpack(scheduler_counter, assumed_align=4).mark_layout_dynamic()

        tensormap_workspace_cute = from_dlpack(tensormap_workspace, assumed_align=128).mark_layout_dynamic()

        a_log_cute = from_dlpack(a_log, assumed_align=4).mark_layout_dynamic() if a_log is not None else None
        dt_bias_cute = from_dlpack(dt_bias, assumed_align=16).mark_layout_dynamic(leading_dim=len(dt_bias.shape) - 1) if dt_bias is not None else None
        beta_cute = from_dlpack(beta, assumed_align=4).mark_layout_dynamic(leading_dim=len(beta.shape) - 1)
        cu_seqlens_cute = from_dlpack(cu_seqlens, assumed_align=8 if str(cu_seqlens.dtype).endswith("int64") else 4).mark_layout_dynamic()
        cache["compiled"] = compile(
            io_dtype,
            gate_dtype,
            use_dstate_in=use_dstate_in,
            l2norm=use_qk_l2norm_in_kernel,
            safe_gate=safe_gate,
            gate_scale_log2=gate_scale_log2,
            log_gate=log_gate,
            beta_sigmoid=use_beta_sigmoid,
            allow_neg_eigval=allow_neg_eigval,
            q_ratio=HO // HQ,
            k_ratio=HO // HK,
            d_k=DK,
            d_v=DV,
            num_sm=num_sm,
            a_log_cute=a_log_cute,
            dt_bias_cute=dt_bias_cute,
            beta_cute=beta_cute,
            cu_seqlens_cute=cu_seqlens_cute,
            dstate0_cute=dstate0_cute,
            dstate_in_cute=dstate_in_cute,
            dcomposed_cute=dcomposed_cute,
            dstate_table=dstate_table,
            has_composed_dstate=has_composed_dstate,
            work_items_cute=work_items_cute,
            work_count_cute=work_count_cute,
            scheduler_counter_cute=scheduler_counter_cute,
            tensormap_workspace_cute=tensormap_workspace_cute,
            dstate_scratch_cute=from_dlpack(dstate_scratch, assumed_align=16).mark_layout_dynamic(),
            scale=scale,
            stream=cu_stream,
        )

    if own_prologue and "prologue" not in cache:
        io_dtype = get_dtype(q.dtype)
        q_placeholder = from_dlpack(q, assumed_align=16).mark_layout_dynamic(leading_dim=2)
        k_placeholder = from_dlpack(k, assumed_align=16).mark_layout_dynamic(leading_dim=2)
        gate_placeholder = from_dlpack(gate, assumed_align=16).mark_layout_dynamic(leading_dim=2)
        do_placeholder = from_dlpack(do, assumed_align=16).mark_layout_dynamic(leading_dim=2)
        cu_placeholder = from_dlpack(cu_seqlens, assumed_align=8 if str(cu_seqlens.dtype).endswith("int64") else 4).mark_layout_dynamic()
        workspace_placeholder = from_dlpack(tensormap_workspace, assumed_align=128).mark_layout_dynamic()
        work_items_placeholder = from_dlpack(work_items, assumed_align=16)
        work_items_placeholder.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1), divisibility=1)
        work_count_placeholder = from_dlpack(work_count, assumed_align=4).mark_layout_dynamic()
        cache["prologue_scheduler_all"] = run_order
        scheduler_placeholder = None
        if run_order:
            scheduler_placeholder = from_dlpack(scheduler_all, assumed_align=4).mark_layout_dynamic()
        cache["prologue"] = cute.compile(
            prologue,
            io_dtype,
            CFG.B_T,
            run_order,
            q_placeholder,
            k_placeholder,
            gate_placeholder,
            do_placeholder,
            cu_placeholder,
            work_count_placeholder,
            work_items_placeholder,
            scheduler_placeholder,
            workspace_placeholder,
            cu_stream,
            from_dlpack(item_limit_word, assumed_align=16).mark_layout_dynamic() if item_limit_word is not None else None,
            num_sm if item_limit_word is not None else 0,
            options="--enable-tvm-ffi --opt-level 2",
        )
    if own_prologue:
        cache["prologue"](
            q,
            k,
            gate,
            do,
            cu_seqlens,
            work_count,
            work_items,
            scheduler_all if run_order else None,
            tensormap_workspace,
            cu_stream,
            item_limit_word,
        )
    cache["compiled"](
        cutlass.Int32(HO // HQ),
        cutlass.Int32(HO // HK),
        a_log,
        dt_bias,
        beta,
        cu_seqlens,
        d_initial_state,
        d_final_state,
        dcomposed,
        work_items,
        work_count,
        scheduler_counter,
        tensormap_workspace,
        dstate_scratch,
        scale,
        cu_stream,
    )
    return cache


def run_bwd_summary(
    cache,
    q,
    k,
    gate,
    beta,
    do,
    cu_seqlens,
    d_initial_state,
    d_final_state,
    work_items,
    work_count,
    scheduler_counter,
    scheduler_all,
    tensormap_workspace,
    scale,
    stream,
    a_log=None,
    dt_bias=None,
    own_prologue=True,
    *,
    dstate_scratch,
    dcomposed=None,
    item_limit_word=None,
) -> None:
    """Replay the compiled plan: the prologue launch, then the main launch.  The plan validated the contract at build,
    so nothing here raises."""
    cu_stream = cuda_driver.CUstream(int(stream))
    if own_prologue:
        cache["prologue"](
            q,
            k,
            gate,
            do,
            cu_seqlens,
            work_count,
            work_items,
            scheduler_all if cache["prologue_scheduler_all"] else None,
            tensormap_workspace,
            cu_stream,
            item_limit_word,
        )
    cache["compiled"](
        cutlass.Int32(gate.shape[1] // q.shape[1]),
        cutlass.Int32(gate.shape[1] // k.shape[1]),
        a_log,
        dt_bias,
        beta,
        cu_seqlens,
        d_initial_state,
        d_final_state,
        dcomposed,
        work_items,
        work_count,
        scheduler_counter,
        tensormap_workspace,
        dstate_scratch,
        scale,
        cu_stream,
    )


frost_kda_bprop_summary_prologue.set_name_prefix("cudnn", remove_cutlass_symbol=False)
frost_kda_bprop_summary.set_name_prefix("cudnn", remove_cutlass_symbol=False)
