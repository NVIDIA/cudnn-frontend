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

"""
Chunked Gated Delta Net 2 (GDN-2) fused state-summary kernel for SM100 / SM103 / SM107 (Cutlass primitives): the BT = 16
recompute pipeline run twice per chunk on one K / Gate / Beta stream, chain H (the state from zero or initial_state,
consuming W .* V) and chain M (the identity seed with V = 0, the piece transition), one persistent CTA per (piece,
head).

Algorithm overview (per chunk c, tokens [cC, (c+1)C), for each chain X in {H, M}):
  Inputs : K[BT,DK], V[BT,DV] and W[BT,DV] (chain H only), Gate[BT,DK] (per-channel gate), Beta[BT,DK] (erase gate)
  State  : S_X[DK,DV]  (recurrent state, held in TMEM, fp32 carry; H seeded from zero / initial_state, M from I)

  Preprocessing (compute group 0, two ping-pong groups of four warps):
    g[t,d]           = sum_{l=0}^{t} log2(Gate_ld)             per-channel cumulative log2 of gates (safe-gate / log)
    K decay[t,d]     = Beta[t,d] * K[t,d] * exp2(+g[t,d])        (KK A operand, K*state B operand, carries Beta)
    K inv[t,d]       = K[t,d] * exp2(-g[t,d])                    (KK / A tile B operand)
    K restore[t,d]   = K[t,d] * exp2(g[BT-1,d] - g[t,d])         (state update B operand)
    (optional in-kernel Q/K L2-norm folds 1/|q|, 1/|k| into the operands; the optional Beta guard of
    common/beta_guard.py shrinks erase rows that would expand under the decay budget, bitwise-identical across kernels)

  KK (register MMA) : W_kk[BT,BT] = K decay @ K inv^T;  L = tril(W_kk, -1)   (shared by both chains)
  T_inv (register MMA) : T_inv = (I + L)^-1 blockwise, 4x4 diagonal blocks then the 4 -> 8 and 8 -> 16 corrections
  K*state GEMM   : KS_X[BT,DV] = K decay @ S_X
  U GEMM         : U_X[BT,DV]  = T_inv @ Y_X,  Y_H = W .* V - KS_H, Y_M = 0 - KS_M (BF16: fp32 residual, then one Y_H rounding)
  KV update GEMM : S_upd_X[DK,DV] = K restore^T @ U_X   (H first, M second, every stage)

  Epilogue:
    S_X       = exp2(g[BT-1,:]) .* S_X + S_upd_X
    output_state = S_H, output_transition = S_M        (stored domain M_buf = M^T; X_final = X_init @ M_buf + X_H)

An item seeds when compute_start == 0 and stores when write_end == batch_num_chunks; an empty item passes initial_state
(or zero) through as H and writes M = I.

SMEM layout (stage counts live in gdn2_summary_config.py; sizes at DK = DV = 128, bf16 io, fp32 Gate):
  Buffer                       Size (B)  Stages
  K / V / Beta / W (raw)       4 x 4096       5
  Gate (raw)                       8192       5    <-- bf16 Gate: 4096 plus a 4-stage fp32 exchange ring
  K decay / K inv / K restore  3 x 4096       2
  T_inv (intermediate)              512       2
  scheduler ticket ring               4       8    <-- next-tile publish ring
  state scratch (per CG1 warp)     2048       1    <-- fp32 states: the coalesced state I/O of common/state_io.py
  steep ballot words                 64       -    <-- STEEP_FAST / STEEP_EXACT only; one element per array under STEEP_OFF
  steep last-token decay factors      1024       -
  steep k inverse norms             128       -
  steep tile words                   16       2
  steep correction tiles           2048       2

TMEM layout (512 columns allocated; chain H at 0, chain M at 240):
  Buffer                  Cols
  state                   128     <-- DKxDV fp32 (doubles as the final state acc)
  state input              64     <-- f16 state staging (K*state A operand)
  K*state acc              16
  U acc                    16
  Y input                   8     <-- f16 packed
  U input                   8

Warp assignments (16 warps = 512 threads):
  warps 0-7     : compute group 0 - Gate prefix scan, shared operands, left key halves of both states (two ping-pong
                                    groups)
  warps 8-11    : compute group 1 - seeds, right key halves, Y / U inputs of both chains, H / M stores
  warp  12      : register-MMA warp - KK and T_inv of the even cumulative chunks
  warp  13      : MMA warp       - every tcgen05 GEMM of both chains; TMEM lifecycle
  warp  14      : TMA load warp  - loads K, V, Beta, W, Gate
  warp  15      : register-MMA twin - KK and T_inv of the odd cumulative chunks
"""

import dataclasses
from dataclasses import dataclass
import functools
from typing import NamedTuple, Optional, Type

import cuda.bindings.driver as cuda_driver
from cudnn.frost.tile_dsl.consume import consume_then_arrive, release_zero

import cutlass
import cutlass.experimental.cuda as cuda
import cutlass.experimental.primitives as nvvm
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack

from ..common.beta_guard import beta_guard
from ..common.gdn2_operands import scan_gate_prefixes, load_qk_beta_row, load_operand_scales, key_operand_half
from ..common.split_k import ORDER_CAPACITY, ORDER_ELEMENTS, ORDER_THREADS, decode_head, decode_work_item, order_body
from ..common.state_io import (
    STATE_XFER_COLS,
    STATE_XFER_PIECES,
    STATE_XFER_PIECE_BYTES,
    STATE_XFER_ROWS,
    coalesced_state_from_tmem,
    store_full_word_state,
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
    steep_mode_for,
    steep_exit_unless_flagged,
    steep_row_corrections,
    steep_ticket,
    steep_tile_mask,
    store_steep_beta,
)
from ..common.thd import TENSOR_MAP_QWORDS, emit_seq_descs
from .gdn2_summary_config import CFG

from cudnn.frost.tile_dsl.barrier import (
    launch_dependent_grids,
    wait_on_dependent_grids,
    advance,
    MBarrier,
    PipelineState,
    Producer,
)
from cudnn.frost.tile_dsl.handles import MmaDesc, SmemTile, tma_slice_runtime_desc
from cudnn.frost.tile_dsl.mma import desc_opaque, mma_step, mma_ts_step
from cudnn.frost.tile_dsl.swizzle import swizzle_xor_128b, swizzle_xor_32b
from cudnn.frost.tile_dsl.tma import tma_load_tile, tma_tensormap_acquire
from cudnn.frost.tile_dsl.pointwise import (
    opaque_i32,
    fmul2,
    opaque_f32_zero,
    opaque_i32_zero,
    fp32_to_fp16,
    sub_f16x2,
)

from ..common.residual import residual_operand
from cudnn.frost.pdl import graph_pdl_default

USE_PDL = graph_pdl_default()
STATE_DIMS = (64, 128)

LOG2_E: float = 1.4426950408889634
DEFAULT_GATE_LOWER_BOUND: float = -5.0


class Gdn2SummaryBars(NamedTuple):
    """Every inter-warp handoff as an ``MBarrier`` over its ring: the shared rings, then each recurrence's own handoffs,
    chain H then chain M."""

    mb_raw_ready: MBarrier
    mb_raw_done: MBarrier
    mb_gate_exchange_ready: MBarrier

    mb_k_decay_inv_cg0_ready: MBarrier
    mb_decay_tcgen05_done: MBarrier
    mb_decay_register_mma_done: MBarrier
    mb_k_restore_acc_done: MBarrier
    mb_qk_scale_ready: MBarrier
    mb_t_inv_ready: MBarrier
    mb_t_inv_done: MBarrier

    mb_tmem_done: MBarrier

    mb_scheduler_ready: MBarrier
    mb_scheduler_done: MBarrier

    mb_state_k_acc_h_ready: MBarrier
    mb_u_acc_h_ready: MBarrier
    mb_state_input_h_cg1_ready: MBarrier
    mb_state_input_h_cg0_ready: MBarrier
    mb_y_input_h_ready: MBarrier
    mb_u_input_h_ready: MBarrier
    mb_state_acc_h_cg0_done: MBarrier
    mb_state_acc_h_cg1_done: MBarrier
    mb_state_k_acc_m_ready: MBarrier
    mb_u_acc_m_ready: MBarrier
    mb_state_input_m_cg1_ready: MBarrier
    mb_state_input_m_cg0_ready: MBarrier
    mb_y_input_m_ready: MBarrier
    mb_u_input_m_ready: MBarrier
    mb_state_acc_m_cg0_done: MBarrier
    mb_state_acc_m_cg1_done: MBarrier


def make_bars(cfg) -> Gdn2SummaryBars:
    """Gdn2SummaryBars constructor."""

    def alloc(n):
        return cutlass.Array(cutlass.Int64, n, space=cutlass.AddressSpace.smem, alignment=8)

    CG0_GROUP_WARPS = cfg.cg0_warps_per_group
    CG1_WARPS = len(cfg.compute_group_1_warp_ids)

    return Gdn2SummaryBars(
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
        mb_k_restore_acc_done=MBarrier(alloc(cfg.smem_decay_stages), try_wait=True, stages=cfg.smem_decay_stages, init_count=1, producer=Producer.MMA_COMMIT),
        mb_qk_scale_ready=MBarrier(
            alloc(cfg.qk_scale_ready_stages),
            try_wait=True,
            stages=cfg.qk_scale_ready_stages,
            init_count=CG0_GROUP_WARPS * cfg.threads_per_warp,
            producer=Producer.THREAD,
        ),
        mb_t_inv_ready=MBarrier(
            alloc(cfg.smem_intermediate_stages), try_wait=True, stages=cfg.smem_intermediate_stages, init_count=cfg.threads_per_warp, producer=Producer.THREAD
        ),
        mb_t_inv_done=MBarrier(
            alloc(cfg.smem_intermediate_stages), try_wait=True, stages=cfg.smem_intermediate_stages, init_count=1, producer=Producer.MMA_COMMIT
        ),
        mb_tmem_done=MBarrier(alloc(1), try_wait=True, stages=1, init_count=CG1_WARPS * cfg.threads_per_warp, producer=Producer.THREAD),
        mb_scheduler_ready=MBarrier(alloc(cfg.scheduler_stages), try_wait=True, stages=cfg.scheduler_stages, init_count=1, producer=Producer.THREAD),
        mb_scheduler_done=MBarrier(
            alloc(cfg.scheduler_stages), try_wait=True, stages=cfg.scheduler_stages, init_count=15 * cfg.threads_per_warp, producer=Producer.THREAD
        ),
        mb_state_k_acc_h_ready=MBarrier(alloc(1), try_wait=True, stages=1, init_count=1, producer=Producer.MMA_COMMIT),
        mb_u_acc_h_ready=MBarrier(alloc(1), try_wait=True, stages=1, init_count=1, producer=Producer.MMA_COMMIT),
        mb_state_input_h_cg1_ready=MBarrier(alloc(1), try_wait=True, stages=1, init_count=CG1_WARPS * cfg.threads_per_warp, producer=Producer.THREAD),
        mb_state_input_h_cg0_ready=MBarrier(alloc(1), try_wait=True, stages=1, init_count=CG0_GROUP_WARPS * cfg.threads_per_warp, producer=Producer.THREAD),
        mb_y_input_h_ready=MBarrier(alloc(1), try_wait=True, stages=1, init_count=CG1_WARPS * cfg.threads_per_warp, producer=Producer.THREAD),
        mb_u_input_h_ready=MBarrier(
            alloc(1), try_wait=True, stages=1, init_count=(CG1_WARPS + CG0_GROUP_WARPS) * cfg.threads_per_warp, producer=Producer.THREAD
        ),
        mb_state_acc_h_cg0_done=MBarrier(alloc(cfg.smem_decay_stages), try_wait=True, stages=cfg.smem_decay_stages, init_count=1, producer=Producer.MMA_COMMIT),
        mb_state_acc_h_cg1_done=MBarrier(alloc(cfg.smem_decay_stages), try_wait=True, stages=cfg.smem_decay_stages, init_count=1, producer=Producer.MMA_COMMIT),
        mb_state_k_acc_m_ready=MBarrier(alloc(1), try_wait=True, stages=1, init_count=1, producer=Producer.MMA_COMMIT),
        mb_u_acc_m_ready=MBarrier(alloc(1), try_wait=True, stages=1, init_count=1, producer=Producer.MMA_COMMIT),
        mb_state_input_m_cg1_ready=MBarrier(alloc(1), try_wait=True, stages=1, init_count=CG1_WARPS * cfg.threads_per_warp, producer=Producer.THREAD),
        mb_state_input_m_cg0_ready=MBarrier(alloc(1), try_wait=True, stages=1, init_count=CG0_GROUP_WARPS * cfg.threads_per_warp, producer=Producer.THREAD),
        mb_y_input_m_ready=MBarrier(alloc(1), try_wait=True, stages=1, init_count=CG1_WARPS * cfg.threads_per_warp, producer=Producer.THREAD),
        mb_u_input_m_ready=MBarrier(
            alloc(1), try_wait=True, stages=1, init_count=(CG1_WARPS + CG0_GROUP_WARPS) * cfg.threads_per_warp, producer=Producer.THREAD
        ),
        mb_state_acc_m_cg0_done=MBarrier(alloc(cfg.smem_decay_stages), try_wait=True, stages=cfg.smem_decay_stages, init_count=1, producer=Producer.MMA_COMMIT),
        mb_state_acc_m_cg1_done=MBarrier(alloc(cfg.smem_decay_stages), try_wait=True, stages=cfg.smem_decay_stages, init_count=1, producer=Producer.MMA_COMMIT),
    )


@cute.jit
def scheduler_publish_next(cfg, bars, sScheduler, mScheduler, scheduler_state, num_ctas, elect_one):
    """TMA-LDG-warp side: pull the next tile off the global ticket, publish it."""
    if cutlass.const_expr(cfg.single_wave):
        return cutlass.Int32(num_ctas), scheduler_state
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
    if cutlass.const_expr(cfg.single_wave):
        return cutlass.Int32(cute.arch.grid_dim()[0]), scheduler_state
    bars.mb_scheduler_ready[scheduler_state.idx].wait(scheduler_state.phase)
    next_tile = sScheduler[scheduler_state.idx]
    consume_then_arrive(bars.mb_scheduler_done[scheduler_state.idx], next_tile, rz)
    return next_tile, advance(scheduler_state, cfg.scheduler_stages)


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
    chunk_parity: cutlass.Int32,
    rz,
) -> None:
    """Chunk-inverse warp role (warps 12 and 15): the register-MMA T_inv, shared by both chains."""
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
    tile_idx = cutlass.Int32(bidx)
    while tile_idx < total_tiles:
        batch_idx, head_idx, batch_start, batch_end, batch_seqlen, batch_num_chunks, write_start, write_end, compute_start, compute_end = decode_work_item(cfg, tile_idx, mWorkItems, cu_seqlens if cutlass.const_expr(cfg.implicit_piece_heads) else None, cfg.implicit_piece_heads)
        num_chunks_tile = write_end - compute_start
        # Keep the same ring parity across tasks; an odd task must not skip a barrier generation.
        first_chunk = chunk_parity ^ (global_chunk_base % 2)
        for local_chunk in cutlass.range(first_chunk, num_chunks_tile, 2, unroll=1):
            global_chunk = global_chunk_base + local_chunk
            chunk_count = cutlass.Uint32(global_chunk)
            decay_stage = cutlass.Int32(chunk_count % cfg.smem_decay_stages)
            intermediate_stage = cutlass.Int32(chunk_count % cfg.smem_intermediate_stages)
            sK_inv_ptr = sK_inv_raw.data_ptr() + decay_stage * (cfg.b_t * cfg.d_k)
            sK_decay_ptr = sK_decay_raw.data_ptr() + decay_stage * (cfg.d_k * cfg.b_t)
            sIntermediate_ptr = sIntermediate_raw.data_ptr() + intermediate_stage * (cfg.b_t * cfg.b_t)

            bars.mb_k_decay_inv_cg0_ready[decay_stage].wait(cutlass.Int32((chunk_count // cfg.smem_decay_stages) % 2))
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

            bars.mb_t_inv_done[intermediate_stage].wait(cutlass.Int32(((chunk_count // cfg.smem_intermediate_stages) + 1) % 2))
            nvvm.stmatrix(
                sIntermediate_ptr + t_inv_idx,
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
        global_chunk_base += num_chunks_tile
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
    sIntermediate,
    sK_decay,
    sK_restore_trans,
    bars,
    rz,
) -> None:
    """tcgen05-MMA warp role (warp 13): issues every tcgen05 GEMM of both chains (H first, M second at every
    stage) and owns the TMEM lifecycle."""
    elect_one = nvvm.elect_sync()
    nvvm.setmaxregister(cfg.num_regs_other, nvvm.SetMaxRegisterAction.DECREASE)
    nvvm.tcgen05_alloc(tmem_base_holder, cutlass.Int32(512), group=nvvm.CTAGroup.CTA_1)
    nvvm.barrier_cta_sync(cfg.tmem_lifecycle_barrier_id, thread_count=cfg.tmem_user_threads)
    tmem_base = tmem_base_holder.load()
    state_update_n = cutlass.const_expr(cfg.d_k // 2 if cfg.d_k // 2 >= 64 else cfg.d_k)
    state_update_split = cutlass.const_expr(state_update_n < cfg.d_k)
    k_restore_right_bytes = cutlass.const_expr(cfg.b_t * 128)
    state_input_ptr_h = nvvm.make_tmem_ptr(tmem_base + cfg.tmem_state_input_h_offset, cutlass.Int8)
    state_k_acc_ptr_h = nvvm.make_tmem_ptr(tmem_base + cfg.tmem_state_k_acc_h_offset, cutlass.Float32)
    u_acc_ptr_h = nvvm.make_tmem_ptr(tmem_base + cfg.tmem_u_acc_h_offset, cutlass.Float32)
    y_input_ptr_h = nvvm.make_tmem_ptr(tmem_base + cfg.tmem_y_input_h_offset, cutlass.Int8)
    u_input_ptr_h = nvvm.make_tmem_ptr(tmem_base + cfg.tmem_u_input_h_offset, cutlass.Int8)
    state_dst_cg0_ptr_h = nvvm.make_tmem_ptr(tmem_base + cfg.tmem_state_acc_h_offset, cutlass.Float32)
    state_dst_cg1_ptr_h = nvvm.make_tmem_ptr(tmem_base + cfg.tmem_state_acc_h_offset + state_update_n, cutlass.Float32)
    state_input_ptr_m = nvvm.make_tmem_ptr(tmem_base + cfg.tmem_state_input_m_offset, cutlass.Int8)
    state_k_acc_ptr_m = nvvm.make_tmem_ptr(tmem_base + cfg.tmem_state_k_acc_m_offset, cutlass.Float32)
    u_acc_ptr_m = nvvm.make_tmem_ptr(tmem_base + cfg.tmem_u_acc_m_offset, cutlass.Float32)
    y_input_ptr_m = nvvm.make_tmem_ptr(tmem_base + cfg.tmem_y_input_m_offset, cutlass.Int8)
    u_input_ptr_m = nvvm.make_tmem_ptr(tmem_base + cfg.tmem_u_input_m_offset, cutlass.Int8)
    state_dst_cg0_ptr_m = nvvm.make_tmem_ptr(tmem_base + cfg.tmem_state_acc_m_offset, cutlass.Float32)
    state_dst_cg1_ptr_m = nvvm.make_tmem_ptr(tmem_base + cfg.tmem_state_acc_m_offset + state_update_n, cutlass.Float32)
    state_input_cg1_index_h = PipelineState.start(phase=0)
    state_input_cg0_index_h = PipelineState.start(phase=0)
    state_input_cg1_index_m = PipelineState.start(phase=0)
    state_input_cg0_index_m = PipelineState.start(phase=0)
    y_input_index = PipelineState.start(phase=0)
    u_input_index = PipelineState.start(phase=0)
    qk_scale_index = PipelineState.start(phase=0)

    # ---- chunk-invariant GEMM descriptors (rows = DV for chain H, d_m for chain M) ----
    bytes_per_element = cfg.io_dtype.width // 8
    instruction_descriptor_acc_h = nvvm.Tcgen05InstrDesc.build(
        c_dtype=cutlass.Float32, a_dtype=cfg.io_dtype, b_dtype=cfg.io_dtype, n_dim=cfg.b_t, m_dim=cfg.d_v, b_major=0
    )
    instruction_descriptor_acc_m = nvvm.Tcgen05InstrDesc.build(
        c_dtype=cutlass.Float32, a_dtype=cfg.io_dtype, b_dtype=cfg.io_dtype, n_dim=cfg.b_t, m_dim=cfg.d_m, b_major=0
    )
    instruction_descriptor_final_state_h = nvvm.Tcgen05InstrDesc.build(
        c_dtype=cutlass.Float32, a_dtype=cfg.io_dtype, b_dtype=cfg.io_dtype, n_dim=state_update_n, m_dim=cfg.d_v, b_major=1
    )
    instruction_descriptor_final_state_m = nvvm.Tcgen05InstrDesc.build(
        c_dtype=cutlass.Float32, a_dtype=cfg.io_dtype, b_dtype=cfg.io_dtype, n_dim=state_update_n, m_dim=cfg.d_m, b_major=1
    )
    bmm_state_k_decay_desc_h = MmaDesc(
        M=cfg.d_v,
        N=cfg.b_t,
        K=cfg.d_k,
        bpe_a=bytes_per_element,
        bpe_b=bytes_per_element,
        tile_k_hw=16,
        btranspose=False,
        cta_group=1,
        idesc=instruction_descriptor_acc_h,
        kind=nvvm.Tcgen05MMAKind.F16,
    )
    bmm_state_k_decay_desc_m = MmaDesc(
        M=cfg.d_m,
        N=cfg.b_t,
        K=cfg.d_k,
        bpe_a=bytes_per_element,
        bpe_b=bytes_per_element,
        tile_k_hw=16,
        btranspose=False,
        cta_group=1,
        idesc=instruction_descriptor_acc_m,
        kind=nvvm.Tcgen05MMAKind.F16,
    )
    bmm_y_t_inv_desc_h = MmaDesc(
        M=cfg.d_v,
        N=cfg.b_t,
        K=cfg.b_t,
        bpe_a=bytes_per_element,
        bpe_b=bytes_per_element,
        tile_k_hw=16,
        btranspose=False,
        cta_group=1,
        idesc=instruction_descriptor_acc_h,
        kind=nvvm.Tcgen05MMAKind.F16,
    )
    bmm_y_t_inv_desc_m = MmaDesc(
        M=cfg.d_m,
        N=cfg.b_t,
        K=cfg.b_t,
        bpe_a=bytes_per_element,
        bpe_b=bytes_per_element,
        tile_k_hw=16,
        btranspose=False,
        cta_group=1,
        idesc=instruction_descriptor_acc_m,
        kind=nvvm.Tcgen05MMAKind.F16,
    )
    bmm_u_k_restore_desc_h = MmaDesc(
        M=cfg.d_v,
        N=state_update_n,
        K=cfg.b_t,
        bpe_a=bytes_per_element,
        bpe_b=bytes_per_element,
        tile_k_hw=16,
        btranspose=True,
        cta_group=1,
        idesc=instruction_descriptor_final_state_h,
        kind=nvvm.Tcgen05MMAKind.F16,
    )
    bmm_u_k_restore_desc_m = MmaDesc(
        M=cfg.d_m,
        N=state_update_n,
        K=cfg.b_t,
        bpe_a=bytes_per_element,
        bpe_b=bytes_per_element,
        tile_k_hw=16,
        btranspose=True,
        cta_group=1,
        idesc=instruction_descriptor_final_state_m,
        kind=nvvm.Tcgen05MMAKind.F16,
    )
    STATE_A_SEG = bmm_state_k_decay_desc_h.sps_B * bmm_state_k_decay_desc_h.tmem_advance_A
    STATE_B_SEG = bmm_state_k_decay_desc_h.smem_subtile_B >> 4
    STATE_K_STEPS_CG0 = bmm_state_k_decay_desc_h.num_k_steps // 2
    global_chunk_base = cutlass.Int32(0)
    scheduler_state = PipelineState.start(phase=0)
    tile_idx = cutlass.Int32(bidx)
    while tile_idx < total_tiles:
        batch_idx, head_idx, batch_start, batch_end, batch_seqlen, batch_num_chunks, write_start, write_end, compute_start, compute_end = decode_work_item(cfg, tile_idx, mWorkItems, cu_seqlens if cutlass.const_expr(cfg.implicit_piece_heads) else None, cfg.implicit_piece_heads)
        num_chunks_tile = write_end - compute_start
        seed_state = compute_start == 0
        for local_chunk in cutlass.range(num_chunks_tile, unroll=1):
            global_chunk = global_chunk_base + local_chunk
            if cutlass.const_expr(cfg.use_initial_state):
                have_state_h = local_chunk > 0 or seed_state
            else:
                have_state_h = local_chunk > 0
            have_state_m = local_chunk > 0 or seed_state
            chunk_count = cutlass.Uint32(global_chunk)
            decay_stage = cutlass.Int32(chunk_count % cfg.smem_decay_stages)
            decay_parity = cutlass.Int32((chunk_count // cfg.smem_decay_stages) % 2)
            intermediate_stage = cutlass.Int32(chunk_count % cfg.smem_intermediate_stages)
            intermediate_parity = cutlass.Int32((chunk_count // cfg.smem_intermediate_stages) % 2)
            sK_decay_stage = sK_decay[decay_stage]
            sK_restore_stage = sK_restore_trans[decay_stage]
            sIntermediate_stage = sIntermediate[intermediate_stage]
            desc_k_decay = desc_opaque(sK_decay_stage.desc())
            desc_k_restore = desc_opaque(sK_restore_stage.desc())
            if cutlass.const_expr(state_update_split):
                desc_k_restore_right = desc_k_restore.advance_start_address(k_restore_right_bytes)
            desc_t_inv = desc_opaque(sIntermediate_stage.desc())

            # ---- k state H = state H(T) @ K decay^T, k state M = state M(T) @ K decay^T --
            bars.mb_k_decay_inv_cg0_ready[decay_stage].wait(decay_parity)
            if have_state_h:
                bars.mb_state_input_h_cg0_ready.wait(state_input_cg0_index_h.phase)
                state_input_cg0_index_h = advance(state_input_cg0_index_h, 1)

                for f in cutlass.range_constexpr(bmm_state_k_decay_desc_h.num_k_steps):
                    if cutlass.const_expr(f == STATE_K_STEPS_CG0):
                        bars.mb_state_input_h_cg1_ready.wait(state_input_cg1_index_h.phase)
                        state_input_cg1_index_h = advance(state_input_cg1_index_h, 1)
                    s = f // bmm_state_k_decay_desc_h.sps_B
                    k = f - s * bmm_state_k_decay_desc_h.sps_B
                    mma_ts_step(
                        bmm_state_k_decay_desc_h,
                        state_input_ptr_h.subview(s * STATE_A_SEG),
                        desc_k_decay + s * STATE_B_SEG,
                        state_k_acc_ptr_h,
                        k,
                        cutlass.Boolean(f > 0),
                        issue_mma=elect_one,
                    )

                if elect_one:
                    bars.mb_state_k_acc_h_ready.arrive(cta_group=1)
            if have_state_m:
                bars.mb_state_input_m_cg0_ready.wait(state_input_cg0_index_m.phase)
                state_input_cg0_index_m = advance(state_input_cg0_index_m, 1)

                for f in cutlass.range_constexpr(bmm_state_k_decay_desc_m.num_k_steps):
                    if cutlass.const_expr(f == STATE_K_STEPS_CG0):
                        bars.mb_state_input_m_cg1_ready.wait(state_input_cg1_index_m.phase)
                        state_input_cg1_index_m = advance(state_input_cg1_index_m, 1)
                    s = f // bmm_state_k_decay_desc_m.sps_B
                    k = f - s * bmm_state_k_decay_desc_m.sps_B
                    mma_ts_step(
                        bmm_state_k_decay_desc_m,
                        state_input_ptr_m.subview(s * STATE_A_SEG),
                        desc_k_decay + s * STATE_B_SEG,
                        state_k_acc_ptr_m,
                        k,
                        cutlass.Boolean(f > 0),
                        issue_mma=elect_one,
                    )

                if elect_one:
                    bars.mb_state_k_acc_m_ready.arrive(cta_group=1)

            if elect_one:
                bars.mb_decay_tcgen05_done[decay_stage].arrive(cta_group=1)

            bars.mb_qk_scale_ready[qk_scale_index.idx].wait(qk_scale_index.phase)

            # ---- u acc H = Y H(T) @ (T^-1)^T, u acc M = Y M(T) @ (T^-1)^T ------------
            bars.mb_t_inv_ready[intermediate_stage].wait(intermediate_parity)
            bars.mb_y_input_h_ready.wait(y_input_index.phase)
            mma_ts_step(bmm_y_t_inv_desc_h, y_input_ptr_h, desc_t_inv, u_acc_ptr_h, 0, cutlass.Boolean(False), issue_mma=elect_one)
            if elect_one:
                bars.mb_u_acc_h_ready.arrive(cta_group=1)
            bars.mb_y_input_m_ready.wait(y_input_index.phase)
            mma_ts_step(bmm_y_t_inv_desc_m, y_input_ptr_m, desc_t_inv, u_acc_ptr_m, 0, cutlass.Boolean(False), issue_mma=elect_one)
            if elect_one:
                bars.mb_u_acc_m_ready.arrive(cta_group=1)
                bars.mb_t_inv_done[intermediate_stage].arrive(cta_group=1)
            y_input_index = advance(y_input_index, 1)

            # ---- state H += U H(T) @ K restore, then state M: left then right key half --
            bars.mb_u_input_h_ready.wait(u_input_index.phase)
            mma_ts_step(bmm_u_k_restore_desc_h, u_input_ptr_h, desc_k_restore, state_dst_cg0_ptr_h, 0, have_state_h, issue_mma=elect_one)
            if elect_one:
                bars.mb_state_acc_h_cg0_done[decay_stage].arrive(cta_group=1)
            if cutlass.const_expr(state_update_split):
                mma_ts_step(bmm_u_k_restore_desc_h, u_input_ptr_h, desc_k_restore_right, state_dst_cg1_ptr_h, 0, have_state_h, issue_mma=elect_one)
            if elect_one:
                bars.mb_state_acc_h_cg1_done[decay_stage].arrive(cta_group=1)
            bars.mb_u_input_m_ready.wait(u_input_index.phase)
            mma_ts_step(bmm_u_k_restore_desc_m, u_input_ptr_m, desc_k_restore, state_dst_cg0_ptr_m, 0, have_state_m, issue_mma=elect_one)
            if elect_one:
                bars.mb_state_acc_m_cg0_done[decay_stage].arrive(cta_group=1)
            if cutlass.const_expr(state_update_split):
                mma_ts_step(bmm_u_k_restore_desc_m, u_input_ptr_m, desc_k_restore_right, state_dst_cg1_ptr_m, 0, have_state_m, issue_mma=elect_one)
            if elect_one:
                bars.mb_k_restore_acc_done[decay_stage].arrive(cta_group=1)
                bars.mb_state_acc_m_cg1_done[decay_stage].arrive(cta_group=1)
            u_input_index = advance(u_input_index, 1)

            qk_scale_index = advance(qk_scale_index, cfg.qk_scale_ready_stages)

        global_chunk_base += num_chunks_tile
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
    sV_raw,
    sW_raw,
    desc_k_base,
    desc_v_base,
    desc_gate_base,
    desc_beta_base,
    desc_w_base,
    bars,
    k_ratio,
    v_ratio,
) -> None:
    """TMA-LDG warp role (warp 14): the per-chunk K / V / beta / W / gate G->S loads."""
    nvvm.setmaxregister(cfg.num_regs_other, nvvm.SetMaxRegisterAction.DECREASE)

    raw_index = PipelineState.start(phase=1)
    raw_bar_index = PipelineState.start(phase=0)
    scheduler_state = PipelineState.start(phase=1)

    elect_one = nvvm.elect_sync()
    tma_issuer = elect_one if cutlass.const_expr(cfg.publish_entry_extrema) else None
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
    tile_idx = cutlass.Int32(bidx)
    while tile_idx < total_tiles:
        batch_idx, head_idx, batch_start, batch_end, batch_seqlen, batch_num_chunks, write_start, write_end, compute_start, compute_end = decode_work_item(cfg, tile_idx, mWorkItems, cu_seqlens if cutlass.const_expr(cfg.implicit_piece_heads) else None, cfg.implicit_piece_heads)
        head_o, v_offset = decode_head(cfg, head_idx)
        head_k = head_idx // k_ratio
        head_v = head_idx // v_ratio
        slot = batch_idx * cutlass.Int32(TENSOR_MAP_QWORDS)
        token_origin = cutlass.Int32(0)
        if cutlass.const_expr(cfg.sequence_tensormap):
            slot = cutlass.Int32(0)
            token_origin = batch_start - cutlass.Int32(cu_seqlens[0])
        desc_k_slot = (desc_k_base + slot).tospace(cutlass.AddressSpace.generic)
        desc_v_slot = (desc_v_base + slot).tospace(cutlass.AddressSpace.generic)
        desc_gate_slot = (desc_gate_base + slot).tospace(cutlass.AddressSpace.generic)
        desc_beta_slot = (desc_beta_base + slot).tospace(cutlass.AddressSpace.generic)
        desc_w_slot = (desc_w_base + slot).tospace(cutlass.AddressSpace.generic)
        if elect_one:
            tma_tensormap_acquire(desc_k_slot)
            tma_tensormap_acquire(desc_v_slot)
            tma_tensormap_acquire(desc_gate_slot)
            tma_tensormap_acquire(desc_beta_slot)
            tma_tensormap_acquire(desc_w_slot)
        for chunk_idx in cutlass.range(compute_start, write_end, 1, unroll=1):
            chunk_start = chunk_idx * cfg.b_t + token_origin

            # ---- K / V / Beta / W / Gate loads: one transaction barrier per stage -----
            bars.mb_raw_done[raw_index.idx].wait(raw_index.phase)
            if elect_one:
                bars.mb_raw_ready[raw_bar_index.idx].arrive(
                    n_bytes=cfg.tma_k_bytes + cfg.tma_v_bytes + cfg.tma_beta_bytes + cfg.tma_w_bytes + cfg.tma_gate_bytes
                )
            raw_ready_ptr = bars.mb_raw_ready[raw_bar_index.idx].smem_ptr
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
    mA_log,
    mDt_bias,
    sK_inv_raw,
    sBeta_raw,
    sGate_exchange_raw,
    sGate_load_ptr,
    sK_raw,
    sK_decay_raw,
    sK_restore_raw,
    sSteepScan,
    sSteepLast,
    sSteepNorm,
    sSteepTile,
    sSteepCorr,
    mSteepSlot,
    tmem_base_holder,
    bars,
    rz,
) -> None:
    """CG0 warp-group role (warps 0-7): the gate prefix scan, the decay / restore operands and the left key half of
    both states."""
    nvvm.setmaxregister(
        cfg.num_regs_compute_group_0,
        nvvm.SetMaxRegisterAction.INCREASE if cfg.num_regs_compute_group_0 >= 65536 // cfg.threads_per_cta else nvvm.SetMaxRegisterAction.DECREASE,
    )
    elect_one = nvvm.elect_sync()
    nvvm.barrier_cta_sync(cfg.tmem_lifecycle_barrier_id, thread_count=cfg.tmem_user_threads)
    tmem_base = tmem_base_holder.load()
    tmem_col = tmem_base & 0xFFFF
    row_lo_addr = (tmem_base >> 16) << 16
    state_col_id_h = tmem_col + cfg.tmem_state_acc_h_offset
    packed_col_id_h = tmem_col + cfg.tmem_state_input_h_offset
    state_col_id_m = tmem_col + cfg.tmem_state_acc_m_offset
    packed_col_id_m = tmem_col + cfg.tmem_state_input_m_offset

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
    global_chunk_base = cutlass.Int32(0)
    tile_idx = cutlass.Int32(bidx)
    opaque_one = opaque_f32_zero() + cutlass.Float32(1.0)
    while tile_idx < total_tiles:
        batch_idx, head_idx, batch_start, batch_end, batch_seqlen, batch_num_chunks, write_start, write_end, compute_start, compute_end = decode_work_item(cfg, tile_idx, mWorkItems, cu_seqlens if cutlass.const_expr(cfg.implicit_piece_heads) else None, cfg.implicit_piece_heads)
        head_o, _ = decode_head(cfg, head_idx)
        num_chunks_tile = write_end - compute_start
        if cutlass.const_expr(cfg.safe_gate and (mA_log is not None or mDt_bias is not None)):
            if num_chunks_tile > 0:
                if cutlass.const_expr(mA_log is not None):
                    cg0_a_log_exp = cute.math.exp2(mA_log[head_o].to(cutlass.Float32) * LOG2_E, fastmath=True)
                if cutlass.const_expr(mDt_bias is not None):
                    cg0_dt_bias_value = mDt_bias[head_o, channel_dim].to(cutlass.Float32)
        nvvm.barrier_cta_sync(cfg.cg0_tile_entry_barrier_id, thread_count=cfg.cg0_group_count * cfg.cg0_threads_per_group)
        for local_chunk in cutlass.range(cg0_group_id, num_chunks_tile, cfg.cg0_group_count, unroll=1):
            chunk_idx = compute_start + local_chunk
            global_chunk = global_chunk_base + local_chunk
            chunk_count = cutlass.Uint32(global_chunk)
            chunk_start = chunk_idx * cfg.b_t
            decay_stage = cutlass.Int32(chunk_count % cfg.smem_decay_stages)
            raw_stage = cutlass.Int32(chunk_count % cfg.smem_raw_stages)
            raw_bar_stage = cutlass.Int32(chunk_count % cfg.smem_raw_bar_stages)
            raw_bar_parity = cutlass.Int32((chunk_count // cfg.smem_raw_bar_stages) % 2)
            qk_scale_ready_stage = cutlass.Int32(chunk_count % cfg.qk_scale_ready_stages)
            decay_free_parity = cutlass.Int32(((chunk_count // cfg.smem_decay_stages) + 1) % 2)
            exchange_stage = cutlass.Int32(chunk_count % cfg.gate_exchange_stages)
            sK_ptr = sK_raw.data_ptr() + raw_stage * (cfg.d_k * cfg.b_t)
            sGate_ptr = sGate_load_ptr + raw_stage * cfg.gate_stage_elems
            sGate_exchange_ptr = sGate_exchange_raw.data_ptr() + exchange_stage * (cfg.d_k * cfg.b_t)
            sBeta_ptr = sBeta_raw.data_ptr() + raw_stage * (cfg.d_k * cfg.b_t)
            sK_inv_ptr = sK_inv_raw.data_ptr() + decay_stage * (cfg.b_t * cfg.d_k)
            sK_decay_ptr = sK_decay_raw.data_ptr() + decay_stage * (cfg.d_k * cfg.b_t)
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
            _, raw_k_regs, raw_beta_regs, _, k_inv_norm = load_qk_beta_row(cfg, None, sK_ptr, sBeta_ptr, decay_row, lane_in_row_group, opaque_one)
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
                    k_inv_norm,
                    sGate_exchange_ptr,
                    steep_last_ptr,
                    sK_ptr,
                    None,
                    sBeta_ptr,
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
            if global_chunk > 0:
                update_count = chunk_count - cutlass.Uint32(1)
                bars.mb_state_acc_h_cg0_done[cutlass.Int32(update_count % cfg.smem_decay_stages)].wait(
                    cutlass.Int32((update_count // cfg.smem_decay_stages) % 2)
                )
            if local_chunk > 0:
                l_state_vecs = []
                for b in cutlass.range_constexpr(dk_halves):
                    l_state_vecs.append(nvvm.tcgen05_ld("32x32b", nvvm.make_tmem_ptr(row_lo_addr + state_col_id_h + b * 32, cutlass.Float32), num=32))
                for b in cutlass.range_constexpr(dk_halves):
                    l_packed = cutlass.Array(cutlass.Int32, 16, alignment=16)
                    for packed_col in cutlass.range_constexpr(16):
                        l_packed[packed_col] = fp32_to_fp16(l_state_vecs[b][2 * packed_col], l_state_vecs[b][2 * packed_col + 1], dtype=cfg.io_dtype)
                    nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(row_lo_addr + packed_col_id_h + b * 16, cutlass.Int8), l_packed[0:16])
                nvvm.tcgen05_wait("store")
                bars.mb_state_input_h_cg0_ready.arrive()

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
                        nvvm.make_tmem_ptr(row_lo_addr + state_col_id_h + b * 32, cutlass.Float32),
                        cutlass.Vector.from_elements(tuple(l_scaled), cutlass.Float32),
                    )
                nvvm.tcgen05_wait("store")

            # ---- state stage, left key half: pack, publish, fp32 decay ---------------
            if global_chunk > 0:
                update_count = chunk_count - cutlass.Uint32(1)
                bars.mb_state_acc_m_cg0_done[cutlass.Int32(update_count % cfg.smem_decay_stages)].wait(
                    cutlass.Int32((update_count // cfg.smem_decay_stages) % 2)
                )
            if local_chunk > 0:
                l_state_vecs = []
                for b in cutlass.range_constexpr(dk_halves):
                    l_state_vecs.append(nvvm.tcgen05_ld("32x32b", nvvm.make_tmem_ptr(row_lo_addr + state_col_id_m + b * 32, cutlass.Float32), num=32))
                for b in cutlass.range_constexpr(dk_halves):
                    l_packed = cutlass.Array(cutlass.Int32, 16, alignment=16)
                    for packed_col in cutlass.range_constexpr(16):
                        l_packed[packed_col] = fp32_to_fp16(l_state_vecs[b][2 * packed_col], l_state_vecs[b][2 * packed_col + 1], dtype=cfg.io_dtype)
                    nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(row_lo_addr + packed_col_id_m + b * 16, cutlass.Int8), l_packed[0:16])
                nvvm.tcgen05_wait("store")
                bars.mb_state_input_m_cg0_ready.arrive()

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
                        nvvm.make_tmem_ptr(row_lo_addr + state_col_id_m + b * 32, cutlass.Float32),
                        cutlass.Vector.from_elements(tuple(l_scaled), cutlass.Float32),
                    )
                nvvm.tcgen05_wait("store")
            bars.mb_raw_done[raw_stage].arrive()
            bars.mb_u_input_h_ready.arrive()
            bars.mb_u_input_m_ready.arrive()
        global_chunk_base += num_chunks_tile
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
    mState_out,
    mTransition,
    mState_init,
    mComposed,
    sV_raw,
    sW_raw,
    sGate_exchange_raw,
    sStateXfer_raw,
    bars,
    rz,
) -> None:
    """CG1 warp-group role (warps 8-11): seeds both states, packs and rescales their right key halves, stages the
    Y / U inputs of both chains (H first, M second at every stage) and stores H and M."""
    nvvm.setmaxregister(
        cfg.num_regs_compute_group_1,
        nvvm.SetMaxRegisterAction.INCREASE if cfg.num_regs_compute_group_1 >= 65536 // cfg.threads_per_cta else nvvm.SetMaxRegisterAction.DECREASE,
    )
    elect_one = nvvm.elect_sync()

    nvvm.barrier_cta_sync(cfg.tmem_lifecycle_barrier_id, thread_count=cfg.tmem_user_threads)
    tmem_base = tmem_base_holder.load()
    tmem_col = tmem_base & 0xFFFF
    tmem_row = tmem_base >> 16
    row_lo_addr = tmem_row << 16
    row_hi_addr = (tmem_row + 16) << 16
    state_blocks_per_half = cutlass.const_expr(cfg.d_k // 32)
    cg1_warp = warp_idx - cfg.compute_group_1_warp_ids[0]

    # ---- ldmatrix.x4 COL lane decode for the V/W loads -------------------------------
    ov_row_coord = (lane_idx // 16) * 8 + (lane_idx & 7)
    ov_col_offset = ((lane_idx // 8) & 1) * 8
    row_lanes_h = cutlass.const_expr(cfg.threads_per_warp if cfg.d_v == 128 else 16)
    row_lanes_m = cutlass.const_expr(cfg.threads_per_warp if cfg.d_m == 128 else 16)
    value_dim_base = cg1_warp * row_lanes_h
    state_gmem_row = cg1_warp * row_lanes_h + lane_idx % row_lanes_h
    row_valid_h = lane_idx < cutlass.Int32(row_lanes_h)
    key_row = cg1_warp * row_lanes_m + lane_idx % row_lanes_m
    row_valid_m = lane_idx < cutlass.Int32(row_lanes_m)
    if cutlass.const_expr(cfg.state_io_coalesced):
        xfer_pieces = cutlass.const_expr(STATE_XFER_PIECES[cfg.state_dtype.width // 8])
        xfer_rows = cutlass.const_expr(STATE_XFER_ROWS // xfer_pieces)
        xfer_base = sStateXfer_raw.data_ptr() + cg1_warp * STATE_XFER_ROWS * STATE_XFER_COLS[cfg.state_dtype.width // 8]
        xfer_gmem_row_h = cg1_warp * row_lanes_h + lane_idx // xfer_pieces
        xfer_gmem_row_m = cg1_warp * row_lanes_m + lane_idx // xfer_pieces
        xfer_gmem_col = (lane_idx % xfer_pieces) * (STATE_XFER_PIECE_BYTES // (cfg.state_dtype.width // 8))
        xfer_co_off_h, xfer_row_off = state_scratch_maps(lane_idx, cfg.state_dtype.width // 8, row_lanes_h)
        xfer_co_off_m, _ = state_scratch_maps(lane_idx, cfg.state_dtype.width // 8, row_lanes_m)
    state_col_id_h = tmem_col + cfg.tmem_state_acc_h_offset
    packed_col_id_h = tmem_col + cfg.tmem_state_input_h_offset
    projection_col_id_h = tmem_col + cfg.tmem_state_k_acc_h_offset
    input_col_id_h = tmem_col + cfg.tmem_y_input_h_offset
    u_acc_addr_h = row_lo_addr + tmem_col + cfg.tmem_u_acc_h_offset
    u_input_addr_h = row_lo_addr + tmem_col + cfg.tmem_u_input_h_offset
    state_col_id_m = tmem_col + cfg.tmem_state_acc_m_offset
    packed_col_id_m = tmem_col + cfg.tmem_state_input_m_offset
    projection_col_id_m = tmem_col + cfg.tmem_state_k_acc_m_offset
    input_col_id_m = tmem_col + cfg.tmem_y_input_m_offset
    u_acc_addr_m = row_lo_addr + tmem_col + cfg.tmem_u_acc_m_offset
    u_input_addr_m = row_lo_addr + tmem_col + cfg.tmem_u_input_m_offset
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
    state_k_acc_index_h = PipelineState.start(phase=0)
    state_k_acc_index_m = PipelineState.start(phase=0)
    u_acc_index = PipelineState.start(phase=0)
    k_restore_index = PipelineState.start(phase=0)
    raw_index = PipelineState.start(phase=0)
    raw_bar_index = PipelineState.start(phase=0)
    global_chunk_base = cutlass.Int32(0)
    scheduler_state = PipelineState.start(phase=0)
    tile_idx = cutlass.Int32(bidx)
    ahead = (cutlass.Int32(0),) * 10
    if tile_idx < total_tiles:
        ahead = decode_work_item(cfg, tile_idx, mWorkItems, cu_seqlens if cutlass.const_expr(cfg.implicit_piece_heads) else None, cfg.implicit_piece_heads)
    while tile_idx < total_tiles:
        batch_idx, head_idx, batch_start, batch_end, batch_seqlen, batch_num_chunks, write_start, write_end, compute_start, compute_end = ahead
        head_o, v_offset = decode_head(cfg, head_idx)
        m_offset = cutlass.Int32(0)
        row_store_m = row_valid_m
        store_tile_m = cutlass.Boolean(True)
        if cutlass.const_expr(cfg.d_m != cfg.d_k):
            m_offset = v_offset
        elif cutlass.const_expr(cfg.tiles_per_head > 1):
            row_store_m = row_valid_m and v_offset == cutlass.Int32(0)
            store_tile_m = v_offset == cutlass.Int32(0)
        num_chunks_tile = write_end - compute_start

        if num_chunks_tile > 0:
            seed_state = compute_start == 0
            sV_ptr = sV_raw.data_ptr() + raw_index.idx * (cfg.d_v * cfg.b_t)
            sW_ptr = sW_raw.data_ptr() + raw_index.idx * (cfg.d_v * cfg.b_t)

            if seed_state:
                bars.mb_gate_exchange_ready[raw_index.idx].wait(raw_index.phase)
                seed_exchange_ptr = sGate_exchange_raw.data_ptr() + (global_chunk_base % cfg.gate_exchange_stages) * (cfg.d_k * cfg.b_t)

                # ---- state seed: initial state GMEM -> packed b16 TMEM + fp32 state TMEM ----
                if cutlass.const_expr(cfg.use_initial_state):
                    if cutlass.const_expr(cfg.state_table):
                        seed_vw = 16 // (mState_init.element_type.width // 8)
                        seed_src = (mState_init.iterator + mState_init.layout((batch_idx, head_o, state_gmem_row + v_offset, 0))).raw_ptr()
                    coalesced_seed = cfg.state_io_coalesced and cfg.state_table and mState_init.element_type == cutlass.Float32
                    if cutlass.const_expr(coalesced_seed):
                        gState_init = mState_init[batch_idx, head_o, None, None]
                    if cutlass.const_expr(cfg.has_composed):
                        is_boundary = batch_idx == cutlass.Int32(0)
                        composed_src = (mComposed.iterator + mComposed.layout((cutlass.Int32(0), head_o, state_gmem_row + v_offset, 0))).raw_ptr()
                    for seed_half in cutlass.range_constexpr(2):
                        seed_blocks_lo = seed_half * state_blocks_per_half
                        seed_blocks_hi = seed_blocks_lo + state_blocks_per_half
                        state_vecs = []
                        if cutlass.const_expr(coalesced_seed):
                            half_pieces = coalesced_state_loads(
                                gState_init,
                                xfer_gmem_row_h,
                                xfer_rows,
                                xfer_gmem_col,
                                v_offset,
                                state_blocks_per_half // 2,
                                32,
                                4,
                                row_lanes_h,
                                seed_blocks_lo * 16,
                            )
                        for i in cutlass.range_constexpr(seed_blocks_lo, seed_blocks_hi):
                            state_block = []
                            if cutlass.const_expr(coalesced_seed):
                                scratch_put(xfer_base, xfer_co_off_h, half_pieces[(i - seed_blocks_lo) // 2][(i - seed_blocks_lo) % 2])
                                row_pieces = scratch_take(xfer_base, xfer_row_off, 4)
                                for piece in cutlass.range_constexpr(4):
                                    for t in cutlass.range_constexpr(4):
                                        state_block.append(row_pieces[piece][t])
                            elif cutlass.const_expr(cfg.state_table):
                                for g in cutlass.range_constexpr(16 // seed_vw):
                                    seed_chunk = (seed_src + i * 16 + g * seed_vw).load(count=seed_vw, alignment=16)
                                    for t in cutlass.range_constexpr(seed_vw):
                                        state_block.append(seed_chunk[t].to(cutlass.Float32))
                            else:
                                for _ in cutlass.range_constexpr(16):
                                    state_block.append(cutlass.Float32(0.0))
                            if cutlass.const_expr(cfg.has_composed):
                                for g in cutlass.range_constexpr(4):
                                    composed_chunk = (composed_src + i * 16 + g * 4).load(count=4, alignment=16)
                                    for t in cutlass.range_constexpr(4):
                                        state_block[g * 4 + t] = composed_chunk[t] if is_boundary else state_block[g * 4 + t]
                            state_vecs.append(state_block)
                        for i in cutlass.range_constexpr(seed_blocks_lo, seed_blocks_hi):
                            state_pack = cutlass.Array(cutlass.Int32, 8, alignment=16)
                            for packed_col in cutlass.range_constexpr(8):
                                state_pack[packed_col] = fp32_to_fp16(
                                    state_vecs[i - seed_blocks_lo][2 * packed_col], state_vecs[i - seed_blocks_lo][2 * packed_col + 1], dtype=cfg.io_dtype
                                )
                            nvvm.tcgen05_st(
                                "32x32b",
                                nvvm.make_tmem_ptr(row_lo_addr + packed_col_id_h + i * 8, cutlass.Int8),
                                state_pack[0:8],
                            )
                        nvvm.tcgen05_wait("store")
                        if cutlass.const_expr(seed_half == 0):
                            bars.mb_state_input_h_cg0_ready.arrive()
                        else:
                            bars.mb_state_input_h_cg1_ready.arrive()

                        # ---- fp32 decay of the seed half: state = seed * exp2(g last) ----
                        for i in cutlass.range_constexpr(seed_blocks_lo, seed_blocks_hi):
                            init_scaled = []
                            for scale_group in cutlass.range_constexpr(4):
                                init_scale_dim = i * 16 + scale_group * 4
                                init_scale_segment = init_scale_dim // 32
                                init_scale_idx = (
                                    init_scale_segment * (cfg.b_t * 32)
                                    + (cfg.b_t - 1) * 32
                                    + swizzle_xor_128b(cfg.b_t - 1 ^ init_scale_segment, init_scale_dim - init_scale_segment * 32, elem_bytes=4)
                                )
                                init_scale_frag = (seed_exchange_ptr + init_scale_idx).load(count=4, alignment=16)
                                for t in cutlass.range_constexpr(2):
                                    init_s0, init_s1 = fmul2(
                                        state_vecs[i - seed_blocks_lo][scale_group * 4 + 2 * t],
                                        state_vecs[i - seed_blocks_lo][scale_group * 4 + 2 * t + 1],
                                        init_scale_frag[2 * t],
                                        init_scale_frag[2 * t + 1],
                                    )
                                    init_scaled += [init_s0, init_s1]
                            nvvm.tcgen05_st(
                                "32x32b",
                                nvvm.make_tmem_ptr(row_lo_addr + state_col_id_h + i * 16, cutlass.Float32),
                                cutlass.Vector.from_elements(tuple(init_scaled), cutlass.Float32),
                            )
                    nvvm.tcgen05_wait("store")

                # ---- identity seed: one -> packed b16 TMEM + fp32 state TMEM ---------
                identity_zero = opaque_f32_zero()
                identity_one = identity_zero + cutlass.Float32(1.0)
                identity_pack_lo = fp32_to_fp16(identity_one, identity_zero, dtype=cfg.io_dtype)
                identity_pack_hi = fp32_to_fp16(identity_zero, identity_one, dtype=cfg.io_dtype)
                identity_pack_zero = fp32_to_fp16(identity_zero, identity_zero, dtype=cfg.io_dtype)
                diagonal_col = key_row + m_offset
                last_token = cutlass.const_expr(cfg.b_t - 1)
                scale_segment = diagonal_col // 32
                # ADAPT https://gitlab-master.nvidia.com/gkwasniewski/adapt
                # Each row keeps only its diagonal's scale from the final token.
                scale_idx = scale_segment * (cfg.b_t * 32) + last_token * 32 + swizzle_xor_128b(
                    last_token ^ scale_segment, diagonal_col % 32, elem_bytes=4
                )
                diagonal_scale = (seed_exchange_ptr + scale_idx).load()
                for seed_half in cutlass.range_constexpr(2):
                    seed_blocks_lo = seed_half * state_blocks_per_half
                    seed_blocks_hi = seed_blocks_lo + state_blocks_per_half
                    for i in cutlass.range_constexpr(seed_blocks_lo, seed_blocks_hi):
                        state_pack = cutlass.Array(cutlass.Int32, 8, alignment=16)
                        for packed_col in cutlass.range_constexpr(8):
                            identity_col = i * 16 + 2 * packed_col
                            state_pack[packed_col] = (
                                identity_pack_lo
                                if diagonal_col == identity_col
                                else (identity_pack_hi if diagonal_col == identity_col + 1 else identity_pack_zero)
                            )
                        nvvm.tcgen05_st(
                            "32x32b",
                            nvvm.make_tmem_ptr(row_lo_addr + packed_col_id_m + i * 8, cutlass.Int8),
                            state_pack[0:8],
                        )
                    nvvm.tcgen05_wait("store")
                    if cutlass.const_expr(seed_half == 0):
                        bars.mb_state_input_m_cg0_ready.arrive()
                    else:
                        bars.mb_state_input_m_cg1_ready.arrive()

                    # ---- fp32 decay of the seed half: state = seed * exp2(g last) ----
                    for i in cutlass.range_constexpr(seed_blocks_lo, seed_blocks_hi):
                        init_scaled = []
                        for col in cutlass.range_constexpr(16):
                            init_scaled.append(diagonal_scale if diagonal_col == i * 16 + col else cutlass.Float32(0.0))
                        nvvm.tcgen05_st(
                            "32x32b",
                            nvvm.make_tmem_ptr(row_lo_addr + state_col_id_m + i * 16, cutlass.Float32),
                            cutlass.Vector.from_elements(tuple(init_scaled), cutlass.Float32),
                        )
                nvvm.tcgen05_wait("store")

            # ---- Y stage: Y = W*V - state*(Beta*K) -----------------------------------
            bars.mb_raw_ready[raw_bar_index.idx].wait(raw_bar_index.phase)
            raw_v_frag_lo = nvvm.ldmatrix(sV_ptr + v_swizzle_off_lo, 4, nvvm.MMALayout.COL)
            raw_v_frag_hi = raw_v_frag_lo
            if cutlass.const_expr(cfg.d_v == 128):
                raw_v_frag_hi = nvvm.ldmatrix(sV_ptr + v_swizzle_off_hi, 4, nvvm.MMALayout.COL)
            raw_w_frag_lo = nvvm.ldmatrix(sW_ptr + v_swizzle_off_lo, 4, nvvm.MMALayout.COL)
            raw_w_frag_hi = raw_w_frag_lo
            if cutlass.const_expr(cfg.d_v == 128):
                raw_w_frag_hi = nvvm.ldmatrix(sW_ptr + v_swizzle_off_hi, 4, nvvm.MMALayout.COL)
            if cutlass.const_expr(cfg.use_initial_state):
                have_state_h = seed_state
            else:
                have_state_h = cutlass.Boolean(False)
            state_k_fp32_lo = cutlass.Array(cutlass.Float32, 8, space=cutlass.AddressSpace.rmem)
            state_k_fp32_hi = cutlass.Array(cutlass.Float32, 8, space=cutlass.AddressSpace.rmem)
            state_k_zero = opaque_f32_zero()
            for reg_idx in cutlass.range_constexpr(8):
                state_k_fp32_lo[reg_idx] = state_k_zero
                state_k_fp32_hi[reg_idx] = state_k_zero
            if have_state_h:
                bars.mb_state_k_acc_h_ready.wait(state_k_acc_index_h.phase)
                state_k_acc_index_h = advance(state_k_acc_index_h, 1)
                state_k_vec_lo = nvvm.tcgen05_ld("16x256b", nvvm.make_tmem_ptr(row_lo_addr + projection_col_id_h, cutlass.Float32), num=2)
                for reg_idx in cutlass.range_constexpr(8):
                    state_k_fp32_lo[reg_idx] = state_k_vec_lo[reg_idx]
                if cutlass.const_expr(cfg.d_v == 128):
                    state_k_vec_hi = nvvm.tcgen05_ld("16x256b", nvvm.make_tmem_ptr(row_hi_addr + projection_col_id_h, cutlass.Float32), num=2)
                    for reg_idx in cutlass.range_constexpr(8):
                        state_k_fp32_hi[reg_idx] = state_k_vec_hi[reg_idx]

            y_input_pack_lo = cutlass.Array(cutlass.Int32, 4, space=cutlass.AddressSpace.rmem)
            y_input_pack_hi = cutlass.Array(cutlass.Int32, 4, space=cutlass.AddressSpace.rmem)
            for reg_idx in cutlass.range_constexpr(4):
                frag_pair = reg_idx * 2
                y_input_pack_lo[reg_idx] = residual_operand(
                    raw_v_frag_lo[reg_idx], state_k_fp32_lo[frag_pair], state_k_fp32_lo[frag_pair + 1], w_word=raw_w_frag_lo[reg_idx], dtype=cfg.io_dtype
                )
                y_input_pack_hi[reg_idx] = residual_operand(
                    raw_v_frag_hi[reg_idx], state_k_fp32_hi[frag_pair], state_k_fp32_hi[frag_pair + 1], w_word=raw_w_frag_hi[reg_idx], dtype=cfg.io_dtype
                )
            nvvm.tcgen05_st("16x128b", nvvm.make_tmem_ptr(row_lo_addr + input_col_id_h, cutlass.Int8), y_input_pack_lo[0:4])
            if cutlass.const_expr(cfg.d_v == 128):
                nvvm.tcgen05_st("16x128b", nvvm.make_tmem_ptr(row_hi_addr + input_col_id_h, cutlass.Int8), y_input_pack_hi[0:4])
            nvvm.tcgen05_wait("store")
            bars.mb_y_input_h_ready.arrive()

            # ---- Y stage: Y = 0 - state*(Beta*K) -------------------------------------
            state_k_pack_lo = cutlass.Array(cutlass.Int32, 4, space=cutlass.AddressSpace.rmem)
            state_k_pack_hi = cutlass.Array(cutlass.Int32, 4, space=cutlass.AddressSpace.rmem)
            for reg_idx in cutlass.range_constexpr(4):
                state_k_pack_lo[reg_idx] = cutlass.Int32(0)
                state_k_pack_hi[reg_idx] = cutlass.Int32(0)
            if seed_state:
                bars.mb_state_k_acc_m_ready.wait(state_k_acc_index_m.phase)
                state_k_acc_index_m = advance(state_k_acc_index_m, 1)
                state_k_vec_lo = nvvm.tcgen05_ld("16x256b", nvvm.make_tmem_ptr(row_lo_addr + projection_col_id_m, cutlass.Float32), num=2)
                for reg_idx in cutlass.range_constexpr(4):
                    frag_pair = reg_idx * 2
                    state_k_pack_lo[reg_idx] = fp32_to_fp16(state_k_vec_lo[frag_pair], state_k_vec_lo[frag_pair + 1], dtype=cfg.io_dtype)
                if cutlass.const_expr(cfg.d_m == 128):
                    state_k_vec_hi = nvvm.tcgen05_ld("16x256b", nvvm.make_tmem_ptr(row_hi_addr + projection_col_id_m, cutlass.Float32), num=2)
                    for reg_idx in cutlass.range_constexpr(4):
                        frag_pair = reg_idx * 2
                        state_k_pack_hi[reg_idx] = fp32_to_fp16(state_k_vec_hi[frag_pair], state_k_vec_hi[frag_pair + 1], dtype=cfg.io_dtype)

            zero_word = opaque_i32_zero()
            y_input_pack_lo = cutlass.Array(cutlass.Int32, 4, space=cutlass.AddressSpace.rmem)
            y_input_pack_hi = cutlass.Array(cutlass.Int32, 4, space=cutlass.AddressSpace.rmem)
            for reg_idx in cutlass.range_constexpr(4):
                y_input_pack_lo[reg_idx] = sub_f16x2(zero_word, state_k_pack_lo[reg_idx], cfg.io_dtype)
                y_input_pack_hi[reg_idx] = sub_f16x2(zero_word, state_k_pack_hi[reg_idx], cfg.io_dtype)
            nvvm.tcgen05_st("16x128b", nvvm.make_tmem_ptr(row_lo_addr + input_col_id_m, cutlass.Int8), y_input_pack_lo[0:4])
            if cutlass.const_expr(cfg.d_m == 128):
                nvvm.tcgen05_st("16x128b", nvvm.make_tmem_ptr(row_hi_addr + input_col_id_m, cutlass.Int8), y_input_pack_hi[0:4])
            nvvm.tcgen05_wait("store")
            bars.mb_y_input_m_ready.arrive()
            bars.mb_raw_done[raw_index.idx].arrive()

            # ---- U stage: acc TMEM -> packed b16 TMEM --------------------------------
            u_acc_phase = u_acc_index.phase
            bars.mb_u_acc_h_ready.wait(u_acc_phase)
            u_vals = nvvm.tcgen05_ld(
                "32x32b",
                nvvm.make_tmem_ptr(u_acc_addr_h, cutlass.Float32),
                num=cfg.b_t,
            )
            u_input_pack = cutlass.Array(cutlass.Int32, (cfg.b_t // 2), alignment=16)
            for packed_col in cutlass.range_constexpr((cfg.b_t // 2)):
                token0 = packed_col * 2
                token1 = token0 + 1
                u_input_pack[packed_col] = fp32_to_fp16(u_vals[token0], u_vals[token1], dtype=cfg.io_dtype)
            nvvm.tcgen05_st(
                "32x32b",
                nvvm.make_tmem_ptr(u_input_addr_h, cutlass.Int8),
                u_input_pack[0 : (cfg.b_t // 2)],
            )
            nvvm.tcgen05_wait("store")
            bars.mb_u_input_h_ready.arrive()

            # ---- U stage: acc TMEM -> packed b16 TMEM --------------------------------
            bars.mb_u_acc_m_ready.wait(u_acc_phase)
            u_vals = nvvm.tcgen05_ld(
                "32x32b",
                nvvm.make_tmem_ptr(u_acc_addr_m, cutlass.Float32),
                num=cfg.b_t,
            )
            u_input_pack = cutlass.Array(cutlass.Int32, (cfg.b_t // 2), alignment=16)
            for packed_col in cutlass.range_constexpr((cfg.b_t // 2)):
                token0 = packed_col * 2
                token1 = token0 + 1
                u_input_pack[packed_col] = fp32_to_fp16(u_vals[token0], u_vals[token1], dtype=cfg.io_dtype)
            nvvm.tcgen05_st(
                "32x32b",
                nvvm.make_tmem_ptr(u_input_addr_m, cutlass.Int8),
                u_input_pack[0 : (cfg.b_t // 2)],
            )
            nvvm.tcgen05_wait("store")
            bars.mb_u_input_m_ready.arrive()
            u_acc_index = advance(u_acc_index, 1)
            raw_index = advance(raw_index, cfg.smem_raw_stages)
            raw_bar_index = advance(raw_bar_index, cfg.smem_raw_bar_stages)

        for local_chunk in cutlass.range(1, num_chunks_tile, 1, unroll=1):
            global_chunk = global_chunk_base + local_chunk
            raw_stage = raw_index.idx
            raw_phase = raw_index.phase
            raw_bar_stage = raw_bar_index.idx
            sV_ptr = sV_raw.data_ptr() + raw_stage * (cfg.d_v * cfg.b_t)
            sW_ptr = sW_raw.data_ptr() + raw_stage * (cfg.d_v * cfg.b_t)
            bars.mb_raw_ready[raw_bar_stage].wait(raw_bar_index.phase)
            raw_index = advance(raw_index, cfg.smem_raw_stages)
            raw_bar_index = advance(raw_bar_index, cfg.smem_raw_bar_stages)

            # ---- state stage, right key half: pack, publish, fp32 decay --------------
            sGate_exchange_ptr = sGate_exchange_raw.data_ptr() + (global_chunk % cfg.gate_exchange_stages) * (cfg.d_k * cfg.b_t)
            bars.mb_state_acc_h_cg1_done[k_restore_index.idx].wait(k_restore_index.phase)
            state_vecs = []
            for i in cutlass.range_constexpr(state_blocks_per_half, cfg.d_k // 16):
                state_vecs.append(nvvm.tcgen05_ld("32x32b", nvvm.make_tmem_ptr(row_lo_addr + state_col_id_h + i * 16, cutlass.Float32), num=16))

            for i in cutlass.range_constexpr(state_blocks_per_half, cfg.d_k // 16):
                packed_state = cutlass.Array(cutlass.Int32, 8, alignment=16)
                for packed_col in cutlass.range_constexpr(8):
                    packed_state[packed_col] = fp32_to_fp16(
                        state_vecs[i - state_blocks_per_half][2 * packed_col], state_vecs[i - state_blocks_per_half][2 * packed_col + 1], dtype=cfg.io_dtype
                    )
                nvvm.tcgen05_st(
                    "32x32b",
                    nvvm.make_tmem_ptr(row_lo_addr + packed_col_id_h + i * 8, cutlass.Int8),
                    packed_state[0:8],
                )

            # ---- fp32 decay of the right key half: state *= exp2(g last) -------------
            bars.mb_gate_exchange_ready[raw_stage].wait(raw_phase)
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
            bars.mb_state_input_h_cg1_ready.arrive()
            for i in cutlass.range_constexpr(state_blocks_per_half, cfg.d_k // 16):
                nvvm.tcgen05_st(
                    "32x32b",
                    nvvm.make_tmem_ptr(row_lo_addr + state_col_id_h + i * 16, cutlass.Float32),
                    cutlass.Vector.from_elements(tuple(scaled_blocks[i - state_blocks_per_half]), cutlass.Float32),
                )

            # ---- state stage, right key half: pack, publish, fp32 decay --------------
            bars.mb_state_acc_m_cg1_done[k_restore_index.idx].wait(k_restore_index.phase)
            state_vecs = []
            for i in cutlass.range_constexpr(state_blocks_per_half, cfg.d_k // 16):
                state_vecs.append(nvvm.tcgen05_ld("32x32b", nvvm.make_tmem_ptr(row_lo_addr + state_col_id_m + i * 16, cutlass.Float32), num=16))

            for i in cutlass.range_constexpr(state_blocks_per_half, cfg.d_k // 16):
                packed_state = cutlass.Array(cutlass.Int32, 8, alignment=16)
                for packed_col in cutlass.range_constexpr(8):
                    packed_state[packed_col] = fp32_to_fp16(
                        state_vecs[i - state_blocks_per_half][2 * packed_col], state_vecs[i - state_blocks_per_half][2 * packed_col + 1], dtype=cfg.io_dtype
                    )
                nvvm.tcgen05_st(
                    "32x32b",
                    nvvm.make_tmem_ptr(row_lo_addr + packed_col_id_m + i * 8, cutlass.Int8),
                    packed_state[0:8],
                )

            # ---- fp32 decay of the right key half: state *= exp2(g last) -------------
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
            bars.mb_state_input_m_cg1_ready.arrive()
            for i in cutlass.range_constexpr(state_blocks_per_half, cfg.d_k // 16):
                nvvm.tcgen05_st(
                    "32x32b",
                    nvvm.make_tmem_ptr(row_lo_addr + state_col_id_m + i * 16, cutlass.Float32),
                    cutlass.Vector.from_elements(tuple(scaled_blocks[i - state_blocks_per_half]), cutlass.Float32),
                )
            k_restore_index = advance(k_restore_index, cfg.smem_decay_stages)

            # ---- Y stage: Y = W*V - state*(Beta*K) -----------------------------------
            have_state = cutlass.Boolean(True)
            raw_v_frag_lo = nvvm.ldmatrix(sV_ptr + v_swizzle_off_lo, 4, nvvm.MMALayout.COL)
            raw_v_frag_hi = raw_v_frag_lo
            if cutlass.const_expr(cfg.d_v == 128):
                raw_v_frag_hi = nvvm.ldmatrix(sV_ptr + v_swizzle_off_hi, 4, nvvm.MMALayout.COL)
            raw_w_frag_lo = nvvm.ldmatrix(sW_ptr + v_swizzle_off_lo, 4, nvvm.MMALayout.COL)
            raw_w_frag_hi = raw_w_frag_lo
            if cutlass.const_expr(cfg.d_v == 128):
                raw_w_frag_hi = nvvm.ldmatrix(sW_ptr + v_swizzle_off_hi, 4, nvvm.MMALayout.COL)
            state_k_fp32_lo = cutlass.Array(cutlass.Float32, 8, space=cutlass.AddressSpace.rmem)
            state_k_fp32_hi = cutlass.Array(cutlass.Float32, 8, space=cutlass.AddressSpace.rmem)
            state_k_zero = opaque_f32_zero()
            for reg_idx in cutlass.range_constexpr(8):
                state_k_fp32_lo[reg_idx] = state_k_zero
                state_k_fp32_hi[reg_idx] = state_k_zero
            if have_state:
                bars.mb_state_k_acc_h_ready.wait(state_k_acc_index_h.phase)
                state_k_acc_index_h = advance(state_k_acc_index_h, 1)
                state_k_vec_lo = nvvm.tcgen05_ld("16x256b", nvvm.make_tmem_ptr(row_lo_addr + projection_col_id_h, cutlass.Float32), num=2)
                for reg_idx in cutlass.range_constexpr(8):
                    state_k_fp32_lo[reg_idx] = state_k_vec_lo[reg_idx]
                if cutlass.const_expr(cfg.d_v == 128):
                    state_k_vec_hi = nvvm.tcgen05_ld("16x256b", nvvm.make_tmem_ptr(row_hi_addr + projection_col_id_h, cutlass.Float32), num=2)
                    for reg_idx in cutlass.range_constexpr(8):
                        state_k_fp32_hi[reg_idx] = state_k_vec_hi[reg_idx]

            y_input_pack_lo = cutlass.Array(cutlass.Int32, 4, space=cutlass.AddressSpace.rmem)
            y_input_pack_hi = cutlass.Array(cutlass.Int32, 4, space=cutlass.AddressSpace.rmem)
            for reg_idx in cutlass.range_constexpr(4):
                frag_pair = reg_idx * 2
                y_input_pack_lo[reg_idx] = residual_operand(
                    raw_v_frag_lo[reg_idx], state_k_fp32_lo[frag_pair], state_k_fp32_lo[frag_pair + 1], w_word=raw_w_frag_lo[reg_idx], dtype=cfg.io_dtype
                )
                y_input_pack_hi[reg_idx] = residual_operand(
                    raw_v_frag_hi[reg_idx], state_k_fp32_hi[frag_pair], state_k_fp32_hi[frag_pair + 1], w_word=raw_w_frag_hi[reg_idx], dtype=cfg.io_dtype
                )
            nvvm.tcgen05_st("16x128b", nvvm.make_tmem_ptr(row_lo_addr + input_col_id_h, cutlass.Int8), y_input_pack_lo[0:4])
            if cutlass.const_expr(cfg.d_v == 128):
                nvvm.tcgen05_st("16x128b", nvvm.make_tmem_ptr(row_hi_addr + input_col_id_h, cutlass.Int8), y_input_pack_hi[0:4])
            nvvm.tcgen05_wait("store")
            bars.mb_y_input_h_ready.arrive()

            # ---- Y stage: Y = 0 - state*(Beta*K) -------------------------------------
            state_k_pack_lo = cutlass.Array(cutlass.Int32, 4, space=cutlass.AddressSpace.rmem)
            state_k_pack_hi = cutlass.Array(cutlass.Int32, 4, space=cutlass.AddressSpace.rmem)
            for reg_idx in cutlass.range_constexpr(4):
                state_k_pack_lo[reg_idx] = cutlass.Int32(0)
                state_k_pack_hi[reg_idx] = cutlass.Int32(0)
            if have_state:
                bars.mb_state_k_acc_m_ready.wait(state_k_acc_index_m.phase)
                state_k_acc_index_m = advance(state_k_acc_index_m, 1)
                state_k_vec_lo = nvvm.tcgen05_ld("16x256b", nvvm.make_tmem_ptr(row_lo_addr + projection_col_id_m, cutlass.Float32), num=2)
                for reg_idx in cutlass.range_constexpr(4):
                    frag_pair = reg_idx * 2
                    state_k_pack_lo[reg_idx] = fp32_to_fp16(state_k_vec_lo[frag_pair], state_k_vec_lo[frag_pair + 1], dtype=cfg.io_dtype)
                if cutlass.const_expr(cfg.d_m == 128):
                    state_k_vec_hi = nvvm.tcgen05_ld("16x256b", nvvm.make_tmem_ptr(row_hi_addr + projection_col_id_m, cutlass.Float32), num=2)
                    for reg_idx in cutlass.range_constexpr(4):
                        frag_pair = reg_idx * 2
                        state_k_pack_hi[reg_idx] = fp32_to_fp16(state_k_vec_hi[frag_pair], state_k_vec_hi[frag_pair + 1], dtype=cfg.io_dtype)

            zero_word = opaque_i32_zero()
            y_input_pack_lo = cutlass.Array(cutlass.Int32, 4, space=cutlass.AddressSpace.rmem)
            y_input_pack_hi = cutlass.Array(cutlass.Int32, 4, space=cutlass.AddressSpace.rmem)
            for reg_idx in cutlass.range_constexpr(4):
                y_input_pack_lo[reg_idx] = sub_f16x2(zero_word, state_k_pack_lo[reg_idx], cfg.io_dtype)
                y_input_pack_hi[reg_idx] = sub_f16x2(zero_word, state_k_pack_hi[reg_idx], cfg.io_dtype)
            nvvm.tcgen05_st("16x128b", nvvm.make_tmem_ptr(row_lo_addr + input_col_id_m, cutlass.Int8), y_input_pack_lo[0:4])
            if cutlass.const_expr(cfg.d_m == 128):
                nvvm.tcgen05_st("16x128b", nvvm.make_tmem_ptr(row_hi_addr + input_col_id_m, cutlass.Int8), y_input_pack_hi[0:4])
            nvvm.tcgen05_wait("store")
            bars.mb_y_input_m_ready.arrive()
            bars.mb_raw_done[raw_stage].arrive()

            # ---- U stage: acc TMEM -> packed b16 TMEM --------------------------------
            u_acc_phase = u_acc_index.phase
            bars.mb_u_acc_h_ready.wait(u_acc_phase)
            u_vals = nvvm.tcgen05_ld(
                "32x32b",
                nvvm.make_tmem_ptr(u_acc_addr_h, cutlass.Float32),
                num=cfg.b_t,
            )
            u_input_pack = cutlass.Array(cutlass.Int32, (cfg.b_t // 2), alignment=16)
            for packed_col in cutlass.range_constexpr((cfg.b_t // 2)):
                token0 = packed_col * 2
                token1 = token0 + 1
                u_input_pack[packed_col] = fp32_to_fp16(u_vals[token0], u_vals[token1], dtype=cfg.io_dtype)
            nvvm.tcgen05_st(
                "32x32b",
                nvvm.make_tmem_ptr(u_input_addr_h, cutlass.Int8),
                u_input_pack[0 : (cfg.b_t // 2)],
            )
            nvvm.tcgen05_wait("store")
            bars.mb_u_input_h_ready.arrive()

            # ---- U stage: acc TMEM -> packed b16 TMEM --------------------------------
            bars.mb_u_acc_m_ready.wait(u_acc_phase)
            u_vals = nvvm.tcgen05_ld(
                "32x32b",
                nvvm.make_tmem_ptr(u_acc_addr_m, cutlass.Float32),
                num=cfg.b_t,
            )
            u_input_pack = cutlass.Array(cutlass.Int32, (cfg.b_t // 2), alignment=16)
            for packed_col in cutlass.range_constexpr((cfg.b_t // 2)):
                token0 = packed_col * 2
                token1 = token0 + 1
                u_input_pack[packed_col] = fp32_to_fp16(u_vals[token0], u_vals[token1], dtype=cfg.io_dtype)
            nvvm.tcgen05_st(
                "32x32b",
                nvvm.make_tmem_ptr(u_input_addr_m, cutlass.Int8),
                u_input_pack[0 : (cfg.b_t // 2)],
            )
            nvvm.tcgen05_wait("store")
            bars.mb_u_input_m_ready.arrive()
            u_acc_index = advance(u_acc_index, 1)

        if num_chunks_tile > 0:
            bars.mb_state_acc_h_cg1_done[k_restore_index.idx].wait(k_restore_index.phase)
            bars.mb_state_acc_m_cg1_done[k_restore_index.idx].wait(k_restore_index.phase)
            k_restore_index = advance(k_restore_index, cfg.smem_decay_stages)

        owns_final = write_end == batch_num_chunks

        # ---- the next item, ahead of this item's final-state stores: its ticket and its row ----
        next_tile = total_tiles
        if cutlass.const_expr(not cfg.implicit_piece_heads):
            next_tile, scheduler_state = scheduler_next_tile(cfg, bars, sScheduler, scheduler_state, elect_one, rz)
            ahead = decode_work_item(cfg, next_tile if next_tile < total_tiles else tile_idx, mWorkItems)

        if cutlass.const_expr(cfg.publish_entry_extrema):
            smallest_h = cutlass.Uint32(0)
            largest_h = cutlass.Uint32(0x7F800000)
            largest_m = cutlass.Uint32(0x7F800000)

        # ---- final state stores; empty items pass the seeds through ------------------
        if batch_seqlen > 0:
            if owns_final:
                # ---- final state store: TMEM -> GMEM ---------------------------------
                if cutlass.const_expr(cfg.publish_entry_extrema and cfg.d_v == 128 and mState_out.element_type == cutlass.Float32):
                    smallest_h, largest_h = store_full_word_state(
                        row_lo_addr + state_col_id_h,
                        mState_out[batch_idx, head_o // cfg.state_head_divisor, None, None],
                        value_dim_base + v_offset,
                        lane_idx,
                        cfg.d_k,
                        True,
                    )
                elif cutlass.const_expr(cfg.state_io_coalesced and mState_out.element_type == cutlass.Float32):
                    final_rows_h = [
                        (
                            mState_out.iterator
                            + mState_out.layout((batch_idx, head_o // cfg.state_head_divisor, xfer_gmem_row_h + g * xfer_rows + v_offset, 0))
                        ).raw_ptr()
                        for g in range(len(xfer_co_off_h))
                    ]
                    h_min, h_max = coalesced_state_from_tmem(
                        row_lo_addr + state_col_id_h,
                        xfer_base,
                        xfer_co_off_h,
                        xfer_row_off,
                        final_rows_h,
                        xfer_gmem_col,
                        cfg.d_k // 32,
                        32,
                        cfg.state_dtype.width // 8,
                        mState_out.element_type,
                        track_maximum=cfg.publish_entry_extrema,
                        track_minimum=cfg.publish_entry_extrema,
                    )
                    if cutlass.const_expr(cfg.publish_entry_extrema):
                        smallest_h, largest_h = h_min, h_max
                else:
                    state_vw = 16 // (mState_out.element_type.width // 8)
                    state_dst = (mState_out.iterator + mState_out.layout((batch_idx, head_o // cfg.state_head_divisor, state_gmem_row + v_offset, 0))).raw_ptr()
                    for key_block_start in cutlass.range_constexpr(0, cfg.d_k, 32):
                        state_vec = nvvm.tcgen05_ld(
                            "32x32b",
                            nvvm.make_tmem_ptr(row_lo_addr + state_col_id_h + key_block_start, cutlass.Float32),
                            num=32,
                        )
                        for g in cutlass.range_constexpr(32 // state_vw):
                            if row_valid_h:
                                (state_dst + key_block_start + g * state_vw).store(
                                    cutlass.Vector.from_elements(
                                        tuple(state_vec[g * state_vw + t].to(mState_out.element_type) for t in range(state_vw)),
                                        mState_out.element_type,
                                    ),
                                    alignment=16,
                                )

                # ---- final state store: TMEM -> GMEM ---------------------------------
                if cutlass.const_expr(cfg.publish_entry_extrema and cfg.d_m == 128 and mTransition.element_type == cutlass.Float32):
                    if store_tile_m:
                        _, largest_m = store_full_word_state(
                            row_lo_addr + state_col_id_m,
                            mTransition[batch_idx, head_o // cfg.state_head_divisor, None, None],
                            cg1_warp * row_lanes_m + m_offset,
                            lane_idx,
                            cfg.d_k,
                            False,
                        )
                elif cutlass.const_expr(cfg.state_io_coalesced and mTransition.element_type == cutlass.Float32):
                    final_rows_m = [
                        (
                            mTransition.iterator
                            + mTransition.layout((batch_idx, head_o // cfg.state_head_divisor, xfer_gmem_row_m + g * xfer_rows + m_offset, 0))
                        ).raw_ptr()
                        for g in range(len(xfer_co_off_m))
                    ]
                    if store_tile_m:
                        _, m_max = coalesced_state_from_tmem(
                            row_lo_addr + state_col_id_m,
                            xfer_base,
                            xfer_co_off_m,
                            xfer_row_off,
                            final_rows_m,
                            xfer_gmem_col,
                            cfg.d_k // 32,
                            32,
                            cfg.state_dtype.width // 8,
                            mTransition.element_type,
                            track_maximum=cfg.publish_entry_extrema,
                        )
                        if cutlass.const_expr(cfg.publish_entry_extrema):
                            largest_m = m_max
                else:
                    state_vw = 16 // (mTransition.element_type.width // 8)
                    state_dst = (mTransition.iterator + mTransition.layout((batch_idx, head_o // cfg.state_head_divisor, key_row + m_offset, 0))).raw_ptr()
                    for key_block_start in cutlass.range_constexpr(0, cfg.d_k, 32):
                        state_vec = nvvm.tcgen05_ld(
                            "32x32b",
                            nvvm.make_tmem_ptr(row_lo_addr + state_col_id_m + key_block_start, cutlass.Float32),
                            num=32,
                        )
                        for g in cutlass.range_constexpr(32 // state_vw):
                            if row_store_m:
                                (state_dst + key_block_start + g * state_vw).store(
                                    cutlass.Vector.from_elements(
                                        tuple(state_vec[g * state_vw + t].to(mTransition.element_type) for t in range(state_vw)),
                                        mTransition.element_type,
                                    ),
                                    alignment=16,
                                )
        else:
            h_vw = 16 // (mState_out.element_type.width // 8)
            h_dst = (mState_out.iterator + mState_out.layout((batch_idx, head_o // cfg.state_head_divisor, state_gmem_row + v_offset, 0))).raw_ptr()
            if cutlass.const_expr(cfg.has_composed):
                is_boundary = batch_idx == cutlass.Int32(0)
                for key_dim in cutlass.range_constexpr(cfg.d_k):
                    if row_valid_h:
                        value = cutlass.Float32(0.0)
                        if cutlass.const_expr(cfg.state_table):
                            value = mState_init[batch_idx, head_o, state_gmem_row + v_offset, key_dim].to(cutlass.Float32)
                        value = mComposed[cutlass.Int32(0), head_o, state_gmem_row + v_offset, key_dim] if is_boundary else value
                        (h_dst + key_dim).store(value.to(mState_out.element_type))
            elif cutlass.const_expr(cfg.use_initial_state):
                seed_vw = 16 // (mState_init.element_type.width // 8)
                seed_src = (mState_init.iterator + mState_init.layout((batch_idx, head_o, state_gmem_row + v_offset, 0))).raw_ptr()
                for g in cutlass.range_constexpr(cfg.d_k // seed_vw):
                    seed_chunk = (seed_src + g * seed_vw).load(count=seed_vw, alignment=16)
                    for t in cutlass.range_constexpr(seed_vw):
                        if row_valid_h:
                            (h_dst + g * seed_vw + t).store(seed_chunk[t].to(mState_out.element_type))
            else:
                h_zero = cutlass.Vector.from_elements(tuple(cutlass.Float32(0.0).to(mState_out.element_type) for _ in range(h_vw)), mState_out.element_type)
                for g in cutlass.range_constexpr(cfg.d_k // h_vw):
                    if row_valid_h:
                        (h_dst + g * h_vw).store(h_zero, alignment=16)
            m_vw = 16 // (mTransition.element_type.width // 8)
            m_dst = (mTransition.iterator + mTransition.layout((batch_idx, head_o // cfg.state_head_divisor, key_row + m_offset, 0))).raw_ptr()
            m_zero = cutlass.Vector.from_elements(tuple(cutlass.Float32(0.0).to(mTransition.element_type) for _ in range(m_vw)), mTransition.element_type)
            for g in cutlass.range_constexpr(cfg.d_k // m_vw):
                if row_store_m:
                    (m_dst + g * m_vw).store(m_zero, alignment=16)
            if row_store_m:
                mTransition[batch_idx, head_o // cfg.state_head_divisor, key_row + m_offset, key_row + m_offset] = cutlass.Float32(1.0).to(
                    mTransition.element_type
                )
        if cutlass.const_expr(cfg.publish_entry_extrema):
            # ADAPT https://gitlab-master.nvidia.com/gkwasniewski/adapt
            # The last allocated transition slot is unused by a private seedless chain.
            heads = cutlass.Int64(mTransition.shape[1])
            pieces = cutlass.Int64(mTransition.shape[0])
            tail = mTransition.iterator.raw_ptr() + (pieces - 1) * heads * 16384
            entry = tail + ((cutlass.Int64(batch_idx) * heads + head_o) * 4 + cg1_warp) * 3
            h_max = nvvm.inline_ptx(
                "redux.sync.max.u32 $0, $1, 0xffffffff;",
                write_only_types=[cutlass.Uint32],
                read_only_args=[largest_h],
            )
            h_min = nvvm.inline_ptx(
                "redux.sync.min.u32 $0, $1, 0xffffffff;",
                write_only_types=[cutlass.Uint32],
                read_only_args=[smallest_h],
            )
            m_max = nvvm.inline_ptx(
                "redux.sync.max.u32 $0, $1, 0xffffffff;",
                write_only_types=[cutlass.Uint32],
                read_only_args=[largest_m],
            )
            if lane_idx == 0:
                entry.store(cutlass.min(h_max, cutlass.Uint32(0x7F800000)).bitcast(cutlass.Float32))
                (entry + 1).store(h_min.bitcast(cutlass.Float32))
                (entry + 2).store(cutlass.min(m_max, cutlass.Uint32(0x7F800000)).bitcast(cutlass.Float32))
        global_chunk_base += num_chunks_tile
        tile_idx = next_tile

    bars.mb_tmem_done[0].arrive()


@cute.jit
def build_descs_body(
    widx,
    base_k,
    base_v,
    base_gate,
    base_beta,
    base_w,
    desc_workspace: cute.Tensor,
    cu_seqlens: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    gate: cute.Tensor,
    beta: cute.Tensor,
    w: cute.Tensor,
    n_batch: cutlass.Int32,
) -> None:
    """Per-batch descriptor-array build, one warp per array, run inside the prologue kernel after its order pass;
    warps past the array count fall through the widx guards."""
    arr_words = n_batch * cutlass.Int32(TENSOR_MAP_QWORDS)
    desc_words_k = cute.make_tensor(desc_workspace.iterator, cute.make_layout((arr_words,), stride=(1,)))
    desc_words_v = cute.make_tensor(desc_workspace.iterator + arr_words, cute.make_layout((arr_words,), stride=(1,)))
    desc_words_gate = cute.make_tensor(desc_workspace.iterator + 2 * arr_words, cute.make_layout((arr_words,), stride=(1,)))
    desc_words_beta = cute.make_tensor(desc_workspace.iterator + 3 * arr_words, cute.make_layout((arr_words,), stride=(1,)))
    desc_words_w = cute.make_tensor(desc_workspace.iterator + 4 * arr_words, cute.make_layout((arr_words,), stride=(1,)))

    if widx == 0:
        emit_seq_descs(base_k, desc_words_k, cu_seqlens, k, n_batch, 2, lanes=32)
        nvvm.fence_proxy_release(nvvm.MemScope.GPU, from_proxy=nvvm.Proxy.GENERIC, to_proxy=nvvm.Proxy.TENSORMAP)
    if widx == 1:
        emit_seq_descs(base_v, desc_words_v, cu_seqlens, v, n_batch, 2, lanes=32)
        nvvm.fence_proxy_release(nvvm.MemScope.GPU, from_proxy=nvvm.Proxy.GENERIC, to_proxy=nvvm.Proxy.TENSORMAP)
    if widx == 2:
        emit_seq_descs(base_gate, desc_words_gate, cu_seqlens, gate, n_batch, 2, lanes=32)
        nvvm.fence_proxy_release(nvvm.MemScope.GPU, from_proxy=nvvm.Proxy.GENERIC, to_proxy=nvvm.Proxy.TENSORMAP)
    if widx == 3:
        emit_seq_descs(base_beta, desc_words_beta, cu_seqlens, beta, n_batch, 2, lanes=32)
        nvvm.fence_proxy_release(nvvm.MemScope.GPU, from_proxy=nvvm.Proxy.GENERIC, to_proxy=nvvm.Proxy.TENSORMAP)
    if widx == 4:
        emit_seq_descs(base_w, desc_words_w, cu_seqlens, w, n_batch, 2, lanes=32)
        nvvm.fence_proxy_release(nvvm.MemScope.GPU, from_proxy=nvvm.Proxy.GENERIC, to_proxy=nvvm.Proxy.TENSORMAP)


@cute.kernel
def frost_gdn2_summary_prologue(
    run_order: cutlass.Constexpr[bool],
    b_t: cutlass.Constexpr[int],
    tiles_per_head: cutlass.Constexpr[int],
    base_k: cutlass.GridConstant[cuda.tensor_map.TensorMap],
    base_v: cutlass.GridConstant[cuda.tensor_map.TensorMap],
    base_gate: cutlass.GridConstant[cuda.tensor_map.TensorMap],
    base_beta: cutlass.GridConstant[cuda.tensor_map.TensorMap],
    base_w: cutlass.GridConstant[cuda.tensor_map.TensorMap],
    desc_workspace: cute.Tensor,
    cu_seqlens: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    gate: cute.Tensor,
    beta: cute.Tensor,
    w: cute.Tensor,
    mCount: cute.Tensor,
    mWorkItems: cute.Tensor | None,
    mScheduler: cute.Tensor | None,
    n_batch: cutlass.Int32,
    mItemLimit: Optional[cute.Tensor] = None,
    gate_sms: cutlass.Constexpr[int] = 0,
) -> None:
    """Two-CTA prologue: under ``run_order`` (this kernel is the table's first consumer) block 0 synthesizes and LPT-orders the uncut work-item
    table and zeroes the scheduler rings via :func:`order_body`; block 1 builds the per-batch TMA-descriptor arrays via
    :func:`build_descs_body`, one warp per array."""
    if cutlass.const_expr(USE_PDL):
        wait_on_dependent_grids()
    tidx, _, _ = cute.arch.thread_idx()
    tidx = cutlass.Int32(tidx)
    widx = tidx // cutlass.Int32(32)
    bidx = cutlass.Int32(cute.arch.block_idx()[0])
    if bidx == cutlass.Int32(0):
        if cutlass.const_expr(run_order):
            sKey = cutlass.Array(cutlass.Int32, ORDER_CAPACITY, space=cutlass.AddressSpace.smem, alignment=16)
            sIdx = cutlass.Array(cutlass.Int32, ORDER_CAPACITY, space=cutlass.AddressSpace.smem, alignment=16)
            sSpread = cutlass.Array(cutlass.Int32, 2, space=cutlass.AddressSpace.smem, alignment=8)
            n_heads_out = cutlass.Int32(gate.shape[1])
            if cutlass.const_expr(tiles_per_head > 1):
                n_heads_out = n_heads_out * cutlass.Int32(tiles_per_head)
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
            )
    else:
        build_descs_body(
            widx,
            base_k,
            base_v,
            base_gate,
            base_beta,
            base_w,
            desc_workspace,
            cu_seqlens,
            k,
            v,
            gate,
            beta,
            w,
            n_batch,
        )


@cute.jit
def prologue(
    io_dtype: cutlass.Constexpr,
    b_t: cutlass.Constexpr[int],
    run_order: cutlass.Constexpr[bool],
    k: cute.Tensor,
    v: cute.Tensor,
    gate: cute.Tensor,
    beta: cute.Tensor,
    w: cute.Tensor,
    cu_seqlens: cute.Tensor,
    work_count: cute.Tensor,
    work_items: cute.Tensor | None,
    scheduler_all: cute.Tensor | None,
    tensormap_workspace: cute.Tensor,
    stream: cuda_driver.CUstream,
    tiles_per_head: cutlass.Constexpr[int] = 1,
    item_limit_word=None,
    gate_sms: cutlass.Constexpr[int] = 0,
):
    """One-launch prologue: synthesize and LPT-order the uncut work items (when ``run_order``) and build the per-batch K / V / gate / beta / W
    TMA-descriptor arrays into ``tensormap_workspace``."""
    h_k = k.shape[1]
    h_v = v.shape[1]
    ho = gate.shape[1]
    batch_size = cu_seqlens.shape[0] - 1
    d_k = k.shape[2]
    d_v = v.shape[2]
    bytes_per_element = io_dtype.width // 8
    box_elems = 128 // bytes_per_element
    seqlen = k.shape[0]

    k_headed = cute.make_tensor(k.iterator, cute.make_layout((d_k, h_k, seqlen), stride=(1, k.stride[1], k.stride[0])))
    v_headed = cute.make_tensor(v.iterator, cute.make_layout((d_v, h_v, seqlen), stride=(1, v.stride[1], v.stride[0])))
    gate_headed = cute.make_tensor(gate.iterator, cute.make_layout((d_k, ho, seqlen), stride=(1, gate.stride[1], gate.stride[0])))
    beta_headed = cute.make_tensor(beta.iterator, cute.make_layout((d_k, ho, seqlen), stride=(1, beta.stride[1], beta.stride[0])))
    w_headed = cute.make_tensor(w.iterator, cute.make_layout((d_v, ho, seqlen), stride=(1, w.stride[1], w.stride[0])))

    swizzle = cuda.TensorMapSwizzle.s128b
    base_k = cuda.create_tensor_map_tiled_from_view(k_headed, box_dims=(box_elems, 1, b_t), stride_order=(0, 1, 2), swizzle=swizzle)
    base_v = cuda.create_tensor_map_tiled_from_view(v_headed, box_dims=(box_elems, 1, b_t), stride_order=(0, 1, 2), swizzle=swizzle)
    gate_box_elems = 128 // (gate.element_type.width // 8)
    base_gate = cuda.create_tensor_map_tiled_from_view(gate_headed, box_dims=(gate_box_elems, 1, b_t), stride_order=(0, 1, 2), swizzle=swizzle)
    base_beta = cuda.create_tensor_map_tiled_from_view(beta_headed, box_dims=(box_elems, 1, b_t), stride_order=(0, 1, 2), swizzle=swizzle)
    base_w = cuda.create_tensor_map_tiled_from_view(w_headed, box_dims=(box_elems, 1, b_t), stride_order=(0, 1, 2), swizzle=swizzle)

    frost_gdn2_summary_prologue(
        run_order,
        b_t,
        tiles_per_head,
        base_k,
        base_v,
        base_gate,
        base_beta,
        base_w,
        tensormap_workspace,
        cu_seqlens,
        k,
        v,
        gate,
        beta,
        w,
        work_count,
        work_items,
        scheduler_all,
        cutlass.Int32(batch_size),
        item_limit_word,
        gate_sms,
    ).launch(grid=(2, 1, 1), block=(ORDER_THREADS, 1, 1), stream=stream, use_pdl=USE_PDL)


@cute.jit
def host(
    cfg: cutlass.Constexpr,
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
    final_state: cute.Tensor,
    transition: cute.Tensor,
    work_items: cute.Tensor,
    work_count: cute.Tensor,
    scheduler_counter: cute.Tensor,
    tensormap_workspace: cute.Tensor,
    stream,
    publish_entry_extrema: cutlass.Constexpr[bool] = False,
) -> None:
    if cutlass.const_expr(publish_entry_extrema):
        cfg = dataclasses.replace(cfg, publish_entry_extrema=True)
    heads_out = cutlass.Int32(raw_gate.shape[1])
    if cutlass.const_expr(cfg.tiles_per_head > 1):
        heads_out = heads_out * cutlass.Int32(cfg.tiles_per_head)
    k_ratio = cute.FastDivmodDivisorV2(heads_out // cutlass.Int32(k.shape[1]))
    v_ratio = cute.FastDivmodDivisorV2(heads_out // cutlass.Int32(v.shape[1]))
    num_sequences = 1 if cutlass.const_expr(cfg.sequence_tensormap) else cu_seqlens.shape[0] - 1

    # ---- launch ----------------------------------------------------------------------
    grid_shape = (cutlass.min(cutlass.Int32(cfg.max_active_clusters), cutlass.max(cutlass.Int32(work_items.shape[0]), cutlass.Int32(1))), 1, 1)
    for launch_idx in cutlass.range_constexpr(2 if cfg.steep_mode == STEEP_FAST else 1):
        frost_gdn2_summary(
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
            w,
            cu_seqlens,
            initial_state,
            composed,
            final_state,
            transition,
            work_items,
            work_count,
            scheduler_counter,
            cutlass.Int32(0),
        ).launch(
            grid=grid_shape,
            block=(cfg.threads_per_cta, 1, 1),
            stream=stream,
            use_pdl=USE_PDL,
            min_blocks_per_mp=1,
        )


@cute.kernel
def frost_gdn2_summary(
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
    mW: cute.Tensor,
    cu_seqlens: cute.Tensor,
    mState_init: cute.Tensor | None,
    mComposed: cute.Tensor | None,
    mState_out: cute.Tensor,
    mTransition: cute.Tensor,
    mWorkItems: cute.Tensor,
    mCount: cute.Tensor,
    mScheduler: cute.Tensor,
    rz_arg: cutlass.Int32,
) -> None:
    """BT=16 GDN-2 fused H + M summary persistent kernel body: every warp role runs a tile-scheduler loop."""
    rz = release_zero(rz_arg)
    early_setup = cutlass.const_expr(USE_PDL and cfg.publish_entry_extrema)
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
    # per-batch TMA-descriptor arrays (heads are load coordinates): K, V, Gate, Beta, W
    desc_base_words = tensormap_workspace.iterator.raw_ptr()
    arr_words = n_desc * cutlass.Int32(TENSOR_MAP_QWORDS)
    desc_k_base = desc_base_words
    desc_v_base = desc_base_words + arr_words
    desc_gate_base = desc_base_words + cutlass.Int32(2) * arr_words
    desc_beta_base = desc_base_words + cutlass.Int32(3) * arr_words
    desc_w_base = desc_base_words + cutlass.Int32(4) * arr_words

    SMEM = cutlass.AddressSpace.smem
    bars = make_bars(cfg)
    tmem_base_holder = cutlass.Array(cutlass.Int32, 1, space=SMEM, alignment=4)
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
        elems_per_stage=(cfg.b_t * cfg.b_t),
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
            bars.mb_state_k_acc_h_ready.init()
            bars.mb_u_acc_h_ready.init()
            bars.mb_state_input_h_cg1_ready.init()
            bars.mb_state_input_h_cg0_ready.init()
            bars.mb_y_input_h_ready.init()
            bars.mb_u_input_h_ready.init()
            for stage in cutlass.range_constexpr(cfg.smem_decay_stages):
                bars.mb_state_acc_h_cg0_done[stage].init()
                bars.mb_state_acc_h_cg1_done[stage].init()
            bars.mb_state_k_acc_m_ready.init()
            bars.mb_u_acc_m_ready.init()
            bars.mb_state_input_m_cg1_ready.init()
            bars.mb_state_input_m_cg0_ready.init()
            bars.mb_y_input_m_ready.init()
            bars.mb_u_input_m_ready.init()
            for stage in cutlass.range_constexpr(cfg.smem_decay_stages):
                bars.mb_state_acc_m_cg0_done[stage].init()
                bars.mb_state_acc_m_cg1_done[stage].init()
            for stage in cutlass.range_constexpr(cfg.smem_decay_stages):
                bars.mb_decay_tcgen05_done[stage].init()
                bars.mb_decay_register_mma_done[stage].init()
                bars.mb_k_restore_acc_done[stage].init()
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
    elif cutlass.const_expr(not cfg.single_wave) and warp_idx == cfg.register_mma_twin_warp_id:
        if elect_one:
            for stage in cutlass.range_constexpr(cfg.scheduler_stages):
                bars.mb_scheduler_ready[stage].init()
                bars.mb_scheduler_done[stage].init()
    nvvm.fence_mbarrier_init()
    nvvm.barrier_cta_sync(0, thread_count=cfg.threads_per_cta)

    if cutlass.const_expr(early_setup):
        wait_on_dependent_grids()
        launch_dependent_grids()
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
            sV_raw,
            sW_raw,
            desc_k_base,
            desc_v_base,
            desc_gate_base,
            desc_beta_base,
            desc_w_base,
            bars,
            k_ratio=k_ratio,
            v_ratio=v_ratio,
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
            cutlass.Int32(0),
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
            sIntermediate,
            sK_decay,
            sK_restore_trans,
            bars,
            rz,
        )
    elif warp_idx == cfg.register_mma_twin_warp_id:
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
            cutlass.Int32(1),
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
            sBeta_raw,
            sGate_exchange_raw,
            sGate_load_ptr,
            sK_raw,
            sK_decay_raw,
            sK_restore_raw,
            sSteepScan,
            sSteepLast,
            sSteepNorm,
            sSteepTile,
            sSteepCorr,
            mScheduler,
            tmem_base_holder,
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
            mState_out,
            mTransition,
            mState_init,
            mComposed,
            sV_raw,
            sW_raw,
            sGate_exchange_raw,
            sStateXfer_raw,
            bars,
            rz,
        )


@dataclass
class Gdn2SummaryCfg:
    """Kernel cfg: fixed BT=16 schedule constants; ``build_cfg`` stamps the derived TMEM column offsets and SMEM
    buffer cosizes.  Passed ``cfg``-first as a ``cutlass.Constexpr`` into every warp body."""

    io_dtype: Type[cutlass.Numeric]
    gate_dtype: Type[cutlass.Numeric]
    use_initial_state: bool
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
    state_table: bool = True
    has_composed: bool = False
    state_dtype: Type[cutlass.Numeric] = cutlass.Float32
    state_io_coalesced: bool = False
    publish_entry_extrema: bool = False
    tiles_per_head: int = 1
    d_m: int = 0
    single_wave: bool = False
    sequence_tensormap: bool = False
    implicit_piece_heads: int = 0
    scheduler_stages: int = CFG.SMEM_SCHEDULER_STAGES

    compute_group_0_warp_ids: tuple[int, ...] = CFG.COMPUTE_GROUP_0_WARP_IDS
    compute_group_1_warp_ids: tuple[int, ...] = CFG.COMPUTE_GROUP_1_WARP_IDS
    register_mma_warp_id: int = CFG.REGISTER_MMA_WARP_ID
    tcgen05_mma_warp_id: int = CFG.TCGEN05_MMA_WARP_ID
    tma_warp_id: int = CFG.TMA_WARP_ID
    register_mma_twin_warp_id: int = CFG.REGISTER_MMA_TWIN_WARP_ID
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
    smem_decay_stages: int = CFG.SMEM_DECAY_STAGES
    smem_intermediate_stages: int = CFG.SMEM_INTERMEDIATE_STAGES
    qk_scale_ready_stages: int = CFG.QK_SCALE_READY_STAGES

    # ---- TMEM column offsets of the two chains ---------------------------------------
    tmem_state_acc_h_offset: int = 0
    tmem_state_input_h_offset: int = 0
    tmem_state_k_acc_h_offset: int = 0
    tmem_u_acc_h_offset: int = 0
    tmem_y_input_h_offset: int = 0
    tmem_u_input_h_offset: int = 0
    tmem_state_acc_m_offset: int = 0
    tmem_state_input_m_offset: int = 0
    tmem_state_k_acc_m_offset: int = 0
    tmem_u_acc_m_offset: int = 0
    tmem_y_input_m_offset: int = 0
    tmem_u_input_m_offset: int = 0

    # ---- SMEM buffer cosizes ---------------------------------------------------------
    k_cosize: int = 0
    v_cosize: int = 0
    w_cosize: int = 0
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
    tma_w_bytes: int = 0
    tma_beta_bytes: int = 0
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
    gate_dtype: Type[cutlass.Numeric],
    *,
    use_initial_state: bool,
    l2norm: bool,
    safe_gate: bool,
    gate_scale_log2: float,
    beta_sigmoid: bool,
    allow_neg_eigval: bool,
    beta_guard: bool,
    max_active_clusters: int,
    d_k: int,
    d_v: int,
    log_gate: bool = True,
    state_table: bool | None = None,
    has_composed: bool = False,
    tiles_per_head: int = 1,
    single_wave: bool = False,
) -> Gdn2SummaryCfg:
    """Build the per-compile ``Gdn2SummaryCfg`` (io_dtype in {Float16, BFloat16}); fills the derived TMEM column offsets and SMEM cosizes."""
    cfg = Gdn2SummaryCfg(
        io_dtype=io_dtype,
        gate_dtype=gate_dtype,
        use_initial_state=use_initial_state,
        state_table=use_initial_state if state_table is None else bool(state_table),
        has_composed=bool(has_composed),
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
        d_m=d_v if tiles_per_head > 1 and d_k == tiles_per_head * d_v else d_k,
        single_wave=bool(single_wave),
    )
    if cfg.d_k not in STATE_DIMS or cfg.d_v not in STATE_DIMS:
        raise ValueError(f"the fused GDN-2 summary serves DK, DV in {STATE_DIMS}, got DK={cfg.d_k} DV={cfg.d_v}")
    cfg.smem_raw_bar_stages = cfg.smem_raw_stages + (cfg.smem_raw_stages % 2)
    cfg.state_io_coalesced = bool(d_k % 32 == 0)
    cfg.threads_per_cta = 16 * cfg.threads_per_warp
    cfg.cg0_threads_per_group = cfg.cg0_warps_per_group * cfg.threads_per_warp
    cfg.tmem_user_threads = (1 + len(cfg.compute_group_1_warp_ids) + len(cfg.compute_group_0_warp_ids)) * cfg.threads_per_warp
    if cfg.cg0_warps_per_group != len(cfg.compute_group_1_warp_ids):
        raise ValueError("the state halves are packed by one CG0 group and by CG1: their warp counts must match")

    cfg.tmem_state_acc_h_offset = 0
    cfg.tmem_state_input_h_offset = cfg.tmem_state_acc_h_offset + cfg.d_k
    cfg.tmem_state_k_acc_h_offset = cfg.tmem_state_input_h_offset + cfg.d_k // 2
    cfg.tmem_u_acc_h_offset = cfg.tmem_state_k_acc_h_offset + cfg.b_t
    cfg.tmem_y_input_h_offset = cfg.tmem_u_acc_h_offset + cfg.b_t
    cfg.tmem_u_input_h_offset = cfg.tmem_y_input_h_offset + cfg.b_t // 2
    cfg.tmem_state_acc_m_offset = cfg.tmem_u_input_h_offset + cfg.b_t // 2
    cfg.tmem_state_input_m_offset = cfg.tmem_state_acc_m_offset + cfg.d_k
    cfg.tmem_state_k_acc_m_offset = cfg.tmem_state_input_m_offset + cfg.d_k // 2
    cfg.tmem_u_acc_m_offset = cfg.tmem_state_k_acc_m_offset + cfg.b_t
    cfg.tmem_y_input_m_offset = cfg.tmem_u_acc_m_offset + cfg.b_t
    cfg.tmem_u_input_m_offset = cfg.tmem_y_input_m_offset + cfg.b_t // 2
    if cfg.tmem_u_input_m_offset + cfg.b_t // 2 > 512:
        raise ValueError(f"TMEM layout exceeds 512 columns: {cfg.tmem_u_input_m_offset + cfg.b_t // 2}")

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
    cfg.k_restore_cosize = cfg.smem_decay_stages * cfg.d_k * cfg.b_t
    cfg.intermediate_cosize = cfg.smem_intermediate_stages * cfg.b_t * cfg.b_t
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


TENSORMAP_DESC_ARRAYS = 5  # per-batch runtime TMA descriptors: K, V, Gate, Beta, W


# ---------------------------------------------------------------------------


@functools.cache
def get_compiled_cache(
    io_dtype_str: str,
    state_dtype_str: str,
    transition_dtype_str: str,
    gate_dtype_str: str,
    a_log_dtype_str: str,
    dt_bias_dtype_str: str,
    cu_dtype_str: str,
    beta_dtype_str: str,
    w_dtype_str: str,
    device: int,
    num_sm: int,
    DK: int,
    DV: int,
    use_initial_state: bool,
    l2norm: bool,
    safe_gate: bool,
    gate_lower_bound: float,
    beta_sigmoid: bool,
    allow_neg_eigval: bool,
    beta_guard: bool,
    run_order: bool,
    log_gate: bool = True,
    has_composed: bool = False,
    state_table: bool = False,
    tiles_per_head: int = 1,
    has_item_limit: bool = False,
):
    """Return a mutable dict that lazily stores the compiled kernel."""
    return {}


def compile(
    io_dtype,
    gate_dtype,
    use_initial_state: bool,
    l2norm: bool,
    safe_gate: bool,
    gate_scale_log2: float,
    beta_sigmoid: bool,
    allow_neg_eigval: bool,
    beta_guard: bool,
    *,
    d_k: int,
    d_v: int,
    num_sm: int,
    k_cute,
    v_cute,
    gate_cute,
    a_log_cute,
    dt_bias_cute,
    beta_cute,
    w_cute,
    cu_seqlens_cute,
    state_in_cute,
    composed_cute=None,
    state_out_cute,
    transition_cute,
    work_items_cute,
    work_count_cute,
    scheduler_counter_cute,
    tensormap_workspace_cute,
    stream,
    log_gate: bool = True,
    state_table=None,
    has_composed=False,
    tiles_per_head: int = 1,
):
    """JIT-compile the fused GDN-2 summary kernel for one static config."""
    cfg = build_cfg(
        io_dtype,
        gate_dtype,
        use_initial_state=use_initial_state,
        state_table=state_table,
        has_composed=has_composed,
        l2norm=l2norm,
        safe_gate=safe_gate,
        log_gate=log_gate,
        gate_scale_log2=gate_scale_log2,
        beta_sigmoid=beta_sigmoid,
        allow_neg_eigval=allow_neg_eigval,
        beta_guard=beta_guard,
        max_active_clusters=num_sm,
        d_k=d_k,
        d_v=d_v,
        tiles_per_head=tiles_per_head,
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
        w_cute,
        cu_seqlens_cute,
        state_in_cute,
        composed_cute,
        state_out_cute,
        transition_cute,
        work_items_cute,
        work_count_cute,
        scheduler_counter_cute,
        tensormap_workspace_cute,
        stream,
        options="--enable-tvm-ffi --opt-level 2",
    )


def chunk_gdn2_summary(
    k,
    v,
    gate,
    beta,
    w,
    cu_seqlens,
    initial_state,
    output_state,
    output_transition,
    use_qk_l2norm_in_kernel: bool = False,
    safe_gate: bool = False,
    log_gate: bool = True,
    gate_lower_bound: float = DEFAULT_GATE_LOWER_BOUND,
    a_log=None,
    dt_bias=None,
    use_beta_sigmoid: bool = False,
    allow_neg_eigval: bool = False,
    beta_guard: bool = False,
    work_items=None,
    work_count=None,
    scheduler_counter=None,
    scheduler_all=None,
    order_in_prologue: bool = False,
    *,
    tensormap_workspace,
    device: int,
    num_sm: int,
    stream,
    own_prologue: bool = True,
    composed=None,
    tiles_per_head: int = 1,
    item_limit_word=None,
) -> None:
    """BT=16 fused GDN-2 state summary: one launch writes ``output_state`` (H) and ``output_transition`` (stored domain
    ``M_buf = M^T``, ``X_final = X_init @ M_buf + X_H``) of every work item; an empty sequence passes ``initial_state`` (or zero) through
    as H and writes M = I.  Tensors share one device with a stride-1 innermost dim; outer strides are free.  safe_gate: gate =
    ``lower_bound * sigmoid(exp(a_log) * (gate + dt_bias))``; use_beta_sigmoid: ``beta`` holds logits; beta_guard: guarded effective beta
    (``common/beta_guard.py``); work_items / work_count: REQUIRED split-K table, an item seeds when ``compute_start == 0`` and stores when
    ``write_end == batch_num_chunks``; scheduler_counter: zeroed ``[ticket, done]`` scratch of the work-stealing scheduler (REQUIRED);
    scheduler_all: the ring the prologue zeroes under order_in_prologue;
    tensormap_workspace: ``tensormap_workspace_bytes(this module, num_seqs)`` bytes.
    """
    k.shape[1]
    HO = gate.shape[1]
    DK = k.shape[2]
    v.shape[1]
    DV = v.shape[2]
    if output_state is None or output_transition is None:
        raise ValueError("the fused summary writes both output_state (H) and output_transition (M)")
    if tuple(output_transition.shape) != (cu_seqlens.shape[0] - 1, HO, DK, DK):
        raise ValueError(f"output_transition must be (num_seqs, HO, DK, DK), got {tuple(output_transition.shape)}")
    if tuple(beta.shape) != (k.shape[0], HO, DK) or beta.dtype != k.dtype:
        raise ValueError(f"beta must be (total_tokens, HO, DK) in the io dtype, got {tuple(beta.shape)} {beta.dtype}")
    if tuple(w.shape) != (v.shape[0], HO, DV) or w.dtype != v.dtype:
        raise ValueError(f"w must be (total_tokens, HO, DV) in the io dtype, got {tuple(w.shape)} {w.dtype}")
    if work_items is None or work_count is None or scheduler_counter is None:
        raise ValueError("work_items, work_count and scheduler_counter are required")
    state_table = initial_state is not None
    has_composed = composed is not None
    use_initial_state = state_table or has_composed
    run_order = order_in_prologue
    if run_order and scheduler_all is None:
        raise ValueError("order in the prologue requires scheduler_all (the prologue zeroes the scheduler rings)")

    gate_scale_log2 = gate_lower_bound * LOG2_E

    if not safe_gate:
        a_log = None
        dt_bias = None
    cu_stream = cuda_driver.CUstream(int(stream))

    cache = get_compiled_cache(
        str(k.dtype),
        str(output_state.dtype),
        str(output_transition.dtype),
        str(gate.dtype),
        str(a_log.dtype) if a_log is not None else "none",
        str(dt_bias.dtype) if dt_bias is not None else "none",
        str(cu_seqlens.dtype),
        str(beta.dtype),
        str(w.dtype),
        device,
        num_sm,
        DK,
        DV,
        use_initial_state,
        use_qk_l2norm_in_kernel,
        safe_gate,
        gate_lower_bound,
        use_beta_sigmoid,
        allow_neg_eigval,
        beta_guard,
        run_order,
        log_gate=log_gate,
        has_composed=has_composed,
        state_table=state_table,
        tiles_per_head=tiles_per_head,
        has_item_limit=item_limit_word is not None,
    )

    if "compiled" not in cache:
        io_dtype = get_dtype(k.dtype)
        gate_dtype = get_dtype(gate.dtype)
        k_cute = from_dlpack(k, assumed_align=16).mark_layout_dynamic(leading_dim=2)
        v_cute = from_dlpack(v, assumed_align=16).mark_layout_dynamic(leading_dim=2)
        gate_cute = from_dlpack(gate, assumed_align=16).mark_layout_dynamic(leading_dim=2)
        a_log_cute = from_dlpack(a_log, assumed_align=4).mark_layout_dynamic() if a_log is not None else None
        dt_bias_cute = from_dlpack(dt_bias, assumed_align=16).mark_layout_dynamic(leading_dim=len(dt_bias.shape) - 1) if dt_bias is not None else None
        beta_cute = from_dlpack(beta, assumed_align=16).mark_layout_dynamic(leading_dim=2)
        w_cute = from_dlpack(w, assumed_align=16).mark_layout_dynamic(leading_dim=2)
        cu_seqlens_cute = from_dlpack(cu_seqlens, assumed_align=8 if str(cu_seqlens.dtype).endswith("int64") else 4).mark_layout_dynamic()

        state_in_cute = None
        if state_table:
            state_in_cute = from_dlpack(initial_state, assumed_align=16).mark_layout_dynamic(leading_dim=3)
        composed_cute = from_dlpack(composed, assumed_align=16).mark_layout_dynamic(leading_dim=3) if has_composed else None
        state_out_cute = from_dlpack(output_state, assumed_align=16).mark_layout_dynamic(leading_dim=3)
        transition_cute = from_dlpack(output_transition, assumed_align=16).mark_layout_dynamic(leading_dim=3)

        work_items_cute = from_dlpack(work_items, assumed_align=16)
        work_items_cute.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1), divisibility=1)
        work_count_cute = from_dlpack(work_count, assumed_align=4).mark_layout_dynamic()

        scheduler_counter_cute = from_dlpack(scheduler_counter, assumed_align=4).mark_layout_dynamic()

        tensormap_workspace_cute = from_dlpack(tensormap_workspace, assumed_align=128).mark_layout_dynamic()

        cache["compiled"] = compile(
            io_dtype,
            gate_dtype,
            use_initial_state,
            use_qk_l2norm_in_kernel,
            safe_gate,
            gate_scale_log2,
            use_beta_sigmoid,
            allow_neg_eigval,
            beta_guard,
            d_k=DK,
            d_v=DV // tiles_per_head,
            num_sm=num_sm,
            tiles_per_head=tiles_per_head,
            k_cute=k_cute,
            v_cute=v_cute,
            gate_cute=gate_cute,
            a_log_cute=a_log_cute,
            dt_bias_cute=dt_bias_cute,
            beta_cute=beta_cute,
            w_cute=w_cute,
            cu_seqlens_cute=cu_seqlens_cute,
            state_in_cute=state_in_cute,
            composed_cute=composed_cute,
            state_table=state_table,
            has_composed=has_composed,
            state_out_cute=state_out_cute,
            transition_cute=transition_cute,
            work_items_cute=work_items_cute,
            work_count_cute=work_count_cute,
            scheduler_counter_cute=scheduler_counter_cute,
            tensormap_workspace_cute=tensormap_workspace_cute,
            stream=cu_stream,
            log_gate=log_gate,
        )

    compiled = cache["compiled"]
    if own_prologue and "prologue" not in cache:
        io_dtype = get_dtype(k.dtype)
        k_placeholder = from_dlpack(k, assumed_align=16).mark_layout_dynamic(leading_dim=2)
        v_placeholder = from_dlpack(v, assumed_align=16).mark_layout_dynamic(leading_dim=2)
        gate_placeholder = from_dlpack(gate, assumed_align=16).mark_layout_dynamic(leading_dim=2)
        beta_placeholder = from_dlpack(beta, assumed_align=16).mark_layout_dynamic(leading_dim=2)
        w_placeholder = from_dlpack(w, assumed_align=16).mark_layout_dynamic(leading_dim=2)
        cu_placeholder = from_dlpack(cu_seqlens, assumed_align=8 if str(cu_seqlens.dtype).endswith("int64") else 4).mark_layout_dynamic()
        workspace_placeholder = from_dlpack(tensormap_workspace, assumed_align=128).mark_layout_dynamic()
        work_items_placeholder = from_dlpack(work_items, assumed_align=16)
        work_items_placeholder.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1), divisibility=1)
        work_count_placeholder = from_dlpack(work_count, assumed_align=4).mark_layout_dynamic()
        scheduler_placeholder = None
        if run_order:
            scheduler_placeholder = from_dlpack(scheduler_all, assumed_align=4).mark_layout_dynamic()
        cache["prologue"] = cute.compile(
            prologue,
            io_dtype,
            CFG.B_T,
            run_order,
            k_placeholder,
            v_placeholder,
            gate_placeholder,
            beta_placeholder,
            w_placeholder,
            cu_placeholder,
            work_count_placeholder,
            work_items_placeholder,
            scheduler_placeholder,
            workspace_placeholder,
            cu_stream,
            tiles_per_head,
            from_dlpack(item_limit_word, assumed_align=16).mark_layout_dynamic() if item_limit_word is not None else None,
            num_sm if item_limit_word is not None else 0,
            options="--enable-tvm-ffi --opt-level 2",
        )
    if own_prologue:
        cache["prologue"](
            k,
            v,
            gate,
            beta,
            w,
            cu_seqlens,
            work_count,
            work_items,
            scheduler_all if run_order else None,
            tensormap_workspace,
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
        w,
        cu_seqlens,
        initial_state if state_table else None,
        composed if has_composed else None,
        output_state,
        output_transition,
        work_items,
        work_count,
        scheduler_counter,
        tensormap_workspace,
        cu_stream,
    )
    return cache


def run_summary(
    cache,
    k,
    v,
    gate,
    a_log,
    dt_bias,
    beta,
    w,
    cu_seqlens,
    initial_state,
    output_state,
    output_transition,
    work_items,
    work_count,
    scheduler_counter,
    scheduler_all,
    tensormap_workspace,
    stream,
    own_prologue=True,
    composed=None,
    item_limit_word=None,
) -> None:
    """Replay the compiled plan: the prologue launch, then the main launch.  The plan validated the contract at build, so
    nothing here raises."""
    cu_stream = cuda_driver.CUstream(int(stream))
    if own_prologue:
        cache["prologue"](
            k,
            v,
            gate,
            beta,
            w,
            cu_seqlens,
            work_count,
            work_items,
            scheduler_all,
            tensormap_workspace,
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
        w,
        cu_seqlens,
        initial_state,
        composed,
        output_state,
        output_transition,
        work_items,
        work_count,
        scheduler_counter,
        tensormap_workspace,
        cu_stream,
    )


frost_gdn2_summary_prologue.set_name_prefix("cudnn", remove_cutlass_symbol=False)
frost_gdn2_summary.set_name_prefix("cudnn", remove_cutlass_symbol=False)
