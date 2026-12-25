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
Chunked Gated Delta Net (GDN) fused state-summary kernel for SM100 / SM103 / SM107 (Cutlass primitives): the recompute's state
pipeline run twice per chunk on one K / Gate stream, chain H (the state from zero or initial_state, consuming V) and
chain M (the identity seed with V = 0, the piece transition), one persistent CTA per (work item, head).

Algorithm overview (per chunk c, tokens [cC, (c+1)C), for each chain X in {H, M}):
  Inputs : K[BT,DK], V[BT,DV] (chain H only), Gate[BT] (scalar gate), T_inv[BT,BT] (the chunk factor tile of
           gdn_tinv_f16.py, Beta folded in)
  State  : S_X[DK,DV]  (recurrent state, held in TMEM; H seeded from zero / initial_state, M from the identity)

  Preprocessing (gate warp):
    cumsumlog[t]     = sum_{l=0}^{t} log(Gate_l)              cumulative log of gates
    cumprod[t]       = exp(cumsumlog[t])                       cumulative product of gates

  K*state GEMM   : KS_X[BT,DV] = K  @ S_X        (key applied to state)
  U GEMM         : U_X[BT,DV]  = T_inv @ Y_X     (corrected value vectors), Y_H = V - KS_H, Y_M = 0 - KS_M
  KV update GEMM : S_upd_X[DK,DV] = K^T @ (decay .* U_X)  (state update, BT contraction)

  Epilogue:
    S_X       = cumprod[BT-1] * S_X + S_upd_X          (update state in TMEM)
    output_state = S_H, output_transition = S_M        (stored domain M_buf = M^T; X_final = X_init @ M_buf + X_H)

Work-item contract as the recompute: chunks [compute_start, write_end), seed at compute_start == 0, store at
write_end == batch_num_chunks; empty items pass initial_state (or zero) and the identity through.

SMEM layout (stage counts live in gdn_summary_config.py; sizes at DK = DV = 128):
  Buffer                       Size (B)  Stages
  K                               16384       3
  V                               16384       3
  T_inv                            8192       3
  cumsumlog / cumprod               256       3
  scheduler ticket ring               4       2    <-- next-tile publish ring
  state scratch (per chain warp)   2048       1    <-- fp32 states: the coalesced state I/O of common/state_io.py

TMEM layout (512 columns):
  Buffer                  Cols
  state H                 128     <-- DKxDV fp32
  state M                 128
  state input H            64     <-- fp16 state staging (K*state A operand)
  state input M            64
  acc H                    64     <-- KS then U of chain H
  acc M                    64     <-- KS then U of chain M

Warp assignments (12 warps = 384 threads):
  warps 0-3     : chain M epilogues - state stage/rescale, Y = 0 - K*state, U epilogue, transition store
  warps 4-7     : chain H epilogues - state stage/rescale, Y = V - K*state, U epilogue, state store
  warp  8       : Gate loads
  warp  9       : TMA load warp  - loads K, V and the chunk-factor tiles
  warp  10      : MMA warp       - both chains' K*state/U/KV per chunk; TMEM lifecycle
  warp  11      : register pool  - setmaxnreg.dec only; its share feeds the chain groups
"""

import functools
from dataclasses import dataclass
from typing import NamedTuple, Optional, Type, Tuple

import cuda.bindings.driver as cuda
from cudnn.frost.tile_dsl.consume import consume_then_arrive, release_zero

import cutlass
import cutlass.cute as cute
import cutlass.experimental.primitives as nvvm
import cutlass.experimental.cuda.tensor_map as tma
from cutlass.cute.arch.nvvm_wrappers import inline_ptx
from cutlass.cute.runtime import from_dlpack

from ..common.thd import (
    emit_checkpoint_seq_descs,
    emit_family_descs,
    emit_seq_descs,
    emit_tile_seq_descs,
    expanded_view,
    tma_load_family,
    TENSOR_MAP_QWORDS,
)
from ..common.split_k import (
    ORDER_CAPACITY,
    ORDER_ELEMENTS,
    ORDER_THREADS,
    WORK_ITEM_DSTATE_DST,
    WORK_ITEM_FINAL_DST,
    decode_head,
    decode_work_item,
    order_body,
)
from ..common.state_io import (
    STATE_XFER_COLS,
    STATE_XFER_PIECES,
    STATE_XFER_PIECE_BYTES,
    STATE_XFER_ROWS,
    coalesced_state_from_tmem,
    coalesced_state_loads,
    coalesced_state_to_tmem,
    state_scratch_maps,
)
from ..common.tail import gate_body
from ..common.piece_chain import ANCHOR_HI, fp32_row_address
from ..common.host import get_dtype, family_slots
from ..common.residual import gdn_residual_operand

RCP_LN2 = 1.4426950408889634  # 1/ln(2): natural-log gates -> the kernel's log2 domain
from cudnn.frost.tile_dsl.barrier import (
    MBarrier,
    Producer,
    PipelineState,
    advance,
    wait_on_dependent_grids,
)
from cudnn.frost.tile_dsl.handles import MmaDesc, SmemTile, tma_slice_runtime_desc
from cudnn.frost.tile_dsl.mma import mma_ts
from cudnn.frost.tile_dsl.pointwise import fadd2, fmul2, fp32_to_fp16, opaque_f32_zero, opaque_i32_zero, softplus2, sub_f16x2
from cudnn.frost.tile_dsl.swizzle import swizzle_xor_128b
from cudnn.frost.tile_dsl.tma import ld_global_v4, st_global_v4, tma_load_tile, tma_tensormap_acquire
from .gdn_summary_config import CFG
from .gdn_tinv_f16 import tinv_rows
from cudnn.frost.pdl import graph_pdl_default

USE_PDL = graph_pdl_default()
STATE_DIMS = (64, 128)


class GdnSummaryBars(NamedTuple):
    """Every inter-warp handoff as an ``MBarrier`` over its ring."""

    mb_k_ready: MBarrier
    mb_k_done: MBarrier
    mb_v_ready: MBarrier
    mb_v_done: MBarrier
    mb_tinv_ready: MBarrier
    mb_tinv_done: MBarrier

    mb_gate_ready: MBarrier
    mb_gate_done: MBarrier

    mb_state_input_h_ready: MBarrier
    mb_k_state_acc_h_ready: MBarrier
    mb_y_input_h_ready: MBarrier
    mb_u_acc_h_ready: MBarrier
    mb_decay_u_input_h_ready: MBarrier
    mb_state_acc_h_ready: MBarrier
    mb_state_input_m_ready: MBarrier
    mb_k_state_acc_m_ready: MBarrier
    mb_y_input_m_ready: MBarrier
    mb_u_acc_m_ready: MBarrier
    mb_decay_u_input_m_ready: MBarrier
    mb_state_acc_m_ready: MBarrier

    mb_tmem_done: MBarrier
    mb_scheduler_ready: MBarrier
    mb_scheduler_done: MBarrier


def make_bars(cfg) -> GdnSummaryBars:
    """GdnSummaryBars factory."""
    ONE_LANE = 1
    MMA_ARRIVERS = len([cfg.tcgen05_mma_warp_id])
    GATE_WARP = cfg.threads_per_warp * len([cfg.load_gate_warp_id])
    CHAIN_THREADS = cfg.threads_per_warp * len(cfg.chain_h_warp_ids)
    BOTH_CHAINS = cfg.threads_per_warp * (len(cfg.chain_h_warp_ids) + len(cfg.chain_m_warp_ids))
    CONSUMER_WARPS = len(cfg.chain_h_warp_ids) + len(cfg.chain_m_warp_ids) + len([cfg.load_gate_warp_id, cfg.tcgen05_mma_warp_id])

    def alloc(n):
        return cutlass.Array(cutlass.Int64, n, space=cutlass.AddressSpace.smem, alignment=16)

    return GdnSummaryBars(
        mb_k_ready=MBarrier(alloc(cfg.smem_k_stages), try_wait=True, stages=cfg.smem_k_stages, init_count=ONE_LANE, producer=Producer.TMA_LOAD),
        mb_k_done=MBarrier(alloc(cfg.smem_k_stages), try_wait=True, stages=cfg.smem_k_stages, init_count=MMA_ARRIVERS, producer=Producer.MMA_COMMIT),
        mb_v_ready=MBarrier(alloc(cfg.smem_v_stages), try_wait=True, stages=cfg.smem_v_stages, init_count=ONE_LANE, producer=Producer.TMA_LOAD),
        mb_v_done=MBarrier(alloc(cfg.smem_v_stages), try_wait=True, stages=cfg.smem_v_stages, init_count=CHAIN_THREADS, producer=Producer.THREAD),
        mb_tinv_ready=MBarrier(alloc(cfg.smem_t_inv_stages), try_wait=True, stages=cfg.smem_t_inv_stages, init_count=ONE_LANE, producer=Producer.TMA_LOAD),
        mb_tinv_done=MBarrier(alloc(cfg.smem_t_inv_stages), try_wait=True, stages=cfg.smem_t_inv_stages, init_count=MMA_ARRIVERS, producer=Producer.MMA_COMMIT),
        mb_gate_ready=MBarrier(alloc(cfg.smem_gate_stages), try_wait=True, stages=cfg.smem_gate_stages, init_count=GATE_WARP, producer=Producer.THREAD),
        mb_gate_done=MBarrier(alloc(cfg.smem_gate_stages), try_wait=True, stages=cfg.smem_gate_stages, init_count=BOTH_CHAINS, producer=Producer.THREAD),
        mb_state_input_h_ready=MBarrier(
            alloc(cfg.tmem_state_input_stages), try_wait=True, stages=cfg.tmem_state_input_stages, init_count=CHAIN_THREADS, producer=Producer.THREAD
        ),
        mb_k_state_acc_h_ready=MBarrier(alloc(1), try_wait=True, stages=1, init_count=MMA_ARRIVERS, producer=Producer.MMA_COMMIT),
        mb_y_input_h_ready=MBarrier(alloc(1), try_wait=True, stages=1, init_count=CHAIN_THREADS, producer=Producer.THREAD),
        mb_u_acc_h_ready=MBarrier(alloc(1), try_wait=True, stages=1, init_count=MMA_ARRIVERS, producer=Producer.MMA_COMMIT),
        mb_decay_u_input_h_ready=MBarrier(alloc(1), try_wait=True, stages=1, init_count=CHAIN_THREADS, producer=Producer.THREAD),
        mb_state_acc_h_ready=MBarrier(
            alloc(cfg.tmem_state_acc_stages), try_wait=True, stages=cfg.tmem_state_acc_stages, init_count=MMA_ARRIVERS, producer=Producer.MMA_COMMIT
        ),
        mb_state_input_m_ready=MBarrier(
            alloc(cfg.tmem_state_input_stages), try_wait=True, stages=cfg.tmem_state_input_stages, init_count=CHAIN_THREADS, producer=Producer.THREAD
        ),
        mb_k_state_acc_m_ready=MBarrier(alloc(1), try_wait=True, stages=1, init_count=MMA_ARRIVERS, producer=Producer.MMA_COMMIT),
        mb_y_input_m_ready=MBarrier(alloc(1), try_wait=True, stages=1, init_count=CHAIN_THREADS, producer=Producer.THREAD),
        mb_u_acc_m_ready=MBarrier(alloc(1), try_wait=True, stages=1, init_count=MMA_ARRIVERS, producer=Producer.MMA_COMMIT),
        mb_decay_u_input_m_ready=MBarrier(alloc(1), try_wait=True, stages=1, init_count=CHAIN_THREADS, producer=Producer.THREAD),
        mb_state_acc_m_ready=MBarrier(
            alloc(cfg.tmem_state_acc_stages), try_wait=True, stages=cfg.tmem_state_acc_stages, init_count=MMA_ARRIVERS, producer=Producer.MMA_COMMIT
        ),
        mb_tmem_done=MBarrier(alloc(1), try_wait=True, stages=1, init_count=BOTH_CHAINS, producer=Producer.THREAD),
        mb_scheduler_ready=MBarrier(alloc(cfg.scheduler_stages), try_wait=True, stages=cfg.scheduler_stages, init_count=1, producer=Producer.THREAD),
        mb_scheduler_done=MBarrier(
            alloc(cfg.scheduler_stages), try_wait=True, stages=cfg.scheduler_stages, init_count=CONSUMER_WARPS * cfg.threads_per_warp, producer=Producer.THREAD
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
def decode_item(cfg, tile_idx, mWorkItems, phase):
    """``decode_work_item`` for this launch.  Under ``cfg.slot_carry`` the summary runs as two launches, the slots that are
    not their sequence's last (``phase`` 0) and then the last ones, which store to the long regions the first launch's
    seeds are read from; an item of the other launch runs no chunk."""
    item = decode_work_item(cfg, tile_idx, mWorkItems)
    if cutlass.const_expr(cfg.slot_carry):
        batch_idx, head_idx, batch_start, batch_end, batch_seqlen, batch_num_chunks, write_start, write_end, compute_start, compute_end = item
        mine = (mWorkItems[tile_idx, WORK_ITEM_FINAL_DST] < cutlass.Int32(0)) == (phase != cutlass.Int32(0))
        write_end = write_end if mine else compute_start
        item = (batch_idx, head_idx, batch_start, batch_end, batch_seqlen, batch_num_chunks, write_start, write_end, compute_start, compute_end)
    return item


@cute.jit
def gate_warp(
    cfg,
    total_tiles,
    bidx,
    num_ctas,
    cu_seqlens,
    mWorkItems,
    tidx,
    mGate,
    mA_log,
    mDt_bias,
    sCumsumlog,
    sCumprod,
    sScheduler,
    bars,
    rz,
    launch_phase=0,
):
    """Gate producer (warp 8): persistent scheduler loop + the cumsum/cumprod
    chunk loads (the recompute's gate path; beta is folded into the chunk factor)."""

    nvvm.setmaxregister(cfg.num_regs_other, nvvm.SetMaxRegisterAction.DECREASE)
    elect_one = nvvm.elect_sync()

    gate_index = PipelineState.start(phase=1)
    scheduler_state = PipelineState.start(phase=0)

    lane_idx = tidx % cfg.threads_per_warp

    if cutlass.const_expr(cfg.safe_gate and mA_log is None):
        a = opaque_f32_zero() - cutlass.Float32(RCP_LN2)
    else:
        a = cutlass.Float32(0.0)
    bias = cutlass.Float32(0.0)
    tile_idx = cutlass.Int32(bidx)
    while tile_idx < total_tiles:
        batch_idx, head_idx, batch_start, batch_end, batch_seqlen, batch_num_chunks, write_start, write_end, compute_start, compute_end = decode_item(
            cfg, tile_idx, mWorkItems, launch_phase
        )
        head_o, v_offset = decode_head(cfg, head_idx)
        n_local = write_end - compute_start
        if cutlass.const_expr(cfg.safe_gate and mA_log is not None):
            if n_local > 0:
                a = -cute.math.exp2(mA_log[head_o].to(cutlass.Float32) * cutlass.Float32(RCP_LN2), fastmath=True) * cutlass.Float32(RCP_LN2)
        if cutlass.const_expr(cfg.safe_gate and mDt_bias is not None):
            if n_local > 0:
                bias = mDt_bias[head_o].to(cutlass.Float32)
        if n_local > 0:
            for local_idx in cutlass.range(n_local):
                # ---- Gate load: GMEM -> SMEM (OOB neutral: 1.0 -> log2 = 0.0) --------
                chunk_idx = compute_start + local_idx
                n_cols = cfg.b_t // cfg.threads_per_warp
                chunk_offset = batch_start + chunk_idx * cfg.b_t
                gGateSeq = mGate[None, head_o]

                gate_idx = gate_index.idx
                gate_phase = gate_index.phase
                gate_index = advance(gate_index, cfg.smem_gate_stages)

                oob_neutral = cutlass.Float32(0.0) if cutlass.const_expr(cfg.log_gate) else cutlass.Float32(1.0)
                toks = [chunk_offset + lane_idx + col * cfg.threads_per_warp for col in range(n_cols)]
                pos_valid = [tok < batch_end for tok in toks]
                if cutlass.const_expr(cfg.expand_num > 1):
                    gate_rows = [tok // cutlass.Int32(cfg.expand_num) for tok in toks]
                    gate_valid = [valid and (tok - row * cutlass.Int32(cfg.expand_num) == 0) for tok, row, valid in zip(toks, gate_rows, pos_valid)]
                    gate_row_end = batch_end // cutlass.Int32(cfg.expand_num)
                    gate_vals = [
                        gGateSeq[cutlass.min(row, gate_row_end - 1)].to(cutlass.Float32) if valid else oob_neutral for row, valid in zip(gate_rows, gate_valid)
                    ]
                else:
                    gate_valid = pos_valid
                    gate_vals = [gGateSeq[cutlass.min(tok, batch_end - 1)].to(cutlass.Float32) if valid else oob_neutral for tok, valid in zip(toks, pos_valid)]

                if cutlass.const_expr(cfg.safe_gate):
                    for col in cutlass.range_constexpr(0, n_cols, 2):
                        biased_lo, biased_hi = fadd2(gate_vals[col], gate_vals[col + 1], bias, bias)
                        sp_lo, sp_hi = softplus2(biased_lo, biased_hi)
                        contrib_lo, contrib_hi = fmul2(sp_lo, sp_hi, a, a)
                        gate_vals[col] = contrib_lo if gate_valid[col] else cutlass.Float32(0.0)
                        gate_vals[col + 1] = contrib_hi if gate_valid[col + 1] else cutlass.Float32(0.0)
                elif cutlass.const_expr(cfg.log_gate):
                    rcp_ln2 = opaque_f32_zero() + cutlass.Float32(RCP_LN2)
                    for col in cutlass.range_constexpr(0, n_cols, 2):
                        gate_vals[col], gate_vals[col + 1] = fmul2(gate_vals[col], gate_vals[col + 1], rcp_ln2, rcp_ln2)
                else:
                    floor = cutlass.Float32(1e-10)
                    for col in cutlass.range_constexpr(0, n_cols, 2):
                        shifted_lo, shifted_hi = fadd2(gate_vals[col], gate_vals[col + 1], floor, floor)
                        gate_vals[col] = cute.math.log2(shifted_lo, fastmath=True)
                        gate_vals[col + 1] = cute.math.log2(shifted_hi, fastmath=True)
                for offset in [1, 2, 4, 8, 16]:
                    for col in cutlass.range_constexpr(n_cols):
                        n = nvvm.shfl_sync(0xFFFFFFFF, gate_vals[col], offset, 0, kind=nvvm.Shfl.UP)
                        if lane_idx >= offset:
                            gate_vals[col] = gate_vals[col] + n
                for col in cutlass.range_constexpr(1, n_cols):
                    last_v = nvvm.shfl_sync(
                        0xFFFFFFFF,
                        gate_vals[col - 1],
                        cfg.threads_per_warp - 1,
                        cfg.threads_per_warp - 1,
                        kind=nvvm.Shfl.IDX,
                    )
                    gate_vals[col] += last_v

                bars.mb_gate_done[gate_idx].wait(gate_phase)
                for col in cutlass.range_constexpr(n_cols):
                    pos = lane_idx + col * cfg.threads_per_warp
                    sCumsumlog[pos, 0, gate_idx] = gate_vals[col]
                    sCumprod[pos, 0, gate_idx] = cute.math.exp2(gate_vals[col], fastmath=True)

                bars.mb_gate_ready[gate_idx].arrive()
        tile_idx, scheduler_state = scheduler_next_tile(cfg, bars, sScheduler, scheduler_state, elect_one, rz)

    for _ in range(cfg.smem_gate_stages):
        bars.mb_gate_done[gate_index.idx].wait(gate_index.phase)
        gate_index = advance(gate_index, cfg.smem_gate_stages)


@cute.jit
def tcgen05_mma_warp(
    cfg,
    total_tiles,
    bidx,
    num_ctas,
    cu_seqlens,
    mWorkItems,
    tmem_base_slot,
    sK,
    sK_trans,
    sTinv,
    sScheduler,
    bars,
    rz,
    launch_phase=0,
):
    """MMA issuer role (warp 10): persistent scheduler loop issuing both chains'
    tcgen05 GEMMs, interleaved per chunk."""
    nvvm.setmaxregister(cfg.num_regs_other, nvvm.SetMaxRegisterAction.DECREASE)

    k_index = PipelineState.start(phase=0)
    tinv_index = PipelineState.start(phase=0)
    state_input_h = PipelineState.start(phase=0)
    state_input_m = PipelineState.start(phase=0)
    y_input_h = PipelineState.start(phase=0)
    y_input_m = PipelineState.start(phase=0)
    decay_u_input_h = PipelineState.start(phase=0)
    decay_u_input_m = PipelineState.start(phase=0)

    elect_one = nvvm.elect_sync()

    nvvm.tcgen05_alloc(tmem_base_slot, cutlass.Int32(512), group=nvvm.CTAGroup.CTA_1)
    nvvm.barrier_cta_sync(cfg.tmem_lifecycle_barrier_id, thread_count=cfg.tmem_user_threads)

    # ---- chunk-invariant GEMM descriptors (rows = DV for chain H, d_m for chain M) ----
    bytes_per_element = cfg.io_dtype.width // 8
    instruction_descriptor_k_state_h = nvvm.Tcgen05InstrDesc.build(
        c_dtype=cutlass.Float32, a_dtype=cfg.io_dtype, b_dtype=cfg.io_dtype, n_dim=cfg.b_t, m_dim=cfg.d_v
    )
    instruction_descriptor_k_state_m = nvvm.Tcgen05InstrDesc.build(
        c_dtype=cutlass.Float32, a_dtype=cfg.io_dtype, b_dtype=cfg.io_dtype, n_dim=cfg.b_t, m_dim=cfg.d_m
    )
    bmm_state_k_desc_h = MmaDesc(
        M=cfg.d_v,
        N=cfg.b_t,
        K=cfg.d_k,
        bpe_a=bytes_per_element,
        bpe_b=bytes_per_element,
        tile_k_hw=16,
        btranspose=False,
        atranspose=False,
        cta_group=1,
        idesc=instruction_descriptor_k_state_h,
        kind=nvvm.Tcgen05MMAKind.F16,
    )
    bmm_state_k_desc_m = MmaDesc(
        M=cfg.d_m,
        N=cfg.b_t,
        K=cfg.d_k,
        bpe_a=bytes_per_element,
        bpe_b=bytes_per_element,
        tile_k_hw=16,
        btranspose=False,
        atranspose=False,
        cta_group=1,
        idesc=instruction_descriptor_k_state_m,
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
        atranspose=False,
        cta_group=1,
        idesc=instruction_descriptor_k_state_h,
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
        atranspose=False,
        cta_group=1,
        idesc=instruction_descriptor_k_state_m,
        kind=nvvm.Tcgen05MMAKind.F16,
    )
    instruction_descriptor_kv_h = nvvm.Tcgen05InstrDesc.build(
        c_dtype=cutlass.Float32, a_dtype=cfg.io_dtype, b_dtype=cfg.io_dtype, n_dim=cfg.d_k, m_dim=cfg.d_v, b_major=1
    )
    instruction_descriptor_kv_m = nvvm.Tcgen05InstrDesc.build(
        c_dtype=cutlass.Float32, a_dtype=cfg.io_dtype, b_dtype=cfg.io_dtype, n_dim=cfg.d_k, m_dim=cfg.d_m, b_major=1
    )
    bmm_decay_u_k_desc_h = MmaDesc(
        M=cfg.d_v,
        N=cfg.d_k,
        K=cfg.b_t,
        bpe_a=bytes_per_element,
        bpe_b=bytes_per_element,
        tile_k_hw=16,
        btranspose=True,
        atranspose=False,
        cta_group=1,
        idesc=instruction_descriptor_kv_h,
        kind=nvvm.Tcgen05MMAKind.F16,
    )
    bmm_decay_u_k_desc_m = MmaDesc(
        M=cfg.d_m,
        N=cfg.d_k,
        K=cfg.b_t,
        bpe_a=bytes_per_element,
        bpe_b=bytes_per_element,
        tile_k_hw=16,
        btranspose=True,
        atranspose=False,
        cta_group=1,
        idesc=instruction_descriptor_kv_m,
        kind=nvvm.Tcgen05MMAKind.F16,
    )

    tmem_base = tmem_base_slot.load()
    tmem_col = tmem_base & 0xFFFF
    state_h_ptr = nvvm.make_tmem_ptr(tmem_col + cfg.tmem_state_h_offset, cutlass.Float32)
    state_m_ptr = nvvm.make_tmem_ptr(tmem_col + cfg.tmem_state_m_offset, cutlass.Float32)
    state_input_h_ptr = nvvm.make_tmem_ptr(tmem_col + cfg.tmem_state_input_h_offset, cutlass.Int8)
    state_input_m_ptr = nvvm.make_tmem_ptr(tmem_col + cfg.tmem_state_input_m_offset, cutlass.Int8)
    acc_h_ptr = nvvm.make_tmem_ptr(tmem_col + cfg.tmem_acc_h_offset, cutlass.Float32)
    acc_m_ptr = nvvm.make_tmem_ptr(tmem_col + cfg.tmem_acc_m_offset, cutlass.Float32)

    scheduler_state = PipelineState.start(phase=0)
    tile_idx = cutlass.Int32(bidx)
    while tile_idx < total_tiles:
        batch_idx, head_idx, batch_start, batch_end, batch_seqlen, batch_num_chunks, write_start, write_end, compute_start, compute_end = decode_item(
            cfg, tile_idx, mWorkItems, launch_phase
        )
        n_local = write_end - compute_start
        seed_state = compute_start == 0
        # ---- first-slot M skip -------------------------------------------------------
        use_m = cutlass.Boolean(True)
        if cutlass.const_expr(cfg.skip_first_m):
            use_m = mWorkItems[tile_idx, WORK_ITEM_DSTATE_DST] < cutlass.Int32(0)

        for local_idx in cutlass.range(n_local):  # noqa: B007
            if cutlass.const_expr(cfg.use_initial_state):
                have_state_h = local_idx > 0 or seed_state
            else:
                have_state_h = local_idx > 0
            have_state_m = local_idx > 0 or seed_state
            if cutlass.const_expr(cfg.skip_first_m):
                have_state_m = have_state_m and use_m

            k_idx = k_index.idx
            bars.mb_k_ready[k_idx].wait(k_index.phase)
            k_index = advance(k_index, cfg.smem_k_stages)
            desc_k = sK[k_idx].desc()
            desc_k_trans = sK_trans[k_idx].desc()

            # ---- k state H = state H(T) @ K^T, k state M = state M(T) @ K^T ----------
            if have_state_h:
                bars.mb_state_input_h_ready[state_input_h.idx].wait(state_input_h.phase)
                state_input_h = advance(state_input_h, cfg.tmem_state_input_stages)
                mma_ts(bmm_state_k_desc_h, state_input_h_ptr, desc_k, acc_h_ptr, accumulate=False)
                if elect_one:
                    bars.mb_k_state_acc_h_ready[0].arrive(cta_group=1)
            if have_state_m:
                bars.mb_state_input_m_ready[state_input_m.idx].wait(state_input_m.phase)
                state_input_m = advance(state_input_m, cfg.tmem_state_input_stages)
                mma_ts(bmm_state_k_desc_m, state_input_m_ptr, desc_k, acc_m_ptr, accumulate=False)
                if elect_one:
                    bars.mb_k_state_acc_m_ready[0].arrive(cta_group=1)

            # ---- U H = Y H(T) @ T^-1, U M = Y M(T) @ T^-1 ----------------------------
            tinv_idx = tinv_index.idx
            bars.mb_tinv_ready[tinv_idx].wait(tinv_index.phase)
            tinv_index = advance(tinv_index, cfg.smem_t_inv_stages)
            desc_tinv = sTinv[tinv_idx].desc()

            bars.mb_y_input_h_ready[0].wait(y_input_h.phase)
            y_input_h = advance(y_input_h, 1)
            mma_ts(bmm_y_t_inv_desc_h, state_input_h_ptr, desc_tinv, acc_h_ptr, accumulate=False)
            if elect_one:
                bars.mb_u_acc_h_ready[0].arrive(cta_group=1)

            if use_m:
                bars.mb_y_input_m_ready[0].wait(y_input_m.phase)
                y_input_m = advance(y_input_m, 1)
                mma_ts(bmm_y_t_inv_desc_m, state_input_m_ptr, desc_tinv, acc_m_ptr, accumulate=False)
                if elect_one:
                    bars.mb_u_acc_m_ready[0].arrive(cta_group=1)
            if elect_one:
                bars.mb_tinv_done[tinv_idx].arrive(cta_group=1)

            # ---- state H += decayed U H(T) @ K, state M += decayed U M(T) @ K --------
            bars.mb_decay_u_input_h_ready[0].wait(decay_u_input_h.phase)
            decay_u_input_h = advance(decay_u_input_h, 1)
            mma_ts(bmm_decay_u_k_desc_h, state_input_h_ptr, desc_k_trans, state_h_ptr, accumulate=have_state_h)
            if elect_one:
                bars.mb_state_acc_h_ready[0].arrive(cta_group=1)

            if use_m:
                bars.mb_decay_u_input_m_ready[0].wait(decay_u_input_m.phase)
                decay_u_input_m = advance(decay_u_input_m, 1)
                mma_ts(bmm_decay_u_k_desc_m, state_input_m_ptr, desc_k_trans, state_m_ptr, accumulate=have_state_m)
                if elect_one:
                    bars.mb_state_acc_m_ready[0].arrive(cta_group=1)
            if elect_one:
                bars.mb_k_done[k_idx].arrive(cta_group=1)

        tile_idx, scheduler_state = scheduler_next_tile(cfg, bars, sScheduler, scheduler_state, elect_one, rz)

    bars.mb_tmem_done[0].wait(0)
    nvvm.tcgen05_relinquish_alloc_permit(group=nvvm.CTAGroup.CTA_1)
    nvvm.tcgen05_dealloc(
        nvvm.make_tmem_ptr(tmem_col, cutlass.Int8),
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
    sK_raw,
    sV_raw,
    sTinv_raw,
    desc_tinv_base,
    desc_k_base,
    desc_v_base,
    mScheduler,
    sScheduler,
    bars,
    k_ratio,
    v_ratio,
    arr_words,
    launch_phase=0,
):
    """TMA-LDG warp role (warp 9): persistent scheduler loop + per-chunk K / V
    TMA loads (through their (token, slot, head, dim) descriptor families) and the chunk-factor tile TMA loads."""
    nvvm.setmaxregister(cfg.num_regs_other, nvvm.SetMaxRegisterAction.DECREASE)
    acquired_batch = cutlass.Int32(-1)

    k_index = PipelineState.start(phase=1)
    v_index = PipelineState.start(phase=1)
    tinv_index = PipelineState.start(phase=1)
    scheduler_state = PipelineState.start(phase=1)

    elect_one = nvvm.elect_sync()
    tile_idx = cutlass.Int32(bidx)
    bytes_per_element = cfg.io_dtype.width // 8
    box_elems = 128 // bytes_per_element
    bt = cfg.b_t
    sTinv_tma = SmemTile(
        base=sTinv_raw,
        elems_per_stage=cfg.t_inv_cosize // cfg.smem_t_inv_stages,
        stages=cfg.smem_t_inv_stages,
        leading_byte_offset=0,
        stride_byte_offset=0,
        layout=0,
        tma_loads_per_tile=1,
        tma_granu_elems=cfg.b_t,
        tma_subtile_stride_elems=cfg.b_t * cfg.b_t,
    )
    sK_tma = SmemTile(
        base=sK_raw,
        elems_per_stage=cfg.k_cosize // cfg.smem_k_stages,
        stages=cfg.smem_k_stages,
        leading_byte_offset=0,
        stride_byte_offset=0,
        layout=0,
        tma_loads_per_tile=cfg.d_k // box_elems,
        tma_granu_elems=box_elems,
        tma_subtile_stride_elems=bt * box_elems,
    )
    sV_tma = SmemTile(
        base=sV_raw,
        elems_per_stage=cfg.v_cosize // cfg.smem_v_stages,
        stages=cfg.smem_v_stages,
        leading_byte_offset=0,
        stride_byte_offset=0,
        layout=0,
        tma_loads_per_tile=cfg.d_v // box_elems,
        tma_granu_elems=box_elems,
        tma_subtile_stride_elems=bt * box_elems,
    )
    desc_qwords = cutlass.Int32(TENSOR_MAP_QWORDS)
    while tile_idx < total_tiles:
        batch_idx, head_idx, batch_start, batch_end, batch_seqlen, batch_num_chunks, write_start, write_end, compute_start, compute_end = decode_item(
            cfg, tile_idx, mWorkItems, launch_phase
        )

        head_o, v_offset = decode_head(cfg, head_idx)
        head_k = head_idx // k_ratio
        head_v = head_idx // v_ratio
        slot = batch_idx * desc_qwords
        desc_k_family = desc_k_base + slot
        desc_v_family = desc_v_base + slot
        desc_tinv_slot = (desc_tinv_base + slot).tospace(cutlass.AddressSpace.generic)
        if batch_idx != acquired_batch:
            acquired_batch = batch_idx
            if elect_one:
                for s in cutlass.range_constexpr(1 if cfg.b_t % cfg.k_slots == 0 else cfg.k_slots + 1):
                    tma_tensormap_acquire((desc_k_family + s * arr_words).tospace(cutlass.AddressSpace.generic))
                for s in cutlass.range_constexpr(1 if cfg.b_t % cfg.v_slots == 0 else cfg.v_slots + 1):
                    tma_tensormap_acquire((desc_v_family + s * arr_words).tospace(cutlass.AddressSpace.generic))
                tma_tensormap_acquire(desc_tinv_slot)

        for chunk_idx in cutlass.range(compute_start, write_end):
            # ---- K load --------------------------------------------------------------
            k_idx = k_index.idx
            bars.mb_k_done[k_idx].wait(k_index.phase)
            k_index = advance(k_index, cfg.smem_k_stages)
            if elect_one:
                bars.mb_k_ready[k_idx].arrive(n_bytes=cfg.tma_k_bytes)
            tma_load_family(sK_tma[k_idx], desc_k_family, arr_words, head_k, chunk_idx, bars.mb_k_ready[k_idx].smem_ptr, cutlass.Int32(0), cfg.b_t, cfg.k_slots)

            # ---- chunk-factor tile load ----------------------------------------------
            tinv_idx = tinv_index.idx
            bars.mb_tinv_done[tinv_idx].wait(tinv_index.phase)
            tinv_index = advance(tinv_index, cfg.smem_t_inv_stages)
            if elect_one:
                bars.mb_tinv_ready[tinv_idx].arrive(n_bytes=cfg.tma_tinv_bytes)
            tinv_slice = tma_slice_runtime_desc(desc_tinv_slot, cutlass.Int32(0), cutlass.Int32(0), head_o, chunk_idx)
            tma_load_tile(sTinv_tma[tinv_idx], tinv_slice, bars.mb_tinv_ready[tinv_idx].smem_ptr, acquire=False)

            # ---- V load --------------------------------------------------------------
            v_idx = v_index.idx
            bars.mb_v_done[v_idx].wait(v_index.phase)
            v_index = advance(v_index, cfg.smem_v_stages)
            if elect_one:
                bars.mb_v_ready[v_idx].arrive(n_bytes=cfg.tma_v_bytes)
            tma_load_family(sV_tma[v_idx], desc_v_family, arr_words, head_v, chunk_idx, bars.mb_v_ready[v_idx].smem_ptr, v_offset, cfg.b_t, cfg.v_slots)

        tile_idx, scheduler_state = scheduler_publish_next(cfg, bars, sScheduler, mScheduler, scheduler_state, num_ctas, elect_one)

    for _ in range(cfg.smem_k_stages):
        bars.mb_k_done[k_index.idx].wait(k_index.phase)
        k_index = advance(k_index, cfg.smem_k_stages)
    for _ in range(cfg.smem_t_inv_stages):
        bars.mb_tinv_done[tinv_index.idx].wait(tinv_index.phase)
        tinv_index = advance(tinv_index, cfg.smem_t_inv_stages)
    for _ in range(cfg.smem_v_stages):
        bars.mb_v_done[v_index.idx].wait(v_index.phase)
        v_index = advance(v_index, cfg.smem_v_stages)


@cute.jit
def chain_warp_group(
    cfg,
    is_h: cutlass.Constexpr[bool],
    total_tiles,
    bidx,
    num_ctas,
    cu_seqlens,
    mWorkItems,
    tidx,
    tmem_base_slot,
    sV_raw,
    sStateXfer_raw,
    sCumsumlog,
    sCumprod,
    mState_init,
    mComposed,
    mState_out,
    sScheduler,
    mb_state_input_ready,
    mb_k_state_acc_ready,
    mb_y_input_ready,
    mb_u_acc_ready,
    mb_decay_u_input_ready,
    mb_state_acc_ready,
    bars,
    rz,
    mSeedIndices=None,
    mPool=None,
    mLongH=None,
    mLongM=None,
    mPos0=None,
    launch_phase=0,
):
    """One chain's epilogue group (4 warps): owns that chain's recurrent state from seed to final store.  ``is_h`` selects
    chain H (zero / ``initial_state`` seed, Y = V - cumprod .* KS) against chain M (identity seed, Y = -(cumprod .* KS)).
    Under ``cfg.seq_seeds`` the state table holds one row per sequence (row ``mSeedIndices[seq]`` with the indices bound):
    a sequence's first slot is seeded with it, every other slot with zero.  Under ``cfg.seq_slots`` an item stores at the
    slot its ``final_dst`` word names (its row of the summary table) in place of its piece.  Under ``cfg.slot_carry`` (a
    slot call's tokens) the tables are fp32 rows by ``mSeedIndices``: a sequence's first slot continues the open piece,
    chain H from ``mLongH`` and chain M from ``mLongM``, or from the state ``mPool`` and the identity where its position
    ``mPos0`` lies in the first piece; a sequence's last slot (a negative ``final_dst`` word) stores to ``mLongH`` and
    ``mLongM``."""
    nvvm.setmaxregister(cfg.num_regs_chain, nvvm.SetMaxRegisterAction.INCREASE)

    v_index = PipelineState.start(phase=0)
    gate_index = PipelineState.start(phase=0)
    state_acc_index = PipelineState.start(phase=0)
    k_state_ready_index = PipelineState.start(phase=0)
    u_acc_ready_index = PipelineState.start(phase=0)

    group_threads = cfg.threads_per_warp * len(cfg.chain_h_warp_ids)
    group_tidx = tidx % group_threads
    lane_idx = group_tidx % cfg.threads_per_warp

    elect_one = nvvm.elect_sync()
    state_input_cnt = cutlass.Int32(0)
    ldtm_width = 32
    sttm_width = 16
    num_ldtms = cutlass.const_expr(cfg.d_k // ldtm_width)
    rows = cutlass.const_expr(cfg.d_v if is_h else cfg.d_m)
    row_halves = cutlass.const_expr(rows // 64)
    v_row = group_tidx % 8 + (group_tidx // 16 % 2) * 8
    if cutlass.const_expr(rows == 128):
        v_col = (group_tidx // 8 % 2) * 8 + (group_tidx // 32 % 2) * 32
        v_segment = (group_tidx // 64) * (cfg.b_t * 64)
        state_gmem_row = group_tidx
        state_row_valid = cutlass.Boolean(True)
    else:
        v_col = (group_tidx // 32) * 16 + (group_tidx // 8 % 2) * 8
        v_segment = 0
        state_gmem_row = (group_tidx // 32) * 16 + (group_tidx % 32) % 16
        state_row_valid = (group_tidx % 32) < 16
    v_stage_elements = cfg.v_cosize // cfg.smem_v_stages
    sV_base = sV_raw.data_ptr()
    num_vals = 32
    if cutlass.const_expr(cfg.state_io_coalesced):
        xfer_live = cutlass.const_expr(32 if rows == 128 else 16)
        xfer_pieces = cutlass.const_expr(STATE_XFER_PIECES[cfg.state_dtype.width // 8])
        xfer_rows = cutlass.const_expr(STATE_XFER_ROWS // xfer_pieces)
        xfer_base = (
            sStateXfer_raw.data_ptr()
            + (tidx // cfg.threads_per_warp - min(cfg.chain_h_warp_ids[0], cfg.chain_m_warp_ids[0]))
            * STATE_XFER_ROWS
            * STATE_XFER_COLS[cfg.state_dtype.width // 8]
        )
        xfer_gmem_row = (group_tidx // cfg.threads_per_warp) * xfer_live + lane_idx // xfer_pieces
        xfer_gmem_col = (lane_idx % xfer_pieces) * (STATE_XFER_PIECE_BYTES // (cfg.state_dtype.width // 8))
        xfer_co_off, xfer_row_off = state_scratch_maps(lane_idx, cfg.state_dtype.width // 8, xfer_live)

    nvvm.barrier_cta_sync(cfg.tmem_lifecycle_barrier_id, thread_count=cfg.tmem_user_threads)
    tmem_base = tmem_base_slot.load()
    tmem_col = tmem_base & 0xFFFF
    tmem_row = tmem_base >> 16
    row_lo_addr = tmem_row << 16
    if cutlass.const_expr(is_h):
        tmem_state_col = tmem_col + cfg.tmem_state_h_offset
        tmem_state_input_col = tmem_col + cfg.tmem_state_input_h_offset
        tmem_acc_col = tmem_col + cfg.tmem_acc_h_offset
    else:
        tmem_state_col = tmem_col + cfg.tmem_state_m_offset
        tmem_state_input_col = tmem_col + cfg.tmem_state_input_m_offset
        tmem_acc_col = tmem_col + cfg.tmem_acc_m_offset

    scheduler_state = PipelineState.start(phase=0)
    tile_idx = cutlass.Int32(bidx)
    ahead = (cutlass.Int32(0),) * 10
    if tile_idx < total_tiles:
        ahead = decode_item(cfg, tile_idx, mWorkItems, launch_phase)
    while tile_idx < total_tiles:
        batch_idx, head_idx, batch_start, batch_end, batch_seqlen, batch_num_chunks, write_start, write_end, compute_start, compute_end = ahead
        head_o, v_offset = decode_head(cfg, head_idx)
        store_tile = cutlass.Boolean(True)
        if cutlass.const_expr(is_h):
            gmem_row = state_gmem_row + v_offset
            row_store = state_row_valid
        elif cutlass.const_expr(cfg.d_m != cfg.d_k):
            gmem_row = state_gmem_row + v_offset
            row_store = state_row_valid
        elif cutlass.const_expr(cfg.tiles_per_head > 1):
            gmem_row = state_gmem_row
            row_store = state_row_valid and v_offset == cutlass.Int32(0)
            store_tile = v_offset == cutlass.Int32(0)
        else:
            gmem_row = state_gmem_row
            row_store = state_row_valid
        xfer_row_base = gmem_row - state_gmem_row
        n_local = write_end - compute_start
        seed_state = compute_start == 0
        out_slot = batch_idx
        if cutlass.const_expr(cfg.seq_slots):
            out_slot = mWorkItems[tile_idx, WORK_ITEM_FINAL_DST]
        plain_item = cutlass.Boolean(True)
        if cutlass.const_expr(cfg.slot_carry):
            plain_item = cutlass.Boolean(False)
            first_seq = mWorkItems[tile_idx, WORK_ITEM_DSTATE_DST]
            item_first = first_seq >= cutlass.Int32(0)
            to_slot = out_slot < cutlass.Int32(0)
            item_seq = (cutlass.Int32(-1) - out_slot) if to_slot else (first_seq if item_first else cutlass.Int32(0))
            out_slot = cutlass.Int32(0) if to_slot else out_slot
            pool_row = cutlass.Int32(mSeedIndices[item_seq])
            later = item_first and (cutlass.Int32(mPos0[item_seq]) >= cutlass.Int32(ANCHOR_HI))
            if cutlass.const_expr(is_h):
                long_addr = fp32_row_address(mLongH, pool_row, head_o, gmem_row, cutlass.Int32(0))
                seed_addr = long_addr if later else fp32_row_address(mPool, pool_row, head_o, gmem_row, cutlass.Int32(0))
            else:
                long_addr = fp32_row_address(mLongM, pool_row, head_o, gmem_row, cutlass.Int32(0))
                seed_addr = long_addr
        # ---- first-slot M skip -------------------------------------------------------
        skip_m = cutlass.Boolean(False)
        if cutlass.const_expr(cfg.skip_first_m and not is_h):
            skip_m = mWorkItems[tile_idx, WORK_ITEM_DSTATE_DST] >= cutlass.Int32(0)
            if skip_m:
                for _ in cutlass.range(n_local):
                    gate_idx = gate_index.idx
                    bars.mb_gate_ready[gate_idx].wait(gate_index.phase)
                    gate_index = advance(gate_index, cfg.smem_gate_stages)
                    bars.mb_gate_done[gate_idx].arrive()
                n_local = cutlass.Int32(0)
        if n_local > 0:
            # ---- state seed: initial state / identity -> fp32 state TMEM -------------
            if cutlass.const_expr(cfg.slot_carry):
                if seed_state:
                    for i in cutlass.range_constexpr(num_ldtms):
                        words = []
                        for g in cutlass.range_constexpr(ldtm_width // 4):
                            held = ld_global_v4(seed_addr + cutlass.Int64(4 * (i * ldtm_width + g * 4)), cutlass.Float32)
                            for t in cutlass.range_constexpr(4):
                                if cutlass.const_expr(is_h):
                                    words.append(held[t] if item_first else cutlass.Float32(0.0))
                                else:
                                    unit = cutlass.Float32(1.0) if gmem_row == cutlass.Int32(i * ldtm_width + g * 4 + t) else cutlass.Float32(0.0)
                                    words.append(held[t] if later else unit)
                        nvvm.tcgen05_st(
                            "32x32b",
                            nvvm.make_tmem_ptr(row_lo_addr + tmem_state_col + i * ldtm_width, cutlass.Float32),
                            cutlass.Vector.from_elements(tuple(words), cutlass.Float32),
                        )
                    nvvm.tcgen05_wait("store")
            if cutlass.const_expr(is_h and not cfg.slot_carry):
                if cutlass.const_expr(cfg.use_initial_state):
                    seed_listed = cutlass.Boolean(True)
                    if cutlass.const_expr(cfg.state_table):
                        seed_row = batch_idx
                        if cutlass.const_expr(cfg.seq_seeds):
                            seed_seq = mWorkItems[tile_idx, WORK_ITEM_DSTATE_DST]
                            seed_listed = seed_seq >= cutlass.Int32(0)
                            seed_row = seed_seq if seed_listed else cutlass.Int32(0)
                            if cutlass.const_expr(mSeedIndices is not None):
                                seed_row = cutlass.Int32(mSeedIndices[seed_row])
                        gState_init = mState_init[None, None, head_o, seed_row]
                    if seed_state:
                        if cutlass.const_expr(cfg.state_table):
                            seed_vw = 16 // (mState_init.element_type.width // 8)
                            seed_src = (gState_init.iterator + gState_init.layout((gmem_row, 0))).raw_ptr()
                        if cutlass.const_expr(cfg.has_composed):
                            is_boundary = batch_idx == cutlass.Int32(0)
                            gComposed = mComposed[None, None, head_o, cutlass.Int32(0)]
                            composed_src = (gComposed.iterator + gComposed.layout((gmem_row, 0))).raw_ptr()
                        if cutlass.const_expr(
                            cfg.state_io_coalesced
                            and cfg.state_table
                            and not cfg.has_composed
                            and not cfg.seq_seeds
                            and mState_init.element_type == cutlass.Float32
                        ):
                            seed_pieces = coalesced_state_loads(
                                gState_init, xfer_gmem_row, xfer_rows, xfer_gmem_col, v_offset, num_ldtms, ldtm_width, 4, xfer_live
                            )
                            coalesced_state_to_tmem(seed_pieces, xfer_base, xfer_co_off, xfer_row_off, row_lo_addr + tmem_state_col, num_ldtms, ldtm_width, 4)
                        else:
                            for i in cutlass.range_constexpr(num_ldtms):
                                words = []
                                if cutlass.const_expr(cfg.state_table):
                                    for g in cutlass.range_constexpr(ldtm_width // seed_vw):
                                        seed_chunk = (seed_src + i * ldtm_width + g * seed_vw).load(count=seed_vw, alignment=16)
                                        for t in cutlass.range_constexpr(seed_vw):
                                            seed_word = seed_chunk[t].to(cfg.acc_dtype)
                                            if cutlass.const_expr(cfg.seq_seeds):
                                                seed_word = seed_word if seed_listed else cutlass.Float32(0.0)
                                            words.append(seed_word)
                                else:
                                    for _ in cutlass.range_constexpr(ldtm_width):
                                        words.append(cutlass.Float32(0.0))
                                if cutlass.const_expr(cfg.has_composed):
                                    for g in cutlass.range_constexpr(ldtm_width // 4):
                                        composed_chunk = (composed_src + i * ldtm_width + g * 4).load(count=4, alignment=16)
                                        for t in cutlass.range_constexpr(4):
                                            words[g * 4 + t] = composed_chunk[t] if is_boundary else words[g * 4 + t]
                                nvvm.tcgen05_st(
                                    "32x32b",
                                    nvvm.make_tmem_ptr(row_lo_addr + tmem_state_col + i * ldtm_width, cutlass.Float32),
                                    cutlass.Vector.from_elements(tuple(words), cutlass.Float32),
                                )
                        nvvm.tcgen05_wait("store")
            if cutlass.const_expr(not is_h and not cfg.slot_carry):
                if seed_state:
                    # ---- identity seed (one bound to the tile) -----------------------
                    one = inline_ptx(
                        "mov.b32 $0, $1;",
                        write_only_types=[cutlass.Float32],
                        read_only_args=[opaque_f32_zero() + cutlass.Float32(1.0), batch_idx],
                    )
                    for i in cutlass.range_constexpr(num_ldtms):
                        words = []
                        for k in cutlass.range_constexpr(32):
                            words.append(one if gmem_row == i * ldtm_width + k else cutlass.Float32(0.0))
                        nvvm.tcgen05_st(
                            "32x32b",
                            nvvm.make_tmem_ptr(row_lo_addr + tmem_state_col + i * ldtm_width, cutlass.Float32),
                            cutlass.Vector.from_elements(tuple(words), cutlass.Float32),
                        )
                    nvvm.tcgen05_wait("store")

            for local_idx in cutlass.range(n_local):  # noqa: B007
                if cutlass.const_expr(is_h and not cfg.use_initial_state):
                    valid_state = local_idx > 0
                else:
                    valid_state = local_idx > 0 or seed_state

                gate_idx = gate_index.idx
                bars.mb_gate_ready[gate_idx].wait(gate_index.phase)
                gate_index = advance(gate_index, cfg.smem_gate_stages)
                cumprod_total = sCumprod[sCumprod.shape[0] - 1, 0, gate_idx]

                # ---- state stage + rescale -------------------------------------------
                if valid_state:
                    if local_idx > 0:
                        mb_state_acc_ready[state_acc_index.idx].wait(state_acc_index.phase)
                        state_acc_index = advance(state_acc_index, cfg.tmem_state_acc_stages)

                    state_input_stage_idx = state_input_cnt % cfg.tmem_state_input_stages
                    state_vecs = [
                        nvvm.tcgen05_ld("32x32b", nvvm.make_tmem_ptr(row_lo_addr + tmem_state_col + i * ldtm_width, cutlass.Float32), num=32)
                        for i in range(num_ldtms)
                    ]
                    state_regs = [[state_vecs[i][k] for i in range(num_ldtms)] for k in range(32)]
                    for i in cutlass.range_constexpr(num_ldtms):
                        state_pack = [fp32_to_fp16(state_regs[2 * j][i], state_regs[2 * j + 1][i], dtype=cfg.io_dtype) for j in range(16)]
                        nvvm.tcgen05_st(
                            "32x32b",
                            nvvm.make_tmem_ptr(row_lo_addr + tmem_state_input_col + i * sttm_width, cutlass.Int32),
                            cutlass.Vector.from_elements(tuple(state_pack), cutlass.Int32),
                        )
                    nvvm.tcgen05_wait("store")
                    mb_state_input_ready[state_input_stage_idx].arrive()
                    state_input_cnt = state_input_cnt + 1

                    for i in cutlass.range_constexpr(num_ldtms):
                        state_scaled = []
                        for j in cutlass.range_constexpr(16):
                            s0, s1 = fmul2(state_regs[2 * j][i], state_regs[2 * j + 1][i], cumprod_total, cumprod_total)
                            state_scaled += [s0, s1]
                        nvvm.tcgen05_st(
                            "32x32b",
                            nvvm.make_tmem_ptr(row_lo_addr + tmem_state_col + i * ldtm_width, cutlass.Float32),
                            cutlass.Vector.from_elements(tuple(state_scaled), cutlass.Float32),
                        )
                    nvvm.tcgen05_wait("store")

                # ---- per-row Gate register builds ------------------------------------
                cumprod_vals = []
                for k in cutlass.range_constexpr(num_vals):
                    cp = sCumprod[(lane_idx % 4) * 2 + ((k // 4) * 8 + k % 2), 0, gate_idx]
                    cumprod_vals.append(cp if cutlass.const_expr(is_h) else -cp)

                # ---- Y = V - k state (packed 16-bit) ---------------------------------
                if cutlass.const_expr(is_h):
                    v_idx = v_index.idx
                    bars.mb_v_ready[v_idx].wait(v_index.phase)
                    v_index = advance(v_index, cfg.smem_v_stages)

                    v_frag = []
                    for half in cutlass.range_constexpr(row_halves):
                        v_words = []
                        for block in cutlass.range_constexpr(4):
                            v_raw = nvvm.ldmatrix(
                                (
                                    sV_base
                                    + v_idx * v_stage_elements
                                    + v_segment
                                    + (v_row + block * 16) * 64
                                    + swizzle_xor_128b(v_row + block * 16, v_col + half * 16)
                                ),
                                4,
                                nvvm.MMALayout.COL,
                            )
                            for i in cutlass.range_constexpr(4):
                                v_words.append(v_raw[i])
                        v_frag.append(v_words)
                else:
                    zero_word = opaque_i32_zero()
                    v_frag = []
                    for half in cutlass.range_constexpr(row_halves):
                        v_frag.append([zero_word for _ in range(16)])
                if valid_state:
                    mb_k_state_acc_ready[0].wait(k_state_ready_index.phase)
                    k_state_ready_index = advance(k_state_ready_index, 1)

                    k_state_vecs = []
                    for half in cutlass.range_constexpr(row_halves):
                        k_state_vec = nvvm.tcgen05_ld(
                            "16x256b",
                            nvvm.make_tmem_ptr(((tmem_row + half * 16) << 16) + tmem_acc_col, cutlass.Float32),
                            num=8,
                        )
                        k_state_vecs.append(k_state_vec)
                    for half in cutlass.range_constexpr(row_halves):
                        k_state_vec = k_state_vecs[half]
                        for j in cutlass.range_constexpr(16):
                            s0, s1 = fmul2(k_state_vec[2 * j], k_state_vec[2 * j + 1], cumprod_vals[2 * j], cumprod_vals[2 * j + 1])
                            if cutlass.const_expr(is_h):
                                if cutlass.const_expr(cfg.call_invariant_rows):
                                    # Match the packed residual in gdn_prefill_f16 and gdp_step_f16.
                                    k_state_word = fp32_to_fp16(s0, s1, dtype=cfg.io_dtype)
                                    v_frag[half][j] = sub_f16x2(v_frag[half][j], k_state_word, cfg.io_dtype)
                                else:
                                    v_frag[half][j] = gdn_residual_operand(v_frag[half][j], s0, s1, dtype=cfg.io_dtype)
                            else:
                                # chain M: V = 0, cumprod_vals hold -cumprod
                                v_frag[half][j] = fp32_to_fp16(s0, s1, dtype=cfg.io_dtype)
                for half in cutlass.range_constexpr(row_halves):
                    nvvm.tcgen05_st(
                        "16x128b",
                        nvvm.make_tmem_ptr(((tmem_row + half * 16) << 16) + tmem_state_input_col, cutlass.Int32),
                        cutlass.Vector.from_elements(tuple(v_frag[half]), cutlass.Int32),
                    )
                nvvm.tcgen05_wait("store")
                mb_y_input_ready[0].arrive()
                if cutlass.const_expr(is_h):
                    bars.mb_v_done[v_idx].arrive()

                # ---- gate decay build, hidden under the U MMA ------------------------
                last_cumsumlog = sCumsumlog[cfg.b_t - 1, 0, gate_idx]
                cumsumlog_vals = []
                for k in cutlass.range_constexpr(num_vals):
                    cumsumlog_vals.append(sCumsumlog[(lane_idx % 4) * 2 + ((k // 4) * 8 + k % 2), 0, gate_idx])
                decay_scale_vals = []
                for k in cutlass.range_constexpr(0, num_vals, 2):
                    d0, d1 = fadd2(last_cumsumlog, last_cumsumlog, -cumsumlog_vals[k], -cumsumlog_vals[k + 1])
                    decay_scale_vals.append(cute.math.exp2(d0, fastmath=True))
                    decay_scale_vals.append(cute.math.exp2(d1, fastmath=True))
                bars.mb_gate_done[gate_idx].arrive()

                # ---- U epilogue + decayed-U publish ----------------------------------
                mb_u_acc_ready[0].wait(u_acc_ready_index.phase)
                u_acc_ready_index = advance(u_acc_ready_index, 1)

                u_acc_vecs = []
                for half in cutlass.range_constexpr(row_halves):
                    u_acc_vecs.append(
                        nvvm.tcgen05_ld(
                            "16x256b",
                            nvvm.make_tmem_ptr(((tmem_row + half * 16) << 16) + tmem_acc_col, cutlass.Float32),
                            num=8,
                        )
                    )
                u_acc_regs = [[u_acc_vecs[h][k] for h in range(row_halves)] for k in range(32)]

                for half in cutlass.range_constexpr(row_halves):
                    for j in cutlass.range_constexpr(16):
                        u_acc_regs[2 * j][half], u_acc_regs[2 * j + 1][half] = fmul2(
                            u_acc_regs[2 * j][half], u_acc_regs[2 * j + 1][half], decay_scale_vals[2 * j], decay_scale_vals[2 * j + 1]
                        )
                    decay_pack = [fp32_to_fp16(u_acc_regs[2 * j][half], u_acc_regs[2 * j + 1][half], dtype=cfg.io_dtype) for j in range(16)]
                    nvvm.tcgen05_st(
                        "16x128b",
                        nvvm.make_tmem_ptr(((tmem_row + half * 16) << 16) + tmem_state_input_col, cutlass.Int32),
                        cutlass.Vector.from_elements(tuple(decay_pack), cutlass.Int32),
                    )
                nvvm.tcgen05_wait("store")
                mb_decay_u_input_ready[0].arrive()

        # ---- the next item, ahead of this item's final-state store: its ticket and its row ----
        next_tile, scheduler_state = scheduler_next_tile(cfg, bars, sScheduler, scheduler_state, elect_one, rz)
        ahead = decode_item(cfg, next_tile if next_tile < total_tiles else tile_idx, mWorkItems, launch_phase)

        # ---- final state store: TMEM -> GMEM -----------------------------------------
        if n_local > 0:
            mb_state_acc_ready[state_acc_index.idx].wait(state_acc_index.phase)
            state_acc_index = advance(state_acc_index, cfg.tmem_state_acc_stages)
            if write_end == batch_num_chunks:
                gState_out = mState_out[None, None, head_o, out_slot]
                if cutlass.const_expr(cfg.state_io_coalesced and mState_out.element_type == cutlass.Float32):
                    if store_tile:
                        final_rows = [
                            (gState_out.iterator + gState_out.layout((xfer_gmem_row + g * xfer_rows + xfer_row_base, 0))).raw_ptr()
                            for g in range(len(xfer_co_off))
                        ]
                        coalesced_state_from_tmem(
                            row_lo_addr + tmem_state_col,
                            xfer_base,
                            xfer_co_off,
                            xfer_row_off,
                            final_rows,
                            xfer_gmem_col,
                            num_ldtms,
                            ldtm_width,
                            4,
                            mState_out.element_type,
                        )
                else:
                    state_vw = 16 // (mState_out.element_type.width // 8)
                    state_dst = (gState_out.iterator + gState_out.layout((gmem_row, 0))).raw_ptr()
                    for i in cutlass.range_constexpr(num_ldtms):
                        state_vec = nvvm.tcgen05_ld("32x32b", nvvm.make_tmem_ptr(row_lo_addr + tmem_state_col + i * ldtm_width, cutlass.Float32), num=32)
                        table_store = row_store
                        if cutlass.const_expr(cfg.slot_carry):
                            table_store = row_store and not to_slot
                            if row_store and to_slot:
                                for g in cutlass.range_constexpr(ldtm_width // 4):
                                    st_global_v4(
                                        long_addr + cutlass.Int64(4 * (i * ldtm_width + g * 4)), [state_vec[g * 4 + t] for t in range(4)], cutlass.Float32
                                    )
                        if table_store:
                            for g in cutlass.range_constexpr(ldtm_width // state_vw):
                                (state_dst + i * ldtm_width + g * state_vw).store(
                                    cutlass.Vector.from_elements(
                                        tuple(state_vec[g * state_vw + t].to(mState_out.element_type) for t in range(state_vw)), mState_out.element_type
                                    ),
                                    alignment=16,
                                )
        else:
            if cutlass.const_expr(cfg.slot_carry):
                # a last slot without a whole block: behind a boundary the open piece starts empty, else it stays as it is
                if to_slot and (not item_first) and row_store and (launch_phase != cutlass.Int32(0)):
                    for i in cutlass.range_constexpr(num_ldtms):
                        for g in cutlass.range_constexpr(ldtm_width // 4):
                            fresh = []
                            for t in cutlass.range_constexpr(4):
                                if cutlass.const_expr(is_h):
                                    fresh.append(cutlass.Float32(0.0))
                                else:
                                    fresh.append(cutlass.Float32(1.0) if gmem_row == cutlass.Int32(i * ldtm_width + g * 4 + t) else cutlass.Float32(0.0))
                            st_global_v4(long_addr + cutlass.Int64(4 * (i * ldtm_width + g * 4)), fresh, cutlass.Float32)
            if write_end == batch_num_chunks and not skip_m and plain_item:
                gState_out = mState_out[None, None, head_o, out_slot]
                if cutlass.const_expr(is_h and cfg.use_initial_state):
                    pass_listed = cutlass.Boolean(True)
                    if cutlass.const_expr(cfg.state_table):
                        pass_row = batch_idx
                        if cutlass.const_expr(cfg.seq_seeds):
                            pass_seq = mWorkItems[tile_idx, WORK_ITEM_DSTATE_DST]
                            pass_listed = pass_seq >= cutlass.Int32(0)
                            pass_row = pass_seq if pass_listed else cutlass.Int32(0)
                            if cutlass.const_expr(mSeedIndices is not None):
                                pass_row = cutlass.Int32(mSeedIndices[pass_row])
                        gState_in = mState_init[None, None, head_o, pass_row]
                    if cutlass.const_expr(cfg.has_composed):
                        is_boundary = batch_idx == cutlass.Int32(0)
                        gComposed = mComposed[None, None, head_o, cutlass.Int32(0)]
                    for r in cutlass.range(num_ldtms * ldtm_width):
                        if row_store:
                            if cutlass.const_expr(cfg.state_table):
                                seed_val = gState_in[gmem_row, r]
                                if cutlass.const_expr(cfg.seq_seeds):
                                    seed_val = seed_val if pass_listed else cutlass.Float32(0.0).to(mState_init.element_type)
                            else:
                                seed_val = cutlass.Float32(0.0).to(mState_out.element_type)
                            if cutlass.const_expr(cfg.has_composed):
                                composed_val = gComposed[gmem_row, r].to(mState_out.element_type)
                                seed_val = composed_val if is_boundary else seed_val.to(mState_out.element_type)
                            gState_out[gmem_row, r] = seed_val
                else:
                    for i in cutlass.range_constexpr(num_ldtms):
                        for k in cutlass.range_constexpr(32):
                            if row_store:
                                gState_out[gmem_row, i * ldtm_width + k] = cutlass.Float32(0.0).to(mState_out.element_type)
                    if cutlass.const_expr(not is_h):
                        if row_store:
                            gState_out[gmem_row, gmem_row] = cutlass.Float32(1.0).to(mState_out.element_type)

        tile_idx = next_tile

    bars.mb_tmem_done[0].arrive()


@cute.jit
def build_descs_body(
    widx,
    base_k,
    base_v,
    base_tinv,
    desc_workspace: cute.Tensor,
    cu_seqlens: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    tinv: Optional[cute.Tensor],
    n_batch: cutlass.Int32,
    b_t: cutlass.Constexpr[int],
    expand_num: cutlass.Constexpr[int],
    k_slots: cutlass.Constexpr[int] = 1,
    v_slots: cutlass.Constexpr[int] = 1,
    piece_seq=None,
    place=None,
) -> None:
    """Per-batch descriptor-array build, one warp per array (K, V), the tinv array on the K warp.  ``place``: each slot's
    first token (``common/thd.py``)."""
    arr_words = n_batch * cutlass.Int32(TENSOR_MAP_QWORDS)
    family_arrays = 1 if b_t % expand_num == 0 else expand_num + 1
    desc_k_arr = cute.make_tensor(desc_workspace.iterator, cute.make_layout((family_arrays * arr_words,), stride=(1,)))
    desc_v_arr = cute.make_tensor(desc_workspace.iterator + family_arrays * arr_words, cute.make_layout((family_arrays * arr_words,), stride=(1,)))
    desc_tinv_arr = cute.make_tensor(desc_workspace.iterator + (2 * family_arrays) * arr_words, cute.make_layout((arr_words,), stride=(1,)))

    if widx == 0:
        emit_family_descs(base_k, desc_k_arr, cu_seqlens, k, n_batch, b_t, k_slots, expand_num, lanes=32, place=place)
        if cutlass.const_expr(tinv is not None):
            emit_tile_seq_descs(base_tinv, desc_tinv_arr, cu_seqlens, tinv, n_batch, b_t, 3, expand_num, lanes=32, piece_seq=piece_seq)
        nvvm.fence_proxy_release(nvvm.MemScope.GPU, from_proxy=nvvm.Proxy.GENERIC, to_proxy=nvvm.Proxy.TENSORMAP)
    if widx == 1:
        emit_family_descs(base_v, desc_v_arr, cu_seqlens, v, n_batch, b_t, v_slots, expand_num, lanes=32, place=place)
        nvvm.fence_proxy_release(nvvm.MemScope.GPU, from_proxy=nvvm.Proxy.GENERIC, to_proxy=nvvm.Proxy.TENSORMAP)


@cute.kernel
def frost_gdn_summary_prologue(
    run_order: cutlass.Constexpr[bool],
    order_gen: cutlass.Constexpr[bool],
    b_t: cutlass.Constexpr[int],
    expand_num: cutlass.Constexpr[int],
    tiles_per_head: cutlass.Constexpr[int],
    base_k: cutlass.GridConstant[tma.TensorMap],
    base_v: cutlass.GridConstant[tma.TensorMap],
    base_tinv: cutlass.GridConstant[tma.TensorMap],
    desc_workspace: cute.Tensor,
    cu_seqlens: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    gate: cute.Tensor,
    tinv: Optional[cute.Tensor],
    mStaging: Optional[cute.Tensor],
    mCount: cute.Tensor,
    mWorkItems: cute.Tensor,
    mScheduler: Optional[cute.Tensor],
    n_batch: cutlass.Int32,
    k_slots: cutlass.Constexpr[int] = 1,
    v_slots: cutlass.Constexpr[int] = 1,
    mItemLimit: Optional[cute.Tensor] = None,
    gate_sms: cutlass.Constexpr[int] = 0,
) -> None:
    """Two-CTA prologue: under ``run_order`` block 0 LPT-orders the work-item table and zeroes the scheduler rings
    (:func:`order_body`); block 1 builds the per-batch K and V TMA-descriptor arrays (:func:`build_descs_body`)."""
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
                order_gen,
                b_t,
                ORDER_THREADS,
                ORDER_ELEMENTS,
                tidx,
                n_heads_out,
                n_items,
                cu_seqlens,
                mStaging,
                mCount,
                mWorkItems,
                mScheduler,
                sKey,
                sIdx,
                sSpread,
                expand_num=expand_num,
            )
    else:
        build_descs_body(widx, base_k, base_v, base_tinv, desc_workspace, cu_seqlens, k, v, tinv, n_batch, b_t, expand_num, k_slots=k_slots, v_slots=v_slots)


@cute.jit
def prologue(
    io_dtype: cutlass.Constexpr,
    b_t: cutlass.Constexpr[int],
    run_order: cutlass.Constexpr[bool],
    order_gen: cutlass.Constexpr[bool],
    expand_num: cutlass.Constexpr[int],
    k: cute.Tensor,
    v: cute.Tensor,
    gate: cute.Tensor,
    cu_seqlens: cute.Tensor,
    work_item_staging: Optional[cute.Tensor],
    work_count: cute.Tensor,
    work_items: cute.Tensor,
    scheduler_all: Optional[cute.Tensor],
    tinv: Optional[cute.Tensor],
    tensormap_workspace: cute.Tensor,
    stream: cuda.CUstream,
    tiles_per_head: cutlass.Constexpr[int] = 1,
    k_slots: cutlass.Constexpr[int] = 1,
    v_slots: cutlass.Constexpr[int] = 1,
    item_limit_word: Optional[cute.Tensor] = None,
    gate_sms: cutlass.Constexpr[int] = 0,
):
    """One-launch prologue: order the work items (``run_order``) and build the
    2 per-batch TMA-descriptor arrays (K, V) into ``tensormap_workspace``."""
    k = expanded_view(k, k_slots, expand_num)
    v = expanded_view(v, v_slots, expand_num)
    h_k = k.shape[2]
    h_v = v.shape[2]
    batch_size = cu_seqlens.shape[0] - 1
    d_v = v.shape[3]
    bytes_per_element = io_dtype.width // 8
    box_elems = 128 // bytes_per_element
    bt = b_t

    d_k = k.shape[3]
    swizzle_128b = tma.TensorMapSwizzle.s128b
    if cutlass.const_expr(k_slots == 1):
        k_rows = cute.make_tensor(k.iterator, cute.make_layout((k.shape[0], k.shape[2], k.shape[3]), stride=(k.stride[0], k.stride[2], 1)))
        base_desc_k = tma.create_tensor_map_tiled_from_view(k_rows, box_dims=(b_t, 1, box_elems), stride_order=(2, 1, 0), swizzle=swizzle_128b)
    else:
        k_headed = cute.make_tensor(
            k.iterator, cute.make_layout((k.shape[0], k_slots, k.shape[2], k.shape[3]), stride=(k.stride[0], k.stride[1], k.stride[2], 1))
        )
        base_desc_k = tma.create_tensor_map_tiled_from_view(
            k_headed, box_dims=(b_t // k_slots, k_slots, 1, box_elems), stride_order=(3, 2, 1, 0), swizzle=swizzle_128b
        )
    if cutlass.const_expr(v_slots == 1):
        v_rows = cute.make_tensor(v.iterator, cute.make_layout((v.shape[0], v.shape[2], v.shape[3]), stride=(v.stride[0], v.stride[2], 1)))
        base_desc_v = tma.create_tensor_map_tiled_from_view(v_rows, box_dims=(b_t, 1, box_elems), stride_order=(2, 1, 0), swizzle=swizzle_128b)
    else:
        v_headed = cute.make_tensor(
            v.iterator, cute.make_layout((v.shape[0], v_slots, v.shape[2], v.shape[3]), stride=(v.stride[0], v.stride[1], v.stride[2], 1))
        )
        base_desc_v = tma.create_tensor_map_tiled_from_view(
            v_headed, box_dims=(b_t // v_slots, v_slots, 1, box_elems), stride_order=(3, 2, 1, 0), swizzle=swizzle_128b
        )

    base_desc_tinv = base_desc_k
    if cutlass.const_expr(tinv is not None):
        tinv_tiles = cute.make_tensor(
            tinv.iterator,
            cute.make_layout((tinv.shape[0], tinv.shape[1], tinv.shape[2], tinv.shape[3]), stride=(tinv.stride[0], tinv.stride[1], tinv.stride[2], 1)),
        )
        base_desc_tinv = tma.create_tensor_map_tiled_from_view(tinv_tiles, box_dims=(1, 1, bt, bt), stride_order=(3, 2, 1, 0), swizzle=swizzle_128b)
    frost_gdn_summary_prologue(
        run_order,
        order_gen,
        b_t,
        expand_num,
        tiles_per_head,
        base_desc_k,
        base_desc_v,
        base_desc_tinv,
        tensormap_workspace,
        cu_seqlens,
        k,
        v,
        gate,
        tinv,
        work_item_staging,
        work_count,
        work_items,
        scheduler_all,
        cutlass.Int32(batch_size),
        k_slots,
        v_slots,
        item_limit_word,
        gate_sms,
    ).launch(grid=(2, 1, 1), block=(ORDER_THREADS, 1, 1), stream=stream, use_pdl=USE_PDL)


@cute.jit
def host(
    cfg: cutlass.Constexpr,
    k: cute.Tensor,
    v: cute.Tensor,
    gate: cute.Tensor,
    a_log: Optional[cute.Tensor],
    dt_bias: Optional[cute.Tensor],
    cu_seqlens: cute.Tensor,
    tinv: cute.Tensor,
    state_in: Optional[cute.Tensor],
    composed: Optional[cute.Tensor],
    state_out: cute.Tensor,
    transition_out: cute.Tensor,
    work_items: cute.Tensor,
    work_count: cute.Tensor,
    scheduler_counter: cute.Tensor,
    tensormap_workspace: cute.Tensor,
    stream: cuda.CUstream,
    seed_indices: Optional[cute.Tensor] = None,
    pool: Optional[cute.Tensor] = None,
    long_h: Optional[cute.Tensor] = None,
    long_m: Optional[cute.Tensor] = None,
    positions: Optional[cute.Tensor] = None,
    launch_phase: cutlass.Int32 = 0,
):
    batch_size = cu_seqlens.shape[0] - 1
    heads_out = cutlass.Int32(gate.shape[1])
    if cutlass.const_expr(cfg.tiles_per_head > 1):
        heads_out = heads_out * cutlass.Int32(cfg.tiles_per_head)
    k = expanded_view(k, cfg.k_slots, cfg.expand_num)
    v = expanded_view(v, cfg.v_slots, cfg.expand_num)
    k_ratio = cute.FastDivmodDivisorV2(heads_out // cutlass.Int32(k.shape[2]))
    v_ratio = cute.FastDivmodDivisorV2(heads_out // cutlass.Int32(v.shape[2]))

    # ---- head-major views: (V, K, heads, seqs) states ----
    if cutlass.const_expr(state_in is not None):
        state_in = cute.make_tensor(
            state_in.iterator,
            cute.make_layout(
                (state_in.shape[2], state_in.shape[3], state_in.shape[1], state_in.shape[0]),
                stride=(state_in.stride[2], state_in.stride[3], state_in.stride[1], state_in.stride[0]),
            ),
        )
    if cutlass.const_expr(composed is not None):
        composed = cute.make_tensor(
            composed.iterator,
            cute.make_layout(
                (composed.shape[2], composed.shape[3], composed.shape[1], composed.shape[0]),
                stride=(composed.stride[2], composed.stride[3], composed.stride[1], composed.stride[0]),
            ),
        )
    state_out = cute.make_tensor(
        state_out.iterator,
        cute.make_layout(
            (state_out.shape[2], state_out.shape[3], state_out.shape[1], state_out.shape[0]),
            stride=(state_out.stride[2], state_out.stride[3], state_out.stride[1], state_out.stride[0]),
        ),
    )
    transition_out = cute.make_tensor(
        transition_out.iterator,
        cute.make_layout(
            (transition_out.shape[2], transition_out.shape[3], transition_out.shape[1], transition_out.shape[0]),
            stride=(transition_out.stride[2], transition_out.stride[3], transition_out.stride[1], transition_out.stride[0]),
        ),
    )

    # ---- SMEM sizing: per-buffer element cosizes -------------------------------------
    bytes_per_element = cfg.io_dtype.width // 8
    k_tile_elements = cfg.b_t * cfg.d_k
    v_tile_elements = cfg.d_v * cfg.b_t
    tinv_tile_elements = cfg.b_t * cfg.b_t
    cfg.k_cosize = k_tile_elements * cfg.smem_k_stages
    cfg.v_cosize = v_tile_elements * cfg.smem_v_stages
    cfg.t_inv_cosize = tinv_tile_elements * cfg.smem_t_inv_stages

    cumsumlog_smem_layout_staged = cute.make_layout((cfg.b_t, 1, cfg.smem_gate_stages))

    cfg.tma_k_bytes = k_tile_elements * bytes_per_element
    cfg.tma_v_bytes = v_tile_elements * bytes_per_element
    cfg.tma_tinv_bytes = tinv_tile_elements * bytes_per_element

    num_descs = batch_size

    # ---- launch ----------------------------------------------------------------------
    grid_shape = (cutlass.min(cutlass.Int32(cfg.max_active_clusters), cutlass.max(cutlass.Int32(work_items.shape[0]), cutlass.Int32(1))), 1, 1)

    frost_gdn_summary(
        cfg,
        k_ratio,
        v_ratio,
        gate,
        a_log,
        dt_bias,
        cu_seqlens,
        tinv,
        state_in,
        composed,
        state_out,
        transition_out,
        work_items,
        work_count,
        scheduler_counter,
        cumsumlog_smem_layout_staged,
        k,
        v,
        tensormap_workspace,
        cutlass.Int32(num_descs),
        cutlass.Int32(0),
        seed_indices,
        pool,
        long_h,
        long_m,
        positions,
        launch_phase,
    ).launch(
        grid=grid_shape,
        block=(cfg.threads_per_cta, 1, 1),
        cluster=cfg.cluster_shape_mnk,
        stream=stream,
        use_pdl=USE_PDL,
        min_blocks_per_mp=1,
    )


@cute.kernel
def frost_gdn_summary(
    cfg: cutlass.Constexpr,
    k_ratio: cute.FastDivmodDivisorV2,
    v_ratio: cute.FastDivmodDivisorV2,
    mGate: cute.Tensor,
    mA_log: Optional[cute.Tensor],
    mDt_bias: Optional[cute.Tensor],
    cu_seqlens: cute.Tensor,
    mTinv: cute.Tensor,
    mState_init: Optional[cute.Tensor],
    mComposed: Optional[cute.Tensor],
    mState_out: cute.Tensor,
    mTransition_out: cute.Tensor,
    mWorkItems: cute.Tensor,
    mCount: cute.Tensor,
    mScheduler: cute.Tensor,
    cumsumlog_smem_layout_staged: cute.Layout,
    mK,
    mV,
    tensormap_workspace: cute.Tensor,
    n_desc: cutlass.Int32,
    rz_arg: cutlass.Int32,
    mSeedIndices: Optional[cute.Tensor] = None,
    mPool: Optional[cute.Tensor] = None,
    mLongH: Optional[cute.Tensor] = None,
    mLongM: Optional[cute.Tensor] = None,
    mPos0: Optional[cute.Tensor] = None,
    launch_phase: cutlass.Int32 = 0,
):
    """Fused GDN state-summary kernel: warp-specialized dispatch over (batch,
    head) work items, two recurrences per CTA."""
    rz = release_zero(rz_arg)
    if cutlass.const_expr(USE_PDL):
        wait_on_dependent_grids()
    tidx, _, _ = cute.arch.thread_idx()
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    bidx = cute.arch.block_idx()[0]
    num_ctas = cute.arch.grid_dim()[0]

    total_tiles = mCount[0]

    desc_base_words = tensormap_workspace.iterator.raw_ptr()
    desc_qwords = cutlass.Int32(TENSOR_MAP_QWORDS)
    arr_words = n_desc * desc_qwords
    family_arrays = 1 if cfg.b_t % cfg.expand_num == 0 else cfg.expand_num + 1
    desc_k_base = desc_base_words
    desc_v_base = desc_base_words + cutlass.Int32(family_arrays) * arr_words
    desc_tinv_base = desc_base_words + cutlass.Int32(2 * family_arrays) * arr_words

    SMEM = cutlass.AddressSpace.smem

    SWZ = 2
    LEAD = 16
    STRIDE = 8 * 128
    KT_LEAD = cfg.b_t * 128
    sK_raw = cutlass.Array(cfg.io_dtype, cfg.k_cosize, space=SMEM, alignment=cfg.buffer_align_bytes)
    sK = SmemTile(
        base=sK_raw.data_ptr(),
        elems_per_stage=(cfg.k_cosize // cfg.smem_k_stages),
        stages=cfg.smem_k_stages,
        leading_byte_offset=LEAD,
        stride_byte_offset=STRIDE,
        layout=SWZ,
    )
    sK_trans = SmemTile(
        base=sK_raw.data_ptr(),
        elems_per_stage=(cfg.k_cosize // cfg.smem_k_stages),
        stages=cfg.smem_k_stages,
        leading_byte_offset=KT_LEAD,
        stride_byte_offset=STRIDE,
        layout=SWZ,
    )
    sV_raw = cutlass.Array(cfg.io_dtype, cfg.v_cosize, space=SMEM, alignment=cfg.buffer_align_bytes)
    sTinv_raw = cutlass.Array(cfg.io_dtype, cfg.t_inv_cosize, space=SMEM, alignment=cfg.buffer_align_bytes)
    if cutlass.const_expr(cfg.state_io_coalesced):
        sStateXfer_raw = cutlass.Array(
            cfg.state_dtype,
            (len(cfg.chain_h_warp_ids) + len(cfg.chain_m_warp_ids)) * STATE_XFER_ROWS * STATE_XFER_COLS[cfg.state_dtype.width // 8],
            space=SMEM,
            alignment=cfg.buffer_align_bytes,
        )
    else:
        sStateXfer_raw = None
    sTinv = SmemTile(
        base=sTinv_raw.data_ptr(),
        elems_per_stage=(cfg.t_inv_cosize // cfg.smem_t_inv_stages),
        stages=cfg.smem_t_inv_stages,
        leading_byte_offset=LEAD,
        stride_byte_offset=STRIDE,
        layout=SWZ,
    )
    bars = make_bars(cfg)
    tmem_base_slot = cutlass.Array(cutlass.Int32, 1, space=SMEM, alignment=16)
    sScheduler = cutlass.Array(cutlass.Int32, cfg.scheduler_stages, space=SMEM, alignment=16)
    cumsumlog_raw = cutlass.Array(cutlass.Float32, cute.cosize(cumsumlog_smem_layout_staged), space=SMEM, alignment=128)
    cumprod_raw = cutlass.Array(cutlass.Float32, cute.cosize(cumsumlog_smem_layout_staged), space=SMEM, alignment=128)
    sCumsumlog = cute.make_tensor(
        cute.make_ptr(cutlass.Float32, cumsumlog_raw.data_ptr().toint(), mem_space=cute.AddressSpace.smem, assumed_align=128),
        cumsumlog_smem_layout_staged,
    )
    sCumprod = cute.make_tensor(
        cute.make_ptr(cutlass.Float32, cumprod_raw.data_ptr().toint(), mem_space=cute.AddressSpace.smem, assumed_align=128),
        cumsumlog_smem_layout_staged,
    )

    # ---- mbarrier init (all threads) -------------------------------------------------
    for s in range(cfg.smem_k_stages):
        bars.mb_k_ready[s].init()
        bars.mb_k_done[s].init()
    for s in range(cfg.smem_v_stages):
        bars.mb_v_ready[s].init()
        bars.mb_v_done[s].init()
    for s in range(cfg.smem_t_inv_stages):
        bars.mb_tinv_ready[s].init()
        bars.mb_tinv_done[s].init()
    for s in range(cfg.smem_gate_stages):
        bars.mb_gate_ready[s].init()
        bars.mb_gate_done[s].init()
    for s in range(cfg.tmem_state_input_stages):
        bars.mb_state_input_h_ready[s].init()
    for s in range(cfg.tmem_state_acc_stages):
        bars.mb_state_acc_h_ready[s].init()
    bars.mb_k_state_acc_h_ready[0].init()
    bars.mb_y_input_h_ready[0].init()
    bars.mb_u_acc_h_ready[0].init()
    bars.mb_decay_u_input_h_ready[0].init()
    for s in range(cfg.tmem_state_input_stages):
        bars.mb_state_input_m_ready[s].init()
    for s in range(cfg.tmem_state_acc_stages):
        bars.mb_state_acc_m_ready[s].init()
    bars.mb_k_state_acc_m_ready[0].init()
    bars.mb_y_input_m_ready[0].init()
    bars.mb_u_acc_m_ready[0].init()
    bars.mb_decay_u_input_m_ready[0].init()
    for s in range(cfg.scheduler_stages):
        bars.mb_scheduler_ready[s].init()
        bars.mb_scheduler_done[s].init()
    bars.mb_tmem_done[0].init()

    nvvm.fence_mbarrier_init()
    nvvm.barrier_cta_sync()

    # ---- warp specialization ---------------------------------------------------------
    if warp_idx >= cfg.chain_m_warp_ids[0] and warp_idx <= cfg.chain_m_warp_ids[-1]:
        chain_warp_group(
            cfg,
            False,
            total_tiles,
            bidx,
            num_ctas,
            cu_seqlens,
            mWorkItems,
            tidx,
            tmem_base_slot=tmem_base_slot,
            sV_raw=sV_raw,
            sStateXfer_raw=sStateXfer_raw,
            sCumsumlog=sCumsumlog,
            sCumprod=sCumprod,
            mState_init=None,
            mComposed=None,
            mState_out=mTransition_out,
            sScheduler=sScheduler,
            mb_state_input_ready=bars.mb_state_input_m_ready,
            mb_k_state_acc_ready=bars.mb_k_state_acc_m_ready,
            mb_y_input_ready=bars.mb_y_input_m_ready,
            mb_u_acc_ready=bars.mb_u_acc_m_ready,
            mb_decay_u_input_ready=bars.mb_decay_u_input_m_ready,
            mb_state_acc_ready=bars.mb_state_acc_m_ready,
            bars=bars,
            rz=rz,
            mSeedIndices=mSeedIndices,
            mPool=mPool,
            mLongH=mLongH,
            mLongM=mLongM,
            mPos0=mPos0,
            launch_phase=launch_phase,
        )

    if warp_idx >= cfg.chain_h_warp_ids[0] and warp_idx <= cfg.chain_h_warp_ids[-1]:
        chain_warp_group(
            cfg,
            True,
            total_tiles,
            bidx,
            num_ctas,
            cu_seqlens,
            mWorkItems,
            tidx,
            tmem_base_slot=tmem_base_slot,
            sV_raw=sV_raw,
            sStateXfer_raw=sStateXfer_raw,
            sCumsumlog=sCumsumlog,
            sCumprod=sCumprod,
            mState_init=mState_init,
            mComposed=mComposed,
            mState_out=mState_out,
            sScheduler=sScheduler,
            mb_state_input_ready=bars.mb_state_input_h_ready,
            mb_k_state_acc_ready=bars.mb_k_state_acc_h_ready,
            mb_y_input_ready=bars.mb_y_input_h_ready,
            mb_u_acc_ready=bars.mb_u_acc_h_ready,
            mb_decay_u_input_ready=bars.mb_decay_u_input_h_ready,
            mb_state_acc_ready=bars.mb_state_acc_h_ready,
            bars=bars,
            rz=rz,
            mSeedIndices=mSeedIndices,
            mPool=mPool,
            mLongH=mLongH,
            mLongM=mLongM,
            mPos0=mPos0,
            launch_phase=launch_phase,
        )

    elif warp_idx == cfg.load_gate_warp_id:
        gate_warp(
            cfg,
            total_tiles,
            bidx,
            num_ctas,
            cu_seqlens,
            mWorkItems,
            tidx=tidx,
            mGate=mGate,
            mA_log=mA_log,
            mDt_bias=mDt_bias,
            sCumsumlog=sCumsumlog,
            sCumprod=sCumprod,
            sScheduler=sScheduler,
            bars=bars,
            rz=rz,
            launch_phase=launch_phase,
        )

    elif warp_idx == cfg.tcgen05_mma_warp_id:
        tcgen05_mma_warp(
            cfg,
            total_tiles,
            bidx,
            num_ctas,
            cu_seqlens,
            mWorkItems,
            tmem_base_slot=tmem_base_slot,
            sK=sK,
            sK_trans=sK_trans,
            sTinv=sTinv,
            sScheduler=sScheduler,
            bars=bars,
            rz=rz,
            launch_phase=launch_phase,
        )

    elif warp_idx == cfg.tma_warp_id:
        tmaldg_warp(
            cfg,
            total_tiles,
            bidx,
            num_ctas,
            cu_seqlens,
            mWorkItems,
            sK_raw=sK_raw,
            sV_raw=sV_raw,
            sTinv_raw=sTinv_raw,
            desc_tinv_base=desc_tinv_base,
            desc_k_base=desc_k_base,
            desc_v_base=desc_v_base,
            mScheduler=mScheduler,
            sScheduler=sScheduler,
            bars=bars,
            k_ratio=k_ratio,
            v_ratio=v_ratio,
            arr_words=arr_words,
            launch_phase=launch_phase,
        )

    elif warp_idx == cfg.register_pool_warp_id:
        nvvm.setmaxregister(cfg.num_regs_other, nvvm.SetMaxRegisterAction.DECREASE)


@dataclass
class GdnSummaryCfg:
    """Per-compile fused-summary kernel knob (``build_cfg``): the dtype / GQA / state-flag fields are the ``cute.compile``
    cache keys, the rest derives from ``CFG``; ``host`` stamps the shape-derived fields at trace time.
    """

    io_dtype: Type[cutlass.Numeric]
    acc_dtype: Type[cutlass.Numeric]
    state_dtype: Type[cutlass.Numeric]
    max_active_clusters: int
    use_initial_state: bool
    d_k: int
    d_v: int
    log_gate: bool = False
    safe_gate: bool = False
    tiles_per_head: int = 1
    d_m: int = 0
    state_table: bool = True
    has_composed: bool = False
    state_io_coalesced: bool = False
    skip_first_m: bool = False
    seq_seeds: bool = False
    seq_slots: bool = False
    slot_carry: bool = False
    call_invariant_rows: bool = False
    scheduler_stages: int = CFG.SMEM_SCHEDULER_STAGES

    # ---- fixed constants stamped from CFG at build time ------------------------------
    b_t: int = CFG.B_T
    expand_num: int = 1
    k_slots: int = 1
    v_slots: int = 1
    chain_m_warp_ids: Tuple[int, ...] = CFG.CHAIN_M_WARP_IDS
    chain_h_warp_ids: Tuple[int, ...] = CFG.CHAIN_H_WARP_IDS
    load_gate_warp_id: int = CFG.LOAD_GATE_WARP_ID
    tma_warp_id: int = CFG.TMA_WARP_ID
    tcgen05_mma_warp_id: int = CFG.TCGEN05_MMA_WARP_ID
    register_pool_warp_id: int = CFG.REGISTER_POOL_WARP_ID
    num_regs_chain: int = CFG.NUM_REGS_CHAIN
    num_regs_other: int = CFG.NUM_REGS_OTHER
    threads_per_warp: int = CFG.THREADS_PER_WARP
    threads_per_cta: int = 0
    cluster_shape_mnk: Tuple[int, int, int] = CFG.CLUSTER_SHAPE_MNK

    # ---- named barrier slot (0 is the CTA-wide sync) ---------------------------------
    tmem_lifecycle_barrier_id: int = 1
    tmem_user_threads: int = 0

    # ---- SMEM / TMEM stage counts + TMEM column offsets ------------------------------
    smem_k_stages: int = CFG.SMEM_K_STAGES
    smem_v_stages: int = CFG.SMEM_V_STAGES
    smem_t_inv_stages: int = CFG.SMEM_T_INV_STAGES
    smem_gate_stages: int = CFG.SMEM_GATE_STAGES
    tmem_state_acc_stages: int = CFG.TMEM_STATE_ACC_STAGES
    tmem_state_input_stages: int = CFG.TMEM_STATE_INPUT_STAGES
    tmem_state_h_offset: int = 0
    tmem_state_m_offset: int = 0
    tmem_state_input_h_offset: int = 0
    tmem_state_input_m_offset: int = 0
    tmem_acc_h_offset: int = 0
    tmem_acc_m_offset: int = 0
    buffer_align_bytes: int = CFG.BUFFER_ALIGN_BYTES

    # ---- stamped by host at trace time (shape-derived) -------------------------------
    k_cosize: int = 0
    v_cosize: int = 0
    t_inv_cosize: int = 0
    tma_k_bytes: int = 0
    tma_v_bytes: int = 0
    tma_tinv_bytes: int = 0


def build_cfg(
    io_dtype: Type[cutlass.Numeric],
    state_dtype: Type[cutlass.Numeric],
    *,
    max_active_clusters: int,
    use_initial_state: bool,
    log_gate: bool = False,
    safe_gate: bool = False,
    d_k: int,
    d_v: int,
    expand_num: int = 1,
    k_slots: int = 1,
    v_slots: int = 1,
    tiles_per_head: int = 1,
    state_table: Optional[bool] = None,
    has_composed: bool = False,
    skip_first_m: bool = False,
    seq_seeds: bool = False,
    seq_slots: bool = False,
    slot_carry: bool = False,
    call_invariant_rows: bool = False,
) -> GdnSummaryCfg:
    """Build the per-compile ``GdnSummaryCfg`` (io_dtype in {Float16, BFloat16}; acc is always Float32).  ``tiles_per_head`` > 1
    runs every gate head as ``tiles_per_head`` tiles of ``d_v`` value columns of H each; with a square state every tile also
    runs its own ``d_m = d_k // tiles_per_head`` rows of chain M, otherwise chain M runs whole and the first tile stores it.
    ``seq_seeds``: the state table holds one row per sequence and seeds chain H of the sequence's first slot.
    ``seq_slots``: the outputs hold one row per summarized slot, in the summary table's order.  ``slot_carry``: the
    seeds and the last slots' outputs are a slot call's (``chain_warp_group``)."""
    if slot_carry and not (use_initial_state and state_table is False and seq_slots and not skip_first_m and state_dtype == cutlass.Float32):
        raise ValueError("slot_carry needs fp32 states seeded by its own tables, outputs by slot, and both chains on every slot")
    if seq_seeds and not (use_initial_state and state_table is not False and not has_composed):
        raise ValueError("seq_seeds needs a state table and no composed state")
    if d_k not in STATE_DIMS or d_v not in STATE_DIMS:
        raise ValueError(f"fused GDN summary serves DK, DV in {STATE_DIMS}, got DK={d_k} DV={d_v}")
    cfg = GdnSummaryCfg(
        io_dtype=io_dtype,
        acc_dtype=cutlass.Float32,
        state_dtype=state_dtype,
        max_active_clusters=max_active_clusters,
        use_initial_state=use_initial_state,
        state_table=use_initial_state if state_table is None else bool(state_table),
        has_composed=bool(has_composed),
        skip_first_m=bool(skip_first_m),
        seq_seeds=bool(seq_seeds),
        seq_slots=bool(seq_slots),
        slot_carry=bool(slot_carry),
        call_invariant_rows=bool(call_invariant_rows),
        log_gate=log_gate,
        safe_gate=safe_gate,
        d_k=d_k,
        d_v=d_v,
        expand_num=expand_num,
        k_slots=k_slots,
        v_slots=v_slots,
        tiles_per_head=tiles_per_head,
    )
    cfg.d_m = d_v if tiles_per_head > 1 and d_k == tiles_per_head * d_v else d_k
    cfg.state_io_coalesced = bool(state_dtype == cutlass.Float32 and d_k % 32 == 0 and not slot_carry)
    n_chain = len(cfg.chain_h_warp_ids) + len(cfg.chain_m_warp_ids)
    cfg.threads_per_cta = cfg.threads_per_warp * (4 + n_chain)
    cfg.tmem_user_threads = cfg.threads_per_warp * (1 + n_chain)
    cfg.tmem_state_h_offset = 0
    cfg.tmem_state_m_offset = cfg.tmem_state_h_offset + cfg.tmem_state_acc_stages * cfg.d_k
    cfg.tmem_state_input_h_offset = cfg.tmem_state_m_offset + cfg.tmem_state_acc_stages * cfg.d_k
    cfg.tmem_state_input_m_offset = cfg.tmem_state_input_h_offset + cfg.tmem_state_input_stages * (cfg.d_k // 2)
    cfg.tmem_acc_h_offset = cfg.tmem_state_input_m_offset + cfg.tmem_state_input_stages * (cfg.d_k // 2)
    cfg.tmem_acc_m_offset = cfg.tmem_acc_h_offset + cfg.b_t
    if cfg.tmem_acc_m_offset + cfg.b_t > 512:
        raise ValueError(f"TMEM layout exceeds 512 columns: {cfg.tmem_acc_m_offset + cfg.b_t}")
    return cfg


TENSORMAP_DESC_ARRAYS = 3  # per-batch runtime TMA descriptors: K, V, tinv (K and V as families)
TENSORMAP_FAMILY_OPERANDS = 2  # K and V: expand_num + 1 descriptor arrays each when expand_num does not divide b_t


# ---------------------------------------------------------------------------


@functools.cache
def get_compiled_cache(
    io_dtype_str: str,
    state_dtype_str: str,
    transition_dtype_str: str,
    cu_dtype_str: str,
    gate_dtype_str: str,
    a_log_dtype_str: str,
    dt_bias_dtype_str: str,
    device: int,
    num_sm: int,
    DK: int,
    DV: int,
    expand_num: int,
    use_initial_state: bool,
    log_gate: bool,
    safe_gate: bool,
    run_order: bool,
    order_gen: bool,
    tiles_per_head: int,
    layout_key: tuple = (),
    has_composed: bool = False,
    state_table: bool = False,
    has_item_limit: bool = False,
):
    """Return a mutable dict that lazily stores the compiled kernel."""
    return {}


def compile(
    io_dtype,
    state_dtype,
    use_initial_state: bool,
    log_gate: bool = False,
    safe_gate: bool = False,
    *,
    num_sm: int,
    d_k: int,
    d_v: int,
    expand_num: int = 1,
    k_slots: int = 1,
    v_slots: int = 1,
    tiles_per_head: int = 1,
    k_cute,
    v_cute,
    gate_cute,
    a_log_cute=None,
    dt_bias_cute=None,
    cu_seqlens_cute,
    tinv_cute,
    state_in_cute,
    composed_cute=None,
    state_table: Optional[bool] = None,
    has_composed: bool = False,
    state_out_cute,
    transition_out_cute,
    work_items_cute,
    work_count_cute,
    scheduler_counter_cute=None,
    workspace_cute,
    stream,
):
    """JIT-compile the fused GDN summary kernel for one static config."""
    cfg = build_cfg(
        io_dtype,
        state_dtype,
        max_active_clusters=num_sm,
        use_initial_state=use_initial_state,
        log_gate=log_gate,
        safe_gate=safe_gate,
        d_k=d_k,
        d_v=d_v,
        expand_num=expand_num,
        k_slots=k_slots,
        v_slots=v_slots,
        tiles_per_head=tiles_per_head,
        state_table=state_table,
        has_composed=has_composed,
    )

    return cute.compile(
        host,
        cfg,
        k_cute,
        v_cute,
        gate_cute,
        a_log_cute,
        dt_bias_cute,
        cu_seqlens_cute,
        tinv_cute,
        state_in_cute,
        composed_cute,
        state_out_cute,
        transition_out_cute,
        work_items_cute,
        work_count_cute,
        scheduler_counter_cute,
        workspace_cute,
        stream,
        options="--enable-tvm-ffi --opt-level 2",
    )


def chunk_gdn_summary(
    k,
    v,
    gate,
    cu_seqlens,
    tinv,
    initial_state,
    output_state,
    output_transition,
    work_items=None,
    work_count=None,
    scheduler_counter=None,
    scheduler_all=None,
    work_item_scratch=None,
    order_in_prologue: bool = False,
    log_gate: bool = False,
    safe_gate: bool = False,
    a_log=None,
    dt_bias=None,
    *,
    expand_num: int = 1,
    tiles_per_head: int = 1,
    workspace,
    device: int,
    num_sm: int,
    stream,
    own_prologue: bool = True,
    composed=None,
    item_limit_word=None,
) -> None:
    """Execute the fused GDN state-summary kernel (H and M in one launch, THD / varlen entry), compiled once per static
    config and replayed; tensors are DLPack CUDA tensors with a stride-1 innermost dim.  ``initial_state`` None = zero seed;
    ``composed`` ``(1, HO, DV, DK)`` fp32 is the context-parallel boundary state sequence 0 starts from in place of its
    ``initial_state`` row (the other sequences keep their row, or start from zero without a table).
    gate: raw linear alpha, natural-log decay under ``log_gate``, or raw logits under ``safe_gate`` (``-exp(a_log) * softplus(gate + dt_bias)``)
    tinv: the beta-folded chunk-factor tiles of ``gdn_tinv_f16.chunk_gdn_tinv`` over the same inputs (the kernel takes no beta)
    output_transition: ``(num_seqs, HO, DK, DK)`` in stored domain ``M_buf = M^T``, in its own fp32 / bf16 dtype (every
        store converts from the fp32 state to the output tensor's element type); empty items receive the identity
    work_items / work_count: the recompute's ``(max_items, 8)`` int32 table and ``(1,)`` int32 count (REQUIRED)
    expand_num: GDP's ``num_householder`` timeline factor (1 = off)
    tiles_per_head: tiles per gate head (2 = the d_v split: two CTAs per (sequence, head), each owning half of d_v)
    own_prologue: False skips the prologue launch when the chain prologue already ordered the table and built the descriptors
    """
    HO = gate.shape[1]
    DK = k.shape[-1]
    DV = v.shape[-1]
    B = cu_seqlens.shape[0] - 1
    if tuple(tinv.shape[1:]) != (HO, CFG.B_T, CFG.B_T):
        raise ValueError(f"tinv must be (rows, {HO}, {CFG.B_T}, {CFG.B_T}), got {tuple(tinv.shape)}")
    if tinv.shape[0] < tinv_rows(gate.shape[0], B, expand_num):
        raise ValueError(f"tinv has {tinv.shape[0]} rows, needs {tinv_rows(gate.shape[0], B, expand_num)}")
    if tinv.dtype != k.dtype:
        raise ValueError(f"tinv dtype {tinv.dtype} must match k dtype {k.dtype}")
    if output_state is None or output_transition is None:
        raise ValueError("fused GDN summary writes both output_state and output_transition")
    if initial_state is not None and initial_state.dtype != output_state.dtype:
        raise ValueError("initial_state and output_state must share a dtype")
    if work_items is None or work_count is None or scheduler_counter is None:
        raise ValueError("work_items, work_count and scheduler_counter are required")
    state_table = initial_state is not None
    has_composed = composed is not None
    use_initial_state = state_table or has_composed
    run_order = bool(order_in_prologue)
    order_gen = work_item_scratch is None
    if run_order and scheduler_all is None:
        raise ValueError("order_in_prologue requires scheduler_all (the prologue zeroes the scheduler rings)")
    if not safe_gate:
        a_log = None
        dt_bias = None
    io_dtype = get_dtype(k.dtype)
    state_dtype = get_dtype(output_state.dtype)

    cu_stream = cuda.CUstream(int(stream))
    k_slots = family_slots(k, expand_num, 3)
    v_slots = family_slots(v, expand_num, 3)
    cache = get_compiled_cache(
        str(k.dtype),
        str(output_state.dtype),
        str(output_transition.dtype),
        str(cu_seqlens.dtype),
        str(gate.dtype),
        str(a_log.dtype) if a_log is not None else "none",
        str(dt_bias.dtype) if dt_bias is not None else "none",
        device,
        num_sm,
        DK,
        DV,
        expand_num,
        use_initial_state,
        log_gate,
        safe_gate,
        run_order,
        order_gen,
        tiles_per_head,
        layout_key=(len(k.shape), len(v.shape), k_slots, v_slots),
        has_composed=has_composed,
        state_table=state_table,
        has_item_limit=item_limit_word is not None,
    )

    if "compiled" not in cache:
        k_cute = from_dlpack(k, assumed_align=16).mark_layout_dynamic(leading_dim=len(k.shape) - 1)
        v_cute = from_dlpack(v, assumed_align=16).mark_layout_dynamic(leading_dim=len(v.shape) - 1)
        gate_cute = from_dlpack(gate, assumed_align=16).mark_layout_dynamic(leading_dim=1)
        a_log_cute = from_dlpack(a_log, assumed_align=4).mark_layout_dynamic() if a_log is not None else None
        dt_bias_cute = from_dlpack(dt_bias, assumed_align=4).mark_layout_dynamic(leading_dim=len(dt_bias.shape) - 1) if dt_bias is not None else None
        cu_seqlens_cute = from_dlpack(cu_seqlens, assumed_align=8 if str(cu_seqlens.dtype).endswith("int64") else 4).mark_layout_dynamic()
        tinv_cute = from_dlpack(tinv, assumed_align=128).mark_layout_dynamic(leading_dim=3)

        state_in_cute = None
        if state_table:
            state_in_cute = from_dlpack(initial_state, assumed_align=16).mark_layout_dynamic(leading_dim=3)
        composed_cute = None
        if has_composed:
            composed_cute = from_dlpack(composed, assumed_align=16).mark_layout_dynamic(leading_dim=3)
        state_out_cute = from_dlpack(output_state, assumed_align=16).mark_layout_dynamic(leading_dim=3)
        transition_out_cute = from_dlpack(output_transition, assumed_align=16).mark_layout_dynamic(leading_dim=3)

        workspace_cute = from_dlpack(workspace, assumed_align=128).mark_layout_dynamic()

        work_items_cute = from_dlpack(work_items, assumed_align=16)
        work_items_cute.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1), divisibility=1)
        work_count_cute = from_dlpack(work_count, assumed_align=4).mark_layout_dynamic()

        scheduler_counter_cute = from_dlpack(scheduler_counter, assumed_align=4).mark_layout_dynamic()

        cache["compiled"] = compile(
            io_dtype,
            state_dtype,
            use_initial_state,
            log_gate,
            safe_gate,
            num_sm=num_sm,
            d_k=DK,
            d_v=DV // tiles_per_head,
            expand_num=expand_num,
            k_slots=k_slots,
            v_slots=v_slots,
            tiles_per_head=tiles_per_head,
            k_cute=k_cute,
            v_cute=v_cute,
            gate_cute=gate_cute,
            a_log_cute=a_log_cute,
            dt_bias_cute=dt_bias_cute,
            cu_seqlens_cute=cu_seqlens_cute,
            tinv_cute=tinv_cute,
            state_in_cute=state_in_cute,
            composed_cute=composed_cute,
            state_table=state_table,
            has_composed=has_composed,
            state_out_cute=state_out_cute,
            transition_out_cute=transition_out_cute,
            work_items_cute=work_items_cute,
            work_count_cute=work_count_cute,
            scheduler_counter_cute=scheduler_counter_cute,
            workspace_cute=workspace_cute,
            stream=cu_stream,
        )

    compiled = cache["compiled"]

    if own_prologue and "prologue" not in cache:
        k_placeholder = from_dlpack(k, assumed_align=16).mark_layout_dynamic(leading_dim=len(k.shape) - 1)
        v_placeholder = from_dlpack(v, assumed_align=16).mark_layout_dynamic(leading_dim=len(v.shape) - 1)
        gate_placeholder = from_dlpack(gate, assumed_align=16).mark_layout_dynamic(leading_dim=1)
        cu_placeholder = from_dlpack(cu_seqlens, assumed_align=8 if str(cu_seqlens.dtype).endswith("int64") else 4).mark_layout_dynamic()
        staging_placeholder = None
        if not order_gen:
            staging_placeholder = from_dlpack(work_item_scratch, assumed_align=16)
            staging_placeholder.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1), divisibility=1)
        work_count_placeholder = from_dlpack(work_count, assumed_align=4).mark_layout_dynamic()
        work_items_placeholder = from_dlpack(work_items, assumed_align=16)
        work_items_placeholder.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1), divisibility=1)
        scheduler_all_placeholder = None
        if run_order:
            scheduler_all_placeholder = from_dlpack(scheduler_all, assumed_align=4).mark_layout_dynamic()
        workspace_placeholder = from_dlpack(workspace, assumed_align=128).mark_layout_dynamic()
        tinv_placeholder = from_dlpack(tinv, assumed_align=128).mark_layout_dynamic(leading_dim=3) if tinv is not None else None
        cache["prologue"] = cute.compile(
            prologue,
            io_dtype,
            CFG.B_T,
            run_order,
            order_gen,
            expand_num,
            k_placeholder,
            v_placeholder,
            gate_placeholder,
            cu_placeholder,
            staging_placeholder,
            work_count_placeholder,
            work_items_placeholder,
            scheduler_all_placeholder,
            tinv_placeholder,
            workspace_placeholder,
            cu_stream,
            tiles_per_head,
            k_slots,
            v_slots,
            from_dlpack(item_limit_word, assumed_align=16).mark_layout_dynamic() if item_limit_word is not None else None,
            num_sm if item_limit_word is not None and order_gen else 0,
            options="--enable-tvm-ffi --opt-level 2",
        )
    if own_prologue:
        cache["prologue"](
            k,
            v,
            gate,
            cu_seqlens,
            work_item_scratch if not order_gen else None,
            work_count,
            work_items,
            scheduler_all if run_order else None,
            tinv,
            workspace,
            cu_stream,
            item_limit_word,
        )
    compiled(
        k,
        v,
        gate,
        a_log,
        dt_bias,
        cu_seqlens,
        tinv,
        initial_state,
        composed,
        output_state,
        output_transition,
        work_items,
        work_count,
        scheduler_counter,
        workspace,
        cu_stream,
    )
    return cache


def run_summary(
    cache,
    k,
    v,
    gate,
    cu_seqlens,
    tinv,
    initial_state,
    output_state,
    output_transition,
    work_items,
    work_count,
    scheduler_counter,
    scheduler_all,
    work_item_scratch,
    tensormap_workspace,
    stream,
    a_log=None,
    dt_bias=None,
    own_prologue=True,
    composed=None,
    item_limit_word=None,
) -> None:
    """Replay the compiled plan: the prologue launch, then the main launch.  The plan validated the contract at build, so
    nothing here raises."""
    cu_stream = cuda.CUstream(int(stream))
    if own_prologue:
        cache["prologue"](
            k,
            v,
            gate,
            cu_seqlens,
            work_item_scratch,
            work_count,
            work_items,
            scheduler_all,
            tinv,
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
        cu_seqlens,
        tinv,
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


frost_gdn_summary_prologue.set_name_prefix("cudnn", remove_cutlass_symbol=False)
frost_gdn_summary.set_name_prefix("cudnn", remove_cutlass_symbol=False)
