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
Chunked Gated Delta Net (GDN) recompute (state/checkpoint-only) kernel for SM100 / SM103 / SM107
(Cutlass primitives): the recurrent state and its checkpoint series, with no Q or O path.

Algorithm overview (per chunk c, tokens [cC, (c+1)C)):
  Inputs : K[BT,DK], V[BT,DV], Gate[BT] (scalar gate), T_inv[BT,BT] (chunk factor tile)
  State  : S_prev[DK,DV]  (recurrent state, held in TMEM)

  Preprocessing (gate warp):
    cumsumlog[t]     = sum_{l=0}^{t} log(Gate_l)              cumulative log of gates
    cumprod[t]       = exp(cumsumlog[t])                       cumulative product of gates

  K*state GEMM   : KS[BT,DV] = K  @ S_prev    (key applied to state)
  U GEMM         : U[BT,DV]  = T_inv @ Y       (corrected value vectors)
                   where T_inv = (I + M_kk)^{-1},  M_kk[i,j] = T[i,j]*Beta[i]*(K K^T)[i,j]  (the chunk factor tile of
                   gdn_tinv_f16.py, beta folded in)
  KV update GEMM : S_upd[DK,DV] = K^T @ (decay .* U)  (state update, BT contraction)
                   where Y[BT,DV] = V - KS    (delta rule residuals, after decay)

  Epilogue:
    S_next    = cumprod[BT-1] * S_prev + S_upd        (update state in TMEM)

Each chunk owns one K stage and lands in box (chunk parity) of it.

SMEM layout (stage counts live in gdn_recompute_config.py;
enable_checkpoints compiles trim K stages to fit the checkpoint buffer):
  Buffer                       Size (B)  Stages
  K (two-box stage)               32768       4
  V                               16384       2
  T_inv                            8192       3
  checkpoint staging            DK*DV*2       1    <-- enable_checkpoints only
  cumsumlog / cumprod               256       3
  scheduler ticket ring               4       2    <-- next-tile publish ring
  state scratch (per cg1 warp)     2048       1    <-- fp32 states: the coalesced state I/O of common/state_io.py (checkpoint rows in their own dtype over it)

TMEM layout (512 columns):
  Buffer                  Cols
  state                   128     <-- DKxDV fp32 = 128x128x4B
  state input                64     <-- fp16 state staging (K*state A operand)
  cg1 shared acc           64     <-- 1-stage ring: KS then U
  Y / decayed-U input        64     <-- slot 0 = Y (V - K*state), slot 1 = decayed U (b16)

The chunk factor comes from the tiles of ``gdn_tinv_f16.py`` (same k / gate / beta / cu_seqlens); the TMA warp loads
one 8192 B tile per chunk into the T_inv ring through the tiles' per-batch tensor map, built by the prologue like K's.

Warp assignments (8 warps = 256 threads):
  warps 0-3     : compute group 1 - state restage/rescale, Y = V - K*state,
                                    U epilogue
  warp  4       : Gate loads
  warp  5       : TMA load warp  - loads K, V and the chunk-factor tiles
  warp  6       : MMA warp       - K*state/U/KV per chunk; TMEM lifecycle
  warp  7       : epilogue warp  - checkpoint TMA stores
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
from ..common.split_k import decode_head, ORDER_CAPACITY, ORDER_ELEMENTS, ORDER_THREADS, decode_work_item, gen_interval_items, expanded_cu_seqlen, order_body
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
from ..common.host import get_dtype, family_slots

RCP_LN2 = 1.4426950408889634  # 1/ln(2): natural-log gates -> the kernel's log2 domain
from cudnn.frost.tile_dsl.barrier import (
    MBarrier,
    Producer,
    PipelineState,
    advance,
    wait_on_dependent_grids,
)
from cudnn.frost.tile_dsl.handles import MmaDesc, SmemTile, tma_slice_runtime_desc
from cudnn.frost.tile_dsl.mma import mma_ts_step
from cudnn.frost.tile_dsl.pointwise import fadd2, fmul2, fp32_to_fp16, opaque_f32_zero, opaque_i32_zero, softplus2, sub_f16x2
from cudnn.frost.tile_dsl.swizzle import swizzle_xor_128b
from cudnn.frost.tile_dsl.tma import (
    tma_load_tile,
    tma_store_tile,
    tma_store_commit,
    tma_store_wait,
    tma_tensormap_acquire,
)
from .gdn_recompute_config import CFG
from cudnn.frost.pdl import graph_pdl_default

USE_PDL = graph_pdl_default()


class GdnRecomputeBars(NamedTuple):
    """Every inter-warp handoff as an ``MBarrier`` over its ring."""

    mb_kq_ready: MBarrier
    mb_kq_done: MBarrier
    mb_v_ready: MBarrier
    mb_v_done: MBarrier

    mb_gate_ready: MBarrier
    mb_gate_done: MBarrier

    mb_state_acc_ready: MBarrier

    mb_state_input_ready: MBarrier
    mb_y_input_ready: MBarrier
    mb_decay_u_input_ready: MBarrier

    mb_t_inv_ready: MBarrier
    mb_t_inv_done: MBarrier

    mb_k_state_acc_ready: MBarrier
    mb_u_acc_ready: MBarrier

    mb_checkpoint_tmastg_ready: MBarrier
    mb_checkpoint_tmastg_done: MBarrier

    mb_tmem_done: MBarrier

    mb_scheduler_ready: MBarrier
    mb_scheduler_done: MBarrier


def make_bars(cfg) -> GdnRecomputeBars:
    """GdnRecomputeBars factory."""
    ONE_LANE = 1
    MMA_ARRIVERS = len([cfg.tcgen05_mma_warp_id])
    KQ_RELEASE_SITES = 1
    GATE_WARP = cfg.threads_per_warp * len([cfg.load_gate_warp_id])
    EPI_WARP = cfg.threads_per_warp * len([cfg.epilogue_warp_id])
    CG1_THREADS = cfg.threads_per_warp * len(cfg.compute_group_1_warp_ids)
    CONSUMER_WARPS = len(cfg.compute_group_1_warp_ids) + len([cfg.load_gate_warp_id, cfg.tcgen05_mma_warp_id, cfg.epilogue_warp_id])

    def alloc(n):
        return cutlass.Array(cutlass.Int64, n, space=cutlass.AddressSpace.smem, alignment=16)

    return GdnRecomputeBars(
        mb_kq_ready=MBarrier(alloc(cfg.smem_kq_stages), try_wait=True, stages=cfg.smem_kq_stages, init_count=ONE_LANE, producer=Producer.TMA_LOAD),
        mb_kq_done=MBarrier(alloc(cfg.smem_kq_stages), try_wait=True, stages=cfg.smem_kq_stages, init_count=KQ_RELEASE_SITES, producer=Producer.MMA_COMMIT),
        mb_v_ready=MBarrier(alloc(cfg.smem_v_stages), try_wait=True, stages=cfg.smem_v_stages, init_count=ONE_LANE, producer=Producer.TMA_LOAD),
        mb_v_done=MBarrier(alloc(cfg.smem_v_stages), try_wait=True, stages=cfg.smem_v_stages, init_count=CG1_THREADS, producer=Producer.THREAD),
        mb_gate_ready=MBarrier(alloc(cfg.smem_gate_stages), try_wait=True, stages=cfg.smem_gate_stages, init_count=GATE_WARP, producer=Producer.THREAD),
        mb_gate_done=MBarrier(alloc(cfg.smem_gate_stages), try_wait=True, stages=cfg.smem_gate_stages, init_count=CG1_THREADS, producer=Producer.THREAD),
        mb_state_acc_ready=MBarrier(
            alloc(cfg.tmem_state_acc_stages), try_wait=True, stages=cfg.tmem_state_acc_stages, init_count=MMA_ARRIVERS, producer=Producer.MMA_COMMIT
        ),
        mb_state_input_ready=MBarrier(
            alloc(cfg.tmem_state_input_stages), try_wait=True, stages=cfg.tmem_state_input_stages, init_count=CG1_THREADS, producer=Producer.THREAD
        ),
        mb_y_input_ready=MBarrier(alloc(1), try_wait=True, stages=1, init_count=CG1_THREADS, producer=Producer.THREAD),
        mb_decay_u_input_ready=MBarrier(alloc(1), try_wait=True, stages=1, init_count=CG1_THREADS, producer=Producer.THREAD),
        mb_t_inv_ready=MBarrier(alloc(cfg.smem_t_inv_stages), try_wait=True, stages=cfg.smem_t_inv_stages, init_count=ONE_LANE, producer=Producer.TMA_LOAD),
        mb_t_inv_done=MBarrier(
            alloc(cfg.smem_t_inv_stages), try_wait=True, stages=cfg.smem_t_inv_stages, init_count=MMA_ARRIVERS, producer=Producer.MMA_COMMIT
        ),
        mb_k_state_acc_ready=MBarrier(alloc(1), try_wait=True, stages=1, init_count=MMA_ARRIVERS, producer=Producer.MMA_COMMIT),
        mb_u_acc_ready=MBarrier(alloc(1), try_wait=True, stages=1, init_count=MMA_ARRIVERS, producer=Producer.MMA_COMMIT),
        mb_checkpoint_tmastg_ready=MBarrier(
            alloc(cfg.smem_checkpoint_stages),
            try_wait=True,
            stages=cfg.smem_checkpoint_stages,
            init_count=CG1_THREADS,
            producer=Producer.THREAD,
        ),
        mb_checkpoint_tmastg_done=MBarrier(
            alloc(cfg.smem_checkpoint_stages), try_wait=True, stages=cfg.smem_checkpoint_stages, init_count=EPI_WARP, producer=Producer.THREAD
        ),
        mb_tmem_done=MBarrier(alloc(1), try_wait=True, stages=1, init_count=CG1_THREADS, producer=Producer.THREAD),
        mb_scheduler_ready=MBarrier(alloc(cfg.scheduler_stages), try_wait=True, stages=cfg.scheduler_stages, init_count=1, producer=Producer.THREAD),
        mb_scheduler_done=MBarrier(
            alloc(cfg.scheduler_stages), try_wait=True, stages=cfg.scheduler_stages, init_count=CONSUMER_WARPS * cfg.threads_per_warp, producer=Producer.THREAD
        ),
    )


@cute.jit
def scheduler_publish_next(cfg, bars, sScheduler, mScheduler, scheduler_state, num_ctas, elect_one):
    """TMA-LDG-warp side: pull the next tile off the global ticket, publish it."""
    if cutlass.const_expr(cfg.single_wave):
        return num_ctas, scheduler_state
    else:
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
    if cutlass.const_expr(cfg.single_wave):
        return cutlass.Int32(2147483647), scheduler_state
    else:
        bars.mb_scheduler_ready[scheduler_state.idx].wait(scheduler_state.phase)
        next_tile = sScheduler[scheduler_state.idx]
        consume_then_arrive(bars.mb_scheduler_done[scheduler_state.idx], next_tile, rz)
        return next_tile, advance(scheduler_state, cfg.scheduler_stages)


@cute.jit
def tmastg_warp(
    cfg,
    total_tiles,
    bidx,
    num_ctas,
    cu_seqlens,
    mWorkItems,
    checkpoint_every_n_tokens,
    tidx,
    sCheckpoint_raw,
    desc_checkpoint_base,
    sScheduler,
    bars,
    rz,
):
    """Epilogue warp role (warp 7): persistent scheduler loop issuing the
    per-chunk checkpoint TMA stores."""
    nvvm.setmaxregister(cfg.num_regs_other, nvvm.SetMaxRegisterAction.DECREASE)

    scheduler_state = PipelineState.start(phase=0)

    tidx % cfg.threads_per_warp

    elect_one = nvvm.elect_sync()
    tile_idx = cutlass.Int32(bidx)

    if cutlass.const_expr(cfg.enable_checkpoints):
        checkpoint_box_elems = 64
        sCheckpoint_tma = SmemTile(
            base=sCheckpoint_raw,
            elems_per_stage=(cfg.checkpoint_cosize // cfg.smem_checkpoint_stages),
            stages=cfg.smem_checkpoint_stages,
            leading_byte_offset=0,
            stride_byte_offset=0,
            layout=0,
            tma_loads_per_tile=cfg.d_k // checkpoint_box_elems,
            tma_granu_elems=checkpoint_box_elems,
            tma_subtile_stride_elems=cfg.d_v * checkpoint_box_elems,
        )
        checkpoint_store_cnt = cutlass.Int32(0)
        checkpoint_chunks = checkpoint_every_n_tokens // cutlass.Int32(cfg.b_t)
    desc_qwords = cutlass.Int32(TENSOR_MAP_QWORDS)

    while tile_idx < total_tiles:
        batch_idx, head_idx, batch_start, batch_end, batch_seqlen, batch_num_chunks, write_start, write_end, compute_start, compute_end = decode_work_item(
            cfg, tile_idx, mWorkItems
        )
        n_local = write_end - compute_start

        head_o, v_offset = decode_head(cfg, head_idx)
        slot = batch_idx * desc_qwords
        if cutlass.const_expr(cfg.enable_checkpoints):
            desc_checkpoint_slot = (desc_checkpoint_base + slot).tospace(cutlass.AddressSpace.generic)
            checkpoint_coord = (write_start + checkpoint_chunks - cutlass.Int32(1)) // checkpoint_chunks
            checkpoint_mod = compute_start % checkpoint_chunks
            if elect_one:
                tma_tensormap_acquire(desc_checkpoint_slot)

        if n_local > 0:
            for local_idx in cutlass.range(n_local):
                chunk_idx = compute_start + local_idx

                did_checkpoint = cutlass.Int32(0)
                if cutlass.const_expr(cfg.enable_checkpoints):
                    checkpoint_stage = checkpoint_store_cnt % cfg.smem_checkpoint_stages
                    checkpoint_phase = (checkpoint_store_cnt // cfg.smem_checkpoint_stages) & cutlass.Int32(1)
                    if chunk_idx >= write_start and chunk_idx < write_end:
                        if checkpoint_mod == 0:
                            bars.mb_checkpoint_tmastg_ready[checkpoint_stage].wait(checkpoint_phase)
                            checkpoint_slice = tma_slice_runtime_desc(desc_checkpoint_slot, cutlass.Int32(0), v_offset, checkpoint_coord, head_o)
                            tma_store_tile(sCheckpoint_tma[checkpoint_stage], checkpoint_slice, acquire=False)
                            tma_store_commit()
                            checkpoint_coord += 1
                            did_checkpoint = cutlass.Int32(1)
                    checkpoint_mod = checkpoint_mod + cutlass.Int32(1)
                    checkpoint_mod = cutlass.Int32(0) if checkpoint_mod == checkpoint_chunks else checkpoint_mod

                    if did_checkpoint == 1:
                        tma_store_wait(0)
                        bars.mb_checkpoint_tmastg_done[checkpoint_stage].arrive()
                        checkpoint_store_cnt = checkpoint_store_cnt + 1

        tile_idx, scheduler_state = scheduler_next_tile(cfg, bars, sScheduler, scheduler_state, elect_one, rz)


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
):
    """Gate producer: persistent scheduler loop + the cumsum/cumprod chunk loads."""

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
        batch_idx, head_idx, batch_start, batch_end, batch_seqlen, batch_num_chunks, write_start, write_end, compute_start, compute_end = decode_work_item(
            cfg, tile_idx, mWorkItems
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
    sKQ,
    sKQ_trans,
    sTinv,
    sScheduler,
    bars,
    rz,
):
    """MMA issuer role: persistent scheduler loop issuing every tcgen05 GEMM."""
    nvvm.setmaxregister(cfg.num_regs_other, nvvm.SetMaxRegisterAction.DECREASE)

    kv_acc_index = PipelineState.start(phase=1)
    kq_index = PipelineState.start(phase=0)
    tinv_index = PipelineState.start(phase=0)
    state_input_index = PipelineState.start(phase=0)
    y_input_ready = PipelineState.start(phase=0)
    decay_u_input_ready = PipelineState.start(phase=0)

    elect_one = nvvm.elect_sync()

    nvvm.tcgen05_alloc(tmem_base_slot, cutlass.Int32(512), group=nvvm.CTAGroup.CTA_1)
    nvvm.barrier_cta_sync(cfg.tmem_lifecycle_barrier_id, thread_count=cfg.tmem_user_threads)

    # ---- chunk-invariant GEMM descriptors --------------------------------------------
    bytes_per_element = cfg.io_dtype.width // 8
    instruction_descriptor_k_state = nvvm.Tcgen05InstrDesc.build(
        c_dtype=cutlass.Float32,
        a_dtype=cfg.io_dtype,
        b_dtype=cfg.io_dtype,
        n_dim=cfg.b_t,
        m_dim=cfg.d_v,
    )
    bmm_state_k_desc = MmaDesc(
        M=cfg.d_v,
        N=cfg.b_t,
        K=cfg.d_k,
        bpe_a=bytes_per_element,
        bpe_b=bytes_per_element,
        tile_k_hw=16,
        btranspose=False,
        atranspose=False,
        cta_group=1,
        idesc=instruction_descriptor_k_state,
        kind=nvvm.Tcgen05MMAKind.F16,
    )
    instruction_descriptor_u_ts = nvvm.Tcgen05InstrDesc.build(
        c_dtype=cutlass.Float32,
        a_dtype=cfg.io_dtype,
        b_dtype=cfg.io_dtype,
        n_dim=cfg.b_t,
        m_dim=cfg.d_v,
    )
    bmm_y_t_inv_desc = MmaDesc(
        M=cfg.d_v,
        N=cfg.b_t,
        K=cfg.b_t,
        bpe_a=bytes_per_element,
        bpe_b=bytes_per_element,
        tile_k_hw=16,
        btranspose=False,
        atranspose=False,
        cta_group=1,
        idesc=instruction_descriptor_u_ts,
        kind=nvvm.Tcgen05MMAKind.F16,
    )
    instruction_descriptor_kv = nvvm.Tcgen05InstrDesc.build(
        c_dtype=cutlass.Float32,
        a_dtype=cfg.io_dtype,
        b_dtype=cfg.io_dtype,
        n_dim=cfg.d_k,
        m_dim=cfg.d_v,
        b_major=1,
    )
    bmm_decay_u_k_desc = MmaDesc(
        M=cfg.d_v,
        N=cfg.d_k,
        K=cfg.b_t,
        bpe_a=bytes_per_element,
        bpe_b=bytes_per_element,
        tile_k_hw=16,
        btranspose=True,
        atranspose=False,
        cta_group=1,
        idesc=instruction_descriptor_kv,
        kind=nvvm.Tcgen05MMAKind.F16,
    )
    KQ_SEG = (2 * cfg.b_t * 64 * bytes_per_element) >> 4
    KQ_BOX = (cfg.b_t * 64 * bytes_per_element) >> 4
    KQ_SUBTILES = bmm_state_k_desc.num_subtiles
    KQ_STEPS = bmm_state_k_desc.steps_per_subtile
    KQ_A_SEG = KQ_STEPS * bmm_state_k_desc.tmem_advance_A

    KV_ACC_STAGE_COLS = cfg.d_k
    STATE_INP_STAGE_COLS = cfg.d_k // 2
    INP_SLOT_COLS = cfg.b_t // 2

    tmem_base = tmem_base_slot.load()
    tmem_col = tmem_base & 0xFFFF
    tmem_row = tmem_base >> 16
    tmem_row << 16
    (tmem_row + 16) << 16
    tmem_state_col = tmem_col + cfg.tmem_state_acc_offset
    tmem_state_input_col = tmem_col + cfg.tmem_state_input_offset
    tmem_input_col = tmem_col + cfg.tmem_y_decay_u_input_offset
    y_input_ptr = nvvm.make_tmem_ptr(tmem_input_col, cutlass.Int8)
    decay_u_input_ptr = nvvm.make_tmem_ptr(tmem_input_col + INP_SLOT_COLS, cutlass.Int8)
    k_state_acc_ptr = nvvm.make_tmem_ptr(tmem_col + cfg.tmem_cg1_acc_offset, cutlass.Float32)
    u_acc_ptr = k_state_acc_ptr

    scheduler_state = PipelineState.start(phase=0)
    tile_idx = cutlass.Int32(bidx)
    while tile_idx < total_tiles:
        batch_idx, head_idx, batch_start, batch_end, batch_seqlen, batch_num_chunks, write_start, write_end, compute_start, compute_end = decode_work_item(
            cfg, tile_idx, mWorkItems
        )
        n_local = write_end - compute_start

        if cutlass.const_expr(cfg.use_initial_state or cfg.seed_identity):
            seed_state = compute_start == 0
        for local_idx in cutlass.range(n_local):  # noqa: B007
            if cutlass.const_expr(cfg.seed_checkpoints):
                have_state = cutlass.Boolean(True)
            elif cutlass.const_expr(cfg.use_initial_state or cfg.seed_identity):
                have_state = local_idx > 0 or seed_state
            else:
                have_state = local_idx > 0

            kq_idx = kq_index.idx
            member = local_idx & 1
            state_input_idx = state_input_index.idx
            tinv_idx = tinv_index.idx
            kv_acc_idx = kv_acc_index.idx
            kq_member_off = member * KQ_BOX
            desc_k = sKQ[kq_idx].desc() + kq_member_off
            desc_tinv = sTinv[tinv_idx].desc()
            desc_k_trans = sKQ_trans[kq_idx].desc() + kq_member_off
            state_a_ptr = nvvm.make_tmem_ptr(tmem_state_input_col + state_input_idx * STATE_INP_STAGE_COLS, cutlass.Int8)
            state_acc_ptr = nvvm.make_tmem_ptr(tmem_state_col + kv_acc_idx * KV_ACC_STAGE_COLS, cutlass.Float32)

            # ---- K tile landed -------------------------------------------------------
            bars.mb_kq_ready[kq_idx].wait(kq_index.phase)
            kq_index = advance(kq_index, cfg.smem_kq_stages)

            # ---- k state = state(T) @ K^T --------------------------------------------
            if have_state:
                bars.mb_state_input_ready[state_input_idx].wait(state_input_index.phase)
                state_input_index = advance(state_input_index, cfg.tmem_state_input_stages)

                for subtile in cutlass.range_constexpr(KQ_SUBTILES):
                    subtile_offset = subtile * KQ_SEG
                    state_a_subtile = state_a_ptr.subview(subtile * KQ_A_SEG)
                    for k in cutlass.range_constexpr(KQ_STEPS):
                        mma_ts_step(bmm_state_k_desc, state_a_subtile, desc_k + subtile_offset, k_state_acc_ptr, k, cutlass.Boolean(subtile > 0 or k > 0))
                if elect_one:
                    bars.mb_k_state_acc_ready[0].arrive(cta_group=1)

            # ---- U = Y(T) @ T^-1 -----------------------------------------------------
            bars.mb_t_inv_ready[tinv_idx].wait(tinv_index.phase)
            tinv_index = advance(tinv_index, cfg.smem_t_inv_stages)
            bars.mb_y_input_ready[0].wait(y_input_ready.phase)
            y_input_ready = advance(y_input_ready, 1)
            for k in cutlass.range_constexpr(cfg.b_t // 16):
                mma_ts_step(bmm_y_t_inv_desc, y_input_ptr, desc_tinv, u_acc_ptr, k, cutlass.Boolean(k > 0))
            if elect_one:
                bars.mb_u_acc_ready[0].arrive(cta_group=1)
                bars.mb_t_inv_done[tinv_idx].arrive(cta_group=1)

            # ---- state += decayed U(T) @ K -------------------------------------------
            bars.mb_decay_u_input_ready[0].wait(decay_u_input_ready.phase)
            decay_u_input_ready = advance(decay_u_input_ready, 1)
            kv_acc_index = advance(kv_acc_index, cfg.tmem_state_acc_stages)
            for k in cutlass.range_constexpr(cfg.b_t // 16):
                mma_ts_step(
                    bmm_decay_u_k_desc, decay_u_input_ptr, desc_k_trans, state_acc_ptr, k, cutlass.Boolean(True) if cutlass.const_expr(k > 0) else have_state
                )
            if elect_one:
                bars.mb_state_acc_ready[kv_acc_idx].arrive(cta_group=1)
                bars.mb_kq_done[kq_idx].arrive(cta_group=1)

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
    sKQ_raw,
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
):
    """TMA-LDG warp role: persistent scheduler loop + per-chunk K/V G->S TMA
    loads (through their (token, slot, head, dim) descriptor families), plus the chunk-factor tile TMA loads."""
    nvvm.setmaxregister(cfg.num_regs_other, nvvm.SetMaxRegisterAction.DECREASE)
    acquired_batch = cutlass.Int32(-1)

    kq_index = PipelineState.start(phase=1)
    v_index = PipelineState.start(phase=1)
    scheduler_state = PipelineState.start(phase=1)
    tinv_index = PipelineState.start(phase=1)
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

    elect_one = nvvm.elect_sync()
    tile_idx = cutlass.Int32(bidx)
    bytes_per_element = cfg.io_dtype.width // 8
    box_elems = 128 // bytes_per_element
    bt = cfg.b_t
    kq_stage_elements = cfg.kq_cosize // cfg.smem_kq_stages
    kq_box_elements = kq_stage_elements // (2 * (cfg.d_k // box_elems))
    sKQ_lo_tma = SmemTile(
        base=sKQ_raw,
        elems_per_stage=kq_stage_elements,
        stages=cfg.smem_kq_stages,
        leading_byte_offset=0,
        stride_byte_offset=0,
        layout=0,
        tma_loads_per_tile=cfg.d_k // box_elems,
        tma_granu_elems=box_elems,
        tma_subtile_stride_elems=2 * bt * box_elems,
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
        batch_idx, head_idx, batch_start, batch_end, batch_seqlen, batch_num_chunks, write_start, write_end, compute_start, compute_end = decode_work_item(
            cfg, tile_idx, mWorkItems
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
                if cutlass.const_expr(not cfg.v_is_zero):
                    for s in cutlass.range_constexpr(1 if cfg.b_t % cfg.v_slots == 0 else cfg.v_slots + 1):
                        tma_tensormap_acquire((desc_v_family + s * arr_words).tospace(cutlass.AddressSpace.generic))
                tma_tensormap_acquire(desc_tinv_slot)

        if write_end > compute_start:
            kq_idx = kq_index.idx
            bars.mb_kq_done[kq_idx].wait(kq_index.phase)
            kq_index = advance(kq_index, cfg.smem_kq_stages)
            if elect_one:
                bars.mb_kq_ready[kq_idx].arrive(n_bytes=cfg.tma_kq_bytes)
            kq_tile = sKQ_lo_tma[kq_idx]
            tma_load_family(kq_tile, desc_k_family, arr_words, head_k, compute_start, bars.mb_kq_ready[kq_idx].smem_ptr, cutlass.Int32(0), cfg.b_t, cfg.k_slots)
            for chunk_idx in cutlass.range(compute_start + 1, write_end):
                # ---- K load ----------------------------------------------------------
                kq_idx = kq_index.idx
                bars.mb_kq_done[kq_idx].wait(kq_index.phase)
                kq_index = advance(kq_index, cfg.smem_kq_stages)
                if elect_one:
                    bars.mb_kq_ready[kq_idx].arrive(n_bytes=cfg.tma_kq_bytes)
                member = (chunk_idx - compute_start) & 1
                kq_tile = sKQ_lo_tma[kq_idx]
                if member == 0:
                    tma_load_family(
                        kq_tile, desc_k_family, arr_words, head_k, chunk_idx, bars.mb_kq_ready[kq_idx].smem_ptr, cutlass.Int32(0), cfg.b_t, cfg.k_slots
                    )
                else:
                    tma_load_family(
                        kq_tile.shifted(kq_box_elements),
                        desc_k_family,
                        arr_words,
                        head_k,
                        chunk_idx,
                        bars.mb_kq_ready[kq_idx].smem_ptr,
                        cutlass.Int32(0),
                        cfg.b_t,
                        cfg.k_slots,
                    )

                # ---- V load ----------------------------------------------------------
                if cutlass.const_expr(not cfg.v_is_zero):
                    v_idx = v_index.idx
                    bars.mb_v_done[v_idx].wait(v_index.phase)
                    v_index = advance(v_index, cfg.smem_v_stages)
                    if elect_one:
                        bars.mb_v_ready[v_idx].arrive(n_bytes=cfg.tma_v_bytes)
                    tma_load_family(
                        sV_tma[v_idx],
                        desc_v_family,
                        arr_words,
                        head_v,
                        chunk_idx - cutlass.Int32(1),
                        bars.mb_v_ready[v_idx].smem_ptr,
                        v_offset,
                        cfg.b_t,
                        cfg.v_slots,
                    )

                # ---- chunk-factor tile load ------------------------------------------
                tinv_idx = tinv_index.idx
                bars.mb_t_inv_done[tinv_idx].wait(tinv_index.phase)
                tinv_index = advance(tinv_index, cfg.smem_t_inv_stages)
                if elect_one:
                    bars.mb_t_inv_ready[tinv_idx].arrive(n_bytes=cfg.tma_tinv_bytes)
                tinv_row = chunk_idx - cutlass.Int32(1)
                tinv_slice = tma_slice_runtime_desc(desc_tinv_slot, cutlass.Int32(0), cutlass.Int32(0), head_o, tinv_row)
                tma_load_tile(sTinv_tma[tinv_idx], tinv_slice, bars.mb_t_inv_ready[tinv_idx].smem_ptr, acquire=False)

            if cutlass.const_expr(not cfg.v_is_zero):
                v_idx = v_index.idx
                bars.mb_v_done[v_idx].wait(v_index.phase)
                v_index = advance(v_index, cfg.smem_v_stages)
                if elect_one:
                    bars.mb_v_ready[v_idx].arrive(n_bytes=cfg.tma_v_bytes)
                tma_load_family(
                    sV_tma[v_idx],
                    desc_v_family,
                    arr_words,
                    head_v,
                    write_end - cutlass.Int32(1),
                    bars.mb_v_ready[v_idx].smem_ptr,
                    v_offset,
                    cfg.b_t,
                    cfg.v_slots,
                )
            tinv_idx = tinv_index.idx
            bars.mb_t_inv_done[tinv_idx].wait(tinv_index.phase)
            tinv_index = advance(tinv_index, cfg.smem_t_inv_stages)
            if elect_one:
                bars.mb_t_inv_ready[tinv_idx].arrive(n_bytes=cfg.tma_tinv_bytes)
            tinv_row = write_end - cutlass.Int32(1)
            tinv_slice = tma_slice_runtime_desc(desc_tinv_slot, cutlass.Int32(0), cutlass.Int32(0), head_o, tinv_row)
            tma_load_tile(sTinv_tma[tinv_idx], tinv_slice, bars.mb_t_inv_ready[tinv_idx].smem_ptr, acquire=False)

        tile_idx, scheduler_state = scheduler_publish_next(cfg, bars, sScheduler, mScheduler, scheduler_state, num_ctas, elect_one)

    for _ in range(cfg.smem_kq_stages):
        bars.mb_kq_done[kq_index.idx].wait(kq_index.phase)
        kq_index = advance(kq_index, cfg.smem_kq_stages)
    if cutlass.const_expr(not cfg.v_is_zero):
        for _ in range(cfg.smem_v_stages):
            bars.mb_v_done[v_index.idx].wait(v_index.phase)
            v_index = advance(v_index, cfg.smem_v_stages)
    for _ in range(cfg.smem_t_inv_stages):
        bars.mb_t_inv_done[tinv_index.idx].wait(tinv_index.phase)
        tinv_index = advance(tinv_index, cfg.smem_t_inv_stages)


@cute.jit
def compute1_warp_group(
    cfg,
    total_tiles,
    bidx,
    num_ctas,
    cu_seqlens,
    mWorkItems,
    tidx,
    warp_idx,
    tmem_base_slot,
    sV_trans,
    sCumsumlog,
    sCumprod,
    sCheckpoint_raw,
    sStateXfer_raw,
    sCkptXfer_raw,
    mState_init,
    mComposed,
    mState_out,
    mSeedCheckpoints,
    checkpoint_every_n_tokens,
    seed_every_n_tokens,
    sScheduler,
    bars,
    rz,
    mSeedRowBase=None,
):
    """Compute warp-group 1 role (warps 0-3): persistent scheduler loop
    owning the recurrent state from seed to final store."""
    nvvm.setmaxregister(cfg.num_regs_compute_group_1, nvvm.SetMaxRegisterAction.INCREASE)

    v_index = PipelineState.start(phase=0)
    gate_index = PipelineState.start(phase=0)
    kv_acc_index = PipelineState.start(phase=0)
    k_state_ready_index = PipelineState.start(phase=0)
    u_acc_ready_index = PipelineState.start(phase=0)

    num_threads_cg1 = cfg.threads_per_warp * len(cfg.compute_group_1_warp_ids)
    cg1_tidx = tidx % num_threads_cg1
    lane_idx = cg1_tidx % cfg.threads_per_warp

    elect_one = nvvm.elect_sync()
    state_input_cnt = cutlass.Int32(0)
    ldtm_width = 32
    sttm_width = 16
    num_ldtms = cutlass.const_expr(cfg.d_k // ldtm_width)
    INP_SLOT_COLS = cfg.b_t // 2
    dv_halves = cutlass.const_expr(cfg.d_v // 64)
    v_row = cg1_tidx % 8 + (cg1_tidx // 16 % 2) * 8
    if cutlass.const_expr(cfg.d_v == 128):
        v_col = (cg1_tidx // 8 % 2) * 8 + (cg1_tidx // 32 % 2) * 32
        v_segment = (cg1_tidx // 64) * (cfg.b_t * 64)
        state_gmem_row = cg1_tidx
        state_row_valid = cutlass.Boolean(True)
    else:
        v_col = (cg1_tidx // 32) * 16 + (cg1_tidx // 8 % 2) * 8
        v_segment = 0
        state_gmem_row = (cg1_tidx // 32) * 16 + (cg1_tidx % 32) % 16
        state_row_valid = (cg1_tidx % 32) < 16
    v_stage_elements = cfg.v_cosize // cfg.smem_v_stages
    sV_base = sV_trans[0].base
    num_vals = 32
    if cutlass.const_expr(cfg.state_io_coalesced):
        xfer_warp = cg1_tidx // cfg.threads_per_warp
        xfer_pieces = cutlass.const_expr(STATE_XFER_PIECES[cfg.state_dtype.width // 8])
        xfer_rows = cutlass.const_expr(STATE_XFER_ROWS // xfer_pieces)
        xfer_base = sStateXfer_raw.data_ptr() + xfer_warp * STATE_XFER_ROWS * STATE_XFER_COLS[cfg.state_dtype.width // 8]
        xfer_gmem_row = xfer_warp * cfg.state_live_lanes + lane_idx // xfer_pieces
        xfer_gmem_col = (lane_idx % xfer_pieces) * (STATE_XFER_PIECE_BYTES // (cfg.state_dtype.width // 8))
        xfer_co_off, xfer_row_off = state_scratch_maps(lane_idx, cfg.state_dtype.width // 8, cfg.state_live_lanes)
        if cutlass.const_expr(cfg.seed_checkpoints):
            ckpt_bytes = cutlass.const_expr(mSeedCheckpoints.element_type.width // 8)
            ckpt_pieces = cutlass.const_expr(STATE_XFER_PIECES[ckpt_bytes])
            ckpt_rows = cutlass.const_expr(STATE_XFER_ROWS // ckpt_pieces)
            ckpt_base = sStateXfer_raw.data_ptr() + xfer_warp * STATE_XFER_ROWS * STATE_XFER_COLS[cfg.state_dtype.width // 8]
            if cutlass.const_expr(ckpt_bytes != cfg.state_dtype.width // 8):
                ckpt_base = sCkptXfer_raw.data_ptr() + xfer_warp * STATE_XFER_ROWS * STATE_XFER_COLS[ckpt_bytes]
            ckpt_gmem_row = xfer_warp * cfg.state_live_lanes + lane_idx // ckpt_pieces
            ckpt_gmem_col = (lane_idx % ckpt_pieces) * (STATE_XFER_PIECE_BYTES // ckpt_bytes)
            ckpt_co_off, ckpt_row_off = state_scratch_maps(lane_idx, ckpt_bytes, cfg.state_live_lanes)

    nvvm.barrier_cta_sync(cfg.tmem_lifecycle_barrier_id, thread_count=cfg.tmem_user_threads)
    tmem_base = tmem_base_slot.load()
    tmem_col = tmem_base & 0xFFFF
    tmem_row = tmem_base >> 16
    row_lo_addr = tmem_row << 16
    tmem_state_col = tmem_col + cfg.tmem_state_acc_offset
    tmem_state_input_col = tmem_col + cfg.tmem_state_input_offset
    tmem_input_col = tmem_col + cfg.tmem_y_decay_u_input_offset
    tmem_k_state_col = tmem_col + cfg.tmem_cg1_acc_offset
    tmem_u_acc_col = tmem_k_state_col
    tmem_y_input_col = tmem_input_col
    tmem_decay_v_col = tmem_input_col + INP_SLOT_COLS
    if cutlass.const_expr(cfg.enable_checkpoints):
        sCheckpoint_base = sCheckpoint_raw.data_ptr()
        checkpoint_cnt = cutlass.Int32(0)
        cg1_tidx % 8 + (cg1_tidx // 16 % 2) * 8
        (cg1_tidx // 8 % 2) * 8 + (cg1_tidx // 32 % 2) * 32

    scheduler_state = PipelineState.start(phase=0)
    tile_idx = cutlass.Int32(bidx)
    ahead = (cutlass.Int32(0),) * 10
    if tile_idx < total_tiles:
        ahead = decode_work_item(cfg, tile_idx, mWorkItems)
    while tile_idx < total_tiles:
        batch_idx, head_idx, batch_start, batch_end, batch_seqlen, batch_num_chunks, write_start, write_end, compute_start, compute_end = ahead
        head_o, v_offset = decode_head(cfg, head_idx)
        n_local = write_end - compute_start
        if cutlass.const_expr(cfg.enable_checkpoints):
            checkpoint_chunks = checkpoint_every_n_tokens // cutlass.Int32(cfg.b_t)
            checkpoint_mod = compute_start % checkpoint_chunks
        if n_local > 0:
            if cutlass.const_expr(cfg.seed_checkpoints):
                seed_row = write_start // (seed_every_n_tokens // cutlass.Int32(cfg.b_t))
                if cutlass.const_expr(mSeedRowBase is not None):
                    seed_row = seed_row + cutlass.Int32(mSeedRowBase[0])
                seed_b = cutlass.Int32(0)
                while seed_b < batch_idx:
                    seed_len = expanded_cu_seqlen(cfg.expand_num, cu_seqlens, seed_b + 1) - expanded_cu_seqlen(cfg.expand_num, cu_seqlens, seed_b)
                    seed_row = seed_row + (seed_len + seed_every_n_tokens - cutlass.Int32(1)) // seed_every_n_tokens
                    seed_b = seed_b + cutlass.Int32(1)
                gSeed = mSeedCheckpoints[None, None, head_o, seed_row]
                if cutlass.const_expr(cfg.state_io_coalesced):
                    ckpt_seed_pieces = coalesced_state_loads(
                        gSeed, ckpt_gmem_row, ckpt_rows, ckpt_gmem_col, v_offset, num_ldtms, ldtm_width, ckpt_bytes, cfg.state_live_lanes
                    )
                    coalesced_state_to_tmem(
                        ckpt_seed_pieces, ckpt_base, ckpt_co_off, ckpt_row_off, row_lo_addr + tmem_state_col, num_ldtms, ldtm_width, ckpt_bytes
                    )
                else:
                    checkpoint_vw = 16 // (mSeedCheckpoints.element_type.width // 8)
                    checkpoint_src = (gSeed.iterator + gSeed.layout((state_gmem_row + v_offset, 0))).raw_ptr()
                    for i in cutlass.range_constexpr(num_ldtms):
                        seed_words = []
                        for checkpoint_group in cutlass.range_constexpr(ldtm_width // checkpoint_vw):
                            checkpoint_chunk = (checkpoint_src + i * ldtm_width + checkpoint_group * checkpoint_vw).load(count=checkpoint_vw, alignment=16)
                            for checkpoint_elem in cutlass.range_constexpr(checkpoint_vw):
                                seed_words.append(checkpoint_chunk[checkpoint_elem].to(cfg.acc_dtype))
                        nvvm.tcgen05_st(
                            "32x32b",
                            nvvm.make_tmem_ptr(row_lo_addr + tmem_state_col + i * ldtm_width, cutlass.Float32),
                            cutlass.Vector.from_elements(tuple(seed_words), cutlass.Float32),
                        )
                nvvm.tcgen05_wait("store")
            if cutlass.const_expr(cfg.use_initial_state or cfg.seed_identity):
                if cutlass.const_expr(cfg.state_table):
                    gState_init = mState_init[None, None, head_o, batch_idx]
                    seed_vw = 16 // (mState_init.element_type.width // 8)
                    seed_src = (gState_init.iterator + gState_init.layout((state_gmem_row + v_offset, 0))).raw_ptr()
                if cutlass.const_expr(cfg.has_composed):
                    is_boundary = batch_idx == cutlass.Int32(0)
                    gComposed = mComposed[None, None, head_o, cutlass.Int32(0)]
                    composed_src = (gComposed.iterator + gComposed.layout((state_gmem_row + v_offset, 0))).raw_ptr()
                seed_state = compute_start == 0
                if seed_state:
                    if cutlass.const_expr(
                        cfg.state_io_coalesced
                        and cfg.state_table
                        and not cfg.seed_identity
                        and not cfg.has_composed
                        and mState_init.element_type == cutlass.Float32
                    ):
                        seed_pieces = coalesced_state_loads(
                            gState_init, xfer_gmem_row, xfer_rows, xfer_gmem_col, v_offset, num_ldtms, ldtm_width, 4, cfg.state_live_lanes
                        )
                        coalesced_state_to_tmem(seed_pieces, xfer_base, xfer_co_off, xfer_row_off, row_lo_addr + tmem_state_col, num_ldtms, ldtm_width, 4)
                    else:
                        for i in cutlass.range_constexpr(num_ldtms):
                            words = []
                            if cutlass.const_expr(cfg.seed_identity):
                                for k in cutlass.range_constexpr(32):
                                    words.append(cutlass.Float32(1.0) if state_gmem_row == i * ldtm_width + k else cutlass.Float32(0.0))
                            elif cutlass.const_expr(cfg.state_table):
                                for g in cutlass.range_constexpr(ldtm_width // seed_vw):
                                    seed_chunk = (seed_src + i * ldtm_width + g * seed_vw).load(count=seed_vw, alignment=16)
                                    for t in cutlass.range_constexpr(seed_vw):
                                        words.append(seed_chunk[t].to(cfg.acc_dtype))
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

            for local_idx in cutlass.range(n_local):  # noqa: B007
                chunk_idx = compute_start + local_idx
                if cutlass.const_expr(cfg.enable_checkpoints):
                    do_checkpoint_now = checkpoint_mod == 0
                    checkpoint_mod = checkpoint_mod + cutlass.Int32(1)
                    checkpoint_mod = cutlass.Int32(0) if checkpoint_mod == checkpoint_chunks else checkpoint_mod
                if cutlass.const_expr(cfg.enable_checkpoints and not cfg.use_initial_state and not cfg.seed_checkpoints):
                    if chunk_idx == 0 and write_start == 0:
                        checkpoint_stage = checkpoint_cnt % cfg.smem_checkpoint_stages
                        checkpoint_phase_done = cutlass.Int32(1) ^ ((checkpoint_cnt // cfg.smem_checkpoint_stages) & cutlass.Int32(1))
                        bars.mb_checkpoint_tmastg_done[checkpoint_stage].wait(checkpoint_phase_done)
                        checkpoint_zero_ptr = cutlass.inttoptr(
                            (sCheckpoint_base + checkpoint_stage * cfg.d_k * cfg.d_v).toint(), cutlass.AddressSpace.smem, cutlass.Int32
                        )
                        for z in cutlass.range_constexpr(cfg.d_k * cfg.d_v // 2 // num_threads_cg1):
                            (checkpoint_zero_ptr + cg1_tidx + z * num_threads_cg1).store(cutlass.Int32(0))
                        nvvm.fence_proxy("async.shared", space="cta")
                        bars.mb_checkpoint_tmastg_ready[checkpoint_stage].arrive()
                        checkpoint_cnt = checkpoint_cnt + 1
                valid_state = local_idx > 0
                if cutlass.const_expr(cfg.use_initial_state or cfg.seed_identity):
                    valid_state = local_idx > 0 or seed_state
                if cutlass.const_expr(cfg.seed_checkpoints):
                    valid_state = cutlass.Boolean(True)

                gate_idx = gate_index.idx
                bars.mb_gate_ready[gate_idx].wait(gate_index.phase)
                gate_index = advance(gate_index, cfg.smem_gate_stages)
                cumprod_total = sCumprod[sCumprod.shape[0] - 1, 0, gate_idx]

                # ---- state stage + rescale -------------------------------------------
                if valid_state:
                    if local_idx > 0:
                        bars.mb_state_acc_ready[kv_acc_index.idx].wait(kv_acc_index.phase)
                        kv_acc_index = advance(kv_acc_index, cfg.tmem_state_acc_stages)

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
                    bars.mb_state_input_ready[state_input_stage_idx].arrive()
                    state_input_cnt = state_input_cnt + 1

                    if cutlass.const_expr(cfg.enable_checkpoints):
                        # ---- state checkpoint ----------------------------------------
                        do_checkpoint = do_checkpoint_now and chunk_idx < write_end
                        do_checkpoint = do_checkpoint and chunk_idx >= write_start
                        if do_checkpoint:
                            checkpoint_stage = checkpoint_cnt % cfg.smem_checkpoint_stages
                            checkpoint_phase_done = cutlass.Int32(1) ^ ((checkpoint_cnt // cfg.smem_checkpoint_stages) & cutlass.Int32(1))
                            bars.mb_checkpoint_tmastg_done[checkpoint_stage].wait(checkpoint_phase_done)
                            checkpoint_stage_base = checkpoint_stage * cfg.d_k * cfg.d_v
                            if state_row_valid:
                                for i in cutlass.range_constexpr(num_ldtms):
                                    for g in cutlass.range_constexpr(ldtm_width // 8):
                                        packs = tuple(
                                            fp32_to_fp16(state_regs[g * 8 + 2 * t][i], state_regs[g * 8 + 2 * t + 1][i], dtype=cfg.io_dtype) for t in range(4)
                                        )
                                        col = i * ldtm_width + g * 8
                                        checkpoint_addr = (
                                            checkpoint_stage_base
                                            + (col // 64) * (cfg.d_v * 64)
                                            + state_gmem_row * 64
                                            + swizzle_xor_128b(state_gmem_row, col % 64)
                                        )
                                        (sCheckpoint_raw.data_ptr() + checkpoint_addr).store(
                                            cutlass.Vector.from_elements(packs, cutlass.Int32).bitcast(cfg.io_dtype), alignment=16
                                        )
                            nvvm.fence_proxy("async.shared", space="cta")
                            bars.mb_checkpoint_tmastg_ready[checkpoint_stage].arrive()
                            checkpoint_cnt = checkpoint_cnt + 1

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
                    cumprod_vals.append(sCumprod[(lane_idx % 4) * 2 + ((k // 4) * 8 + k % 2), 0, gate_idx])

                # ---- Y = V - k state (packed 16-bit) ---------------------------------
                if cutlass.const_expr(cfg.v_is_zero):
                    zero_word = opaque_i32_zero()
                    v_frag = []
                    for half in cutlass.range_constexpr(dv_halves):
                        v_frag.append([zero_word for _ in range(16)])
                else:
                    v_idx = v_index.idx
                    bars.mb_v_ready[v_idx].wait(v_index.phase)
                    v_index = advance(v_index, cfg.smem_v_stages)

                    v_frag = []
                    for half in cutlass.range_constexpr(dv_halves):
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
                if valid_state:
                    bars.mb_k_state_acc_ready[0].wait(k_state_ready_index.phase)
                    k_state_ready_index = advance(k_state_ready_index, 1)

                    for half in cutlass.range_constexpr(dv_halves):
                        k_state_vec = nvvm.tcgen05_ld(
                            "16x256b",
                            nvvm.make_tmem_ptr(((tmem_row + half * 16) << 16) + tmem_k_state_col, cutlass.Float32),
                            num=8,
                        )
                        for j in cutlass.range_constexpr(16):
                            s0, s1 = fmul2(k_state_vec[2 * j], k_state_vec[2 * j + 1], cumprod_vals[2 * j], cumprod_vals[2 * j + 1])
                            k_state_pack = fp32_to_fp16(s0, s1, dtype=cfg.io_dtype)
                            v_frag[half][j] = sub_f16x2(v_frag[half][j], k_state_pack, cfg.io_dtype)
                for half in cutlass.range_constexpr(dv_halves):
                    nvvm.tcgen05_st(
                        "16x128b",
                        nvvm.make_tmem_ptr(((tmem_row + half * 16) << 16) + tmem_y_input_col, cutlass.Int32),
                        cutlass.Vector.from_elements(tuple(v_frag[half]), cutlass.Int32),
                    )
                nvvm.tcgen05_wait("store")
                bars.mb_y_input_ready[0].arrive()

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
                bars.mb_u_acc_ready[0].wait(u_acc_ready_index.phase)
                u_acc_ready_index = advance(u_acc_ready_index, 1)
                if cutlass.const_expr(not cfg.v_is_zero):
                    bars.mb_v_done[v_idx].arrive()

                u_acc_vecs = []
                for half in cutlass.range_constexpr(dv_halves):
                    u_acc_vecs.append(
                        nvvm.tcgen05_ld(
                            "16x256b",
                            nvvm.make_tmem_ptr(((tmem_row + half * 16) << 16) + tmem_u_acc_col, cutlass.Float32),
                            num=8,
                        )
                    )
                u_acc_regs = [[u_acc_vecs[h][k] for h in range(dv_halves)] for k in range(32)]

                for half in cutlass.range_constexpr(dv_halves):
                    for j in cutlass.range_constexpr(16):
                        u_acc_regs[2 * j][half], u_acc_regs[2 * j + 1][half] = fmul2(
                            u_acc_regs[2 * j][half], u_acc_regs[2 * j + 1][half], decay_scale_vals[2 * j], decay_scale_vals[2 * j + 1]
                        )
                    decay_pack = [fp32_to_fp16(u_acc_regs[2 * j][half], u_acc_regs[2 * j + 1][half], dtype=cfg.io_dtype) for j in range(16)]
                    nvvm.tcgen05_st(
                        "16x128b",
                        nvvm.make_tmem_ptr(((tmem_row + half * 16) << 16) + tmem_decay_v_col, cutlass.Int32),
                        cutlass.Vector.from_elements(tuple(decay_pack), cutlass.Int32),
                    )
                nvvm.tcgen05_wait("store")
                bars.mb_decay_u_input_ready[0].arrive()

        # ---- the next item, ahead of this item's final-state store: its ticket and its row ----
        next_tile, scheduler_state = scheduler_next_tile(cfg, bars, sScheduler, scheduler_state, elect_one, rz)
        ahead = decode_work_item(cfg, next_tile if next_tile < total_tiles else tile_idx, mWorkItems)

        # ---- final state store: TMEM -> GMEM -----------------------------------------
        if n_local > 0:
            kv_last_idx = kv_acc_index.idx
            bars.mb_state_acc_ready[kv_last_idx].wait(kv_acc_index.phase)
            kv_acc_index = advance(kv_acc_index, cfg.tmem_state_acc_stages)
            if cutlass.const_expr(cfg.store_final_state):
                if write_end == batch_num_chunks:
                    gState_out = mState_out[None, None, head_o, batch_idx]
                    if cutlass.const_expr(cfg.state_io_coalesced and mState_out.element_type == cutlass.Float32):
                        final_rows = [
                            (gState_out.iterator + gState_out.layout((xfer_gmem_row + g * xfer_rows + v_offset, 0))).raw_ptr() for g in range(len(xfer_co_off))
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
                        state_dst = (gState_out.iterator + gState_out.layout((state_gmem_row + v_offset, 0))).raw_ptr()
                        for i in cutlass.range_constexpr(num_ldtms):
                            state_vec = nvvm.tcgen05_ld("32x32b", nvvm.make_tmem_ptr(row_lo_addr + tmem_state_col + i * ldtm_width, cutlass.Float32), num=32)
                            if state_row_valid:
                                for g in cutlass.range_constexpr(ldtm_width // state_vw):
                                    (state_dst + i * ldtm_width + g * state_vw).store(
                                        cutlass.Vector.from_elements(
                                            tuple(state_vec[g * state_vw + t].to(mState_out.element_type) for t in range(state_vw)), mState_out.element_type
                                        ),
                                        alignment=16,
                                    )
        else:
            if cutlass.const_expr(cfg.store_final_state):
                write_passthrough = write_end == batch_num_chunks
                if write_passthrough:
                    gState_out = mState_out[None, None, head_o, batch_idx]
                    if cutlass.const_expr(cfg.use_initial_state):
                        if cutlass.const_expr(cfg.state_table):
                            gState_in = mState_init[None, None, head_o, batch_idx]
                        if cutlass.const_expr(cfg.has_composed):
                            is_boundary = batch_idx == cutlass.Int32(0)
                            gComposed = mComposed[None, None, head_o, cutlass.Int32(0)]
                        for r in cutlass.range(num_ldtms * ldtm_width):
                            if state_row_valid:
                                if cutlass.const_expr(cfg.state_table):
                                    seed_val = gState_in[state_gmem_row + v_offset, r]
                                else:
                                    seed_val = cutlass.Float32(0.0).to(mState_out.element_type)
                                if cutlass.const_expr(cfg.has_composed):
                                    composed_val = gComposed[state_gmem_row + v_offset, r].to(mState_out.element_type)
                                    seed_val = composed_val if is_boundary else seed_val.to(mState_out.element_type)
                                gState_out[state_gmem_row + v_offset, r] = seed_val
                    elif cutlass.const_expr(cfg.seed_identity):
                        for i in cutlass.range_constexpr(num_ldtms):
                            for k in cutlass.range_constexpr(32):
                                diag = cutlass.Float32(1.0) if state_gmem_row == i * ldtm_width + k else cutlass.Float32(0.0)
                                if state_row_valid:
                                    gState_out[state_gmem_row, i * ldtm_width + k] = diag.to(cfg.state_dtype)
                    else:
                        for i in cutlass.range_constexpr(num_ldtms):
                            for k in cutlass.range_constexpr(32):
                                if state_row_valid:
                                    gState_out[state_gmem_row + v_offset, i * ldtm_width + k] = cutlass.Float32(0.0).to(cfg.state_dtype)

        tile_idx = next_tile

    bars.mb_tmem_done[0].arrive()

    if cutlass.const_expr(cfg.enable_checkpoints):
        for _ in range(cfg.smem_checkpoint_stages):
            checkpoint_stage = checkpoint_cnt % cfg.smem_checkpoint_stages
            checkpoint_phase_done = cutlass.Int32(1) ^ ((checkpoint_cnt // cfg.smem_checkpoint_stages) & cutlass.Int32(1))
            bars.mb_checkpoint_tmastg_done[checkpoint_stage].wait(checkpoint_phase_done)
            checkpoint_cnt = checkpoint_cnt + 1


@cute.jit
def build_descs_body(
    widx,
    base_k,
    base_v,
    base_checkpoint,
    base_tinv,
    desc_workspace: cute.Tensor,
    cu_seqlens: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    state_checkpoints_out: Optional[cute.Tensor],
    tinv: Optional[cute.Tensor],
    n_batch: cutlass.Int32,
    checkpoint_every_n: cutlass.Int32,
    b_t: cutlass.Constexpr[int],
    expand_num: cutlass.Constexpr[int],
    k_slots: cutlass.Constexpr[int] = 1,
    v_slots: cutlass.Constexpr[int] = 1,
    checkpoint_row_base=None,
    piece_seq=None,
) -> None:
    """Per-batch descriptor-array build, one warp per array (the tinv array on the K warp). Runs inside the
    prologue kernel after its order pass; warps past the array count fall
    through the widx guards."""
    arr_words = n_batch * cutlass.Int32(TENSOR_MAP_QWORDS)
    family_arrays = 1 if b_t % expand_num == 0 else expand_num + 1
    desc_k_arr = cute.make_tensor(desc_workspace.iterator, cute.make_layout((family_arrays * arr_words,), stride=(1,)))
    desc_v_arr = cute.make_tensor(desc_workspace.iterator + family_arrays * arr_words, cute.make_layout((family_arrays * arr_words,), stride=(1,)))
    desc_checkpoint_arr = cute.make_tensor(desc_workspace.iterator + (2 * family_arrays) * arr_words, cute.make_layout((arr_words,), stride=(1,)))
    desc_tinv_arr = cute.make_tensor(desc_workspace.iterator + (2 * family_arrays + 1) * arr_words, cute.make_layout((arr_words,), stride=(1,)))

    if widx == 0:
        emit_family_descs(base_k, desc_k_arr, cu_seqlens, k, n_batch, b_t, k_slots, expand_num, lanes=32)
        if cutlass.const_expr(tinv is not None):
            emit_tile_seq_descs(base_tinv, desc_tinv_arr, cu_seqlens, tinv, n_batch, b_t, 3, expand_num, lanes=32, piece_seq=piece_seq)
        nvvm.fence_proxy_release(nvvm.MemScope.GPU, from_proxy=nvvm.Proxy.GENERIC, to_proxy=nvvm.Proxy.TENSORMAP)
    if widx == 1:
        emit_family_descs(base_v, desc_v_arr, cu_seqlens, v, n_batch, b_t, v_slots, expand_num, lanes=32)
        nvvm.fence_proxy_release(nvvm.MemScope.GPU, from_proxy=nvvm.Proxy.GENERIC, to_proxy=nvvm.Proxy.TENSORMAP)
    if cutlass.const_expr(state_checkpoints_out is not None):
        if widx == 2:
            emit_checkpoint_seq_descs(
                base_checkpoint,
                desc_checkpoint_arr,
                cu_seqlens,
                state_checkpoints_out,
                n_batch,
                checkpoint_every_n,
                2,
                expand_num,
                lanes=32,
                row_base=checkpoint_row_base,
            )
            nvvm.fence_proxy_release(nvvm.MemScope.GPU, from_proxy=nvvm.Proxy.GENERIC, to_proxy=nvvm.Proxy.TENSORMAP)


@cute.kernel
def frost_gdn_recompute_prologue(
    run_order: cutlass.Constexpr[bool],
    order_gen: cutlass.Constexpr[bool],
    gen_intervals: cutlass.Constexpr[bool],
    b_t: cutlass.Constexpr[int],
    expand_num: cutlass.Constexpr[int],
    tiles_per_head: cutlass.Constexpr[int],
    base_k: cutlass.GridConstant[tma.TensorMap],
    base_v: cutlass.GridConstant[tma.TensorMap],
    base_checkpoint: cutlass.GridConstant[tma.TensorMap],
    base_tinv: cutlass.GridConstant[tma.TensorMap],
    desc_workspace: cute.Tensor,
    cu_seqlens: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    gate: cute.Tensor,
    state_checkpoints_out: Optional[cute.Tensor],
    tinv: Optional[cute.Tensor],
    mStaging: Optional[cute.Tensor],
    mCount: cute.Tensor,
    mWorkItems: cute.Tensor,
    mScheduler: Optional[cute.Tensor],
    n_batch: cutlass.Int32,
    checkpoint_every_n: cutlass.Int32,
    seed_span_chunks: cutlass.Int32,
    k_slots: cutlass.Constexpr[int] = 1,
    v_slots: cutlass.Constexpr[int] = 1,
    mItemLimit: Optional[cute.Tensor] = None,
    gate_sms: cutlass.Constexpr[int] = 0,
) -> None:
    """Two-CTA prologue. Block 0 owns the item phase: under ``run_order`` this
    kernel is the first work-item-table consumer, so it LPT-orders the table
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
    if bidx == cutlass.Int32(0):
        if cutlass.const_expr(gen_intervals):
            n_heads_out = cutlass.Int32(gate.shape[1])
            if cutlass.const_expr(tiles_per_head > 1):
                n_heads_out = n_heads_out * cutlass.Int32(tiles_per_head)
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
                expand_num,
            )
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
        build_descs_body(
            widx,
            base_k,
            base_v,
            base_checkpoint,
            base_tinv,
            desc_workspace,
            cu_seqlens,
            k,
            v,
            state_checkpoints_out,
            tinv,
            n_batch,
            checkpoint_every_n,
            b_t,
            expand_num,
            k_slots=k_slots,
            v_slots=v_slots,
        )


@cute.jit
def base_descriptors(
    io_dtype: cutlass.Constexpr,
    b_t: cutlass.Constexpr[int],
    k: cute.Tensor,
    v: cute.Tensor,
    state_checkpoints_out: Optional[cute.Tensor],
    tinv: cute.Tensor,
    tiles_per_head: cutlass.Constexpr[int] = 1,
    expand_num: cutlass.Constexpr[int] = 1,
    k_slots: cutlass.Constexpr[int] = 1,
    v_slots: cutlass.Constexpr[int] = 1,
):
    """The whole-tensor TMA descriptors (K, V, checkpoints, the T-pass tiles) the prologue's per-batch arrays are built from;
    K and V as the (dim, head, slot, token) family base maps over their (token, slot, head, dim) views."""
    k = expanded_view(k, k_slots, expand_num)
    v = expanded_view(v, v_slots, expand_num)
    h_k = k.shape[2]
    h_v = v.shape[2]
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

    base_desc_checkpoint = base_desc_v
    if cutlass.const_expr(state_checkpoints_out is not None):
        d_v_state = state_checkpoints_out.shape[2]
        d_k_state = state_checkpoints_out.shape[3]
        checkpoint_box_elems = 128 // (state_checkpoints_out.element_type.width // 8)
        checkpoint_view = cute.make_tensor(
            state_checkpoints_out.iterator,
            cute.make_layout(
                (d_k_state, d_v_state, state_checkpoints_out.shape[0], state_checkpoints_out.shape[1]),
                stride=(state_checkpoints_out.stride[3], state_checkpoints_out.stride[2], state_checkpoints_out.stride[0], state_checkpoints_out.stride[1]),
            ),
        )
        base_desc_checkpoint = tma.create_tensor_map_tiled_from_view(
            checkpoint_view, box_dims=(checkpoint_box_elems, d_v_state // tiles_per_head, 1, 1), stride_order=(0, 1, 2, 3), swizzle=swizzle_128b
        )

    tinv_tiles = cute.make_tensor(
        tinv.iterator,
        cute.make_layout((tinv.shape[0], tinv.shape[1], tinv.shape[2], tinv.shape[3]), stride=(tinv.stride[0], tinv.stride[1], tinv.stride[2], 1)),
    )
    base_desc_tinv = tma.create_tensor_map_tiled_from_view(tinv_tiles, box_dims=(1, 1, bt, bt), stride_order=(3, 2, 1, 0), swizzle=swizzle_128b)
    return base_desc_k, base_desc_v, base_desc_checkpoint, base_desc_tinv


@cute.jit
def prologue(
    io_dtype: cutlass.Constexpr,
    b_t: cutlass.Constexpr[int],
    run_order: cutlass.Constexpr[bool],
    order_gen: cutlass.Constexpr[bool],
    gen_intervals: cutlass.Constexpr[bool],
    expand_num: cutlass.Constexpr[int],
    k: cute.Tensor,
    v: cute.Tensor,
    gate: cute.Tensor,
    cu_seqlens: cute.Tensor,
    state_checkpoints_out: Optional[cute.Tensor],
    work_item_staging: Optional[cute.Tensor],
    work_count: cute.Tensor,
    work_items: cute.Tensor,
    scheduler_all: Optional[cute.Tensor],
    checkpoint_every_n: cutlass.Int32,
    seed_span_chunks: cutlass.Int32,
    tinv: cute.Tensor,
    tensormap_workspace: cute.Tensor,
    stream: cuda.CUstream,
    tiles_per_head: cutlass.Constexpr[int] = 1,
    k_slots: cutlass.Constexpr[int] = 1,
    v_slots: cutlass.Constexpr[int] = 1,
    item_limit_word: Optional[cute.Tensor] = None,
    gate_sms: cutlass.Constexpr[int] = 0,
):
    """One-launch prologue: LPT-order the work items (with ``run_order``, when
    this kernel is the backward pair's first table consumer) and build the 3
    per-batch TMA-descriptor arrays (K, V, checkpoints) into
    ``tensormap_workspace``."""
    batch_size = cu_seqlens.shape[0] - 1
    base_desc_k, base_desc_v, base_desc_checkpoint, base_desc_tinv = base_descriptors(
        io_dtype, b_t, k, v, state_checkpoints_out, tinv, tiles_per_head, expand_num, k_slots=k_slots, v_slots=v_slots
    )
    frost_gdn_recompute_prologue(
        run_order,
        order_gen,
        gen_intervals,
        b_t,
        expand_num,
        tiles_per_head,
        base_desc_k,
        base_desc_v,
        base_desc_checkpoint,
        base_desc_tinv,
        tensormap_workspace,
        cu_seqlens,
        k,
        v,
        gate,
        state_checkpoints_out,
        tinv,
        work_item_staging,
        work_count,
        work_items,
        scheduler_all,
        cutlass.Int32(batch_size),
        checkpoint_every_n,
        seed_span_chunks,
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
    state_in: Optional[cute.Tensor],
    composed: Optional[cute.Tensor],
    state_out: Optional[cute.Tensor],
    seed_state_checkpoints: Optional[cute.Tensor],
    tinv: cute.Tensor,
    work_items: Optional[cute.Tensor],
    work_count: Optional[cute.Tensor],
    scheduler_counter: cute.Tensor,
    checkpoint_every_n_tokens: cutlass.Int32,
    seed_every_n_tokens: cutlass.Int32,
    tensormap_workspace: cute.Tensor,
    stream: cuda.CUstream,
    seed_row_base: Optional[cute.Tensor] = None,
):
    batch_size = cu_seqlens.shape[0] - 1
    heads_out = cutlass.Int32(gate.shape[1])
    if cutlass.const_expr(cfg.tiles_per_head > 1):
        heads_out = heads_out * cutlass.Int32(cfg.tiles_per_head)
    k = expanded_view(k, cfg.k_slots, cfg.expand_num)
    v = expanded_view(v, cfg.v_slots, cfg.expand_num)
    k_ratio = cute.FastDivmodDivisorV2(heads_out // cutlass.Int32(k.shape[2]))
    v_ratio = cute.FastDivmodDivisorV2(heads_out // cutlass.Int32(v.shape[2]))
    if cutlass.const_expr(cfg.v_is_zero):
        v_ratio = cute.FastDivmodDivisorV2(cutlass.Int32(1))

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
    if cutlass.const_expr(state_out is not None):
        state_out = cute.make_tensor(
            state_out.iterator,
            cute.make_layout(
                (state_out.shape[2], state_out.shape[3], state_out.shape[1], state_out.shape[0]),
                stride=(state_out.stride[2], state_out.stride[3], state_out.stride[1], state_out.stride[0]),
            ),
        )
    if cutlass.const_expr(seed_state_checkpoints is not None):
        seed_state_checkpoints = cute.make_tensor(
            seed_state_checkpoints.iterator,
            cute.make_layout(
                (seed_state_checkpoints.shape[2], seed_state_checkpoints.shape[3], seed_state_checkpoints.shape[1], seed_state_checkpoints.shape[0]),
                stride=(seed_state_checkpoints.stride[2], seed_state_checkpoints.stride[3], seed_state_checkpoints.stride[1], seed_state_checkpoints.stride[0]),
            ),
        )

    # ---- SMEM sizing: per-buffer element cosizes -------------------------------------
    bytes_per_element = cfg.io_dtype.width // 8
    kq_tile_elements = 2 * cfg.b_t * cfg.d_k
    v_tile_elements = cfg.d_v * cfg.b_t
    tinv_tile_elements = cfg.b_t * cfg.b_t
    cfg.kq_cosize = kq_tile_elements * cfg.smem_kq_stages
    cfg.v_cosize = v_tile_elements * cfg.smem_v_stages
    cfg.t_inv_cosize = tinv_tile_elements * cfg.smem_t_inv_stages
    cfg.checkpoint_cosize = cfg.d_k * cfg.d_v * cfg.smem_checkpoint_stages

    cumsumlog_smem_layout_staged = cute.make_layout((cfg.b_t, 1, cfg.smem_gate_stages))

    cfg.tma_kq_bytes = (kq_tile_elements // 2) * bytes_per_element
    cfg.tma_v_bytes = v_tile_elements * bytes_per_element
    cfg.tma_tinv_bytes = tinv_tile_elements * bytes_per_element

    num_descs = batch_size

    # ---- launch ----------------------------------------------------------------------
    grid_shape = (cutlass.min(cutlass.Int32(cfg.max_active_clusters), cutlass.max(cutlass.Int32(work_items.shape[0]), cutlass.Int32(1))), 1, 1)

    frost_gdn_recompute(
        cfg,
        k_ratio,
        v_ratio,
        gate,
        a_log,
        dt_bias,
        cu_seqlens,
        state_in,
        composed,
        state_out,
        seed_state_checkpoints,
        tinv,
        work_items,
        work_count,
        scheduler_counter,
        checkpoint_every_n_tokens,
        seed_every_n_tokens,
        cumsumlog_smem_layout_staged,
        k,
        v,
        tensormap_workspace,
        cutlass.Int32(num_descs),
        cutlass.Int32(0),
        seed_row_base,
    ).launch(
        grid=grid_shape,
        block=(cfg.threads_per_cta, 1, 1),
        cluster=cfg.cluster_shape_mnk,
        stream=stream,
        use_pdl=USE_PDL,
        min_blocks_per_mp=1,
    )


@cute.kernel
def frost_gdn_recompute(
    cfg: cutlass.Constexpr,
    k_ratio: cute.FastDivmodDivisorV2,
    v_ratio: cute.FastDivmodDivisorV2,
    mGate: cute.Tensor,
    mA_log: Optional[cute.Tensor],
    mDt_bias: Optional[cute.Tensor],
    cu_seqlens: cute.Tensor,
    mState_init: Optional[cute.Tensor],
    mComposed: Optional[cute.Tensor],
    mState_out: Optional[cute.Tensor],
    mSeedCheckpoints: Optional[cute.Tensor],
    mTinv: cute.Tensor,
    mWorkItems: cute.Tensor,
    mCount: cute.Tensor,
    mScheduler: cute.Tensor,
    checkpoint_every_n_tokens: cutlass.Int32,
    seed_every_n_tokens: cutlass.Int32,
    cumsumlog_smem_layout_staged: cute.Layout,
    mK,
    mV,
    tensormap_workspace: cute.Tensor,
    n_desc: cutlass.Int32,
    rz_arg: cutlass.Int32,
    mSeedRowBase: Optional[cute.Tensor],
):
    """Main GDN chunked kernel: warp-specialized dispatch over (batch, head)
    tiles."""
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
    desc_checkpoint_base = desc_base_words + cutlass.Int32(2 * family_arrays) * arr_words
    desc_tinv_base = desc_base_words + cutlass.Int32(2 * family_arrays + 1) * arr_words

    SMEM = cutlass.AddressSpace.smem

    SWZ = 2
    LEAD = 16
    STRIDE = 8 * 128
    KT_LEAD = cfg.b_t * 128
    V_LEAD = cfg.b_t * 128
    if cutlass.const_expr(cfg.enable_checkpoints):
        sCheckpoint_raw = cutlass.Array(
            cfg.io_dtype,
            cfg.checkpoint_cosize,
            space=cutlass.AddressSpace.smem,
            alignment=cfg.buffer_align_bytes,
        )
    else:
        sCheckpoint_raw = None
    sKQ_raw = cutlass.Array(
        cfg.io_dtype,
        cfg.kq_cosize,
        space=cutlass.AddressSpace.smem,
        alignment=cfg.buffer_align_bytes,
    )
    sKQ = SmemTile(
        base=sKQ_raw.data_ptr(),
        elems_per_stage=(cfg.kq_cosize // cfg.smem_kq_stages),
        stages=cfg.smem_kq_stages,
        leading_byte_offset=LEAD,
        stride_byte_offset=STRIDE,
        layout=SWZ,
    )
    sKQ_trans = SmemTile(
        base=sKQ_raw.data_ptr(),
        elems_per_stage=(cfg.kq_cosize // cfg.smem_kq_stages),
        stages=cfg.smem_kq_stages,
        leading_byte_offset=2 * KT_LEAD,
        stride_byte_offset=STRIDE,
        layout=SWZ,
    )
    bars = make_bars(cfg)
    tmem_base_slot = cutlass.Array(cutlass.Int32, 1, space=SMEM, alignment=16)
    sScheduler = cutlass.Array(cutlass.Int32, cfg.scheduler_stages, space=SMEM, alignment=16)
    cumsumlog_raw = cutlass.Array(cutlass.Float32, cute.cosize(cumsumlog_smem_layout_staged), space=SMEM, alignment=128)
    cumprod_raw = cutlass.Array(cutlass.Float32, cute.cosize(cumsumlog_smem_layout_staged), space=SMEM, alignment=128)
    if cutlass.const_expr(cfg.state_io_coalesced):
        sStateXfer_raw = cutlass.Array(
            cfg.state_dtype,
            len(cfg.compute_group_1_warp_ids) * STATE_XFER_ROWS * STATE_XFER_COLS[cfg.state_dtype.width // 8],
            space=SMEM,
            alignment=cfg.buffer_align_bytes,
        )
    else:
        sStateXfer_raw = None
    if cutlass.const_expr(cfg.state_io_coalesced and cfg.seed_checkpoints and mSeedCheckpoints.element_type != cfg.state_dtype):
        sCkptXfer_raw = cutlass.Array(
            mSeedCheckpoints.element_type,
            len(cfg.compute_group_1_warp_ids) * STATE_XFER_ROWS * STATE_XFER_COLS[mSeedCheckpoints.element_type.width // 8],
            space=SMEM,
            alignment=cfg.buffer_align_bytes,
        )
    else:
        sCkptXfer_raw = None
    sTinv_raw = cutlass.Array(
        cfg.io_dtype,
        cfg.t_inv_cosize,
        space=cutlass.AddressSpace.smem,
        alignment=cfg.buffer_align_bytes,
    )
    sTinv = SmemTile(
        base=sTinv_raw.data_ptr(),
        elems_per_stage=(cfg.t_inv_cosize // cfg.smem_t_inv_stages),
        stages=cfg.smem_t_inv_stages,
        leading_byte_offset=LEAD,
        stride_byte_offset=STRIDE,
        layout=SWZ,
    )
    sV_raw = cutlass.Array(
        cfg.io_dtype,
        cfg.v_cosize,
        space=cutlass.AddressSpace.smem,
        alignment=cfg.buffer_align_bytes,
    )
    sV_trans = SmemTile(
        base=sV_raw.data_ptr(),
        elems_per_stage=(cfg.v_cosize // cfg.smem_v_stages),
        stages=cfg.smem_v_stages,
        leading_byte_offset=V_LEAD,
        stride_byte_offset=STRIDE,
        layout=SWZ,
    )
    sCumsumlog = cute.make_tensor(
        cute.make_ptr(cutlass.Float32, cumsumlog_raw.data_ptr().toint(), mem_space=cute.AddressSpace.smem, assumed_align=128),
        cumsumlog_smem_layout_staged,
    )
    sCumprod = cute.make_tensor(
        cute.make_ptr(cutlass.Float32, cumprod_raw.data_ptr().toint(), mem_space=cute.AddressSpace.smem, assumed_align=128),
        cumsumlog_smem_layout_staged,
    )

    # ---- mbarrier init (all threads) -------------------------------------------------
    for s in range(cfg.smem_kq_stages):
        bars.mb_kq_ready[s].init()
        bars.mb_kq_done[s].init()
    for s in range(cfg.smem_v_stages):
        bars.mb_v_ready[s].init()
        bars.mb_v_done[s].init()
    for s in range(cfg.smem_gate_stages):
        bars.mb_gate_ready[s].init()
        bars.mb_gate_done[s].init()
    for s in range(cfg.tmem_state_acc_stages):
        bars.mb_state_acc_ready[s].init()
    bars.mb_k_state_acc_ready[0].init()
    bars.mb_u_acc_ready[0].init()
    for s in range(cfg.smem_t_inv_stages):
        bars.mb_t_inv_ready[s].init()
        bars.mb_t_inv_done[s].init()
    for s in range(cfg.tmem_state_input_stages):
        bars.mb_state_input_ready[s].init()
    for b in (bars.mb_y_input_ready, bars.mb_decay_u_input_ready):
        b[0].init()
    for s in range(cfg.smem_checkpoint_stages):
        bars.mb_checkpoint_tmastg_ready[s].init()
        bars.mb_checkpoint_tmastg_done[s].init()
    for s in range(cfg.scheduler_stages):
        bars.mb_scheduler_ready[s].init()
        bars.mb_scheduler_done[s].init()
    bars.mb_tmem_done[0].init()

    nvvm.fence_mbarrier_init()
    nvvm.barrier_cta_sync()

    # ---- warp specialization ---------------------------------------------------------
    if warp_idx >= cfg.compute_group_1_warp_ids[0] and warp_idx <= cfg.compute_group_1_warp_ids[-1]:
        compute1_warp_group(
            cfg,
            total_tiles,
            bidx,
            num_ctas,
            cu_seqlens,
            mWorkItems,
            tidx,
            warp_idx=warp_idx,
            tmem_base_slot=tmem_base_slot,
            sV_trans=sV_trans,
            sCumsumlog=sCumsumlog,
            sCumprod=sCumprod,
            sCheckpoint_raw=sCheckpoint_raw,
            sStateXfer_raw=sStateXfer_raw,
            sCkptXfer_raw=sCkptXfer_raw,
            mState_init=mState_init,
            mComposed=mComposed,
            mState_out=mState_out,
            mSeedCheckpoints=mSeedCheckpoints,
            checkpoint_every_n_tokens=checkpoint_every_n_tokens,
            seed_every_n_tokens=seed_every_n_tokens,
            sScheduler=sScheduler,
            bars=bars,
            rz=rz,
            mSeedRowBase=mSeedRowBase,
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
            sKQ=sKQ,
            sKQ_trans=sKQ_trans,
            sTinv=sTinv,
            sScheduler=sScheduler,
            bars=bars,
            rz=rz,
        )

    elif warp_idx == cfg.tma_kv_warp_id:
        tmaldg_warp(
            cfg,
            total_tiles,
            bidx,
            num_ctas,
            cu_seqlens,
            mWorkItems,
            sKQ_raw=sKQ_raw,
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
        )

    if warp_idx == cfg.epilogue_warp_id:
        tmastg_warp(
            cfg,
            total_tiles,
            bidx,
            num_ctas,
            cu_seqlens,
            mWorkItems,
            checkpoint_every_n_tokens=checkpoint_every_n_tokens,
            tidx=tidx,
            sCheckpoint_raw=sCheckpoint_raw,
            desc_checkpoint_base=desc_checkpoint_base,
            sScheduler=sScheduler,
            bars=bars,
            rz=rz,
        )


@dataclass
class GdnRecomputeCfg:
    """Per-compile GDN kernel knob, built by ``build_cfg``.

    The per-compile parameters (dtypes, GQA, state flags) are the
    ``cute.compile`` cache keys; the rest is derived from the module-global
    ``CFG`` constants.  ``host`` stamps the shape-derived fields at trace
    time.  Passed ``cfg``-first (a ``cutlass.Constexpr``) into ``host`` /
    ``kernel`` and every warp body.
    """

    io_dtype: Type[cutlass.Numeric]
    acc_dtype: Type[cutlass.Numeric]
    state_dtype: Type[cutlass.Numeric]
    max_active_clusters: int
    use_initial_state: bool
    store_final_state: bool
    enable_checkpoints: bool
    d_k: int
    d_v: int
    seed_checkpoints: bool = False
    log_gate: bool = False
    safe_gate: bool = False
    seed_identity: bool = False
    v_is_zero: bool = False
    tiles_per_head: int = 1
    state_table: bool = True
    has_composed: bool = False
    state_io_coalesced: bool = False
    state_live_lanes: int = 32
    scheduler_stages: int = CFG.SMEM_SCHEDULER_STAGES

    # ---- fixed constants stamped from CFG at build time ------------------------------
    b_t: int = CFG.B_T
    expand_num: int = 1
    k_slots: int = 1
    v_slots: int = 1
    compute_group_1_warp_ids: Tuple[int, ...] = CFG.COMPUTE_GROUP_1_WARP_IDS
    load_gate_warp_id: int = CFG.LOAD_GATE_WARP_ID
    tma_kv_warp_id: int = CFG.TMA_KV_WARP_ID
    tcgen05_mma_warp_id: int = CFG.TCGEN05_MMA_WARP_ID
    epilogue_warp_id: int = CFG.EPILOGUE_WARP_ID
    num_regs_compute_group_1: int = CFG.NUM_REGS_COMPUTE_GROUP_1
    num_regs_other: int = CFG.NUM_REGS_OTHER
    threads_per_warp: int = CFG.THREADS_PER_WARP
    threads_per_cta: int = 0
    cluster_shape_mnk: Tuple[int, int, int] = CFG.CLUSTER_SHAPE_MNK

    # ---- named barrier slots (ids 1-4; 0 is the CTA-wide sync) -----------------------
    tmem_lifecycle_barrier_id: int = 1
    tmem_user_threads: int = 0

    # ---- SMEM / TMEM stage counts + TMEM column offsets ------------------------------
    smem_kq_stages: int = CFG.SMEM_KQ_STAGES
    smem_v_stages: int = CFG.SMEM_V_STAGES
    smem_t_inv_stages: int = CFG.SMEM_T_INV_STAGES
    smem_checkpoint_stages: int = 1
    smem_gate_stages: int = CFG.SMEM_GATE_STAGES
    tmem_state_acc_stages: int = CFG.TMEM_KV_ACC_STAGES
    tmem_state_input_stages: int = CFG.TMEM_STATE_INP_STAGES
    tmem_cg1_acc_stages: int = CFG.TMEM_CG1_ACC_STAGES
    tmem_state_acc_offset: int = 0
    tmem_state_input_offset: int = 0
    tmem_cg1_acc_offset: int = 0
    tmem_y_decay_u_input_offset: int = 0
    buffer_align_bytes: int = CFG.BUFFER_ALIGN_BYTES

    # ---- stamped by host at trace time (shape-derived) -------------------------------
    kq_cosize: int = 0
    v_cosize: int = 0
    t_inv_cosize: int = 0
    checkpoint_cosize: int = 0
    tma_kq_bytes: int = 0
    tma_v_bytes: int = 0
    tma_tinv_bytes: int = 0
    single_wave: bool = False


def build_cfg(
    io_dtype: Type[cutlass.Numeric],
    state_dtype: Type[cutlass.Numeric],
    *,
    max_active_clusters: int,
    use_initial_state: bool,
    store_final_state: bool = True,
    enable_checkpoints: bool = False,
    seed_checkpoints: bool = False,
    log_gate: bool = False,
    safe_gate: bool = False,
    seed_identity: bool = False,
    v_is_zero: bool = False,
    d_k: int,
    d_v: int,
    expand_num: int = 1,
    k_slots: int = 1,
    v_slots: int = 1,
    tiles_per_head: int = 1,
    state_table: Optional[bool] = None,
    has_composed: bool = False,
) -> GdnRecomputeCfg:
    """Build the per-compile ``GdnRecomputeCfg`` (io_dtype in {Float16, BFloat16}; acc is
    always Float32).  ``tiles_per_head`` > 1 runs every gate head as ``tiles_per_head`` tiles of ``d_v`` value columns each."""
    cfg = GdnRecomputeCfg(
        io_dtype=io_dtype,
        acc_dtype=cutlass.Float32,
        state_dtype=state_dtype,
        max_active_clusters=max_active_clusters,
        use_initial_state=use_initial_state,
        state_table=use_initial_state if state_table is None else bool(state_table),
        has_composed=bool(has_composed),
        store_final_state=store_final_state,
        enable_checkpoints=enable_checkpoints,
        seed_checkpoints=seed_checkpoints,
        log_gate=log_gate,
        safe_gate=safe_gate,
        seed_identity=seed_identity,
        v_is_zero=v_is_zero,
        d_k=d_k,
        d_v=d_v,
        expand_num=expand_num,
        k_slots=k_slots,
        v_slots=v_slots,
        tiles_per_head=tiles_per_head,
    )
    cfg.smem_checkpoint_stages = 1
    if enable_checkpoints:
        cfg.smem_kq_stages = 3
    if not (use_initial_state or seed_identity):
        cfg.num_regs_compute_group_1 = 232
        cfg.num_regs_other = 48
    cfg.state_live_lanes = 32 if d_v == 128 else 16
    cfg.state_io_coalesced = bool(state_dtype == cutlass.Float32 and d_k % 32 == 0 and d_v in (64, 128))
    n_cg1 = len(cfg.compute_group_1_warp_ids)
    cfg.threads_per_cta = cfg.threads_per_warp * (4 + n_cg1)
    cfg.tmem_user_threads = cfg.threads_per_warp * (1 + n_cg1)
    cfg.tmem_state_acc_offset = 0
    cfg.tmem_state_input_offset = cfg.tmem_state_acc_offset + cfg.tmem_state_acc_stages * cfg.d_k
    cfg.tmem_cg1_acc_offset = cfg.tmem_state_input_offset + cfg.tmem_state_input_stages * (cfg.d_k // 2)
    cfg.tmem_y_decay_u_input_offset = cfg.tmem_cg1_acc_offset + cfg.tmem_cg1_acc_stages * cfg.b_t
    return cfg


TENSORMAP_DESC_ARRAYS = 4  # per-batch runtime TMA descriptors: K, V, checkpoints, tinv (K and V as families)
TENSORMAP_FAMILY_OPERANDS = 2  # K and V: expand_num + 1 descriptor arrays each when expand_num does not divide b_t


# ---------------------------------------------------------------------------


@functools.cache
def get_compiled_cache(
    io_dtype_str: str,
    state_dtype_str: str,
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
    store_final_state: bool,
    enable_checkpoints: bool,
    seed_checkpoints: bool,
    log_gate: bool,
    safe_gate: bool,
    seed_identity: bool,
    v_is_zero: bool,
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
    store_final_state: bool,
    enable_checkpoints: bool,
    seed_checkpoints: bool = False,
    log_gate: bool = False,
    safe_gate: bool = False,
    seed_identity: bool = False,
    v_is_zero: bool = False,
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
    state_in_cute,
    state_out_cute,
    seed_checkpoints_cute=None,
    composed_cute=None,
    state_table: Optional[bool] = None,
    has_composed: bool = False,
    tinv_cute,
    work_items_cute=None,
    work_count_cute=None,
    scheduler_counter_cute=None,
    checkpoint_every_n_tokens,
    seed_every_n_tokens,
    workspace_cute,
    stream,
):
    """JIT-compile the chunked GDN recompute kernel for one static config."""
    cfg = build_cfg(
        io_dtype,
        state_dtype,
        max_active_clusters=num_sm,
        use_initial_state=use_initial_state,
        store_final_state=store_final_state,
        enable_checkpoints=enable_checkpoints,
        seed_checkpoints=seed_checkpoints,
        log_gate=log_gate,
        safe_gate=safe_gate,
        seed_identity=seed_identity,
        v_is_zero=v_is_zero,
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
        state_in_cute,
        composed_cute,
        state_out_cute,
        seed_checkpoints_cute,
        tinv_cute,
        work_items_cute,
        work_count_cute,
        scheduler_counter_cute,
        checkpoint_every_n_tokens,
        seed_every_n_tokens,
        workspace_cute,
        stream,
        options="--enable-tvm-ffi --opt-level 2",
    )


def chunk_gdn_recompute(
    k,
    v,
    gate,
    cu_seqlens,
    initial_state,
    output_state,
    checkpoint_every_n_tokens: int = 0,
    output_state_checkpoints=None,
    seed_state_checkpoints=None,
    seed_every_n_tokens: int = 0,
    seed_span_tokens: int = 0,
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
    seed_identity: bool = False,
    v_is_zero: bool = False,
    *,
    tinv,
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
    """Execute the chunked GDN recompute kernel (state/checkpoint-only,
    THD / varlen entry).

    All tensors are DLPack-compatible CUDA tensors on the same device with a
    stride-1 innermost dim (outer strides are runtime arguments).  Compile-cache-and-replay: the kernel is compiled once per static
    config (dtypes, head counts, state flags) and replayed afterwards.

    Args:
        k: ``(total_tokens, HK, DK)`` float16/bfloat16
        v: ``(total_tokens, HV, DV)`` float16/bfloat16, or None with ``v_is_zero``
        gate: ``(total_tokens, HO)`` float32, forget gate, raw linear
            alpha, or the natural-log decay when ``log_gate``, or raw logits
            when ``safe_gate``, which applies the safe-gate transform
            ``-exp(a_log) * softplus(gate + dt_bias)``
        cu_seqlens: ``(num_seqs + 1,)`` int32
        initial_state: ``(num_seqs, HO, DK, DK)`` float32/bfloat16, or None (the caller's own state table)
        composed: ``(1, HO, DK, DV)`` float32 or None: the context-parallel boundary state that sequence 0 starts from in
            place of its ``initial_state`` row; the other sequences keep their table row, or start from zero without a table
        output_state: ``(num_seqs, HO, DK, DK)`` float32/bfloat16, or None
        checkpoint_every_n_tokens: emit a checkpoint entry every N tokens (0 = off)
        output_state_checkpoints: ``(total_checkpoints, HO, DK, DK)`` io dtype, or None.  Entry j is the
            state AT token boundary ``j * N`` per sequence (row 0 is the state
            entering the sequence); the end-of-sequence state is only
            ``output_state`` (fp32-capable).  With ``N == B_T`` this is the
            per-chunk checkpoint series the backward pass consumes.
        work_items: ``(max_items, 8)`` int32 work-item table from
            ``common/split_k.py`` (REQUIRED; an uncut table row is the whole
            (b, h) sequence).  Each item computes chunks ``[compute_start, write_end)``
            and writes checkpoints only for ``[write_start, write_end)``.
        work_count: ``(1,)`` int32 device-side item count (REQUIRED)
        log_gate: ``gate`` holds natural-log decay values; the gate warp
            rescales them by 1/ln2 into its log2 domain
        safe_gate: interpret ``gate`` through the safe-gate transform
        a_log: ``(HO,)`` float32/bf16/fp16 safe-gate per-head log-amplitude, or None for unit amplitude
        dt_bias: ``(HO,)`` float32/bf16/fp16 safe-gate per-head bias, or None for zero bias
        seed_identity: seed the chunk-0 state with the identity matrix
            in-kernel (no ``initial_state`` tensor; requires DK == DV).  With
            ``v_is_zero`` the run returns the span transition matrix
            ``M_buf = M^T`` (stored domain: ``X_final = X_init @ M_buf + X_H``).
        v_is_zero: treat the value tensor as identically zero: ``v`` is never
            read (pass None; any same-io-dtype tensor is accepted for replay
            plumbing), the V TMA loads and SMEM reads are compiled out, and
            the residual becomes ``Y = -(decay .* K S)``.  Every GEMM still
            runs; the state is (HO, DK, DK)-shaped.
        tinv: ``(tinv_rows, HO, B_T, B_T)`` io dtype, the chunk-factor tiles of
            ``gdn_tinv_f16.chunk_gdn_tinv`` (same k / gate / beta / cu_seqlens /
            expand_num), TMA-loaded one tile per chunk through their per-batch tensor map (REQUIRED)
        expand_num: multiply every device-side ``cu_seqlens`` value by this
            factor (GDP's ``num_householder``-expanded timeline; 1 = off)
        tiles_per_head: tiles per gate head (2 = the d_v split: two CTAs per (sequence, head), each owning half of d_v)
        workspace: ``(>= tensormap_workspace_bytes(module, B) // 8,)`` int64,
            128-byte aligned; holds the per-(b,h) TMA descriptors (contents
            managed here, reuse the same buffer across calls)
        stream: CUDA stream handle (``cudaStream_t`` as an int)
    """
    DK = k.shape[-1]
    if v_is_zero:
        if checkpoint_every_n_tokens > 0 or seed_state_checkpoints is not None:
            raise ValueError("v_is_zero does not support checkpoint staging")
        v = k if v is None else v
        DV = DK
    else:
        DV = v.shape[-1]
    if seed_identity:
        if initial_state is not None or composed is not None:
            raise ValueError("seed_identity replaces initial_state and the composed state; pass one or the other")
        if DK != DV:
            raise ValueError("seed_identity requires a square (DK, DK) state")
        if checkpoint_every_n_tokens > 0 or seed_state_checkpoints is not None:
            raise ValueError("seed_identity does not support checkpoint staging")
    cu_seqlens.shape[0] - 1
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
    run_order = bool(order_in_prologue)
    order_gen = work_item_scratch is None
    if run_order and scheduler_all is None:
        raise ValueError("order_in_prologue requires scheduler_all (the prologue zeroes both consumers' scheduler rings)")
    if tinv is None:
        raise ValueError("chunk_gdn_recompute: tinv (the chunk-factor tiles of gdn_tinv_f16) is required")
    if not safe_gate:
        a_log = None
        dt_bias = None
    io_dtype = get_dtype(k.dtype)

    if initial_state is not None:
        state_dtype_src = initial_state.dtype
    elif output_state is not None:
        state_dtype_src = output_state.dtype
    else:
        state_dtype_src = None
    state_dtype = get_dtype(state_dtype_src) if state_dtype_src is not None else cutlass.Float32

    cu_stream = cuda.CUstream(int(stream))
    k_slots = family_slots(k, expand_num, 3)
    v_slots = family_slots(v, expand_num, 3)
    cache = get_compiled_cache(
        str(k.dtype),
        str(state_dtype_src),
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
        store_final_state,
        enable_checkpoints,
        seed_checkpoints,
        log_gate,
        safe_gate,
        seed_identity,
        v_is_zero,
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

        tinv_cute = from_dlpack(tinv, assumed_align=128).mark_layout_dynamic(leading_dim=3)

        workspace_cute = from_dlpack(workspace, assumed_align=128).mark_layout_dynamic()

        work_items_cute = from_dlpack(work_items, assumed_align=16)
        work_items_cute.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1), divisibility=1)
        work_count_cute = from_dlpack(work_count, assumed_align=4).mark_layout_dynamic()

        scheduler_counter_cute = from_dlpack(scheduler_counter, assumed_align=4).mark_layout_dynamic()

        cache["compiled"] = compile(
            io_dtype,
            state_dtype,
            use_initial_state,
            store_final_state,
            enable_checkpoints,
            seed_checkpoints,
            log_gate,
            safe_gate,
            seed_identity,
            v_is_zero,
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
            state_in_cute=state_in_cute,
            state_out_cute=state_out_cute,
            seed_checkpoints_cute=seed_checkpoints_cute,
            composed_cute=composed_cute,
            state_table=state_table,
            has_composed=has_composed,
            tinv_cute=tinv_cute,
            work_items_cute=work_items_cute,
            work_count_cute=work_count_cute,
            scheduler_counter_cute=scheduler_counter_cute,
            checkpoint_every_n_tokens=checkpoint_every_n_tokens,
            seed_every_n_tokens=seed_every_n_tokens,
            workspace_cute=workspace_cute,
            stream=cu_stream,
        )

    compiled = cache["compiled"]

    if own_prologue and "prologue" not in cache:
        k_placeholder = from_dlpack(k, assumed_align=16).mark_layout_dynamic(leading_dim=len(k.shape) - 1)
        v_placeholder = from_dlpack(v, assumed_align=16).mark_layout_dynamic(leading_dim=len(v.shape) - 1)
        gate_placeholder = from_dlpack(gate, assumed_align=16).mark_layout_dynamic(leading_dim=1)
        cu_placeholder = from_dlpack(cu_seqlens, assumed_align=8 if str(cu_seqlens.dtype).endswith("int64") else 4).mark_layout_dynamic()
        checkpoints_placeholder = None
        if enable_checkpoints:
            checkpoints_placeholder = from_dlpack(output_state_checkpoints, assumed_align=16).mark_layout_dynamic(leading_dim=3)
        staging_placeholder = None
        if not order_gen:
            staging_placeholder = from_dlpack(work_item_scratch, assumed_align=16)
            staging_placeholder.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1), divisibility=1)
        work_count_placeholder = from_dlpack(work_count, assumed_align=4).mark_layout_dynamic()
        work_items_placeholder = from_dlpack(work_items, assumed_align=16)
        work_items_placeholder.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1), divisibility=1)
        scheduler_all_placeholder = None
        if run_order or gen_intervals:
            scheduler_all_placeholder = from_dlpack(scheduler_all, assumed_align=4).mark_layout_dynamic()
        workspace_placeholder = from_dlpack(workspace, assumed_align=128).mark_layout_dynamic()
        tinv_placeholder = from_dlpack(tinv, assumed_align=128).mark_layout_dynamic(leading_dim=3)
        cache["prologue"] = cute.compile(
            prologue,
            io_dtype,
            CFG.B_T,
            run_order,
            order_gen,
            gen_intervals,
            expand_num,
            k_placeholder,
            v_placeholder,
            gate_placeholder,
            cu_placeholder,
            checkpoints_placeholder,
            staging_placeholder,
            work_count_placeholder,
            work_items_placeholder,
            scheduler_all_placeholder,
            cutlass.Int32(checkpoint_every_n_tokens),
            cutlass.Int32((seed_span_tokens or seed_every_n_tokens) // CFG.B_T),
            tinv_placeholder,
            workspace_placeholder,
            cu_stream,
            tiles_per_head,
            k_slots,
            v_slots,
            from_dlpack(item_limit_word, assumed_align=16).mark_layout_dynamic() if item_limit_word is not None else None,
            options="--enable-tvm-ffi --opt-level 2",
        )
    if own_prologue:
        cache["prologue"](
            k,
            v,
            gate,
            cu_seqlens,
            output_state_checkpoints if enable_checkpoints else None,
            work_item_scratch if not order_gen else None,
            work_count,
            work_items,
            scheduler_all if (run_order or gen_intervals) else None,
            checkpoint_every_n_tokens,
            (seed_span_tokens or seed_every_n_tokens) // CFG.B_T,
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
        initial_state,
        composed,
        output_state,
        seed_state_checkpoints,
        tinv,
        work_items,
        work_count,
        scheduler_counter,
        checkpoint_every_n_tokens,
        seed_every_n_tokens,
        workspace,
        cu_stream,
    )
    return cache


def run_recompute(
    cache,
    k,
    v,
    gate,
    cu_seqlens,
    initial_state,
    output_state,
    output_state_checkpoints,
    work_items,
    work_count,
    scheduler_counter,
    scheduler_all,
    work_item_scratch,
    tensormap_workspace,
    checkpoint_every_n_tokens,
    stream,
    a_log=None,
    dt_bias=None,
    seed_state_checkpoints=None,
    seed_every_n_tokens=0,
    seed_span_tokens=0,
    *,
    tinv,
    own_prologue=True,
    composed=None,
    item_limit_word=None,
) -> None:
    """Replay the compiled plan: the prologue launch, then the main launch.
    The caller owns the contract, which the plan validated at build, so
    nothing here raises."""
    cu_stream = cuda.CUstream(int(stream))
    if own_prologue:
        cache["prologue"](
            k,
            v,
            gate,
            cu_seqlens,
            output_state_checkpoints,
            work_item_scratch,
            work_count,
            work_items,
            scheduler_all,
            checkpoint_every_n_tokens,
            (seed_span_tokens or seed_every_n_tokens) // CFG.B_T,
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
        initial_state,
        composed,
        output_state,
        seed_state_checkpoints,
        tinv,
        work_items,
        work_count,
        scheduler_counter,
        checkpoint_every_n_tokens,
        seed_every_n_tokens,
        tensormap_workspace,
        cu_stream,
    )


frost_gdn_recompute_prologue.set_name_prefix("cudnn", remove_cutlass_symbol=False)
frost_gdn_recompute.set_name_prefix("cudnn", remove_cutlass_symbol=False)
