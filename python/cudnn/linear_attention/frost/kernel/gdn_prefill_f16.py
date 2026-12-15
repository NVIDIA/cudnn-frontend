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
Chunked Gated Delta Net (GDN) prefill kernel for SM100 / SM103 / SM107 (Cutlass primitives)
with optional per-chunk state-checkpoint output.

Algorithm overview (per chunk c, tokens [cC, (c+1)C)):
  Inputs : Q[BT,DK], K[BT,DK], V[BT,DV], Gate[BT] (scalar gate), Beta[BT] (scalar LR)
  State  : S_prev[DK,DV]  (recurrent state, held in TMEM)

  Preprocessing (gate warp; T_pairwise in compute group 0 registers):
    cumsumlog[t]     = sum_{l=0}^{t} log(gate_l)              cumulative log of gates
    cumprod[t]       = exp(cumsumlog[t])                       cumulative product of gates
    T_pairwise[i,j]  = cumprod[i] / cumprod[j]  (i>=j)       inter-token transfer weights
    (stored in registers; 128 regs/thread)

  QK GEMM        : W_qk[BT,BT]  = Q  @ K^T       (output attention scores)
  K*state GEMM   : KS[BT,DV] = K  @ S_prev    (key applied to state)
  Q*state GEMM   : QS[BT,DV] = Q  @ S_prev    (inter-chunk output, before T scaling)
  U GEMM         : U[BT,DV]  = T_inv @ Y       (corrected value vectors)
                   where T_inv = (I + M_kk)^{-1},  M_kk[i,j] = T[i,j]*Beta[i]*(K K^T)[i,j]  (the chunk factor tile of gdn_tinv_f16.py)
  QKV GEMM       : O_intra[BT,DV] = W_qkv @ U    (intra-chunk output)
                   where W_qkv = T*Beta*W_qk (the A tile)
  KV update GEMM : S_upd[DK,DV] = K^T @ (decay .* U)  (state update, BT contraction)
                   where Y[BT,DV] = V - KS    (delta rule residuals, after decay)

  Epilogue:
    O[BT,DV]  = O_intra + T_col * QS             (combine intra + inter)
    S_next    = cumprod[BT-1] * S_prev + S_upd        (update state in TMEM)

Chunks run in PAIRS; odd counts pad with a neutral zero-filled chunk.

SMEM layout (227 KB SM100 / SM103 / SM107 cap; stage counts live in gdn_prefill_config.py;
enable_checkpoints compiles take the lightest ring trim that fits the checkpoint tile, see build_cfg; the K + Q ring needs
three stages for the MMA warp's two-chunk compute-group-0 lookahead):
  Buffer                       Size (B)  Stages
  K + Q (two-box stage)           32768       4     <-- 3 with fp32 checkpoint rows at d_v 128
  V                               16384       2     <-- 1 with checkpoint rows at d_v 128 (any row dtype) and with fp32 rows
  T_inv                            8192       3     <-- 2 with io or fp32 rows at d_v 128 and with fp32 rows
  A tile output                    8192       3     <-- 2 with io or fp32 rows at d_v 128 and with fp32 rows
  O store                         16384       1
  checkpoint staging  DK*DV*1, *2 or *4       1    <-- enable_checkpoints only
  state scratch (per cg1 warp)     2048       1    <-- STATE_IO_COALESCED builds only, which run the A ring at 2 stages
  final-state keys (per cg1 warp)    12       1    <-- STATE_SEED_COPY builds that store a final state
  cumsumlog / cumprod / Beta        256       3
  scheduler ticket ring               4       2    <-- next-tile publish ring
A STATE_SEED_COPY build passes a seeded work item's fp32 seed through the K + Q ring as fills of its own, in ring order in
front of the item's first chunk; no buffer is added for it.

TMEM layout (512 columns):
  Buffer                  Cols
  state                   128     <-- DKxDV fp32 = 128x128x4B
  Q*state / O acc          64     <-- BTxDV fp32 accumulator
  state input                64     <-- fp16 state staging (K*state/Q*state A operand)
  cg0 shared acc          128     <-- 2-stage ring: QK0/QK1 (Q K^T at M = b_t, rows 0..63 of each stage;
                                      KK0/KK1 then QK0/QK1 as one M = 2 b_t GEMM with tinv_source "compute")
  cg1 shared acc           64     <-- 1-stage ring: KS then U
  Y + U input / decayed-U input    64  <-- slot 0 = Y then U input, slot 1 = decayed U (b16)

``tinv_source`` selects the chunk factor's producer.  "gmem": the tiles of ``gdn_tinv_f16.py``;
the TMA warp TMA-loads one 8192 B tile per chunk into the T_inv ring at the V cadence, the MMA
warp issues Q K^T and compute group 0 runs the A epilogues (16 rows of each member per warp).
"compute": compute group 0 builds the factor itself from the fused [K;Q] K^T GEMM (the KK
epilogue, the blockwise inverse over a chunk pair, the beta scaling) and the gate warp loads beta;
no T pass runs.

Warp assignments (12 warps = 384 threads):
  warps 0-3     : compute group 0 - T-pairwise x2, A epilogue x2 (+ KK epilogue x2 and the
                                    pair inverse with tinv_source "compute")
  warps 4-7     : compute group 1 - state restage/rescale, Y = V - K*state,
                                    state*Q_epi, U_epi, QKV_epilogue
  warp  8       : Gate loads (+ Beta loads with tinv_source "compute")
  warp  9       : TMA load warp  - loads Q, K, V
  warp  10      : MMA warp       - QK (or fused KK/QK) pairs + K*state/Q*state/U/QKV/KV per chunk;
                                    TMEM lifecycle
  warp  11      : epilogue warp  - O then checkpoint TMA stores
"""

from dataclasses import dataclass
from typing import NamedTuple, Optional, Type, Tuple

import cuda.bindings.driver as cuda
from cudnn.frost.tile_dsl.consume import consume_then_arrive, release_zero
from cudnn.frost.tile_dsl.handover import acquired_zero, poll_then_acquire, release_add

import cutlass
import cutlass.cute as cute
import cutlass.experimental.primitives as nvvm
import cutlass.experimental.cuda.tensor_map as tma

from ..common.thd import (
    SEQ_PLAN_K,
    SEQ_PLAN_QO,
    SEQ_PLAN_SKIP,
    SEQ_PLAN_STORE,
    SEQ_PLAN_V,
    emit_checkpoint_seq_descs,
    emit_family_descs,
    emit_seq_descs,
    emit_tile_seq_descs,
    expanded_view,
    slot_view,
    tma_load_family,
    TENSOR_MAP_QWORDS,
)
from ..common.split_k import (
    LEVEL_WORD_BASE,
    ORDER_CAPACITY,
    ORDER_ELEMENTS,
    ORDER_THREADS,
    WORK_ITEM_FINAL_DST,
    decode_head,
    decode_work_item,
    level_closing_body,
    level_order_body,
    order_body,
)
from ..common.tail import gate_body
from ..common.blockwise_inverse import (
    blockwise_diagonal_8x8_to_16x16,
    blockwise_diagonal_16x16_to_32x32,
    blockwise_diagonal_32x32_to_64x64,
    invert_diagonal_NxN,
)
from ..common.rowwise_inverse import GROUP_ROWS

RCP_LN2 = 1.4426950408889634  # 1/ln(2): natural-log gates -> the kernel's log2 domain
from cudnn.frost.tile_dsl.barrier import (
    MBarrier,
    Producer,
    PipelineState,
    advance,
    timer_sleep,
    wait_on_dependent_grids,
)
from cudnn.frost.tile_dsl.handles import GmemTileTma, MmaDesc, SmemTile, tma_slice_runtime_desc
from cudnn.frost.tile_dsl.mma import desc_opaque, mma_ss, mma_ts_step
from cudnn.frost.tile_dsl.pointwise import (
    f16x2_to_f32,
    fadd2,
    fmul2,
    fp32_to_fp16,
    fp32_to_fp8_pack,
    fp32_to_fp8x2,
    opaque_f32_zero,
    sigmoid,
    softplus2,
    sub_f16x2,
)
from cudnn.frost.tile_dsl.swizzle import swizzle_xor, swizzle_xor_64b, swizzle_xor_128b
from cudnn.frost.tile_dsl.tma import (
    tma_load_tile,
    tma_store_tile,
    tma_store_commit,
    tma_store_wait,
    tma_tensormap_acquire,
)
from .gdn_prefill_config import CFG
from cudnn.frost.pdl import graph_pdl_default

USE_PDL = graph_pdl_default()
TINV_SOURCES = ("compute", "gmem")
# Coalesced state I/O.  A tensor-memory lane is a state row, so every 16-byte global load / store of the row-per-lane
# path touches 32 state rows.  With the switch on, lane j of a compute-group-1 warp moves 16-byte piece j % 4 of row
# 8 g + j // 4 (8 rows x 64 B per instruction) and a per-warp shared-memory scratch transposes between that order and the
# row-per-lane order of tcgen05.ld / tcgen05.st.  The words and their bytes do not change.  build_cfg admits it for fp32
# states at d_v 128 with the chunk factor built in the kernel; the scratch takes the A ring's third stage.
# - The scratch hands words from lane to lane: what a lane loads from it, a different lane of its warp stored.  Lanes
#   of a warp are not ordered against each other, so the warp synchronises (bar.warp.sync) behind the stores of an
#   exchange, in front of its loads, and again behind the loads, in front of the next stores (scratch_put,
#   scratch_take).  A state of d_k columns is d_k / 16 exchanges in either direction, two synchronisations each: 16 per
#   warp at d_k 128, per work item that moves the state, none per chunk.
STATE_IO_COALESCED = False
STATE_XFER_ROWS = 32  # rows of one warp's scratch region = the lanes of a warp
STATE_XFER_ROW_WORDS = 16  # fp32 words per scratch row (64 B: half of a 32-column tcgen05.ld / tcgen05.st round)
# Early hand-over between work items (acts only where STATE_IO_COALESCED acts and a state table seeds the items).  Compute
# group 1 takes the next ticket before the item's final-state store, loads the next work item, its seed index and its
# final-state destination there and issues the next seed's global loads, so the seed arrives under the final-state store
# and enters tensor memory behind it; the next item starts without a global load.  The next seed is therefore read before
# this item's final state is written: when both are the same block (same head, same state row) the early read is not
# taken and the next item loads its seed at its own start, behind the store.
TILE_HANDOVER_EARLY = False
# The seed through the copy engine (acts only where TILE_HANDOVER_EARLY acts, with one tile per head).  The fp32 seed of
# a work item is d_v rows x d_k columns: under the 128-byte swizzle that is d_k / 32 subtiles of d_v rows x 128 B, the
# layout a K + Q ring stage holds for its [K;Q] operand.  With the switch on the load warp TMA-loads the seed into ring
# stages of its own, in ring order in front of the item's first chunk; the tensor-core warp moves it into the fp32 state
# region with tcgen05.cp behind both [K;Q] K^T products of the item's first chunk pair and releases the stages with the
# commit behind the copies; compute group 1 loads no seed.
# - Two roles then write the state region between two work items, so its order is two barriers.  Compute group 1 arrives
#   mb_state_free behind its last tcgen05.ld of an item's state and a tcgen05.wait::ld; the tensor-core warp waits it in
#   front of the copies and commits mb_seed_ready behind them; compute group 1 waits that in front of the item's first
#   state stage.
# - A seed is read from global memory when its ticket is held and its ring stages are free.  The scheduler ring publishes
#   a ticket when every warp has taken the ticket scheduler_stages back, and compute group 1 takes a ticket in front of
#   its item's final-state store, so the final states of the last scheduler_stages + 1 work items of the thread block can
#   still be unwritten at that read.  Each warp of compute group 1 keeps one key per final state it stored in those
#   items; a seeded item whose seed block has one of the keys loads its seed again at its own start, behind those
#   stores, over the copied one.  The key is head * STATE_SEED_KEY_HEAD + state row in 32 bits: equal blocks have equal
#   keys, and a key shared by two blocks costs a reload that was not needed.
# - Earlier final states of the thread block were stored through the generic proxy and the seed is read through the
#   async proxy: compute group 1 issues fence.proxy.async.global in front of taking each ticket.
STATE_SEED_COPY = False
STATE_SEED_BOX_BYTES = 128  # one row of a seed subtile = the swizzle span
STATE_SEED_CALL_BYTES = 32  # bytes per row of one tcgen05.cp.128x256b
STATE_SEED_DESC_STEP_BYTES = 16  # one step of a tcgen05 shared-memory descriptor
STATE_SEED_KEY_HEAD = 1 << 20
STATE_SEED_KEY_NONE = -1  # an empty slot of the final-state keys
# Build switch, off: the levelled plan of an in-place batch of sequences of one chunk count whose (sequence, head) tiles
# exceed one wave and leave a partial last one.  The prologue lays the tiles end to end, in groups of the value heads of
# one key head, over the CTAs in balanced shares (common/split_k.py: level_order_body, level_closing_body); a tile across a
# share border runs as two items, the second started from the state the first stored; every item, a CTA's first one
# included, is handed out by the ticket.  Built on the seed-copy form only (STATE_IO_COALESCED, TILE_HANDOVER_EARLY and
# STATE_SEED_COPY on): every item is then a seeded one, so the second item of a cut tile gets the first one's state
# through the load warp's seed fills.
# - What orders the second item behind the first one's state store: the first item's CTA adds to the border's level word
#   from every lane of compute group 1 behind their stores of the state (a release at GPU scope, behind a proxy fence:
#   the second item's seed is read through the async proxy); the second item's publication is held until the word reads
#   the number of those lanes.
# - The load warp holds the ticket it fetched back: every lane polls, as one warp (a loop in the elected lane's branch
#   would leave the warp's later elects lowered per lane), and takes one acquire load.  The zero of that load goes into
#   the row the warp itself goes on with -- its seed fills are addressed from that row -- and into the word it
#   publishes, so the CTA loads nothing of the item in front of the acquire.  The zero is the acquired count minus the
#   adding lanes: the load warp never reads the kernel's release-zero argument.
# - An item that hands its state over takes its next ticket BEHIND its set and not in front of its final-state store
#   as TILE_HANDOVER_EARLY has it: a held publication may be the one that item's CTA takes next, and its set must not
#   wait for it.
LEVEL_PLAN = False


class LevelCell(NamedTuple):
    """A batch as a line of ``LEVEL_MEASURED_CELLS`` names it: the part, the kernel's geometry and the batch."""

    compute_capability: Tuple[int, int]
    sms: int
    io: str  # the operands' type, by name
    d_k: int
    d_v: int
    heads_key: int
    heads_out: int
    sequences: int
    chunks: int  # per sequence


# The batches a level plan is taken at, one line per cell that was measured faster on the 152-SM part of compute
# capability 10.0 than the plan the engine has there without it: the uncut plan or, where the cell's tiles leave a
# partial last wave the engine runs as a tail, that tail.  A line names what the measurement fixed: the part, the
# operands' type, the key and value widths, the key and output heads, the sequences and the chunks per sequence.  It
# does not name the op's pointwise options (the q / k normalisation, the gate's domain, the beta sigmoid) nor whether
# the state lives in a pool: they change a chunk's pointwise work, not which thread block runs which chunk.  What a
# cut tile costs beside its chunks does not follow from the shape, so a batch without a line keeps the engine's own
# plan.
LEVEL_MEASURED_CELLS = (
    LevelCell((10, 0), 152, "bfloat16", 128, 128, 16, 48, 16, 16),
    LevelCell((10, 0), 152, "bfloat16", 128, 128, 16, 48, 4, 16),
    LevelCell((10, 0), 152, "bfloat16", 128, 128, 16, 48, 7, 16),
    LevelCell((10, 0), 152, "bfloat16", 128, 128, 16, 48, 10, 16),
    LevelCell((10, 0), 152, "bfloat16", 128, 128, 16, 48, 13, 16),
    LevelCell((10, 0), 152, "bfloat16", 128, 128, 16, 48, 4, 64),
    LevelCell((10, 0), 152, "bfloat16", 128, 128, 16, 48, 4, 32),
    LevelCell((10, 0), 152, "bfloat16", 128, 128, 16, 48, 11, 16),
)
# Test only, off: the switch of the four knobs below.  A build with it off takes none of them -- the level plan orders
# its cut tiles, has no delay and no count, and is taken only at a measured cell.
LEVEL_TEST = False
# Nothing sets and nothing waits -- the order of a cut tile's two items is left to timing: the positive control of the
# order's stress.  It returns other bytes.
LEVEL_UNORDERED = False
# Delays, (row, cta, n_ctas, units): the item of work-item row ``row`` sleeps about ``units`` microseconds in front of its
# final-state store, and the load warps of CTAs ``cta`` .. ``cta + n_ctas - 1`` sleep as long in front of their first
# ticket; a negative ``row`` or ``cta`` leaves that delay out.  () emits nothing.
LEVEL_STRESS = ()
# Every thread of compute group 1 that loads a seed again at the start of an item that continues a cut tile adds 1 to
# level word 0, which no row sets or is held for: a probe reads the word back to see that the reload ran on such an item.
LEVEL_RELOAD_COUNT = False
# The level plan at every shape the levelled table can be laid out for (common/split_k.py: level_plan_shape), measured
# or not.
LEVEL_FORCE = False


class LevelTest(NamedTuple):
    """The test knobs a level build is made with."""

    unordered: bool = False
    stress: Tuple[int, ...] = ()
    reload_count: bool = False
    force: bool = False


def level_test() -> LevelTest:
    """The module's test knobs as a build reads them: every one off unless ``LEVEL_TEST`` is on.  Raises on a
    ``LEVEL_STRESS`` that is neither () nor four ints."""
    if not LEVEL_TEST:
        return LevelTest()
    stress = tuple(int(value) for value in LEVEL_STRESS)
    if stress and (len(stress) != 4 or stress[2] < 1 or stress[3] < 1):
        raise ValueError(f"LEVEL_STRESS is () or (row, cta, n_ctas >= 1, units >= 1), got {LEVEL_STRESS!r}")
    unordered = bool(LEVEL_UNORDERED)
    return LevelTest(unordered, stress, bool(LEVEL_RELOAD_COUNT) and not unordered, bool(LEVEL_FORCE))


def seed_copy_fills(d_k: int, d_v: int, kq_stage_bytes: int, state_bytes: int, kq_stages: int):
    """``(seed_box_cols, seed_subtiles_per_fill, seed_fills)`` of the seed copy, or ``None`` where the K + Q ring cannot
    carry the seed: a seed subtile is ``d_v`` rows x 128 B; a ring stage of ``kq_stage_bytes`` must hold a whole number of
    them and the seed (``d_k`` columns of ``state_bytes``) a whole number of stages, with two ring stages left beside the
    seed's."""
    seed_subtile_bytes = d_v * STATE_SEED_BOX_BYTES
    seed_box_cols = STATE_SEED_BOX_BYTES // state_bytes
    if kq_stage_bytes % seed_subtile_bytes != 0 or d_k % seed_box_cols != 0:
        return None
    seed_subtiles_per_fill = kq_stage_bytes // seed_subtile_bytes
    seed_subtiles = d_k // seed_box_cols
    if seed_subtiles % seed_subtiles_per_fill != 0 or kq_stages < 2 + seed_subtiles // seed_subtiles_per_fill:
        return None
    return seed_box_cols, seed_subtiles_per_fill, seed_subtiles // seed_subtiles_per_fill


def level_plan_form(io_dtype: Type[cutlass.Numeric], d_k: int, d_v: int) -> bool:
    """Whether a level plan can be built at this geometry: ``LEVEL_PLAN`` on and a build that takes the seed copy for what
    a level plan is -- an fp32 state table that is stored back, no checkpoints, no composed seed, no sub-token expansion,
    one tile per head (the caller's own conditions).  ``build_cfg`` is asked, so its conditions are the only ones; every
    other combination is refused here and the plan stays the uncut one."""
    if not LEVEL_PLAN:
        return False
    return bool(build_cfg(io_dtype, cutlass.Float32, max_active_clusters=1, use_initial_state=True, store_final_state=True, d_k=d_k, d_v=d_v).state_seed_copy)


def level_plan_listed(cell: LevelCell) -> bool:
    """Whether the batch is a line of ``LEVEL_MEASURED_CELLS``."""
    return cell in LEVEL_MEASURED_CELLS


def level_plan_cell(cell: LevelCell) -> bool:
    """Whether a level plan is taken at the batch: a line of ``LEVEL_MEASURED_CELLS`` (a test build with ``LEVEL_FORCE``:
    any batch)."""
    return level_plan_listed(cell) or level_test().force


def level_wait(level_plan: bool) -> int:
    """1 where the build orders the two items of a cut tile -- every level plan but a test build's ``LEVEL_UNORDERED`` --
    else 0."""
    return 1 if level_plan and not level_test().unordered else 0


def level_stress(level_plan: bool) -> tuple:
    """The delays a level plan is built with: () outside a test build with ``LEVEL_STRESS``."""
    return level_test().stress if level_plan else ()


def level_build_key(level_plan: bool, level_group: int = 1):
    """What a compile is keyed by for the level plan: False, or the flag with the group and the test knobs ``build_cfg`` reads."""
    return (True, int(level_group), level_wait(True), level_stress(True), level_test().reload_count) if level_plan else False


def level_set_lanes(cfg) -> int:
    """Lanes that add to a level word behind an item's state store -- every lane of compute group 1 -- and therefore the
    value a held item's word is polled for."""
    return cfg.threads_per_warp * len(cfg.compute_group_1_warp_ids)


def level_orders(cfg) -> bool:
    """Whether the build orders the two items of a cut tile: its load warp holds a row for a level word and its compute
    group 1 sets that word (``level_sets``)."""
    return bool(cfg.level_plan and cfg.level_wait != 0)


def level_sets(cfg, early_handover: bool) -> bool:
    """Whether compute group 1 compiles the set of a level word, for its caller's trace: true exactly in a build whose
    load warp holds a row for one (``level_orders``).  The set stands behind the final-state store of the early
    hand-over; a build that holds without compiling that store would leave every held row waiting for ever, so it does
    not build."""
    if not level_orders(cfg):
        return False
    if not (early_handover and cfg.store_final_state):
        raise ValueError(
            f"early_handover={bool(early_handover)}, store_final_state={bool(cfg.store_final_state)}: a level plan holds a tile's second item for a level "
            "word, which compute group 1 sets behind an fp32 final-state store of the early hand-over"
        )
    return True


class GdnPrefillBars(NamedTuple):
    """Every inter-warp handoff as an ``MBarrier`` over its ring."""

    mb_kq_ready: MBarrier
    mb_kq_done: MBarrier
    mb_v_ready: MBarrier
    mb_v_done: MBarrier

    mb_gate_ready: MBarrier
    mb_gate_done: MBarrier
    mb_beta_ready: MBarrier
    mb_beta_done: MBarrier
    mb_gate_cumsum_done: MBarrier

    mb_state_acc_ready: MBarrier
    mb_o_acc_ready: MBarrier
    mb_o_final_acc_ready: MBarrier
    mb_o_state_scale_acc_done: MBarrier
    mb_cg0_acc_ready: MBarrier
    mb_cg0_acc_done: MBarrier

    mb_state_input_ready: MBarrier
    mb_y_input_ready: MBarrier
    mb_u_input_ready: MBarrier
    mb_decay_u_input_ready: MBarrier

    mb_t_inv_ready: MBarrier
    mb_t_inv_done: MBarrier
    mb_a_ready: MBarrier
    mb_a_done: MBarrier

    mb_k_state_acc_ready: MBarrier
    mb_u_acc_ready: MBarrier

    mb_o_tmastg_ready: MBarrier
    mb_o_tmastg_done: MBarrier

    mb_checkpoint_tmastg_ready: MBarrier
    mb_checkpoint_tmastg_done: MBarrier

    mb_tmem_done: MBarrier

    mb_scheduler_ready: MBarrier
    mb_scheduler_done: MBarrier

    mb_state_free: Optional[MBarrier] = None
    mb_seed_ready: Optional[MBarrier] = None


def make_bars(cfg) -> GdnPrefillBars:
    """GdnPrefillBars factory."""
    ONE_LANE = 1
    MMA_ARRIVERS = len([cfg.tcgen05_mma_warp_id])
    KQ_RELEASE_SITES = 1
    GATE_WARP = cfg.threads_per_warp * len([cfg.load_gate_warp_id])
    EPI_WARP = cfg.threads_per_warp * len([cfg.epilogue_warp_id])
    cfg.threads_per_warp * len([cfg.tma_qkv_warp_id])
    CG0_THREADS = cfg.threads_per_warp * len(cfg.compute_group_0_warp_ids)
    CG1_THREADS = cfg.threads_per_warp * len(cfg.compute_group_1_warp_ids)
    CG0_PLUS_CG1 = CG0_THREADS + CG1_THREADS

    def alloc(n):
        return cutlass.Array(cutlass.Int64, n, space=cutlass.AddressSpace.smem, alignment=16)

    return GdnPrefillBars(
        mb_kq_ready=MBarrier(alloc(cfg.smem_kq_stages), try_wait=True, stages=cfg.smem_kq_stages, init_count=ONE_LANE, producer=Producer.TMA_LOAD),
        mb_kq_done=MBarrier(alloc(cfg.smem_kq_stages), try_wait=True, stages=cfg.smem_kq_stages, init_count=KQ_RELEASE_SITES, producer=Producer.MMA_COMMIT),
        mb_v_ready=MBarrier(alloc(cfg.smem_v_stages), try_wait=True, stages=cfg.smem_v_stages, init_count=ONE_LANE, producer=Producer.TMA_LOAD),
        mb_v_done=MBarrier(alloc(cfg.smem_v_stages), try_wait=True, stages=cfg.smem_v_stages, init_count=CG1_THREADS, producer=Producer.THREAD),
        mb_gate_ready=MBarrier(alloc(cfg.smem_gate_stages), try_wait=True, stages=cfg.smem_gate_stages, init_count=GATE_WARP, producer=Producer.THREAD),
        mb_gate_done=MBarrier(alloc(cfg.smem_gate_stages), try_wait=True, stages=cfg.smem_gate_stages, init_count=CG0_PLUS_CG1, producer=Producer.THREAD),
        mb_beta_ready=MBarrier(alloc(cfg.smem_beta_stages), try_wait=True, stages=cfg.smem_beta_stages, init_count=GATE_WARP, producer=Producer.THREAD),
        mb_beta_done=MBarrier(alloc(cfg.smem_beta_stages), try_wait=True, stages=cfg.smem_beta_stages, init_count=CG0_THREADS, producer=Producer.THREAD),
        mb_gate_cumsum_done=MBarrier(
            alloc(cfg.smem_gate_stages),
            try_wait=True,
            stages=cfg.smem_gate_stages,
            init_count=(CG0_THREADS if cfg.tinv_source == "gmem" else CG0_THREADS // 2) + CG1_THREADS,
            producer=Producer.THREAD,
        ),
        mb_state_acc_ready=MBarrier(
            alloc(cfg.tmem_state_acc_stages), try_wait=True, stages=cfg.tmem_state_acc_stages, init_count=MMA_ARRIVERS, producer=Producer.MMA_COMMIT
        ),
        mb_o_acc_ready=MBarrier(
            alloc(cfg.tmem_q_state_acc_stages), try_wait=True, stages=cfg.tmem_q_state_acc_stages, init_count=MMA_ARRIVERS, producer=Producer.MMA_COMMIT
        ),
        mb_o_final_acc_ready=MBarrier(
            alloc(cfg.tmem_q_state_acc_stages), try_wait=True, stages=cfg.tmem_q_state_acc_stages, init_count=MMA_ARRIVERS, producer=Producer.MMA_COMMIT
        ),
        mb_o_state_scale_acc_done=MBarrier(
            alloc(cfg.tmem_q_state_acc_stages), try_wait=True, stages=cfg.tmem_q_state_acc_stages, init_count=CG1_THREADS, producer=Producer.THREAD
        ),
        mb_cg0_acc_ready=MBarrier(
            alloc(cfg.tmem_cg0_acc_stages), try_wait=True, stages=cfg.tmem_cg0_acc_stages, init_count=MMA_ARRIVERS, producer=Producer.MMA_COMMIT
        ),
        mb_cg0_acc_done=MBarrier(
            alloc(cfg.tmem_cg0_acc_stages),
            try_wait=True,
            stages=cfg.tmem_cg0_acc_stages,
            init_count=CG0_THREADS if cfg.tinv_source == "gmem" else CG0_THREADS // 2,
            producer=Producer.THREAD,
        ),
        mb_state_input_ready=MBarrier(
            alloc(cfg.tmem_state_input_stages), try_wait=True, stages=cfg.tmem_state_input_stages, init_count=CG1_THREADS, producer=Producer.THREAD
        ),
        mb_y_input_ready=MBarrier(alloc(1), try_wait=True, stages=1, init_count=CG1_THREADS, producer=Producer.THREAD),
        mb_u_input_ready=MBarrier(alloc(1), try_wait=True, stages=1, init_count=CG1_THREADS, producer=Producer.THREAD),
        mb_decay_u_input_ready=MBarrier(alloc(1), try_wait=True, stages=1, init_count=CG1_THREADS, producer=Producer.THREAD),
        mb_t_inv_ready=MBarrier(
            alloc(cfg.smem_t_inv_stages),
            try_wait=True,
            stages=cfg.smem_t_inv_stages,
            init_count=ONE_LANE if cfg.tinv_source == "gmem" else CG0_THREADS,
            producer=Producer.TMA_LOAD if cfg.tinv_source == "gmem" else Producer.THREAD,
        ),
        mb_t_inv_done=MBarrier(
            alloc(cfg.smem_t_inv_stages), try_wait=True, stages=cfg.smem_t_inv_stages, init_count=MMA_ARRIVERS, producer=Producer.MMA_COMMIT
        ),
        mb_a_ready=MBarrier(
            alloc(cfg.smem_a_stages),
            try_wait=True,
            stages=cfg.smem_a_stages,
            init_count=CG0_THREADS if cfg.tinv_source == "gmem" else CG0_THREADS // 2,
            producer=Producer.THREAD,
        ),
        mb_a_done=MBarrier(alloc(cfg.smem_a_stages), try_wait=True, stages=cfg.smem_a_stages, init_count=MMA_ARRIVERS, producer=Producer.MMA_COMMIT),
        mb_k_state_acc_ready=MBarrier(alloc(1), try_wait=True, stages=1, init_count=MMA_ARRIVERS, producer=Producer.MMA_COMMIT),
        mb_u_acc_ready=MBarrier(alloc(1), try_wait=True, stages=1, init_count=MMA_ARRIVERS, producer=Producer.MMA_COMMIT),
        mb_o_tmastg_ready=MBarrier(alloc(cfg.smem_o_stages), try_wait=True, stages=cfg.smem_o_stages, init_count=CG1_THREADS, producer=Producer.THREAD),
        mb_o_tmastg_done=MBarrier(alloc(cfg.smem_o_stages), try_wait=True, stages=cfg.smem_o_stages, init_count=EPI_WARP, producer=Producer.THREAD),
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
            alloc(cfg.scheduler_stages), try_wait=True, stages=cfg.scheduler_stages, init_count=11 * cfg.threads_per_warp, producer=Producer.THREAD
        ),
        mb_state_free=(MBarrier(alloc(1), try_wait=True, stages=1, init_count=CG1_THREADS, producer=Producer.THREAD) if cfg.state_seed_copy else None),
        mb_seed_ready=(MBarrier(alloc(1), try_wait=True, stages=1, init_count=MMA_ARRIVERS, producer=Producer.MMA_COMMIT) if cfg.state_seed_copy else None),
    )


@cute.jit
def level_word(mScheduler, border):
    """The level word of share border ``border`` in the scheduler region of a level plan (behind the ticket words)."""
    return mScheduler.iterator + (cutlass.Int32(LEVEL_WORD_BASE) + border)


@cute.jit
def level_order_entry(row, mLevelOrder):
    """The order entry of work-item ``row`` of a level plan (a row below the item count), one value across the calling
    warp -- nobody writes the table during the launch: ``+b`` the row is the first part of the tile cut at share border
    ``b`` and sets level word ``b`` behind its state store, ``-b`` it continues that tile and is held until the word is
    set, 0 neither."""
    return cute.arch.make_warp_uniform(cutlass.Int32(mLevelOrder[row]))


@cute.jit
def level_set(order, mScheduler):
    """Level plan: every calling lane has stored the state of an item whose order entry ``order`` is ``+b``.  Each lane
    adds 1 to level word ``b`` with release, behind a proxy fence (the second part's seed is read through the async
    proxy), so the lanes' stores are ordered in front of whoever acquires the full count.  The callers are every lane of
    compute group 1 (``level_set_lanes``)."""
    release_add(level_word(mScheduler, order), 1, True)


@cute.jit
def level_hold(cfg, row, mLevelOrder, mScheduler):
    """Level plan: the calling warp holds work-item ``row`` (a row below the item count) until the item in front of it in
    its tile has stored its state.  A row whose order entry is ``-b`` continues the tile cut at share border ``b``: the
    lanes poll level word ``b``, as one warp, until it reads the count of the lanes that add to it (``level_set``, by the
    CTA that ran the first part) and take one acquire load.  Returns 0, computed from that load on a held row
    (``tile_dsl.handover.acquired_zero``): the caller adds it to the row it goes on with and to the word it publishes,
    so nothing of the item can be addressed in front of the acquire.  The caller is a whole warp in converged control
    flow with one ``row``.

    The zero is the acquired count minus ``level_set_lanes`` and not the count masked by the release-zero: the load warp
    must not read that argument (``LEVEL_PLAN``).  The warp leaves the poll only when every lane has read that count,
    exactly one row of the table adds to a word and adds exactly that many, the word is cleared in front of the launch
    and nothing else stores it, so the acquire load behind the poll returns exactly that count in every lane."""
    hold = cutlass.Int32(0)
    order = level_order_entry(row, mLevelOrder)
    if order < cutlass.Int32(0):
        count = poll_then_acquire(level_word(mScheduler, cutlass.Int32(0) - order), cutlass.Int32(level_set_lanes(cfg)), True)
        hold = acquired_zero(count, level_set_lanes(cfg))
    return hold


@cute.jit
def scheduler_publish_next(cfg, bars, sScheduler, mScheduler, scheduler_state, num_ctas, elect_one, total_tiles=None, mLevelOrder=None):
    """TMA-LDG-warp side: pull the next tile off the global ticket, publish it.  Level plan: the slot holds the ticket
    itself (every row of the levelled table comes by the ticket), and the warp holds a row that continues a cut tile
    back (``level_hold``) between its own read of the ticket and the arrive that releases the consumers; the wait's zero
    goes into the row the warp returns AND into the slot, which the elected lane writes once more in front of that
    arrive -- one published row, formed from the acquire load, for the load warp and for the consumers.  Every lane of
    the warp has loaded the slot by then, so the warp synchronises in front of that second store as it does behind the
    first: no lane's load of the slot is left unordered against a store to it.  The arrive is delayed, never skipped; a
    ticket at or past ``total_tiles`` names no row and reads no order entry.  A test build without the order
    (``LEVEL_UNORDERED``): the elected lane arrives right behind its store of the slot and the warp reads the slot behind
    that arrive -- no load of the slot is live across the arrive that hands it to the consumers."""
    bars.mb_scheduler_done[scheduler_state.idx].wait(scheduler_state.phase)
    if elect_one:
        fetched = cutlass.Int32(nvvm.atomicrmw("add", mScheduler.iterator, cutlass.Int32(1), mem_order="relaxed", syncscope="gpu"))
        sScheduler[scheduler_state.idx] = fetched if cutlass.const_expr(cfg.level_plan) else num_ctas + fetched
        if cutlass.const_expr(cfg.level_plan and not level_orders(cfg)):
            bars.mb_scheduler_ready[scheduler_state.idx].arrive()
    nvvm.bar_warp_sync(cute.arch.FULL_MASK)
    next_tile = sScheduler[scheduler_state.idx]
    if cutlass.const_expr(level_orders(cfg)):
        hold = cutlass.Int32(0)
        if next_tile < total_tiles:
            hold = level_hold(cfg, next_tile, mLevelOrder, mScheduler)
        next_tile = next_tile + hold
        # The lanes' loads of the slot above, the elected lane's second store below: the warp synchronises between them.
        nvvm.bar_warp_sync(cute.arch.FULL_MASK)
        if elect_one:
            sScheduler[scheduler_state.idx] = next_tile
            bars.mb_scheduler_ready[scheduler_state.idx].arrive()
    elif cutlass.const_expr(not cfg.level_plan):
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
def cg1_next_item(cfg, bars, sScheduler, scheduler_state, elect_one, rz, total_tiles, tile_idx, mWorkItems, mSeedIndices):
    """Compute group 1 of a level plan that orders its cut tiles: the next ticket -- behind the group's proxy fence, as
    on the seed copy's early hand-over: the load warp reads seeds through the async proxy behind the ticket -- and the
    next work item with its seed index and its final-state destination.  A ticket at or past ``total_tiles`` decodes the
    current row once more (never used)."""
    nvvm.fence_proxy("async.global")
    next_tile, scheduler_state = scheduler_next_tile(cfg, bars, sScheduler, scheduler_state, elect_one, rz)
    ahead_tile = next_tile if next_tile < total_tiles else tile_idx
    next_final_dst = mWorkItems[ahead_tile, WORK_ITEM_FINAL_DST]
    ahead = decode_work_item(cfg, ahead_tile, mWorkItems)
    ahead_seed_row = ahead[0]
    if cutlass.const_expr(mSeedIndices is not None):
        ahead_seed_row = cutlass.Int32(mSeedIndices[ahead[0]])
    return next_tile, scheduler_state, ahead, ahead_seed_row, next_final_dst


@cute.jit
def item_is_seeded(cfg, compute_start):
    """Whether an item with chunks starts from the stored state rather than from zero: the item that computes chunk 0, and
    in a level plan every item (a later part of a tile starts from the state the part in front of it stored)."""
    return cutlass.Boolean(True) if cutlass.const_expr(cfg.level_plan) else compute_start == 0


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
    sO_raw,
    sCheckpoint_raw,
    desc_o_base,
    desc_checkpoint_base,
    sScheduler,
    bars,
    rz,
    mSeqPlan=None,
    late_words=None,
):
    """Epilogue warp role (warp 11): persistent scheduler loop issuing the
    per-chunk O and state-checkpoint TMA stores."""
    nvvm.setmaxregister(cfg.num_regs_other, nvvm.SetMaxRegisterAction.DECREASE)

    o_index = PipelineState.start(phase=0)
    scheduler_state = PipelineState.start(phase=0)

    tidx % cfg.threads_per_warp

    elect_one = nvvm.elect_sync()
    tile_idx, scheduler_state = scheduler_first_tile(cfg, bars, sScheduler, scheduler_state, bidx, elect_one, rz)
    bytes_per_element = cfg.io_dtype.width // 8
    box_elems = 128 // bytes_per_element
    sO_tma = SmemTile(
        base=sO_raw,
        elems_per_stage=(cfg.o_cosize // cfg.smem_o_stages),
        stages=cfg.smem_o_stages,
        leading_byte_offset=0,
        stride_byte_offset=0,
        layout=0,
        tma_loads_per_tile=cfg.d_v // box_elems,
        tma_granu_elems=box_elems,
        tma_subtile_stride_elems=cfg.b_t * box_elems,
    )
    if cutlass.const_expr(cfg.enable_checkpoints):
        checkpoint_box_elems = cfg.checkpoint_box_elems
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
        desc_o_slot = (desc_o_base + slot).tospace(cutlass.AddressSpace.generic)
        if elect_one:
            tma_tensormap_acquire(desc_o_slot)
            if cutlass.const_expr(late_words is not None):
                if batch_num_chunks > cutlass.Int32(cfg.expand_num):
                    tma_tensormap_acquire((desc_o_base + slot + late_words).tospace(cutlass.AddressSpace.generic))
        if cutlass.const_expr(cfg.enable_checkpoints):
            desc_checkpoint_slot = (desc_checkpoint_base + slot).tospace(cutlass.AddressSpace.generic)
            if cutlass.const_expr(cfg.checkpoint_after_block):
                checkpoint_coord = write_start // checkpoint_chunks
                checkpoint_end_row = (write_end % checkpoint_chunks == 0) and (write_end * cutlass.Int32(cfg.b_t) <= batch_seqlen)
            else:
                checkpoint_coord = (write_start + checkpoint_chunks - cutlass.Int32(1)) // checkpoint_chunks
            checkpoint_mod = (compute_start + cutlass.Int32(1)) % checkpoint_chunks
            if elect_one:
                tma_tensormap_acquire(desc_checkpoint_slot)

        if n_local > 0:
            if cutlass.const_expr(cfg.enable_checkpoints and not cfg.checkpoint_after_block):
                if write_start == 0:
                    checkpoint_stage = checkpoint_store_cnt % cfg.smem_checkpoint_stages
                    checkpoint_phase = (checkpoint_store_cnt // cfg.smem_checkpoint_stages) & cutlass.Int32(1)
                    bars.mb_checkpoint_tmastg_ready[checkpoint_stage].wait(checkpoint_phase)
                    checkpoint_slice = tma_slice_runtime_desc(desc_checkpoint_slot, cutlass.Int32(0), v_offset, checkpoint_coord, head_o)
                    tma_store_tile(sCheckpoint_tma[checkpoint_stage], checkpoint_slice, acquire=False)
                    tma_store_commit()
                    tma_store_wait(0)
                    bars.mb_checkpoint_tmastg_done[checkpoint_stage].arrive()
                    checkpoint_store_cnt = checkpoint_store_cnt + 1
                    checkpoint_coord += 1
            for local_idx in cutlass.range(n_local):
                chunk_idx = compute_start + local_idx

                did_o = cutlass.Int32(0)
                o_participates = cutlass.Boolean(True)
                if cutlass.const_expr(cfg.expand_num > 1):
                    o_participates = (chunk_idx % cutlass.Int32(cfg.expand_num) == cutlass.Int32(cfg.expand_num - 1)) or (chunk_idx == write_end - 1)
                o_idx = cutlass.Int32(0)
                if o_participates:
                    o_idx = o_index.idx
                    bars.mb_o_tmastg_ready[o_idx].wait(o_index.phase)
                    o_index = advance(o_index, cfg.smem_o_stages)

                if o_participates and chunk_idx >= write_start and chunk_idx < write_end:
                    tok_coord = chunk_idx * cutlass.Int32(cfg.b_t)
                    if cutlass.const_expr(cfg.expand_num > 1):
                        tok_coord = (chunk_idx // cutlass.Int32(cfg.expand_num)) * cutlass.Int32(cfg.b_t)
                    o_slice = tma_slice_runtime_desc(desc_o_slot, v_offset, head_o, tok_coord)
                    if cutlass.const_expr(mSeqPlan is not None):
                        # the first block's box starts behind its skipped tokens; a later block stores whole through the late map
                        o_tokens = cutlass.Int32(mSeqPlan[batch_idx, SEQ_PLAN_SKIP])
                        o_skip = o_tokens * cutlass.Int32(box_elems)
                        if cutlass.const_expr(late_words is not None):
                            o_late = chunk_idx >= cutlass.Int32(cfg.expand_num)
                            o_below = o_tokens if o_late else cutlass.Int32(0)
                            o_skip = cutlass.Int32(0) if o_late else o_skip
                            desc_o_chunk = (desc_o_base + slot + (late_words if o_late else cutlass.Int32(0))).tospace(cutlass.AddressSpace.generic)
                            o_slice = tma_slice_runtime_desc(desc_o_chunk, v_offset, head_o, tok_coord - o_below)
                        tma_store_tile(sO_tma[o_idx].shifted(o_skip), o_slice, acquire=False)
                    else:
                        tma_store_tile(sO_tma[o_idx], o_slice, acquire=False)
                    tma_store_commit()
                    did_o = cutlass.Int32(1)

                did_checkpoint = cutlass.Int32(0)
                if cutlass.const_expr(cfg.enable_checkpoints):
                    checkpoint_stage = checkpoint_store_cnt % cfg.smem_checkpoint_stages
                    checkpoint_phase = (checkpoint_store_cnt // cfg.smem_checkpoint_stages) & cutlass.Int32(1)
                    if cutlass.const_expr(cfg.checkpoint_after_block):
                        checkpoint_owned = chunk_idx >= write_start and (chunk_idx < write_end - 1 or checkpoint_end_row)
                    else:
                        checkpoint_owned = chunk_idx >= write_start - 1 and chunk_idx < write_end - 1
                    if checkpoint_owned:
                        if checkpoint_mod == 0:
                            bars.mb_checkpoint_tmastg_ready[checkpoint_stage].wait(checkpoint_phase)
                            checkpoint_slice = tma_slice_runtime_desc(desc_checkpoint_slot, cutlass.Int32(0), v_offset, checkpoint_coord, head_o)
                            tma_store_tile(sCheckpoint_tma[checkpoint_stage], checkpoint_slice, acquire=False)
                            tma_store_commit()
                            checkpoint_coord += 1
                            did_checkpoint = cutlass.Int32(1)
                    checkpoint_mod = checkpoint_mod + cutlass.Int32(1)
                    checkpoint_mod = cutlass.Int32(0) if checkpoint_mod == checkpoint_chunks else checkpoint_mod

                if cutlass.const_expr(cfg.enable_checkpoints):
                    if did_o == 1 and did_checkpoint == 1:
                        tma_store_wait(1)
                        bars.mb_o_tmastg_done[o_idx].arrive()
                        tma_store_wait(0)
                        bars.mb_checkpoint_tmastg_done[checkpoint_stage].arrive()
                        checkpoint_store_cnt = checkpoint_store_cnt + 1
                    if did_o == 1 and did_checkpoint == 0:
                        tma_store_wait(0)
                        bars.mb_o_tmastg_done[o_idx].arrive()
                    if did_o == 0:
                        if did_checkpoint == 1:
                            tma_store_wait(0)
                            bars.mb_checkpoint_tmastg_done[checkpoint_stage].arrive()
                            checkpoint_store_cnt = checkpoint_store_cnt + 1
                        if o_participates:
                            bars.mb_o_tmastg_done[o_idx].arrive()
                else:
                    if did_o == 1:
                        tma_store_wait(0)
                    if o_participates:
                        bars.mb_o_tmastg_done[o_idx].arrive()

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
    mBeta,
    sCumsumlog,
    sCumprod,
    sCumsumToken,
    sGatePrefix,
    sBeta,
    sScheduler,
    bars,
    rz,
):
    """Gate producer (warp 8): persistent scheduler loop + the cumsum/cumprod
    chunk loads, and the Beta chunk loads with tinv_source "compute"."""

    nvvm.setmaxregister(cfg.num_regs_other, nvvm.SetMaxRegisterAction.DECREASE)
    elect_one = nvvm.elect_sync()

    gate_index = PipelineState.start(phase=1)
    beta_index = PipelineState.start(phase=1)
    scheduler_state = PipelineState.start(phase=0)

    lane_idx = tidx % cfg.threads_per_warp

    if cutlass.const_expr(cfg.safe_gate and mA_log is None):
        a = opaque_f32_zero() - cutlass.Float32(RCP_LN2)
    else:
        a = cutlass.Float32(0.0)
    bias = cutlass.Float32(0.0)
    gate_cumsum_slot_uses = cutlass.Int32(0)
    tile_idx, scheduler_state = scheduler_first_tile(cfg, bars, sScheduler, scheduler_state, bidx, elect_one, rz)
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
                if cutlass.const_expr(cfg.expand_num > 1):
                    if (chunk_idx % cutlass.Int32(cfg.expand_num) == 0) or local_idx == 0:
                        block_slot = (chunk_idx // cutlass.Int32(cfg.expand_num)) % cutlass.Int32(cfg.smem_gate_stages)
                        token_base = batch_start // cutlass.Int32(cfg.expand_num) + (chunk_idx // cutlass.Int32(cfg.expand_num)) * cutlass.Int32(cfg.b_t)
                        token_end = batch_end // cutlass.Int32(cfg.expand_num)
                        cumsum_neutral = cutlass.Float32(0.0) if cutlass.const_expr(cfg.log_gate) else cutlass.Float32(1.0)
                        cumsum_rows = [token_base + lane_idx + col * cfg.threads_per_warp for col in range(n_cols)]
                        cumsum_ok = [row < token_end for row in cumsum_rows]
                        cumsum_vals = [
                            mGate[row if ok else cutlass.Int32(0), head_o].to(cutlass.Float32) if ok else cumsum_neutral
                            for row, ok in zip(cumsum_rows, cumsum_ok)
                        ]
                        if cutlass.const_expr(cfg.safe_gate):
                            for col in cutlass.range_constexpr(0, n_cols, 2):
                                biased_lo, biased_hi = fadd2(cumsum_vals[col], cumsum_vals[col + 1], bias, bias)
                                sp_lo, sp_hi = softplus2(biased_lo, biased_hi)
                                contrib_lo, contrib_hi = fmul2(sp_lo, sp_hi, a, a)
                                cumsum_vals[col] = contrib_lo if cumsum_ok[col] else cutlass.Float32(0.0)
                                cumsum_vals[col + 1] = contrib_hi if cumsum_ok[col + 1] else cutlass.Float32(0.0)
                        elif cutlass.const_expr(cfg.log_gate):
                            for col in cutlass.range_constexpr(n_cols):
                                cumsum_vals[col] = cumsum_vals[col] * cutlass.Float32(RCP_LN2)
                        else:
                            for col in cutlass.range_constexpr(n_cols):
                                cumsum_vals[col] = cute.math.log2(cumsum_vals[col] + cutlass.Float32(1e-10), fastmath=True)
                        bars.mb_gate_cumsum_done[block_slot].wait(((gate_cumsum_slot_uses >> block_slot) & 1) ^ 1)
                        gate_cumsum_slot_uses = gate_cumsum_slot_uses ^ (cutlass.Int32(1) << block_slot)
                        cumsum_carry = cutlass.Float32(0.0)
                        for cumsum_col in cutlass.range_constexpr(n_cols):
                            cumsum_value = cumsum_vals[cumsum_col]
                            for cumsum_offset in [1, 2, 4, 8, 16]:
                                cumsum_neighbor = nvvm.shfl_sync(0xFFFFFFFF, cumsum_value, cumsum_offset, 0, kind=nvvm.Shfl.UP)
                                if lane_idx >= cumsum_offset:
                                    cumsum_value = cumsum_value + cumsum_neighbor
                            cumsum_value = cumsum_value + cumsum_carry
                            sCumsumToken[lane_idx + cumsum_col * cfg.threads_per_warp, block_slot] = cumsum_value
                            for b in cutlass.range_constexpr(1, cfg.expand_num):
                                prefix_src = cutlass.const_expr((cfg.b_t * b - 1) // cfg.expand_num)
                                if cutlass.const_expr(prefix_src // cfg.threads_per_warp == cumsum_col):
                                    prefix_value = nvvm.shfl_sync(0xFFFFFFFF, cumsum_value, prefix_src % cfg.threads_per_warp, 31, kind=nvvm.Shfl.IDX)
                                    if lane_idx == 0:
                                        sGatePrefix[b - 1, block_slot] = prefix_value
                            cumsum_carry = nvvm.shfl_sync(0xFFFFFFFF, cumsum_value, cfg.threads_per_warp - 1, cfg.threads_per_warp - 1, kind=nvvm.Shfl.IDX)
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

                if cutlass.const_expr(cfg.tinv_source == "compute"):
                    if cutlass.const_expr(cfg.beta_slots == 1):
                        beta_tok = toks
                        beta_slot = [cutlass.Int32(0) for _ in toks]
                    else:
                        beta_tok = [tok // cutlass.Int32(cfg.beta_slots) for tok in toks]
                        beta_slot = [tok - row * cutlass.Int32(cfg.beta_slots) for tok, row in zip(toks, beta_tok)]
                if cutlass.const_expr(cfg.tinv_source == "compute" and (cfg.beta_sigmoid or mBeta.element_type != cutlass.Float32)):
                    beta_raw = [
                        mBeta[beta_tok[col], beta_slot[col], head_o].to(cutlass.Float32) if pos_valid[col] else cutlass.Float32(0.0) for col in range(n_cols)
                    ]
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

                # ---- Beta load: GMEM -> SMEM (per-element cp.async) ------------------
                if cutlass.const_expr(cfg.tinv_source == "compute"):
                    beta_idx = beta_index.idx
                    bars.mb_beta_done[beta_idx].wait(beta_index.phase)
                    beta_index = advance(beta_index, cfg.smem_beta_stages)
                    if cutlass.const_expr(cfg.beta_sigmoid or mBeta.element_type != cutlass.Float32):
                        for col in cutlass.range_constexpr(n_cols):
                            pos = lane_idx + col * cfg.threads_per_warp
                            beta_value = beta_raw[col]
                            if cutlass.const_expr(cfg.beta_sigmoid):
                                beta_value = (sigmoid(beta_value) * (2.0 if cfg.allow_neg_eigval else 1.0)).to(mBeta.element_type).to(cutlass.Float32)
                                beta_value = beta_value if pos_valid[col] else cutlass.Float32(0.0)
                            sBeta[pos, 0, beta_idx] = beta_value
                        bars.mb_beta_ready[beta_idx].arrive()
                    else:
                        for col in cutlass.range_constexpr(n_cols):
                            pos = lane_idx + col * cfg.threads_per_warp
                            src = mBeta.iterator + mBeta.layout((beta_tok[col], beta_slot[col], head_o))
                            dst = sBeta.iterator + sBeta.layout((pos, 0, beta_idx))
                            cp_size = cutlass.Int32(4) * cutlass.Int32(pos_valid[col])
                            nvvm.cp_async_shared_global(dst, src, 4, nvvm.LoadCacheModifier.CA, cp_size=cp_size)
                        nvvm.cp_async_mbarrier_arrive(bars.mb_beta_ready[beta_idx].smem_ptr, noinc=True)
        tile_idx, scheduler_state = scheduler_next_tile(cfg, bars, sScheduler, scheduler_state, elect_one, rz)

    for _ in range(cfg.smem_gate_stages):
        bars.mb_gate_done[gate_index.idx].wait(gate_index.phase)
        gate_index = advance(gate_index, cfg.smem_gate_stages)
    if cutlass.const_expr(cfg.tinv_source == "compute"):
        for _ in range(cfg.smem_beta_stages):
            bars.mb_beta_done[beta_index.idx].wait(beta_index.phase)
            beta_index = advance(beta_index, cfg.smem_beta_stages)


@cute.jit
def issue_cg0_gemm(cfg, bmm_kq_k_desc, bmm_q_k_desc, desc_kq_cg0, member: int, acc_cg0, KQ_SEG, KQ_BOX, KQ_SUBTILES, KQ_STEPS):
    """Compute group 0's shared-accumulator GEMM for one chunk of a KQ stage
    (member 0 stages [K;Q], member 1 [Q;K]): the fused [K;Q](S) @ K^T at
    M = 2 b_t, or Q(S) @ K^T alone at M = b_t when the chunk factor comes from GMEM."""
    k_off = 0 if member == 0 else KQ_BOX
    if cutlass.const_expr(cfg.tinv_source == "gmem"):
        q_off = KQ_BOX if member == 0 else 0
        for subtile in cutlass.range_constexpr(KQ_SUBTILES):
            subtile_offset = subtile * KQ_SEG
            mma_ss(
                bmm_q_k_desc, desc_kq_cg0 + (q_off + subtile_offset), desc_kq_cg0 + (k_off + subtile_offset), acc_cg0, accumulate=subtile > 0, k_count=KQ_STEPS
            )
    else:
        for subtile in cutlass.range_constexpr(KQ_SUBTILES):
            subtile_offset = subtile * KQ_SEG
            mma_ss(bmm_kq_k_desc, desc_kq_cg0 + subtile_offset, desc_kq_cg0 + (k_off + subtile_offset), acc_cg0, accumulate=subtile > 0, k_count=KQ_STEPS)


@cute.jit
def copy_seed_to_state(cfg, bars, sSeed, tmem_base_slot, seed_stages):
    """One lane of the tensor-core warp: tcgen05.cp of a seed's ring stages into the fp32 state region (d_v rows x
    STATE_SEED_CALL_BYTES per call), one commit that publishes the seed and one commit per stage that releases it.  The
    commits stand behind the copies in the same thread, so each completes when the copies have read their stage."""
    calls_per_subtile = STATE_SEED_BOX_BYTES // STATE_SEED_CALL_BYTES
    calls_per_fill = cfg.seed_subtiles_per_fill * calls_per_subtile
    subtile_desc_stride = (cfg.d_v * STATE_SEED_BOX_BYTES) // STATE_SEED_DESC_STEP_BYTES
    call_desc_steps = STATE_SEED_CALL_BYTES // STATE_SEED_DESC_STEP_BYTES
    cols_per_call = STATE_SEED_CALL_BYTES // 4
    seed_col = (tmem_base_slot.load() & 0xFFFF) + cfg.tmem_state_acc_offset
    for fill in cutlass.range_constexpr(cfg.seed_fills):
        desc_seed = desc_opaque(sSeed[seed_stages[fill]].desc())
        for call in cutlass.range_constexpr(calls_per_fill):
            nvvm.tcgen05_cp(
                nvvm.Tcgen05CpShape.SHAPE_128X256B,
                nvvm.make_tmem_ptr(seed_col + (fill * calls_per_fill + call) * cols_per_call, cutlass.Float32),
                desc_seed + ((call // calls_per_subtile) * subtile_desc_stride + (call % calls_per_subtile) * call_desc_steps),
                group=nvvm.CTAGroup.CTA_1,
            )
    bars.mb_seed_ready[0].arrive(cta_group=1)
    for fill in cutlass.range_constexpr(cfg.seed_fills):
        bars.mb_kq_done[seed_stages[fill]].arrive(cta_group=1)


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
    sA,
    sScheduler,
    bars,
    rz,
):
    """MMA issuer role (warp 10): persistent scheduler loop issuing every
    tcgen05 GEMM."""
    nvvm.setmaxregister(cfg.num_regs_other, nvvm.SetMaxRegisterAction.DECREASE)

    o_acc_index = PipelineState.start(phase=1)
    o_state_scale_index = PipelineState.start(phase=0)
    kv_acc_index = PipelineState.start(phase=1)
    kq_index = PipelineState.start(phase=0)
    cg0_acc_index = PipelineState.start(phase=1)
    kq_cg0_index = PipelineState.start(phase=0)
    tinv_index = PipelineState.start(phase=0)
    a_index = PipelineState.start(phase=0)
    state_input_index = PipelineState.start(phase=0)
    y_input_ready = PipelineState.start(phase=0)
    u_input_ready = PipelineState.start(phase=0)
    decay_u_input_ready = PipelineState.start(phase=0)

    elect_one = nvvm.elect_sync()

    nvvm.tcgen05_alloc(tmem_base_slot, cutlass.Int32(512), group=nvvm.CTAGroup.CTA_1)
    nvvm.barrier_cta_sync(cfg.tmem_lifecycle_barrier_id, thread_count=cfg.tmem_user_threads)

    # ---- chunk-invariant GEMM descriptors --------------------------------------------
    instruction_descriptor_qk = nvvm.Tcgen05InstrDesc.build(
        c_dtype=cutlass.Float32,
        a_dtype=cfg.io_dtype,
        b_dtype=cfg.io_dtype,
        n_dim=cfg.b_t,
        m_dim=2 * cfg.b_t,
    )
    bmm_kq_k_desc = MmaDesc(
        M=2 * cfg.b_t,
        N=cfg.b_t,
        K=cfg.d_k,
        bpe_a=cfg.io_dtype.width // 8,
        bpe_b=cfg.io_dtype.width // 8,
        tile_k_hw=16,
        btranspose=False,
        cta_group=1,
        idesc=instruction_descriptor_qk,
        kind=nvvm.Tcgen05MMAKind.F16,
    )
    instruction_descriptor_q_k = nvvm.Tcgen05InstrDesc.build(
        c_dtype=cutlass.Float32,
        a_dtype=cfg.io_dtype,
        b_dtype=cfg.io_dtype,
        n_dim=cfg.b_t,
        m_dim=cfg.b_t,
    )
    bmm_q_k_desc = MmaDesc(
        M=cfg.b_t,
        N=cfg.b_t,
        K=cfg.d_k,
        bpe_a=cfg.io_dtype.width // 8,
        bpe_b=cfg.io_dtype.width // 8,
        tile_k_hw=16,
        btranspose=False,
        cta_group=1,
        idesc=instruction_descriptor_q_k,
        kind=nvvm.Tcgen05MMAKind.F16,
    )
    bytes_per_element = cfg.io_dtype.width // 8
    instruction_descriptor_q_state = nvvm.Tcgen05InstrDesc.build(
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
        idesc=instruction_descriptor_q_state,
        kind=nvvm.Tcgen05MMAKind.F16,
    )
    bmm_state_q_desc = bmm_state_k_desc
    instruction_descriptor_qkv_ts = nvvm.Tcgen05InstrDesc.build(
        c_dtype=cutlass.Float32,
        a_dtype=cfg.io_dtype,
        b_dtype=cfg.io_dtype,
        n_dim=cfg.b_t,
        m_dim=cfg.d_v,
    )
    bmm_u_a_desc = MmaDesc(
        M=cfg.d_v,
        N=cfg.b_t,
        K=cfg.b_t,
        bpe_a=bytes_per_element,
        bpe_b=bytes_per_element,
        tile_k_hw=16,
        btranspose=False,
        atranspose=False,
        cta_group=1,
        idesc=instruction_descriptor_qkv_ts,
        kind=nvvm.Tcgen05MMAKind.F16,
    )
    bmm_y_t_inv_desc = bmm_u_a_desc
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
    KQ_SUBTILES = bmm_kq_k_desc.num_subtiles
    KQ_STEPS = bmm_kq_k_desc.steps_per_subtile
    KQ_A_SEG = KQ_STEPS * bmm_state_k_desc.tmem_advance_A

    ACC_STAGE_COLS = cfg.b_t
    KV_ACC_STAGE_COLS = cfg.d_k
    STATE_INP_STAGE_COLS = cfg.d_k // 2
    INP_SLOT_COLS = cfg.b_t // 2

    tmem_cg0_acc_col = (tmem_base_slot.load() & 0xFFFF) + cfg.tmem_cg0_acc_offset
    if cutlass.const_expr(cfg.state_seed_copy):
        # A seed fill is read through the ring stage's own descriptor form: K-major rows of 128 B under the 128-byte swizzle.
        sSeed = SmemTile(
            base=sKQ.base,
            elems_per_stage=sKQ.elems_per_stage,
            stages=sKQ.stages,
            leading_byte_offset=0,
            stride_byte_offset=sKQ.stride_byte_offset,
            layout=sKQ.layout,
        )
        # Pre-armed: the block's first work item with chunks has no predecessor in the fp32 state region.
        state_free_index = PipelineState.start(phase=1)

    scheduler_state = PipelineState.start(phase=0)
    tile_idx, scheduler_state = scheduler_first_tile(cfg, bars, sScheduler, scheduler_state, bidx, elect_one, rz)
    while tile_idx < total_tiles:
        batch_idx, head_idx, batch_start, batch_end, batch_seqlen, batch_num_chunks, write_start, write_end, compute_start, compute_end = decode_work_item(
            cfg, tile_idx, mWorkItems
        )
        n_local = write_end - compute_start

        # ---- [K;Q] K^T or Q K^T of the first pair ------------------------------------
        if n_local > 0:
            cg0_acc_idx = cg0_acc_index.idx
            bars.mb_cg0_acc_done[cg0_acc_idx].wait(cg0_acc_index.phase)
            cg0_acc_index = advance(cg0_acc_index, cfg.tmem_cg0_acc_stages)
            if cutlass.const_expr(cfg.state_seed_copy):
                # A seeded item's seed fills stand in ring order in front of its first chunk: the look-ahead index passes
                # them here, the chunk index behind this product.
                if item_is_seeded(cfg, compute_start):
                    for _ in cutlass.range_constexpr(cfg.seed_fills):
                        kq_cg0_index = advance(kq_cg0_index, cfg.smem_kq_stages)
            kq_cg0_idx = kq_cg0_index.idx
            bars.mb_kq_ready[kq_cg0_idx].wait(kq_cg0_index.phase)
            kq_cg0_index = advance(kq_cg0_index, cfg.smem_kq_stages)
            desc_kq_cg0 = desc_opaque(sKQ[kq_cg0_idx].desc())
            acc_cg0 = nvvm.make_tmem_ptr(tmem_cg0_acc_col + cg0_acc_idx * cfg.b_t, cutlass.Float32)
            issue_cg0_gemm(cfg, bmm_kq_k_desc, bmm_q_k_desc, desc_kq_cg0, 0, acc_cg0, KQ_SEG, KQ_BOX, KQ_SUBTILES, KQ_STEPS)
            if elect_one:
                bars.mb_cg0_acc_ready[cg0_acc_idx].arrive(cta_group=1)
            if cutlass.const_expr(cfg.state_seed_copy):
                if item_is_seeded(cfg, compute_start):
                    for _ in cutlass.range_constexpr(cfg.seed_fills):
                        kq_index = advance(kq_index, cfg.smem_kq_stages)
        if n_local > 1:
            cg0_acc_idx = cg0_acc_index.idx
            bars.mb_cg0_acc_done[cg0_acc_idx].wait(cg0_acc_index.phase)
            cg0_acc_index = advance(cg0_acc_index, cfg.tmem_cg0_acc_stages)
            kq_cg0_idx = kq_cg0_index.idx
            bars.mb_kq_ready[kq_cg0_idx].wait(kq_cg0_index.phase)
            kq_cg0_index = advance(kq_cg0_index, cfg.smem_kq_stages)
            desc_kq_cg0 = desc_opaque(sKQ[kq_cg0_idx].desc())
            acc_cg0 = nvvm.make_tmem_ptr(tmem_cg0_acc_col + cg0_acc_idx * cfg.b_t, cutlass.Float32)
            issue_cg0_gemm(cfg, bmm_kq_k_desc, bmm_q_k_desc, desc_kq_cg0, 1, acc_cg0, KQ_SEG, KQ_BOX, KQ_SUBTILES, KQ_STEPS)
            if elect_one:
                bars.mb_cg0_acc_ready[cg0_acc_idx].arrive(cta_group=1)
        if cutlass.const_expr(cfg.state_seed_copy):
            # ---- the seed: ring stages -> the fp32 state region, behind the previous item's last read of it ----
            if n_local > 0:
                bars.mb_state_free[0].wait(state_free_index.phase)
                state_free_index = advance(state_free_index, 1)
                if item_is_seeded(cfg, compute_start):
                    # The seed fills stand seed_fills ring positions behind the chunk index, which has passed them.
                    seed_stages = []
                    for fill in cutlass.range_constexpr(cfg.seed_fills):
                        seed_pos = kq_index.idx + (cfg.smem_kq_stages - cfg.seed_fills + fill)
                        seed_stage = seed_pos % cfg.smem_kq_stages
                        seed_stages.append(seed_stage)
                        bars.mb_kq_ready[seed_stage].wait(kq_index.phase ^ 1 ^ (seed_pos // cfg.smem_kq_stages))
                    if elect_one:
                        copy_seed_to_state(cfg, bars, sSeed, tmem_base_slot, seed_stages)

        block_pos = compute_start % cutlass.Int32(cfg.expand_num) if cutlass.const_expr(cfg.expand_num > 1) else cutlass.Int32(0)
        for peel in cutlass.range_constexpr(1 if cfg.use_initial_state else 2):
            have_state = cutlass.Boolean(True) if cutlass.const_expr(cfg.use_initial_state) else cutlass.const_expr(peel == 1)
            peel_stop = n_local if cutlass.const_expr(peel == 1 or cfg.use_initial_state) else cutlass.min(n_local, 1)
            for local_idx in cutlass.range(peel, peel_stop, 1):  # noqa: B007
                kq_idx = kq_index.idx
                member = local_idx & 1
                state_input_idx = state_input_index.idx
                q_state_acc_idx = o_acc_index.idx
                tinv_idx = tinv_index.idx
                a_idx = a_index.idx
                o_scale_idx = o_state_scale_index.idx
                kv_acc_idx = kv_acc_index.idx
                kq_member_off = member * KQ_BOX
                desc_k = desc_opaque(sKQ[kq_idx].desc() + kq_member_off)
                desc_q = desc_opaque(sKQ[kq_idx].desc() + (KQ_BOX - kq_member_off))
                desc_tinv = desc_opaque(sTinv[tinv_idx].desc())
                desc_a = desc_opaque(sA[a_idx].desc())
                desc_k_trans = desc_opaque(sKQ_trans[kq_idx].desc() + kq_member_off)
                tmem_col = tmem_base_slot.load() & 0xFFFF
                tmem_input_col = tmem_col + cfg.tmem_y_decay_u_input_offset
                y_input_ptr = nvvm.make_tmem_ptr(tmem_input_col, cutlass.Int8)
                u_input_ptr = nvvm.make_tmem_ptr(tmem_input_col, cutlass.Int8)
                decay_u_input_ptr = nvvm.make_tmem_ptr(tmem_input_col + INP_SLOT_COLS, cutlass.Int8)
                k_state_acc_ptr = nvvm.make_tmem_ptr(tmem_col + cfg.tmem_cg1_acc_offset, cutlass.Float32)
                u_acc_ptr = k_state_acc_ptr
                state_a_ptr = nvvm.make_tmem_ptr(tmem_col + cfg.tmem_state_input_offset + state_input_idx * STATE_INP_STAGE_COLS, cutlass.Int8)
                q_state_acc_ptr = nvvm.make_tmem_ptr(tmem_col + cfg.tmem_q_state_acc_offset + q_state_acc_idx * ACC_STAGE_COLS, cutlass.Float32)
                qkv_acc_ptr = nvvm.make_tmem_ptr(tmem_col + cfg.tmem_q_state_acc_offset + o_scale_idx * ACC_STAGE_COLS, cutlass.Float32)
                state_acc_ptr = nvvm.make_tmem_ptr(tmem_col + cfg.tmem_state_acc_offset + kv_acc_idx * KV_ACC_STAGE_COLS, cutlass.Float32)

                kq_index = advance(kq_index, cfg.smem_kq_stages)

                # ---- Q K^T lookahead (member 1) = Q(S) @ K^T -------------------------
                if member == 1:
                    if local_idx + 2 < n_local:
                        cg0_acc_idx = cg0_acc_index.idx
                        bars.mb_cg0_acc_done[cg0_acc_idx].wait(cg0_acc_index.phase)
                        cg0_acc_index = advance(cg0_acc_index, cfg.tmem_cg0_acc_stages)
                        kq_cg0_idx = kq_cg0_index.idx
                        bars.mb_kq_ready[kq_cg0_idx].wait(kq_cg0_index.phase)
                        kq_cg0_index = advance(kq_cg0_index, cfg.smem_kq_stages)
                        desc_kq_cg0 = desc_opaque(sKQ[kq_cg0_idx].desc())
                        acc_cg0 = nvvm.make_tmem_ptr(tmem_cg0_acc_col + cg0_acc_idx * cfg.b_t, cutlass.Float32)
                        issue_cg0_gemm(cfg, bmm_kq_k_desc, bmm_q_k_desc, desc_kq_cg0, 1, acc_cg0, KQ_SEG, KQ_BOX, KQ_SUBTILES, KQ_STEPS)
                        if elect_one:
                            bars.mb_cg0_acc_ready[cg0_acc_idx].arrive(cta_group=1)

                # ---- k state^T = state^T(T) @ K^T ------------------------------------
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

                # ---- q state^T = state^T(T) @ Q^T ------------------------------------
                block_head = cutlass.Boolean(True)
                if cutlass.const_expr(cfg.expand_num > 1 and not cfg.call_invariant_rows):
                    block_head = (block_pos == 0) or (local_idx == 0)
                if block_head:
                    o_acc_index = advance(o_acc_index, cfg.tmem_q_state_acc_stages)
                if have_state and block_head:
                    for subtile in cutlass.range_constexpr(KQ_SUBTILES):
                        subtile_offset = subtile * KQ_SEG
                        state_a_subtile = state_a_ptr.subview(subtile * KQ_A_SEG)
                        for k in cutlass.range_constexpr(KQ_STEPS):
                            mma_ts_step(bmm_state_q_desc, state_a_subtile, desc_q + subtile_offset, q_state_acc_ptr, k, cutlass.Boolean(subtile > 0 or k > 0))
                    if elect_one:
                        bars.mb_o_acc_ready[q_state_acc_idx].arrive(cta_group=1)

                # ---- U^T = Y^T(T) @ (T^-1)^T -----------------------------------------
                bars.mb_t_inv_ready[tinv_idx].wait(tinv_index.phase)
                tinv_index = advance(tinv_index, cfg.smem_t_inv_stages)
                bars.mb_y_input_ready[0].wait(y_input_ready.phase)
                y_input_ready = advance(y_input_ready, 1)
                for k in cutlass.range_constexpr(cfg.b_t // 16):
                    mma_ts_step(bmm_y_t_inv_desc, y_input_ptr, desc_tinv, u_acc_ptr, k, cutlass.Boolean(k > 0))
                if elect_one:
                    bars.mb_u_acc_ready[0].arrive(cta_group=1)
                    bars.mb_t_inv_done[tinv_idx].arrive(cta_group=1)

                # ---- Q K^T lookahead (member 0) = Q(S) @ K^T -------------------------
                if member == 0:
                    if local_idx + 2 < n_local:
                        cg0_acc_idx = cg0_acc_index.idx
                        bars.mb_cg0_acc_done[cg0_acc_idx].wait(cg0_acc_index.phase)
                        cg0_acc_index = advance(cg0_acc_index, cfg.tmem_cg0_acc_stages)
                        kq_cg0_idx = kq_cg0_index.idx
                        bars.mb_kq_ready[kq_cg0_idx].wait(kq_cg0_index.phase)
                        kq_cg0_index = advance(kq_cg0_index, cfg.smem_kq_stages)
                        desc_kq_cg0 = desc_opaque(sKQ[kq_cg0_idx].desc())
                        acc_cg0 = nvvm.make_tmem_ptr(tmem_cg0_acc_col + cg0_acc_idx * cfg.b_t, cutlass.Float32)
                        issue_cg0_gemm(cfg, bmm_kq_k_desc, bmm_q_k_desc, desc_kq_cg0, 0, acc_cg0, KQ_SEG, KQ_BOX, KQ_SUBTILES, KQ_STEPS)
                        if elect_one:
                            bars.mb_cg0_acc_ready[cg0_acc_idx].arrive(cta_group=1)

                # ---- O^T += U input^T(T) @ A^T ---------------------------------------
                bars.mb_a_ready[a_idx].wait(a_index.phase)
                a_index = advance(a_index, cfg.smem_a_stages)
                qkv_block_head = cutlass.Boolean(True)
                if cutlass.const_expr(cfg.expand_num > 1 and not cfg.call_invariant_rows):
                    qkv_block_head = (block_pos == 0) or (local_idx == 0)
                if have_state and qkv_block_head:
                    bars.mb_o_state_scale_acc_done[o_scale_idx].wait(o_state_scale_index.phase)
                    o_state_scale_index = advance(o_state_scale_index, cfg.tmem_q_state_acc_stages)
                bars.mb_u_input_ready[0].wait(u_input_ready.phase)
                u_input_ready = advance(u_input_ready, 1)
                qkv_accumulate = have_state if qkv_block_head else cutlass.Boolean(True)
                for k in cutlass.range_constexpr(cfg.b_t // 16):
                    mma_ts_step(bmm_u_a_desc, u_input_ptr, desc_a, qkv_acc_ptr, k, cutlass.Boolean(True) if cutlass.const_expr(k > 0) else qkv_accumulate)
                if elect_one:
                    bars.mb_a_done[a_idx].arrive(cta_group=1)
                    block_tail = cutlass.Boolean(True)
                    if cutlass.const_expr(cfg.expand_num > 1 and not cfg.call_invariant_rows):
                        block_tail = (block_pos == cutlass.Int32(cfg.expand_num - 1)) or (local_idx == n_local - 1)
                    if block_tail:
                        bars.mb_o_final_acc_ready[o_scale_idx].arrive(cta_group=1)

                # ---- state^T += decayed U^T(T) @ K -----------------------------------
                bars.mb_decay_u_input_ready[0].wait(decay_u_input_ready.phase)
                decay_u_input_ready = advance(decay_u_input_ready, 1)
                kv_acc_index = advance(kv_acc_index, cfg.tmem_state_acc_stages)
                for k in cutlass.range_constexpr(cfg.b_t // 16):
                    mma_ts_step(
                        bmm_decay_u_k_desc,
                        decay_u_input_ptr,
                        desc_k_trans,
                        state_acc_ptr,
                        k,
                        cutlass.Boolean(True) if cutlass.const_expr(k > 0) else have_state,
                    )
                if elect_one:
                    bars.mb_state_acc_ready[kv_acc_idx].arrive(cta_group=1)
                    bars.mb_kq_done[kq_idx].arrive(cta_group=1)

                if cutlass.const_expr(cfg.expand_num > 1):
                    block_pos = cutlass.Int32(0) if block_pos == cutlass.Int32(cfg.expand_num - 1) else block_pos + 1

        tile_idx, scheduler_state = scheduler_next_tile(cfg, bars, sScheduler, scheduler_state, elect_one, rz)

    bars.mb_tmem_done[0].wait(0)
    nvvm.tcgen05_relinquish_alloc_permit(group=nvvm.CTAGroup.CTA_1)
    nvvm.tcgen05_dealloc(
        nvvm.make_tmem_ptr(tmem_base_slot.load() & 0xFFFF, cutlass.Int8),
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
    tidx,
    desc_q_base,
    desc_k_base,
    desc_v_base,
    mScheduler,
    sScheduler,
    bars,
    q_ratio,
    k_ratio,
    v_ratio,
    arr_words,
    mSeedIndices=None,
    state_seed_map=None,
    mLevelOrder=None,
    mSeqPlan=None,
    late_words=None,
):
    """TMA-LDG warp role (warp 9): persistent scheduler loop + per-chunk
    Q/K/V G->S TMA loads, plus the chunk-factor tile TMA loads at the V
    cadence when the chunk factor comes from GMEM.  K and V come through
    their (token, slot, head, dim) descriptor families (tma_load_family);
    every descriptor is acquired once per distinct batch of the CTA."""
    nvvm.setmaxregister(cfg.num_regs_other, nvvm.SetMaxRegisterAction.DECREASE)
    acquired_batch = cutlass.Int32(-1)

    kq_index = PipelineState.start(phase=1)
    v_index = PipelineState.start(phase=1)
    scheduler_state = PipelineState.start(phase=1)
    if cutlass.const_expr(cfg.tinv_source == "gmem"):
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
    tidx % cfg.threads_per_warp
    if cutlass.const_expr(len(cfg.level_stress) > 0 and cfg.level_stress[1] >= 0):
        if (cutlass.Int32(bidx) >= cutlass.Int32(cfg.level_stress[1])) and (cutlass.Int32(bidx) < cutlass.Int32(cfg.level_stress[1] + cfg.level_stress[2])):
            timer_sleep(cfg.level_stress[3])
    tile_idx, scheduler_state = scheduler_publish_first(cfg, bars, sScheduler, mScheduler, scheduler_state, bidx, num_ctas, elect_one, total_tiles, mLevelOrder)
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
    if cutlass.const_expr(cfg.state_seed_copy):
        # A seed fill = one ring stage of seed subtiles (d_v rows x 128 B each), loaded in boxes of seed_box_cols fp32 columns.
        sSeed_tma = SmemTile(
            base=sKQ_raw,
            elems_per_stage=kq_stage_elements,
            stages=cfg.smem_kq_stages,
            leading_byte_offset=0,
            stride_byte_offset=0,
            layout=0,
            tma_loads_per_tile=cfg.seed_subtiles_per_fill,
            tma_granu_elems=cfg.seed_box_cols,
            tma_subtile_stride_elems=kq_stage_elements // cfg.seed_subtiles_per_fill,
        )
        seed_tma = GmemTileTma(state_seed_map)
    while tile_idx < total_tiles:
        batch_idx, head_idx, batch_start, batch_end, batch_seqlen, batch_num_chunks, write_start, write_end, compute_start, compute_end = decode_work_item(
            cfg, tile_idx, mWorkItems
        )

        head_o, v_offset = decode_head(cfg, head_idx)
        head_q = head_idx // q_ratio
        head_k = head_idx // k_ratio
        head_v = head_idx // v_ratio
        slot = batch_idx * desc_qwords
        desc_q_slot = (desc_q_base + slot).tospace(cutlass.AddressSpace.generic)
        desc_k_family = desc_k_base + slot
        desc_v_family = desc_v_base + slot
        late_rows = None
        if cutlass.const_expr(late_words is not None):
            late_rows = cutlass.Int32(0)
        if cutlass.const_expr(cfg.tinv_source == "gmem"):
            desc_tinv_slot = (desc_tinv_base + slot).tospace(cutlass.AddressSpace.generic)
        if batch_idx != acquired_batch:
            acquired_batch = batch_idx
            if elect_one:
                tma_tensormap_acquire(desc_q_slot)
                for s in cutlass.range_constexpr(1 if cfg.b_t % cfg.k_slots == 0 else cfg.k_slots + 1):
                    tma_tensormap_acquire((desc_k_family + s * arr_words).tospace(cutlass.AddressSpace.generic))
                for s in cutlass.range_constexpr(1 if cfg.b_t % cfg.v_slots == 0 else cfg.v_slots + 1):
                    tma_tensormap_acquire((desc_v_family + s * arr_words).tospace(cutlass.AddressSpace.generic))
                if cutlass.const_expr(late_words is not None):
                    if batch_num_chunks > cutlass.Int32(cfg.expand_num):
                        tma_tensormap_acquire((desc_q_base + slot + late_words).tospace(cutlass.AddressSpace.generic))
                        for s in cutlass.range_constexpr(1 if cfg.b_t % cfg.k_slots == 0 else cfg.k_slots + 1):
                            tma_tensormap_acquire((desc_k_family + s * arr_words + late_words).tospace(cutlass.AddressSpace.generic))
                        for s in cutlass.range_constexpr(1 if cfg.b_t % cfg.v_slots == 0 else cfg.v_slots + 1):
                            tma_tensormap_acquire((desc_v_family + s * arr_words + late_words).tospace(cutlass.AddressSpace.generic))
                if cutlass.const_expr(cfg.tinv_source == "gmem"):
                    tma_tensormap_acquire(desc_tinv_slot)

        if write_end > compute_start:
            if cutlass.const_expr(cfg.state_seed_copy):
                # ---- the seed fills of a seeded item, in ring order in front of its first K + Q fill ----
                if item_is_seeded(cfg, compute_start):
                    seed_row = batch_idx
                    if cutlass.const_expr(mSeedIndices is not None):
                        seed_row = cutlass.Int32(mSeedIndices[batch_idx])
                    for fill in cutlass.range_constexpr(cfg.seed_fills):
                        kq_idx = kq_index.idx
                        bars.mb_kq_done[kq_idx].wait(kq_index.phase)
                        kq_index = advance(kq_index, cfg.smem_kq_stages)
                        if elect_one:
                            bars.mb_kq_ready[kq_idx].arrive(n_bytes=cfg.tma_kq_bytes)
                        seed_slice = seed_tma(cutlass.Int32(fill * cfg.seed_subtiles_per_fill * cfg.seed_box_cols), v_offset, head_o, seed_row)
                        tma_load_tile(sSeed_tma[kq_idx], seed_slice, bars.mb_kq_ready[kq_idx].smem_ptr)
            kq_idx = kq_index.idx
            bars.mb_kq_done[kq_idx].wait(kq_index.phase)
            kq_index = advance(kq_index, cfg.smem_kq_stages)
            kq_bytes = cfg.tma_kq_bytes
            if cutlass.const_expr(mSeqPlan is not None):
                # the q box starts behind the block's skipped tokens: those rows of the tile are not loaded
                late_tokens = cutlass.Int32(mSeqPlan[batch_idx, SEQ_PLAN_SKIP])
                first_skip = late_tokens * cutlass.Int32(box_elems)
                q_skip = first_skip
                if cutlass.const_expr(late_words is not None):
                    # behind the first block a late map starts at the sequence's first q / O token: its skipped tokens lie below
                    late_rows = late_tokens * cutlass.Int32(cfg.expand_num)
                    q_skip = first_skip if compute_start < cutlass.Int32(cfg.expand_num) else cutlass.Int32(0)
                kq_bytes = cutlass.Int32(cfg.tma_kq_bytes) - q_skip * cutlass.Int32((cfg.d_k // box_elems) * bytes_per_element)
            if elect_one:
                bars.mb_kq_ready[kq_idx].arrive(n_bytes=kq_bytes)
            tok_coord = compute_start * cutlass.Int32(cfg.b_t)
            q_coord = tok_coord if cutlass.const_expr(cfg.expand_num == 1) else (compute_start // cutlass.Int32(cfg.expand_num)) * cutlass.Int32(cfg.b_t)
            kq_tile = sKQ_lo_tma[kq_idx]
            tma_load_family(
                kq_tile,
                desc_k_family,
                arr_words,
                head_k,
                compute_start,
                bars.mb_kq_ready[kq_idx].smem_ptr,
                cutlass.Int32(0),
                cfg.b_t,
                cfg.k_slots,
                late_words=late_words,
                late_chunk=cfg.expand_num,
                late_rows=late_rows,
            )
            q_slice = tma_slice_runtime_desc(desc_q_slot, cutlass.Int32(0), head_q, q_coord)
            if cutlass.const_expr(late_words is not None):
                q_shift = late_words if compute_start >= cutlass.Int32(cfg.expand_num) else cutlass.Int32(0)
                q_below = late_tokens if compute_start >= cutlass.Int32(cfg.expand_num) else cutlass.Int32(0)
                q_slice = tma_slice_runtime_desc(
                    (desc_q_base + slot + q_shift).tospace(cutlass.AddressSpace.generic), cutlass.Int32(0), head_q, q_coord - q_below
                )
            if cutlass.const_expr(mSeqPlan is not None):
                tma_load_tile(kq_tile.shifted(cutlass.Int32(kq_box_elements) + q_skip), q_slice, bars.mb_kq_ready[kq_idx].smem_ptr, acquire=False)
            else:
                tma_load_tile(kq_tile.shifted(kq_box_elements), q_slice, bars.mb_kq_ready[kq_idx].smem_ptr, acquire=False)
            for chunk_idx in cutlass.range(compute_start + 1, write_end):
                tok_coord = chunk_idx * cutlass.Int32(cfg.b_t)

                # ---- K + Q load (interleaved) ----------------------------------------
                kq_idx = kq_index.idx
                bars.mb_kq_done[kq_idx].wait(kq_index.phase)
                kq_index = advance(kq_index, cfg.smem_kq_stages)
                if cutlass.const_expr(late_words is not None):
                    # behind the sequence's first block q loads whole, through the late map
                    q_late = chunk_idx >= cutlass.Int32(cfg.expand_num)
                    q_skip = cutlass.Int32(0) if q_late else first_skip
                    kq_bytes = cutlass.Int32(cfg.tma_kq_bytes) - q_skip * cutlass.Int32((cfg.d_k // box_elems) * bytes_per_element)
                if elect_one:
                    bars.mb_kq_ready[kq_idx].arrive(n_bytes=kq_bytes)
                member = (chunk_idx - compute_start) & 1
                kq_tile = sKQ_lo_tma[kq_idx]
                q_coord = tok_coord if cutlass.const_expr(cfg.expand_num == 1) else (chunk_idx // cutlass.Int32(cfg.expand_num)) * cutlass.Int32(cfg.b_t)
                q_slice = tma_slice_runtime_desc(desc_q_slot, cutlass.Int32(0), head_q, q_coord)
                if cutlass.const_expr(late_words is not None):
                    q_shift = late_words if q_late else cutlass.Int32(0)
                    q_below = late_tokens if q_late else cutlass.Int32(0)
                    q_slice = tma_slice_runtime_desc(
                        (desc_q_base + slot + q_shift).tospace(cutlass.AddressSpace.generic), cutlass.Int32(0), head_q, q_coord - q_below
                    )
                if member == 0:
                    tma_load_family(
                        kq_tile,
                        desc_k_family,
                        arr_words,
                        head_k,
                        chunk_idx,
                        bars.mb_kq_ready[kq_idx].smem_ptr,
                        cutlass.Int32(0),
                        cfg.b_t,
                        cfg.k_slots,
                        late_words=late_words,
                        late_chunk=cfg.expand_num,
                        late_rows=late_rows,
                    )
                    if cutlass.const_expr(mSeqPlan is not None):
                        tma_load_tile(kq_tile.shifted(cutlass.Int32(kq_box_elements) + q_skip), q_slice, bars.mb_kq_ready[kq_idx].smem_ptr, acquire=False)
                    else:
                        tma_load_tile(kq_tile.shifted(kq_box_elements), q_slice, bars.mb_kq_ready[kq_idx].smem_ptr, acquire=False)
                else:
                    if cutlass.const_expr(mSeqPlan is not None):
                        tma_load_tile(kq_tile.shifted(q_skip), q_slice, bars.mb_kq_ready[kq_idx].smem_ptr, acquire=False)
                    else:
                        tma_load_tile(kq_tile, q_slice, bars.mb_kq_ready[kq_idx].smem_ptr, acquire=False)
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
                        late_words=late_words,
                        late_chunk=cfg.expand_num,
                        late_rows=late_rows,
                    )

                # ---- V load ----------------------------------------------------------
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
                    late_words=late_words,
                    late_chunk=cfg.expand_num,
                    late_rows=late_rows,
                )

                # ---- chunk-factor tile load ------------------------------------------
                if cutlass.const_expr(cfg.tinv_source == "gmem"):
                    tinv_idx = tinv_index.idx
                    bars.mb_t_inv_done[tinv_idx].wait(tinv_index.phase)
                    tinv_index = advance(tinv_index, cfg.smem_t_inv_stages)
                    if elect_one:
                        bars.mb_t_inv_ready[tinv_idx].arrive(n_bytes=cfg.tma_tinv_bytes)
                    tinv_row = chunk_idx - cutlass.Int32(1)
                    tinv_slice = tma_slice_runtime_desc(desc_tinv_slot, cutlass.Int32(0), cutlass.Int32(0), head_o, tinv_row)
                    tma_load_tile(sTinv_tma[tinv_idx], tinv_slice, bars.mb_t_inv_ready[tinv_idx].smem_ptr, acquire=False)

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
                late_words=late_words,
                late_chunk=cfg.expand_num,
                late_rows=late_rows,
            )
            if cutlass.const_expr(cfg.tinv_source == "gmem"):
                tinv_idx = tinv_index.idx
                bars.mb_t_inv_done[tinv_idx].wait(tinv_index.phase)
                tinv_index = advance(tinv_index, cfg.smem_t_inv_stages)
                if elect_one:
                    bars.mb_t_inv_ready[tinv_idx].arrive(n_bytes=cfg.tma_tinv_bytes)
                tinv_row = write_end - cutlass.Int32(1)
                tinv_slice = tma_slice_runtime_desc(desc_tinv_slot, cutlass.Int32(0), cutlass.Int32(0), head_o, tinv_row)
                tma_load_tile(sTinv_tma[tinv_idx], tinv_slice, bars.mb_t_inv_ready[tinv_idx].smem_ptr, acquire=False)

        tile_idx, scheduler_state = scheduler_publish_next(cfg, bars, sScheduler, mScheduler, scheduler_state, num_ctas, elect_one, total_tiles, mLevelOrder)

    for _ in range(cfg.smem_kq_stages):
        bars.mb_kq_done[kq_index.idx].wait(kq_index.phase)
        kq_index = advance(kq_index, cfg.smem_kq_stages)
    for _ in range(cfg.smem_v_stages):
        bars.mb_v_done[v_index.idx].wait(v_index.phase)
        v_index = advance(v_index, cfg.smem_v_stages)
    if cutlass.const_expr(cfg.tinv_source == "gmem"):
        for _ in range(cfg.smem_t_inv_stages):
            bars.mb_t_inv_done[tinv_index.idx].wait(tinv_index.phase)
            tinv_index = advance(tinv_index, cfg.smem_t_inv_stages)


@cute.jit
def compute0_warp_group_gmem(
    cfg,
    total_tiles,
    bidx,
    num_ctas,
    cu_seqlens,
    mWorkItems,
    tidx,
    warp_idx,
    tmem_base_slot,
    scale,
    sCumsumlog,
    sCumsumToken,
    sGatePrefix,
    sA,
    sScheduler,
    bars,
    rz,
):
    """Compute warp-group 0 role (warps 0-3) with the chunk factor bulk-loaded
    from GMEM: only the A epilogues remain, every warp staging 16 rows of each
    chunk's Q K^T (the M = b_t accumulator occupies lanes 0-15 of every
    sub-partition)."""

    nvvm.setmaxregister(cfg.num_regs_compute_group_0, nvvm.SetMaxRegisterAction.INCREASE)
    elect_one = nvvm.elect_sync()

    gate_index = PipelineState.start(phase=0)
    cg0_acc_ready = PipelineState.start(phase=0)
    a_index = PipelineState.start(phase=1)
    scheduler_state = PipelineState.start(phase=0)

    num_threads_cg0 = cfg.threads_per_warp * len(cfg.compute_group_0_warp_ids)
    cg0_tidx = tidx % num_threads_cg0
    warp_id = warp_idx - cfg.compute_group_0_warp_ids[0]
    lane_idx = cg0_tidx % cfg.threads_per_warp
    store_row = warp_id * 16 + lane_idx % 16
    store_col = (lane_idx // 16) * 8
    row_lo = warp_id * 16 + lane_idx // 4
    row_hi = row_lo + 8

    num_vals = 32
    FRAG_COLS = 16
    ACC_N_FRAGS = cfg.b_t // FRAG_COLS
    ACC_STAGE_COLS = cfg.b_t
    mask_zero = opaque_f32_zero()
    tile_idx, scheduler_state = scheduler_first_tile(cfg, bars, sScheduler, scheduler_state, bidx, elect_one, rz)

    nvvm.barrier_cta_sync(cfg.tmem_lifecycle_barrier_id, thread_count=cfg.tmem_user_threads)
    tmem_base = tmem_base_slot.load()
    tmem_col = tmem_base & 0xFFFF
    tmem_row = tmem_base >> 16
    row_lo_addr = tmem_row << 16
    tmem_cg0_acc_col = tmem_col + cfg.tmem_cg0_acc_offset
    while tile_idx < total_tiles:
        batch_idx, head_idx, batch_start, batch_end, batch_seqlen, batch_num_chunks, write_start, write_end, compute_start, compute_end = decode_work_item(
            cfg, tile_idx, mWorkItems
        )
        n_local = write_end - compute_start
        n_pairs = (n_local + 1) // 2

        for pair_i in cutlass.range(n_pairs):
            have_m1 = pair_i * 2 + 1 < n_local

            gate0_idx = gate_index.idx
            bars.mb_gate_ready[gate0_idx].wait(gate_index.phase)
            gate_index = advance(gate_index, cfg.smem_gate_stages)
            gate1_idx = gate0_idx
            if have_m1:
                gate1_idx = gate_index.idx
                bars.mb_gate_ready[gate1_idx].wait(gate_index.phase)
                gate_index = advance(gate_index, cfg.smem_gate_stages)

            for member in cutlass.range_constexpr(2):
                member_active = cutlass.Boolean(True) if cutlass.const_expr(member == 0) else have_m1
                if member_active:
                    a_gate_idx = gate0_idx if cutlass.const_expr(member == 0) else gate1_idx

                    # ---- Gate rows for this chunk's A tile ---------------------------
                    a_cumsumlog_rows = [sCumsumlog[row_lo, 0, a_gate_idx], sCumsumlog[row_hi, 0, a_gate_idx]]
                    a_cumsumlog_cols = []
                    for g in cutlass.range_constexpr(8):
                        for b in cutlass.range_constexpr(2):
                            chunk_col = (lane_idx % 4) * 2 + g * 8 + b
                            a_cumsumlog_cols.append(sCumsumlog[chunk_col, 0, a_gate_idx])
                    decay_t_a = []
                    for k in cutlass.range_constexpr(num_vals):
                        hi_row = ((k // 2) % 2) == 1
                        chunk_row = row_hi if cutlass.const_expr(hi_row) else row_lo
                        chunk_col = (lane_idx % 4) * 2 + ((k // 4) * 8 + k % 2)
                        is_lower = chunk_row >= chunk_col
                        col = (k // 4) * 2 + (k % 2)
                        decay_t_a.append(cute.math.exp2(a_cumsumlog_rows[1 if hi_row else 0] - a_cumsumlog_cols[col], fastmath=True) if is_lower else mask_zero)
                    if cutlass.const_expr(cfg.expand_num > 1):
                        a_chunk_idx = compute_start + pair_i * 2 + cutlass.Int32(member)
                        block_chunk = a_chunk_idx % cutlass.Int32(cfg.expand_num)
                        block_slot = (a_chunk_idx // cutlass.Int32(cfg.expand_num)) % cutlass.Int32(cfg.smem_gate_stages)
                        prefix_index = block_chunk - cutlass.Int32(1) if block_chunk >= 1 else cutlass.Int32(0)
                        prefix_start = sGatePrefix[prefix_index, block_slot] if block_chunk >= 1 else cutlass.Float32(0.0)
                        slot_shift = cutlass.Int32(cfg.expand_num - 1) - cutlass.Int32(cfg.b_t) * block_chunk
                        token_slot = [cutlass.Int32(cfg.expand_num) * row_lo + slot_shift, cutlass.Int32(cfg.expand_num) * row_hi + slot_shift]
                        token_cumsum = [sCumsumToken[row_lo, block_slot] - prefix_start, sCumsumToken[row_hi, block_slot] - prefix_start]
                        for k in cutlass.range_constexpr(num_vals):
                            hi_row = ((k // 2) % 2) == 1
                            row_idx = 1 if hi_row else 0
                            chunk_col = (lane_idx % 4) * 2 + ((k // 4) * 8 + k % 2)
                            col = (k // 4) * 2 + (k % 2)
                            decay_t_a[k] = (
                                cute.math.exp2(token_cumsum[row_idx] - a_cumsumlog_cols[col], fastmath=True) if chunk_col <= token_slot[row_idx] else mask_zero
                            )
                        if block_chunk == cutlass.Int32(cfg.expand_num - 1) or a_chunk_idx == write_end - 1:
                            bars.mb_gate_cumsum_done[block_slot].arrive()

                    # ---- A epilogue: A[i,j] = W qk[i,j] * T[i,j] * scale -------------
                    acc_idx = cg0_acc_ready.idx
                    acc_phase = cg0_acc_ready.phase
                    cg0_acc_ready = advance(cg0_acc_ready, cfg.tmem_cg0_acc_stages)
                    a_idx = a_index.idx
                    a_phase = a_index.phase
                    a_index = advance(a_index, cfg.smem_a_stages)
                    bars.mb_cg0_acc_ready[acc_idx].wait(acc_phase)
                    a_vec = nvvm.tcgen05_ld("16x256b", nvvm.make_tmem_ptr(row_lo_addr + tmem_cg0_acc_col + acc_idx * ACC_STAGE_COLS, cutlass.Float32), num=8)
                    nvvm.tcgen05_wait("load")
                    bars.mb_cg0_acc_done[acc_idx].arrive()
                    a_pack = []
                    for k in cutlass.range_constexpr(num_vals // 2):
                        p0, p1 = fmul2(a_vec[2 * k], a_vec[2 * k + 1], decay_t_a[2 * k], decay_t_a[2 * k + 1])
                        v0, v1 = fmul2(p0, p1, scale, scale)
                        a_pack.append(fp32_to_fp16(v0, v1, dtype=cfg.io_dtype))
                    bars.mb_a_done[a_idx].wait(a_phase)
                    a_base = sA[a_idx].base
                    for c in cutlass.range_constexpr(ACC_N_FRAGS):
                        nvvm.stmatrix(
                            a_base + store_row * cfg.b_t + swizzle_xor_128b(store_row, store_col + c * FRAG_COLS),
                            [a_pack[c * 4 + 0], a_pack[c * 4 + 1], a_pack[c * 4 + 2], a_pack[c * 4 + 3]],
                            nvvm.MMALayout.ROW,
                        )
                    nvvm.fence_proxy("async.shared", space="cta")
                    bars.mb_a_ready[a_idx].arrive()

            bars.mb_gate_done[gate0_idx].arrive()
            if have_m1:
                bars.mb_gate_done[gate1_idx].arrive()

        tile_idx, scheduler_state = scheduler_next_tile(cfg, bars, sScheduler, scheduler_state, elect_one, rz)
    for _ in range(cfg.smem_a_stages):
        bars.mb_a_done[a_index.idx].wait(a_index.phase)
        a_index = advance(a_index, cfg.smem_a_stages)


@cute.jit
def cg0_pair(
    cfg,
    have_m1: cutlass.Constexpr[bool],
    pair_i,
    compute_start,
    write_end,
    gate_index,
    beta_index,
    cg0_acc_ready,
    tinv_index,
    a_index,
    pair_half,
    warp_id,
    lane_idx,
    inverse_local_warp,
    half_row_base,
    store_row,
    store_col,
    store_row_frag,
    cg0_tidx,
    row_lo_addr,
    row_hi_addr,
    tmem_cg0_acc_col,
    scale,
    mask_zero,
    sCumsumlog,
    sCumsumToken,
    sGatePrefix,
    sBeta,
    sTinv,
    sA,
    bars,
):
    """One chunk pair of compute group 0 with the chunk factor built in-kernel: both members' KK epilogues, the pair
    inverse, the beta scaling and the A epilogues.  ``have_m1`` False is the odd tail: member 0 alone, warps 0-1 own the
    single inverse and warps 2-3 the single A epilogue, every ring advances once."""
    num_vals = 32
    FRAG_COLS = 16
    ACC_N_FRAGS = cfg.b_t // FRAG_COLS
    ACC_STAGE_COLS = cfg.b_t

    do_kk = have_m1 or pair_half == 0
    do_a = have_m1 or pair_half == 1

    # ---- Gate rows for this warp's KK / A member roles -------------------------------
    gate0_idx = gate_index.idx
    bars.mb_gate_ready[gate0_idx].wait(gate_index.phase)
    gate_index = advance(gate_index, cfg.smem_gate_stages)
    gate1_idx = gate0_idx
    if have_m1:
        gate1_idx = gate_index.idx
        bars.mb_gate_ready[gate1_idx].wait(gate_index.phase)
        gate_index = advance(gate_index, cfg.smem_gate_stages)
    kk_gate_idx = gate1_idx if pair_half == 1 else gate0_idx
    a_gate_idx = gate0_idx if pair_half == 1 else gate1_idx

    row_u0_lo = half_row_base + lane_idx // 4
    row_u0_hi = row_u0_lo + 8
    row_u1_lo = row_u0_lo + 16
    row_u1_hi = row_u0_lo + 24

    kk_cumsumlog_rows = []
    for r in (row_u0_lo, row_u0_hi, row_u1_lo, row_u1_hi):
        kk_cumsumlog_rows.append(sCumsumlog[r, 0, kk_gate_idx])
    kk_cumsumlog_cols = []
    for g in cutlass.range_constexpr(8):
        for b in cutlass.range_constexpr(2):
            chunk_col = (lane_idx % 4) * 2 + g * 8 + b
            kk_cumsumlog_cols.append(sCumsumlog[chunk_col, 0, kk_gate_idx])

    kk_rows = [row_u0_lo, row_u0_hi, row_u1_lo, row_u1_hi]
    decay_t_kk = [mask_zero] * (2 * num_vals)
    if half_row_base == 0:
        decay_t_kk = []
        for u in cutlass.range_constexpr(2):
            for k in cutlass.range_constexpr(num_vals):
                ri = u * 2 + (k // 2) % 2
                row0 = u * 16 + ((k // 2) % 2) * 8
                g = k // 4
                if cutlass.const_expr(8 * g > row0):
                    decay_t_kk.append(mask_zero)
                else:
                    val = cute.math.exp2(kk_cumsumlog_rows[ri] - kk_cumsumlog_cols[g * 2 + k % 2], fastmath=True)
                    if cutlass.const_expr(8 * g < row0):
                        decay_t_kk.append(val)
                    else:
                        chunk_col = (lane_idx % 4) * 2 + (g * 8 + k % 2)
                        decay_t_kk.append(val if chunk_col <= kk_rows[ri] else mask_zero)
    else:
        decay_t_kk = []
        for u in cutlass.range_constexpr(2):
            for k in cutlass.range_constexpr(num_vals):
                ri = u * 2 + (k // 2) % 2
                row0 = 32 + u * 16 + ((k // 2) % 2) * 8
                g = k // 4
                if cutlass.const_expr(8 * g > row0):
                    decay_t_kk.append(mask_zero)
                else:
                    val = cute.math.exp2(kk_cumsumlog_rows[ri] - kk_cumsumlog_cols[g * 2 + k % 2], fastmath=True)
                    if cutlass.const_expr(8 * g < row0):
                        decay_t_kk.append(val)
                    else:
                        chunk_col = (lane_idx % 4) * 2 + (g * 8 + k % 2)
                        decay_t_kk.append(val if chunk_col <= kk_rows[ri] else mask_zero)
    beta0_idx = beta_index.idx
    bars.mb_beta_ready[beta0_idx].wait(beta_index.phase)
    beta_index = advance(beta_index, cfg.smem_beta_stages)
    beta1_idx = beta0_idx
    if have_m1:
        beta1_idx = beta_index.idx
        bars.mb_beta_ready[beta1_idx].wait(beta_index.phase)
        beta_index = advance(beta_index, cfg.smem_beta_stages)
    kk_beta_idx = beta1_idx if pair_half == 1 else beta0_idx
    kk_beta = []
    for r in (row_u0_lo, row_u0_hi, row_u1_lo, row_u1_hi):
        kk_beta.append(sBeta[r, 0, kk_beta_idx])

    # ---- KK epilogue: M kk[i,j] = W kk[i,j] * T[i,j] * Beta[i] -----------------------
    acc0_idx = cg0_acc_ready.idx
    acc0_phase = cg0_acc_ready.phase
    cg0_acc_ready = advance(cg0_acc_ready, cfg.tmem_cg0_acc_stages)
    acc1_idx = acc0_idx
    acc1_phase = acc0_phase
    if have_m1:
        acc1_idx = cg0_acc_ready.idx
        acc1_phase = cg0_acc_ready.phase
        cg0_acc_ready = advance(cg0_acc_ready, cfg.tmem_cg0_acc_stages)
    kk_acc_idx = acc1_idx if pair_half == 1 else acc0_idx
    kk_acc_phase = acc1_phase if pair_half == 1 else acc0_phase
    a_acc_idx = acc0_idx if pair_half == 1 else acc1_idx

    tinv0_idx = tinv_index.idx
    tinv0_phase = tinv_index.phase
    tinv_index = advance(tinv_index, cfg.smem_t_inv_stages)
    tinv1_idx = tinv0_idx
    tinv1_phase = tinv0_phase
    if have_m1:
        tinv1_idx = tinv_index.idx
        tinv1_phase = tinv_index.phase
        tinv_index = advance(tinv_index, cfg.smem_t_inv_stages)
    kk_tinv_idx = tinv1_idx if pair_half == 1 else tinv0_idx
    kk_tinv_phase = tinv1_phase if pair_half == 1 else tinv0_phase

    tinv0_base = sTinv[tinv0_idx].base
    tinv1_base = sTinv[tinv1_idx].base
    kk_base = tinv1_base if pair_half == 1 else tinv0_base
    if do_kk:
        bars.mb_cg0_acc_ready[kk_acc_idx].wait(kk_acc_phase)
        kk_vec_lo = nvvm.tcgen05_ld("16x256b", nvvm.make_tmem_ptr(row_lo_addr + tmem_cg0_acc_col + kk_acc_idx * ACC_STAGE_COLS, cutlass.Float32), num=8)
        kk_vec_hi = nvvm.tcgen05_ld("16x256b", nvvm.make_tmem_ptr(row_hi_addr + tmem_cg0_acc_col + kk_acc_idx * ACC_STAGE_COLS, cutlass.Float32), num=8)
        bars.mb_t_inv_done[kk_tinv_idx].wait(kk_tinv_phase)
        for u in cutlass.range_constexpr(2):
            kk_vec = kk_vec_hi if cutlass.const_expr(u == 1) else kk_vec_lo
            kk_pack = []
            for k in cutlass.range_constexpr(num_vals // 2):
                b0 = kk_beta[u * 2 + 1] if cutlass.const_expr((k % 2) == 1) else kk_beta[u * 2]
                p0, p1 = fmul2(kk_vec[2 * k], kk_vec[2 * k + 1], decay_t_kk[u * num_vals + 2 * k], decay_t_kk[u * num_vals + 2 * k + 1])
                v0, v1 = fmul2(p0, p1, b0, b0)
                kk_pack.append(fp32_to_fp16(v0, v1, dtype=cfg.io_dtype))
            st_row = half_row_base + u * 16 + store_row_frag
            for c in cutlass.range_constexpr(ACC_N_FRAGS):
                nvvm.stmatrix(
                    kk_base + st_row * cfg.b_t + swizzle_xor_128b(st_row, store_col + c * FRAG_COLS),
                    [kk_pack[c * 4 + 0], kk_pack[c * 4 + 1], kk_pack[c * 4 + 2], kk_pack[c * 4 + 3]],
                    nvvm.MMALayout.ROW,
                )

    # ---- pair inverse: warps 0-1 own matrix 0, warps 2-3 matrix 1 --------------------
    inv_base = tinv0_base
    if have_m1:
        inv_base = tinv1_base if warp_id >= 2 else tinv0_base
    do_inv = have_m1 or warp_id < 2

    # ---- diagonal 8x8 inverse --------------------------------------------------------
    nvvm.barrier_cta_sync(
        cfg.inverse_barrier_id,
        thread_count=cfg.inverse_barrier_threads,
    )
    if do_inv:
        invert_diagonal_NxN(cfg, inv_base, inv_base, (inverse_local_warp * cfg.threads_per_warp + lane_idx) // 8, cg0_tidx, 8)
    nvvm.barrier_cta_sync(
        cfg.inverse_barrier_id,
        thread_count=cfg.inverse_barrier_threads,
    )

    # ---- 8x8 -> 16x16 ----------------------------------------------------------------
    blockwise_diagonal_8x8_to_16x16(cfg, tinv0_base, tinv0_base, warp_id * 16, lane_idx)
    if have_m1:
        blockwise_diagonal_8x8_to_16x16(cfg, tinv1_base, tinv1_base, warp_id * 16, lane_idx)
    nvvm.barrier_cta_sync(
        cfg.inverse_barrier_id,
        thread_count=cfg.inverse_barrier_threads,
    )

    # ---- 16x16 -> 32x32 --------------------------------------------------------------
    if do_inv:
        blockwise_diagonal_16x16_to_32x32(cfg, inv_base, inv_base, inverse_local_warp * 32, lane_idx)
    nvvm.barrier_cta_sync(
        cfg.inverse_barrier_id,
        thread_count=cfg.inverse_barrier_threads,
    )

    # ---- 32x32 -> 64x64 --------------------------------------------------------------
    blockwise_diagonal_32x32_to_64x64(cfg, inv_base, inv_base, inverse_local_warp, lane_idx, cfg.inverse_barrier_id, cfg.inverse_barrier_threads)
    nvvm.barrier_cta_sync(
        cfg.inverse_barrier_id,
        thread_count=cfg.inverse_barrier_threads,
    )

    # ---- Beta column scaling, member 0: T^-1[i,j] *= Beta[j] -------------------------
    beta_col = []
    for k in cutlass.range_constexpr(num_vals):
        beta_col.append(sBeta[(lane_idx % 4) * 2 + ((k // 4) * 8 + k % 2), 0, beta0_idx])
    tinv_frags = []
    for c in cutlass.range_constexpr(ACC_N_FRAGS):
        tinv_frags += list(
            nvvm.ldmatrix(
                tinv0_base + store_row * cfg.b_t + swizzle_xor_128b(store_row, store_col + c * FRAG_COLS),
                4,
                nvvm.MMALayout.ROW,
            )
        )
    tinv_pack = []
    for j in cutlass.range_constexpr(num_vals // 2):
        lo, hi = f16x2_to_f32(tinv_frags[j], dtype=cfg.io_dtype)
        s0, s1 = fmul2(lo, hi, beta_col[2 * j], beta_col[2 * j + 1])
        tinv_pack.append(fp32_to_fp16(s0, s1, dtype=cfg.io_dtype))
    for c in cutlass.range_constexpr(ACC_N_FRAGS):
        nvvm.stmatrix(
            tinv0_base + store_row * cfg.b_t + swizzle_xor_128b(store_row, store_col + c * FRAG_COLS),
            [tinv_pack[c * 4 + 0], tinv_pack[c * 4 + 1], tinv_pack[c * 4 + 2], tinv_pack[c * 4 + 3]],
            nvvm.MMALayout.ROW,
        )
    nvvm.fence_proxy("async.shared", space="cta")
    bars.mb_t_inv_ready[tinv0_idx].arrive()
    bars.mb_beta_done[beta0_idx].arrive()

    if have_m1:
        # ---- Beta column scaling, member 1: T^-1[i,j] *= Beta[j] ---------------------
        beta_col = []
        for k in cutlass.range_constexpr(num_vals):
            beta_col.append(sBeta[(lane_idx % 4) * 2 + ((k // 4) * 8 + k % 2), 0, beta1_idx])
        tinv_frags = []
        for c in cutlass.range_constexpr(ACC_N_FRAGS):
            tinv_frags += list(
                nvvm.ldmatrix(
                    tinv1_base + store_row * cfg.b_t + swizzle_xor_128b(store_row, store_col + c * FRAG_COLS),
                    4,
                    nvvm.MMALayout.ROW,
                )
            )
        tinv_pack = []
        for j in cutlass.range_constexpr(num_vals // 2):
            lo, hi = f16x2_to_f32(tinv_frags[j], dtype=cfg.io_dtype)
            s0, s1 = fmul2(lo, hi, beta_col[2 * j], beta_col[2 * j + 1])
            tinv_pack.append(fp32_to_fp16(s0, s1, dtype=cfg.io_dtype))
        for c in cutlass.range_constexpr(ACC_N_FRAGS):
            nvvm.stmatrix(
                tinv1_base + store_row * cfg.b_t + swizzle_xor_128b(store_row, store_col + c * FRAG_COLS),
                [tinv_pack[c * 4 + 0], tinv_pack[c * 4 + 1], tinv_pack[c * 4 + 2], tinv_pack[c * 4 + 3]],
                nvvm.MMALayout.ROW,
            )
        nvvm.fence_proxy("async.shared", space="cta")
        bars.mb_t_inv_ready[tinv1_idx].arrive()
        bars.mb_beta_done[beta1_idx].arrive()

    # ---- A-member decay tile ---------------------------------------------------------
    a_cumsumlog_rows = []
    for r in (row_u0_lo, row_u0_hi, row_u1_lo, row_u1_hi):
        a_cumsumlog_rows.append(sCumsumlog[r, 0, a_gate_idx])
    a_cumsumlog_cols = []
    for g in cutlass.range_constexpr(8):
        for b in cutlass.range_constexpr(2):
            chunk_col = (lane_idx % 4) * 2 + g * 8 + b
            a_cumsumlog_cols.append(sCumsumlog[chunk_col, 0, a_gate_idx])
    decay_t_a = []
    for u in cutlass.range_constexpr(2):
        for k in cutlass.range_constexpr(num_vals):
            hi_row = ((k // 2) % 2) == 1
            chunk_row_u0 = row_u0_hi if cutlass.const_expr(hi_row) else row_u0_lo
            chunk_row_u1 = row_u1_hi if cutlass.const_expr(hi_row) else row_u1_lo
            chunk_row = chunk_row_u1 if cutlass.const_expr(u == 1) else chunk_row_u0
            chunk_col = (lane_idx % 4) * 2 + ((k // 4) * 8 + k % 2)
            is_lower = chunk_row >= chunk_col
            a_row_cumsumlog = a_cumsumlog_rows[u * 2 + (1 if hi_row else 0)]
            col = (k // 4) * 2 + (k % 2)
            decay_t_a.append(cute.math.exp2(a_row_cumsumlog - a_cumsumlog_cols[col], fastmath=True) if is_lower else mask_zero)
    if cutlass.const_expr(cfg.expand_num > 1):
        a_chunk_idx = compute_start + pair_i * 2 + (cutlass.Int32(0) if pair_half == 1 else cutlass.Int32(1))
        block_chunk = a_chunk_idx % cutlass.Int32(cfg.expand_num)
        block_slot = (a_chunk_idx // cutlass.Int32(cfg.expand_num)) % cutlass.Int32(cfg.smem_gate_stages)
        prefix_index = block_chunk - cutlass.Int32(1) if block_chunk >= 1 else cutlass.Int32(0)
        prefix_start = sGatePrefix[prefix_index, block_slot] if block_chunk >= 1 else cutlass.Float32(0.0)
        slot_shift = cutlass.Int32(cfg.expand_num - 1) - cutlass.Int32(cfg.b_t) * block_chunk
        token_cumsum = []
        token_slot = []
        for token_row in (row_u0_lo, row_u0_hi, row_u1_lo, row_u1_hi):
            token_slot.append(cutlass.Int32(cfg.expand_num) * token_row + slot_shift)
            token_cumsum.append(sCumsumToken[token_row, block_slot] - prefix_start)
        for u in cutlass.range_constexpr(2):
            for k in cutlass.range_constexpr(num_vals):
                hi_row = ((k // 2) % 2) == 1
                row_idx = u * 2 + (1 if hi_row else 0)
                chunk_col = (lane_idx % 4) * 2 + ((k // 4) * 8 + k % 2)
                col = (k // 4) * 2 + (k % 2)
                decay_t_a[u * num_vals + k] = (
                    cute.math.exp2(token_cumsum[row_idx] - a_cumsumlog_cols[col], fastmath=True) if chunk_col <= token_slot[row_idx] else mask_zero
                )
        if do_a and (block_chunk == cutlass.Int32(cfg.expand_num - 1) or a_chunk_idx == write_end - 1):
            bars.mb_gate_cumsum_done[block_slot].arrive()
    bars.mb_gate_done[gate0_idx].arrive()
    if have_m1:
        bars.mb_gate_done[gate1_idx].arrive()

    # ---- A epilogue (opposite member, both halves in parallel) -----------------------
    a0_idx = a_index.idx
    a0_phase = a_index.phase
    a_index = advance(a_index, cfg.smem_a_stages)
    a1_idx = a0_idx
    a1_phase = a0_phase
    if have_m1:
        a1_idx = a_index.idx
        a1_phase = a_index.phase
        a_index = advance(a_index, cfg.smem_a_stages)
    my_a_idx = a0_idx if pair_half == 1 else a1_idx
    my_a_phase = a0_phase if pair_half == 1 else a1_phase

    if do_a:
        a_base = sA[my_a_idx].base
        a_vec_lo = nvvm.tcgen05_ld("16x256b", nvvm.make_tmem_ptr(row_lo_addr + tmem_cg0_acc_col + a_acc_idx * ACC_STAGE_COLS, cutlass.Float32), num=8)
        a_vec_hi = nvvm.tcgen05_ld("16x256b", nvvm.make_tmem_ptr(row_hi_addr + tmem_cg0_acc_col + a_acc_idx * ACC_STAGE_COLS, cutlass.Float32), num=8)
        nvvm.tcgen05_wait("load")
        bars.mb_cg0_acc_done[a_acc_idx].arrive()
        bars.mb_a_done[my_a_idx].wait(my_a_phase)
        for u in cutlass.range_constexpr(2):
            a_vec = a_vec_hi if cutlass.const_expr(u == 1) else a_vec_lo
            a_pack = []
            for k in cutlass.range_constexpr(num_vals // 2):
                p0, p1 = fmul2(a_vec[2 * k], a_vec[2 * k + 1], decay_t_a[u * num_vals + 2 * k], decay_t_a[u * num_vals + 2 * k + 1])
                v0, v1 = fmul2(p0, p1, scale, scale)
                a_pack.append(fp32_to_fp16(v0, v1, dtype=cfg.io_dtype))
            st_row = half_row_base + u * 16 + store_row_frag
            for c in cutlass.range_constexpr(ACC_N_FRAGS):
                nvvm.stmatrix(
                    a_base + st_row * cfg.b_t + swizzle_xor_128b(st_row, store_col + c * FRAG_COLS),
                    [a_pack[c * 4 + 0], a_pack[c * 4 + 1], a_pack[c * 4 + 2], a_pack[c * 4 + 3]],
                    nvvm.MMALayout.ROW,
                )
        nvvm.fence_proxy("async.shared", space="cta")
        bars.mb_a_ready[my_a_idx].arrive()
    return gate_index, beta_index, cg0_acc_ready, tinv_index, a_index


@cute.jit
def compute0_warp_group(
    cfg,
    total_tiles,
    bidx,
    num_ctas,
    cu_seqlens,
    mWorkItems,
    tidx,
    warp_idx,
    tmem_base_slot,
    scale,
    sCumsumlog,
    sCumsumToken,
    sGatePrefix,
    sBeta,
    sTinv,
    sA,
    sScheduler,
    bars,
    rz,
):
    """Compute warp-group 0 role (warps 0-3) with the chunk factor built
    in-kernel: each chunk pair's KK epilogues, blockwise inverse, beta
    scaling and A epilogues."""

    nvvm.setmaxregister(cfg.num_regs_compute_group_0, nvvm.SetMaxRegisterAction.INCREASE)
    elect_one = nvvm.elect_sync()

    gate_index = PipelineState.start(phase=0)
    beta_index = PipelineState.start(phase=0)
    cg0_acc_ready = PipelineState.start(phase=0)
    tinv_index = PipelineState.start(phase=1)
    a_index = PipelineState.start(phase=1)
    scheduler_state = PipelineState.start(phase=0)

    num_threads_cg0 = cfg.threads_per_warp * len(cfg.compute_group_0_warp_ids)
    cg0_tidx = tidx % num_threads_cg0
    warp_id = warp_idx - cfg.compute_group_0_warp_ids[0]
    lane_idx = cg0_tidx % cfg.threads_per_warp
    inverse_local_warp = warp_id % 2
    store_row = warp_id * 16 + lane_idx % 16
    store_col = (lane_idx // 16) * 8

    pair_half = warp_id // 2
    half_row_base = inverse_local_warp * 32
    store_row_frag = lane_idx % 16
    mask_zero = opaque_f32_zero()
    chunk_row_lo = warp_id * 16 + lane_idx // 4
    chunk_row_lo + 8
    tile_idx, scheduler_state = scheduler_first_tile(cfg, bars, sScheduler, scheduler_state, bidx, elect_one, rz)

    nvvm.barrier_cta_sync(cfg.tmem_lifecycle_barrier_id, thread_count=cfg.tmem_user_threads)
    tmem_base = tmem_base_slot.load()
    tmem_col = tmem_base & 0xFFFF
    tmem_row = tmem_base >> 16
    row_lo_addr = tmem_row << 16
    row_hi_addr = (tmem_row + 16) << 16
    tmem_cg0_acc_col = tmem_col + cfg.tmem_cg0_acc_offset
    while tile_idx < total_tiles:
        batch_idx, head_idx, batch_start, batch_end, batch_seqlen, batch_num_chunks, write_start, write_end, compute_start, compute_end = decode_work_item(
            cfg, tile_idx, mWorkItems
        )
        n_local = write_end - compute_start

        n_pairs_full = n_local // 2
        for pair_i in cutlass.range(n_pairs_full):
            gate_index, beta_index, cg0_acc_ready, tinv_index, a_index = cg0_pair(
                cfg,
                True,
                pair_i,
                compute_start,
                write_end,
                gate_index,
                beta_index,
                cg0_acc_ready,
                tinv_index,
                a_index,
                pair_half,
                warp_id,
                lane_idx,
                inverse_local_warp,
                half_row_base,
                store_row,
                store_col,
                store_row_frag,
                cg0_tidx,
                row_lo_addr,
                row_hi_addr,
                tmem_cg0_acc_col,
                scale,
                mask_zero,
                sCumsumlog,
                sCumsumToken,
                sGatePrefix,
                sBeta,
                sTinv,
                sA,
                bars,
            )
        if n_local - n_pairs_full * 2 == 1:
            gate_index, beta_index, cg0_acc_ready, tinv_index, a_index = cg0_pair(
                cfg,
                False,
                n_pairs_full,
                compute_start,
                write_end,
                gate_index,
                beta_index,
                cg0_acc_ready,
                tinv_index,
                a_index,
                pair_half,
                warp_id,
                lane_idx,
                inverse_local_warp,
                half_row_base,
                store_row,
                store_col,
                store_row_frag,
                cg0_tidx,
                row_lo_addr,
                row_hi_addr,
                tmem_cg0_acc_col,
                scale,
                mask_zero,
                sCumsumlog,
                sCumsumToken,
                sGatePrefix,
                sBeta,
                sTinv,
                sA,
                bars,
            )
        tile_idx, scheduler_state = scheduler_next_tile(cfg, bars, sScheduler, scheduler_state, elect_one, rz)
    for _ in range(cfg.smem_t_inv_stages):
        bars.mb_t_inv_done[tinv_index.idx].wait(tinv_index.phase)
        tinv_index = advance(tinv_index, cfg.smem_t_inv_stages)
    for _ in range(cfg.smem_a_stages):
        bars.mb_a_done[a_index.idx].wait(a_index.phase)
        a_index = advance(a_index, cfg.smem_a_stages)


@cute.jit
def coalesced_state_loads(gState, gmem_row, row_step, gmem_col, v_offset, num_rounds: int, round_words: int):
    """The global loads of one fp32 state in the coalesced order: per instruction ``g`` every lane reads 16 bytes of row
    ``gmem_row + g * row_step`` at word ``gmem_col`` of the half round.  Returns ``pieces[round][half][g]``."""
    pieces_per_row = STATE_XFER_ROW_WORDS // 4
    rows = [(gState.iterator + gState.layout((gmem_row + row_step * g + v_offset, 0))).raw_ptr() for g in range(pieces_per_row)]
    return [
        [
            [(rows[g] + (i * round_words + half * STATE_XFER_ROW_WORDS) + gmem_col).load(count=4, alignment=16) for g in range(pieces_per_row)]
            for half in range(round_words // STATE_XFER_ROW_WORDS)
        ]
        for i in range(num_rounds)
    ]


@cute.jit
def state_scratch_maps(lane_idx):
    """``(co_off, row_off)``: where lane ``lane_idx`` of a warp finds its 16-byte pieces in the warp's state scratch, in
    fp32 words from the scratch's base.  The scratch is ``STATE_XFER_ROWS`` rows of 64 B under the 64-byte XOR swizzle;
    no descriptor reads it, the swizzle spreads the banks for both access orders.  ``co_off[g]`` is its piece of global
    instruction ``g`` in the coalesced order (piece ``lane % 4`` of scratch row ``8 g + lane // 4``), ``row_off[piece]``
    is piece ``piece`` of its own tensor-memory row (scratch row ``lane``).  The two maps name the same pieces through
    different lanes: lane ``l`` finds at ``row_off[p]`` what lane ``4 (l % 8) + p`` put at ``co_off[l // 8]``, and at
    ``co_off[g]`` what lane ``8 g + l // 4`` put at ``row_off[l % 4]``."""
    rows_per_store = STATE_XFER_ROWS // 4
    pieces_per_row = STATE_XFER_ROW_WORDS // 4
    lane_col = (lane_idx % pieces_per_row) * 4
    co_off = []
    for g in cutlass.range_constexpr(pieces_per_row):
        co_row = cutlass.Int32(g * rows_per_store) + lane_idx // pieces_per_row
        co_off.append(co_row * STATE_XFER_ROW_WORDS + swizzle_xor_64b(co_row, lane_col, elem_bytes=4))
    row_off = []
    for piece in cutlass.range_constexpr(pieces_per_row):
        row_off.append(lane_idx * STATE_XFER_ROW_WORDS + swizzle_xor_64b(lane_idx, cutlass.Int32(piece * 4), elem_bytes=4))
    return co_off, row_off


@cute.jit
def scratch_put(xfer_base, offsets, pieces):
    """The first half of an exchange through a warp's state scratch: every lane stores its 16-byte ``pieces`` at its
    ``offsets``, then the warp synchronises.  Lanes of a warp are not ordered against each other; behind the
    synchronisation every lane's stores are in the scratch for whichever lane loads them (``scratch_take``).  The caller
    is a whole warp in converged control flow."""
    for n in cutlass.range_constexpr(len(offsets)):
        (xfer_base + offsets[n]).store(pieces[n], alignment=16)
    nvvm.bar_warp_sync(cute.arch.FULL_MASK)


@cute.jit
def scratch_take(xfer_base, offsets):
    """The second half of an exchange: every lane loads the 16-byte pieces at its ``offsets`` -- words other lanes of
    the warp stored (``scratch_put``) -- then the warp synchronises, so that no lane stores to the scratch again while
    another still loads from it.  Returns the pieces.  The caller is a whole warp in converged control flow."""
    pieces = [(xfer_base + offsets[n]).load(count=4, alignment=16) for n in range(len(offsets))]
    nvvm.bar_warp_sync(cute.arch.FULL_MASK)
    return pieces


@cute.jit
def coalesced_state_to_tmem(pieces, xfer_base, xfer_co_off, xfer_row_off, tmem_state_addr, num_rounds: int, round_words: int):
    """Through the warp's scratch into the row-per-lane order, then one tcgen05.st per round of ``round_words`` columns.
    Per half round every lane puts the pieces of its global loads and takes its own row's (``scratch_put``,
    ``scratch_take``: the warp synchronises behind either)."""
    pieces_per_row = STATE_XFER_ROW_WORDS // 4
    for i in cutlass.range_constexpr(num_rounds):
        words = []
        for half in cutlass.range_constexpr(round_words // STATE_XFER_ROW_WORDS):
            scratch_put(xfer_base, xfer_co_off, pieces[i][half])
            row_pieces = scratch_take(xfer_base, xfer_row_off)
            for piece in cutlass.range_constexpr(pieces_per_row):
                for t in cutlass.range_constexpr(4):
                    words.append(row_pieces[piece][t])
        nvvm.tcgen05_st(
            "32x32b",
            nvvm.make_tmem_ptr(tmem_state_addr + i * round_words, cutlass.Float32),
            cutlass.Vector.from_elements(tuple(words), cutlass.Float32),
        )


@cute.jit
def coalesced_state_from_tmem(tmem_state_addr, xfer_base, xfer_co_off, xfer_row_off, gmem_rows, gmem_col, num_rounds: int, round_words: int, free_bars=None):
    """One tcgen05.ld per round of ``round_words`` columns, then through the warp's scratch into the coalesced order and
    out: per half round every lane puts its row's pieces and takes the piece of each of its global stores
    (``scratch_put``, ``scratch_take``: the warp synchronises behind either), 8 rows x 64 B per store instruction to
    ``gmem_rows[g]`` at word ``gmem_col`` of the half round.  ``free_bars``, where the seed copy takes the fp32 state
    region over inside this store: every lane arrives ``mb_state_free`` behind the last round's tcgen05.ld (complete:
    tcgen05.wait::ld) and the stores of its first words."""
    pieces_per_row = STATE_XFER_ROW_WORDS // 4
    for i in cutlass.range_constexpr(num_rounds):
        state_vec = nvvm.tcgen05_ld("32x32b", nvvm.make_tmem_ptr(tmem_state_addr + i * round_words, cutlass.Float32), num=32)
        for half in cutlass.range_constexpr(round_words // STATE_XFER_ROW_WORDS):
            scratch_put(
                xfer_base,
                xfer_row_off,
                [
                    cutlass.Vector.from_elements(tuple(state_vec[half * STATE_XFER_ROW_WORDS + piece * 4 + t] for t in range(4)), cutlass.Float32)
                    for piece in range(pieces_per_row)
                ],
            )
            if cutlass.const_expr(free_bars is not None and i == num_rounds - 1 and half == 0):
                # The item's last tcgen05.ld of the fp32 state region is complete and its first words are stored: the
                # region is the next seed's.
                nvvm.tcgen05_wait("load")
                free_bars.mb_state_free[0].arrive()
            store_pieces = scratch_take(xfer_base, xfer_co_off)
            for g in cutlass.range_constexpr(pieces_per_row):
                (gmem_rows[g] + (i * round_words + half * STATE_XFER_ROW_WORDS) + gmem_col).store(store_pieces[g], alignment=16)


@cute.jit
def final_key_put(final_keys, slot, key):
    """Every lane of a compute-group-1 warp stores ``key`` into word ``slot`` of the warp's final-state keys, then the
    warp synchronises.  The lanes store one value, but each loads the words as shared memory holds them
    (``final_key_held``): the synchronisation puts every lane's store in front of every lane's later load."""
    (final_keys + slot).store(key)
    nvvm.bar_warp_sync(cute.arch.FULL_MASK)


@cute.jit
def final_key_held(final_keys, guard_items: int, key):
    """Whether one of the warp's ``guard_items`` final-state keys is ``key``, one value across the warp: every lane
    loads the words, then the warp synchronises, so that no lane stores the next key (``final_key_put``) while another
    still loads."""
    held = cutlass.Boolean(False)
    for entry in cutlass.range_constexpr(guard_items):
        held = held or ((final_keys + entry).load() == key)
    nvvm.bar_warp_sync(cute.arch.FULL_MASK)
    return held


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
    scale,
    sV_trans,
    sCumsumlog,
    sCumprod,
    sCumsumToken,
    sGatePrefix,
    sO,
    sCheckpoint_raw,
    sStateXfer_raw,
    mState_init,
    mComposed,
    mState_out,
    mSeedIndices,
    mFinalIndices,
    checkpoint_every_n_tokens,
    sScheduler,
    bars,
    rz,
    sFinalKeys=None,
    mScheduler=None,
    mLevelOrder=None,
    mSeqPlan=None,
):
    """Compute warp-group 1 role (warps 4-7): persistent scheduler loop
    running the per-chunk state-update and output epilogues.  In a level plan that orders its cut tiles the group adds
    to the level word of an item that hands its state over, behind the final-state store, and takes that item's next
    ticket behind the add (``LEVEL_PLAN``)."""
    nvvm.setmaxregister(cfg.num_regs_compute_group_1, nvvm.SetMaxRegisterAction.INCREASE)

    v_index = PipelineState.start(phase=0)
    gate_index = PipelineState.start(phase=0)
    kv_acc_index = PipelineState.start(phase=0)
    o_acc_ready_index = PipelineState.start(phase=0)
    o_final_acc_ready_index = PipelineState.start(phase=0)
    k_state_ready_index = PipelineState.start(phase=0)
    u_acc_ready_index = PipelineState.start(phase=0)
    o_index = PipelineState.start(phase=1)

    num_threads_cg1 = cfg.threads_per_warp * len(cfg.compute_group_1_warp_ids)
    cg1_tidx = tidx % num_threads_cg1
    lane_idx = cg1_tidx % cfg.threads_per_warp

    elect_one = nvvm.elect_sync()
    state_input_cnt = cutlass.Int32(0)
    ldtm_width = 32
    sttm_width = 16
    num_ldtms = cutlass.const_expr(cfg.d_k // ldtm_width)
    ACC_STAGE_COLS = cfg.b_t
    INP_SLOT_COLS = cfg.b_t // 2
    dv_halves = cutlass.const_expr(cfg.d_v // 64)
    v_o_row = cg1_tidx % 8 + (cg1_tidx // 16 % 2) * 8
    if cutlass.const_expr(cfg.d_v == 128):
        o_col_base = (cg1_tidx // 32 % 2) * 32
        v_o_segment = (cg1_tidx // 64) * (cfg.b_t * 64)
        state_gmem_row = cg1_tidx
        state_row_valid = cutlass.Boolean(True)
    else:
        o_col_base = (cg1_tidx // 32) * 16
        v_o_segment = 0
        state_gmem_row = (cg1_tidx // 32) * 16 + (cg1_tidx % 32) % 16
        state_row_valid = (cg1_tidx % 32) < 16
    state_halves_n = cutlass.const_expr(cfg.d_k // 64)
    state_sub_base = (cg1_tidx // cfg.threads_per_warp) * 16
    state_half_row = (cg1_tidx % cfg.threads_per_warp) // 4
    state_half_col = (cg1_tidx % cfg.threads_per_warp) % 4 * 2
    v_o_col = o_col_base + (cg1_tidx // 8 % 2) * 8
    v_stage_elements = cfg.v_cosize // cfg.smem_v_stages
    o_stage_elements = cfg.o_cosize // cfg.smem_o_stages
    sV_base = sV_trans[0].base
    sO_base = sO[0].base
    num_vals = 32
    if cutlass.const_expr(cfg.state_io_coalesced):
        # The warp's scratch region and this thread's two address maps into it (state_scratch_maps: a row per lane, and
        # 8 rows x 4 pieces per instruction).
        xfer_rows = STATE_XFER_ROWS // 4
        xfer_pieces = STATE_XFER_ROW_WORDS // 4
        xfer_base = sStateXfer_raw.data_ptr() + (cg1_tidx // cfg.threads_per_warp) * (STATE_XFER_ROWS * STATE_XFER_ROW_WORDS)
        xfer_gmem_row = (cg1_tidx // cfg.threads_per_warp) * cfg.threads_per_warp + lane_idx // xfer_pieces
        xfer_gmem_col = (lane_idx % xfer_pieces) * 4
        xfer_co_off, xfer_row_off = state_scratch_maps(lane_idx)

    nvvm.barrier_cta_sync(cfg.tmem_lifecycle_barrier_id, thread_count=cfg.tmem_user_threads)
    tmem_base = tmem_base_slot.load()
    tmem_col = tmem_base & 0xFFFF
    tmem_row = tmem_base >> 16
    row_lo_addr = tmem_row << 16
    (tmem_row + 16) << 16
    tmem_state_col = tmem_col + cfg.tmem_state_acc_offset
    tmem_state_input_col = tmem_col + cfg.tmem_state_input_offset
    tmem_q_state_col = tmem_col + cfg.tmem_q_state_acc_offset
    tmem_input_col = tmem_col + cfg.tmem_y_decay_u_input_offset
    tmem_k_state_col = tmem_col + cfg.tmem_cg1_acc_offset
    tmem_u_acc_col = tmem_k_state_col
    tmem_y_input_col = tmem_input_col
    tmem_u_input_col = tmem_input_col
    tmem_decay_v_col = tmem_input_col + INP_SLOT_COLS
    if cutlass.const_expr(cfg.enable_checkpoints):
        sCheckpoint_base = sCheckpoint_raw.data_ptr()
        checkpoint_cnt = cutlass.Int32(0)
        cg1_tidx % 8 + (cg1_tidx // 16 % 2) * 8
        (cg1_tidx // 8 % 2) * 8 + (cg1_tidx // 32 % 2) * 32

    early_handover = False
    if cutlass.const_expr(cfg.tile_handover_early):
        early_handover = mState_init.element_type == cutlass.Float32
    # With the seed copy an item with chunks hands the fp32 state region to the tensor-core warp exactly once, behind its
    # last tcgen05.ld of the region: inside the coalesced final-state store where one is compiled (free_in_store), behind
    # the final-state section otherwise.
    free_in_store = False
    if cutlass.const_expr(cfg.state_seed_copy and cfg.store_final_state):
        free_in_store = mState_out.element_type == cutlass.Float32
    if cutlass.const_expr(cfg.state_seed_copy):
        seed_ready_index = PipelineState.start(phase=0)
    # A build whose load warp holds a row for a level word sets that word here: one check for both sides.
    sets_level_words = level_sets(cfg, early_handover)
    if cutlass.const_expr(cfg.seed_alias_guard):
        # The warp's keys of the final states it stored last (STATE_SEED_KEY_NONE = none).  Every lane of the warp stores
        # the same words and loads them; no other role touches them.  The address is warp-uniform, so the compare that
        # selects the reload is too.  The words are shared by the warp's lanes: the warp synchronises behind every store
        # of a key and behind the loads of a compare (final_key_put, final_key_held).
        guard_items = cfg.scheduler_stages + 1
        final_keys = sFinalKeys.data_ptr() + (warp_idx - cfg.compute_group_1_warp_ids[0]) * guard_items
        for entry in cutlass.range_constexpr(guard_items):
            final_key_put(final_keys, entry, cutlass.Int32(STATE_SEED_KEY_NONE))
        final_key_slot = cutlass.Int32(0)
    scheduler_state = PipelineState.start(phase=0)
    tile_idx, scheduler_state = scheduler_first_tile(cfg, bars, sScheduler, scheduler_state, bidx, elect_one, rz)
    if cutlass.const_expr(early_handover):
        # The work item, its seed index and its final-state destination are carried one item ahead: loaded here for the
        # block's first item and at each item's end for the next.  A block that owns no first item reads no table row:
        # the row at its index was not written by this launch.
        ahead = (cutlass.Int32(0),) * 10
        ahead_seed_row = cutlass.Int32(0)
        if cutlass.const_expr(cfg.store_final_state):
            ahead_final_dst = cutlass.Int32(-1)
        if tile_idx < total_tiles:
            ahead = decode_work_item(cfg, tile_idx, mWorkItems)
            ahead_seed_row = ahead[0]
            if cutlass.const_expr(mSeedIndices is not None):
                ahead_seed_row = cutlass.Int32(mSeedIndices[ahead[0]])
            if cutlass.const_expr(cfg.store_final_state):
                ahead_final_dst = mWorkItems[tile_idx, WORK_ITEM_FINAL_DST]
        seed_in_tmem = cutlass.Int32(0)
    if cutlass.const_expr(cfg.call_invariant_rows):
        o_cur = cutlass.Int32(0)
    while tile_idx < total_tiles:
        if cutlass.const_expr(early_handover):
            batch_idx, head_idx, batch_start, batch_end, batch_seqlen, batch_num_chunks, write_start, write_end, compute_start, compute_end = ahead
        else:
            batch_idx, head_idx, batch_start, batch_end, batch_seqlen, batch_num_chunks, write_start, write_end, compute_start, compute_end = decode_work_item(
                cfg, tile_idx, mWorkItems
            )
        head_o, v_offset = decode_head(cfg, head_idx)
        seed_row = batch_idx
        if cutlass.const_expr(mSeedIndices is not None):
            if cutlass.const_expr(early_handover):
                seed_row = ahead_seed_row
            else:
                seed_row = cutlass.Int32(mSeedIndices[batch_idx])
        n_local = write_end - compute_start
        if cutlass.const_expr(cfg.enable_checkpoints):
            checkpoint_chunks = checkpoint_every_n_tokens // cutlass.Int32(cfg.b_t)
            checkpoint_mod = compute_start % checkpoint_chunks
        if cutlass.const_expr(mSeqPlan is not None and cfg.store_final_state):
            # a sequence that ends inside a block stores its state at the last block boundary: the chunk that starts from it
            boundary_chunk = cutlass.Int32(0)
            if cutlass.Int32(mSeqPlan[batch_idx, SEQ_PLAN_STORE]) != cutlass.Int32(0):
                boundary_chunk = (batch_seqlen // cutlass.Int32(cfg.b_t * cfg.expand_num)) * cutlass.Int32(cfg.expand_num)
        if n_local > 0:
            if cutlass.const_expr(cfg.use_initial_state):
                if cutlass.const_expr(cfg.state_table and not early_handover):
                    gState_init = mState_init[None, None, head_o, seed_row]
                seed_state = item_is_seeded(cfg, compute_start)
                if seed_state:
                    if cutlass.const_expr(cfg.state_table and not early_handover):
                        seed_vw = 16 // (mState_init.element_type.width // 8)
                        seed_src = (gState_init.iterator + gState_init.layout((state_gmem_row + v_offset, 0))).raw_ptr()
                    if cutlass.const_expr(cfg.has_composed):
                        is_boundary = batch_idx == cutlass.Int32(0)
                        gComposed = mComposed[None, None, head_o, cutlass.Int32(0)]
                        composed_src = (gComposed.iterator + gComposed.layout((state_gmem_row + v_offset, 0))).raw_ptr()
                    if cutlass.const_expr(cfg.state_seed_copy):
                        # The seed is in the fp32 state region when the tensor-core warp's copies have completed.
                        bars.mb_seed_ready[0].wait(seed_ready_index.phase)
                        seed_ready_index = advance(seed_ready_index, 1)
                        if cutlass.const_expr(cfg.seed_alias_guard):
                            # The copied seed was read in front of the final-state stores of the thread block's last work
                            # items: when its block is one of theirs, load it again here, behind them, over the copy.
                            seed_stale = final_key_held(final_keys, guard_items, head_o * cutlass.Int32(STATE_SEED_KEY_HEAD) + seed_row)
                            if seed_stale:
                                if cutlass.const_expr(cfg.level_reload_count):
                                    if level_order_entry(tile_idx, mLevelOrder) < cutlass.Int32(0):
                                        nvvm.atomicrmw("add", level_word(mScheduler, cutlass.Int32(0)), cutlass.Int32(1), mem_order="relaxed", syncscope="gpu")
                                fresh_pieces = coalesced_state_loads(
                                    mState_init[None, None, head_o, seed_row], xfer_gmem_row, xfer_rows, xfer_gmem_col, v_offset, num_ldtms, ldtm_width
                                )
                                coalesced_state_to_tmem(fresh_pieces, xfer_base, xfer_co_off, xfer_row_off, row_lo_addr + tmem_state_col, num_ldtms, ldtm_width)
                    elif cutlass.const_expr(early_handover):
                        # Only an item whose seed did not come in at the previous item's end (the block's first item, and the
                        # items the early path leaves alone) loads it here.
                        if seed_in_tmem == 0:
                            seed_pieces = coalesced_state_loads(
                                mState_init[None, None, head_o, seed_row], xfer_gmem_row, xfer_rows, xfer_gmem_col, v_offset, num_ldtms, ldtm_width
                            )
                            coalesced_state_to_tmem(seed_pieces, xfer_base, xfer_co_off, xfer_row_off, row_lo_addr + tmem_state_col, num_ldtms, ldtm_width)
                    elif cutlass.const_expr(cfg.state_io_coalesced and cfg.state_table and mState_init.element_type == cutlass.Float32):
                        # Every global load first (8 rows x 64 B per instruction), then the transposition round by round.
                        seed_pieces = coalesced_state_loads(gState_init, xfer_gmem_row, xfer_rows, xfer_gmem_col, v_offset, num_ldtms, ldtm_width)
                        coalesced_state_to_tmem(seed_pieces, xfer_base, xfer_co_off, xfer_row_off, row_lo_addr + tmem_state_col, num_ldtms, ldtm_width)
                    else:
                        for i in cutlass.range_constexpr(num_ldtms):
                            words = []
                            if cutlass.const_expr(cfg.state_table):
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
                else:
                    for i in cutlass.range_constexpr(num_ldtms):
                        nvvm.tcgen05_st(
                            "32x32b",
                            nvvm.make_tmem_ptr(row_lo_addr + tmem_state_col + i * ldtm_width, cutlass.Float32),
                            cutlass.Vector.from_elements(tuple(cutlass.Float32(0.0) for _ in range(32)), cutlass.Float32),
                        )
                    nvvm.tcgen05_wait("store")

            for peel in cutlass.range_constexpr(1 if cfg.use_initial_state else 2):
                peel_stop = n_local if cutlass.const_expr(peel == 1 or cfg.use_initial_state) else cutlass.min(n_local, 1)
                for local_idx in cutlass.range(peel, peel_stop, 1):  # noqa: B007
                    chunk_idx = compute_start + local_idx
                    if cutlass.const_expr(cfg.enable_checkpoints):
                        do_checkpoint_now = checkpoint_mod == 0
                        checkpoint_mod = checkpoint_mod + cutlass.Int32(1)
                        checkpoint_mod = cutlass.Int32(0) if checkpoint_mod == checkpoint_chunks else checkpoint_mod
                    if cutlass.const_expr(cfg.enable_checkpoints and not cfg.use_initial_state and not cfg.checkpoint_after_block):
                        if chunk_idx == 0 and write_start == 0:
                            checkpoint_stage = checkpoint_cnt % cfg.smem_checkpoint_stages
                            checkpoint_phase_done = cutlass.Int32(1) ^ ((checkpoint_cnt // cfg.smem_checkpoint_stages) & cutlass.Int32(1))
                            bars.mb_checkpoint_tmastg_done[checkpoint_stage].wait(checkpoint_phase_done)
                            checkpoint_zero_ptr = cutlass.inttoptr(
                                (sCheckpoint_base + checkpoint_stage * cfg.checkpoint_stage_elems).toint(), cutlass.AddressSpace.smem, cutlass.Int32
                            )
                            for z in cutlass.range_constexpr(cfg.checkpoint_stage_elems * (cfg.checkpoint_dtype.width // 8) // 4 // num_threads_cg1):
                                (checkpoint_zero_ptr + cg1_tidx + z * num_threads_cg1).store(cutlass.Int32(0))
                            nvvm.fence_proxy("async.shared", space="cta")
                            bars.mb_checkpoint_tmastg_ready[checkpoint_stage].arrive()
                            checkpoint_cnt = checkpoint_cnt + 1
                    valid_state = cutlass.Boolean(True) if cutlass.const_expr(cfg.use_initial_state) else cutlass.const_expr(peel == 1)

                    gate_idx = gate_index.idx
                    bars.mb_gate_ready[gate_idx].wait(gate_index.phase)
                    gate_index = advance(gate_index, cfg.smem_gate_stages)
                    cumprod_total = sCumprod[sCumprod.shape[0] - 1, 0, gate_idx]

                    # ---- state stage + rescale ---------------------------------------
                    if valid_state:
                        if cutlass.const_expr(cfg.use_initial_state):
                            if local_idx > 0:
                                bars.mb_state_acc_ready[kv_acc_index.idx].wait(kv_acc_index.phase)
                                kv_acc_index = advance(kv_acc_index, cfg.tmem_state_acc_stages)
                        else:
                            bars.mb_state_acc_ready[kv_acc_index.idx].wait(kv_acc_index.phase)
                            kv_acc_index = advance(kv_acc_index, cfg.tmem_state_acc_stages)

                        if cutlass.const_expr(mSeqPlan is not None and cfg.store_final_state):
                            if (chunk_idx == boundary_chunk) and (chunk_idx > 0):
                                boundary_row = batch_idx
                                if cutlass.const_expr(mFinalIndices is not None):
                                    boundary_row = cutlass.Int32(mFinalIndices[batch_idx])
                                gBoundary = mState_out[None, None, head_o, boundary_row]
                                boundary_vw = 16 // (mState_out.element_type.width // 8)
                                boundary_dst = (gBoundary.iterator + gBoundary.layout((state_gmem_row + v_offset, 0))).raw_ptr()
                                for i in cutlass.range_constexpr(num_ldtms):
                                    boundary_vec = nvvm.tcgen05_ld(
                                        "32x32b", nvvm.make_tmem_ptr(row_lo_addr + tmem_state_col + i * ldtm_width, cutlass.Float32), num=32
                                    )
                                    if state_row_valid:
                                        for g in cutlass.range_constexpr(ldtm_width // boundary_vw):
                                            (boundary_dst + i * ldtm_width + g * boundary_vw).store(
                                                cutlass.Vector.from_elements(
                                                    tuple(boundary_vec[g * boundary_vw + t].to(mState_out.element_type) for t in range(boundary_vw)),
                                                    mState_out.element_type,
                                                ),
                                                alignment=16,
                                            )
                                nvvm.tcgen05_wait("load")
                        state_input_stage_idx = state_input_cnt % cfg.tmem_state_input_stages
                        state_regs = [[cutlass.Float32(0.0) for _ in range(num_ldtms)] for _ in range(32)]
                        state_halves = []
                        if cutlass.const_expr(cfg.d_v == 64):
                            for hh in cutlass.range_constexpr(state_halves_n):
                                state_halves.append(
                                    nvvm.tcgen05_ld("16x256b", nvvm.make_tmem_ptr(row_lo_addr + tmem_state_col + hh * 64, cutlass.Float32), num=8)
                                )
                            state_pack = [
                                fp32_to_fp16(state_halves[hh][2 * j], state_halves[hh][2 * j + 1], dtype=cfg.io_dtype)
                                for hh in range(state_halves_n)
                                for j in range(16)
                            ]
                            nvvm.tcgen05_st(
                                "16x128b",
                                nvvm.make_tmem_ptr(row_lo_addr + tmem_state_input_col, cutlass.Int32),
                                cutlass.Vector.from_elements(tuple(state_pack), cutlass.Int32),
                            )
                        else:
                            for i in cutlass.range_constexpr(num_ldtms):
                                state_vec = nvvm.tcgen05_ld(
                                    "32x32b", nvvm.make_tmem_ptr(row_lo_addr + tmem_state_col + i * ldtm_width, cutlass.Float32), num=32
                                )
                                for k in cutlass.range_constexpr(32):
                                    state_regs[k][i] = state_vec[k]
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
                            # ---- state checkpoint ------------------------------------
                            do_checkpoint = do_checkpoint_now and chunk_idx < write_end
                            if cutlass.const_expr(cfg.checkpoint_after_block):
                                do_checkpoint = do_checkpoint and chunk_idx > write_start
                            else:
                                do_checkpoint = do_checkpoint and chunk_idx >= write_start
                            if do_checkpoint:
                                checkpoint_stage = checkpoint_cnt % cfg.smem_checkpoint_stages
                                checkpoint_phase_done = cutlass.Int32(1) ^ ((checkpoint_cnt // cfg.smem_checkpoint_stages) & cutlass.Int32(1))
                                bars.mb_checkpoint_tmastg_done[checkpoint_stage].wait(checkpoint_phase_done)
                                checkpoint_stage_base = checkpoint_stage * cfg.checkpoint_stage_elems
                                if cutlass.const_expr(cfg.d_v == 64):
                                    for hh in cutlass.range_constexpr(state_halves_n):
                                        for j in cutlass.range_constexpr(16):
                                            ck_row = state_sub_base + state_half_row + cutlass.Int32(8 * (j % 2))
                                            col = hh * 64 + 8 * (j // 2)
                                            checkpoint_addr = (
                                                checkpoint_stage_base
                                                + (col // cfg.checkpoint_box_elems) * (cfg.d_v * cfg.checkpoint_box_elems)
                                                + ck_row * cfg.checkpoint_box_elems
                                                + swizzle_xor(
                                                    ck_row,
                                                    state_half_col + cutlass.Int32(col % cfg.checkpoint_box_elems),
                                                    row_stride=cfg.checkpoint_box_elems,
                                                    elem_bytes=cfg.checkpoint_elem_bytes,
                                                )
                                            )
                                            if cutlass.const_expr(cfg.checkpoint_dtype.width == 16):
                                                row_vec = cutlass.Vector.from_elements((state_pack[hh * 16 + j],), cutlass.Int32).bitcast(cfg.io_dtype)
                                            elif cutlass.const_expr(cfg.checkpoint_dtype.width == 8):
                                                row_vec = cutlass.Vector.from_elements(
                                                    (
                                                        fp32_to_fp8x2(state_halves[hh][2 * j], state_halves[hh][2 * j + 1], dtype=cfg.checkpoint_dtype).to(
                                                            cutlass.Int16
                                                        ),
                                                    ),
                                                    cutlass.Int16,
                                                ).bitcast(cfg.checkpoint_dtype)
                                            else:
                                                row_vec = cutlass.Vector.from_elements((state_halves[hh][2 * j], state_halves[hh][2 * j + 1]), cutlass.Float32)
                                            (sCheckpoint_raw.data_ptr() + checkpoint_addr).store(row_vec, alignment=2 * cfg.checkpoint_elem_bytes)
                                elif state_row_valid:
                                    for i in cutlass.range_constexpr(num_ldtms):
                                        for g in cutlass.range_constexpr(ldtm_width // cfg.checkpoint_store_elems):
                                            col = i * ldtm_width + g * cfg.checkpoint_store_elems
                                            checkpoint_addr = (
                                                checkpoint_stage_base
                                                + (col // cfg.checkpoint_box_elems) * (cfg.d_v * cfg.checkpoint_box_elems)
                                                + state_gmem_row * cfg.checkpoint_box_elems
                                                + swizzle_xor(
                                                    state_gmem_row,
                                                    col % cfg.checkpoint_box_elems,
                                                    row_stride=cfg.checkpoint_box_elems,
                                                    elem_bytes=cfg.checkpoint_elem_bytes,
                                                )
                                            )
                                            if cutlass.const_expr(cfg.checkpoint_dtype.width == 16):
                                                row_vec = cutlass.Vector.from_elements(
                                                    tuple(
                                                        fp32_to_fp16(state_regs[g * 8 + 2 * t][i], state_regs[g * 8 + 2 * t + 1][i], dtype=cfg.io_dtype)
                                                        for t in range(4)
                                                    ),
                                                    cutlass.Int32,
                                                ).bitcast(cfg.io_dtype)
                                            elif cutlass.const_expr(cfg.checkpoint_dtype.width == 8):
                                                row_vec = fp32_to_fp8_pack([state_regs[g * 16 + t][i] for t in range(16)], dtype=cfg.checkpoint_dtype).bitcast(
                                                    cfg.checkpoint_dtype
                                                )
                                            else:
                                                row_vec = cutlass.Vector.from_elements(tuple(state_regs[g * 4 + t][i] for t in range(4)), cutlass.Float32)
                                            (sCheckpoint_raw.data_ptr() + checkpoint_addr).store(row_vec, alignment=16)
                                nvvm.fence_proxy("async.shared", space="cta")
                                bars.mb_checkpoint_tmastg_ready[checkpoint_stage].arrive()
                                checkpoint_cnt = checkpoint_cnt + 1

                        if cutlass.const_expr(cfg.d_v == 64):
                            for hh in cutlass.range_constexpr(state_halves_n):
                                state_scaled = []
                                for j in cutlass.range_constexpr(16):
                                    s0, s1 = fmul2(state_halves[hh][2 * j], state_halves[hh][2 * j + 1], cumprod_total, cumprod_total)
                                    state_scaled += [s0, s1]
                                nvvm.tcgen05_st(
                                    "16x256b",
                                    nvvm.make_tmem_ptr(row_lo_addr + tmem_state_col + hh * 64, cutlass.Float32),
                                    cutlass.Vector.from_elements(tuple(state_scaled), cutlass.Float32),
                                )
                        else:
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

                    # ---- per-row Gate register builds --------------------------------
                    cumprod_vals = []
                    for k in cutlass.range_constexpr(num_vals):
                        cumprod_vals.append(sCumprod[(lane_idx % 4) * 2 + ((k // 4) * 8 + k % 2), 0, gate_idx])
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

                    # ---- Y = V - k state (packed 16-bit) -----------------------------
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
                                    + v_o_segment
                                    + (v_o_row + block * 16) * 64
                                    + swizzle_xor_128b(v_o_row + block * 16, v_o_col + half * 16)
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
                                k_state_word = fp32_to_fp16(s0, s1, dtype=cfg.io_dtype)
                                v_frag[half][j] = sub_f16x2(v_frag[half][j], k_state_word, cfg.io_dtype)
                    for half in cutlass.range_constexpr(dv_halves):
                        nvvm.tcgen05_st(
                            "16x128b",
                            nvvm.make_tmem_ptr(((tmem_row + half * 16) << 16) + tmem_y_input_col, cutlass.Int32),
                            cutlass.Vector.from_elements(tuple(v_frag[half]), cutlass.Int32),
                        )
                    nvvm.tcgen05_wait("store")
                    bars.mb_y_input_ready[0].arrive()

                    # ---- q state epilogue: q state *= cumprod * scale ----------------
                    rescale_head = cutlass.Boolean(True)
                    if cutlass.const_expr(cfg.expand_num > 1 and not cfg.call_invariant_rows):
                        rescale_head = (chunk_idx % cutlass.Int32(cfg.expand_num) == 0) or (local_idx == 0)
                    if cutlass.const_expr(cfg.call_invariant_rows):
                        block_first = (chunk_idx % cutlass.Int32(cfg.expand_num) == 0) or (local_idx == 0)
                        block_last = (chunk_idx % cutlass.Int32(cfg.expand_num) == cutlass.Int32(cfg.expand_num - 1)) or (chunk_idx == write_end - 1)
                    if valid_state and rescale_head:
                        q_state_idx = o_acc_ready_index.idx
                        bars.mb_o_acc_ready[q_state_idx].wait(o_acc_ready_index.phase)
                        o_acc_ready_index = advance(o_acc_ready_index, cfg.tmem_q_state_acc_stages)

                        o_scale_vals = cumprod_vals
                        if cutlass.const_expr(cfg.expand_num > 1):
                            rescale_slot = (chunk_idx // cutlass.Int32(cfg.expand_num)) % cutlass.Int32(cfg.smem_gate_stages)
                            o_scale_vals = []
                            if cutlass.const_expr(cfg.call_invariant_rows):
                                rescale_chunk = chunk_idx % cutlass.Int32(cfg.expand_num)
                                prefix_index = rescale_chunk - cutlass.Int32(1) if rescale_chunk >= 1 else cutlass.Int32(0)
                                prefix_start = sGatePrefix[prefix_index, rescale_slot] if rescale_chunk >= 1 else cutlass.Float32(0.0)
                                for k in cutlass.range_constexpr(num_vals):
                                    token_log = sCumsumToken[(lane_idx % 4) * 2 + ((k // 4) * 8 + k % 2), rescale_slot]
                                    o_scale_vals.append(cute.math.exp2(token_log - prefix_start, fastmath=True))
                            else:
                                for k in cutlass.range_constexpr(num_vals):
                                    o_scale_vals.append(cute.math.exp2(sCumsumToken[(lane_idx % 4) * 2 + ((k // 4) * 8 + k % 2), rescale_slot], fastmath=True))
                        q_state_ptrs = []
                        q_state_vecs = []
                        for half in cutlass.range_constexpr(dv_halves):
                            q_state_ptrs.append(
                                nvvm.make_tmem_ptr(((tmem_row + half * 16) << 16) + tmem_q_state_col + q_state_idx * ACC_STAGE_COLS, cutlass.Float32)
                            )
                            q_state_vecs.append(nvvm.tcgen05_ld("16x256b", q_state_ptrs[half], num=8))
                        for half in cutlass.range_constexpr(dv_halves):
                            q_state_scaled = []
                            for j in cutlass.range_constexpr(16):
                                p0, p1 = fmul2(q_state_vecs[half][2 * j], q_state_vecs[half][2 * j + 1], o_scale_vals[2 * j], o_scale_vals[2 * j + 1])
                                s0, s1 = fmul2(p0, p1, scale, scale)
                                q_state_scaled += [s0, s1]
                            nvvm.tcgen05_st("16x256b", q_state_ptrs[half], cutlass.Vector.from_elements(tuple(q_state_scaled), cutlass.Float32))
                        nvvm.tcgen05_wait("store")
                        bars.mb_o_state_scale_acc_done[q_state_idx].arrive()
                    if cutlass.const_expr(cfg.expand_num > 1):
                        cumsum_release = rescale_head
                        if cutlass.const_expr(cfg.call_invariant_rows):
                            cumsum_release = block_last
                        if cumsum_release:
                            bars.mb_gate_cumsum_done[(chunk_idx // cutlass.Int32(cfg.expand_num)) % cutlass.Int32(cfg.smem_gate_stages)].arrive()

                    # ---- U epilogue + decayed-U publish ------------------------------
                    bars.mb_u_acc_ready[0].wait(u_acc_ready_index.phase)
                    u_acc_ready_index = advance(u_acc_ready_index, 1)
                    bars.mb_v_done[v_idx].arrive()

                    u_vecs = []
                    for half in cutlass.range_constexpr(dv_halves):
                        u_vecs.append(
                            nvvm.tcgen05_ld(
                                "16x256b",
                                nvvm.make_tmem_ptr(((tmem_row + half * 16) << 16) + tmem_u_acc_col, cutlass.Float32),
                                num=8,
                            )
                        )
                    u_regs = [[u_vecs[h][k] for h in range(dv_halves)] for k in range(32)]
                    for half in cutlass.range_constexpr(dv_halves):
                        u_pack = [fp32_to_fp16(u_regs[2 * j][half], u_regs[2 * j + 1][half], dtype=cfg.io_dtype) for j in range(16)]
                        nvvm.tcgen05_st(
                            "16x128b",
                            nvvm.make_tmem_ptr(((tmem_row + half * 16) << 16) + tmem_u_input_col, cutlass.Int32),
                            cutlass.Vector.from_elements(tuple(u_pack), cutlass.Int32),
                        )
                    nvvm.tcgen05_wait("store")
                    bars.mb_u_input_ready[0].arrive()

                    for half in cutlass.range_constexpr(dv_halves):
                        for j in cutlass.range_constexpr(16):
                            u_regs[2 * j][half], u_regs[2 * j + 1][half] = fmul2(
                                u_regs[2 * j][half], u_regs[2 * j + 1][half], decay_scale_vals[2 * j], decay_scale_vals[2 * j + 1]
                            )
                        decay_pack = [fp32_to_fp16(u_regs[2 * j][half], u_regs[2 * j + 1][half], dtype=cfg.io_dtype) for j in range(16)]
                        nvvm.tcgen05_st(
                            "16x128b",
                            nvvm.make_tmem_ptr(((tmem_row + half * 16) << 16) + tmem_decay_v_col, cutlass.Int32),
                            cutlass.Vector.from_elements(tuple(decay_pack), cutlass.Int32),
                        )
                    nvvm.tcgen05_wait("store")
                    bars.mb_decay_u_input_ready[0].arrive()

                    # ---- output store: O acc TMEM -> SMEM ----------------------------
                    readout_tail = cutlass.Boolean(True)
                    if cutlass.const_expr(cfg.expand_num > 1):
                        readout_tail = (chunk_idx % cutlass.Int32(cfg.expand_num) == cutlass.Int32(cfg.expand_num - 1)) or (chunk_idx == write_end - 1)
                    if cutlass.const_expr(cfg.call_invariant_rows):
                        # ---- per chunk: the tokens whose last row is in this chunk -----------
                        o_scale_idx = o_final_acc_ready_index.idx
                        bars.mb_o_final_acc_ready[o_scale_idx].wait(o_final_acc_ready_index.phase)
                        o_final_acc_ready_index = advance(o_final_acc_ready_index, cfg.tmem_q_state_acc_stages)

                        o_regs = []
                        for half in cutlass.range_constexpr(dv_halves):
                            o_vec = nvvm.tcgen05_ld(
                                "16x256b",
                                nvvm.make_tmem_ptr(((tmem_row + half * 16) << 16) + tmem_q_state_col + o_scale_idx * ACC_STAGE_COLS, cutlass.Float32),
                                num=8,
                            )
                            o_regs.append([o_vec[k] for k in range(32)])
                        nvvm.tcgen05_wait("load")
                        if block_first:
                            o_cur = o_index.idx
                            bars.mb_o_tmastg_done[o_cur].wait(o_index.phase)
                            o_index = advance(o_index, cfg.smem_o_stages)
                        block_chunk = chunk_idx % cutlass.Int32(cfg.expand_num)
                        tok_first = cutlass.Int32(0) if block_first else (cutlass.Int32(cfg.b_t) * block_chunk) // cutlass.Int32(cfg.expand_num)
                        nvvm.bar_warp_sync(cute.arch.FULL_MASK)
                        for half in cutlass.range_constexpr(dv_halves):
                            for block in cutlass.range_constexpr(4):
                                o_addr = (
                                    sO_base
                                    + o_cur * o_stage_elements
                                    + v_o_segment
                                    + (v_o_row + block * 16) * 64
                                    + swizzle_xor_128b(v_o_row + block * 16, v_o_col + half * 16)
                                )
                                o_old = list(nvvm.ldmatrix(o_addr, 4, nvvm.MMALayout.COL))
                                o_pack = []
                                for j in cutlass.range_constexpr(4):
                                    o_new = fp32_to_fp16(o_regs[half][8 * block + 2 * j], o_regs[half][8 * block + 2 * j + 1], dtype=cfg.io_dtype)
                                    t_lo = cutlass.Int32(16 * block + 8 * (j // 2)) + (lane_idx % 4) * 2
                                    keep = (cutlass.Int32(0x0000FFFF) if t_lo >= tok_first else cutlass.Int32(0)) | (
                                        cutlass.Int32(-65536) if t_lo + 1 >= tok_first else cutlass.Int32(0)
                                    )
                                    o_pack.append((o_new & keep) | (o_old[j] & (keep ^ cutlass.Int32(-1))))
                                nvvm.stmatrix(o_addr, o_pack, nvvm.MMALayout.COL)
                        if block_last:
                            nvvm.fence_proxy("async.shared", space="cta")
                            bars.mb_o_tmastg_ready[o_cur].arrive()
                    elif readout_tail:
                        o_scale_idx = o_final_acc_ready_index.idx
                        bars.mb_o_final_acc_ready[o_scale_idx].wait(o_final_acc_ready_index.phase)
                        o_final_acc_ready_index = advance(o_final_acc_ready_index, cfg.tmem_q_state_acc_stages)

                        o_regs = []
                        for half in cutlass.range_constexpr(dv_halves):
                            o_vec = nvvm.tcgen05_ld(
                                "16x256b",
                                nvvm.make_tmem_ptr(((tmem_row + half * 16) << 16) + tmem_q_state_col + o_scale_idx * ACC_STAGE_COLS, cutlass.Float32),
                                num=8,
                            )
                            o_regs.append([o_vec[k] for k in range(32)])
                        nvvm.tcgen05_wait("load")
                        o_idx = o_index.idx
                        bars.mb_o_tmastg_done[o_idx].wait(o_index.phase)
                        o_index = advance(o_index, cfg.smem_o_stages)
                        for half in cutlass.range_constexpr(dv_halves):
                            for block in cutlass.range_constexpr(4):
                                o_pack = [
                                    fp32_to_fp16(o_regs[half][8 * block + 2 * j], o_regs[half][8 * block + 2 * j + 1], dtype=cfg.io_dtype) for j in range(4)
                                ]
                                nvvm.stmatrix(
                                    (
                                        sO_base
                                        + o_idx * o_stage_elements
                                        + v_o_segment
                                        + (v_o_row + block * 16) * 64
                                        + swizzle_xor_128b(v_o_row + block * 16, v_o_col + half * 16)
                                    ),
                                    o_pack,
                                    nvvm.MMALayout.COL,
                                )
                        nvvm.fence_proxy("async.shared", space="cta")
                        bars.mb_o_tmastg_ready[o_idx].arrive()

        if cutlass.const_expr(sets_level_words):
            # ---- a level plan that orders its cut tiles.  An item that hands its state over (the first part of a cut
            # tile) takes no ticket here: its set stands behind the final-state store below, and the next publication may
            # be the one that set releases.  Every other item goes one item ahead as below. ----
            level_entry = level_order_entry(tile_idx, mLevelOrder)
            hands_over = level_entry > cutlass.Int32(0)
            final_row_early = ahead_final_dst
            if cutlass.const_expr(mFinalIndices is not None):
                final_row_early = cutlass.Int32(mFinalIndices[cutlass.max(ahead_final_dst, cutlass.Int32(0))])
            next_tile = tile_idx
            next_final_dst = ahead_final_dst
            if not hands_over:
                next_tile, scheduler_state, ahead, ahead_seed_row, next_final_dst = cg1_next_item(
                    cfg, bars, sScheduler, scheduler_state, elect_one, rz, total_tiles, tile_idx, mWorkItems, mSeedIndices
                )
        elif cutlass.const_expr(early_handover):
            # ---- the next item, ahead of this item's final-state store: the ticket, this item's final-state index
            # (issued; first read at the global stores), the next work item with its seed index, and the next seed's
            # loads, which arrive under the final-state store below ----
            if cutlass.const_expr(cfg.seed_alias_guard):
                # The final states these threads stored went through the generic proxy; the load warp reads seeds through the
                # async proxy behind the ticket taken here.
                nvvm.fence_proxy("async.global")
            next_tile, scheduler_state = scheduler_next_tile(cfg, bars, sScheduler, scheduler_state, elect_one, rz)
            has_next = next_tile < total_tiles
            ahead_tile = next_tile if has_next else tile_idx
            if cutlass.const_expr(cfg.store_final_state):
                final_row_early = ahead_final_dst
                if cutlass.const_expr(mFinalIndices is not None):
                    final_row_early = cutlass.Int32(mFinalIndices[cutlass.max(ahead_final_dst, cutlass.Int32(0))])
                next_final_dst = mWorkItems[ahead_tile, WORK_ITEM_FINAL_DST]
            ahead = decode_work_item(cfg, ahead_tile, mWorkItems)
            ahead_seed_row = ahead[0]
            if cutlass.const_expr(mSeedIndices is not None):
                ahead_seed_row = cutlass.Int32(mSeedIndices[ahead[0]])
            if cutlass.const_expr(not cfg.state_seed_copy):
                next_head_o, next_v_offset = decode_head(cfg, ahead[1])
                seed_next = has_next and (ahead[7] - ahead[8] > 0) and (ahead[8] == 0)
                if cutlass.const_expr(cfg.store_final_state):
                    # The one case in which the order inside this block decides the bytes: the next seed is the block this
                    # item writes its final state to.  Then the next item loads its seed at its own start, behind the store.
                    seed_next = seed_next and not ((next_head_o == head_o) and (ahead_seed_row == final_row_early))
                # Issued on every path (a select, not a branch): without an early seed all lanes load one 16-byte piece.
                next_pieces = coalesced_state_loads(
                    mState_init[None, None, next_head_o, ahead_seed_row],
                    xfer_gmem_row if seed_next else cutlass.Int32(0),
                    cutlass.Int32(xfer_rows) if seed_next else cutlass.Int32(0),
                    xfer_gmem_col if seed_next else cutlass.Int32(0),
                    next_v_offset,
                    num_ldtms,
                    ldtm_width,
                )

        # ---- final state store: TMEM -> GMEM -----------------------------------------
        if n_local > 0:
            kv_last_idx = kv_acc_index.idx
            bars.mb_state_acc_ready[kv_last_idx].wait(kv_acc_index.phase)
            kv_acc_index = advance(kv_acc_index, cfg.tmem_state_acc_stages)
            if cutlass.const_expr(cfg.checkpoint_after_block):
                checkpoint_end_row = (write_end % checkpoint_chunks == 0) and (write_end * cutlass.Int32(cfg.b_t) <= batch_seqlen)
                if checkpoint_end_row:
                    checkpoint_stage = checkpoint_cnt % cfg.smem_checkpoint_stages
                    checkpoint_phase_done = cutlass.Int32(1) ^ ((checkpoint_cnt // cfg.smem_checkpoint_stages) & cutlass.Int32(1))
                    bars.mb_checkpoint_tmastg_done[checkpoint_stage].wait(checkpoint_phase_done)
                    checkpoint_stage_base = checkpoint_stage * cfg.checkpoint_stage_elems
                    if cutlass.const_expr(cfg.d_v == 64):
                        for hh in cutlass.range_constexpr(state_halves_n):
                            half = nvvm.tcgen05_ld("16x256b", nvvm.make_tmem_ptr(row_lo_addr + tmem_state_col + hh * 64, cutlass.Float32), num=8)
                            nvvm.tcgen05_wait("load")
                            for j in cutlass.range_constexpr(16):
                                ck_row = state_sub_base + state_half_row + cutlass.Int32(8 * (j % 2))
                                col = hh * 64 + 8 * (j // 2)
                                checkpoint_addr = (
                                    checkpoint_stage_base
                                    + (col // cfg.checkpoint_box_elems) * (cfg.d_v * cfg.checkpoint_box_elems)
                                    + ck_row * cfg.checkpoint_box_elems
                                    + swizzle_xor(
                                        ck_row,
                                        state_half_col + cutlass.Int32(col % cfg.checkpoint_box_elems),
                                        row_stride=cfg.checkpoint_box_elems,
                                        elem_bytes=cfg.checkpoint_elem_bytes,
                                    )
                                )
                                if cutlass.const_expr(cfg.checkpoint_dtype.width == 16):
                                    row_vec = cutlass.Vector.from_elements(
                                        (fp32_to_fp16(half[2 * j], half[2 * j + 1], dtype=cfg.io_dtype),), cutlass.Int32
                                    ).bitcast(cfg.io_dtype)
                                elif cutlass.const_expr(cfg.checkpoint_dtype.width == 8):
                                    row_vec = cutlass.Vector.from_elements(
                                        (fp32_to_fp8x2(half[2 * j], half[2 * j + 1], dtype=cfg.checkpoint_dtype).to(cutlass.Int16),), cutlass.Int16
                                    ).bitcast(cfg.checkpoint_dtype)
                                else:
                                    row_vec = cutlass.Vector.from_elements((half[2 * j], half[2 * j + 1]), cutlass.Float32)
                                (sCheckpoint_raw.data_ptr() + checkpoint_addr).store(row_vec, alignment=2 * cfg.checkpoint_elem_bytes)
                    elif state_row_valid:
                        for i in cutlass.range_constexpr(num_ldtms):
                            state_vec = nvvm.tcgen05_ld("32x32b", nvvm.make_tmem_ptr(row_lo_addr + tmem_state_col + i * ldtm_width, cutlass.Float32), num=32)
                            nvvm.tcgen05_wait("load")
                            for g in cutlass.range_constexpr(ldtm_width // cfg.checkpoint_store_elems):
                                col = i * ldtm_width + g * cfg.checkpoint_store_elems
                                checkpoint_addr = (
                                    checkpoint_stage_base
                                    + (col // cfg.checkpoint_box_elems) * (cfg.d_v * cfg.checkpoint_box_elems)
                                    + state_gmem_row * cfg.checkpoint_box_elems
                                    + swizzle_xor(
                                        state_gmem_row,
                                        col % cfg.checkpoint_box_elems,
                                        row_stride=cfg.checkpoint_box_elems,
                                        elem_bytes=cfg.checkpoint_elem_bytes,
                                    )
                                )
                                if cutlass.const_expr(cfg.checkpoint_dtype.width == 16):
                                    row_vec = cutlass.Vector.from_elements(
                                        tuple(fp32_to_fp16(state_vec[g * 8 + 2 * t], state_vec[g * 8 + 2 * t + 1], dtype=cfg.io_dtype) for t in range(4)),
                                        cutlass.Int32,
                                    ).bitcast(cfg.io_dtype)
                                elif cutlass.const_expr(cfg.checkpoint_dtype.width == 8):
                                    row_vec = fp32_to_fp8_pack([state_vec[g * 16 + t] for t in range(16)], dtype=cfg.checkpoint_dtype).bitcast(
                                        cfg.checkpoint_dtype
                                    )
                                else:
                                    row_vec = cutlass.Vector.from_elements(tuple(state_vec[g * 4 + t] for t in range(4)), cutlass.Float32)
                                (sCheckpoint_raw.data_ptr() + checkpoint_addr).store(row_vec, alignment=16)
                    nvvm.fence_proxy("async.shared", space="cta")
                    bars.mb_checkpoint_tmastg_ready[checkpoint_stage].arrive()
                    checkpoint_cnt = checkpoint_cnt + 1
            if cutlass.const_expr(cfg.store_final_state):
                if cutlass.const_expr(early_handover):
                    final_dst = ahead_final_dst
                else:
                    final_dst = mWorkItems[tile_idx, WORK_ITEM_FINAL_DST]
                if final_dst >= 0:
                    final_row = final_dst
                    if cutlass.const_expr(mFinalIndices is not None):
                        if cutlass.const_expr(early_handover):
                            final_row = final_row_early
                        else:
                            final_row = cutlass.Int32(mFinalIndices[final_dst])
                    gState_out = mState_out[None, None, head_o, final_row]
                    if cutlass.const_expr(cfg.seed_alias_guard):
                        final_key_put(final_keys, final_key_slot, head_o * cutlass.Int32(STATE_SEED_KEY_HEAD) + final_row)
                        final_key_slot = cutlass.Int32(0) if final_key_slot == cutlass.Int32(guard_items - 1) else final_key_slot + 1
                    state_vw = 16 // (mState_out.element_type.width // 8)
                    state_dst = (gState_out.iterator + gState_out.layout((state_gmem_row + v_offset, 0))).raw_ptr()
                    if cutlass.const_expr(len(cfg.level_stress) > 0 and cfg.level_stress[0] >= 0):
                        if tile_idx == cutlass.Int32(cfg.level_stress[0]):
                            timer_sleep(cfg.level_stress[3])
                    if cutlass.const_expr(cfg.state_io_coalesced and mState_out.element_type == cutlass.Float32):
                        # Round by round: each thread's row into the scratch, 8 rows x 64 B out of it per global store.
                        final_rows = [
                            (gState_out.iterator + gState_out.layout((xfer_gmem_row + g * xfer_rows + v_offset, 0))).raw_ptr() for g in range(xfer_pieces)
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
                            bars if cutlass.const_expr(free_in_store) else None,
                        )
                    else:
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
                    if cutlass.const_expr(cfg.state_io_coalesced and not free_in_store):
                        # The fp32 state region's next writer is the next item's seed, issued by these same threads; the
                        # final-state loads are complete before anything overwrites their columns.
                        nvvm.tcgen05_wait("load")
                    if cutlass.const_expr(sets_level_words):
                        # The stored state is the seed of the tile's second part, which another CTA may run: every lane
                        # releases it behind its last store.
                        if hands_over:
                            level_set(level_entry, mScheduler)
            if cutlass.const_expr(cfg.state_seed_copy):
                # The paths that did not hand the fp32 state region over inside the store: no final state to store, or none
                # compiled.  The region's last tcgen05.ld is then the last chunk's state stage.
                if cutlass.const_expr(free_in_store):
                    if final_dst < 0:
                        nvvm.tcgen05_wait("load")
                        bars.mb_state_free[0].arrive()
                else:
                    nvvm.tcgen05_wait("load")
                    bars.mb_state_free[0].arrive()
        else:
            if cutlass.const_expr(cfg.store_final_state):
                final_dst = mWorkItems[tile_idx, WORK_ITEM_FINAL_DST]
                if final_dst >= 0:
                    final_row = final_dst
                    if cutlass.const_expr(mFinalIndices is not None):
                        final_row = cutlass.Int32(mFinalIndices[final_dst])
                    gState_out = mState_out[None, None, head_o, final_row]
                    if cutlass.const_expr(cfg.seed_alias_guard):
                        final_key_put(final_keys, final_key_slot, head_o * cutlass.Int32(STATE_SEED_KEY_HEAD) + final_row)
                        final_key_slot = cutlass.Int32(0) if final_key_slot == cutlass.Int32(guard_items - 1) else final_key_slot + 1
                    if cutlass.const_expr(cfg.use_initial_state):
                        if cutlass.const_expr(cfg.state_table):
                            gState_in = mState_init[None, None, head_o, seed_row]
                        if cutlass.const_expr(cfg.has_composed):
                            is_boundary = batch_idx == cutlass.Int32(0)
                            gComposed = mComposed[None, None, head_o, cutlass.Int32(0)]
                        for i in cutlass.range_constexpr(num_ldtms):
                            for k in cutlass.range_constexpr(32):
                                if state_row_valid:
                                    if cutlass.const_expr(cfg.state_table):
                                        seed_val = gState_in[state_gmem_row + v_offset, i * ldtm_width + k]
                                        if cutlass.const_expr(mState_init.element_type != mState_out.element_type):
                                            seed_val = seed_val.to(mState_out.element_type)
                                    else:
                                        seed_val = cutlass.Float32(0.0).to(mState_out.element_type)
                                    if cutlass.const_expr(cfg.has_composed):
                                        composed_val = gComposed[state_gmem_row + v_offset, i * ldtm_width + k].to(mState_out.element_type)
                                        seed_val = composed_val if is_boundary else seed_val
                                    gState_out[state_gmem_row + v_offset, i * ldtm_width + k] = seed_val
                    else:
                        for i in cutlass.range_constexpr(num_ldtms):
                            for k in cutlass.range_constexpr(32):
                                if state_row_valid:
                                    gState_out[state_gmem_row + v_offset, i * ldtm_width + k] = cutlass.Float32(0.0).to(mState_out.element_type)

        if cutlass.const_expr(sets_level_words):
            # ---- the ticket of an item that handed its state over: behind its set ----
            if hands_over:
                next_tile, scheduler_state, ahead, ahead_seed_row, next_final_dst = cg1_next_item(
                    cfg, bars, sScheduler, scheduler_state, elect_one, rz, total_tiles, tile_idx, mWorkItems, mSeedIndices
                )
        if cutlass.const_expr(early_handover):
            # ---- the next item's seed into the fp32 state region, behind this item's final-state store ----
            if cutlass.const_expr(not cfg.state_seed_copy):
                if seed_next:
                    coalesced_state_to_tmem(next_pieces, xfer_base, xfer_co_off, xfer_row_off, row_lo_addr + tmem_state_col, num_ldtms, ldtm_width)
                    nvvm.tcgen05_wait("store")
                seed_in_tmem = cutlass.Int32(1) if seed_next else cutlass.Int32(0)
            if cutlass.const_expr(cfg.store_final_state):
                ahead_final_dst = next_final_dst
            tile_idx = next_tile
        else:
            tile_idx, scheduler_state = scheduler_next_tile(cfg, bars, sScheduler, scheduler_state, elect_one, rz)

    bars.mb_tmem_done[0].arrive()

    for _ in range(cfg.smem_o_stages):
        bars.mb_o_tmastg_done[o_index.idx].wait(o_index.phase)
        o_index = advance(o_index, cfg.smem_o_stages)
    if cutlass.const_expr(cfg.enable_checkpoints):
        for _ in range(cfg.smem_checkpoint_stages):
            checkpoint_stage = checkpoint_cnt % cfg.smem_checkpoint_stages
            checkpoint_phase_done = cutlass.Int32(1) ^ ((checkpoint_cnt // cfg.smem_checkpoint_stages) & cutlass.Int32(1))
            bars.mb_checkpoint_tmastg_done[checkpoint_stage].wait(checkpoint_phase_done)
            checkpoint_cnt = checkpoint_cnt + 1


@cute.jit
def build_descs_body(
    widx,
    base_q,
    base_k,
    base_v,
    base_o,
    base_checkpoint,
    base_tinv,
    desc_workspace: cute.Tensor,
    cu_seqlens: cute.Tensor,
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    o: Optional[cute.Tensor],
    state_checkpoints_out: Optional[cute.Tensor],
    tinv: Optional[cute.Tensor],
    n_batch: cutlass.Int32,
    checkpoint_every_n: cutlass.Int32,
    b_t: cutlass.Constexpr[int],
    expand_num: cutlass.Constexpr[int],
    k_slots: cutlass.Constexpr[int] = 1,
    v_slots: cutlass.Constexpr[int] = 1,
    checkpoint_after_block: cutlass.Constexpr[bool] = False,
    checkpoint_row_base=None,
    seq_plan=None,
    n_emit=None,
) -> None:
    """Per-batch descriptor-array build, one warp per array (the tinv array on the K warp). Runs inside the
    prologue kernel after its order pass; warps past the array count fall
    through the widx guards.  ``seq_plan``: the sequence plan (``common/thd.py``) that places each sequence's
    q, k, v and O rows.  ``n_emit``: the sequences whose descriptors are emitted (``n_batch``, or 0 for a launch without
    work items)."""
    arr_words = n_batch * cutlass.Int32(TENSOR_MAP_QWORDS)
    if cutlass.const_expr(n_emit is not None):
        n_batch = n_emit
    late_words = None
    if cutlass.const_expr(seq_plan is not None):
        late_words = cutlass.Int32(desc_workspace.shape[0]) // cutlass.Int32(2)  # the workspace's second half holds the late maps
    family_arrays = 1 if b_t % expand_num == 0 else expand_num + 1
    sub0 = cute.make_tensor(desc_workspace.iterator, cute.make_layout((arr_words,), stride=(1,)))
    sub1 = cute.make_tensor(desc_workspace.iterator + arr_words, cute.make_layout((family_arrays * arr_words,), stride=(1,)))
    sub2 = cute.make_tensor(desc_workspace.iterator + (1 + family_arrays) * arr_words, cute.make_layout((family_arrays * arr_words,), stride=(1,)))
    sub3 = cute.make_tensor(desc_workspace.iterator + (1 + 2 * family_arrays) * arr_words, cute.make_layout((arr_words,), stride=(1,)))
    sub4 = cute.make_tensor(desc_workspace.iterator + (2 + 2 * family_arrays) * arr_words, cute.make_layout((arr_words,), stride=(1,)))
    sub5 = cute.make_tensor(desc_workspace.iterator + (3 + 2 * family_arrays) * arr_words, cute.make_layout((arr_words,), stride=(1,)))

    if widx == 0:
        emit_seq_descs(
            base_q, sub0, cu_seqlens, q, n_batch, 2, lanes=32, seq_plan=seq_plan, plan_field=SEQ_PLAN_QO, plan_box=b_t, late_words=late_words, late_tokens=b_t
        )
        nvvm.fence_proxy_release(nvvm.MemScope.GPU, from_proxy=nvvm.Proxy.GENERIC, to_proxy=nvvm.Proxy.TENSORMAP)
    if widx == 1:
        emit_family_descs(
            base_k, sub1, cu_seqlens, k, n_batch, b_t, k_slots, expand_num, lanes=32, seq_plan=seq_plan, plan_field=SEQ_PLAN_K, late_words=late_words
        )
        if cutlass.const_expr(tinv is not None):
            emit_tile_seq_descs(base_tinv, sub5, cu_seqlens, tinv, n_batch, b_t, 3, expand_num, lanes=32)
        nvvm.fence_proxy_release(nvvm.MemScope.GPU, from_proxy=nvvm.Proxy.GENERIC, to_proxy=nvvm.Proxy.TENSORMAP)
    if widx == 2:
        emit_family_descs(
            base_v, sub2, cu_seqlens, v, n_batch, b_t, v_slots, expand_num, lanes=32, seq_plan=seq_plan, plan_field=SEQ_PLAN_V, late_words=late_words
        )
        nvvm.fence_proxy_release(nvvm.MemScope.GPU, from_proxy=nvvm.Proxy.GENERIC, to_proxy=nvvm.Proxy.TENSORMAP)
    if cutlass.const_expr(o is not None):
        if widx == 3:
            emit_seq_descs(
                base_o,
                sub3,
                cu_seqlens,
                o,
                n_batch,
                2,
                1,
                lanes=32,
                seq_plan=seq_plan,
                plan_field=SEQ_PLAN_QO,
                plan_box=b_t,
                late_words=late_words,
                late_tokens=b_t,
            )
            nvvm.fence_proxy_release(nvvm.MemScope.GPU, from_proxy=nvvm.Proxy.GENERIC, to_proxy=nvvm.Proxy.TENSORMAP)
    if cutlass.const_expr(state_checkpoints_out is not None):
        if widx == 4:
            emit_checkpoint_seq_descs(
                base_checkpoint,
                sub4,
                cu_seqlens,
                state_checkpoints_out,
                n_batch,
                checkpoint_every_n,
                2,
                expand_num,
                lanes=32,
                after_block=checkpoint_after_block,
                row_base=checkpoint_row_base,
            )
            nvvm.fence_proxy_release(nvvm.MemScope.GPU, from_proxy=nvvm.Proxy.GENERIC, to_proxy=nvvm.Proxy.TENSORMAP)


@cute.kernel
def frost_gdn_prefill_prologue(
    order_gen: cutlass.Constexpr[bool],
    b_t: cutlass.Constexpr[int],
    expand_num: cutlass.Constexpr[int],
    tiles_per_head: cutlass.Constexpr[int],
    base_q: cutlass.GridConstant[tma.TensorMap],
    base_k: cutlass.GridConstant[tma.TensorMap],
    base_v: cutlass.GridConstant[tma.TensorMap],
    base_o: cutlass.GridConstant[tma.TensorMap],
    base_checkpoint: cutlass.GridConstant[tma.TensorMap],
    base_tinv: cutlass.GridConstant[tma.TensorMap],
    desc_workspace: cute.Tensor,
    cu_seqlens: cute.Tensor,
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    o: Optional[cute.Tensor],
    state_checkpoints_out: Optional[cute.Tensor],
    tinv: Optional[cute.Tensor],
    mStaging: Optional[cute.Tensor],
    mCount: cute.Tensor,
    mWorkItems: cute.Tensor,
    mScheduler: cute.Tensor,
    n_batch: cutlass.Int32,
    checkpoint_every_n: cutlass.Int32,
    n_items: cutlass.Int32,
    item_base: cutlass.Int32,
    k_slots: cutlass.Constexpr[int] = 1,
    v_slots: cutlass.Constexpr[int] = 1,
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
    mSeqPlan: Optional[cute.Tensor] = None,
) -> None:
    """Two-CTA prologue: block 0 LPT-orders the work-item table and zeroes the
    scheduler rings via :func:`order_body` (with ``level_blocks`` > 0 it writes the
    levelled table for that many main-kernel CTAs, in groups of ``level_group``
    tiles, and its order entries via :func:`level_order_body` instead -- or the
    uncut table where the batch cannot take the levelled one -- and zeroes the
    level words with the ticket), block 1 builds the per-batch TMA-descriptor
    arrays via :func:`build_descs_body`, one warp per array.  With
    ``level_blocks`` > 0 the launch has a third CTA: block 2 writes the closing
    parts of the levelled table and the item count via
    :func:`level_closing_body`.  ``mPoolRows``: the state pool's row per
    sequence, where the state lives in a pool.  ``mSeqPlan``: the sequence plan
    (``common/thd.py``) of an uncut table, whose rows and final-state stores it places."""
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
        n_heads_out = cutlass.Int32(q.shape[1] if q.shape[1] >= v.shape[2] else v.shape[2])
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
                expand_num=expand_num,
                mLevelOrder=mLevelOrder,
                mPoolRows=mPoolRows,
            )
        else:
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
                item_base=item_base,
                mSeqPlan=mSeqPlan,
            )
    else:
        if cutlass.const_expr(level_blocks > 0):
            # A level build launches a third CTA: it ranks the closing parts of the levelled table and writes their rows
            # and the item count, off the SM that writes the rest of the table.
            if bidx != cutlass.Int32(1):
                sRank = cutlass.Array(cutlass.Int32, level_blocks, space=cutlass.AddressSpace.smem, alignment=16)
                sVerdict = cutlass.Array(cutlass.Int32, 1, space=cutlass.AddressSpace.smem, alignment=8)
                n_heads_out = cutlass.Int32(q.shape[1] if q.shape[1] >= v.shape[2] else v.shape[2])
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
                    expand_num=expand_num,
                    mLevelOrder=mLevelOrder,
                    mPoolRows=mPoolRows,
                )
                widx = cutlass.Int32(ORDER_THREADS)  # past every descriptor array's warp: the guards below pass this CTA by
        n_emit = None
        if cutlass.const_expr(mSeqPlan is not None and mTailEnable is not None):
            n_emit = n_batch if cutlass.Int32(mTailEnable[0]) != cutlass.Int32(0) else cutlass.Int32(0)
        build_descs_body(
            widx,
            base_q,
            base_k,
            base_v,
            base_o,
            base_checkpoint,
            base_tinv,
            desc_workspace,
            cu_seqlens,
            q,
            k,
            v,
            o,
            state_checkpoints_out,
            tinv,
            n_batch,
            checkpoint_every_n,
            b_t,
            expand_num,
            k_slots=k_slots,
            v_slots=v_slots,
            checkpoint_after_block=checkpoint_after_block,
            seq_plan=mSeqPlan,
            n_emit=n_emit,
        )


@cute.jit
def prologue(
    io_dtype: cutlass.Constexpr,
    b_t: cutlass.Constexpr[int],
    order_gen: cutlass.Constexpr[bool],
    expand_num: cutlass.Constexpr[int],
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    o: Optional[cute.Tensor],
    cu_seqlens: cute.Tensor,
    state_checkpoints_out: Optional[cute.Tensor],
    work_item_staging: Optional[cute.Tensor],
    work_count: cute.Tensor,
    work_items: cute.Tensor,
    scheduler_counter: cute.Tensor,
    checkpoint_every_n: cutlass.Int32,
    tinv: Optional[cute.Tensor],
    tensormap_workspace: cute.Tensor,
    stream: cuda.CUstream,
    tiles_per_head: cutlass.Constexpr[int] = 1,
    k_slots: cutlass.Constexpr[int] = 1,
    v_slots: cutlass.Constexpr[int] = 1,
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
    seq_plan: Optional[cute.Tensor] = None,
):
    """One-launch prologue: LPT-order the work items (``level_blocks`` > 0: the
    levelled table for that many main-kernel CTAs in groups of ``level_group``
    tiles, its order entries into ``level_order``; ``level_pool_rows`` the state
    pool's row per sequence) and build the per-(b,h)
    TMA-descriptor arrays (Q, K, V, O, checkpoints) into
    ``tensormap_workspace``.  ``seq_plan``: the sequence plan (``common/thd.py``)."""
    k = expanded_view(k, k_slots, expand_num)
    v = expanded_view(v, v_slots, expand_num)
    h_q = q.shape[1]
    h_k = k.shape[2]
    h_v = v.shape[2]
    batch_size = cu_seqlens.shape[0] - 1
    heads_out = h_q if h_q >= h_v else h_v
    d_v = v.shape[3]
    bytes_per_element = io_dtype.width // 8
    box_elems = 128 // bytes_per_element
    bt = b_t

    q_row_stride, q_head_stride = q.stride[0], q.stride[1]

    seqlen = q.shape[0]
    d_k = q.shape[2]
    q_headed = cute.make_tensor(q.iterator, cute.make_layout((seqlen, h_q, d_k), stride=(q_row_stride, q_head_stride, 1)))
    # K / V (token, slot, head, dim) with the caller's strides, maps (dim, head, slot, token) with the full-token-run box
    swizzle_128b = tma.TensorMapSwizzle.s128b
    base_desc_q = tma.create_tensor_map_tiled_from_view(q_headed, box_dims=(bt, 1, box_elems), stride_order=(2, 1, 0), swizzle=swizzle_128b)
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

    base_desc_o = base_desc_v
    if cutlass.const_expr(o is not None):
        o_headed = cute.make_tensor(o.iterator, cute.make_layout((d_v, heads_out, o.shape[0]), stride=(1, o.stride[1], o.stride[0])))
        base_desc_o = tma.create_tensor_map_tiled_from_view(o_headed, box_dims=(box_elems, 1, bt), stride_order=(0, 1, 2), swizzle=swizzle_128b)

    base_desc_checkpoint = base_desc_v
    if cutlass.const_expr(state_checkpoints_out is not None):
        d_v_state = state_checkpoints_out.shape[2]
        d_k_state = state_checkpoints_out.shape[3]
        checkpoint_elem_bytes = state_checkpoints_out.element_type.width // 8
        if cutlass.const_expr(checkpoint_box_elems == 0):
            checkpoint_box_elems = 128 // checkpoint_elem_bytes
        if cutlass.const_expr(checkpoint_box_elems * checkpoint_elem_bytes == 64):
            checkpoint_swizzle_mode = tma.TensorMapSwizzle.s64b
        else:
            checkpoint_swizzle_mode = swizzle_128b
        checkpoint_view = cute.make_tensor(
            state_checkpoints_out.iterator,
            cute.make_layout(
                (d_k_state, d_v_state, state_checkpoints_out.shape[0], heads_out),
                stride=(state_checkpoints_out.stride[3], state_checkpoints_out.stride[2], state_checkpoints_out.stride[0], state_checkpoints_out.stride[1]),
            ),
        )
        base_desc_checkpoint = tma.create_tensor_map_tiled_from_view(
            checkpoint_view, box_dims=(checkpoint_box_elems, d_v_state // tiles_per_head, 1, 1), stride_order=(0, 1, 2, 3), swizzle=checkpoint_swizzle_mode
        )

    base_desc_tinv = base_desc_k
    if cutlass.const_expr(tinv is not None):
        tinv_tiles = cute.make_tensor(
            tinv.iterator,
            cute.make_layout((tinv.shape[0], tinv.shape[1], tinv.shape[2], tinv.shape[3]), stride=(tinv.stride[0], tinv.stride[1], tinv.stride[2], 1)),
        )
        base_desc_tinv = tma.create_tensor_map_tiled_from_view(tinv_tiles, box_dims=(1, 1, bt, bt), stride_order=(3, 2, 1, 0), swizzle=swizzle_128b)
    n_items = cutlass.Int32(heads_out * tiles_per_head) * cutlass.Int32(batch_size)
    if cutlass.const_expr(item_limit is not None):
        n_items = item_limit
    base_item = cutlass.Int32(0)
    if cutlass.const_expr(item_base is not None):
        base_item = item_base
    frost_gdn_prefill_prologue(
        order_gen,
        b_t,
        expand_num,
        tiles_per_head,
        base_desc_q,
        base_desc_k,
        base_desc_v,
        base_desc_o,
        base_desc_checkpoint,
        base_desc_tinv,
        tensormap_workspace,
        cu_seqlens,
        q,
        k,
        v,
        o,
        state_checkpoints_out,
        tinv,
        work_item_staging,
        work_count,
        work_items,
        scheduler_counter,
        cutlass.Int32(batch_size),
        checkpoint_every_n,
        n_items,
        base_item,
        k_slots,
        v_slots,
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
        seq_plan,
    ).launch(grid=(3 if cutlass.const_expr(level_blocks > 0) else 2, 1, 1), block=(ORDER_THREADS, 1, 1), stream=stream, use_pdl=USE_PDL)


@cute.jit
def host(
    cfg: cutlass.Constexpr,
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    gate: cute.Tensor,
    a_log: Optional[cute.Tensor],
    dt_bias: Optional[cute.Tensor],
    beta: Optional[cute.Tensor],
    o: Optional[cute.Tensor],
    cu_seqlens: cute.Tensor,
    state_in: Optional[cute.Tensor],
    composed: Optional[cute.Tensor],
    state_out: Optional[cute.Tensor],
    seed_indices: Optional[cute.Tensor],
    final_indices: Optional[cute.Tensor],
    tinv: Optional[cute.Tensor],
    work_items: Optional[cute.Tensor],
    work_count: Optional[cute.Tensor],
    scheduler_counter: cute.Tensor,
    checkpoint_every_n_tokens: cutlass.Int32,
    scale: cutlass.Float32,
    tensormap_workspace: cute.Tensor,
    stream: cuda.CUstream,
    level_order: Optional[cute.Tensor] = None,
    seq_plan: Optional[cute.Tensor] = None,
):
    batch_size = cu_seqlens.shape[0] - 1
    heads_out = cutlass.Int32(gate.shape[1])
    if cutlass.const_expr(cfg.tiles_per_head > 1):
        heads_out = heads_out * cutlass.Int32(cfg.tiles_per_head)
    # ---- (token, slot, head, dim) K / V and (token, slot, head) beta, from the expanded or the token-major input ----
    k = expanded_view(k, cfg.k_slots, cfg.expand_num)
    v = expanded_view(v, cfg.v_slots, cfg.expand_num)
    if cutlass.const_expr(beta is not None):
        beta = slot_view(beta, cfg.beta_slots, cfg.expand_num)
    q_ratio = cute.FastDivmodDivisorV2(heads_out // cutlass.Int32(q.shape[1]))
    k_ratio = cute.FastDivmodDivisorV2(heads_out // cutlass.Int32(k.shape[2]))
    v_ratio = cute.FastDivmodDivisorV2(heads_out // cutlass.Int32(v.shape[2]))

    # ---- head-major views: (tokens, dim, heads) q, (dim, tokens, heads) o, (V, K, heads, seqs) states ----
    q = cute.make_tensor(q.iterator, cute.make_layout((q.shape[0], q.shape[2], q.shape[1]), stride=(q.stride[0], q.stride[2], q.stride[1])))
    if cutlass.const_expr(o is not None):
        o = cute.make_tensor(o.iterator, cute.make_layout((o.shape[2], o.shape[0], o.shape[1]), stride=(o.stride[2], o.stride[0], o.stride[1])))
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

    # ---- SMEM sizing: per-buffer element cosizes -------------------------------------
    bytes_per_element = cfg.io_dtype.width // 8
    kq_tile_elements = 2 * cfg.b_t * cfg.d_k
    v_tile_elements = cfg.d_v * cfg.b_t
    tinv_tile_elements = cfg.b_t * cfg.b_t
    a_tile_elements = cfg.b_t * cfg.b_t
    o_tile_elements = cfg.d_v * cfg.b_t
    cfg.kq_cosize = kq_tile_elements * cfg.smem_kq_stages
    cfg.v_cosize = v_tile_elements * cfg.smem_v_stages
    cfg.t_inv_cosize = tinv_tile_elements * cfg.smem_t_inv_stages
    cfg.a_cosize = a_tile_elements * cfg.smem_a_stages
    cfg.o_cosize = o_tile_elements * cfg.smem_o_stages
    cfg.checkpoint_cosize = cfg.checkpoint_stage_elems * cfg.smem_checkpoint_stages

    cumsumlog_smem_layout_staged = cute.make_layout((cfg.b_t, 1, cfg.smem_gate_stages))
    beta_smem_layout_staged = cute.make_layout((cfg.b_t, 1, cfg.smem_beta_stages))

    cfg.tma_kq_bytes = kq_tile_elements * bytes_per_element
    cfg.tma_v_bytes = v_tile_elements * bytes_per_element
    cfg.tma_o_bytes = o_tile_elements * bytes_per_element
    cfg.tma_tinv_bytes = tinv_tile_elements * bytes_per_element

    num_descs = batch_size

    # ---- the seed's tensor map: (key column, value row, head, state row), boxes of seed_box_cols columns x d_v rows ----
    state_seed_map = None
    if cutlass.const_expr(cfg.state_seed_copy):
        seed_columns = cute.make_tensor(
            state_in.iterator,
            cute.make_layout(
                (state_in.shape[1], state_in.shape[0], state_in.shape[2], state_in.shape[3]),
                stride=(state_in.stride[1], state_in.stride[0], state_in.stride[2], state_in.stride[3]),
            ),
        )
        state_seed_map = tma.create_tensor_map_tiled_from_view(
            seed_columns, box_dims=(cfg.seed_box_cols, cfg.d_v, 1, 1), stride_order=(0, 1, 2, 3), swizzle=tma.TensorMapSwizzle.s128b
        )

    # ---- launch ----------------------------------------------------------------------
    grid_shape = (cutlass.min(cutlass.Int32(cfg.max_active_clusters), cutlass.max(cutlass.Int32(work_items.shape[0]), cutlass.Int32(1))), 1, 1)

    frost_gdn_prefill(
        cfg,
        q_ratio,
        k_ratio,
        v_ratio,
        gate,
        a_log,
        dt_bias,
        beta,
        cu_seqlens,
        state_in,
        composed,
        state_out,
        seed_indices,
        final_indices,
        tinv,
        work_items,
        work_count,
        scheduler_counter,
        checkpoint_every_n_tokens,
        scale,
        cumsumlog_smem_layout_staged,
        beta_smem_layout_staged,
        q,
        k,
        v,
        o,
        tensormap_workspace,
        cutlass.Int32(num_descs),
        cutlass.Int32(0),
        state_seed_map,
        level_order if cutlass.const_expr(level_orders(cfg)) else None,
        seq_plan,
    ).launch(
        grid=grid_shape,
        block=(cfg.threads_per_cta, 1, 1),
        cluster=cfg.cluster_shape_mnk,
        stream=stream,
        use_pdl=USE_PDL,
        min_blocks_per_mp=1,
    )


@cute.kernel
def frost_gdn_prefill(
    cfg: cutlass.Constexpr,
    q_ratio: cute.FastDivmodDivisorV2,
    k_ratio: cute.FastDivmodDivisorV2,
    v_ratio: cute.FastDivmodDivisorV2,
    mGate: cute.Tensor,
    mA_log: Optional[cute.Tensor],
    mDt_bias: Optional[cute.Tensor],
    mBeta: Optional[cute.Tensor],
    cu_seqlens: cute.Tensor,
    mState_init: Optional[cute.Tensor],
    mComposed: Optional[cute.Tensor],
    mState_out: Optional[cute.Tensor],
    mSeedIndices: Optional[cute.Tensor],
    mFinalIndices: Optional[cute.Tensor],
    mTinv: Optional[cute.Tensor],
    mWorkItems: cute.Tensor,
    mCount: cute.Tensor,
    mScheduler: cute.Tensor,
    checkpoint_every_n_tokens: cutlass.Int32,
    scale: cutlass.Float32,
    cumsumlog_smem_layout_staged: cute.Layout,
    beta_smem_layout_staged: cute.Layout,
    mQ,
    mK,
    mV,
    mO,
    tensormap_workspace: cute.Tensor,
    n_desc: cutlass.Int32,
    rz_arg: cutlass.Int32,
    state_seed_map: Optional[cutlass.GridConstant[tma.TensorMap]] = None,
    mLevelOrder: Optional[cute.Tensor] = None,
    mSeqPlan: Optional[cute.Tensor] = None,
):
    """Main GDN chunked kernel: warp-specialized persistent tile loop.  ``mSeqPlan``: the sequence plan
    (``common/thd.py``); a sequence's first ``SEQ_PLAN_SKIP`` tokens load no q row (their rows of the tile keep what
    it held) and store no O row."""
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
    late_words = None
    if cutlass.const_expr(mSeqPlan is not None):
        late_words = cutlass.Int32(tensormap_workspace.shape[0]) // cutlass.Int32(2)
    family_arrays = 1 if cfg.b_t % cfg.expand_num == 0 else cfg.expand_num + 1
    desc_q_base = desc_base_words
    desc_k_base = desc_base_words + arr_words
    desc_v_base = desc_base_words + cutlass.Int32(1 + family_arrays) * arr_words
    desc_o_base = desc_base_words + cutlass.Int32(1 + 2 * family_arrays) * arr_words
    desc_checkpoint_base = desc_base_words + cutlass.Int32(2 + 2 * family_arrays) * arr_words
    desc_tinv_base = desc_base_words + cutlass.Int32(3 + 2 * family_arrays) * arr_words

    SMEM = cutlass.AddressSpace.smem

    SWZ = 2
    LEAD = 16
    STRIDE = 8 * 128
    KT_LEAD = cfg.b_t * 128
    V_LEAD = cfg.b_t * 128
    sO_raw = cutlass.Array(
        cfg.io_dtype,
        cfg.o_cosize,
        space=cutlass.AddressSpace.smem,
        alignment=cfg.buffer_align_bytes,
    )
    sO = SmemTile(
        base=sO_raw.data_ptr(),
        elems_per_stage=(cfg.o_cosize // cfg.smem_o_stages),
        stages=cfg.smem_o_stages,
        leading_byte_offset=LEAD,
        stride_byte_offset=STRIDE,
        layout=SWZ,
    )
    if cutlass.const_expr(cfg.enable_checkpoints):
        sCheckpoint_raw = cutlass.Array(
            cfg.checkpoint_dtype,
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
    if cutlass.const_expr(cfg.seed_alias_guard):
        sFinalKeys = cutlass.Array(cutlass.Int32, len(cfg.compute_group_1_warp_ids) * (cfg.scheduler_stages + 1), space=SMEM, alignment=16)
    else:
        sFinalKeys = None
    tmem_base_slot = cutlass.Array(cutlass.Int32, 1, space=SMEM, alignment=16)
    sScheduler = cutlass.Array(cutlass.Int32, cfg.scheduler_stages, space=SMEM, alignment=16)
    cumsumlog_raw = cutlass.Array(cutlass.Float32, cute.cosize(cumsumlog_smem_layout_staged), space=SMEM, alignment=128)
    cumprod_raw = cutlass.Array(cutlass.Float32, cute.cosize(cumsumlog_smem_layout_staged), space=SMEM, alignment=128)
    beta_raw = cutlass.Array(cutlass.Float32, cute.cosize(beta_smem_layout_staged), space=SMEM, alignment=128)
    if cutlass.const_expr(cfg.expand_num > 1):
        cumsum_token_raw = cutlass.Array(cutlass.Float32, cfg.smem_gate_stages * cfg.b_t, space=SMEM, alignment=16)
        gate_prefix_raw = cutlass.Array(cutlass.Float32, cfg.smem_gate_stages * cfg.expand_num, space=SMEM, alignment=16)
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
    sA_raw = cutlass.Array(
        cfg.io_dtype,
        cfg.a_cosize,
        space=cutlass.AddressSpace.smem,
        alignment=cfg.buffer_align_bytes,
    )
    sA = SmemTile(
        base=sA_raw.data_ptr(),
        elems_per_stage=(cfg.a_cosize // cfg.smem_a_stages),
        stages=cfg.smem_a_stages,
        leading_byte_offset=LEAD,
        stride_byte_offset=STRIDE,
        layout=SWZ,
    )
    if cutlass.const_expr(cfg.state_io_coalesced):
        sStateXfer_raw = cutlass.Array(
            cutlass.Float32,
            len(cfg.compute_group_1_warp_ids) * STATE_XFER_ROWS * STATE_XFER_ROW_WORDS,
            space=cutlass.AddressSpace.smem,
            alignment=cfg.buffer_align_bytes,
        )
    else:
        sStateXfer_raw = None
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
    sBeta = cute.make_tensor(
        cute.make_ptr(cutlass.Float32, beta_raw.data_ptr().toint(), mem_space=cute.AddressSpace.smem, assumed_align=128),
        beta_smem_layout_staged,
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
    for s in range(cfg.smem_beta_stages):
        bars.mb_beta_ready[s].init()
        bars.mb_beta_done[s].init()
    if cutlass.const_expr(cfg.expand_num > 1):
        for s in range(cfg.smem_gate_stages):
            bars.mb_gate_cumsum_done[s].init()
    for s in range(cfg.tmem_state_acc_stages):
        bars.mb_state_acc_ready[s].init()
    for s in range(cfg.tmem_q_state_acc_stages):
        bars.mb_o_acc_ready[s].init()
        bars.mb_o_final_acc_ready[s].init()
        bars.mb_o_state_scale_acc_done[s].init()
    for s in range(cfg.tmem_cg0_acc_stages):
        bars.mb_cg0_acc_ready[s].init()
        bars.mb_cg0_acc_done[s].init()
    bars.mb_k_state_acc_ready[0].init()
    bars.mb_u_acc_ready[0].init()
    for s in range(cfg.smem_t_inv_stages):
        bars.mb_t_inv_ready[s].init()
        bars.mb_t_inv_done[s].init()
    for s in range(cfg.smem_a_stages):
        bars.mb_a_ready[s].init()
        bars.mb_a_done[s].init()
    for s in range(cfg.tmem_state_input_stages):
        bars.mb_state_input_ready[s].init()
    for b in (bars.mb_y_input_ready, bars.mb_u_input_ready, bars.mb_decay_u_input_ready):
        b[0].init()
    for s in range(cfg.smem_o_stages):
        bars.mb_o_tmastg_ready[s].init()
        bars.mb_o_tmastg_done[s].init()
    for s in range(cfg.smem_checkpoint_stages):
        bars.mb_checkpoint_tmastg_ready[s].init()
        bars.mb_checkpoint_tmastg_done[s].init()
    for s in range(cfg.scheduler_stages):
        bars.mb_scheduler_ready[s].init()
        bars.mb_scheduler_done[s].init()
    bars.mb_tmem_done[0].init()
    if cutlass.const_expr(cfg.state_seed_copy):
        bars.mb_state_free[0].init()
        bars.mb_seed_ready[0].init()

    nvvm.fence_mbarrier_init()
    nvvm.barrier_cta_sync()

    # ---- warp specialization ---------------------------------------------------------
    if warp_idx >= cfg.compute_group_0_warp_ids[0] and warp_idx <= cfg.compute_group_0_warp_ids[-1]:
        if cutlass.const_expr(cfg.tinv_source == "gmem"):
            compute0_warp_group_gmem(
                cfg,
                total_tiles,
                bidx,
                num_ctas,
                cu_seqlens,
                mWorkItems,
                tidx,
                warp_idx,
                tmem_base_slot=tmem_base_slot,
                scale=scale,
                sCumsumlog=sCumsumlog,
                sCumsumToken=(
                    cute.make_tensor(
                        cute.make_ptr(cutlass.Float32, cumsum_token_raw.data_ptr().toint(), mem_space=cute.AddressSpace.smem, assumed_align=16),
                        cute.make_layout((cfg.b_t, cfg.smem_gate_stages)),
                    )
                    if cutlass.const_expr(cfg.expand_num > 1)
                    else sCumsumlog
                ),
                sGatePrefix=(
                    cute.make_tensor(
                        cute.make_ptr(cutlass.Float32, gate_prefix_raw.data_ptr().toint(), mem_space=cute.AddressSpace.smem, assumed_align=16),
                        cute.make_layout((cfg.expand_num, cfg.smem_gate_stages)),
                    )
                    if cutlass.const_expr(cfg.expand_num > 1)
                    else sCumsumlog
                ),
                sA=sA,
                sScheduler=sScheduler,
                bars=bars,
                rz=rz,
            )
        else:
            compute0_warp_group(
                cfg,
                total_tiles,
                bidx,
                num_ctas,
                cu_seqlens,
                mWorkItems,
                tidx,
                warp_idx,
                tmem_base_slot=tmem_base_slot,
                scale=scale,
                sCumsumlog=sCumsumlog,
                sCumsumToken=(
                    cute.make_tensor(
                        cute.make_ptr(cutlass.Float32, cumsum_token_raw.data_ptr().toint(), mem_space=cute.AddressSpace.smem, assumed_align=16),
                        cute.make_layout((cfg.b_t, cfg.smem_gate_stages)),
                    )
                    if cutlass.const_expr(cfg.expand_num > 1)
                    else sCumsumlog
                ),
                sGatePrefix=(
                    cute.make_tensor(
                        cute.make_ptr(cutlass.Float32, gate_prefix_raw.data_ptr().toint(), mem_space=cute.AddressSpace.smem, assumed_align=16),
                        cute.make_layout((cfg.expand_num, cfg.smem_gate_stages)),
                    )
                    if cutlass.const_expr(cfg.expand_num > 1)
                    else sCumsumlog
                ),
                sBeta=sBeta,
                sTinv=sTinv,
                sA=sA,
                sScheduler=sScheduler,
                bars=bars,
                rz=rz,
            )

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
            scale=scale,
            sV_trans=sV_trans,
            sCumsumlog=sCumsumlog,
            sCumprod=sCumprod,
            sCumsumToken=(
                cute.make_tensor(
                    cute.make_ptr(cutlass.Float32, cumsum_token_raw.data_ptr().toint(), mem_space=cute.AddressSpace.smem, assumed_align=16),
                    cute.make_layout((cfg.b_t, cfg.smem_gate_stages)),
                )
                if cutlass.const_expr(cfg.expand_num > 1)
                else sCumsumlog
            ),
            sGatePrefix=(
                cute.make_tensor(
                    cute.make_ptr(cutlass.Float32, gate_prefix_raw.data_ptr().toint(), mem_space=cute.AddressSpace.smem, assumed_align=16),
                    cute.make_layout((cfg.expand_num, cfg.smem_gate_stages)),
                )
                if cutlass.const_expr(cfg.expand_num > 1)
                else sCumsumlog
            ),
            sO=sO,
            sCheckpoint_raw=sCheckpoint_raw,
            sStateXfer_raw=sStateXfer_raw,
            mState_init=mState_init,
            mComposed=mComposed,
            mState_out=mState_out,
            mSeedIndices=mSeedIndices,
            mFinalIndices=mFinalIndices,
            checkpoint_every_n_tokens=checkpoint_every_n_tokens,
            sScheduler=sScheduler,
            bars=bars,
            rz=rz,
            sFinalKeys=sFinalKeys,
            mScheduler=mScheduler,
            mLevelOrder=mLevelOrder,
            mSeqPlan=mSeqPlan,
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
            mBeta=mBeta,
            sCumsumlog=sCumsumlog,
            sCumprod=sCumprod,
            sCumsumToken=(
                cute.make_tensor(
                    cute.make_ptr(cutlass.Float32, cumsum_token_raw.data_ptr().toint(), mem_space=cute.AddressSpace.smem, assumed_align=16),
                    cute.make_layout((cfg.b_t, cfg.smem_gate_stages)),
                )
                if cutlass.const_expr(cfg.expand_num > 1)
                else sCumsumlog
            ),
            sGatePrefix=(
                cute.make_tensor(
                    cute.make_ptr(cutlass.Float32, gate_prefix_raw.data_ptr().toint(), mem_space=cute.AddressSpace.smem, assumed_align=16),
                    cute.make_layout((cfg.expand_num, cfg.smem_gate_stages)),
                )
                if cutlass.const_expr(cfg.expand_num > 1)
                else sCumsumlog
            ),
            sBeta=sBeta,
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
            sA=sA,
            sScheduler=sScheduler,
            bars=bars,
            rz=rz,
        )

    elif warp_idx == cfg.tma_qkv_warp_id:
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
            tidx=tidx,
            desc_q_base=desc_q_base,
            desc_k_base=desc_k_base,
            desc_v_base=desc_v_base,
            mScheduler=mScheduler,
            sScheduler=sScheduler,
            bars=bars,
            q_ratio=q_ratio,
            k_ratio=k_ratio,
            v_ratio=v_ratio,
            arr_words=arr_words,
            mSeedIndices=mSeedIndices,
            state_seed_map=state_seed_map,
            mLevelOrder=mLevelOrder,
            mSeqPlan=mSeqPlan,
            late_words=late_words,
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
            sO_raw=sO_raw,
            sCheckpoint_raw=sCheckpoint_raw,
            desc_o_base=desc_o_base,
            desc_checkpoint_base=desc_checkpoint_base,
            sScheduler=sScheduler,
            bars=bars,
            rz=rz,
            mSeqPlan=mSeqPlan,
            late_words=late_words,
        )


@dataclass
class GdnPrefillCfg:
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
    log_gate: bool = False
    safe_gate: bool = False
    beta_sigmoid: bool = False
    allow_neg_eigval: bool = False
    tinv_source: str = "compute"
    tiles_per_head: int = 1
    state_table: bool = True
    has_composed: bool = False
    state_io_coalesced: bool = False
    tile_handover_early: bool = False
    state_seed_copy: bool = False
    seed_alias_guard: bool = False
    call_invariant_rows: bool = False
    seed_box_cols: int = 0
    seed_subtiles_per_fill: int = 0
    seed_fills: int = 0
    level_plan: bool = False
    level_group: int = 1
    level_wait: int = 0
    level_stress: Tuple[int, ...] = ()
    level_reload_count: bool = False
    scheduler_stages: int = CFG.SMEM_SCHEDULER_STAGES

    # ---- fixed constants stamped from CFG at build time ------------------------------
    b_t: int = CFG.B_T
    expand_num: int = 1
    k_slots: int = 1
    v_slots: int = 1
    beta_slots: int = 1
    compute_group_0_warp_ids: Tuple[int, ...] = CFG.COMPUTE_GROUP_0_WARP_IDS
    compute_group_1_warp_ids: Tuple[int, ...] = CFG.COMPUTE_GROUP_1_WARP_IDS
    load_gate_warp_id: int = CFG.LOAD_GATE_WARP_ID
    tma_qkv_warp_id: int = CFG.TMA_QKV_WARP_ID
    tcgen05_mma_warp_id: int = CFG.TCGEN05_MMA_WARP_ID
    epilogue_warp_id: int = CFG.EPILOGUE_WARP_ID
    num_regs_compute_group_0: int = CFG.NUM_REGS_COMPUTE_GROUP_0
    num_regs_compute_group_1: int = CFG.NUM_REGS_COMPUTE_GROUP_1
    num_regs_other: int = CFG.NUM_REGS_OTHER
    threads_per_warp: int = CFG.THREADS_PER_WARP
    threads_per_cta: int = 0
    cluster_shape_mnk: Tuple[int, int, int] = CFG.CLUSTER_SHAPE_MNK

    # ---- named barrier slots (ids 1-4; 0 is the CTA-wide sync) -----------------------
    tmem_lifecycle_barrier_id: int = 1
    tmem_user_threads: int = 0
    inverse_barrier_id: int = 2
    inverse_barrier_threads: int = 0

    # ---- SMEM / TMEM stage counts + TMEM column offsets ------------------------------
    smem_kq_stages: int = CFG.SMEM_KQ_STAGES
    smem_v_stages: int = CFG.SMEM_V_STAGES
    smem_t_inv_stages: int = CFG.SMEM_T_INV_STAGES
    smem_a_stages: int = CFG.SMEM_A_STAGES
    smem_o_stages: int = CFG.SMEM_O_STAGES
    smem_checkpoint_stages: int = 1
    checkpoint_dtype: Type[cutlass.Numeric] = None
    checkpoint_box_elems: int = 64
    checkpoint_stage_elems: int = 0
    checkpoint_elem_bytes: int = 2
    checkpoint_store_elems: int = 8
    smem_gate_stages: int = CFG.SMEM_GATE_STAGES
    smem_beta_stages: int = 3
    tmem_state_acc_stages: int = CFG.TMEM_KV_ACC_STAGES
    tmem_q_state_acc_stages: int = CFG.TMEM_Q_STATE_ACC_STAGES
    tmem_state_input_stages: int = CFG.TMEM_STATE_INP_STAGES
    tmem_cg0_acc_stages: int = CFG.TMEM_CG0_ACC_STAGES
    tmem_cg1_acc_stages: int = CFG.TMEM_CG1_ACC_STAGES
    tmem_state_acc_offset: int = 0
    tmem_q_state_acc_offset: int = 0
    tmem_state_input_offset: int = 0
    tmem_cg0_acc_offset: int = 0
    tmem_cg1_acc_offset: int = 0
    tmem_y_decay_u_input_offset: int = 0
    buffer_align_bytes: int = CFG.BUFFER_ALIGN_BYTES

    # ---- stamped by host at trace time (shape-derived) -------------------------------
    kq_cosize: int = 0
    v_cosize: int = 0
    t_inv_cosize: int = 0
    a_cosize: int = 0
    o_cosize: int = 0
    checkpoint_cosize: int = 0
    tma_kq_bytes: int = 0
    tma_v_bytes: int = 0
    tma_o_bytes: int = 0
    tma_tinv_bytes: int = 0
    checkpoint_after_block: bool = False


def build_cfg(
    io_dtype: Type[cutlass.Numeric],
    state_dtype: Type[cutlass.Numeric],
    *,
    max_active_clusters: int,
    use_initial_state: bool,
    store_final_state: bool = True,
    enable_checkpoints: bool = False,
    checkpoint_dtype=None,
    checkpoint_after_block: bool = False,
    log_gate: bool = False,
    safe_gate: bool = False,
    beta_sigmoid: bool = False,
    allow_neg_eigval: bool = False,
    tinv_source: str = "compute",
    d_k: int,
    d_v: int,
    expand_num: int = 1,
    k_slots: int = 1,
    v_slots: int = 1,
    beta_slots: int = 1,
    tiles_per_head: int = 1,
    state_table: Optional[bool] = None,
    has_composed: bool = False,
    level_plan: bool = False,
    level_group: int = 1,
    call_invariant_rows: bool = False,
) -> GdnPrefillCfg:
    """Build the per-compile ``GdnPrefillCfg`` (io_dtype in {Float16, BFloat16}; acc is
    always Float32).  ``tinv_source`` "compute" builds the chunk factor in compute
    group 0; "gmem" bulk-loads the tiles of ``gdn_tinv_f16.py``.  ``tiles_per_head`` > 1 runs every gate head as
    ``tiles_per_head`` tiles of ``d_v`` value columns each (the d_v split).  ``level_plan``: the work-item table is the
    levelled one in groups of ``level_group`` tiles, so every item, a CTA's first included, comes by the ticket and starts
    from the stored state; such a build orders the two items of a cut tile, takes the module's test knobs only under
    ``LEVEL_TEST`` and raises where it does not take the seed copy (``level_plan_form``).  ``call_invariant_rows``: the
    three-step product rows whose bytes do not depend on the call (docs/operations/LinearAttention.md); raises outside the
    builds that have them."""
    if tinv_source not in TINV_SOURCES:
        raise ValueError(f"tinv_source must be one of {TINV_SOURCES}, got {tinv_source!r}")
    cfg = GdnPrefillCfg(
        io_dtype=io_dtype,
        acc_dtype=cutlass.Float32,
        state_dtype=state_dtype,
        max_active_clusters=max_active_clusters,
        use_initial_state=use_initial_state,
        state_table=use_initial_state if state_table is None else bool(state_table),
        has_composed=bool(has_composed),
        level_plan=bool(level_plan),
        level_group=int(level_group) if level_plan else 1,
        level_wait=level_wait(bool(level_plan)),
        level_stress=level_stress(bool(level_plan)),
        level_reload_count=bool(level_plan and level_test().reload_count),
        store_final_state=store_final_state,
        enable_checkpoints=enable_checkpoints,
        log_gate=log_gate,
        safe_gate=safe_gate,
        beta_sigmoid=beta_sigmoid,
        allow_neg_eigval=allow_neg_eigval,
        tinv_source=tinv_source,
        d_k=d_k,
        d_v=d_v,
        expand_num=expand_num,
        k_slots=k_slots,
        v_slots=v_slots,
        beta_slots=beta_slots,
        tiles_per_head=tiles_per_head,
    )
    cfg.checkpoint_dtype = io_dtype if checkpoint_dtype is None else checkpoint_dtype
    cfg.checkpoint_after_block = bool(enable_checkpoints and checkpoint_after_block)
    cfg.checkpoint_box_elems = min(128 // (cfg.checkpoint_dtype.width // 8), d_k)
    cfg.checkpoint_elem_bytes = cfg.checkpoint_dtype.width // 8
    cfg.checkpoint_store_elems = 16 // cfg.checkpoint_elem_bytes
    cfg.checkpoint_stage_elems = cfg.d_k * cfg.d_v
    cfg.smem_checkpoint_stages = 1
    if enable_checkpoints and cfg.checkpoint_dtype.width == 32:
        cfg.smem_v_stages = 1
        cfg.smem_t_inv_stages = 2
        cfg.smem_a_stages = 2
    if enable_checkpoints and d_v != 64:
        width = cfg.checkpoint_dtype.width
        if width == 32:
            cfg.smem_kq_stages = 3
        elif width == 16:
            cfg.smem_v_stages = 1
            cfg.smem_t_inv_stages = 2
            cfg.smem_a_stages = 2
        else:
            cfg.smem_v_stages = 1
    if expand_num > 1 and d_v != 64:
        cfg.smem_gate_stages = 2
        cfg.smem_beta_stages = 2
    # The coalesced state I/O needs one state row per compute-group-1 thread and whole 32-column rounds, and its scratch
    # takes the A ring's third stage: a build that already trimmed the ring, or that loads the chunk factor, keeps the
    # row-per-lane path.
    cfg.state_io_coalesced = bool(
        STATE_IO_COALESCED
        and tinv_source == "compute"
        and d_v == 128
        and d_k % 32 == 0
        and expand_num == 1
        and not enable_checkpoints
        and not has_composed
        and state_dtype == cutlass.Float32
        and cfg.smem_a_stages == CFG.SMEM_A_STAGES
        and ((use_initial_state and cfg.state_table) or store_final_state)
    )
    if cfg.state_io_coalesced:
        cfg.smem_a_stages = CFG.SMEM_A_STAGES - 1
    cfg.tile_handover_early = bool(TILE_HANDOVER_EARLY and cfg.state_io_coalesced and use_initial_state and cfg.state_table)
    # The seed copy: a seed subtile is d_v rows x 128 B.  A K + Q ring stage must hold a whole number of them and the seed
    # a whole number of stages; the ring must keep two stages beside the seed's, so that the fill of an item's second
    # chunk, whose product is issued in front of the copies, never waits for a seed stage.
    if STATE_SEED_COPY and cfg.tile_handover_early and tiles_per_head == 1:
        fills = seed_copy_fills(d_k, d_v, 2 * cfg.b_t * d_k * (io_dtype.width // 8), state_dtype.width // 8, cfg.smem_kq_stages)
        if fills is not None:
            cfg.state_seed_copy = True
            cfg.seed_box_cols, cfg.seed_subtiles_per_fill, cfg.seed_fills = fills
            # Without a final state nothing of this launch can be a later seed.
            cfg.seed_alias_guard = bool(store_final_state)
    if level_plan and not (cfg.state_seed_copy and store_final_state):
        raise ValueError(
            "level_plan runs a tile as two items that hand the fp32 state over through its stored row, read back by the seed "
            "copy: it needs STATE_IO_COALESCED, TILE_HANDOVER_EARLY and STATE_SEED_COPY on and a build they act on (an fp32 "
            "state table that is stored back at d_v 128 with the factor built in the kernel, no checkpoints, no composed "
            "state, no sub-token expansion, one tile per head)"
        )
    if call_invariant_rows and not (
        tinv_source == "gmem" and expand_num == GROUP_ROWS and d_v == 64 and tiles_per_head == 1 and not enable_checkpoints and not has_composed
    ):
        raise ValueError(
            f"call_invariant_rows needs the chunk factor of a call_invariant_rows chunk-factor pass, expand_num = {GROUP_ROWS}, d_v = 64, one tile "
            f"per head, no checkpoints and no composed state; got tinv_source={tinv_source!r}, expand_num={expand_num}, d_v={d_v}, "
            f"tiles_per_head={tiles_per_head}, enable_checkpoints={bool(enable_checkpoints)}, has_composed={bool(has_composed)}"
        )
    cfg.call_invariant_rows = bool(call_invariant_rows)
    n_cg0 = len(cfg.compute_group_0_warp_ids)
    n_cg1 = len(cfg.compute_group_1_warp_ids)
    cfg.threads_per_cta = cfg.threads_per_warp * (4 + n_cg0 + n_cg1)
    cfg.tmem_user_threads = cfg.threads_per_warp * (1 + n_cg0 + n_cg1)
    cfg.inverse_barrier_threads = cfg.threads_per_warp * n_cg0
    cfg.tmem_state_acc_offset = 0
    cfg.tmem_q_state_acc_offset = cfg.tmem_state_acc_offset + cfg.tmem_state_acc_stages * cfg.d_k
    cfg.tmem_state_input_offset = cfg.tmem_q_state_acc_offset + cfg.tmem_q_state_acc_stages * cfg.b_t
    cfg.tmem_cg0_acc_offset = cfg.tmem_state_input_offset + cfg.tmem_state_input_stages * (cfg.d_k // 2)
    cfg.tmem_cg1_acc_offset = cfg.tmem_cg0_acc_offset + cfg.tmem_cg0_acc_stages * cfg.b_t
    cfg.tmem_y_decay_u_input_offset = cfg.tmem_cg1_acc_offset + cfg.tmem_cg1_acc_stages * cfg.b_t
    return cfg


TENSORMAP_DESC_ARRAYS = 6  # per-batch runtime TMA descriptors: Q, K, V, O, checkpoints, tinv (K and V as families)
TENSORMAP_FAMILY_OPERANDS = 2  # K and V: expand_num + 1 descriptor arrays each when expand_num does not divide b_t


# ---------------------------------------------------------------------------


frost_gdn_prefill_prologue.set_name_prefix("cudnn", remove_cutlass_symbol=False)
frost_gdn_prefill.set_name_prefix("cudnn", remove_cutlass_symbol=False)
