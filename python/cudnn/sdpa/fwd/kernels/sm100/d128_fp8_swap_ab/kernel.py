# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Per-tensor FP8 dense or paged decode with swap-AB MMA and a D128 or D256 physical tile.

TMA zero fill covers the physical tile's columns past the logical width (the D64 flavor or a D128-envelope width below 128 on
the D128 tile, a D256-envelope width below 256 on the D256 tile); output stores keep the runtime logical widths. The D256
flavor runs the 16- and 32-column units with two 128-column O^T blocks, at one CTA per SM or, for a 16-column launch past one
wave, two (contract.d256_resident_ctas).

Keys occupy the 128-lane MMA M axis and the unit's packed query rows the N columns: a 16-column tile (eight or sixteen live
columns) or, for paged D128 and D256 past sixteen rows, a 32-column unit of two sixteen-column groups; MTP queries past a
unit's columns span token units. Four softmax warps serve each sixteen columns, and one warp each issues MMA and TMA. The
softmax takes two 128-key KV tiles per pass (four S and four P^T slots); K and V share one ring of STAGES slots (16 KiB at
D128, 32 KiB at D256) in pair order: K(0), K(1), then per pair j K(2j + 2), K(2j + 3), V(2j), V(2j + 1). P^T is stored
K-major, one 128-byte swizzled row per query column (stmatrix.trans). 33-64 packed rows run the 64-row body instead (its
section below): query rows on the MMA M axis, two softmax groups on alternate KV tiles, P read by BMM2 from tensor memory.

Probabilities are cast to FP8 as P * 2^P_CAST_LOG2_SCALE and the value scale divides it back out. Runtime Q/K descales
scale the running maximum, including negative and zero values. Output AMAX is computed before output scaling. Split-KV
writes FP32 partials and natural-log Stats for the combine pass, or reduces them inside the launch through distributed
shared memory (CLUSTER_K_REDUCE). Empty and padded rows follow the public SDPA contract.
"""

from cudnn.frost.compiled_cache import template_key as _template_key
from cudnn.sdpa.fwd.kernels.sm100.d128_fp8_swap_ab import contract as _implementation_contract

TEMPLATE_NAME = _implementation_contract.TEMPLATE_NAME
from typing import Callable, NamedTuple, Optional, Tuple

from cutlass.experimental import primitives as nvvm
from cutlass.experimental.cuda import tensor_map as tmap
from cutlass._mlir.dialects import arith
from cutlass.base_dsl.typing import Pointer

import cutlass
from cutlass.experimental import primitives as prims
import cutlass.cute as cute
import cuda.bindings.driver as _cuda_driver  # noqa: F401

from cudnn.sdpa.fwd.config_fp8_decode_common import TemplateParamsDecode
from cudnn.sdpa.fwd.kernels.sm100.d128_fp8_swap_ab.config import make_cfg_d128_fp8_decode, paged_box_slot

# The loader injects this immutable, plan-time configuration before execution.
PARAMS: TemplateParamsDecode = globals().get(
    "FROST_TEMPLATE_PARAMS",
    TemplateParamsDecode(dtype_qkv=0, dtype_o=0, cta_mma=1, decode_q_tile=16, decode_live_columns=8, paged_kv=True, page_size=16, seq_kv_lens_present=True),
)
CFG, _TMA = make_cfg_d128_fp8_decode(PARAMS)
FP8 = True

from cudnn.frost.tile_dsl.barrier import (
    MBarrier,
    PipelineState,
    Producer,
    advance,
    launch_dependent_grids,
    wait,
    wait_cluster_acquire,
    wait_on_dependent_grids,
)
from cudnn.frost.tile_dsl.consume import consume_then_arrive, release_zero
from cudnn.frost.tile_dsl.mma import mma_ss, mma_ts
from cudnn.frost.tile_dsl.tma import st_global_v4, tma_load_tile
from cudnn.frost.tile_dsl.handles import MmaDesc, SmemTile, GmemTileTma
from cudnn.frost.tile_dsl.tmem import tmem_alloc, tmem_dealloc
from cudnn.frost.tile_dsl.scheduler import Sched, read_clc_payload, read_tile_id_arrive_on_leader, scheduler_warp_loop
from cudnn.frost.tile_dsl.mask import MASK_CAUSAL, MASK_PADDED, MASK_SWA, compute_kv_loop_bounds, swa_first_page, _div_up
from cudnn.frost.tile_dsl.pointwise import fadd2, ffma2
from cudnn.sdpa.fwd.config_common import E4M3_P_CAST_LOG2_SCALE
from cudnn.sdpa.fwd.kernels._common_blackwell import row_max_for_exp2
from cudnn.sdpa.fwd.kernels._quantized import _initialize_split_amax, _s_gain
from cudnn.sdpa.fwd.kernels.sm100.split_combine import G_LEAN_SMALL as _FOLD_SMALL, G_S as _FOLD_MAX_SPLITS, lean_fold_stats, _store_half_quad

STORAGE_DTYPE = cutlass.Float8E4M3FN if CFG.DTYPE_QKV == 0 else cutlass.Float8E5M2
# The running max is exact here (P <= 1), so P is cast as P * 2**P_CAST_LOG2_SCALE and the value
# scale divides it back out. E4M3 takes 2^8 so a long row's small probabilities stay above the
# subnormal floor (config_common.E4M3_P_CAST_LOG2_SCALE).
P_CAST_LOG2_SCALE = E4M3_P_CAST_LOG2_SCALE if CFG.DTYPE_QKV == 0 else 4.0
# The scale a zero Q / K descale runs with: -inf x 0 would be NaN on a masked key. A raw score of FP8 Q and K over at most 256
# dims stays below 2^40, so every scaled score stays below 2^-60: the softmax is uniform over the live keys to FP32 precision.
ZERO_SCALE_STAND_IN = 2.0**-100
# The 64-row body's exponent fuses the scale into one multiply-add against the rounded scaled max, exact to 2^-24 of it: inside
# the P cast's headroom while the max stays below this many log2 units. A warp with a lane past it subtracts the raw max before
# scaling, as the 16dp softmax always does, which makes the argument at the max exact for any logit magnitude.
EXACT_EXP2_FROM_LOG2 = 2.0**20
MMA_KIND = nvvm.Tcgen05MMAKind.F8F6F4
CTA_GROUP_KIND = nvvm.CTAGroup.CTA_1
OUT_STORAGE_DTYPE = (cutlass.Float8E4M3FN, cutlass.Float8E5M2, cutlass.BFloat16, cutlass.Float16)[CFG.DTYPE_O]

N_Q = CFG.N_Q
TILE_N = CFG.TILE_N
TILE_K = CFG.TILE_K
TILE_O = CFG.TILE_O
BPE = CFG.BPE
STAGES = CFG.STAGES_KV
SPLIT_KV = CFG.SPLIT_KV

# === PackGQA === row r of the Q tile is token r // G, head r % G (the prefill
# tile's convention).  The Q TMA box covers Q_BOX_TOKENS tokens x G heads; a
# group that does not divide the live softmax width leaves tail rows, zero-filled
# once at kernel start (their S^T / O^T columns are computed and never stored).
HEADS_PER_TILE = CFG.QH_PER_KH if CFG.PACK_GQA else 1
LIVE_Q_COLUMNS = (getattr(PARAMS, "decode_live_columns", 0) or 16) * (N_Q // 16)
# The sixteen-column MMA has only eight computed softmax columns. Counting
# its padded columns as tokens would skip every second token unit under G8.
Q_BOX_TOKENS = LIVE_Q_COLUMNS // HEADS_PER_TILE
Q_BOX_ROWS = Q_BOX_TOKENS * HEADS_PER_TILE
if Q_BOX_TOKENS < 1:
    raise ValueError(f"decode_d128_fp8: the packed head group ({HEADS_PER_TILE}) does not fit the {LIVE_Q_COLUMNS} live Q columns")
# === Token units === a unit covers Q_BOX_TOKENS consecutive Q tokens of its head group; a graph with more tokens
# than one Q box holds is cut into ceil(S_q / Q_BOX_TOKENS) TOKEN UNITS per (head group, batch, split), each a CTA
# that streams the unit's KV range once (MTP: S_q = 4 at 24/2 = two units of two tokens on the 32-column tile).  The
# host entry derives the unit count from the runtime S_q and widens the grid's x axis by it; the kernel decodes
# (head group, token unit) from blockIdx.x and offsets every token coordinate (the Q box, the causal / window mask,
# the O / LSE rows, the padded-Q trim) by the unit's first token.  Declared here for the binders (prepared.py,
# the direct test driver): a module without the flag covers S_q x HEADS_PER_TILE <= N_Q only.
Q_TOKEN_UNITS: bool = True

# === Paged KV (same contract as d256_f16_lookahead/kernel.py) ===
PAGED_KV = bool(CFG.PAGED_KV)
PAGE_SIZE = CFG.PAGE_SIZE if PAGED_KV else 0
KV_BOX_ROWS = min(PAGE_SIZE, TILE_N) if PAGED_KV else TILE_N
KV_BOXES = TILE_N // KV_BOX_ROWS
# Paged K/V tiles whose page ids one warp-wide block-table read covers (one entry per lane).
PF_TILES = 32 // KV_BOXES
assert not PAGED_KV or 32 % KV_BOXES == 0, "a warp's block-table read must cover whole tiles"

# TMA granule: one 128 B swizzle atom of the head dim (128 FP8 elements).
GRANU_ELEMS = _TMA.QK_GRANU_ELEMS
QK_ITERS = _TMA.QK_ITERS
VO_ITERS = _TMA.VO_ITERS
if _TMA.VO_GRANU_ELEMS != GRANU_ELEMS:
    raise ValueError("decode_d128_fp8: Q/K and V/O must share the 128 B swizzle granule")

qBufferElems = N_Q * TILE_K
kvBufferElems = TILE_N * TILE_K
# P^T is K-major: one 128-byte row (TILE_N FP8 keys) per MMA column, 128B swizzle; columns past the live ones stay zero.
P_ROW_BYTES = TILE_N * BPE
pBufferWords = N_Q * P_ROW_BYTES // 4

Q_TX_BYTES = Q_BOX_ROWS * TILE_K * BPE
KV_TX_BYTES = kvBufferElems * BPE

_SWZ_ENUM = {128: 2, 64: 4, 32: 6}
SMEM_LAYOUT_QK = _SWZ_ENUM[CFG.Q_SWZ_BYTES]
SMEM_LAYOUT_P = _SWZ_ENUM[128]
assert P_ROW_BYTES == 128, "the K-major P^T row is one 128-byte swizzle row"

# K-major operands (K as A of BMM1, Q^T as B of BMM1): SBO = 8 rows x 128 B.
STRIDE_BYTE_OFFSET_QK = 8 * CFG.K_SWZ_BYTES
# V^T as the MN-major A of BMM2: 128 d columns occupy one 128-byte atom.
# LBO uses TILE_N rows x 128 B; SBO = 8 key rows.
LEADING_BYTE_OFFSET_VT = TILE_N * CFG.V_SWZ_BYTES
STRIDE_BYTE_OFFSET_VT = 8 * CFG.V_SWZ_BYTES
# P^T as the K-major B of BMM2: SBO = 8 column rows x 128 B.
STRIDE_BYTE_OFFSET_P = 8 * P_ROW_BYTES

# Tile pairing: the softmax takes KV tiles 2j and 2j + 1 in one pass. TMEM holds S_SLOTS S^T slots (tile t in slot t % 4, two
# pairs in flight) followed by the O^T region, N_Q FP32 columns per slot or block; P^T takes SMEM slot t % 4.
S_SLOTS = 4
P_SLOTS = 4
S_ACC_OFF = tuple(slot * N_Q for slot in range(S_SLOTS))
O_OFF = (S_SLOTS * N_Q, (S_SLOTS + 1) * N_Q)
TMEM_COLS = 32
while TMEM_COLS < (S_SLOTS + 2) * N_Q:
    TMEM_COLS *= 2
O_BLOCKS = TILE_O // 128

# Four softmax warps read the 128 TMEM lanes (warp_id % 4). They process
# eight or sixteen live query columns within the 16-column MMA tile; unused P
# columns are zero-padded.
COLS = getattr(PARAMS, "decode_live_columns", 0) or 16
# Under PDL the TMA role releases the dependent grid after its prologue when the launched grid has at most this many CTAs, else
# leaves it to grid exit (0: always): an early release parks the dependent's CTAs on SMs that later waves of this grid need.
PDL_RELEASE_CTAS = int(getattr(PARAMS, "decode_pdl_release_ctas", 0))
# The 64-row body's CTAs are persistent (contract.persist_fields).
ROWS_PERSIST = bool(getattr(PARAMS, "decode_persist", 0))
COL_GROUPS = N_Q // 16
if COLS not in (8, 16) or (COLS == 8 and N_Q != 16):
    raise ValueError("swap-AB decode: a reduced softmax width needs a single 16-column MMA group")
# The 16dp score layout (tcgen05.ld 16x256b): lane 4 kr + qd of the warp in TMEM quadrant wq holds keys 32 wq + 16 h + 8 u + kr
# (h: the load at lane offset 16 h, u: its registers 2 and 3) and the group's columns 8 r + 2 qd + e of repetition r; its
# register 4 r + 2 u + e. Values are kept in the order (h, r, u, e); column index c = 2 r + e.
DP_REPS = COLS // 8
DP_CPT = COLS // 4
DP_VALS = 8 * DP_REPS


_FP8_TAG = "e4m3" if STORAGE_DTYPE == cutlass.Float8E4M3FN else "e5m2"


def _dp_idx(h, r, u, e):
    return h * 4 * DP_REPS + r * 4 + 2 * u + e


SOFTMAX_WARPS = CFG.SOFTMAX_WARPS
SOFTMAX_LANES = SOFTMAX_WARPS * 32
# N_Q = 64 selects the 64-row body (see ROWS below), two softmax warpgroups.
ROWS = N_Q == 64
if not ROWS and (N_Q % COLS != 0 or SOFTMAX_WARPS != 4 * COL_GROUPS):
    raise ValueError(f"decode_d128_fp8: N_Q={N_Q} needs {4 * COL_GROUPS} softmax warps (4 per 16 columns); config says {SOFTMAX_WARPS}")
MMA_WARP_ID = CFG.MMA_WARP_ID
TMALDG_WARP_ID = CFG.TMALDG_WARP_ID
# The 64-row body's scheduler warp follows the TMA warp (config.py adds it at N_Q = 64 only).
ROWS_SCHED_WARP_ID = TMALDG_WARP_ID + 1
# Named barriers: 1 = TMEM base hand-off (softmax warps + MMA warp), 2 = the
# softmax warps' own cross-warp reductions (all groups, they run in lockstep).
_BAR_TMEM = 1
_BAR_SOFTMAX = 2
# The per-pair column max exchange of column group g syncs its own 128 threads at barrier _BAR_MAX + g.
_BAR_MAX = 3
# Cross-warp reduction scratch. The per-pair column MAXIMA meet in ONE 16-word Int32 slot per group: each of the group's
# four warps publishes its butterfly maxima with red.shared.max on order-preserving keys (_max_key), and after the pair's
# named barrier every lane reads the group maxima back -- no fold, nothing retained across the exchange. MAX_RED_SLOTS
# slots rotate per pair and the group's first warp re-arms the slot two pairs ahead, so the one barrier per pair also
# orders every reuse. The epilogue's column SUMS keep the per-warp fp32 form ([softmax warp][COLS], each warp's partial
# read back by its group).
MAX_RED_SLOTS = 3
MAX_RED_WORDS = MAX_RED_SLOTS * COL_GROUPS * COLS  # <= SOFTMAX_LANES by construction (48 per group against 128 lanes), so one lane arms one word
# [softmax warp][COLS] column sums, then [group][COLS] running maxima (the epilogue's per-column facts).
RED_L_WORDS = SOFTMAX_WARPS * COLS
RED_WORDS = RED_L_WORDS + COL_GROUPS * COLS
INT32_MIN = -2147483648  # below every max key: the slot's armed value

LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453


class DecodeBars(NamedTuple):
    mb_q_full: object
    mb_kv_full: object
    mb_kv_empty: object
    mb_s_full: object
    mb_s_empty: object
    mb_p_full: object
    mb_bmm2_done: object
    mb_tmem_dealloc: object


def make_decode_bars() -> DecodeBars:
    def _alloc(n):
        return cutlass.Array(cutlass.Int64, n, alignment=16, space=cutlass.AddressSpace.smem)

    return DecodeBars(
        mb_q_full=MBarrier(_alloc(1), stages=1, init_count=1, producer=Producer.TMA_LOAD),
        mb_kv_full=MBarrier(_alloc(STAGES), stages=STAGES, init_count=1, producer=Producer.TMA_LOAD),
        mb_kv_empty=MBarrier(_alloc(STAGES), stages=STAGES, init_count=1, producer=Producer.MMA_COMMIT),
        mb_s_full=MBarrier(_alloc(S_SLOTS), stages=S_SLOTS, init_count=1, producer=Producer.MMA_COMMIT),
        mb_s_empty=MBarrier(_alloc(S_SLOTS), stages=S_SLOTS, init_count=SOFTMAX_LANES, producer=Producer.THREAD),
        mb_p_full=MBarrier(_alloc(2), stages=2, init_count=SOFTMAX_LANES, producer=Producer.THREAD),
        mb_bmm2_done=MBarrier(_alloc(2), stages=2, init_count=1, producer=Producer.MMA_COMMIT),
        mb_tmem_dealloc=MBarrier(_alloc(1), stages=1, init_count=SOFTMAX_LANES, producer=Producer.THREAD),
    )


@cute.jit
def _select_i32(cond, a, b):
    return cutlass.Int32(arith.select(cond.ir_value(), cutlass.Int32(a).ir_value(), cutlass.Int32(b).ir_value()))


# In-launch reduction (CLUSTER_K_REDUCE) through distributed shared memory: chunk s owns a slice of d (_dsm_slice), receives every
# chunk's FP32 partial of that slice and every chunk's DSM_COLS partial LSEs ([split][column]), and folds the slice once all bytes
# landed on its mbarrier. The 16- and 32-column units send [split][d][column] words by st.async; the 64-row body sends
# [split][row][d] blocks by bulk copy (_dsm_bulk).


def _dsm_slice(width: int) -> int:
    """Each chunk's slice of ``width`` d columns: a multiple of four (the fold's quad), SPLIT_KV slices covering ``width``. The
    senders, the owners' expected byte counts and the fold all read it; a mismatch leaves an owner waiting on its mbarrier."""
    return 4 * ((width + 4 * SPLIT_KV - 1) // (4 * SPLIT_KV))


DSM_SLICE = _dsm_slice(TILE_O)
DSM_COLS = COL_GROUPS * COLS  # the unit's query columns (the 64-row body's rows): [split][column] LSEs
DSM_O_WORDS = SPLIT_KV * DSM_SLICE * DSM_COLS
DSM_LSE_WORDS = SPLIT_KV * DSM_COLS
# The fold's group: the separate pass's lean group for this many chunks (G_LEAN_SMALL up to eight, G_S past it).
_FOLD_G = _FOLD_SMALL if SPLIT_KV <= _FOLD_SMALL else _FOLD_MAX_SPLITS
# The shared-memory budget: two CTAs per SM leave each half the SM's 228 KB less its 1 KB reservation and 1 KB of static
# shared memory; one CTA per SM has the whole SM. Where a
# separate reduce slab would not fit beside the rings, it aliases the K/V ring instead: free once the CTA's last BMM2 has
# landed, so the softmax warps arrive on the cluster barrier only there (a later send for every peer).
# A tile whose TMEM fills the SM (more than 256 columns) runs one CTA per SM and has the whole budget, and so does a D256 unit
# unless it is built for two (decode_resident_ctas = 2). A 32-column unit built for one CTA per SM (decode_resident_ctas = 1)
# has it too.
_RESIDENT_REQUEST = int(getattr(PARAMS, "decode_resident_ctas", 0))
RESIDENT_CTAS = 1 if TMEM_COLS > 256 or _RESIDENT_REQUEST == 1 or (TILE_K > 128 and _RESIDENT_REQUEST != 2) else 2
_SMEM_BUDGET_BYTES = (227 * 1024 - 1024) if RESIDENT_CTAS == 1 else 228 * 1024 // 2 - 2048
# The in-launch reduction's Stats slab exists at the splits that form takes (2 .. _FOLD_MAX_SPLITS chunks).
_DSM_LSE_BYTES = DSM_LSE_WORDS * 4 if SPLIT_KV <= _FOLD_MAX_SPLITS else 0
_SMEM_RINGS_BYTES = (qBufferElems + STAGES * kvBufferElems) * 1 + P_SLOTS * pBufferWords * 4 + (MAX_RED_WORDS + RED_WORDS) * 4 + _DSM_LSE_BYTES + 1024
DSM_ON_RING = _SMEM_RINGS_BYTES + DSM_O_WORDS * 4 > _SMEM_BUDGET_BYTES
if not ROWS and _SMEM_RINGS_BYTES > _SMEM_BUDGET_BYTES:
    raise ValueError(f"decode_d128_fp8: Q, {STAGES} K / V stages and P^T need {_SMEM_RINGS_BYTES} of {_SMEM_BUDGET_BYTES} B of shared memory")


@cute.jit
def _dsm_send4(dst, v0, v1, v2, v3, bar, rank):
    """st.async four FP32 words to ``dst``'s offset in cluster CTA ``rank``'s shared memory, completing 16 bytes on its ``bar``."""
    nvvm.inline_ptx(
        "{ .reg .b32 ra, rb, x0, x1, x2, x3;\n"
        " mapa.shared::cluster.u32 ra, {$r0}, {$r5};\n"
        " mapa.shared::cluster.u32 rb, {$r6}, {$r5};\n"
        " mov.b32 x0, {$r1};\n mov.b32 x1, {$r2};\n mov.b32 x2, {$r3};\n mov.b32 x3, {$r4};\n"
        " st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [ra], {x0, x1, x2, x3}, [rb];\n}",
        read_only_args=[dst, v0, v1, v2, v3, rank, bar],
    )


@cute.jit
def _dsm_send1(dst, v0, bar, rank):
    """st.async one FP32 word to ``dst``'s offset in cluster CTA ``rank``'s shared memory, completing 4 bytes on its ``bar``."""
    nvvm.inline_ptx(
        "{ .reg .b32 ra, rb, x0;\n"
        " mapa.shared::cluster.u32 ra, {$r0}, {$r2};\n"
        " mapa.shared::cluster.u32 rb, {$r3}, {$r2};\n"
        " mov.b32 x0, {$r1};\n"
        " st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [ra], x0, [rb];\n}",
        read_only_args=[dst, v0, rank, bar],
    )


@cute.jit
def _dsm_bulk(dst, src, n_bytes, bar, rank):
    """cp.async.bulk ``n_bytes`` from this CTA's shared ``src`` to ``dst``'s offset in cluster CTA ``rank``'s shared memory,
    completing them on its ``bar``. ``rank`` is another CTA of the cluster (this copy direction may not target the issuing CTA);
    ``dst``, ``src`` and ``n_bytes`` are multiples of 16 bytes, and the caller fences its writes of ``src`` to the async proxy
    first. The copy reads ``src`` after this returns and signals only the receiver, so this CTA
    must not exit or reuse ``src`` until the receiver has observed ``bar``."""
    nvvm.inline_ptx(
        "{ .reg .b32 ra, rb;\n"
        " mapa.shared::cluster.u32 ra, {$r0}, {$r3};\n"
        " mapa.shared::cluster.u32 rb, {$r4}, {$r3};\n"
        " cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [ra], [{$r1}], {$r2}, [rb];\n}",
        read_only_args=[dst, src, n_bytes, rank, bar],
    )


@cute.jit
def _fp8_word(v0, v1, v2, v3):
    """Four fp32 -> one word of FP8 bytes, v0 in the low byte (stmatrix's e0)."""
    res = nvvm.inline_ptx(
        "{ .reg .b16 lo, hi;\n" f"cvt.rn.satfinite.{_FP8_TAG}x2.f32 lo, $2, $1;\n" f"cvt.rn.satfinite.{_FP8_TAG}x2.f32 hi, $4, $3;\n" "mov.b32 $0, {lo, hi}; }",
        write_only_types=[cutlass.Int32],
        read_only_args=[v0, v1, v2, v3],
    )
    return cutlass.Int32(res)


@cute.jit
def _dp_xor(x, off: cutlass.Constexpr[int]):
    return cutlass.Float32(nvvm.shfl_sync(0xFFFFFFFF, x, off, 31, kind=nvvm.Shfl.BFLY))


@cute.jit
def _dp_fold(vals, b0, b1, is_max: cutlass.Constexpr[bool]):
    """Fold DP_CPT per-column values over the lanes that share them (kr bits 0 and 1): each step keeps half the columns and
    sends the other half to its partner. The lane ends with column 8 b0 + 2 qd + b1 (four columns) or 2 qd + b0 (two), folded
    over kr bits 0 and 1; bit 2 is left to the caller."""
    if cutlass.const_expr(DP_CPT == 4):
        r0 = _select_f32(b0, vals[2], vals[0])
        r1 = _select_f32(b0, vals[3], vals[1])
        x0 = _dp_xor(_select_f32(b0, vals[0], vals[2]), 4)
        x1 = _dp_xor(_select_f32(b0, vals[1], vals[3]), 4)
        if cutlass.const_expr(is_max):
            r0 = cute.math.max(r0, x0, ftz=True)
            r1 = cute.math.max(r1, x1, ftz=True)
        else:
            r0 = r0 + x0
            r1 = r1 + x1
        keep = _select_f32(b1, r1, r0)
        x = _dp_xor(_select_f32(b1, r0, r1), 8)
        return cute.math.max(keep, x, ftz=True) if cutlass.const_expr(is_max) else keep + x
    else:
        keep = _select_f32(b0, vals[1], vals[0])
        x = _dp_xor(_select_f32(b0, vals[0], vals[1]), 4)
        if cutlass.const_expr(is_max):
            keep = cute.math.max(keep, x, ftz=True)
            return cute.math.max(keep, _dp_xor(keep, 8), ftz=True)
        keep = keep + x
        return keep + _dp_xor(keep, 8)


@cute.jit
def _dp_load(addr):
    """One S^T / O^T tile in the 16dp layout: the two 16x256b loads (lane offsets 0 and 16 of the warp's quadrant)."""
    a = nvvm.tcgen05_ld("16x256b", nvvm.make_tmem_ptr(addr, cutlass.Float32), num=DP_REPS)
    b = nvvm.tcgen05_ld("16x256b", nvvm.make_tmem_ptr(addr + cutlass.Int32(16 << 16), cutlass.Float32), num=DP_REPS)
    return a, b


@cute.jit
def _dp_vec(a, b):
    return cutlass.Vector.from_elements(
        tuple(cutlass.Float32(a[i]) for i in range(4 * DP_REPS)) + tuple(cutlass.Float32(b[i]) for i in range(4 * DP_REPS)), cutlass.Float32
    )


def _causal_last_key(q_tok, causal_diag):
    """The last key row token ``q_tok`` keeps under the causal / right bound, ``q_tok + causal_diag + WINDOW_RIGHT``. With a
    bottom-right diagonal and a right bound that sum can pass INT32_MAX on a cache near 2**31 keys; the band's last key then
    saturates at INT32_MAX (past every key) instead of wrapping and masking the whole row. Plain Python: traced inline into the
    caller."""
    if CFG.BOTTOM_RIGHT and CFG.WINDOW_RIGHT != 0:
        return cute.math.min(q_tok + causal_diag, cutlass.Int32(2**31 - 1 - CFG.WINDOW_RIGHT)) + cutlass.Int32(CFG.WINDOW_RIGHT)
    return q_tok + causal_diag + cutlass.Int32(CFG.WINDOW_RIGHT)


@cute.jit
def _mask_scores_dp(s_vec, kv_tile, key_base, q_abs, tok0, causal_diag, eff_seqlen_kv, mask_val):
    """One tile's raw scores in the 16dp layout with every key past a length, causal or window bound of its column's token at
    ``mask_val`` (the raw value the scale maps to -inf): ``key_base`` = 32 wq + kr, ``q_abs[c]`` the token of the thread's
    column c; a tile clear of every bound (uniform per CTA) is returned as is."""
    key_lo = kv_tile * cutlass.Int32(TILE_N)
    key_hi = key_lo + cutlass.Int32(TILE_N - 1)
    need_mask = key_lo < cutlass.Int32(0)  # False
    if cutlass.const_expr(CFG.MASK_FLAGS & MASK_PADDED):
        need_mask = need_mask | (key_hi >= eff_seqlen_kv)
    if cutlass.const_expr(CFG.MASK_FLAGS & MASK_CAUSAL):
        need_mask = need_mask | (key_hi > _causal_last_key(tok0, causal_diag))
    if cutlass.const_expr(CFG.MASK_FLAGS & MASK_SWA):
        need_mask = need_mask | (key_lo < (tok0 + cutlass.Int32(Q_BOX_TOKENS - 1) + causal_diag - cutlass.Int32(CFG.WINDOW_LEFT)))
    if need_mask:
        out = [None] * DP_VALS
        for h in cutlass.range_constexpr(2):
            for r in cutlass.range_constexpr(DP_REPS):
                for u in cutlass.range_constexpr(2):
                    key_abs = key_lo + key_base + cutlass.Int32(16 * h + 8 * u)
                    for e in cutlass.range_constexpr(2):
                        qa = q_abs[2 * r + e]
                        masked = None
                        if cutlass.const_expr(CFG.MASK_FLAGS & MASK_PADDED):
                            masked = key_abs >= eff_seqlen_kv
                        if cutlass.const_expr(CFG.MASK_FLAGS & MASK_CAUSAL):
                            term = key_abs > _causal_last_key(qa, causal_diag)
                            masked = term if masked is None else (masked | term)
                        if cutlass.const_expr(CFG.MASK_FLAGS & MASK_SWA):
                            term = key_abs < (qa + causal_diag - cutlass.Int32(CFG.WINDOW_LEFT))
                            masked = term if masked is None else (masked | term)
                        i = _dp_idx(h, r, u, e)
                        out[i] = _select_f32(masked, mask_val, cutlass.Float32(s_vec[i]))
        s_vec = cutlass.Vector.from_elements(tuple(out), cutlass.Float32)
    return s_vec


@cute.jit
def _select_f32(cond, a, b):
    return cutlass.Float32(arith.select(cond.ir_value(), a.ir_value(), b.ir_value()))


@cute.jit
def _max_key(x):
    """Order-preserving Int32 key of a non-NaN fp32 (the softmax maxima: finite or -inf): the bit pattern, with the
    magnitude bits inverted for a negative value, so signed-integer order is the float order (-inf -> 0x807FFFFF, the
    smallest key a column can hold, above INT32_MIN).  Its own inverse on the keys it produces (_key_max)."""
    b = x.bitcast(cutlass.Int32)
    return _select_i32(b < cutlass.Int32(0), b ^ cutlass.Int32(0x7FFFFFFF), b)


@cute.jit
def _key_max(k):
    """The fp32 a _max_key key encodes."""
    return _select_i32(k < cutlass.Int32(0), k ^ cutlass.Int32(0x7FFFFFFF), k).bitcast(cutlass.Float32)


@cute.jit
def _unit_bounds(seq_kv_lens_tensor, seq_q_lens_addr, batch_idx, split_idx, seqlen_q, seqlen_kv, tok0):
    """This unit's KV-tile range ``[lo, hi)`` plus the per-batch lengths.

    Every role computes it identically (pure function of the same inputs), so
    the barrier handshakes stay in lockstep.  The masks narrow the range the
    way the prefill tile does (compute_kv_loop_bounds over the unit's token
    span, which starts at ``tok0`` = the token unit's first Q token), the dense
    padded-Q trim collapses a dead batch to an empty range, and the split
    chunking mirrors _common_blackwell's _split_chunk.
    """
    eff_seqlen_kv = seqlen_kv
    if cutlass.const_expr(CFG.SEQ_KV_LENS_PRESENT == 1):
        eff_seqlen_kv = cutlass.Int32(cutlass.make_array_view(seq_kv_lens_tensor)[batch_idx])
    q_len_b = seqlen_q
    if cutlass.const_expr(CFG.SEQ_Q_LENS_PRESENT == 1):
        _sq_arr = cute.make_tensor(cute.make_ptr(cutlass.Int32, seq_q_lens_addr, cute.AddressSpace.gmem, assumed_align=4), cute.make_layout(1 << 24))
        q_len_b = cutlass.Int32(_sq_arr[batch_idx])
    eff_seqlen_q = seqlen_q
    if cutlass.const_expr(CFG.SEQ_Q_LENS_PRESENT == 1 and CFG.BOTTOM_RIGHT == 1):
        eff_seqlen_q = cute.math.max(cutlass.Int32(0), cute.math.min(q_len_b, seqlen_q))
    bounds = compute_kv_loop_bounds(
        tok0,
        eff_seqlen_q,
        eff_seqlen_kv,
        CFG.WINDOW_LEFT,
        CFG.MASK_FLAGS,
        TILE_N,
        Q_BOX_TOKENS,
        bottom_right=bool(CFG.BOTTOM_RIGHT),
        window_right=int(CFG.WINDOW_RIGHT),
    )
    left = bounds.left
    right = cute.math.max(bounds.right, left)
    if cutlass.const_expr(CFG.SEQ_Q_LENS_PRESENT == 1):
        right = _select_i32(q_len_b <= cutlass.Int32(0), left, right)
    n_tiles = right - left
    per = n_tiles // cutlass.Int32(SPLIT_KV)
    rem = n_tiles % cutlass.Int32(SPLIT_KV)
    lo = left + split_idx * per + cute.math.min(split_idx, rem)
    hi = lo + per + _select_i32(split_idx < rem, 1, 0)
    return lo, hi, eff_seqlen_kv, eff_seqlen_q, q_len_b


@cute.jit
def _paged_load_tile(
    smem_tile,
    tma,
    block_table_tensor,
    batch_idx,
    kv_head_idx,
    n_pages_b,
    first_page_b,
    kv_tile,
    mbar,
    box_rows: cutlass.Constexpr[int],
    n_boxes: cutlass.Constexpr[int],
    granu_elems: cutlass.Constexpr[int],
):
    """One paged K or V tile as ``n_boxes`` row boxes through the block table
    (same contract as prefill_d256_f16._paged_load_tile: boxes past the batch's
    live pages or before ``first_page_b`` take page -1 = TMA-OOB zeros, bytes still credited)."""
    bt = cutlass.make_array_view(block_table_tensor)
    last_live = cute.math.max(n_pages_b - cutlass.Int32(1), cutlass.Int32(0))
    for j in cutlass.range_constexpr(n_boxes):
        g = kv_tile * cutlass.Int32(TILE_N) + cutlass.Int32(j * box_rows)
        slot = g // cutlass.Int32(PAGE_SIZE)
        row_in_page = g % cutlass.Int32(PAGE_SIZE)
        page_live = cutlass.Int32(bt[batch_idx, cute.math.min(slot, last_live)])
        in_range = (slot >= first_page_b) & (slot < n_pages_b)
        page = _select_i32(in_range, page_live, cutlass.Int32(-1))
        tma_load_tile(
            smem_tile.shifted(j * box_rows * granu_elems),
            tma(cutlass.Int32(0), kv_head_idx, row_in_page, page),
            mbar,
            cta_group=1,
        )


@cute.jit
def _paged_chunk(block_table_tensor, batch_idx, n_pages_b, first_page_b, base_tile, chunk, lane):
    """This lane's page id for box ``lane % KV_BOXES`` of tile ``base_tile + chunk * PF_TILES + lane // KV_BOXES``
    (page -1 = TMA-OOB zeros, as in _paged_load_tile)."""
    bt = cutlass.make_array_view(block_table_tensor)
    last_live = cute.math.max(n_pages_b - cutlass.Int32(1), cutlass.Int32(0))
    tile = base_tile + chunk * cutlass.Int32(PF_TILES) + lane // cutlass.Int32(KV_BOXES)
    slot = paged_box_slot(tile, lane % cutlass.Int32(KV_BOXES), TILE_N, PAGE_SIZE)
    page_live = cutlass.Int32(bt[batch_idx, cute.math.min(slot, last_live)])
    return _select_i32((slot >= first_page_b) & (slot < n_pages_b), page_live, cutlass.Int32(-1))


@cute.jit
def _paged_issue(smem_tile, tma, kv_head_idx, kv_tile, pages, mbar):
    """One paged K or V tile from its boxes' page ids (``_paged_chunk`` values shuffled out of a chunk)."""
    for j in cutlass.range_constexpr(KV_BOXES):
        g = kv_tile * cutlass.Int32(TILE_N) + cutlass.Int32(j * KV_BOX_ROWS)
        tma_load_tile(
            smem_tile.shifted(j * KV_BOX_ROWS * GRANU_ELEMS), tma(cutlass.Int32(0), kv_head_idx, g % cutlass.Int32(PAGE_SIZE), pages[j]), mbar, cta_group=1
        )


@cute.jit
def _load_kv(smem_tile, tma, block_table_tensor, batch_idx, kv_head_idx, n_pages_b, first_page_b, kv_tile, mbar):
    """One K or V tile (TILE_N keys x TILE_K) into ``smem_tile``: dense TMA box or
    the paged block-table walk."""
    if cutlass.const_expr(PAGED_KV):
        _paged_load_tile(smem_tile, tma, block_table_tensor, batch_idx, kv_head_idx, n_pages_b, first_page_b, kv_tile, mbar, KV_BOX_ROWS, KV_BOXES, GRANU_ELEMS)
    else:
        tma_load_tile(smem_tile, tma(cutlass.Int32(0), kv_head_idx, kv_tile * cutlass.Int32(TILE_N), batch_idx), mbar, cta_group=1)


@cute.jit
def _kv_slot(seq):
    """Ring slot and full-barrier parity of the ``seq``-th load of the unit's K(0), K(1), then per pair j K(2j + 2),
    K(2j + 3), V(2j), V(2j + 1) sequence (loads past the last tile are skipped): K(t) is load 2t - 2 - t % 2 for t >= 2,
    V(t) is load min(2j + 4, n) + 2j + t % 2 for j = t // 2."""
    slot = seq % cutlass.Int32(STAGES)
    phase = (seq // cutlass.Int32(STAGES)) & cutlass.Int32(1)
    return slot, phase


@cute.jit
def _tmaldg_warp_group(
    tma_q_desc,
    tma_k_desc,
    tma_v_desc,
    sQ,
    sKV,
    bars,
    seq_kv_lens_tensor,
    seq_q_lens_addr,
    seqlen_q,
    seqlen_kv,
    head_idx,
    batch_idx,
    split_idx,
    tok0,
    block_table_tensor=None,
    block_table_v_tensor=None,
    paged_hnd: cutlass.Constexpr[bool] = False,
    use_pdl: cutlass.Constexpr[bool] = False,
):
    tma_q = GmemTileTma(tma_q_desc)
    if cutlass.const_expr(PAGED_KV and paged_hnd):
        # HND page pools: descriptor dims are (D, row, H_kv, page); every load
        # site keeps the (d, head, row, page) vocabulary, the swap lives here.
        _tk, _tv = GmemTileTma(tma_k_desc), GmemTileTma(tma_v_desc)
        tma_k = lambda d, h, r, p: _tk(d, r, h, p)  # noqa: E731
        tma_v = lambda d, h, r, p: _tv(d, r, h, p)  # noqa: E731
    else:
        tma_k = GmemTileTma(tma_k_desc)
        tma_v = GmemTileTma(tma_v_desc)

    if cutlass.const_expr(use_pdl):
        # Programmatic dependent launch: every global read of this role -- the lengths and the table (a serving stack's own
        # earlier kernels write them), the Q box (the slab a projection / norm-RoPE launch wrote), the K / V pages (the
        # write-through filled them) -- sits BELOW this wait; the descriptor prefetches above it are the prologue it overlaps.
        wait_on_dependent_grids()
        # The prologue is behind this CTA: release the dependent grid so it stages its own while the mainloop runs (its wait
        # still blocks on this grid's completion and memory flush, wherever this trigger sits).
        if cutlass.const_expr(PDL_RELEASE_CTAS > 0):
            grid_x, grid_y, grid_z = cute.arch.grid_dim()
            if grid_x * grid_y * grid_z <= cutlass.Int32(PDL_RELEASE_CTAS):
                launch_dependent_grids()

    lo, hi, eff_seqlen_kv, _eq, _ql = _unit_bounds(seq_kv_lens_tensor, seq_q_lens_addr, batch_idx, split_idx, seqlen_q, seqlen_kv, tok0)
    n_tiles = hi - lo
    q_head_base = head_idx * cutlass.Int32(HEADS_PER_TILE)
    kv_head_idx = head_idx if cutlass.const_expr(CFG.PACK_GQA) else head_idx // cutlass.Int32(CFG.QH_PER_KH)
    n_pages_b = cutlass.Int32(0)
    first_page_b = cutlass.Int32(0)
    if cutlass.const_expr(PAGED_KV):
        n_pages_b = _div_up(eff_seqlen_kv, PAGE_SIZE)
        first_page_b = swa_first_page(_eq, eff_seqlen_kv, CFG.WINDOW_LEFT, CFG.MASK_FLAGS, PAGE_SIZE, bool(CFG.BOTTOM_RIGHT))
    # Paged loads take their page ids from per-lane registers filled one PF_TILES chunk ahead (kc*/vc*: K's stream starts at
    # lo + 1, K(lo) being the prologue load), so no block-table latency sits between a ring slot freeing and its TMA issue.
    lane = cute.arch.lane_idx()
    kc0 = cutlass.Int32(0)
    kc1 = cutlass.Int32(0)
    vc0 = cutlass.Int32(0)
    vc1 = cutlass.Int32(0)
    k0c = cutlass.Int32(0)
    if cutlass.const_expr(PAGED_KV):
        # K(lo)'s page ids first (lanes 0 .. KV_BOXES - 1): the first K TMA waits on one table read, not on the chunks.
        k0c = _paged_chunk(block_table_tensor, batch_idx, n_pages_b, first_page_b, lo, cutlass.Int32(0), lane)
        kc0 = _paged_chunk(block_table_tensor, batch_idx, n_pages_b, first_page_b, lo + cutlass.Int32(1), cutlass.Int32(0), lane)
        vc0 = _paged_chunk(block_table_v_tensor, batch_idx, n_pages_b, first_page_b, lo, cutlass.Int32(0), lane)

    if n_tiles > cutlass.Int32(0):
        bars.mb_q_full.arrive(n_bytes=Q_TX_BYTES, pred=nvvm.elect_sync())
        tma_load_tile(sQ[0], tma_q(cutlass.Int32(0), q_head_base, tok0, batch_idx), bars.mb_q_full.smem_ptr, cta_group=1)

        # Ring order K(0), K(1), then per pair j: K(2j + 2), K(2j + 3), V(2j), V(2j + 1) -- the MMA warp's consumption order
        # (BMM1 of the next pair ahead of this pair's BMM2s), so no BMM2 queues behind a later K (see _kv_slot).
        kv_state = PipelineState.start(phase=1)
        bars.mb_kv_empty[kv_state.idx].wait(kv_state.phase)
        bars.mb_kv_full[kv_state.idx].arrive(n_bytes=KV_TX_BYTES, pred=nvvm.elect_sync())
        if cutlass.const_expr(PAGED_KV):
            pages_k0 = [cute.arch.shuffle_sync(k0c, cutlass.Int32(j)) for j in range(KV_BOXES)]
            _paged_issue(sKV[kv_state.idx], tma_k, kv_head_idx, lo, pages_k0, bars.mb_kv_full[kv_state.idx].smem_ptr)
        else:
            _load_kv(sKV[kv_state.idx], tma_k, block_table_tensor, batch_idx, kv_head_idx, n_pages_b, first_page_b, lo, bars.mb_kv_full[kv_state.idx].smem_ptr)
        kv_state = advance(kv_state, STAGES)
        if cutlass.const_expr(PAGED_KV):
            kc1 = _paged_chunk(block_table_tensor, batch_idx, n_pages_b, first_page_b, lo + cutlass.Int32(1), cutlass.Int32(1), lane)
            vc1 = _paged_chunk(block_table_v_tensor, batch_idx, n_pages_b, first_page_b, lo, cutlass.Int32(1), lane)
        # K(1): position 0 of K's chunked page stream (tiles lo + 1, lo + 2, ...).
        if n_tiles > cutlass.Int32(1):
            bars.mb_kv_empty[kv_state.idx].wait(kv_state.phase)
            bars.mb_kv_full[kv_state.idx].arrive(n_bytes=KV_TX_BYTES, pred=nvvm.elect_sync())
            if cutlass.const_expr(PAGED_KV):
                pages_k1 = [cute.arch.shuffle_sync(kc0, cutlass.Int32(j)) for j in range(KV_BOXES)]
                _paged_issue(sKV[kv_state.idx], tma_k, kv_head_idx, lo + cutlass.Int32(1), pages_k1, bars.mb_kv_full[kv_state.idx].smem_ptr)
            else:
                _load_kv(
                    sKV[kv_state.idx],
                    tma_k,
                    block_table_tensor,
                    batch_idx,
                    kv_head_idx,
                    n_pages_b,
                    first_page_b,
                    lo + cutlass.Int32(1),
                    bars.mb_kv_full[kv_state.idx].smem_ptr,
                )
            kv_state = advance(kv_state, STAGES)
        n_pairs = (n_tiles + cutlass.Int32(1)) // cutlass.Int32(2)
        for jp in cutlass.range(0, n_pairs, 1, unroll=1):
            # K(2jp + 2), K(2jp + 3): positions 2jp + 1 and 2jp + 2 of K's stream.
            for r in cutlass.range_constexpr(2):
                t = cutlass.Int32(2) * jp + cutlass.Int32(2 + r)
                if t < n_tiles:
                    bars.mb_kv_empty[kv_state.idx].wait(kv_state.phase)
                    bars.mb_kv_full[kv_state.idx].arrive(n_bytes=KV_TX_BYTES, pred=nvvm.elect_sync())
                    if cutlass.const_expr(PAGED_KV):
                        pos = t - cutlass.Int32(1)
                        if pos % cutlass.Int32(PF_TILES) == cutlass.Int32(0):
                            kc0 = kc1
                            kc1 = _paged_chunk(
                                block_table_tensor,
                                batch_idx,
                                n_pages_b,
                                first_page_b,
                                lo + cutlass.Int32(1),
                                pos // cutlass.Int32(PF_TILES) + cutlass.Int32(1),
                                lane,
                            )
                        src_lane = (pos % cutlass.Int32(PF_TILES)) * cutlass.Int32(KV_BOXES)
                        pages_k = [cute.arch.shuffle_sync(kc0, src_lane + cutlass.Int32(j)) for j in range(KV_BOXES)]
                        _paged_issue(sKV[kv_state.idx], tma_k, kv_head_idx, lo + t, pages_k, bars.mb_kv_full[kv_state.idx].smem_ptr)
                    else:
                        _load_kv(
                            sKV[kv_state.idx],
                            tma_k,
                            block_table_tensor,
                            batch_idx,
                            kv_head_idx,
                            n_pages_b,
                            first_page_b,
                            lo + t,
                            bars.mb_kv_full[kv_state.idx].smem_ptr,
                        )
                    kv_state = advance(kv_state, STAGES)
            # V(2jp), V(2jp + 1): positions 2jp and 2jp + 1 of V's stream (tiles lo, lo + 1, ...).
            for r in cutlass.range_constexpr(2):
                t = cutlass.Int32(2) * jp + cutlass.Int32(r)
                if t < n_tiles:
                    bars.mb_kv_empty[kv_state.idx].wait(kv_state.phase)
                    bars.mb_kv_full[kv_state.idx].arrive(n_bytes=KV_TX_BYTES, pred=nvvm.elect_sync())
                    if cutlass.const_expr(PAGED_KV):
                        if (t > cutlass.Int32(0)) & (t % cutlass.Int32(PF_TILES) == cutlass.Int32(0)):
                            vc0 = vc1
                            vc1 = _paged_chunk(
                                block_table_v_tensor, batch_idx, n_pages_b, first_page_b, lo, t // cutlass.Int32(PF_TILES) + cutlass.Int32(1), lane
                            )
                        src_lane = (t % cutlass.Int32(PF_TILES)) * cutlass.Int32(KV_BOXES)
                        pages_v = [cute.arch.shuffle_sync(vc0, src_lane + cutlass.Int32(j)) for j in range(KV_BOXES)]
                        _paged_issue(sKV[kv_state.idx], tma_v, kv_head_idx, lo + t, pages_v, bars.mb_kv_full[kv_state.idx].smem_ptr)
                    else:
                        _load_kv(
                            sKV[kv_state.idx],
                            tma_v,
                            block_table_v_tensor,
                            batch_idx,
                            kv_head_idx,
                            n_pages_b,
                            first_page_b,
                            lo + t,
                            bars.mb_kv_full[kv_state.idx].smem_ptr,
                        )
                    kv_state = advance(kv_state, STAGES)
        # Exit drain: the MMA warp frees each slot with an async tcgen05.commit on kv_empty and nothing above waits for the
        # last STAGES of them; wait here so none lands on this CTA's shared memory after it has exited.
        for _s in cutlass.range_constexpr(STAGES):
            bars.mb_kv_empty[kv_state.idx].wait(kv_state.phase)
            kv_state = advance(kv_state, STAGES)


@cute.jit
def _mma_warp_group(
    sQ,
    sK,
    sVt,
    sP,
    tmem_ptr_i32,
    bars,
    seq_kv_lens_tensor,
    seq_q_lens_addr,
    seqlen_q,
    seqlen_kv,
    batch_idx,
    split_idx,
    tok0,
    use_pdl: cutlass.Constexpr[bool] = False,
):
    tmem_alloc(tmem_ptr_i32, TMEM_COLS, CTA_GROUP_KIND)
    nvvm.barrier_cta_arrive(_BAR_TMEM, 32 * (SOFTMAX_WARPS + 1))

    tmem_raw = nvvm.make_tmem_ptr(tmem_ptr_i32.load(), cutlass.Int8)

    idesc_qk = prims.Tcgen05InstrDesc.build(
        c_dtype=cutlass.Float32,
        a_dtype=STORAGE_DTYPE,
        b_dtype=STORAGE_DTYPE,
        n_dim=N_Q,
        m_dim=TILE_N,
        k_dim=0,
        a_negate=int(PARAMS.negate_scores),
    )
    idesc_pv = prims.Tcgen05InstrDesc.build(
        c_dtype=cutlass.Float32,
        a_dtype=STORAGE_DTYPE,
        b_dtype=STORAGE_DTYPE,
        n_dim=N_Q,
        m_dim=128,
        a_major=1,
        b_major=0,
        k_dim=0,
    )
    # BMM1: S^T = K . Q^T -- K [128 keys x TILE_K] K-major, Q^T [N_Q x TILE_K] K-major.
    bmm1_desc = MmaDesc(
        M=TILE_N,
        N=N_Q,
        K=TILE_K,
        bpe_a=BPE,
        bpe_b=BPE,
        tile_k_hw=CFG.TILE_K_HW,
        btranspose=False,
        cta_group=1,
        idesc=idesc_qk,
        kind=MMA_KIND,
    )
    # BMM2: O^T = V^T . P^T per 128-column block of d -- V^T [128 d x 128 keys] MN-major (d contiguous),
    # P^T [N_Q x 128 keys] K-major (the 128 keys of one column contiguous).
    bmm2_desc = MmaDesc(
        M=128,
        N=N_Q,
        K=TILE_N,
        bpe_a=BPE,
        bpe_b=BPE,
        tile_k_hw=CFG.TILE_K_HW,
        atranspose=True,
        btranspose=False,
        cta_group=1,
        idesc=idesc_pv,
        kind=MMA_KIND,
    )

    if cutlass.const_expr(use_pdl):
        # PDL: the TMEM allocation and the descriptor builds above are this role's prologue; its first global read (the lengths) is below.
        wait_on_dependent_grids()
    lo, hi, _ek, _eq, _ql = _unit_bounds(seq_kv_lens_tensor, seq_q_lens_addr, batch_idx, split_idx, seqlen_q, seqlen_kv, tok0)
    n_tiles = hi - lo

    # Barrier bookkeeping is arithmetic in the tile index (no loop-carried
    # pipeline state inside a data-dependent branch):
    #   ring load seq (K(0), K(1), then K(2j + 2), K(2j + 3), V(2j), V(2j + 1) per pair, see _kv_slot): slot seq % STAGES,
    #   phase (seq // STAGES) & 1;
    #   S^T slot t % S_SLOTS: the softmax releases it once per tile that used it, so BMM1(t) waits completion
    #   #(t // S_SLOTS) of s_empty[t % S_SLOTS], i.e. parity ((t // S_SLOTS) - 1) & 1 -- which is 1 for the first use and
    #   passes a fresh barrier; p_full[j % 2] / bmm2_done[j % 2] of pair j: parity (j // 2) & 1.
    if n_tiles > cutlass.Int32(0):
        bars.mb_q_full.wait(cutlass.Int32(0))
        desc_Q = sQ[0].desc()

        # Prologue: BMM1 of the first pair (tiles 0 and 1).
        for r in cutlass.range_constexpr(2):
            if cutlass.Int32(r) < n_tiles:
                slot_k, phase_k = _kv_slot(_select_i32(cutlass.Int32(r) == cutlass.Int32(0), cutlass.Int32(0), cutlass.Int32(2 * r - 1)))
                bars.mb_kv_full[slot_k].wait(phase_k)
                bars.mb_s_empty[r].wait(cutlass.Int32(1))
                nvvm.tcgen05_fence(nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)
                mma_ss(bmm1_desc, sK[slot_k].desc(), desc_Q, tmem_raw.subview(cutlass.Int32(S_ACC_OFF[r])))
                elect_p = nvvm.elect_sync()
                bars.mb_s_full[r].arrive(cta_group=1, pred=elect_p)
                bars.mb_kv_empty[slot_k].arrive(cta_group=1, pred=elect_p)

        # Pair j: BMM1 of tiles 2j + 2 and 2j + 3 (the next pair's scores, while the softmax works on this pair), then BMM2 of
        # tiles 2j and 2j + 1 behind this pair's P^T, in the ring's load order; S^T slot t % 4 is freed once per use, p_full /
        # bmm2_done alternate per pair.
        n_pairs = (n_tiles + cutlass.Int32(1)) // cutlass.Int32(2)
        for j in cutlass.range(0, n_pairs, 1, unroll=1):
            for r in cutlass.range_constexpr(2):
                t_next = cutlass.Int32(2) * j + cutlass.Int32(2 + r)
                if t_next < n_tiles:
                    slot_k, phase_k = _kv_slot(cutlass.Int32(2) * t_next - cutlass.Int32(2 + r))
                    s_slot = t_next % cutlass.Int32(S_SLOTS)
                    phase_s_empty = ((t_next // cutlass.Int32(S_SLOTS)) - cutlass.Int32(1)) & cutlass.Int32(1)
                    bars.mb_kv_full[slot_k].wait(phase_k)
                    bars.mb_s_empty[s_slot].wait(phase_s_empty)
                    nvvm.tcgen05_fence(nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)
                    mma_ss(bmm1_desc, sK[slot_k].desc(), desc_Q, tmem_raw.subview(s_slot * cutlass.Int32(N_Q)))
                    elect_p1 = nvvm.elect_sync()
                    bars.mb_s_full[s_slot].arrive(cta_group=1, pred=elect_p1)
                    bars.mb_kv_empty[slot_k].arrive(cta_group=1, pred=elect_p1)

            q = j & cutlass.Int32(1)
            bars.mb_p_full[q].wait((j // cutlass.Int32(2)) & cutlass.Int32(1))
            for r in cutlass.range_constexpr(2):
                t = cutlass.Int32(2) * j + cutlass.Int32(r)
                if t < n_tiles:
                    seq_v = cute.math.min(cutlass.Int32(2) * j + cutlass.Int32(4), n_tiles) + cutlass.Int32(2) * j + cutlass.Int32(r)
                    slot_v, phase_v = _kv_slot(seq_v)
                    bars.mb_kv_full[slot_v].wait(phase_v)
                    nvvm.tcgen05_fence(nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)
                    desc_P = sP[t % cutlass.Int32(P_SLOTS)].desc()
                    accum = cutlass.Boolean(t > cutlass.Int32(0))
                    for blk in cutlass.range_constexpr(O_BLOCKS):
                        mma_ss(
                            bmm2_desc,
                            sVt[slot_v].shifted(blk * (128 // GRANU_ELEMS) * TILE_N * GRANU_ELEMS).desc(),
                            desc_P,
                            tmem_raw.subview(cutlass.Int32(O_OFF[blk])),
                            accumulate=accum,
                        )
                    elect_p2 = nvvm.elect_sync()
                    bars.mb_kv_empty[slot_v].arrive(cta_group=1, pred=elect_p2)
            elect_p3 = nvvm.elect_sync()
            bars.mb_bmm2_done[q].arrive(cta_group=1, pred=elect_p3)

    bars.mb_tmem_dealloc.wait(cutlass.Int32(0))
    tmem_dealloc(tmem_ptr_i32, TMEM_COLS, CTA_GROUP_KIND)


@cute.jit
def _warp_reduce_max(x):
    # One redux.sync per column. It keeps subnormal scores; maxima are finite or -inf, so only |s| < 2^-126 could
    # compare differently from a flush-to-zero max.
    return cutlass.Float32(cute.arch.warp_redux_sync(x, "fmax"))


@cute.jit
def _dsm_fold(
    dsm_o,
    dsm_lse,
    dsm_bar,
    final_o_tensor,
    final_lse_tensor,
    tidx,
    split_idx,
    batch_idx,
    tok0,
    head_idx,
    seqlen_q,
    G,
    rows_major: cutlass.Constexpr[bool],
    exit_arrive: cutlass.Constexpr[bool] = False,
):
    """The in-launch reduction's fold of this chunk's d slice: the lean group's reduction over the words every chunk sent
    (split_combine._lean_accumulate at the lean group _FOLD_G, operation for operation, split slots clamped as there), then the separate
    pass's half store and Stats. The slab holds [split][d][column] words, or [split][row][d] when ``rows_major`` (the 64-row
    body). With ``exit_arrive`` the CTA arrives on the cluster barrier once its slice has landed, or at once when it owns
    none; the caller waits on it before exiting."""
    ZERO = cutlass.Float32(0.0)
    ONE = cutlass.Float32(1.0)
    NEG_INF = cutlass.Float32(float("-inf"))
    D_V = cutlass.const_expr(final_o_tensor.shape[3])
    DSM_SLICE_V = _dsm_slice(D_V)
    QUADS = DSM_SLICE_V // 4
    n_own = cute.math.min(cute.math.max(cutlass.Int32(D_V) - split_idx * cutlass.Int32(DSM_SLICE_V), cutlass.Int32(0)), cutlass.Int32(DSM_SLICE_V))
    if cutlass.const_expr(exit_arrive):
        if n_own == cutlass.Int32(0):
            nvvm.barrier_cluster_arrive_relaxed_aligned()
    if n_own > cutlass.Int32(0):
        # The peers' st.async stores and bulk copies complete this barrier with cluster-scope release; a cluster-scope acquire
        # orders the reads.
        wait_cluster_acquire(dsm_bar.smem_ptr, cutlass.Int32(0))
        if cutlass.const_expr(exit_arrive):
            nvvm.barrier_cluster_arrive_relaxed_aligned()
        o_ptr = Pointer(dsm_o.data_ptr(), dtype=cutlass.Float32)
        l_ptr = Pointer(dsm_lse.data_ptr(), dtype=cutlass.Float32)
        if cutlass.const_expr(final_lse_tensor is not None):
            final_lse = cutlass.make_array_view(final_lse_tensor)
        neg_inf = NEG_INF
        for item in cutlass.range_constexpr((Q_BOX_ROWS * QUADS + SOFTMAX_LANES - 1) // SOFTMAX_LANES):
            flat = cutlass.Int32(item * SOFTMAX_LANES) + tidx
            row = flat // cutlass.Int32(QUADS)
            d0_loc = (flat % cutlass.Int32(QUADS)) * cutlass.Int32(4)
            fold_tok = tok0 + row // G
            fold_head = head_idx * G + row % G
            if (row < cutlass.Int32(Q_BOX_ROWS)) & (d0_loc < n_own) & (fold_tok < seqlen_q):
                lse_v = []
                o_v = []
                for sl in cutlass.range_constexpr(_FOLD_G):
                    s_eff = min(sl, SPLIT_KV - 1)
                    lse_v.append(cutlass.Float32((l_ptr + (cutlass.Int32(s_eff * DSM_COLS) + row)).load()))
                    if cutlass.const_expr(rows_major):
                        ob = (cutlass.Int32(s_eff * DSM_COLS) + row) * cutlass.Int32(DSM_SLICE_V) + d0_loc
                        o_v.append([cutlass.Float32((o_ptr + (ob + cutlass.Int32(k))).load()) for k in range(4)])
                    else:
                        ob = (cutlass.Int32(s_eff * DSM_SLICE_V) + d0_loc) * cutlass.Int32(DSM_COLS) + row
                        o_v.append([cutlass.Float32((o_ptr + (ob + cutlass.Int32(k * DSM_COLS))).load()) for k in range(4)])
                m = neg_inf
                for sl in cutlass.range_constexpr(_FOLD_G):
                    m = cute.math.max(m, lse_v[sl])
                all_dead = m == neg_inf
                m_safe = _select_f32(all_dead, ZERO, m)
                acc0 = ZERO
                acc1 = ZERO
                acc2 = ZERO
                acc3 = ZERO
                den = ZERO
                for sl in cutlass.range_constexpr(_FOLD_G):
                    lse_s = lse_v[sl]
                    v = o_v[sl]
                    live = (lse_s > neg_inf) & (cutlass.Int32(sl) < cutlass.Int32(SPLIT_KV))
                    e = cute.math.exp(lse_s - m_safe, fastmath=True)
                    w = _select_f32(live, e, ZERO)
                    live = w > ZERO
                    v0 = _select_f32(live, v[0], ZERO)
                    v1 = _select_f32(live, v[1], ZERO)
                    v2 = _select_f32(live, v[2], ZERO)
                    v3 = _select_f32(live, v[3], ZERO)
                    den = den + w
                    acc0 = acc0 + w * v0
                    acc1 = acc1 + w * v1
                    acc2 = acc2 + w * v2
                    acc3 = acc3 + w * v3
                inv_den = ONE / cute.math.max(den, cutlass.Float32(1e-30))
                inv_den = _select_f32(all_dead, ZERO, inv_den)
                d0 = split_idx * cutlass.Int32(DSM_SLICE_V) + d0_loc
                _store_half_quad(final_o_tensor, batch_idx, fold_tok, fold_head, d0, acc0 * inv_den, acc1 * inv_den, acc2 * inv_den, acc3 * inv_den)
                if cutlass.const_expr(final_lse_tensor is not None):
                    if d0 == cutlass.Int32(0):
                        final_lse[batch_idx, fold_head, fold_tok] = lean_fold_stats(all_dead, den, m_safe)


@cute.jit
def _softmax_warp_group(
    tmem_ptr_i32,
    bars,
    red_smem,
    mred_smem,
    sP_raw,
    o_tensor,
    lse_tensor: Optional[cute.Tensor],
    sinks_tensor,
    seq_kv_lens_tensor,
    seq_q_lens_addr,
    seqlen_q,
    seqlen_kv,
    n_batch,
    head_idx,
    batch_idx,
    split_idx,
    tok0,
    scale_log2: cutlass.Float32,
    descale_q_t: cute.Tensor,
    descale_k_t: cute.Tensor,
    descale_v_t: cute.Tensor,
    scale_o_t: Optional[cute.Tensor],
    amax_o_tensor: Optional[cute.Tensor],
    rz,
    use_pdl: cutlass.Constexpr[bool] = False,
    descale_s_t: Optional[cute.Tensor] = None,
    scale_s_t: Optional[cute.Tensor] = None,
    reduce_follows: cutlass.Constexpr[bool] = False,
    dsm_o=None,
    dsm_lse=None,
    dsm_bar=None,
    final_o_tensor: Optional[cute.Tensor] = None,
    final_lse_tensor: Optional[cute.Tensor] = None,
):
    nvvm.barrier_cta_sync(barrier_id=_BAR_TMEM, thread_count=32 * (SOFTMAX_WARPS + 1))
    tidx = cute.arch.thread_idx()[0]
    sm_warp = tidx // cutlass.Int32(32)  # 0 .. SOFTMAX_WARPS - 1
    if cutlass.const_expr(COL_GROUPS == 1):
        lane = tidx  # key row of S^T / P^T, d row of O^T
        col0 = cutlass.Int32(0)
    else:
        lane = tidx % cutlass.Int32(128)
        # Column group (warp-uniform): the first S^T / O^T column this thread owns.
        col0 = cute.arch.make_warp_uniform(tidx // cutlass.Int32(128)) * cutlass.Int32(COLS)
    G = cutlass.Int32(HEADS_PER_TILE)
    tmem_base = tmem_ptr_i32.load()

    if cutlass.const_expr(use_pdl):
        # PDL: the TMEM handshake above is this role's prologue; its first global read (the lengths) is below.
        wait_on_dependent_grids()
    scale_log2 = scale_log2 * cutlass.Float32(cutlass.make_array_view(descale_q_t)[0]) * cutlass.Float32(cutlass.make_array_view(descale_k_t)[0])
    value_scale = cutlass.Float32(cutlass.make_array_view(descale_v_t)[0]) * _s_gain(scale_s_t, descale_s_t) * cutlass.Float32(2.0**-P_CAST_LOG2_SCALE)
    output_scale = cutlass.Float32(1.0)
    if cutlass.const_expr(scale_o_t is not None):
        output_scale = cutlass.Float32(cutlass.make_array_view(scale_o_t)[0])
    amax_local = cutlass.Float32(0.0)
    lo, hi, eff_seqlen_kv, eff_seqlen_q, q_len_b = _unit_bounds(seq_kv_lens_tensor, seq_q_lens_addr, batch_idx, split_idx, seqlen_q, seqlen_kv, tok0)
    n_tiles = hi - lo
    causal_diag = cutlass.Int32(0)
    if cutlass.const_expr(CFG.BOTTOM_RIGHT):
        causal_diag = eff_seqlen_kv - eff_seqlen_q

    NEG_INF = cutlass.Float32(float("-inf"))
    ZERO = cutlass.Float32(0.0)
    ONE = cutlass.Float32(1.0)
    # 16dp layout: this lane's TMEM quadrant, its key row kr and column pair qd (see DP_REPS).
    wl = tidx % cutlass.Int32(32)
    wq = sm_warp % cutlass.Int32(4)
    qd = wl % cutlass.Int32(4)
    kr = wl // cutlass.Int32(4)
    b0i = kr & cutlass.Int32(1)
    b1i = (kr // cutlass.Int32(2)) & cutlass.Int32(1)
    b0 = b0i != cutlass.Int32(0)
    b1 = b1i != cutlass.Int32(0)
    lane_row = (wq * cutlass.Int32(32)) << cutlass.Int32(16)
    key_base = wq * cutlass.Int32(32) + kr
    # The group column (0 .. COLS - 1) each of this thread's DP_CPT columns is, and its Q token.
    my_col = [cutlass.Int32(8 * (c // 2) + (c % 2)) + cutlass.Int32(2) * qd for c in range(DP_CPT)]
    q_abs = [tok0 + (col0 + my_col[c]) // G for c in range(DP_CPT)]
    # Running column state for the thread's DP_CPT columns: max of sign * s on raw scores (-inf = no live key yet; scaled to the
    # log2 domain once, after the loop), this lane's partial sum (folded over the group once, at the end).
    m_vec = cutlass.Vector.from_elements(tuple(NEG_INF for _ in range(DP_CPT)), cutlass.Float32)
    # The column max runs on raw scores: a negative Q / K descale makes the scaled maximum the raw minimum, so the exchange
    # takes max(sign * s) and the running max scales it by |scale_log2|; a masked or absent key holds the raw value the scale
    # maps to -inf. A zero scale (a zero Q or K descale) becomes ZERO_SCALE_STAND_IN, so a masked key stays -inf.
    scale_log2 = _select_f32(scale_log2 == ZERO, cutlass.Float32(ZERO_SCALE_STAND_IN), scale_log2)
    neg_scale = scale_log2 < ZERO
    scale_abs = _select_f32(neg_scale, -scale_log2, scale_log2)
    mask_val = _select_f32(neg_scale, -NEG_INF, NEG_INF)
    l_vec = cutlass.Vector.from_elements(tuple(ZERO for _ in range(DP_CPT)), cutlass.Float32)

    red_ptr = Pointer(red_smem.data_ptr(), dtype=cutlass.Float32)
    mred_ptr = Pointer(mred_smem.data_ptr(), dtype=cutlass.Int32)
    grp = col0 // cutlass.Int32(COLS)
    # The column this lane publishes into its group's max slot after the butterfly (lanes kr and kr ^ 4 publish the same one:
    # a duplicate max is idempotent), and the group's first warp, which re-arms the slot two pairs ahead (one word per lane).
    if cutlass.const_expr(DP_CPT == 4):
        pub_col = cutlass.Int32(8) * b0i + cutlass.Int32(2) * qd + b1i
    else:
        pub_col = cutlass.Int32(2) * qd + b0i
    key_col = wl % cutlass.Int32(COLS)
    group_lead = wq == cutlass.Int32(0)
    bar_max = cutlass.Int32(_BAR_MAX) + grp
    # stmatrix.m16n8.x(2 DP_REPS).trans: lane l names row l % 8 of matrix m = l // 8 = (h, r) -- the P^T row of column
    # col0 + 8 r + l % 8, keys 32 wq + 16 h .. + 15: the 16-byte chunk 2 wq + h of that 128-byte row, 128B-swizzled.
    st_m = (wl // cutlass.Int32(8)) % cutlass.Int32(2 * DP_REPS)
    st_i = wl % cutlass.Int32(8)
    st_c = col0 + cutlass.Int32(8) * (st_m % cutlass.Int32(DP_REPS)) + st_i
    st_chunk = (cutlass.Int32(2) * wq + st_m // cutlass.Int32(DP_REPS)) ^ st_i
    p_lane_words = st_c * cutlass.Int32(P_ROW_BYTES // 4) + st_chunk * cutlass.Int32(4)

    n_pairs = (n_tiles + cutlass.Int32(1)) // cutlass.Int32(2)
    for j in cutlass.range(0, n_pairs, 1, unroll=1):
        q = j & cutlass.Int32(1)
        t0 = cutlass.Int32(2) * j
        has1 = t0 + cutlass.Int32(1) < n_tiles
        # S^T of tiles 2j and 2j + 1 (slots t % 4, the same use count); past the unit's last tile the second half is masked.
        slot0 = t0 % cutlass.Int32(S_SLOTS)
        phase_s = (t0 // cutlass.Int32(S_SLOTS)) & cutlass.Int32(1)
        bars.mb_s_full[slot0].wait(phase_s)
        nvvm.tcgen05_fence(nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)
        sa0, sb0 = _dp_load(tmem_base + slot0 * cutlass.Int32(N_Q) + col0 + lane_row)
        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
        nvvm.tcgen05_fence(nvvm.Tcgen05Fence.BEFORE_THREAD_SYNC)
        consume_then_arrive(bars.mb_s_empty[slot0], (sa0, sb0), rz)
        s_vec0 = _dp_vec(sa0, sb0)
        s_vec1 = cutlass.Vector.from_elements(tuple(mask_val for _ in range(DP_VALS)), cutlass.Float32)
        if has1:
            slot1 = slot0 + cutlass.Int32(1)
            bars.mb_s_full[slot1].wait(phase_s)
            nvvm.tcgen05_fence(nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)
            sa1, sb1 = _dp_load(tmem_base + slot1 * cutlass.Int32(N_Q) + col0 + lane_row)
            nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
            nvvm.tcgen05_fence(nvvm.Tcgen05Fence.BEFORE_THREAD_SYNC)
            consume_then_arrive(bars.mb_s_empty[slot1], (sa1, sb1), rz)
            s_vec1 = _dp_vec(sa1, sb1)
            if cutlass.const_expr(CFG.MASK_FLAGS != 0):
                s_vec1 = _mask_scores_dp(s_vec1, lo + t0 + cutlass.Int32(1), key_base, q_abs, tok0, causal_diag, eff_seqlen_kv, mask_val)
        if cutlass.const_expr(CFG.MASK_FLAGS != 0):
            s_vec0 = _mask_scores_dp(s_vec0, lo + t0, key_base, q_abs, tok0, causal_diag, eff_seqlen_kv, mask_val)
        s_cols0 = [cutlass.Float32(s_vec0[i]) for i in range(DP_VALS)]
        s_cols1 = [cutlass.Float32(s_vec1[i]) for i in range(DP_VALS)]

        # Column max over the pair's 256 keys: this thread's eight keys per column in registers, the butterfly over the
        # warp's key rows, then the group's four warps (and lanes kr, kr ^ 4) meet in the pair's slot (red.shared.max on
        # order-preserving keys); the slot rotates per pair, re-armed two pairs ahead.
        mbase = ((j % cutlass.Int32(MAX_RED_SLOTS)) * cutlass.Int32(COL_GROUPS) + grp) * cutlass.Int32(COLS)
        own_max = []
        for c in cutlass.range_constexpr(DP_CPT):
            r = c // 2
            e = c % 2
            vals = [s_cols0[_dp_idx(h, r, u, e)] for h in range(2) for u in range(2)] + [s_cols1[_dp_idx(h, r, u, e)] for h in range(2) for u in range(2)]
            own_max.append(vals)
        lane_max = ZERO
        if neg_scale:
            col_max = []
            for c in cutlass.range_constexpr(DP_CPT):
                x = cute.math.max(-own_max[c][0], -own_max[c][1], ftz=True)
                for k in cutlass.range_constexpr(2, 8):
                    x = cute.math.max(x, -own_max[c][k], ftz=True)
                col_max.append(x)
            lane_max = _dp_fold(col_max, b0, b1, True)
        else:
            col_max = []
            for c in cutlass.range_constexpr(DP_CPT):
                x = cute.math.max(own_max[c][0], own_max[c][1], ftz=True)
                for k in cutlass.range_constexpr(2, 8):
                    x = cute.math.max(x, own_max[c][k], ftz=True)
                col_max.append(x)
            lane_max = _dp_fold(col_max, b0, b1, True)
        nvvm.inline_ptx("red.shared.max.s32 [{$r0}], {$r1};", read_only_args=[mred_smem.subview(mbase + pub_col), _max_key(lane_max)])
        nvvm.barrier_cta_sync(barrier_id=bar_max, thread_count=128)
        tile_max = []
        for c in cutlass.range_constexpr(DP_CPT):
            tile_max.append(_key_max(cutlass.Int32((mred_ptr + (mbase + my_col[c])).load())))
        if group_lead:
            rbase = (((j + cutlass.Int32(2)) % cutlass.Int32(MAX_RED_SLOTS)) * cutlass.Int32(COL_GROUPS) + grp) * cutlass.Int32(COLS)
            (mred_ptr + (rbase + key_col)).store(cutlass.Int32(INT32_MIN))

        # Online update per column, once per pair: the running max on raw scores, the rescale and the exponents with the max
        # subtracted before scaling -- (s - sign * m) * scale_log2 + c, c the P cast scale -- so the argument at the max is c
        # exactly whatever the logits' magnitude.
        P_C = cutlass.Float32(float(P_CAST_LOG2_SCALE) if cutlass.const_expr(FP8) else 0.0)
        m_new = []
        alpha = []
        bias = []
        all_one = None
        for c in cutlass.range_constexpr(DP_CPT):
            m_old_c = cutlass.Float32(m_vec[c])
            m_new_c = cute.math.max(m_old_c, tile_max[c], ftz=True)
            mr_old = row_max_for_exp2(m_old_c)
            mr_new = row_max_for_exp2(m_new_c)
            alpha_c = cute.math.exp2(cute.math.min((mr_old - mr_new) * scale_abs, ZERO), fastmath=True)
            m_new.append(m_new_c)
            alpha.append(alpha_c)
            bias.append(_select_f32(neg_scale, mr_new, -mr_new))
            is_one = alpha_c == ONE
            all_one = is_one if all_one is None else (all_one & is_one)
        m_vec = cutlass.Vector.from_elements(tuple(m_new), cutlass.Float32)
        # P^T -> SMEM slots t % 4 by stmatrix (K-major rows); a pass without a second tile (an odd unit's last) runs the first alone.
        p_cols0 = []
        for i in cutlass.range_constexpr(0, DP_VALS, 2):
            r = (i % (4 * DP_REPS)) // 4
            d0, d1 = fadd2(s_cols0[i], s_cols0[i + 1], bias[2 * r], bias[2 * r + 1])
            a0, a1 = ffma2(d0, d1, scale_log2, scale_log2, P_C, P_C)
            p_cols0.append(cute.math.exp2(a0, fastmath=True))
            p_cols0.append(cute.math.exp2(a1, fastmath=True))
        l_new = []
        for r in cutlass.range_constexpr(DP_REPS):
            la, lb = ffma2(
                cutlass.Float32(l_vec[2 * r]),
                cutlass.Float32(l_vec[2 * r + 1]),
                alpha[2 * r],
                alpha[2 * r + 1],
                p_cols0[_dp_idx(0, r, 0, 0)],
                p_cols0[_dp_idx(0, r, 0, 1)],
            )
            for h, u in ((0, 1), (1, 0), (1, 1)):
                la, lb = fadd2(la, lb, p_cols0[_dp_idx(h, r, u, 0)], p_cols0[_dp_idx(h, r, u, 1)])
            l_new.append(la)
            l_new.append(lb)
        l_vec = cutlass.Vector.from_elements(tuple(l_new), cutlass.Float32)
        words0 = [_fp8_word(p_cols0[4 * m], p_cols0[4 * m + 1], p_cols0[4 * m + 2], p_cols0[4 * m + 3]) for m in range(2 * DP_REPS)]
        nvvm.stmatrix(
            Pointer(sP_raw.subview((t0 % cutlass.Int32(P_SLOTS)) * cutlass.Int32(pBufferWords) + p_lane_words).data_ptr(), dtype=cutlass.Int32),
            words0,
            nvvm.MMALayout.COL,
            shape=nvvm.StoreShape.M16N8,
        )
        if has1:
            p_cols1 = []
            for i in cutlass.range_constexpr(0, DP_VALS, 2):
                r = (i % (4 * DP_REPS)) // 4
                d0, d1 = fadd2(s_cols1[i], s_cols1[i + 1], bias[2 * r], bias[2 * r + 1])
                b0_, b1_ = ffma2(d0, d1, scale_log2, scale_log2, P_C, P_C)
                p_cols1.append(cute.math.exp2(b0_, fastmath=True))
                p_cols1.append(cute.math.exp2(b1_, fastmath=True))
            l_new1 = []
            for r in cutlass.range_constexpr(DP_REPS):
                la = cutlass.Float32(l_vec[2 * r])
                lb = cutlass.Float32(l_vec[2 * r + 1])
                for h, u in ((0, 0), (0, 1), (1, 0), (1, 1)):
                    la, lb = fadd2(la, lb, p_cols1[_dp_idx(h, r, u, 0)], p_cols1[_dp_idx(h, r, u, 1)])
                l_new1.append(la)
                l_new1.append(lb)
            l_vec = cutlass.Vector.from_elements(tuple(l_new1), cutlass.Float32)
            words1 = [_fp8_word(p_cols1[4 * m], p_cols1[4 * m + 1], p_cols1[4 * m + 2], p_cols1[4 * m + 3]) for m in range(2 * DP_REPS)]
            nvvm.stmatrix(
                Pointer(
                    sP_raw.subview(((t0 + cutlass.Int32(1)) % cutlass.Int32(P_SLOTS)) * cutlass.Int32(pBufferWords) + p_lane_words).data_ptr(),
                    dtype=cutlass.Int32,
                ),
                words1,
                nvvm.MMALayout.COL,
                shape=nvvm.StoreShape.M16N8,
            )
        nvvm.fence_proxy("async.shared", space="cta")

        # O^T after the previous pair's BMM2s; rescale this thread's columns by alpha before this pair accumulates (a warp whose
        # lanes all keep their maxima skips it).
        if j > cutlass.Int32(0):
            j_prev = j - cutlass.Int32(1)
            bars.mb_bmm2_done[j_prev & cutlass.Int32(1)].wait((j_prev // cutlass.Int32(2)) & cutlass.Int32(1))
            nvvm.tcgen05_fence(nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)
            if cute.arch.vote_ballot_sync(~all_one) != cutlass.Int32(0):
                for blk in cutlass.range_constexpr(O_BLOCKS):
                    o_addr = tmem_base + cutlass.Int32(O_OFF[blk]) + col0 + lane_row
                    oa, ob = _dp_load(o_addr)
                    nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
                    sa = cutlass.Vector.from_elements(
                        tuple(cutlass.Float32(oa[i]) * alpha[2 * (i // 4) + (i % 2)] for i in range(4 * DP_REPS)), cutlass.Float32
                    )
                    sb = cutlass.Vector.from_elements(
                        tuple(cutlass.Float32(ob[i]) * alpha[2 * (i // 4) + (i % 2)] for i in range(4 * DP_REPS)), cutlass.Float32
                    )
                    nvvm.tcgen05_st("16x256b", nvvm.make_tmem_ptr(o_addr, cutlass.Float32), sa)
                    nvvm.tcgen05_st("16x256b", nvvm.make_tmem_ptr(o_addr + cutlass.Int32(16 << 16), cutlass.Float32), sb)
                nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
        nvvm.tcgen05_fence(nvvm.Tcgen05Fence.BEFORE_THREAD_SYNC)
        bars.mb_p_full[q].arrive()

    # The epilogue and the split partials carry the max in the scaled log2 domain.
    m_vec = cutlass.Vector.from_elements(tuple(cutlass.Float32(m_vec[c]) * scale_abs for c in range(DP_CPT)), cutlass.Float32)
    if cutlass.const_expr(FP8):
        # The sums ran in the cast scale's unit (2^P_CAST_LOG2_SCALE per probability); back to probabilities, exactly.
        l_vec = cutlass.Vector.from_elements(
            tuple(cutlass.Float32(l_vec[c]) * cutlass.Float32(2.0**-P_CAST_LOG2_SCALE) for c in range(DP_CPT)), cutlass.Float32
        )

    # --- epilogue -----------------------------------------------------------
    if n_tiles > cutlass.Int32(0):
        # The last BMM2 must land before O^T is read.
        j_last = (n_tiles - cutlass.Int32(1)) // cutlass.Int32(2)
        bars.mb_bmm2_done[j_last & cutlass.Int32(1)].wait((j_last // cutlass.Int32(2)) & cutlass.Int32(1))
        nvvm.tcgen05_fence(nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)
    if cutlass.const_expr(reduce_follows and DSM_ON_RING):
        # Every MMA has read its K/V and P operands: peers may now write this CTA's reduce slab on the K/V ring.
        nvvm.barrier_cluster_arrive_aligned()

    # Column sums over the 128 lanes (once per unit): the butterfly leaves each lane one column's warp sum ([warp][COLS]); the
    # running maxima of the group's columns come from its first warp's lanes kr == 0 ([group][COLS] after the sums).
    l_lane = _dp_fold([cutlass.Float32(l_vec[c]) for c in range(DP_CPT)], b0, b1, False)
    l_lane = l_lane + _dp_xor(l_lane, 16)
    red_epi = sm_warp * cutlass.Int32(COLS)
    if cutlass.const_expr(DP_CPT == 4):
        if kr < cutlass.Int32(4):
            (red_ptr + (red_epi + pub_col)).store(l_lane)
    else:
        if kr < cutlass.Int32(2):
            (red_ptr + (red_epi + pub_col)).store(l_lane)
    if group_lead & (kr == cutlass.Int32(0)):
        for c in cutlass.range_constexpr(DP_CPT):
            (red_ptr + (cutlass.Int32(RED_L_WORDS) + grp * cutlass.Int32(COLS) + my_col[c])).store(cutlass.Float32(m_vec[c]))
    nvvm.barrier_cta_sync(barrier_id=_BAR_SOFTMAX, thread_count=SOFTMAX_LANES)
    m_vec = cutlass.Vector.from_elements(
        tuple(cutlass.Float32((red_ptr + (cutlass.Int32(RED_L_WORDS + c) + grp * cutlass.Int32(COLS))).load()) for c in range(COLS)), cutlass.Float32
    )
    red_epi_read = (sm_warp - (sm_warp % cutlass.Int32(4))) * cutlass.Int32(COLS)

    LN2_F = cutlass.Float32(LN2)
    TINY = cutlass.Float32(1e-30)
    # Under a KV split the fold moves to the combine pass (split_combine), which adds the sink column exactly once; the partials stay sink-free.
    if cutlass.const_expr(CFG.HAS_SINK and SPLIT_KV == 1):
        sinks_arr = cutlass.make_array_view(sinks_tensor)
    # Split partials stack split-major on the workspace batch axis (b + s*B).
    o_batch = batch_idx + split_idx * n_batch
    # O[q, d] = O^T[d, q] / l[q]: this lane is d (and d + 128); the store
    # writes the graph's actual d_v columns only (the tile is an envelope).
    oo = cutlass.make_array_view(o_tensor)
    D_V = cutlass.const_expr(o_tensor.shape[3])
    # The epilogue reads O^T back and stores it in two halves of the columns, which keeps the per-column lists and the readback
    # within the register budget. Each thread stores at most one LSE: key lane c < COLS owns column c's.
    O_HALF = COLS // 2
    dsm_part = []
    # Lane c of every warp derives column c's facts once (4-warp sum, LSE, inverse sum, dead bit); the warp reads them back by
    # shuffle and ballot.
    wl = tidx % cutlass.Int32(32)
    c_own = _select_i32(wl < cutlass.Int32(COLS), wl, cutlass.Int32(0))
    l_c = ZERO
    for w in cutlass.range_constexpr(4):
        l_c = l_c + cutlass.Float32((red_ptr + (red_epi_read + cutlass.Int32(w * COLS) + c_own)).load())
    m_c = cutlass.Float32(m_vec[0])
    for j in cutlass.range_constexpr(1, COLS):
        m_c = _select_f32(c_own == cutlass.Int32(j), cutlass.Float32(m_vec[j]), m_c)
    jg_c = col0 + c_own  # the packed Q row this column is
    tok_c = tok0 + jg_c // G
    dead_c = l_c <= ZERO
    if cutlass.const_expr(CFG.HAS_SINK and SPLIT_KV == 1):
        # The sink folds against the row's ACTUAL max (what the prefill tile does with its published max), -inf on a keyless
        # row: new_max is then the sink logit itself, scale = exp(-inf) = 0 and new_sum = 1, so LSE is the sink logit exactly
        # and O := 0 through inv = 0. The 0-substitute of row_max_for_exp2 is for exp2 arguments only: anchoring the fold on
        # it charged a phantom logit 0 against the sink, and a finite sink far below it (-100) underflowed exp() to 0.
        m_fold = m_c * LN2_F
        sink_logit = cutlass.Float32(sinks_arr[head_idx * G + (jg_c % G)])
        new_max = cute.math.max(m_fold, sink_logit)
        scale = cute.math.exp(m_fold - new_max, fastmath=True)
        new_sum = l_c * scale + cute.math.exp(sink_logit - new_max, fastmath=True)
        lse_c = new_max + cute.math.log(new_sum, fastmath=True)
        inv_c = scale / new_sum
        # Infinite sinks have no finite exponential origin: +inf owns all mass, and -inf leaves a keyless row dead.
        sink_owns = sink_logit == -NEG_INF
        sink_off = dead_c & (sink_logit == NEG_INF)
        lse_c = _select_f32(sink_owns, -NEG_INF, _select_f32(sink_off, NEG_INF, lse_c))
        inv_c = _select_f32(sink_owns | sink_off, ZERO, inv_c)
    else:
        m_nat_c = row_max_for_exp2(m_c) * LN2_F
        lse_c = m_nat_c + cute.math.log(cute.math.max(l_c, TINY), fastmath=True)
        inv_c = ONE / cute.math.max(l_c, TINY)
        lse_c = _select_f32(dead_c, NEG_INF, lse_c)
        inv_c = _select_f32(dead_c, ZERO, inv_c)
    live_c = tok_c < seqlen_q
    if cutlass.const_expr(Q_BOX_ROWS < N_Q):
        # The zero-filled tail rows past the Q box (a head group that does not divide N_Q) decode to the NEXT unit's first token
        # (jg // G == Q_BOX_TOKENS), a live token whenever another unit follows: they are never stored -- without this guard a
        # non-last unit's tail overwrote the next unit's first token (a CTA-order race).
        live_c = live_c & (jg_c < cutlass.Int32(Q_BOX_ROWS))
    if cutlass.const_expr(CFG.SEQ_Q_LENS_PRESENT):
        # Dense padded-Q trim: rows past seq_len_q[b] write O := 0 / LSE := -inf, applied AFTER the sink fold (a trimmed row is
        # dead even with a sink).
        row_trim_c = tok_c >= q_len_b
        lse_c = _select_f32(row_trim_c, NEG_INF, lse_c)
        inv_c = _select_f32(row_trim_c, ZERO, inv_c)
        dead_c = dead_c | row_trim_c
    # Direct template callers share the natural-log partial contract with the adapter; only final Stats can use base 2 (SDPA
    # Rule S4).
    if cutlass.const_expr(CFG.STATS_LOG2 and SPLIT_KV == 1):
        lse_c = lse_c * cutlass.Float32(LOG2E)
    inv_c = inv_c * value_scale
    dead_bits = cute.arch.vote_ballot_sync(dead_c)
    # Key lane c < COLS is lane c of its group's first warp: it owns column c's LSE.
    my_lse = lse_c
    my_lse_live = (lane < cutlass.Int32(COLS)) & live_c
    for h in cutlass.range_constexpr(2):
        inv_cols = []
        dead_cols = []
        live_cols = []
        for jj in cutlass.range_constexpr(O_HALF):
            j = h * O_HALF + jj
            jg = col0 + cutlass.Int32(j)
            live_j = tok0 + jg // G < seqlen_q
            if cutlass.const_expr(Q_BOX_ROWS < N_Q):
                live_j = live_j & (jg < cutlass.Int32(Q_BOX_ROWS))
            inv_cols.append(cute.arch.shuffle_sync(inv_c, cutlass.Int32(j)))
            dead_cols.append(((dead_bits >> cutlass.Int32(j)) & cutlass.Int32(1)) != cutlass.Int32(0))
            live_cols.append(live_j)
        for blk in cutlass.range_constexpr(O_BLOCKS):
            if cutlass.const_expr(blk * 128 < D_V):
                d_idx = lane + cutlass.Int32(blk * 128)
                o_vals = cutlass.Vector.from_elements(tuple(ZERO for _ in range(O_HALF)), cutlass.Float32)
                o_loaded = n_tiles > cutlass.Int32(0)
                if cutlass.const_expr(reduce_follows):
                    # The in-launch reduction runs behind this role's tensor-memory release: load only where this thread stores,
                    # warp-uniformly (cluster_combine_supported keeps d_v a multiple of 32).
                    o_loaded = o_loaded & (d_idx < cutlass.Int32(D_V))
                if o_loaded:
                    # Empty range: O^T TMEM was never written, so the load is skipped
                    # rather than multiplied by 0 (NaN * 0 is NaN).
                    o_vals = nvvm.tcgen05_ld(
                        "32x32b", nvvm.make_tmem_ptr(tmem_base + cutlass.Int32(O_OFF[blk] + h * O_HALF) + col0, cutlass.Float32), num=O_HALF
                    )
                    nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
                if cutlass.const_expr(reduce_follows):
                    # The partial this lane's d contributes to each column, exactly the word the separate pass's slab holds.
                    for jj in cutlass.range_constexpr(O_HALF):
                        val = _select_f32(dead_cols[jj], ZERO, cutlass.Float32(o_vals[jj]) * inv_cols[jj])
                        dsm_part.append((val * output_scale).to(o_tensor.element_type))
                else:
                    if d_idx < cutlass.Int32(D_V):
                        for jj in cutlass.range_constexpr(O_HALF):
                            jg = col0 + cutlass.Int32(h * O_HALF + jj)
                            val = _select_f32(dead_cols[jj], ZERO, cutlass.Float32(o_vals[jj]) * inv_cols[jj])
                            if live_cols[jj]:
                                if cutlass.const_expr(SPLIT_KV == 1 and amax_o_tensor is not None):
                                    amax_local = cute.math.max(amax_local, cute.math.abs(val))
                                # Array slices accumulate offsets at the coordinate width.
                                # Preserve runtime strides and batch products beyond 32 bits.
                                o_row = oo[cutlass.Int64(o_batch), cutlass.Int64(tok0 + jg // G), cutlass.Int64(head_idx * G + (jg % G)), :]
                                o_row[d_idx] = (val * output_scale).to(o_tensor.element_type)

    if cutlass.const_expr(reduce_follows):
        # Every peer is past its main loop (its slab on the K/V ring is free) and its mbarrier is initialized.
        nvvm.barrier_cluster_wait_aligned()
        DSM_SLICE_V = _dsm_slice(D_V)
        DSM_OWNERS = (D_V + DSM_SLICE_V - 1) // DSM_SLICE_V
        # dsm_part holds, per half of the columns, the O_HALF words of each O^T block that starts below D_V (the epilogue's order).
        O_SENT_BLOCKS = min(O_BLOCKS, (D_V + 127) // 128)
        for blk in cutlass.range_constexpr(O_SENT_BLOCKS):
            d_idx = lane if cutlass.const_expr(blk == 0) else lane + cutlass.Int32(blk * 128)
            if d_idx < cutlass.Int32(D_V):
                owner = d_idx // cutlass.Int32(DSM_SLICE_V)
                base = (split_idx * cutlass.Int32(DSM_SLICE_V) + d_idx - owner * cutlass.Int32(DSM_SLICE_V)) * cutlass.Int32(DSM_COLS) + col0
                for c in cutlass.range_constexpr(COLS // 4):
                    k0 = ((4 * c) // O_HALF * O_SENT_BLOCKS + blk) * O_HALF + (4 * c) % O_HALF
                    _dsm_send4(
                        dsm_o.subview((base + cutlass.Int32(4 * c)) * cutlass.Int32(4)),
                        dsm_part[k0],
                        dsm_part[k0 + 1],
                        dsm_part[k0 + 2],
                        dsm_part[k0 + 3],
                        dsm_bar.smem_ptr,
                        owner,
                    )
        if lane < cutlass.Int32(COLS):
            for o in cutlass.range_constexpr(DSM_OWNERS):
                _dsm_send1(dsm_lse.subview(split_idx * cutlass.Int32(DSM_COLS) + col0 + lane), my_lse, dsm_bar.smem_ptr, cutlass.Int32(o))
    elif cutlass.const_expr(lse_tensor is not None):
        lse_arr = cutlass.make_array_view(lse_tensor)
        if my_lse_live:
            jg = col0 + lane  # lanes 0 .. COLS-1 own one column each (my_lse_live is False past them)
            lse_arr[o_batch, head_idx * G + (jg % G), tok0 + jg // G] = my_lse

    if cutlass.const_expr(SPLIT_KV == 1 and amax_o_tensor is not None):
        # Pre-quantization AMAX; all lanes participate, only the warp leader publishes.
        amax_warp = _warp_reduce_max(amax_local)
        if tidx % cutlass.Int32(32) == cutlass.Int32(0):
            amax_ptr = Pointer(amax_o_tensor.iterator.raw_ptr(), dtype=cutlass.Int32)
            nvvm.atomicrmw(nvvm.AtomicOp.MAX, amax_ptr, amax_warp.bitcast(cutlass.Int32))
    bars.mb_tmem_dealloc.arrive()

    if cutlass.const_expr(reduce_follows):
        _dsm_fold(dsm_o, dsm_lse, dsm_bar, final_o_tensor, final_lse_tensor, tidx, split_idx, batch_idx, tok0, head_idx, seqlen_q, G, False)


# === 64-row body (N_Q = 64) =================================================================================================
# Q rows on M (M = 64, Layout F), keys on N; softmax group g takes a unit's KV tiles t = 2 i + g. TMEM: S(g, j % 2) at columns
# g * TILE_N, lanes 16 (j % 2); O(g) at ROWS_O_OFF, lanes 16 g; P(g, j % 2) at ROWS_P_OFF + ROWS_P_COLS (j % 2), lanes 16 g,
# where j counts group g's tiles over the CTA's units. A thread of group g, warp quadrant wq, lane l owns row 16 wq + l % 16 and
# keys 64 (l // 16) .. + 63 of each of its tiles. BMM1 runs ROWS_K_AHEAD tiles ahead of the tile whose BMM2 frees its S.
#
# Persistent CTAs (ROWS_PERSIST, contract.persist_fields; never under the in-launch reduction, whose CTA runs its launch unit
# only): a CTA runs its launch unit, then the units cluster launch control hands it, each requested one unit ahead, until the
# grid is drained. Every role decodes the same unit from the same response and computes its bounds with _unit_bounds; the K / V
# ring, the barrier phases and the TMEM allocation run on across units, and Q and the row exchange are double-buffered, so the
# next unit's Q and K land and its first BMM1 runs during the current unit's epilogue.
#
# Shared memory of the 64-row body and the release that hands each buffer back to its writer (python/cudnn/AGENTS.md Rule 11;
# the in-launch reduction's slabs: _dsm_fold):
#   Q stage            TMA load, read by BMM1. Released by the MMA warp's commit to q_empty, with the unit's o_full.
#   K / V ring slot    TMA load, read by BMM1 / BMM2. Released by the MMA warp's commit to kv_empty.
#   row exchange       each softmax thread stores its row's (max, sum) and, after the softmax barrier, loads both groups'.
#                      Rewritten two units later, behind the next unit's softmax barrier; a thread that uses the loaded words
#                      first stores the O and Stats computed from all four.
#   scheduler response cluster launch control writes it (async proxy); every role warp loads it with read_clc_payload, whose
#                      trailing fence.proxy.async.shared::cta orders the loads before the warp's slot credit a unit later.
ROWS_M = 64
ROWS_O_OFF = 2 * TILE_N
ROWS_P_OFF = ROWS_O_OFF + TILE_O
ROWS_P_COLS = TILE_N * BPE // 4
ROWS_LANE16 = 16 << 16
ROWS_K_AHEAD = 4
ROWS_HALF = TILE_N // 2
ROWS_P_WORDS = ROWS_HALF * BPE // 4
ROWS_XCH_WORDS = 2 * ROWS_M * 2  # [group][row][max, sum]
ROWS_SCHED_STAGES = 2
ROWS_PERSIST_BUFS = 2  # Q stages and row-exchange buffers of a persistent build
# Every role warp credits each request: the softmax warps, the MMA warp and the TMA warp.
ROWS_SCHED_CREDITS = SOFTMAX_WARPS + 2
# The 64-row body's reduce slab ([split][row][d] words: each thread holds one row's 32 consecutive d) has its own bytes beside
# Q, the K/V ring, the row exchange and the LSE slab, so every warp arrives on the cluster barrier at kernel start.
_ROWS_REDUCE_SMEM_BYTES = (qBufferElems + STAGES * kvBufferElems) * 1 + (ROWS_XCH_WORDS + DSM_LSE_WORDS + DSM_O_WORDS) * 4 + 1024
# A row's running max moves only when a tile's max exceeds it by more than this (log2 units of the scaled score): the exponents
# of a stale max stay below 2^(P_CAST_LOG2_SCALE + ROWS_LAZY_MAX_LOG2), inside the FP8 P cast's range (E4M3 448 > 2^8.75).
ROWS_LAZY_MAX_LOG2 = 0.75


class RowsBars(NamedTuple):
    mb_q_full: object
    mb_q_empty: object
    mb_kv_full: object
    mb_kv_empty: object
    mb_s_full: object
    mb_p_full: object
    mb_o_done: object
    mb_o_full: object
    mb_tmem_dealloc: object


def make_rows_bars(q_stages: int, persist: bool) -> RowsBars:
    """The 64-row body's barriers; ``mb_q_empty`` (the MMA warp's release of a Q stage) only in a persistent build."""

    def _alloc(n):
        return cutlass.Array(cutlass.Int64, n, alignment=16, space=cutlass.AddressSpace.smem)

    return RowsBars(
        mb_q_full=MBarrier(_alloc(q_stages), stages=q_stages, init_count=1, producer=Producer.TMA_LOAD),
        mb_q_empty=MBarrier(_alloc(q_stages), stages=q_stages, init_count=1, producer=Producer.MMA_COMMIT) if persist else None,
        mb_kv_full=MBarrier(_alloc(STAGES), stages=STAGES, init_count=1, producer=Producer.TMA_LOAD),
        mb_kv_empty=MBarrier(_alloc(STAGES), stages=STAGES, init_count=1, producer=Producer.MMA_COMMIT),
        mb_s_full=MBarrier(_alloc(4), stages=4, init_count=1, producer=Producer.MMA_COMMIT),
        mb_p_full=MBarrier(_alloc(2), stages=2, init_count=128, producer=Producer.THREAD),
        mb_o_done=MBarrier(_alloc(2), stages=2, init_count=1, producer=Producer.MMA_COMMIT),
        mb_o_full=MBarrier(_alloc(1), stages=1, init_count=1, producer=Producer.MMA_COMMIT),
        mb_tmem_dealloc=MBarrier(_alloc(1), stages=1, init_count=SOFTMAX_LANES, producer=Producer.THREAD),
    )


@cute.jit
def _rows_kv_slot(seq):
    """Ring slot and full-barrier parity of the ``seq``-th K / V load in the producer's order (:func:`_rows_tmaldg`)."""
    return seq % cutlass.Int32(STAGES), (seq // cutlass.Int32(STAGES)) & cutlass.Int32(1)


@cute.jit
def _rows_credit(sched, sched_state):
    """Request the unit after the current one: this warp's credit on the scheduler slot its response arrives in."""
    read_tile_id_arrive_on_leader(sched.mb_read_tile_id.subview(sched_state.idx), 1)


@cute.jit
def _rows_next_unit(sched, sched_state, n_tok_units):
    """The unit after the current one, ``(head_idx, tok0, batch_idx, split_idx, valid)``: cluster launch control's response
    decoded as the launch grid's (x, y, z) = (head group x token unit, batch, split); ``valid`` is 0 once the grid is drained."""
    wait(sched.mb_scheduler.subview(sched_state.idx), sched_state.phase)
    x, yz, ok = read_clc_payload(sched, sched_state.idx * cutlass.Int32(8))
    x = cute.arch.make_warp_uniform(x)
    yz = cute.arch.make_warp_uniform(yz)
    head_idx = x // n_tok_units
    tok0 = (x % n_tok_units) * cutlass.Int32(Q_BOX_TOKENS)
    batch_idx = yz & cutlass.Int32(0xFFFF)
    split_idx = (yz >> cutlass.Int32(16)) & cutlass.Int32(0xFFFF)
    return head_idx, tok0, batch_idx, split_idx, cute.arch.make_warp_uniform(ok)


@cute.jit
def _rows_issue(sKV, kv_state, bars, tma, kv_head_idx, lo, pos, c0, c1, table, batch_idx, n_pages_b, first_page_b, lane):
    """Load tile lo + ``pos`` of one stream (K or V) into the ring's next slot; (c0, c1) are the stream's page-id chunk registers
    (the chunk holding ``pos`` and the next), refilled when ``pos`` enters a new chunk. Returns the advanced state and chunks."""
    if cutlass.const_expr(PAGED_KV):
        if (pos > cutlass.Int32(0)) & (pos % cutlass.Int32(PF_TILES) == cutlass.Int32(0)):
            c0 = c1
            c1 = _paged_chunk(table, batch_idx, n_pages_b, first_page_b, lo, pos // cutlass.Int32(PF_TILES) + cutlass.Int32(1), lane)
        src_lane = (pos % cutlass.Int32(PF_TILES)) * cutlass.Int32(KV_BOXES)
        pages = [cute.arch.shuffle_sync(c0, src_lane + cutlass.Int32(j)) for j in range(KV_BOXES)]
        bars.mb_kv_empty[kv_state.idx].wait(kv_state.phase)
        bars.mb_kv_full[kv_state.idx].arrive(n_bytes=KV_TX_BYTES, pred=nvvm.elect_sync())
        _paged_issue(sKV[kv_state.idx], tma, kv_head_idx, lo + pos, pages, bars.mb_kv_full[kv_state.idx].smem_ptr)
    else:
        bars.mb_kv_empty[kv_state.idx].wait(kv_state.phase)
        bars.mb_kv_full[kv_state.idx].arrive(n_bytes=KV_TX_BYTES, pred=nvvm.elect_sync())
        _load_kv(sKV[kv_state.idx], tma, table, batch_idx, kv_head_idx, n_pages_b, first_page_b, lo + pos, bars.mb_kv_full[kv_state.idx].smem_ptr)
    return advance(kv_state, STAGES), c0, c1


@cute.jit
def _rows_tmaldg_unit(
    tma_q,
    tma_k,
    tma_v,
    sQ,
    sKV,
    bars,
    kv_state,
    q_state,
    seq_kv_lens_tensor,
    seq_q_lens_addr,
    seqlen_q,
    seqlen_kv,
    head_idx,
    batch_idx,
    split_idx,
    tok0,
    block_table_tensor,
    block_table_v_tensor,
    lane,
    persist: cutlass.Constexpr[bool],
):
    """One unit's loads: Q, then the ring in the MMA warp's order K(0) .. K(ROWS_K_AHEAD - 1), then V(t), K(t + 4) per tile.
    Returns the advanced ring and Q states; a persistent CTA's next Q waits for the MMA warp to release the stage."""
    q_stages = cutlass.const_expr(sQ.stages)
    lo, hi, eff_seqlen_kv, _eq, _ql = _unit_bounds(seq_kv_lens_tensor, seq_q_lens_addr, batch_idx, split_idx, seqlen_q, seqlen_kv, tok0)
    n_tiles = hi - lo
    q_head_base = head_idx * cutlass.Int32(HEADS_PER_TILE)
    kv_head_idx = head_idx if cutlass.const_expr(CFG.PACK_GQA) else head_idx // cutlass.Int32(CFG.QH_PER_KH)
    n_pages_b = cutlass.Int32(0)
    first_page_b = cutlass.Int32(0)
    if cutlass.const_expr(PAGED_KV):
        n_pages_b = _div_up(eff_seqlen_kv, PAGE_SIZE)
        first_page_b = swa_first_page(_eq, eff_seqlen_kv, CFG.WINDOW_LEFT, CFG.MASK_FLAGS, PAGE_SIZE, bool(CFG.BOTTOM_RIGHT))
    kc0 = cutlass.Int32(0)
    kc1 = cutlass.Int32(0)
    vc0 = cutlass.Int32(0)
    vc1 = cutlass.Int32(0)
    if cutlass.const_expr(PAGED_KV):
        kc0 = _paged_chunk(block_table_tensor, batch_idx, n_pages_b, first_page_b, lo, cutlass.Int32(0), lane)
        kc1 = _paged_chunk(block_table_tensor, batch_idx, n_pages_b, first_page_b, lo, cutlass.Int32(1), lane)
        vc0 = _paged_chunk(block_table_v_tensor, batch_idx, n_pages_b, first_page_b, lo, cutlass.Int32(0), lane)
        vc1 = _paged_chunk(block_table_v_tensor, batch_idx, n_pages_b, first_page_b, lo, cutlass.Int32(1), lane)
    if n_tiles > cutlass.Int32(0):
        if cutlass.const_expr(persist):
            bars.mb_q_empty[q_state.idx].wait(q_state.phase)
        bars.mb_q_full[q_state.idx].arrive(n_bytes=Q_TX_BYTES, pred=nvvm.elect_sync())
        tma_load_tile(sQ[q_state.idx], tma_q(cutlass.Int32(0), q_head_base, tok0, batch_idx), bars.mb_q_full[q_state.idx].smem_ptr, cta_group=1)
        q_state = advance(q_state, q_stages)
        n_pro = cute.math.min(n_tiles, cutlass.Int32(ROWS_K_AHEAD))
        for p in cutlass.range(0, n_pro, 1, unroll=1):
            kv_state, kc0, kc1 = _rows_issue(
                sKV, kv_state, bars, tma_k, kv_head_idx, lo, p, kc0, kc1, block_table_tensor, batch_idx, n_pages_b, first_page_b, lane
            )
        for t in cutlass.range(0, n_tiles, 1, unroll=1):
            kv_state, vc0, vc1 = _rows_issue(
                sKV, kv_state, bars, tma_v, kv_head_idx, lo, t, vc0, vc1, block_table_v_tensor, batch_idx, n_pages_b, first_page_b, lane
            )
            if t + cutlass.Int32(ROWS_K_AHEAD) < n_tiles:
                kv_state, kc0, kc1 = _rows_issue(
                    sKV,
                    kv_state,
                    bars,
                    tma_k,
                    kv_head_idx,
                    lo,
                    t + cutlass.Int32(ROWS_K_AHEAD),
                    kc0,
                    kc1,
                    block_table_tensor,
                    batch_idx,
                    n_pages_b,
                    first_page_b,
                    lane,
                )
    return kv_state, q_state


@cute.jit
def _rows_tmaldg(
    tma_q_desc,
    tma_k_desc,
    tma_v_desc,
    sQ,
    sKV,
    bars,
    seq_kv_lens_tensor,
    seq_q_lens_addr,
    seqlen_q,
    seqlen_kv,
    head_idx,
    batch_idx,
    split_idx,
    tok0,
    block_table_tensor=None,
    block_table_v_tensor=None,
    paged_hnd: cutlass.Constexpr[bool] = False,
    use_pdl: cutlass.Constexpr[bool] = False,
    sched=None,
    n_tok_units=None,
    split_amax=None,
):
    """The 64-row body's producer: its launch unit's loads (_rows_tmaldg_unit), and in a persistent CTA those of every unit
    cluster launch control hands it, the ring and the Q stages running on across units. ``split_amax``: the Amax a split's
    combine reduces, cleared here when the CTA runs logical unit (0, 0, 0) in place of a launch CTA that never started."""
    tma_q = GmemTileTma(tma_q_desc)
    if cutlass.const_expr(PAGED_KV and paged_hnd):
        _tk, _tv = GmemTileTma(tma_k_desc), GmemTileTma(tma_v_desc)
        tma_k = lambda d, h, r, p: _tk(d, r, h, p)  # noqa: E731
        tma_v = lambda d, h, r, p: _tv(d, r, h, p)  # noqa: E731
    else:
        tma_k = GmemTileTma(tma_k_desc)
        tma_v = GmemTileTma(tma_v_desc)
    if cutlass.const_expr(use_pdl):
        wait_on_dependent_grids()
        if cutlass.const_expr(PDL_RELEASE_CTAS > 0):
            grid_x, grid_y, grid_z = cute.arch.grid_dim()
            if grid_x * grid_y * grid_z <= cutlass.Int32(PDL_RELEASE_CTAS):
                launch_dependent_grids()
    lane = cute.arch.lane_idx()
    kv_state = PipelineState.start(phase=1)
    q_state = PipelineState.start(phase=1)
    if cutlass.const_expr(sched is None):
        kv_state, q_state = _rows_tmaldg_unit(
            tma_q,
            tma_k,
            tma_v,
            sQ,
            sKV,
            bars,
            kv_state,
            q_state,
            seq_kv_lens_tensor,
            seq_q_lens_addr,
            seqlen_q,
            seqlen_kv,
            head_idx,
            batch_idx,
            split_idx,
            tok0,
            block_table_tensor,
            block_table_v_tensor,
            lane,
            False,
        )
    else:
        sched_state = PipelineState.start()
        valid = cutlass.Int32(1)
        while valid > cutlass.Int32(0):
            _rows_credit(sched, sched_state)
            kv_state, q_state = _rows_tmaldg_unit(
                tma_q,
                tma_k,
                tma_v,
                sQ,
                sKV,
                bars,
                kv_state,
                q_state,
                seq_kv_lens_tensor,
                seq_q_lens_addr,
                seqlen_q,
                seqlen_kv,
                head_idx,
                batch_idx,
                split_idx,
                tok0,
                block_table_tensor,
                block_table_v_tensor,
                lane,
                True,
            )
            head_idx, tok0, batch_idx, split_idx, valid = _rows_next_unit(sched, sched_state, n_tok_units)
            sched_state = advance(sched_state, ROWS_SCHED_STAGES)
            if cutlass.const_expr(split_amax is not None):
                # _initialize_split_amax keys on physical CTA (0, 0, 0); a unit handed out here was cancelled before its CTA started.
                if (valid > cutlass.Int32(0)) & ((head_idx | tok0 | batch_idx | split_idx) == cutlass.Int32(0)) & (lane == cutlass.Int32(0)):
                    split_amax.iterator.store(split_amax.element_type(0))
    # Exit drain: the MMA warp frees each K / V slot (and, in a persistent CTA, each Q stage) with an async tcgen05.commit and
    # nothing above waits for the last of them; wait here so none lands on this CTA's shared memory after it has exited. A
    # position no load reached passes at once. (The softmax warps wait every o_done, s_full and o_full commit.)
    for _s in cutlass.range_constexpr(STAGES):
        bars.mb_kv_empty[kv_state.idx].wait(kv_state.phase)
        kv_state = advance(kv_state, STAGES)
    if cutlass.const_expr(sched is not None):
        for _s in cutlass.range_constexpr(sQ.stages):
            bars.mb_q_empty[q_state.idx].wait(q_state.phase)
            q_state = advance(q_state, sQ.stages)


@cute.jit
def _rows_mma_unit(
    sQ,
    sK,
    sVt,
    tmem_raw,
    bmm1_desc,
    bmm2_desc,
    bars,
    j0,
    j1,
    kv_seq0,
    live_units,
    seq_kv_lens_tensor,
    seq_q_lens_addr,
    seqlen_q,
    seqlen_kv,
    batch_idx,
    split_idx,
    tok0,
    persist: cutlass.Constexpr[bool],
):
    """One unit's MMAs: BMM1(0 .. 3), then per tile BMM2(t), BMM1(t + 4) into the S BMM2(t)'s group has just read (its p_full).
    ``j0`` / ``j1``, ``kv_seq0`` and ``live_units`` count the CTA's earlier tiles of group 0 / 1, K / V loads and units with a
    tile; returns them advanced. A unit's BMM1(0 .. 3) need no S wait: every p_full of the earlier units was waited. A persistent
    CTA releases the unit's Q stage with its O."""
    q_stages = cutlass.const_expr(sQ.stages)
    lo, hi, _ek, _eq, _ql = _unit_bounds(seq_kv_lens_tensor, seq_q_lens_addr, batch_idx, split_idx, seqlen_q, seqlen_kv, tok0)
    n_tiles = hi - lo
    if n_tiles > cutlass.Int32(0):
        q_slot = live_units % cutlass.Int32(q_stages)
        bars.mb_q_full[q_slot].wait((live_units // cutlass.Int32(q_stages)) & cutlass.Int32(1))
        desc_Q = sQ[q_slot].desc()
        n_pro = cute.math.min(n_tiles, cutlass.Int32(ROWS_K_AHEAD))
        n_tail = cute.math.max(n_tiles - cutlass.Int32(ROWS_K_AHEAD), cutlass.Int32(0))
        for r in cutlass.range_constexpr(ROWS_K_AHEAD):
            if cutlass.Int32(r) < n_tiles:
                g = r % 2
                b = ((j0 if g == 0 else j1) + cutlass.Int32(r // 2)) & cutlass.Int32(1)
                slot_k, phase_k = _rows_kv_slot(kv_seq0 + cutlass.Int32(r))
                bars.mb_kv_full[slot_k].wait(phase_k)
                nvvm.tcgen05_fence(nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)
                mma_ss(bmm1_desc, desc_Q, sK[slot_k].desc(), tmem_raw.subview(cutlass.Int32(g * TILE_N) + b * cutlass.Int32(ROWS_LANE16)))
                elect_p = nvvm.elect_sync()
                bars.mb_s_full[cutlass.Int32(2 * g) + b].arrive(cta_group=1, pred=elect_p)
                bars.mb_kv_empty[slot_k].arrive(cta_group=1, pred=elect_p)
        for t in cutlass.range(0, n_tiles, 1, unroll=1):
            g = t & cutlass.Int32(1)
            i = t // cutlass.Int32(2)
            j = _select_i32(g == cutlass.Int32(0), j0, j1) + i
            b = j & cutlass.Int32(1)
            bars.mb_p_full[g].wait(j & cutlass.Int32(1))
            # V(t) is load n_pro + t + min(t, n - 4) of the unit's K(0) .. K(3), V(0), K(4), V(1), ...; K(t + 4) the load after it.
            seq_v = kv_seq0 + n_pro + t + cute.math.min(t, n_tail)
            slot_v, phase_v = _rows_kv_slot(seq_v)
            bars.mb_kv_full[slot_v].wait(phase_v)
            nvvm.tcgen05_fence(nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)
            mma_ts(
                bmm2_desc,
                tmem_raw.subview(cutlass.Int32(ROWS_P_OFF) + b * cutlass.Int32(ROWS_P_COLS) + g * cutlass.Int32(ROWS_LANE16)),
                sVt[slot_v].desc(),
                tmem_raw.subview(cutlass.Int32(ROWS_O_OFF) + g * cutlass.Int32(ROWS_LANE16)),
                accumulate=cutlass.Boolean(i > cutlass.Int32(0)),
            )
            elect_v = nvvm.elect_sync()
            bars.mb_o_done[g].arrive(cta_group=1, pred=elect_v)
            bars.mb_kv_empty[slot_v].arrive(cta_group=1, pred=elect_v)
            t4 = t + cutlass.Int32(ROWS_K_AHEAD)
            if t4 < n_tiles:
                slot_k, phase_k = _rows_kv_slot(seq_v + cutlass.Int32(1))
                bars.mb_kv_full[slot_k].wait(phase_k)
                nvvm.tcgen05_fence(nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)
                mma_ss(bmm1_desc, desc_Q, sK[slot_k].desc(), tmem_raw.subview(g * cutlass.Int32(TILE_N) + b * cutlass.Int32(ROWS_LANE16)))
                elect_k = nvvm.elect_sync()
                bars.mb_s_full[cutlass.Int32(2) * g + b].arrive(cta_group=1, pred=elect_k)
                bars.mb_kv_empty[slot_k].arrive(cta_group=1, pred=elect_k)
        elect_o = nvvm.elect_sync()
        bars.mb_o_full.arrive(cta_group=1, pred=elect_o)
        if cutlass.const_expr(persist):
            bars.mb_q_empty[q_slot].arrive(cta_group=1, pred=elect_o)
        j0 = j0 + (n_tiles + cutlass.Int32(1)) // cutlass.Int32(2)
        j1 = j1 + n_tiles // cutlass.Int32(2)
        kv_seq0 = kv_seq0 + cutlass.Int32(2) * n_tiles
        live_units = live_units + cutlass.Int32(1)
    return j0, j1, kv_seq0, live_units


@cute.jit
def _rows_mma(
    sQ,
    sK,
    sVt,
    tmem_ptr_i32,
    bars,
    seq_kv_lens_tensor,
    seq_q_lens_addr,
    seqlen_q,
    seqlen_kv,
    batch_idx,
    split_idx,
    tok0,
    use_pdl: cutlass.Constexpr[bool] = False,
    sched=None,
    n_tok_units=None,
):
    """BMM1 S = Q . K^T (Q the K-major A, M = 64; K the K-major B, N = 128 keys) into S(g, j % 2); BMM2 O += P . V (P the
    TMEM A operand, V the MN-major B, N = 128 d), for the launch unit and, in a persistent CTA, every unit after it
    (_rows_mma_unit)."""
    tmem_alloc(tmem_ptr_i32, TMEM_COLS, CTA_GROUP_KIND)
    nvvm.barrier_cta_arrive(_BAR_TMEM, 32 * (SOFTMAX_WARPS + 1))
    tmem_raw = nvvm.make_tmem_ptr(tmem_ptr_i32.load(), cutlass.Int8)
    idesc_qk = prims.Tcgen05InstrDesc.build(
        c_dtype=cutlass.Float32,
        a_dtype=STORAGE_DTYPE,
        b_dtype=STORAGE_DTYPE,
        n_dim=TILE_N,
        m_dim=ROWS_M,
        k_dim=0,
        a_negate=int(PARAMS.negate_scores),
    )
    idesc_pv = prims.Tcgen05InstrDesc.build(
        c_dtype=cutlass.Float32,
        a_dtype=STORAGE_DTYPE,
        b_dtype=STORAGE_DTYPE,
        n_dim=TILE_O,
        m_dim=ROWS_M,
        a_major=0,
        b_major=1,
        k_dim=0,
    )
    bmm1_desc = MmaDesc(
        M=ROWS_M, N=TILE_N, K=TILE_K, bpe_a=BPE, bpe_b=BPE, tile_k_hw=CFG.TILE_K_HW, btranspose=False, cta_group=1, idesc=idesc_qk, kind=MMA_KIND
    )
    bmm2_desc = MmaDesc(
        M=ROWS_M,
        N=TILE_O,
        K=TILE_N,
        bpe_a=BPE,
        bpe_b=BPE,
        tile_k_hw=CFG.TILE_K_HW,
        atranspose=False,
        btranspose=True,
        cta_group=1,
        idesc=idesc_pv,
        kind=MMA_KIND,
    )
    if cutlass.const_expr(use_pdl):
        wait_on_dependent_grids()
    if cutlass.const_expr(sched is None):
        _rows_mma_unit(
            sQ,
            sK,
            sVt,
            tmem_raw,
            bmm1_desc,
            bmm2_desc,
            bars,
            cutlass.Int32(0),
            cutlass.Int32(0),
            cutlass.Int32(0),
            cutlass.Int32(0),
            seq_kv_lens_tensor,
            seq_q_lens_addr,
            seqlen_q,
            seqlen_kv,
            batch_idx,
            split_idx,
            tok0,
            False,
        )
    else:
        j0 = cutlass.Int32(0)
        j1 = cutlass.Int32(0)
        kv_seq0 = cutlass.Int32(0)
        live_units = cutlass.Int32(0)
        sched_state = PipelineState.start()
        valid = cutlass.Int32(1)
        while valid > cutlass.Int32(0):
            _rows_credit(sched, sched_state)
            j0, j1, kv_seq0, live_units = _rows_mma_unit(
                sQ,
                sK,
                sVt,
                tmem_raw,
                bmm1_desc,
                bmm2_desc,
                bars,
                j0,
                j1,
                kv_seq0,
                live_units,
                seq_kv_lens_tensor,
                seq_q_lens_addr,
                seqlen_q,
                seqlen_kv,
                batch_idx,
                split_idx,
                tok0,
                True,
            )
            _head, tok0, batch_idx, split_idx, valid = _rows_next_unit(sched, sched_state, n_tok_units)
            sched_state = advance(sched_state, ROWS_SCHED_STAGES)
    bars.mb_tmem_dealloc.wait(cutlass.Int32(0))
    tmem_dealloc(tmem_ptr_i32, TMEM_COLS, CTA_GROUP_KIND)


@cute.jit
def _rows_key_masked(key, q_tok, causal_diag, eff_seqlen_kv):
    """Whether ``key`` is past the length, causal or window bound of row token ``q_tok``."""
    masked = None
    if cutlass.const_expr(CFG.MASK_FLAGS & MASK_PADDED):
        masked = key >= eff_seqlen_kv
    if cutlass.const_expr(CFG.MASK_FLAGS & MASK_CAUSAL):
        term = key > (q_tok + causal_diag + cutlass.Int32(CFG.WINDOW_RIGHT))
        masked = term if masked is None else (masked | term)
    if cutlass.const_expr(CFG.MASK_FLAGS & MASK_SWA):
        term = key < (q_tok + causal_diag - cutlass.Int32(CFG.WINDOW_LEFT))
        masked = term if masked is None else (masked | term)
    return masked


@cute.jit
def _rows_mask(s_vec, kv_tile, half, q_tok, tok0, causal_diag, eff_seqlen_kv, mask_val):
    """This thread's 64 raw scores (keys 64 half .. of tile ``kv_tile``, row token ``q_tok``) with every key past a length,
    causal or window bound at ``mask_val``; a tile clear of every bound (uniform per CTA) is returned as is."""
    key_lo = kv_tile * cutlass.Int32(TILE_N)
    key_hi = key_lo + cutlass.Int32(TILE_N - 1)
    need_mask = key_lo < cutlass.Int32(0)  # False
    if cutlass.const_expr(CFG.MASK_FLAGS & MASK_PADDED):
        need_mask = need_mask | (key_hi >= eff_seqlen_kv)
    if cutlass.const_expr(CFG.MASK_FLAGS & MASK_CAUSAL):
        need_mask = need_mask | (key_hi > (tok0 + causal_diag + cutlass.Int32(CFG.WINDOW_RIGHT)))
    if cutlass.const_expr(CFG.MASK_FLAGS & MASK_SWA):
        need_mask = need_mask | (key_lo < (tok0 + cutlass.Int32(Q_BOX_TOKENS - 1) + causal_diag - cutlass.Int32(CFG.WINDOW_LEFT)))
    if need_mask:
        base = key_lo + half * cutlass.Int32(ROWS_HALF)
        out = tuple(
            _select_f32(_rows_key_masked(base + cutlass.Int32(c), q_tok, causal_diag, eff_seqlen_kv), mask_val, cutlass.Float32(s_vec[c]))
            for c in range(ROWS_HALF)
        )
        s_vec = cutlass.Vector.from_elements(out, cutlass.Float32)
    return s_vec


@cute.jit
def _fma_rn(a, b, c):
    """a * b + c rounded once (fma.rn.f32), whatever the compiler would contract the expression to."""
    return cutlass.Float32(nvvm.inline_ptx("fma.rn.f32 $0, $1, $2, $3;", write_only_types=[cutlass.Float32], read_only_args=[a, b, c]))


@cute.jit
def _rows_exp2(vals, scale_log2, bias, p_c, subtract_first: cutlass.Constexpr[bool]):
    """exp2 of a row's scores' arguments, two per packed op: s * scale_log2 + bias (bias = c - the rounded scaled max), or, when
    ``subtract_first``, (s + bias) * scale_log2 + c (bias = -(sign * the raw max))."""
    out = []
    for c in cutlass.range_constexpr(0, ROWS_HALF, 2):
        if cutlass.const_expr(subtract_first):
            d0, d1 = fadd2(vals[c], vals[c + 1], bias, bias)
            a0, a1 = ffma2(d0, d1, scale_log2, scale_log2, p_c, p_c)
        else:
            a0, a1 = ffma2(vals[c], vals[c + 1], scale_log2, scale_log2, bias, bias)
        out.append(cute.math.exp2(a0, fastmath=True))
        out.append(cute.math.exp2(a1, fastmath=True))
    return cutlass.Vector.from_elements(tuple(out), cutlass.Float32)


@cute.jit
def _rows_tile_rest(pv, alpha, l_run, i, j, grp, bars, o_addr, p_addr):
    """The rest of a tile once its exponents ``pv`` are known: the running sum, O rescaled after the group's previous BMM2, P
    stored and released to BMM2. Returns the running sum."""
    ZERO = cutlass.Float32(0.0)
    ONE = cutlass.Float32(1.0)
    p = [cutlass.Float32(pv[c]) for c in range(ROWS_HALF)]
    acc = [(ZERO, ZERO) for _ in range(4)]
    for c in cutlass.range_constexpr(0, ROWS_HALF, 2):
        k = (c // 2) % 4
        acc[k] = fadd2(acc[k][0], acc[k][1], p[c], p[c + 1])
    tsum = ((acc[0][0] + acc[0][1]) + (acc[1][0] + acc[1][1])) + ((acc[2][0] + acc[2][1]) + (acc[3][0] + acc[3][1]))
    l_run = alpha * l_run + tsum
    words = [_fp8_word(p[4 * w], p[4 * w + 1], p[4 * w + 2], p[4 * w + 3]) for w in range(ROWS_P_WORDS)]
    # O of this group after its previous BMM2 (o_done); rescale it before BMM2(t) accumulates, unless every row of the warp
    # keeps its max.
    if i > cutlass.Int32(0):
        # This group's previous BMM2 has landed in O (and read the P buffer two tiles back). A unit's first tile waits for none:
        # its O starts fresh, and the previous unit's epilogue waited its o_full and this group's last o_done.
        bars.mb_o_done[grp].wait((j - cutlass.Int32(1)) & cutlass.Int32(1))
        nvvm.tcgen05_fence(nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)
        if cute.arch.vote_ballot_sync(alpha != ONE) != cutlass.Int32(0):
            o_raw = nvvm.tcgen05_ld("16x32bx2", nvvm.make_tmem_ptr(o_addr, cutlass.Float32), num=ROWS_HALF, offset=ROWS_HALF)
            nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
            o_sc = cutlass.Vector.from_elements(tuple(cutlass.Float32(o_raw[c]) * alpha for c in range(ROWS_HALF)), cutlass.Float32)
            nvvm.tcgen05_st("16x32bx2", nvvm.make_tmem_ptr(o_addr, cutlass.Float32), o_sc, offset=ROWS_HALF)
    # P (FP8, four keys per column) into its own TMEM columns (ROWS_P_OFF): BMM2's TMEM A operand.
    nvvm.tcgen05_st("16x32bx2", nvvm.make_tmem_ptr(p_addr, cutlass.Int32), cutlass.Vector.from_elements(tuple(words), cutlass.Int32), offset=ROWS_P_WORDS)
    nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
    nvvm.tcgen05_fence(nvvm.Tcgen05Fence.BEFORE_THREAD_SYNC)
    bars.mb_p_full[grp].arrive()
    return l_run


@cute.jit
def _rows_max4(vals, neg: cutlass.Constexpr[bool]):
    """Max of a list of fp32 (of their negations when ``neg``) in four independent chains."""
    chains = []
    for c in cutlass.range_constexpr(4):
        x = -vals[c] if cutlass.const_expr(neg) else vals[c]
        for k in cutlass.range_constexpr(c + 4, len(vals), 4):
            x = cute.math.max(x, -vals[k] if cutlass.const_expr(neg) else vals[k], ftz=True)
        chains.append(x)
    return cute.math.max(cute.math.max(chains[0], chains[1], ftz=True), cute.math.max(chains[2], chains[3], ftz=True), ftz=True)


@cute.jit
def _rows_tile(
    i,
    j,
    grp,
    lo,
    bars,
    s_base,
    o_addr,
    p_base,
    half,
    q_tok,
    tok0,
    causal_diag,
    eff_seqlen_kv,
    mask_val,
    neg_scale,
    scale_abs,
    scale_log2,
    m_run,
    l_run,
    fast: cutlass.Constexpr[bool],
    persist: cutlass.Constexpr[bool],
):
    """Group ``grp``'s i-th KV tile of the unit (t = 2 i + grp) and j-th over the CTA's units (it picks the S / P buffers and
    the barrier phases): the row max / sum update, P into the group's S, O rescaled; ``fast``: no key of the tile is past a
    bound. Returns the running (max, sum) of this thread's row. A warp takes one of two exponent forms; a persistent build
    branches around the whole rest of the tile, so the branches meet in the running sum rather than in the 64 exponents (which
    its register allocation copies instead of coalescing)."""
    ZERO = cutlass.Float32(0.0)
    P_C = cutlass.Float32(float(P_CAST_LOG2_SCALE))
    t = cutlass.Int32(2) * i + grp
    b = j & cutlass.Int32(1)
    s_addr = s_base + b * cutlass.Int32(ROWS_LANE16)
    p_addr = p_base + b * cutlass.Int32(ROWS_P_COLS)
    bars.mb_s_full[cutlass.Int32(2) * grp + b].wait((j // cutlass.Int32(2)) & cutlass.Int32(1))
    nvvm.tcgen05_fence(nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)
    s_raw = nvvm.tcgen05_ld("16x32bx2", nvvm.make_tmem_ptr(s_addr, cutlass.Float32), num=ROWS_HALF, offset=ROWS_HALF)
    nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
    s_vec = cutlass.Vector.from_elements(tuple(cutlass.Float32(s_raw[c]) for c in range(ROWS_HALF)), cutlass.Float32)
    if cutlass.const_expr(CFG.MASK_FLAGS != 0 and not fast):
        s_vec = _rows_mask(s_vec, lo + t, half, q_tok, tok0, causal_diag, eff_seqlen_kv, mask_val)
    s = [cutlass.Float32(s_vec[c]) for c in range(ROWS_HALF)]
    x = ZERO
    if neg_scale:
        x = _rows_max4(s, True)
    else:
        x = _rows_max4(s, False)
    x = cute.math.max(x, _dp_xor(x, 16), ftz=True)
    # The running max holds sign * s on raw scores; the exponents (_rows_exp2) take one multiply-add against the rounded scaled
    # max, or the raw max subtracted first in a warp with a max past EXACT_EXP2_FROM_LOG2. -inf - -inf is NaN, which compares
    # false: a row's first live max always moves it.
    exact_from = cutlass.Float32(EXACT_EXP2_FROM_LOG2)
    xs = row_max_for_exp2(x) * scale_abs
    rs = row_max_for_exp2(m_run) * scale_abs
    exact = cute.arch.vote_ballot_sync((xs >= exact_from) | (xs <= -exact_from) | (rs >= exact_from) | (rs <= -exact_from)) != cutlass.Int32(0)
    moves = _select_f32(exact, (x - m_run) * scale_abs, x * scale_abs - m_run * scale_abs) > cutlass.Float32(ROWS_LAZY_MAX_LOG2)
    m_new = _select_f32(moves, x, m_run)
    mr_old = row_max_for_exp2(m_run)
    mr_new = row_max_for_exp2(m_new)
    # The fast form's rescale exponent mr_old * scale_abs - mr_new * scale_abs and exponent bias c - mr_new * scale_abs round
    # the new max's product once, inside a multiply-add: explicit, so the stored bytes do not depend on code layout.
    alpha = cute.math.exp2(
        cute.math.min(_select_f32(exact, (mr_old - mr_new) * scale_abs, _fma_rn(-scale_abs, mr_new, mr_old * scale_abs)), ZERO), fastmath=True
    )
    fast_bias = _fma_rn(-scale_abs, mr_new, P_C)
    exact_bias = _select_f32(neg_scale, mr_new, -mr_new)
    if cutlass.const_expr(persist):
        if exact:
            l_run = _rows_tile_rest(_rows_exp2(s, scale_log2, exact_bias, P_C, True), alpha, l_run, i, j, grp, bars, o_addr, p_addr)
        else:
            l_run = _rows_tile_rest(_rows_exp2(s, scale_log2, fast_bias, P_C, False), alpha, l_run, i, j, grp, bars, o_addr, p_addr)
    else:
        pv = _rows_exp2(s, scale_log2, fast_bias, P_C, False)
        if exact:
            pv = _rows_exp2(s, scale_log2, exact_bias, P_C, True)
        l_run = _rows_tile_rest(pv, alpha, l_run, i, j, grp, bars, o_addr, p_addr)
    return m_new, l_run


@cute.jit
def _rows_load_o(tmem_base, grp, lane_row, n_tiles):
    """This thread's 32 columns (64 grp + 32 lane half) of O(0) and O(1) (O(1) at lanes + 16); zero for a group without a tile."""
    ZERO = cutlass.Float32(0.0)
    o0 = cutlass.Vector.from_elements(tuple(ZERO for _ in range(32)), cutlass.Float32)
    o1 = cutlass.Vector.from_elements(tuple(ZERO for _ in range(32)), cutlass.Float32)
    o_col = tmem_base + cutlass.Int32(ROWS_O_OFF) + grp * cutlass.Int32(64) + lane_row
    if n_tiles > cutlass.Int32(0):
        o0 = nvvm.tcgen05_ld("16x32bx2", nvvm.make_tmem_ptr(o_col, cutlass.Float32), num=32, offset=32)
        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
    if n_tiles > cutlass.Int32(1):
        o1 = nvvm.tcgen05_ld("16x32bx2", nvvm.make_tmem_ptr(o_col + cutlass.Int32(ROWS_LANE16), cutlass.Float32), num=32, offset=32)
        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
    return o0, o1


@cute.jit
def _rows_softmax_unit(
    bars,
    xch_smem,
    o_tensor,
    lse_tensor,
    seq_kv_lens_tensor,
    seq_q_lens_addr,
    seqlen_q,
    seqlen_kv,
    n_batch,
    head_idx,
    batch_idx,
    split_idx,
    tok0,
    scale_log2,
    value_scale,
    output_scale,
    amax_local,
    neg_scale,
    scale_abs,
    mask_val,
    tmem_base,
    s_base,
    o_addr,
    p_base,
    lane_row,
    tidx,
    grp,
    wq,
    wl,
    half,
    row,
    j_grp,
    live_units,
    unit,
    amax_o_tensor,
    sinks_tensor,
    dsm_o,
    dsm_lse,
    dsm_bar,
    final_o_tensor,
    final_lse_tensor,
    stage_smem,
    reduce_follows: cutlass.Constexpr[bool],
    persist: cutlass.Constexpr[bool],
):
    """One unit's softmax and epilogue: the group's tiles, the two groups' merge per row, O and the LSE stored (or, under the
    in-launch reduction, sent and folded). ``j_grp``, ``live_units`` and ``unit`` count the CTA's earlier tiles of this group,
    units with a tile and units; returns (Amax so far, this group's tiles, the unit's tiles)."""
    NEG_INF = cutlass.Float32(float("-inf"))
    ZERO = cutlass.Float32(0.0)
    ONE = cutlass.Float32(1.0)
    G = cutlass.Int32(HEADS_PER_TILE)
    lo, hi, eff_seqlen_kv, eff_seqlen_q, q_len_b = _unit_bounds(seq_kv_lens_tensor, seq_q_lens_addr, batch_idx, split_idx, seqlen_q, seqlen_kv, tok0)
    n_tiles = hi - lo
    causal_diag = cutlass.Int32(0)
    if cutlass.const_expr(CFG.BOTTOM_RIGHT):
        causal_diag = eff_seqlen_kv - eff_seqlen_q
    q_tok = tok0 + row // G
    m_run = NEG_INF
    l_run = ZERO
    n_mine = (n_tiles - grp + cutlass.Int32(1)) // cutlass.Int32(2)
    # This group's tiles t = 2 i + grp below every length / causal bound of the unit's rows (tile lo + t clear when
    # (lo + t + 1) * TILE_N <= limit) take the pass without the mask; a sliding window masks the leading tiles instead.
    i_fast = n_mine
    if cutlass.const_expr(CFG.MASK_FLAGS & MASK_SWA):
        i_fast = cutlass.Int32(0)
    elif cutlass.const_expr(CFG.MASK_FLAGS != 0):
        limit = cutlass.Int32(1 << 30)
        if cutlass.const_expr(CFG.MASK_FLAGS & MASK_PADDED):
            limit = eff_seqlen_kv
        if cutlass.const_expr(CFG.MASK_FLAGS & MASK_CAUSAL):
            limit = cute.math.min(limit, tok0 + causal_diag + cutlass.Int32(CFG.WINDOW_RIGHT + 1))
        t_clear = cute.math.min(cute.math.max(limit // cutlass.Int32(TILE_N) - lo, cutlass.Int32(0)), n_tiles)
        i_fast = cute.math.max(t_clear - grp + cutlass.Int32(1), cutlass.Int32(0)) // cutlass.Int32(2)
    for i in cutlass.range(0, i_fast, 1, unroll=1):
        m_run, l_run = _rows_tile(
            i,
            j_grp + i,
            grp,
            lo,
            bars,
            s_base,
            o_addr,
            p_base,
            half,
            q_tok,
            tok0,
            causal_diag,
            eff_seqlen_kv,
            mask_val,
            neg_scale,
            scale_abs,
            scale_log2,
            m_run,
            l_run,
            True,
            persist,
        )
    for i in cutlass.range(i_fast, n_mine, 1, unroll=1):
        m_run, l_run = _rows_tile(
            i,
            j_grp + i,
            grp,
            lo,
            bars,
            s_base,
            o_addr,
            p_base,
            half,
            q_tok,
            tok0,
            causal_diag,
            eff_seqlen_kv,
            mask_val,
            neg_scale,
            scale_abs,
            scale_log2,
            m_run,
            l_run,
            False,
            persist,
        )

    # --- epilogue: merge the two groups per row -----------------------------------------------------------------------------
    l_run = (l_run + _dp_xor(l_run, 16)) * cutlass.Float32(2.0**-P_CAST_LOG2_SCALE)
    if n_tiles > cutlass.Int32(0):
        bars.mb_o_full.wait(live_units & cutlass.Int32(1))
        if n_mine > cutlass.Int32(0):
            # This group's last BMM2 of the unit, which no tile waits: its arrive may land apart from o_full's, and a later
            # unit's o_done parities count on it.
            bars.mb_o_done[grp].wait((j_grp + n_mine - cutlass.Int32(1)) & cutlass.Int32(1))
        nvvm.tcgen05_fence(nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)
    o0 = None
    o1 = None
    if cutlass.const_expr(persist):
        # Read before the softmax barrier below: the next unit's BMM2s follow that barrier (through its p_full), so they may
        # overwrite O once it passes.
        o0, o1 = _rows_load_o(tmem_base, grp, lane_row, n_tiles)
        nvvm.tcgen05_fence(nvvm.Tcgen05Fence.BEFORE_THREAD_SYNC)
    xch = Pointer(xch_smem.data_ptr(), dtype=cutlass.Float32) + (unit & cutlass.Int32(ROWS_PERSIST_BUFS - 1)) * cutlass.Int32(ROWS_XCH_WORDS)
    if half == cutlass.Int32(0):
        (xch + (grp * cutlass.Int32(2 * ROWS_M) + row * cutlass.Int32(2))).store(m_run)
        (xch + (grp * cutlass.Int32(2 * ROWS_M) + row * cutlass.Int32(2) + cutlass.Int32(1))).store(l_run)
    nvvm.barrier_cta_sync(barrier_id=_BAR_SOFTMAX, thread_count=SOFTMAX_LANES)
    m0 = cutlass.Float32((xch + row * cutlass.Int32(2)).load())
    l0 = cutlass.Float32((xch + (row * cutlass.Int32(2) + cutlass.Int32(1))).load())
    m1 = cutlass.Float32((xch + (cutlass.Int32(2 * ROWS_M) + row * cutlass.Int32(2))).load())
    l1 = cutlass.Float32((xch + (cutlass.Int32(2 * ROWS_M) + row * cutlass.Int32(2) + cutlass.Int32(1))).load())
    m_both = cute.math.max(m0, m1, ftz=True)
    ms = row_max_for_exp2(m_both)
    a0 = _select_f32(l0 > ZERO, cute.math.exp2((m0 - ms) * scale_abs, fastmath=True), ZERO)
    a1 = _select_f32(l1 > ZERO, cute.math.exp2((m1 - ms) * scale_abs, fastmath=True), ZERO)
    l_tot = a0 * l0 + a1 * l1
    # The sink fold, the LSE and the split partials carry the max in the scaled log2 domain.
    m_both = m_both * scale_abs
    ms = row_max_for_exp2(m_both)
    LN2_F = cutlass.Float32(LN2)
    TINY = cutlass.Float32(1e-30)
    dead = l_tot <= ZERO
    if cutlass.const_expr(CFG.HAS_SINK and SPLIT_KV == 1):
        # The sink folds against the row's actual max, as the swap-AB columns' epilogue does (under a KV split the combine
        # pass folds it): a keyless row's LSE is the sink logit and its O is zero.
        m_fold = m_both * LN2_F
        sink_logit = cutlass.Float32(cutlass.make_array_view(sinks_tensor)[head_idx * G + row % G])
        new_max = cute.math.max(m_fold, sink_logit)
        sink_scale = cute.math.exp(m_fold - new_max, fastmath=True)
        new_sum = l_tot * sink_scale + cute.math.exp(sink_logit - new_max, fastmath=True)
        lse = new_max + cute.math.log(new_sum, fastmath=True)
        inv = sink_scale / new_sum
        # Infinite sinks have no finite exponential origin: +inf owns all mass, and -inf leaves a keyless row dead.
        sink_owns = sink_logit == -NEG_INF
        sink_off = dead & (sink_logit == NEG_INF)
        lse = _select_f32(sink_owns, -NEG_INF, _select_f32(sink_off, NEG_INF, lse))
        inv = _select_f32(sink_owns | sink_off, ZERO, inv)
    else:
        lse = ms * LN2_F + cute.math.log(cute.math.max(l_tot, TINY), fastmath=True)
        inv = ONE / cute.math.max(l_tot, TINY)
        lse = _select_f32(dead, NEG_INF, lse)
        inv = _select_f32(dead, ZERO, inv)
    live = (q_tok < seqlen_q) & (row < cutlass.Int32(Q_BOX_ROWS))
    if cutlass.const_expr(CFG.SEQ_Q_LENS_PRESENT):
        trim = q_tok >= q_len_b
        lse = _select_f32(trim, NEG_INF, lse)
        inv = _select_f32(trim, ZERO, inv)
        dead = dead | trim
    if cutlass.const_expr(CFG.STATS_LOG2 and SPLIT_KV == 1):
        lse = lse * cutlass.Float32(LOG2E)
    w0 = _select_f32(dead, ZERO, a0 * inv * value_scale)
    w1 = _select_f32(dead, ZERO, a1 * inv * value_scale)
    o_batch = batch_idx + split_idx * n_batch
    oo = cutlass.make_array_view(o_tensor)
    D_V = cutlass.const_expr(o_tensor.shape[3])
    # This group stores d columns 64 grp .. + 63: lane half h the 32 from 64 grp + 32 h, of O0 and O1.
    d0 = grp * cutlass.Int32(64) + half * cutlass.Int32(32)
    if cutlass.const_expr(not persist):
        o0, o1 = _rows_load_o(tmem_base, grp, lane_row, n_tiles)
    O_ET = o_tensor.element_type
    O_VEC = cutlass.const_expr(O_ET in (cutlass.BFloat16, cutlass.Float16, cutlass.Float32) and D_V % 32 == 0)
    if cutlass.const_expr(reduce_follows):
        # The partial this thread's row would store (a dead row's LSE is -inf, so the fold skips its words), sent as
        # [split][row][d] words to the owner of each d slice, and the row's LSE to every owner.
        vals = []
        for c in cutlass.range_constexpr(32):
            val = _select_f32(l0 > ZERO, cutlass.Float32(o0[c]) * w0, ZERO) + _select_f32(l1 > ZERO, cutlass.Float32(o1[c]) * w1, ZERO)
            vals.append(_select_f32(dead, ZERO, val) * output_scale)
        # Every peer's mbarrier is initialized.
        nvvm.barrier_cluster_wait_aligned()
        DSM_SLICE_V = _dsm_slice(D_V)
        DSM_OWNERS = (D_V + DSM_SLICE_V - 1) // DSM_SLICE_V
        # The partial travels to every other owner as bulk copies of [row][d slice] blocks, staged in the K/V ring (idle once O
        # is final): its words land at the slab offsets a per-word store would use. The block this chunk owns is stored straight
        # into its own slab, since a bulk copy of this direction may not target the issuing CTA. Columns past D_V inside an
        # owner's slice travel with the block and are never read by the fold. When a slice divides the 64 d columns a softmax
        # group holds, each warp pushes its own 16 rows to the owners of those columns after a warp-level sync; otherwise thread
        # 0 pushes whole blocks after the softmax warps' named barrier.
        BLOCK_WORDS = DSM_COLS * DSM_SLICE_V
        PER_WARP = 64 % DSM_SLICE_V == 0
        assert DSM_OWNERS * BLOCK_WORDS * 4 <= STAGES * kvBufferElems, "the staged partial blocks must fit in the K/V ring"
        stage = Pointer(stage_smem.data_ptr(), dtype=cutlass.Float32)
        own_slab = Pointer(dsm_o.data_ptr(), dtype=cutlass.Float32)
        for q4 in cutlass.range_constexpr(8):
            d = d0 + cutlass.Int32(4 * q4)
            owner = d // cutlass.Int32(DSM_SLICE_V)
            if owner < cutlass.Int32(DSM_OWNERS):
                within = row * cutlass.Int32(DSM_SLICE_V) + d - owner * cutlass.Int32(DSM_SLICE_V)
                quad = cutlass.Vector.from_elements((vals[4 * q4], vals[4 * q4 + 1], vals[4 * q4 + 2], vals[4 * q4 + 3]), cutlass.Float32)
                if owner == split_idx:
                    (own_slab + (split_idx * cutlass.Int32(BLOCK_WORDS) + within)).store(quad, alignment=16)
                else:
                    (stage + (owner * cutlass.Int32(BLOCK_WORDS) + within)).store(quad, alignment=16)
        nvvm.fence_proxy("async.shared", space="cta")
        if cutlass.const_expr(PER_WARP):
            nvvm.bar_warp_sync(cute.arch.FULL_MASK)
            if wl == cutlass.Int32(0):
                SUB_WORDS = 16 * DSM_SLICE_V
                for k in cutlass.range_constexpr(64 // DSM_SLICE_V):
                    o = grp * cutlass.Int32(64 // DSM_SLICE_V) + cutlass.Int32(k)
                    if (o < cutlass.Int32(DSM_OWNERS)) & (o != split_idx):
                        _dsm_bulk(
                            dsm_o.subview((split_idx * cutlass.Int32(BLOCK_WORDS) + wq * cutlass.Int32(SUB_WORDS)) * cutlass.Int32(4)),
                            stage_smem.subview((o * cutlass.Int32(BLOCK_WORDS) + wq * cutlass.Int32(SUB_WORDS)) * cutlass.Int32(4)),
                            cutlass.Int32(SUB_WORDS * 4),
                            dsm_bar.smem_ptr,
                            o,
                        )
        else:
            nvvm.barrier_cta_sync(barrier_id=_BAR_SOFTMAX, thread_count=SOFTMAX_LANES)
            if tidx == cutlass.Int32(0):
                for o in cutlass.range_constexpr(DSM_OWNERS):
                    if cutlass.Int32(o) != split_idx:
                        _dsm_bulk(
                            dsm_o.subview(split_idx * cutlass.Int32(BLOCK_WORDS * 4)),
                            stage_smem.subview(cutlass.Int32(o * BLOCK_WORDS * 4)),
                            cutlass.Int32(BLOCK_WORDS * 4),
                            dsm_bar.smem_ptr,
                            cutlass.Int32(o),
                        )
        if (grp == cutlass.Int32(0)) & (half == cutlass.Int32(0)):
            for o in cutlass.range_constexpr(DSM_OWNERS):
                _dsm_send1(dsm_lse.subview(split_idx * cutlass.Int32(DSM_COLS) + row), lse, dsm_bar.smem_ptr, cutlass.Int32(o))
    elif live:
        vals = []
        for c in cutlass.range_constexpr(32):
            # Selects, not products: O of a dead or trimmed row, or of a group without a live key, can hold NaN.
            val = _select_f32(l0 > ZERO, cutlass.Float32(o0[c]) * w0, ZERO) + _select_f32(l1 > ZERO, cutlass.Float32(o1[c]) * w1, ZERO)
            val = _select_f32(dead, ZERO, val)
            if cutlass.const_expr(SPLIT_KV == 1 and amax_o_tensor is not None):
                amax_local = cute.math.max(amax_local, _select_f32(d0 + cutlass.Int32(c) < cutlass.Int32(D_V), cute.math.abs(val), ZERO))
            vals.append(val * output_scale)
        vec_ok = d0 < cutlass.Int32(0)  # False
        out_base = o_tensor.iterator.toint()
        esz = cutlass.const_expr(O_ET.width // 8)
        if cutlass.const_expr(O_VEC):
            strides = cutlass.Int64(o_tensor.stride[0]) | cutlass.Int64(o_tensor.stride[1]) | cutlass.Int64(o_tensor.stride[2])
            # A slice reaching past the logical V width takes the guarded scalar stores below.
            vec_ok = (
                (d0 + cutlass.Int32(32) <= cutlass.Int32(D_V))
                & ((out_base & cutlass.Int64(15)) == cutlass.Int64(0))
                & (cutlass.Int64(o_tensor.stride[3]) == cutlass.Int64(1))
                & (((strides * cutlass.Int64(esz)) & cutlass.Int64(15)) == cutlass.Int64(0))
            )
        if vec_ok:
            o_idx = cute.crd2idx((o_batch, q_tok, head_idx * G + row % G, d0), o_tensor.layout)
            addr = out_base + cutlass.Int64(o_idx) * cutlass.Int64(esz)
            if cutlass.const_expr(O_ET == cutlass.Float32):
                for q4 in cutlass.range_constexpr(8):
                    st_global_v4(addr + cutlass.Int64(16 * q4), tuple(vals[4 * q4 + k].bitcast(cutlass.Int32) for k in range(4)), cutlass.Int32)
            else:
                cvt = "bf16x2" if cutlass.const_expr(O_ET == cutlass.BFloat16) else "f16x2"
                words = []
                for w in cutlass.range_constexpr(16):
                    words.append(
                        cutlass.Int32(
                            nvvm.inline_ptx(f"cvt.rn.{cvt}.f32 $0, $2, $1;", write_only_types=[cutlass.Int32], read_only_args=[vals[2 * w], vals[2 * w + 1]])
                        )
                    )
                for q4 in cutlass.range_constexpr(4):
                    st_global_v4(addr + cutlass.Int64(16 * q4), tuple(words[4 * q4 + k] for k in range(4)), cutlass.Int32)
        else:
            o_row = oo[cutlass.Int64(o_batch), cutlass.Int64(q_tok), cutlass.Int64(head_idx * G + row % G), :]
            for c in cutlass.range_constexpr(32):
                if d0 + cutlass.Int32(c) < cutlass.Int32(D_V):
                    o_row[d0 + cutlass.Int32(c)] = vals[c].to(O_ET)
        if cutlass.const_expr(lse_tensor is not None):
            if (grp == cutlass.Int32(0)) & (half == cutlass.Int32(0)):
                lse_arr = cutlass.make_array_view(lse_tensor)
                lse_arr[o_batch, head_idx * G + row % G, q_tok] = lse
    if cutlass.const_expr(reduce_follows):
        # The in-launch reduction runs its launch unit only; the MMA warp frees tensor memory while the owners fold.
        bars.mb_tmem_dealloc.arrive()
        # The fold reads the rows of this chunk's own block that other softmax warps stored into the slab.
        nvvm.barrier_cta_sync(barrier_id=_BAR_SOFTMAX, thread_count=SOFTMAX_LANES)
        # Exit rendezvous: a bulk copy reads its sender's K/V ring after the issue and signals only the receiver, so no CTA of
        # the cluster exits before every owner has observed its slice. The fold arrives once this CTA's slice has landed, so
        # the barrier completes while the owners fold.
        _dsm_fold(dsm_o, dsm_lse, dsm_bar, final_o_tensor, final_lse_tensor, tidx, split_idx, batch_idx, tok0, head_idx, seqlen_q, G, True, True)
        nvvm.barrier_cluster_wait_aligned()
    return amax_local, n_mine, n_tiles


@cute.jit
def _rows_softmax(
    tmem_ptr_i32,
    bars,
    xch_smem,
    o_tensor,
    lse_tensor,
    seq_kv_lens_tensor,
    seq_q_lens_addr,
    seqlen_q,
    seqlen_kv,
    n_batch,
    head_idx,
    batch_idx,
    split_idx,
    tok0,
    scale_log2: cutlass.Float32,
    descale_q_t,
    descale_k_t,
    descale_v_t,
    scale_o_t,
    amax_o_tensor,
    use_pdl: cutlass.Constexpr[bool] = False,
    descale_s_t=None,
    scale_s_t=None,
    sinks_tensor=None,
    reduce_follows: cutlass.Constexpr[bool] = False,
    dsm_o=None,
    dsm_lse=None,
    dsm_bar=None,
    final_o_tensor: Optional[cute.Tensor] = None,
    final_lse_tensor: Optional[cute.Tensor] = None,
    stage_smem=None,
    sched=None,
    n_tok_units=None,
):
    nvvm.barrier_cta_sync(barrier_id=_BAR_TMEM, thread_count=32 * (SOFTMAX_WARPS + 1))
    tidx = cute.arch.thread_idx()[0]
    sm_warp = tidx // cutlass.Int32(32)
    grp = cute.arch.make_warp_uniform(sm_warp // cutlass.Int32(4))
    wq = sm_warp % cutlass.Int32(4)
    wl = tidx % cutlass.Int32(32)
    half = wl // cutlass.Int32(16)
    row = wq * cutlass.Int32(16) + wl % cutlass.Int32(16)
    tmem_base = tmem_ptr_i32.load()
    lane_row = (wq * cutlass.Int32(32)) << cutlass.Int32(16)
    s_base = tmem_base + grp * cutlass.Int32(TILE_N) + lane_row
    o_addr = tmem_base + cutlass.Int32(ROWS_O_OFF) + grp * cutlass.Int32(ROWS_LANE16) + lane_row
    p_base = tmem_base + cutlass.Int32(ROWS_P_OFF) + grp * cutlass.Int32(ROWS_LANE16) + lane_row

    if cutlass.const_expr(use_pdl):
        wait_on_dependent_grids()
    scale_log2 = scale_log2 * cutlass.Float32(cutlass.make_array_view(descale_q_t)[0]) * cutlass.Float32(cutlass.make_array_view(descale_k_t)[0])
    value_scale = cutlass.Float32(cutlass.make_array_view(descale_v_t)[0]) * _s_gain(scale_s_t, descale_s_t) * cutlass.Float32(2.0**-P_CAST_LOG2_SCALE)
    output_scale = cutlass.Float32(1.0)
    if cutlass.const_expr(scale_o_t is not None):
        output_scale = cutlass.Float32(cutlass.make_array_view(scale_o_t)[0])
    amax_local = cutlass.Float32(0.0)
    NEG_INF = cutlass.Float32(float("-inf"))
    ZERO = cutlass.Float32(0.0)
    # The row max runs on raw scores: a negative Q / K descale makes the scaled maximum the raw minimum, so the fold takes
    # max(sign * s) and the running max scales it by |scale_log2|; a masked key holds the raw value the scale maps to -inf.
    # A zero scale becomes ZERO_SCALE_STAND_IN, so a masked key stays -inf.
    scale_log2 = _select_f32(scale_log2 == ZERO, cutlass.Float32(ZERO_SCALE_STAND_IN), scale_log2)
    neg_scale = scale_log2 < ZERO
    scale_abs = _select_f32(neg_scale, -scale_log2, scale_log2)
    mask_val = _select_f32(neg_scale, -NEG_INF, NEG_INF)
    if cutlass.const_expr(sched is None):
        amax_local, _n_mine, _n_tiles = _rows_softmax_unit(
            bars,
            xch_smem,
            o_tensor,
            lse_tensor,
            seq_kv_lens_tensor,
            seq_q_lens_addr,
            seqlen_q,
            seqlen_kv,
            n_batch,
            head_idx,
            batch_idx,
            split_idx,
            tok0,
            scale_log2,
            value_scale,
            output_scale,
            amax_local,
            neg_scale,
            scale_abs,
            mask_val,
            tmem_base,
            s_base,
            o_addr,
            p_base,
            lane_row,
            tidx,
            grp,
            wq,
            wl,
            half,
            row,
            cutlass.Int32(0),
            cutlass.Int32(0),
            cutlass.Int32(0),
            amax_o_tensor,
            sinks_tensor,
            dsm_o,
            dsm_lse,
            dsm_bar,
            final_o_tensor,
            final_lse_tensor,
            stage_smem,
            reduce_follows,
            False,
        )
    else:
        # This group's tiles in the CTA's earlier units, its earlier units that had a tile, and all its earlier units.
        j_grp = cutlass.Int32(0)
        live_units = cutlass.Int32(0)
        unit = cutlass.Int32(0)
        sched_state = PipelineState.start()
        valid = cutlass.Int32(1)
        while valid > cutlass.Int32(0):
            _rows_credit(sched, sched_state)
            amax_local, n_mine, n_tiles = _rows_softmax_unit(
                bars,
                xch_smem,
                o_tensor,
                lse_tensor,
                seq_kv_lens_tensor,
                seq_q_lens_addr,
                seqlen_q,
                seqlen_kv,
                n_batch,
                head_idx,
                batch_idx,
                split_idx,
                tok0,
                scale_log2,
                value_scale,
                output_scale,
                amax_local,
                neg_scale,
                scale_abs,
                mask_val,
                tmem_base,
                s_base,
                o_addr,
                p_base,
                lane_row,
                tidx,
                grp,
                wq,
                wl,
                half,
                row,
                j_grp,
                live_units,
                unit,
                amax_o_tensor,
                sinks_tensor,
                dsm_o,
                dsm_lse,
                dsm_bar,
                final_o_tensor,
                final_lse_tensor,
                stage_smem,
                reduce_follows,
                True,
            )
            j_grp = j_grp + n_mine
            if n_tiles > cutlass.Int32(0):
                live_units = live_units + cutlass.Int32(1)
            unit = unit + cutlass.Int32(1)
            head_idx, tok0, batch_idx, split_idx, valid = _rows_next_unit(sched, sched_state, n_tok_units)
            sched_state = advance(sched_state, ROWS_SCHED_STAGES)
    if cutlass.const_expr(SPLIT_KV == 1 and amax_o_tensor is not None):
        amax_warp = _warp_reduce_max(amax_local)
        if wl == cutlass.Int32(0):
            amax_ptr = Pointer(amax_o_tensor.iterator.raw_ptr(), dtype=cutlass.Int32)
            nvvm.atomicrmw(nvvm.AtomicOp.MAX, amax_ptr, amax_warp.bitcast(cutlass.Int32))
    if cutlass.const_expr(not reduce_follows):
        bars.mb_tmem_dealloc.arrive()


@cute.jit
def _rows_kernel_body(
    sQ_raw,
    sKV_raw,
    warp_idx,
    tidx,
    head_idx,
    tok0,
    batch_idx,
    split_idx,
    tma_q_desc,
    tma_k_desc,
    tma_v_desc,
    o_tensor,
    lse_tensor,
    seq_kv_lens_tensor,
    seqlen_q,
    seqlen_kv,
    n_batch,
    scale_softmax_log2,
    descale_q_t,
    descale_k_t,
    descale_v_t,
    scale_o_t,
    amax_o_tensor,
    seq_q_lens_addr,
    block_table_tensor,
    block_table_v_tensor,
    paged_hnd: cutlass.Constexpr[bool],
    use_pdl: cutlass.Constexpr[bool],
    descale_s_t,
    scale_s_t,
    sinks_tensor=None,
    final_o_tensor: Optional[cute.Tensor] = None,
    final_lse_tensor: Optional[cute.Tensor] = None,
    n_tok_units=None,
):
    """The 64-row body's shared memory, barriers and warp roles: SOFTMAX_WARPS softmax warps (two groups), the MMA warp and the
    TMA warp. Under the in-launch reduction (``final_o_tensor``) the CTA runs its launch unit only and the reduce slab has its
    own bytes; a persistent build (ROWS_PERSIST) adds the scheduler warp, its response slots, and a second Q stage and row
    exchange."""
    n_bufs = 1
    sched = None
    if cutlass.const_expr(final_o_tensor is None and ROWS_PERSIST):
        n_bufs = ROWS_PERSIST_BUFS
        sched = Sched(
            mb_scheduler=cutlass.Array(cutlass.Int64, ROWS_SCHED_STAGES, alignment=16, space=cutlass.AddressSpace.smem),
            mb_read_tile_id=cutlass.Array(cutlass.Int64, ROWS_SCHED_STAGES, alignment=16, space=cutlass.AddressSpace.smem),
            # A 16-byte response per stage, at a stride of 8 words.
            tile_id_smem=cutlass.Array(cutlass.Int32, ROWS_SCHED_STAGES * 8, alignment=16, space=cutlass.AddressSpace.smem),
            bidx_init=cutlass.Int32(0),
            bidy_init=batch_idx,
            bidz_init=split_idx,
        )
    xch_smem = cutlass.Array(cutlass.Float32, ROWS_XCH_WORDS * n_bufs, alignment=16, space=cutlass.AddressSpace.smem)
    dsm_lse = None
    dsm_bar = None
    dsm_o = None
    if cutlass.const_expr(final_o_tensor is not None):
        if cutlass.const_expr(_ROWS_REDUCE_SMEM_BYTES > _SMEM_BUDGET_BYTES):
            raise ValueError(
                f"decode_d128_fp8: the 64-row body's reduce slab ({DSM_O_WORDS * 4} B) does not fit beside {STAGES} K/V stages "
                f"({_ROWS_REDUCE_SMEM_BYTES} of {_SMEM_BUDGET_BYTES} B)"
            )
        dsm_o = cutlass.Array(cutlass.Uint8, DSM_O_WORDS * 4, alignment=16, space=cutlass.AddressSpace.smem)
        dsm_lse = cutlass.Array(cutlass.Float32, DSM_LSE_WORDS, alignment=16, space=cutlass.AddressSpace.smem)
        dsm_bar = MBarrier(cutlass.Array(cutlass.Int64, 1, alignment=16, space=cutlass.AddressSpace.smem), stages=1, init_count=1, producer=Producer.TMA_LOAD)
    tmem_ptr_i32 = cutlass.Array(cutlass.Int32, 1, alignment=16, space=cutlass.AddressSpace.smem)
    sQ = SmemTile(
        base=sQ_raw,
        elems_per_stage=qBufferElems,
        stages=n_bufs,
        leading_byte_offset=0,
        stride_byte_offset=STRIDE_BYTE_OFFSET_QK,
        layout=SMEM_LAYOUT_QK,
        tma_loads_per_tile=QK_ITERS,
        tma_granu_elems=GRANU_ELEMS,
        tma_subtile_stride_elems=N_Q * GRANU_ELEMS,
    )
    sK = SmemTile(
        base=sKV_raw,
        elems_per_stage=kvBufferElems,
        stages=STAGES,
        leading_byte_offset=0,
        stride_byte_offset=STRIDE_BYTE_OFFSET_QK,
        layout=SMEM_LAYOUT_QK,
        tma_loads_per_tile=QK_ITERS,
        tma_granu_elems=GRANU_ELEMS,
        tma_subtile_stride_elems=TILE_N * GRANU_ELEMS,
    )
    sVt = SmemTile(
        base=sKV_raw,
        elems_per_stage=kvBufferElems,
        stages=STAGES,
        leading_byte_offset=LEADING_BYTE_OFFSET_VT,
        stride_byte_offset=STRIDE_BYTE_OFFSET_VT,
        layout=SMEM_LAYOUT_QK,
        tma_loads_per_tile=VO_ITERS,
        tma_granu_elems=GRANU_ELEMS,
        tma_subtile_stride_elems=TILE_N * GRANU_ELEMS,
    )
    bars = make_rows_bars(n_bufs, sched is not None)
    if warp_idx == 0:
        if nvvm.elect_sync():
            for qs in cutlass.range_constexpr(n_bufs):
                bars.mb_q_full[qs].init()
                if cutlass.const_expr(sched is not None):
                    bars.mb_q_empty[qs].init()
            if cutlass.const_expr(sched is not None):
                for st in cutlass.range_constexpr(ROWS_SCHED_STAGES):
                    nvvm.mbarrier_init(sched.mb_scheduler.subview(st), 1)
                    nvvm.mbarrier_init(sched.mb_read_tile_id.subview(st), ROWS_SCHED_CREDITS)
            for s in cutlass.range_constexpr(STAGES):
                bars.mb_kv_full[s].init()
                bars.mb_kv_empty[s].init()
            for g in cutlass.range_constexpr(4):
                bars.mb_s_full[g].init()
            for g in cutlass.range_constexpr(2):
                bars.mb_p_full[g].init()
                bars.mb_o_done[g].init()
            bars.mb_o_full.init()
            bars.mb_tmem_dealloc.init()
            if cutlass.const_expr(final_o_tensor is not None):
                # This chunk's slice arrives from every other chunk by bulk copy (its own block is stored in place), and every
                # chunk's 64 LSEs, its own included, by st.async: (SPLIT_KV - 1) x a whole slice of d columns x 64 rows + SPLIT_KV x
                # 64 words.
                dsm_v = cutlass.const_expr(final_o_tensor.shape[3])
                slice_v = _dsm_slice(dsm_v)
                n_own = cute.math.min(cute.math.max(cutlass.Int32(dsm_v) - split_idx * cutlass.Int32(slice_v), cutlass.Int32(0)), cutlass.Int32(slice_v))
                dsm_bar.init()
                if n_own > cutlass.Int32(0):
                    dsm_bar.arrive(n_bytes=cutlass.Int32(((SPLIT_KV - 1) * slice_v + SPLIT_KV) * DSM_COLS * 4))
    if cutlass.const_expr(Q_BOX_ROWS < N_Q):
        # Zero the Q rows the TMA box does not cover (a head group that does not divide 64) in every Q stage, so their scores stay
        # finite; the TMA box never writes them.
        if warp_idx < SOFTMAX_WARPS:
            zero4 = cutlass.Vector.from_elements(tuple(cutlass.Int32(0) for _ in range(4)), cutlass.Int32)
            tail_chunks = (N_Q - Q_BOX_ROWS) * 8
            for it in cutlass.range_constexpr((QK_ITERS * tail_chunks + SOFTMAX_LANES - 1) // SOFTMAX_LANES):
                chunk = cutlass.Int32(it * SOFTMAX_LANES) + tidx
                if chunk < cutlass.Int32(QK_ITERS * tail_chunks):
                    sub = chunk // cutlass.Int32(tail_chunks)
                    within = chunk % cutlass.Int32(tail_chunks)
                    elem_off = sub * cutlass.Int32(N_Q * GRANU_ELEMS) + cutlass.Int32(Q_BOX_ROWS * GRANU_ELEMS) + within * cutlass.Int32(16 // BPE)
                    for qs in cutlass.range_constexpr(n_bufs):
                        Pointer(sQ_raw.subview(elem_off + cutlass.Int32(qs * qBufferElems)).data_ptr(), dtype=cutlass.Int32).store(zero4, alignment=16)
            nvvm.fence_proxy("async.shared", space="cta")
    nvvm.fence_mbarrier_init()
    nvvm.barrier_cta_sync()
    if cutlass.const_expr(final_o_tensor is not None):
        # Publishes this CTA's mbarrier init to the cluster before any peer's copy completes on it (waited before the sends).
        nvvm.barrier_cluster_arrive_relaxed_aligned()
    if warp_idx < SOFTMAX_WARPS:
        _rows_softmax(
            tmem_ptr_i32,
            bars,
            xch_smem,
            o_tensor,
            lse_tensor,
            seq_kv_lens_tensor,
            seq_q_lens_addr,
            seqlen_q,
            seqlen_kv,
            n_batch,
            head_idx,
            batch_idx,
            split_idx,
            tok0,
            scale_softmax_log2,
            descale_q_t,
            descale_k_t,
            descale_v_t,
            scale_o_t,
            amax_o_tensor,
            use_pdl=use_pdl,
            descale_s_t=descale_s_t,
            scale_s_t=scale_s_t,
            sinks_tensor=sinks_tensor,
            reduce_follows=final_o_tensor is not None,
            dsm_o=dsm_o,
            dsm_lse=dsm_lse,
            dsm_bar=dsm_bar,
            final_o_tensor=final_o_tensor,
            final_lse_tensor=final_lse_tensor,
            stage_smem=sKV_raw,
            sched=sched,
            n_tok_units=n_tok_units,
        )
    elif warp_idx == MMA_WARP_ID:
        _rows_mma(
            sQ,
            sK,
            sVt,
            tmem_ptr_i32,
            bars,
            seq_kv_lens_tensor,
            seq_q_lens_addr,
            seqlen_q,
            seqlen_kv,
            batch_idx,
            split_idx,
            tok0,
            use_pdl=use_pdl,
            sched=sched,
            n_tok_units=n_tok_units,
        )
    elif warp_idx == TMALDG_WARP_ID:
        nvvm.prefetch_tensormap(tma_q_desc.get_ptr())
        nvvm.prefetch_tensormap(tma_k_desc.get_ptr())
        nvvm.prefetch_tensormap(tma_v_desc.get_ptr())
        _rows_tmaldg(
            tma_q_desc,
            tma_k_desc,
            tma_v_desc,
            sQ,
            sK,
            bars,
            seq_kv_lens_tensor,
            seq_q_lens_addr,
            seqlen_q,
            seqlen_kv,
            head_idx,
            batch_idx,
            split_idx,
            tok0,
            block_table_tensor=block_table_tensor,
            block_table_v_tensor=block_table_v_tensor,
            paged_hnd=paged_hnd,
            use_pdl=use_pdl,
            sched=sched,
            n_tok_units=n_tok_units,
            split_amax=amax_o_tensor if cutlass.const_expr(SPLIT_KV > 1) else None,
        )
    elif warp_idx == ROWS_SCHED_WARP_ID:
        if cutlass.const_expr(sched is not None):
            scheduler_warp_loop(sched, ROWS_SCHED_STAGES, True, 1)
    if cutlass.const_expr(final_o_tensor is not None):
        if warp_idx >= SOFTMAX_WARPS:
            # The MMA and TMA warps close their cluster-barrier phase (the softmax warps waited before their sends), then join the
            # exit rendezvous the softmax warps arrive on in their fold.
            nvvm.barrier_cluster_wait_aligned()
            nvvm.barrier_cluster_arrive_relaxed_aligned()
            nvvm.barrier_cluster_wait_aligned()


@cute.kernel
def _kernel(
    tma_q_desc: cutlass.GridConstant[tmap.TensorMap],
    tma_k_desc: cutlass.GridConstant[tmap.TensorMap],
    tma_v_desc: cutlass.GridConstant[tmap.TensorMap],
    o_tensor: cute.Tensor,
    lse_tensor: Optional[cute.Tensor],
    sinks_tensor: cute.Tensor,
    seq_kv_lens_tensor: cute.Tensor,
    seqlen_q: cutlass.Int32,
    seqlen_kv: cutlass.Int32,
    n_batch: cutlass.Int32,
    scale_softmax_log2: cutlass.Float32,
    descale_q_t: cute.Tensor,
    descale_k_t: cute.Tensor,
    descale_v_t: cute.Tensor,
    scale_o_t: Optional[cute.Tensor],
    amax_o_tensor: Optional[cute.Tensor],
    # Dense padded-Q trim: (B,)-int32 per-batch Q lengths by address; 0 (unread)
    # unless CFG.SEQ_Q_LENS_PRESENT.
    seq_q_lens_addr: cutlass.Int64 = 0,
    # Token units per (head group, batch, split): ceil(S_q / Q_BOX_TOKENS), derived by the host entry.
    n_tok_units: cutlass.Int32 = 1,
    # Paged KV: [B, max_pages] int32 page ids for K and V; None unless CFG.PAGED_KV.
    block_table_tensor: Optional[cute.Tensor] = None,
    block_table_v_tensor: Optional[cute.Tensor] = None,
    paged_hnd: cutlass.Constexpr[bool] = False,
    # Programmatic dependent launch (the launch attribute is set by the host entry under the same flag): each role waits on the
    # dependent grid right after its own prologue and before its first global read, and the TMA role releases the dependent grid.
    use_pdl: cutlass.Constexpr[bool] = False,
    rz_arg: cutlass.Int32 = 0,
    descale_s_t: Optional[cute.Tensor] = None,
    scale_s_t: Optional[cute.Tensor] = None,
    # In-launch reduction (compile(cluster_combine=True)): the caller's final O [B, S_q, H_q, d_v] and Stats [B, H_q, S_q].
    final_o_tensor: Optional[cute.Tensor] = None,
    final_lse_tensor: Optional[cute.Tensor] = None,
) -> None:
    rz = release_zero(rz_arg)
    # The following combine owns the reduction; one producer initializes it.
    if cutlass.const_expr(SPLIT_KV > 1 and amax_o_tensor is not None):
        if cutlass.const_expr(use_pdl):
            # The store would race a predecessor still reading Amax.
            wait_on_dependent_grids()
        _initialize_split_amax(amax_o_tensor)
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    tidx, _, _ = cute.arch.thread_idx()
    # One launch CTA per unit: x = (KV-head group (packed) or Q head (unpacked)) x token unit, y = batch, z = split. The token
    # unit is the fast index of x, so one group's units are launched together. A persistent 64-row CTA goes on to the units
    # cluster launch control hands it.
    head_idx = cute.arch.block_idx()[0] // n_tok_units
    tok0 = (cute.arch.block_idx()[0] % n_tok_units) * cutlass.Int32(Q_BOX_TOKENS)
    batch_idx = cute.arch.block_idx()[1]
    split_idx = cute.arch.block_idx()[2]

    q_elems = qBufferElems
    if cutlass.const_expr(ROWS and final_o_tensor is None and ROWS_PERSIST):
        q_elems = qBufferElems * ROWS_PERSIST_BUFS
    sQ_raw = cutlass.Array(STORAGE_DTYPE, q_elems, alignment=1024, space=cutlass.AddressSpace.smem)
    sKV_raw = cutlass.Array(STORAGE_DTYPE, STAGES * kvBufferElems, alignment=1024, space=cutlass.AddressSpace.smem)
    if cutlass.const_expr(ROWS):
        _rows_kernel_body(
            sQ_raw,
            sKV_raw,
            warp_idx,
            tidx,
            head_idx,
            tok0,
            batch_idx,
            split_idx,
            tma_q_desc,
            tma_k_desc,
            tma_v_desc,
            o_tensor,
            lse_tensor,
            seq_kv_lens_tensor,
            seqlen_q,
            seqlen_kv,
            n_batch,
            scale_softmax_log2,
            descale_q_t,
            descale_k_t,
            descale_v_t,
            scale_o_t,
            amax_o_tensor,
            seq_q_lens_addr,
            block_table_tensor,
            block_table_v_tensor,
            paged_hnd,
            use_pdl,
            descale_s_t,
            scale_s_t,
            sinks_tensor,
            final_o_tensor=final_o_tensor,
            final_lse_tensor=final_lse_tensor,
            n_tok_units=n_tok_units,
        )
        return
    sP_raw = cutlass.Array(cutlass.Int32, P_SLOTS * pBufferWords, alignment=1024, space=cutlass.AddressSpace.smem)
    mred_smem = cutlass.Array(cutlass.Int32, MAX_RED_WORDS, alignment=16, space=cutlass.AddressSpace.smem)
    red_smem = cutlass.Array(cutlass.Float32, RED_WORDS, alignment=16, space=cutlass.AddressSpace.smem)
    tmem_ptr_i32 = cutlass.Array(cutlass.Int32, 1, alignment=16, space=cutlass.AddressSpace.smem)
    dsm_o = None
    dsm_lse = None
    dsm_bar = None
    if cutlass.const_expr(final_o_tensor is not None):
        if cutlass.const_expr(DSM_ON_RING):
            # The K/V ring's bytes, free once the last BMM2 has landed (the softmax warps' cluster arrive follows that wait).
            assert DSM_O_WORDS * 4 <= STAGES * kvBufferElems, "the DSMEM partial slab must fit in the K/V ring"
            dsm_o = sKV_raw
        else:
            dsm_o = cutlass.Array(cutlass.Uint8, DSM_O_WORDS * 4, alignment=16, space=cutlass.AddressSpace.smem)
        dsm_lse = cutlass.Array(cutlass.Float32, DSM_LSE_WORDS, alignment=16, space=cutlass.AddressSpace.smem)
        dsm_bar = MBarrier(cutlass.Array(cutlass.Int64, 1, alignment=16, space=cutlass.AddressSpace.smem), stages=1, init_count=1, producer=Producer.TMA_LOAD)

    # Q^T: the K-major B operand of BMM1 (N_Q rows x TILE_K), one TMA sub-tile
    # (N_Q rows x 128 B) per 128-element FP8 head-dim granule.
    sQ = SmemTile(
        base=sQ_raw,
        elems_per_stage=qBufferElems,
        stages=1,
        leading_byte_offset=0,
        stride_byte_offset=STRIDE_BYTE_OFFSET_QK,
        layout=SMEM_LAYOUT_QK,
        tma_loads_per_tile=QK_ITERS,
        tma_granu_elems=GRANU_ELEMS,
        tma_subtile_stride_elems=N_Q * GRANU_ELEMS,
    )
    # The K/V ring, seen as the K-major A operand of BMM1 (TILE_N rows x TILE_K) ...
    sK = SmemTile(
        base=sKV_raw,
        elems_per_stage=kvBufferElems,
        stages=STAGES,
        leading_byte_offset=0,
        stride_byte_offset=STRIDE_BYTE_OFFSET_QK,
        layout=SMEM_LAYOUT_QK,
        tma_loads_per_tile=QK_ITERS,
        tma_granu_elems=GRANU_ELEMS,
        tma_subtile_stride_elems=TILE_N * GRANU_ELEMS,
    )
    # ... and as the MN-major A operand of BMM2 (V^T: d contiguous, LBO steps
    # the 128-wide d atoms).  Same storage, different descriptor.
    sVt = SmemTile(
        base=sKV_raw,
        elems_per_stage=kvBufferElems,
        stages=STAGES,
        leading_byte_offset=LEADING_BYTE_OFFSET_VT,
        stride_byte_offset=STRIDE_BYTE_OFFSET_VT,
        layout=SMEM_LAYOUT_QK,
        tma_loads_per_tile=VO_ITERS,
        tma_granu_elems=GRANU_ELEMS,
        tma_subtile_stride_elems=TILE_N * GRANU_ELEMS,
    )
    # P^T: the K-major B operand of BMM2, P_SLOTS buffers of N_Q column rows.
    sP = SmemTile(
        base=sP_raw,
        elems_per_stage=pBufferWords,
        stages=P_SLOTS,
        leading_byte_offset=0,
        stride_byte_offset=STRIDE_BYTE_OFFSET_P,
        layout=SMEM_LAYOUT_P,
    )

    bars = make_decode_bars()

    if warp_idx == 0:
        if nvvm.elect_sync():
            bars.mb_q_full.init()
            for s in cutlass.range_constexpr(STAGES):
                bars.mb_kv_full[s].init()
                bars.mb_kv_empty[s].init()
            for p in cutlass.range_constexpr(S_SLOTS):
                bars.mb_s_full[p].init()
                bars.mb_s_empty[p].init()
            for p in cutlass.range_constexpr(2):
                bars.mb_p_full[p].init()
                bars.mb_bmm2_done[p].init()
            bars.mb_tmem_dealloc.init()
            if cutlass.const_expr(final_o_tensor is not None):
                # This chunk's slice arrives from every chunk (itself included): SPLIT_KV x (its d columns x COLS + COLS) words.
                dsm_v = cutlass.const_expr(final_o_tensor.shape[3])
                slice_v = _dsm_slice(dsm_v)
                n_own = cute.math.min(cute.math.max(cutlass.Int32(dsm_v) - split_idx * cutlass.Int32(slice_v), cutlass.Int32(0)), cutlass.Int32(slice_v))
                dsm_bar.init()
                if n_own > cutlass.Int32(0):
                    dsm_bar.arrive(n_bytes=(n_own + cutlass.Int32(1)) * cutlass.Int32(DSM_COLS * 4 * SPLIT_KV))

    if cutlass.const_expr(Q_BOX_ROWS < N_Q):
        # Zero the Q^T tail rows the TMA box does not cover (a head group that
        # does not divide N_Q), so their never-stored columns stay finite.
        if warp_idx < SOFTMAX_WARPS:
            zero4 = cutlass.Vector.from_elements(tuple(cutlass.Int32(0) for _ in range(4)), cutlass.Int32)
            tail_chunks = (N_Q - Q_BOX_ROWS) * 8  # 16 B chunks per sub-tile
            for it in cutlass.range_constexpr((QK_ITERS * tail_chunks + SOFTMAX_LANES - 1) // SOFTMAX_LANES):
                chunk = cutlass.Int32(it * SOFTMAX_LANES) + tidx
                if chunk < cutlass.Int32(QK_ITERS * tail_chunks):
                    sub = chunk // cutlass.Int32(tail_chunks)
                    within = chunk % cutlass.Int32(tail_chunks)
                    elem_off = sub * cutlass.Int32(N_Q * GRANU_ELEMS) + cutlass.Int32(Q_BOX_ROWS * GRANU_ELEMS) + within * cutlass.Int32(16 // BPE)
                    Pointer(sQ_raw.subview(elem_off).data_ptr(), dtype=cutlass.Int32).store(zero4, alignment=16)
            nvvm.fence_proxy("async.shared", space="cta")

    if warp_idx < SOFTMAX_WARPS:
        if cutlass.const_expr(COL_GROUPS * COLS < N_Q):
            # The MMA columns past the live ones read zero P^T rows; softmax never writes them.
            zero4 = cutlass.Vector.from_elements(tuple(cutlass.Int32(0) for _ in range(4)), cutlass.Int32)
            dead_chunks = (N_Q - COL_GROUPS * COLS) * P_ROW_BYTES // 16
            for it in cutlass.range_constexpr((P_SLOTS * dead_chunks + SOFTMAX_LANES - 1) // SOFTMAX_LANES):
                chunk = cutlass.Int32(it * SOFTMAX_LANES) + tidx
                if chunk < cutlass.Int32(P_SLOTS * dead_chunks):
                    slot = chunk // cutlass.Int32(dead_chunks)
                    offset = (
                        slot * cutlass.Int32(pBufferWords)
                        + cutlass.Int32(COL_GROUPS * COLS * P_ROW_BYTES // 4)
                        + (chunk % cutlass.Int32(dead_chunks)) * cutlass.Int32(4)
                    )
                    Pointer(sP_raw.subview(offset).data_ptr(), dtype=cutlass.Int32).store(zero4, alignment=16)
            nvvm.fence_proxy("async.shared", space="cta")
        # Arm every max-key slot (one word per lane): the first MAX_RED_SLOTS tiles find them at the smallest key.
        if tidx < cutlass.Int32(MAX_RED_WORDS):
            (Pointer(mred_smem.data_ptr(), dtype=cutlass.Int32) + tidx).store(cutlass.Int32(INT32_MIN))

    nvvm.fence_mbarrier_init()
    nvvm.barrier_cta_sync()
    if cutlass.const_expr(final_o_tensor is not None):
        if cutlass.const_expr(not DSM_ON_RING):
            # Publishes this CTA's mbarrier init to the cluster before any peer's st.async completes on it (waited before the sends).
            nvvm.barrier_cluster_arrive_relaxed_aligned()
        elif warp_idx >= SOFTMAX_WARPS:
            # The softmax warps arrive after their last BMM2 (the reduce slab aliases the K/V ring).
            nvvm.barrier_cluster_arrive_relaxed_aligned()

    if warp_idx < SOFTMAX_WARPS:
        _softmax_warp_group(
            tmem_ptr_i32=tmem_ptr_i32,
            bars=bars,
            red_smem=red_smem,
            mred_smem=mred_smem,
            sP_raw=sP_raw,
            o_tensor=o_tensor,
            lse_tensor=lse_tensor,
            sinks_tensor=sinks_tensor,
            seq_kv_lens_tensor=seq_kv_lens_tensor,
            seq_q_lens_addr=seq_q_lens_addr,
            seqlen_q=seqlen_q,
            seqlen_kv=seqlen_kv,
            n_batch=n_batch,
            head_idx=head_idx,
            batch_idx=batch_idx,
            split_idx=split_idx,
            tok0=tok0,
            scale_log2=scale_softmax_log2,
            descale_q_t=descale_q_t,
            descale_k_t=descale_k_t,
            descale_v_t=descale_v_t,
            scale_o_t=scale_o_t,
            amax_o_tensor=amax_o_tensor,
            rz=rz,
            use_pdl=use_pdl,
            descale_s_t=descale_s_t,
            scale_s_t=scale_s_t,
            reduce_follows=final_o_tensor is not None,
            dsm_o=dsm_o,
            dsm_lse=dsm_lse,
            dsm_bar=dsm_bar,
            final_o_tensor=final_o_tensor,
            final_lse_tensor=final_lse_tensor,
        )
    elif warp_idx == MMA_WARP_ID:
        _mma_warp_group(
            sQ=sQ,
            sK=sK,
            sVt=sVt,
            sP=sP,
            tmem_ptr_i32=tmem_ptr_i32,
            bars=bars,
            seq_kv_lens_tensor=seq_kv_lens_tensor,
            seq_q_lens_addr=seq_q_lens_addr,
            seqlen_q=seqlen_q,
            seqlen_kv=seqlen_kv,
            batch_idx=batch_idx,
            split_idx=split_idx,
            tok0=tok0,
            use_pdl=use_pdl,
        )
    elif warp_idx == TMALDG_WARP_ID:
        nvvm.prefetch_tensormap(tma_q_desc.get_ptr())
        nvvm.prefetch_tensormap(tma_k_desc.get_ptr())
        nvvm.prefetch_tensormap(tma_v_desc.get_ptr())
        _tmaldg_warp_group(
            tma_q_desc=tma_q_desc,
            tma_k_desc=tma_k_desc,
            tma_v_desc=tma_v_desc,
            sQ=sQ,
            sKV=sK,
            bars=bars,
            seq_kv_lens_tensor=seq_kv_lens_tensor,
            seq_q_lens_addr=seq_q_lens_addr,
            seqlen_q=seqlen_q,
            seqlen_kv=seqlen_kv,
            head_idx=head_idx,
            batch_idx=batch_idx,
            split_idx=split_idx,
            tok0=tok0,
            block_table_tensor=block_table_tensor,
            block_table_v_tensor=block_table_v_tensor,
            paged_hnd=paged_hnd,
            use_pdl=use_pdl,
        )

    if cutlass.const_expr(final_o_tensor is not None):
        if warp_idx >= SOFTMAX_WARPS:
            # The MMA and TMA warps close their cluster-barrier phase; the softmax warps waited before their sends.
            nvvm.barrier_cluster_wait_aligned()


_kernel.set_name_prefix("cudnn")


@cute.jit
def _host(
    q_tensor: cute.Tensor,
    k_tensor: cute.Tensor,
    v_tensor: cute.Tensor,
    o_tensor: cute.Tensor,
    lse_tensor: Optional[cute.Tensor],
    sinks_tensor: cute.Tensor,
    seq_kv_lens_tensor: cute.Tensor,
    o_desc_words: cute.Tensor,
    problem_size: Tuple[int, int, int, int, int, int],
    scale_softmax_log2: cutlass.Float32,
    o_scale_fused: cutlass.Float32,
    n_thd_units: cutlass.Int32,
    descale_q_t: cute.Tensor,
    descale_k_t: cute.Tensor,
    descale_v_t: cute.Tensor,
    scale_o_t: Optional[cute.Tensor],
    amax_o_tensor: Optional[cute.Tensor],
    seq_q_lens_addr: cutlass.Int64,
    thd_q_lens_tensor: Optional[cute.Tensor] = None,
    thd_kv_lens_tensor: Optional[cute.Tensor] = None,
    thd_lens_form: Optional[cutlass.Int32] = None,
    o_partial_f32: Optional[cute.Tensor] = None,
    block_table_tensor: Optional[cute.Tensor] = None,
    block_table_v_tensor: Optional[cute.Tensor] = None,
    paged_hnd_prepared: cutlass.Constexpr[bool] = False,
    prepared: cutlass.Constexpr[bool] = True,
    descale_s_t: Optional[cute.Tensor] = None,
    scale_s_t: Optional[cute.Tensor] = None,
    use_pdl: cutlass.Constexpr[bool] = False,
    stream: _cuda_driver.CUstream = None,
    final_o_ptr: Optional[cute.Pointer] = None,
    final_lse_ptr: Optional[cute.Pointer] = None,
    final_o_strides: Optional[Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64]] = None,
    final_lse_strides: Optional[Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64]] = None,
):
    B, QH, KH, SQ, SKV, _ = problem_size
    paged_hnd = paged_hnd_prepared
    # Q^T box: Q_BOX_TOKENS tokens x HEADS_PER_TILE heads of one KV group, row =
    # token * G + head (the packed-row convention); rows past S_q zero-fill.
    box_q = (1, Q_BOX_TOKENS, HEADS_PER_TILE, GRANU_ELEMS)
    box_kv = (1, KV_BOX_ROWS, 1, GRANU_ELEMS)
    stride_order = (3, 2, 1, 0)
    kv_stride_order = (3, 1, 2, 0) if paged_hnd else stride_order

    def _tma_swz(byte_w: int):
        return tmap.TensorMapSwizzle.s128b if byte_w == 128 else tmap.TensorMapSwizzle.s64b if byte_w == 64 else tmap.TensorMapSwizzle.s32b

    def _create_tma_desc(tensor: cute.Tensor, box_dims, swizzle, order=stride_order):
        return tmap.create_tensor_map_tiled(
            global_address=tensor.iterator.toint(),
            dtype=tensor.element_type,
            global_dims=tuple(tensor.shape[i] for i in order),
            global_strides=tuple(cutlass.Int64(tensor.stride[i]) * tensor.element_type.width // 128 for i in order[1:]),
            box_dims=tuple(box_dims[i] for i in order),
            swizzle=swizzle,
            l2_promotion=tmap.TensorMapL2Promotion.l2_128b,
        )

    tma_q_desc = _create_tma_desc(q_tensor, box_q, _tma_swz(CFG.Q_SWZ_BYTES))
    tma_k_desc = _create_tma_desc(k_tensor, box_kv, _tma_swz(CFG.K_SWZ_BYTES), kv_stride_order)
    tma_v_desc = _create_tma_desc(v_tensor, box_kv, _tma_swz(CFG.V_SWZ_BYTES), kv_stride_order)

    # Token units: ceil(SQ / Q_BOX_TOKENS) CTAs per (head group, batch, split), the unit the fast index of x.
    n_tok_units = (cutlass.Int32(SQ) + cutlass.Int32(Q_BOX_TOKENS - 1)) // cutlass.Int32(Q_BOX_TOKENS)
    grid_shape = ((QH // HEADS_PER_TILE) * n_tok_units, B, SPLIT_KV)

    kernel_args = (
        tma_q_desc,
        tma_k_desc,
        tma_v_desc,
        o_tensor,
        lse_tensor,
        sinks_tensor,
        seq_kv_lens_tensor,
        cutlass.Int32(SQ),
        cutlass.Int32(SKV),
        cutlass.Int32(B),
        scale_softmax_log2,
        descale_q_t,
        descale_k_t,
        descale_v_t,
        scale_o_t,
        amax_o_tensor,
        seq_q_lens_addr,
        n_tok_units,
    )

    # In-launch reduction: the caller's final O / Stats in their own strides (the partial slabs stay on o_tensor / lse_tensor).
    final_o_tensor = None
    final_lse_tensor = None
    if cutlass.const_expr(final_o_ptr is not None):
        final_o_tensor = cute.make_tensor(final_o_ptr, cute.make_layout((B, SQ, QH, o_tensor.shape[3]), stride=(*final_o_strides, 1)))
        if cutlass.const_expr(final_lse_ptr is not None):
            final_lse_tensor = cute.make_tensor(final_lse_ptr, cute.make_layout((B, QH, SQ), stride=final_lse_strides))

    _kernel(
        *kernel_args,
        block_table_tensor,
        block_table_v_tensor,
        paged_hnd,
        use_pdl,
        cutlass.Int32(0),
        descale_s_t=descale_s_t,
        scale_s_t=scale_s_t,
        final_o_tensor=final_o_tensor,
        final_lse_tensor=final_lse_tensor,
    ).launch(
        grid=grid_shape,
        block=[CFG.THREADS_PER_CTA, 1, 1],
        cluster=(1, 1, SPLIT_KV) if cutlass.const_expr(final_o_ptr is not None) else (1, 1, 1),
        stream=stream,
        # Two 320-thread CTAs per SM need <= 96 registers a thread; the FP8-O AMAX epilogue otherwise compiles past it,
        # leaving one CTA resident and a short walk with nothing to overlap. A D256 unit is built for its residency too.
        min_blocks_per_mp={32: RESIDENT_CTAS, 64: 1}.get(N_Q, RESIDENT_CTAS if TILE_K > 128 else 0),
        use_pdl=use_pdl,
    )


LSE_KINDS = ("dense",)


def compile_prepared(
    d_qk: int = CFG.TILE_K,
    d_v: int = CFG.TILE_O,
    has_lse: bool = True,
    lse_kind: str = "dense",
    paged_hnd: bool = False,
    has_amax: bool = True,
    scale_o_in_combine: bool = False,
    use_pdl: bool = False,
    cluster_combine: bool = False,
    has_final_lse: bool = True,
) -> Callable:
    """``cluster_combine`` (appended; in the key) traces the in-launch reduction of the split partials: the chunks of one unit run as
    one ``(1, 1, SPLIT_KV)`` cluster and fold into the caller's final O / Stats, so no combine launch follows."""
    cache_key = _template_key(globals(), locals(), "compile_prepared")
    from cudnn.sdpa.fwd.kernels._fp8_host import compile_host

    if cluster_combine and (not cluster_combine_supported(d_qk, d_v) or not has_lse or has_amax):
        raise ValueError(
            f"cluster_combine needs 2 .. {_FOLD_MAX_SPLITS} KV chunks on a D128 or D256 physical tile with partial Stats, a half O whose "
            "head width is a multiple of 32, and no Amax, sink or base-2 Stats"
        )

    if not (0 < d_qk <= CFG.TILE_K and 0 < d_v <= CFG.TILE_O):
        raise ValueError("FP8 decode dimensions exceed the compiled envelope")
    if d_qk % 16 or d_v % 16 or lse_kind != "dense":
        raise ValueError("FP8 decode requires 16-byte head strides and dense Stats")
    if SPLIT_KV > 1 and not has_lse:
        raise ValueError("FP8 decode split-KV requires partial Stats")
    return compile_host(
        _host,
        CFG,
        STORAGE_DTYPE,
        OUT_STORAGE_DTYPE,
        False,
        cache_key,
        d_qk,
        d_v,
        has_lse,
        lse_kind,
        has_amax,
        scale_o_in_combine,
        paged_hnd,
        optional_amax=True,
        amax_prescaled=True,
        use_pdl=use_pdl,
        cluster_combine=cluster_combine,
        has_final_lse=has_final_lse,
    )


# The in-launch reduction of this body is the plan's CLUSTER_K_REDUCE knob: an adapter never turns it on by itself.
CLUSTER_COMBINE_BY_KNOB = True


def cluster_combine_supported(d_qk: int, d_v: int) -> bool:
    """Whether THIS rendering has the in-launch reduction: 2 .. ``_FOLD_MAX_SPLITS`` chunks (past eight a non-portable cluster),
    a D128 or D256 physical tile at any MMA width, a half O whose head width is whole warps, no sink and natural-log Stats."""
    return bool(
        2 <= SPLIT_KV <= _FOLD_MAX_SPLITS
        and CFG.TILE_K == CFG.TILE_O
        and CFG.TILE_K in (128, 256)
        and 0 < d_qk <= CFG.TILE_K
        and 0 < d_v <= CFG.TILE_O
        and d_v % 32 == 0
        and CFG.DTYPE_O in (2, 3)
        and not CFG.HAS_SINK
        and not CFG.STATS_LOG2
        and not CFG.THD_VARLEN
    )


# The adapter inspects this signature before selecting compile_prepared.
compile = compile_prepared

from cudnn.sdpa.fwd.kernels._fp8_host import host as _host_prepared
