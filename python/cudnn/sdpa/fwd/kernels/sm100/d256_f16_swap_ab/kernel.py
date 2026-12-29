# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Decode-shaped SDPA forward for the SM100 d128/d256 f16/bf16 flavors: the swap-AB tile.

The D128 paged lowering uses this same body with a physical 128-wide head
envelope when at most eight query rows are live in the unit. Its MMA still
has N_Q = 16, but softmax, accumulator rescaling and stores cover eight
columns; the unused half of each P slot is zeroed once before MMA can read it.
Other records retain the original 16-column work per softmax warpgroup.

Why a second template.  The prefill tile (sm100/d256_f16_lookahead/kernel.py) issues
BMM1 / BMM2 over a 256-row collective Q tile per 128-key KV tile whatever the
number of LIVE Q rows, and its softmax warpgroup exponentiates the full
128 x 128 score tile.  A decode step of a 32/2-head d256 model has 16 live
rows per (batch, KV head), so 15/16 of that work is spent on TMA-OOB zero rows
and the kernel runs at half the HBM rate (67 us for b=32, s_kv=4096 on a B200;
the KV bytes alone take 34 us at 8 TB/s).  Shrinking the Q tile does not help
on this hardware: a 64-row UMMA runs at half rate per SM, so the MMA time per
key is unchanged, and the 64-row TMEM layouts scatter the rows across the
sub-partitions.

This tile transposes the problem instead (the "swap-AB" decode form):

    S^T[128 keys, N_Q] = K[128 keys, d_qk] . Q^T[d_qk, N_Q]      (BMM1, M = keys)
    O^T[d_v, N_Q]     += V^T[d_v, 128 keys] . P^T[128 keys, N_Q]  (BMM2, M = d_v)

The KV tokens are the MMA M axis (M = 128, the standard TMEM lane == row
layout) and the packed Q rows are the N axis (N_Q = 16, 32 or 64, a multiple of
the f16 UMMA N granule), so the tensor-core and exp work scale with the live
rows: 8x less MMA and 8x fewer exponentials per key than the prefill tile at
N_Q = 16.  The online softmax reduces over LANES (a column of S^T is one Q
row's scores for the tile's 128 keys): a 5-step butterfly inside each warp
and, once per KV tile, a shared-memory max across the 4-warp group (red.shared.max
on order-preserving int32 keys into one 16-word slot per group).  A group owns
16 columns; N_Q = 32 runs two groups (8 softmax warps) and N_Q = 64 four (16)
over the same 128 TMEM lanes, so the per-thread exp / shuffle / register load
is the same at every tile width (one 4-warp group over 32 columns was
issue-bound and lost to the prefill tile on the S_q = 2 MTP shape).  Even so
the 32-column tile streams a KV tile 1.6x slower per CTA than the 16-column
one (2.8 vs 1.75 us; 90 us unsplit at b=32 x 2 KV heads x 4096 keys where the
prefill tile takes 66 us), so for D256 the Blackwell adapter routes it only for a
launch big enough to be HBM-bound (config_sm100.d256_wide_decode_launch); its per-CTA
issue rate is the open kernel item here.  D192 / V128 MTP on cc 10.0 / 10.3 rides this
tile at its real widths and takes the 32-column tile in up to two token units
(contract.d192_decline, d192_query_tile).  The Rubin sibling
(sm107/d256_f16_swap_ab/kernel.py) IS routed onto it, in up to two TOKEN UNITS for a
packed MTP step (config_sm107.decode_d256_q_tile, measured on cc 10.7 at the
24/2 geometry; the other geometries inside that route ride the rule unmeasured).
P^T is stored to a small swizzled SMEM tile (the B operand of BMM2 is
MN-major: the N_Q values of one key are contiguous), V is consumed in place
as an MN-major A operand (d_v contiguous), and O^T accumulates in TMEM with
lane = d_v (two 128-lane blocks for d_v = 256).

Roles (6 warps at N_Q = 16, 10 at N_Q = 32, 18 at N_Q = 64; cta_group::1, one CTA per
(KV-head group, batch, split, TOKEN UNIT) unit -- a token unit is one Q box of
Q_BOX_TOKENS = N_Q // HEADS_PER_TILE consecutive tokens, and a graph with more
tokens than one box holds launches ceil(S_q / Q_BOX_TOKENS) units per head
group, each streaming the unit's KV range once (Q_TOKEN_UNITS; the host entry
derives the count from the runtime S_q); W = 4 * N_Q / 16 softmax warps):

  * warps 0..W-1  softmax + epilogue, 4 warps per 16-column group: thread ==
                  key lane (tidx % 128) for S^T / P^T, == d lane for the O^T
                  rescale and the final store;
  * warp W        MMA issue + TMEM alloc/dealloc;
  * warp W+1      TMA loads: Q^T once, then K/V through a 3-slot 64 KiB ring
                  (K(t), V(t), K(t+1), ...), block-table indirection under PAGED_KV.

SMEM: Q^T N_Q x 512 B (8 / 16 / 32 KiB) + 3 x 64 KiB ring + 2 x P^T (4 / 8 /
16 KiB) = 208 / 224 / 256 KiB at N_Q = 16 / 32 / 64 (plus the max-key slots, the
sum scratch and the barriers).  TMEM: 2 S^T slots + 2 O^T blocks = 4 * N_Q
columns (64 / 128 / 256).  The KV loop, per-batch lengths, masks (padding / bottom-right causal
/ SWA / right band), sink, Stats (natural or base-2), dense padded-Q trim and
split-KV partials follow the prefill tile's contract exactly: a split writes
fp32 O / natural-log LSE partials into the split-major workspace that
sm100/split_combine.py reduces, and an empty range yields O := 0 / LSE := -inf
(with a sink, LSE := the sink logit: the row's one live column).
Nothing reaches the host (python/cudnn/AGENTS.md Rule 3): lengths, page
tables and the split chunking are all resolved on device.

In-launch reduction (``compile(cluster_combine=True)``, the engine's
``CLUSTER_K_REDUCE`` knob; 2 .. 16 chunks on the 16-column D256 or the 8- / 16-column D128 rendering): the
chunks of one unit are launched as one thread-block cluster ``(1, 1, SPLIT_KV)``.
Every chunk writes its fp32 partial to the workspace exactly as above; all
threads of the cluster then pass one ordered cluster barrier and each folds its
own four-column groups of the unit's rows from the slab with the lean group of
sm100/split_combine.py (``lean_fold_quad``: the separate pass's own sequence for
these split counts), storing final O and Stats.  No second launch, no extra
shared memory, no mbarrier.  Without the keyword the kernel is the two-launch
form, unchanged. The host uses the
explicit pointer ABI: extents and Int64 strides are runtime arguments, while
head dimensions, Stats presence and the paged in-page layout specialize compile().

Per-tensor FP8 K/V (the batch-invariant class at D256): the TMA warp loads each K or V tile's raw bytes as two halves of
64 keys into five 16 KiB raw slots, writing each half's command word (K or V, its stream index, which half); pages of 1 / 2 / 4 keys are copied by the TMA warp's lanes with
16-byte cp.async instead. Four converter
warps behind it follow the slots in that order and widen them exactly: a K half into the TMEM buffer its tile owns (lane =
key, so the two warps whose lane quarters hold the half's keys widen it), which the S MMA reads as its A operand; a V half
into its rows of a V stage of the shared ring, which then holds V tiles only (two stages, so the shared memory is
unchanged). Each publishes to the MMA warp (one arrive per thread after the TMEM store wait or the async-proxy fence) and
hands the slot back to the TMA warp (Rule 11: a TMA refill is an async-proxy write behind the converters' fence and
release; a cp.async refill is a generic-proxy write, ordered by the release following the TMEM store wait or the st.shared
of the widened values). Following the TMA warp's order, the fused, split and persistent walks need no second copy of the tile ranges.
O_SCALE (the graph's descale_v) multiplies O before its one rounding; descale_k rides scale_softmax_log2. Per-(token, KV
head) scales instead (TH_KV): each softmax lane loads its key's K and V scales and applies them as the lookahead pair does.
NVFP4 K/V (NVFP4_KV) runs the same slots: each half holds the packed e2m1 bytes and, staged beside them by the same fill,
the half's E4M3 block-scale rows, which the converters multiply in exactly.

Not served here (the adapter keeps these on the prefill tile): THD queries,
D256 S_q * pack_g > 16 rows on the Blackwell line outside the wide-launch route
(see above; D192 / V128 MTP is routed up to 64 rows), FP8 / MXFP8 Q, and low-bit K/V outside the batch-invariant class or with a key mask.
"""

from cudnn.frost.compiled_cache import compile_cached as _compile_cached, template_key as _template_key
from typing import Callable, NamedTuple, Optional, Tuple

from cutlass.experimental import primitives as nvvm
from cutlass.experimental.cuda import tensor_map as tmap
from cutlass._mlir.dialects import arith
from cutlass.base_dsl.typing import Pointer

import cutlass
from cutlass.experimental import primitives as prims
import cutlass.cute as cute
import cuda.bindings.driver as _cuda_driver  # noqa: F401

from cudnn.sdpa.fwd.config_common import TemplateParams
from cudnn.sdpa.fwd.kernels.sm100.d256_f16_swap_ab.contract import TEMPLATE_NAME as TEMPLATE_NAME
from cudnn.sdpa.fwd.kernels.sm100.d256_f16_swap_ab.config import make_cfg_d256_decode

# The per-graph params are injected as a module global by the loader
# (api._load_kernel_module) before this body executes; a plain import gets a
# padded fp16 decode config for N_Q = 16.
PARAMS: TemplateParams = globals().get("FROST_TEMPLATE_PARAMS", TemplateParams(decode_q_tile=16, seq_kv_lens_present=True))
CFG, _TMA = make_cfg_d256_decode(PARAMS)

from cudnn.frost.tile_dsl.barrier import MBarrier, PipelineState, Producer, advance, launch_dependent_grids, wait_on_dependent_grids
from cudnn.frost.tile_dsl.mma import mma_ss, mma_ts
from cudnn.frost.tile_dsl.swizzle import swizzle_xor
from cutlass.cute.arch.nvvm_wrappers import inline_ptx
from cudnn.frost.tile_dsl.tma import tma_load_tile
from cudnn.frost.tile_dsl.handles import MmaDesc, SmemTile, GmemTileTma
from cudnn.frost.tile_dsl.tmem import tmem_alloc, tmem_dealloc
from cudnn.frost.tile_dsl.mask import MASK_CAUSAL, MASK_PADDED, MASK_SWA, compute_kv_loop_bounds, swa_first_page, _div_up
from cudnn.frost.tile_dsl.pointwise import fp32_to_fp16
from cudnn.frost.tile_dsl.rowwise import _target_has_redux_f32
from cudnn.frost.tile_dsl import fp_rn
from cudnn.frost.tile_dsl.tma import st_shared_v4
from cudnn.sdpa.fwd.kernels.sm100 import bi_arith
from cudnn.sdpa.fwd.kernels._common_blackwell import _bshd as _bshd_view, row_max_for_exp2, sdpa_key_mask_tensor, sdpa_operand_tensors
from cudnn.sdpa.fwd.kernels._load_stage import (
    GATHER_CONSUMER_FENCE,
    PagedSource,
    Ring,
    _arrive_noinc,
    _copy16,
    gather_k_ahead_of_v,
    gather_key_stride,
    gather_wait_all,
)
from cudnn.sdpa.fwd.kernels.sm100.split_combine import G_S as _FOLD_MAX_SPLITS, lean_fold_quad, lean_fold_stats
from cutlass.base_dsl.version_info import CUDA_VERSION

if CFG.DTYPE_QKV == 2:
    STORAGE_DTYPE = cutlass.BFloat16
else:
    STORAGE_DTYPE = cutlass.Float16
MMA_KIND = nvvm.Tcgen05MMAKind.F16
CTA_GROUP_KIND = nvvm.CTAGroup.CTA_1

N_Q = CFG.N_Q
TILE_N = CFG.TILE_N
TILE_K = CFG.TILE_K
TILE_O = CFG.TILE_O
BPE = CFG.BPE
STAGES = CFG.STAGES_KV
SPLIT_KV = CFG.SPLIT_KV
_FP32_PARTIALS = SPLIT_KV > 1

# === PackGQA === row r of the Q tile is token r // G, head r % G (the prefill
# tile's convention).  The Q TMA box covers Q_BOX_TOKENS tokens x G heads; a
# group that does not divide N_Q leaves N_Q - Q_BOX_ROWS tail rows, zero-filled
# once at kernel start (their S^T / O^T columns are computed and never stored).
HEADS_PER_TILE = CFG.QH_PER_KH if CFG.PACK_GQA else 1
Q_BOX_TOKENS = N_Q // HEADS_PER_TILE
Q_BOX_ROWS = Q_BOX_TOKENS * HEADS_PER_TILE
if Q_BOX_TOKENS < 1:
    raise ValueError(f"decode_d256_f16: the packed head group ({HEADS_PER_TILE}) does not fit the {N_Q}-row Q tile")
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
# === Gather stage (batch-invariant, pages of 1 / 2 / 4 keys; kernels/_load_stage.py) === GATHER_WARPS warps behind the TMA
# warp copy every K and V key through the page table; the TMA warp loads only Q (a one-row box per key paces the unit).
# Zero warps: unchanged.
GATHER_WARPS = int(getattr(CFG, "GATHER_WARPS", 0))
GATHER = GATHER_WARPS > 0
GATHER_WARP0 = CFG.TMALDG_WARP_ID + 1
GATHER_THREADS = 32 * GATHER_WARPS
if GATHER:
    gather_key_stride(GATHER_WARPS, CFG.TILE_K, CFG.BPE, TILE_N)
# The MMA warp fences the async proxy after each K / V full barrier when the stage asks it to.
GATHER_FENCE = GATHER and GATHER_CONSUMER_FENCE

# TMA granule: one 128 B swizzle atom of the head dim (64 half elements).
GRANU_ELEMS = _TMA.QK_GRANU_ELEMS
QK_ITERS = _TMA.QK_ITERS
VO_ITERS = _TMA.VO_ITERS
if _TMA.VO_GRANU_ELEMS != GRANU_ELEMS:
    raise ValueError("decode_d256_f16: Q/K and V/O must share the 128 B swizzle granule")

# A K / V ring slot holds TILE_N keys x SLOT_K of the head dim; a wider head (D512) is D_PARTS consecutive slots per tile,
# part h holding the head-dim range [h * SLOT_K, (h + 1) * SLOT_K).
SLOT_K = min(TILE_K, 256)
D_PARTS = TILE_K // SLOT_K
SLOT_ITERS = QK_ITERS // D_PARTS
O_BLOCKS_PER_PART = (TILE_O // 128) // D_PARTS
qBufferElems = N_Q * TILE_K
kvBufferElems = TILE_N * SLOT_K
# P^T is stored as packed half pairs: N_Q / 2 words per key row.
pBufferWords = TILE_N * N_Q // 2

Q_TX_BYTES = Q_BOX_ROWS * TILE_K * BPE
KV_TX_BYTES = kvBufferElems * BPE

_SWZ_ENUM = {128: 2, 64: 4, 32: 6}
_SWZ_BITS = {128: 3, 64: 2, 32: 1}
SMEM_LAYOUT_QK = _SWZ_ENUM[CFG.Q_SWZ_BYTES]
SMEM_LAYOUT_P = _SWZ_ENUM[CFG.P_SWZ_BYTES]
# The generic-proxy P^T stores apply the same XOR pattern the UMMA descriptor
# decodes (Swizzle<B, 4, 3>: 16 B chunk index ^= 128 B row-group index).
_P_SMEM_SWIZZLE = cutlass.Swizzle(_SWZ_BITS[CFG.P_SWZ_BYTES], 4, 3)
P_ROW_WORDS = N_Q // 2

# K-major operands (K as A of BMM1, Q^T as B of BMM1): SBO = 8 rows x 128 B.
STRIDE_BYTE_OFFSET_QK = 8 * CFG.K_SWZ_BYTES
# V^T as the MN-major A of BMM2: 128 d columns span two 64-wide swizzle atoms,
# LBO steps between them (TILE_N rows x 128 B each); SBO = 8 key rows.
LEADING_BYTE_OFFSET_VT = TILE_N * CFG.V_SWZ_BYTES
STRIDE_BYTE_OFFSET_VT = 8 * CFG.V_SWZ_BYTES
# P^T as the MN-major B of BMM2: one atom wide (N_Q * 2 B), SBO = 8 key rows.
STRIDE_BYTE_OFFSET_P = 8 * CFG.P_SWZ_BYTES

# TMEM: two S^T slots then the two O^T d-blocks, N_Q fp32 columns each.
S_ACC_OFF = (0, N_Q)
O_BLOCKS = TILE_O // 128
O_OFF = tuple((2 + b) * N_Q for b in range(O_BLOCKS))
TMEM_COLS = 32
while TMEM_COLS < (2 + max(O_BLOCKS, 2)) * N_Q:
    TMEM_COLS *= 2

# Softmax column groups: a 4-warp group owns up to 16 S^T / O^T columns (the
# f16 UMMA N granule), so N_Q = 32 runs two groups that read the same 128 TMEM
# lanes (tcgen05.ld lane access is by warp_id % 4) and the per-thread work is
# independent of the tile width.  Group g = tidx // 128 owns columns
# [16 g, 16 g + 16) and the matching P^T words / O^T columns / LSE rows.
COLS = getattr(PARAMS, "decode_live_columns", 0) or 16
COL_GROUPS = N_Q // 16
if COLS not in (8, 16) or (COLS == 8 and N_Q != 16):
    raise ValueError("swap-AB decode: a reduced softmax width needs a single 16-column MMA group")
# This group's slice of a P^T key row: COLS half values = COLS / 2 words.
P_GROUP_WORDS = COLS // 2
P_CHUNKS_PER_GROUP = (COLS * BPE) // 16
SOFTMAX_WARPS = CFG.SOFTMAX_WARPS
SOFTMAX_LANES = SOFTMAX_WARPS * 32
if N_Q % COLS != 0 or SOFTMAX_WARPS != 4 * COL_GROUPS:
    raise ValueError(f"decode_d256_f16: N_Q={N_Q} needs {4 * COL_GROUPS} softmax warps (4 per 16 columns); config says {SOFTMAX_WARPS}")
MMA_WARP_ID = CFG.MMA_WARP_ID
TMALDG_WARP_ID = CFG.TMALDG_WARP_ID
# Named barriers: 1 = TMEM base hand-off (softmax warps + MMA warp), 2 = the
# softmax warps' own cross-warp reductions (all groups, they run in lockstep).
_BAR_TMEM = 1
_BAR_SOFTMAX = 2
# Cross-warp reduction scratch.  The per-KV-tile column MAXIMA meet in ONE 16-word Int32 slot per group: each of the
# group's four warps publishes its 16 butterfly maxima with red.shared.max on order-preserving keys (_max_key), and
# after the tile's named barrier every lane reads the 16 group maxima back -- no fold, nothing retained across the
# exchange.  MAX_RED_SLOTS slots rotate per tile and the group's first warp re-arms the slot two tiles ahead, so the
# one barrier per tile also orders every reuse.  The epilogue's column SUMS keep the per-warp fp32 form ([softmax
# warp][COLS], each warp's partial read back by its group).  (Holding the 16 maxima in registers and folding 64
# loaded values was what put the 18-warp N_Q = 64 tile over ptxas's 96-register cap.)
MAX_RED_SLOTS = 3
MAX_RED_WORDS = MAX_RED_SLOTS * COL_GROUPS * COLS  # <= SOFTMAX_LANES by construction (48 per group against 128 lanes), so one lane arms one word
RED_WORDS = SOFTMAX_WARPS * COLS
INT32_MIN = -2147483648  # below every max key: the slot's armed value

LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453

# The SM100 batch-invariant class's decode placement (kernels/sm100/d128_f16_single_q/batch_invariant.py): the same per-row
# terms as the single-Q body. Raw scores, the lazy max in scaled units (bi_arith.tile_step), p = ex2(fma(s, c, -m_safe)),
# the row sum as each warp's butterfly over its 32 keys (the sigma block tree) then the group's four blocks pairwise,
# absolute chunks of BI_CT tiles folded from the init state and merged in order into registers (COLS columns per d lane).
BI = bool(getattr(CFG, "BI", 0))
BI_CT = int(getattr(CFG, "BI_CHUNK_TILES", 0))
if BI and (TILE_O not in (128, 256) or not (N_Q == 16 or (N_Q == 32 and TILE_O == 256 and int(getattr(CFG, "DTYPE_KV", -1)) in (0, 1, 4)))):
    raise ValueError("swap-AB batch-invariant: the 16-row tile at the D128 envelope or D256, or the 32-row tile for low-bit K/V at D256")
# Absolute chunks one split CTA walks (grid z = ceil(SPLIT_KV / BI_CPC)); each chunk still stores its own partial.
BI_CPC = int(getattr(CFG, "BI_CPC", 1))
# Persistent split: a fixed grid walks the launch's live (unit, chunk) items in order, each CTA a contiguous share of them,
# so a batch whose envelope is set by one long request launches no CTA for the short requests' empty chunks.
BI_PERSIST = bool(getattr(CFG, "BI_PERSIST", 0))
# A walk that stores several chunks' partials (a multi-chunk or persistent split CTA).
BI_MULTI = BI and SPLIT_KV > 1 and (BI_CPC > 1 or BI_PERSIST)
# The batch-invariant in-launch fold's largest split: one portable thread-block cluster of one-chunk CTAs.
BI_FOLD_MAX_SPLITS = 8
# The class's per-row key mask (graph input ``key_mask``): each column's word for the tile's 32-key group, bit = the lane's key.
KEY_MASK = bool(getattr(CFG, "KEY_MASK", 0))
if KEY_MASK and not BI:
    raise ValueError("key_mask is served by the batch-invariant class only")
# Per-tensor FP8 K/V (the class at D256, module docstring): the TMA warp fills RAW_STAGES raw slots of half a tile (64 keys,
# one byte per element) in its load order, and CONVERT_WARPS converter warps from CONVERT_WARP0 follow them until a command
# word of RAW_STOP. They widen K into one of two TMEM buffers of TILE_K / 2 columns from K_TMEM_OFF (the S MMA reads A from
# TMEM) and V into the shared ring, which then holds V tiles only. Below CUDA 13.2 the widening goes through FP16, exact for
# every FP8 value. FP8_BOX_ROWS: a half fill's TMA boxes.
MIXED_FP8_KV = int(getattr(CFG, "DTYPE_KV", -1)) in (0, 1)
# NVFP4 K/V: the raw slots hold packed e2m1 bytes (two values each, element 2i in the low nibble of byte i), at half the FP8
# slot's bytes, and each half fill also stages the half's E4M3 block scales (SF_ROW bytes per key, in the cache's layout:
# linear, or V's 4-token in-page swizzle under V_SF_SWIZZLED) into the same slot at RAW_SF_OFF. The widening multiplies each
# value by its block's scale, exactly (an e2m1 value times an e4m3 scale is a half and a bf16 value), so the half tiles are
# the lookahead pair's (d256_f16_lookahead), and the rows its bytes.
NVFP4_KV = int(getattr(CFG, "DTYPE_KV", -1)) == 4
LOW_BIT_KV = MIXED_FP8_KV or NVFP4_KV
KV_PACK = 2 if NVFP4_KV else 1
V_SF_SWIZZLED = bool(getattr(CFG, "V_SF_SWIZZLED", 0))
if V_SF_SWIZZLED and not NVFP4_KV:
    raise ValueError("swap-AB: the swizzled V scale layout is NVFP4 K/V's")
KV_STORAGE_DTYPE = cutlass.Uint8 if NVFP4_KV else (cutlass.Float8E4M3FN if CFG.DTYPE_KV == 0 else cutlass.Float8E5M2) if MIXED_FP8_KV else STORAGE_DTYPE
O_SCALE = bool(getattr(CFG, "O_SCALE", 0))
# Per-(token, KV head) FP32 scales over FP8 K/V, the class's arithmetic (d256_f16_lookahead's TH_KV): key k's score times its
# K scale before the mask and max, P V's operand mul.rn(p, vs) (+0 for a masked key), the sums over the unscaled p. A softmax
# thread owns one key row, so it loads that key's two scales itself.
TH_KV = bool(getattr(CFG, "KV_SCALE_TH", 0))
if TH_KV and (not MIXED_FP8_KV or O_SCALE or not PAGED_KV):
    raise ValueError("swap-AB per-key K / V scales: paged FP8 K/V without o_scale")
CONVERT_WARPS = int(getattr(CFG, "CONVERT_WARPS", 0))
CONVERT_WARP0 = CFG.TMALDG_WARP_ID + 1
RAW_STAGES = int(getattr(CFG, "RAW_STAGES", 0))
RAW_STOP = -1
CVT_VIA_F16 = (CUDA_VERSION.major, CUDA_VERSION.minor) < (13, 2)
HALF_ROWS = TILE_N // 2
RAW_HALF_ELEMS = kvBufferElems // 2
# A raw half's bytes per key row of one 64-value subtile (the TMA box width and swizzle), its packed bytes, and (NVFP4) the
# offset of its block-scale rows in the slot.
RAW_ROW_BYTES = GRANU_ELEMS // KV_PACK
RAW_HALF_BYTES = RAW_HALF_ELEMS // KV_PACK
SF_ROW = TILE_K // 16
RAW_SF_OFF = RAW_HALF_BYTES
FP8_BOX_ROWS = min(KV_BOX_ROWS, HALF_ROWS)
# Pages below one 8-row box: the TMA warp's lanes copy each raw half with 16-byte cp.async (lane l: granule l % 16 of keys
# l // 16 + 2 i), every lane arriving (noinc) on raw full. Each copying warp then syncs its lanes and makes one plain arrive,
# which releases its NVFP4 scale rows stored synchronously (the noinc arrivals order only the cp.async copies); the TMA
# warp's also publishes the command word.
RAW_GATHER = LOW_BIT_KV and PAGED_KV and PAGE_SIZE < 8
RAW_GRANULES = TILE_K // (16 * KV_PACK)
RAW_KEY_STRIDE = 32 // RAW_GRANULES if LOW_BIT_KV else 1
# COPY_WARPS warps after the converters walk the TMA warp's fill order too and take their share of each half's copies
# (part p of RAW_PARTS: keys RAW_KEY_STRIDE * (p + RAW_PARTS * i) + lane // RAW_GRANULES); the TMA warp keeps Q, the
# command words.
COPY_WARPS = int(getattr(CFG, "COPY_WARPS", 0))
RAW_PARTS = 1 + COPY_WARPS if RAW_GATHER else 1
K_TMEM_OFF = 128
COPY_WARP0 = CONVERT_WARP0 + CONVERT_WARPS
if COPY_WARPS and not RAW_GATHER:
    raise ValueError("swap-AB copy warps serve FP8 K/V over pages below one TMA box only")
if LOW_BIT_KV:
    TMEM_COLS = 512
# The TMEM base hand-off: the softmax warps, the MMA warp and (low-bit K/V) the converter warps, which store K into TMEM.
TMEM_BAR_THREADS = 32 * (SOFTMAX_WARPS + 1) + (32 * CONVERT_WARPS if LOW_BIT_KV else 0)
if (LOW_BIT_KV or O_SCALE) and not (
    BI and LOW_BIT_KV and CONVERT_WARPS == 4 and RAW_STAGES == (5 if N_Q == 16 else 4) and STAGES == 2 and TILE_K == 256 and not GATHER and not KEY_MASK
):
    raise ValueError("swap-AB FP8 K/V (o_scale is its descale_v): the batch-invariant D256 tile with its converter warps, no gather or key mask")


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
        # Under the gather body every gather thread arrives too (cp.async.mbarrier.arrive.noinc).
        mb_kv_full=MBarrier(_alloc(STAGES), stages=STAGES, init_count=1 + GATHER_THREADS, producer=Producer.TMA_LOAD),
        mb_kv_empty=MBarrier(_alloc(STAGES), stages=STAGES, init_count=1, producer=Producer.MMA_COMMIT),
        mb_s_full=MBarrier(_alloc(2), stages=2, init_count=1, producer=Producer.MMA_COMMIT),
        mb_s_empty=MBarrier(_alloc(2), stages=2, init_count=SOFTMAX_LANES, producer=Producer.THREAD),
        mb_p_full=MBarrier(_alloc(2), stages=2, init_count=SOFTMAX_LANES, producer=Producer.THREAD),
        mb_bmm2_done=MBarrier(_alloc(2), stages=2, init_count=1, producer=Producer.MMA_COMMIT),
        mb_tmem_dealloc=MBarrier(_alloc(1), stages=1, init_count=SOFTMAX_LANES, producer=Producer.THREAD),
    )


@cute.jit
def _select_i32(cond, a, b):
    return cutlass.Int32(arith.select(cond.ir_value(), cutlass.Int32(a).ir_value(), cutlass.Int32(b).ir_value()))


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
def _th_key_scales(th, batch_idx, kv_head_idx, n_pages_b, first_page_b, key):
    """TH_KV: key ``key``'s K and V scales from ``th`` = (sf_k, sf_v, K table, V table), 0 for a key past the cache or in a
    page wholly before the window (as the lookahead stages them). The page read is clamped into the live pages."""
    sf_k, sf_v, bt_k, bt_v = th
    slot = key // cutlass.Int32(PAGE_SIZE)
    row = key % cutlass.Int32(PAGE_SIZE)
    page = cute.math.max(cute.math.min(slot, cute.math.max(n_pages_b - cutlass.Int32(1), cutlass.Int32(0))), first_page_b)
    live = (slot >= first_page_b) & (slot < n_pages_b)
    ks = cutlass.Float32(sf_k[cutlass.Int32(bt_k[batch_idx, page]), row, kv_head_idx, 0])
    vs = cutlass.Float32(sf_v[cutlass.Int32(bt_v[batch_idx, page]), row, kv_head_idx, 0])
    zero = cutlass.Float32(0.0)
    return _select_f32(live, ks, zero), _select_f32(live, vs, zero)


@cute.jit
def _th_operand(p, s, vs):
    """TH_KV: P V's operand ``mul.rn(p, vs)``, +0 for a masked key (``s == -inf``) whatever its scale."""
    return _select_f32(s == cutlass.Float32(float("-inf")), cutlass.Float32(0.0), fp_rn.mul(p, vs))


@cute.jit
def _th_unit(head_idx, eff_seqlen_q, eff_seqlen_kv):
    """TH_KV: the unit's KV head, live page count and first page inside the window (the TMA warp's own)."""
    kv_head_idx = head_idx if cutlass.const_expr(CFG.PACK_GQA) else head_idx // cutlass.Int32(CFG.QH_PER_KH)
    n_pages_b = _div_up(eff_seqlen_kv, PAGE_SIZE)
    first_page_b = swa_first_page(eff_seqlen_q, eff_seqlen_kv, CFG.WINDOW_LEFT, CFG.MASK_FLAGS, PAGE_SIZE, bool(CFG.BOTTOM_RIGHT))
    return kv_head_idx, n_pages_b, first_page_b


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
    if cutlass.const_expr(BI and SPLIT_KV > 1):
        # The class splits by absolute chunk: split j walks tiles [CT j, CT j + CT) of the masked range.
        lo = cute.math.max(left, split_idx * cutlass.Int32(BI_CT))
        hi = cute.math.max(lo, cute.math.min(right, (split_idx + cutlass.Int32(1)) * cutlass.Int32(BI_CT)))
        return lo, hi, eff_seqlen_kv, eff_seqlen_q, q_len_b
    n_tiles = right - left
    per = n_tiles // cutlass.Int32(SPLIT_KV)
    rem = n_tiles % cutlass.Int32(SPLIT_KV)
    lo = left + split_idx * per + cute.math.min(split_idx, rem)
    hi = lo + per + _select_i32(split_idx < rem, 1, 0)
    return lo, hi, eff_seqlen_kv, eff_seqlen_q, q_len_b


@cute.jit
def _bi_unit_bounds(seq_kv_lens_tensor, seq_q_lens_addr, batch_idx, split_idx, seqlen_q, seqlen_kv, tok0, chunk0=None, nch=None):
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
    if cutlass.const_expr(BI and SPLIT_KV > 1):
        # The class splits by absolute chunk: split j walks tiles [CT j, CT j + CT) of the masked range.
        # chunk0 / nch: an explicit chunk range (a persistent segment); otherwise the split CTA's own BI_CPC chunks.
        c0 = split_idx * cutlass.Int32(BI_CPC)
        cn = cutlass.Int32(BI_CPC)
        if cutlass.const_expr(chunk0 is not None):
            c0 = chunk0
            cn = nch
        lo = cute.math.max(left, c0 * cutlass.Int32(BI_CT))
        hi = cute.math.max(lo, cute.math.min(right, (c0 + cn) * cutlass.Int32(BI_CT)))
        return lo, hi, eff_seqlen_kv, eff_seqlen_q, q_len_b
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
    d0: cutlass.Constexpr[int] = 0,
):
    """One paged K or V tile as ``n_boxes`` row boxes through the block table
    (same contract as prefill_d256_f16._paged_load_tile: boxes past the batch's
    live pages take page -1 = TMA-OOB zeros, bytes still credited)."""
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
            tma(cutlass.Int32(d0), kv_head_idx, row_in_page, page),
            mbar,
            cta_group=1,
        )


@cute.jit
def _load_kv(smem_tile, tma, block_table_tensor, batch_idx, kv_head_idx, n_pages_b, first_page_b, kv_tile, mbar, d0: cutlass.Constexpr[int] = 0):
    """One K or V slot (TILE_N keys x SLOT_K from head-dim element ``d0``) into ``smem_tile``: dense TMA box or
    the paged block-table walk."""
    if cutlass.const_expr(PAGED_KV):
        _paged_load_tile(
            smem_tile, tma, block_table_tensor, batch_idx, kv_head_idx, n_pages_b, first_page_b, kv_tile, mbar, KV_BOX_ROWS, KV_BOXES, GRANU_ELEMS, d0
        )
    else:
        tma_load_tile(smem_tile, tma(cutlass.Int32(d0), kv_head_idx, kv_tile * cutlass.Int32(TILE_N), batch_idx), mbar, cta_group=1)


@cute.jit
def _kv_slot(seq, n_tiles):
    """Ring slot and full-barrier parity of the ``seq``-th load of the unit's
    K(0), K(1), V(0), K(2), V(1), ... sequence (V(n-1) is the 2n-1-th load: no
    K(n) precedes it)."""
    slot = seq % cutlass.Int32(STAGES)
    phase = (seq // cutlass.Int32(STAGES)) & cutlass.Int32(1)
    return slot, phase


def _fp8_part(fp8):
    """The TMA-role warp's copy part (0: the TMA warp itself), appended to its ``fp8`` tuple under COPY_WARPS."""
    return fp8[6] if len(fp8) > 6 else cutlass.Int32(0)


@cute.jit
def _bi_fp8_fill(fp8, ld, tma, block_table_tensor, batch_idx, kv_head_idx, n_pages_b, first_page_b, kv_tile, cmd):
    """FP8 K/V: the CTA's ``ld``-th tile load as two half fills (keys [64 h, 64 h + 64)) into raw half slots
    ``(2 ld + h) % RAW_STAGES``. A half slot's previous fill must be widened first (raw empty at that fill's parity). The
    half's command word ``2 cmd + h`` (``cmd`` = 2 * stream index + is_v) is written by the lane that arrives on raw full.
    NVFP4 K/V: ``tma`` is (the map or pool, the operand's block-scale pool), and each half also stages its scale rows."""
    s_raw, raw_cmd, raw_full, raw_empty, _kf, _ke = fp8[:6]
    sf = None
    if cutlass.const_expr(NVFP4_KV):
        tma, sf = tma
    bt = cutlass.make_array_view(block_table_tensor)
    last_live = cute.math.max(n_pages_b - cutlass.Int32(1), cutlass.Int32(0))
    if cutlass.const_expr(RAW_GATHER):
        _bi_fp8_gather(fp8, ld, tma, bt, batch_idx, kv_head_idx, n_pages_b, first_page_b, last_live, kv_tile, cmd, sf)
        return
    for h in cutlass.range_constexpr(2):
        hl = cutlass.Int32(2) * ld + cutlass.Int32(h)
        r = hl % cutlass.Int32(RAW_STAGES)
        # The half's page ids load before the slot wait, so their round trip overlaps it.
        pages = []
        for j in cutlass.range_constexpr(HALF_ROWS // FP8_BOX_ROWS):
            g = kv_tile * cutlass.Int32(TILE_N) + cutlass.Int32(h * HALF_ROWS + j * FP8_BOX_ROWS)
            slot = g // cutlass.Int32(PAGE_SIZE)
            in_range = (slot >= first_page_b) & (slot < n_pages_b)
            pages.append(_select_i32(in_range, cutlass.Int32(bt[batch_idx, cute.math.min(slot, last_live)]), cutlass.Int32(-1)))
        raw_empty[r].wait(((hl // cutlass.Int32(RAW_STAGES)) & cutlass.Int32(1)) ^ cutlass.Int32(1))
        if cutlass.const_expr(NVFP4_KV):
            lane = cute.arch.lane_idx()
            for kk in cutlass.range_constexpr(HALF_ROWS // 32):
                g = kv_tile * cutlass.Int32(TILE_N) + cutlass.Int32(h * HALF_ROWS + kk * 32) + lane
                slot = g // cutlass.Int32(PAGE_SIZE)
                live = (slot >= first_page_b) & (slot < n_pages_b)
                page = cutlass.Int32(bt[batch_idx, cute.math.min(slot, last_live)])
                _bi_stage_sf_row(sf, s_raw[r], lane + cutlass.Int32(kk * 32), page, g % cutlass.Int32(PAGE_SIZE), kv_head_idx, live)
            # Hooked to raw full: one pending arrival per lane, completed with its copies. The warp sync orders the lanes'
            # synchronous scale stores before the elected lane's release arrival below.
            nvvm.inline_ptx("cp.async.mbarrier.arrive.shared.b64 [$0];", read_only_args=[raw_full[r].smem_ptr.data_ptr()])
            cute.arch.sync_warp()
        elect = nvvm.elect_sync()
        if elect:
            raw_cmd[r] = cutlass.Int32(2) * cmd + cutlass.Int32(h)
        raw_full[r].arrive(n_bytes=RAW_HALF_BYTES, pred=elect)
        for j in cutlass.range_constexpr(HALF_ROWS // FP8_BOX_ROWS):
            g = kv_tile * cutlass.Int32(TILE_N) + cutlass.Int32(h * HALF_ROWS + j * FP8_BOX_ROWS)
            tma_load_tile(
                s_raw[r].shifted(j * FP8_BOX_ROWS * RAW_ROW_BYTES),
                tma(cutlass.Int32(0), kv_head_idx, g % cutlass.Int32(PAGE_SIZE), pages[j]),
                raw_full[r].smem_ptr,
                cta_group=1,
            )


@cute.jit
def _bi_stage_sf_row(sf, slot, key, page, row, kv_head_idx, live):
    """NVFP4: copy key ``key`` of a raw half's SF_ROW-byte block-scale row (pool row ``row`` of page ``page``, in the cache's
    own layout) to the slot's scale rows with ``cp.async``; a dead key (``live`` false: past the cache or in a page wholly
    before the window) gets zeros, like its zero-filled values (a garbage scale could make 0 * scale a NaN in P V). A row that
    is not 16-byte aligned is stored synchronously, byte by byte (d256_f16_lookahead's _stage_block_scales)."""
    live_i = _select_i32(live, cutlass.Int32(1), cutlass.Int32(0))
    page = _select_i32(live, page, cutlass.Int32(0))
    addr = sf.iterator.toint() + cutlass.Int64(cute.crd2idx((page, row, kv_head_idx, cutlass.Int32(0)), sf.layout))
    aligned = _select_i32((addr & cutlass.Int64(SF_ROW - 1)) == cutlass.Int64(0), cutlass.Int32(1), cutlass.Int32(0))
    slow = live_i * (cutlass.Int32(1) - aligned)
    off = cutlass.Int32(RAW_SF_OFF) + key * cutlass.Int32(SF_ROW)
    nvvm.inline_ptx(
        f"{{ .reg .pred p; setp.ne.u32 p, $2, 0; @p cp.async.ca.shared.global [$0], [$1], {SF_ROW}, $3; }}",
        read_only_args=[slot.base.subview(off).data_ptr(), addr, cutlass.Int32(1) - slow, live_i * cutlass.Int32(SF_ROW)],
    )
    if slow != cutlass.Int32(0):
        for blk in cutlass.range_constexpr(SF_ROW):
            slot.base[off + cutlass.Int32(blk)] = cutlass.Uint8(sf[page, row, kv_head_idx, blk])


@cute.jit
def _bi_fp8_gather(fp8, ld, pool, bt, batch_idx, kv_head_idx, n_pages_b, first_page_b, last_live, kv_tile, cmd, sf=None):
    """_bi_fp8_fill over pages below one TMA box: ``pool`` is the operand's (page, row, H_kv, D) byte pool. Pages outside
    [first_page_b, n_pages_b) copy zero bytes, which zero-fills the granule as the box does. NVFP4: the lane holding a key's
    first granule also copies its block-scale row (``sf``)."""
    s_raw, raw_cmd, raw_full, raw_empty, _kf, _ke = fp8[:6]
    part = _fp8_part(fp8)
    lead = part == cutlass.Int32(0)
    lane = cute.arch.lane_idx()
    gran = lane % cutlass.Int32(RAW_GRANULES)
    key0 = lane // cutlass.Int32(RAW_GRANULES) + part * cutlass.Int32(RAW_KEY_STRIDE)
    d0 = gran * cutlass.Int32(16)
    sub = d0 // cutlass.Int32(RAW_ROW_BYTES)
    col = d0 % cutlass.Int32(RAW_ROW_BYTES)
    s_page, s_row, s_head = pool.stride[0], pool.stride[1], pool.stride[2]
    src0 = pool.iterator.toint() + kv_head_idx.to(cutlass.Int64) * cutlass.Int64(s_head) + d0.to(cutlass.Int64)
    for h in cutlass.range_constexpr(2):
        hl = cutlass.Int32(2) * ld + cutlass.Int32(h)
        r = hl % cutlass.Int32(RAW_STAGES)
        # Every page id loads before the slot wait and the copies (side-effecting asm would serialize each round trip).
        pages = []
        for i in cutlass.range_constexpr(HALF_ROWS // (RAW_KEY_STRIDE * RAW_PARTS)):
            g = kv_tile * cutlass.Int32(TILE_N) + cutlass.Int32(h * HALF_ROWS + i * RAW_KEY_STRIDE * RAW_PARTS) + key0
            slot = g // cutlass.Int32(PAGE_SIZE)
            in_range = (slot >= first_page_b) & (slot < n_pages_b)
            pages.append(_select_i32(in_range, cutlass.Int32(bt[batch_idx, cute.math.min(slot, last_live)]), cutlass.Int32(-1)))
        raw_empty[r].wait(((hl // cutlass.Int32(RAW_STAGES)) & cutlass.Int32(1)) ^ cutlass.Int32(1))
        warp_elect = nvvm.elect_sync()
        if warp_elect & lead:
            raw_cmd[r] = cutlass.Int32(2) * cmd + cutlass.Int32(h)
        for i in cutlass.range_constexpr(HALF_ROWS // (RAW_KEY_STRIDE * RAW_PARTS)):
            key = key0 + cutlass.Int32(i * RAW_KEY_STRIDE * RAW_PARTS)
            live = pages[i] >= cutlass.Int32(0)
            row = (key + cutlass.Int32(h * HALF_ROWS)) % cutlass.Int32(PAGE_SIZE)
            src = src0 + (
                _select_i32(live, pages[i], cutlass.Int32(0)).to(cutlass.Int64) * cutlass.Int64(s_page) + row.to(cutlass.Int64) * cutlass.Int64(s_row)
            )
            idx = sub * cutlass.Int32(HALF_ROWS * RAW_ROW_BYTES) + key * cutlass.Int32(RAW_ROW_BYTES) + swizzle_xor(key, col, RAW_ROW_BYTES, 1)
            _copy16(s_raw[r].base.subview(idx).data_ptr(), src, _select_i32(live, cutlass.Int32(16), cutlass.Int32(0)))
            if cutlass.const_expr(NVFP4_KV):
                if gran == cutlass.Int32(0):
                    _bi_stage_sf_row(sf, s_raw[r], key, pages[i], row, kv_head_idx, live)
        _arrive_noinc(raw_full[r].smem_ptr)
        cute.arch.sync_warp()
        raw_full[r].arrive(n_bytes=0, pred=warp_elect)


@cute.jit
def _bi_fp8_stop(fp8, ld):
    """FP8 K/V: end the converters after the CTA's ``ld`` ring loads: the next raw slot completes with no bytes and a command
    word of RAW_STOP, written by the arriving lane."""
    s_raw, raw_cmd, raw_full, raw_empty, _kf, _ke = fp8[:6]
    hl = cutlass.Int32(2) * ld
    r = hl % cutlass.Int32(RAW_STAGES)
    raw_empty[r].wait(((hl // cutlass.Int32(RAW_STAGES)) & cutlass.Int32(1)) ^ cutlass.Int32(1))
    warp_elect = nvvm.elect_sync()
    if warp_elect & (_fp8_part(fp8) == cutlass.Int32(0)):
        raw_cmd[r] = cutlass.Int32(RAW_STOP)
    if cutlass.const_expr(RAW_GATHER):
        _arrive_noinc(raw_full[r].smem_ptr)
    raw_full[r].arrive(n_bytes=0, pred=warp_elect)
    if cutlass.const_expr(RAW_GATHER):
        gather_wait_all()


def _bi_k_widen_asm():
    """16 FP8 bytes at $8 -> eight words of widened halves ($0..$7, element 2j in the low half of word j)."""
    if not MIXED_FP8_KV:
        return ""
    src_t = "e4m3x2" if KV_STORAGE_DTYPE == cutlass.Float8E4M3FN else "e5m2x2"
    dst_t = "bf16x2" if STORAGE_DTYPE == cutlass.BFloat16 else "f16x2"
    via = CVT_VIA_F16 and STORAGE_DTYPE == cutlass.BFloat16
    asm = "{ .reg .b32 x0, x1, x2, x3; .reg .b16 p0, p1, p2, p3, p4, p5, p6, p7" + (", lo, hi" if via else "") + "; "
    asm += "ld.shared.v4.b32 {x0, x1, x2, x3}, [$8]; mov.b32 {p0, p1}, x0; mov.b32 {p2, p3}, x1; mov.b32 {p4, p5}, x2; mov.b32 {p6, p7}, x3; "
    for j in range(8):
        if via:
            asm += f"cvt.rn.f16x2.{src_t} ${j}, p{j}; mov.b32 {{lo, hi}}, ${j}; cvt.rn.bf16.f16 lo, lo; cvt.rn.bf16.f16 hi, hi; mov.b32 ${j}, {{lo, hi}}; "
        else:
            asm += f"cvt.rn.{dst_t}.{src_t} ${j}, p{j}; "
    return asm + "}"


@cute.jit
def _bi_widen_k_tmem(src, tmem_addr, h):
    """Widen this warp's 32 keys of a raw K half tile (keys [64 h, 64 h + 64)) into a TMEM buffer as the S MMA's A operand:
    TMEM lane = key (this warp's quarter, by warp_idx % 4), column c = the key's elements 2c and 2c + 1. Each thread loads
    its key's 64-byte rows of the four subtiles (16-byte chunks, conflict-free under the 64-byte swizzle) and stores 32
    columns per subtile."""
    lane = cute.arch.thread_idx()[0] % cutlass.Int32(32)
    key = (cute.arch.warp_idx() % cutlass.Int32(4)) * cutlass.Int32(32) + lane - h * cutlass.Int32(HALF_ROWS)
    asm = cutlass.const_expr(_bi_k_widen_asm())
    for sub_i in cutlass.range_constexpr(TILE_K // GRANU_ELEMS):
        words = []
        for c in cutlass.range_constexpr(GRANU_ELEMS // 16):
            idx = cutlass.Int32(sub_i * HALF_ROWS * GRANU_ELEMS) + key * cutlass.Int32(GRANU_ELEMS) + swizzle_xor(key, cutlass.Int32(16 * c), GRANU_ELEMS, 1)
            out = inline_ptx(asm, write_only_types=[cutlass.Int32] * 8, read_only_args=[src.base.subview(idx).data_ptr()])
            words.extend(out)
        nvvm.tcgen05_st(
            "32x32b",
            nvvm.make_tmem_ptr(tmem_addr + cutlass.Int32(sub_i * GRANU_ELEMS // 2), cutlass.Int32),
            cutlass.Vector.from_elements(tuple(words), cutlass.Int32),
        )


def _bi_v_half_asm():
    """16 groups of eight FP8 values at $0 + 1024 u (a half tile's lane groups) -> half values at the full V tile's
    offsets: group u lies in subtile u // 4, 16 rows apart within it."""
    if not MIXED_FP8_KV:
        return ""
    src_t = "e4m3x2" if KV_STORAGE_DTYPE == cutlass.Float8E4M3FN else "e5m2x2"
    bf16 = STORAGE_DTYPE == cutlass.BFloat16
    dst_t = "bf16x2" if bf16 else "f16x2"
    via = CVT_VIA_F16 and bf16
    body = " ".join(f"ld.shared.v2.b32 {{x{2 * u}, x{2 * u + 1}}}, [$0+{u * 1024}];" for u in range(16))
    for u in range(16):
        dst = 2 * ((u // 4) * TILE_N * GRANU_ELEMS + (u % 4) * 16 * GRANU_ELEMS)
        body += f" mov.b32 {{p0, p1}}, x{2 * u}; mov.b32 {{p2, p3}}, x{2 * u + 1};"
        for j in range(4):
            if via:
                body += f" cvt.rn.f16x2.{src_t} y{j}, p{j}; mov.b32 {{lo, hi}}, y{j}; cvt.rn.bf16.f16 lo, lo; cvt.rn.bf16.f16 hi, hi; mov.b32 y{j}, {{lo, hi}};"
            else:
                body += f" cvt.rn.{dst_t}.{src_t} y{j}, p{j};"
        body += f" st.shared.v4.b32 [$1+{dst}], {{y0, y1, y2, y3}};"
    regs = ", ".join(f"x{i}" for i in range(32))
    return "{ .reg .b32 " + regs + ", y0, y1, y2, y3; .reg .b16 p0, p1, p2, p3" + (", lo, hi" if via else "") + "; " + body + " }"


@cute.jit
def _bi_widen_v_half(src, dst, h, part):
    """Widen one raw V half tile (keys [64 h, 64 h + 64)) into rows [64 h, 64 h + 64) of a V slot: each lane widens 16 groups
    of eight values, warp ``part`` the groups from its 256-element row of the half's first 16 rows."""
    lane = cute.arch.thread_idx()[0] % cutlass.Int32(32)
    logical = part * cutlass.Int32(256) + lane * cutlass.Int32(8)
    r0 = logical // cutlass.Int32(GRANU_ELEMS)
    col = logical % cutlass.Int32(GRANU_ELEMS)
    s_ptr = src.base.subview(r0 * cutlass.Int32(GRANU_ELEMS) + swizzle_xor(r0, col, GRANU_ELEMS, 1)).data_ptr()
    row = h * cutlass.Int32(HALF_ROWS) + r0
    d_ptr = dst.base.subview(row * cutlass.Int32(GRANU_ELEMS) + swizzle_xor(row, col, GRANU_ELEMS, 2)).data_ptr()
    inline_ptx(cutlass.const_expr(_bi_v_half_asm()), read_only_args=[s_ptr, d_ptr])


def _nvfp4_regs():
    """The registers _mixed_kv._nvfp4_half and the scale conversion use."""
    return ".reg .b32 h0, h1, h2, h3, sp, y0, y1, y2, y3, t, w, lo, k; .reg .b16 sd, sc, sx, a0, a1; .reg .b8 b0, b1, b2, b3; .reg .f32 fs, f0, f1; "


def _nvfp4_scale_pair(s_reg):
    """The e4m3 scale byte in ``s_reg`` (a .b16) as the pair ``sp`` (``fs`` on the f32 path) _nvfp4_half multiplies by."""
    bf16 = STORAGE_DTYPE == cutlass.BFloat16
    direct = not bf16 or not CVT_VIA_F16
    body = f"mul.lo.u16 sd, {s_reg}, 257; "
    if direct:
        return body + f"cvt.rn.{'bf16x2' if bf16 else 'f16x2'}.e4m3x2 sp, sd; "
    return body + "cvt.rn.f16x2.e4m3x2 sp, sd; mov.b32 {sc, sx}, sp; cvt.f32.f16 fs, sc; "


def _bi_nvfp4_k_asm():
    """32 packed e2m1 values (16 bytes at $16, two 16-value scale blocks) times their blocks' e4m3 scales (the bytes at $17
    and $17 + 1) -> sixteen words of half values ($0..$15, element 2j in the low half of word j)."""
    if not NVFP4_KV:
        return ""
    from cudnn.sdpa.fwd.kernels._mixed_kv import _nvfp4_half

    direct = STORAGE_DTYPE != cutlass.BFloat16 or not CVT_VIA_F16
    body = "{ .reg .b32 x0, x1, x2, x3; .reg .b16 s0, s1; " + _nvfp4_regs()
    body += "ld.shared.v4.b32 {x0, x1, x2, x3}, [$16]; ld.shared.u8 s0, [$17]; ld.shared.u8 s1, [$17+1]; "
    for blk in range(2):
        body += _nvfp4_scale_pair(f"s{blk}")
        for q in range(2):
            body += _nvfp4_half(f"x{2 * blk + q}", STORAGE_DTYPE, False, direct)
            body += " ".join(f"mov.b32 ${8 * blk + 4 * q + i}, y{i};" for i in range(4)) + " "
    return body + "}"


def _bi_nvfp4_v_asm():
    """_bi_v_half_asm for NVFP4: 16 groups of eight e2m1 values (four bytes at $0 + 512 u) times their block's e4m3 scale (the
    byte at $2 + the group's scale offset) -> half values at the full V tile's offsets ($1, as the FP8 form)."""
    if not NVFP4_KV:
        return ""
    from cudnn.sdpa.fwd.kernels._mixed_kv import _nvfp4_half

    direct = STORAGE_DTYPE != cutlass.BFloat16 or not CVT_VIA_F16
    body = "{ .reg .b32 " + ", ".join(f"x{u}" for u in range(16)) + "; .reg .b16 " + ", ".join(f"s{u}" for u in range(16)) + "; " + _nvfp4_regs()
    for u in range(16):
        # Group u: the lane's key 16 (u % 4) further on, its column in subtile u // 4 (block 4 (u // 4) + col // 16).
        key_step, blk_step = 16 * (u % 4), 4 * (u // 4)
        sf_step = (key_step + blk_step // 4) * SF_ROW if V_SF_SWIZZLED else key_step * SF_ROW + blk_step
        body += f"ld.shared.b32 x{u}, [$0+{u * 512}]; ld.shared.u8 s{u}, [$2+{sf_step}]; "
    for u in range(16):
        dst = 2 * ((u // 4) * TILE_N * GRANU_ELEMS + (u % 4) * 16 * GRANU_ELEMS)
        body += _nvfp4_scale_pair(f"s{u}") + _nvfp4_half(f"x{u}", STORAGE_DTYPE, False, direct)
        body += f"st.shared.v4.b32 [$1+{dst}], {{y0, y1, y2, y3}}; "
    return body + "}"


@cute.jit
def _bi_widen_k_tmem_nvfp4(src, tmem_addr, h):
    """_bi_widen_k_tmem for NVFP4: each thread widens its key's 32-byte rows of the four subtiles (two 16-byte chunks each,
    conflict-free under the 32-byte swizzle), each chunk's two blocks by the key's scale bytes."""
    lane = cute.arch.thread_idx()[0] % cutlass.Int32(32)
    key = (cute.arch.warp_idx() % cutlass.Int32(4)) * cutlass.Int32(32) + lane - h * cutlass.Int32(HALF_ROWS)
    asm = cutlass.const_expr(_bi_nvfp4_k_asm())
    for sub_i in cutlass.range_constexpr(TILE_K // GRANU_ELEMS):
        words = []
        for c in cutlass.range_constexpr(RAW_ROW_BYTES // 16):
            idx = (
                cutlass.Int32(sub_i * HALF_ROWS * RAW_ROW_BYTES)
                + key * cutlass.Int32(RAW_ROW_BYTES)
                + swizzle_xor(key, cutlass.Int32(16 * c), RAW_ROW_BYTES, 1)
            )
            sf_idx = cutlass.Int32(RAW_SF_OFF + sub_i * (GRANU_ELEMS // 16) + 2 * c) + key * cutlass.Int32(SF_ROW)
            out = inline_ptx(asm, write_only_types=[cutlass.Int32] * 16, read_only_args=[src.base.subview(idx).data_ptr(), src.base.subview(sf_idx).data_ptr()])
            words.extend(out)
        nvvm.tcgen05_st(
            "32x32b",
            nvvm.make_tmem_ptr(tmem_addr + cutlass.Int32(sub_i * GRANU_ELEMS // 2), cutlass.Int32),
            cutlass.Vector.from_elements(tuple(words), cutlass.Int32),
        )


@cute.jit
def _bi_widen_v_half_nvfp4(src, dst, h, part):
    """_bi_widen_v_half for NVFP4: the same lane groups, read from the packed half and scaled by their blocks' bytes."""
    lane = cute.arch.thread_idx()[0] % cutlass.Int32(32)
    logical = part * cutlass.Int32(256) + lane * cutlass.Int32(8)
    r0 = logical // cutlass.Int32(GRANU_ELEMS)
    col = logical % cutlass.Int32(GRANU_ELEMS)
    s_ptr = src.base.subview(r0 * cutlass.Int32(RAW_ROW_BYTES) + swizzle_xor(r0, col // cutlass.Int32(2), RAW_ROW_BYTES, 1)).data_ptr()
    if cutlass.const_expr(V_SF_SWIZZLED):
        # Logical (key, block) at row (key // 4) * 4 + block // 4, byte (block % 4) * 4 + key % 4 (SF_ROW // 4 = 4 blocks per
        # row group); the subtile's first block is block 0.
        sf_off = ((r0 // cutlass.Int32(4)) * cutlass.Int32(4)) * cutlass.Int32(SF_ROW) + (col // cutlass.Int32(16)) * cutlass.Int32(4) + r0 % cutlass.Int32(4)
    else:
        sf_off = r0 * cutlass.Int32(SF_ROW) + col // cutlass.Int32(16)
    sf_ptr = src.base.subview(cutlass.Int32(RAW_SF_OFF) + sf_off).data_ptr()
    row = h * cutlass.Int32(HALF_ROWS) + r0
    d_ptr = dst.base.subview(row * cutlass.Int32(GRANU_ELEMS) + swizzle_xor(row, col, GRANU_ELEMS, 2)).data_ptr()
    inline_ptx(cutlass.const_expr(_bi_nvfp4_v_asm()), read_only_args=[s_ptr, d_ptr, sf_ptr])


@cute.jit
def _bi_convert_warp_group(sK, fp8, bars, tmem_ptr_i32, skip=False):
    """FP8 K/V converter warps: each raw half slot in the TMA warp's fill order, until a RAW_STOP command. The command word
    is 2 * (2 * stream index + is_v) + half: a K half widens into TMEM buffer index % 2 once the S MMA that read its previous
    use committed (by the two warps whose lane quarters hold its keys; the other two only release the slot); a V half widens
    into its rows of the shared ring's slot index % 2 once the PV MMA released it. Per slot: fence the raw slot's generic
    reads for its TMA refill, then one release per thread on raw empty and on the operand's full barrier."""
    s_raw, raw_cmd, raw_full, raw_empty, k_full, k_empty = fp8
    part = cute.arch.make_warp_uniform(cute.arch.warp_idx() - cutlass.Int32(CONVERT_WARP0))
    nvvm.barrier_cta_sync(barrier_id=_BAR_TMEM, thread_count=TMEM_BAR_THREADS)
    tmem_base = tmem_ptr_i32.load()
    if not skip:
        n = cutlass.Int32(0)
        cmd = cutlass.Int32(0)
        while cmd >= cutlass.Int32(0):
            r = n % cutlass.Int32(RAW_STAGES)
            raw_full[r].wait((n // cutlass.Int32(RAW_STAGES)) & cutlass.Int32(1))
            cmd = raw_cmd[r]
            if cmd >= cutlass.Int32(0):
                h = cmd & cutlass.Int32(1)
                idx = cmd >> cutlass.Int32(2)
                slot = idx % cutlass.Int32(STAGES)
                par = ((idx // cutlass.Int32(STAGES)) & cutlass.Int32(1)) ^ cutlass.Int32(1)
                if ((cmd >> cutlass.Int32(1)) & cutlass.Int32(1)) == cutlass.Int32(0):
                    # A K half: the two warps whose TMEM lane quarters hold its 64 keys widen it.
                    if (cute.arch.make_warp_uniform(cute.arch.warp_idx() % cutlass.Int32(4)) >> cutlass.Int32(1)) == h:
                        k_empty[slot].wait(par)
                        nvvm.tcgen05_fence(nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)
                        if cutlass.const_expr(NVFP4_KV):
                            _bi_widen_k_tmem_nvfp4(s_raw[r], tmem_base + cutlass.Int32(K_TMEM_OFF) + slot * cutlass.Int32(TILE_K // 2), h)
                        else:
                            _bi_widen_k_tmem(s_raw[r], tmem_base + cutlass.Int32(K_TMEM_OFF) + slot * cutlass.Int32(TILE_K // 2), h)
                        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
                        nvvm.tcgen05_fence(nvvm.Tcgen05Fence.BEFORE_THREAD_SYNC)
                        nvvm.fence_proxy("async.shared", space="cta")
                        raw_empty[r].arrive()
                        k_full[slot].arrive()
                    else:
                        raw_empty[r].arrive()
                else:
                    bars.mb_kv_empty[slot].wait(par)
                    if cutlass.const_expr(NVFP4_KV):
                        _bi_widen_v_half_nvfp4(s_raw[r], sK[slot], h, part)
                    else:
                        _bi_widen_v_half(s_raw[r], sK[slot], h, part)
                    nvvm.fence_proxy("async.shared", space="cta")
                    raw_empty[r].arrive()
                    bars.mb_kv_full[slot].arrive()
            n = n + cutlass.Int32(1)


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
        # still blocks on this grid's completion and memory flush, wherever this trigger sits). The batch-invariant class
        # releases here only when its grid fits one wave; otherwise its fixup's CTAs would park on SMs later waves need, and
        # the release happens at grid exit.
        if cutlass.const_expr(not BI or bool(getattr(CFG, "PDL_EARLY_RELEASE", 0))):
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

    if n_tiles > cutlass.Int32(0):
        bars.mb_q_full.arrive(n_bytes=Q_TX_BYTES, pred=nvvm.elect_sync())
        tma_load_tile(sQ[0], tma_q(cutlass.Int32(0), q_head_base, tok0, batch_idx), bars.mb_q_full.smem_ptr, cta_group=1)

        # Ring order K(0), K(1), V(0), K(2), V(1), ...: K runs one tile ahead of V, so
        # K(t+2) is issued when V(t-1)'s slot frees (end of iteration t-1) and lands
        # a whole iteration before BMM1(t+2) needs it, while V(t+1) is issued when
        # K(t+1)'s slot frees (start of iteration t).  The MMA warp consumes in the
        # same order, so one 3-slot ring serves both operands (see _kv_slot).
        kv_state = PipelineState.start(phase=1)
        # Every K / V tile is D_PARTS consecutive slots (head-dim parts in order).
        for h in cutlass.range_constexpr(D_PARTS):
            bars.mb_kv_empty[kv_state.idx].wait(kv_state.phase)
            if cutlass.const_expr(GATHER):
                # The gather warps copy the whole K slot: no bytes to expect here.
                bars.mb_kv_full[kv_state.idx].arrive(n_bytes=0, pred=nvvm.elect_sync())
            else:
                bars.mb_kv_full[kv_state.idx].arrive(n_bytes=KV_TX_BYTES, pred=nvvm.elect_sync())
                _load_kv(
                    sKV[kv_state.idx],
                    tma_k,
                    block_table_tensor,
                    batch_idx,
                    kv_head_idx,
                    n_pages_b,
                    first_page_b,
                    lo,
                    bars.mb_kv_full[kv_state.idx].smem_ptr,
                    h * SLOT_K,
                )
            kv_state = advance(kv_state, STAGES)
        for i in cutlass.range(0, n_tiles, 1, unroll=1):
            kv_tile = lo + i
            if i + cutlass.Int32(1) < n_tiles:
                for h in cutlass.range_constexpr(D_PARTS):
                    bars.mb_kv_empty[kv_state.idx].wait(kv_state.phase)
                    if cutlass.const_expr(GATHER):
                        bars.mb_kv_full[kv_state.idx].arrive(n_bytes=0, pred=nvvm.elect_sync())
                    else:
                        bars.mb_kv_full[kv_state.idx].arrive(n_bytes=KV_TX_BYTES, pred=nvvm.elect_sync())
                        _load_kv(
                            sKV[kv_state.idx],
                            tma_k,
                            block_table_tensor,
                            batch_idx,
                            kv_head_idx,
                            n_pages_b,
                            first_page_b,
                            kv_tile + cutlass.Int32(1),
                            bars.mb_kv_full[kv_state.idx].smem_ptr,
                            h * SLOT_K,
                        )
                    kv_state = advance(kv_state, STAGES)
            for h in cutlass.range_constexpr(D_PARTS):
                bars.mb_kv_empty[kv_state.idx].wait(kv_state.phase)
                if cutlass.const_expr(GATHER):
                    # The gather warps copy the whole V slot: no bytes to expect here.
                    bars.mb_kv_full[kv_state.idx].arrive(n_bytes=0, pred=nvvm.elect_sync())
                else:
                    bars.mb_kv_full[kv_state.idx].arrive(n_bytes=KV_TX_BYTES, pred=nvvm.elect_sync())
                    _load_kv(
                        sKV[kv_state.idx],
                        tma_v,
                        block_table_v_tensor,
                        batch_idx,
                        kv_head_idx,
                        n_pages_b,
                        first_page_b,
                        kv_tile,
                        bars.mb_kv_full[kv_state.idx].smem_ptr,
                        h * SLOT_K,
                    )
                kv_state = advance(kv_state, STAGES)
        # Exit drain: the MMA warp frees each slot with an async tcgen05.commit on kv_empty and nothing above waits for the
        # last STAGES of them; wait here so none lands on this CTA's shared memory after it has exited.
        for _s in cutlass.range_constexpr(STAGES):
            bars.mb_kv_empty[kv_state.idx].wait(kv_state.phase)
            kv_state = advance(kv_state, STAGES)


@cute.jit
def _bi_tma_segment(
    tma_q,
    tma_k,
    tma_v,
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
    t0,
    seg,
    chunk0,
    nch,
    block_table_tensor=None,
    block_table_v_tensor=None,
    q_empty=None,
    fp8=None,
):
    """One unit's Q, K and V loads over chunks [chunk0, chunk0 + nch) (the split CTA's own range when None); ``t0`` / ``seg``
    are the CTA's tile and segment counts before it. Returns the segment's tile count. ``fp8`` (FP8 K/V): every K / V load
    goes to a raw slot for the converters (_bi_fp8_fill) instead of the half ring."""
    lo, hi, eff_seqlen_kv, _eq, _ql = _bi_unit_bounds(seq_kv_lens_tensor, seq_q_lens_addr, batch_idx, split_idx, seqlen_q, seqlen_kv, tok0, chunk0, nch)
    n_tiles = hi - lo
    q_head_base = head_idx * cutlass.Int32(HEADS_PER_TILE)
    kv_head_idx = head_idx if cutlass.const_expr(CFG.PACK_GQA) else head_idx // cutlass.Int32(CFG.QH_PER_KH)
    n_pages_b = cutlass.Int32(0)
    first_page_b = cutlass.Int32(0)
    if cutlass.const_expr(PAGED_KV):
        n_pages_b = _div_up(eff_seqlen_kv, PAGE_SIZE)
        first_page_b = swa_first_page(_eq, eff_seqlen_kv, CFG.WINDOW_LEFT, CFG.MASK_FLAGS, PAGE_SIZE, bool(CFG.BOTTOM_RIGHT))

    if n_tiles > cutlass.Int32(0):
        # Copy warps (COPY_WARPS) walk the fills only; Q stays with the TMA warp.
        q_lead = (_fp8_part(fp8) == cutlass.Int32(0)) if cutlass.const_expr(RAW_PARTS > 1) else True
        if q_lead:
            if cutlass.const_expr(BI_PERSIST):
                # The previous segment's BMM1s must have read the Q buffer before this segment's Q overwrites it.
                if seg > cutlass.Int32(0):
                    q_empty.wait((seg - cutlass.Int32(1)) & cutlass.Int32(1))
            bars.mb_q_full.arrive(n_bytes=Q_TX_BYTES, pred=nvvm.elect_sync())
            tma_load_tile(sQ[0], tma_q(cutlass.Int32(0), q_head_base, tok0, batch_idx), bars.mb_q_full.smem_ptr, cta_group=1)

        # Ring order K(0), K(1), V(0), K(2), V(1), ...: K runs one tile ahead of V, so
        # K(t+2) is issued when V(t-1)'s slot frees (end of iteration t-1) and lands
        # a whole iteration before BMM1(t+2) needs it, while V(t+1) is issued when
        # K(t+1)'s slot frees (start of iteration t).  The MMA warp consumes in the
        # same order, so one 3-slot ring serves both operands (see _kv_slot).
        # The ring position is the CTA's running load count (2 * t0 before this segment): slot ld % STAGES, producer parity
        # flipped from the consumer's (PipelineState.start(phase=1) advanced ld times).
        ld = cutlass.Int32(2) * t0
        kv_idx = ld % cutlass.Int32(STAGES)
        if cutlass.const_expr(LOW_BIT_KV):
            _bi_fp8_fill(fp8, ld, tma_k, block_table_tensor, batch_idx, kv_head_idx, n_pages_b, first_page_b, lo, cutlass.Int32(2) * t0)
        else:
            bars.mb_kv_empty[kv_idx].wait(((ld // cutlass.Int32(STAGES)) & cutlass.Int32(1)) ^ cutlass.Int32(1))
            if cutlass.const_expr(GATHER):
                # The gather warps copy the whole K slot: no bytes to expect here.
                bars.mb_kv_full[kv_idx].arrive(n_bytes=0, pred=nvvm.elect_sync())
            else:
                bars.mb_kv_full[kv_idx].arrive(n_bytes=KV_TX_BYTES, pred=nvvm.elect_sync())
                _load_kv(sKV[kv_idx], tma_k, block_table_tensor, batch_idx, kv_head_idx, n_pages_b, first_page_b, lo, bars.mb_kv_full[kv_idx].smem_ptr)
        ld = ld + cutlass.Int32(1)
        kv_idx = ld % cutlass.Int32(STAGES)
        for i in cutlass.range(0, n_tiles, 1, unroll=1):
            kv_tile = lo + i
            if i + cutlass.Int32(1) < n_tiles:
                if cutlass.const_expr(LOW_BIT_KV):
                    _bi_fp8_fill(
                        fp8,
                        ld,
                        tma_k,
                        block_table_tensor,
                        batch_idx,
                        kv_head_idx,
                        n_pages_b,
                        first_page_b,
                        kv_tile + cutlass.Int32(1),
                        cutlass.Int32(2) * (t0 + i + cutlass.Int32(1)),
                    )
                else:
                    bars.mb_kv_empty[kv_idx].wait(((ld // cutlass.Int32(STAGES)) & cutlass.Int32(1)) ^ cutlass.Int32(1))
                    if cutlass.const_expr(GATHER):
                        bars.mb_kv_full[kv_idx].arrive(n_bytes=0, pred=nvvm.elect_sync())
                    else:
                        bars.mb_kv_full[kv_idx].arrive(n_bytes=KV_TX_BYTES, pred=nvvm.elect_sync())
                        _load_kv(
                            sKV[kv_idx],
                            tma_k,
                            block_table_tensor,
                            batch_idx,
                            kv_head_idx,
                            n_pages_b,
                            first_page_b,
                            kv_tile + cutlass.Int32(1),
                            bars.mb_kv_full[kv_idx].smem_ptr,
                        )
                ld = ld + cutlass.Int32(1)
                kv_idx = ld % cutlass.Int32(STAGES)
            if cutlass.const_expr(LOW_BIT_KV):
                _bi_fp8_fill(
                    fp8,
                    ld,
                    tma_v,
                    block_table_v_tensor,
                    batch_idx,
                    kv_head_idx,
                    n_pages_b,
                    first_page_b,
                    kv_tile,
                    cutlass.Int32(2) * (t0 + i) + cutlass.Int32(1),
                )
            else:
                bars.mb_kv_empty[kv_idx].wait(((ld // cutlass.Int32(STAGES)) & cutlass.Int32(1)) ^ cutlass.Int32(1))
                if cutlass.const_expr(GATHER):
                    # The gather warps copy the whole V slot: no bytes to expect here.
                    bars.mb_kv_full[kv_idx].arrive(n_bytes=0, pred=nvvm.elect_sync())
                else:
                    bars.mb_kv_full[kv_idx].arrive(n_bytes=KV_TX_BYTES, pred=nvvm.elect_sync())
                    _load_kv(
                        sKV[kv_idx],
                        tma_v,
                        block_table_v_tensor,
                        batch_idx,
                        kv_head_idx,
                        n_pages_b,
                        first_page_b,
                        kv_tile,
                        bars.mb_kv_full[kv_idx].smem_ptr,
                    )
            ld = ld + cutlass.Int32(1)
            kv_idx = ld % cutlass.Int32(STAGES)
    return n_tiles


@cute.jit
def _bi_drain(bars, ld):
    """Exit drain of the BI walker's K / V ring at running load count ``ld``: wait for the MMA warp's last STAGES async
    kv_empty commits (a position no load reached passes at once) so none lands after the CTA has exited."""
    for s in cutlass.range_constexpr(STAGES):
        pos = ld + cutlass.Int32(s)
        bars.mb_kv_empty[pos % cutlass.Int32(STAGES)].wait(((pos // cutlass.Int32(STAGES)) & cutlass.Int32(1)) ^ cutlass.Int32(1))


@cute.jit
def _bi_tmaldg_warp_group(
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
    n_batch=1,
    n_head_groups=1,
    skip=False,
    q_empty=None,
    fp8=None,
    k_pool=None,
    v_pool=None,
    copy_part=None,
    sf_k=None,
    sf_v=None,
):
    tma_q = GmemTileTma(tma_q_desc)
    if cutlass.const_expr(copy_part is not None):
        fp8 = tuple(fp8) + (copy_part,)
    if cutlass.const_expr(RAW_GATHER):
        # The byte pools stand in for the K / V maps: _bi_fp8_fill copies their rows (any page layout, by stride).
        tma_k, tma_v = k_pool, v_pool
    elif cutlass.const_expr(PAGED_KV and paged_hnd):
        # HND page pools: descriptor dims are (D, row, H_kv, page); every load
        # site keeps the (d, head, row, page) vocabulary, the swap lives here.
        _tk, _tv = GmemTileTma(tma_k_desc), GmemTileTma(tma_v_desc)
        tma_k = lambda d, h, r, p: _tk(d, r, h, p)  # noqa: E731
        tma_v = lambda d, h, r, p: _tv(d, r, h, p)  # noqa: E731
    else:
        tma_k = GmemTileTma(tma_k_desc)
        tma_v = GmemTileTma(tma_v_desc)
    if cutlass.const_expr(NVFP4_KV):
        # Each fill also stages its operand's block scales (_bi_fp8_fill).
        tma_k, tma_v = (tma_k, sf_k), (tma_v, sf_v)

    if cutlass.const_expr(use_pdl):
        # Programmatic dependent launch: every global read of this role -- the lengths and the table (a serving stack's own
        # earlier kernels write them), the Q box (the slab a projection / norm-RoPE launch wrote), the K / V pages (the
        # write-through filled them) -- sits BELOW this wait; the descriptor prefetches above it are the prologue it overlaps.
        wait_on_dependent_grids()
        # The prologue is behind this CTA: release the dependent grid so it stages its own while the mainloop runs (its wait
        # still blocks on this grid's completion and memory flush, wherever this trigger sits). The batch-invariant class
        # releases here only when its grid fits one wave; otherwise its fixup's CTAs would park on SMs later waves need, and
        # the release happens at grid exit.
        if cutlass.const_expr(not BI or bool(getattr(CFG, "PDL_EARLY_RELEASE", 0))):
            launch_dependent_grids()

    if cutlass.const_expr(BI_PERSIST):
        item, end, s_b, s_cum, s_nb = _bi_seg_begin(seq_kv_lens_tensor, seq_q_lens_addr, seqlen_q, seqlen_kv, n_batch, n_head_groups)
        t0 = cutlass.Int32(0)
        seg = cutlass.Int32(0)
        while item < end:
            s_r = item - s_cum
            s_len = cute.math.min(s_nb - s_r % s_nb, end - item)
            t0 = t0 + _bi_tma_segment(
                tma_q,
                tma_k,
                tma_v,
                sQ,
                sKV,
                bars,
                seq_kv_lens_tensor,
                seq_q_lens_addr,
                seqlen_q,
                seqlen_kv,
                s_r // s_nb,
                s_b,
                split_idx,
                tok0,
                t0,
                seg,
                s_r % s_nb,
                s_len,
                block_table_tensor,
                block_table_v_tensor,
                q_empty,
                fp8=fp8,
            )
            seg = seg + cutlass.Int32(1)
            item, s_b, s_cum, s_nb = _bi_seg_advance(
                seq_kv_lens_tensor, seq_q_lens_addr, seqlen_q, seqlen_kv, n_batch, n_head_groups, item + s_len, s_b, s_cum, s_nb
            )
        if cutlass.const_expr(LOW_BIT_KV):
            _bi_fp8_stop(fp8, cutlass.Int32(2) * t0)
        else:
            _bi_drain(bars, cutlass.Int32(2) * t0)
            # The last segment's q_empty commit is likewise waited by nobody else.
            if seg > cutlass.Int32(0):
                q_empty.wait((seg - cutlass.Int32(1)) & cutlass.Int32(1))
    else:
        if cutlass.const_expr(LOW_BIT_KV):
            # A skipped unit's converters skip too: no fill, no stop.
            if not skip:
                t_all = _bi_tma_segment(
                    tma_q,
                    tma_k,
                    tma_v,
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
                    cutlass.Int32(0),
                    cutlass.Int32(0),
                    None,
                    None,
                    block_table_tensor,
                    block_table_v_tensor,
                    fp8=fp8,
                )
                _bi_fp8_stop(fp8, cutlass.Int32(2) * t_all)
        else:
            if not skip:
                t_all = _bi_tma_segment(
                    tma_q,
                    tma_k,
                    tma_v,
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
                    cutlass.Int32(0),
                    cutlass.Int32(0),
                    None,
                    None,
                    block_table_tensor,
                    block_table_v_tensor,
                )
                _bi_drain(bars, cutlass.Int32(2) * t_all)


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
    nvvm.barrier_cta_arrive(_BAR_TMEM, TMEM_BAR_THREADS)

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
        b_major=1,
        k_dim=0,
    )
    # BMM1: S^T = K . Q^T -- K [128 keys x TILE_K] K-major, Q^T [N_Q x TILE_K] K-major.
    bmm1_desc = MmaDesc(
        M=TILE_N,
        N=N_Q,
        K=SLOT_K,
        bpe_a=BPE,
        bpe_b=BPE,
        tile_k_hw=CFG.TILE_K_HW,
        btranspose=False,
        cta_group=1,
        idesc=idesc_qk,
        kind=MMA_KIND,
    )
    # BMM2: O^T = V^T . P^T -- V^T [128 d x 128 keys] MN-major (d contiguous),
    # P^T [N_Q x 128 keys] MN-major (the N_Q values of one key contiguous).
    bmm2_desc = MmaDesc(
        M=128,
        N=N_Q,
        K=TILE_N,
        bpe_a=BPE,
        bpe_b=BPE,
        tile_k_hw=CFG.TILE_K_HW,
        atranspose=True,
        btranspose=True,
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
    #   ring load seq (K(0), K(1), V(0), K(2), V(1), ...): slot seq % STAGES, phase (seq // STAGES) & 1;
    #   S slot t % 2: the softmax releases it once per tile that used it, so
    #   BMM1(t) waits completion #(t // 2) of s_empty[t % 2], i.e. parity
    #   ((t // 2) - 1) & 1 -- which is 1 for t < 2 and passes a fresh barrier;
    #   p_full[t % 2] / bmm2_done[t % 2]: parity (t // 2) & 1.
    if n_tiles > cutlass.Int32(0):
        bars.mb_q_full.wait(cutlass.Int32(0))
        # Q^T of head-dim part h: its SLOT_ITERS granules of the granule-major Q buffer.
        desc_Q = [sQ[0].shifted(h * SLOT_ITERS * N_Q * GRANU_ELEMS).desc() for h in range(D_PARTS)]

        # Prologue: BMM1(0), one MMA per head-dim part (ring entries 0 .. D_PARTS - 1).
        for h in cutlass.range_constexpr(D_PARTS):
            slot0, phase0 = _kv_slot(cutlass.Int32(h), n_tiles)
            bars.mb_kv_full[slot0].wait(phase0)
            if cutlass.const_expr(GATHER_FENCE):
                # The gather stage's cp.async writes are generic-proxy: make them visible to the MMA's async-proxy reads.
                nvvm.fence_proxy("async.shared", space="cta")
            if cutlass.const_expr(h == 0):
                bars.mb_s_empty[0].wait(cutlass.Int32(1))
            nvvm.tcgen05_fence(nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)
            mma_ss(bmm1_desc, sK[slot0].desc(), desc_Q[h], tmem_raw.subview(cutlass.Int32(S_ACC_OFF[0])), accumulate=h > 0)
            elect_p = nvvm.elect_sync()
            if cutlass.const_expr(h == D_PARTS - 1):
                bars.mb_s_full[0].arrive(cta_group=1, pred=elect_p)
            bars.mb_kv_empty[slot0].arrive(cta_group=1, pred=elect_p)

        for i in cutlass.range(0, n_tiles, 1, unroll=1):
            # BMM1(i + 1) ahead of BMM2(i): the softmax of tile i overlaps the next
            # score tile, and the K slot is released as early as possible.
            if i + cutlass.Int32(1) < n_tiles:
                t_next = i + cutlass.Int32(1)
                par_next = t_next & cutlass.Int32(1)
                phase_s_empty = ((t_next // cutlass.Int32(2)) - cutlass.Int32(1)) & cutlass.Int32(1)
                s_off_next = _select_i32(par_next == cutlass.Int32(0), S_ACC_OFF[0], S_ACC_OFF[1])
                for h in cutlass.range_constexpr(D_PARTS):
                    slot_k, phase_k = _kv_slot(cutlass.Int32(D_PARTS) * (cutlass.Int32(2) * t_next - cutlass.Int32(1)) + cutlass.Int32(h), n_tiles)
                    bars.mb_kv_full[slot_k].wait(phase_k)
                    if cutlass.const_expr(GATHER_FENCE):
                        nvvm.fence_proxy("async.shared", space="cta")
                    if cutlass.const_expr(h == 0):
                        bars.mb_s_empty[par_next].wait(phase_s_empty)
                    nvvm.tcgen05_fence(nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)
                    mma_ss(bmm1_desc, sK[slot_k].desc(), desc_Q[h], tmem_raw.subview(s_off_next), accumulate=h > 0)
                    elect_p1 = nvvm.elect_sync()
                    if cutlass.const_expr(h == D_PARTS - 1):
                        bars.mb_s_full[par_next].arrive(cta_group=1, pred=elect_p1)
                    bars.mb_kv_empty[slot_k].arrive(cta_group=1, pred=elect_p1)

            seq_v = _select_i32(i + cutlass.Int32(1) < n_tiles, cutlass.Int32(2) * i + cutlass.Int32(2), cutlass.Int32(2) * n_tiles - cutlass.Int32(1))
            par_cur = i & cutlass.Int32(1)
            phase_p = (i // cutlass.Int32(2)) & cutlass.Int32(1)
            accum = cutlass.Boolean(i > cutlass.Int32(0))
            if cutlass.const_expr(BI):
                # Each absolute chunk folds from +0: its first PV overwrites the accumulator.
                accum = accum & (((lo + i) % cutlass.Int32(BI_CT)) != cutlass.Int32(0))
            # BMM2(i), one slot per head-dim part: part h's V^T rows feed O^T blocks h * O_BLOCKS_PER_PART + b.
            for h in cutlass.range_constexpr(D_PARTS):
                slot_v, phase_v = _kv_slot(cutlass.Int32(D_PARTS) * seq_v + cutlass.Int32(h), n_tiles)
                bars.mb_kv_full[slot_v].wait(phase_v)
                if cutlass.const_expr(GATHER_FENCE):
                    nvvm.fence_proxy("async.shared", space="cta")
                if cutlass.const_expr(h == 0):
                    if cutlass.const_expr(BI and (PAGED_KV or CFG.SEQ_KV_LENS_PRESENT)):
                        # Stale pool or padding rows past the KV length in the last tile: P is +0 there, but 0 * NaN reaches O.
                        if i == n_tiles - cutlass.Int32(1):
                            v_row_lo = _ek - (lo + i) * cutlass.Int32(TILE_N)
                            if v_row_lo < cutlass.Int32(TILE_N):
                                _bi_zero_v_tail(sVt[slot_v].base, v_row_lo)
                    bars.mb_p_full[par_cur].wait(phase_p)
                nvvm.tcgen05_fence(nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)
                desc_P = sP[par_cur].desc()
                for b in cutlass.range_constexpr(O_BLOCKS_PER_PART):
                    mma_ss(
                        bmm2_desc,
                        sVt[slot_v].shifted(b * 2 * TILE_N * GRANU_ELEMS).desc(),
                        desc_P,
                        tmem_raw.subview(cutlass.Int32(O_OFF[h * O_BLOCKS_PER_PART + b])),
                        accumulate=accum,
                    )
                elect_p2 = nvvm.elect_sync()
                if cutlass.const_expr(h == D_PARTS - 1):
                    bars.mb_bmm2_done[par_cur].arrive(cta_group=1, pred=elect_p2)
                bars.mb_kv_empty[slot_v].arrive(cta_group=1, pred=elect_p2)

    bars.mb_tmem_dealloc.wait(cutlass.Int32(0))
    tmem_dealloc(tmem_ptr_i32, TMEM_COLS, CTA_GROUP_KIND)


@cute.jit
def _bi_mma_segment(
    sQ,
    sK,
    sVt,
    sP,
    tmem_raw,
    bars,
    bmm1_desc,
    bmm2_desc,
    seq_kv_lens_tensor,
    seq_q_lens_addr,
    seqlen_q,
    seqlen_kv,
    batch_idx,
    split_idx,
    tok0,
    t0,
    seg,
    chunk0,
    nch,
    q_empty=None,
    kt=None,
):
    """One unit's MMAs over chunks [chunk0, chunk0 + nch) (the split CTA's own range when None); ``t0`` / ``seg`` are the
    CTA's tile and segment counts before it. Returns the segment's tile count."""
    lo, hi, _ek, _eq, _ql = _bi_unit_bounds(seq_kv_lens_tensor, seq_q_lens_addr, batch_idx, split_idx, seqlen_q, seqlen_kv, tok0, chunk0, nch)
    n_tiles = hi - lo

    # Barrier bookkeeping is arithmetic in the tile index (no loop-carried
    # pipeline state inside a data-dependent branch):
    #   ring load seq (K(0), K(1), V(0), K(2), V(1), ...): slot seq % STAGES, phase (seq // STAGES) & 1;
    #   S slot t % 2: the softmax releases it once per tile that used it, so
    #   BMM1(t) waits completion #(t // 2) of s_empty[t % 2], i.e. parity
    #   ((t // 2) - 1) & 1 -- which is 1 for t < 2 and passes a fresh barrier;
    #   p_full[t % 2] / bmm2_done[t % 2]: parity (t // 2) & 1.
    if n_tiles > cutlass.Int32(0):
        bars.mb_q_full.wait(seg & cutlass.Int32(1))
        desc_Q = sQ[0].desc()

        # Prologue: BMM1(0).
        # Ring loads, S / P parities: the CTA's running counts (t0 tiles, 2 * t0 loads before this segment).
        ld0 = cutlass.Int32(2) * t0
        if cutlass.const_expr(LOW_BIT_KV):
            # FP8 K/V: K(t0) is in TMEM buffer t0 % STAGES; the S MMA reads its A operand there.
            k_full, k_empty = kt
            par0 = t0 & cutlass.Int32(1)
            kb0 = t0 % cutlass.Int32(STAGES)
            k_full[kb0].wait((t0 // cutlass.Int32(STAGES)) & cutlass.Int32(1))
            bars.mb_s_empty[par0].wait(((t0 // cutlass.Int32(2)) - cutlass.Int32(1)) & cutlass.Int32(1))
            nvvm.tcgen05_fence(nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)
            mma_ts(
                bmm1_desc,
                tmem_raw.subview(cutlass.Int32(K_TMEM_OFF) + kb0 * cutlass.Int32(TILE_K // 2)),
                desc_Q,
                tmem_raw.subview(_select_i32(par0 == cutlass.Int32(0), S_ACC_OFF[0], S_ACC_OFF[1])),
            )
            elect_p = nvvm.elect_sync()
            bars.mb_s_full[par0].arrive(cta_group=1, pred=elect_p)
            k_empty[kb0].arrive(cta_group=1, pred=elect_p)
        else:
            slot0, phase0 = _kv_slot(ld0, n_tiles)
            bars.mb_kv_full[slot0].wait(phase0)
            if cutlass.const_expr(GATHER_FENCE):
                # The gather stage's cp.async writes are generic-proxy: make them visible to the MMA's async-proxy reads.
                nvvm.fence_proxy("async.shared", space="cta")
            par0 = t0 & cutlass.Int32(1)
            bars.mb_s_empty[par0].wait(((t0 // cutlass.Int32(2)) - cutlass.Int32(1)) & cutlass.Int32(1))
            nvvm.tcgen05_fence(nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)
            mma_ss(bmm1_desc, sK[slot0].desc(), desc_Q, tmem_raw.subview(_select_i32(par0 == cutlass.Int32(0), S_ACC_OFF[0], S_ACC_OFF[1])))
            elect_p = nvvm.elect_sync()
            bars.mb_s_full[par0].arrive(cta_group=1, pred=elect_p)
            bars.mb_kv_empty[slot0].arrive(cta_group=1, pred=elect_p)

        for i in cutlass.range(0, n_tiles, 1, unroll=1):
            # BMM1(i + 1) ahead of BMM2(i): the softmax of tile i overlaps the next
            # score tile, and the K slot is released as early as possible.
            if i + cutlass.Int32(1) < n_tiles:
                t_next = i + cutlass.Int32(1)
                if cutlass.const_expr(LOW_BIT_KV):
                    k_full, k_empty = kt
                    kb = (t0 + t_next) % cutlass.Int32(STAGES)
                    par_next = (t0 + t_next) & cutlass.Int32(1)
                    phase_s_empty = (((t0 + t_next) // cutlass.Int32(2)) - cutlass.Int32(1)) & cutlass.Int32(1)
                    k_full[kb].wait(((t0 + t_next) // cutlass.Int32(STAGES)) & cutlass.Int32(1))
                    bars.mb_s_empty[par_next].wait(phase_s_empty)
                    nvvm.tcgen05_fence(nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)
                    s_off_next = _select_i32(par_next == cutlass.Int32(0), S_ACC_OFF[0], S_ACC_OFF[1])
                    mma_ts(bmm1_desc, tmem_raw.subview(cutlass.Int32(K_TMEM_OFF) + kb * cutlass.Int32(TILE_K // 2)), desc_Q, tmem_raw.subview(s_off_next))
                    elect_p1 = nvvm.elect_sync()
                    bars.mb_s_full[par_next].arrive(cta_group=1, pred=elect_p1)
                    k_empty[kb].arrive(cta_group=1, pred=elect_p1)
                else:
                    slot_k, phase_k = _kv_slot(ld0 + cutlass.Int32(2) * t_next - cutlass.Int32(1), n_tiles)
                    par_next = (t0 + t_next) & cutlass.Int32(1)
                    phase_s_empty = (((t0 + t_next) // cutlass.Int32(2)) - cutlass.Int32(1)) & cutlass.Int32(1)
                    bars.mb_kv_full[slot_k].wait(phase_k)
                    if cutlass.const_expr(GATHER_FENCE):
                        nvvm.fence_proxy("async.shared", space="cta")
                    bars.mb_s_empty[par_next].wait(phase_s_empty)
                    nvvm.tcgen05_fence(nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)
                    s_off_next = _select_i32(par_next == cutlass.Int32(0), S_ACC_OFF[0], S_ACC_OFF[1])
                    mma_ss(bmm1_desc, sK[slot_k].desc(), desc_Q, tmem_raw.subview(s_off_next))
                    elect_p1 = nvvm.elect_sync()
                    bars.mb_s_full[par_next].arrive(cta_group=1, pred=elect_p1)
                    bars.mb_kv_empty[slot_k].arrive(cta_group=1, pred=elect_p1)

            seq_v = _select_i32(i + cutlass.Int32(1) < n_tiles, cutlass.Int32(2) * i + cutlass.Int32(2), cutlass.Int32(2) * n_tiles - cutlass.Int32(1))
            slot_v, phase_v = _kv_slot(ld0 + seq_v, n_tiles)
            if cutlass.const_expr(LOW_BIT_KV):
                # The shared ring holds V tiles only: V(t0 + i) is in slot (t0 + i) % STAGES.
                slot_v = (t0 + i) % cutlass.Int32(STAGES)
                phase_v = ((t0 + i) // cutlass.Int32(STAGES)) & cutlass.Int32(1)
            par_cur = (t0 + i) & cutlass.Int32(1)
            phase_p = ((t0 + i) // cutlass.Int32(2)) & cutlass.Int32(1)
            bars.mb_kv_full[slot_v].wait(phase_v)
            if cutlass.const_expr(GATHER_FENCE):
                nvvm.fence_proxy("async.shared", space="cta")
            if cutlass.const_expr(BI and (PAGED_KV or CFG.SEQ_KV_LENS_PRESENT)):
                # Stale pool or padding rows past the KV length in the last tile: P is +0 there, but 0 * NaN reaches O.
                if i == n_tiles - cutlass.Int32(1):
                    v_row_lo = _ek - (lo + i) * cutlass.Int32(TILE_N)
                    if v_row_lo < cutlass.Int32(TILE_N):
                        _bi_zero_v_tail(sVt[slot_v].base, v_row_lo)
            bars.mb_p_full[par_cur].wait(phase_p)
            nvvm.tcgen05_fence(nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)
            desc_P = sP[par_cur].desc()
            accum = cutlass.Boolean(i > cutlass.Int32(0))
            if cutlass.const_expr(BI):
                # Each absolute chunk folds from +0: its first PV overwrites the accumulator.
                accum = accum & (((lo + i) % cutlass.Int32(BI_CT)) != cutlass.Int32(0))
            for blk in cutlass.range_constexpr(O_BLOCKS):
                mma_ss(
                    bmm2_desc,
                    sVt[slot_v].shifted(blk * 2 * TILE_N * GRANU_ELEMS).desc(),
                    desc_P,
                    tmem_raw.subview(cutlass.Int32(O_OFF[blk])),
                    accumulate=accum,
                )
            elect_p2 = nvvm.elect_sync()
            bars.mb_bmm2_done[par_cur].arrive(cta_group=1, pred=elect_p2)
            bars.mb_kv_empty[slot_v].arrive(cta_group=1, pred=elect_p2)
        if cutlass.const_expr(BI_PERSIST):
            # Every BMM1 of this segment read Q: release the buffer to the next segment's load.
            q_empty.arrive(cta_group=1, pred=nvvm.elect_sync())
    return n_tiles


@cute.jit
def _bi_mma_warp_group(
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
    n_batch=1,
    n_head_groups=1,
    skip=False,
    q_empty=None,
    kt=None,
):
    tmem_alloc(tmem_ptr_i32, TMEM_COLS, CTA_GROUP_KIND)
    nvvm.barrier_cta_arrive(_BAR_TMEM, TMEM_BAR_THREADS)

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
        b_major=1,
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
    # BMM2: O^T = V^T . P^T -- V^T [128 d x 128 keys] MN-major (d contiguous),
    # P^T [N_Q x 128 keys] MN-major (the N_Q values of one key contiguous).
    bmm2_desc = MmaDesc(
        M=128,
        N=N_Q,
        K=TILE_N,
        bpe_a=BPE,
        bpe_b=BPE,
        tile_k_hw=CFG.TILE_K_HW,
        atranspose=True,
        btranspose=True,
        cta_group=1,
        idesc=idesc_pv,
        kind=MMA_KIND,
    )

    if cutlass.const_expr(use_pdl):
        # PDL: the TMEM allocation and the descriptor builds above are this role's prologue; its first global read (the lengths) is below.
        wait_on_dependent_grids()
    if cutlass.const_expr(BI_PERSIST):
        item, end, s_b, s_cum, s_nb = _bi_seg_begin(seq_kv_lens_tensor, seq_q_lens_addr, seqlen_q, seqlen_kv, n_batch, n_head_groups)
        t0 = cutlass.Int32(0)
        seg = cutlass.Int32(0)
        while item < end:
            s_r = item - s_cum
            s_len = cute.math.min(s_nb - s_r % s_nb, end - item)
            t0 = t0 + _bi_mma_segment(
                sQ,
                sK,
                sVt,
                sP,
                tmem_raw,
                bars,
                bmm1_desc,
                bmm2_desc,
                seq_kv_lens_tensor,
                seq_q_lens_addr,
                seqlen_q,
                seqlen_kv,
                s_b,
                split_idx,
                tok0,
                t0,
                seg,
                s_r % s_nb,
                s_len,
                q_empty,
                kt,
            )
            seg = seg + cutlass.Int32(1)
            item, s_b, s_cum, s_nb = _bi_seg_advance(
                seq_kv_lens_tensor, seq_q_lens_addr, seqlen_q, seqlen_kv, n_batch, n_head_groups, item + s_len, s_b, s_cum, s_nb
            )
    else:
        if not skip:
            _bi_mma_segment(
                sQ,
                sK,
                sVt,
                sP,
                tmem_raw,
                bars,
                bmm1_desc,
                bmm2_desc,
                seq_kv_lens_tensor,
                seq_q_lens_addr,
                seqlen_q,
                seqlen_kv,
                batch_idx,
                split_idx,
                tok0,
                cutlass.Int32(0),
                cutlass.Int32(0),
                None,
                None,
                None,
                kt,
            )

    bars.mb_tmem_dealloc.wait(cutlass.Int32(0))
    tmem_dealloc(tmem_ptr_i32, TMEM_COLS, CTA_GROUP_KIND)


@cute.jit
def _bi_zero_v_tail(v_slot_base, row_lo):
    """Zero key rows ``[row_lo, TILE_N)`` of one V slot: whole 128 B rows of every 64-column subtile (the swizzle only
    permutes granules inside a row), then make the generic-proxy stores visible to the MMA. A box-loaded paged tile stops at
    the partial page's end: the rows past it are pages past the batch's last live page, which load as TMA-OOB zeros. This
    one warp's loop sits on the last PV MMA's path, so its cost is linear in the rows it stores."""
    lane = cute.arch.thread_idx()[0] % cutlass.Int32(32)
    zero = cutlass.Int32(0)
    row_granules = CFG.V_SWZ_BYTES // 16
    row_hi = cutlass.Int32(TILE_N)
    if cutlass.const_expr(PAGED_KV and not GATHER and PAGE_SIZE < TILE_N and TILE_N % PAGE_SIZE == 0):
        row_hi = (row_lo + cutlass.Int32(PAGE_SIZE - 1)) // cutlass.Int32(PAGE_SIZE) * cutlass.Int32(PAGE_SIZE)
    rows = row_hi - row_lo
    per_sub = rows * cutlass.Int32(row_granules)
    for g in cutlass.range(lane, per_sub * cutlass.Int32(TILE_O // GRANU_ELEMS), 32, unroll=1):
        sub = g // per_sub
        rem = g - sub * per_sub
        row = row_lo + rem // cutlass.Int32(row_granules)
        elem = sub * cutlass.Int32(TILE_N * GRANU_ELEMS) + row * cutlass.Int32(GRANU_ELEMS) + (rem % cutlass.Int32(row_granules)) * cutlass.Int32(8)
        st_shared_v4(v_slot_base.subview(elem).data_ptr(), (zero, zero, zero, zero), cutlass.Int32)
    nvvm.fence_proxy("async.shared", space="cta")
    nvvm.bar_warp_sync(cute.arch.FULL_MASK)


@cute.jit
def _warp_reduce_max(x):
    # One redux.sync per column at sixteen columns, where the sixteen butterflies below were the longest step of every KV
    # tile's serial chain; at eight columns the butterfly is as fast.
    if cutlass.const_expr(COLS == 16 and _target_has_redux_f32()):
        # redux.sync keeps a subnormal maximum; flush it as the butterfly's max.ftz does, so every plan stores the same Stats.
        m = cute.arch.warp_redux_sync(x, "fmax")
        return cute.math.max(m, m, ftz=True)
    # ftz=True (the FMNMX intrinsic, as tile_dsl's row_max_reduction and the sparse sibling spell it): the bare
    # cute.math.max lowers to compare + select -- FSETP.NAN + FSETP.GTU + two FSEL per max, every predicate register busy
    # -- which tipped the 18-warp (N_Q = 64) tile's KV loop over ptxas's 96-register cap; the inline-asm max.f32 form
    # pins its operands around each asm block and spilled more.  Softmax maxima are finite or -inf, so only a score below
    # the fp32 normal range (|s| < 2^-126) could read differently (flushed to 0).
    for off in cutlass.range_constexpr(5):
        x = cute.math.max(x, cutlass.Float32(nvvm.shfl_sync(0xFFFFFFFF, x, 16 >> off, 31, kind=nvvm.Shfl.BFLY)), ftz=True)
    return x


@cute.jit
def _warp_reduce_sum(x):
    for off in cutlass.range_constexpr(5):
        x = x + cutlass.Float32(nvvm.shfl_sync(0xFFFFFFFF, x, 16 >> off, 31, kind=nvvm.Shfl.BFLY))
    return x


@cute.jit
def _bi_epilogue(
    tmem_base,
    bars,
    o_tensor,
    lse_tensor,
    sinks_tensor,
    n_tiles,
    m_vec,
    l_vec,
    bm_vec,
    bl_vec,
    bi_om,
    lane,
    col0,
    G,
    head_idx,
    batch_idx,
    split_idx,
    n_batch,
    tok0,
    seqlen_q,
    q_len_b,
    t0=0,
    o_scale=None,
):
    """The class's unit end. Fused: the last chunk merges into the registers on every lane (tcgen05.ld needs the warp
    converged; a row with no earlier chunk merges with the init state), then ``O * rcp(L) + 0`` (under O_SCALE
    ``(O * rcp(L)) * o_scale + 0``, FP8 K/V's descale_v in the class's order) and the Stats in the plan's base. Split (one chunk per CTA): the chunk's raw state for the ordered fixup -- O unnormalized, then (m, l)
    in the two Stats planes; an empty chunk or a trimmed row stores the init state (0, -inf, 0)."""
    ZERO = cutlass.Float32(0.0)
    NEG_INF = cutlass.Float32(float("-inf"))
    if n_tiles > cutlass.Int32(0):
        t_last = cutlass.Int32(t0) + n_tiles - cutlass.Int32(1)
        bars.mb_bmm2_done[t_last & cutlass.Int32(1)].wait((t_last // cutlass.Int32(2)) & cutlass.Int32(1))
        nvvm.tcgen05_fence(nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)
    o_c = []
    for blk in cutlass.range_constexpr(O_BLOCKS):
        vals = cutlass.Vector.from_elements(tuple(ZERO for _ in range(COLS)), cutlass.Float32)
        if n_tiles > cutlass.Int32(0):
            vals = nvvm.tcgen05_ld("32x32b", nvvm.make_tmem_ptr(tmem_base + cutlass.Int32(O_OFF[blk]) + col0, cutlass.Float32), num=COLS)
            nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
        o_c.append(vals)
    if cutlass.const_expr(CFG.SEQ_Q_LENS_PRESENT == 0):
        q_len_b = seqlen_q
    o_batch = batch_idx + split_idx * n_batch
    oo = cutlass.make_array_view(o_tensor)
    D_V = cutlass.const_expr(o_tensor.shape[3])
    my_m = ZERO
    my_l = ZERO
    my_live = lane < cutlass.Int32(0)  # False
    for j in cutlass.range_constexpr(COLS):
        jg = col0 + cutlass.Int32(j)
        tok_j = tok0 + jg // G
        head_j = head_idx * G + (jg % G)
        live_j = tok_j < seqlen_q
        if cutlass.const_expr(Q_BOX_ROWS < N_Q):
            live_j = live_j & (jg < cutlass.Int32(Q_BOX_ROWS))
        trim_j = tok_j >= q_len_b
        if cutlass.const_expr(SPLIT_KV > 1):
            dead = (cutlass.Float32(l_vec[j]) <= ZERO) | trim_j | (n_tiles <= cutlass.Int32(0))
            stat_m = _select_f32(dead, NEG_INF, cutlass.Float32(m_vec[j]))
            stat_l = _select_f32(dead, ZERO, cutlass.Float32(l_vec[j]))
            vals = [_select_f32(dead, ZERO, cutlass.Float32(o_c[blk][j])) for blk in range(O_BLOCKS)]
        else:
            top, a1, a2 = bi_arith.merge_coeffs(cutlass.Float32(bm_vec[j]), cutlass.Float32(m_vec[j]))
            fin_l = fp_rn.fma(cutlass.Float32(l_vec[j]), a2, fp_rn.mul(cutlass.Float32(bl_vec[j]), a1))
            sink = None
            if cutlass.const_expr(CFG.HAS_SINK):
                sink = cutlass.Float32(cutlass.make_array_view(sinks_tensor)[head_j])
            inv, stat_m = bi_arith.finalize(top, fin_l, sink, CFG.STATS_LOG2)
            if cutlass.const_expr(CFG.SEQ_Q_LENS_PRESENT):
                inv = _select_f32(trim_j, ZERO, inv)
                stat_m = _select_f32(trim_j, NEG_INF, stat_m)
            stat_l = ZERO
            vals = []
            for blk in cutlass.range_constexpr(O_BLOCKS):
                merged = fp_rn.fma(cutlass.Float32(o_c[blk][j]), a2, fp_rn.mul(bi_om[blk * COLS + j], a1))
                if cutlass.const_expr(O_SCALE):
                    vals.append(fp_rn.add(fp_rn.mul(fp_rn.mul(merged, inv), o_scale), ZERO))
                else:
                    vals.append(fp_rn.add(fp_rn.mul(merged, inv), ZERO))
        is_mine = lane == cutlass.Int32(j)
        my_m = _select_f32(is_mine, stat_m, my_m)
        my_l = _select_f32(is_mine, stat_l, my_l)
        my_live = my_live | (is_mine & live_j)
        for blk in cutlass.range_constexpr(O_BLOCKS):
            d_idx = lane + cutlass.Int32(blk * 128)
            if live_j & (d_idx < cutlass.Int32(D_V)):
                o_row = oo[cutlass.Int64(o_batch), cutlass.Int64(tok_j), cutlass.Int64(head_j), :]
                o_row[d_idx] = vals[blk].to(o_tensor.element_type)
    if cutlass.const_expr(lse_tensor is not None):
        lse_arr = cutlass.make_array_view(lse_tensor)
        if my_live:
            jg = col0 + lane
            lse_arr[o_batch, head_idx * G + (jg % G), tok0 + jg // G] = my_m
            if cutlass.const_expr(SPLIT_KV > 1):
                lse_arr[o_batch + n_batch * cutlass.Int32(SPLIT_KV), head_idx * G + (jg % G), tok0 + jg // G] = my_l


@cute.jit
def _bi_seg_tiles(seq_kv_lens_tensor, seq_q_lens_addr, batch_idx, seqlen_q, seqlen_kv):
    """Live KV tiles of a batch's units (one token unit, no window: tiles [0, n))."""
    _lo, hi, _k, _q, _l = _bi_unit_bounds(
        seq_kv_lens_tensor, seq_q_lens_addr, batch_idx, cutlass.Int32(0), seqlen_q, seqlen_kv, cutlass.Int32(0), cutlass.Int32(0), cutlass.Int32(SPLIT_KV)
    )
    return hi


@cute.jit
def _bi_seg_chunks(seq_kv_lens_tensor, seq_q_lens_addr, batch_idx, seqlen_q, seqlen_kv):
    """Live absolute chunks of a batch's units (one token unit, no window: chunks [0, n))."""
    return (_bi_seg_tiles(seq_kv_lens_tensor, seq_q_lens_addr, batch_idx, seqlen_q, seqlen_kv) + cutlass.Int32(BI_CT - 1)) // cutlass.Int32(BI_CT)


@cute.jit
def _bi_seg_advance(seq_kv_lens_tensor, seq_q_lens_addr, seqlen_q, seqlen_kv, n_batch, n_groups, item, b, cum, n_b):
    """Move the item cursor's batch forward until ``item`` falls inside it. Items run batch-major, then head group, then chunk."""
    while (b < n_batch - cutlass.Int32(1)) & (item >= cum + n_groups * n_b):
        cum = cum + n_groups * n_b
        b = b + cutlass.Int32(1)
        n_b = _bi_seg_chunks(seq_kv_lens_tensor, seq_q_lens_addr, b, seqlen_q, seqlen_kv)
    return item, b, cum, n_b


@cute.jit
def _bi_seg_lane_tiles(seq_kv_lens_tensor, seq_q_lens_addr, b, seqlen_q, seqlen_kv, n_batch):
    """Live KV tiles of batch ``b`` (0 past the last batch, whose lengths are never read past)."""
    t = _bi_seg_tiles(seq_kv_lens_tensor, seq_q_lens_addr, cute.math.min(b, n_batch - cutlass.Int32(1)), seqlen_q, seqlen_kv)
    return _select_i32(b < n_batch, t, cutlass.Int32(0))


@cute.jit
def _bi_seg_begin(seq_kv_lens_tensor, seq_q_lens_addr, seqlen_q, seqlen_kv, n_batch, n_groups):
    """This CTA's contiguous share [start, end) of the launch's live items, and the cursor at ``start``. CTA k takes items
    [floor(k N / n), floor((k + 1) N / n)) of the launch's N live items. Every role computes it identically from the same
    lengths, each with a whole converged warp: its lanes read 32 batches per step and prefix-sum them by shuffles, so a
    role reads ceil(B / 32) lengths in turn instead of walking the batches one by one. One loop body serves both passes (the
    first counts N, the second finds the batch holding ``start``): every role inlines it, and a larger body stalls each
    CTA's start on instruction fetch."""
    lane = cutlass.Int32(cute.arch.lane_idx())
    n_blk = (n_batch + cutlass.Int32(31)) // cutlass.Int32(32)
    n_cta = cutlass.Int64(cute.arch.grid_dim()[0])
    cta = cutlass.Int64(cute.arch.block_idx()[0])
    total = cutlass.Int32(0)
    start = cutlass.Int32(0)
    end = cutlass.Int32(0)
    b = cutlass.Int32(0)
    cum = cutlass.Int32(0)
    n_b = cutlass.Int32(0)
    cum_i = cutlass.Int32(0)
    for step in cutlass.range(0, n_blk + n_blk, 1, unroll=1):
        find = step >= n_blk
        if step == n_blk:
            start = cutlass.Int32((cta * cutlass.Int64(total)) // n_cta)
            end = cutlass.Int32(((cta + cutlass.Int64(1)) * cutlass.Int64(total)) // n_cta)
        base = (step - _select_i32(find, n_blk, cutlass.Int32(0))) * cutlass.Int32(32)
        c = (_bi_seg_lane_tiles(seq_kv_lens_tensor, seq_q_lens_addr, base + lane, seqlen_q, seqlen_kv, n_batch) + cutlass.Int32(BI_CT - 1)) // cutlass.Int32(
            BI_CT
        )
        it = n_groups * c
        ii = it
        for offset in (1, 2, 4, 8, 16):
            ii = _select_i32(lane >= cutlass.Int32(offset), ii + cute.arch.shuffle_sync_up(ii, offset), ii)
        blk = cute.arch.shuffle_sync(ii, 31)
        # Prefixes do not decrease across the lanes, so the batch holding ``start`` sits at the lane count of those ending
        # at or before it.
        src = cute.math.min(cute.arch.popc(cute.arch.vote_ballot_sync(cum_i + ii <= start)), cutlass.Int32(31))
        h_cum = cute.arch.shuffle_sync(cum_i + ii - it, src)
        h_c = cute.arch.shuffle_sync(c, src)
        hit = find & (start >= cum_i) & (start < cum_i + blk)
        b = _select_i32(hit, base + src, b)
        cum = _select_i32(hit, h_cum, cum)
        n_b = _select_i32(hit, h_c, n_b)
        total = total + _select_i32(find, cutlass.Int32(0), blk)
        cum_i = cum_i + _select_i32(find, blk, cutlass.Int32(0))
    return start, end, b, cum, n_b


@cute.jit
def _bi_persist_dead_stats(seq_kv_lens_tensor, seq_q_lens_addr, lse_tensor, seqlen_q, seqlen_kv, n_batch, n_groups, tidx):
    """The persistent split's dead slots: every chunk at or past a unit's live count stores (m, l) = (-inf, 0), so the
    ordered fixup reads it as empty. Batches are dealt to the CTAs round-robin; the softmax threads share a batch's slots."""
    n_cta = cutlass.Int32(cute.arch.grid_dim()[0])
    lanes = cutlass.Int32(SOFTMAX_WARPS * 32)
    for b in cutlass.range(cutlass.Int32(cute.arch.block_idx()[0]), n_batch, n_cta, unroll=1):
        n_b = _bi_seg_chunks(seq_kv_lens_tensor, seq_q_lens_addr, b, seqlen_q, seqlen_kv)
        dead = cutlass.Int32(SPLIT_KV) - n_b
        for f in cutlass.range(tidx, n_groups * dead * cutlass.Int32(Q_BOX_ROWS), lanes, unroll=1):
            row = f % cutlass.Int32(Q_BOX_ROWS)
            rest = f // cutlass.Int32(Q_BOX_ROWS)
            tok = row // cutlass.Int32(HEADS_PER_TILE)
            if tok < seqlen_q:
                head = (rest // dead) * cutlass.Int32(HEADS_PER_TILE) + row % cutlass.Int32(HEADS_PER_TILE)
                _bi_store_dead_stats(lse_tensor, b, n_b + rest % dead, n_batch, head, tok)


@cute.jit
def _bi_fold_quad(o_tensor, lse_tensor, final_o, final_lse, sinks_tensor, n_batch, batch_idx, tok, head, d0, trim):
    """The in-launch form of the class's ordered fixup (``sm90/f16_three_wg/bi_fixup.py``, ascending) for four columns of one
    row: the chunks' (m, l) merge in chunk order, O folds through the last live chunk, then the fused epilogue's finish.
    Every step is the fixup's explicitly rounded one, so the bits are the two-launch plan's."""
    ZERO = cutlass.Float32(0.0)
    NEG_INF = cutlass.Float32(float("-inf"))
    lse_arr = cutlass.make_array_view(lse_tensor)
    oo = cutlass.make_array_view(o_tensor)
    ms = cutlass.Array(cutlass.Float32, SPLIT_KV, alignment=4)
    ls = cutlass.Array(cutlass.Float32, SPLIT_KV, alignment=4)
    count = cutlass.Int32(0)
    for k in cutlass.range_constexpr(SPLIT_KV):
        plane = batch_idx + cutlass.Int32(k) * n_batch
        ms[k] = cutlass.Float32(lse_arr[plane, head, tok])
        ls[k] = cutlass.Float32(lse_arr[plane + n_batch * cutlass.Int32(SPLIT_KV), head, tok])
        if ls[k] != ZERO:
            count = cutlass.Int32(k + 1)
    acc = cutlass.Array(cutlass.Float32, 4, alignment=4)
    for i in cutlass.range_constexpr(4):
        acc[i] = ZERO
    big_m, big_l = NEG_INF, ZERO
    d_v = cutlass.const_expr(final_o.shape[3])
    for k in cutlass.range_constexpr(SPLIT_KV):
        top, a1, a2 = bi_arith.merge_coeffs(big_m, ms[k])
        big_l = fp_rn.fma(ls[k], a2, fp_rn.mul(big_l, a1))
        if cutlass.Int32(k) < count:
            o_row = oo[cutlass.Int64(batch_idx + cutlass.Int32(k) * n_batch), cutlass.Int64(tok), cutlass.Int64(head), :]
            for i in cutlass.range_constexpr(4):
                if d0 + cutlass.Int32(i) < cutlass.Int32(d_v):
                    acc[i] = fp_rn.fma(cutlass.Float32(o_row[d0 + cutlass.Int32(i)]), a2, fp_rn.mul(acc[i], a1))
        big_m = top
    sink = None
    if cutlass.const_expr(CFG.HAS_SINK):
        sink = cutlass.Float32(cutlass.make_array_view(sinks_tensor)[head])
    inv, stat = bi_arith.finalize(big_m, big_l, sink, CFG.STATS_LOG2)
    if cutlass.const_expr(CFG.SEQ_Q_LENS_PRESENT):
        inv = _select_f32(trim, ZERO, inv)
        stat = _select_f32(trim, NEG_INF, stat)
    fo = cutlass.make_array_view(final_o)
    o_out = fo[cutlass.Int64(batch_idx), cutlass.Int64(tok), cutlass.Int64(head), :]
    for i in cutlass.range_constexpr(4):
        if d0 + cutlass.Int32(i) < cutlass.Int32(d_v):
            o_out[d0 + cutlass.Int32(i)] = fp_rn.add(fp_rn.mul(acc[i], inv), ZERO).to(final_o.element_type)
    if cutlass.const_expr(final_lse is not None):
        if d0 == cutlass.Int32(0):
            cutlass.make_array_view(final_lse)[batch_idx, head, tok] = stat


@cute.jit
def _bi_store_dead_stats(lse_tensor, batch_idx, chunk, n_batch, head, tok):
    """A dead split slot's (m, l) = (-inf, 0), which the ordered fixup reads as empty (it never reads that slot's O)."""
    lse_arr = cutlass.make_array_view(lse_tensor)
    lse_arr[batch_idx + chunk * n_batch, head, tok] = cutlass.Float32(float("-inf"))
    lse_arr[batch_idx + chunk * n_batch + n_batch * cutlass.Int32(SPLIT_KV), head, tok] = cutlass.Float32(0.0)


@cute.jit
def _bi_store_chunk(tmem_base, o_tensor, lse_tensor, m_vec, l_vec, lane, col0, G, head_idx, batch_idx, chunk, n_batch, tok0, seqlen_q, q_len_b):
    """A finished chunk's raw split partial from O^T in TMEM, exactly as _bi_epilogue's split branch stores a walked chunk:
    O unnormalized, then (m, l) in the two Stats planes; a row without a live key or a trimmed row stores the init state."""
    ZERO = cutlass.Float32(0.0)
    NEG_INF = cutlass.Float32(float("-inf"))
    o_c = []
    for blk in cutlass.range_constexpr(O_BLOCKS):
        vals = nvvm.tcgen05_ld("32x32b", nvvm.make_tmem_ptr(tmem_base + cutlass.Int32(O_OFF[blk]) + col0, cutlass.Float32), num=COLS)
        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
        o_c.append(vals)
    if cutlass.const_expr(CFG.SEQ_Q_LENS_PRESENT == 0):
        q_len_b = seqlen_q
    o_batch = batch_idx + chunk * n_batch
    oo = cutlass.make_array_view(o_tensor)
    D_V = cutlass.const_expr(o_tensor.shape[3])
    my_m = ZERO
    my_l = ZERO
    my_live = lane < cutlass.Int32(0)  # False
    for j in cutlass.range_constexpr(COLS):
        jg = col0 + cutlass.Int32(j)
        tok_j = tok0 + jg // G
        head_j = head_idx * G + (jg % G)
        live_j = tok_j < seqlen_q
        if cutlass.const_expr(Q_BOX_ROWS < N_Q):
            live_j = live_j & (jg < cutlass.Int32(Q_BOX_ROWS))
        dead = (cutlass.Float32(l_vec[j]) <= ZERO) | (tok_j >= q_len_b)
        stat_m = _select_f32(dead, NEG_INF, cutlass.Float32(m_vec[j]))
        stat_l = _select_f32(dead, ZERO, cutlass.Float32(l_vec[j]))
        is_mine = lane == cutlass.Int32(j)
        my_m = _select_f32(is_mine, stat_m, my_m)
        my_l = _select_f32(is_mine, stat_l, my_l)
        my_live = my_live | (is_mine & live_j)
        for blk in cutlass.range_constexpr(O_BLOCKS):
            d_idx = lane + cutlass.Int32(blk * 128)
            if live_j & (d_idx < cutlass.Int32(D_V)):
                o_row = oo[cutlass.Int64(o_batch), cutlass.Int64(tok_j), cutlass.Int64(head_j), :]
                o_row[d_idx] = _select_f32(dead, ZERO, cutlass.Float32(o_c[blk][j])).to(o_tensor.element_type)
    lse_arr = cutlass.make_array_view(lse_tensor)
    if my_live:
        jg = col0 + lane
        lse_arr[o_batch, head_idx * G + (jg % G), tok0 + jg // G] = my_m
        lse_arr[o_batch + n_batch * cutlass.Int32(SPLIT_KV), head_idx * G + (jg % G), tok0 + jg // G] = my_l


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
    use_pdl: cutlass.Constexpr[bool] = False,
    # In-launch reduction: this role's code is followed by the reduction, behind the tensor-memory release at its end.
    reduce_follows: cutlass.Constexpr[bool] = False,
    key_mask=None,
    o_scale=None,
    th=None,
):
    nvvm.barrier_cta_sync(barrier_id=_BAR_TMEM, thread_count=TMEM_BAR_THREADS)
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
    lo, hi, eff_seqlen_kv, eff_seqlen_q, q_len_b = _unit_bounds(seq_kv_lens_tensor, seq_q_lens_addr, batch_idx, split_idx, seqlen_q, seqlen_kv, tok0)
    n_tiles = hi - lo
    causal_diag = cutlass.Int32(0)
    if cutlass.const_expr(CFG.BOTTOM_RIGHT):
        causal_diag = eff_seqlen_kv - eff_seqlen_q

    NEG_INF = cutlass.Float32(float("-inf"))
    ZERO = cutlass.Float32(0.0)
    ONE = cutlass.Float32(1.0)
    # Running column state: max in the scaled log2 domain (-inf = no live key
    # yet), this lane's partial sum (the lane sum is reduced once, at the end).
    m_vec = cutlass.Vector.from_elements(tuple(NEG_INF for _ in range(COLS)), cutlass.Float32)
    l_vec = cutlass.Vector.from_elements(tuple(ZERO for _ in range(COLS)), cutlass.Float32)
    # The class: the chunk's 0-substituted max, and the merged chunks (max, sum, O^T in registers: this lane's d row).
    ms_vec = cutlass.Vector.from_elements(tuple(NEG_INF for _ in range(COLS)), cutlass.Float32)
    bm_vec = cutlass.Vector.from_elements(tuple(NEG_INF for _ in range(COLS)), cutlass.Float32)
    bl_vec = cutlass.Vector.from_elements(tuple(ZERO for _ in range(COLS)), cutlass.Float32)
    bi_om = None
    if cutlass.const_expr(BI):
        bi_om = cutlass.Array(cutlass.Float32, O_BLOCKS * COLS, alignment=4)
        for k in cutlass.range_constexpr(O_BLOCKS * COLS):
            bi_om[k] = ZERO

    red_ptr = Pointer(red_smem.data_ptr(), dtype=cutlass.Float32)
    mred_ptr = Pointer(mred_smem.data_ptr(), dtype=cutlass.Int32)
    # The column each thread publishes into its group's max slot (lanes 16..31 repeat 0..15: a duplicate max is idempotent),
    # the group's slot index, and the group's first warp (it re-arms the slot two tiles ahead).
    key_col = (tidx % cutlass.Int32(32)) % cutlass.Int32(COLS)
    grp = col0 // cutlass.Int32(COLS)
    group_lead = (sm_warp % cutlass.Int32(4)) == cutlass.Int32(0)
    if cutlass.const_expr(TH_KV):
        th_head, th_pages, th_first = _th_unit(head_idx, eff_seqlen_q, eff_seqlen_kv)

    for i in cutlass.range(0, n_tiles, 1, unroll=1):
        kv_tile = lo + i
        par = i & cutlass.Int32(1)
        phase_i = (i // cutlass.Int32(2)) & cutlass.Int32(1)
        s_off = _select_i32(par == cutlass.Int32(0), S_ACC_OFF[0], S_ACC_OFF[1])

        if cutlass.const_expr(TH_KV):
            # This lane's key scales, issued before the S wait so the loads land behind it.
            th_ks, th_vs = _th_key_scales(th, batch_idx, th_head, th_pages, th_first, kv_tile * cutlass.Int32(TILE_N) + lane)
        bars.mb_s_full[par].wait(phase_i)
        nvvm.tcgen05_fence(nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)
        s_raw = nvvm.tcgen05_ld("32x32b", nvvm.make_tmem_ptr(tmem_base + s_off + col0, cutlass.Float32), num=COLS)
        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
        nvvm.tcgen05_fence(nvvm.Tcgen05Fence.BEFORE_THREAD_SYNC)
        bars.mb_s_empty[par].arrive()

        key_abs = kv_tile * cutlass.Int32(TILE_N) + lane
        # Per-column (= per Q row) mask in the transposed orientation: the key
        # index = the thread's lane, the Q token = the unit's first token + the column's row // G.
        s_cols = []
        for j in cutlass.range_constexpr(COLS):
            # The class reduces the raw scores (its max is scaled once, per row).
            v = cutlass.Float32(s_raw[j]) if cutlass.const_expr(BI) else cutlass.Float32(s_raw[j]) * scale_log2
            if cutlass.const_expr(TH_KV):
                v = fp_rn.mul(v, th_ks)
            if cutlass.const_expr(CFG.MASK_FLAGS != 0 or KEY_MASK):
                q_abs = tok0 + (col0 + cutlass.Int32(j)) // G
                masked = None
                if cutlass.const_expr(CFG.MASK_FLAGS & MASK_PADDED):
                    masked = key_abs >= eff_seqlen_kv
                if cutlass.const_expr(CFG.MASK_FLAGS & MASK_CAUSAL):
                    term = key_abs > (q_abs + causal_diag + cutlass.Int32(CFG.WINDOW_RIGHT))
                    masked = term if masked is None else (masked | term)
                if cutlass.const_expr(CFG.MASK_FLAGS & MASK_SWA):
                    term = key_abs < (q_abs + causal_diag - cutlass.Int32(CFG.WINDOW_LEFT))
                    masked = term if masked is None else (masked | term)
                if cutlass.const_expr(KEY_MASK):
                    # Columns past S_q read the last row's word (never stored).
                    word = cutlass.Uint32(key_mask[batch_idx, cute.math.min(q_abs, seqlen_q - cutlass.Int32(1)), key_abs // cutlass.Int32(32)])
                    term = ((word >> cutlass.Uint32(key_abs % cutlass.Int32(32))) & cutlass.Uint32(1)) == cutlass.Uint32(0)
                    masked = term if masked is None else (masked | term)
                v = _select_f32(masked, NEG_INF, v)
            s_cols.append(v)

        # Column max over the tile's 128 keys: butterfly inside the warp, then the group's four warps meet in the
        # tile's 16-word slot through red.shared.max on order-preserving keys; after the barrier every lane reads the
        # 16 group maxima back (no fold, nothing retained across the exchange).  The slot rotates per tile and the
        # group's first warp re-arms the slot two tiles ahead: its last readers passed this tile's barrier, its next
        # writers wait the next one, so the one barrier per tile orders every reuse.
        mbase = ((i % cutlass.Int32(MAX_RED_SLOTS)) * cutlass.Int32(COL_GROUPS) + grp) * cutlass.Int32(COLS)
        my_key = cutlass.Int32(INT32_MIN)
        for j in cutlass.range_constexpr(COLS):
            my_key = _select_i32(key_col == cutlass.Int32(j), _max_key(_warp_reduce_max(s_cols[j])), my_key)
        nvvm.inline_ptx("red.shared.max.s32 [{$r0}], {$r1};", read_only_args=[mred_smem.subview(mbase + key_col), my_key])
        nvvm.barrier_cta_sync(barrier_id=_BAR_SOFTMAX, thread_count=SOFTMAX_LANES)
        tile_max = []
        for j in cutlass.range_constexpr(COLS):
            tile_max.append(_key_max(cutlass.Int32((mred_ptr + (mbase + cutlass.Int32(j))).load())))
        if group_lead:
            rbase = (((i + cutlass.Int32(2)) % cutlass.Int32(MAX_RED_SLOTS)) * cutlass.Int32(COL_GROUPS) + grp) * cutlass.Int32(COLS)
            (mred_ptr + (rbase + key_col)).store(cutlass.Int32(INT32_MIN))

        bi_restart = cutlass.Boolean(False)
        bi_chunk_m = m_vec
        bi_chunk_l = l_vec
        if cutlass.const_expr(BI):
            # An absolute chunk starts here: this tile folds from the init state; the finished chunk merges below.
            bi_restart = ((kv_tile % cutlass.Int32(BI_CT)) == cutlass.Int32(0)) & (i != cutlass.Int32(0))
            m_new = []
            ms_new = []
            alpha = []
            all_one = None
            p_cols = []
            for j in cutlass.range_constexpr(COLS):
                m_old_j = _select_f32(bi_restart, NEG_INF, cutlass.Float32(m_vec[j]))
                ms_old_j = _select_f32(bi_restart, NEG_INF, cutlass.Float32(ms_vec[j]))
                m_j, ms_j, alpha_j = bi_arith.tile_step(m_old_j, ms_old_j, tile_max[j], scale_log2, cutlass.Float32(CFG.BI_THRESHOLD))
                p_cols.append(cute.math.exp2(fp_rn.fma(s_cols[j], scale_log2, -ms_j), fastmath=True))
                m_new.append(m_j)
                ms_new.append(ms_j)
                alpha.append(alpha_j)
                is_one = alpha_j == ONE
                all_one = is_one if all_one is None else (all_one & is_one)
            # Row sums: each warp's butterfly over its 32 keys is the sigma tree's block sum; the group's four blocks then
            # meet pairwise, (b0 + b1) + (b2 + b3), in this tile's parity slot.
            sum_base = ((par * cutlass.Int32(COL_GROUPS) + grp) * cutlass.Int32(4)) * cutlass.Int32(COLS)
            for j in cutlass.range_constexpr(COLS):
                block_sum = _warp_reduce_sum(p_cols[j])
                if key_col == cutlass.Int32(j):
                    (red_ptr + (sum_base + (sm_warp % cutlass.Int32(4)) * cutlass.Int32(COLS) + cutlass.Int32(j))).store(block_sum)
            nvvm.barrier_cta_sync(barrier_id=_BAR_SOFTMAX, thread_count=SOFTMAX_LANES)
            l_new = []
            for j in cutlass.range_constexpr(COLS):
                b = [cutlass.Float32((red_ptr + (sum_base + cutlass.Int32(w * COLS + j))).load()) for w in range(4)]
                r_j = (b[0] + b[1]) + (b[2] + b[3])
                l_old_j = _select_f32(bi_restart, ZERO, cutlass.Float32(l_vec[j]))
                l_new.append(fp_rn.fma(l_old_j, alpha[j], r_j))
            m_vec = cutlass.Vector.from_elements(tuple(m_new), cutlass.Float32)
            ms_vec = cutlass.Vector.from_elements(tuple(ms_new), cutlass.Float32)
            l_vec = cutlass.Vector.from_elements(tuple(l_new), cutlass.Float32)
        else:
            # Online update per column (identical in every lane: the max is the
            # tile-wide column max, so alpha is uniform and O^T's rescale is exact).
            m_new = []
            l_new = []
            alpha = []
            all_one = None
            p_cols = []
            for j in cutlass.range_constexpr(COLS):
                m_old_j = cutlass.Float32(m_vec[j])
                m_new_j = cute.math.max(m_old_j, tile_max[j], ftz=True)
                ms_old = row_max_for_exp2(m_old_j)
                ms_new = row_max_for_exp2(m_new_j)
                alpha_j = cute.math.exp2(cute.math.min(ms_old - ms_new, ZERO), fastmath=True)
                p_j = cute.math.exp2(s_cols[j] - ms_new, fastmath=True)
                l_new.append(cutlass.Float32(l_vec[j]) * alpha_j + p_j)
                m_new.append(m_new_j)
                alpha.append(alpha_j)
                p_cols.append(p_j)
                is_one = alpha_j == ONE
                all_one = is_one if all_one is None else (all_one & is_one)
            m_vec = cutlass.Vector.from_elements(tuple(m_new), cutlass.Float32)
            l_vec = cutlass.Vector.from_elements(tuple(l_new), cutlass.Float32)

        # P^T(t) -> SMEM slot t % 2 as packed half pairs, row = this lane's key,
        # this group's COLS-wide slice of it, swizzled the way the BMM2 B
        # descriptor decodes it.
        if cutlass.const_expr(TH_KV):
            p_cols = [_th_operand(p_cols[j], s_cols[j], th_vs) for j in range(COLS)]
        p_words = []
        for w in cutlass.range_constexpr(P_GROUP_WORDS):
            p_words.append(fp32_to_fp16(p_cols[2 * w], p_cols[2 * w + 1], dtype=STORAGE_DTYPE))
        p_row_base = par * cutlass.Int32(pBufferWords) + lane * cutlass.Int32(P_ROW_WORDS) + (col0 // cutlass.Int32(2))
        for c in cutlass.range_constexpr(P_CHUNKS_PER_GROUP):
            chunk = cutlass.Vector.from_elements(tuple(p_words[4 * c + k] for k in range(4)), cutlass.Int32)
            p_ptr = Pointer(sP_raw.subview(p_row_base + cutlass.Int32(4 * c)).data_ptr(), dtype=cutlass.Int32)
            p_ptr.store_swizzled(chunk, _P_SMEM_SWIZZLE, alignment=16)
        nvvm.fence_proxy("async.shared", space="cta")

        # O^T(t-1) is complete once BMM2(t-1) commits; rescale this group's
        # columns by alpha before BMM2(t) accumulates on top.  Skipped when no
        # column's max moved.
        if i > cutlass.Int32(0):
            t_prev = i - cutlass.Int32(1)
            bars.mb_bmm2_done[t_prev & cutlass.Int32(1)].wait((t_prev // cutlass.Int32(2)) & cutlass.Int32(1))
            nvvm.tcgen05_fence(nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)
            if cutlass.const_expr(BI):
                # The finished chunk (O^T now complete) merges into the registers before this tile's PV overwrites it.
                coeffs = [bi_arith.merge_coeffs(cutlass.Float32(bm_vec[j]), cutlass.Float32(bi_chunk_m[j])) for j in range(COLS)]
                bm_merged = [coeffs[j][0] for j in range(COLS)]
                bl_merged = [fp_rn.fma(cutlass.Float32(bi_chunk_l[j]), coeffs[j][2], fp_rn.mul(cutlass.Float32(bl_vec[j]), coeffs[j][1])) for j in range(COLS)]
                if bi_restart:
                    for blk in cutlass.range_constexpr(O_BLOCKS):
                        o_ptr = nvvm.make_tmem_ptr(tmem_base + cutlass.Int32(O_OFF[blk]) + col0, cutlass.Float32)
                        o_vals = nvvm.tcgen05_ld("32x32b", o_ptr, num=COLS)
                        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
                        for j in cutlass.range_constexpr(COLS):
                            k = blk * COLS + j
                            bi_om[k] = fp_rn.fma(cutlass.Float32(o_vals[j]), coeffs[j][2], fp_rn.mul(bi_om[k], coeffs[j][1]))
                bm_vec = cutlass.Vector.from_elements(
                    tuple(_select_f32(bi_restart, bm_merged[j], cutlass.Float32(bm_vec[j])) for j in range(COLS)), cutlass.Float32
                )
                bl_vec = cutlass.Vector.from_elements(
                    tuple(_select_f32(bi_restart, bl_merged[j], cutlass.Float32(bl_vec[j])) for j in range(COLS)), cutlass.Float32
                )
                # A restart tile's PV overwrites O^T, so nothing is rescaled there.
                all_one = all_one | bi_restart
            if ~all_one:
                # Two x8 halves per d block (the register peak of the loop is here: alpha, the running max / sum and the
                # O^T values together; the x16 readback tipped the 18-warp N_Q = 64 tile over ptxas's 96-register cap).
                for blk in cutlass.range_constexpr(O_BLOCKS):
                    for h in cutlass.range_constexpr(2):
                        o_ptr = nvvm.make_tmem_ptr(tmem_base + cutlass.Int32(O_OFF[blk] + h * (COLS // 2)) + col0, cutlass.Float32)
                        o_vals = nvvm.tcgen05_ld("32x32b", o_ptr, num=COLS // 2)
                        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
                        o_scaled = cutlass.Vector.from_elements(
                            tuple(cutlass.Float32(o_vals[jj]) * alpha[h * (COLS // 2) + jj] for jj in range(COLS // 2)), cutlass.Float32
                        )
                        nvvm.tcgen05_st("32x32b", o_ptr, o_scaled)
                nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
        # Publish P^T(t) (and the rescaled O^T) to the MMA warp: the tcgen05 stores
        # are ordered before the arrive, and the MMA fences after its wait.
        nvvm.tcgen05_fence(nvvm.Tcgen05Fence.BEFORE_THREAD_SYNC)
        bars.mb_p_full[par].arrive()

    if cutlass.const_expr(BI):
        _bi_epilogue(
            tmem_base,
            bars,
            o_tensor,
            lse_tensor,
            sinks_tensor,
            n_tiles,
            m_vec,
            l_vec,
            bm_vec,
            bl_vec,
            bi_om,
            lane,
            col0,
            G,
            head_idx,
            batch_idx,
            split_idx,
            n_batch,
            tok0,
            seqlen_q,
            q_len_b,
            o_scale=o_scale,
        )
    else:
        # --- epilogue -----------------------------------------------------------
        if n_tiles > cutlass.Int32(0):
            # The last BMM2 must land before O^T is read.
            t_last = n_tiles - cutlass.Int32(1)
            bars.mb_bmm2_done[t_last & cutlass.Int32(1)].wait((t_last // cutlass.Int32(2)) & cutlass.Int32(1))
            nvvm.tcgen05_fence(nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)

        # Column sums over the 128 lanes (once per unit), via the epilogue slot.
        red_epi = sm_warp * cutlass.Int32(COLS)
        for j in cutlass.range_constexpr(COLS):
            (red_ptr + (red_epi + cutlass.Int32(j))).store(_warp_reduce_sum(cutlass.Float32(l_vec[j])))
        nvvm.barrier_cta_sync(barrier_id=_BAR_SOFTMAX, thread_count=SOFTMAX_LANES)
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
        # Four-column groups keep the 64-column tile within its 96-register cap
        # with Int64 output indexing. Other tiles retain their existing group size.
        # Each lane retains one LSE value; output arithmetic is unchanged.
        O_CHUNK = 4 if N_Q == 64 else COLS // 2
        my_lse = ZERO
        my_lse_live = lane < cutlass.Int32(0)  # False
        for h in cutlass.range_constexpr(COLS // O_CHUNK):
            inv_cols = []
            dead_cols = []
            live_cols = []
            for jj in cutlass.range_constexpr(O_CHUNK):
                j = h * O_CHUNK + jj
                jg = col0 + cutlass.Int32(j)  # the packed Q row this column is
                tok_j = tok0 + jg // G
                head_j = head_idx * G + (jg % G)
                # Every warp's partial comes back from SMEM (this warp's included), so
                # the group's four warps see the same total.
                l_tot = ZERO
                for w in cutlass.range_constexpr(4):
                    l_tot = l_tot + cutlass.Float32((red_ptr + (red_epi_read + cutlass.Int32(w * COLS + j))).load())
                m_raw = cutlass.Float32(m_vec[j])  # -inf while the row has no live key
                m_nat = row_max_for_exp2(m_raw) * LN2_F
                row_dead = l_tot <= ZERO
                if cutlass.const_expr(CFG.HAS_SINK and SPLIT_KV == 1):
                    # The sink folds against the row's ACTUAL max (what the prefill tile
                    # does with its published max), -inf on a keyless row: new_max is
                    # then the sink logit itself, scale = exp(-inf) = 0 and new_sum = 1,
                    # so LSE is the sink logit exactly and O := 0 through inv = 0.  The
                    # 0-substitute above is for exp2 arguments only: anchoring the fold
                    # on it charged a phantom logit 0 against the sink, and a finite sink
                    # far below it (-100) underflowed exp() to 0 -> LSE = -inf.
                    m_fold = m_raw * LN2_F
                    sink_logit = cutlass.Float32(sinks_arr[head_j])
                    new_max = cute.math.max(m_fold, sink_logit)
                    scale = cute.math.exp(m_fold - new_max, fastmath=True)
                    new_sum = l_tot * scale + cute.math.exp(sink_logit - new_max, fastmath=True)
                    lse_j = new_max + cute.math.log(new_sum, fastmath=True)
                    inv_j = scale / new_sum
                else:
                    lse_j = m_nat + cute.math.log(cute.math.max(l_tot, TINY), fastmath=True)
                    inv_j = ONE / cute.math.max(l_tot, TINY)
                    lse_j = _select_f32(row_dead, NEG_INF, lse_j)
                    inv_j = _select_f32(row_dead, ZERO, inv_j)
                live_j = tok_j < seqlen_q
                if cutlass.const_expr(Q_BOX_ROWS < N_Q):
                    # The zero-filled tail rows past the Q box (a head group that does not divide N_Q) decode
                    # to the NEXT unit's first token (jg // G == Q_BOX_TOKENS), a live token whenever another
                    # unit follows: they are never stored -- without this guard a non-last unit's tail
                    # overwrote the next unit's first token (a CTA-order race: 5-14 % of that token's O
                    # elements wrong, which unit's store landed last).
                    live_j = live_j & (jg < cutlass.Int32(Q_BOX_ROWS))
                if cutlass.const_expr(CFG.SEQ_Q_LENS_PRESENT):
                    # Dense padded-Q trim: rows past seq_len_q[b] write O := 0 / LSE := -inf,
                    # applied AFTER the sink fold (a trimmed row is dead even with a sink).
                    row_trim = tok_j >= q_len_b
                    lse_j = _select_f32(row_trim, NEG_INF, lse_j)
                    inv_j = _select_f32(row_trim, ZERO, inv_j)
                    row_dead = row_dead | row_trim
                if cutlass.const_expr(CFG.STATS_LOG2):
                    lse_j = lse_j * cutlass.Float32(LOG2E)
                is_mine = lane == cutlass.Int32(j)
                my_lse = _select_f32(is_mine, lse_j, my_lse)
                my_lse_live = my_lse_live | (is_mine & live_j)
                inv_cols.append(inv_j)
                dead_cols.append(row_dead)
                live_cols.append(live_j)
            for blk in cutlass.range_constexpr(O_BLOCKS):
                if cutlass.const_expr(blk * 128 < D_V):
                    d_idx = lane + cutlass.Int32(blk * 128)
                    o_vals = cutlass.Vector.from_elements(tuple(ZERO for _ in range(O_CHUNK)), cutlass.Float32)
                    o_loaded = n_tiles > cutlass.Int32(0)
                    if cutlass.const_expr(reduce_follows):
                        # The reduction runs behind this role's tensor-memory release, so the load is issued only where this thread
                        # stores from it (the store's own range guard): no path carries a loaded register unread across the release.
                        # The load is warp-collective, so the guard must be one value per warp: the form's head widths are multiples
                        # of 32 (cluster_combine_supported), and a warp's 32 threads are 32 consecutive columns.
                        o_loaded = o_loaded & (d_idx < cutlass.Int32(D_V))
                    if o_loaded:
                        # Empty range: O^T TMEM was never written, so the load is skipped
                        # rather than multiplied by 0 (NaN * 0 is NaN).
                        o_vals = nvvm.tcgen05_ld(
                            "32x32b", nvvm.make_tmem_ptr(tmem_base + cutlass.Int32(O_OFF[blk] + h * O_CHUNK) + col0, cutlass.Float32), num=O_CHUNK
                        )
                        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
                    if d_idx < cutlass.Int32(D_V):
                        for jj in cutlass.range_constexpr(O_CHUNK):
                            jg = col0 + cutlass.Int32(h * O_CHUNK + jj)
                            val = _select_f32(dead_cols[jj], ZERO, cutlass.Float32(o_vals[jj]) * inv_cols[jj])
                            if live_cols[jj]:
                                # Array slicing uses each coordinate's width for its
                                # stride product, even with an Int64 tensor layout.
                                o_row = oo[cutlass.Int64(o_batch), cutlass.Int64(tok0 + jg // G), cutlass.Int64(head_idx * G + (jg % G)), :]
                                o_row[d_idx] = val.to(o_tensor.element_type)

        if cutlass.const_expr(lse_tensor is not None):
            lse_arr = cutlass.make_array_view(lse_tensor)
            if my_lse_live:
                jg = col0 + lane  # lanes 0 .. COLS-1 own one column each (my_lse_live is False past them)
                lse_arr[o_batch, head_idx * G + (jg % G), tok0 + jg // G] = my_lse

    bars.mb_tmem_dealloc.arrive()


@cute.jit
def _bi_softmax_segment(
    tmem_base,
    bars,
    red_smem,
    mred_smem,
    sP_raw,
    o_tensor,
    lse_tensor,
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
    scale_log2,
    tidx,
    sm_warp,
    lane,
    col0,
    G,
    t0,
    chunk0,
    nch,
    reduce_follows: cutlass.Constexpr[bool] = False,
    key_mask=None,
    th=None,
):
    """One unit's walk over chunks [chunk0, chunk0 + nch) (the split CTA's own range when None) and its epilogue; ``t0`` is the
    CTA's tile count before it (the barrier parities)."""
    lo, hi, eff_seqlen_kv, eff_seqlen_q, q_len_b = _bi_unit_bounds(
        seq_kv_lens_tensor, seq_q_lens_addr, batch_idx, split_idx, seqlen_q, seqlen_kv, tok0, chunk0, nch
    )
    n_tiles = hi - lo
    causal_diag = cutlass.Int32(0)
    if cutlass.const_expr(CFG.BOTTOM_RIGHT):
        causal_diag = eff_seqlen_kv - eff_seqlen_q

    NEG_INF = cutlass.Float32(float("-inf"))
    ZERO = cutlass.Float32(0.0)
    ONE = cutlass.Float32(1.0)
    # Running column state: max in the scaled log2 domain (-inf = no live key
    # yet), this lane's partial sum (the lane sum is reduced once, at the end).
    m_vec = cutlass.Vector.from_elements(tuple(NEG_INF for _ in range(COLS)), cutlass.Float32)
    l_vec = cutlass.Vector.from_elements(tuple(ZERO for _ in range(COLS)), cutlass.Float32)
    # The class: the chunk's 0-substituted max, and the merged chunks (max, sum, O^T in registers: this lane's d row).
    ms_vec = cutlass.Vector.from_elements(tuple(NEG_INF for _ in range(COLS)), cutlass.Float32)
    bm_vec = cutlass.Vector.from_elements(tuple(NEG_INF for _ in range(COLS)), cutlass.Float32)
    bl_vec = cutlass.Vector.from_elements(tuple(ZERO for _ in range(COLS)), cutlass.Float32)
    bi_om = None
    if cutlass.const_expr(BI):
        bi_om = cutlass.Array(cutlass.Float32, O_BLOCKS * COLS, alignment=4)
        for k in cutlass.range_constexpr(O_BLOCKS * COLS):
            bi_om[k] = ZERO

    red_ptr = Pointer(red_smem.data_ptr(), dtype=cutlass.Float32)
    mred_ptr = Pointer(mred_smem.data_ptr(), dtype=cutlass.Int32)
    # The column each thread publishes into its group's max slot (lanes 16..31 repeat 0..15: a duplicate max is idempotent),
    # the group's slot index, and the group's first warp (it re-arms the slot two tiles ahead).
    key_col = (tidx % cutlass.Int32(32)) % cutlass.Int32(COLS)
    grp = col0 // cutlass.Int32(COLS)
    group_lead = (sm_warp % cutlass.Int32(4)) == cutlass.Int32(0)
    if cutlass.const_expr(TH_KV):
        th_head, th_pages, th_first = _th_unit(head_idx, eff_seqlen_q, eff_seqlen_kv)

    for i in cutlass.range(0, n_tiles, 1, unroll=1):
        kv_tile = lo + i
        # Barrier parities and the max-slot rotation follow the CTA's running tile count (t0 + i: the tiles of earlier
        # segments of a persistent CTA); the chunk restarts and the rescale follow the segment's own index i.
        g_t = t0 + i
        par = g_t & cutlass.Int32(1)
        phase_i = (g_t // cutlass.Int32(2)) & cutlass.Int32(1)
        s_off = _select_i32(par == cutlass.Int32(0), S_ACC_OFF[0], S_ACC_OFF[1])

        if cutlass.const_expr(TH_KV):
            # This lane's key scales, issued before the S wait so the loads land behind it.
            th_ks, th_vs = _th_key_scales(th, batch_idx, th_head, th_pages, th_first, kv_tile * cutlass.Int32(TILE_N) + lane)
        bars.mb_s_full[par].wait(phase_i)
        nvvm.tcgen05_fence(nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)
        s_raw = nvvm.tcgen05_ld("32x32b", nvvm.make_tmem_ptr(tmem_base + s_off + col0, cutlass.Float32), num=COLS)
        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
        nvvm.tcgen05_fence(nvvm.Tcgen05Fence.BEFORE_THREAD_SYNC)
        bars.mb_s_empty[par].arrive()

        key_abs = kv_tile * cutlass.Int32(TILE_N) + lane
        # Per-column (= per Q row) mask in the transposed orientation: the key
        # index = the thread's lane, the Q token = the unit's first token + the column's row // G.
        s_cols = []
        for j in cutlass.range_constexpr(COLS):
            # The class reduces the raw scores (its max is scaled once, per row).
            v = cutlass.Float32(s_raw[j]) if cutlass.const_expr(BI) else cutlass.Float32(s_raw[j]) * scale_log2
            if cutlass.const_expr(TH_KV):
                v = fp_rn.mul(v, th_ks)
            if cutlass.const_expr(CFG.MASK_FLAGS != 0 or KEY_MASK):
                q_abs = tok0 + (col0 + cutlass.Int32(j)) // G
                masked = None
                if cutlass.const_expr(CFG.MASK_FLAGS & MASK_PADDED):
                    masked = key_abs >= eff_seqlen_kv
                if cutlass.const_expr(CFG.MASK_FLAGS & MASK_CAUSAL):
                    term = key_abs > (q_abs + causal_diag + cutlass.Int32(CFG.WINDOW_RIGHT))
                    masked = term if masked is None else (masked | term)
                if cutlass.const_expr(CFG.MASK_FLAGS & MASK_SWA):
                    term = key_abs < (q_abs + causal_diag - cutlass.Int32(CFG.WINDOW_LEFT))
                    masked = term if masked is None else (masked | term)
                if cutlass.const_expr(KEY_MASK):
                    # Columns past S_q read the last row's word (never stored).
                    word = cutlass.Uint32(key_mask[batch_idx, cute.math.min(q_abs, seqlen_q - cutlass.Int32(1)), key_abs // cutlass.Int32(32)])
                    term = ((word >> cutlass.Uint32(key_abs % cutlass.Int32(32))) & cutlass.Uint32(1)) == cutlass.Uint32(0)
                    masked = term if masked is None else (masked | term)
                v = _select_f32(masked, NEG_INF, v)
            s_cols.append(v)

        # Column max over the tile's 128 keys: butterfly inside the warp, then the group's four warps meet in the
        # tile's 16-word slot through red.shared.max on order-preserving keys; after the barrier every lane reads the
        # 16 group maxima back (no fold, nothing retained across the exchange).  The slot rotates per tile and the
        # group's first warp re-arms the slot two tiles ahead: its last readers passed this tile's barrier, its next
        # writers wait the next one, so the one barrier per tile orders every reuse.
        mbase = ((g_t % cutlass.Int32(MAX_RED_SLOTS)) * cutlass.Int32(COL_GROUPS) + grp) * cutlass.Int32(COLS)
        my_key = cutlass.Int32(INT32_MIN)
        for j in cutlass.range_constexpr(COLS):
            my_key = _select_i32(key_col == cutlass.Int32(j), _max_key(_warp_reduce_max(s_cols[j])), my_key)
        nvvm.inline_ptx("red.shared.max.s32 [{$r0}], {$r1};", read_only_args=[mred_smem.subview(mbase + key_col), my_key])
        nvvm.barrier_cta_sync(barrier_id=_BAR_SOFTMAX, thread_count=SOFTMAX_LANES)
        tile_max = []
        for j in cutlass.range_constexpr(COLS):
            tile_max.append(_key_max(cutlass.Int32((mred_ptr + (mbase + cutlass.Int32(j))).load())))
        if group_lead:
            rbase = (((g_t + cutlass.Int32(2)) % cutlass.Int32(MAX_RED_SLOTS)) * cutlass.Int32(COL_GROUPS) + grp) * cutlass.Int32(COLS)
            (mred_ptr + (rbase + key_col)).store(cutlass.Int32(INT32_MIN))

        bi_restart = cutlass.Boolean(False)
        bi_chunk_m = m_vec
        bi_chunk_l = l_vec
        if cutlass.const_expr(BI):
            # An absolute chunk starts here: this tile folds from the init state; the finished chunk merges below.
            bi_restart = ((kv_tile % cutlass.Int32(BI_CT)) == cutlass.Int32(0)) & (i != cutlass.Int32(0))
            m_new = []
            ms_new = []
            alpha = []
            all_one = None
            p_cols = []
            for j in cutlass.range_constexpr(COLS):
                m_old_j = _select_f32(bi_restart, NEG_INF, cutlass.Float32(m_vec[j]))
                ms_old_j = _select_f32(bi_restart, NEG_INF, cutlass.Float32(ms_vec[j]))
                m_j, ms_j, alpha_j = bi_arith.tile_step(m_old_j, ms_old_j, tile_max[j], scale_log2, cutlass.Float32(CFG.BI_THRESHOLD))
                p_cols.append(cute.math.exp2(fp_rn.fma(s_cols[j], scale_log2, -ms_j), fastmath=True))
                m_new.append(m_j)
                ms_new.append(ms_j)
                alpha.append(alpha_j)
                is_one = alpha_j == ONE
                all_one = is_one if all_one is None else (all_one & is_one)
            # Row sums: each warp's butterfly over its 32 keys is the sigma tree's block sum; the group's four blocks then
            # meet pairwise, (b0 + b1) + (b2 + b3), in this tile's parity slot.
            sum_base = ((par * cutlass.Int32(COL_GROUPS) + grp) * cutlass.Int32(4)) * cutlass.Int32(COLS)
            for j in cutlass.range_constexpr(COLS):
                block_sum = _warp_reduce_sum(p_cols[j])
                if key_col == cutlass.Int32(j):
                    (red_ptr + (sum_base + (sm_warp % cutlass.Int32(4)) * cutlass.Int32(COLS) + cutlass.Int32(j))).store(block_sum)
            nvvm.barrier_cta_sync(barrier_id=_BAR_SOFTMAX, thread_count=SOFTMAX_LANES)
            l_new = []
            for j in cutlass.range_constexpr(COLS):
                b = [cutlass.Float32((red_ptr + (sum_base + cutlass.Int32(w * COLS + j))).load()) for w in range(4)]
                r_j = (b[0] + b[1]) + (b[2] + b[3])
                l_old_j = _select_f32(bi_restart, ZERO, cutlass.Float32(l_vec[j]))
                l_new.append(fp_rn.fma(l_old_j, alpha[j], r_j))
            m_vec = cutlass.Vector.from_elements(tuple(m_new), cutlass.Float32)
            ms_vec = cutlass.Vector.from_elements(tuple(ms_new), cutlass.Float32)
            l_vec = cutlass.Vector.from_elements(tuple(l_new), cutlass.Float32)
        else:
            # Online update per column (identical in every lane: the max is the
            # tile-wide column max, so alpha is uniform and O^T's rescale is exact).
            m_new = []
            l_new = []
            alpha = []
            all_one = None
            p_cols = []
            for j in cutlass.range_constexpr(COLS):
                m_old_j = cutlass.Float32(m_vec[j])
                m_new_j = cute.math.max(m_old_j, tile_max[j], ftz=True)
                ms_old = row_max_for_exp2(m_old_j)
                ms_new = row_max_for_exp2(m_new_j)
                alpha_j = cute.math.exp2(cute.math.min(ms_old - ms_new, ZERO), fastmath=True)
                p_j = cute.math.exp2(s_cols[j] - ms_new, fastmath=True)
                l_new.append(cutlass.Float32(l_vec[j]) * alpha_j + p_j)
                m_new.append(m_new_j)
                alpha.append(alpha_j)
                p_cols.append(p_j)
                is_one = alpha_j == ONE
                all_one = is_one if all_one is None else (all_one & is_one)
            m_vec = cutlass.Vector.from_elements(tuple(m_new), cutlass.Float32)
            l_vec = cutlass.Vector.from_elements(tuple(l_new), cutlass.Float32)

        # P^T(t) -> SMEM slot t % 2 as packed half pairs, row = this lane's key,
        # this group's COLS-wide slice of it, swizzled the way the BMM2 B
        # descriptor decodes it.
        if cutlass.const_expr(TH_KV):
            p_cols = [_th_operand(p_cols[j], s_cols[j], th_vs) for j in range(COLS)]
        p_words = []
        for w in cutlass.range_constexpr(P_GROUP_WORDS):
            p_words.append(fp32_to_fp16(p_cols[2 * w], p_cols[2 * w + 1], dtype=STORAGE_DTYPE))
        p_row_base = par * cutlass.Int32(pBufferWords) + lane * cutlass.Int32(P_ROW_WORDS) + (col0 // cutlass.Int32(2))
        for c in cutlass.range_constexpr(P_CHUNKS_PER_GROUP):
            chunk = cutlass.Vector.from_elements(tuple(p_words[4 * c + k] for k in range(4)), cutlass.Int32)
            p_ptr = Pointer(sP_raw.subview(p_row_base + cutlass.Int32(4 * c)).data_ptr(), dtype=cutlass.Int32)
            p_ptr.store_swizzled(chunk, _P_SMEM_SWIZZLE, alignment=16)
        nvvm.fence_proxy("async.shared", space="cta")

        # O^T(t-1) is complete once BMM2(t-1) commits; rescale this group's
        # columns by alpha before BMM2(t) accumulates on top.  Skipped when no
        # column's max moved.
        if i > cutlass.Int32(0):
            t_prev = g_t - cutlass.Int32(1)
            bars.mb_bmm2_done[t_prev & cutlass.Int32(1)].wait((t_prev // cutlass.Int32(2)) & cutlass.Int32(1))
            nvvm.tcgen05_fence(nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)
            if cutlass.const_expr(BI_MULTI):
                # A split CTA over several chunks: the finished chunk (O^T now complete) stores its own partial, as a one-chunk
                # CTA would, before this tile's PV overwrites O^T.
                if bi_restart:
                    _bi_store_chunk(
                        tmem_base,
                        o_tensor,
                        lse_tensor,
                        bi_chunk_m,
                        bi_chunk_l,
                        lane,
                        col0,
                        G,
                        head_idx,
                        batch_idx,
                        kv_tile // cutlass.Int32(BI_CT) - cutlass.Int32(1),
                        n_batch,
                        tok0,
                        seqlen_q,
                        q_len_b,
                    )
                all_one = all_one | bi_restart
            elif cutlass.const_expr(BI):
                # The finished chunk (O^T now complete) merges into the registers before this tile's PV overwrites it.
                coeffs = [bi_arith.merge_coeffs(cutlass.Float32(bm_vec[j]), cutlass.Float32(bi_chunk_m[j])) for j in range(COLS)]
                bm_merged = [coeffs[j][0] for j in range(COLS)]
                bl_merged = [fp_rn.fma(cutlass.Float32(bi_chunk_l[j]), coeffs[j][2], fp_rn.mul(cutlass.Float32(bl_vec[j]), coeffs[j][1])) for j in range(COLS)]
                if bi_restart:
                    for blk in cutlass.range_constexpr(O_BLOCKS):
                        o_ptr = nvvm.make_tmem_ptr(tmem_base + cutlass.Int32(O_OFF[blk]) + col0, cutlass.Float32)
                        o_vals = nvvm.tcgen05_ld("32x32b", o_ptr, num=COLS)
                        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
                        for j in cutlass.range_constexpr(COLS):
                            k = blk * COLS + j
                            bi_om[k] = fp_rn.fma(cutlass.Float32(o_vals[j]), coeffs[j][2], fp_rn.mul(bi_om[k], coeffs[j][1]))
                bm_vec = cutlass.Vector.from_elements(
                    tuple(_select_f32(bi_restart, bm_merged[j], cutlass.Float32(bm_vec[j])) for j in range(COLS)), cutlass.Float32
                )
                bl_vec = cutlass.Vector.from_elements(
                    tuple(_select_f32(bi_restart, bl_merged[j], cutlass.Float32(bl_vec[j])) for j in range(COLS)), cutlass.Float32
                )
                # A restart tile's PV overwrites O^T, so nothing is rescaled there.
                all_one = all_one | bi_restart
            if ~all_one:
                # Two x8 halves per d block (the register peak of the loop is here: alpha, the running max / sum and the
                # O^T values together; the x16 readback tipped the 18-warp N_Q = 64 tile over ptxas's 96-register cap).
                for blk in cutlass.range_constexpr(O_BLOCKS):
                    for h in cutlass.range_constexpr(2):
                        o_ptr = nvvm.make_tmem_ptr(tmem_base + cutlass.Int32(O_OFF[blk] + h * (COLS // 2)) + col0, cutlass.Float32)
                        o_vals = nvvm.tcgen05_ld("32x32b", o_ptr, num=COLS // 2)
                        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
                        o_scaled = cutlass.Vector.from_elements(
                            tuple(cutlass.Float32(o_vals[jj]) * alpha[h * (COLS // 2) + jj] for jj in range(COLS // 2)), cutlass.Float32
                        )
                        nvvm.tcgen05_st("32x32b", o_ptr, o_scaled)
                nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
        # Publish P^T(t) (and the rescaled O^T) to the MMA warp: the tcgen05 stores
        # are ordered before the arrive, and the MMA fences after its wait.
        nvvm.tcgen05_fence(nvvm.Tcgen05Fence.BEFORE_THREAD_SYNC)
        bars.mb_p_full[par].arrive()

    if cutlass.const_expr(BI):
        # The chunk the epilogue stores: the CTA's last walked chunk (its first when it walked none).
        last_chunk = split_idx
        if cutlass.const_expr(BI_MULTI):
            last_chunk = _select_i32(n_tiles > cutlass.Int32(0), (hi - cutlass.Int32(1)) // cutlass.Int32(BI_CT), split_idx * cutlass.Int32(BI_CPC))
        _bi_epilogue(
            tmem_base,
            bars,
            o_tensor,
            lse_tensor,
            sinks_tensor,
            n_tiles,
            m_vec,
            l_vec,
            bm_vec,
            bl_vec,
            bi_om,
            lane,
            col0,
            G,
            head_idx,
            batch_idx,
            last_chunk,
            n_batch,
            tok0,
            seqlen_q,
            q_len_b,
            t0,
        )
        if cutlass.const_expr(BI_MULTI and not BI_PERSIST):
            # The fixup reads every slot's (m, l) to find a row's last live chunk: this CTA's chunks past its last one store
            # the dead state.
            if tidx < cutlass.Int32(Q_BOX_ROWS):
                d_tok = tok0 + tidx // G
                d_head = head_idx * G + tidx % G
                if d_tok < seqlen_q:
                    for c in cutlass.range(
                        last_chunk + cutlass.Int32(1),
                        cute.math.min(cutlass.Int32(SPLIT_KV), (split_idx + cutlass.Int32(1)) * cutlass.Int32(BI_CPC)),
                        1,
                        unroll=1,
                    ):
                        _bi_store_dead_stats(lse_tensor, batch_idx, c, n_batch, d_head, d_tok)
    else:
        # --- epilogue -----------------------------------------------------------
        if n_tiles > cutlass.Int32(0):
            # The last BMM2 must land before O^T is read.
            t_last = t0 + n_tiles - cutlass.Int32(1)
            bars.mb_bmm2_done[t_last & cutlass.Int32(1)].wait((t_last // cutlass.Int32(2)) & cutlass.Int32(1))
            nvvm.tcgen05_fence(nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)

        # Column sums over the 128 lanes (once per unit), via the epilogue slot.
        red_epi = sm_warp * cutlass.Int32(COLS)
        for j in cutlass.range_constexpr(COLS):
            (red_ptr + (red_epi + cutlass.Int32(j))).store(_warp_reduce_sum(cutlass.Float32(l_vec[j])))
        nvvm.barrier_cta_sync(barrier_id=_BAR_SOFTMAX, thread_count=SOFTMAX_LANES)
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
        # Four-column groups keep the 64-column tile within its 96-register cap
        # with Int64 output indexing. Other tiles retain their existing group size.
        # Each lane retains one LSE value; output arithmetic is unchanged.
        O_CHUNK = 4 if N_Q == 64 else COLS // 2
        my_lse = ZERO
        my_lse_live = lane < cutlass.Int32(0)  # False
        for h in cutlass.range_constexpr(COLS // O_CHUNK):
            inv_cols = []
            dead_cols = []
            live_cols = []
            for jj in cutlass.range_constexpr(O_CHUNK):
                j = h * O_CHUNK + jj
                jg = col0 + cutlass.Int32(j)  # the packed Q row this column is
                tok_j = tok0 + jg // G
                head_j = head_idx * G + (jg % G)
                # Every warp's partial comes back from SMEM (this warp's included), so
                # the group's four warps see the same total.
                l_tot = ZERO
                for w in cutlass.range_constexpr(4):
                    l_tot = l_tot + cutlass.Float32((red_ptr + (red_epi_read + cutlass.Int32(w * COLS + j))).load())
                m_raw = cutlass.Float32(m_vec[j])  # -inf while the row has no live key
                m_nat = row_max_for_exp2(m_raw) * LN2_F
                row_dead = l_tot <= ZERO
                if cutlass.const_expr(CFG.HAS_SINK and SPLIT_KV == 1):
                    # The sink folds against the row's ACTUAL max (what the prefill tile
                    # does with its published max), -inf on a keyless row: new_max is
                    # then the sink logit itself, scale = exp(-inf) = 0 and new_sum = 1,
                    # so LSE is the sink logit exactly and O := 0 through inv = 0.  The
                    # 0-substitute above is for exp2 arguments only: anchoring the fold
                    # on it charged a phantom logit 0 against the sink, and a finite sink
                    # far below it (-100) underflowed exp() to 0 -> LSE = -inf.
                    m_fold = m_raw * LN2_F
                    sink_logit = cutlass.Float32(sinks_arr[head_j])
                    new_max = cute.math.max(m_fold, sink_logit)
                    scale = cute.math.exp(m_fold - new_max, fastmath=True)
                    new_sum = l_tot * scale + cute.math.exp(sink_logit - new_max, fastmath=True)
                    lse_j = new_max + cute.math.log(new_sum, fastmath=True)
                    inv_j = scale / new_sum
                else:
                    lse_j = m_nat + cute.math.log(cute.math.max(l_tot, TINY), fastmath=True)
                    inv_j = ONE / cute.math.max(l_tot, TINY)
                    lse_j = _select_f32(row_dead, NEG_INF, lse_j)
                    inv_j = _select_f32(row_dead, ZERO, inv_j)
                live_j = tok_j < seqlen_q
                if cutlass.const_expr(Q_BOX_ROWS < N_Q):
                    # The zero-filled tail rows past the Q box (a head group that does not divide N_Q) decode
                    # to the NEXT unit's first token (jg // G == Q_BOX_TOKENS), a live token whenever another
                    # unit follows: they are never stored -- without this guard a non-last unit's tail
                    # overwrote the next unit's first token (a CTA-order race: 5-14 % of that token's O
                    # elements wrong, which unit's store landed last).
                    live_j = live_j & (jg < cutlass.Int32(Q_BOX_ROWS))
                if cutlass.const_expr(CFG.SEQ_Q_LENS_PRESENT):
                    # Dense padded-Q trim: rows past seq_len_q[b] write O := 0 / LSE := -inf,
                    # applied AFTER the sink fold (a trimmed row is dead even with a sink).
                    row_trim = tok_j >= q_len_b
                    lse_j = _select_f32(row_trim, NEG_INF, lse_j)
                    inv_j = _select_f32(row_trim, ZERO, inv_j)
                    row_dead = row_dead | row_trim
                if cutlass.const_expr(CFG.STATS_LOG2):
                    lse_j = lse_j * cutlass.Float32(LOG2E)
                is_mine = lane == cutlass.Int32(j)
                my_lse = _select_f32(is_mine, lse_j, my_lse)
                my_lse_live = my_lse_live | (is_mine & live_j)
                inv_cols.append(inv_j)
                dead_cols.append(row_dead)
                live_cols.append(live_j)
            for blk in cutlass.range_constexpr(O_BLOCKS):
                if cutlass.const_expr(blk * 128 < D_V):
                    d_idx = lane + cutlass.Int32(blk * 128)
                    o_vals = cutlass.Vector.from_elements(tuple(ZERO for _ in range(O_CHUNK)), cutlass.Float32)
                    o_loaded = n_tiles > cutlass.Int32(0)
                    if cutlass.const_expr(reduce_follows):
                        # The reduction runs behind this role's tensor-memory release, so the load is issued only where this thread
                        # stores from it (the store's own range guard): no path carries a loaded register unread across the release.
                        # The load is warp-collective, so the guard must be one value per warp: the form's head widths are multiples
                        # of 32 (cluster_combine_supported), and a warp's 32 threads are 32 consecutive columns.
                        o_loaded = o_loaded & (d_idx < cutlass.Int32(D_V))
                    if o_loaded:
                        # Empty range: O^T TMEM was never written, so the load is skipped
                        # rather than multiplied by 0 (NaN * 0 is NaN).
                        o_vals = nvvm.tcgen05_ld(
                            "32x32b", nvvm.make_tmem_ptr(tmem_base + cutlass.Int32(O_OFF[blk] + h * O_CHUNK) + col0, cutlass.Float32), num=O_CHUNK
                        )
                        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
                    if d_idx < cutlass.Int32(D_V):
                        for jj in cutlass.range_constexpr(O_CHUNK):
                            jg = col0 + cutlass.Int32(h * O_CHUNK + jj)
                            val = _select_f32(dead_cols[jj], ZERO, cutlass.Float32(o_vals[jj]) * inv_cols[jj])
                            if live_cols[jj]:
                                # Array slicing uses each coordinate's width for its
                                # stride product, even with an Int64 tensor layout.
                                o_row = oo[cutlass.Int64(o_batch), cutlass.Int64(tok0 + jg // G), cutlass.Int64(head_idx * G + (jg % G)), :]
                                o_row[d_idx] = val.to(o_tensor.element_type)

        if cutlass.const_expr(lse_tensor is not None):
            lse_arr = cutlass.make_array_view(lse_tensor)
            if my_lse_live:
                jg = col0 + lane  # lanes 0 .. COLS-1 own one column each (my_lse_live is False past them)
                lse_arr[o_batch, head_idx * G + (jg % G), tok0 + jg // G] = my_lse


@cute.jit
def _bi_softmax_warp_group(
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
    use_pdl: cutlass.Constexpr[bool] = False,
    # In-launch reduction: this role's code is followed by the reduction, behind the tensor-memory release at its end.
    reduce_follows: cutlass.Constexpr[bool] = False,
    key_mask=None,
    n_head_groups=1,
    skip=False,
    th=None,
):
    nvvm.barrier_cta_sync(barrier_id=_BAR_TMEM, thread_count=TMEM_BAR_THREADS)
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
    if cutlass.const_expr(BI_PERSIST):
        n_groups = n_head_groups
        item, end, s_b, s_cum, s_nb = _bi_seg_begin(seq_kv_lens_tensor, seq_q_lens_addr, seqlen_q, seqlen_kv, n_batch, n_groups)
        t0 = cutlass.Int32(0)
        while item < end:
            s_r = item - s_cum
            s_len = cute.math.min(s_nb - s_r % s_nb, end - item)
            s_lo, s_hi, _k, _q, _l = _bi_unit_bounds(seq_kv_lens_tensor, seq_q_lens_addr, s_b, split_idx, seqlen_q, seqlen_kv, tok0, s_r % s_nb, s_len)
            _bi_softmax_segment(
                tmem_base,
                bars,
                red_smem,
                mred_smem,
                sP_raw,
                o_tensor,
                lse_tensor,
                sinks_tensor,
                seq_kv_lens_tensor,
                seq_q_lens_addr,
                seqlen_q,
                seqlen_kv,
                n_batch,
                s_r // s_nb,
                s_b,
                split_idx,
                tok0,
                scale_log2,
                tidx,
                sm_warp,
                lane,
                col0,
                G,
                t0,
                s_r % s_nb,
                s_len,
                reduce_follows,
                key_mask,
                th,
            )
            t0 = t0 + (s_hi - s_lo)
            item, s_b, s_cum, s_nb = _bi_seg_advance(
                seq_kv_lens_tensor, seq_q_lens_addr, seqlen_q, seqlen_kv, n_batch, n_groups, item + s_len, s_b, s_cum, s_nb
            )
        _bi_persist_dead_stats(seq_kv_lens_tensor, seq_q_lens_addr, lse_tensor, seqlen_q, seqlen_kv, n_batch, n_groups, tidx)
    else:
        if not skip:
            _bi_softmax_segment(
                tmem_base,
                bars,
                red_smem,
                mred_smem,
                sP_raw,
                o_tensor,
                lse_tensor,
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
                scale_log2,
                tidx,
                sm_warp,
                lane,
                col0,
                G,
                cutlass.Int32(0),
                None,
                None,
                reduce_follows,
                key_mask,
                th,
            )

    bars.mb_tmem_dealloc.arrive()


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
    # In-launch reduction (compile(cluster_combine=True)): the caller's final O [B, S_q, H_q, d_v] and Stats [B, H_q, S_q]; o_tensor /
    # lse_tensor are then the split-major partial slabs.  None (None-specialized) is the two-launch form, whose traced code is unchanged.
    final_o_tensor: Optional[cute.Tensor] = None,
    final_lse_tensor: Optional[cute.Tensor] = None,
    # KEY_MASK only: the (B, S_q, words) keep-bit view of the graph's key_mask.
    key_mask: Optional[cute.Tensor] = None,
    # Gather body (GATHER) or FP8 pages below one box (RAW_GATHER): the K / V page pools (n_pages, page_size, H_kv, d) the
    # gather warps or the TMA warp copy from; None otherwise.
    k_pool: Optional[cute.Tensor] = None,
    v_pool: Optional[cute.Tensor] = None,
    # Persistent split: the head groups per batch (grid x is then the CTA count, not the units).
    n_head_groups: cutlass.Int32 = 1,
    # O_SCALE only: FP8 K/V's descale_v (O times it before its one rounding).
    o_scale: Optional[cutlass.Float32] = None,
    # TH_KV: the FP32 per-key K / V scale pools (n_pages, page_size, H_kv, 1); NVFP4_KV: the E4M3 block-scale pools (D -> D / 16).
    sf_k_tensor: Optional[cute.Tensor] = None,
    sf_v_tensor: Optional[cute.Tensor] = None,
) -> None:
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    tidx, _, _ = cute.arch.thread_idx()
    # One CTA per unit: x = (KV-head group (packed) or Q head (unpacked)) x token unit, y = batch, z = split.
    # The token unit is the fast index of x, so one group's units are launched together.
    head_idx = cute.arch.block_idx()[0] // n_tok_units
    tok0 = (cute.arch.block_idx()[0] % n_tok_units) * cutlass.Int32(Q_BOX_TOKENS)
    batch_idx = cute.arch.block_idx()[1]
    split_idx = cute.arch.block_idx()[2]

    if cutlass.const_expr(BI and SPLIT_KV > 1):
        # A chunk wholly past its unit's KV range skips the unit: the split's absolute chunks are sized by the graph's KV capacity,
        # so a batch with one long request launches every unit at that request's chunk count. It stores only the dead partial's
        # (m, l) = (-inf, 0) (the ordered fixup never reads a row's O past its last live chunk), and its roles skip their work.
        bi_skip = tidx < cutlass.Int32(0)  # False
        if cutlass.const_expr(final_o_tensor is None and not KEY_MASK and not BI_PERSIST):
            if cutlass.const_expr(use_pdl):
                # The lengths may come from the previous grid: the skip test reads them only behind the wait.
                wait_on_dependent_grids()
            s_lo, s_hi, _s_kv, _s_q, _s_ql = _bi_unit_bounds(seq_kv_lens_tensor, seq_q_lens_addr, batch_idx, split_idx, seqlen_q, seqlen_kv, tok0)
            bi_skip = (s_lo >= s_hi) & (s_lo == split_idx * cutlass.Int32(BI_CPC * BI_CT))
            if bi_skip:
                if cutlass.const_expr(lse_tensor is not None):
                    if tidx < cutlass.Int32(Q_BOX_ROWS):
                        s_tok = tok0 + tidx // cutlass.Int32(HEADS_PER_TILE)
                        s_head = head_idx * cutlass.Int32(HEADS_PER_TILE) + tidx % cutlass.Int32(HEADS_PER_TILE)
                        if s_tok < seqlen_q:
                            for c in cutlass.range_constexpr(BI_CPC):
                                s_chunk = split_idx * cutlass.Int32(BI_CPC) + cutlass.Int32(c)
                                if s_chunk < cutlass.Int32(SPLIT_KV):
                                    _bi_store_dead_stats(lse_tensor, batch_idx, s_chunk, n_batch, s_head, s_tok)

    if cutlass.const_expr(BI and LOW_BIT_KV and SPLIT_KV == 1):
        # A fused FP8 unit runs the split TMA role (its raw fills) and the converters, which never skip it.
        bi_skip = tidx < cutlass.Int32(0)  # False

    sQ_raw = cutlass.Array(STORAGE_DTYPE, qBufferElems, alignment=1024, space=cutlass.AddressSpace.smem)
    sKV_raw = cutlass.Array(STORAGE_DTYPE, STAGES * kvBufferElems, alignment=1024, space=cutlass.AddressSpace.smem)
    sP_raw = cutlass.Array(cutlass.Int32, 2 * pBufferWords, alignment=1024, space=cutlass.AddressSpace.smem)
    mred_smem = cutlass.Array(cutlass.Int32, MAX_RED_WORDS, alignment=16, space=cutlass.AddressSpace.smem)
    # The class's per-tile row sums meet in two parity slots of the same scratch.
    red_smem = cutlass.Array(cutlass.Float32, RED_WORDS * (2 if BI else 1), alignment=16, space=cutlass.AddressSpace.smem)
    tmem_ptr_i32 = cutlass.Array(cutlass.Int32, 1, alignment=16, space=cutlass.AddressSpace.smem)

    # Q^T: the K-major B operand of BMM1 (N_Q rows x TILE_K), one TMA sub-tile
    # (N_Q rows x 128 B) per 64-wide head-dim granule.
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
        tma_loads_per_tile=SLOT_ITERS,
        tma_granu_elems=GRANU_ELEMS,
        tma_subtile_stride_elems=TILE_N * GRANU_ELEMS,
    )
    # ... and as the MN-major A operand of BMM2 (V^T: d contiguous, LBO steps
    # the 64-wide d atoms).  Same storage, different descriptor.
    sVt = SmemTile(
        base=sKV_raw,
        elems_per_stage=kvBufferElems,
        stages=STAGES,
        leading_byte_offset=LEADING_BYTE_OFFSET_VT,
        stride_byte_offset=STRIDE_BYTE_OFFSET_VT,
        layout=SMEM_LAYOUT_QK,
        tma_loads_per_tile=VO_ITERS // D_PARTS,
        tma_granu_elems=GRANU_ELEMS,
        tma_subtile_stride_elems=TILE_N * GRANU_ELEMS,
    )
    # P^T: the MN-major B operand of BMM2, two buffers of TILE_N key rows.
    sP = SmemTile(
        base=sP_raw,
        elems_per_stage=pBufferWords,
        stages=2,
        leading_byte_offset=0,
        stride_byte_offset=STRIDE_BYTE_OFFSET_P,
        layout=SMEM_LAYOUT_P,
    )

    bars = make_decode_bars()
    if cutlass.const_expr(BI and BI_PERSIST):
        # Persistent split: the MMA releases the Q buffer after a segment's last BMM1.
        bi_q_empty = MBarrier(
            cutlass.Array(cutlass.Int64, 1, alignment=16, space=cutlass.AddressSpace.smem), stages=1, init_count=1, producer=Producer.MMA_COMMIT
        )
    if cutlass.const_expr(BI and LOW_BIT_KV):
        # Low-bit K/V: RAW_STAGES raw slots of half a tile's FP8 bytes (the ring's K-major geometry over HALF_ROWS keys; the TMA
        # maps use half its swizzle, a quarter for NVFP4's packed bytes, whose block scales follow at RAW_SF_OFF), their command words (2 * (2 * stream index + is_v) + half, or RAW_STOP) and their full / empty
        # barriers; the K TMEM buffers' full barriers (one arrival per converter thread of the two warps holding each half's
        # lanes) and empty barriers (the S MMA's commit).
        sKV_copy = cutlass.Array(KV_STORAGE_DTYPE, RAW_STAGES * RAW_HALF_ELEMS, alignment=1024, space=cutlass.AddressSpace.smem)
        raw_cmd = cutlass.Array(cutlass.Int32, RAW_STAGES, alignment=16, space=cutlass.AddressSpace.smem)
        mb_raw_full = MBarrier(
            cutlass.Array(cutlass.Int64, RAW_STAGES, alignment=16, space=cutlass.AddressSpace.smem),
            stages=RAW_STAGES,
            init_count=RAW_PARTS + (32 * RAW_PARTS if RAW_GATHER else 0),
            producer=Producer.TMA_LOAD,
        )
        mb_raw_empty = MBarrier(
            cutlass.Array(cutlass.Int64, RAW_STAGES, alignment=16, space=cutlass.AddressSpace.smem),
            stages=RAW_STAGES,
            init_count=32 * CONVERT_WARPS,
            producer=Producer.THREAD,
        )
        s_raw = SmemTile(
            base=sKV_copy,
            elems_per_stage=RAW_HALF_ELEMS,
            stages=RAW_STAGES,
            leading_byte_offset=0,
            stride_byte_offset=STRIDE_BYTE_OFFSET_QK,
            layout=SMEM_LAYOUT_QK,
            tma_loads_per_tile=QK_ITERS,
            tma_granu_elems=RAW_ROW_BYTES,
            tma_subtile_stride_elems=HALF_ROWS * RAW_ROW_BYTES,
        )
        # A V tile completes after both halves: each converter thread arrives once per half.
        bars = bars._replace(mb_kv_full=MBarrier(bars.mb_kv_full.base_ptr, stages=STAGES, init_count=2 * 32 * CONVERT_WARPS, producer=Producer.THREAD))
        mb_k_full = MBarrier(
            cutlass.Array(cutlass.Int64, STAGES, alignment=16, space=cutlass.AddressSpace.smem),
            stages=STAGES,
            init_count=32 * CONVERT_WARPS,
            producer=Producer.THREAD,
        )
        mb_k_empty = MBarrier(
            cutlass.Array(cutlass.Int64, STAGES, alignment=16, space=cutlass.AddressSpace.smem), stages=STAGES, init_count=1, producer=Producer.MMA_COMMIT
        )
        bi_fp8 = (s_raw, raw_cmd, mb_raw_full, mb_raw_empty, mb_k_full, mb_k_empty)

    if warp_idx == 0:
        if nvvm.elect_sync():
            bars.mb_q_full.init()
            for s in cutlass.range_constexpr(STAGES):
                bars.mb_kv_full[s].init()
                bars.mb_kv_empty[s].init()
            for p in cutlass.range_constexpr(2):
                bars.mb_s_full[p].init()
                bars.mb_s_empty[p].init()
                bars.mb_p_full[p].init()
                bars.mb_bmm2_done[p].init()
            bars.mb_tmem_dealloc.init()
            if cutlass.const_expr(BI and BI_PERSIST):
                bi_q_empty.init()
            if cutlass.const_expr(BI and LOW_BIT_KV):
                for s in cutlass.range_constexpr(RAW_STAGES):
                    mb_raw_full[s].init()
                    mb_raw_empty[s].init()
                for s in cutlass.range_constexpr(STAGES):
                    mb_k_full[s].init()
                    mb_k_empty[s].init()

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
                    elem_off = sub * cutlass.Int32(N_Q * GRANU_ELEMS) + cutlass.Int32(Q_BOX_ROWS * GRANU_ELEMS) + within * cutlass.Int32(8)
                    Pointer(sQ_raw.subview(elem_off).data_ptr(), dtype=cutlass.Int32).store(zero4, alignment=16)
            nvvm.fence_proxy("async.shared", space="cta")

    if warp_idx < SOFTMAX_WARPS:
        if cutlass.const_expr(COLS < 16):
            # The declared graph uses at most eight columns. Keep the MMA
            # operand's unused columns initialized while processing only the
            # live half in softmax; each lane owns one complete key row.
            zero4 = cutlass.Vector.from_elements(tuple(cutlass.Int32(0) for _ in range(4)), cutlass.Int32)
            for slot in cutlass.range_constexpr(2):
                offset = cutlass.Int32(slot * pBufferWords + COLS // 2) + tidx * cutlass.Int32(P_ROW_WORDS)
                Pointer(sP_raw.subview(offset).data_ptr(), dtype=cutlass.Int32).store_swizzled(zero4, _P_SMEM_SWIZZLE, alignment=16)
            nvvm.fence_proxy("async.shared", space="cta")
        # Arm every max-key slot (one word per lane): the first MAX_RED_SLOTS tiles find them at the smallest key.
        if tidx < cutlass.Int32(MAX_RED_WORDS):
            (Pointer(mred_smem.data_ptr(), dtype=cutlass.Int32) + tidx).store(cutlass.Int32(INT32_MIN))

    nvvm.fence_mbarrier_init()
    nvvm.barrier_cta_sync()

    if warp_idx < SOFTMAX_WARPS:
        if cutlass.const_expr(BI and SPLIT_KV > 1):
            _bi_softmax_warp_group(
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
                use_pdl=use_pdl,
                reduce_follows=final_o_tensor is not None,
                **({"key_mask": key_mask} if KEY_MASK else {}),
                n_head_groups=n_head_groups,
                skip=bi_skip,
                **({"th": (sf_k_tensor, sf_v_tensor, block_table_tensor, block_table_v_tensor)} if TH_KV else {}),
            )
        else:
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
                use_pdl=use_pdl,
                reduce_follows=final_o_tensor is not None,
                **({"key_mask": key_mask} if KEY_MASK else {}),
                **({"o_scale": o_scale} if O_SCALE else {}),
                **({"th": (sf_k_tensor, sf_v_tensor, block_table_tensor, block_table_v_tensor)} if TH_KV else {}),
            )
    elif warp_idx == MMA_WARP_ID:
        if cutlass.const_expr(BI and (SPLIT_KV > 1 or LOW_BIT_KV)):
            _bi_mma_warp_group(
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
                n_batch=n_batch,
                n_head_groups=n_head_groups,
                skip=bi_skip,
                q_empty=bi_q_empty if BI_PERSIST else None,
                kt=(bi_fp8[4], bi_fp8[5]) if LOW_BIT_KV else None,
            )
        else:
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
        if cutlass.const_expr(BI and (SPLIT_KV > 1 or LOW_BIT_KV)):
            _bi_tmaldg_warp_group(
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
                n_batch=n_batch,
                n_head_groups=n_head_groups,
                skip=bi_skip,
                q_empty=bi_q_empty if BI_PERSIST else None,
                fp8=bi_fp8 if LOW_BIT_KV else None,
                **({"k_pool": k_pool, "v_pool": v_pool} if RAW_GATHER else {}),
                **({"sf_k": sf_k_tensor, "sf_v": sf_v_tensor} if NVFP4_KV else {}),
            )
        else:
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
    elif cutlass.const_expr(GATHER):
        if warp_idx >= GATHER_WARP0:
            if cutlass.const_expr(use_pdl):
                wait_on_dependent_grids()
            g_lo, g_hi, g_eff_kv, _geq, _gql = _unit_bounds(seq_kv_lens_tensor, seq_q_lens_addr, batch_idx, split_idx, seqlen_q, seqlen_kv, tok0)
            g_kv_head = head_idx if cutlass.const_expr(CFG.PACK_GQA) else head_idx // cutlass.Int32(CFG.QH_PER_KH)
            g_pages = _div_up(g_eff_kv, PAGE_SIZE)
            g_first = swa_first_page(_geq, g_eff_kv, CFG.WINDOW_LEFT, CFG.MASK_FLAGS, PAGE_SIZE, bool(CFG.BOTTOM_RIGHT))
            ring = Ring(STAGES, kvBufferElems * BPE, TILE_N, CFG.TILE_K, BPE, sKV_raw.data_ptr().toint(), bars.mb_kv_full, bars.mb_kv_empty)
            gather_k_ahead_of_v(
                PagedSource(k_pool, block_table_tensor, g_pages, g_kv_head, PAGE_SIZE, cutlass.const_expr(k_pool.shape[3]), g_first),
                PagedSource(v_pool, block_table_v_tensor, g_pages, g_kv_head, PAGE_SIZE, cutlass.const_expr(v_pool.shape[3]), g_first),
                ring,
                batch_idx,
                g_lo,
                g_hi - g_lo,
                tidx - cutlass.Int32(32 * GATHER_WARP0),
                GATHER_WARPS,
            )
    elif cutlass.const_expr(BI and LOW_BIT_KV):
        if cutlass.const_expr(COPY_WARPS > 0):
            if warp_idx >= COPY_WARP0:
                _bi_tmaldg_warp_group(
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
                    n_batch=n_batch,
                    n_head_groups=n_head_groups,
                    skip=bi_skip,
                    q_empty=bi_q_empty if BI_PERSIST else None,
                    fp8=bi_fp8,
                    k_pool=k_pool,
                    v_pool=v_pool,
                    copy_part=cute.arch.make_warp_uniform(warp_idx - cutlass.Int32(COPY_WARP0 - 1)),
                    **({"sf_k": sf_k_tensor, "sf_v": sf_v_tensor} if NVFP4_KV else {}),
                )
            elif warp_idx >= CONVERT_WARP0:
                _bi_convert_warp_group(sK, bi_fp8, bars, tmem_ptr_i32, skip=bi_skip)
        elif warp_idx >= CONVERT_WARP0:
            _bi_convert_warp_group(sK, bi_fp8, bars, tmem_ptr_i32, skip=bi_skip)

    if cutlass.const_expr(final_o_tensor is not None):
        # In-launch reduction.  Every thread of every chunk of this unit's cluster reaches this point on every path: the three roles
        # above cover all warps and none returns early (an empty KV range skips loops only; its softmax lanes still wrote the identity
        # partial).  The ordered cluster barrier publishes each chunk's global partial stores to its peers -- the relaxed arrive does
        # not -- so nothing below reads a slab cell before the chunk that owns it stored it in THIS launch.
        nvvm.barrier_cluster_arrive_aligned()
        nvvm.barrier_cluster_wait_aligned()
        # The unit's rows x four-column groups are dealt over the cluster's SPLIT_KV x THREADS threads: thread t of chunk s owns the
        # groups s * THREADS + t + item * SPLIT_KV * THREADS, so every final element has exactly one writer and the order of the
        # reduction is the split index, whichever chunk finished first.
        fold_quads = cutlass.const_expr(final_o_tensor.shape[3]) // 4
        fold_threads = SPLIT_KV * CFG.THREADS_PER_CTA
        if cutlass.const_expr(final_lse_tensor is not None):
            final_lse = cutlass.make_array_view(final_lse_tensor)
        fold_q_len = seqlen_q
        if cutlass.const_expr(BI and CFG.SEQ_Q_LENS_PRESENT == 1):
            _fold_sq = cute.make_tensor(cute.make_ptr(cutlass.Int32, seq_q_lens_addr, cute.AddressSpace.gmem, assumed_align=4), cute.make_layout(1 << 24))
            fold_q_len = cutlass.Int32(_fold_sq[batch_idx])
        for item in cutlass.range_constexpr((Q_BOX_ROWS * fold_quads + fold_threads - 1) // fold_threads):
            fold_flat = split_idx * cutlass.Int32(CFG.THREADS_PER_CTA) + tidx + cutlass.Int32(item * fold_threads)
            fold_row = fold_flat // cutlass.Int32(fold_quads)
            fold_d0 = (fold_flat % cutlass.Int32(fold_quads)) * cutlass.Int32(4)
            fold_tok = tok0 + fold_row // cutlass.Int32(HEADS_PER_TILE)
            fold_head = head_idx * cutlass.Int32(HEADS_PER_TILE) + fold_row % cutlass.Int32(HEADS_PER_TILE)
            # The rows a chunk stores (the epilogue's live_j): inside the Q box and inside S_q.
            if (fold_row < cutlass.Int32(Q_BOX_ROWS)) & (fold_tok < seqlen_q):
                if cutlass.const_expr(BI):
                    fold_trim = fold_tok >= fold_q_len
                    _bi_fold_quad(
                        o_tensor, lse_tensor, final_o_tensor, final_lse_tensor, sinks_tensor, n_batch, batch_idx, fold_tok, fold_head, fold_d0, fold_trim
                    )
                else:
                    fold_dead, fold_den, fold_max = lean_fold_quad(
                        o_tensor, lse_tensor, final_o_tensor, n_batch, SPLIT_KV, batch_idx, fold_tok, fold_head, fold_d0
                    )
                    if cutlass.const_expr(final_lse_tensor is not None):
                        if fold_d0 == cutlass.Int32(0):
                            final_lse[batch_idx, fold_head, fold_tok] = lean_fold_stats(fold_dead, fold_den, fold_max)


_kernel.set_name_prefix("cudnn")


@cute.jit
def _host_chain(
    q_ptr: cute.Pointer,
    k_ptr: cute.Pointer,
    v_ptr: cute.Pointer,
    o_ptr: cute.Pointer,
    lse_ptr: Optional[cute.Pointer],
    sinks_ptr: cute.Pointer,
    meta_ptr: cute.Pointer,
    o_desc_ptr: cute.Pointer,
    problem_size: Tuple[int, int, int, int, int, int],
    q_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    k_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    v_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    o_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    lse_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    lse_ext: cutlass.Int64,
    scale_softmax_log2: cutlass.Float32,
    n_thd_units: cutlass.Int32,
    seq_q_lens_addr: cutlass.Int64,
    thd_q_lens_ptr: Optional[cute.Pointer],
    thd_kv_lens_ptr: Optional[cute.Pointer],
    thd_lens_form: Optional[cutlass.Int32],
    o_partial_ptr: Optional[cute.Pointer],
    block_table_ptr: Optional[cute.Pointer],
    block_table_v_ptr: Optional[cute.Pointer],
    table_strides: Tuple[cutlass.Int64, cutlass.Int64],
    n_pages: cutlass.Int32,
    d_qk: cutlass.Constexpr[int],
    d_v: cutlass.Constexpr[int],
    lse_kind: cutlass.Constexpr[str],
    paged_hnd: cutlass.Constexpr[bool],
    use_pdl: cutlass.Constexpr[bool] = False,
    final_o_ptr: Optional[cute.Pointer] = None,
    final_lse_ptr: Optional[cute.Pointer] = None,
    final_o_strides: Optional[Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64]] = None,
    final_lse_strides: Optional[Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64]] = None,
    stream: _cuda_driver.CUstream = None,
    bi_persist_ctas: Optional[cutlass.Int32] = None,
    key_mask_ptr: Optional[cute.Pointer] = None,
    key_mask_strides=None,
    o_scale: Optional[cutlass.Float32] = None,
    sf_k_ptr: Optional[cute.Pointer] = None,
    sf_v_ptr: Optional[cute.Pointer] = None,
    sf_k_strides: Optional[Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64]] = None,
    sf_v_strides: Optional[Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64]] = None,
) -> None:
    """Bind the shared explicit SDPA ABI and launch the existing decode kernel.

    The private raw entry assumes validated operands: the compiled GQA ratio; any
    SQ (ceil(SQ / Q_BOX_TOKENS) token units per head group, Q_TOKEN_UNITS).  Graph /
    adapter calls bind through prepared.py; direct tests use launch_f16, including
    the 32-row tile where the routing does not select it.
    Low-bit K/V (FP8, or NVFP4 with ``sf_*`` its block scales): ``k_ptr`` / ``v_ptr`` are byte operands with byte TMA maps, and ``o_scale`` is the graph's
    descale_v (None on every other rendering).
    """
    B, QH, KH, SQ, SKV, _ = problem_size
    (
        q_tensor,
        k_tensor,
        v_tensor,
        o_tensor,
        lse_tensor,
        sinks_tensor,
        seq_kv_lens_tensor,
        o_desc_words,
        thd_q_lens_tensor,
        thd_kv_lens_tensor,
        o_partial_f32,
        block_table_tensor,
        block_table_v_tensor,
    ) = sdpa_operand_tensors(
        q_ptr,
        k_ptr,
        v_ptr,
        o_ptr,
        lse_ptr,
        sinks_ptr,
        meta_ptr,
        o_desc_ptr,
        problem_size,
        q_strides,
        k_strides,
        v_strides,
        o_strides,
        lse_strides,
        lse_ext,
        thd_q_lens_ptr,
        thd_kv_lens_ptr,
        thd_lens_form,
        o_partial_ptr,
        d_qk=d_qk,
        d_v=d_v,
        lse_kind=lse_kind,
        thd=False,
        split_kv=SPLIT_KV,
        tensor_map_qwords=16,
        paged=PAGED_KV,
        page_size=PAGE_SIZE,
        block_table_ptr=block_table_ptr,
        block_table_v_ptr=block_table_v_ptr,
        table_strides=table_strides,
        n_pages=n_pages,
        stats_planes=2 if BI and SPLIT_KV > 1 else 1,
    )

    # Q^T box: Q_BOX_TOKENS tokens x HEADS_PER_TILE heads of one KV group, row =
    # token * G + head (the packed-row convention); rows past S_q zero-fill.
    box_q = (1, Q_BOX_TOKENS, HEADS_PER_TILE, GRANU_ELEMS)
    if cutlass.const_expr(NVFP4_KV):
        # Packed K / V as bytes (D / 2 per key) over the caller's byte strides, the pools' (pages, page, H_kv, .) dims.
        k_tensor = _bshd_view(k_ptr, n_pages, PAGE_SIZE, problem_size[2], d_qk // 2, k_strides, False)
        v_tensor = _bshd_view(v_ptr, n_pages, PAGE_SIZE, problem_size[2], d_v // 2, v_strides, False)
    box_kv = (1, FP8_BOX_ROWS if LOW_BIT_KV else KV_BOX_ROWS, 1, RAW_ROW_BYTES if LOW_BIT_KV else GRANU_ELEMS)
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
    # FP8 K/V: boxes of FP8_BOX_ROWS keys (a half fill) at one byte per element, so each map's swizzle is half the half ring's.
    kv_swz_div = 2 * KV_PACK if LOW_BIT_KV else 1
    tma_k_desc = _create_tma_desc(k_tensor, box_kv, _tma_swz(CFG.K_SWZ_BYTES // kv_swz_div), kv_stride_order)
    tma_v_desc = _create_tma_desc(v_tensor, box_kv, _tma_swz(CFG.V_SWZ_BYTES // kv_swz_div), kv_stride_order)

    # Token units: ceil(SQ / Q_BOX_TOKENS) CTAs per (head group, batch, split), the unit the fast index of x.
    n_tok_units = (cutlass.Int32(SQ) + cutlass.Int32(Q_BOX_TOKENS - 1)) // cutlass.Int32(Q_BOX_TOKENS)
    # The grid's fourth entry is the head-group count the persistent split walks (not a grid dimension).
    grid_shape = ((QH // HEADS_PER_TILE) * n_tok_units, B, (SPLIT_KV + BI_CPC - 1) // BI_CPC, QH // HEADS_PER_TILE)
    if cutlass.const_expr(BI_PERSIST):
        # A fixed grid (graph-capturable): the CTAs share the live items whatever the lengths.
        grid_shape = (bi_persist_ctas, 1, 1, QH // HEADS_PER_TILE)

    # In-launch reduction: the caller's final O / Stats in their own strides (the partial slabs stay on o_ptr / lse_ptr).
    final_o_tensor = None
    final_lse_tensor = None
    if cutlass.const_expr(final_o_ptr is not None):
        final_o_tensor = cute.make_tensor(final_o_ptr, cute.make_layout((B, SQ, QH, d_v), stride=(*final_o_strides, 1)))
        if cutlass.const_expr(final_lse_ptr is not None):
            final_lse_tensor = cute.make_tensor(final_lse_ptr, cute.make_layout((B, QH, SQ), stride=final_lse_strides))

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
        seq_q_lens_addr,
        n_tok_units,
        final_o_tensor,
        final_lse_tensor,
    )

    # `pdl` is an explicit argument of both helpers (like `hnd`): the DSL refuses a closure capture inside a staged `if`.
    # The gather body's page pools ride as explicit arguments too (a closure inside the staged `if` below is refused).
    pools = (k_tensor, v_tensor) if cutlass.const_expr(GATHER or RAW_GATHER) else ()

    def launch(args, k_table, v_table, hnd, pdl, grid, current_stream, km, pools, osc, sfs):
        # pdl: the programmatic-stream-serialization launch attribute, paired with the kernel's griddepcontrol sites.
        # The in-launch reduction launches the split axis (grid z) as one thread-block cluster per unit.
        _kernel(
            *args[:-2],
            k_table,
            v_table,
            hnd,
            pdl,
            *args[-2:],
            **({"key_mask": km} if KEY_MASK else {}),
            **({"k_pool": pools[0], "v_pool": pools[1]} if GATHER or RAW_GATHER else {}),
            **({"n_head_groups": grid[3]} if BI_PERSIST else {}),
            **({"o_scale": osc} if O_SCALE else {}),
            **({"sf_k_tensor": sfs[0], "sf_v_tensor": sfs[1]} if TH_KV or NVFP4_KV else {}),
        ).launch(
            grid=grid[:3],
            block=[CFG.THREADS_PER_CTA, 1, 1],
            stream=current_stream,
            use_pdl=pdl,
            cluster=(1, 1, SPLIT_KV) if args[-2] is not None else None,
        )

    def launch_tables(args, kt, vt, kp, vp, strides, batch, kv_extent, hnd, pdl, grid, current_stream, km, pools, osc, sfs):
        if cutlass.const_expr(PAGED_KV):
            # Keep the common unit page-column stride static in the device code.
            if strides[1] == cutlass.Int64(1):
                layout = cute.make_layout((batch, kv_extent // cutlass.Int32(PAGE_SIZE)), stride=(strides[0], 1))
                launch(args, cute.make_tensor(kp, layout), cute.make_tensor(vp, layout), hnd, pdl, grid, current_stream, km, pools, osc, sfs)
            else:
                launch(args, kt, vt, hnd, pdl, grid, current_stream, km, pools, osc, sfs)
        else:
            launch(args, kt, vt, hnd, pdl, grid, current_stream, km, pools, osc, sfs)

    key_mask_tensor = sdpa_key_mask_tensor(key_mask_ptr, problem_size, key_mask_strides)
    sfs = ()
    if cutlass.const_expr(TH_KV):
        # FP32 per-key scales: the pools' dims with D -> 1 (pages, page, H_kv, 1).
        sfs = (
            _bshd_view(sf_k_ptr, n_pages, PAGE_SIZE, problem_size[2], 1, sf_k_strides, False),
            _bshd_view(sf_v_ptr, n_pages, PAGE_SIZE, problem_size[2], 1, sf_v_strides, False),
        )
    if cutlass.const_expr(NVFP4_KV):
        # E4M3 block scales: D / 16 bytes per key (pages, page, H_kv, D / 16).
        sfs = (
            _bshd_view(sf_k_ptr, n_pages, PAGE_SIZE, problem_size[2], d_qk // 16, sf_k_strides, False),
            _bshd_view(sf_v_ptr, n_pages, PAGE_SIZE, problem_size[2], d_v // 16, sf_v_strides, False),
        )

    compact_inner = o_strides[2] == cutlass.Int64(d_v)
    if cutlass.const_expr(lse_ptr is not None):
        compact_inner = compact_inner & (lse_strides[2] == cutlass.Int64(1))
    if compact_inner:
        output = cute.make_tensor(o_ptr, cute.make_layout((B * SPLIT_KV, SQ, QH, d_v), stride=(o_strides[0], o_strides[1], d_v, 1)))
        stats = None
        if cutlass.const_expr(lse_ptr is not None):
            stats = cute.make_tensor(lse_ptr, cute.make_layout((B * SPLIT_KV, QH, SQ), stride=(lse_strides[0], lse_strides[1], 1)))
        args = kernel_args[:3] + (output, stats) + kernel_args[5:]
        launch_tables(
            args,
            block_table_tensor,
            block_table_v_tensor,
            block_table_ptr,
            block_table_v_ptr,
            table_strides,
            B,
            SKV,
            paged_hnd,
            use_pdl,
            grid_shape,
            stream,
            key_mask_tensor,
            pools,
            o_scale,
            sfs,
        )
    else:
        launch_tables(
            kernel_args,
            block_table_tensor,
            block_table_v_tensor,
            block_table_ptr,
            block_table_v_ptr,
            table_strides,
            B,
            SKV,
            paged_hnd,
            use_pdl,
            grid_shape,
            stream,
            key_mask_tensor,
            pools,
            o_scale,
            sfs,
        )


@cute.jit
def _host(
    q_ptr: cute.Pointer,
    k_ptr: cute.Pointer,
    v_ptr: cute.Pointer,
    o_ptr: cute.Pointer,
    lse_ptr: Optional[cute.Pointer],
    sinks_ptr: cute.Pointer,
    meta_ptr: cute.Pointer,
    o_desc_ptr: cute.Pointer,
    problem_size: Tuple[int, int, int, int, int, int],
    q_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    k_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    v_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    o_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    lse_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    lse_ext: cutlass.Int64,
    scale_softmax_log2: cutlass.Float32,
    n_thd_units: cutlass.Int32,
    seq_q_lens_addr: cutlass.Int64,
    thd_q_lens_ptr: Optional[cute.Pointer],
    thd_kv_lens_ptr: Optional[cute.Pointer],
    thd_lens_form: Optional[cutlass.Int32],
    o_partial_ptr: Optional[cute.Pointer],
    block_table_ptr: Optional[cute.Pointer],
    block_table_v_ptr: Optional[cute.Pointer],
    table_strides: Tuple[cutlass.Int64, cutlass.Int64],
    n_pages: cutlass.Int32,
    d_qk: cutlass.Constexpr[int],
    d_v: cutlass.Constexpr[int],
    lse_kind: cutlass.Constexpr[str],
    paged_hnd: cutlass.Constexpr[bool],
    use_pdl: cutlass.Constexpr[bool] = False,
    o_scale: Optional[cutlass.Float32] = None,
    final_o_ptr: Optional[cute.Pointer] = None,
    final_lse_ptr: Optional[cute.Pointer] = None,
    final_o_strides: Optional[Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64]] = None,
    final_lse_strides: Optional[Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64]] = None,
    sf_k_ptr: Optional[cute.Pointer] = None,
    sf_v_ptr: Optional[cute.Pointer] = None,
    sf_k_strides: Optional[Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64]] = None,
    sf_v_strides: Optional[Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64]] = None,
    bi_persist_ctas: Optional[cutlass.Int32] = None,
    stream: _cuda_driver.CUstream = None,
) -> None:
    """The plain host entry: :func:`_host_chain` without a key mask. ``o_scale``: FP8 K/V's descale_v (None otherwise);
    ``sf_*`` (TH_KV): the FP32 per-key K / V scales and their (page, row, head) element strides."""
    _host_chain(
        q_ptr,
        k_ptr,
        v_ptr,
        o_ptr,
        lse_ptr,
        sinks_ptr,
        meta_ptr,
        o_desc_ptr,
        problem_size,
        q_strides,
        k_strides,
        v_strides,
        o_strides,
        lse_strides,
        lse_ext,
        scale_softmax_log2,
        n_thd_units,
        seq_q_lens_addr,
        thd_q_lens_ptr,
        thd_kv_lens_ptr,
        thd_lens_form,
        o_partial_ptr,
        block_table_ptr,
        block_table_v_ptr,
        table_strides,
        n_pages,
        d_qk,
        d_v,
        lse_kind,
        paged_hnd,
        use_pdl=use_pdl,
        final_o_ptr=final_o_ptr,
        final_lse_ptr=final_lse_ptr,
        final_o_strides=final_o_strides,
        final_lse_strides=final_lse_strides,
        stream=stream,
        bi_persist_ctas=bi_persist_ctas,
        o_scale=o_scale,
        sf_k_ptr=sf_k_ptr,
        sf_v_ptr=sf_v_ptr,
        sf_k_strides=sf_k_strides,
        sf_v_strides=sf_v_strides,
    )


@cute.jit
def _host_key_mask(
    q_ptr: cute.Pointer,
    k_ptr: cute.Pointer,
    v_ptr: cute.Pointer,
    o_ptr: cute.Pointer,
    lse_ptr: Optional[cute.Pointer],
    sinks_ptr: cute.Pointer,
    meta_ptr: cute.Pointer,
    o_desc_ptr: cute.Pointer,
    problem_size: Tuple[int, int, int, int, int, int],
    q_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    k_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    v_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    o_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    lse_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    lse_ext: cutlass.Int64,
    scale_softmax_log2: cutlass.Float32,
    n_thd_units: cutlass.Int32,
    seq_q_lens_addr: cutlass.Int64,
    thd_q_lens_ptr: Optional[cute.Pointer],
    thd_kv_lens_ptr: Optional[cute.Pointer],
    thd_lens_form: Optional[cutlass.Int32],
    o_partial_ptr: Optional[cute.Pointer],
    block_table_ptr: Optional[cute.Pointer],
    block_table_v_ptr: Optional[cute.Pointer],
    table_strides: Tuple[cutlass.Int64, cutlass.Int64],
    n_pages: cutlass.Int32,
    key_mask_ptr: cute.Pointer,
    key_mask_strides: Tuple[cutlass.Int64, cutlass.Int64],
    d_qk: cutlass.Constexpr[int],
    d_v: cutlass.Constexpr[int],
    lse_kind: cutlass.Constexpr[str],
    paged_hnd: cutlass.Constexpr[bool],
    use_pdl: cutlass.Constexpr[bool] = False,
    final_o_ptr: Optional[cute.Pointer] = None,
    final_lse_ptr: Optional[cute.Pointer] = None,
    final_o_strides: Optional[Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64]] = None,
    final_lse_strides: Optional[Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64]] = None,
    bi_persist_ctas: Optional[cutlass.Int32] = None,
    stream: _cuda_driver.CUstream = None,
) -> None:
    """The KEY_MASK host entry: the key_mask pointer (int32 words) and its (batch, row) element strides follow the page
    count."""
    _host_chain(
        q_ptr,
        k_ptr,
        v_ptr,
        o_ptr,
        lse_ptr,
        sinks_ptr,
        meta_ptr,
        o_desc_ptr,
        problem_size,
        q_strides,
        k_strides,
        v_strides,
        o_strides,
        lse_strides,
        lse_ext,
        scale_softmax_log2,
        n_thd_units,
        seq_q_lens_addr,
        thd_q_lens_ptr,
        thd_kv_lens_ptr,
        thd_lens_form,
        o_partial_ptr,
        block_table_ptr,
        block_table_v_ptr,
        table_strides,
        n_pages,
        d_qk,
        d_v,
        lse_kind,
        paged_hnd,
        use_pdl=use_pdl,
        final_o_ptr=final_o_ptr,
        final_lse_ptr=final_lse_ptr,
        final_o_strides=final_o_strides,
        final_lse_strides=final_lse_strides,
        stream=stream,
        bi_persist_ctas=bi_persist_ctas,
        key_mask_ptr=key_mask_ptr,
        key_mask_strides=key_mask_strides,
    )


EXPLICIT_ABI = True  # pointer/int host entry; the adapter builds the argument list itself
LSE_KINDS = ("dense",)  # the decode tile never serves THD
# The in-launch reduction of this body is the plan's CLUSTER_K_REDUCE knob: an adapter never turns it on by itself.
CLUSTER_COMBINE_BY_KNOB = True


def cluster_combine_supported(d_qk: int, d_v: int) -> bool:
    """Whether THIS rendering has the in-launch reduction: 2 .. 16 chunks (one thread-block cluster, non-portable past 8; the lean group of the
    separate pass, its 16-split group past 8), the 16-column D256 or the 8- / 16-column D128 rendering, O in the Q/K/V half type, a head
    width of whole warps (a multiple of 32: the four-column groups tile it, and the epilogue's range guard in front of its warp-collective
    load is uniform per warp), and neither of
    the folds the separate pass carries instead (a sink, base-2 Stats).  The dense padded-Q trim needs nothing here: a trimmed row's
    partials are dead in every chunk, which the reduction turns into O = 0 / Stats = -inf.  It selects no split count.  A split
    rendering's own Stats are natural-log whatever the graph asks (the separate pass applies the base), so this predicate cannot see
    a base-2 request: the caller's contract (``contract.cluster_reduce_decline``) declines it before compile().

    The batch-invariant class folds with its ordered fixup's sequence instead (``_bi_fold_quad``), which carries the sink, the
    Stats base and the padded-Q trim itself, at every head dim the class's swap-AB placement renders, over one chunk per CTA."""
    if BI:
        return bool(
            2 <= SPLIT_KV <= BI_FOLD_MAX_SPLITS
            and N_Q == 16
            and BI_CPC == 1
            and not BI_PERSIST
            and not GATHER  # the gather warps are a fourth role the cluster barrier would also have to cover
            and 0 < d_v <= CFG.TILE_O
            and d_v % 32 == 0
            and CFG.DTYPE_O == CFG.DTYPE_QKV
            and not LOW_BIT_KV  # _bi_fold_quad applies no descale_v
            and not O_SCALE
        )
    return bool(
        2 <= SPLIT_KV <= _FOLD_MAX_SPLITS
        and N_Q == 16
        and ((COLS == 16 and CFG.TILE_K == 256 and CFG.TILE_O == 256) or (COLS in (8, 16) and CFG.TILE_K == 128 and CFG.TILE_O == 128))
        and 0 < d_v <= CFG.TILE_O
        and d_v % 32 == 0
        and CFG.DTYPE_O == CFG.DTYPE_QKV
        and not CFG.HAS_SINK
        and not CFG.STATS_LOG2
        and not BI_PERSIST  # the walk's grid is not split-indexed, so a split-axis cluster would pair unrelated items
        and not LOW_BIT_KV
    )


# No argument-only lru_cache here: compiled_cache keys reuse by device and records the entry each graph build serializes.
def compile(  # noqa: A001
    d_qk: int = CFG.TILE_K,
    d_v: int = CFG.TILE_O,
    has_lse: bool = True,
    lse_kind: str = "dense",
    paged_hnd: bool = False,
    use_pdl: bool = False,
    cluster_combine: bool = False,
    has_final_lse: bool = True,
    has_key_mask: bool = False,
) -> Callable:
    """Compile the shared pointer ABI for dense or paged decode. Shapes and strides
    are runtime arguments; head-dim envelopes, Stats presence and pool layout
    are specializations. All stride fakes, including page tables, are Int64.
    ``use_pdl`` (appended; in the key) traces the programmatic-dependent-launch form: the launch attribute plus the per-role
    ``griddepcontrol`` wait before the first global read and the release after the prologue -- the same math, bitwise.
    ``cluster_combine`` (appended; in the key) traces the in-launch reduction of the split partials (the module docstring); the
    host entry then takes the final O / Stats pointers and strides after the partial slabs.  ``has_final_lse`` is read with it only:
    False compiles the final Stats store out (a graph without a Stats output still reduces through the partial Stats)."""
    _cache_key = _template_key(globals(), locals(), "compile")
    if has_key_mask != KEY_MASK:
        raise ValueError(f"compile(has_key_mask={has_key_mask}) disagrees with the module's KEY_MASK={KEY_MASK}")
    if LOW_BIT_KV and (d_qk, d_v) != (256, 256):
        raise ValueError("swap-AB low-bit K/V requires exact D256/V256")
    if not (0 < d_qk <= CFG.TILE_K and 0 < d_v <= CFG.TILE_O):
        raise ValueError(f"d256 envelope: need 0 < d_qk <= {CFG.TILE_K} and 0 < d_v <= {CFG.TILE_O}; got ({d_qk}, {d_v})")
    if (d_qk * CFG.BPE) % 16 != 0 or (d_v * CFG.BPE_O) % 16 != 0:
        raise ValueError(f"d256 envelope: d_qk*BPE and d_v*BPE must be 16-byte multiples (TMA global-stride rule); got ({d_qk}, {d_v}) at BPE={CFG.BPE}")
    if SPLIT_KV > 1 and not has_lse:
        raise ValueError("d256: split_kv > 1 requires has_lse=True (the per-split LSE drives the combine)")
    if lse_kind not in LSE_KINDS:
        raise ValueError(f"lse_kind must be one of {LSE_KINDS}; got {lse_kind!r}")
    if paged_hnd and not PAGED_KV:
        raise ValueError("paged_hnd is a paged-KV specialization")
    if cluster_combine and (not cluster_combine_supported(d_qk, d_v) or (use_pdl and not BI) or not has_lse):
        raise ValueError(
            f"cluster_combine needs 2 .. {_FOLD_MAX_SPLITS} KV chunks on the 16-column D256 or the 8- / 16-column D128 rendering with partial Stats, "
            "O in the Q/K/V type, "
            "d_v a multiple of 32, and no sink, base-2 Stats or programmatic dependent launch"
        )
    gmem = cute.AddressSpace.gmem

    def P(dtype, align=16):
        return cute.runtime.make_ptr(dtype, 16, gmem, assumed_align=align)  # fake: type only

    i32 = cutlass.Int32(0)
    i64_3 = (cutlass.Int64(0),) * 3  # stride slots: Int64 leaves, see _host
    key_mask_slots = (P(cutlass.Int32, 4), (cutlass.Int64(0), cutlass.Int64(0))) if has_key_mask else ()
    # The plain entry's o_scale slot (FP8 K/V's descale_v; None compiles it out); the key-mask entry has none.
    o_scale_slot = () if has_key_mask else (cutlass.Float32(1.0) if O_SCALE else None,)
    return _compile_cached(
        _host_key_mask if has_key_mask else _host,
        P(STORAGE_DTYPE),
        P(KV_STORAGE_DTYPE),
        P(KV_STORAGE_DTYPE),
        P(cutlass.Float32 if _FP32_PARTIALS else STORAGE_DTYPE),
        P(cutlass.Float32, 4) if has_lse else None,
        P(cutlass.Float32),
        P(cutlass.Int32),
        P(cutlass.Int64),
        (0, 0, 0, 0, 0, 0),
        i64_3,
        i64_3,
        i64_3,
        i64_3,
        i64_3,
        cutlass.Int64(0),
        cutlass.Float32(0.0),
        i32,
        cutlass.Int64(0),
        None,
        None,
        None,
        P(cutlass.Float32) if _FP32_PARTIALS else None,
        P(cutlass.Int32, 4) if PAGED_KV else None,
        P(cutlass.Int32, 4) if PAGED_KV else None,
        (cutlass.Int64(0), cutlass.Int64(0)),
        i32,
        *key_mask_slots,
        d_qk,
        d_v,
        lse_kind,
        paged_hnd,
        bool(use_pdl),
        *o_scale_slot,
        P(STORAGE_DTYPE, 2) if cluster_combine else None,
        P(cutlass.Float32, 4) if cluster_combine and has_final_lse else None,
        i64_3,
        i64_3,
        bi_persist_ctas=cutlass.Int32(0) if BI_PERSIST else None,
        stream=cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False),
        options="--enable-tvm-ffi",
        cache_key=_cache_key,
        # Template params in the key carry every device fact this kernel uses; SM count and L2 are not baked.
        portable=True,
        symbol="frost_sdpa_fwd_decode",
        **({"sf_k_ptr": P(cutlass.Float32, 4), "sf_v_ptr": P(cutlass.Float32, 4), "sf_k_strides": i64_3, "sf_v_strides": i64_3} if TH_KV else {}),
        **({"sf_k_ptr": P(cutlass.Uint8, 1), "sf_v_ptr": P(cutlass.Uint8, 1), "sf_k_strides": i64_3, "sf_v_strides": i64_3} if NVFP4_KV else {}),
    )
