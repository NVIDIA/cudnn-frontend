# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""
DSL SDPA forward — single-Q-tile pipeline, D64/D128 or D192/V128, FP16/BF16, SM100.

D192/V128 nonpaged THD reuses this 128-row single-Q pipeline with two KV
stages: 48 KiB (Q/O alias) + 2 x (48 KiB K + 32 KiB V) = 208 KiB before
barriers and scheduler state. It can write either final packed outputs or
FP32 split partials for the shared packed combine, without a separate kernel.

The d128 prefill pipeline (``sm100/d128_f16_multi_q/kernel.py``) computes 512 Q rows
per cga2 cluster (TILES_Q=2 x TILE_M=128 x CTA_MMA=2).  A decode step has one
token per sequence -- with PackGQA, G rows out of those 512 are live -- so the
prefill tile spends its time issuing BMM1/BMM2 for dead rows and exponentiating
dead S rows; measured on B200 at B=32, H=64/4, S_kv=4096, page 16, bf16: 119 us
for 268 MB of KV (2.3 TB/s), against 44 us for the cuDNN backend's decode engine.

This tile, same shapes, graph path, CUDA-graph replay (B200, SM100, 148 SMs):

    64/4  S_q=1                 119.2 us -> 48.9 us  (2.44x; 5.5 TB/s)
    64/4  S_q=1, mixed lengths  117.9 us -> 46.6 us
    64/4  S_q=4 MTP bottom-right causal, NATURAL  127.5 us -> 50.6 us
    64/8  S_q=1                 234.6 us -> 96.4 us
    96/8  S_q=1 (G=12 packs 4: partial PackGQA)  615 us -> 225 us  (unpacked on this tile: 875 us)
    96/8  S_q=4 MTP bottom-right causal (G=12 packs 4)  652 us -> 228 us
    d64 64/8 S_q=1 (d128 envelope)  230.5 us -> 80.2 us
    b=4 64/4 S_q=1 (split-KV 8 by the existing wave model)  61.6 us -> 18.6 us

With the KV cache L2-resident the same launch takes 39 us: the tile is issue /
latency-bound in its single softmax warpgroup (~1.2 us per KV tile per CTA, NCU:
0.31 issued warps per scheduler, 168 registers x 384 threads = one CTA per SM),
not HBM-bound -- the next step toward the backend's 44 us is a second softmax
warpgroup on the odd KV tiles with an in-CTA (max, sum, O) merge.  (The d64 flavor
takes a cheaper form of that merge for decode-shaped rows: the quadrant softmax, QUAD.)

This template is that kernel's body with everything the second Q sub-tile
needed removed, at the geometry ``config_sm100.CfgD128Decode`` fixes:

  1. **TILES_Q=1, cga1** (``CTA_MMA=1``, no cluster): one Q slab, one S/P slot,
     one O accumulator; BMM1 and BMM2 are M=128 per KV tile -- a quarter of the
     prefill cluster's MMA issue per tile -- and no cross-CTA arrives.
  2. **One softmax warpgroup** (12 warps / 384 threads: softmax 0-3,
     correction 4-7, MMA 8, TMA-LDG 9, TMA-STG 10, scheduler 11 -- the d256
     flavor's layout).  The prefill's second warpgroup existed for sub-tile 1.
  3. **STAGES_KV=3 with the Q u O alias**: 32 KiB (Q u O) + 3 x (32 K + 32 V)
     = 224 KiB, under the SM100 227 KiB cap.  At cga1 every CTA streams whole
     K/V tiles, and the deeper ring keeps more of the KV cache in flight per SM
     while the tile is memory-bound.
  4. **Two S/P TMEM slots** (cols 0..127 and 128..255; P aliases each slot's
     tail at +64), alternating per KV tile: BMM1(i+1) is issued into the other
     slot right after K(i+1) lands, so it runs on the tensor core while the
     softmax warpgroup is still on S(i) -- with one slot the pipeline was
     BMM1 -> softmax -> BMM2 -> BMM1 in series (53 us on the 64/4 shape, direct
     template, against 48 us with two slots).  O at
     256..383; the (alpha | max, sum) stats at a dedicated column 384 that no
     MMA ever writes.

Everything else is the prefill kernel's contract, shared through
``_common_blackwell`` / ``config_sm100``: paged KV (``CFG.PAGED_KV``: block-table
indirection on the K/V TMA loads, HND and NHD pools, per-batch lengths read on
device, boxes past the live pages TMA-OOB zero-filled), the padded / causal /
bottom-right / SWA band masks, the dense padded-Q trim (``SEQ_Q_LENS_PRESENT``),
the attention sink fold, Stats (natural or base-2), PackGQA (row r <-> token
r // PACK_G, head r % PACK_G -- the whole group when it divides 128, else its
largest divisor that does: partial PackGQA, 96/8 packs 4 of its 12 heads and
three packed heads read one KV head), KV split with fp32 partials for
``sm100/split_combine.py``,
and the CLC try_cancel persistent scheduler (NATURAL / LPT / LPT_L2).  The
D128 THD leg uses device-built metadata, per-sequence O
descriptors, packed Stats and a live-unit scheduler. Its split entry owns
the packed partials and final combine. Ragged Q/O/Stats over
PAGED K/V at ``S_q(max) == 1`` -- FlashInfer's prefill-style graph at one token
per sequence -- rides ``CFG.RAGGED_Q`` instead: the dense grid stays (one unit
per (packed head, batch, split)), the TMA-LDG warp reads this batch's Q ragged
offset on device and uses it as the row coordinate over the packed ``[1, T, H,
D]`` Q view, and the split path is mandatory so O/Stats never leave this kernel
as final rows: the fp32 partials stay dense in the workspace and
``sm100/split_combine.py`` places the recombined rows at the O/Stats ragged
offsets (``make_cfg_d128_decode`` enforces ``split_kv > 1`` and ``paged_kv``).

Selection: the (128, 128) f16/bf16 flavor at ``TILE_CGA_M=1`` IS this tile
(``api_dsl._load_sm100_kernel_module``); the heuristics propose cga=1 exactly
when ``S_q * pack_g <= 128`` (``pack_g`` = the packed group ``CFG.PACK_G`` for
a PackGQA plan -- G, or ``gcd(G, 128)`` under partial PackGQA -- 1 for an
unpacked one), i.e. when one 128-row tile covers a packed head's live Q rows.
The kernel is correct for any S_q -- larger S_q simply launches
``ceil(S_q * PACK_G / 128)`` independent CTAs per packed head, each walking the
KV range.
The graph adapter and direct kernel callers use one explicit pointer ABI.
``compile()`` specializes only head dimensions, Stats presence/layout and the
paged-pool layout; shapes and strides are bound at launch.
"""

from cudnn.frost.compiled_cache import compile_cached as _compile_cached, template_key as _template_key
from functools import lru_cache
from typing import Callable, Optional, Tuple

from cutlass.experimental import primitives as nvvm
from cutlass.experimental.primitives import vote_sync, VoteSync
from cutlass.experimental.cuda import tensor_map as tmap
from cutlass._mlir.dialects import arith
from cutlass.base_dsl.typing import Pointer

import cutlass
from cutlass.experimental import primitives as prims
import cutlass.cute as cute
from cudnn.frost.tile_dsl.mask import _div_up
import cuda.bindings.driver as _cuda_driver  # noqa: F401  (cute.compile pulls cuda)

from dataclasses import dataclass, replace

from cudnn.sdpa.fwd.kernels.sm100.d128_f16_single_q.config import TemplateParams, make_cfg_d128_decode, make_cfg_d64_decode

# The template loader (api_dsl._load_kernel_module) injects FROST_TEMPLATE_PARAMS
# as a module global before this body executes; a plain import falls back to
# the decode tile's minimal legal params so the file stays importable on its own.
TEMPLATE_NAME = "decode_d128_f16"

PARAMS: TemplateParams = globals().get("FROST_TEMPLATE_PARAMS", TemplateParams(cta_mma=1))
# One decode tile, two head-dim geometries: d128 and d64 (gpt-oss class). The
# reshape is head-dim independent, so the flavor only picks the Cfg.
_MAKE_CFG = {64: make_cfg_d64_decode, 128: make_cfg_d128_decode}
if PARAMS.d_flavor not in _MAKE_CFG:
    raise ValueError(f"decode_d128_f16: d_flavor must be 64 or 128; got {PARAMS.d_flavor}")
CFG, _TMA = _MAKE_CFG[PARAMS.d_flavor](PARAMS)
Cfg = type(CFG)
TMA_QK_ITERS = _TMA.QK_ITERS
TMA_VO_ITERS = _TMA.VO_ITERS
TMA_QK_GRANU_ELEMS = _TMA.QK_GRANU_ELEMS
TMA_VO_GRANU_ELEMS = _TMA.VO_GRANU_ELEMS

# O TMA box / store params follow O's swizzle.
TMA_O_GRANU_ELEMS_HOST = CFG.O_SWZ_BYTES // CFG.BPE
TMA_O_ITERS_HOST = (CFG.TILE_O * CFG.BPE) // CFG.O_SWZ_BYTES

from cudnn.frost.tile_dsl.barrier import (
    PipelineState,
    MBarrier,
    Producer,
    Scope,
    advance,
    wait,
    wait_on_dependent_grids,
)
from cudnn.frost.tile_dsl.barrier import PipelineState as _PipelineState, wait as _mb_wait
from cudnn.sdpa.fwd.kernels.sm100.split_combine import G_LEAN_SMALL as _FOLD_MAX_SPLITS, lean_fold_quad, lean_fold_stats, _store_half_quad, _fold_sink
from cudnn.frost.tile_dsl.scheduler import (
    Sched,
    scheduler_warp_loop,
    scheduler_warp_loop_persistent,
    read_tile_id_arrive,
    read_clc_payload as _read_clc_payload,
    SCHED_NATURAL,
)
from cudnn.frost.tile_dsl.pointwise import (
    exp2_mixed,
    row_reduction_pair,
    row_max_reduction,
    row_sum_sigma,
    vec_fma_pair,
    vec_fma_vec_pair,
    vec_scale_add_zero,
    vec_scale_pair,
    vec_zero_where_neg_inf,
    vec_mul_vec_pair,
)
from cudnn.frost.tile_dsl import fp_rn
from cudnn.sdpa.fwd.kernels.sm100 import bi_arith
from cudnn.frost.tile_dsl.regtile import RegTile, vec_concat
from cudnn.frost.tile_dsl.mma import mma_ss, mma_ts_step
from cudnn.frost.tile_dsl.tma import (
    tma_load_tile,
    tma_store_tile,
    tma_store_commit,
    tma_store_wait,
    tma_tensormap_acquire,
    st_global_v4,
    st_shared_v2,
    st_shared_v4,
    ld_shared_v2,
    ld_shared_v4,
)
from cudnn.frost.tile_dsl.handles import MmaDesc, SmemTile, GmemTileTma, tma_slice_runtime_desc
from cudnn.frost.tile_dsl.tmem import tmem_alloc, tmem_dealloc
from cudnn.frost.tile_dsl.mask import (
    swa_first_page,
    apply_mask_chunk,
    MASK_NONE,
    MASK_SWA,
)

# Storage dtype + MMA kind dispatch — folded at trace time on CFG.DTYPE_QKV.
if CFG.DTYPE_QKV == 2:
    STORAGE_DTYPE = cutlass.BFloat16
    MMA_KIND = nvvm.Tcgen05MMAKind.F16
elif CFG.DTYPE_QKV == 3:
    STORAGE_DTYPE = cutlass.Float16
    MMA_KIND = nvvm.Tcgen05MMAKind.F16
else:
    raise ValueError(f"decode_d128_f16_sm100: DTYPE_QKV={CFG.DTYPE_QKV} not supported (expected 2=BF16 or 3=FP16)")


# Low-bit K/V (FP8, or NVFP4 = DTYPE_KV_NVFP4): raw TMA slots widened into the half ring by a converter warpgroup.
MIXED_FP8_KV = PARAMS.dtype_kv in (0, 1)
NVFP4_KV = PARAMS.dtype_kv == 4
LOW_BIT_KV = MIXED_FP8_KV or NVFP4_KV
# Values per raw storage byte, and (NVFP4) the E4M3 block scales per key of K and of V.
KV_PACK = 2 if NVFP4_KV else 1
SF_ROW_K = CFG.TILE_K // 16
SF_ROW_V = CFG.TILE_O // 16
# Low-bit K/V's per-tensor V descale (the graph's descale_v): O times o_scale before its one rounding.
O_SCALE = bool(getattr(PARAMS, "o_scale", 0))
# NVFP4 V block scales in the 4-token in-page swizzle (the graph's block_descale_v_layout="token_swizzle_4"; paged only).
V_SF_SWIZZLED = bool(getattr(PARAMS, "v_sf_swizzle", 0))
assert NVFP4_KV and PARAMS.paged_kv or not V_SF_SWIZZLED
assert LOW_BIT_KV or not O_SCALE
# Per-(token, KV head) FP32 K / V scales over FP8 K/V (the graph's per-key descale_k / descale_v): the score of key k is
# mul(s_k, ks_k) before the mask and the max, its PV operand cvt(mul(p_k, vs_k)); l sums the unscaled p_k.
TH_KV = bool(getattr(PARAMS, "kv_scale_th", 0))
assert MIXED_FP8_KV or not TH_KV
assert not (TH_KV and O_SCALE)
# Floats of one tile's per-key scales: the TILE_N K scales, then the TILE_N V scales.
TH_SLOT = 2 * CFG.TILE_N
assert not TH_KV or 32 * CFG.CONVERT_WARPS == CFG.TILE_N
# The converter warpgroup exists exactly for mixed FP8 K/V (config._convert_fields).
assert (CFG.CONVERT_WARPS > 0) == LOW_BIT_KV
# setmaxnreg pool per thread at launch: 168 for twelve warps, 128 for sixteen.
LAUNCH_REGS = (65536 // CFG.THREADS_PER_CTA) // 8 * 8
# Mixed FP8 K/V: each converter lane widens this many 8-element groups per asm block (_mixed_kv strided form).
CVT_CHUNKS = 8
KV_STORAGE_DTYPE = cutlass.Uint8 if NVFP4_KV else (cutlass.Float8E4M3FN if PARAMS.dtype_kv == 0 else cutlass.Float8E5M2) if LOW_BIT_KV else STORAGE_DTYPE
from cudnn.sdpa.fwd.kernels._mixed_kv import convert_fp8_smem_tile, convert_nvfp4_smem_tile
from cutlass.cute.arch.nvvm_wrappers import inline_ptx
from cudnn.frost.tile_dsl.swizzle import swizzle_xor

from cudnn.sdpa.fwd.kernels._common_blackwell import (
    make_split_helpers,
    sdpa_key_mask_tensor,
    sdpa_operand_tensors,
    store_fp32_partial_tile as _store_fp32_partial_tile,
    load_o_chunks_grouped,
    make_classic_bars,
    row_max_for_exp2,
    make_sdpa_helpers,
    _bshd as _bshd_view,
    runtime_scale_log2_magnitude,
    runtime_scale_negate_bit,
    runtime_scale_q_col,
)

if CFG.CTA_MMA != 1 or CFG.TILES_Q != 1:
    # The shared pipeline has no peer CTA and one Q sub-tile.
    raise ValueError("single-Q tile: expected cga1 and TILES_Q=1")

# Ragged Q over paged K/V (see the module docstring): the Q row coordinate is
# this batch's ragged offset (int32 elements / RAGGED_Q_DIV = tokens) over the
# packed [1, T, H, D] view; the partials stay dense and the combine pass owns
# the ragged O/Stats placement, so the split path is mandatory.
RAGGED_Q = bool(getattr(CFG, "RAGGED_Q", 0))
if RAGGED_Q and (CFG.SPLIT_KV < 2 or not CFG.PAGED_KV):
    raise ValueError("decode_d128_f16_sm100: RAGGED_Q rides the split path over paged K/V (split_kv > 1, paged_kv)")

CGA_SIZE = 1
CTA_GROUP_KIND = nvvm.CTAGroup.CTA_1

# Per-CTA buffer element counts + TMA transaction byte counts (cga1: whole tiles).
qBufferElems = CFG.TILE_M * CFG.TILE_K
kBufferElems = CFG.TILE_N * CFG.TILE_K
vBufferElems = CFG.TILE_O * CFG.TILE_N
# Low-bit K/V: K and V each own RAW_STAGES raw slots of this many storage elements (bytes), and under NVFP4 a side slot of
# SF_SLOT_BYTES block scales (key-major, D / 16 per key).
RAW_KV_ELEMS = max(kBufferElems, vBufferElems) // KV_PACK
SF_SLOT_BYTES = CFG.TILE_N * max(SF_ROW_K, SF_ROW_V) if NVFP4_KV else 0
# Raw slots per side: K slot i at i * RAW_KV_ELEMS, V slot i at (RAW_STAGES + i) * RAW_KV_ELEMS; tile t uses slot t % RAW_STAGES.
RAW_STAGES = int(getattr(CFG, "RAW_STAGES", 0))
if LOW_BIT_KV and RAW_STAGES < 1:
    raise ValueError(f"low-bit K/V needs at least one raw slot per side; got RAW_STAGES={RAW_STAGES}")
if NVFP4_KV and (CFG.K_SWZ_BYTES != 128 or CFG.V_SWZ_BYTES != 128):
    raise ValueError("NVFP4 K/V: the packed raw tiles use the 32-byte swizzle under the half ring's 128-byte one")
oBufferElems = CFG.TILE_M * CFG.TILE_O

# Q u O alias: O reuses Q's SMEM slab once BMM1 has consumed Q (the slab is
# sized to the larger; d_qk == d_v here so both are qBufferElems).  TMA-STG
# arrives mb_q_o_alias after O drains; TMA-LDG waits it before reloading Q.
# Under EARLY_Q (below) O never enters the slab and the reload gate is the MMA's
# mb_q_empty instead.
QO_SLAB_ELEMS = max(qBufferElems, oBufferElems)

kTmaTransactionBytes = kBufferElems * CFG.BPE
vTmaTransactionBytes = vBufferElems * CFG.BPE

# Q rows one CTA (== one cluster at cga1) covers: 128.
CGA_TILE_M = CFG.TILES_Q * CFG.TILE_M * CFG.CTA_MMA
DSM_CLUSTER = bool(getattr(PARAMS, "dsm_cluster", False))
DSM_CLUSTER_WIDTHS = (2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16)
# Reused sK_raw layout during DSM epilogue reduction: 128 rows x 132 FP32 columns (33 x float4 = 528 B/row; gcd(33, 8) = 1 ->
# zero shared-memory bank conflicts on both local 1-lane-per-row writes and remote 1-warp-per-row DSM v4 reads), followed by
# 128 FP32 row LSEs. Total = 67,584 + 512 = 68,096 B <= 98,304 B (sK_raw), adding 0 dynamic SMEM bytes.
DSM_ROW_STRIDE = 132
DSM_LSE_BYTE_OFF = CFG.TILE_M * DSM_ROW_STRIDE * 4
THD_PERSISTENT = not DSM_CLUSTER
from cudnn.sdpa.fwd.kernels.thd_helpers import build_thd_meta_o_descs_kernel as _build_thd_meta_o_descs_kernel, TENSOR_MAP_QWORDS, THD_SETUP_THREADS
from cudnn.frost.tile_dsl.thd import THD_LIVE_OFF, exit_if_dead_thd_cluster, thd_port_origin
from cudnn.sdpa.fwd.kernels.thd_origins import (
    origin_tensors,
    origin_tma_slice,
    origin_map_ptr,
    build_thd_origins,
)
from cudnn.sdpa.fwd.kernels._thd_split_host import host_independent_kv as _host_thd_split, compile_host as _compile_thd_split_host

_TENSOR_MAP_QWORDS = TENSOR_MAP_QWORDS

_sdpa_h = make_sdpa_helpers(CFG, lpt_q_tiles_in_cga_units=True, live_first_decode=bool(getattr(PARAMS, "device_split", False)))
# qtrim variant: collapses the KV loop for tiles entirely past the per-batch
# actual Q length (SEQ_Q_LENS_PRESENT; folds to plain bounds otherwise).
_bounds_for_tile = _sdpa_h.bounds_for_tile_qtrim
_resolve_seqlen_kv = _sdpa_h.resolve_seqlen_kv
_resolve_seqlen_q = _sdpa_h.resolve_seqlen_q
_dispatch_decode_initial = _sdpa_h.dispatch_decode_initial
_dispatch_decode_payload = _sdpa_h.dispatch_decode_payload
_thd_tma_offsets = _sdpa_h.thd_tma_offsets

# === PackGQA ===
#
# HEADS_PER_TILE = CFG.PACK_G heads share one token row-group of the Q tile
# (row r <-> token r // PACK_G, head r % PACK_G). A whole group may leave
# unused rows. Partial PackGQA instead packs a divisor of the group that
# divides TILE_M. CFG.QH_PER_KH
# stays the graph's GQA ratio (it drives the bottom-right diagonal).  The
# bounds helpers take HEADS_PER_TILE (the packed group), never QH_PER_KH --
# the same mapping as sm100/d128_f16_multi_q/kernel.py.
HEADS_PER_TILE = CFG.PACK_G if CFG.PACK_GQA else 1
TOKENS_PER_TILE = CFG.TILE_M // HEADS_PER_TILE
PACKED_HEADS_PER_KV = CFG.QH_PER_KH // HEADS_PER_TILE if CFG.PACK_GQA else 1
# A packed group that does not divide TILE_M leaves dead tail rows: the Q box
# fills LIVE_Q_ROWS, the tail is zeroed once, and no per-row store reads it.
LIVE_Q_ROWS = TOKENS_PER_TILE * HEADS_PER_TILE
CGA_TOKENS = CFG.TILES_Q * TOKENS_PER_TILE * CFG.CTA_MMA
# With dead tail rows the THD launch counts units of CGA_TOKENS tokens per packed head (api_dsl._thd_unit_geometry).
THD_UNIT_TOKENS = CGA_TOKENS if LIVE_Q_ROWS < CFG.TILE_M else 0
qTmaTransactionBytes = LIVE_Q_ROWS * CFG.TILE_K * CFG.BPE

# === KV split === (shared mechanics; see d128_f16_multi_q/kernel.py and _common_blackwell)
_split_h = make_split_helpers(
    CFG,
    bounds_for_tile=_bounds_for_tile,
    dispatch_decode_initial=_dispatch_decode_initial,
    dispatch_decode_payload=_dispatch_decode_payload,
)
SPLIT_KV = _split_h.SPLIT_KV
# PARAMS.runtime_split: the split count is a launch argument; SPLIT_KV then only says the split path is on.
RUNTIME_SPLIT = bool(getattr(PARAMS, "runtime_split", False))
DEVICE_SPLIT = bool(getattr(PARAMS, "device_split", False))
_FP32_PARTIALS = SPLIT_KV > 1 and not DSM_CLUSTER
# Early Q release: the Q slab is released by the MMA's last BMM1 of a tile (its commit), not by the O store's return edge (the Q u O alias
# handshake), so the TMA-LDG warp loads the NEXT tile's Q while this tile is still in its tail -- a tile of one or two KV steps (a sliding window,
# a short cache at batch) no longer pays the O drain + alias round trip + Q load latency in series.  It needs O out of the slab: the fp32 split
# partials already go straight from TMEM to the workspace, and the dense / paged half output is stored directly by the correction warps
# (DIRECT_O). Split THD writes FP32 partials directly, so it can release Q after the final BMM1 too; unsplit THD stores O directly on the
# batch-invariant class (each row at its sequence's O origin) and keeps the staged TMA store elsewhere.
# ``PARAMS.early_q`` (the adapter's claim of the measured cc) gates it: a part nobody measured keeps the staged store.
EARLY_Q = bool(PARAMS.early_q) and (not CFG.THD_VARLEN or _FP32_PARTIALS or DSM_CLUSTER or bool(getattr(CFG, "BI", 0))) and (not RAGGED_Q)
DIRECT_O = EARLY_Q and not _FP32_PARTIALS and not DSM_CLUSTER
# Quadrant-cooperative softmax (``PARAMS.decode_quad``, the d64 flavor).  A decode step has at most QUAD_ROWS = 32 live Q rows (S_q x PACK_G), a quarter
# of the tile's 128 TMEM lanes, yet each of the four softmax warps -- one per lane quadrant -- exponentiates all 128 key columns of its 32 lanes, so the
# one warp that owns the live rows is the whole critical path of a step.  Here the TMA-LDG warp loads the live rows into ALL FOUR quadrants (four boxes
# of QUAD_ROWS rows), so every quadrant holds the same S tile; warp w owns the key columns {16w .. 16w+15, 64+16w .. 64+16w+15} of each tile and runs
# its own online softmax over them (its own running max / sum, alpha through the unchanged STATS handshake).  P is written as zeros outside the
# warp's columns, so the unchanged PV MMA leaves each quadrant's O accumulator holding the partial over its own keys, and the correction warps merge
# the four (max, sum, O) partials through SMEM at the end of a unit.  O leaves through that merge, so it needs EARLY_Q.
QUAD = bool(PARAMS.decode_quad)
QUAD_ROWS = 32
QUAD_PIECE = 16  # key columns of one piece; a warp owns two of them, one in each 64-column P chunk
QUAD_O_COLS = 64  # fp32 O columns of a staged row (the d64 tile)
QUAD_STRIDE = 68  # fp32 words of a staged row: the O columns, (max, sum), two pad words; 272 B keeps every v4 access 16 B aligned
if QUAD and not (
    CFG.TILE_K == 64 and CFG.TILE_O == QUAD_O_COLS and CFG.N_BMM2_CHUNKS == 2 and CFG.TILES_Q == 1 and EARLY_Q and QUAD_ROWS % HEADS_PER_TILE == 0
):
    raise ValueError("decode_quad: the d64 tile with two P chunks, early Q and a packed group that divides 32 rows")
# exp2 split MUFU / FMA (``_E2E_*``), the d128 prefill kernel's pattern (sm100/d128_f16_multi_q/kernel.py): of every _E2E_FREQ P columns the LAST _E2E_RES are
# evaluated on the FMA pipe (``exp2_emul_pair``), the rest on MUFU.EX2.  On cc 10.0 the d64 tile's one softmax warpgroup is MUFU-bound at a long KV (16
# EX2 per clk per SM, and the 128 rows of a tile exponentiate whether live or not), so the FMA pipe takes a quarter of every row's columns.  Gate:
# ``PARAMS.exp2_fma_split`` supplies the measured cc gate. This tile enables it for d64 decode and the measured d128 THD FP32-partial form;
# d192 THD remains all-MUFU because the split mix did not show a consistent benefit. Do not enable it on a sliding-window build (its units are one or two KV tiles: a latency chain the polynomial's dependent FMAs lengthen, with no MUFU-bound loop to relieve);
# off, both exp2 sites trace the plain MUFU spelling and the module is IR-identical to the unsplit kernel.  The quadrant softmax (QUAD) leaves it off:
# a warp exponentiates a quarter of the columns, so the MUFU pipe is no longer the bound.
_E2E_FREQ = 16
_E2E_RES = 4
_E2E_CHUNK = 64  # tcgen05_ld width of one softmax chunk (see _softmax_kv_body CHUNK)
_E2E_ENABLED = (
    bool(PARAMS.exp2_fma_split)
    and (bool(PARAMS.decode_tile) or (CFG.THD_VARLEN and (_FP32_PARTIALS or DSM_CLUSTER) and CFG.TILE_K == 128 and CFG.TILE_O == 128))
    and (CFG.MASK_FLAGS & MASK_SWA) == 0
    and not QUAD
)
# The batch-invariant class (batch_invariant.py): absolute chunks of BI_CT tiles, each folded from the init state; the
# correction warps merge finished chunks into a register accumulator (_bi_merge). The exp2 form is the class's, the same in
# every rendering (masked or interior tile, window or not, cc 10.0 or 10.3).
BI = bool(getattr(CFG, "BI", 0))
# 0 is the prefill-optimized class: one chunk over every key tile, so no tile index ever starts another.
BI_CT = int(getattr(CFG, "BI_CHUNK_TILES", 0)) or (1 << 30)
if BI:
    _E2E_ENABLED = bool(CFG.BI_E2E)
# The class's quadrant placement (BI and QUAD, batch_invariant_quad.py): the live rows sit in all four lane quadrants as
# under QUAD, but warp w exponentiates the 32-key block w of every row's tile and the warps exchange the block maxima and
# sigma block sums through SMEM, so each row gets the class's own max, tile step, p, sigma tree and PV fold, bit for bit.
# Warp 0 gathers P into its lanes; the PV MMA, the correction warps and the stores run the row form on lane quadrant 0.
# QUAD_MERGE is the non-BI quadrant softmax (its own key partitions, merged at the unit's end).
BI_QUAD = BI and QUAD
QUAD_MERGE = QUAD and not BI
BI_QUAD_BLOCK = 32  # keys of one sigma block: warp w owns keys [32w, 32w + 32) of each 128-key tile
BI_QUAD_WORDS = BI_QUAD_BLOCK // 2  # one block's P in 32-bit words (two half values per word)
BI_QUAD_BAR_MAX = 4  # named barriers of the four softmax warps: after the block maxima, after the block sums and P
BI_QUAD_BAR_SUM = 5
if BI_QUAD and not (CFG.TILE_N == 4 * BI_QUAD_BLOCK and CFG.N_BMM2_CHUNKS == 2 and not _E2E_ENABLED):
    raise ValueError("the batch-invariant quadrant placement is the 128-key tile with two 64-key P chunks and MUFU exp2")
# Stats columns past STATS_OFF the class publishes: the chunk's (or row's) l and lazy max m.
BI_L_COL = 1
BI_M_COL = 2
# The class's per-row key mask (graph input ``key_mask``): every walked tile takes the masked body and ANDs the row's
# keep words into the band; the walk itself stays the causal / padding bound, so a row's tile set never depends on mask data.
KEY_MASK = bool(getattr(CFG, "KEY_MASK", 0))
# compile(has_device_scale=True) takes a device attn_scale of any sign (the adapter reads this flag).
DEVICE_SCALE_SIGN = True
if KEY_MASK and not BI:
    raise ValueError("key_mask is served by the batch-invariant class only")


def _e2e_pairs(chunk: int) -> frozenset:
    """Pair indices (pair p = columns 2p, 2p+1 of the chunk) that ``exp2_mixed`` emulates."""
    return frozenset(p for p in range(_E2E_CHUNK // 2) if ((chunk * _E2E_CHUNK + 2 * p) % _E2E_FREQ) >= (_E2E_FREQ - _E2E_RES))


_E2E_PAIRS = tuple(_e2e_pairs(c) if _E2E_ENABLED else frozenset() for c in range(CFG.N_BMM2_CHUNKS))
MAY_BE_EMPTY = _split_h.MAY_BE_EMPTY
_decode_initial_split = _split_h.decode_initial_split
_decode_payload_split = _split_h.decode_payload_split
_bounds_for_tile_split = _split_h.bounds_for_tile_split
_nomask_range_split = _split_h.nomask_range_split
_partial_batch = _split_h.partial_batch

# === Paged KV ===
#
# At cga1 a K tile is the full TILE_N rows (no pair to split it with) and so is
# V; each is loaded as a stack of ``KV_BOXES`` row boxes of ``KV_BOX_ROWS`` rows so
# that no box straddles a page (page_size | 128 or 128 | page_size, validated).
PAGED_KV = bool(CFG.PAGED_KV)
PAGE_SIZE = CFG.PAGE_SIZE if PAGED_KV else 0
KV_BOX_ROWS = min(PAGE_SIZE, CFG.TILE_N) if PAGED_KV else CFG.TILE_N
KV_BOXES = CFG.TILE_N // KV_BOX_ROWS
# Pages below 8 keys: the TMA-LDG warp's 32 lanes gather each K / V tile with 16 B cp.async (one box per page is too many
# serial issues). A key row is TMA_GATHER_GRANS granules (16 at D128, 8 at D64): lane l copies granule l % GRANS of keys
# l // GRANS, + 32 / GRANS, ...; the MMA warp fences the async proxy after the wait.
TMA_GATHER = (
    PAGED_KV
    and PAGE_SIZE < 8
    and not LOW_BIT_KV
    and CFG.TILE_N == 128
    and CFG.TILE_K == CFG.TILE_O
    and CFG.TILE_K in (64, 128)
    and CFG.BPE == 2
    and CFG.K_SWZ_BYTES == 128
    and CFG.V_SWZ_BYTES == 128
)
# Low-bit K/V over pages below 8 keys: the TMA-LDG warp's lanes copy each raw tile with 16 B cp.async in the layout the
# raw row boxes write (64-element subtiles of TILE_N keys; RAW_SUB_BYTES-byte rows under that width's swizzle), hooked to
# the raw slot's barrier like the side-scale copies. The converters read the slot with plain loads, so no proxy fence.
RAW_GATHER = PAGED_KV and PAGE_SIZE < 8 and LOW_BIT_KV and CFG.TILE_N == 128 and CFG.TILE_K == CFG.TILE_O and CFG.TILE_K in (64, 128)
if PAGED_KV and PAGE_SIZE < 8 and not (TMA_GATHER or RAW_GATHER):
    raise ValueError(f"d128 single-Q: pages of {PAGE_SIZE} keys are gathered on the D64 / half D128 tile only")
TMA_GATHER_GRANS = CFG.TILE_K * CFG.BPE // 16
TMA_GATHER_KEY_STEP = 32 // TMA_GATHER_GRANS
TMA_GATHER_KEYS_PER_LANE = CFG.TILE_N // TMA_GATHER_KEY_STEP
TMA_GATHER_SLOTS = CFG.TILE_N // max(PAGE_SIZE, 1)
TMA_GATHER_SLOT_REGS = max(TMA_GATHER_SLOTS // 32, 1)
RAW_SUB_BYTES = 64 // KV_PACK
RAW_SUB_GRANS = RAW_SUB_BYTES // 16
RAW_GATHER_GRANS = CFG.TILE_K // KV_PACK // 16
RAW_GATHER_KEY_STEP = 32 // RAW_GATHER_GRANS
RAW_GATHER_KEYS_PER_LANE = CFG.TILE_N // RAW_GATHER_KEY_STEP


@dataclass(frozen=True)
class KernelTmemLayout:
    """Column offsets for the single-sub-tile, two-S-slot decode pipeline.

    S slot ``s`` (s in 0..S_STAGES-1) is the 128 columns at ``s * S_SLOT_COLS``;
    fp16/bf16 P packs 2 probs per fp32 cell, so P (64 cols) aliases each slot's
    tail at ``+P_IN_SLOT_OFF`` exactly as the prefill layout does.  KV tile i
    uses slot i % 2 (all three roles walk the same 2-stage PipelineState), so
    BMM1(i+1) can be issued into the free slot while softmax still reads S(i).
    O accumulates at O0_OFF.  The per-iteration alpha and the per-tile
    (total_max, total_sum) stats live at STATS_OFF, a column no MMA writes --
    the prefill's head-of-S-slot placement would alias the alternating slots.
    """

    TOTAL_COLS: int = 512
    S_STAGES: int = 2
    S_SLOT_COLS: int = 128
    P_IN_SLOT_OFF: int = 64
    O0_OFF: int = 256
    STATS_OFF: int = 384


LAYOUT = KernelTmemLayout()


# Only the common dense CLC path has a single scheduler publisher.
# THD/predecode retains local schedulers and broadcast credits.
if not CFG.THD_VARLEN:
    from cudnn.frost.tile_dsl.scheduler import read_tile_id_arrive_on_leader as read_tile_id_arrive


@cute.jit
def read_clc_payload(sched, base_word):
    return _read_clc_payload(sched, base_word, warp_broadcast=bool(CFG.THD_VARLEN))


# === Kernel ===


# The device-chosen THD split count (PARAMS.runtime_split, n_splits 0): the wave-count rule over the live lengths the setup
# launch published -- live units (the unscaled total) and the longest KV -- capped by DEVICE_SPLIT_MAX
# and by the partial reservation at the launch's slab pitch, with a floor of 2 (a split plan never runs a single partial when two fit).
# PARAMS.device_split_model 1 (cc 10.0) prices each candidate of DEVICE_SPLIT_MODEL1_SPLITS instead (_device_split_count).
from cudnn.sdpa.fwd.device_split import DEVICE_SPLIT_LAYOUT_MAX, DEVICE_SPLIT_MAX, DEVICE_SPLIT_MAX_CC100

DEVICE_SPLIT_MODEL = int(getattr(PARAMS, "device_split_model", 0))
DEVICE_SPLIT_MODEL1_SPLITS = (2, 3, 4, 6, 8, 12, 16, DEVICE_SPLIT_MAX_CC100)
# Model 1 prices in fifths of a KV tile: a CTA pays DEVICE_SPLIT_MODEL1_CTA fifths beyond its chunk, and every partial costs
# the combine one fifth.
DEVICE_SPLIT_MODEL1_CTA = 15


@cute.jit
def _partial_extent(n_splits):
    extent = n_splits
    if n_splits <= cutlass.Int32(0):
        extent = cutlass.Int32(DEVICE_SPLIT_LAYOUT_MAX)
    return extent


@cute.jit
def _device_split_count(meta_t, n_batch, sm_count, split_rows, split_pitch):
    meta = cutlass.make_array_view(meta_t)
    lane = cute.arch.thread_idx()[0] % cutlass.Int32(32)
    units = cute.math.max(cutlass.Int32(meta[THD_LIVE_OFF(n_batch)]), cutlass.Int32(1))
    max_kv = cutlass.Int32(0)
    for b in cutlass.range(lane, n_batch, 32, unroll=1):
        max_kv = cute.math.max(max_kv, cutlass.Int32(meta[b]))
    for i in cutlass.range_constexpr(5):
        max_kv = cute.math.max(max_kv, cute.arch.shuffle_sync_bfly(max_kv, 1 << i))
    sms = cute.math.max(sm_count, cutlass.Int32(1))
    kv_tiles = (max_kv + cutlass.Int32(CFG.TILE_N - 1)) // cutlass.Int32(CFG.TILE_N)
    # Partial slabs are split_pitch tokens per split (the bound Q rows, which can exceed the live total), and the partial
    # Stats are head-major with that pitch, so count x pitch must fit the split_rows reservation.
    ws_cap = split_rows // cute.math.max(split_pitch, cutlass.Int32(1))
    count = cutlass.Int32(1)
    if ws_cap >= cutlass.Int32(2):
        count = cutlass.Int32(2)
    if cutlass.const_expr(DEVICE_SPLIT_MODEL == 1):
        # waves x (chunk tiles + per-CTA cost) + per-partial combine, in fifths of a KV tile; lane i prices candidate i, every lane on
        # one path (the rule runs at every CTA's start). Each partition keeps at least two KV tiles. The price saturates far past any
        # launch this serves; the low six bits carry the count, so the warp minimum decodes without a lookup.
        c = cutlass.Int32(DEVICE_SPLIT_MODEL1_SPLITS[0])
        for i in cutlass.range_constexpr(1, len(DEVICE_SPLIT_MODEL1_SPLITS)):
            if lane == cutlass.Int32(i):
                c = cutlass.Int32(DEVICE_SPLIT_MODEL1_SPLITS[i])
        waves = cute.math.min((units * c + sms - cutlass.Int32(1)) // sms, cutlass.Int32(1 << 11))
        chunk = cute.math.min(cutlass.Int32(5) * ((kv_tiles + c - cutlass.Int32(1)) // c) + cutlass.Int32(DEVICE_SPLIT_MODEL1_CTA), cutlass.Int32(1 << 13))
        none1 = cutlass.Int32(0x7FFFFFFF)
        priced = none1
        if (lane < cutlass.Int32(len(DEVICE_SPLIT_MODEL1_SPLITS))) & (c <= ws_cap) & (kv_tiles // c >= cutlass.Int32(2)):
            priced = (waves * chunk + c) * cutlass.Int32(64) + c
        for i in cutlass.range_constexpr(5):
            priced = cute.math.min(priced, cute.arch.shuffle_sync_bfly(priced, 1 << i))
        if priced != none1:
            count = priced % cutlass.Int32(64)
    else:
        cap = cute.math.min(cute.math.min(cutlass.Int32(DEVICE_SPLIT_MAX), kv_tiles // cutlass.Int32(4)), ws_cap)
        # One candidate count per lane; the warp minimum of (work, count) is the serial search's first minimum.
        s = lane + cutlass.Int32(2)
        work = ((units * s + sms - cutlass.Int32(1)) // sms) * ((kv_tiles + s - cutlass.Int32(1)) // s)
        none = cutlass.Int32(0x7FFFFFFF)
        one_wave, three_waves = none, none
        if s <= cute.math.min(cap, sms // units):
            one_wave = work * cutlass.Int32(32) + s
        if s <= cute.math.min(cap, cutlass.Int32(3) * sms // units):
            three_waves = work * cutlass.Int32(32) + s
        for i in cutlass.range_constexpr(5):
            one_wave = cute.math.min(one_wave, cute.arch.shuffle_sync_bfly(one_wave, 1 << i))
            three_waves = cute.math.min(three_waves, cute.arch.shuffle_sync_bfly(three_waves, 1 << i))
        best = cutlass.Int32(0)
        if one_wave != none:
            best = one_wave % cutlass.Int32(32)
        elif (max_kv >= cutlass.Int32(4096)) & (three_waves != none):
            # Caches of 4K keys or more take three waves when no split fits one.
            best = three_waves % cutlass.Int32(32)
        if best > cutlass.Int32(1):
            # Long caches (and GQA16) refuse a split whose waves outnumber its partitions.
            if (max_kv > cutlass.Int32(16384)) | cutlass.Boolean(CFG.QH_PER_KH == 16):
                if (units * best + sms - cutlass.Int32(1)) // sms > best:
                    best = cutlass.Int32(0)
        if best > cutlass.Int32(1):
            count = best
    return count


@cute.kernel
def _kernel(
    tma_q_desc: cutlass.GridConstant[tmap.TensorMap],
    tma_k_desc: cutlass.GridConstant[tmap.TensorMap],
    tma_v_desc: cutlass.GridConstant[tmap.TensorMap],
    tma_o_desc: cutlass.GridConstant[tmap.TensorMap],
    lse_tensor: Optional[cute.Tensor],
    sinks_tensor: cute.Tensor,
    seq_kv_lens_tensor: cute.Tensor,
    o_desc_words: cute.Tensor,
    seqlen_q: cutlass.Int32,
    seqlen_kv: cutlass.Int32,
    n_q_supers: cutlass.Int32,
    n_qh: cutlass.Int32,
    n_batch: cutlass.Int32,
    qh_per_kh: cutlass.Int32,
    scale_softmax_log2: cutlass.Float32,
    # Dense padded-Q trim: separate (B,)-int32 per-batch Q lengths (cuDNN
    # SEQLEN_Q / FA seqused_q style); reads fold out unless CFG.SEQ_Q_LENS_PRESENT.
    seq_q_lens_addr: cutlass.Int64 = 0,
    o_partial_f32: Optional[cute.Tensor] = None,
    # Paged KV: [B, max_pages] int32 page ids per batch, one table for K and
    # one for V. None (folded out of the ABI) unless CFG.PAGED_KV.
    block_table_tensor: Optional[cute.Tensor] = None,
    block_table_v_tensor: Optional[cute.Tensor] = None,
    # Ragged Q (CFG.RAGGED_Q): (B+1,) Q ragged offsets in elements (int32, or
    # int64 under ragged_q_i64) and the elements-per-token divisor
    # (H_q * D / multiplier); reads fold out unless the flag is set.
    ragged_q_addr: cutlass.Int64 = 0,
    ragged_q_div: cutlass.Int64 = 1,
    # Paged KV: HND pool (row stride below head stride) -> descriptor dims
    # (D, row, H_kv, page); derived by _host from the bound strides.
    paged_hnd: cutlass.Constexpr[bool] = False,
    ragged_q_i64: cutlass.Constexpr[bool] = False,
    # The final O under DIRECT_O (None-specialized otherwise): the correction warps store the half output straight from TMEM.
    o_direct: Optional[cute.Tensor] = None,
    thd_origins: Optional[cute.Tensor] = None,
    o_scale: Optional[cutlass.Float32] = None,
    # The origins row of O under THD_VARLEN with origins (-1: O is bound without offsets and sits at the compact Q prefix).
    thd_o_row: cutlass.Constexpr[int] = 3,
    # NVFP4 K/V: the E4M3 block scales, K's / V's view with D -> D / 16 (None-specialized otherwise).
    sf_k_tensor: Optional[cute.Tensor] = None,
    sf_v_tensor: Optional[cute.Tensor] = None,
    # KEY_MASK only: the (B, S_q, words) keep-bit view of the graph's key_mask.
    key_mask: Optional[cute.Tensor] = None,
    k_pool: Optional[cute.Tensor] = None,
    v_pool: Optional[cute.Tensor] = None,
    n_splits: cutlass.Int32 = 1,
    # A device-chosen count (n_splits 0): the partial token budget, the SM count, and the word the combine reads it from.
    split_rows: cutlass.Int32 = 0,
    split_sm_count: cutlass.Int32 = 0,
    split_pitch: cutlass.Int32 = 0,
    split_count: Optional[cute.Tensor] = None,
    use_pdl: cutlass.Constexpr[bool] = False,
    # In-launch reduction (compile(cluster_combine=True)): the caller's final O [B, S_q, H_q, d_v] and Stats [B, H_q, S_q]; the partial
    # slabs stay on o_partial_f32 / lse_tensor.  None (None-specialized) is the two-launch form, whose traced code is unchanged.
    final_o_tensor: Optional[cute.Tensor] = None,
    final_lse_tensor: Optional[cute.Tensor] = None,
    v_paged_hnd: cutlass.Constexpr[bool] = False,
    # compile(has_device_scale=True): the graph's FP32 attn_scale, multiplied into scale_softmax_log2 (log2(e) from the host).
    attn_scale_tensor: Optional[cute.Tensor] = None,
) -> None:
    rt_splits = n_splits if RUNTIME_SPLIT else None
    splits_val = rt_splits if cutlass.const_expr(RUNTIME_SPLIT) else cutlass.Int32(SPLIT_KV)
    if cutlass.const_expr(use_pdl):
        # Programmatic dependent launch: every global access of every role is below this wait (the THD dead-cluster exit
        # reads lengths a setup launch writes). No explicit release: dependents start when this grid exits, since an
        # early release in a long persistent primary parks the dependent's CTAs on SMs this grid still needs.
        wait_on_dependent_grids()
    if cutlass.const_expr(PARAMS.thd_batch_one):
        # Fold the generic batch scan and split-index quotient/remainder.
        # Only the declared batch capacity is fixed; Q/KV lengths stay live.
        n_batch = cutlass.Int32(1)
    qk_negate_bit = None
    q_col = None
    if cutlass.const_expr(attn_scale_tensor is not None):
        # Any sign: a negative scale negates BMM1 and runs at |scale|; zero loads a zero Q tile and runs at log2(e).
        signed_scale_log2 = scale_softmax_log2 * cutlass.Float32(cutlass.make_array_view(attn_scale_tensor)[0])
        qk_negate_bit = runtime_scale_negate_bit(signed_scale_log2)
        q_col = runtime_scale_q_col(signed_scale_log2)
        scale_softmax_log2 = runtime_scale_log2_magnitude(signed_scale_log2)
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    tidx, _, _ = cute.arch.thread_idx()

    bidx = cute.arch.block_idx()[0]
    bidy = cute.arch.block_idx()[1]
    bidz = cute.arch.block_idx()[2]
    if cutlass.const_expr(final_o_tensor is not None or (DSM_CLUSTER and not CFG.THD_VARLEN)):
        # One unit's chunks are one thread-block cluster, so the launch puts the split on the fast index of z (batch * splits + split);
        # the decoders read the split-major order (batch + split * B).
        bidz = (bidz % splits_val) * n_batch + bidz // splits_val

    if cutlass.const_expr(DEVICE_SPLIT):
        if n_splits <= cutlass.Int32(0):
            # Every CTA derives the same count from the setup's published live lengths.
            # Warp-uniform, like the n_splits parameter it replaces: the split decode in every role stays off the vector datapath.
            rt_splits = cute.arch.make_warp_uniform(_device_split_count(seq_kv_lens_tensor, n_batch, split_sm_count, split_rows, split_pitch))
            if (bidx == cutlass.Int32(0)) & (tidx == cutlass.Int32(0)):
                cutlass.make_array_view(split_count)[0] = rt_splits.to(cutlass.Float32)

    if cutlass.const_expr(CFG.THD_VARLEN and (SPLIT_KV > 1 or thd_origins is not None)):
        # Physical maps have no initialized sentinel for dead initial units.
        # The split decoder folds its composite batch modulo n_batch. Reject
        # dead initial units before that fold could turn the sentinel into a
        # real sequence and an out-of-range partial split.
        exit_if_dead_thd_cluster(seq_kv_lens_tensor, n_batch, CFG.CGA_M, splits_val if cutlass.const_expr(DSM_CLUSTER) else rt_splits)

    # SMEM in Q u O / K / V order — Tcgen05SmemDesc.build truncates start_address
    # past ~256 KiB so this order keeps the MMA operands in low SMEM.
    sQ_raw = cutlass.Array(STORAGE_DTYPE, CFG.TILES_Q * QO_SLAB_ELEMS, alignment=1024, space=cutlass.AddressSpace.smem)
    sO_raw = sQ_raw
    sK_raw = cutlass.Array(STORAGE_DTYPE, CFG.STAGES_KV * kBufferElems, alignment=1024, space=cutlass.AddressSpace.smem)
    sV_raw = cutlass.Array(STORAGE_DTYPE, CFG.STAGES_KV * vBufferElems, alignment=1024, space=cutlass.AddressSpace.smem)
    # Packed plans exchange per-KV alpha through the existing stat_full/empty
    # handshake. Unpacked plans retain their TMEM exchange and shared footprint.
    sAlpha = None
    if cutlass.const_expr(CFG.PACK_GQA):
        sAlpha = cutlass.Array(cutlass.Float32, CFG.SOFTMAX_LANES, alignment=128, space=cutlass.AddressSpace.smem)
    # Quadrant softmax: the correction warps' (max, sum, O) merge staging -- two buffers (one per unit parity) of four warps x 32 rows.
    sMerge = None
    if cutlass.const_expr(QUAD_MERGE):
        sMerge = cutlass.Array(cutlass.Float32, 2 * 4 * QUAD_ROWS * QUAD_STRIDE, alignment=128, space=cutlass.AddressSpace.smem)
    # The batch-invariant quadrant placement's exchange: four block maxima and four block sums per row, then warps 1-3's P blocks.
    sBiX = None
    if cutlass.const_expr(BI_QUAD):
        sBiX = cutlass.Array(cutlass.Float32, 8 * QUAD_ROWS + 3 * QUAD_ROWS * BI_QUAD_WORDS, alignment=128, space=cutlass.AddressSpace.smem)

    sQ = SmemTile(
        base=sQ_raw,
        elems_per_stage=qBufferElems,
        stages=CFG.TILES_Q,
        leading_byte_offset=LEADING_BYTE_OFFSET_QK,
        stride_byte_offset=STRIDE_BYTE_OFFSET_QK,
        layout=SMEM_LAYOUT_QKO,
        tma_loads_per_tile=TMA_QK_ITERS,
        tma_granu_elems=TMA_QK_GRANU_ELEMS,
        tma_subtile_stride_elems=CFG.TILE_M * TMA_QK_GRANU_ELEMS,
    )
    sK = SmemTile(
        base=sK_raw,
        elems_per_stage=kBufferElems,
        stages=CFG.STAGES_KV,
        leading_byte_offset=LEADING_BYTE_OFFSET_QK,
        stride_byte_offset=STRIDE_BYTE_OFFSET_QK,
        layout=SMEM_LAYOUT_QKO,
        tma_loads_per_tile=TMA_QK_ITERS,
        tma_granu_elems=TMA_QK_GRANU_ELEMS,
        tma_subtile_stride_elems=CFG.TILE_N * TMA_QK_GRANU_ELEMS,
    )
    sV = SmemTile(
        base=sV_raw,
        elems_per_stage=vBufferElems,
        stages=CFG.STAGES_KV,
        leading_byte_offset=LEADING_BYTE_OFFSET_PV,
        stride_byte_offset=STRIDE_BYTE_OFFSET_PV,
        layout=SMEM_LAYOUT_V,
        tma_loads_per_tile=TMA_VO_ITERS,
        tma_granu_elems=TMA_VO_GRANU_ELEMS,
        tma_subtile_stride_elems=CFG.TILE_N * TMA_VO_GRANU_ELEMS,
    )
    sO = SmemTile(
        base=sO_raw,
        elems_per_stage=QO_SLAB_ELEMS,
        stages=CFG.TILES_Q,
        leading_byte_offset=0,
        stride_byte_offset=0,
        layout=SMEM_LAYOUT_QKO,
        tma_loads_per_tile=TMA_O_ITERS_HOST,
        tma_granu_elems=TMA_O_GRANU_ELEMS_HOST,
        tma_subtile_stride_elems=CFG.TILE_M * TMA_O_GRANU_ELEMS_HOST,
    )

    bars = make_classic_bars(CFG, s_stages=LAYOUT.S_STAGES)
    sKV_copy = (
        cutlass.Array(KV_STORAGE_DTYPE, 2 * RAW_STAGES * RAW_KV_ELEMS, alignment=1024, space=cutlass.AddressSpace.smem)
        if cutlass.const_expr(LOW_BIT_KV)
        else None
    )
    mb_kv_copy = (
        MBarrier(
            cutlass.Array(cutlass.Int64, 2 * RAW_STAGES, alignment=16, space=cutlass.AddressSpace.smem),
            stages=2 * RAW_STAGES,
            init_count=1,
            producer=Producer.TMA_LOAD,
        )
        if cutlass.const_expr(LOW_BIT_KV)
        else None
    )
    # Raw slot s (K slots 0 .. RAW_STAGES - 1, then the V slots) is free again once every converter thread has read it.
    mb_raw_empty = (
        MBarrier(
            cutlass.Array(cutlass.Int64, 2 * RAW_STAGES, alignment=16, space=cutlass.AddressSpace.smem),
            stages=2 * RAW_STAGES,
            init_count=32 * CFG.CONVERT_WARPS,
        )
        if cutlass.const_expr(LOW_BIT_KV)
        else None
    )
    # Per raw K slot: 1 while it carries tiles; the load warp writes 0 into the next slot and arrives without bytes to
    # stop the converters, which reach that slot only after every tile before it.
    raw_cmd = cutlass.Array(cutlass.Int32, RAW_STAGES, alignment=16, space=cutlass.AddressSpace.smem) if cutlass.const_expr(LOW_BIT_KV) else None
    sSF = cutlass.Array(cutlass.Uint8, 2 * RAW_STAGES * SF_SLOT_BYTES, alignment=16, space=cutlass.AddressSpace.smem) if cutlass.const_expr(NVFP4_KV) else None
    # Per-key scales (TH_KV): slots 0 .. RAW_STAGES - 1 are the load warp's staging areas (one per raw K slot, read before
    # that slot is released), the next S_STAGES the ring the converter fills for the softmax warps, indexed by the S slot
    # cursor (one tile per S slot, same order). NVFP4's sSF holds one block-scale slot per raw slot, K slots first.
    th = None
    if cutlass.const_expr(TH_KV):
        th = (
            cutlass.Array(cutlass.Float32, (RAW_STAGES + LAYOUT.S_STAGES) * TH_SLOT, alignment=16, space=cutlass.AddressSpace.smem),
            MBarrier(
                cutlass.Array(cutlass.Int64, LAYOUT.S_STAGES, alignment=16, space=cutlass.AddressSpace.smem),
                stages=LAYOUT.S_STAGES,
                init_count=32 * CFG.CONVERT_WARPS,
            ),
            MBarrier(
                cutlass.Array(cutlass.Int64, LAYOUT.S_STAGES, alignment=16, space=cutlass.AddressSpace.smem),
                stages=LAYOUT.S_STAGES,
                init_count=32 * CFG.SOFTMAX_WG_WARPS,
            ),
        )
    if cutlass.const_expr(LOW_BIT_KV):
        bars = bars._replace(
            mb_k_full=replace(bars.mb_k_full, init_count=32 * CFG.CONVERT_WARPS, producer=Producer.LEADER_RELEASE, scope=Scope.LEADER),
            mb_v_full=replace(bars.mb_v_full, init_count=32 * CFG.CONVERT_WARPS, producer=Producer.LEADER_RELEASE, scope=Scope.LEADER),
        )

    if cutlass.const_expr(TMA_GATHER):
        bars = bars._replace(
            mb_k_full=replace(bars.mb_k_full, init_count=32, producer=Producer.LEADER_RELEASE, scope=Scope.LEADER),
            mb_v_full=replace(bars.mb_v_full, init_count=32, producer=Producer.LEADER_RELEASE, scope=Scope.LEADER),
        )

    tmem_ptr_i32 = cutlass.Array(cutlass.Int32, 1, alignment=16, space=cutlass.AddressSpace.smem)

    # tile_id_smem stride 8 Int32/stage (32 B) = 16 B try_cancel payload + 16 B padding.
    sched = Sched(
        **{
            "mb_scheduler": cutlass.Array(cutlass.Int64, CFG.SCHEDULER_STAGES, alignment=16, space=cutlass.AddressSpace.smem),
            "mb_read_tile_id": cutlass.Array(cutlass.Int64, CFG.SCHEDULER_STAGES, alignment=16, space=cutlass.AddressSpace.smem),
            "tile_id_smem": cutlass.Array(cutlass.Int32, CFG.SCHEDULER_STAGES * 8, alignment=16, space=cutlass.AddressSpace.smem),
            "bidx_init": bidx,
            "bidy_init": bidy,
            "bidz_init": bidz,
        }
    )

    # 4 softmax + 4 corr + MMA + TMALDG + TMASTG warps arrive per tile (cga1).
    READ_TILE_ARRIVERS_TOTAL = CFG.READ_TILE_ARRIVERS

    if warp_idx == 0:
        if nvvm.elect_sync():
            bars.mb_q_full[0].init()
            bars.mb_q_empty[0].init()
            bars.mb_bmm2_done[0].init()
            bars.mb_stat_full[0].init()
            bars.mb_stat_empty[0].init()
            bars.mb_stats_read[0].init()
            bars.mb_o_full[0].init()
            # Early Q: the correction warps release the TMEM accumulators themselves (their lanes arrive after the last TMEM read of a tile),
            # where the staged path has the TMA-STG warp arrive after the O store drained.
            if cutlass.const_expr(EARLY_Q):
                bars.mb_o_empty[0].init(override_count=CFG.CORR_LANES)
            else:
                bars.mb_o_empty[0].init()
            bars.mb_q_o_alias[0].init()
            bars.mb_qo_slab_free[0].init()
            for ss in cutlass.range_constexpr(LAYOUT.S_STAGES):
                bars.mb_bmm1_done[ss].init()
                for c in cutlass.range_constexpr(CFG.N_BMM2_CHUNKS):
                    bars.mb_bmm2_ready[ss * CFG.N_BMM2_CHUNKS + c].init()
            for ks in cutlass.range_constexpr(CFG.STAGES_KV):
                bars.mb_k_full[ks].init()
                bars.mb_k_empty[ks].init()
                bars.mb_v_full[ks].init()
                bars.mb_v_empty[ks].init()
            for s in range(CFG.SCHEDULER_STAGES):
                nvvm.mbarrier_init(sched.mb_scheduler.subview(s), CFG.ONE_LANE)
                nvvm.mbarrier_init(sched.mb_read_tile_id.subview(s), READ_TILE_ARRIVERS_TOTAL)
            if cutlass.const_expr(LOW_BIT_KV):
                for rs in cutlass.range_constexpr(2 * RAW_STAGES):
                    mb_kv_copy[rs].init()
                    mb_raw_empty[rs].init()
                for rs in cutlass.range_constexpr(RAW_STAGES):
                    raw_cmd[rs] = cutlass.Int32(1)
            if cutlass.const_expr(TH_KV):
                for ss in cutlass.range_constexpr(LAYOUT.S_STAGES):
                    th[1][ss].init()
                    th[2][ss].init()
            bars.mb_tmem_dealloc.init()
            bars.mb_empty_mainloop.init()

    if cutlass.const_expr(LIVE_Q_ROWS < CFG.TILE_M):
        zero4 = cutlass.Vector.from_elements(tuple(cutlass.Int32(0) for _ in range(4)), cutlass.Int32)
        _tail_chunks = (CFG.TILE_M - LIVE_Q_ROWS) * (TMA_QK_GRANU_ELEMS * CFG.BPE // 16)
        _n_chunks = CFG.TILES_Q * TMA_QK_ITERS * _tail_chunks
        for it in cutlass.range_constexpr((_n_chunks + CFG.THREADS_PER_CTA - 1) // CFG.THREADS_PER_CTA):
            chunk = cutlass.Int32(it * CFG.THREADS_PER_CTA) + tidx
            if chunk < cutlass.Int32(_n_chunks):
                sub = chunk // cutlass.Int32(_tail_chunks)
                within = chunk % cutlass.Int32(_tail_chunks)
                elem_off = (
                    (sub // cutlass.Int32(TMA_QK_ITERS)) * cutlass.Int32(QO_SLAB_ELEMS)
                    + (sub % cutlass.Int32(TMA_QK_ITERS)) * cutlass.Int32(CFG.TILE_M * TMA_QK_GRANU_ELEMS)
                    + cutlass.Int32(LIVE_Q_ROWS * TMA_QK_GRANU_ELEMS)
                    + within * cutlass.Int32(16 // CFG.BPE)
                )
                Pointer(sQ_raw.subview(elem_off).data_ptr(), dtype=cutlass.Int32).store(zero4, alignment=16)
        nvvm.fence_proxy("async.shared", space="cta")

    nvvm.fence_mbarrier_init()
    nvvm.barrier_cta_sync()

    # cga1: no peer.  The shared helpers take these as values; all fold to "self".
    cta_in_pair = cutlass.Int32(0)
    leader_cta_id = cutlass.Int32(0)
    mcast_mask = cutlass.Int32(0)
    tma_mcast_mask = cutlass.Int16(0)

    # === Per-warp role dispatch ===
    # Service roles form one warpgroup and must release at one common
    # instruction before branching into MMA, load, store and scheduler.
    if warp_idx >= CFG.MMA_WARP_ID:
        nvvm.setmaxregister(CFG.OTHER_REGS, nvvm.SetMaxRegisterAction.DECREASE)

    if warp_idx >= CFG.SOFTMAX_WG0_BASE and warp_idx < CFG.SOFTMAX_WG0_BASE + CFG.SOFTMAX_WG_WARPS:
        nvvm.setmaxregister(CFG.SOFTMAX_REGS, nvvm.SetMaxRegisterAction.INCREASE)
        _softmax_warp_group(
            sAlpha=sAlpha,
            sBiX=sBiX,
            th=th,
            seqlen_q=seqlen_q,
            seqlen_kv=seqlen_kv,
            scale_log2=scale_softmax_log2,
            tmem_ptr_i32=tmem_ptr_i32,
            bars=bars,
            sched=sched,
            seq_kv_lens_tensor=seq_kv_lens_tensor,
            seq_q_lens_addr=seq_q_lens_addr,
            n_q_supers=n_q_supers,
            n_qh=n_qh,
            n_batch=n_batch,
            leader_cta_id=leader_cta_id,
            cta_in_pair=cta_in_pair,
            qh_per_kh=qh_per_kh,
            n_splits=rt_splits,
            **({"key_mask": key_mask} if KEY_MASK else {}),
        )

    elif warp_idx >= CFG.CORR_WARP_BASE and warp_idx < CFG.CORR_WARP_BASE + CFG.CORRECTION_WARPS:
        # The batch-invariant class's correction warps hold the merged-chunk accumulator (above the launch's pool).
        nvvm.setmaxregister(
            CFG.CORRECTION_REGS,
            nvvm.SetMaxRegisterAction.INCREASE if cutlass.const_expr(BI and CFG.CORRECTION_REGS > LAUNCH_REGS) else nvvm.SetMaxRegisterAction.DECREASE,
        )
        _correction_warp_group(
            sAlpha=sAlpha,
            seqlen_q=seqlen_q,
            seqlen_kv=seqlen_kv,
            sO=sO,
            tmem_ptr_i32=tmem_ptr_i32,
            bars=bars,
            sched=sched,
            lse_tensor=lse_tensor,
            sinks_tensor=sinks_tensor,
            seq_kv_lens_tensor=seq_kv_lens_tensor,
            seq_q_lens_addr=seq_q_lens_addr,
            n_q_supers=n_q_supers,
            n_qh=n_qh,
            n_batch=n_batch,
            leader_cta_id=leader_cta_id,
            cta_in_pair=cta_in_pair,
            qh_per_kh=qh_per_kh,
            o_partial_f32=o_partial_f32,
            o_direct=o_direct,
            sMerge=sMerge,
            thd_origins=thd_origins,
            o_scale=o_scale,
            n_splits=rt_splits,
            thd_o_row=thd_o_row,
            sK_raw=sK_raw if cutlass.const_expr(DSM_CLUSTER) else None,
        )

    elif warp_idx == CFG.MMA_WARP_ID:
        _mma_warp_group(
            seqlen_q=seqlen_q,
            seqlen_kv=seqlen_kv,
            sQ=sQ,
            sK=sK,
            sV=sV,
            tmem_ptr_i32=tmem_ptr_i32,
            bars=bars,
            sched=sched,
            seq_kv_lens_tensor=seq_kv_lens_tensor,
            seq_q_lens_addr=seq_q_lens_addr,
            n_q_supers=n_q_supers,
            n_qh=n_qh,
            n_batch=n_batch,
            mcast_mask=mcast_mask,
            cta_in_pair=cta_in_pair,
            qh_per_kh=qh_per_kh,
            n_splits=rt_splits,
            qk_negate_bit=qk_negate_bit,
        )

    elif warp_idx == CFG.TMALDG_WARP_ID:
        nvvm.prefetch_tensormap(tma_q_desc.get_ptr())
        nvvm.prefetch_tensormap(tma_k_desc.get_ptr())
        nvvm.prefetch_tensormap(tma_v_desc.get_ptr())
        _tmaldg_warp_group(
            tma_q_desc=tma_q_desc,
            tma_k_desc=tma_k_desc,
            tma_v_desc=tma_v_desc,
            sQ=sQ,
            sK=sK,
            sV=sV,
            bars=bars,
            sched=sched,
            seqlen_q=seqlen_q,
            seqlen_kv=seqlen_kv,
            seq_kv_lens_tensor=seq_kv_lens_tensor,
            seq_q_lens_addr=seq_q_lens_addr,
            n_q_supers=n_q_supers,
            n_qh=n_qh,
            n_batch=n_batch,
            qh_per_kh=qh_per_kh,
            cta_in_pair=cta_in_pair,
            tma_mcast_mask=tma_mcast_mask,
            o_desc_words=o_desc_words,
            block_table_tensor=block_table_tensor,
            block_table_v_tensor=block_table_v_tensor,
            paged_hnd=paged_hnd,
            v_paged_hnd=v_paged_hnd,
            ragged_q_addr=ragged_q_addr,
            ragged_q_div=ragged_q_div,
            ragged_q_i64=ragged_q_i64,
            thd_origins=thd_origins,
            sKV_copy=sKV_copy,
            mb_kv_copy=mb_kv_copy,
            k_pool=k_pool,
            v_pool=v_pool,
            mb_raw_empty=mb_raw_empty,
            raw_cmd=raw_cmd,
            sSF=sSF,
            sf_k_tensor=sf_k_tensor,
            sf_v_tensor=sf_v_tensor,
            th=th,
            n_splits=rt_splits,
            q_col=q_col,
        )

    elif warp_idx == CFG.TMASTG_WARP_ID:
        _tmastg_warp_group(
            tma_o_desc=tma_o_desc,
            sO=sO,
            bars=bars,
            sched=sched,
            n_q_supers=n_q_supers,
            n_qh=n_qh,
            n_batch=n_batch,
            cta_in_pair=cta_in_pair,
            seq_kv_lens_tensor=seq_kv_lens_tensor,
            qh_per_kh=qh_per_kh,
            seqlen_kv=seqlen_kv,
            o_desc_words=o_desc_words,
            n_splits=rt_splits,
        )

    else:  # warp_idx == CFG.SCHED_WARP_ID, or (mixed FP8 K/V) a converter warp
        if cutlass.const_expr(LOW_BIT_KV):
            if warp_idx >= CFG.CONVERT_WARP_BASE:
                _convert_warp_group(
                    sK=sK, sV=sV, sKV_copy=sKV_copy, mb_kv_copy=mb_kv_copy, mb_raw_empty=mb_raw_empty, raw_cmd=raw_cmd, bars=bars, sSF=sSF, th=th
                )
            else:
                _scheduler_role(sched, seq_kv_lens_tensor, n_batch, rt_splits)
        elif cutlass.const_expr(final_o_tensor is not None or DSM_CLUSTER):
            _scheduler_end_of_work(sched)
        else:
            _scheduler_role(sched, seq_kv_lens_tensor, n_batch, rt_splits)

    if cutlass.const_expr(DSM_CLUSTER):
        # Ensure all local SMEM writes to sK_raw (sDsmO / sDsmLse) and MMA's tmem_dealloc complete before publishing to peer CTAs.
        nvvm.barrier_cta_sync()
        nvvm.barrier_cluster_arrive_aligned()
        nvvm.barrier_cluster_wait_aligned()
        if warp_idx < CFG.MMA_WARP_ID:
            _dsm_cluster_fold(
                sK_raw,
                o_direct,
                lse_tensor,
                sinks_tensor,
                seq_kv_lens_tensor,
                seq_q_lens_addr,
                thd_origins,
                thd_o_row,
                bidx,
                bidy,
                bidz,
                cta_in_pair,
                n_q_supers,
                n_qh,
                n_batch,
                qh_per_kh,
                seqlen_q,
                seqlen_kv,
                tidx,
                warp_idx,
                rt_splits,
            )
        # Keep every CTA in the cluster alive until all peer CTAs finish their remote DSM reads from sK_raw.
        nvvm.barrier_cluster_arrive_aligned()
        nvvm.barrier_cluster_wait_aligned()
    elif cutlass.const_expr(final_o_tensor is not None):
        # In-launch reduction.  Every thread of every chunk reaches this point: the roles above cover all warps and none returns early
        # (an empty KV range still publishes the identity partial).  The ordered cluster barrier publishes each chunk's global partial
        # stores to its peers, so nothing below reads a slab cell before the chunk that owns it stored it in THIS launch.
        nvvm.barrier_cluster_arrive_aligned()
        nvvm.barrier_cluster_wait_aligned()
        if warp_idx < CFG.MMA_WARP_ID:
            _cluster_fold(
                o_partial_f32,
                lse_tensor,
                final_o_tensor,
                final_lse_tensor,
                bidx,
                bidy,
                bidz,
                cta_in_pair,
                n_q_supers,
                n_qh,
                n_batch,
                seq_kv_lens_tensor,
                qh_per_kh,
                seqlen_q,
                seqlen_kv,
                tidx,
            )


_kernel.set_name_prefix("cudnn")

# The in-launch reduction runs on the softmax and correction warpgroups (their register budgets hold the fold); the service warps only
# pass the cluster barrier.
_FOLD_THREADS = CFG.MMA_WARP_ID * 32


@cute.jit
def _scheduler_end_of_work(sched):
    """The in-launch reduction's scheduler: each CTA runs its one grid unit, so the warp publishes the end of work once.  A try_cancel
    would hand this CTA a unit of another cluster, whose peers then never reach its cluster barrier."""
    state = _PipelineState.start()
    _mb_wait(sched.mb_read_tile_id.subview(state.idx), state.phase)
    if nvvm.elect_sync():
        tile = cute.make_tensor(
            cute.make_ptr(
                cutlass.Int32,
                sched.tile_id_smem.subview(state.idx * cutlass.Int32(8)).data_ptr().toint(cutlass.Int32),
                cutlass.AddressSpace.smem,
                assumed_align=16,
            ),
            cute.make_layout(4),
        )
        for w in cutlass.range_constexpr(4):
            tile[w] = cutlass.Int32(0)
        nvvm.mbarrier_arrive(sched.mb_scheduler.subview(state.idx))
    nvvm.bar_warp_sync(cute.arch.FULL_MASK)


@cute.jit
def _cluster_fold(
    o_partial, lse_partial, final_o, final_lse, bidx, bidy, bidz, cta_in_pair, n_q_supers, n_qh, n_batch, seq_kv_lens_t, qh_per_kh, seqlen_q, seqlen_kv, tidx
):
    """Fold this unit's live (row, four-column) groups over the cluster's SPLIT_KV x _FOLD_THREADS threads with the separate pass's
    lean sequence (split_combine.lean_fold_quad): thread t of chunk s owns the groups s * _FOLD_THREADS + t + k * SPLIT_KV *
    _FOLD_THREADS, so every final element has one writer and the reduction order is the split index."""
    q_super_idx, head_idx, batch_idx, split_idx = _decode_initial_split(
        bidx, bidy, bidz, cta_in_pair, n_q_supers, n_qh, n_batch, seq_kv_lens_t, qh_per_kh, seqlen_kv
    )
    fold_quads = cutlass.const_expr(final_o.shape[3]) // 4
    fold_threads = SPLIT_KV * _FOLD_THREADS
    tok0 = q_super_idx * cutlass.Int32(TOKENS_PER_TILE)
    live_tok = cute.math.max(cute.math.min(seqlen_q - tok0, cutlass.Int32(TOKENS_PER_TILE)), cutlass.Int32(0))
    live_items = live_tok * cutlass.Int32(HEADS_PER_TILE * fold_quads)
    me = split_idx * cutlass.Int32(_FOLD_THREADS) + tidx
    if cutlass.const_expr(final_lse is not None):
        final_lse_arr = cutlass.make_array_view(final_lse)
    for item in cutlass.range((live_items + cutlass.Int32(fold_threads - 1)) // cutlass.Int32(fold_threads), unroll=1):
        flat = me + item * cutlass.Int32(fold_threads)
        if flat < live_items:
            row = flat // cutlass.Int32(fold_quads)
            d0 = (flat % cutlass.Int32(fold_quads)) * cutlass.Int32(4)
            tok = tok0 + row // cutlass.Int32(HEADS_PER_TILE)
            head = head_idx * cutlass.Int32(HEADS_PER_TILE) + row % cutlass.Int32(HEADS_PER_TILE)
            dead, den, m_safe = lean_fold_quad(o_partial, lse_partial, final_o, n_batch, SPLIT_KV, batch_idx, tok, head, d0)
            if cutlass.const_expr(final_lse is not None):
                if d0 == cutlass.Int32(0):
                    final_lse_arr[batch_idx, head, tok] = lean_fold_stats(dead, den, m_safe)


def _dsm_ld_f32(smem_u32, peer_rank):
    peer_addr = nvvm.inline_ptx(
        "mapa.shared::cluster.u32 $0, $1, $2;",
        write_only_types=[cutlass.Int32],
        read_only_args=[smem_u32, peer_rank],
    )
    val = nvvm.inline_ptx(
        "ld.shared::cluster.f32 $0, [$1];",
        write_only_types=[cutlass.Float32],
        read_only_args=[peer_addr],
    )
    return cutlass.Float32(val[0] if isinstance(val, (tuple, list)) else val)


def _dsm_ld_v4_f32(smem_u32, peer_rank):
    peer_addr = nvvm.inline_ptx(
        "mapa.shared::cluster.u32 $0, $1, $2;",
        write_only_types=[cutlass.Int32],
        read_only_args=[smem_u32, peer_rank],
    )
    v0, v1, v2, v3 = nvvm.inline_ptx(
        "ld.shared::cluster.v4.f32 {$0, $1, $2, $3}, [$4];",
        write_only_types=[cutlass.Float32, cutlass.Float32, cutlass.Float32, cutlass.Float32],
        read_only_args=[peer_addr],
    )
    return cutlass.Float32(v0), cutlass.Float32(v1), cutlass.Float32(v2), cutlass.Float32(v3)


@cute.jit
def _dsm_stage_partials(sK_raw, tmem_base, offset, inv_sum, dsm_zero, lse_val, row_id, tile_o: cutlass.Constexpr[int], chunk: cutlass.Constexpr[int]):
    """Stage this CTA's FP32 Partial O [128, 132] and Partial LSE [128] into quiescent sK_raw with 0 bank conflicts."""
    smem_base = sK_raw.data_ptr().toint(cutlass.Int32)
    row_o_base = smem_base + row_id * cutlass.Int32(DSM_ROW_STRIDE * 4)
    zero = cutlass.Float32(0.0)
    for blk in cutlass.range_constexpr(tile_o // chunk):
        vals = nvvm.tcgen05_ld("32x32b", nvvm.make_tmem_ptr(tmem_base + cutlass.Int32(offset + blk * chunk), cutlass.Float32), num=chunk)
        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
        scaled = vals * inv_sum
        for g in cutlass.range_constexpr(chunk // 4):
            c0 = cutlass.Float32(arith.select(dsm_zero.ir_value(), zero.ir_value(), scaled[4 * g].ir_value()))
            c1 = cutlass.Float32(arith.select(dsm_zero.ir_value(), zero.ir_value(), scaled[4 * g + 1].ir_value()))
            c2 = cutlass.Float32(arith.select(dsm_zero.ir_value(), zero.ir_value(), scaled[4 * g + 2].ir_value()))
            c3 = cutlass.Float32(arith.select(dsm_zero.ir_value(), zero.ir_value(), scaled[4 * g + 3].ir_value()))
            addr = row_o_base + cutlass.Int32((blk * chunk + 4 * g) * 4)
            nvvm.inline_ptx(
                "st.shared.v4.f32 [$0], {$1, $2, $3, $4};",
                write_only_types=[],
                read_only_args=[addr, c0, c1, c2, c3],
            )
    lse_addr = smem_base + cutlass.Int32(DSM_LSE_BYTE_OFF) + row_id * cutlass.Int32(4)
    nvvm.inline_ptx(
        "st.shared.f32 [$0], $1;",
        write_only_types=[],
        read_only_args=[lse_addr, lse_val],
    )


@cute.jit
def _dsm_cluster_fold(
    sK_raw,
    final_o,
    final_lse,
    sinks_t,
    seq_kv_lens_t,
    seq_q_lens_addr,
    thd_origins,
    thd_o_row: cutlass.Constexpr[int],
    bidx,
    bidy,
    bidz,
    cta_in_pair,
    n_q_supers,
    n_qh,
    n_batch,
    qh_per_kh,
    seqlen_q,
    seqlen_kv,
    tidx,
    warp_idx,
    rt_splits,
):
    """Cross-CTA online-softmax reduction over Blackwell Distributed Shared Memory (DSM).

    One warp reduces one Q row (32 lanes x 4 FP32 columns = 128 columns). The 8 compute warps per CTA x ``nctas`` CTAs in the
    cluster partition the tile's live Q rows evenly, reading peer LSEs in parallel (lane s reads CTA s), computing the warp-wide
    max and exp weights in parallel, and accumulating Partial O in canonical split order s = 0 .. nctas - 1 with zero global
    workspace reads or writes.
    """
    q_super_idx, head_idx, batch_idx, _split_idx = _decode_initial_split(
        bidx, bidy, bidz, cta_in_pair, n_q_supers, n_qh, n_batch, seq_kv_lens_t, qh_per_kh, seqlen_kv, n_splits=rt_splits
    )
    nctas = cute.arch.cluster_size()
    my_rank = cute.arch.block_idx_in_cluster()
    lane = tidx % cutlass.Int32(32)
    d_v = cutlass.const_expr(final_o.shape[3])
    d0 = lane * cutlass.Int32(4)

    tok0 = q_super_idx * cutlass.Int32(TOKENS_PER_TILE)
    o_batch = batch_idx
    o_origin = cutlass.Int64(0)
    stats_origin = cutlass.Int64(0)
    seq_q_bound = seqlen_q
    q_trim_bound = seqlen_q
    if cutlass.const_expr(CFG.THD_VARLEN):
        _cu = cutlass.make_array_view(seq_kv_lens_t)
        _cu_q_b = cutlass.Int32(_cu[n_batch + batch_idx])
        seq_q_bound = cutlass.Int32(_cu[n_batch + batch_idx + cutlass.Int32(1)]) - _cu_q_b
        q_trim_bound = seq_q_bound
        o_batch = cutlass.Int32(0)
        if cutlass.const_expr(thd_origins is not None):
            o_origin = cutlass.Int64(thd_port_origin(thd_origins, thd_o_row, batch_idx, _cu_q_b))
            stats_origin = cutlass.Int64(thd_port_origin(thd_origins, 4, batch_idx, _cu_q_b))
        else:
            o_origin = cutlass.Int64(_cu_q_b)
            stats_origin = cutlass.Int64(_cu_q_b)
    elif cutlass.const_expr(CFG.SEQ_Q_LENS_PRESENT):
        _sq_arr = cute.make_tensor(cute.make_ptr(cutlass.Int32, seq_q_lens_addr, cute.AddressSpace.gmem, assumed_align=4), cute.make_layout(1 << 24))
        q_trim_bound = cutlass.Int32(_sq_arr[batch_idx])

    live_tok = cute.math.max(cute.math.min(seq_q_bound - tok0, cutlass.Int32(TOKENS_PER_TILE)), cutlass.Int32(0))
    live_rows = live_tok * cutlass.Int32(HEADS_PER_TILE)
    global_warp = my_rank * cutlass.Int32(CFG.MMA_WARP_ID) + warp_idx
    total_warps = nctas * cutlass.Int32(CFG.MMA_WARP_ID)
    smem_base = sK_raw.data_ptr().toint(cutlass.Int32)
    neg_inf = cutlass.Float32(float("-inf"))
    zero = cutlass.Float32(0.0)

    for row in cutlass.range(global_warp, live_rows, total_warps, unroll=1):
        tok = tok0 + row // cutlass.Int32(HEADS_PER_TILE)
        head = head_idx * cutlass.Int32(HEADS_PER_TILE) + row % cutlass.Int32(HEADS_PER_TILE)

        # 1. Parallel DSM LSE read: lane s (0 <= s < nctas <= 16) reads sDsmLse[row] from peer CTA s in one crossbar hop.
        my_peer_lse = neg_inf
        lse_u32 = smem_base + cutlass.Int32(DSM_LSE_BYTE_OFF) + row * cutlass.Int32(4)
        if lane < nctas:
            my_peer_lse = _dsm_ld_f32(lse_u32, lane)

        # 2. 5-step butterfly warp max over peer LSEs.
        m = my_peer_lse
        for bit in cutlass.range_constexpr(5):
            m = cute.math.max(m, cute.arch.shuffle_sync_bfly(m, 1 << bit))

        all_dead = m == neg_inf
        m_safe = cutlass.Float32(arith.select(all_dead.ir_value(), zero.ir_value(), m.ir_value()))
        sink_term = zero
        if cutlass.const_expr(CFG.HAS_SINK):
            sink_logit = cutlass.Float32(cutlass.make_array_view(sinks_t)[head])
            if cutlass.const_expr(CFG.SEQ_Q_LENS_PRESENT and not CFG.THD_VARLEN):
                is_trimmed = tok >= q_trim_bound
                sink_logit = cutlass.Float32(arith.select(is_trimmed.ir_value(), neg_inf.ir_value(), sink_logit.ir_value()))
            all_dead, m_safe, sink_term = _fold_sink(m, sink_logit)

        # 3. Parallel exp weight calculation across lanes 0..nctas-1.
        peer_live = (lane < nctas) & (my_peer_lse > neg_inf)
        peer_exp = cute.math.exp(my_peer_lse - m_safe, fastmath=True)
        my_peer_w = cutlass.Float32(arith.select(peer_live.ir_value(), peer_exp.ir_value(), zero.ir_value()))

        # 4. Canonical split-order accumulation (s = 0 .. nctas - 1) over DSM Partial O quads.
        den = sink_term
        acc0 = zero
        acc1 = zero
        acc2 = zero
        acc3 = zero
        row_o_u32 = smem_base + (row * cutlass.Int32(DSM_ROW_STRIDE) + d0) * cutlass.Int32(4)
        for s in cutlass.range(0, nctas, 1, unroll=1):
            w_s = cute.arch.shuffle_sync(my_peer_w, s)
            den = den + w_s
            if (w_s > zero) & (d0 < cutlass.Int32(d_v)):
                v0, v1, v2, v3 = _dsm_ld_v4_f32(row_o_u32, s)
                acc0 = acc0 + w_s * v0
                acc1 = acc1 + w_s * v1
                acc2 = acc2 + w_s * v2
                acc3 = acc3 + w_s * v3

        inv_den = cutlass.Float32(1.0) / cute.math.max(den, cutlass.Float32(1e-30))
        inv_den = cutlass.Float32(arith.select(all_dead.ir_value(), zero.ir_value(), inv_den.ir_value()))
        if d0 < cutlass.Int32(d_v):
            o_tok = (o_origin + cutlass.Int64(tok)) if cutlass.const_expr(CFG.THD_VARLEN) else tok
            _store_half_quad(final_o, o_batch, o_tok, head, d0, acc0 * inv_den, acc1 * inv_den, acc2 * inv_den, acc3 * inv_den)

        if cutlass.const_expr(final_lse is not None):
            if lane == cutlass.Int32(0):
                lse_out_val = lean_fold_stats(all_dead, den, m_safe)
                if cutlass.const_expr(CFG.STATS_LOG2):
                    lse_out_val = lse_out_val * cutlass.Float32(1.4426950408889634)
                lse_arr = cutlass.make_array_view(final_lse)
                if cutlass.const_expr(CFG.THD_VARLEN):
                    st_tok = stats_origin + cutlass.Int64(tok)
                    if cutlass.const_expr(len(final_lse.shape) == 2):
                        lse_arr[st_tok, head] = lse_out_val
                    elif cutlass.const_expr(len(final_lse.shape) == 4):
                        lse_arr[batch_idx, head, tok, 0] = lse_out_val
                    else:
                        lse_arr[cutlass.Int32(0), head, st_tok] = lse_out_val
                else:
                    lse_arr[batch_idx, head, tok] = lse_out_val


@cute.jit
def _scheduler_role(sched, seq_kv_lens_tensor, n_batch, n_splits=None):
    """Scheduler warp: the CLC work-claim loop (``n_splits``: the runtime THD split count, else None)."""
    # cga1: this CTA is always the cluster's first CTA.
    is_cga_first_cta = cutlass.Int32(1) == cutlass.Int32(1)
    if cutlass.const_expr(CFG.THD_VARLEN):
        scheduler_warp_loop_persistent(
            sched,
            CFG.SCHEDULER_STAGES,
            is_cga_first_cta,
            seq_kv_lens_tensor,
            cutlass.Int32(4) * n_batch + cutlass.Int32(3),
            cutlass.Int32(4) * n_batch + cutlass.Int32(2),
            CGA_SIZE,
            CFG.CGA_M,
            n_splits,
        )
    else:
        scheduler_warp_loop(sched, CFG.SCHEDULER_STAGES, is_cga_first_cta, CGA_SIZE)


# === TMA-LDG warp ===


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
    granu_elems: cutlass.Constexpr[int],
    pages=None,
):
    """Issue one paged K or V tile (TILE_N rows) as ``KV_BOXES`` row boxes through the block table.

    Box ``j`` covers sequence rows ``[kv_tile*TILE_N + j*KV_BOX_ROWS, +KV_BOX_ROWS)``
    and lands at that row offset in SMEM (128 B swizzle repeats every 8 rows and
    box rows are a multiple of 8, so stacked boxes equal one tall box).  A box
    whose page slot is at or past this batch's live page count gets page ``-1``:
    TMA-OOB, zero-filled, bytes still credited to ``mbar``.  The block-table read
    itself is clamped into the live range so it never leaves the row. ``pages``: the
    tile's page ids, read earlier by :func:`_tile_pages` (else read here).
    """
    bt = cutlass.make_array_view(block_table_tensor)
    last_live = cute.math.max(n_pages_b - cutlass.Int32(1), cutlass.Int32(0))
    for j in cutlass.range_constexpr(KV_BOXES):
        g = kv_tile * cutlass.Int32(CFG.TILE_N) + cutlass.Int32(j * KV_BOX_ROWS)
        row_in_page = g % cutlass.Int32(PAGE_SIZE)
        if cutlass.const_expr(pages is None):
            slot = g // cutlass.Int32(PAGE_SIZE)
            page_live = cutlass.Int32(bt[batch_idx, cute.math.min(slot, last_live)])
            in_range = (slot >= first_page_b) & (slot < n_pages_b)
            page = cutlass.Int32(arith.select(in_range.ir_value(), page_live.ir_value(), cutlass.Int32(-1).ir_value()))
        else:
            page = pages[j]
        tma_load_tile(
            smem_tile.shifted(j * KV_BOX_ROWS * granu_elems),
            tma(cutlass.Int32(0), kv_head_idx, row_in_page, page),
            mbar,
            cta_group=1,
            mcast_mask=cutlass.Int16(0),
        )


def _tile_pages(block_table_tensor, batch_idx, n_pages_b, first_page_b, kv_tile):
    """The ``KV_BOXES`` page ids of one paged tile, all block-table reads issued before any use: a page slot at or past
    the batch's live page count, or wholly before the sliding window (below ``first_page_b``), gets ``-1`` (TMA-OOB),
    and the read is clamped into the live range."""
    bt = cutlass.make_array_view(block_table_tensor)
    last_live = cute.math.max(n_pages_b - cutlass.Int32(1), cutlass.Int32(0))
    pages = []
    for j in range(KV_BOXES):
        slot = (kv_tile * cutlass.Int32(CFG.TILE_N) + cutlass.Int32(j * KV_BOX_ROWS)) // cutlass.Int32(PAGE_SIZE)
        page_live = cutlass.Int32(bt[batch_idx, cute.math.min(slot, last_live)])
        in_range = (slot >= first_page_b) & (slot < n_pages_b)
        pages.append(cutlass.Int32(arith.select(in_range.ir_value(), page_live.ir_value(), cutlass.Int32(-1).ir_value())))
    return pages


def _key_page(pages, key, kk: int):
    """The page id (``-1`` past the live pages) of tile-relative ``key`` = lane + 32 * ``kk`` from the tile's
    :func:`_tile_pages`. Only boxes ``(32 kk) // KV_BOX_ROWS .. (32 kk + 31) // KV_BOX_ROWS`` can hold it."""
    j = key // cutlass.Int32(KV_BOX_ROWS)
    lo, hi = (32 * kk) // KV_BOX_ROWS, (32 * kk + 31) // KV_BOX_ROWS
    page = pages[lo]
    for b in range(lo + 1, hi + 1):
        page = cutlass.Int32(arith.select((j == cutlass.Int32(b)).ir_value(), pages[b].ir_value(), page.ir_value()))
    return page


def _raw_tile(like, raw):
    """The raw slot's tile: ``like``'s logical subtiles over ``raw``, in storage bytes (KV_PACK values per byte)."""
    if KV_PACK == 1:
        return replace(like, base=raw)
    return replace(
        like,
        base=raw,
        elems_per_stage=like.elems_per_stage // KV_PACK,
        tma_granu_elems=like.tma_granu_elems // KV_PACK,
        tma_subtile_stride_elems=like.tma_subtile_stride_elems // KV_PACK,
    )


@cute.jit
def _stage_block_scales(
    sf,
    side,
    block_table,
    batch_idx,
    kv_head_idx,
    n_pages_b,
    first_page_b,
    kv_tile,
    dense_row,
    tma_batch,
    sf_row: cutlass.Constexpr[int],
    bar,
    pages=None,
    thd_row=None,
):
    """NVFP4: copy the E4M3 block-scale rows (``sf_row`` = D / 16 bytes per key, in the cache's own layout, linear or the
    4-token swizzle) of one K or V tile into ``side``, key-major, with ``cp.async``: lane l takes keys l, l + 32, ...
    Each lane then hooks its copies to ``bar`` (``cp.async.mbarrier.arrive``, which adds one pending arrival the copies
    complete), so the load warp never waits on them. A key past the cache (an out-of-range page slot or dense row) or in
    a page wholly before the sliding window (``first_page_b``; its raw tile is zero-filled too) gets zeros, so its
    zero-filled raw values stay 0 (a garbage scale could make 0 * scale a NaN in P V); a key whose row is not
    ``sf_row``-aligned is stored synchronously, byte by byte. Ragged K/V (``thd_row`` = this port's first token row and
    the sequence's key count): the scale rows start at the port's token origin, and a key past the sequence gets zeros.
    The design follows FlashInfer #9290 (``batch_invariant/blocks/convert.py``, ``stage_sf``)."""
    lane = cute.arch.lane_idx()
    base = sf.iterator.toint()
    for kk in cutlass.range_constexpr(CFG.TILE_N // 32):
        key = lane + cutlass.Int32(kk * 32)
        if cutlass.const_expr(PAGED_KV and pages is not None):
            page = _key_page(pages, key, kk)
            live = cutlass.Int32(page >= cutlass.Int32(0))
            first, second = cute.math.max(page, cutlass.Int32(0)), (kv_tile * cutlass.Int32(CFG.TILE_N) + key) % cutlass.Int32(PAGE_SIZE)
        elif cutlass.const_expr(PAGED_KV):
            bt = cutlass.make_array_view(block_table)
            g = kv_tile * cutlass.Int32(CFG.TILE_N) + key
            slot = g // cutlass.Int32(PAGE_SIZE)
            tok = g % cutlass.Int32(PAGE_SIZE)
            last_live = cute.math.max(n_pages_b - cutlass.Int32(1), cutlass.Int32(0))
            page = cutlass.Int32(bt[batch_idx, cute.math.min(slot, last_live)])
            live = cutlass.Int32((slot >= first_page_b) & (slot < n_pages_b))
            first, second = page, tok
        elif cutlass.const_expr(thd_row is not None):
            row = kv_tile * cutlass.Int32(CFG.TILE_N) + key
            live = cutlass.Int32(row < thd_row[1])
            first, second = cutlass.Int32(0), thd_row[0] + row
        else:
            row = dense_row + key
            live = cutlass.Int32(row < sf.shape[1])
            first, second = tma_batch, row
        addr = base + cutlass.Int64(cute.crd2idx((first, second, kv_head_idx, cutlass.Int32(0)), sf.layout))
        aligned = cutlass.Int32((addr & cutlass.Int64(sf_row - 1)) == cutlass.Int64(0))
        slow = live * (cutlass.Int32(1) - aligned)
        _cp_async_row(side.subview(key * cutlass.Int32(sf_row)).data_ptr(), addr, cutlass.Int32(1) - slow, live * cutlass.Int32(sf_row), sf_row)
        if slow != cutlass.Int32(0):
            for blk in cutlass.range_constexpr(sf_row):
                side[key * cutlass.Int32(sf_row) + cutlass.Int32(blk)] = cutlass.Uint8(sf[first, second, kv_head_idx, blk])
    nvvm.inline_ptx("cp.async.mbarrier.arrive.shared.b64 [$0];", read_only_args=[bar.data_ptr()])


@cute.jit
def _stage_th_scales(sf_k, sf_v, side, bt_k, bt_v, batch_idx, kv_head_idx, n_pages_b, first_page_b, kv_tile, dense_row, tma_batch, bar, thd_rows=None):
    """TH_KV: copy one tile's FP32 per-key K scales, then its V scales, into ``side`` (``TH_SLOT`` floats) with 4-byte
    ``cp.async`` copies hooked to ``bar`` (as :func:`_stage_block_scales`); lane l takes keys l, l + 32, ... A key past the
    cache or in a page wholly before the sliding window gets 0, so a garbage scale never meets the softmax or P V.
    Ragged K/V (``thd_rows`` = K's and V's first token rows and the sequence's key count): each side's scale rows start at
    its port's token origin, since the scales share K's / V's ragged offsets; a key past the sequence gets 0."""
    lane = cute.arch.lane_idx()
    for side_i in cutlass.range_constexpr(2):
        sf = sf_k if side_i == 0 else sf_v
        base = sf.iterator.toint()
        for kk in cutlass.range_constexpr(CFG.TILE_N // 32):
            key = lane + cutlass.Int32(kk * 32)
            if cutlass.const_expr(PAGED_KV):
                bt = cutlass.make_array_view(bt_k if side_i == 0 else bt_v)
                g = kv_tile * cutlass.Int32(CFG.TILE_N) + key
                slot = g // cutlass.Int32(PAGE_SIZE)
                last_live = cute.math.max(n_pages_b - cutlass.Int32(1), cutlass.Int32(0))
                first = cutlass.Int32(bt[batch_idx, cute.math.min(slot, last_live)])
                second = g % cutlass.Int32(PAGE_SIZE)
                live = cutlass.Int32((slot >= first_page_b) & (slot < n_pages_b))
            elif cutlass.const_expr(thd_rows is not None):
                row = kv_tile * cutlass.Int32(CFG.TILE_N) + key
                second = thd_rows[side_i] + row
                live = cutlass.Int32(row < thd_rows[2])
                first = cutlass.Int32(0)
            else:
                second = dense_row + key
                live = cutlass.Int32(second < sf.shape[1])
                first = tma_batch
            addr = base + cutlass.Int64(cute.crd2idx((first, second, kv_head_idx, cutlass.Int32(0)), sf.layout)) * cutlass.Int64(4)
            _cp_async_row(side.subview(cutlass.Int32(side_i * CFG.TILE_N) + key).data_ptr(), addr, cutlass.Int32(1), live * cutlass.Int32(4), 4)
    nvvm.inline_ptx("cp.async.mbarrier.arrive.shared.b64 [$0];", read_only_args=[bar.data_ptr()])


def _cp_async_row(dst, src, issue, src_bytes, sf_row: int):
    """``cp.async`` of one ``sf_row``-byte (4 or 8) scale row when ``issue``; ``src_bytes`` 0 zero-fills it."""
    nvvm.inline_ptx(
        f"{{ .reg .pred p; setp.ne.u32 p, $2, 0; @p cp.async.ca.shared.global [$0], [$1], {sf_row}, $3; }}",
        read_only_args=[dst, src, issue, src_bytes],
    )


@cute.jit
def _select_i32(cond, a, b):
    return cutlass.Int32(arith.select(cond.ir_value(), cutlass.Int32(a).ir_value(), cutlass.Int32(b).ir_value()))


@cute.jit
def _warp_gather_tile(slot_addr, pool, block_table_tensor, batch_idx, kv_head_idx, n_pages_b, first_page_b, kv_tile, mbar_ptr):
    """TMA_GATHER: this lane's 16 B copies of one K or V tile, then its ``cp.async.mbarrier.arrive.noinc`` on ``mbar_ptr``.

    Writes the SW128 layout the row boxes write: key ``k``, granule ``g`` of 64-element subtile ``s`` at element
    ``s * TILE_N * 64 + k * 64 + 8 * (g ^ k % 8)``. A key past the live pages, or on a page before ``first_page_b`` (wholly
    before a sliding window: 0 * NaN from a recycled page would still reach O), copies zero bytes (zero fill, as TMA OOB).
    The tile's page ids load coalesced (lane l holds slots l, l + 32, ...) and reach each copy by shuffle: a page-id
    load per copy would sit between the copies and serialize them.
    """
    lane = cute.arch.lane_idx()
    col = lane % cutlass.Int32(TMA_GATHER_GRANS)
    key_off = lane // cutlass.Int32(TMA_GATHER_GRANS)
    sub = col // cutlass.Int32(8)
    gran = col % cutlass.Int32(8)
    # Byte strides stay 64-bit: a padded pool's page or row pitch can exceed 32 bits.
    s_page_b = cutlass.Int64(pool.stride[0] * 2)
    s_row_b = cutlass.Int64(pool.stride[1] * 2)
    base = cutlass.Uint64(
        pool.iterator.toint() + (kv_head_idx.to(cutlass.Int64) * pool.stride[2] + (col * cutlass.Int32(8)).to(cutlass.Int64)) * cutlass.Int64(2)
    )
    bt = cutlass.make_array_view(block_table_tensor)
    slot0 = kv_tile * cutlass.Int32(TMA_GATHER_SLOTS)
    held = []
    for r in cutlass.range_constexpr(TMA_GATHER_SLOT_REGS):
        slot = slot0 + lane + cutlass.Int32(32 * r)
        live = (slot >= first_page_b) & (slot < n_pages_b)
        held.append(_select_i32(live, cutlass.Int32(bt[batch_idx, _select_i32(live, slot, cutlass.Int32(0))]), cutlass.Int32(-1)))
    dst_lane = slot_addr + ((sub * cutlass.Int32(CFG.TILE_N * 64) + key_off * cutlass.Int32(64)) * cutlass.Int32(2)).to(cutlass.Int64)
    for i in cutlass.range_constexpr(TMA_GATHER_KEYS_PER_LANE):
        key = key_off + cutlass.Int32(TMA_GATHER_KEY_STEP * i)
        page = cutlass.Int32(cute.arch.shuffle_sync(held[(TMA_GATHER_KEY_STEP * i) // (32 * PAGE_SIZE)], (key // cutlass.Int32(PAGE_SIZE)) % cutlass.Int32(32)))
        live = page >= cutlass.Int32(0)
        src = base + cutlass.Uint64(_select_i32(live, page, cutlass.Int32(0)).to(cutlass.Int64) * s_page_b)
        if cutlass.const_expr(PAGE_SIZE > 1):
            src = src + cutlass.Uint64((key % cutlass.Int32(PAGE_SIZE)).to(cutlass.Int64) * s_row_b)
        dst = dst_lane + ((cutlass.Int32(TMA_GATHER_KEY_STEP * i * 64) + (gran ^ (key % cutlass.Int32(8))) * cutlass.Int32(8)) * cutlass.Int32(2)).to(
            cutlass.Int64
        )
        size = _select_i32(live, cutlass.Int32(16), cutlass.Int32(0))
        inline_ptx("cp.async.cg.shared.global [$0], [$1], 16, $2;", write_only_types=[], read_only_args=[dst, src, size])
    inline_ptx("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [$0];", write_only_types=[], read_only_args=[mbar_ptr])


@cute.jit
def _warp_gather_raw_tile(slot_addr, pool, block_table_tensor, batch_idx, kv_head_idx, n_pages_b, first_page_b, kv_tile):
    """RAW_GATHER: this lane's 16 B copies of one low-bit K or V tile into its raw slot; the caller hooks them to the slot's
    barrier. Writes what the raw row boxes write: key ``k``, granule ``g`` of subtile ``s`` at byte
    ``s * TILE_N * RAW_SUB_BYTES + k * RAW_SUB_BYTES + swizzle_xor(k, 16 g)``. Dead keys and the page ids are handled as
    in :func:`_warp_gather_tile`.
    """
    lane = cute.arch.lane_idx()
    col = lane % cutlass.Int32(RAW_GATHER_GRANS)
    key_off = lane // cutlass.Int32(RAW_GATHER_GRANS)
    sub = col // cutlass.Int32(RAW_SUB_GRANS)
    gran = col % cutlass.Int32(RAW_SUB_GRANS)
    # One-byte storage: element strides are byte strides; kept 64-bit (a padded pool's pitch can exceed 32 bits).
    s_page_b = cutlass.Int64(pool.stride[0])
    s_row_b = cutlass.Int64(pool.stride[1])
    base = cutlass.Uint64(pool.iterator.toint() + kv_head_idx.to(cutlass.Int64) * pool.stride[2] + (col * cutlass.Int32(16)).to(cutlass.Int64))
    bt = cutlass.make_array_view(block_table_tensor)
    slot0 = kv_tile * cutlass.Int32(TMA_GATHER_SLOTS)
    held = []
    for r in cutlass.range_constexpr(TMA_GATHER_SLOT_REGS):
        slot = slot0 + lane + cutlass.Int32(32 * r)
        live = (slot >= first_page_b) & (slot < n_pages_b)
        held.append(_select_i32(live, cutlass.Int32(bt[batch_idx, _select_i32(live, slot, cutlass.Int32(0))]), cutlass.Int32(-1)))
    dst_sub = slot_addr + (sub * cutlass.Int32(CFG.TILE_N * RAW_SUB_BYTES)).to(cutlass.Int64)
    for i in cutlass.range_constexpr(RAW_GATHER_KEYS_PER_LANE):
        key = key_off + cutlass.Int32(RAW_GATHER_KEY_STEP * i)
        page = cutlass.Int32(cute.arch.shuffle_sync(held[(RAW_GATHER_KEY_STEP * i) // (32 * PAGE_SIZE)], (key // cutlass.Int32(PAGE_SIZE)) % cutlass.Int32(32)))
        live = page >= cutlass.Int32(0)
        src = base + cutlass.Uint64(_select_i32(live, page, cutlass.Int32(0)).to(cutlass.Int64) * s_page_b)
        if cutlass.const_expr(PAGE_SIZE > 1):
            src = src + cutlass.Uint64((key % cutlass.Int32(PAGE_SIZE)).to(cutlass.Int64) * s_row_b)
        dst = dst_sub + (key * cutlass.Int32(RAW_SUB_BYTES) + swizzle_xor(key, gran * cutlass.Int32(16), RAW_SUB_BYTES, 1)).to(cutlass.Int64)
        size = _select_i32(live, cutlass.Int32(16), cutlass.Int32(0))
        inline_ptx("cp.async.cg.shared.global [$0], [$1], 16, $2;", write_only_types=[], read_only_args=[dst, src, size])


@cute.jit
def _mixed_fp8_issue(
    like,
    raw,
    copy_bar,
    tma,
    block_table,
    batch_idx,
    kv_head_idx,
    n_pages_b,
    first_page_b,
    kv_tile,
    dense_row,
    tma_batch,
    granu_elems: cutlass.Constexpr[int],
    sf=None,
    side=None,
    sf_row: cutlass.Constexpr[int] = 0,
    th=None,
    pages=None,
    pool=None,
    sf_thd_row=None,
):
    """TMA one low-bit tile into its raw slot (``like`` gives the half tile's geometry; the raw tile is its bytes).

    NVFP4: the tile's block-scale rows go first, as ``cp.async`` copies hooked to the raw slot's barrier (each lane adds
    one pending arrival they complete); the warp's ``bar.warp.sync`` then orders every lane's hook and fallback stores
    before the elected lane's expect_tx arrive, so the phase completes only once the scales and the raw bytes landed."""
    src = _raw_tile(like, raw)
    if cutlass.const_expr(NVFP4_KV):
        _stage_block_scales(
            sf, side, block_table, batch_idx, kv_head_idx, n_pages_b, first_page_b, kv_tile, dense_row, tma_batch, sf_row, copy_bar.smem_ptr, pages, sf_thd_row
        )
        cute.arch.sync_warp()
    if cutlass.const_expr(th is not None):
        # TH_KV (the K tile's issue): the tile's K and V per-key scales ride the raw K slot's barrier.
        _stage_th_scales(
            th[0],
            th[1],
            th[2],
            block_table,
            th[3],
            batch_idx,
            kv_head_idx,
            n_pages_b,
            first_page_b,
            kv_tile,
            dense_row,
            tma_batch,
            copy_bar.smem_ptr,
            th[4],
        )
        cute.arch.sync_warp()
    if cutlass.const_expr(RAW_GATHER):
        # Each lane's copies ride the barrier as one pending arrival; the warp sync orders every lane's hook before the
        # elected arrive that the phase counts.
        _warp_gather_raw_tile(src.base.data_ptr().toint(), pool, block_table, batch_idx, kv_head_idx, n_pages_b, first_page_b, kv_tile)
        nvvm.inline_ptx("cp.async.mbarrier.arrive.shared.b64 [$0];", read_only_args=[copy_bar.smem_ptr.data_ptr()])
        cute.arch.sync_warp()
        copy_bar.arrive(n_bytes=0, pred=nvvm.elect_sync())
    else:
        copy_bar.arrive(n_bytes=src.elems_per_stage, pred=nvvm.elect_sync())
        if cutlass.const_expr(PAGED_KV):
            _paged_load_tile(src, tma, block_table, batch_idx, kv_head_idx, n_pages_b, first_page_b, kv_tile, copy_bar.smem_ptr, granu_elems // KV_PACK, pages)
        else:
            tma_load_tile(src, tma(cutlass.Int32(0), kv_head_idx, dense_row, tma_batch), copy_bar.smem_ptr, cta_group=1, acquire=False)


@cute.jit
def _convert_warp_group(sK, sV, sKV_copy, mb_kv_copy, mb_raw_empty, raw_cmd, bars, sSF=None, th=None):
    """Converter warpgroup (mixed FP8 K/V): widens tile t's raw K slot, then its raw V slot (slot t % RAW_STAGES of each
    side), into the half ring stage they belong to, in the load warp's order; each warp takes every fourth 256-element
    group of a slab. The design, a converter warpgroup fed by a raw staging ring, follows FlashInfer #9290
    (``flashinfer/attention/batch_invariant/blocks/convert.py`` and the raw staging in ``blocks/operands.py``).

    Per slot: wait raw full, then the stage's empty credit; widen; fence the generic writes for the MMA's async reads;
    release the raw slot and arrive on the stage's full barrier (one arrive per thread). A raw K slot that completes with
    ``raw_cmd == 0`` carries no tile and ends the role.

    TH_KV: thread t also carries key t's two per-key scales from the raw K slot's staging area into the softmax's ring
    slot of that tile (after the softmax released it).
    """
    part = cute.arch.make_warp_uniform(cute.arch.warp_idx() - cutlass.Int32(CFG.CONVERT_WARP_BASE))
    th_t = cute.arch.thread_idx()[0] - cutlass.Int32(CFG.CONVERT_WARP_BASE * 32)
    th_state = PipelineState.start(phase=1)
    kv_state = PipelineState.start(phase=1)
    raw_state = PipelineState.start(phase=0)
    live = cutlass.Int32(1)
    while live > cutlass.Int32(0):
        mb_kv_copy[raw_state.idx].wait(raw_state.phase)
        live = raw_cmd[raw_state.idx]
        if live > cutlass.Int32(0):
            raw_k = sKV_copy.subview(raw_state.idx * cutlass.Int32(RAW_KV_ELEMS))
            raw_v = sKV_copy.subview((raw_state.idx + cutlass.Int32(RAW_STAGES)) * cutlass.Int32(RAW_KV_ELEMS))
            ks_t = vs_t = None
            if cutlass.const_expr(TH_KV):
                th_raw = raw_state.idx * cutlass.Int32(TH_SLOT) + th_t
                ks_t = th[0][th_raw]
                vs_t = th[0][th_raw + cutlass.Int32(CFG.TILE_N)]
            bars.mb_k_empty[kv_state.idx].wait(kv_state.phase)
            dst = sK[kv_state.idx]
            if cutlass.const_expr(NVFP4_KV):
                convert_nvfp4_smem_tile(
                    replace(dst, base=raw_k),
                    dst,
                    sSF.subview(raw_state.idx * cutlass.Int32(SF_SLOT_BYTES)),
                    SF_ROW_K,
                    CFG.K_SWZ_BYTES,
                    STORAGE_DTYPE,
                    chunks=CVT_CHUNKS,
                    part=part,
                    parts=CFG.CONVERT_WARPS,
                )
            else:
                convert_fp8_smem_tile(replace(dst, base=raw_k), dst, CFG.K_SWZ_BYTES, STORAGE_DTYPE, chunks=CVT_CHUNKS, part=part, parts=CFG.CONVERT_WARPS)
            nvvm.fence_proxy("async.shared", space="cta")
            mb_raw_empty[raw_state.idx].arrive()
            bars.mb_k_full[kv_state.idx].arrive(cta_group=1, leader_cta_id=cutlass.Int32(0))
            if cutlass.const_expr(TH_KV):
                th[2][th_state.idx].wait(th_state.phase)
                slot = cutlass.Int32(TH_SLOT) * (th_state.idx + cutlass.Int32(RAW_STAGES))
                th[0][slot + th_t] = ks_t
                th[0][slot + cutlass.Int32(CFG.TILE_N) + th_t] = vs_t
                th[1][th_state.idx].arrive()
                th_state = advance(th_state, LAYOUT.S_STAGES)

            mb_kv_copy[raw_state.idx + cutlass.Int32(RAW_STAGES)].wait(raw_state.phase)
            bars.mb_v_empty[kv_state.idx].wait(kv_state.phase)
            dst = sV[kv_state.idx]
            if cutlass.const_expr(NVFP4_KV):
                convert_nvfp4_smem_tile(
                    replace(dst, base=raw_v),
                    dst,
                    sSF.subview((raw_state.idx + cutlass.Int32(RAW_STAGES)) * cutlass.Int32(SF_SLOT_BYTES)),
                    SF_ROW_V,
                    CFG.V_SWZ_BYTES,
                    STORAGE_DTYPE,
                    chunks=CVT_CHUNKS,
                    sf_swizzled=V_SF_SWIZZLED,
                    part=part,
                    parts=CFG.CONVERT_WARPS,
                )
            else:
                convert_fp8_smem_tile(replace(dst, base=raw_v), dst, CFG.V_SWZ_BYTES, STORAGE_DTYPE, chunks=CVT_CHUNKS, part=part, parts=CFG.CONVERT_WARPS)
            nvvm.fence_proxy("async.shared", space="cta")
            mb_raw_empty[raw_state.idx + cutlass.Int32(RAW_STAGES)].arrive()
            bars.mb_v_full[kv_state.idx].arrive(cta_group=1, leader_cta_id=cutlass.Int32(0))
            kv_state = advance(kv_state, CFG.STAGES_KV)
            raw_state = advance(raw_state, RAW_STAGES)


@cute.jit
def _tmaldg_warp_group(
    tma_q_desc,
    tma_k_desc,
    tma_v_desc,
    sQ,
    sK,
    sV,
    bars,
    sched,
    seqlen_q,
    seqlen_kv,
    seq_kv_lens_tensor,
    seq_q_lens_addr,
    n_q_supers,
    n_qh,
    n_batch,
    qh_per_kh,
    cta_in_pair,
    tma_mcast_mask,
    o_desc_words,
    block_table_tensor=None,
    block_table_v_tensor=None,
    paged_hnd: cutlass.Constexpr[bool] = False,
    v_paged_hnd: cutlass.Constexpr[bool] = False,
    ragged_q_addr: cutlass.Int64 = 0,
    ragged_q_div: cutlass.Int64 = 1,
    ragged_q_i64: cutlass.Constexpr[bool] = False,
    thd_origins=None,
    sKV_copy=None,
    mb_kv_copy=None,
    k_pool=None,
    v_pool=None,
    mb_raw_empty=None,
    raw_cmd=None,
    sSF=None,
    sf_k_tensor=None,
    sf_v_tensor=None,
    th=None,
    n_splits=None,
    q_col=None,
):
    """TMA-LDG warp: one Q slab per tile, then K/V through the STAGES_KV ring (mixed FP8 K/V: through the raw slots)."""
    q_empty_phase = cutlass.Int32(1)
    raw_state = PipelineState.start(phase=1) if cutlass.const_expr(LOW_BIT_KV) else None
    kv_state = PipelineState.start(phase=1)

    # Q-reload gate: the next tile's Q load waits for the prior tile's O
    # (sharing the slab) to drain — TMA-STG fires mb_q_o_alias, strictly after
    # MMA consumed Q.  Bootstraps consumer-side via q_empty_phase=1.
    mb_q_reload = bars.mb_q_empty if cutlass.const_expr(EARLY_Q) else bars.mb_q_o_alias

    if cutlass.const_expr(thd_origins is not None):
        tma_q = lambda d, h, row, b: origin_tma_slice(o_desc_words, 1, n_batch, b, d, h, row)
    else:
        tma_q = GmemTileTma(tma_q_desc)
    if cutlass.const_expr(thd_origins is not None and not PAGED_KV):
        tma_k = lambda d, h, row, b: origin_tma_slice(o_desc_words, 2, n_batch, b, d, h, row)  # noqa: E731
        tma_v = lambda d, h, row, b: origin_tma_slice(o_desc_words, 3, n_batch, b, d, h, row)  # noqa: E731
    elif cutlass.const_expr(CFG.THD_VARLEN and not PAGED_KV):
        # THD: K/V ride the setup kernel's packed-total-clamped runtime
        # descriptors (o_desc_words slots n_batch+1 / n_batch+2), so the last
        # sequence's tile-tail lands as exact zeros instead of reading the
        # buffer's capacity tail (issue #624). Same closure shape as the dense
        # GmemTileTma, so every load site below stays branch-free.
        _k_rt_ptr = (o_desc_words.iterator.raw_ptr() + (n_batch + cutlass.Int32(1)) * cutlass.Int32(TENSOR_MAP_QWORDS)).tospace(cutlass.AddressSpace.generic)
        _v_rt_ptr = (o_desc_words.iterator.raw_ptr() + (n_batch + cutlass.Int32(2)) * cutlass.Int32(TENSOR_MAP_QWORDS)).tospace(cutlass.AddressSpace.generic)
        # These descriptors are fixed for the entire launch; acquire once
        # in the consuming warp before any K/V tile, including later claims.
        tma_tensormap_acquire(_k_rt_ptr)
        tma_tensormap_acquire(_v_rt_ptr)
        tma_k = lambda *coords: tma_slice_runtime_desc(_k_rt_ptr, *coords)  # noqa: E731
        tma_v = lambda *coords: tma_slice_runtime_desc(_v_rt_ptr, *coords)  # noqa: E731
    elif cutlass.const_expr(PAGED_KV and (paged_hnd or v_paged_hnd)):
        # HND page pools: the row stride is below the head stride, so _host
        # built the descriptors with dims (D, row, H_kv, page). Every load site
        # keeps the (d, head, row, page) vocabulary; the swap lives here per operand.
        _tk, _tv = GmemTileTma(tma_k_desc), GmemTileTma(tma_v_desc)
        tma_k = (lambda d, h, r, p: _tk(d, r, h, p)) if cutlass.const_expr(paged_hnd) else _tk  # noqa: E731
        tma_v = (lambda d, h, r, p: _tv(d, r, h, p)) if cutlass.const_expr(v_paged_hnd) else _tv  # noqa: E731
    else:
        tma_k = GmemTileTma(tma_k_desc)
        tma_v = GmemTileTma(tma_v_desc)

    q_super_idx, head_idx, batch_idx, split_idx = _decode_initial_split(
        sched.bidx_init,
        sched.bidy_init,
        sched.bidz_init,
        cta_in_pair,
        n_q_supers,
        n_qh,
        n_batch,
        seq_kv_lens_tensor,
        qh_per_kh,
        seqlen_kv,
        n_splits=n_splits,
    )
    # GQA: K/V are indexed by kv-head; with PackGQA the decoded head_idx is the
    # PACKED head (Q head base = head_idx * PACK_G), the KV head is packed head
    # // PACKED_HEADS_PER_KV (== head_idx when the whole group packs) and
    # q_row_base is in TOKEN units (rows // PACK_G).
    q_head_idx = head_idx * cutlass.Int32(HEADS_PER_TILE)
    kv_head_idx = cute.arch.make_warp_uniform(
        (head_idx if cutlass.const_expr(PACKED_HEADS_PER_KV == 1) else head_idx // cutlass.Int32(PACKED_HEADS_PER_KV))
        if cutlass.const_expr(CFG.PACK_GQA)
        else head_idx // qh_per_kh
    )
    q_row_base = cute.arch.make_warp_uniform(q_super_idx * cutlass.Int32(TOKENS_PER_TILE))

    if cutlass.const_expr(CFG.MASK_FLAGS == 0 and SPLIT_KV == 1):
        kv_left = cutlass.Int32(0)
        kv_right = seqlen_kv // cutlass.Int32(CFG.TILE_N)
    elif cutlass.const_expr(CFG.MASK_FLAGS == 0):
        kv_left, kv_right = _nomask_range_split(seqlen_kv, split_idx, n_splits=n_splits)
    else:
        eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
        eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
        bounds_init = _bounds_for_tile_split(
            q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx, split_idx, HEADS_PER_TILE, n_splits=n_splits
        )
        kv_left = bounds_init.left
        kv_right = bounds_init.right

    # Paged KV: this batch's live page count bounds the block-table walk (MASK_PADDED
    # is mandatory under PAGED_KV, so eff_seqlen_kv is always defined here).
    n_pages_b = cutlass.Int32(0)
    first_page_b = cutlass.Int32(0)
    if cutlass.const_expr(PAGED_KV):
        n_pages_b = _div_up(eff_seqlen_kv, PAGE_SIZE)
        first_page_b = swa_first_page(eff_seqlen_q, eff_seqlen_kv, CFG.WINDOW_LEFT, CFG.MASK_FLAGS, PAGE_SIZE, bool(CFG.BOTTOM_RIGHT))

    is_valid_tile = cutlass.Int32(1)
    sched_state = PipelineState.start()

    while is_valid_tile > cutlass.Int32(0):
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE)

        if cutlass.const_expr(MAY_BE_EMPTY) and (kv_right <= kv_left):
            # TMA-STG advances the Q u O alias gate for EVERY tile, empty ones
            # included (correction still writes O := 0 and STG still drains it).
            # Consume that phase even though no Q reload is needed, or the next
            # live tile's wait passes on stale parity and its Q load races the
            # previous tile's O drain.  mb_qo_slab_free is the return edge.
            if cutlass.const_expr(not EARLY_Q):
                mb_q_reload[0].wait(q_empty_phase)
                bars.mb_qo_slab_free[0].arrive()
                q_empty_phase = q_empty_phase ^ 1
        else:
            # Early Q: the MMA's mb_q_empty is the gate (an empty tile loads no Q and neither side touches it).
            mb_q_reload[0].wait(q_empty_phase)
            if cutlass.const_expr(not EARLY_Q):
                bars.mb_qo_slab_free[0].arrive()
            bars.mb_q_full[0].arrive(n_bytes=qTmaTransactionBytes, pred=nvvm.elect_sync())
            # Ragged Q: the batch's first token row is its ragged offset over
            # the packed [1, T, H, D] view (batch coord 0); a sequence past the
            # view's token extent zero-fills through TMA OOB.  Dense: the
            # (B, H, S, D) descriptor's batch coord.
            q_seq_off, kv_seq_off, q_tma_batch = _thd_tma_offsets(seq_kv_lens_tensor, batch_idx, n_batch)
            th_rows = None
            if cutlass.const_expr((TH_KV or NVFP4_KV) and CFG.THD_VARLEN and not PAGED_KV):
                # Ragged K/V: the side scales follow K's and V's token origins (their ragged offsets are K's and V's).
                th_k0 = th_v0 = kv_seq_off
                if cutlass.const_expr(thd_origins is not None):
                    th_k0 = cutlass.Int32(thd_port_origin(thd_origins, 1, batch_idx, kv_seq_off))
                    th_v0 = cutlass.Int32(thd_port_origin(thd_origins, 2, batch_idx, kv_seq_off))
                th_rows = (th_k0, th_v0, eff_seqlen_kv)
            if cutlass.const_expr(thd_origins is not None):
                q_map = (o_desc_words.iterator.raw_ptr() + (n_batch + 1 + batch_idx) * TENSOR_MAP_QWORDS).tospace(cutlass.AddressSpace.generic)
                tma_tensormap_acquire(q_map)
                q_seq_off, q_tma_batch = cutlass.Int32(0), batch_idx
                if cutlass.const_expr(not PAGED_KV):
                    tma_tensormap_acquire(origin_map_ptr(o_desc_words, 2, n_batch, batch_idx))
                    tma_tensormap_acquire(origin_map_ptr(o_desc_words, 3, n_batch, batch_idx))
                    kv_seq_off = cutlass.Int32(0)
            if cutlass.const_expr(RAGGED_Q):
                # Divide in 64 bits: an element offset can exceed 2^31 on a large packed buffer.
                if cutlass.const_expr(ragged_q_i64):
                    _rq = cute.make_tensor(cute.make_ptr(cutlass.Int64, ragged_q_addr, cute.AddressSpace.gmem, assumed_align=8), cute.make_layout(1 << 24))
                    _q_off64 = cutlass.Int64(_rq[batch_idx])
                else:
                    _rq = cute.make_tensor(cute.make_ptr(cutlass.Int32, ragged_q_addr, cute.AddressSpace.gmem, assumed_align=4), cute.make_layout(1 << 24))
                    _q_off64 = cutlass.Int64(cutlass.Int32(_rq[batch_idx]))
                q_seq_off = cute.arch.make_warp_uniform(cutlass.Int32(_q_off64 // cutlass.Int64(ragged_q_div)))
                q_tma_batch = cutlass.Int32(0)
            # Quadrant softmax: the live rows go into every 32-row quadrant of the slab (four boxes of one transaction count).
            for quad in cutlass.range_constexpr(4 if QUAD else 1):
                tma_load_tile(
                    sQ[0].shifted(quad * QUAD_ROWS * TMA_QK_GRANU_ELEMS) if QUAD else sQ[0],
                    tma_q(q_col if cutlass.const_expr(q_col is not None) else cutlass.Int32(0), q_head_idx, q_row_base + q_seq_off, q_tma_batch),
                    bars.mb_q_full[0].smem_ptr,
                    cta_group=1,
                    mcast_mask=tma_mcast_mask,
                )
            q_empty_phase = q_empty_phase ^ 1

            for kv_loop in cutlass.range(kv_left, kv_right, 1, unroll=1):
                kv_row_base = kv_loop * CFG.TILE_N

                if cutlass.const_expr(LOW_BIT_KV):
                    # The converter warpgroup owns the half ring's credits; this warp only refills the raw slots.
                    # Paged: read the tile's K and V page ids before waiting, so the reads overlap the conversion.
                    pages_k = pages_v = None
                    if cutlass.const_expr(PAGED_KV and not RAW_GATHER):
                        pages_k = _tile_pages(block_table_tensor, batch_idx, n_pages_b, first_page_b, kv_loop)
                    mb_raw_empty[raw_state.idx].wait(raw_state.phase)
                    _mixed_fp8_issue(
                        sK[0],
                        sKV_copy.subview(raw_state.idx * cutlass.Int32(RAW_KV_ELEMS)),
                        mb_kv_copy[raw_state.idx],
                        tma_k,
                        block_table_tensor,
                        batch_idx,
                        kv_head_idx,
                        n_pages_b,
                        first_page_b,
                        kv_loop,
                        kv_row_base + kv_seq_off,
                        q_tma_batch,
                        TMA_QK_GRANU_ELEMS,
                        sf_k_tensor,
                        sSF.subview(raw_state.idx * cutlass.Int32(SF_SLOT_BYTES)) if cutlass.const_expr(NVFP4_KV) else None,
                        SF_ROW_K,
                        (
                            (sf_k_tensor, sf_v_tensor, th[0].subview(raw_state.idx * cutlass.Int32(TH_SLOT)), block_table_v_tensor, th_rows)
                            if cutlass.const_expr(TH_KV)
                            else None
                        ),
                        pages_k,
                        k_pool,
                        (th_rows[0], th_rows[2]) if cutlass.const_expr(NVFP4_KV and th_rows is not None) else None,
                    )
                    if cutlass.const_expr(PAGED_KV and not RAW_GATHER):
                        pages_v = _tile_pages(block_table_v_tensor, batch_idx, n_pages_b, first_page_b, kv_loop)
                    mb_raw_empty[raw_state.idx + cutlass.Int32(RAW_STAGES)].wait(raw_state.phase)
                    _mixed_fp8_issue(
                        sV[0],
                        sKV_copy.subview((raw_state.idx + cutlass.Int32(RAW_STAGES)) * cutlass.Int32(RAW_KV_ELEMS)),
                        mb_kv_copy[raw_state.idx + cutlass.Int32(RAW_STAGES)],
                        tma_v,
                        block_table_v_tensor,
                        batch_idx,
                        kv_head_idx,
                        n_pages_b,
                        first_page_b,
                        kv_loop,
                        kv_row_base + kv_seq_off,
                        q_tma_batch,
                        TMA_VO_GRANU_ELEMS,
                        sf_v_tensor,
                        sSF.subview((raw_state.idx + cutlass.Int32(RAW_STAGES)) * cutlass.Int32(SF_SLOT_BYTES)) if cutlass.const_expr(NVFP4_KV) else None,
                        SF_ROW_V,
                        None,
                        pages_v,
                        v_pool,
                        (th_rows[1], th_rows[2]) if cutlass.const_expr(NVFP4_KV and th_rows is not None) else None,
                    )
                    raw_state = advance(raw_state, RAW_STAGES)
                elif cutlass.const_expr(TMA_GATHER):
                    bars.mb_k_empty[kv_state.idx].wait(kv_state.phase)
                    _warp_gather_tile(
                        sK.base.data_ptr().toint() + (kv_state.idx * cutlass.Int32(kBufferElems * CFG.BPE)).to(cutlass.Int64),
                        k_pool,
                        block_table_tensor,
                        batch_idx,
                        kv_head_idx,
                        n_pages_b,
                        first_page_b,
                        kv_loop,
                        bars.mb_k_full[kv_state.idx].smem_ptr,
                    )
                else:
                    bars.mb_k_empty[kv_state.idx].wait(kv_state.phase)
                    bars.mb_k_full[kv_state.idx].arrive(n_bytes=kTmaTransactionBytes, pred=nvvm.elect_sync())
                    if cutlass.const_expr(PAGED_KV):
                        _paged_load_tile(
                            sK[kv_state.idx],
                            tma_k,
                            block_table_tensor,
                            batch_idx,
                            kv_head_idx,
                            n_pages_b,
                            first_page_b,
                            kv_loop,
                            bars.mb_k_full[kv_state.idx].smem_ptr,
                            TMA_QK_GRANU_ELEMS,
                        )
                    else:
                        tma_load_tile(
                            sK[kv_state.idx],
                            tma_k(cutlass.Int32(0), kv_head_idx, kv_row_base + kv_seq_off, q_tma_batch),
                            bars.mb_k_full[kv_state.idx].smem_ptr,
                            cta_group=1,
                            mcast_mask=tma_mcast_mask,
                            acquire=False,
                        )

                if cutlass.const_expr(TMA_GATHER):
                    bars.mb_v_empty[kv_state.idx].wait(kv_state.phase)
                    _warp_gather_tile(
                        sV.base.data_ptr().toint() + (kv_state.idx * cutlass.Int32(vBufferElems * CFG.BPE)).to(cutlass.Int64),
                        v_pool,
                        block_table_v_tensor,
                        batch_idx,
                        kv_head_idx,
                        n_pages_b,
                        first_page_b,
                        kv_loop,
                        bars.mb_v_full[kv_state.idx].smem_ptr,
                    )
                elif cutlass.const_expr(not LOW_BIT_KV):
                    bars.mb_v_empty[kv_state.idx].wait(kv_state.phase)
                    bars.mb_v_full[kv_state.idx].arrive(n_bytes=vTmaTransactionBytes, pred=nvvm.elect_sync())
                    if cutlass.const_expr(PAGED_KV):
                        _paged_load_tile(
                            sV[kv_state.idx],
                            tma_v,
                            block_table_v_tensor,
                            batch_idx,
                            kv_head_idx,
                            n_pages_b,
                            first_page_b,
                            kv_loop,
                            bars.mb_v_full[kv_state.idx].smem_ptr,
                            TMA_VO_GRANU_ELEMS,
                        )
                    else:
                        tma_load_tile(
                            sV[kv_state.idx],
                            tma_v(cutlass.Int32(0), kv_head_idx, kv_row_base + kv_seq_off, q_tma_batch),
                            bars.mb_v_full[kv_state.idx].smem_ptr,
                            cta_group=1,
                            mcast_mask=tma_mcast_mask,
                            acquire=False,
                        )

                kv_state = advance(kv_state, CFG.STAGES_KV)

        nvvm.bar_warp_sync(cute.arch.FULL_MASK)

        wait(sched.mb_scheduler.subview(sched_state.idx), sched_state.phase)
        nxt_q, nxt_hb, nxt_v = read_clc_payload(sched, sched_state.idx * cutlass.Int32(8))
        nxt_q = cute.arch.make_warp_uniform(nxt_q)
        nxt_hb = cute.arch.make_warp_uniform(nxt_hb)
        nxt_v = cute.arch.make_warp_uniform(nxt_v)
        q_super_idx, head_idx, batch_idx, split_idx = _decode_payload_split(
            nxt_q,
            nxt_hb,
            cta_in_pair,
            n_q_supers,
            n_qh,
            n_batch,
            seq_kv_lens_tensor,
            qh_per_kh,
            seqlen_kv,
            n_splits=n_splits,
        )
        q_head_idx = head_idx * cutlass.Int32(HEADS_PER_TILE)
        kv_head_idx = cute.arch.make_warp_uniform(
            (head_idx if cutlass.const_expr(PACKED_HEADS_PER_KV == 1) else head_idx // cutlass.Int32(PACKED_HEADS_PER_KV))
            if cutlass.const_expr(CFG.PACK_GQA)
            else head_idx // qh_per_kh
        )
        q_row_base = cute.arch.make_warp_uniform(q_super_idx * cutlass.Int32(TOKENS_PER_TILE))
        is_valid_tile = nxt_v & cutlass.Int32(1)
        sched_state = advance(sched_state, CFG.SCHEDULER_STAGES)
        if cutlass.const_expr(CFG.MASK_FLAGS == 0 and SPLIT_KV > 1):
            kv_left, kv_right = _nomask_range_split(seqlen_kv, split_idx, n_splits=n_splits)
        elif cutlass.const_expr(CFG.MASK_FLAGS != 0):
            eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
            eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
            bounds_next = _bounds_for_tile_split(
                q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx, split_idx, HEADS_PER_TILE, n_splits=n_splits
            )
            kv_left = bounds_next.left
            kv_right = bounds_next.right
            if cutlass.const_expr(PAGED_KV):
                n_pages_b = _div_up(eff_seqlen_kv, PAGE_SIZE)
                first_page_b = swa_first_page(eff_seqlen_q, eff_seqlen_kv, CFG.WINDOW_LEFT, CFG.MASK_FLAGS, PAGE_SIZE, bool(CFG.BOTTOM_RIGHT))

    if cutlass.const_expr(LOW_BIT_KV):
        # Stop the converters: an empty raw K slot whose command word reads 0. The arriving lane is the only writer: the
        # arrive's release orders that lane's own stores before the converters' read, not the other lanes'.
        mb_raw_empty[raw_state.idx].wait(raw_state.phase)
        elect = nvvm.elect_sync()
        if elect:
            raw_cmd[raw_state.idx] = cutlass.Int32(0)
        mb_kv_copy[raw_state.idx].arrive(n_bytes=0, pred=elect)


# === TMA-STG warp ===


@cute.jit
def _tmastg_warp_group(
    tma_o_desc,
    sO,
    bars,
    sched,
    n_q_supers,
    n_qh,
    n_batch,
    cta_in_pair,
    seq_kv_lens_tensor,
    qh_per_kh,
    seqlen_kv,
    o_desc_words,
    n_splits=None,
):
    """Persistent O-store warp.  First tile from blockIdx; subsequent tiles
    via the scheduler warp's clusterlaunchcontrol.try_cancel.async.
    """
    o_full_phase = cutlass.Int32(0)  # consumer waits — first-arrive flips 0 → 1
    # Q u O alias return edge (consumer side): LDG arrives mb_qo_slab_free after
    # consuming each alias phase; this warp waits it before its next alias
    # arrive, so it can never lap LDG by two phases (mbarrier parity deadlock).
    slab_free_phase = cutlass.Int32(0)

    tma_o = GmemTileTma(tma_o_desc)

    q_super_idx, head_idx, batch_idx, split_idx = _decode_initial_split(
        sched.bidx_init,
        sched.bidy_init,
        sched.bidz_init,
        cta_in_pair,
        n_q_supers,
        n_qh,
        n_batch,
        seq_kv_lens_tensor,
        qh_per_kh,
        seqlen_kv,
        n_splits=n_splits,
    )
    is_valid_tile = cutlass.Int32(1)
    sched_state = PipelineState.start()

    while is_valid_tile > cutlass.Int32(0):
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE)

        q_row_base = q_super_idx * cutlass.Int32(TOKENS_PER_TILE)
        q_head_idx = head_idx * cutlass.Int32(HEADS_PER_TILE)
        # KV split: partials are stacked split-major on the BATCH axis of the
        # workspace (extent B*SPLIT_KV), so the store needs no new descriptor —
        # only a shifted batch coord.  Folds to batch_idx at SPLIT_KV == 1.
        o_batch = _partial_batch(batch_idx, split_idx, n_batch)

        # Early Q: nothing is staged in the slab (the correction warps write O / the partials straight to global, and arrive mb_o_empty
        # themselves) and the MMA's mb_q_empty gates the Q reload, so this warp keeps only the scheduler credit and payload advance below.
        if cutlass.const_expr(not EARLY_Q):
            bars.mb_o_full[0].wait(o_full_phase)
            # fp32 partials wrote the workspace directly, so there is nothing staged
            # to copy.  Skip ONLY the store: the arrive below and the alias handshake
            # after it must still run, or this warp laps the loader and the parity
            # waits deadlock.
            if cutlass.const_expr(not _FP32_PARTIALS):
                if cutlass.const_expr(CFG.THD_VARLEN):
                    if batch_idx < n_batch:
                        ptr = (o_desc_words.iterator.raw_ptr() + batch_idx * cutlass.Int32(_TENSOR_MAP_QWORDS)).tospace(cutlass.AddressSpace.generic)
                        tma_store_tile(sO[0], tma_slice_runtime_desc(ptr, cutlass.Int32(0), q_head_idx, q_row_base, cutlass.Int32(0)))
                else:
                    tma_store_tile(sO[0], tma_o(cutlass.Int32(0), q_head_idx, q_row_base, o_batch))
                tma_store_commit()
                tma_store_wait(0)

            bars.mb_o_empty[0].arrive()
            # O has drained to GMEM → the shared Q u O slab is free for TMA-LDG to
            # clobber with the next tile's Q.  Throttled by the return edge: at most
            # ONE alias phase ahead of LDG.
            bars.mb_qo_slab_free[0].wait(slab_free_phase)
            bars.mb_q_o_alias[0].arrive()

            o_full_phase = o_full_phase ^ 1
            slab_free_phase = slab_free_phase ^ 1

        wait(sched.mb_scheduler.subview(sched_state.idx), sched_state.phase)
        nxt_q, nxt_hb, nxt_v = read_clc_payload(sched, sched_state.idx * cutlass.Int32(8))
        q_super_idx, head_idx, batch_idx, split_idx = _decode_payload_split(
            nxt_q,
            nxt_hb,
            cta_in_pair,
            n_q_supers,
            n_qh,
            n_batch,
            seq_kv_lens_tensor,
            qh_per_kh,
            seqlen_kv,
            n_splits=n_splits,
        )
        is_valid_tile = nxt_v & cutlass.Int32(1)
        sched_state = advance(sched_state, CFG.SCHEDULER_STAGES)


# === BMM1 / BMM2 SMEM + idesc constants ===

# Per-tensor swizzle layout enum: Swz128B=2, Swz64B=4, Swz32B=6.
_SWZ_ENUM = {128: 2, 64: 4, 32: 6}
SMEM_LAYOUT_QKO = _SWZ_ENUM[CFG.Q_SWZ_BYTES]
SMEM_LAYOUT_V = _SWZ_ENUM[CFG.V_SWZ_BYTES]

# O SMEM swizzle: third param is the XOR shift offset (=3 across all widths), NOT the B value.
_O_SWZ_B = {128: 3, 64: 2, 32: 1}[CFG.O_SWZ_BYTES]
_O_SMEM_SWIZZLE = cutlass.Swizzle(_O_SWZ_B, 4, 3)

LEADING_BYTE_OFFSET_QK = 0
STRIDE_BYTE_OFFSET_QK = 8 * CFG.Q_SWZ_BYTES

# leading_byte_offset = 0 when TILE_O/8 <= 8 else TILE_N*V_SWZ_BYTES (cga1: full 128 d_v columns per CTA).
_CORE_MATRIX_ROWS = 8
LEADING_BYTE_OFFSET_PV = 0 if (CFG.TILE_O // _CORE_MATRIX_ROWS) <= 8 else CFG.TILE_N * CFG.V_SWZ_BYTES
STRIDE_BYTE_OFFSET_PV = 8 * CFG.V_SWZ_BYTES

NUM_KPHASES_PV = CFG.TILE_N // CFG.TILE_K_HW_BMM2
NUM_KPHASES_PV_PER_CHUNK = NUM_KPHASES_PV // CFG.N_BMM2_CHUNKS


@cute.jit
def _s_slot_ptr(tmem_base_i32, slot_idx, in_slot_off: cutlass.Constexpr[int]):
    """TMEM pointer at column ``slot_idx * S_SLOT_COLS + in_slot_off`` (the S slot
    ring is walked with a runtime index; the address math stays on the Int32
    before the pointer is formed, as the softmax path does)."""
    return nvvm.make_tmem_ptr(tmem_base_i32 + slot_idx * cutlass.Int32(LAYOUT.S_SLOT_COLS) + cutlass.Int32(in_slot_off), cutlass.Int8)


@cute.jit
def _mma_bmm2_tile(bmm2_desc, tmem_base_i32, tmem_raw, desc_V, bars, s_cons, accum_first, mcast_mask):
    """P @ V for one KV tile from S slot ``s_cons.idx``: chunk 0 as soon as
    softmax published it, chunk 1 after the second bmm2_ready arrive; then
    bmm2_done for correction."""
    n_chunks = cutlass.Int32(CFG.N_BMM2_CHUNKS)
    tmem_P = _s_slot_ptr(tmem_base_i32, s_cons.idx, LAYOUT.P_IN_SLOT_OFF)
    bars.mb_bmm2_ready[s_cons.idx * n_chunks].wait(s_cons.phase)
    accum_b2 = accum_first
    for local_k in cutlass.range_constexpr(NUM_KPHASES_PV_PER_CHUNK):
        mma_ts_step(bmm2_desc, tmem_P, desc_V, (tmem_raw.subview(LAYOUT.O0_OFF)), local_k, accum_b2)
        accum_b2 = cutlass.Boolean(True)
    if cutlass.const_expr(CFG.N_BMM2_CHUNKS == 2):
        bars.mb_bmm2_ready[s_cons.idx * n_chunks + cutlass.Int32(1)].wait(s_cons.phase)
        for local_k in cutlass.range_constexpr(NUM_KPHASES_PV_PER_CHUNK):
            mma_ts_step(
                bmm2_desc,
                tmem_P,
                desc_V,
                (tmem_raw.subview(LAYOUT.O0_OFF)),
                NUM_KPHASES_PV_PER_CHUNK + local_k,
                cutlass.Boolean(True),
            )
    elect_p = nvvm.elect_sync()
    bars.mb_bmm2_done[0].arrive(mcast_mask=mcast_mask, cta_group=1, pred=elect_p)


# Paged (any class) or padded (BI) V tail: rows past the row's KV length inside its last tile hold stale pool or padding data.
# The score mask gives them P = +0, but 0 * NaN would still reach O, so the MMA warp zeroes them before that tile's PV.
BI_ZERO_V_TAIL = CFG.MASK_FLAGS != MASK_NONE and ((BI and bool(PAGED_KV or CFG.SEQ_KV_LENS_PRESENT)) or (PAGED_KV and not MIXED_FP8_KV))


@cute.jit
def _bi_zero_v_tail(v_stage_base, row_lo, row_hi):
    """Zero key rows ``[row_lo, row_hi)`` of one V stage: whole 128 B rows of every 64-column subtile (the swizzle only
    permutes granules inside a row), then make the generic-proxy stores visible to the MMA. Each lane owns one 16 B granule
    column, so the loop carries no division (it runs on the MMA warp, before the tile's PV)."""
    row_granules = CFG.V_SWZ_BYTES // 16
    rows_per_pass = 32 // row_granules
    sub_elems = CFG.V_SWZ_BYTES // CFG.BPE
    lane = cute.arch.thread_idx()[0] % cutlass.Int32(32)
    zero = cutlass.Int32(0)
    col = (lane % cutlass.Int32(row_granules)) * cutlass.Int32(16 // CFG.BPE)
    for row in cutlass.range(row_lo + lane // cutlass.Int32(row_granules), row_hi, rows_per_pass, unroll=1):
        for sub in cutlass.range_constexpr(CFG.TILE_O // sub_elems):
            elem = cutlass.Int32(sub * CFG.TILE_N * sub_elems) + row * cutlass.Int32(sub_elems) + col
            st_shared_v4(v_stage_base.subview(elem).data_ptr(), (zero, zero, zero, zero), cutlass.Int32)
    nvvm.fence_proxy("async.shared", space="cta")
    nvvm.bar_warp_sync(cute.arch.FULL_MASK)


@cute.jit
def _mma_warp_group(
    seqlen_q,
    seqlen_kv,
    sQ,
    sK,
    sV,
    tmem_ptr_i32,
    bars,
    sched,
    seq_kv_lens_tensor,
    seq_q_lens_addr,
    n_q_supers,
    n_qh,
    n_batch,
    mcast_mask,
    cta_in_pair,
    qh_per_kh,
    n_splits=None,
    qk_negate_bit=None,
):
    """MMA warp (cga1, one Q sub-tile, two S slots): per KV tile i >= 1 issue
    BMM1(i) into slot i % 2 as soon as K(i) has landed, THEN BMM2(i-1) from the
    other slot's P.  BMM1(i) overwrites the slot BMM2(i-2) read as P; that MMA
    was issued in the previous loop iteration and tcgen05 executes in order --
    the prefill kernel's S/P aliasing discipline, one slot further apart.  The
    tensor core therefore runs BMM1(i) while the softmax warpgroup is still on
    S(i-1), instead of idling behind it.
    """
    tmem_alloc(tmem_ptr_i32, LAYOUT.TOTAL_COLS, CTA_GROUP_KIND)
    nvvm.barrier_cta_arrive(1, 32 * (CFG.SOFTMAX_WARPGROUPS * CFG.SOFTMAX_WG_WARPS + 1))
    nvvm.barrier_cta_arrive(2, 32 * (CFG.CORRECTION_WARPS + 1))

    tmem_base_i32 = tmem_ptr_i32.load()
    tmem_raw = nvvm.make_tmem_ptr(tmem_base_i32, cutlass.Int8)

    idesc_qk = prims.Tcgen05InstrDesc.build(
        c_dtype=cutlass.Float32,
        a_dtype=STORAGE_DTYPE,
        b_dtype=STORAGE_DTYPE,
        n_dim=CFG.TILE_N,
        m_dim=CFG.TILE_M,
        a_negate=int(PARAMS.negate_scores),
    )
    if cutlass.const_expr(qk_negate_bit is not None):
        idesc_qk = idesc_qk ^ qk_negate_bit
    idesc_pv = prims.Tcgen05InstrDesc.build(
        c_dtype=cutlass.Float32,
        a_dtype=STORAGE_DTYPE,
        b_dtype=STORAGE_DTYPE,
        n_dim=CFG.TILE_O,
        m_dim=CFG.TILE_M,
        b_major=1,
    )
    bmm1_desc = MmaDesc(
        M=CFG.TILE_M,
        N=CFG.TILE_N,
        K=CFG.TILE_K,
        bpe_a=CFG.BPE,
        bpe_b=CFG.BPE,
        tile_k_hw=CFG.TILE_K_HW_BMM1,
        btranspose=False,
        cta_group=1,
        idesc=idesc_qk,
        kind=MMA_KIND,
    )
    bmm2_desc = MmaDesc(
        M=CFG.TILE_M,
        N=CFG.TILE_O,
        K=CFG.TILE_N,
        bpe_a=CFG.BPE,
        bpe_b=CFG.BPE,
        tile_k_hw=CFG.TILE_K_HW_BMM2,
        btranspose=True,
        k_subtile=CFG.V_SWZ_BYTES // CFG.BPE,
        cta_group=1,
        idesc=idesc_pv,
        kind=MMA_KIND,
    )

    desc_Q0 = sQ[0].desc()

    if cutlass.const_expr(CFG.MASK_FLAGS == 0 and SPLIT_KV == 1):
        kv_left = cutlass.Int32(0)
        kv_right = seqlen_kv // cutlass.Int32(CFG.TILE_N)
    else:
        q_super_idx, _hd, batch_idx, split_idx = _decode_initial_split(
            sched.bidx_init,
            sched.bidy_init,
            sched.bidz_init,
            cta_in_pair,
            n_q_supers,
            n_qh,
            n_batch,
            seq_kv_lens_tensor,
            qh_per_kh,
            seqlen_kv,
            n_splits=n_splits,
        )
        if cutlass.const_expr(CFG.MASK_FLAGS == 0):
            kv_left, kv_right = _nomask_range_split(seqlen_kv, split_idx, n_splits=n_splits)
        else:
            eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
            eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
            bounds_init = _bounds_for_tile_split(
                q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx, split_idx, HEADS_PER_TILE, n_splits=n_splits
            )
            kv_left = bounds_init.left
            kv_right = bounds_init.right

    q_full_phase = cutlass.Int32(0)
    kv_state = PipelineState.start(phase=0)
    # S slot ring: s_prod is the slot the next BMM1 writes, s_cons the slot the
    # next BMM2 reads P from (one KV tile behind).  Both persist across tiles,
    # in lockstep with the softmax and correction cursors.
    s_prod = PipelineState.start(phase=0)
    s_cons = PipelineState.start(phase=0)
    empty_mainloop_phase = cutlass.Int32(0)
    # Stats-consumed gate (one flip per tile; the stats live at their own
    # column here, so this only keeps the correction epilogue's read ordered
    # before the next tile begins).  Bootstrap phase 1.
    stats_read_phase = cutlass.Int32(1)

    is_valid_tile = cutlass.Int32(1)
    sched_state = PipelineState.start()

    while is_valid_tile > cutlass.Int32(0):
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE)

        if cutlass.const_expr(MAY_BE_EMPTY) and (kv_right <= kv_left):
            # Empty mainloop: fire bmm2_done so softmax/correction phase trackers stay in lockstep.
            bars.mb_empty_mainloop.wait(empty_mainloop_phase)
            empty_mainloop_phase = empty_mainloop_phase ^ cutlass.Int32(1)
            bars.mb_stats_read[0].wait(stats_read_phase)
            elect_p = nvvm.elect_sync()
            bars.mb_bmm2_done[0].arrive(mcast_mask=mcast_mask, cta_group=1, pred=elect_p)
        else:
            # Prologue: BMM1 for kv = kv_left into slot s_prod.  mb_stats_read
            # keeps the correction epilogue's read of the previous tile's final
            # stats ordered before this tile starts.
            bars.mb_q_full[0].wait(q_full_phase)
            bars.mb_k_full[kv_state.idx].wait(kv_state.phase)
            if cutlass.const_expr(TMA_GATHER):
                nvvm.fence_proxy("async.shared", space="cta")
            bars.mb_stats_read[0].wait(stats_read_phase)
            desc_K = sK[kv_state.idx].desc()
            mma_ss(bmm1_desc, desc_Q0, desc_K, _s_slot_ptr(tmem_base_i32, s_prod.idx, 0))
            elect_p = nvvm.elect_sync()
            bars.mb_bmm1_done[s_prod.idx].arrive(mcast_mask=mcast_mask, cta_group=1, pred=elect_p)
            bars.mb_k_empty[kv_state.idx].arrive(mcast_mask=mcast_mask, cta_group=1, pred=elect_p)
            s_prod = advance(s_prod, LAYOUT.S_STAGES)

            q_full_phase = q_full_phase ^ 1

            # Mainloop kv = kv_left+1 .. kv_right-1 (empty when n_kv == 1)
            for kv_loop in cutlass.range(kv_left + cutlass.Int32(1), kv_right, 1, unroll=1):
                old_state = kv_state
                kv_state = advance(kv_state, CFG.STAGES_KV)

                # BMM1 for THIS KV tile into the free slot -- ahead of the
                # previous tile's BMM2, so it overlaps softmax(kv_loop - 1).
                bars.mb_k_full[kv_state.idx].wait(kv_state.phase)
                if cutlass.const_expr(TMA_GATHER):
                    nvvm.fence_proxy("async.shared", space="cta")
                desc_K = sK[kv_state.idx].desc()
                mma_ss(bmm1_desc, desc_Q0, desc_K, _s_slot_ptr(tmem_base_i32, s_prod.idx, 0))
                elect_p = nvvm.elect_sync()
                bars.mb_bmm1_done[s_prod.idx].arrive(mcast_mask=mcast_mask, cta_group=1, pred=elect_p)
                bars.mb_k_empty[kv_state.idx].arrive(mcast_mask=mcast_mask, cta_group=1, pred=elect_p)
                s_prod = advance(s_prod, LAYOUT.S_STAGES)

                # BMM2 for the PREVIOUS KV tile (P in slot s_cons -> O0), then release its V stage.
                bars.mb_v_full[old_state.idx].wait(old_state.phase)
                if cutlass.const_expr(TMA_GATHER):
                    nvvm.fence_proxy("async.shared", space="cta")
                desc_V = sV[old_state.idx].desc()
                is_not_first_bmm2 = cutlass.Boolean(kv_loop != (kv_left + cutlass.Int32(1)))
                if cutlass.const_expr(BI):
                    # Each absolute chunk folds from +0: its first PV overwrites the accumulator.
                    is_not_first_bmm2 = is_not_first_bmm2 & (((kv_loop - cutlass.Int32(1)) % cutlass.Int32(BI_CT)) != cutlass.Int32(0))
                _mma_bmm2_tile(bmm2_desc, tmem_base_i32, tmem_raw, desc_V, bars, s_cons, is_not_first_bmm2, mcast_mask)
                elect_p = nvvm.elect_sync()
                bars.mb_v_empty[old_state.idx].arrive(mcast_mask=mcast_mask, cta_group=1, pred=elect_p)
                s_cons = advance(s_cons, LAYOUT.S_STAGES)

            # Every BMM1 of this tile is issued: under early Q its commit releases the Q slab to the TMA-LDG warp (the next tile's Q load
            # then overlaps this tile's remaining BMM2 / softmax / epilogue).  Otherwise the Q-reload gate is mb_q_o_alias (fired by TMA-STG
            # after O drains) and MMA does NOT fire mb_q_empty.
            if cutlass.const_expr(EARLY_Q):
                elect_q = nvvm.elect_sync()
                bars.mb_q_empty[0].arrive(mcast_mask=mcast_mask, cta_group=1, pred=elect_q)

            # Epilogue: BMM2 for the last kv tile (always runs — n_kv >= 1).
            bars.mb_v_full[kv_state.idx].wait(kv_state.phase)
            if cutlass.const_expr(TMA_GATHER):
                nvvm.fence_proxy("async.shared", space="cta")
            if cutlass.const_expr(BI_ZERO_V_TAIL):
                v_tile_lo = (kv_right - cutlass.Int32(1)) * cutlass.Int32(CFG.TILE_N)
                v_row_lo = eff_seqlen_kv - v_tile_lo
                v_row_hi = cutlass.Int32(CFG.TILE_N)
                if cutlass.const_expr(PAGED_KV):
                    # Rows past the last live page were TMA-OOB zero-filled; only that page's stale rows need zeroing.
                    # Rows to the end of that page, counted from the tile: the page end itself can pass INT32_MAX.
                    v_page_rows = (
                        v_row_lo
                        + (_div_up(eff_seqlen_kv, PAGE_SIZE) - eff_seqlen_kv // cutlass.Int32(PAGE_SIZE)) * cutlass.Int32(PAGE_SIZE)
                        - (eff_seqlen_kv - eff_seqlen_kv // cutlass.Int32(PAGE_SIZE) * cutlass.Int32(PAGE_SIZE))
                    )
                    v_row_hi = cutlass.Int32(arith.select((v_page_rows < v_row_hi).ir_value(), v_page_rows.ir_value(), v_row_hi.ir_value()))
                if v_row_lo < v_row_hi:
                    _bi_zero_v_tail(sV[kv_state.idx].base, v_row_lo, v_row_hi)
            desc_V = sV[kv_state.idx].desc()
            is_not_first_bmm2_epi = cutlass.Boolean((kv_right - kv_left) != cutlass.Int32(1))
            if cutlass.const_expr(BI):
                is_not_first_bmm2_epi = is_not_first_bmm2_epi & (((kv_right - cutlass.Int32(1)) % cutlass.Int32(BI_CT)) != cutlass.Int32(0))
            _mma_bmm2_tile(bmm2_desc, tmem_base_i32, tmem_raw, desc_V, bars, s_cons, is_not_first_bmm2_epi, mcast_mask)
            elect_p = nvvm.elect_sync()
            bars.mb_v_empty[kv_state.idx].arrive(mcast_mask=mcast_mask, cta_group=1, pred=elect_p)
            s_cons = advance(s_cons, LAYOUT.S_STAGES)
            kv_state = advance(kv_state, CFG.STAGES_KV)

        # One correction-epilogue arrive per tile — flip once per tile.
        stats_read_phase = stats_read_phase ^ 1

        nvvm.bar_warp_sync(cute.arch.FULL_MASK)

        wait(sched.mb_scheduler.subview(sched_state.idx), sched_state.phase)
        if cutlass.const_expr(CFG.MASK_FLAGS == 0 and SPLIT_KV == 1):
            _nq, _nh, nxt_v = read_clc_payload(sched, sched_state.idx * cutlass.Int32(8))
            is_valid_tile = nxt_v & cutlass.Int32(1)
        else:
            nxt_q, nxt_hb, nxt_v = read_clc_payload(sched, sched_state.idx * cutlass.Int32(8))
            nxt_q = cute.arch.make_warp_uniform(nxt_q)
            nxt_hb = cute.arch.make_warp_uniform(nxt_hb)
            nxt_v = cute.arch.make_warp_uniform(nxt_v)
            q_super_idx, _hd, batch_idx, split_idx = _decode_payload_split(
                nxt_q,
                nxt_hb,
                cta_in_pair,
                n_q_supers,
                n_qh,
                n_batch,
                seq_kv_lens_tensor,
                qh_per_kh,
                seqlen_kv,
                n_splits=n_splits,
            )
            is_valid_tile = nxt_v & cutlass.Int32(1)
            if cutlass.const_expr(CFG.MASK_FLAGS == 0):
                kv_left, kv_right = _nomask_range_split(seqlen_kv, split_idx, n_splits=n_splits)
            else:
                eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
                eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
                bounds_next = _bounds_for_tile_split(
                    q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx, split_idx, HEADS_PER_TILE, n_splits=n_splits
                )
                kv_left = bounds_next.left
                kv_right = bounds_next.right
        sched_state = advance(sched_state, CFG.SCHEDULER_STAGES)

    bars.mb_tmem_dealloc.wait(cutlass.Int32(0))
    tmem_dealloc(tmem_ptr_i32, LAYOUT.TOTAL_COLS, CTA_GROUP_KIND)


@cute.jit
def _th_row(sTH, off):
    """TH_KV: 64 consecutive per-key scales from shared memory at float offset ``off`` (16-byte aligned), as one Vector."""
    vals = []
    for j in cutlass.range_constexpr(16):
        v = ld_shared_v4(sTH.subview(off + cutlass.Int32(4 * j)).data_ptr(), cutlass.Float32)
        vals += [v[0], v[1], v[2], v[3]]
    return cutlass.Vector.from_elements(tuple(vals), cutlass.Float32)


@cute.jit
def _th_operand(p, s_arg, th, th_base, chunk: cutlass.Constexpr[int], apply_mask: cutlass.Constexpr[bool]):
    """TH_KV: the PV operand of one 64-key chunk before its rounding, ``mul.rn(p, vs)`` per key, with +0 for a masked
    key (``s_arg == -inf``) whatever its scale."""
    q = vec_mul_vec_pair(p, _th_row(th[0], th_base + cutlass.Int32(CFG.TILE_N + chunk * 64)), 64)
    if cutlass.const_expr(apply_mask):
        q = vec_zero_where_neg_inf(q, s_arg, 64)
    return q


@cute.jit
def _softmax_kv_body_full(
    apply_mask: bool,
    kv_loop,
    tmem_ptr_i32,
    bars,
    q_abs,
    eff_seqlen_kv,
    eff_seqlen_q,
    scale_log2,
    total_max,
    total_max_safe,
    total_sum,
    s_idx,
    s_phase,
    stat_empty_phase,
    leader_cta_id,
    warp_w=None,
    sAlpha=None,
    kv_left=None,
    key_mask_at=None,
    sBiX=None,
    th=None,
):
    """Per-iter kv body for the (single) softmax warp group.

    Compile-time apply_mask (Python bool): True runs tcgen05.ld +
    apply_mask_chunk + software row-max; False the unmasked load + row-max.
    total_max runs in scaled (log2) units and starts at -inf; total_max_safe is
    its 0-substituted companion (see row_max_for_exp2).  ``(s_idx, s_phase)`` is
    the S slot ring cursor (a 2-stage PipelineState, unpacked): S is read from
    and P written to slot ``s_idx``; the cursor advances once per KV tile.

    ``key_mask_at`` (KEY_MASK): ``(key_mask, batch, row)``; the row's four keep words of this tile AND into the band.

    Returns updated (total_max, total_max_safe, total_sum, s_idx, s_phase,
    stat_empty_phase).
    """
    CHUNK = 64
    P_COLS_PER_CHUNK = CHUNK // 2  # fp16/bf16 pack 2 probs per FP32 TMEM cell
    N_CHUNKS = CFG.N_BMM2_CHUNKS
    RESCALE_THRESHOLD = cutlass.Float32(CFG.RESCALE_THRESHOLD)

    if cutlass.const_expr(BI):
        # An absolute chunk starts here: hand the finished chunk's (l, m) to the correction warps (read on this tile's
        # stat_full, before its stat_empty returns the columns) and fold the new chunk from the init state.
        restart = ((kv_loop % cutlass.Int32(BI_CT)) == cutlass.Int32(0)) & (kv_loop != kv_left)
        if restart:
            chunk_stats = cutlass.Vector.from_elements((total_sum[0], total_max), cutlass.Float32)
            nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(tmem_ptr_i32.load() + cutlass.Int32(LAYOUT.STATS_OFF + BI_L_COL), cutlass.Float32), chunk_stats)
            nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
        neg_inf = cutlass.Float32(float("-inf"))
        total_max = cutlass.Float32(arith.select(restart.ir_value(), neg_inf.ir_value(), total_max.ir_value()))
        total_max_safe = cutlass.Float32(arith.select(restart.ir_value(), neg_inf.ir_value(), total_max_safe.ir_value()))
        l_restart = cutlass.Float32(arith.select(restart.ir_value(), cutlass.Float32(0.0).ir_value(), total_sum[0].ir_value()))
        total_sum = cutlass.Vector.from_elements((l_restart, cutlass.Float32(0.0)), cutlass.Float32)

    bars.mb_bmm1_done[s_idx].wait(s_phase)
    th_base = None
    if cutlass.const_expr(TH_KV):
        # This tile's per-key scales: the ring slot of the S slot (same cursor).
        th[1][s_idx].wait(s_phase)
        th_base = cutlass.Int32(TH_SLOT) * (s_idx + cutlass.Int32(RAW_STAGES))

    tmem_base = tmem_ptr_i32.load()
    s_addr_base = tmem_base + s_idx * cutlass.Int32(LAYOUT.S_SLOT_COLS)
    p_addr_base = s_addr_base + cutlass.Int32(LAYOUT.P_IN_SLOT_OFF)
    stats_addr = tmem_base + cutlass.Int32(LAYOUT.STATS_OFF)
    n_chunks_i = cutlass.Int32(N_CHUNKS)

    if cutlass.const_expr(apply_mask or key_mask_at is not None):
        kv_col_base = kv_loop * cutlass.Int32(CFG.TILE_N)
        keep = [None] * N_CHUNKS
        if cutlass.const_expr(key_mask_at is not None):
            km, km_b, km_r = key_mask_at
            w0 = kv_loop * cutlass.Int32(CFG.TILE_N // 32)
            words = [cutlass.Uint32(km[km_b, km_r, w0 + cutlass.Int32(i)]) for i in range(CFG.TILE_N // 32)]
            keep = [tuple(words[c * (CHUNK // 32) : (c + 1) * (CHUNK // 32)]) for c in range(N_CHUNKS)]
        raw_chunks = [
            nvvm.tcgen05_ld(
                "32x32b",
                nvvm.make_tmem_ptr(s_addr_base + cutlass.Int32(c * CHUNK), cutlass.Float32),
                num=CHUNK,
            )
            for c in range(N_CHUNKS)
        ]
        if cutlass.const_expr(TH_KV):
            raw_chunks = [vec_mul_vec_pair(raw_chunks[c], _th_row(th[0], th_base + cutlass.Int32(c * CHUNK)), CHUNK) for c in range(N_CHUNKS)]
        # Bottom-right causal: runtime SKV-SQ diagonal offset (folds out when
        # CFG.BOTTOM_RIGHT is 0 — top-left masking is unchanged).
        causal_diag = eff_seqlen_kv - eff_seqlen_q if cutlass.const_expr(CFG.BOTTOM_RIGHT) else None
        chunks_S = [
            apply_mask_chunk(
                raw_chunks[c],
                q_abs,
                kv_col_base + cutlass.Int32(c * CHUNK),
                eff_seqlen_kv,
                CFG.WINDOW_LEFT,
                CFG.MASK_FLAGS,
                N=CHUNK,
                bottom_right=CFG.BOTTOM_RIGHT,
                causal_diag=causal_diag,
                mask_value=float("-inf"),
                window_right=CFG.WINDOW_RIGHT,
                keep_words=keep[c],
            )
            for c in range(N_CHUNKS)
        ]
        chunks_max = [row_max_reduction(chunks_S[c]) for c in range(N_CHUNKS)]
        reg_S_vec = vec_concat(chunks_S)
        current_max_unscaled = chunks_max[0]
        for m in chunks_max[1:]:
            current_max_unscaled = cute.math.max(current_max_unscaled, m)
    else:
        raw_chunks = [
            nvvm.tcgen05_ld(
                "32x32b",
                nvvm.make_tmem_ptr(s_addr_base + cutlass.Int32(c * CHUNK), cutlass.Float32),
                num=CHUNK,
            )
            for c in range(N_CHUNKS)
        ]
        if cutlass.const_expr(TH_KV):
            raw_chunks = [vec_mul_vec_pair(raw_chunks[c], _th_row(th[0], th_base + cutlass.Int32(c * CHUNK)), CHUNK) for c in range(N_CHUNKS)]
        chunks_max = [row_max_reduction(raw_chunks[c]) for c in range(N_CHUNKS)]
        reg_S_vec = vec_concat(raw_chunks)
        current_max_unscaled = chunks_max[0]
        for m in chunks_max[1:]:
            current_max_unscaled = cute.math.max(current_max_unscaled, m)

    reg_S = RegTile(reg_S_vec, size=CFG.TILE_N)
    if cutlass.const_expr(BI):
        total_max, total_max_safe, alpha = bi_arith.tile_step(total_max, total_max_safe, current_max_unscaled, scale_log2, RESCALE_THRESHOLD)
    else:
        current_max = current_max_unscaled * scale_log2  # -inf when the whole iteration is masked
        # Online softmax with RESCALE_THRESHOLD skip (see d128_f16_multi_q/kernel.py).
        update_cond = (current_max - total_max) > RESCALE_THRESHOLD
        total_max = cutlass.Float32(
            arith.select(
                update_cond.ir_value(),
                current_max.ir_value(),
                total_max.ir_value(),
            )
        )
        new_total_max_safe = row_max_for_exp2(total_max)
        alpha = cute.math.exp2(
            cute.math.min(total_max_safe - new_total_max_safe, cutlass.Float32(0.0)),
            fastmath=True,
        )
        total_max_safe = new_total_max_safe

    if cutlass.const_expr(CFG.PACK_GQA):
        alpha_lane = cute.arch.thread_idx()[0] - cutlass.Int32(CFG.SOFTMAX_WG0_BASE * 32)
        sAlpha.subview(alpha_lane).data_ptr().store(alpha)
        # Every producing lane arrives with release ordering after its shared store.
    else:
        alpha_vec = cutlass.Vector.from_elements((alpha,), cutlass.Float32)
        nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(stats_addr, cutlass.Float32), alpha_vec)
        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
    bars.mb_stat_full[0].arrive()

    if cutlass.const_expr(BI):
        reg_S = RegTile(vec_fma_pair(reg_S_vec, scale_log2, -total_max_safe, CFG.TILE_N), size=CFG.TILE_N)
    else:
        reg_S = reg_S * scale_log2 - total_max_safe

    chunk_S_0 = reg_S[0:CHUNK].vec
    chunk_P_0 = exp2_mixed(chunk_S_0, _E2E_PAIRS[0], CHUNK)
    if cutlass.const_expr(BI):
        if cutlass.const_expr(apply_mask and _E2E_ENABLED):
            chunk_P_0 = vec_zero_where_neg_inf(chunk_P_0, chunk_S_0, CHUNK)
        hoisted_sum = row_sum_sigma(chunk_P_0)
    else:
        hoisted_sum = row_reduction_pair(chunk_P_0)
    chunk_P_0_fp16 = (_th_operand(chunk_P_0, chunk_S_0, th, th_base, 0, apply_mask) if cutlass.const_expr(TH_KV) else chunk_P_0).to(STORAGE_DTYPE)
    nvvm.tcgen05_st(
        "32x32b",
        nvvm.make_tmem_ptr(p_addr_base, cutlass.Float32),
        chunk_P_0_fp16,
    )
    nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
    if cutlass.const_expr(TH_KV and N_CHUNKS == 1):
        th[2][s_idx].arrive()
    bars.mb_bmm2_ready[s_idx * n_chunks_i].arrive(leader_cta_id=leader_cta_id, cta_group=1)

    deferred_P_1 = None
    if cutlass.const_expr(N_CHUNKS == 2):
        chunk_S_1 = reg_S[CHUNK : 2 * CHUNK].vec
        deferred_P_1 = exp2_mixed(chunk_S_1, _E2E_PAIRS[1], CHUNK)
        if cutlass.const_expr(BI and apply_mask and _E2E_ENABLED):
            deferred_P_1 = vec_zero_where_neg_inf(deferred_P_1, chunk_S_1, CHUNK)
        chunk_P_1_fp16 = (_th_operand(deferred_P_1, chunk_S_1, th, th_base, 1, apply_mask) if cutlass.const_expr(TH_KV) else deferred_P_1).to(STORAGE_DTYPE)
        nvvm.tcgen05_st(
            "32x32b",
            nvvm.make_tmem_ptr(
                p_addr_base + cutlass.Int32(P_COLS_PER_CHUNK),
                cutlass.Float32,
            ),
            chunk_P_1_fp16,
        )
        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
        if cutlass.const_expr(TH_KV):
            th[2][s_idx].arrive()
        bars.mb_bmm2_ready[s_idx * n_chunks_i + cutlass.Int32(1)].arrive(leader_cta_id=leader_cta_id, cta_group=1)

    if cutlass.const_expr(BI):
        # l in lane 0 of the pair; lane 1 stays +0, so the row end's total_sum[0] + total_sum[1] is l itself.
        # l = fma(l, alpha, r) as one packed FFMA2 on the (l, +0) pair: a scalar update would serialize the softmax burst.
        tile_pair = cutlass.Vector.from_elements((hoisted_sum + row_sum_sigma(deferred_P_1), cutlass.Float32(0.0)), cutlass.Float32)
        total_sum = vec_fma_vec_pair(total_sum, cutlass.Vector.from_elements((alpha, alpha), cutlass.Float32), tile_pair)
    else:
        new_p_sum_pair = hoisted_sum
        if cutlass.const_expr(N_CHUNKS == 2):
            new_p_sum_pair = new_p_sum_pair + row_reduction_pair(deferred_P_1)
        alpha_pair = cutlass.Vector.from_elements((alpha, alpha), cutlass.Float32)
        total_sum = total_sum * alpha_pair + new_p_sum_pair

    bars.mb_stat_empty[0].wait(stat_empty_phase)
    stat_empty_phase = stat_empty_phase ^ 1

    s_next = advance(PipelineState(idx=s_idx, phase=s_phase), LAYOUT.S_STAGES)
    return total_max, total_max_safe, total_sum, s_next.idx, s_next.phase, stat_empty_phase


@cute.jit
def _softmax_kv_body(
    apply_mask: bool,
    kv_loop,
    tmem_ptr_i32,
    bars,
    q_abs,
    eff_seqlen_kv,
    eff_seqlen_q,
    scale_log2,
    total_max,
    total_max_safe,
    total_sum,
    s_idx,
    s_phase,
    stat_empty_phase,
    leader_cta_id,
    warp_w=None,
    sAlpha=None,
    kv_left=None,
    key_mask_at=None,
    sBiX=None,
    th=None,
):
    # Experimental narrow scope: every lane of this warp is outside live Q.
    # MMA and correction still consume its zero P rows and alpha=1, and all
    # lanes participate in the exact same barriers as the ordinary path.
    dead_warp = cutlass.Int32(0)
    if cutlass.const_expr(_SKIP_DEAD_Q_WARPS):
        lane = cute.arch.thread_idx()[0] % cutlass.Int32(32)
        first_q = cute.arch.make_warp_uniform(q_abs - lane // cutlass.Int32(HEADS_PER_TILE))
        dead_warp = cutlass.Int32(first_q >= eff_seqlen_q)
    if dead_warp != 0:
        bars.mb_bmm1_done[s_idx].wait(s_phase)
        tmem_base = tmem_ptr_i32.load()
        p_addr_base = tmem_base + s_idx * cutlass.Int32(LAYOUT.S_SLOT_COLS) + cutlass.Int32(LAYOUT.P_IN_SLOT_OFF)
        alpha_lane = cute.arch.thread_idx()[0] - cutlass.Int32(CFG.SOFTMAX_WG0_BASE * 32)
        sAlpha.subview(alpha_lane).data_ptr().store(cutlass.Float32(1.0))
        bars.mb_stat_full[0].arrive()
        if cutlass.const_expr(TH_KV):
            th[2][s_idx].arrive()
        zero = cutlass.Vector.from_elements(tuple(cutlass.Float32(0.0) for _ in range(64)), cutlass.Float32).to(STORAGE_DTYPE)
        for c in cutlass.range_constexpr(CFG.N_BMM2_CHUNKS):
            nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(p_addr_base + cutlass.Int32(c * 32), cutlass.Float32), zero)
            nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
            bars.mb_bmm2_ready[s_idx * cutlass.Int32(CFG.N_BMM2_CHUNKS) + cutlass.Int32(c)].arrive(leader_cta_id=leader_cta_id, cta_group=1)
        bars.mb_stat_empty[0].wait(stat_empty_phase)
        stat_empty_phase = stat_empty_phase ^ 1
        s_next = advance(PipelineState(idx=s_idx, phase=s_phase), LAYOUT.S_STAGES)
        s_idx, s_phase = s_next.idx, s_next.phase
    else:
        total_max, total_max_safe, total_sum, s_idx, s_phase, stat_empty_phase = _softmax_kv_body_full(
            apply_mask,
            kv_loop,
            tmem_ptr_i32,
            bars,
            q_abs,
            eff_seqlen_kv,
            eff_seqlen_q,
            scale_log2,
            total_max,
            total_max_safe,
            total_sum,
            s_idx,
            s_phase,
            stat_empty_phase,
            leader_cta_id,
            warp_w,
            sAlpha,
            kv_left,
            key_mask_at,
            **({"th": th} if TH_KV else {}),
        )
    return total_max, total_max_safe, total_sum, s_idx, s_phase, stat_empty_phase


@cute.jit
def _softmax_kv_body_quad(
    apply_mask: bool,
    kv_loop,
    tmem_ptr_i32,
    bars,
    q_abs,
    eff_seqlen_kv,
    eff_seqlen_q,
    scale_log2,
    total_max,
    total_max_safe,
    total_sum,
    s_idx,
    s_phase,
    stat_empty_phase,
    leader_cta_id,
    warp_w,
    sAlpha=None,
    kv_left=None,
    sBiX=None,
):
    """Per-iter kv body of the quadrant-cooperative softmax (see QUAD): this warp's two 16-column pieces of the S tile (keys 16w.. and 64+16w..), its
    own online softmax over them, and its quarter of P -- zeros in the other three 8-word blocks of each 32-word P chunk, so the PV MMA's partial over
    this quadrant covers exactly these keys.  The alpha / stats handshake and the two bmm2_ready chunks are the base body's."""
    PIECE = QUAD_PIECE
    CHUNK = 64
    P_COLS_PER_CHUNK = CHUNK // 2
    RESCALE_THRESHOLD = cutlass.Float32(CFG.RESCALE_THRESHOLD)

    bars.mb_bmm1_done[s_idx].wait(s_phase)

    tmem_base = tmem_ptr_i32.load()
    s_addr_base = tmem_base + s_idx * cutlass.Int32(LAYOUT.S_SLOT_COLS)
    p_addr_base = s_addr_base + cutlass.Int32(LAYOUT.P_IN_SLOT_OFF)
    stats_addr = tmem_base + cutlass.Int32(LAYOUT.STATS_OFF)
    n_chunks_i = cutlass.Int32(CFG.N_BMM2_CHUNKS)
    piece_col = warp_w * cutlass.Int32(PIECE)

    raw_pieces = [
        nvvm.tcgen05_ld(
            "32x32b",
            nvvm.make_tmem_ptr(s_addr_base + piece_col + cutlass.Int32(p * CHUNK), cutlass.Float32),
            num=PIECE,
        )
        for p in range(2)
    ]
    if cutlass.const_expr(apply_mask):
        kv_col_base = kv_loop * cutlass.Int32(CFG.TILE_N)
        causal_diag = eff_seqlen_kv - eff_seqlen_q if cutlass.const_expr(CFG.BOTTOM_RIGHT) else None
        pieces_S = [
            apply_mask_chunk(
                raw_pieces[p],
                q_abs,
                kv_col_base + piece_col + cutlass.Int32(p * CHUNK),
                eff_seqlen_kv,
                CFG.WINDOW_LEFT,
                CFG.MASK_FLAGS,
                N=PIECE,
                bottom_right=CFG.BOTTOM_RIGHT,
                causal_diag=causal_diag,
                mask_value=float("-inf"),
                window_right=CFG.WINDOW_RIGHT,
            )
            for p in range(2)
        ]
    else:
        pieces_S = raw_pieces
    current_max_unscaled = cute.math.max(row_max_reduction(pieces_S[0]), row_max_reduction(pieces_S[1]))
    reg_S = RegTile(vec_concat(pieces_S), size=2 * PIECE)
    current_max = current_max_unscaled * scale_log2  # -inf when the whole iteration is masked

    update_cond = (current_max - total_max) > RESCALE_THRESHOLD
    total_max = cutlass.Float32(
        arith.select(
            update_cond.ir_value(),
            current_max.ir_value(),
            total_max.ir_value(),
        )
    )
    new_total_max_safe = row_max_for_exp2(total_max)
    alpha = cute.math.exp2(
        cute.math.min(total_max_safe - new_total_max_safe, cutlass.Float32(0.0)),
        fastmath=True,
    )
    total_max_safe = new_total_max_safe

    if cutlass.const_expr(CFG.PACK_GQA):
        alpha_lane = cute.arch.thread_idx()[0] - cutlass.Int32(CFG.SOFTMAX_WG0_BASE * 32)
        sAlpha.subview(alpha_lane).data_ptr().store(alpha)
        # Every producing lane arrives with release ordering after its shared store.
    else:
        alpha_vec = cutlass.Vector.from_elements((alpha,), cutlass.Float32)
        nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(stats_addr, cutlass.Float32), alpha_vec)
        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
    bars.mb_stat_full[0].arrive()

    reg_S = reg_S * scale_log2 - total_max_safe

    zeros_piece = cutlass.Vector.from_elements(tuple(STORAGE_DTYPE(0.0) for _ in range(PIECE)), STORAGE_DTYPE)
    new_p_sum_pair = None
    for p in cutlass.range_constexpr(2):
        piece_P = cute.math.exp2(reg_S[p * PIECE : (p + 1) * PIECE].vec, fastmath=True)
        piece_sum = row_reduction_pair(piece_P)
        piece_fp16 = piece_P.to(STORAGE_DTYPE)
        blocks = [
            cutlass.Vector(
                arith.select((warp_w == cutlass.Int32(b)).ir_value(), piece_fp16.ir_value(), zeros_piece.ir_value()),
                dtype=STORAGE_DTYPE,
            )
            for b in range(4)
        ]
        nvvm.tcgen05_st(
            "32x32b",
            nvvm.make_tmem_ptr(p_addr_base + cutlass.Int32(p * P_COLS_PER_CHUNK), cutlass.Float32),
            vec_concat(blocks),
        )
        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
        bars.mb_bmm2_ready[s_idx * n_chunks_i + cutlass.Int32(p)].arrive(leader_cta_id=leader_cta_id, cta_group=1)
        new_p_sum_pair = piece_sum if new_p_sum_pair is None else new_p_sum_pair + piece_sum

    alpha_pair = cutlass.Vector.from_elements((alpha, alpha), cutlass.Float32)
    total_sum = total_sum * alpha_pair + new_p_sum_pair

    bars.mb_stat_empty[0].wait(stat_empty_phase)
    stat_empty_phase = stat_empty_phase ^ 1

    s_next = advance(PipelineState(idx=s_idx, phase=s_phase), LAYOUT.S_STAGES)
    return total_max, total_max_safe, total_sum, s_next.idx, s_next.phase, stat_empty_phase


# sBiX word offsets (BI_QUAD): block maxima [w][row], block sums [w][row], then warps 1-3's P blocks as
# [w - 1][quarter][row][4 words], so the eight rows of each 128-byte shared-memory phase are contiguous.
_BIX_MAX = 0
_BIX_SUM = 4 * QUAD_ROWS
_BIX_P = 8 * QUAD_ROWS


@cute.jit
def _softmax_kv_body_bi_quad(
    apply_mask: bool,
    kv_loop,
    tmem_ptr_i32,
    bars,
    q_abs,
    eff_seqlen_kv,
    eff_seqlen_q,
    scale_log2,
    total_max,
    total_max_safe,
    total_sum,
    s_idx,
    s_phase,
    stat_empty_phase,
    leader_cta_id,
    warp_w,
    sAlpha=None,
    kv_left=None,
    key_mask_at=None,
    sBiX=None,
):
    """Per-iter kv body of the batch-invariant quadrant placement (see BI_QUAD): the row step of
    ``_softmax_kv_body_full`` under BI, with the exponentials of key block ``warp_w`` on this warp.

    Every warp holds the same live rows (lane = row), so the row's max, tile step, l and m are computed identically in
    all four; the block maxima and sigma block sums cross through ``sBiX`` behind two named barriers, and warp 0 writes
    the row's P (its own block and the three loaded ones) as the two 64-key chunks the PV MMA reads."""
    CHUNK = 64
    P_COLS_PER_CHUNK = CHUNK // 2
    BLOCK = BI_QUAD_BLOCK
    WG_THREADS = 32 * CFG.SOFTMAX_WG_WARPS
    RESCALE_THRESHOLD = cutlass.Float32(CFG.RESCALE_THRESHOLD)
    lane = cute.arch.thread_idx()[0] % cutlass.Int32(32)

    # The chunk restart of _softmax_kv_body_full, on the state every warp holds.
    restart = ((kv_loop % cutlass.Int32(BI_CT)) == cutlass.Int32(0)) & (kv_loop != kv_left)
    if restart:
        chunk_stats = cutlass.Vector.from_elements((total_sum[0], total_max), cutlass.Float32)
        nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(tmem_ptr_i32.load() + cutlass.Int32(LAYOUT.STATS_OFF + BI_L_COL), cutlass.Float32), chunk_stats)
        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
    neg_inf = cutlass.Float32(float("-inf"))
    total_max = cutlass.Float32(arith.select(restart.ir_value(), neg_inf.ir_value(), total_max.ir_value()))
    total_max_safe = cutlass.Float32(arith.select(restart.ir_value(), neg_inf.ir_value(), total_max_safe.ir_value()))
    l_restart = cutlass.Float32(arith.select(restart.ir_value(), cutlass.Float32(0.0).ir_value(), total_sum[0].ir_value()))
    total_sum = cutlass.Vector.from_elements((l_restart, cutlass.Float32(0.0)), cutlass.Float32)

    bars.mb_bmm1_done[s_idx].wait(s_phase)

    tmem_base = tmem_ptr_i32.load()
    s_addr_base = tmem_base + s_idx * cutlass.Int32(LAYOUT.S_SLOT_COLS)
    p_addr_base = s_addr_base + cutlass.Int32(LAYOUT.P_IN_SLOT_OFF)
    stats_addr = tmem_base + cutlass.Int32(LAYOUT.STATS_OFF)
    n_chunks_i = cutlass.Int32(CFG.N_BMM2_CHUNKS)
    col0 = warp_w * cutlass.Int32(BLOCK)

    blk_S = nvvm.tcgen05_ld("32x32b", nvvm.make_tmem_ptr(s_addr_base + col0, cutlass.Float32), num=BLOCK)
    if cutlass.const_expr(apply_mask or key_mask_at is not None):
        keep = None
        if cutlass.const_expr(key_mask_at is not None):
            # This warp's key block: its BLOCK // 32 keep words of the tile.
            km, km_b, km_r = key_mask_at
            w0 = kv_loop * cutlass.Int32(CFG.TILE_N // 32) + warp_w * cutlass.Int32(BLOCK // 32)
            keep = tuple(cutlass.Uint32(km[km_b, km_r, w0 + cutlass.Int32(i)]) for i in range(BLOCK // 32))
        causal_diag = eff_seqlen_kv - eff_seqlen_q if cutlass.const_expr(CFG.BOTTOM_RIGHT) else None
        blk_S = apply_mask_chunk(
            blk_S,
            q_abs,
            kv_loop * cutlass.Int32(CFG.TILE_N) + col0,
            eff_seqlen_kv,
            CFG.WINDOW_LEFT,
            CFG.MASK_FLAGS,
            N=BLOCK,
            bottom_right=CFG.BOTTOM_RIGHT,
            causal_diag=causal_diag,
            mask_value=float("-inf"),
            window_right=CFG.WINDOW_RIGHT,
            keep_words=keep,
        )

    # The row's raw max: max is exact, so the four block maxima fold to the full-row value.
    sBiX.subview(cutlass.Int32(_BIX_MAX) + warp_w * cutlass.Int32(QUAD_ROWS) + lane).data_ptr().store(row_max_reduction(blk_S))
    nvvm.barrier_cta_sync(barrier_id=BI_QUAD_BAR_MAX, thread_count=WG_THREADS)
    blk_max = [sBiX.subview(cutlass.Int32(_BIX_MAX + w * QUAD_ROWS) + lane).data_ptr().load() for w in range(4)]
    current_max_unscaled = cute.math.max(cute.math.max(blk_max[0], blk_max[1]), cute.math.max(blk_max[2], blk_max[3]))

    total_max, total_max_safe, alpha = bi_arith.tile_step(total_max, total_max_safe, current_max_unscaled, scale_log2, RESCALE_THRESHOLD)
    if cutlass.const_expr(CFG.PACK_GQA):
        alpha_lane = cute.arch.thread_idx()[0] - cutlass.Int32(CFG.SOFTMAX_WG0_BASE * 32)
        sAlpha.subview(alpha_lane).data_ptr().store(alpha)
    else:
        alpha_vec = cutlass.Vector.from_elements((alpha,), cutlass.Float32)
        nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(stats_addr, cutlass.Float32), alpha_vec)
        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
    bars.mb_stat_full[0].arrive()

    blk_P = exp2_mixed(vec_fma_pair(blk_S, scale_log2, -total_max_safe, BLOCK), frozenset(), BLOCK)
    blk_h = blk_P.to(STORAGE_DTYPE)
    sBiX.subview(cutlass.Int32(_BIX_SUM) + warp_w * cutlass.Int32(QUAD_ROWS) + lane).data_ptr().store(row_sum_sigma(blk_P))
    if warp_w != cutlass.Int32(0):
        words = blk_h.bitcast(cutlass.Float32)
        for q in cutlass.range_constexpr(BI_QUAD_WORDS // 4):
            off = cutlass.Int32(_BIX_P) + (
                ((warp_w - cutlass.Int32(1)) * cutlass.Int32(4) + cutlass.Int32(q)) * cutlass.Int32(QUAD_ROWS) + lane
            ) * cutlass.Int32(4)
            st_shared_v4(sBiX.subview(off).data_ptr(), (words[4 * q], words[4 * q + 1], words[4 * q + 2], words[4 * q + 3]), cutlass.Float32)
    nvvm.barrier_cta_sync(barrier_id=BI_QUAD_BAR_SUM, thread_count=WG_THREADS)

    # r = (b0 + b1) + (b2 + b3): the sigma tree of the 128-key row, cut at its block boundaries.
    blk_sum = [sBiX.subview(cutlass.Int32(_BIX_SUM + w * QUAD_ROWS) + lane).data_ptr().load() for w in range(4)]
    tile_pair = cutlass.Vector.from_elements(((blk_sum[0] + blk_sum[1]) + (blk_sum[2] + blk_sum[3]), cutlass.Float32(0.0)), cutlass.Float32)
    total_sum = vec_fma_vec_pair(total_sum, cutlass.Vector.from_elements((alpha, alpha), cutlass.Float32), tile_pair)

    if warp_w == cutlass.Int32(0):
        blocks = [blk_h]
        for w in cutlass.range_constexpr(1, 4):
            vals = []
            for q in cutlass.range_constexpr(BI_QUAD_WORDS // 4):
                off = cutlass.Int32(_BIX_P + ((w - 1) * 4 + q) * QUAD_ROWS * 4) + lane * cutlass.Int32(4)
                v = ld_shared_v4(sBiX.subview(off).data_ptr(), cutlass.Float32)
                vals.extend(cutlass.Float32(v[i]) for i in range(4))
            blocks.append(cutlass.Vector.from_elements(tuple(vals), cutlass.Float32).bitcast(STORAGE_DTYPE))
        for c in cutlass.range_constexpr(2):
            nvvm.tcgen05_st(
                "32x32b",
                nvvm.make_tmem_ptr(p_addr_base + cutlass.Int32(c * P_COLS_PER_CHUNK), cutlass.Float32),
                vec_concat([blocks[2 * c], blocks[2 * c + 1]]),
            )
            nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
    for c in cutlass.range_constexpr(2):
        bars.mb_bmm2_ready[s_idx * n_chunks_i + cutlass.Int32(c)].arrive(leader_cta_id=leader_cta_id, cta_group=1)

    bars.mb_stat_empty[0].wait(stat_empty_phase)
    stat_empty_phase = stat_empty_phase ^ 1

    s_next = advance(PipelineState(idx=s_idx, phase=s_phase), LAYOUT.S_STAGES)
    return total_max, total_max_safe, total_sum, s_next.idx, s_next.phase, stat_empty_phase


_SKIP_DEAD_Q_WARPS = (
    CFG.PAGED_KV and CFG.PACK_GQA and CFG.TILE_K == 128 and CFG.TILE_O == 128 and (not CFG.THD_VARLEN or (bool(CFG.BOTTOM_RIGHT) and 32 % HEADS_PER_TILE == 0))
)
_softmax_step = (
    _softmax_kv_body_bi_quad if BI_QUAD else _softmax_kv_body_quad if QUAD_MERGE else (_softmax_kv_body if _SKIP_DEAD_Q_WARPS else _softmax_kv_body_full)
)


@cute.jit
def _softmax_warp_group(
    seqlen_q,
    seqlen_kv,
    scale_log2: cutlass.Float32,
    tmem_ptr_i32,
    bars,
    sched,
    seq_kv_lens_tensor,
    seq_q_lens_addr,
    n_q_supers,
    n_qh,
    n_batch,
    leader_cta_id,
    cta_in_pair,
    qh_per_kh,
    sAlpha=None,
    key_mask=None,
    sBiX=None,
    th=None,
    n_splits=None,
):
    """The softmax warp group: online softmax per kv iter over the 128 x 128 S tile.

    Each lane owns one row; publishes alpha to correction, writes P to the S
    slot tail, fires bmm2_ready[chunk]; end of tile publishes (max, sum).
    """
    # Wait on MMA's TMEM-publish named barrier BEFORE any tmem_ptr_i32.load().
    nvvm.barrier_cta_sync(barrier_id=1, thread_count=32 * (CFG.SOFTMAX_WARPGROUPS * CFG.SOFTMAX_WG_WARPS + 1))

    NEG_INF = cutlass.Float32(float("-inf"))

    # Phase trackers persist across tile boundaries (barriers don't reset).
    # S slot ring cursor (consumer of bmm1_done): idx / phase, 2 stages.
    s_idx = cutlass.Int32(0)
    s_phase = cutlass.Int32(0)
    stat_empty_phase = cutlass.Int32(1)  # bootstrap pre-armed at phase 1 so first wait passes immediately
    epilogue_state = cutlass.Int32(1)

    total_max = NEG_INF
    total_max_safe = NEG_INF
    total_sum = cutlass.Vector.from_elements(
        (cutlass.Float32(0.0), cutlass.Float32(0.0)),
        cutlass.Float32,
    )

    q_super_idx, head_idx, batch_idx, split_idx = _decode_initial_split(
        sched.bidx_init,
        sched.bidy_init,
        sched.bidz_init,
        cta_in_pair,
        n_q_supers,
        n_qh,
        n_batch,
        seq_kv_lens_tensor,
        qh_per_kh,
        seqlen_kv,
        n_splits=n_splits,
    )
    is_valid_tile = cutlass.Int32(1)
    sched_state = PipelineState.start()

    eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
    eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
    bounds = _bounds_for_tile_split(
        q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx, split_idx, HEADS_PER_TILE, n_splits=n_splits
    )

    tid_in_wg = cute.arch.thread_idx()[0] - cutlass.Int32(CFG.SOFTMAX_WG0_BASE * 32)
    warp_w = cute.arch.make_warp_uniform(tid_in_wg // cutlass.Int32(32))

    while is_valid_tile > cutlass.Int32(0):
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE)

        # Top-of-tile mb_o_empty wait: without it softmax can race into the
        # next tile while TMA-STG is still draining the prior tile's O slot.
        bars.mb_o_empty[0].wait(epilogue_state)
        epilogue_state = epilogue_state ^ cutlass.Int32(1)

        total_max = NEG_INF
        total_max_safe = NEG_INF
        total_sum = cutlass.Vector.from_elements(
            (cutlass.Float32(0.0), cutlass.Float32(0.0)),
            cutlass.Float32,
        )
        # PackGQA: q_abs is the row's TOKEN index (row // G).
        q_row_id = tid_in_wg
        if cutlass.const_expr(QUAD):
            q_row_id = tid_in_wg % cutlass.Int32(QUAD_ROWS)
        q_abs = q_super_idx * cutlass.Int32(TOKENS_PER_TILE) + (q_row_id // cutlass.Int32(HEADS_PER_TILE))
        bars.mb_stat_empty[0].wait(stat_empty_phase)
        stat_empty_phase = stat_empty_phase ^ 1
        # 3-segment kv loop: LEFT-masked / fully-unmasked / RIGHT-masked.
        if cutlass.const_expr(KEY_MASK):
            if cutlass.const_expr(CFG.THD_VARLEN):
                # THD: the mask keeps its padded (B, S_q_max, W) form and seqlen_q is the packed capacity, so rows past the
                # request's own length read its last row's words (never stored). The request's length and row are read
                # for live units only: a dead unit (batch_idx == n_batch) walks no key tile and keeps row 0 of the last request.
                km_b = n_batch - cutlass.Int32(1)
                km_r = cutlass.Int32(0)
                if batch_idx < n_batch:
                    _cu = cutlass.make_array_view(seq_kv_lens_tensor)
                    km_s_q = cutlass.Int32(_cu[n_batch + batch_idx + cutlass.Int32(1)]) - cutlass.Int32(_cu[n_batch + batch_idx])
                    km_b = batch_idx
                    km_r = cute.math.max(cute.math.min(q_abs, km_s_q - cutlass.Int32(1)), cutlass.Int32(0))
                key_mask_at = (key_mask, km_b, km_r)
            else:
                # Rows past S_q read the last row's words (their results are never stored).
                key_mask_at = (key_mask, batch_idx, cute.math.min(q_abs, seqlen_q - cutlass.Int32(1)))
            for kv_loop in cutlass.range(bounds.left, bounds.right, 1, unroll=1):
                total_max, total_max_safe, total_sum, s_idx, s_phase, stat_empty_phase = _softmax_step(
                    True,
                    kv_loop,
                    tmem_ptr_i32,
                    bars,
                    q_abs,
                    eff_seqlen_kv,
                    eff_seqlen_q,
                    scale_log2,
                    total_max,
                    total_max_safe,
                    total_sum,
                    s_idx,
                    s_phase,
                    stat_empty_phase,
                    leader_cta_id,
                    warp_w,
                    sAlpha,
                    kv_left=bounds.left,
                    key_mask_at=key_mask_at,
                    sBiX=sBiX,
                )
        elif cutlass.const_expr(CFG.MASK_FLAGS == MASK_NONE):
            for kv_loop in cutlass.range(bounds.left, bounds.right, 1, unroll=1):
                total_max, total_max_safe, total_sum, s_idx, s_phase, stat_empty_phase = _softmax_step(
                    False,
                    kv_loop,
                    tmem_ptr_i32,
                    bars,
                    q_abs,
                    eff_seqlen_kv,
                    eff_seqlen_q,
                    scale_log2,
                    total_max,
                    total_max_safe,
                    total_sum,
                    s_idx,
                    s_phase,
                    stat_empty_phase,
                    leader_cta_id,
                    warp_w,
                    sAlpha,
                    kv_left=bounds.left,
                    sBiX=sBiX,
                    **({"th": th} if TH_KV else {}),
                )
        else:
            for kv_loop in cutlass.range(bounds.left, bounds.unmasked_lo, 1, unroll=1):
                total_max, total_max_safe, total_sum, s_idx, s_phase, stat_empty_phase = _softmax_step(
                    True,
                    kv_loop,
                    tmem_ptr_i32,
                    bars,
                    q_abs,
                    eff_seqlen_kv,
                    eff_seqlen_q,
                    scale_log2,
                    total_max,
                    total_max_safe,
                    total_sum,
                    s_idx,
                    s_phase,
                    stat_empty_phase,
                    leader_cta_id,
                    warp_w,
                    sAlpha,
                    kv_left=bounds.left,
                    sBiX=sBiX,
                    **({"th": th} if TH_KV else {}),
                )
            for kv_loop in cutlass.range(bounds.unmasked_lo, bounds.unmasked_hi, 1, unroll=1):
                total_max, total_max_safe, total_sum, s_idx, s_phase, stat_empty_phase = _softmax_step(
                    False,
                    kv_loop,
                    tmem_ptr_i32,
                    bars,
                    q_abs,
                    eff_seqlen_kv,
                    eff_seqlen_q,
                    scale_log2,
                    total_max,
                    total_max_safe,
                    total_sum,
                    s_idx,
                    s_phase,
                    stat_empty_phase,
                    leader_cta_id,
                    warp_w,
                    sAlpha,
                    kv_left=bounds.left,
                    sBiX=sBiX,
                    **({"th": th} if TH_KV else {}),
                )
            for kv_loop in cutlass.range(bounds.unmasked_hi, bounds.right, 1, unroll=1):
                total_max, total_max_safe, total_sum, s_idx, s_phase, stat_empty_phase = _softmax_step(
                    True,
                    kv_loop,
                    tmem_ptr_i32,
                    bars,
                    q_abs,
                    eff_seqlen_kv,
                    eff_seqlen_q,
                    scale_log2,
                    total_max,
                    total_max_safe,
                    total_sum,
                    s_idx,
                    s_phase,
                    stat_empty_phase,
                    leader_cta_id,
                    warp_w,
                    sAlpha,
                    kv_left=bounds.left,
                    sBiX=sBiX,
                    **({"th": th} if TH_KV else {}),
                )

        # End-of-kv: publish (total_max, total_sum_final) to TMEM Stats — corr reads it for LSE.
        total_sum_scalar = total_sum[0] + total_sum[1]

        stats_addr_epi = tmem_ptr_i32.load() + cutlass.Int32(LAYOUT.STATS_OFF)
        stats_vec_epi = cutlass.Vector.from_elements((total_max_safe, total_sum_scalar), cutlass.Float32)
        if cutlass.const_expr(BI):
            # (m_safe, l, m, pad): the row's last chunk for the correction warps' final merge (tcgen05 widths are powers of 2).
            stats_vec_epi = cutlass.Vector.from_elements((total_max_safe, total_sum_scalar, total_max, total_max), cutlass.Float32)
        nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(stats_addr_epi, cutlass.Float32), stats_vec_epi)
        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
        bars.mb_stat_full[0].arrive()

        wait(sched.mb_scheduler.subview(sched_state.idx), sched_state.phase)
        nxt_q, nxt_hb, nxt_v = read_clc_payload(sched, sched_state.idx * cutlass.Int32(8))
        nxt_q = cute.arch.make_warp_uniform(nxt_q)
        nxt_hb = cute.arch.make_warp_uniform(nxt_hb)
        nxt_v = cute.arch.make_warp_uniform(nxt_v)
        q_super_idx, head_idx, batch_idx, split_idx = _decode_payload_split(
            nxt_q,
            nxt_hb,
            cta_in_pair,
            n_q_supers,
            n_qh,
            n_batch,
            seq_kv_lens_tensor,
            qh_per_kh,
            seqlen_kv,
            n_splits=n_splits,
        )
        is_valid_tile = nxt_v & cutlass.Int32(1)
        sched_state = advance(sched_state, CFG.SCHEDULER_STAGES)
        eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
        eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
        bounds = _bounds_for_tile_split(
            q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx, split_idx, HEADS_PER_TILE, n_splits=n_splits
        )


@cute.jit
def _o_scaled(x, o_scale):
    """``mul.rn(x, o_scale)`` under O_SCALE (the batch-invariant term's one V-descale multiply), else ``x``."""
    return fp_rn.mul(x, o_scale) if cutlass.const_expr(O_SCALE) else x


@cute.jit
def _store_o_tile_direct(
    o_out,
    tmem_base,
    tmem_o_off,
    inv_sum,
    row_zero,
    row_valid,
    o_batch,
    q_row,
    row_head,
    tile_o: cutlass.Constexpr[int],
    chunk: cutlass.Constexpr[int],
    bi_regs=None,
    o_scale=None,
) -> None:
    """Store one Q row's FINAL half-precision O straight from TMEM to the output tensor (one lane = one row).

    ``bi_regs``: the batch-invariant class's merged row in registers, stored as ``O * inv + 0`` in place of the TMEM tile.

    The staged path casts into the SMEM O tile and TMA-stores it, which holds the Q u O slab until the store drained; here the accumulator
    goes to global by itself so the slab is free as soon as BMM1 consumed Q (early Q release).  A tile row is 128 B (d64) or 256 B (d128):
    sixteen-byte vector stores when the row address is aligned, bounded scalar stores otherwise (an envelope flavor's tile is wider than
    the tensor's d_v, and a caller's strides may be unaligned -- legal for the TMA path only when 16-byte aligned too, but this helper
    does not rely on it).  ``row_zero`` selects zeros instead of the scaled accumulator (a dead / trimmed / empty-tile row).
    """
    oo = cutlass.make_array_view(o_out)
    d_v = cutlass.const_expr(o_out.shape[3])
    pair_fmt = "bf16x2" if cutlass.const_expr(CFG.DTYPE_QKV == 2) else "f16x2"
    grouped = load_o_chunks_grouped(tmem_base, tmem_o_off, tile_o, chunk, 4) if cutlass.const_expr(tile_o <= 64 and bi_regs is None) else None
    for blk in cutlass.range_constexpr(tile_o // chunk):
        if cutlass.const_expr(bi_regs is not None):
            vals = cutlass.Vector.from_elements(tuple(bi_regs[blk * chunk + i] for i in range(chunk)), cutlass.Float32)
        elif cutlass.const_expr(grouped is None):
            addr = tmem_base + cutlass.Int32(tmem_o_off + blk * chunk)
            vals = nvvm.tcgen05_ld("32x32b", nvvm.make_tmem_ptr(addr, cutlass.Float32), num=chunk)
            nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
        else:
            vals = grouped[blk]
        if cutlass.const_expr(bi_regs is not None and O_SCALE):
            scaled = vec_scale_add_zero(vec_scale_pair(vals, inv_sum, chunk), o_scale, chunk)
        elif cutlass.const_expr(bi_regs is not None):
            scaled = vec_scale_add_zero(vals, inv_sum, chunk)
        else:
            scaled = vals * inv_sum
        if row_valid:
            row_ptr = oo.data_ptr((o_batch, q_row, row_head, 0))
            vec_ok = cutlass.Boolean(False)
            if cutlass.const_expr(d_v % 8 == 0 and chunk % 8 == 0 and o_out.stride[3] == 1):
                vec_ok = (row_ptr.toint(cutlass.Int64) & cutlass.Int64(15)) == cutlass.Int64(0)
            if vec_ok:
                for group in cutlass.range_constexpr(chunk // 8):
                    if cutlass.const_expr(blk * chunk + group * 8 < d_v):
                        v = [
                            cutlass.Float32(arith.select(row_zero.ir_value(), cutlass.Float32(0.0).ir_value(), scaled[group * 8 + j].ir_value()))
                            for j in range(8)
                        ]
                        w01, w23 = nvvm.inline_ptx(
                            f"cvt.rn.{pair_fmt}.f32 $0, $3, $2;\ncvt.rn.{pair_fmt}.f32 $1, $5, $4;",
                            write_only_types=[cutlass.Int32, cutlass.Int32],
                            read_only_args=[v[0], v[1], v[2], v[3]],
                        )
                        w45, w67 = nvvm.inline_ptx(
                            f"cvt.rn.{pair_fmt}.f32 $0, $3, $2;\ncvt.rn.{pair_fmt}.f32 $1, $5, $4;",
                            write_only_types=[cutlass.Int32, cutlass.Int32],
                            read_only_args=[v[4], v[5], v[6], v[7]],
                        )
                        st_global_v4(row_ptr.toint(cutlass.Int64) + cutlass.Int64((blk * chunk + group * 8) * 2), (w01, w23, w45, w67), cutlass.Int32)
            else:
                for j in cutlass.range_constexpr(chunk):
                    if cutlass.const_expr(blk * chunk + j < d_v):
                        oo[o_batch, q_row, row_head, cutlass.Int32(blk * chunk + j)] = cutlass.Float32(
                            arith.select(row_zero.ir_value(), cutlass.Float32(0.0).ir_value(), scaled[j].ir_value())
                        ).to(STORAGE_DTYPE)


@cute.jit
def _store_fp32_partial_pairs(
    o, tmem_base, offset, inv_sum, row_dead, row_live, batch, row, head, tile_o: cutlass.Constexpr[int], chunk: cutlass.Constexpr[int]
):
    # Pair adjacent TMEM rows: the even lane writes columns 0:4 and the odd
    # lane writes 4:8 of each row. Together their 16-byte stores fill a
    # 32-byte sector without shared scratch or an additional handoff.
    lane = cute.arch.thread_idx()[0] % cutlass.Int32(32)
    odd = (lane & cutlass.Int32(1)) != cutlass.Int32(0)
    partner = lane ^ cutlass.Int32(1)
    other_row = nvvm.shfl_sync(0xFFFFFFFF, row, partner, 31, kind=nvvm.Shfl.IDX)
    other_head = nvvm.shfl_sync(0xFFFFFFFF, head, partner, 31, kind=nvvm.Shfl.IDX)
    live_i = cutlass.Int32(arith.select(row_live.ir_value(), cutlass.Int32(1).ir_value(), cutlass.Int32(0).ir_value()))
    other_live = nvvm.shfl_sync(0xFFFFFFFF, live_i, partner, 31, kind=nvvm.Shfl.IDX)
    row0 = cutlass.Int32(arith.select(odd.ir_value(), other_row.ir_value(), row.ir_value()))
    row1 = cutlass.Int32(arith.select(odd.ir_value(), row.ir_value(), other_row.ir_value()))
    head0 = cutlass.Int32(arith.select(odd.ir_value(), other_head.ir_value(), head.ir_value()))
    head1 = cutlass.Int32(arith.select(odd.ir_value(), head.ir_value(), other_head.ir_value()))
    live0 = cutlass.Int32(arith.select(odd.ir_value(), other_live.ir_value(), live_i.ir_value()))
    live1 = cutlass.Int32(arith.select(odd.ir_value(), live_i.ir_value(), other_live.ir_value()))
    op = cutlass.make_array_view(o)
    for blk in cutlass.range_constexpr(tile_o // chunk):
        vals = nvvm.tcgen05_ld("32x32b", nvvm.make_tmem_ptr(tmem_base + cutlass.Int32(offset + blk * chunk), cutlass.Float32), num=chunk)
        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
        scaled = vals * inv_sum
        for group in cutlass.range_constexpr(chunk // 8):
            lo = [cutlass.Float32(arith.select(row_dead.ir_value(), cutlass.Float32(0.0).ir_value(), scaled[group * 8 + j].ir_value())) for j in range(4)]
            hi = [cutlass.Float32(arith.select(row_dead.ir_value(), cutlass.Float32(0.0).ir_value(), scaled[group * 8 + 4 + j].ir_value())) for j in range(4)]
            # Each lane sends only the half that its partner will write.
            send = [cutlass.Float32(arith.select(odd.ir_value(), a.ir_value(), b.ir_value())) for a, b in zip(lo, hi)]
            received = [nvvm.shfl_sync(0xFFFFFFFF, x, partner, 31, kind=nvvm.Shfl.IDX) for x in send]
            first = [cutlass.Float32(arith.select(odd.ir_value(), b.ir_value(), a.ir_value())) for a, b in zip(lo, received)]
            second = [cutlass.Float32(arith.select(odd.ir_value(), b.ir_value(), a.ir_value())) for a, b in zip(received, hi)]
            col = cutlass.Int32(blk * chunk + group * 8) + (lane & cutlass.Int32(1)) * cutlass.Int32(4)
            if live0 != cutlass.Int32(0):
                ptr = op.data_ptr((batch, row0, head0, 0)).toint(cutlass.Int64)
                st_global_v4(ptr + cutlass.Int64(col) * cutlass.Int64(4), first, cutlass.Float32)
            if live1 != cutlass.Int32(0):
                ptr = op.data_ptr((batch, row1, head1, 0)).toint(cutlass.Int64)
                st_global_v4(ptr + cutlass.Int64(col) * cutlass.Int64(4), second, cutlass.Float32)


@cute.jit
def _quad_stage_and_merge_stats(sMerge, quad_buf, tid_in_wg, tmem_base, m_w, l_w, bars, bounds, lane_live):
    """Quadrant softmax (QUAD), the correction warps' first half of a unit's epilogue.  Every lane stages its (max, sum) and its O row -- this quadrant's
    partial over its own keys -- in SMEM, hands the TMEM accumulators back to the softmax (``mb_o_empty``: the next unit's first PV overwrites them), and once
    all four quadrants' rows are staged merges the four (max, sum) of its row.  Returns the merged (max, sum) in the base epilogue's terms -- the log2-unit
    max, 0-substituted when no quadrant saw a live key -- and the four O weights 2 ** (m_w - M), zero for a quadrant without one."""
    lane = tid_in_wg % cutlass.Int32(QUAD_ROWS)
    warp_c = tid_in_wg // cutlass.Int32(QUAD_ROWS)
    row_base = ((quad_buf * cutlass.Int32(4) + warp_c) * cutlass.Int32(QUAD_ROWS) + lane) * cutlass.Int32(QUAD_STRIDE)
    if lane_live:
        st_shared_v2(sMerge.subview(row_base + cutlass.Int32(QUAD_O_COLS)).data_ptr(), (m_w, l_w), cutlass.Float32)
    # An empty unit never wrote the accumulator (its sum is 0 in every quadrant, so the merge never reads the staged O).
    if cutlass.const_expr(not MAY_BE_EMPTY) or (bounds.right > bounds.left):
        quad_loaded = load_o_chunks_grouped(tmem_base, LAYOUT.O0_OFF, QUAD_O_COLS, 16, 4)
        for blk in cutlass.range_constexpr(QUAD_O_COLS // 16):
            vals = quad_loaded[blk]
            if lane_live:
                for j in cutlass.range_constexpr(4):
                    st_shared_v4(
                        sMerge.subview(row_base + cutlass.Int32(blk * 16 + 4 * j)).data_ptr(),
                        (vals[4 * j], vals[4 * j + 1], vals[4 * j + 2], vals[4 * j + 3]),
                        cutlass.Float32,
                    )
    bars.mb_o_empty[0].arrive()
    nvvm.barrier_cta_sync(barrier_id=3, thread_count=32 * CFG.CORRECTION_WARPS)

    neg_inf = cutlass.Float32(float("-inf"))
    zero = cutlass.Float32(0.0)
    ms = []
    ls = []
    alive = []
    for w in cutlass.range_constexpr(4):
        sv = ld_shared_v2(
            sMerge.subview(
                ((quad_buf * cutlass.Int32(4) + cutlass.Int32(w)) * cutlass.Int32(QUAD_ROWS) + lane) * cutlass.Int32(QUAD_STRIDE) + cutlass.Int32(QUAD_O_COLS)
            ).data_ptr(),
            cutlass.Float32,
        )
        ms.append(cutlass.Float32(sv[0]))
        ls.append(cutlass.Float32(sv[1]))
        alive.append(ls[w] > zero)
    m_max = neg_inf
    for w in cutlass.range_constexpr(4):
        m_max = cute.math.max(m_max, cutlass.Float32(arith.select(alive[w].ir_value(), ms[w].ir_value(), neg_inf.ir_value())))
    any_alive = m_max > neg_inf
    wgt = []
    total = zero
    for w in cutlass.range_constexpr(4):
        e = cute.math.exp2(ms[w] - m_max, fastmath=True)
        wgt.append(cutlass.Float32(arith.select(alive[w].ir_value(), e.ir_value(), zero.ir_value())))
        total = total + cutlass.Float32(arith.select(alive[w].ir_value(), (wgt[w] * ls[w]).ir_value(), zero.ir_value()))
    merged_max = cutlass.Float32(arith.select(any_alive.ir_value(), m_max.ir_value(), zero.ir_value()))
    return merged_max, total, wgt[0], wgt[1], wgt[2], wgt[3]


@cute.jit
def _quad_store_merged(sMerge, quad_buf, tid_in_wg, w0, w1, w2, w3, inv_sum, row_zero, row_valid, o_batch, q_row, row_head, o_out):
    """Quadrant softmax (QUAD), the second half: the merged O of one row is the weighted sum of the four staged quadrant partials; this thread owns 16
    columns of it (warp = column quarter, lane = row) and stores them -- fp32 under a KV split (the combine's partials), the half output otherwise.
    ``row_zero`` selects zeros for a dead / trimmed row without reading the partials (a quadrant that saw no key staged nothing: NaN * 0 would be NaN)."""
    lane = tid_in_wg % cutlass.Int32(QUAD_ROWS)
    part = tid_in_wg // cutlass.Int32(QUAD_ROWS)
    wgts = (w0, w1, w2, w3)
    zero = cutlass.Float32(0.0)
    acc = [zero for _ in range(16)]
    for w in cutlass.range_constexpr(4):
        base = ((quad_buf * cutlass.Int32(4) + cutlass.Int32(w)) * cutlass.Int32(QUAD_ROWS) + lane) * cutlass.Int32(QUAD_STRIDE) + part * cutlass.Int32(16)
        live = wgts[w] > zero
        for j in cutlass.range_constexpr(4):
            v = ld_shared_v4(sMerge.subview(base + cutlass.Int32(4 * j)).data_ptr(), cutlass.Float32)
            for q in cutlass.range_constexpr(4):
                acc[4 * j + q] = acc[4 * j + q] + cutlass.Float32(arith.select(live.ir_value(), (wgts[w] * cutlass.Float32(v[q])).ir_value(), zero.ir_value()))
    outs = [cutlass.Float32(arith.select(row_zero.ir_value(), zero.ir_value(), (acc[i] * inv_sum).ir_value())) for i in range(16)]
    if row_valid:
        oo = cutlass.make_array_view(o_out)
        d_v = cutlass.const_expr(o_out.shape[3])
        row_ptr = oo.data_ptr((o_batch, q_row, row_head, 0))
        elem_bytes = 4 if cutlass.const_expr(_FP32_PARTIALS) else 2
        col0 = part * cutlass.Int32(16)
        vec_ok = cutlass.Boolean(False)
        if cutlass.const_expr(d_v % 8 == 0 and o_out.stride[3] == 1):
            vec_ok = (row_ptr.toint(cutlass.Int64) & cutlass.Int64(15)) == cutlass.Int64(0)
        if vec_ok:
            addr = row_ptr.toint(cutlass.Int64) + col0.to(cutlass.Int64) * cutlass.Int64(elem_bytes)
            if cutlass.const_expr(_FP32_PARTIALS):
                for g in cutlass.range_constexpr(4):
                    if cutlass.const_expr(d_v >= QUAD_O_COLS):
                        st_global_v4(addr + cutlass.Int64(16 * g), outs[4 * g : 4 * g + 4], cutlass.Float32)
                    else:
                        if col0 + cutlass.Int32(4 * g + 3) < cutlass.Int32(d_v):
                            st_global_v4(addr + cutlass.Int64(16 * g), outs[4 * g : 4 * g + 4], cutlass.Float32)
            else:
                pair_fmt = "bf16x2" if cutlass.const_expr(CFG.DTYPE_QKV == 2) else "f16x2"
                for g in cutlass.range_constexpr(2):
                    w01, w23 = nvvm.inline_ptx(
                        f"cvt.rn.{pair_fmt}.f32 $0, $3, $2;\ncvt.rn.{pair_fmt}.f32 $1, $5, $4;",
                        write_only_types=[cutlass.Int32, cutlass.Int32],
                        read_only_args=[outs[8 * g], outs[8 * g + 1], outs[8 * g + 2], outs[8 * g + 3]],
                    )
                    w45, w67 = nvvm.inline_ptx(
                        f"cvt.rn.{pair_fmt}.f32 $0, $3, $2;\ncvt.rn.{pair_fmt}.f32 $1, $5, $4;",
                        write_only_types=[cutlass.Int32, cutlass.Int32],
                        read_only_args=[outs[8 * g + 4], outs[8 * g + 5], outs[8 * g + 6], outs[8 * g + 7]],
                    )
                    if cutlass.const_expr(d_v >= QUAD_O_COLS):
                        st_global_v4(addr + cutlass.Int64(16 * g), (w01, w23, w45, w67), cutlass.Int32)
                    else:
                        if col0 + cutlass.Int32(8 * g + 7) < cutlass.Int32(d_v):
                            st_global_v4(addr + cutlass.Int64(16 * g), (w01, w23, w45, w67), cutlass.Int32)
        else:
            for j in cutlass.range_constexpr(16):
                if cutlass.const_expr(d_v >= QUAD_O_COLS):
                    oo[o_batch, q_row, row_head, col0 + cutlass.Int32(j)] = outs[j] if cutlass.const_expr(_FP32_PARTIALS) else outs[j].to(STORAGE_DTYPE)
                else:
                    if col0 + cutlass.Int32(j) < cutlass.Int32(d_v):
                        oo[o_batch, q_row, row_head, col0 + cutlass.Int32(j)] = outs[j] if cutlass.const_expr(_FP32_PARTIALS) else outs[j].to(STORAGE_DTYPE)


@cute.jit
def _bi_merge(acc, big_m, big_l, chunk_m, chunk_l, o_base):
    """Fold the chunk in the TMEM O accumulator, with stats ``(chunk_m, chunk_l)``, into the merged row ``(acc, big_m, big_l)``.

    The class's merge, in the ordered fixup's exact forms (``sm90/f16_three_wg/bi_fixup.py``): ``top = max(M, m)``,
    ``a1 = ex2(M - top)`` (0 while the row is empty), ``a2 = ex2(m - top)`` (0 for an empty chunk),
    ``L = fma(l, a2, L * a1)``, ``acc = fma(O, a2, acc * a1)``. Returns ``(top, L)``."""
    top, a1, a2 = bi_arith.merge_coeffs(big_m, chunk_m)
    big_l = fp_rn.fma(chunk_l, a2, fp_rn.mul(big_l, a1))
    a2_pair = cutlass.Vector.from_elements((a2, a2), cutlass.Float32)
    for c in cutlass.range_constexpr(CFG.TILE_O // 16):
        o = nvvm.tcgen05_ld("32x32b", nvvm.make_tmem_ptr(o_base + cutlass.Int32(c * 16), cutlass.Float32), num=16)
        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
        # Packed .rn pairs: the same bits as the scalar fma(O, a2, acc * a1) of the fixup.
        for i in cutlass.range_constexpr(8):
            k = c * 16 + 2 * i
            prev = vec_scale_pair(cutlass.Vector.from_elements((acc[k], acc[k + 1]), cutlass.Float32), a1, 2)
            new = vec_fma_vec_pair(cutlass.Vector.from_elements((o[2 * i], o[2 * i + 1]), cutlass.Float32), a2_pair, prev)
            acc[k], acc[k + 1] = new[0], new[1]
    return top, big_l


@cute.jit
def _correction_warp_group(
    seqlen_q,
    seqlen_kv,
    sO,
    tmem_ptr_i32,
    bars,
    sched,
    lse_tensor: Optional[cute.Tensor],
    sinks_tensor: cute.Tensor,
    seq_kv_lens_tensor,
    seq_q_lens_addr,
    n_q_supers,
    n_qh,
    n_batch,
    leader_cta_id,
    cta_in_pair,
    qh_per_kh,
    o_partial_f32=None,
    o_direct=None,
    sMerge=None,
    sAlpha=None,
    thd_origins=None,
    o_scale=None,
    n_splits=None,
    thd_o_row: cutlass.Constexpr[int] = 3,
    sK_raw=None,
):
    """Correction warp group: 4 warps x 32 lanes = 128 lanes, 1 lane per O row.

    Per kv iter rescales O by alpha (skipped when all_alpha_one warp ballot
    fires); per-tile epilogue normalizes O by 1/total_sum (sink folded), casts
    to the O dtype, swizzled-stores to sO (or writes fp32 partials under a
    split), fires o_full for TMA-STG.
    """
    nvvm.barrier_cta_sync(barrier_id=2, thread_count=32 * (CFG.CORRECTION_WARPS + 1))

    tid_raw = cute.arch.thread_idx()[0]
    tid_in_wg = tid_raw - cutlass.Int32(CFG.CORR_WARP_BASE * 32)

    O_CHUNK = 16
    N_CHUNKS_O = CFG.TILE_O // O_CHUNK
    TMA_O_ITERS = (CFG.TILE_O * CFG.BPE) // CFG.O_SWZ_BYTES
    D_BLOCK_SIZE = CFG.TILE_O // TMA_O_ITERS
    TMA_O_GRANU_ELEMS = CFG.TILE_M * D_BLOCK_SIZE

    stat_full_phase = cutlass.Int32(0)
    bmm2_done_phase = cutlass.Int32(0)
    o_empty_phase = cutlass.Int32(1)  # bootstrap
    # S slot ring cursor: this warpgroup's bmm2_ready arrive (chunk 0 of the
    # tile it just rescaled O for) targets the slot that tile's P lives in.
    s_corr = PipelineState.start(phase=0)
    n_chunks_i = cutlass.Int32(CFG.N_BMM2_CHUNKS)
    quad_buf = cutlass.Int32(0)  # QUAD: the merge staging buffer of this unit's parity

    q_super_idx, head_idx, batch_idx, split_idx = _decode_initial_split(
        sched.bidx_init,
        sched.bidy_init,
        sched.bidz_init,
        cta_in_pair,
        n_q_supers,
        n_qh,
        n_batch,
        seq_kv_lens_tensor,
        qh_per_kh,
        seqlen_kv,
        n_splits=n_splits,
    )
    is_valid_tile = cutlass.Int32(1)
    sched_state = PipelineState.start()

    eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
    eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
    bounds = _bounds_for_tile_split(
        q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx, split_idx, HEADS_PER_TILE, n_splits=n_splits
    )

    bi_acc = None
    if cutlass.const_expr(BI):
        # The merged chunks of this lane's row (the fused placement's O_m), in registers.
        bi_acc = cutlass.Array(cutlass.Float32, CFG.TILE_O, alignment=4)

    while is_valid_tile > cutlass.Int32(0):
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE)
        bi_m = cutlass.Float32(float("-inf"))
        bi_l = cutlass.Float32(0.0)
        if cutlass.const_expr(BI):
            for i in cutlass.range_constexpr(CFG.TILE_O):
                bi_acc[i] = cutlass.Float32(0.0)
        # Iter-0 lifted out of kv loop: MMA's iter-0 BMM2 uses init_d=False
        # to overwrite O garbage, so alpha-rescale is unnecessary in iter 0.
        if bounds.right > bounds.left:
            bars.mb_bmm2_ready[s_corr.idx * n_chunks_i].arrive(leader_cta_id=leader_cta_id, cta_group=1)
            s_corr = advance(s_corr, LAYOUT.S_STAGES)
            bars.mb_stat_full[0].wait(stat_full_phase)
            bars.mb_stat_empty[0].arrive()
            stat_full_phase = stat_full_phase ^ 1
        else:
            # Empty-mainloop: corr fires; MMA fires bmm2_done.
            bars.mb_empty_mainloop.arrive(leader_cta_id=leader_cta_id, cta_group=1)

        for kv_loop in cutlass.range(bounds.left + cutlass.Int32(1), bounds.right, 1, unroll=1):
            tmem_base_iter = tmem_ptr_i32.load()

            bars.mb_stat_full[0].wait(stat_full_phase)

            if cutlass.const_expr(CFG.PACK_GQA):
                # stat_full acquires the producer stores; stat_empty below
                # returns the same slot only after alpha has been loaded.
                alpha = sAlpha.subview(tid_in_wg).data_ptr().load()
            else:
                stats_addr = tmem_base_iter + cutlass.Int32(LAYOUT.STATS_OFF)
                stats_vec = nvvm.tcgen05_ld(
                    "32x32b",
                    nvvm.make_tmem_ptr(stats_addr, cutlass.Float32),
                    num=2,
                )
                nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
                alpha = stats_vec[0]

            alpha_is_one = alpha == cutlass.Float32(1.0)
            bi_chunk_first = cutlass.Boolean(False)
            if cutlass.const_expr(BI):
                # A chunk-first tile hands over the finished chunk's (l, m) (softmax's restart publish).
                bi_chunk_first = (kv_loop % cutlass.Int32(BI_CT)) == cutlass.Int32(0)
                bi_stats = nvvm.tcgen05_ld("32x32b", nvvm.make_tmem_ptr(tmem_base_iter + cutlass.Int32(LAYOUT.STATS_OFF + BI_L_COL), cutlass.Float32), num=2)
                nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
                bi_chunk_l, bi_chunk_m = bi_stats[0], bi_stats[1]
                # The chunk's first PV overwrites O: no rescale there.
                alpha_is_one = alpha_is_one | bi_chunk_first
            all_alpha_one = vote_sync(0xFFFFFFFF, alpha_is_one, VoteSync.ALL)

            bars.mb_stat_empty[0].arrive()

            bars.mb_bmm2_done[0].wait(bmm2_done_phase)

            if cutlass.const_expr(BI):
                if bi_chunk_first:
                    bi_m, bi_l = _bi_merge(bi_acc, bi_m, bi_l, bi_chunk_m, bi_chunk_l, tmem_base_iter + cutlass.Int32(LAYOUT.O0_OFF))

            if ~all_alpha_one:
                for chunk_idx in cutlass.range_constexpr(N_CHUNKS_O):
                    o_addr = tmem_base_iter + cutlass.Int32(LAYOUT.O0_OFF + chunk_idx * O_CHUNK)
                    o_chunk = nvvm.tcgen05_ld(
                        "32x32b",
                        nvvm.make_tmem_ptr(o_addr, cutlass.Float32),
                        num=O_CHUNK,
                    )
                    o_scaled = vec_scale_pair(o_chunk, alpha, O_CHUNK)
                    nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(o_addr, cutlass.Float32), o_scaled)
            nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)

            bars.mb_bmm2_ready[s_corr.idx * n_chunks_i].arrive(leader_cta_id=leader_cta_id, cta_group=1)
            s_corr = advance(s_corr, LAYOUT.S_STAGES)

            stat_full_phase = stat_full_phase ^ 1
            bmm2_done_phase = bmm2_done_phase ^ 1

        # === End-of-kv epilogue ===
        tmem_base_epi = tmem_ptr_i32.load()

        bars.mb_bmm2_done[0].wait(bmm2_done_phase)
        bars.mb_stat_full[0].wait(stat_full_phase)

        stats_addr = tmem_base_epi + cutlass.Int32(LAYOUT.STATS_OFF)
        stats_vec = nvvm.tcgen05_ld(
            "32x32b",
            nvvm.make_tmem_ptr(stats_addr, cutlass.Float32),
            num=4 if cutlass.const_expr(BI) else 2,
        )
        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
        total_max_scaled = stats_vec[0]  # log2-units (softmax stores it scaled)
        total_sum = stats_vec[1]
        bi_last_m = total_max_scaled
        if cutlass.const_expr(BI):
            bi_last_m = stats_vec[2]

        # Fire stat_empty so softmax's NEXT-tile iter 0 wait can pass, and
        # release MMA's NEXT-tile prologue BMM1 into the S_acc slot (the final
        # stats are now safely in registers).
        bars.mb_stat_empty[0].arrive()
        bars.mb_stats_read[0].arrive(leader_cta_id=leader_cta_id, cta_group=1)

        if cutlass.const_expr(QUAD_MERGE):
            quad_tok = q_super_idx * cutlass.Int32(TOKENS_PER_TILE) + ((tid_in_wg % cutlass.Int32(QUAD_ROWS)) // cutlass.Int32(HEADS_PER_TILE))
            total_max_scaled, total_sum, quad_w0, quad_w1, quad_w2, quad_w3 = _quad_stage_and_merge_stats(
                sMerge, quad_buf, tid_in_wg, tmem_base_epi, total_max_scaled, total_sum, bars, bounds, quad_tok < seqlen_q
            )

        inv_sum = cutlass.Float32(0.0)
        row_dead = cutlass.Float32(0.0) > cutlass.Float32(1.0)
        lse_val = cutlass.Float32(0.0)
        q_row_id = tid_in_wg
        if cutlass.const_expr(QUAD_MERGE):
            q_row_id = tid_in_wg % cutlass.Int32(QUAD_ROWS)
        q_row_global = q_super_idx * cutlass.Int32(TOKENS_PER_TILE) + (q_row_id // cutlass.Int32(HEADS_PER_TILE))
        if cutlass.const_expr(LIVE_Q_ROWS < CFG.TILE_M):
            # A dead row's row // G names the next tile's first token: move it past every length so no store fires.
            q_row_global = cutlass.Int32(
                arith.select((q_row_id < cutlass.Int32(LIVE_Q_ROWS)).ir_value(), q_row_global.ir_value(), cutlass.Int32(1 << 30).ir_value())
            )
        row_head_idx = head_idx * cutlass.Int32(HEADS_PER_TILE) + (q_row_id % cutlass.Int32(HEADS_PER_TILE))
        LN2 = cutlass.Float32(0.6931471805599453)
        total_max_nat = total_max_scaled * LN2
        if cutlass.const_expr(BI):
            bi_sink = None
            if cutlass.const_expr(CFG.HAS_SINK and SPLIT_KV == 1):
                bi_sink = cutlass.Float32(cutlass.make_array_view(sinks_tensor)[row_head_idx])
            bi_empty = cutlass.Boolean(False)
            if cutlass.const_expr(MAY_BE_EMPTY):
                bi_empty = bounds.right <= bounds.left
            o_base_epi = tmem_base_epi + cutlass.Int32(LAYOUT.O0_OFF)
            row_trim = cutlass.Boolean(False)
            if cutlass.const_expr(CFG.SEQ_Q_LENS_PRESENT):
                _sq_arr = cute.make_tensor(cute.make_ptr(cutlass.Int32, seq_q_lens_addr, cute.AddressSpace.gmem, assumed_align=4), cute.make_layout(1 << 24))
                row_trim = q_row_global >= cutlass.Int32(_sq_arr[batch_idx])
            if cutlass.const_expr(SPLIT_KV > 1):
                # One absolute chunk per CTA: its raw state for the ordered fixup -- O unnormalized (inv 1), then (m, l) in
                # the two Stats planes. An empty chunk or a trimmed row stores the init state (0, -inf, 0).
                row_dead = (total_sum <= cutlass.Float32(0.0)) | bi_empty | row_trim
                inv_sum = cutlass.Float32(1.0)
                lse_val = cutlass.Float32(arith.select(row_dead.ir_value(), cutlass.Float32(float("-inf")).ir_value(), bi_last_m.ir_value()))
                bi_l_store = cutlass.Float32(arith.select(row_dead.ir_value(), cutlass.Float32(0.0).ir_value(), total_sum.ir_value()))
            else:
                # Fold the last chunk in, on every lane: tcgen05.ld needs the warp converged, and a row with no earlier chunk
                # merges with the init state, which gives its own chunk up to the sign of zero (erased by the + 0 below).
                fin_m, fin_l = _bi_merge(bi_acc, bi_m, bi_l, bi_last_m, total_sum, o_base_epi)
                inv_bi, lse_val = bi_arith.finalize(fin_m, fin_l, bi_sink, CFG.STATS_LOG2)
                if row_trim:
                    inv_bi = cutlass.Float32(0.0)
                    lse_val = cutlass.Float32(float("-inf"))
                # The direct store normalizes the merged row from registers; the staged store reads TMEM, so the normalized
                # row goes back there, O * inv + 0, and the store runs it with inv 1 (an exact product).
                for c in cutlass.range_constexpr(0 if cutlass.const_expr(DIRECT_O) else CFG.TILE_O // 16):
                    o_fin = cutlass.Vector.from_elements(
                        tuple(fp_rn.add(_o_scaled(fp_rn.mul(bi_acc[c * 16 + i], inv_bi), o_scale), cutlass.Float32(0.0)) for i in range(16)),
                        cutlass.Float32,
                    )
                    nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(o_base_epi + cutlass.Int32(c * 16), cutlass.Float32), o_fin)
                nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
                inv_sum = inv_bi if cutlass.const_expr(DIRECT_O) else cutlass.Float32(1.0)
                row_dead = fin_l <= cutlass.Float32(0.0)
        else:
            # Under a KV split the fold moves to the combine pass (split_combine), which adds the sink column exactly once; the partials stay sink-free.
            if cutlass.const_expr(CFG.HAS_SINK and SPLIT_KV == 1):
                sinks_arr = cutlass.make_array_view(sinks_tensor)
                sink_logit = cutlass.Float32(sinks_arr[row_head_idx])
                # A keyless row -- no live key at all: an empty sequence, a row above the
                # bottom-right diagonal, a window past the last key -- holds the sink's
                # mass alone: O := 0, LSE := sink.  The softmax masks with -inf, so such a
                # row publishes total_sum == 0 (an alive row has total_sum >= 1) and the
                # 0-substituted max (row_max_for_exp2).  Computing the fold from those
                # breaks at the sink's far end: new_max = max(0, sink) = 0 and
                # exp(sink - 0) underflows to 0 in fp32 for sink <= -104, so new_sum = 0,
                # inv_sum = 1/0 = inf, O = 0 * inf = NaN, LSE = 0 + log(0) = -inf.  So the
                # two operands are SELECTED for a keyless row: new_max := sink (its exp
                # term is then exactly 1) and scale := 0 (exp(0 - sink) can overflow to
                # inf for a very negative sink, and 0 * inf is NaN); new_sum = 1, lse =
                # sink and inv_sum = 0 follow.  A row with keys takes the fold unchanged.
                # The padded-Q trim below still turns a trimmed row into O = 0 / LSE =
                # -inf, sink or not; row_dead stays False here -- it is the fp32-partial
                # store's flag, and this branch is compiled only for SPLIT_KV == 1, so it
                # is never read with a sink.  Same select as the four SM100 f16 prefill tiles (PR #1095).
                kv_empty = total_sum <= cutlass.Float32(0.0)
                new_max = cutlass.Float32(arith.select(kv_empty.ir_value(), sink_logit.ir_value(), cute.math.max(total_max_nat, sink_logit).ir_value()))
                scale = cutlass.Float32(
                    arith.select(kv_empty.ir_value(), cutlass.Float32(0.0).ir_value(), cute.math.exp(total_max_nat - new_max, fastmath=True).ir_value())
                )
                new_sum = total_sum * scale + cute.math.exp(sink_logit - new_max, fastmath=True)
                lse_val = new_max + cute.math.log(new_sum, fastmath=True)
                inv_sum = scale / new_sum
            else:
                lse_val = total_max_nat + cute.math.log(cute.math.max(total_sum, cutlass.Float32(1e-30)), fastmath=True)
                inv_sum = cutlass.Float32(1.0) / cute.math.max(total_sum, cutlass.Float32(1e-30))
                # Dead row (no valid KV column at all): O := 0, LSE := -inf.
                row_dead = total_sum <= cutlass.Float32(0.0)
                neg_inf_lse = cutlass.Float32(float("-inf"))
                lse_val = cutlass.Float32(arith.select(row_dead.ir_value(), neg_inf_lse.ir_value(), lse_val.ir_value()))
                inv_sum = cutlass.Float32(arith.select(row_dead.ir_value(), cutlass.Float32(0.0).ir_value(), inv_sum.ir_value()))

            if cutlass.const_expr(CFG.SEQ_Q_LENS_PRESENT):
                # Dense padded-Q trim: q rows >= seq_len_q[b] write O := 0 / LSE := -inf.
                # Applied AFTER the sink branch on purpose — a trimmed row is dead even with a sink.
                _sq_arr = cute.make_tensor(cute.make_ptr(cutlass.Int32, seq_q_lens_addr, cute.AddressSpace.gmem, assumed_align=4), cute.make_layout(1 << 24))
                _q_len_b = cutlass.Int32(_sq_arr[batch_idx])
                row_trim = q_row_global >= _q_len_b
                neg_inf_trim = cutlass.Float32(float("-inf"))
                lse_val = cutlass.Float32(arith.select(row_trim.ir_value(), neg_inf_trim.ir_value(), lse_val.ir_value()))
                inv_sum = cutlass.Float32(arith.select(row_trim.ir_value(), cutlass.Float32(0.0).ir_value(), inv_sum.ir_value()))
            # Base-2 Stats (stats_use_log2): natural LSE * log2(e); -inf stays -inf.
            if cutlass.const_expr(CFG.STATS_LOG2 and SPLIT_KV == 1):
                lse_val = lse_val * cutlass.Float32(1.4426950408889634)
            # Every non-BI O output (the final row, or a split's partial the combine weighs linearly) is O * inv_sum.
            if cutlass.const_expr(O_SCALE):
                inv_sum = inv_sum * o_scale
        if cutlass.const_expr(lse_tensor is None or DSM_CLUSTER):
            pass  # has_lse=False or DSM_CLUSTER (staged in sK_raw and reduced across the cluster)
        elif cutlass.const_expr(CFG.THD_VARLEN):
            # THD: q_row_global is sequence-local; the packed ragged-Stats
            # LSE is written in the caller's declared layout — head-major
            # rank-3 [1, QH, head_stride] (index [0, head, cu_q[b] + local])
            # or token-major rank-2 [T, QH] (index [cu_q[b] + local, head])
            # — bound by per-sequence Q len S_q_b.
            _cu = cutlass.make_array_view(seq_kv_lens_tensor)
            _cu_q_b = cutlass.Int32(_cu[n_batch + batch_idx])
            _s_q_b = cutlass.Int32(_cu[n_batch + batch_idx + cutlass.Int32(1)]) - _cu_q_b
            _stats_base = thd_port_origin(thd_origins, 4, batch_idx, _cu_q_b) if cutlass.const_expr(thd_origins is not None and SPLIT_KV == 1) else _cu_q_b
            # The row's own head: the batch-invariant class's unsplit THD tiles may pack the GQA group.
            thd_stats_head = row_head_idx if cutlass.const_expr(BI) else head_idx
            if q_row_global < _s_q_b:
                lse_arr = cutlass.make_array_view(lse_tensor)
                if cutlass.const_expr(SPLIT_KV > 1):
                    # Packed split partials, always natural-log. The final
                    # combine owns the caller's layout and Stats log base.
                    lse_arr[split_idx, row_head_idx, _stats_base + q_row_global] = lse_val
                elif cutlass.const_expr(len(lse_tensor.shape) == 2):
                    # token-major packed (T, H)
                    lse_arr[_stats_base + q_row_global, thd_stats_head] = lse_val
                else:
                    # head-major packed (1, QH, head_stride)
                    if cutlass.const_expr(len(lse_tensor.shape) == 4):
                        # rank-4 = per-batch padded Stats (B, QH, s_max, 1) in the declared strides, no ragged offsets
                        lse_arr[batch_idx, thd_stats_head, q_row_global, 0] = lse_val
                    else:
                        lse_arr[cutlass.Int32(0), thd_stats_head, _stats_base + q_row_global] = lse_val
        else:
            # OOB-row guard: the tile's Q rows can exceed seqlen_q; without it
            # the write aliases the next head's LSE slot.  QUAD: the four warps hold one row
            # each; the first writes it.
            lse_row_ok = q_row_global < seqlen_q
            if cutlass.const_expr(QUAD):
                lse_row_ok = lse_row_ok & (tid_in_wg < cutlass.Int32(QUAD_ROWS))
            if lse_row_ok:
                lse_arr = cutlass.make_array_view(lse_tensor)
                lse_batch = _partial_batch(batch_idx, split_idx, n_batch)
                lse_arr[lse_batch, row_head_idx, q_row_global] = lse_val
                if cutlass.const_expr(BI and SPLIT_KV > 1):
                    # The batch-invariant split's (m, l) slabs: l in the plane B * SPLIT_KV past m's.
                    lse_arr[lse_batch + n_batch * cutlass.Int32(SPLIT_KV), row_head_idx, q_row_global] = bi_l_store

        sO_sub_base = sO[0].base

        if cutlass.const_expr(QUAD_MERGE):
            quad_zero = row_dead
            quad_batch = _partial_batch(batch_idx, split_idx, n_batch) if cutlass.const_expr(_FP32_PARTIALS) else batch_idx
            if cutlass.const_expr(not _FP32_PARTIALS):
                if cutlass.const_expr(MAY_BE_EMPTY):
                    quad_zero = quad_zero | (bounds.right <= bounds.left)
                if cutlass.const_expr(CFG.SEQ_Q_LENS_PRESENT):
                    quad_zero = quad_zero | row_trim
            _quad_store_merged(
                sMerge,
                quad_buf,
                tid_in_wg,
                quad_w0,
                quad_w1,
                quad_w2,
                quad_w3,
                inv_sum,
                quad_zero,
                q_row_global < seqlen_q,
                quad_batch,
                q_row_global,
                row_head_idx,
                o_partial_f32 if cutlass.const_expr(_FP32_PARTIALS) else o_direct,
            )
        elif cutlass.const_expr(DSM_CLUSTER):
            dsm_zero = row_dead
            if cutlass.const_expr(MAY_BE_EMPTY):
                dsm_zero = dsm_zero | (bounds.right <= bounds.left)
            if cutlass.const_expr(CFG.SEQ_Q_LENS_PRESENT):
                dsm_zero = dsm_zero | row_trim
            dsm_lse = cutlass.Float32(arith.select(dsm_zero.ir_value(), cutlass.Float32(float("-inf")).ir_value(), lse_val.ir_value()))
            _dsm_stage_partials(sK_raw, tmem_base_epi, LAYOUT.O0_OFF, inv_sum, dsm_zero, dsm_lse, tid_in_wg, CFG.TILE_O, O_CHUNK)
        elif cutlass.const_expr(_FP32_PARTIALS):
            partial_batch = _partial_batch(batch_idx, split_idx, n_batch)
            partial_row = q_row_global
            partial_live = q_row_global < seqlen_q
            if cutlass.const_expr(CFG.THD_VARLEN):
                partial_cu = cutlass.make_array_view(seq_kv_lens_tensor)
                partial_q_base = cutlass.Int32(partial_cu[n_batch + batch_idx])
                partial_q_len = cutlass.Int32(partial_cu[n_batch + batch_idx + cutlass.Int32(1)]) - partial_q_base
                partial_batch = split_idx
                partial_row = partial_q_base + q_row_global
                partial_live = q_row_global < partial_q_len
            _pair_ok = cutlass.Int32(0) > cutlass.Int32(1)
            if cutlass.const_expr(
                CFG.THD_VARLEN and CFG.TILE_K == 128 and CFG.TILE_O == 128 and o_partial_f32.shape[3] == 128 and o_partial_f32.stride[3] == 1
            ):
                _pair_ok = (o_partial_f32.iterator.toint() & cutlass.Int64(15)) == cutlass.Int64(0)
            if _pair_ok:
                _store_fp32_partial_pairs(
                    o_partial_f32, tmem_base_epi, LAYOUT.O0_OFF, inv_sum, row_dead, partial_live, partial_batch, partial_row, row_head_idx, CFG.TILE_O, O_CHUNK
                )
            else:
                _store_fp32_partial_tile(
                    o_partial_f32,
                    tmem_base_epi,
                    LAYOUT.O0_OFF,
                    inv_sum,
                    row_dead,
                    partial_live,
                    partial_batch,
                    partial_row,
                    row_head_idx,
                    CFG.TILE_O,
                    O_CHUNK,
                    load_group=4 if CFG.TILE_O <= 64 else 1,
                )
            if cutlass.const_expr(not EARLY_Q):
                bars.mb_o_empty[0].wait(o_empty_phase)
        elif cutlass.const_expr(DIRECT_O):
            # A row that is dead, trimmed, or in a tile with no live key stores zeros without reading O (an empty mainloop never wrote the
            # accumulator: NaN * 0 would be NaN).
            row_zero = row_dead
            if cutlass.const_expr(MAY_BE_EMPTY):
                row_zero = row_zero | (bounds.right <= bounds.left)
            if cutlass.const_expr(CFG.SEQ_Q_LENS_PRESENT):
                row_zero = row_zero | row_trim
            o_row_valid = q_row_global < seqlen_q
            o_row_batch = batch_idx
            o_row = q_row_global
            if cutlass.const_expr(CFG.THD_VARLEN):
                # Packed [1, T, H, D] O: the row's token is its sequence's O origin plus its sequence-local row.
                _ocu = cutlass.make_array_view(seq_kv_lens_tensor)
                _o_cu_q_b = cutlass.Int32(_ocu[n_batch + batch_idx])
                o_row_valid = q_row_global < cutlass.Int32(_ocu[n_batch + batch_idx + cutlass.Int32(1)]) - _o_cu_q_b
                _o_base = thd_port_origin(thd_origins, thd_o_row, batch_idx, _o_cu_q_b) if cutlass.const_expr(thd_origins is not None) else _o_cu_q_b
                o_row_batch = cutlass.Int32(0)
                # 64-bit: an O port's origins may address past 2**31 token rows (sparse ragged offsets).
                o_row = cutlass.Int64(_o_base + cutlass.Int64(q_row_global))
            _store_o_tile_direct(
                o_direct,
                tmem_base_epi,
                LAYOUT.O0_OFF,
                inv_sum,
                row_zero,
                o_row_valid,
                o_row_batch,
                o_row,
                row_head_idx,
                CFG.TILE_O,
                O_CHUNK,
                bi_regs=bi_acc if cutlass.const_expr(BI and SPLIT_KV == 1) else None,
                o_scale=o_scale,
            )
        else:
            for chunk_idx in cutlass.range_constexpr(N_CHUNKS_O):
                o_fp16 = cutlass.Vector.from_elements(
                    tuple(STORAGE_DTYPE(0.0) for _ in range(O_CHUNK)),
                    STORAGE_DTYPE,
                )
                if cutlass.const_expr(not MAY_BE_EMPTY) or (bounds.right > bounds.left):
                    o_addr = tmem_base_epi + cutlass.Int32(LAYOUT.O0_OFF + chunk_idx * O_CHUNK)
                    o_chunk = nvvm.tcgen05_ld(
                        "32x32b",
                        nvvm.make_tmem_ptr(o_addr, cutlass.Float32),
                        num=O_CHUNK,
                    )
                    nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
                    o_scaled = o_chunk * inv_sum
                    o_fp16 = o_scaled.to(STORAGE_DTYPE)

                col_offset_const = (chunk_idx * O_CHUNK) % D_BLOCK_SIZE
                block_idx_const = (chunk_idx * O_CHUNK) // D_BLOCK_SIZE
                block_offset_const = block_idx_const * TMA_O_GRANU_ELEMS
                smem_offset = cutlass.Int32(block_offset_const + col_offset_const) + tid_in_wg * cutlass.Int32(D_BLOCK_SIZE)

                smem_ptr = sO_sub_base.subview(smem_offset).data_ptr()
                # mb_o_empty wait gates the FIRST SMEM store (not the earlier
                # TMEM-load loop), keeping TMEM-load/FFMA/cast overlapped with
                # TMA-STG draining the prior persistent tile.
                if chunk_idx == 0:
                    bars.mb_o_empty[0].wait(o_empty_phase)
                smem_ptr.store_swizzled(o_fp16, alignment=64, swizzle=_O_SMEM_SWIZZLE)

            # fence_proxy needed before TMA reads SMEM written by generic-proxy stores.
            nvvm.fence_proxy("async.shared", space="cta")

        # The softmax's top-of-tile wait on mb_o_empty is also what keeps the next tile's first PV (which overwrites the TMEM O accumulator)
        # behind this tile's TMEM reads, so under early Q the correction lanes arrive it here, after their last tcgen05.ld has completed.
        if cutlass.const_expr(EARLY_Q):
            if cutlass.const_expr(not QUAD_MERGE):  # QUAD_MERGE arrives it from the staging step, before the merge
                bars.mb_o_empty[0].arrive()
        else:
            bars.mb_o_full[0].arrive()

        stat_full_phase = stat_full_phase ^ 1
        o_empty_phase = o_empty_phase ^ 1
        quad_buf = quad_buf ^ cutlass.Int32(1)
        # Catch-up flip — bmm2_done_phase ^= 1 AFTER the epilogue wait
        # (mainloop flips n_kv-1 times, MMA fires n_kv times; +1 here matches).
        bmm2_done_phase = bmm2_done_phase ^ 1

        wait(sched.mb_scheduler.subview(sched_state.idx), sched_state.phase)
        nxt_q, nxt_hb, nxt_v = read_clc_payload(sched, sched_state.idx * cutlass.Int32(8))
        q_super_idx, head_idx, batch_idx, split_idx = _decode_payload_split(
            nxt_q,
            nxt_hb,
            cta_in_pair,
            n_q_supers,
            n_qh,
            n_batch,
            seq_kv_lens_tensor,
            qh_per_kh,
            seqlen_kv,
            n_splits=n_splits,
        )
        is_valid_tile = nxt_v & cutlass.Int32(1)
        sched_state = advance(sched_state, CFG.SCHEDULER_STAGES)
        eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
        eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
        bounds = _bounds_for_tile_split(
            q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx, split_idx, HEADS_PER_TILE, n_splits=n_splits
        )

    bars.mb_tmem_dealloc.arrive()


# === Host launcher ===


@cute.jit
def _launch(
    q_tensor: cute.Tensor,
    k_tensor: cute.Tensor,
    v_tensor: cute.Tensor,
    o_tensor: cute.Tensor,
    lse_tensor: Optional[cute.Tensor],
    sinks_tensor: cute.Tensor,
    seq_kv_lens_tensor: cute.Tensor,
    o_desc_words: cute.Tensor,
    problem_size: Tuple[int, int, int, int, int, int],
    n_thd_units: cutlass.Int32,
    thd_q_lens_tensor: Optional[cute.Tensor],
    thd_kv_lens_tensor: Optional[cute.Tensor],
    thd_lens_form: Optional[cutlass.Int32],
    scale_softmax_log2: cutlass.Float32,
    seq_q_lens_addr: cutlass.Int64,
    o_partial_f32: Optional[cute.Tensor],
    block_table_tensor: Optional[cute.Tensor],
    block_table_v_tensor: Optional[cute.Tensor],
    paged_hnd: cutlass.Constexpr[bool],
    ragged_q_addr: cutlass.Int64,
    ragged_q_div: cutlass.Int64,
    ragged_q_i64: cutlass.Constexpr[bool],
    thd_origin_ptrs=None,
    thd_origin_specs: cutlass.Constexpr = None,
    final_o_tensor: Optional[cute.Tensor] = None,
    final_lse_tensor: Optional[cute.Tensor] = None,
    stream: _cuda_driver.CUstream = None,
    o_scale: Optional[cutlass.Float32] = None,
    sf_k_tensor: Optional[cute.Tensor] = None,
    sf_v_tensor: Optional[cute.Tensor] = None,
    key_mask_tensor=None,
    n_splits=None,
    split_rows=None,
    split_sm_count=None,
    split_pitch=None,
    split_count=None,
    use_pdl: cutlass.Constexpr[bool] = False,
    v_paged_hnd: cutlass.Constexpr[bool] = False,
    attn_scale_ptr: Optional[cute.Pointer] = None,
) -> None:
    """TMA construction and launch for the explicit pointer host entry."""
    B, QH, KH, SQ, SKV, _ = problem_size
    if cutlass.const_expr(PAGED_KV):
        SKV = block_table_tensor.shape[1] * cutlass.Int32(PAGE_SIZE)

    _O_GRANU_ELEMS = CFG.O_SWZ_BYTES // CFG.BPE
    # Tensors are [B, S, H, D] with stride_order=(3, 2, 1, 0); D is fastest.
    # PackGQA: the Q box is TILE_M/G tokens x G heads (token-major rows).
    qk_box_q = (1, (QUAD_ROWS if QUAD else CFG.TILE_M) // HEADS_PER_TILE, HEADS_PER_TILE, TMA_QK_GRANU_ELEMS)
    # Paged KV: K/V are [num_pages, page_size, H_kv, D] views of the page pool
    # and a tile is a stack of KV_BOXES row boxes, so the descriptor box is one
    # box tall.  Dense: the full per-CTA tile.
    # Low-bit K/V boxes are in storage elements (NVFP4: bytes, two values each).
    qk_box_k = (1, KV_BOX_ROWS, 1, TMA_QK_GRANU_ELEMS // KV_PACK)
    vo_box_v = (1, KV_BOX_ROWS, 1, TMA_VO_GRANU_ELEMS // KV_PACK)
    vo_box_o = (1, CFG.TILE_M // HEADS_PER_TILE, HEADS_PER_TILE, _O_GRANU_ELEMS)
    stride_order = (3, 2, 1, 0)
    # Paged KV: HND storage ([num_pages, H_kv, page_size, D]) viewed as
    # [page, row, H_kv, D] has the row stride BELOW the head stride, so its
    # descriptor lists dims innermost-first as (D, row, H_kv, page) and the
    # TMA-LDG warp swaps its (head, row) coords to match; NHD is the dense BSHD
    # order with batch -> page.
    k_stride_order = (3, 1, 2, 0) if paged_hnd else stride_order
    v_stride_order = (3, 1, 2, 0) if v_paged_hnd else stride_order

    def _tma_swz(byte_w: int):
        return tmap.TensorMapSwizzle.s128b if byte_w == 128 else tmap.TensorMapSwizzle.s64b if byte_w == 64 else tmap.TensorMapSwizzle.s32b

    tma_q_desc = tmap.create_tensor_map_tiled_from_view(
        q_tensor,
        box_dims=qk_box_q,
        stride_order=stride_order,
        swizzle=_tma_swz(CFG.Q_SWZ_BYTES),
        l2_promotion=tmap.TensorMapL2Promotion.l2_128b,
    )
    tma_k_desc = tmap.create_tensor_map_tiled_from_view(
        k_tensor,
        box_dims=qk_box_k,
        stride_order=k_stride_order,
        swizzle=_tma_swz(CFG.K_SWZ_BYTES // (2 * KV_PACK) if LOW_BIT_KV else CFG.K_SWZ_BYTES),
        l2_promotion=tmap.TensorMapL2Promotion.l2_128b,
    )
    tma_v_desc = tmap.create_tensor_map_tiled_from_view(
        v_tensor,
        box_dims=vo_box_v,
        stride_order=v_stride_order,
        swizzle=_tma_swz(CFG.V_SWZ_BYTES // (2 * KV_PACK) if LOW_BIT_KV else CFG.V_SWZ_BYTES),
        l2_promotion=tmap.TensorMapL2Promotion.l2_128b,
    )
    _o_box = list(vo_box_o)
    if _FP32_PARTIALS:
        # fp32 is 4 bytes; scale the box by the O element's own width so
        # the inner dimension stays inside the swizzle's byte limit.
        _o_box[-1] = max(1, _o_box[-1] * CFG.BPE_O // 4)
    tma_o_desc = tmap.create_tensor_map_tiled_from_view(
        o_tensor,
        box_dims=tuple(_o_box),
        stride_order=stride_order,
        swizzle=_tma_swz(CFG.O_SWZ_BYTES),
        l2_promotion=tmap.TensorMapL2Promotion.l2_128b,
    )

    # One CTA covers CGA_TOKENS Q tokens (TILE_M // PACK_G per packed head, QH/PACK_G packed heads).
    q_supers = (SQ + CGA_TOKENS - 1) // CGA_TOKENS
    # KV split rides the BATCH axis: z = batch + split*B (decoded as b % B, b // B).
    splits_val = n_splits if RUNTIME_SPLIT else cutlass.Int32(SPLIT_KV)
    if cutlass.const_expr(CFG.THD_VARLEN):
        setup_units = n_thd_units
        if cutlass.const_expr(DSM_CLUSTER):
            # Tighten the CUDA-graph-safe THD Q-unit envelope to packed Q tiles: for B sequences with sum <= SQ,
            # sum_b ceil(s_b / CGA_TOKENS) <= floor(max(SQ - 1, 0) / CGA_TOKENS) + B.
            _sq_pos = cute.math.max(cutlass.Int32(SQ), cutlass.Int32(1))
            _packed_env = ((_sq_pos - cutlass.Int32(1)) // cutlass.Int32(CGA_TOKENS) + cutlass.Int32(B)) * cutlass.Int32(QH // HEADS_PER_TILE)
            setup_units = cute.math.min(n_thd_units, _packed_env)
        # One setup launch builds device-side lengths/scheduling and maps.
        # With independent origins, input maps follow each caller's port;
        # split output maps retain the compact partial layout unless DSM_CLUSTER writes final O / Stats directly.
        if cutlass.const_expr(thd_origin_ptrs is not None):
            o_desc_words, origins, offsets = origin_tensors(o_desc_words.iterator, thd_origin_ptrs, cutlass.Int32(B))
            setup_specs = thd_origin_specs[:3] + (None, None) if cutlass.const_expr(SPLIT_KV > 1 and not DSM_CLUSTER) else thd_origin_specs
            build_thd_origins(
                (q_tensor, k_tensor, v_tensor, o_tensor),
                tma_q_desc,
                tma_k_desc,
                tma_v_desc,
                tma_o_desc,
                o_desc_words,
                origins,
                offsets,
                setup_specs,
                seq_kv_lens_tensor,
                thd_q_lens_tensor,
                thd_kv_lens_tensor,
                thd_lens_form,
                cutlass.Int32(B),
                cutlass.Int32(QH // HEADS_PER_TILE),
                cutlass.Int32(CGA_TOKENS),
                setup_units,
                paged=PAGED_KV,
                # BI ranks by KV length too: a bottom-right unit's work follows its keys, and unit order changes no bits.
                rank_by_kv=(SPLIT_KV > 1 or BI) and bool(CFG.BOTTOM_RIGHT) and (CFG.MASK_FLAGS & MASK_SWA) == 0,
                splits=1 if (RUNTIME_SPLIT or DSM_CLUSTER) else SPLIT_KV,
                single_batch_fast=SPLIT_KV > 1,
                # Maps are acquired per work unit only; a class graph's empty declared rows need none.
                skip_empty_maps=DEVICE_SPLIT or DSM_CLUSTER,
            ).launch(grid=(1, 1, 1), block=(THD_SETUP_THREADS, 1, 1), stream=stream)
        else:
            _build_thd_meta_o_descs_kernel(
                o_tensor,
                tma_o_desc,
                tma_k_desc,
                tma_v_desc,
                o_desc_words,
                seq_kv_lens_tensor,
                thd_q_lens_tensor,
                thd_kv_lens_tensor,
                thd_lens_form,
                cutlass.Int32(QH // HEADS_PER_TILE),
                cutlass.Int32(B),
                cutlass.Int64(o_tensor.stride[1]),
                cutlass.Int32(CGA_TOKENS),
                setup_units,
                not PAGED_KV,  # clamp_kv: paged pools have no packed KV total to clamp to
                1 if (RUNTIME_SPLIT or DSM_CLUSTER) else SPLIT_KV,
                SPLIT_KV > 1 and bool(CFG.BOTTOM_RIGHT) and (CFG.MASK_FLAGS & MASK_SWA) == 0,
            ).launch(grid=(1, 1, 1), block=(THD_SETUP_THREADS, 1, 1), stream=stream)
        grid_shape = (
            (setup_units * splits_val, cutlass.Int32(1), cutlass.Int32(1))
            if cutlass.const_expr(DSM_CLUSTER)
            else (n_thd_units * cutlass.Int32(CFG.CGA_M), cutlass.Int32(1), cutlass.Int32(1))
        )
    else:
        grid_shape = (
            (q_supers, QH // HEADS_PER_TILE, B * splits_val)
            if cutlass.const_expr(CFG.SCHEDULER_POLICY == SCHED_NATURAL)
            else (q_supers * (QH // HEADS_PER_TILE) * B * splits_val, 1, 1)
        )

    _k_pos = (
        tma_q_desc,
        tma_k_desc,
        tma_v_desc,
        tma_o_desc,
        lse_tensor,
        sinks_tensor,
        seq_kv_lens_tensor,
        o_desc_words,
        cutlass.Int32(SQ),
        cutlass.Int32(SKV),
        cutlass.Int32(q_supers),
        cutlass.Int32(QH // HEADS_PER_TILE),
        cutlass.Int32(B),
        cutlass.Int32(QH // KH),
        scale_softmax_log2,
        seq_q_lens_addr,
        o_partial_f32,
        block_table_tensor,
        block_table_v_tensor,
        ragged_q_addr,
        ragged_q_div,
        paged_hnd,
        ragged_q_i64,
        o_tensor if cutlass.const_expr(DIRECT_O or DSM_CLUSTER) else None,
    )
    _k_kw = dict(
        thd_origins=origins if cutlass.const_expr(thd_origin_ptrs is not None) else None,
        o_scale=o_scale if cutlass.const_expr(O_SCALE) else None,
        thd_o_row=3 if cutlass.const_expr(thd_origin_specs is not None and thd_origin_specs[3] is not None) else -1,
        sf_k_tensor=sf_k_tensor if cutlass.const_expr(NVFP4_KV or TH_KV) else None,
        sf_v_tensor=sf_v_tensor if cutlass.const_expr(NVFP4_KV or TH_KV) else None,
        n_splits=splits_val,
        split_rows=split_rows if DEVICE_SPLIT else cutlass.Int32(0),
        split_sm_count=split_sm_count if DEVICE_SPLIT else cutlass.Int32(0),
        split_pitch=split_pitch if DEVICE_SPLIT else cutlass.Int32(0),
        split_count=split_count if DEVICE_SPLIT else None,
        **({"key_mask": key_mask_tensor} if KEY_MASK else {}),
        k_pool=k_tensor if cutlass.const_expr(TMA_GATHER or RAW_GATHER) else None,
        v_pool=v_tensor if cutlass.const_expr(TMA_GATHER or RAW_GATHER) else None,
        use_pdl=use_pdl,
        final_o_tensor=final_o_tensor,
        final_lse_tensor=final_lse_tensor,
        v_paged_hnd=v_paged_hnd,
        attn_scale_tensor=(cute.make_tensor(attn_scale_ptr, cute.make_layout((1,), stride=(1,))) if cutlass.const_expr(attn_scale_ptr is not None) else None),
    )

    if cutlass.const_expr(DSM_CLUSTER):
        _kernel(*_k_pos, **_k_kw).launch(
            grid=grid_shape,
            block=[CFG.THREADS_PER_CTA, 1, 1],
            cluster=(
                (splits_val, cutlass.Int32(1), cutlass.Int32(1)) if cutlass.const_expr(CFG.THD_VARLEN) else (cutlass.Int32(1), cutlass.Int32(1), splits_val)
            ),
            stream=stream,
            use_pdl=use_pdl,
        )
    else:
        _kernel(*_k_pos, **_k_kw).launch(
            grid=grid_shape,
            block=[CFG.THREADS_PER_CTA, 1, 1],
            cluster=(1, 1, SPLIT_KV) if cutlass.const_expr(final_o_tensor is not None) else (1, 1, 1),
            stream=stream,
            use_pdl=use_pdl,
        )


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
    ragged_q_addr: cutlass.Int64,
    ragged_q_div: cutlass.Int64,
    d_qk: cutlass.Constexpr[int],
    d_v: cutlass.Constexpr[int],
    lse_kind: cutlass.Constexpr[str],
    paged_hnd: cutlass.Constexpr[bool],
    ragged_q_i64: cutlass.Constexpr[bool],
    paged_v_hnd: cutlass.Constexpr = None,
    table_v_strides: Optional[Tuple[cutlass.Int64, cutlass.Int64]] = None,
    thd_origin_ptrs=None,
    thd_origin_specs: cutlass.Constexpr = None,
    o_scale: Optional[cutlass.Float32] = None,
    sf_k_ptr: Optional[cute.Pointer] = None,
    sf_v_ptr: Optional[cute.Pointer] = None,
    sf_k_strides: Optional[Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64]] = None,
    sf_v_strides: Optional[Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64]] = None,
    final_o_ptr: Optional[cute.Pointer] = None,
    final_lse_ptr: Optional[cute.Pointer] = None,
    final_o_strides: Optional[Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64]] = None,
    final_lse_strides: Optional[Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64]] = None,
    stream: _cuda_driver.CUstream = None,
    key_mask_ptr: Optional[cute.Pointer] = None,
    key_mask_strides=None,
    n_splits=None,
    split_rows=None,
    split_sm_count=None,
    split_pitch=None,
    split_count_ptr=None,
    use_pdl: cutlass.Constexpr[bool] = False,
    attn_scale_ptr: Optional[cute.Pointer] = None,
) -> None:
    """Bind the shared explicit SDPA ABI and launch the existing decode kernel.

    The private raw entry assumes validated operands, including the compiled GQA
    ratio. Graph/adapter calls bind through prepared.py; direct tests use launch_f16.

    ``ragged_q_addr`` / ``ragged_q_div`` (CFG.RAGGED_Q only): the (B+1,) int32 Q
    ragged offsets and the 64-bit elements-per-token divisor; ``problem_size[5]`` then
    carries the packed Q view's token capacity (0 and unused otherwise).
    """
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
        thd=CFG.THD_VARLEN,
        split_kv=1 if DSM_CLUSTER else SPLIT_KV,
        # A device-chosen count (n_splits 0) addresses up to DEVICE_SPLIT_LAYOUT_MAX partial slabs within its token budget.
        split_extent=None if DSM_CLUSTER else ((_partial_extent(n_splits) if DEVICE_SPLIT else n_splits) if RUNTIME_SPLIT else None),
        tensor_map_qwords=16,
        paged=PAGED_KV,
        page_size=PAGE_SIZE,
        block_table_ptr=block_table_ptr,
        block_table_v_ptr=block_table_v_ptr,
        table_strides=table_strides,
        table_v_strides=table_v_strides,
        n_pages=n_pages,
        stats_planes=2 if BI and SPLIT_KV > 1 else 1,
    )
    if cutlass.const_expr(RAGGED_Q):
        # The packed [1, T, H, D] Q view (token capacity in problem_size[5]);
        # the row coordinate is the batch's ragged offset (TMA-LDG warp).
        q_tensor = _bshd_view(q_ptr, 1, problem_size[5], problem_size[1], d_qk, q_strides, True)
    sf_k_tensor = sf_v_tensor = None
    if cutlass.const_expr(NVFP4_KV):
        # Packed K / V as bytes (D / 2 per key) over the caller's byte strides, and their block scales (D / 16 per key):
        # dense (B, S_kv, H_kv, .), paged pools (pages, page, H_kv, .).
        rows = (n_pages, PAGE_SIZE) if cutlass.const_expr(PAGED_KV) else (problem_size[0], problem_size[4])
        k_tensor = _bshd_view(k_ptr, *rows, problem_size[2], d_qk // 2, k_strides, False)
        v_tensor = _bshd_view(v_ptr, *rows, problem_size[2], d_v // 2, v_strides, False)
        sf_k_tensor = _bshd_view(sf_k_ptr, *rows, problem_size[2], d_qk // 16, sf_k_strides, False)
        sf_v_tensor = _bshd_view(sf_v_ptr, *rows, problem_size[2], d_v // 16, sf_v_strides, False)
    if cutlass.const_expr(TH_KV):
        # FP32 per-key scales: K's dims with D -> 1, addressed like K / V (dense (B, S_kv, H_kv, 1), paged (pages, page, H_kv, 1)).
        rows = (n_pages, PAGE_SIZE) if cutlass.const_expr(PAGED_KV) else (problem_size[0], problem_size[4])
        sf_k_tensor = _bshd_view(sf_k_ptr, *rows, problem_size[2], 1, sf_k_strides, False)
        sf_v_tensor = _bshd_view(sf_v_ptr, *rows, problem_size[2], 1, sf_v_strides, False)

    # In-launch reduction: the caller's final O / Stats in their own strides (the partial slabs stay on o_ptr / lse_ptr).
    final_o_tensor = None
    final_lse_tensor = None
    if cutlass.const_expr(final_o_ptr is not None):
        B, QH, _KH, SQ, _SKV, _ = problem_size
        final_o_tensor = cute.make_tensor(final_o_ptr, cute.make_layout((B, SQ, QH, d_v), stride=(*final_o_strides, 1)))
        if cutlass.const_expr(final_lse_ptr is not None):
            final_lse_tensor = cute.make_tensor(final_lse_ptr, cute.make_layout((B, QH, SQ), stride=final_lse_strides))

    _launch(
        q_tensor,
        k_tensor,
        v_tensor,
        o_tensor,
        lse_tensor,
        sinks_tensor,
        seq_kv_lens_tensor,
        o_desc_words,
        problem_size,
        n_thd_units,
        thd_q_lens_tensor,
        thd_kv_lens_tensor,
        thd_lens_form,
        scale_softmax_log2,
        seq_q_lens_addr,
        o_partial_f32,
        block_table_tensor,
        block_table_v_tensor,
        paged_hnd,
        ragged_q_addr,
        ragged_q_div,
        ragged_q_i64,
        thd_origin_ptrs,
        thd_origin_specs,
        final_o_tensor,
        final_lse_tensor,
        stream,
        o_scale=o_scale,
        sf_k_tensor=sf_k_tensor,
        sf_v_tensor=sf_v_tensor,
        key_mask_tensor=sdpa_key_mask_tensor(key_mask_ptr, problem_size, key_mask_strides),
        n_splits=n_splits,
        split_rows=split_rows,
        split_sm_count=split_sm_count,
        split_pitch=split_pitch,
        split_count=(
            cute.make_tensor(split_count_ptr, cute.make_layout((1,), stride=(1,))) if cutlass.const_expr(DEVICE_SPLIT and split_count_ptr is not None) else None
        ),
        use_pdl=use_pdl,
        v_paged_hnd=paged_hnd if cutlass.const_expr(paged_v_hnd is None) else paged_v_hnd,
        attn_scale_ptr=attn_scale_ptr,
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
    ragged_q_addr: cutlass.Int64,
    ragged_q_div: cutlass.Int64,
    d_qk: cutlass.Constexpr[int],
    d_v: cutlass.Constexpr[int],
    lse_kind: cutlass.Constexpr[str],
    paged_hnd: cutlass.Constexpr[bool],
    ragged_q_i64: cutlass.Constexpr[bool],
    paged_v_hnd: cutlass.Constexpr = None,
    table_v_strides: Optional[Tuple[cutlass.Int64, cutlass.Int64]] = None,
    thd_origin_ptrs=None,
    thd_origin_specs: cutlass.Constexpr = None,
    o_scale: Optional[cutlass.Float32] = None,
    sf_k_ptr: Optional[cute.Pointer] = None,
    sf_v_ptr: Optional[cute.Pointer] = None,
    sf_k_strides: Optional[Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64]] = None,
    sf_v_strides: Optional[Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64]] = None,
    final_o_ptr: Optional[cute.Pointer] = None,
    final_lse_ptr: Optional[cute.Pointer] = None,
    final_o_strides: Optional[Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64]] = None,
    final_lse_strides: Optional[Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64]] = None,
    attn_scale_ptr: Optional[cute.Pointer] = None,
    stream: _cuda_driver.CUstream = None,
    use_pdl: cutlass.Constexpr[bool] = False,
) -> None:
    """The plain host entry: :func:`_host_chain` without a key mask."""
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
        ragged_q_addr,
        ragged_q_div,
        d_qk,
        d_v,
        lse_kind,
        paged_hnd,
        ragged_q_i64,
        thd_origin_ptrs=thd_origin_ptrs,
        thd_origin_specs=thd_origin_specs,
        o_scale=o_scale,
        sf_k_ptr=sf_k_ptr,
        sf_v_ptr=sf_v_ptr,
        sf_k_strides=sf_k_strides,
        sf_v_strides=sf_v_strides,
        final_o_ptr=final_o_ptr,
        final_lse_ptr=final_lse_ptr,
        final_o_strides=final_o_strides,
        final_lse_strides=final_lse_strides,
        stream=stream,
        use_pdl=use_pdl,
        paged_v_hnd=paged_v_hnd,
        table_v_strides=table_v_strides,
        attn_scale_ptr=attn_scale_ptr,
    )


@cute.jit
def _host_dsm_rt(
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
    ragged_q_addr: cutlass.Int64,
    ragged_q_div: cutlass.Int64,
    d_qk: cutlass.Constexpr[int],
    d_v: cutlass.Constexpr[int],
    lse_kind: cutlass.Constexpr[str],
    paged_hnd: cutlass.Constexpr[bool],
    ragged_q_i64: cutlass.Constexpr[bool],
    paged_v_hnd: cutlass.Constexpr = None,
    table_v_strides: Optional[Tuple[cutlass.Int64, cutlass.Int64]] = None,
    thd_origin_ptrs=None,
    thd_origin_specs: cutlass.Constexpr = None,
    o_scale: Optional[cutlass.Float32] = None,
    sf_k_ptr: Optional[cute.Pointer] = None,
    sf_v_ptr: Optional[cute.Pointer] = None,
    sf_k_strides: Optional[Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64]] = None,
    sf_v_strides: Optional[Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64]] = None,
    n_splits: cutlass.Int32 = 2,
    attn_scale_ptr: Optional[cute.Pointer] = None,
    stream: _cuda_driver.CUstream = None,
    use_pdl: cutlass.Constexpr[bool] = False,
) -> None:
    """DSM Cluster host entry with runtime cluster width ``n_splits`` (shared across all cluster sizes 2..16)."""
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
        ragged_q_addr,
        ragged_q_div,
        d_qk,
        d_v,
        lse_kind,
        paged_hnd,
        ragged_q_i64,
        thd_origin_ptrs=thd_origin_ptrs,
        thd_origin_specs=thd_origin_specs,
        o_scale=o_scale,
        sf_k_ptr=sf_k_ptr,
        sf_v_ptr=sf_v_ptr,
        sf_k_strides=sf_k_strides,
        sf_v_strides=sf_v_strides,
        n_splits=n_splits,
        stream=stream,
        use_pdl=use_pdl,
        paged_v_hnd=paged_v_hnd,
        table_v_strides=table_v_strides,
        attn_scale_ptr=attn_scale_ptr,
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
    ragged_q_addr: cutlass.Int64,
    ragged_q_div: cutlass.Int64,
    key_mask_ptr: cute.Pointer,
    key_mask_strides: Tuple[cutlass.Int64, cutlass.Int64],
    d_qk: cutlass.Constexpr[int],
    d_v: cutlass.Constexpr[int],
    lse_kind: cutlass.Constexpr[str],
    paged_hnd: cutlass.Constexpr[bool],
    ragged_q_i64: cutlass.Constexpr[bool],
    paged_v_hnd: cutlass.Constexpr = None,
    table_v_strides: Optional[Tuple[cutlass.Int64, cutlass.Int64]] = None,
    thd_origin_ptrs=None,
    thd_origin_specs: cutlass.Constexpr = None,
    o_scale: Optional[cutlass.Float32] = None,
    stream: _cuda_driver.CUstream = None,
    use_pdl: cutlass.Constexpr[bool] = False,
) -> None:
    """The KEY_MASK host entry: the key_mask pointer (uint32 words) and its (batch, row) element strides follow the
    ragged-Q slots."""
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
        ragged_q_addr,
        ragged_q_div,
        d_qk,
        d_v,
        lse_kind,
        paged_hnd,
        ragged_q_i64,
        thd_origin_ptrs=thd_origin_ptrs,
        thd_origin_specs=thd_origin_specs,
        o_scale=o_scale,
        stream=stream,
        key_mask_ptr=key_mask_ptr,
        key_mask_strides=key_mask_strides,
        use_pdl=use_pdl,
        paged_v_hnd=paged_v_hnd,
        table_v_strides=table_v_strides,
    )


@cute.jit
def _host_split(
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
    ragged_q_addr: cutlass.Int64,
    ragged_q_div: cutlass.Int64,
    d_qk: cutlass.Constexpr[int],
    d_v: cutlass.Constexpr[int],
    lse_kind: cutlass.Constexpr[str],
    paged_hnd: cutlass.Constexpr[bool],
    ragged_q_i64: cutlass.Constexpr[bool],
    paged_v_hnd: cutlass.Constexpr = None,
    table_v_strides: Optional[Tuple[cutlass.Int64, cutlass.Int64]] = None,
    thd_origin_ptrs=None,
    thd_origin_specs: cutlass.Constexpr = None,
    o_scale: Optional[cutlass.Float32] = None,
    stream: _cuda_driver.CUstream = None,
    n_splits: cutlass.Int32 = None,
    split_rows: cutlass.Int32 = None,
    split_sm_count: cutlass.Int32 = None,
    split_pitch: cutlass.Int32 = None,
    split_count_ptr: Optional[cute.Pointer] = None,
    attn_scale_ptr: Optional[cute.Pointer] = None,
) -> None:
    """The packed-split host entry with the runtime KV split count (``PARAMS.runtime_split``); no key mask or K/V scale
    pointers (``_validate_params`` refuses those with ``runtime_split``)."""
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
        ragged_q_addr,
        ragged_q_div,
        d_qk,
        d_v,
        lse_kind,
        paged_hnd,
        ragged_q_i64,
        thd_origin_ptrs=thd_origin_ptrs,
        thd_origin_specs=thd_origin_specs,
        o_scale=o_scale,
        stream=stream,
        n_splits=n_splits,
        split_rows=split_rows,
        split_sm_count=split_sm_count,
        split_pitch=split_pitch,
        split_count_ptr=split_count_ptr,
        paged_v_hnd=paged_v_hnd,
        table_v_strides=table_v_strides,
        attn_scale_ptr=attn_scale_ptr,
    )


if DSM_CLUSTER and RUNTIME_SPLIT:
    _host = _host_dsm_rt


EXPLICIT_ABI = True  # pointer/int host entry; the adapter builds the argument list itself
# THD writes packed Stats directly (unsplit or DSM_CLUSTER). The D128 ragged-Q decode leg writes
# dense split-major partials; its combine places the final packed rows.
LSE_KINDS = ("token", "head", "padded") if CFG.THD_VARLEN and (SPLIT_KV == 1 or DSM_CLUSTER) else ("dense",)


@lru_cache(maxsize=None)
def compile_thd_split(
    *,
    has_lse: bool = True,
    lse_kind: str = "head",
    paged_hnd: bool = False,
    paged_v_hnd: Optional[bool] = None,
    has_sink: bool = False,
    thd_origin_specs=None,
    use_pdl: bool = False,
    has_device_scale: bool = False,
) -> Callable:
    """Compile only from plan facts; every token capacity and stride is dynamic. ``use_pdl`` is declined: the shared
    packed split host traces its combine without the programmatic-dependent-launch form. ``has_device_scale`` (APPENDED): as
    :func:`compile`'s."""
    if has_device_scale and (BI or LOW_BIT_KV or O_SCALE or PARAMS.negate_scores):
        raise ValueError("has_device_scale: half Q/K/V without the batch-invariant class, O scaling or a negated-score plan")
    if use_pdl:
        raise NotImplementedError("use_pdl=True: the packed THD split host carries no programmatic-dependent-launch form; declare use_pdl=False")
    supported_shape = (CFG.TILE_K == CFG.TILE_O == 64) or (
        CFG.TILE_O == 128 and (CFG.TILE_K == 128 or (CFG.TILE_K == 192 and not PAGED_KV and not CFG.PACK_GQA))
    )
    if not (CFG.THD_VARLEN and SPLIT_KV > 1 and supported_shape):
        raise ValueError("packed split requires D64, D128, or unpacked nonpaged D192 THD")
    if thd_origin_specs is not None and not (CFG.TILE_O in (64, 128) and thd_origin_specs[0] is not None):
        raise ValueError("physical split origins require D64/D128 or nonpaged D192 with Q offsets")
    if paged_v_hnd is None:
        paged_v_hnd = paged_hnd
    cache_key = _template_key(globals(), locals(), "compile_thd_split")
    if has_sink and not (CFG.TILE_K == CFG.TILE_O == 128 and PAGED_KV and not CFG.HAS_SINK):
        raise ValueError("packed split sinks require sink-free D128 paged partials")
    return _compile_thd_split_host(
        _host_split if RUNTIME_SPLIT else _host,
        CFG,
        STORAGE_DTYPE,
        cache_key,
        has_lse=has_lse,
        lse_kind=lse_kind,
        paged_hnd=paged_hnd,
        paged_v_hnd=paged_v_hnd,
        ragged_q_slots=True,
        has_sink=has_sink,
        thd_origin_specs=thd_origin_specs,
        kv_dtype=KV_STORAGE_DTYPE,
        o_scale=O_SCALE,
        runtime_split=RUNTIME_SPLIT,
        device_split=DEVICE_SPLIT,
        side_scales=(cutlass.Uint8, 1) if NVFP4_KV else (cutlass.Float32, 4) if TH_KV else None,
        device_scale=has_device_scale,
    )


# The in-launch reduction of this body is the plan's CLUSTER_K_REDUCE knob: an adapter never turns it on by itself.
CLUSTER_COMBINE_BY_KNOB = True


def cluster_combine_supported(d_qk: int, d_v: int) -> bool:
    """Whether THIS rendering has the in-launch reduction: either DSM_CLUSTER (2..16 chunks over THD or Dense/Paged, with optional
    sinks and base-2 Stats) or the legacy global-memory lean fold (2..8 chunks on the natural non-THD grid)."""
    if DSM_CLUSTER:
        return bool(
            SPLIT_KV >= 2
            and CFG.TILE_K == 128
            and CFG.TILE_O == 128
            and not QUAD
            and CFG.CTA_MMA == 1
            and CFG.TILES_Q == 1
            and (CFG.THD_VARLEN or CFG.SCHEDULER_POLICY == SCHED_NATURAL)
            and not RAGGED_Q
            and not LOW_BIT_KV
            and not O_SCALE
            and not KEY_MASK
            and not BI
            and not DEVICE_SPLIT
            and 0 < d_v <= CFG.TILE_O
            and d_v % 4 == 0
            and CFG.DTYPE_O == CFG.DTYPE_QKV
        )
    return bool(
        2 <= SPLIT_KV <= _FOLD_MAX_SPLITS
        and CFG.TILE_K == 128
        and CFG.TILE_O == 128
        and not QUAD
        and CFG.CTA_MMA == 1
        and CFG.TILES_Q == 1
        and CFG.SCHEDULER_POLICY == SCHED_NATURAL
        and not CFG.THD_VARLEN
        and not RAGGED_Q
        and not LOW_BIT_KV
        and not O_SCALE
        and not KEY_MASK
        and not BI
        and not RUNTIME_SPLIT
        and not DEVICE_SPLIT
        and 0 < d_v <= CFG.TILE_O
        and d_v % 4 == 0
        and CFG.DTYPE_O == CFG.DTYPE_QKV
        and not CFG.HAS_SINK
        and not CFG.STATS_LOG2
    )


@lru_cache(maxsize=None)
def compile(  # noqa: A001
    d_qk: int = CFG.TILE_K,
    d_v: int = CFG.TILE_O,
    has_lse: bool = True,
    lse_kind: str = "dense",
    paged_hnd: bool = False,
    ragged_i64: bool = False,
    thd_origin_specs=None,
    has_key_mask: bool = False,
    use_pdl: bool = False,
    cluster_combine: bool = False,
    has_final_lse: bool = True,
    paged_v_hnd: Optional[bool] = None,
    has_device_scale: bool = False,
) -> Callable:
    """Compile the shared pointer ABI for dense/paged decode and DSM-cluster THD/dense reduction. Shapes and strides
    are runtime arguments; head-dim envelopes, Stats presence, pool layout and the
    ragged-Q offset width (``ragged_i64``: int64 offsets; int32 otherwise -- CFG.RAGGED_Q
    only) are specializations. All stride fakes, including page tables, are Int64. ``has_key_mask`` (APPENDED) binds the
    key_mask slots through :func:`_host_key_mask` and must agree with the module's KEY_MASK. ``use_pdl`` (APPENDED) launches
    the kernel as a programmatic dependent of the grid in front of it on the stream. ``cluster_combine`` (APPENDED) traces the
    in-launch reduction of the split partials: the host entry then takes the final O / Stats pointers and strides.
    ``has_final_lse`` is read with it only: False compiles the final Stats store out. ``has_device_scale`` (APPENDED) binds a
    device FP32 attn_scale through ``attn_scale_ptr``, of any sign; ``scale_softmax_log2`` then carries log2(e)."""
    if paged_v_hnd is not None and bool(paged_v_hnd) == bool(paged_hnd):
        paged_v_hnd = None
    _cache_key = _template_key(globals(), locals(), "compile")
    if has_key_mask != KEY_MASK:
        raise ValueError(f"compile(has_key_mask={has_key_mask}) disagrees with the module's KEY_MASK={KEY_MASK}")
    if ragged_i64 and not RAGGED_Q:
        raise ValueError("ragged_i64 is a RAGGED_Q specialization")
    if has_device_scale and (has_key_mask or BI or LOW_BIT_KV or O_SCALE or PARAMS.negate_scores):
        raise ValueError("has_device_scale: half Q/K/V without key_mask, the batch-invariant class, O scaling or a negated-score plan")
    if LOW_BIT_KV and (d_qk, d_v) not in (((128, 128), (64, 64)) if BI else ((128, 128),)):
        raise ValueError("independent FP8 KV storage requires exact D128 head dimensions (D64 or D128 in the batch-invariant class)")
    # Ragged K/V: the block-scale staging follows K's and V's token origins, so ragged Q over dense K/V has no scale addressing.
    if NVFP4_KV and RAGGED_Q and not PAGED_KV:
        raise ValueError("NVFP4 K/V: dense K/V with dense Q, paged K/V, or ragged K/V")
    # Ragged K/V: the scale staging follows K's and V's token origins, so ragged Q over dense K/V has no scale addressing.
    if TH_KV and (RAGGED_Q and not PAGED_KV or QUAD):
        raise ValueError("per-key K / V scales: dense K/V with dense Q, paged K/V, or ragged K/V, on the one-warpgroup softmax body")
    if not (0 < d_qk <= CFG.TILE_K and 0 < d_v <= CFG.TILE_O):
        raise ValueError(f"d128 envelope: need 0 < d_qk <= {CFG.TILE_K} and 0 < d_v <= {CFG.TILE_O}; got ({d_qk}, {d_v})")
    if (d_qk * CFG.BPE) % 16 != 0 or (d_v * CFG.BPE_O) % 16 != 0:
        raise ValueError(f"d128 envelope: d_qk*BPE and d_v*BPE must be 16-byte multiples (TMA global-stride rule); got ({d_qk}, {d_v}) at BPE={CFG.BPE}")
    if SPLIT_KV > 1 and not DSM_CLUSTER and not has_lse:
        raise ValueError("d128: split_kv > 1 requires has_lse=True (the per-split LSE drives the combine)")
    if lse_kind not in LSE_KINDS:
        raise ValueError(f"lse_kind must be one of {LSE_KINDS}; got {lse_kind!r}")
    if (paged_hnd or paged_v_hnd) and not PAGED_KV:
        raise ValueError("paged_hnd is a paged-KV specialization")
    if DSM_CLUSTER:
        if not cluster_combine or not cluster_combine_supported(d_qk, d_v) or use_pdl:
            raise ValueError("DSM_CLUSTER requires cluster_combine=True, exact half D128 geometry, and use_pdl=False")
    elif cluster_combine and (not cluster_combine_supported(d_qk, d_v) or not has_lse or thd_origin_specs is not None):
        raise ValueError(
            f"cluster_combine needs 2 .. {_FOLD_MAX_SPLITS} KV chunks on the D128 tile's natural grid with partial Stats, O in the Q/K/V type, "
            "and no THD, ragged queries, sink or base-2 Stats"
        )
    if thd_origin_specs is not None:
        supported_origins = (PAGED_KV and CFG.TILE_K == CFG.TILE_O == 64) or (not PAGED_KV and CFG.TILE_K == 192 and CFG.TILE_O == 128) or BI or DSM_CLUSTER
        if not (CFG.THD_VARLEN and (SPLIT_KV == 1 or DSM_CLUSTER) and supported_origins):
            raise ValueError("unsplit physical origins require paged D64, nonpaged D192, DSM cluster or batch-invariant THD")
        if len(thd_origin_specs) != 5:
            raise ValueError("physical origins require five Q/K/V/O/Stats specifications")
    gmem = cute.AddressSpace.gmem

    def P(dtype, align=16):
        return cute.runtime.make_ptr(dtype, 16, gmem, assumed_align=align)  # fake: type only

    i32 = cutlass.Int32(0)
    i64_3 = (cutlass.Int64(0),) * 3  # stride slots: Int64 leaves, see _host
    key_mask_slots = (P(cutlass.Int32, 4), (cutlass.Int64(0), cutlass.Int64(0))) if has_key_mask else ()
    dsm_rt_kw = (
        dict(n_splits=i32)
        if (DSM_CLUSTER and RUNTIME_SPLIT)
        else dict(
            final_o_ptr=P(STORAGE_DTYPE, 2) if (cluster_combine and not DSM_CLUSTER) else None,
            final_lse_ptr=P(cutlass.Float32, 4) if (cluster_combine and not DSM_CLUSTER and has_final_lse) else None,
            final_o_strides=i64_3,
            final_lse_strides=i64_3,
        )
    )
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
        P(cutlass.Int32, 4) if CFG.THD_VARLEN else None,
        P(cutlass.Int32, 4) if CFG.THD_VARLEN else None,
        i32 if CFG.THD_VARLEN else None,
        P(cutlass.Float32) if _FP32_PARTIALS else None,
        P(cutlass.Int32, 4) if PAGED_KV else None,
        P(cutlass.Int32, 4) if PAGED_KV else None,
        (cutlass.Int64(0), cutlass.Int64(0)),
        i32,
        cutlass.Int64(0),
        cutlass.Int64(1),
        *key_mask_slots,
        d_qk,
        d_v,
        lse_kind,
        paged_hnd,
        bool(ragged_i64),
        stream=cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False),
        options="--enable-tvm-ffi",
        cache_key=_cache_key,
        # Template params in the key carry every device fact this kernel uses; SM count and L2 are not baked.
        portable=True,
        symbol="frost_sdpa_fwd_decode",
        thd_origin_ptrs=(
            tuple(P(cutlass.Int64 if spec[3] == 64 else cutlass.Int32, spec[3] // 8) if spec is not None else None for spec in thd_origin_specs)
            if thd_origin_specs is not None
            else None
        ),
        thd_origin_specs=thd_origin_specs,
        o_scale=cutlass.Float32(1.0) if O_SCALE else None,
        use_pdl=bool(use_pdl),
        table_v_strides=(cutlass.Int64(0),) * 2 if PAGED_KV else None,
        paged_v_hnd=paged_v_hnd,
        **(
            {}
            if has_key_mask
            else dict(
                sf_k_ptr=P(cutlass.Uint8, 1) if NVFP4_KV else P(cutlass.Float32, 4) if TH_KV else None,
                sf_v_ptr=P(cutlass.Uint8, 1) if NVFP4_KV else P(cutlass.Float32, 4) if TH_KV else None,
                sf_k_strides=i64_3 if NVFP4_KV or TH_KV else None,
                sf_v_strides=i64_3 if NVFP4_KV or TH_KV else None,
                **dsm_rt_kw,
                attn_scale_ptr=P(cutlass.Float32, 4) if has_device_scale else None,
            )
        ),
    )
