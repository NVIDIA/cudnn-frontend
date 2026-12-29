# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Port (from the pre-upstream DSL) of the pre-upstream prefill SDPA MXFP8 kernel
(dsv3 / llama / gptoss: block-scale MXFP8 inputs, TILES_Q = 2,
2 softmax warpgroups, 4 correction warps, persistent try_cancel
scheduler).  Same pipeline structure as the FP8 twin.

The softmax ROW-SUM rides the tensor core, exactly as the per-tensor FP8 sibling
``sm107/d192_fp8_multi_q/kernel.py`` does it: an N=16 ones-BMM runs over the same
quantized P tile that BMM2 consumes, accumulating the softmax denominator into
16 TMEM columns behind each sub-tile's O.  The softmax warps never build it in
registers, and the correction warp's alpha-rescale covers O and the running
denominator in one contiguous span.  TMEM is re-laid-out for those two spans
(``KernelTmemLayout`` below; at d_qk=192 it packs 576/576 with zero slack, which
is why the map is derived and the overflow is an import-time raise), and the
final (total_max, total_sum) stats move onto the S_acc heads -- which is what
makes the new ``mb_stats_read`` gate load-bearing.

NUMERICS: the denominator is now the sum of the QUANTIZED P rather than the fp32
P before the cast -- the FP8 sibling's definition.  O becomes self-consistent
(the per-element rounding bias cancels between numerator and denominator), while
LSE = max + log(sum P) moves by the relative rounding of a >= 128-term sum.

At d_qk=128 every scale-factor tile is 4 TMEM columns, so the same map ends at
564 with 12 columns spare; the body is kept byte-identical to
``sm107/d192_mxfp8_multi_q/kernel.py`` (diff the two files) rather than spending
that slack on a second stats placement.  The 1 KiB ones tile is the top SMEM
slab, at 167 KiB with a half-precision O.
"""

from cudnn.frost.compiled_cache import template_key as _template_key
import sys
from typing import Callable, Optional, Tuple


from cutlass.experimental import primitives as nvvm
from cutlass.experimental.primitives import vote_sync, VoteSync
from cutlass._mlir.dialects import arith

import cutlass
from cutlass.experimental import primitives as prims
import cutlass.cute as cute
from cudnn.frost.tile_dsl.mask import _div_up
from cutlass.base_dsl.typing import Pointer
from cutlass.experimental.cuda import tensor_map as tmap
import cuda.bindings.driver as _cuda_driver  # noqa: F401

from dataclasses import dataclass, replace
from typing import NamedTuple

# Config comes from the FROST template loader, NOT an env var: the pre-upstream
# kernels picked a flavor with an env var + a sdpa_config_<flavor> module, which the
# FROST engine contract forbids ("no environment variables for configuration" --
# parameters travel as typed dataclasses). The loader injects
# FROST_TEMPLATE_PARAMS before this body runs; the default keeps a plain
# `import` usable as a standalone driver.
from cudnn.sdpa.fwd.config_common import E4M3_P_CAST_LOG2_SCALE
from cudnn.sdpa.fwd.config_sm107 import TemplateParams, make_cfg_d64_mxfp8, make_cfg_d128_mxfp8
from cudnn.sdpa.fwd.kernels.sm107.d128_mxfp8_multi_q import contract as _implementation_contract

TEMPLATE_NAME = _implementation_contract.TEMPLATE_NAME

PARAMS: TemplateParams = globals().get("FROST_TEMPLATE_PARAMS", TemplateParams())
# One pipeline, two head-dim geometries (TemplateParams.d_flavor), as sm100/d128_mxfp8_multi_q/kernel.py.
_MAKE_CFG = {64: make_cfg_d64_mxfp8, 128: make_cfg_d128_mxfp8}
if PARAMS.d_flavor not in _MAKE_CFG:
    raise ValueError(f"prefill_d128_mxfp8 (sm107): d_flavor must be 64 or 128; got {PARAMS.d_flavor}")
CFG, _TMA = _MAKE_CFG[PARAMS.d_flavor](PARAMS)
# Paged KV (CFG.PAGED_KV): K/V and their F8_128x4 scale-factor pools are addressed through the block tables -- the page
# id is the TMA batch coordinate of the K/V AND SF descriptors and the tile inside the page the SF tile coordinate (the
# SM100 sibling's specialization, sm100/d128_mxfp8_multi_q/kernel.py); page -1 past a sequence's live pages is TMA-OOB zero
# fill.  A page holds whole 128-row SF atom sets, so PAGE_SIZE is a multiple of TILE_N (config_sm107 backstops it).
# Paging changes the TMA-LDG warp's coordinates and the host's descriptor extents only: no SMEM, so the version-0
# descriptor window and the k_dim=1 / TILE_K_HW=64 pin below are untouched.
PAGED_KV = bool(CFG.PAGED_KV)
PAGE_SIZE = CFG.PAGE_SIZE if PAGED_KV else 0
if PAGED_KV and PAGE_SIZE % CFG.TILE_N != 0:
    raise ValueError(f"prefill_d128_mxfp8_sm107: paged_kv needs page_size to be a multiple of {CFG.TILE_N}; got {PAGE_SIZE}")
TILES_PER_PAGE = PAGE_SIZE // CFG.TILE_N if PAGED_KV else 1

# tcgen05 SMEM-descriptor version for EVERY SmemTile in this module -- ONE
# decision point, wired into every construction below rather than repeated as a
# per-tile literal.  A version-0 descriptor's ``start_address`` is 14 bits = a
# 256 KiB window; Rubin raises the per-CTA SMEM cap to 327 KiB, so an operand
# buffer at or above 256 KiB wraps to offset 0 and the MMA multiplies whatever
# sits at the bottom of SMEM.  This flavor's buffers all stay below the line.
#
# Do NOT re-literal this at a call site: the d512 MXFP8 sibling shipped NaN on
# 100% of cells because its scale-factor tiles were declared UNDER a comment
# claiming "every operand tile here carries desc_version=1" -- without the
# kwarg.  A single constant makes that class of drift impossible, and
# test_sm107_descriptor_version_matches_the_smem_budget asserts it.
DESC_VERSION: int = 0
# Retry form of the per-KV-iteration RING waits (k/v/q _full/_empty, bmm1_done / bmm2_ready / bmm2_done, stat_* / xfer_*,
# s_acc / o_empty, empty_mainloop): every such site is spelled ``.wait(..., spin=SPIN_RING_WAITS)``; the waits a warp
# parks in for a whole tile (scheduler payload, tmem_dealloc, the TMA-STG's O-ready wait) and the end-of-kernel drains
# keep the default sleeping form.  ``spin=True`` is the hint-less uniform spin (tile_dsl.barrier.wait); the decision is
# a MEASURED per-kernel fact (Rubin node locked at 2376 MHz, A/B/A x3, control pair, TFLOPS ratios vs the sleeping
# form), so it lives here once, like DESC_VERSION, and never as a literal at a call site
# (test_sm107_ring_waits_take_the_module_spin_constant).  Flipping this constant IS the whole experiment.
# Measured (with the predicated credit arrive): +3.3 % @ S=2K, +4.3 / +4.1 % @8K dense / causal, +4.2 % @32K (dense H128).
SPIN_RING_WAITS: bool = True
Cfg = type(CFG)
TMA_QK_ITERS = _TMA.QK_ITERS
TMA_VO_ITERS = _TMA.VO_ITERS
TMA_QK_GRANU_ELEMS = _TMA.QK_GRANU_ELEMS
TMA_VO_GRANU_ELEMS = _TMA.VO_GRANU_ELEMS

# MXFP8 K-step pin -- k_dim=1 selects 64-element K chunks, halving the
# tcgen05.mma.block_scale issue count versus k_dim=0.  ``config_sm107`` derives
# TILE_K_HW from the dtype; this guard pins the two together, because the
# pairing is arch-OPPOSITE (Blackwell wants k_dim=0 with 32) and a mismatch
# scrambles accumulator rows SILENTLY (rules/mma-tma-matrix.md S1).
_MXFP8_K_DIM = 1
_MXFP8_TILE_K_HW = 32 if _MXFP8_K_DIM == 0 else 64
if CFG.TILE_K_HW_BMM1 != _MXFP8_TILE_K_HW or CFG.TILE_K_HW_BMM2 != _MXFP8_TILE_K_HW:
    raise ValueError(
        f"{__name__}: idesc k_dim={_MXFP8_K_DIM} requires TILE_K_HW={_MXFP8_TILE_K_HW}; " f"got BMM1={CFG.TILE_K_HW_BMM1} BMM2={CFG.TILE_K_HW_BMM2}"
    )

# O TMA box params follow O's swizzle, not V's — required when V_SWZ_B != O_SWZ_B (gptoss cga2).
# Sized in BPE_O — O may be written at BF16/FP16 when DTYPE_O != DTYPE_QKV.
TMA_O_GRANU_ELEMS_HOST = CFG.O_SWZ_BYTES // CFG.BPE_O
# O row bytes: TILE_O storage elements / O_PACK_DIV (E2M1 packs two per byte).
O_ROW_BYTES = CFG.TILE_O * CFG.BPE_O // CFG.O_PACK_DIV
TMA_O_ITERS_HOST = O_ROW_BYTES // CFG.O_SWZ_BYTES

from cudnn.frost.tile_dsl.barrier import (
    PipelineState,
    advance,
    cga_arrive,
    cga_wait,
    # `wait` (free fn) — still used for sched.mb_* (Sched not in Bars).
    wait,
)
from cudnn.frost.tile_dsl.scheduler import (
    Sched,
    scheduler_warp_loop,
    read_tile_id_arrive,
    read_clc_payload,
    SCHED_NATURAL,
    SCHED_LPT,
    SCHED_LPT_L2,
)
from cudnn.frost.tile_dsl.pointwise import (
    amax_to_ue8m0_rp,
    e4m3_scale_rcp,
    fp32_to_e2m1_pack,
    fp32_to_fp8_pack,
    opaque_f32_zero,
    fmax_f32,
    tmem_load_max_reduction_x64,
    row_max_reduction_64,
    row_reduction_pair_64,
    vec_scale_pair,
)
from cudnn.frost.tile_dsl import softmax_f16 as _softmax_f16
from cudnn.frost.tile_dsl.mma import mma_ss, mma_ts, mma_ts_step
from cudnn.frost.tile_dsl.tma import (
    tma_load_tile,
    tma_store_tile,
    tma_store_commit,
    tma_store_wait,
    bulk_copy,
    bulk_copy_multicast,
)
from cudnn.frost.tile_dsl.handles import MmaDesc, SmemTile, GmemTileTma, GmemTileLinear, tma_slice_runtime_desc
from cudnn.frost.tile_dsl.tmem import tmem_alloc, tmem_dealloc
from cudnn.frost.tile_dsl.mask import (
    swa_first_page,
    apply_mask_chunk,
    MASK_NONE,
    MASK_PADDED,
    MASK_CAUSAL,
    MASK_SWA,
)

# MXFP8 storage dtype dispatch — keyed off CFG.DTYPE_QKV (0=E4M3, 1=E5M2).
if CFG.DTYPE_QKV == 0:
    STORAGE_DTYPE = cutlass.Float8E4M3FN
    P_STORAGE_DTYPE = cutlass.Float8E4M3FN
elif CFG.DTYPE_QKV == 1:
    STORAGE_DTYPE = cutlass.Float8E5M2
    P_STORAGE_DTYPE = cutlass.Float8E5M2
else:
    raise ValueError(f"prefill_sdpa_mxfp8: DTYPE_QKV={CFG.DTYPE_QKV} not supported " f"(expected 0=E4M3 or 1=E5M2)")

# E4M3 P is cast as P * 2**P_CAST_LOG2_SCALE (config_common.E4M3_P_CAST_LOG2_SCALE) so a long row's
# small probabilities stay above the subnormal floor. The bias rides the exp offset and total_sum
# carries the same factor, so O_acc / total_sum cancels it; the published max is lowered to match,
# which keeps the LSE and the sink fold unchanged.
P_CAST_LOG2_SCALE = E4M3_P_CAST_LOG2_SCALE if CFG.DTYPE_QKV == 0 else 0.0


def _p_cast_offset(row_max):
    return row_max - cutlass.Float32(P_CAST_LOG2_SCALE) if P_CAST_LOG2_SCALE else row_max


MMA_KIND = nvvm.MMABlockScaleKind.MXF8F6F4
# softmax_precision=cudnn.data_type.HALF (TemplateParams.softmax_f16): the exponent runs as MUFU
# EX2.F16x2 pairs and P casts straight from f16x2 to the FP8 pair format -- the per-tensor FP8 sibling's
# arm, ported.  Exp arguments are bounded (<= RESCALE_THRESHOLD, so P <= 2^RESCALE_THRESHOLD): f16 range
# is exact where it matters and P quantizes to FP8 either way; MUFU f16 max relative error is 2^-9.9, an
# order below the e4m3 cast noise P absorbs on the next instruction.  Default stays the f32 chain.
SOFTMAX_F16 = int(PARAMS.softmax_f16)
# softmax_scale_prefolded: the caller multiplied Q by attn_scale * log2(e), so the kernel runs exp2(S - m)
# on the raw QK^T (no per-score FFMA2 by the scale).  The published Stats are unchanged: the running max
# and the scores sit in the same log2 domain as when the kernel applies the scale.
SCALE_PREFOLDED = int(PARAMS.softmax_scale_prefolded)
# With BOTH set, the shift and the f32->f16 convert fuse into ONE instruction per pair (nvvm sub.packed
# f16x2 <- f32x2 - f32x2; SASS FHADD2 .FTZ.RZ): 64 fewer instructions per warp-step, measured -5.6 % dense /
# -7.4 % causal at 32k on cc 10.7 (-11 / -12.5 % with the other free levers).  The op exists in
# round-toward-zero form only, so the exponent input is biased toward zero by at most one f16 ulp (P high
# by <= 0.03 % near the row max, 0.5 % on the far tail -- below the FP8 cast noise and partly cancelled by
# the ones-MMA row sum).  A DSL without the op falls back to the unfused f16 arm (same numerics as HALF
# alone); the gate also requires the result-type-first builder form of THIS op (res, src_a, src_b) that the
# call below is written against -- the f32x2 op family's form differs and is not a proxy.  The stats
# specialization keeps the shifted f32 scores for the exact LSE denominator and so never takes the fused arm.
_FUSED_SHIFT_CVT = bool(SOFTMAX_F16 and SCALE_PREFOLDED and _softmax_f16.FUSED_SHIFT_CVT_AVAILABLE)
_PSLOT = True
_P_ALIAS = CFG.CTA_MMA == 1
_FP8_TAG_P = _softmax_f16.fp8_pair_tag(CFG.DTYPE_QKV)
# The arms themselves (f16_exp_chunk / f16_exp_chunk_sum / fused_shift_f16_exp_chunk) live in
# cudnn.frost.tile_dsl.softmax_f16, shared with the d192x128 / d256 / d512 quantized siblings.


SCALE_VEC_SIZE = nvvm.Tcgen05MMAScaleVecSize.BLOCK32


# DTYPE_O is independent of DTYPE_QKV — MXFP8 input may write BF16/FP16 O so a
# downstream consumer skips a dequant.  BPE_O ∈ {1, 2}; the epilogue already
# casts via .to(OUT_STORAGE_DTYPE) + store_swizzled (dtype-generic), so only the
# O-buffer / TMA-box sizing needs to follow BPE_O.
if CFG.DTYPE_O == 0:
    OUT_STORAGE_DTYPE = cutlass.Float8E4M3FN
elif CFG.DTYPE_O == 1:
    OUT_STORAGE_DTYPE = cutlass.Float8E5M2
elif CFG.DTYPE_O == 2:
    OUT_STORAGE_DTYPE = cutlass.BFloat16
elif CFG.DTYPE_O == 3:
    OUT_STORAGE_DTYPE = cutlass.Float16
elif CFG.DTYPE_O in (4, 5):
    # Block-scaled O (4 = NVFP4: E2M1 pairs + E4M3 SF per 16 d; 5 = MXFP8 out:
    # E4M3 + UE8M0 SF per 32 d): the O tile is a BYTE container the epilogue
    # packs itself; the TMA store moves bytes.
    OUT_STORAGE_DTYPE = cutlass.Float8E4M3FN
else:
    raise ValueError(f"prefill_sdpa_mxfp8: DTYPE_O={CFG.DTYPE_O} not supported " f"(expected 0=E4M3 / 1=E5M2 / 2=BF16 / 3=FP16 / 4=NVFP4 / 5=MXFP8 out)")


# MXFP8 SF constants — E8M0 scale factor, 32 elems share one SF.
BITS_PER_SF_ELEMENT = 8
BLOCK_SCALE_BLOCK_SIZE = 32
SF_BLOCK_DIM_NON_K = 128
SF_BLOCK_DIM_K = 4
SF_SWIZZLED_BLOCK_DIM_K = 16
SF_BYTES_PER_BLOCK = SF_BLOCK_DIM_NON_K * SF_BLOCK_DIM_K * BITS_PER_SF_ELEMENT // 8


def _round_up(a: int, b: int) -> int:
    return (a + b - 1) // b * b


# SF_NUM_BLOCKS_K: 1 (llama TILE_K=128), 2 (dsv3 TILE_K=192 → round_up 256).
SF_NUM_BLOCKS_M = CFG.TILE_M // SF_BLOCK_DIM_NON_K
SF_NUM_BLOCKS_N = CFG.TILE_N // SF_BLOCK_DIM_NON_K
SF_NUM_BLOCKS_K = _round_up(CFG.TILE_K, 128) // BLOCK_SCALE_BLOCK_SIZE // SF_BLOCK_DIM_K

SF_REGISTERS_PER_BLOCK = SF_SWIZZLED_BLOCK_DIM_K * BITS_PER_SF_ELEMENT // 32

SF_TMEM_COLS_Q = SF_NUM_BLOCKS_M * SF_NUM_BLOCKS_K * SF_REGISTERS_PER_BLOCK
SF_TMEM_COLS_K = SF_NUM_BLOCKS_N * SF_NUM_BLOCKS_K * SF_REGISTERS_PER_BLOCK

SF_SMEM_SIZE_Q = CFG.TILE_M * _round_up(CFG.TILE_K, 128) // BLOCK_SCALE_BLOCK_SIZE
SF_SMEM_SIZE_K = CFG.TILE_N * _round_up(CFG.TILE_K, 128) // BLOCK_SCALE_BLOCK_SIZE

# BMM2 SF: P is constant 1.0 (softmax doesn't scale P); V comes from GMEM.
SF_NUM_BLOCKS_P = CFG.TILE_M // SF_BLOCK_DIM_NON_K
SF_NUM_BLOCKS_V = _round_up(CFG.TILE_O, 128) // SF_BLOCK_DIM_NON_K
SF_NUM_BLOCKS_K_BMM2 = CFG.TILE_N // BLOCK_SCALE_BLOCK_SIZE // SF_BLOCK_DIM_K
SF_TMEM_COLS_P = SF_NUM_BLOCKS_P * SF_NUM_BLOCKS_K_BMM2 * SF_REGISTERS_PER_BLOCK
# V's SF TMEM width used to be implicit (the layout simply ended at a literal).
# The row-sum port packs the SF region flush against the 576-column cap, so the
# LAST tile's width has to be a real constant the guard below can check.
SF_TMEM_COLS_V = SF_NUM_BLOCKS_V * SF_NUM_BLOCKS_K_BMM2 * SF_REGISTERS_PER_BLOCK
SF_SMEM_SIZE_P = _round_up(CFG.TILE_M, 128) * CFG.TILE_N // BLOCK_SCALE_BLOCK_SIZE
SF_SMEM_SIZE_V = _round_up(CFG.TILE_O, 128) * CFG.TILE_N // BLOCK_SCALE_BLOCK_SIZE

# 0x7F = E8M0 representation of 2^0 = 1.0.
SF_CONST_VALUE = 0x7F


from cudnn.sdpa.fwd.kernels._common_blackwell import (
    Bars,
    KvLoopBounds,
    make_classic_bars,
    compute_kv_loop_bounds,
    lpt_tile_coords,
    make_sdpa_helpers,
    make_split_helpers,
    store_fp32_partial_tile as _store_fp32_partial_tile,
    assert_tile_n_supported,
    running_max_step_finite_sentinel,
)
from cudnn.sdpa.fwd.kernels._quantized import _initialize_split_amax

assert_tile_n_supported(CFG)


CGA_SIZE = CFG.CGA_M * CFG.CGA_N
CTA_GROUP_KIND = nvvm.CTAGroup.CTA_2 if CFG.CTA_MMA == 2 else nvvm.CTAGroup.CTA_1

qBufferElems = CFG.TILE_M * CFG.TILE_K
kBufferElems = CFG.TILE_N * CFG.TILE_K // CFG.CTA_MMA
vBufferElems = CFG.TILE_O * CFG.TILE_N // CFG.CTA_MMA
oBufferElems = CFG.TILE_M * CFG.TILE_O // CFG.O_PACK_DIV

qTmaTransactionBytes = qBufferElems * CFG.BPE * CFG.CTA_MMA
kTmaTransactionBytes = kBufferElems * CFG.BPE * CFG.CTA_MMA
vTmaTransactionBytes = vBufferElems * CFG.BPE * CFG.CTA_MMA

CGA_TILE_M = CFG.TILES_Q * CFG.TILE_M * CFG.CTA_MMA


# lpt_q_tiles_in_cga_units=True is REQUIRED under any non-NATURAL scheduler:
# the LPT linearization needs q_tiles in CGA units (n_q_supers // CTA_MMA).
# Without it the decode walks a row range CTA_MMA times too large, no tile is
# ever claimed, and the kernel writes NOTHING -- cosine 0.0000 at every shape.
# It is a NO-OP under SCHED_NATURAL (that decode branch never reads q_tiles),
# so restoring it cannot change today's shipped path. Every SM100 kernel passes
# it; the SM107 port dropped it on most flavors. Verified on d256 f16.
_sdpa_h = make_sdpa_helpers(CFG, lpt_q_tiles_in_cga_units=True)
_decode_initial = _sdpa_h.decode_initial
_decode_payload = _sdpa_h.decode_payload
# qtrim variant: collapses the KV loop for CGA tiles entirely past the
# per-batch actual Q length (SEQ_Q_LENS_PRESENT; folds to plain bounds otherwise).
_bounds_for_tile = _sdpa_h.bounds_for_tile_qtrim
_resolve_seqlen_q = _sdpa_h.resolve_seqlen_q
_resolve_seqlen_kv = _sdpa_h.resolve_seqlen_kv

# THD / varlen — flat-grid decode + tma-offset closures (CFG-bound) from the
# factory; O-descriptor builder + TENSOR_MAP_QWORDS from the shared
# the shared pre-upstream THD helper.  Gated by CFG.THD_VARLEN (folds out otherwise).
# Supported at cga1 and cga2 (TILES_Q=2 → two Q slabs / O stores per tile).
# seq_kv_lens overloaded as the THD metadata buffer (int32 len 3B+2):
#   [0..B-1]=seq_kv_lens  [B..2B]=cu_q(B+1)  [2B+1..3B+1]=cu_k(B+1)
# MXFP8-only: _thd_sf_tile_bases returns the per-sequence SF-tile prefix bases
# (cu_sf_q_base / cu_sf_k_base) for the packed scale-factor layout.
from cudnn.sdpa.fwd.kernels.thd_helpers import build_thd_meta_o_descs_kernel as _build_thd_meta_o_descs_kernel, TENSOR_MAP_QWORDS
from cudnn.sdpa.kernels._mxfp8_sf import build_rowwise_sf_desc

_TENSOR_MAP_QWORDS = TENSOR_MAP_QWORDS
_dispatch_decode_initial = _sdpa_h.dispatch_decode_initial
_dispatch_decode_payload = _sdpa_h.dispatch_decode_payload
_thd_tma_offsets = _sdpa_h.thd_tma_offsets
_thd_sf_tile_bases = _sdpa_h.thd_sf_tile_bases

_split_h = make_split_helpers(
    CFG,
    bounds_for_tile=_bounds_for_tile,
    dispatch_decode_initial=_dispatch_decode_initial,
    dispatch_decode_payload=_dispatch_decode_payload,
)
SPLIT_KV = _split_h.SPLIT_KV
_FP32_PARTIALS = SPLIT_KV > 1
MAY_BE_EMPTY = _split_h.MAY_BE_EMPTY
_decode_initial_split = _split_h.decode_initial_split
_decode_payload_split = _split_h.decode_payload_split
_bounds_for_tile_split = _split_h.bounds_for_tile_split
_nomask_range_split = _split_h.nomask_range_split
_partial_batch = _split_h.partial_batch


# --- TMEM column map (row-sum-in-MMA) ---------------------------------------
# P aliases the S_acc tail (4:1 fp8 pack).  Every offset below is DERIVED from
# CFG and the SF constants: at d_qk=192 this map packs the 576 columns with ZERO
# slack, so a re-literalled offset here is a silent overlap, not a compile error.
#
#   S0    0..128   (P0 4:1-packed at the tail, 96..128; STATS0 at the HEAD, 0..2)
#   S1  128..256   (P1 at 224..256;                      STATS1 at 128..130)
#   O0  256..384
#   SIG0 384..400  <- the ones-MMA row-sum accumulator for sub-tile 0
#   O1  400..528   (384..512 without Sigma; P then takes 512..544, ONE slot shared by both sub-tiles)
#   SIG1 528..544
#   SF_Q0 / SF_K / SF_Q1 / SF_P / SF_V pack upward from _SF_BASE_D = 544
#     d_qk=192: 8 / 8 / 8 / 4 / 4 -> ends at exactly 576 (no slack)
#     d_qk=128: 4 / 4 / 4 / 4 / 4 -> ends at 564 (12 columns spare)
#
# The final (total_max, total_sum) stats moved OUT of a dedicated column and onto
# the S_acc heads -- the per-tensor FP8 sibling's placement -- because the SF
# region had to grow downward to make room for the two 16-column row-sum spans.
# That relocation is what makes the mb_stats_read gate load-bearing: the next
# tile's prologue BMM1 overwrites the whole S_acc slot, including the head where
# the PREVIOUS tile's final stats live until correction has read them.
_O0_OFF_D = 256
_SIGMA_COLS = 0 if _PSLOT else 16
_O1_OFF_D = _O0_OFF_D + CFG.TILE_O + _SIGMA_COLS
_P_SHARED_COLS = 32
_P_SHARED_OFF_D = _O1_OFF_D + CFG.TILE_O
_SF_BASE_D = _P_SHARED_OFF_D + (_P_SHARED_COLS if _PSLOT else _SIGMA_COLS)


@dataclass(frozen=True)
class KernelTmemLayout:
    TOTAL_COLS: int = 576  # Rubin SM10.7 cap, is_exclusive=True

    S0_OFF: int = 0
    S1_OFF: int = 128

    O0_OFF: int = _O0_OFF_D
    O1_OFF: int = _O1_OFF_D

    P0_OFF: int = _P_SHARED_OFF_D if (_PSLOT and not _P_ALIAS) else 96
    P1_OFF: int = _P_SHARED_OFF_D if (_PSLOT and not _P_ALIAS) else 224

    SF_Q0_OFF: int = _SF_BASE_D
    SF_K_OFF: int = _SF_BASE_D + SF_TMEM_COLS_Q
    SF_Q1_OFF: int = _SF_BASE_D + SF_TMEM_COLS_Q + SF_TMEM_COLS_K
    SF_P_OFF: int = _SF_BASE_D + SF_TMEM_COLS_Q + SF_TMEM_COLS_K + SF_TMEM_COLS_Q
    SF_V_OFF: int = _SF_BASE_D + SF_TMEM_COLS_Q + SF_TMEM_COLS_K + SF_TMEM_COLS_Q + SF_TMEM_COLS_P

    # Stats ride the HEAD of sub-tile qs's S_acc slot:
    # stats_off = STATS_OFF + qs * STATS_STRIDE.
    STATS_OFF: int = 0
    STATS_STRIDE: int = 128


LAYOUT = KernelTmemLayout()

# The map above leaves ZERO slack at d_qk=192 (SF_V ends at exactly 576).  Any
# future SF widening, row-sum widening or TILE_O bump would run off the end of
# the allocation and the last SF tile would alias another sub-tile's columns --
# a wrong-scale-factor bug with no crash.  Structural invariant -> import-time
# raise (never a module-level assert: it is stripped under -O).
if LAYOUT.SF_V_OFF + SF_TMEM_COLS_V > LAYOUT.TOTAL_COLS:
    raise ValueError(
        f"{__name__}: TMEM map overflows the {LAYOUT.TOTAL_COLS}-column allocation — "
        f"SF_V ends at {LAYOUT.SF_V_OFF + SF_TMEM_COLS_V} (SF_V_OFF={LAYOUT.SF_V_OFF}, "
        f"SF_TMEM_COLS_V={SF_TMEM_COLS_V}).  The row-sum columns took the 32 columns the SF "
        f"region used to have spare; shrink TILE_O or drop the row-sum-in-MMA for this geometry."
    )

# Row-sum columns ride right after each sub-tile's O so the correction warp's
# alpha-rescale covers O and the running denominator in ONE contiguous span.
_SUM0_OFF = LAYOUT.O0_OFF + CFG.TILE_O
_SUM1_OFF = LAYOUT.O1_OFF + CFG.TILE_O

# fp8 1.0 bit pattern x4 for the ones tile (e4m3 0x38 / e5m2 0x3C).
_ONES_I32 = 0x38383838 if CFG.DTYPE_QKV == 0 else 0x3C3C3C3C

# Ones-tile geometry.  Rows = the per-CTA N-half of the row-sum MMA's N=16 B
# operand (parametrized on CTA_MMA so a future cga1 config supplies all 16 rows
# from real ones instead of walking the descriptor past the tile into
# neighbouring SMEM).
#
# Row bytes are the sum-MMA's OWN K extent, and the tile carries its OWN
# descriptor constants (SMEM_LAYOUT_ONES / STRIDE_BYTE_OFFSET_ONES) rather than
# borrowing Q's: at d_qk = 192 the Q swizzle drops to 64 B, too narrow for the
# 128 B K extent, so a borrowed descriptor would walk past the tile.
# Re-swizzling is free because every byte in the tile is the same value -- an
# all-ones tile is invariant under any byte permutation, so only the WIDTH is
# load-bearing.
_ONES_ROWS = 16 // CFG.CTA_MMA
_ONES_ROW_BYTES = CFG.TILE_N * CFG.BPE
if _ONES_ROW_BYTES not in (128, 64, 32):
    raise ValueError(f"{__name__}: ones-tile row ({_ONES_ROW_BYTES} B) is not a legal tcgen05 swizzle atom (128/64/32)")
# ...and the FILL must cover the whole tile.  The loop stores 512 B per
# iteration (32 lanes x 16 B) and trip-counts as a floor division, so a tile
# smaller than 512 B would be left UNWRITTEN -- an all-ones operand that is not
# all ones, i.e. silently wrong row sums.
if (_ONES_ROWS * _ONES_ROW_BYTES) % 512 != 0:
    raise ValueError(
        f"{__name__}: ones tile is {_ONES_ROWS} x {_ONES_ROW_BYTES} B = "
        f"{_ONES_ROWS * _ONES_ROW_BYTES} B, not a multiple of the 512 B the fill loop stores per iteration"
    )


# --- Descriptor-window guard for the ones tile (DERIVED, not asserted) ------
# sOnes is allocated LAST and is read as an MMA operand through
# ``SmemTile.desc()``, so its byte OFFSET -- not just its size -- has to stay
# inside the window this module's DESC_VERSION can address.  A version-0
# tcgen05 descriptor carries a 14-bit ``start_address`` (a 256 KiB window) while
# Rubin's per-CTA budget is 327 KiB, so a tile at or past 256 KiB wraps to
# offset 0 and the row-sum MMA multiplies whatever sits at the bottom of SMEM --
# here that is sQ, so ``total_sum`` silently becomes a function of Q.  No crash,
# no NaN: just wrong LSE and wrong O on every row (rules/mma-tma-matrix.md S6).
#
# Compute the offset the way the allocator does (declaration order, each slab
# 1024-B aligned) rather than restating a number in prose -- and note the FOUR
# scale-factor slabs, which the per-tensor FP8 sibling does not have: leaving
# them out under-reports this offset by ~7 KiB.
def _smem_offset_of_ones() -> int:
    off = 0
    for nbytes in (
        CFG.TILES_Q * CFG.TILE_M * CFG.TILE_K * CFG.BPE,  # sQ
        CFG.STAGES_KV * (CFG.TILE_N * CFG.TILE_K // CFG.CTA_MMA) * CFG.BPE,  # sK
        CFG.STAGES_KV * (CFG.TILE_O * CFG.TILE_N // CFG.CTA_MMA) * CFG.BPE,  # sV
        CFG.TILES_Q * CFG.TILE_M * CFG.TILE_O * CFG.BPE_O,  # sO
        CFG.TILES_Q * SF_SMEM_SIZE_Q,  # sQ_SF
        CFG.STAGES_KV * SF_SMEM_SIZE_K,  # sK_SF
        CFG.STAGES_KV * SF_SMEM_SIZE_P,  # sP_SF
        CFG.STAGES_KV * SF_SMEM_SIZE_V,  # sV_SF
    ):
        off = ((off + 1023) // 1024) * 1024 + nbytes
    return ((off + 1023) // 1024) * 1024


_ONES_SMEM_OFFSET = _smem_offset_of_ones()
_DESC_V0_WINDOW = 256 * 1024
if DESC_VERSION == 0 and _ONES_SMEM_OFFSET >= _DESC_V0_WINDOW:
    raise ValueError(
        f"{__name__}: the ones tile starts at {_ONES_SMEM_OFFSET} B, at or past the "
        f"{_DESC_V0_WINDOW} B version-0 tcgen05 descriptor window (CTA_MMA={CFG.CTA_MMA}, "
        f"BPE_O={CFG.BPE_O}, STAGES_KV={CFG.STAGES_KV}); its descriptor would wrap to offset 0 "
        f"and the row-sum MMA would read Q as its all-ones operand (silently wrong LSE and O). "
        f"Serve this config at CTA_MMA=2, or move the kernel to DESC_VERSION=1 and re-validate -- "
        f"version 1 is NOT a transparent widening (rules/mma-tma-matrix.md S6)."
    )


_SWZ_ENUM = {128: 2, 64: 4, 32: 6}
SMEM_LAYOUT_Q = _SWZ_ENUM[CFG.Q_SWZ_BYTES]
SMEM_LAYOUT_K = _SWZ_ENUM[CFG.K_SWZ_BYTES]
SMEM_LAYOUT_V = _SWZ_ENUM[CFG.V_SWZ_BYTES]
SMEM_LAYOUT_O = _SWZ_ENUM[CFG.O_SWZ_BYTES]
SMEM_LAYOUT_QKO = SMEM_LAYOUT_Q
# The ones tile is descriptor-INDEPENDENT of Q/K (see _ONES_ROW_BYTES above):
# at d_qk=192 SMEM_LAYOUT_QKO is the 64 B atom, too narrow for a 128 B row.
SMEM_LAYOUT_ONES = _SWZ_ENUM[_ONES_ROW_BYTES]

# SF SmemDesc layout: NONE=0 is real no-swizzle (NOT value 1 which is SWIZZLE_128B_ATOM_32B).
SMEM_LAYOUT_SF = 0
SF_LEADING_BYTE_OFFSET = 16
SF_STRIDE_BYTE_OFFSET = 128

_O_SWZ_B = {128: 3, 64: 2, 32: 1}[CFG.O_SWZ_BYTES]
_O_SMEM_SWIZZLE = cutlass.Swizzle(_O_SWZ_B, 4, 3)
LEADING_BYTE_OFFSET_QK = 0

_MMA_K_FP8 = _MXFP8_TILE_K_HW
STRIDE_BYTE_OFFSET_QK = 8 * CFG.Q_SWZ_BYTES
STRIDE_BYTE_OFFSET_ONES = 8 * _ONES_ROW_BYTES

# leading_byte_offset = 0 when (TILE_O/CTA_MMA)/8 <= 8 else TILE_N*V_SWZ_BYTES
_CORE_MATRIX_ROWS = 8
_V_PC_COLS = CFG.TILE_O // CFG.CTA_MMA
LEADING_BYTE_OFFSET_PV = 0 if (_V_PC_COLS // _CORE_MATRIX_ROWS) <= 8 else CFG.TILE_N * CFG.V_SWZ_BYTES
STRIDE_BYTE_OFFSET_PV = 8 * CFG.V_SWZ_BYTES

NUM_KPHASES_PV = CFG.TILE_N // _MMA_K_FP8
NUM_KPHASES_PV_PER_CHUNK = NUM_KPHASES_PV // CFG.N_BMM2_CHUNKS


# === Kernel ===


@cute.kernel
def _kernel(
    tma_q_desc: cutlass.GridConstant[tmap.TensorMap],
    tma_k_desc: cutlass.GridConstant[tmap.TensorMap],
    tma_v_desc: cutlass.GridConstant[tmap.TensorMap],
    tma_o_desc: cutlass.GridConstant[tmap.TensorMap],
    # SF rides cta_group=CFG.CTA_MMA TMA → bytes route through mb_q/k/v_full like Q/K/V; no peer Q_SF DSMEM forward.
    tma_q_sf_desc: cutlass.GridConstant[tmap.TensorMap],
    tma_k_sf_desc: cutlass.GridConstant[tmap.TensorMap],
    tma_v_sf_desc: cutlass.GridConstant[tmap.TensorMap],
    lse_tensor: Optional[cute.Tensor],
    amax_o_tensor: Optional[cute.Tensor],
    sinks_tensor: cute.Tensor,
    seq_kv_lens_tensor: cute.Tensor,
    o_desc_words: cute.Tensor,
    seqlen_q: cutlass.Int32,
    seqlen_kv: cutlass.Int32,
    n_q_supers: cutlass.Int32,
    n_qh: cutlass.Int32,
    n_batch: cutlass.Int32,
    qh_per_kh: cutlass.Int32,  # GQA group size = n_qh / n_kh.
    scale_softmax_log2: cutlass.Float32,
    seq_q_lens_addr: cutlass.Int64 = 0,
    # Block-scaled O (CFG.O_BLOCK_SCALE > 0): scale_o (the FP4 global scale,
    # folded into the row normalization like the per-tensor fp8 kernel) + the
    # SF_O byte buffer and its 128x4-atom geometry (see _correction_warp_group).
    # None / 0 when the mode is off.
    scale_o_t: Optional[cute.Tensor] = None,
    sf_o_tensor: Optional[cute.Tensor] = None,
    sfo_plane_stride: cutlass.Int64 = 0,
    sfo_row_off_b: cutlass.Int64 = 0,
    sfo_col_off_h: cutlass.Int64 = 0,
    sfo_cols: cutlass.Int64 = 0,
    # Paged KV (PAGED_KV): the (B, max_pages) int32 block tables of K and V (None folds the page walk out).  The host
    # passes them by keyword, so every existing positional slot keeps its place and the Constexpr stays last.
    block_table_tensor: Optional[cute.Tensor] = None,
    block_table_v_tensor: Optional[cute.Tensor] = None,
    o_partial_f32: Optional[cute.Tensor] = None,
    prepared_sfo_geometry: cutlass.Constexpr = None,
) -> None:
    # The prepared plan fixes this byte geometry; retain Int64 while allowing
    # constant folding of the SF atom's offset arithmetic.
    if cutlass.const_expr(prepared_sfo_geometry is not None):
        sfo_plane_stride = cutlass.Int64(prepared_sfo_geometry[0])
        sfo_row_off_b = cutlass.Int64(prepared_sfo_geometry[1])
        sfo_col_off_h = cutlass.Int64(prepared_sfo_geometry[2])
        sfo_cols = cutlass.Int64(prepared_sfo_geometry[3])

    if cutlass.const_expr(SPLIT_KV > 1 and amax_o_tensor is not None):
        _initialize_split_amax(amax_o_tensor)
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    tidx, _, _ = cute.arch.thread_idx()
    # Rule 3: the O scale is a 1-element DEVICE tensor read in-kernel (no host readback).
    # A None scale_o (compile(has_scale_o=False)) is the identity fold: the operand
    # is compiled out, so no device constant exists for it at any level.
    o_scale_fused = cutlass.Float32(1.0)
    if cutlass.const_expr(CFG.O_BLOCK_SCALE > 0 and scale_o_t is not None):
        o_scale_fused = cutlass.Float32(cutlass.make_array_view(scale_o_t)[0])

    bidx = cute.arch.block_idx()[0]
    bidy = cute.arch.block_idx()[1]
    bidz = cute.arch.block_idx()[2]

    sQ_raw = cutlass.Array(STORAGE_DTYPE, CFG.TILES_Q * qBufferElems, alignment=1024, space=cutlass.AddressSpace.smem)
    sK_raw = cutlass.Array(STORAGE_DTYPE, CFG.STAGES_KV * kBufferElems, alignment=1024, space=cutlass.AddressSpace.smem)
    sV_raw = cutlass.Array(STORAGE_DTYPE, CFG.STAGES_KV * vBufferElems, alignment=1024, space=cutlass.AddressSpace.smem)
    sO_raw = cutlass.Array(OUT_STORAGE_DTYPE, CFG.TILES_Q * oBufferElems, alignment=1024, space=cutlass.AddressSpace.smem)
    if cutlass.const_expr(_PSLOT):
        sStats_raw = cutlass.Array(cutlass.Float32, CFG.TILES_Q * CFG.TILE_M * 2, alignment=16, space=cutlass.AddressSpace.smem)
    else:
        sStats_raw = None

    # SF buffers sized in BYTES (uint8 storage).
    sQ_SF_raw = cutlass.Array(cutlass.Int8, CFG.TILES_Q * SF_SMEM_SIZE_Q, alignment=1024, space=cutlass.AddressSpace.smem)
    sK_SF_raw = cutlass.Array(cutlass.Int8, CFG.STAGES_KV * SF_SMEM_SIZE_K, alignment=1024, space=cutlass.AddressSpace.smem)
    sP_SF_raw = cutlass.Array(cutlass.Int8, CFG.STAGES_KV * SF_SMEM_SIZE_P, alignment=1024, space=cutlass.AddressSpace.smem)
    sV_SF_raw = cutlass.Array(cutlass.Int8, CFG.STAGES_KV * SF_SMEM_SIZE_V, alignment=1024, space=cutlass.AddressSpace.smem)
    # Constant all-ones B tile for the row-sum MMA — the per-CTA N-half of
    # N=16 (_ONES_ROWS) x _ONES_ROW_BYTES, K-major like a K stage; written once
    # at init, never touched by TMA.  LAST slab: _smem_offset_of_ones() above
    # computes this same declaration order and guards the descriptor window.
    sOnes_raw = cutlass.Array(STORAGE_DTYPE, _ONES_ROWS * _ONES_ROW_BYTES, alignment=1024, space=cutlass.AddressSpace.smem)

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
        desc_version=DESC_VERSION,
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
        tma_subtile_stride_elems=(CFG.TILE_N // CFG.CTA_MMA) * TMA_QK_GRANU_ELEMS,
        desc_version=DESC_VERSION,
    )
    sV = SmemTile(
        base=sV_raw,
        elems_per_stage=vBufferElems,
        stages=CFG.STAGES_KV,
        leading_byte_offset=LEADING_BYTE_OFFSET_PV,
        stride_byte_offset=STRIDE_BYTE_OFFSET_PV,
        layout=SMEM_LAYOUT_V,
        tma_loads_per_tile=TMA_VO_ITERS // CFG.CTA_MMA,
        tma_granu_elems=TMA_VO_GRANU_ELEMS,
        tma_subtile_stride_elems=CFG.TILE_N * TMA_VO_GRANU_ELEMS,
        desc_version=DESC_VERSION,
    )
    sO = SmemTile(
        base=sO_raw,
        elems_per_stage=oBufferElems,
        stages=CFG.TILES_Q,
        leading_byte_offset=0,
        stride_byte_offset=0,
        layout=SMEM_LAYOUT_QKO,
        tma_loads_per_tile=TMA_O_ITERS_HOST,
        tma_granu_elems=TMA_O_GRANU_ELEMS_HOST,
        tma_subtile_stride_elems=CFG.TILE_M * TMA_O_GRANU_ELEMS_HOST,
        desc_version=DESC_VERSION,
    )

    # SF SmemTiles: no-swizzle, leading=16, stride=128. TMA-LDG warp issues one 5-D bulk.tensor per slab.
    K_SF_BYTES_PER_PEER = SF_SMEM_SIZE_K // CFG.CTA_MMA
    V_SF_BYTES_PER_PEER = SF_SMEM_SIZE_V // CFG.CTA_MMA
    sQ_SF = SmemTile(
        base=sQ_SF_raw,
        elems_per_stage=SF_SMEM_SIZE_Q,
        stages=CFG.TILES_Q,
        leading_byte_offset=SF_LEADING_BYTE_OFFSET,
        stride_byte_offset=SF_STRIDE_BYTE_OFFSET,
        layout=SMEM_LAYOUT_SF,
        desc_version=DESC_VERSION,
    )
    sK_SF = SmemTile(
        base=sK_SF_raw,
        elems_per_stage=SF_SMEM_SIZE_K,
        stages=CFG.STAGES_KV,
        leading_byte_offset=SF_LEADING_BYTE_OFFSET,
        stride_byte_offset=SF_STRIDE_BYTE_OFFSET,
        layout=SMEM_LAYOUT_SF,
        desc_version=DESC_VERSION,
    )
    sP_SF = SmemTile(
        base=sP_SF_raw,
        elems_per_stage=SF_SMEM_SIZE_P,
        stages=CFG.STAGES_KV,
        leading_byte_offset=SF_LEADING_BYTE_OFFSET,
        stride_byte_offset=SF_STRIDE_BYTE_OFFSET,
        layout=SMEM_LAYOUT_SF,
        desc_version=DESC_VERSION,
    )
    sV_SF = SmemTile(
        base=sV_SF_raw,
        elems_per_stage=SF_SMEM_SIZE_V,
        stages=CFG.STAGES_KV,
        leading_byte_offset=SF_LEADING_BYTE_OFFSET,
        stride_byte_offset=SF_STRIDE_BYTE_OFFSET,
        layout=SMEM_LAYOUT_SF,
        desc_version=DESC_VERSION,
    )

    bars = make_classic_bars(CFG)

    tmem_ptr_i32 = cutlass.Array(cutlass.Int32, 1, alignment=16, space=cutlass.AddressSpace.smem)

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

    # READ_TILE_ARRIVERS = 15 × CGA_M × CGA_N (softmax(8) + corr(4) + MMA + TMALDG + TMASTG).
    READ_TILE_ARRIVERS_TOTAL = ((CFG.SOFTMAX_WARPGROUPS * CFG.SOFTMAX_WG_WARPS) + CFG.CORRECTION_WARPS + 1 + 1 + 1) * CGA_SIZE

    if warp_idx == 0:
        if nvvm.elect_sync():
            # mb_q_full init=1: leader's arrive_expect_tx covers Q TMA + both peers' Q_SF TMA via cta_group::2.
            # range_constexpr → Python-int loop var (required for the
            # mb_bmm2_ready tuple-init lookup).  Bounds are small —
            # unroll is free.
            for qs in cutlass.range_constexpr(CFG.TILES_Q):
                bars.mb_q_full[qs].init()
                bars.mb_q_empty[qs].init()
                bars.mb_bmm1_done[qs].init()
                bars.mb_bmm2_done[qs].init()
                bars.mb_stat_full[qs].init()
                bars.mb_stat_empty[qs].init()
                # The final stats now ride the S_acc HEAD, so the MMA's
                # next-tile prologue BMM1 has to wait for correction to have
                # READ them.  init = CORR_LANES_TOTAL (make_classic_bars).
                if cutlass.const_expr(not _PSLOT):
                    bars.mb_stats_read[qs].init()
                bars.mb_o_full[qs].init()
                bars.mb_o_empty[qs].init()
                for c in cutlass.range_constexpr(CFG.N_BMM2_CHUNKS):
                    bars.mb_bmm2_ready[qs * CFG.N_BMM2_CHUNKS + c].init()
            for ks in cutlass.range_constexpr(CFG.STAGES_KV):
                bars.mb_k_full[ks].init()
                bars.mb_k_empty[ks].init()
                bars.mb_v_full[ks].init()
                bars.mb_v_empty[ks].init()
            for s in range(CFG.SCHEDULER_STAGES):
                nvvm.mbarrier_init(sched.mb_scheduler.subview(s), CFG.ONE_LANE)
                nvvm.mbarrier_init(sched.mb_read_tile_id.subview(s), READ_TILE_ARRIVERS_TOTAL)
            bars.mb_tmem_dealloc.init()
            bars.mb_empty_mainloop.init()

    # P_SF SMEM fill 0x7F (constant 1.0); MUST happen BEFORE cga_arrive so both peers see filled SMEM.
    SF_TOTAL_BYTES_P = SF_SMEM_SIZE_P * CFG.STAGES_KV
    _SF_P_ITERS = (SF_TOTAL_BYTES_P + CFG.THREADS_PER_CTA - 1) // CFG.THREADS_PER_CTA
    for _i in cutlass.range_constexpr(_SF_P_ITERS):
        _off = tidx + cutlass.Int32(_i * CFG.THREADS_PER_CTA)
        if _off < cutlass.Int32(SF_TOTAL_BYTES_P):
            sP_SF_raw.subview(_off).store(cutlass.Int8(0x7F))

    # All 32 lanes of warp 0 fill the ones tile (v4 stores, 512 B per pass);
    # the fence + CTA barrier below order it before any MMA reads it.
    if warp_idx == 0:
        _ones_vec = cutlass.Vector.from_elements(
            (cutlass.Int32(_ONES_I32), cutlass.Int32(_ONES_I32), cutlass.Int32(_ONES_I32), cutlass.Int32(_ONES_I32)), cutlass.Int32
        )
        for _i in cutlass.range_constexpr((_ONES_ROWS * _ONES_ROW_BYTES) // 512):
            _ones_ptr = Pointer(sOnes_raw.subview(tidx * cutlass.Int32(16) + cutlass.Int32(_i * 512)).data_ptr(), dtype=cutlass.Int32)
            _ones_ptr.store(_ones_vec, alignment=16)

    # Both fills above are plain generic-proxy SMEM stores that are then read by
    # the ASYNC proxy -- the ones tile through the row-sum MMA's descriptor,
    # sP_SF through tcgen05.cp.  fence_mbarrier_init orders mbarrier init and
    # barrier_cta_sync is a CTA barrier; neither publishes the stores to the
    # async proxy (frost-tile-dsl.md S1).  Without it the first launch can feed
    # the row-sum MMA (or the SF copy) a partially-visible tile and pass on the
    # second.
    nvvm.fence_proxy("async.shared", space="cta")
    nvvm.fence_mbarrier_init()
    nvvm.barrier_cta_sync()

    if cutlass.const_expr(CFG.CTA_MMA == 2):
        cga_arrive()
        cga_wait()

    cta_id_x = cute.arch.block_idx_in_cluster() if cutlass.const_expr(CFG.CTA_MMA == 2) else cutlass.Int32(0)
    cta_in_pair = (cta_id_x & cutlass.Int32(1)) if cutlass.const_expr(CFG.CTA_MMA == 2) else cutlass.Int32(0)
    leader_cta_id = (cta_id_x & cutlass.Int32(~1 & 0xFFFFFFFF)) if cutlass.const_expr(CFG.CTA_MMA == 2) else cutlass.Int32(0)
    mcast_mask = (cutlass.Int32(3) << leader_cta_id) if cutlass.const_expr(CFG.CTA_MMA == 2) else cutlass.Int32(0)
    tma_mcast_mask = (cutlass.Int16(1) << cta_in_pair) if cutlass.const_expr(CFG.CTA_MMA == 2) else cutlass.Int16(0)
    # 0b11 delivers each peer's K_SF/V_SF half to BOTH peers' SMEM.
    sf_mcast_mask = cutlass.Int16(3) if cutlass.const_expr(CFG.CTA_MMA == 2) else cutlass.Int16(0)
    is_leader = cta_in_pair == cutlass.Int32(0)

    # Service roles form one warpgroup and must release at one common
    # instruction before branching into MMA, load, store and scheduler.
    if warp_idx >= CFG.MMA_WARP_ID:
        nvvm.setmaxregister(CFG.OTHER_REGS, nvvm.SetMaxRegisterAction.DECREASE)

    if warp_idx >= CFG.SOFTMAX_WG0_BASE and warp_idx < CFG.SOFTMAX_WG0_BASE + CFG.SOFTMAX_WG_WARPS:
        nvvm.setmaxregister(CFG.SOFTMAX_REGS, nvvm.SetMaxRegisterAction.INCREASE)
        _softmax_warp_group(
            sub_tile_id=0,
            has_lse=lse_tensor is not None,
            seqlen_q=seqlen_q,
            seqlen_kv=seqlen_kv,
            scale_log2=scale_softmax_log2,
            tmem_ptr_i32=tmem_ptr_i32,
            sQ=sQ,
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
            sStats_raw=sStats_raw,
        )

    elif warp_idx >= CFG.SOFTMAX_WG1_BASE and warp_idx < CFG.SOFTMAX_WG1_BASE + CFG.SOFTMAX_WG_WARPS:
        nvvm.setmaxregister(CFG.SOFTMAX_REGS, nvvm.SetMaxRegisterAction.INCREASE)
        _softmax_warp_group(
            sub_tile_id=1,
            has_lse=lse_tensor is not None,
            seqlen_q=seqlen_q,
            seqlen_kv=seqlen_kv,
            scale_log2=scale_softmax_log2,
            tmem_ptr_i32=tmem_ptr_i32,
            sQ=sQ,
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
            sStats_raw=sStats_raw,
        )

    elif warp_idx >= CFG.CORR_WARP_BASE and warp_idx < CFG.CORR_WARP_BASE + CFG.CORRECTION_WARPS:
        nvvm.setmaxregister(CFG.CORRECTION_REGS, nvvm.SetMaxRegisterAction.DECREASE)
        _correction_warp_group(
            seqlen_q=seqlen_q,
            seqlen_kv=seqlen_kv,
            sO=sO,
            tmem_ptr_i32=tmem_ptr_i32,
            tidx=tidx,
            bars=bars,
            sched=sched,
            lse_tensor=lse_tensor,
            amax_o_tensor=amax_o_tensor,
            o_partial_f32=o_partial_f32,
            sinks_tensor=sinks_tensor,
            seq_kv_lens_tensor=seq_kv_lens_tensor,
            seq_q_lens_addr=seq_q_lens_addr,
            n_q_supers=n_q_supers,
            n_qh=n_qh,
            n_batch=n_batch,
            leader_cta_id=leader_cta_id,
            cta_in_pair=cta_in_pair,
            cta_id_x=cta_id_x,
            qh_per_kh=qh_per_kh,
            o_scale_fused=o_scale_fused,
            sf_o_tensor=sf_o_tensor,
            sfo_plane_stride=sfo_plane_stride,
            sfo_row_off_b=sfo_row_off_b,
            sfo_col_off_h=sfo_col_off_h,
            sfo_cols=sfo_cols,
            sStats_raw=sStats_raw,
        )

    elif warp_idx == CFG.MMA_WARP_ID:
        if cutlass.const_expr(CFG.CTA_MMA == 2):
            if is_leader:
                _mma_warp_group(
                    seqlen_q=seqlen_q,
                    seqlen_kv=seqlen_kv,
                    sQ=sQ,
                    sK=sK,
                    sV=sV,
                    sQ_SF=sQ_SF,
                    sK_SF=sK_SF,
                    sP_SF=sP_SF,
                    sV_SF=sV_SF,
                    sOnes_raw=sOnes_raw,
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
                    sum_mma=lse_tensor is None and not _PSLOT,
                )
            else:
                _mma_warp_quiet(
                    tmem_ptr_i32=tmem_ptr_i32,
                    bars=bars,
                    sched=sched,
                    seqlen_q=seqlen_q,
                    seqlen_kv=seqlen_kv,
                    seq_kv_lens_tensor=seq_kv_lens_tensor,
                    seq_q_lens_addr=seq_q_lens_addr,
                    n_q_supers=n_q_supers,
                    n_qh=n_qh,
                    n_batch=n_batch,
                    cta_in_pair=cta_in_pair,
                    cta_id_x=cta_id_x,
                )
        else:
            _mma_warp_group(
                seqlen_q=seqlen_q,
                seqlen_kv=seqlen_kv,
                sQ=sQ,
                sK=sK,
                sV=sV,
                sQ_SF=sQ_SF,
                sK_SF=sK_SF,
                sP_SF=sP_SF,
                sV_SF=sV_SF,
                sOnes_raw=sOnes_raw,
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
                sum_mma=lse_tensor is None and not _PSLOT,
            )

    elif warp_idx == CFG.TMALDG_WARP_ID:
        nvvm.prefetch_tensormap(tma_q_desc.get_ptr())
        nvvm.prefetch_tensormap(tma_k_desc.get_ptr())
        nvvm.prefetch_tensormap(tma_v_desc.get_ptr())
        nvvm.prefetch_tensormap(tma_q_sf_desc.get_ptr())
        nvvm.prefetch_tensormap(tma_k_sf_desc.get_ptr())
        nvvm.prefetch_tensormap(tma_v_sf_desc.get_ptr())
        _tmaldg_warp_group(
            tma_q_desc=tma_q_desc,
            tma_k_desc=tma_k_desc,
            tma_v_desc=tma_v_desc,
            tma_q_sf_desc=tma_q_sf_desc,
            tma_k_sf_desc=tma_k_sf_desc,
            tma_v_sf_desc=tma_v_sf_desc,
            sQ=sQ,
            sK=sK,
            sV=sV,
            sQ_SF=sQ_SF,
            sK_SF=sK_SF,
            sV_SF=sV_SF,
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
            is_leader=is_leader,
            cta_in_pair=cta_in_pair,
            tma_mcast_mask=tma_mcast_mask,
            sf_mcast_mask=sf_mcast_mask,
            block_table_tensor=block_table_tensor,
            block_table_v_tensor=block_table_v_tensor,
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
            seq_q_lens_addr=seq_q_lens_addr,
            o_desc_words=o_desc_words,
            seqlen_kv=seqlen_kv,
            qh_per_kh=qh_per_kh,
        )

    else:  # warp_idx == CFG.SCHED_WARP_ID
        is_cga_first_cta = cta_id_x == cutlass.Int32(0)
        scheduler_warp_loop(sched, CFG.SCHEDULER_STAGES, is_cga_first_cta, CGA_SIZE)


_kernel.set_name_prefix("cudnn")
_kernel.set_name_prefix(f"cudnn_{_implementation_contract.NAME}")


# === Warp-group functions ===


# This kernel uses common CLC for both dense and THD work.
from cudnn.frost.tile_dsl.scheduler import read_tile_id_arrive_on_leader as read_tile_id_arrive


@cute.jit
def _paged_page(block_table_tensor, batch_idx, slot, n_pages_b, first_page_b):
    """Slots past the live pages, or before the window's first page, read page -1 so TMA zero-fills instead of reading a stale page."""
    bt = cutlass.make_array_view(block_table_tensor)  # [B, max_pages]
    last_live = cute.math.max(n_pages_b - cutlass.Int32(1), cutlass.Int32(0))
    page_live = cutlass.Int32(bt[batch_idx, cute.math.min(slot, last_live)])
    in_range = (slot >= first_page_b) & (slot < n_pages_b)
    return cutlass.Int32(arith.select(in_range.ir_value(), page_live.ir_value(), cutlass.Int32(-1).ir_value()))


@cute.jit
def _kv_tile_coords(kv_tile, batch_idx, tma_batch, kv_seq_off, cu_sf_k_base, n_pages_b, first_page_b, block_table_tensor, block_table_v_tensor):
    """TMA coordinates of KV tile ``kv_tile``: (k_row, k_page, k_sf_tile, v_row, v_page, v_sf_tile).
    Dense graphs use the batch as the page (today's expressions, so the dense trace is unchanged)."""
    if cutlass.const_expr(PAGED_KV):
        slot = kv_tile // cutlass.Int32(TILES_PER_PAGE)
        tile_in_page = kv_tile % cutlass.Int32(TILES_PER_PAGE)
        row = tile_in_page * cutlass.Int32(CFG.TILE_N)
        k_page = _paged_page(block_table_tensor, batch_idx, slot, n_pages_b, first_page_b)
        v_page = _paged_page(block_table_v_tensor, batch_idx, slot, n_pages_b, first_page_b)
        return row, k_page, tile_in_page, row, v_page, tile_in_page
    row = kv_tile * cutlass.Int32(CFG.TILE_N) + kv_seq_off
    sf_tile = cu_sf_k_base + kv_tile
    return row, tma_batch, sf_tile, row, tma_batch, sf_tile


@cute.jit
def _tmaldg_warp_group(
    tma_q_desc,
    tma_k_desc,
    tma_v_desc,
    tma_q_sf_desc,
    tma_k_sf_desc,
    tma_v_sf_desc,
    sQ,
    sK,
    sV,
    sQ_SF,
    sK_SF,
    sV_SF,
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
    is_leader,
    cta_in_pair,
    tma_mcast_mask,
    sf_mcast_mask,
    block_table_tensor=None,
    block_table_v_tensor=None,
):
    """TMA-LDG warp — Q/K/V TMA loads + per-iter SF TMA loads.

    Under cga2: Q_SF — each peer pulls its own M-half (one peer in mcast),
    bytes route to leader via cta_group::2.  K_SF/V_SF — both peers
    cooperatively load HALF the slab each at peer-offset with sf_mcast_mask=3.
    """
    q_empty_phase = cutlass.Int32(1)
    kv_state = PipelineState.start(phase=1)

    # SF TMA handles 5-D (innermost = 128-B row); tma_load_tile auto-selects on coord_0.
    tma_q = GmemTileTma(tma_q_desc)
    tma_k = GmemTileTma(tma_k_desc)
    tma_v = GmemTileTma(tma_v_desc)
    tma_q_sf = GmemTileTma(tma_q_sf_desc)
    tma_k_sf = GmemTileTma(tma_k_sf_desc)
    tma_v_sf = GmemTileTma(tma_v_sf_desc)

    # cga2 split-half offsets fold to 0 under cga1.
    SF_TMA_ROW_BYTES = 128
    K_SF_BYTES_PER_PEER = SF_SMEM_SIZE_K // CFG.CTA_MMA
    V_SF_BYTES_PER_PEER = SF_SMEM_SIZE_V // CFG.CTA_MMA
    K_SF_ROWS_PER_PEER = K_SF_BYTES_PER_PEER // SF_TMA_ROW_BYTES
    V_SF_ROWS_PER_PEER = V_SF_BYTES_PER_PEER // SF_TMA_ROW_BYTES
    k_sf_peer_off = cta_in_pair * cutlass.Int32(K_SF_BYTES_PER_PEER)
    v_sf_peer_off = cta_in_pair * cutlass.Int32(V_SF_BYTES_PER_PEER)
    k_sf_peer_row = cta_in_pair * cutlass.Int32(K_SF_ROWS_PER_PEER)
    v_sf_peer_row = cta_in_pair * cutlass.Int32(V_SF_ROWS_PER_PEER)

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
    )
    # GQA: K/V indexed by kv-head.
    kv_head_idx = cute.arch.make_warp_uniform(head_idx // qh_per_kh)
    q_row_base = cute.arch.make_warp_uniform(q_super_idx * cutlass.Int32(CFG.TILES_Q * CFG.TILE_M))
    # THD packed-tensor seq offsets (fold to (0,0,batch_idx) dense); SF-tile bases
    # fold to (0,0) dense.
    q_seq_off, kv_seq_off, tma_batch = _thd_tma_offsets(seq_kv_lens_tensor, batch_idx, n_batch)
    cu_sf_q_base, cu_sf_k_base = _thd_sf_tile_bases(seq_kv_lens_tensor, batch_idx, n_batch)

    if cutlass.const_expr(CFG.MASK_FLAGS == 0 and SPLIT_KV == 1):
        kv_left = cutlass.Int32(0)
        kv_right = seqlen_kv // cutlass.Int32(CFG.TILE_N)
    elif cutlass.const_expr(CFG.MASK_FLAGS == 0):
        kv_left, kv_right = _nomask_range_split(seqlen_kv, split_idx)
    else:
        eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
        eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
        bounds_init = _bounds_for_tile_split(q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx, split_idx, CFG.QH_PER_KH)
        kv_left = bounds_init.left
        kv_right = bounds_init.right

    # eff_seqlen_kv exists here because PAGED_KV implies MASK_PADDED (config / mismatch backstops).
    n_pages_b = cutlass.Int32(0)
    first_page_b = cutlass.Int32(0)
    if cutlass.const_expr(PAGED_KV):
        n_pages_b = _div_up(eff_seqlen_kv, PAGE_SIZE)
        first_page_b = swa_first_page(eff_seqlen_q, eff_seqlen_kv, CFG.WINDOW_LEFT, CFG.MASK_FLAGS, PAGE_SIZE, bool(CFG.BOTTOM_RIGHT))

    is_valid_tile = cutlass.Int32(1)
    sched_state = PipelineState.start()

    K_ROW_OFFSET_PEER = cta_in_pair * cutlass.Int32(CFG.TILE_N // CFG.CTA_MMA)
    V_COL_OFFSET_PEER = cta_in_pair * cutlass.Int32(CFG.TILE_O // CFG.CTA_MMA)

    # SF expect_tx scales by CTA_MMA under cga2 (2× SMEM size on leader); cga1 → SF_SMEM_SIZE.
    Q_SF_EXPECT_BYTES = SF_SMEM_SIZE_Q * CFG.CTA_MMA
    K_SF_EXPECT_BYTES = SF_SMEM_SIZE_K * CFG.CTA_MMA
    V_SF_EXPECT_BYTES = SF_SMEM_SIZE_V * CFG.CTA_MMA

    while is_valid_tile > cutlass.Int32(0):
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE)

        # Empty-kv tile: MMA's empty-mainloop branch handles the matching mbar phases.
        if cutlass.const_expr(MAY_BE_EMPTY) and (kv_right <= kv_left):
            pass
        else:
            q_sf_tile_base = q_row_base // cutlass.Int32(CFG.TILE_M)
            k_row, k_page, k_sf_tile, v_row, v_page, v_sf_tile = _kv_tile_coords(
                kv_left, batch_idx, tma_batch, kv_seq_off, cu_sf_k_base, n_pages_b, first_page_b, block_table_tensor, block_table_v_tensor
            )

            # Prologue: Q[0] / K[first] / Q[1] / V[first] interleaved.
            bars.mb_q_empty[0].wait(q_empty_phase, spin=SPIN_RING_WAITS)
            if cutlass.const_expr(CFG.CTA_MMA == 2):
                if is_leader:
                    if nvvm.elect_sync():
                        bars.mb_q_full[0].arrive(n_bytes=qTmaTransactionBytes + Q_SF_EXPECT_BYTES)
            else:
                if nvvm.elect_sync():
                    bars.mb_q_full[0].arrive(n_bytes=qTmaTransactionBytes + Q_SF_EXPECT_BYTES)
            tma_load_tile(
                sQ[0],
                tma_q(cutlass.Int32(0), head_idx, q_row_base + cutlass.Int32(0 * CFG.TILE_M) + q_seq_off, tma_batch),
                bars.mb_q_full[0].smem_ptr,
                cta_group=CFG.CTA_MMA,
                mcast_mask=tma_mcast_mask,
            )
            tma_load_tile(
                sQ_SF[0],
                tma_q_sf(cutlass.Int32(0), cu_sf_q_base + q_sf_tile_base + cutlass.Int32(0), head_idx, tma_batch, coord_0=cutlass.Int32(0)),
                bars.mb_q_full[0].smem_ptr,
                cta_group=CFG.CTA_MMA,
                mcast_mask=tma_mcast_mask,
            )

            bars.mb_k_empty[kv_state.idx].wait(kv_state.phase, spin=SPIN_RING_WAITS)
            if cutlass.const_expr(CFG.CTA_MMA == 2):
                if is_leader:
                    if nvvm.elect_sync():
                        bars.mb_k_full[kv_state.idx].arrive(n_bytes=kTmaTransactionBytes + K_SF_EXPECT_BYTES)
            else:
                if nvvm.elect_sync():
                    bars.mb_k_full[kv_state.idx].arrive(n_bytes=kTmaTransactionBytes + K_SF_EXPECT_BYTES)
            tma_load_tile(
                sK[kv_state.idx],
                tma_k(cutlass.Int32(0), kv_head_idx, k_row + K_ROW_OFFSET_PEER, k_page),
                bars.mb_k_full[kv_state.idx].smem_ptr,
                cta_group=CFG.CTA_MMA,
                mcast_mask=tma_mcast_mask,
            )
            tma_load_tile(
                sK_SF[kv_state.idx].shifted(k_sf_peer_off),
                tma_k_sf(k_sf_peer_row, k_sf_tile, kv_head_idx, k_page, coord_0=cutlass.Int32(0)),
                bars.mb_k_full[kv_state.idx].smem_ptr,
                cta_group=CFG.CTA_MMA,
                mcast_mask=sf_mcast_mask,
            )

            bars.mb_q_empty[1].wait(q_empty_phase, spin=SPIN_RING_WAITS)
            if cutlass.const_expr(CFG.CTA_MMA == 2):
                if is_leader:
                    if nvvm.elect_sync():
                        bars.mb_q_full[1].arrive(n_bytes=qTmaTransactionBytes + Q_SF_EXPECT_BYTES)
            else:
                if nvvm.elect_sync():
                    bars.mb_q_full[1].arrive(n_bytes=qTmaTransactionBytes + Q_SF_EXPECT_BYTES)
            tma_load_tile(
                sQ[1],
                tma_q(cutlass.Int32(0), head_idx, q_row_base + cutlass.Int32(1 * CFG.TILE_M) + q_seq_off, tma_batch),
                bars.mb_q_full[1].smem_ptr,
                cta_group=CFG.CTA_MMA,
                mcast_mask=tma_mcast_mask,
            )
            tma_load_tile(
                sQ_SF[1],
                tma_q_sf(cutlass.Int32(0), cu_sf_q_base + q_sf_tile_base + cutlass.Int32(1), head_idx, tma_batch, coord_0=cutlass.Int32(0)),
                bars.mb_q_full[1].smem_ptr,
                cta_group=CFG.CTA_MMA,
                mcast_mask=tma_mcast_mask,
            )
            q_empty_phase = q_empty_phase ^ 1

            bars.mb_v_empty[kv_state.idx].wait(kv_state.phase, spin=SPIN_RING_WAITS)
            if cutlass.const_expr(CFG.CTA_MMA == 2):
                if is_leader:
                    if nvvm.elect_sync():
                        bars.mb_v_full[kv_state.idx].arrive(n_bytes=vTmaTransactionBytes + V_SF_EXPECT_BYTES)
            else:
                if nvvm.elect_sync():
                    bars.mb_v_full[kv_state.idx].arrive(n_bytes=vTmaTransactionBytes + V_SF_EXPECT_BYTES)
            tma_load_tile(
                sV[kv_state.idx],
                tma_v(V_COL_OFFSET_PEER, kv_head_idx, v_row, v_page),
                bars.mb_v_full[kv_state.idx].smem_ptr,
                cta_group=CFG.CTA_MMA,
                mcast_mask=tma_mcast_mask,
            )
            tma_load_tile(
                sV_SF[kv_state.idx].shifted(v_sf_peer_off),
                tma_v_sf(v_sf_peer_row, v_sf_tile, kv_head_idx, v_page, coord_0=cutlass.Int32(0)),
                bars.mb_v_full[kv_state.idx].smem_ptr,
                cta_group=CFG.CTA_MMA,
                mcast_mask=sf_mcast_mask,
            )
            kv_state = advance(kv_state, CFG.STAGES_KV)

            for kv_loop in cutlass.range(kv_left + cutlass.Int32(1), kv_right, 1, unroll=1):
                k_row, k_page, k_sf_tile, v_row, v_page, v_sf_tile = _kv_tile_coords(
                    kv_loop, batch_idx, tma_batch, kv_seq_off, cu_sf_k_base, n_pages_b, first_page_b, block_table_tensor, block_table_v_tensor
                )

                bars.mb_k_empty[kv_state.idx].wait(kv_state.phase, spin=SPIN_RING_WAITS)
                if cutlass.const_expr(CFG.CTA_MMA == 2):
                    if is_leader:
                        if nvvm.elect_sync():
                            bars.mb_k_full[kv_state.idx].arrive(n_bytes=kTmaTransactionBytes + K_SF_EXPECT_BYTES)
                else:
                    if nvvm.elect_sync():
                        bars.mb_k_full[kv_state.idx].arrive(n_bytes=kTmaTransactionBytes + K_SF_EXPECT_BYTES)
                tma_load_tile(
                    sK[kv_state.idx],
                    tma_k(cutlass.Int32(0), kv_head_idx, k_row + K_ROW_OFFSET_PEER, k_page),
                    bars.mb_k_full[kv_state.idx].smem_ptr,
                    cta_group=CFG.CTA_MMA,
                    mcast_mask=tma_mcast_mask,
                )
                tma_load_tile(
                    sK_SF[kv_state.idx].shifted(k_sf_peer_off),
                    tma_k_sf(k_sf_peer_row, k_sf_tile, kv_head_idx, k_page, coord_0=cutlass.Int32(0)),
                    bars.mb_k_full[kv_state.idx].smem_ptr,
                    cta_group=CFG.CTA_MMA,
                    mcast_mask=sf_mcast_mask,
                )

                bars.mb_v_empty[kv_state.idx].wait(kv_state.phase, spin=SPIN_RING_WAITS)
                if cutlass.const_expr(CFG.CTA_MMA == 2):
                    if is_leader:
                        if nvvm.elect_sync():
                            bars.mb_v_full[kv_state.idx].arrive(n_bytes=vTmaTransactionBytes + V_SF_EXPECT_BYTES)
                else:
                    if nvvm.elect_sync():
                        bars.mb_v_full[kv_state.idx].arrive(n_bytes=vTmaTransactionBytes + V_SF_EXPECT_BYTES)
                tma_load_tile(
                    sV[kv_state.idx],
                    tma_v(V_COL_OFFSET_PEER, kv_head_idx, v_row, v_page),
                    bars.mb_v_full[kv_state.idx].smem_ptr,
                    cta_group=CFG.CTA_MMA,
                    mcast_mask=tma_mcast_mask,
                )
                tma_load_tile(
                    sV_SF[kv_state.idx].shifted(v_sf_peer_off),
                    tma_v_sf(v_sf_peer_row, v_sf_tile, kv_head_idx, v_page, coord_0=cutlass.Int32(0)),
                    bars.mb_v_full[kv_state.idx].smem_ptr,
                    cta_group=CFG.CTA_MMA,
                    mcast_mask=sf_mcast_mask,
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
        )
        kv_head_idx = cute.arch.make_warp_uniform(head_idx // qh_per_kh)
        q_row_base = cute.arch.make_warp_uniform(q_super_idx * cutlass.Int32(CFG.TILES_Q * CFG.TILE_M))
        q_seq_off, kv_seq_off, tma_batch = _thd_tma_offsets(seq_kv_lens_tensor, batch_idx, n_batch)
        cu_sf_q_base, cu_sf_k_base = _thd_sf_tile_bases(seq_kv_lens_tensor, batch_idx, n_batch)
        is_valid_tile = nxt_v & cutlass.Int32(1)
        sched_state = advance(sched_state, CFG.SCHEDULER_STAGES)
        if cutlass.const_expr(CFG.MASK_FLAGS == 0 and SPLIT_KV > 1):
            kv_left, kv_right = _nomask_range_split(seqlen_kv, split_idx)
        elif cutlass.const_expr(CFG.MASK_FLAGS != 0):
            eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
            eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
            bounds_next = _bounds_for_tile_split(q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx, split_idx, CFG.QH_PER_KH)
            kv_left = bounds_next.left
            kv_right = bounds_next.right
            if cutlass.const_expr(PAGED_KV):
                n_pages_b = _div_up(eff_seqlen_kv, PAGE_SIZE)
                first_page_b = swa_first_page(eff_seqlen_q, eff_seqlen_kv, CFG.WINDOW_LEFT, CFG.MASK_FLAGS, PAGE_SIZE, bool(CFG.BOTTOM_RIGHT))

    # cga2 drain — TMA warp cga2 drain at kernel exit (cga2-mma.md).
    if cutlass.const_expr(CFG.CTA_MMA == 2):
        for _qs in cutlass.range_constexpr(CFG.TILES_Q):
            bars.mb_q_empty[_qs].wait(q_empty_phase)
        q_empty_phase = q_empty_phase ^ cutlass.Int32(1)
        for _ks in cutlass.range_constexpr(CFG.STAGES_KV):
            bars.mb_k_empty[kv_state.idx].wait(kv_state.phase)
            bars.mb_v_empty[kv_state.idx].wait(kv_state.phase)
            kv_state = advance(kv_state, CFG.STAGES_KV)
        nvvm.bar_warp_sync(cute.arch.FULL_MASK)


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
    seq_q_lens_addr,
    o_desc_words,
    seqlen_kv,
    qh_per_kh,
):
    """TMA-STG warp — O SMEM→GMEM store."""
    o_full_phase = cutlass.Int32(0)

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
    )
    is_valid_tile = cutlass.Int32(1)
    sched_state = PipelineState.start()

    while is_valid_tile > cutlass.Int32(0):
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE)

        q_row_base = q_super_idx * cutlass.Int32(CFG.TILES_Q * CFG.TILE_M)
        o_batch = _partial_batch(batch_idx, split_idx, n_batch)

        for qs in cutlass.range_constexpr(CFG.TILES_Q):
            bars.mb_o_full[qs].wait(o_full_phase)

            if cutlass.const_expr(not _FP32_PARTIALS):
                # O TMA params follow O's swizzle, NOT V's — required when V_SWZ_B != O_SWZ_B (gptoss cga2).
                if cutlass.const_expr(CFG.THD_VARLEN):
                    # THD: store each Q slab through this batch's pre-built descriptor
                    # (base at the sequence's packed row, seq extent = S_q_b → a box
                    # past S_q_b is OOB-clipped).  q_row coord is sequence-local; the
                    # batch coord collapses to 0.  Both slabs share one descriptor.
                    o_desc_ptr = (o_desc_words.iterator.raw_ptr() + batch_idx * cutlass.Int32(_TENSOR_MAP_QWORDS)).tospace(cutlass.AddressSpace.generic)
                    o_slice = tma_slice_runtime_desc(o_desc_ptr, cutlass.Int32(0), head_idx, q_row_base + cutlass.Int32(qs * CFG.TILE_M), cutlass.Int32(0))
                    tma_store_tile(sO[qs], o_slice)
                else:
                    tma_store_tile(
                        sO[qs],
                        tma_o(cutlass.Int32(0), head_idx, q_row_base + cutlass.Int32(qs * CFG.TILE_M), o_batch),
                    )

                tma_store_commit()
                tma_store_wait(0)

            bars.mb_o_empty[qs].arrive()

        o_full_phase = o_full_phase ^ 1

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
        )
        is_valid_tile = nxt_v & cutlass.Int32(1)
        sched_state = advance(sched_state, CFG.SCHEDULER_STAGES)


@cute.jit
def _mma_warp_quiet(
    tmem_ptr_i32,
    bars,
    sched,
    seqlen_q,
    seqlen_kv,
    seq_kv_lens_tensor,
    seq_q_lens_addr,
    n_q_supers,
    n_qh,
    n_batch,
    cta_in_pair,
    cta_id_x,
):
    """Quiet MMA warp — non-leader CTA's MMA slot under cga2.

    Persistent loop keeps peer's mb_read_tile_id contribution + scheduler
    advance in lockstep with leader (MXFP8 quiet warp counts in
    READ_TILE_ARRIVERS=15×CGA, unlike FP8).
    """
    tmem_alloc(tmem_ptr_i32, LAYOUT.TOTAL_COLS, CTA_GROUP_KIND, is_exclusive=True)
    nvvm.barrier_cta_arrive(1, 32 * (CFG.SOFTMAX_WARPGROUPS * CFG.SOFTMAX_WG_WARPS + 1))
    nvvm.barrier_cta_arrive(2, 32 * (CFG.CORRECTION_WARPS + 1))

    is_valid_tile = cutlass.Int32(1)
    sched_state = PipelineState.start()
    while is_valid_tile > cutlass.Int32(0):
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE)
        wait(sched.mb_scheduler.subview(sched_state.idx), sched_state.phase)
        _nq, _nh, nxt_v = read_clc_payload(sched, sched_state.idx * cutlass.Int32(8))
        is_valid_tile = nxt_v & cutlass.Int32(1)
        sched_state = advance(sched_state, CFG.SCHEDULER_STAGES)

    bars.mb_tmem_dealloc.wait(cutlass.Int32(0))
    tmem_dealloc(tmem_ptr_i32, LAYOUT.TOTAL_COLS, CTA_GROUP_KIND)


@cute.jit
def _mma_warp_group(
    seqlen_q,
    seqlen_kv,
    sQ,
    sK,
    sV,
    sQ_SF,
    sK_SF,
    sP_SF,
    sV_SF,
    sOnes_raw,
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
    sum_mma: cutlass.Constexpr[bool],
):
    """Leader MMA warp — block-scale MMA stream for BMM1 + BMM2.

    Per-iter copy_sf into SF TMEM tiles ahead of each mma; P_SF tile is
    populated once at warp start (constant 1.0).  For dsv3
    SF_NUM_BLOCKS_K=2 the inner loop covers both K-blocks.
    """
    tmem_alloc(tmem_ptr_i32, LAYOUT.TOTAL_COLS, CTA_GROUP_KIND, is_exclusive=True)
    nvvm.barrier_cta_arrive(1, 32 * (CFG.SOFTMAX_WARPGROUPS * CFG.SOFTMAX_WG_WARPS + 1))
    nvvm.barrier_cta_arrive(2, 32 * (CFG.CORRECTION_WARPS + 1))

    tmem_raw = nvvm.make_tmem_ptr(tmem_ptr_i32.load(), cutlass.Int8)

    idesc_qk_bs = prims.Tcgen05MxInstrDesc.build(
        a_dtype=STORAGE_DTYPE,
        b_dtype=STORAGE_DTYPE,
        n_dim=CFG.TILE_N,
        m_dim=CFG.TILE_M * CFG.CTA_MMA,
        k_dim=_MXFP8_K_DIM,
        a_negate=int(PARAMS.negate_scores),
    )
    idesc_pv_bs = prims.Tcgen05MxInstrDesc.build(
        a_dtype=STORAGE_DTYPE,
        b_dtype=STORAGE_DTYPE,
        n_dim=CFG.TILE_O,
        m_dim=CFG.TILE_M * CFG.CTA_MMA,
        b_major=1,
        k_dim=_MXFP8_K_DIM,
    )
    # sf_blocks_per_step = TILE_K_HW/32 (SF cols per MMA k-step); NOT SF_NUM_BLOCKS_K (total across K-tile).
    _MXFP8_SF_BLOCKS_PER_STEP = _MXFP8_TILE_K_HW // 32
    bmm1_desc = MmaDesc(
        M=CFG.TILE_M * CFG.CTA_MMA,
        N=CFG.TILE_N,
        K=CFG.TILE_K,
        bpe_a=CFG.BPE,
        bpe_b=CFG.BPE,
        tile_k_hw=_MXFP8_TILE_K_HW,
        btranspose=False,
        cta_group=CFG.CTA_MMA,
        idesc=idesc_qk_bs,
        kind=MMA_KIND,
        is_block_scale=True,
        sf_blocks_per_step=_MXFP8_SF_BLOCKS_PER_STEP,
        scale_vec_size=SCALE_VEC_SIZE,
    )
    bmm2_desc = MmaDesc(
        M=CFG.TILE_M * CFG.CTA_MMA,
        N=CFG.TILE_O,
        K=CFG.TILE_N,
        bpe_a=CFG.BPE,
        bpe_b=CFG.BPE,
        tile_k_hw=_MXFP8_TILE_K_HW,
        btranspose=True,
        k_subtile=CFG.V_SWZ_BYTES // CFG.BPE,
        cta_group=CFG.CTA_MMA,
        idesc=idesc_pv_bs,
        kind=MMA_KIND,
        is_block_scale=True,
        sf_blocks_per_step=_MXFP8_SF_BLOCKS_PER_STEP,
        scale_vec_size=SCALE_VEC_SIZE,
    )

    desc_Q0 = sQ[0].desc()
    desc_Q1 = sQ[1].desc()

    desc_Q_SF_0 = sQ_SF[0].desc()
    desc_Q_SF_1 = sQ_SF[1].desc()
    desc_P_SF_0 = sP_SF[0].desc()

    tmem_SF_Q0 = tmem_raw.subview(LAYOUT.SF_Q0_OFF)
    tmem_SF_Q1 = tmem_raw.subview(LAYOUT.SF_Q1_OFF)
    tmem_SF_K = tmem_raw.subview(LAYOUT.SF_K_OFF)
    tmem_SF_P = tmem_raw.subview(LAYOUT.SF_P_OFF)
    tmem_SF_V = tmem_raw.subview(LAYOUT.SF_V_OFF)

    # --- Row-sum in MMA -----------------------------------------------------
    # An N=16 ones-BMM (P x ones) accumulates the softmax denominator into the
    # 16 TMEM columns beside each sub-tile's O, so the softmax warps never build
    # the row sum in registers.  B rides the constant K-major ones tile (any
    # N-split of an all-ones matrix is all-ones, so the cga2 halves are
    # symmetric for free).
    #
    # This MMA is PLAIN ``kind::f8f6f4``, NOT the module's block-scale MMA_KIND
    # (= MXF8F6F4): P's scale factors are the constant E8M0 0x7F (2^0 = 1.0) and
    # the ones operand needs no scaling at all, so a block-scale form would only
    # burn an SF read per k-step.  ``mma_ts`` dispatches per DESCRIPTOR on
    # ``desc.is_block_scale`` (tile_dsl/mma.py), so a non-block-scale descriptor
    # coexists with the MXF8F6F4 BMM1/BMM2 descriptors with no library change.
    # P10 forbids mixing ``cta_group`` in one kernel, not ``.kind``.
    sOnes = SmemTile(
        base=sOnes_raw,
        elems_per_stage=_ONES_ROWS * _ONES_ROW_BYTES,
        stages=1,
        leading_byte_offset=LEADING_BYTE_OFFSET_QK,
        stride_byte_offset=STRIDE_BYTE_OFFSET_ONES,
        layout=SMEM_LAYOUT_ONES,
        desc_version=DESC_VERSION,
    )
    desc_ones = sOnes[0].desc()
    idesc_sum = prims.Tcgen05InstrDesc.build(
        c_dtype=cutlass.Float32,
        a_dtype=STORAGE_DTYPE,
        b_dtype=STORAGE_DTYPE,
        n_dim=16,
        m_dim=CFG.TILE_M * CFG.CTA_MMA,
        k_dim=1,
    )
    sum_desc = MmaDesc(
        M=CFG.TILE_M * CFG.CTA_MMA,
        N=16,
        K=CFG.TILE_N,
        bpe_a=CFG.BPE,
        bpe_b=CFG.BPE,
        tile_k_hw=CFG.TILE_K_HW_BMM2,
        btranspose=False,
        cta_group=CFG.CTA_MMA,
        idesc=idesc_sum,
        kind=nvvm.Tcgen05MMAKind.F8F6F4,
        is_block_scale=False,
    )

    # One-shot SMEM(P_SF) → TMEM(SF_P); reused every kv-iter (P_SF is constant 1.0).
    if nvvm.elect_sync():
        nvvm.tcgen05_cp(
            nvvm.Tcgen05CpShape.SHAPE_32X128B,
            tmem_SF_P,
            desc_P_SF_0,
            group=CTA_GROUP_KIND,
            multicast=nvvm.Tcgen05CpMulticast.WARPX4,
        )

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
        )
        if cutlass.const_expr(CFG.MASK_FLAGS == 0):
            kv_left, kv_right = _nomask_range_split(seqlen_kv, split_idx)
        else:
            eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
            eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
            bounds_init = _bounds_for_tile_split(q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx, split_idx, CFG.QH_PER_KH)
            kv_left = bounds_init.left
            kv_right = bounds_init.right

    q_full_phase = cutlass.Int32(0)
    kv_state = PipelineState.start(phase=0)
    bmm2_ready_phase = cutlass.Int32(0)
    empty_mainloop_phase = cutlass.Int32(0)
    # Stats-consumed gate (one flip per tile per sub-tile): the final
    # (total_max, total_sum) stats ride the S_acc HEAD, which the prologue BMM1
    # overwrites.  q_full/k_full alone do NOT order correction's read before
    # that BMM1 (Q/K can be resident well before correction finishes its
    # epilogue -- the LSE/O gmem stores and the amax atomic widen the window on
    # multi-wave grids, corrupting the next tile's stats nondeterministically).
    # Bootstrap phase 1: the first tile has no prior stats to protect, so the
    # wait passes immediately.
    stats_read_phase = cutlass.Int32(1)

    is_valid_tile = cutlass.Int32(1)
    sched_state = PipelineState.start()

    while is_valid_tile > cutlass.Int32(0):
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE)

        if cutlass.const_expr(MAY_BE_EMPTY) and (kv_right <= kv_left):
            # Empty mainloop — keep softmax/correction phase trackers in lockstep with non-empty path.
            bars.mb_empty_mainloop.wait(empty_mainloop_phase, spin=SPIN_RING_WAITS)
            empty_mainloop_phase = empty_mainloop_phase ^ cutlass.Int32(1)
            # Keep the stats-read gate in lockstep — correction's epilogue (and
            # its mb_stats_read arrive) runs for empty tiles too.
            if cutlass.const_expr(not _PSLOT):
                bars.mb_stats_read[0].wait(stats_read_phase, spin=SPIN_RING_WAITS)
                bars.mb_stats_read[1].wait(stats_read_phase, spin=SPIN_RING_WAITS)
            if nvvm.elect_sync():
                bars.mb_bmm2_done[0].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA)
                bars.mb_bmm2_done[1].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA)
        else:
            # Prologue: BMM1[sub0] + BMM1[sub1] for kv=kv_left.
            bars.mb_q_full[0].wait(q_full_phase, spin=SPIN_RING_WAITS)
            bars.mb_k_full[kv_state.idx].wait(kv_state.phase, spin=SPIN_RING_WAITS)
            # mb_stats_read[qs] gates each prologue BMM1 on correction having
            # READ the previous tile's final stats out of the S_acc head this
            # BMM1 is about to overwrite (q_full/k_full do not order that).
            if cutlass.const_expr(not _PSLOT):
                bars.mb_stats_read[0].wait(stats_read_phase, spin=SPIN_RING_WAITS)
            desc_K = sK[kv_state.idx].desc()
            desc_K_SF = sK_SF[kv_state.idx].desc()
            if nvvm.elect_sync():
                # SF_NUM_BLOCKS_K: 1 (llama), 2 (dsv3 TILE_K=192); inner loop folds to single call for llama.
                for _sf_k in cutlass.range_constexpr(SF_NUM_BLOCKS_K):
                    nvvm.tcgen05_cp(
                        nvvm.Tcgen05CpShape.SHAPE_32X128B,
                        tmem_SF_Q0.subview(_sf_k * SF_REGISTERS_PER_BLOCK),
                        desc_Q_SF_0 + _sf_k * (SF_BYTES_PER_BLOCK // 16),
                        group=CTA_GROUP_KIND,
                        multicast=nvvm.Tcgen05CpMulticast.WARPX4,
                    )
                    nvvm.tcgen05_cp(
                        nvvm.Tcgen05CpShape.SHAPE_32X128B,
                        tmem_SF_K.subview(_sf_k * SF_REGISTERS_PER_BLOCK),
                        desc_K_SF + _sf_k * (SF_BYTES_PER_BLOCK // 16),
                        group=CTA_GROUP_KIND,
                        multicast=nvvm.Tcgen05CpMulticast.WARPX4,
                    )
            mma_ss(bmm1_desc, desc_Q0, desc_K, (tmem_raw.subview(LAYOUT.S0_OFF)), tmem_sf_a=tmem_SF_Q0, tmem_sf_b=tmem_SF_K)
            if nvvm.elect_sync():
                bars.mb_bmm1_done[0].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA)

            bars.mb_q_full[1].wait(q_full_phase, spin=SPIN_RING_WAITS)
            if cutlass.const_expr(not _PSLOT):
                bars.mb_stats_read[1].wait(stats_read_phase, spin=SPIN_RING_WAITS)
            if nvvm.elect_sync():
                for _sf_k in cutlass.range_constexpr(SF_NUM_BLOCKS_K):
                    nvvm.tcgen05_cp(
                        nvvm.Tcgen05CpShape.SHAPE_32X128B,
                        tmem_SF_Q1.subview(_sf_k * SF_REGISTERS_PER_BLOCK),
                        desc_Q_SF_1 + _sf_k * (SF_BYTES_PER_BLOCK // 16),
                        group=CTA_GROUP_KIND,
                        multicast=nvvm.Tcgen05CpMulticast.WARPX4,
                    )
            mma_ss(bmm1_desc, desc_Q1, desc_K, (tmem_raw.subview(LAYOUT.S1_OFF)), tmem_sf_a=tmem_SF_Q1, tmem_sf_b=tmem_SF_K)
            if nvvm.elect_sync():
                bars.mb_bmm1_done[1].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA)
                bars.mb_k_empty[kv_state.idx].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA)

            q_full_phase = q_full_phase ^ 1

            for kv_loop in cutlass.range(kv_left + cutlass.Int32(1), kv_right, 1, unroll=1):
                old_state = kv_state
                kv_state = advance(kv_state, CFG.STAGES_KV)

                bars.mb_v_full[old_state.idx].wait(old_state.phase, spin=SPIN_RING_WAITS)
                desc_V = sV[old_state.idx].desc()
                desc_V_SF = sV_SF[old_state.idx].desc()
                if nvvm.elect_sync():
                    nvvm.tcgen05_cp(nvvm.Tcgen05CpShape.SHAPE_32X128B, tmem_SF_V, desc_V_SF, group=CTA_GROUP_KIND, multicast=nvvm.Tcgen05CpMulticast.WARPX4)
                is_not_first_bmm2 = cutlass.Boolean(kv_loop != (kv_left + cutlass.Int32(1)))

                bars.mb_bmm2_ready[0 * CFG.N_BMM2_CHUNKS + 0].wait(bmm2_ready_phase, spin=SPIN_RING_WAITS)
                accum_b2 = is_not_first_bmm2
                for local_k in cutlass.range_constexpr(NUM_KPHASES_PV_PER_CHUNK):
                    mma_ts_step(
                        bmm2_desc,
                        (tmem_raw.subview(LAYOUT.P0_OFF)),
                        desc_V,
                        (tmem_raw.subview(LAYOUT.O0_OFF)),
                        local_k,
                        accum_b2,
                        tmem_sf_a=tmem_SF_P,
                        tmem_sf_b=tmem_SF_V,
                    )
                    accum_b2 = cutlass.Boolean(True)
                bars.mb_bmm2_ready[0 * CFG.N_BMM2_CHUNKS + 1].wait(bmm2_ready_phase, spin=SPIN_RING_WAITS)
                for local_k in cutlass.range_constexpr(NUM_KPHASES_PV_PER_CHUNK):
                    mma_ts_step(
                        bmm2_desc,
                        (tmem_raw.subview(LAYOUT.P0_OFF)),
                        desc_V,
                        (tmem_raw.subview(LAYOUT.O0_OFF)),
                        NUM_KPHASES_PV_PER_CHUNK + local_k,
                        cutlass.Boolean(True),
                        tmem_sf_a=tmem_SF_P,
                        tmem_sf_b=tmem_SF_V,
                    )
                # Row-sum in MMA: an N=16 ones-BMM over the SAME quantized P
                # TMEM tile BMM2 just consumed (both 64-col chunks), accumulating
                # the softmax denominator into _SUM0_OFF.  accumulate mirrors BMM2's
                # own init_d.  Issued BEFORE the mb_bmm2_done[0] commit so that
                # commit (which fires only after the MMA pipeline drains) also
                # orders the row-sum for correction's read -- no extra barrier.
                # Plain kind::f8f6f4, not block-scale (see sum_desc).
                if cutlass.const_expr(sum_mma):
                    mma_ts(sum_desc, (tmem_raw.subview(LAYOUT.P0_OFF)), desc_ones, (tmem_raw.subview(_SUM0_OFF)), accumulate=is_not_first_bmm2)
                if nvvm.elect_sync():
                    bars.mb_bmm2_done[0].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA)

                bars.mb_k_full[kv_state.idx].wait(kv_state.phase, spin=SPIN_RING_WAITS)
                desc_K = sK[kv_state.idx].desc()
                desc_K_SF = sK_SF[kv_state.idx].desc()
                if nvvm.elect_sync():
                    for _sf_k in cutlass.range_constexpr(SF_NUM_BLOCKS_K):
                        nvvm.tcgen05_cp(
                            shape=nvvm.Tcgen05CpShape.SHAPE_32X128B,
                            taddr=tmem_SF_K.subview(_sf_k * SF_REGISTERS_PER_BLOCK),
                            smem_desc=desc_K_SF + _sf_k * (SF_BYTES_PER_BLOCK // 16),
                            group=CTA_GROUP_KIND,
                            multicast=nvvm.Tcgen05CpMulticast.WARPX4,
                        )
                mma_ss(bmm1_desc, desc_Q0, desc_K, (tmem_raw.subview(LAYOUT.S0_OFF)), tmem_sf_a=tmem_SF_Q0, tmem_sf_b=tmem_SF_K)
                if nvvm.elect_sync():
                    bars.mb_bmm1_done[0].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA)

                bars.mb_bmm2_ready[1 * CFG.N_BMM2_CHUNKS + 0].wait(bmm2_ready_phase, spin=SPIN_RING_WAITS)
                accum_b2 = is_not_first_bmm2
                for local_k in cutlass.range_constexpr(NUM_KPHASES_PV_PER_CHUNK):
                    mma_ts_step(
                        bmm2_desc,
                        (tmem_raw.subview(LAYOUT.P1_OFF)),
                        desc_V,
                        (tmem_raw.subview(LAYOUT.O1_OFF)),
                        local_k,
                        accum_b2,
                        tmem_sf_a=tmem_SF_P,
                        tmem_sf_b=tmem_SF_V,
                    )
                    accum_b2 = cutlass.Boolean(True)
                bars.mb_bmm2_ready[1 * CFG.N_BMM2_CHUNKS + 1].wait(bmm2_ready_phase, spin=SPIN_RING_WAITS)
                for local_k in cutlass.range_constexpr(NUM_KPHASES_PV_PER_CHUNK):
                    mma_ts_step(
                        bmm2_desc,
                        (tmem_raw.subview(LAYOUT.P1_OFF)),
                        desc_V,
                        (tmem_raw.subview(LAYOUT.O1_OFF)),
                        NUM_KPHASES_PV_PER_CHUNK + local_k,
                        cutlass.Boolean(True),
                        tmem_sf_a=tmem_SF_P,
                        tmem_sf_b=tmem_SF_V,
                    )
                # Row-sum in MMA: an N=16 ones-BMM over the SAME quantized P
                # TMEM tile BMM2 just consumed (both 64-col chunks), accumulating
                # the softmax denominator into _SUM1_OFF.  accumulate mirrors BMM2's
                # own init_d.  Issued BEFORE the mb_bmm2_done[1] commit so that
                # commit (which fires only after the MMA pipeline drains) also
                # orders the row-sum for correction's read -- no extra barrier.
                # Plain kind::f8f6f4, not block-scale (see sum_desc).
                if cutlass.const_expr(sum_mma):
                    mma_ts(sum_desc, (tmem_raw.subview(LAYOUT.P1_OFF)), desc_ones, (tmem_raw.subview(_SUM1_OFF)), accumulate=is_not_first_bmm2)
                if nvvm.elect_sync():
                    bars.mb_bmm2_done[1].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA)
                    bars.mb_v_empty[old_state.idx].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA)

                # BMM1 sub 1 for next kv — SF_K already in TMEM from above.
                mma_ss(bmm1_desc, desc_Q1, desc_K, (tmem_raw.subview(LAYOUT.S1_OFF)), tmem_sf_a=tmem_SF_Q1, tmem_sf_b=tmem_SF_K)
                if nvvm.elect_sync():
                    bars.mb_bmm1_done[1].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA)
                    bars.mb_k_empty[kv_state.idx].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA)

                bmm2_ready_phase = bmm2_ready_phase ^ 1

            # Epilogue: BMM2 for last kv (always runs — n_kv >= 1).
            if nvvm.elect_sync():
                for qs in cutlass.range_constexpr(CFG.TILES_Q):
                    bars.mb_q_empty[qs].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA)

            bars.mb_v_full[kv_state.idx].wait(kv_state.phase, spin=SPIN_RING_WAITS)
            desc_V = sV[kv_state.idx].desc()
            desc_V_SF = sV_SF[kv_state.idx].desc()
            if nvvm.elect_sync():
                nvvm.tcgen05_cp(
                    shape=nvvm.Tcgen05CpShape.SHAPE_32X128B,
                    taddr=tmem_SF_V,
                    smem_desc=desc_V_SF,
                    group=CTA_GROUP_KIND,
                    multicast=nvvm.Tcgen05CpMulticast.WARPX4,
                )
            is_not_first_bmm2_epi = cutlass.Boolean((kv_right - kv_left) != cutlass.Int32(1))

            bars.mb_bmm2_ready[0 * CFG.N_BMM2_CHUNKS + 0].wait(bmm2_ready_phase, spin=SPIN_RING_WAITS)
            accum_b2 = is_not_first_bmm2_epi
            for local_k in cutlass.range_constexpr(NUM_KPHASES_PV_PER_CHUNK):
                mma_ts_step(
                    bmm2_desc,
                    (tmem_raw.subview(LAYOUT.P0_OFF)),
                    desc_V,
                    (tmem_raw.subview(LAYOUT.O0_OFF)),
                    local_k,
                    accum_b2,
                    tmem_sf_a=tmem_SF_P,
                    tmem_sf_b=tmem_SF_V,
                )
                accum_b2 = cutlass.Boolean(True)
            bars.mb_bmm2_ready[0 * CFG.N_BMM2_CHUNKS + 1].wait(bmm2_ready_phase, spin=SPIN_RING_WAITS)
            for local_k in cutlass.range_constexpr(NUM_KPHASES_PV_PER_CHUNK):
                mma_ts_step(
                    bmm2_desc,
                    (tmem_raw.subview(LAYOUT.P0_OFF)),
                    desc_V,
                    (tmem_raw.subview(LAYOUT.O0_OFF)),
                    NUM_KPHASES_PV_PER_CHUNK + local_k,
                    cutlass.Boolean(True),
                    tmem_sf_a=tmem_SF_P,
                    tmem_sf_b=tmem_SF_V,
                )
            # Row-sum in MMA: an N=16 ones-BMM over the SAME quantized P TMEM
            # tile BMM2 just consumed (both 64-col chunks), accumulating the
            # softmax denominator into _SUM0_OFF.  Last kv tile.  Issued BEFORE
            # the mb_bmm2_done[0] commit so that commit (which fires only after
            # the MMA pipeline drains) also orders the row-sum for correction's
            # read -- no extra barrier.  Plain kind::f8f6f4 (see sum_desc).
            if cutlass.const_expr(sum_mma):
                mma_ts(sum_desc, (tmem_raw.subview(LAYOUT.P0_OFF)), desc_ones, (tmem_raw.subview(_SUM0_OFF)), accumulate=is_not_first_bmm2_epi)
            if nvvm.elect_sync():
                bars.mb_bmm2_done[0].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA)

            bars.mb_bmm2_ready[1 * CFG.N_BMM2_CHUNKS + 0].wait(bmm2_ready_phase, spin=SPIN_RING_WAITS)
            accum_b2 = is_not_first_bmm2_epi
            for local_k in cutlass.range_constexpr(NUM_KPHASES_PV_PER_CHUNK):
                mma_ts_step(
                    bmm2_desc,
                    (tmem_raw.subview(LAYOUT.P1_OFF)),
                    desc_V,
                    (tmem_raw.subview(LAYOUT.O1_OFF)),
                    local_k,
                    accum_b2,
                    tmem_sf_a=tmem_SF_P,
                    tmem_sf_b=tmem_SF_V,
                )
                accum_b2 = cutlass.Boolean(True)
            bars.mb_bmm2_ready[1 * CFG.N_BMM2_CHUNKS + 1].wait(bmm2_ready_phase, spin=SPIN_RING_WAITS)
            for local_k in cutlass.range_constexpr(NUM_KPHASES_PV_PER_CHUNK):
                mma_ts_step(
                    bmm2_desc,
                    (tmem_raw.subview(LAYOUT.P1_OFF)),
                    desc_V,
                    (tmem_raw.subview(LAYOUT.O1_OFF)),
                    NUM_KPHASES_PV_PER_CHUNK + local_k,
                    cutlass.Boolean(True),
                    tmem_sf_a=tmem_SF_P,
                    tmem_sf_b=tmem_SF_V,
                )
            # Row-sum in MMA: an N=16 ones-BMM over the SAME quantized P TMEM
            # tile BMM2 just consumed (both 64-col chunks), accumulating the
            # softmax denominator into _SUM1_OFF.  Last kv tile.  Issued BEFORE
            # the mb_bmm2_done[1] commit so that commit (which fires only after
            # the MMA pipeline drains) also orders the row-sum for correction's
            # read -- no extra barrier.  Plain kind::f8f6f4 (see sum_desc).
            if cutlass.const_expr(sum_mma):
                mma_ts(sum_desc, (tmem_raw.subview(LAYOUT.P1_OFF)), desc_ones, (tmem_raw.subview(_SUM1_OFF)), accumulate=is_not_first_bmm2_epi)
            if nvvm.elect_sync():
                bars.mb_bmm2_done[1].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA)
                bars.mb_v_empty[kv_state.idx].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA)

            bmm2_ready_phase = bmm2_ready_phase ^ 1
            kv_state = advance(kv_state, CFG.STAGES_KV)

        # One correction-epilogue arrive per tile per sub-tile — flip once per tile.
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
            )
            is_valid_tile = nxt_v & cutlass.Int32(1)
            if cutlass.const_expr(CFG.MASK_FLAGS == 0):
                kv_left, kv_right = _nomask_range_split(seqlen_kv, split_idx)
            else:
                eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
                eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
                bounds_next = _bounds_for_tile_split(
                    q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx, split_idx, CFG.QH_PER_KH
                )
                kv_left = bounds_next.left
                kv_right = bounds_next.right
        sched_state = advance(sched_state, CFG.SCHEDULER_STAGES)

    # P6/P15 drain: mb_stats_read is a cross-CTA arrive on the leader, and the
    # LAST tile's arrives are still in flight when this warp leaves the
    # persistent loop -- nothing downstream waits them, so they would land on a
    # CTA that may already have torn its SMEM down.  stats_read_phase is flipped
    # at the END of every tile body, so after the loop it holds the phase the
    # NEXT tile's prologue would have waited, i.e. exactly the phase the LAST
    # tile's correction arrives complete.  Leader only: the quiet (non-leader)
    # MMA arm never waits this ring.
    if cutlass.const_expr(not _PSLOT):
        for _qs in cutlass.range_constexpr(CFG.TILES_Q):
            bars.mb_stats_read[_qs].wait(stats_read_phase)

    bars.mb_tmem_dealloc.wait(cutlass.Int32(0))
    tmem_dealloc(tmem_ptr_i32, LAYOUT.TOTAL_COLS, CTA_GROUP_KIND)


@cute.jit
def _softmax_kv_body(
    apply_mask: bool,
    sub_tile_id: int,
    has_lse: cutlass.Constexpr[bool],
    kv_loop,
    tmem_ptr_i32,
    bars,
    q_abs,
    eff_seqlen_kv,
    seqlen_q,
    scale_log2,
    total_max,
    total_sum,
    bmm1_phase,
    stat_empty_phase,
    leader_cta_id,
    tid_in_wg=None,
    p_free_phase=None,
    sStats_raw=None,
):
    """Per-iter softmax body — returns (total_max, total_sum, bmm1_phase, stat_empty_phase).

    ``has_lse`` (stats requested) re-enables the fp32 register row-sum of the
    unquantized P into ``total_sum`` -- the exact denominator of the PUBLISHED
    LSE; O is normalized by the row-sum-in-MMA in both specializations.

    Compile-time apply_mask picks fast HW max (tcgen05.ld.red.f32.max)
    vs slow path (load → apply_mask_chunk → software row_max).  The HW
    max can't observe NEG_INF written after load, so the kv-loop is
    split into LEFT/unmasked/RIGHT segments to keep the fast path on
    every interior iter.
    """
    tmem_S_off = LAYOUT.S0_OFF if sub_tile_id == 0 else LAYOUT.S1_OFF
    tmem_P_off = LAYOUT.P0_OFF if sub_tile_id == 0 else LAYOUT.P1_OFF
    stats_off = LAYOUT.STATS_OFF + sub_tile_id * LAYOUT.STATS_STRIDE
    CHUNK = 64
    P_COLS_PER_CHUNK = CHUNK // 4
    NEG_INF = cutlass.Float32(-3.4028235e38)
    RESCALE_THRESHOLD = cutlass.Float32(CFG.RESCALE_THRESHOLD)

    bars.mb_bmm1_done[sub_tile_id].wait(bmm1_phase, spin=SPIN_RING_WAITS)
    bmm1_phase = bmm1_phase ^ 1

    # Hoist TMEM address math to a single base load per kv-iter.
    tmem_base = tmem_ptr_i32.load()
    s_addr_a = tmem_base + cutlass.Int32(tmem_S_off + 0)
    s_addr_b = tmem_base + cutlass.Int32(tmem_S_off + CHUNK)
    p_addr_a = tmem_base + cutlass.Int32(tmem_P_off + 0)
    p_addr_b = tmem_base + cutlass.Int32(tmem_P_off + P_COLS_PER_CHUNK)
    stats_addr = tmem_base + cutlass.Int32(stats_off)

    # Pre-declare reg_S_*/max_* — without it MLIR cf.if NameErrors the tracer post-branch.
    reg_S_a = cutlass.Vector.from_elements(
        tuple(cutlass.Float32(0.0) for _ in range(CHUNK)),
        cutlass.Float32,
    )
    reg_S_b = reg_S_a
    max_a = cutlass.Float32(0.0)
    max_b = cutlass.Float32(0.0)

    if apply_mask:
        # Masked slow path — load, mask, software row-max.
        reg_S_a = nvvm.tcgen05_ld(
            "32x32b",
            nvvm.make_tmem_ptr(s_addr_a, cutlass.Float32),
            num=CHUNK,
        )
        reg_S_b = nvvm.tcgen05_ld(
            "32x32b",
            nvvm.make_tmem_ptr(s_addr_b, cutlass.Float32),
            num=CHUNK,
        )
        # No tcgen05_wait(LOAD) — reg consumers chain through deps; no downstream mbar arrive depends on it.

        kv_col_base_a = kv_loop * cutlass.Int32(CFG.TILE_N)
        kv_col_base_b = kv_col_base_a + cutlass.Int32(CHUNK)
        # Bottom-right causal: runtime SKV-SQ diagonal offset (folds out when
        # CFG.BOTTOM_RIGHT is 0 — top-left masking is unchanged).
        causal_diag = eff_seqlen_kv - seqlen_q if cutlass.const_expr(CFG.BOTTOM_RIGHT) else None
        reg_S_a = apply_mask_chunk(
            reg_S_a,
            q_abs,
            kv_col_base_a,
            eff_seqlen_kv,
            CFG.WINDOW_LEFT,
            CFG.MASK_FLAGS,
            N=CHUNK,
            bottom_right=CFG.BOTTOM_RIGHT,
            causal_diag=causal_diag,
            window_right=CFG.WINDOW_RIGHT,
        )
        reg_S_b = apply_mask_chunk(
            reg_S_b,
            q_abs,
            kv_col_base_b,
            eff_seqlen_kv,
            CFG.WINDOW_LEFT,
            CFG.MASK_FLAGS,
            N=CHUNK,
            bottom_right=CFG.BOTTOM_RIGHT,
            causal_diag=causal_diag,
            window_right=CFG.WINDOW_RIGHT,
        )

        max_a = row_max_reduction_64(reg_S_a)
        max_b = row_max_reduction_64(reg_S_b)
    else:
        # Fast path — fused HW row-max (tcgen05.ld.red.f32.max).
        res_a = tmem_load_max_reduction_x64(s_addr_a)
        res_b = tmem_load_max_reduction_x64(s_addr_b)

        reg_S_a = cutlass.Vector.from_elements(
            tuple(res_a[:CHUNK]),
            cutlass.Int32,
        ).bitcast(cutlass.Float32)
        reg_S_b = cutlass.Vector.from_elements(
            tuple(res_b[:CHUNK]),
            cutlass.Int32,
        ).bitcast(cutlass.Float32)

        max_a_vec = cutlass.Vector.from_elements(
            (res_a[CHUNK],),
            cutlass.Int32,
        ).bitcast(cutlass.Float32)
        max_b_vec = cutlass.Vector.from_elements(
            (res_b[CHUNK],),
            cutlass.Int32,
        ).bitcast(cutlass.Float32)
        max_a = max_a_vec[0]
        max_b = max_b_vec[0]

    # The tile's RAW row max -- exactly NEG_INF (the finite mask sentinel) iff every column of this tile is masked;
    # running_max_step_finite_sentinel keys its dead-tile select on it.
    raw_max = cute.math.max(max_a, max_b)
    if cutlass.const_expr(SCALE_PREFOLDED):
        # Raw-domain max (Q carries attn_scale * log2 e).
        current_max = raw_max
    else:
        # The scaled max of a fully-masked tile is clamped to the finite sentinel (== NEG_INF): at |attn_scale * log2 e| >= 1
        # the product overflows to -inf.  The dead-tile select below keys on raw_max, not on this value; the clamp predates it
        # and is kept as is, so the dense (MASK_NONE) cubin stays byte-identical.
        current_max = cute.math.max(raw_max * scale_log2, NEG_INF)

    if sub_tile_id == 1:
        nvvm.barrier_cta_sync(barrier_id=8, thread_count=256)

    # Online softmax with the RESCALE_THRESHOLD skip: the running max, alpha and the exp2 shift of this tile.  A tile that
    # is fully masked AHEAD of the row's first live key is selected out of the state (total_max stays NEG_INF, alpha = 1,
    # shift 0 -> P = 0 on every column): the finite mask sentinel never becomes the running max (scaled by scale_log2 > 1
    # it overflowed to -inf and the shift read -inf - (-inf) = NaN into P; below that and under the pre-folded scale every masked
    # column published P = 1, mass that only alpha = 0 at the next live tile wiped -- a multiply by zero).  Folded out
    # of the MASK_NONE build; a row with no live key at all still ends its loop at (NEG_INF, 0) and is published by the
    # epilogue's _kv_empty select.
    total_max, alpha, new_total_max = running_max_step_finite_sentinel(
        raw_max, current_max, total_max, NEG_INF, RESCALE_THRESHOLD, masked=CFG.MASK_FLAGS != MASK_NONE
    )
    new_total_max = _p_cast_offset(new_total_max)

    if cutlass.const_expr(_PSLOT):
        Pointer(sStats_raw.subview((cutlass.Int32(sub_tile_id * CFG.TILE_M) + tid_in_wg) * cutlass.Int32(2)).data_ptr(), dtype=cutlass.Float32).store(
            alpha, alignment=4
        )
    else:
        alpha_vec = cutlass.Vector.from_elements((alpha,), cutlass.Float32)
        nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(stats_addr, cutlass.Float32), alpha_vec)
        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
    bars.mb_stat_full[sub_tile_id].arrive()
    if cutlass.const_expr(_PSLOT and not _P_ALIAS):
        bars.mb_bmm2_done[1 - sub_tile_id].wait(p_free_phase, spin=SPIN_RING_WAITS)
        p_free_phase = p_free_phase ^ 1

    # No register row-sum on either chunk: the denominator accumulates in the
    # row-sum TMEM columns via the ones-MMA, which reads the SAME quantized P
    # the BMM2 pipe reads.  Dropping the two 64-wide reduction trees is the
    # point of this port -- their long dependent add chain sat between the exp
    # burst and the alpha / P publishes on the critical path.
    if cutlass.const_expr(_FUSED_SHIFT_CVT and not has_lse):
        # Fused arm (stats-less): the RAW scores go straight into FHADD2 -- shift and f32->f16 in one
        # instruction per pair -- then MUFU EX2.F16x2 and the f16x2 -> FP8 pack.  No shifted f32 copy exists.
        if cutlass.const_expr(_PSLOT):
            p_words_a, p_sum_a = _softmax_f16.fused_shift_f16_exp_chunk_f16sum(reg_S_a, new_total_max, _FP8_TAG_P, CHUNK)
        else:
            p_words_a = _softmax_f16.fused_shift_f16_exp_chunk(reg_S_a, new_total_max, _FP8_TAG_P, CHUNK)
        nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(p_addr_a, cutlass.Int32), p_words_a)
        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
        bars.mb_bmm2_ready[sub_tile_id * CFG.N_BMM2_CHUNKS + 0].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)

        if cutlass.const_expr(_PSLOT):
            p_words_b, p_sum_b = _softmax_f16.fused_shift_f16_exp_chunk_f16sum(reg_S_b, new_total_max, _FP8_TAG_P, CHUNK)
        else:
            p_words_b = _softmax_f16.fused_shift_f16_exp_chunk(reg_S_b, new_total_max, _FP8_TAG_P, CHUNK)
        nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(p_addr_b, cutlass.Int32), p_words_b)
        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
        bars.mb_bmm2_ready[sub_tile_id * CFG.N_BMM2_CHUNKS + 1].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)
    else:
        if cutlass.const_expr(SCALE_PREFOLDED):
            reg_S_a = reg_S_a - new_total_max
            reg_S_b = reg_S_b - new_total_max
        else:
            reg_S_a = reg_S_a * scale_log2 - new_total_max
            reg_S_b = reg_S_b * scale_log2 - new_total_max
        if cutlass.const_expr(SOFTMAX_F16):
            if cutlass.const_expr(has_lse):
                p_words_a, p_sum_a = _softmax_f16.f16_exp_chunk_sum(reg_S_a, _FP8_TAG_P, CHUNK)
            else:
                if cutlass.const_expr(_PSLOT):
                    p_words_a, p_sum_a = _softmax_f16.f16_exp_chunk_f16sum(reg_S_a, _FP8_TAG_P, CHUNK)
                else:
                    p_words_a = _softmax_f16.f16_exp_chunk(reg_S_a, _FP8_TAG_P, CHUNK)
            nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(p_addr_a, cutlass.Int32), p_words_a)
        else:
            reg_P_a = cute.math.exp2(reg_S_a, fastmath=True)
            p_a_fp16 = reg_P_a.to(STORAGE_DTYPE)
            nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(p_addr_a, cutlass.Float32), p_a_fp16)
        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
        bars.mb_bmm2_ready[sub_tile_id * CFG.N_BMM2_CHUNKS + 0].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)

        if cutlass.const_expr(SOFTMAX_F16):
            if cutlass.const_expr(has_lse):
                p_words_b, p_sum_b = _softmax_f16.f16_exp_chunk_sum(reg_S_b, _FP8_TAG_P, CHUNK)
            else:
                if cutlass.const_expr(_PSLOT):
                    p_words_b, p_sum_b = _softmax_f16.f16_exp_chunk_f16sum(reg_S_b, _FP8_TAG_P, CHUNK)
                else:
                    p_words_b = _softmax_f16.f16_exp_chunk(reg_S_b, _FP8_TAG_P, CHUNK)
            nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(p_addr_b, cutlass.Int32), p_words_b)
        else:
            reg_P_b = cute.math.exp2(reg_S_b, fastmath=True)
            p_b_fp16 = reg_P_b.to(STORAGE_DTYPE)
            nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(p_addr_b, cutlass.Float32), p_b_fp16)
        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
        bars.mb_bmm2_ready[sub_tile_id * CFG.N_BMM2_CHUNKS + 1].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)

    if sub_tile_id == 0:
        nvvm.barrier_cta_sync(barrier_id=8, thread_count=256)

    bars.mb_stat_empty[sub_tile_id].wait(stat_empty_phase, spin=SPIN_RING_WAITS)
    stat_empty_phase = stat_empty_phase ^ 1

    if cutlass.const_expr(has_lse or _PSLOT):
        # Stats requested: the PUBLISHED LSE needs the EXACT fp32 denominator, so the
        # register-file row-sum of the UNQUANTIZED P comes back for this specialization
        # only.  The ones-MMA row-sum over the quantized P still normalizes O -- summing
        # the QUANTIZED P is right for O's numerator but off by up to ~1e-2 in the LSE
        # (3 mantissa bits; rms 3e-3, no P scale fixes it), and cuDNN's fp8 backward
        # recomputes P = exp(S - LSE) from the published stats: test_mhas_v2
        # fp8_bwd_ragged test31 (Rubin CI) lost one dK row to an fp8 dS rounding flip.
        # Placed AFTER both P publishes so the reduction never delays them; the
        # stats-less (inference) specialization traces none of this.
        if cutlass.const_expr(SOFTMAX_F16):
            new_p_sum_pair = p_sum_a + p_sum_b
        else:
            new_p_sum_pair = row_reduction_pair_64(reg_P_a) + row_reduction_pair_64(reg_P_b)
        alpha_pair = cutlass.Vector.from_elements((alpha, alpha), cutlass.Float32)
        total_sum = total_sum * alpha_pair + new_p_sum_pair
    # Without stats total_sum passes through as the zero vector the caller seeded:
    # the O denominator lives in TMEM and the sum word of the final stats publish is
    # dead.  Kept in the signature so the loop shape and the four call sites are unchanged.
    return total_max, total_sum, bmm1_phase, stat_empty_phase, p_free_phase


@cute.jit
def _softmax_warp_group(
    sub_tile_id: int,
    has_lse: cutlass.Constexpr[bool],
    seqlen_q,
    seqlen_kv,
    scale_log2: cutlass.Float32,
    tmem_ptr_i32,
    sQ,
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
    sStats_raw=None,
):
    """Softmax warp group — online softmax + α publish (LSE write owned by correction)."""
    # Wait on MMA's TMEM-publish named barrier BEFORE tmem_ptr_i32.load() — else stale base pointer.
    nvvm.barrier_cta_sync(barrier_id=1, thread_count=32 * (CFG.SOFTMAX_WARPGROUPS * CFG.SOFTMAX_WG_WARPS + 1))

    tmem_S_off = LAYOUT.S0_OFF if sub_tile_id == 0 else LAYOUT.S1_OFF
    tmem_P_off = LAYOUT.P0_OFF if sub_tile_id == 0 else LAYOUT.P1_OFF

    NEG_INF = cutlass.Float32(-3.4028235e38)

    CHUNK = 64
    P_COLS_PER_CHUNK = CHUNK // 4
    stats_off = LAYOUT.STATS_OFF + sub_tile_id * LAYOUT.STATS_STRIDE

    bmm1_phase = cutlass.Int32(0)
    stat_empty_phase = cutlass.Int32(1)  # bootstrap pre-armed at phase 1 so first wait passes immediately
    epilogue_state = cutlass.Int32(1)  # bootstrap pre-armed at phase 1 so first wait passes immediately

    # total_sum kept as Vector[Float32,2] so per-iter update lowers to packed FMUL2 + FADD2.
    total_max = NEG_INF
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
    )
    is_valid_tile = cutlass.Int32(1)
    sched_state = PipelineState.start()

    eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
    eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
    bounds = _bounds_for_tile_split(q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx, split_idx, CFG.QH_PER_KH)

    softmax_wg_base_const = CFG.SOFTMAX_WG0_BASE if sub_tile_id == 0 else CFG.SOFTMAX_WG1_BASE
    tid_in_wg = cute.arch.thread_idx()[0] - cutlass.Int32(softmax_wg_base_const * 32)
    p_free_phase = cutlass.Int32(1 if sub_tile_id == 0 else 0)

    while is_valid_tile > cutlass.Int32(0):
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE)

        # Each softmax wg waits its own O slot; without this softmax races ahead while TMA-STG drains prior tile.
        # Each softmax warpgroup waits ITS OWN O slot.  Slot 0's producer chain (MMA bmm2_done[0] -> correction qs=0 epilogue ->
        # o_full[0] -> TMA-STG -> o_empty[0]) never passes through warpgroup 1, so TMA-STG could complete a SECOND phase of slot 0
        # before warpgroup 1 performed this parity wait -- shortest on an EMPTY (q-tile, split) unit -- and the wait aliased: warpgroup 1
        # never published that tile's stats and the correction (stat_full[1]) and TMA-STG (o_full[1]) deadlocked (GitHub #1532, #1525).
        # Slot sub_tile_id's chain runs through this warpgroup's own stats publish, so its producer is bounded to one phase ahead.
        bars.mb_o_empty[sub_tile_id].wait(epilogue_state, spin=SPIN_RING_WAITS)
        epilogue_state = epilogue_state ^ cutlass.Int32(1)

        total_max = NEG_INF
        total_sum = cutlass.Vector.from_elements(
            (cutlass.Float32(0.0), cutlass.Float32(0.0)),
            cutlass.Float32,
        )
        q_row_coord = q_super_idx * cutlass.Int32(CFG.TILES_Q * CFG.TILE_M)
        q_abs = q_row_coord + cutlass.Int32(sub_tile_id * CFG.TILE_M) + tid_in_wg
        # Bootstrap stat_empty wait lifts the wait out of per-iter critical path.
        bars.mb_stat_empty[sub_tile_id].wait(stat_empty_phase, spin=SPIN_RING_WAITS)
        stat_empty_phase = stat_empty_phase ^ 1
        # 3-segment kv loop: LEFT-masked / unmasked (fast HW max) / RIGHT-masked.
        # MASK_NONE: bounds collapse so masked sub-loops fold out at trace time.
        if cutlass.const_expr(CFG.MASK_FLAGS == MASK_NONE):
            for kv_loop in cutlass.range(bounds.left, bounds.right, 1, unroll=1):
                total_max, total_sum, bmm1_phase, stat_empty_phase, p_free_phase = _softmax_kv_body(
                    False,
                    sub_tile_id,
                    has_lse,
                    kv_loop,
                    tmem_ptr_i32,
                    bars,
                    q_abs,
                    eff_seqlen_kv,
                    eff_seqlen_q,
                    scale_log2,
                    total_max,
                    total_sum,
                    bmm1_phase,
                    stat_empty_phase,
                    leader_cta_id,
                    tid_in_wg,
                    p_free_phase,
                    sStats_raw,
                )
        else:
            for kv_loop in cutlass.range(bounds.left, bounds.unmasked_lo, 1, unroll=1):
                total_max, total_sum, bmm1_phase, stat_empty_phase, p_free_phase = _softmax_kv_body(
                    True,
                    sub_tile_id,
                    has_lse,
                    kv_loop,
                    tmem_ptr_i32,
                    bars,
                    q_abs,
                    eff_seqlen_kv,
                    eff_seqlen_q,
                    scale_log2,
                    total_max,
                    total_sum,
                    bmm1_phase,
                    stat_empty_phase,
                    leader_cta_id,
                    tid_in_wg,
                    p_free_phase,
                    sStats_raw,
                )
            for kv_loop in cutlass.range(bounds.unmasked_lo, bounds.unmasked_hi, 1, unroll=1):
                total_max, total_sum, bmm1_phase, stat_empty_phase, p_free_phase = _softmax_kv_body(
                    False,
                    sub_tile_id,
                    has_lse,
                    kv_loop,
                    tmem_ptr_i32,
                    bars,
                    q_abs,
                    eff_seqlen_kv,
                    eff_seqlen_q,
                    scale_log2,
                    total_max,
                    total_sum,
                    bmm1_phase,
                    stat_empty_phase,
                    leader_cta_id,
                    tid_in_wg,
                    p_free_phase,
                    sStats_raw,
                )
            for kv_loop in cutlass.range(bounds.unmasked_hi, bounds.right, 1, unroll=1):
                total_max, total_sum, bmm1_phase, stat_empty_phase, p_free_phase = _softmax_kv_body(
                    True,
                    sub_tile_id,
                    has_lse,
                    kv_loop,
                    tmem_ptr_i32,
                    bars,
                    q_abs,
                    eff_seqlen_kv,
                    eff_seqlen_q,
                    scale_log2,
                    total_max,
                    total_sum,
                    bmm1_phase,
                    stat_empty_phase,
                    leader_cta_id,
                    tid_in_wg,
                    p_free_phase,
                    sStats_raw,
                )

        # Per-tile balance: softmax 1 bootstrap + n_kv end-of-body waits = n_kv+1 = corr fires.
        # total_sum is the exact fp32 row-sum when stats are requested (has_lse) and
        # the untouched zero vector otherwise -- O's denominator is in the row-sum
        # TMEM columns either way; word 1 feeds the LSE only.
        if cutlass.const_expr(_PSLOT and not _P_ALIAS and MAY_BE_EMPTY):
            if bounds.right <= bounds.left:
                p_free_phase = p_free_phase ^ 1
        total_sum_scalar = total_sum[0] + total_sum[1]

        stats_vec_epi = cutlass.Vector.from_elements((_p_cast_offset(total_max), total_sum_scalar), cutlass.Float32)
        if cutlass.const_expr(_PSLOT):
            Pointer(sStats_raw.subview((cutlass.Int32(sub_tile_id * CFG.TILE_M) + tid_in_wg) * cutlass.Int32(2)).data_ptr(), dtype=cutlass.Float32).store(
                stats_vec_epi, alignment=8
            )
        else:
            stats_addr_epi = tmem_ptr_i32.load() + cutlass.Int32(stats_off)
            nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(stats_addr_epi, cutlass.Float32), stats_vec_epi)
            nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
        bars.mb_stat_full[sub_tile_id].arrive()

        # make_warp_uniform on scheduler loads keeps payload in uniform regs across back-edge (no STL spill).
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
        )
        is_valid_tile = nxt_v & cutlass.Int32(1)
        sched_state = advance(sched_state, CFG.SCHEDULER_STAGES)
        eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
        eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
        bounds = _bounds_for_tile_split(q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx, split_idx, CFG.QH_PER_KH)


@cute.jit
def _correction_warp_group(
    seqlen_q,
    seqlen_kv,
    sO,
    tmem_ptr_i32,
    tidx,
    bars,
    sched,
    lse_tensor: Optional[cute.Tensor],
    amax_o_tensor: Optional[cute.Tensor],
    o_partial_f32: Optional[cute.Tensor],
    sinks_tensor: cute.Tensor,
    seq_kv_lens_tensor,
    seq_q_lens_addr,
    n_q_supers,
    n_qh,
    n_batch,
    leader_cta_id,
    cta_in_pair,
    cta_id_x,
    qh_per_kh,
    o_scale_fused=None,
    sf_o_tensor=None,
    sfo_plane_stride=0,
    sfo_row_off_b=0,
    sfo_col_off_h=0,
    sfo_cols=0,
    sStats_raw=None,
):
    """Correction warp group — α-rescale O + epilogue cast/store + LSE.

    P14 catch-up flip on bmm2_done_phase at end of tile is REQUIRED for
    multi-wave at n_kv=1.
    """
    # Wait on MMA's TMEM-publish named barrier BEFORE tmem_ptr_i32.load() — else stale base pointer.
    nvvm.barrier_cta_sync(barrier_id=2, thread_count=32 * (CFG.CORRECTION_WARPS + 1))

    tid_raw = cute.arch.thread_idx()[0]
    tid_in_wg = tid_raw - cutlass.Int32(CFG.CORR_WARP_BASE * 32)

    # O_CHUNK=16 keeps live range short enough to avoid spilling (O_CHUNK=32 spilled correction regs).
    O_CHUNK = 16
    N_CHUNKS_O = CFG.TILE_O // O_CHUNK
    # The per-kv alpha-rescale must ALSO cover the 16 row-sum columns that sit
    # right after O: the running denominator rescales by exactly the same alpha
    # as the running O, and the two are contiguous in TMEM precisely so one loop
    # does both.  The epilogue store loops keep the real TILE_O width.
    N_CHUNKS_O_RESCALE = (CFG.TILE_O + (0 if lse_tensor is not None else _SIGMA_COLS)) // O_CHUNK
    # D_BLOCK_SIZE must use O_SWZ_B not V_SWZ_B — gptoss cga2 V drops to Swz64B while O stays Swz128B.
    # Sized in BPE_O so it stays consistent with the BPE_O-derived O_SWZ_BYTES (BF16/FP16 O).
    TMA_O_ITERS = O_ROW_BYTES // CFG.O_SWZ_BYTES
    D_BLOCK_SIZE = CFG.TILE_O // TMA_O_ITERS
    TMA_O_GRANU_ELEMS = CFG.TILE_M * D_BLOCK_SIZE

    stat_full_phase = cutlass.Int32(0)
    bmm2_done_phase = cutlass.Int32(0)
    o_empty_phase = cutlass.Int32(1)  # bootstrap pre-armed at phase 1 so first wait passes immediately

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
    )
    is_valid_tile = cutlass.Int32(1)
    sched_state = PipelineState.start()

    eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
    eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
    bounds = _bounds_for_tile_split(q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx, split_idx, CFG.QH_PER_KH)

    while is_valid_tile > cutlass.Int32(0):
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE)
        # Iter-0 skip — MMA's iter-0 BMM2 uses init_d=False to overwrite O, no α-rescale needed.
        if bounds.right > bounds.left:
            for qs in cutlass.range_constexpr(CFG.TILES_Q):
                bars.mb_bmm2_ready[qs * CFG.N_BMM2_CHUNKS + 0].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)
            for qs in cutlass.range_constexpr(CFG.TILES_Q):
                bars.mb_stat_full[qs].wait(stat_full_phase, spin=SPIN_RING_WAITS)
                bars.mb_stat_empty[qs].arrive()
            stat_full_phase = stat_full_phase ^ 1
        else:
            bars.mb_empty_mainloop.arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)

        for kv_loop in cutlass.range(bounds.left + cutlass.Int32(1), bounds.right, 1, unroll=1):
            tmem_base_iter = tmem_ptr_i32.load()
            for qs in cutlass.range_constexpr(CFG.TILES_Q):
                stats_off = LAYOUT.STATS_OFF + qs * LAYOUT.STATS_STRIDE
                tmem_O_off = LAYOUT.O0_OFF if qs == 0 else LAYOUT.O1_OFF

                bars.mb_stat_full[qs].wait(stat_full_phase, spin=SPIN_RING_WAITS)

                if cutlass.const_expr(_PSLOT):
                    alpha = cutlass.Float32(
                        Pointer(sStats_raw.subview((cutlass.Int32(qs * CFG.TILE_M) + tid_in_wg) * cutlass.Int32(2)).data_ptr(), dtype=cutlass.Float32).load(
                            alignment=4
                        )
                    )
                else:
                    stats_addr = tmem_base_iter + cutlass.Int32(stats_off)
                    stats_vec = nvvm.tcgen05_ld(
                        "32x32b",
                        nvvm.make_tmem_ptr(stats_addr, cutlass.Float32),
                        num=2,
                    )
                    nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
                    alpha = stats_vec[0]

                # all_alpha_one ballot skips α-rescale once softmax stops bumping total_max.
                alpha_is_one = alpha == cutlass.Float32(1.0)
                all_alpha_one = vote_sync(0xFFFFFFFF, alpha_is_one, VoteSync.ALL)

                bars.mb_stat_empty[qs].arrive()

                bars.mb_bmm2_done[qs].wait(bmm2_done_phase, spin=SPIN_RING_WAITS)

                # vec_scale_pair emits mul_packed_f32x2; without it the DSL lowers to scalar FMUL inside this runtime-if.
                # N_CHUNKS_O_RESCALE (not N_CHUNKS_O): the span covers O AND the
                # 16 row-sum columns behind it.
                if ~all_alpha_one:
                    for chunk_idx in cutlass.range_constexpr(N_CHUNKS_O_RESCALE):
                        o_addr = tmem_base_iter + cutlass.Int32(tmem_O_off + chunk_idx * O_CHUNK)
                        o_chunk = nvvm.tcgen05_ld(
                            "32x32b",
                            nvvm.make_tmem_ptr(o_addr, cutlass.Float32),
                            num=O_CHUNK,
                        )
                        o_scaled = vec_scale_pair(o_chunk, alpha, O_CHUNK)
                        nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(o_addr, cutlass.Float32), o_scaled)
                nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)

                bars.mb_bmm2_ready[qs * CFG.N_BMM2_CHUNKS + 0].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)

            stat_full_phase = stat_full_phase ^ 1
            bmm2_done_phase = bmm2_done_phase ^ 1

        tmem_base_epi = tmem_ptr_i32.load()
        for qs in cutlass.range_constexpr(CFG.TILES_Q):
            stats_off = LAYOUT.STATS_OFF + qs * LAYOUT.STATS_STRIDE
            tmem_O_off = LAYOUT.O0_OFF if qs == 0 else LAYOUT.O1_OFF

            bars.mb_bmm2_done[qs].wait(bmm2_done_phase, spin=SPIN_RING_WAITS)

            bars.mb_stat_full[qs].wait(stat_full_phase, spin=SPIN_RING_WAITS)

            if cutlass.const_expr(_PSLOT):
                _st_ptr = Pointer(sStats_raw.subview((cutlass.Int32(qs * CFG.TILE_M) + tid_in_wg) * cutlass.Int32(2)).data_ptr(), dtype=cutlass.Float32)
                _st_ptr1 = Pointer(
                    sStats_raw.subview((cutlass.Int32(qs * CFG.TILE_M) + tid_in_wg) * cutlass.Int32(2) + cutlass.Int32(1)).data_ptr(), dtype=cutlass.Float32
                )
                stats_vec = cutlass.Vector.from_elements(
                    (cutlass.Float32(_st_ptr.load(alignment=4)), cutlass.Float32(_st_ptr1.load(alignment=4))), cutlass.Float32
                )
            else:
                stats_addr = tmem_base_epi + cutlass.Int32(stats_off)
                stats_vec = nvvm.tcgen05_ld(
                    "32x32b",
                    nvvm.make_tmem_ptr(stats_addr, cutlass.Float32),
                    num=2,
                )
                nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
            total_max_scaled = stats_vec[0]

            # --- the denominator comes from the row-sum column, not stats word 1 ---
            # It sums the SAME quantized P that BMM2 consumed, rescaled by the
            # same alpha pass as O, so O/total_sum is self-consistent.
            # mb_bmm2_done above already ordered the last ones-MMA.
            #
            # Empty-kv tiles never ran a BMM2, so the row-sum columns hold the
            # PREVIOUS persistent tile's residue -- possibly a NaN bit pattern.
            # SELECT the zero, never multiply by zero (sdpa-invariants.md S2);
            # the existing _kv_empty guards on lse_val / O below then stay valid
            # because the denominator is forced to 0 on that path.
            _kv_empty = bounds.right <= bounds.left
            if cutlass.const_expr(lse_tensor is not None or _PSLOT):
                _sum_word = stats_vec[1]
            else:
                _sum_vec = nvvm.tcgen05_ld(
                    "32x32b",
                    nvvm.make_tmem_ptr(tmem_base_epi + cutlass.Int32(tmem_O_off + CFG.TILE_O), cutlass.Float32),
                    num=1,
                )
                nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
                _sum_word = _sum_vec[0]
            total_sum = cutlass.Float32(
                arith.select(
                    _kv_empty.ir_value(),
                    cutlass.Float32(0.0).ir_value(),
                    _sum_word.ir_value(),
                )
            )
            total_sum_lse = total_sum

            bars.mb_stat_empty[qs].arrive()
            # Release the MMA warp's NEXT-tile prologue BMM1 into this S_acc
            # slot: the final stats ride the slot HEAD and are now safely in
            # registers (the tcgen05_wait LOAD above).  Cross-CTA arrive on the
            # leader under cga2 -- the collective BMM1 writes both peers' TMEM.
            # LEADER producer: all CFG.CORR_LANES correction lanes of each CTA
            # arrive, no pred= (MBarrier.arrive raises on pred for LEADER).
            if cutlass.const_expr(not _PSLOT):
                bars.mb_stats_read[qs].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)

            # Pre-declare inv_sum/lse_val — without it MLIR cf.if NameErrors the tracer post-branch.
            inv_sum = cutlass.Float32(0.0)
            lse_val = cutlass.Float32(0.0)
            LN2 = cutlass.Float32(0.6931471805599453)
            total_max_nat = total_max_scaled * LN2
            if cutlass.const_expr(CFG.HAS_SINK):
                sinks_arr = cutlass.make_array_view(sinks_tensor)
                sink_logit = sinks_arr[head_idx]
                new_max = cute.math.max(total_max_nat, sink_logit)
                scale = cute.math.exp(total_max_nat - new_max, fastmath=True)
                new_sum = total_sum * scale + cute.math.exp(sink_logit - new_max, fastmath=True)
                new_sum_lse = total_sum_lse * scale + cute.math.exp(sink_logit - new_max, fastmath=True)
                lse_val = new_max + cute.math.log(new_sum_lse, fastmath=True)
                inv_sum = (scale * o_scale_fused) / new_sum
            else:
                lse_val = total_max_nat + cute.math.log(total_sum_lse, fastmath=True)
                # Safe inverse: avoid div by 0 (rows fully masked).
                inv_sum = o_scale_fused / cute.math.max(total_sum, cutlass.Float32(1e-30))
            # --- empty KV range (fully-masked / zero-length KV for this tile) ---
            # Same guard as sm107/d256_mxfp8_single_q/kernel.py.  With bounds.right <=
            # bounds.left the kv loop ran ZERO iterations, so BMM2 never
            # overwrote the O accumulator (mma_ss overwrites only on its first
            # k-step) and TMEM still holds the PREVIOUS persistent tile's O --
            # residue, possibly a NaN bit pattern.
            #
            # The softmax warp still publishes (total_max = -inf, total_sum = 0)
            # for an empty range, so LSE is already right on both arms: no-sink
            # gives -inf + log(0) = -inf (this kernel puts NO 1e-30 floor on the
            # log -- if one is ever added, the select below must cover lse_val
            # too, or it leaks log(1e-30) = -69.08), and the sink arm folds to
            # exactly sink_logit.  inv_sum, however, is 1/max(0, 1e-30) = 1e30
            # (no sink) or 0 (sink), so O = residue * 1e30 -> +-inf/NaN, or
            # residue * 0 -> NaN.  Zero O with a SELECT, never a multiply -- and
            # BEFORE the amax fold below, or one dead row's NaN permanently
            # inflates the graph's Amax_O for every live row (atomicMax only grows).
            # OOB-row guard: under cga2 cluster Q rows can exceed seqlen_q (else write aliases next head's LSE slot).
            q_row_global = q_super_idx * cutlass.Int32(CFG.TILES_Q * CFG.TILE_M) + cutlass.Int32(qs * CFG.TILE_M) + tid_in_wg
            # (_kv_empty is hoisted above, where it also zeroes the row-sum denominator.)
            # A row with no live key inside a live tile -- bottom-right rows above the diagonal, a left band
            # past the last key, a zero KV length -- read off the mask geometry: these kernels mask with a
            # finite sentinel, so a keyless row's softmax sum is N, not 0, and cannot tell itself apart.
            if cutlass.const_expr(CFG.MASK_FLAGS != 0):
                _diag = (eff_seqlen_kv - eff_seqlen_q) if cutlass.const_expr(CFG.BOTTOM_RIGHT) else cutlass.Int32(0)
                _last_k = eff_seqlen_kv - cutlass.Int32(1)
                if cutlass.const_expr(CFG.MASK_FLAGS & MASK_CAUSAL):
                    _last_k = cute.math.min(_last_k, q_row_global + _diag + cutlass.Int32(CFG.WINDOW_RIGHT))
                _first_k = cutlass.Int32(0)
                if cutlass.const_expr(CFG.MASK_FLAGS & MASK_SWA):
                    _first_k = cute.math.max(_first_k, q_row_global + _diag - cutlass.Int32(CFG.WINDOW_LEFT))
                _kv_empty = _kv_empty | (_first_k > _last_k)
            if cutlass.const_expr(not CFG.HAS_SINK):
                # A sink leaves real mass and the branch above already yields
                # LSE = sink_logit there; without one an empty row is -inf.
                lse_val = cutlass.Float32(arith.select(_kv_empty.ir_value(), cutlass.Float32(float("-inf")).ir_value(), lse_val.ir_value()))
            else:
                # A keyless row with a sink holds the sink's mass alone: LSE = sink_logit. The finite mask
                # sentinel, scaled, can overflow to -inf and NaN the sink fold, so the value is selected, not
                # computed; O is zeroed by the same _kv_empty select below.
                lse_val = cutlass.Float32(arith.select(_kv_empty.ir_value(), cutlass.Float32(sink_logit).ir_value(), lse_val.ir_value()))
            if cutlass.const_expr(CFG.SEQ_Q_LENS_PRESENT):
                # Dense padded-Q trim: q rows >= seq_len_q[b] write O := 0 / LSE := -inf
                # (after the sink branch: a trimmed row is dead even with a sink); folded
                # into _kv_empty so the O cast's select zeroes the row, NaN residue or not.
                _sq_arr = cute.make_tensor(cute.make_ptr(cutlass.Int32, seq_q_lens_addr, cute.AddressSpace.gmem, assumed_align=4), cute.make_layout(1 << 24))
                row_trim = q_row_global >= cutlass.Int32(_sq_arr[cutlass.Int32(batch_idx)])
                lse_val = cutlass.Float32(arith.select(row_trim.ir_value(), cutlass.Float32(float("-inf")).ir_value(), lse_val.ir_value()))
                inv_sum = cutlass.Float32(arith.select(row_trim.ir_value(), cutlass.Float32(0.0).ir_value(), inv_sum.ir_value()))
                _kv_empty = _kv_empty | row_trim
            # Convert only the final Stats; -inf padding stays -inf.
            if cutlass.const_expr(CFG.STATS_LOG2 and SPLIT_KV == 1):
                lse_val = lse_val * cutlass.Float32(1.4426950408889634)
            # ONE row bound for BOTH the LSE write and the amax atomic below.
            # They must stay tied: amax is an atomicMax, which only GROWS, so a
            # single padded row folded in permanently inflates the graph's
            # Amax_O for the whole tensor and no per-row check ever shows it.
            # Dense-only today (compile() rejects THD on this kernel), but the
            # THD arm is written out so a future port cannot diverge the two.
            q_row_limit = seqlen_q
            if cutlass.const_expr(CFG.THD_VARLEN):
                # THD: q_row_global is sequence-local; LSE is packed [1,QH,T] →
                # index [0, head, cu_q[b] + local], bound by per-sequence Q len S_q_b.
                _cu = cutlass.make_array_view(seq_kv_lens_tensor)
                _cu_q_b = cutlass.Int32(_cu[n_batch + batch_idx])
                _s_q_b = cutlass.Int32(_cu[n_batch + batch_idx + cutlass.Int32(1)]) - _cu_q_b
                q_row_limit = _s_q_b
                if cutlass.const_expr(lse_tensor is not None):
                    if q_row_global < q_row_limit:
                        lse_arr = cutlass.make_array_view(lse_tensor)
                        lse_arr[cutlass.Int32(0), head_idx, _cu_q_b + q_row_global] = lse_val
            else:
                if cutlass.const_expr(lse_tensor is not None):
                    if q_row_global < q_row_limit:
                        lse_arr = cutlass.make_array_view(lse_tensor)
                        lse_arr[_partial_batch(batch_idx, split_idx, n_batch), head_idx, q_row_global] = lse_val

            sO_sub_base = sO[qs].base

            # amax_o over VALID rows of |o| (fp32, pre-cast).  atomicMax only
            # grows, so a padded row would permanently inflate the graph's
            # Amax_O -- gate it exactly like the LSE write above.
            if cutlass.const_expr(amax_o_tensor is not None):
                _amax_o_ptr = Pointer(amax_o_tensor.iterator.raw_ptr(), dtype=cutlass.Int32)
                _amax_o_local = opaque_f32_zero()  # not a constant: it feeds fmax_f32's inline_ptx

            if cutlass.const_expr(_FP32_PARTIALS):
                _store_fp32_partial_tile(
                    o_partial_f32,
                    tmem_base_epi,
                    tmem_O_off,
                    inv_sum,
                    _kv_empty,
                    q_row_global < q_row_limit,
                    _partial_batch(batch_idx, split_idx, n_batch),
                    q_row_global,
                    head_idx,
                    CFG.TILE_O,
                    O_CHUNK,
                )
                bars.mb_o_empty[qs].wait(o_empty_phase, spin=SPIN_RING_WAITS)
            elif cutlass.const_expr(CFG.O_BLOCK_SCALE > 0):
                # Block-scaled O (DTYPE_O 4 = E2M1 + E4M3 SF per 16 d, 5 = E4M3 +
                # UE8M0 SF per 32 d).  One lane owns a whole O row in 16-column
                # TMEM chunks, so a scale block's amax is thread-local.  Data
                # rides the byte-container SMEM/TMA store (E2M1 packed two per byte, 64 B
                # rows); the SF byte goes straight to gmem in the 128x4 atom:
                #   off(r, c) = plane + (r//128)*128*C + (c//4)*512
                #             + (r%32)*16 + ((r//32)%4)*4 + c%4
                # with the plane / row / column offsets supplied by the adapter
                # (per-(b,h) planes or a token-major [B*S, H*C] matrix).
                _SWZ_BYTES_C = CFG.O_SWZ_BYTES
                _SWZ_SHIFT_C = 3 - _O_SWZ_B
                _SWZ_MASK_C = (1 << _O_SWZ_B) - 1
                _SUBTILE_BYTES_C = CFG.TILE_M * _SWZ_BYTES_C
                _GROUP = CFG.O_BLOCK_SCALE
                _CHUNKS_PER_GROUP = _GROUP // O_CHUNK
                _N_GROUPS = CFG.TILE_O // _GROUP

                row_base_bytes = tid_in_wg * cutlass.Int32(_SWZ_BYTES_C)
                row_xor_field = ((tid_in_wg >> cutlass.Int32(_SWZ_SHIFT_C)) & cutlass.Int32(_SWZ_MASK_C)) << cutlass.Int32(4)

                _sfo_r = q_row_global + batch_idx * sfo_row_off_b
                _sfo_c0 = head_idx * sfo_col_off_h
                _sfo_plane = (cutlass.Int64(batch_idx) * n_qh + head_idx) * sfo_plane_stride
                _sfo_row_part = (
                    _sfo_plane
                    + (_sfo_r >> cutlass.Int32(7)) * (sfo_cols << cutlass.Int32(7))
                    + (_sfo_r & cutlass.Int32(31)) * cutlass.Int32(16)
                    + ((_sfo_r >> cutlass.Int32(5)) & cutlass.Int32(3)) * cutlass.Int32(4)
                )
                _sfo_base = sf_o_tensor.iterator.raw_ptr()
                _zero_i = cutlass.Int32(0)
                _sfo_rows_pad = ((seqlen_q + cutlass.Int32(127)) >> cutlass.Int32(7)) << cutlass.Int32(7)

                def _load_o_chunk_scaled(_chunk: int):
                    """One 16-column TMEM chunk of this lane's O row, normalized and dead-row-sanitized."""
                    o_addr = tmem_base_epi + cutlass.Int32(tmem_O_off + _chunk * O_CHUNK)
                    o_chunk = nvvm.tcgen05_ld(
                        "32x32b",
                        nvvm.make_tmem_ptr(o_addr, cutlass.Float32),
                        num=O_CHUNK,
                    )
                    nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
                    o_scaled = o_chunk * inv_sum
                    _zero_f = cutlass.Float32(0.0)
                    return [cutlass.Float32(arith.select(_kv_empty.ir_value(), _zero_f.ir_value(), o_scaled[i].ir_value())) for i in range(O_CHUNK)]

                for g in cutlass.range_constexpr(_N_GROUPS):
                    # Trace-time list build (no loop-carried Python list: the tracer
                    # rejects a list whose length changes across a join).
                    if cutlass.const_expr(_CHUNKS_PER_GROUP == 1):
                        o_elems = _load_o_chunk_scaled(g)
                    else:
                        o_elems = _load_o_chunk_scaled(2 * g) + _load_o_chunk_scaled(2 * g + 1)

                    g_amax = cutlass.Float32(0.0)
                    for _i in cutlass.range_constexpr(_GROUP):
                        _e = o_elems[_i]
                        g_amax = cute.math.max(g_amax, cute.math.max(_e, -_e))
                    if cutlass.const_expr(amax_o_tensor is not None):
                        _amax_o_local = fmax_f32(_amax_o_local, g_amax)

                    if cutlass.const_expr(CFG.DTYPE_O == 4):
                        # E2M1 max-normal is 6: the E4M3 scale maps the block amax onto it.
                        sf_byte, inv_sf = e4m3_scale_rcp(g_amax * cutlass.Float32(1.0 / 6.0))
                    else:
                        sf_byte, inv_sf = amax_to_ue8m0_rp(g_amax)
                    q_elems = [o_elems[i] * inv_sf for i in range(_GROUP)]

                    if g == 0:
                        bars.mb_o_empty[qs].wait(o_empty_phase, spin=SPIN_RING_WAITS)
                    for cj in cutlass.range_constexpr(_CHUNKS_PER_GROUP):
                        _chunk = g * _CHUNKS_PER_GROUP + cj
                        col_elems = _chunk * O_CHUNK
                        block_idx = col_elems // D_BLOCK_SIZE
                        col_in_block_bytes = (col_elems % D_BLOCK_SIZE) * CFG.BPE_O // CFG.O_PACK_DIV
                        block_off_bytes = block_idx * _SUBTILE_BYTES_C
                        swizzled_in_row = row_xor_field ^ cutlass.Int32(col_in_block_bytes)
                        addr_off_bytes = cutlass.Int32(block_off_bytes) + row_base_bytes + swizzled_in_row
                        o_ptr = sO_sub_base.subview(addr_off_bytes).data_ptr()
                        i32_ptr = Pointer(o_ptr, dtype=cutlass.Int32)
                        if cutlass.const_expr(CFG.DTYPE_O == 4):
                            # 16 E2M1 nibbles = 8 bytes = two b32 words.
                            i32_ptr.store(fp32_to_e2m1_pack([q_elems[cj * O_CHUNK + i] for i in range(O_CHUNK)]), alignment=8)
                        else:
                            i32_ptr.store(fp32_to_fp8_pack([q_elems[cj * O_CHUNK + i] for i in range(O_CHUNK)], dtype=cutlass.Float8E4M3FN), alignment=16)

                    # SF byte.  Per-(b,h) planes (sfo_row_off_b == 0): rows past the
                    # sequence in the last tile write 0 so the 128-row-padded atom
                    # never carries garbage.  Token-major ([B*S, H*C], rows of batch
                    # b+1 follow batch b's row S-1 directly): those tail rows belong
                    # to the next batch, so only valid rows are written and the
                    # matrix tail past B*S is the caller's to zero.
                    _sfo_c = _sfo_c0 + cutlass.Int32(g)
                    _sfo_off = _sfo_row_part + (_sfo_c >> cutlass.Int32(2)) * cutlass.Int32(512) + (_sfo_c & cutlass.Int32(3))
                    _sf_ptr = Pointer((_sfo_base + _sfo_off).tospace(cutlass.AddressSpace.generic), dtype=cutlass.Int8)
                    if q_row_global < q_row_limit:
                        _sf_ptr.store(cutlass.Int8(sf_byte))
                    else:
                        # Pad rows exist only inside the plane's 128-row-padded
                        # extent; a fully OOB cluster tile (r >= that) owns no bytes.
                        if sfo_row_off_b == cutlass.Int32(0):
                            if _sfo_r < _sfo_rows_pad:
                                _sf_ptr.store(cutlass.Int8(_zero_i))
            else:
                for chunk_idx in cutlass.range_constexpr(N_CHUNKS_O):
                    o_addr = tmem_base_epi + cutlass.Int32(tmem_O_off + chunk_idx * O_CHUNK)
                    o_chunk = nvvm.tcgen05_ld(
                        "32x32b",
                        nvvm.make_tmem_ptr(o_addr, cutlass.Float32),
                        num=O_CHUNK,
                    )
                    nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
                    o_scaled = o_chunk * inv_sum
                    # SELECT the zero for an empty KV range -- see _kv_empty above.
                    # NB: a plain `for` statement, not a comprehension -- the DSL
                    # preprocessor only rewrites statement-level range_constexpr
                    # loops ("range_constexpr should be preprocessed by preprocessor").
                    _o_elems = []
                    for _i in cutlass.range_constexpr(O_CHUNK):
                        _o_elems.append(cutlass.Float32(arith.select(_kv_empty.ir_value(), cutlass.Float32(0.0).ir_value(), o_scaled[_i].ir_value())))
                    o_scaled = cutlass.Vector.from_elements(tuple(_o_elems), cutlass.Float32)
                    for _i in cutlass.range_constexpr(O_CHUNK):
                        _e = o_scaled[_i]
                        if cutlass.const_expr(amax_o_tensor is not None):
                            _amax_o_local = fmax_f32(_amax_o_local, cute.math.abs(_e))
                    o_out = o_scaled.to(OUT_STORAGE_DTYPE)

                    col_offset_const = (chunk_idx * O_CHUNK) % D_BLOCK_SIZE
                    block_idx_const = (chunk_idx * O_CHUNK) // D_BLOCK_SIZE
                    block_offset_const = block_idx_const * TMA_O_GRANU_ELEMS
                    smem_offset = cutlass.Int32(block_offset_const + col_offset_const) + tid_in_wg * cutlass.Int32(D_BLOCK_SIZE)

                    smem_ptr = sO_sub_base.subview(smem_offset).data_ptr()
                    # Gate FIRST SMEM store (not earlier TMEM-load loop) — keeps load/FFMA/cast overlapped with prior TMA-STG drain.
                    if chunk_idx == 0:
                        bars.mb_o_empty[qs].wait(o_empty_phase, spin=SPIN_RING_WAITS)
                    smem_ptr.store_swizzled(o_out, alignment=64, swizzle=_O_SMEM_SWIZZLE)

            if cutlass.const_expr(amax_o_tensor is not None and not _FP32_PARTIALS):
                if q_row_global < q_row_limit:
                    nvvm.atomicrmw(nvvm.AtomicOp.MAX, _amax_o_ptr, _amax_o_local.bitcast(cutlass.Int32))

            # fence_proxy needed before TMA reads SMEM written by tcgen05_st.
            nvvm.fence_proxy("async.shared", space="cta")

            bars.mb_o_full[qs].arrive()

        stat_full_phase = stat_full_phase ^ 1
        o_empty_phase = o_empty_phase ^ 1
        # P14 catch-up flip — bmm2_done_phase ^= 1 AFTER epilogue wait (else n_kv=1 multi-wave deadlocks on tile 2).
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
        )
        is_valid_tile = nxt_v & cutlass.Int32(1)
        sched_state = advance(sched_state, CFG.SCHEDULER_STAGES)
        eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
        eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
        bounds = _bounds_for_tile_split(q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx, split_idx, CFG.QH_PER_KH)

    # mb_tmem_dealloc fan-out — all-lanes arrive + DSMEM-arrive on cross-pair peer under cga2.
    if cutlass.const_expr(CFG.CTA_MMA == 2):
        peer_cta = cta_id_x ^ cutlass.Int32(1)
        bars.mb_tmem_dealloc.arrive_on_peer(peer_cta)
    bars.mb_tmem_dealloc.arrive()


# === Host launcher ===


@cute.jit
def _host(
    q_tensor: cute.Tensor,
    k_tensor: cute.Tensor,
    v_tensor: cute.Tensor,
    o_tensor: cute.Tensor,
    sf_q_tensor: cute.Tensor,
    sf_k_tensor: cute.Tensor,
    sf_v_tensor: cute.Tensor,
    lse_tensor: Optional[cute.Tensor],
    # FROST's MXFP8 ABI puts amax_o RIGHT AFTER lse (position 9) and does NOT
    # pass the SF-tile counts positionally -- those are compile-time there.
    amax_o_tensor: Optional[cute.Tensor],
    sinks_tensor: cute.Tensor,
    seq_kv_lens_tensor: cute.Tensor,
    o_desc_words: cute.Tensor,
    problem_size: Tuple[int, int, int, int, int, int],
    scale_softmax_log2: cutlass.Float32,
    n_thd_units: cutlass.Int32,
    # Dense padded-Q trim: separate (B,)-int32 per-batch Q lengths, passed
    # POSITIONALLY by the adapter right here; None folds the parameter and
    # every consumer out when the specialization is off.
    seq_q_lens_addr: cutlass.Int64 = 0,
    # Keyword-only in effect: FROST never passes these positionally (its SF
    # extents are compile-time), and they are read only on the THD path, which
    # this kernel declines.
    total_q_sf_tiles: cutlass.Int32 = 0,
    total_kv_sf_tiles: cutlass.Int32 = 0,
    # Block-scaled O (CFG.O_BLOCK_SCALE > 0): scale_o (the FP4 global scale,
    # folded into the row normalization like the per-tensor fp8 kernel) + the
    # SF_O byte buffer and its 128x4-atom geometry (see _correction_warp_group).
    # None / 0 when the mode is off.
    scale_o_t: Optional[cute.Tensor] = None,
    sf_o_tensor: Optional[cute.Tensor] = None,
    sfo_plane_stride: cutlass.Int64 = 0,
    sfo_row_off_b: cutlass.Int64 = 0,
    sfo_col_off_h: cutlass.Int64 = 0,
    sfo_cols: cutlass.Int64 = 0,
    # Paged KV (PAGED_KV): the (B, max_pages) int32 block tables of K and V, passed by KEYWORD by the prepared host
    # (_mxfp8_host._launch, which every SM107 MXFP8 execution goes through); None folds the page walk out.
    block_table_tensor: Optional[cute.Tensor] = None,
    block_table_v_tensor: Optional[cute.Tensor] = None,
    o_partial_f32: Optional[cute.Tensor] = None,
    # FROST plans must run on the caller's stream (engine contract; there is a
    # dedicated stream-respect test).  Threaded exactly as the shipped
    # sm107/d128_fp8_multi_q/kernel.py sibling does.
    stream: _cuda_driver.CUstream = None,
    prepared_sfo_geometry: cutlass.Constexpr = None,
) -> None:
    """MXFP8 host launcher — builds TMA descriptors for Q/K/V/O + SF tensors.

    THD/varlen: q/k/v/o/lse/SF are PACKED with batch dim 1; the SF descriptors use
    B=1 + total_*_sf_tiles (per-sequence-TILE-padded SF layout); O uses a per-batch
    descriptor array (build_thd_meta_o_descs_kernel)."""
    B, QH, KH, SQ, SKV, _ = problem_size
    if cutlass.const_expr(PAGED_KV):
        # The masks clamp against what the block table can address, not the declared skv.
        SKV = block_table_tensor.shape[1] * cutlass.Int32(PAGE_SIZE)

    _O_GRANU_ELEMS = CFG.O_SWZ_BYTES // CFG.BPE_O  # O box sized in BPE_O (BF16/FP16 O)
    qk_box_q = (1, CFG.TILE_M, 1, TMA_QK_GRANU_ELEMS)
    qk_box_k = (1, CFG.TILE_N // CFG.CTA_MMA, 1, TMA_QK_GRANU_ELEMS)
    vo_box_v = (1, CFG.TILE_N, 1, TMA_VO_GRANU_ELEMS)
    vo_box_o = (1, CFG.TILE_M, 1, _O_GRANU_ELEMS)
    stride_order = (3, 2, 1, 0)

    # SF TMA: 5-D, box=(128, num_rows, 1, 1, 1); cga2 K_SF/V_SF narrows to (128, num_rows//CTA_MMA, ...).
    # 5-D layout assumes SF SMEM flat-contiguous (single block-K); Qwen d=256 (SF_NUM_BLOCKS_V=2) needs split TMA or 6-D.
    SF_TMA_ROW_BYTES = 128
    SF_NUM_ROWS_Q = SF_SMEM_SIZE_Q // SF_TMA_ROW_BYTES
    SF_NUM_ROWS_K = SF_SMEM_SIZE_K // SF_TMA_ROW_BYTES
    SF_NUM_ROWS_V = SF_SMEM_SIZE_V // SF_TMA_ROW_BYTES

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
        stride_order=stride_order,
        swizzle=_tma_swz(CFG.K_SWZ_BYTES),
        l2_promotion=tmap.TensorMapL2Promotion.l2_128b,
    )
    tma_v_desc = tmap.create_tensor_map_tiled_from_view(
        v_tensor,
        box_dims=vo_box_v,
        stride_order=stride_order,
        swizzle=_tma_swz(CFG.V_SWZ_BYTES),
        l2_promotion=tmap.TensorMapL2Promotion.l2_128b,
    )
    _o_box = list(vo_box_o)
    if _FP32_PARTIALS:
        _o_box[-1] = max(1, _o_box[-1] * CFG.BPE_O // 4)
    tma_o_desc = tmap.create_tensor_map_tiled_from_view(
        o_tensor,
        box_dims=tuple(_o_box),
        stride_order=stride_order,
        swizzle=_tma_swz(CFG.O_SWZ_BYTES),
        l2_promotion=tmap.TensorMapL2Promotion.l2_128b,
    )
    # SF TMA strides in 16-B units (TMA convention); reinterpret 4-D runner SF tensor as 5-D split-byte view.
    # Dense: per-batch tile counts (SQ/TILE_M, SKV/TILE_N), B-extent = B.  THD:
    # the SF tensor is PACKED (batch dim 1) and per-sequence-TILE-padded, so the
    # descriptor uses num_tiles = total_*_sf_tiles (Σ_b ceil(S/TILE)) and B = 1.
    # _B_SF folds to the const 1 under THD so the descriptor's batch extent is correct.
    sq_sf_tiles = (SQ + CFG.TILE_M - 1) // CFG.TILE_M
    skv_sf_tiles = (SKV + CFG.TILE_N - 1) // CFG.TILE_N
    _B_SF = 1 if cutlass.const_expr(CFG.THD_VARLEN) else B
    _q_sf_num_tiles = total_q_sf_tiles if cutlass.const_expr(CFG.THD_VARLEN) else sq_sf_tiles
    _kv_sf_num_tiles = total_kv_sf_tiles if cutlass.const_expr(CFG.THD_VARLEN) else skv_sf_tiles
    _kv_sf_batches = _B_SF
    if cutlass.const_expr(PAGED_KV):
        # The K/V SF pools page with K/V: one descriptor batch per POOL PAGE, TILES_PER_PAGE atom sets each
        # (the loader's SF coordinates are (tile_in_page, head, page)).
        _kv_sf_batches = k_tensor.shape[0]
        _kv_sf_num_tiles = TILES_PER_PAGE

    # The rowwise SF descriptors come from the shared module (sdpa/kernels/_mxfp8_sf.py; the same op sequence as the
    # closure this host used to carry).  At d = 128 V has one D plane, so its columnwise layout coincides with the
    # rowwise form and V reads through it too.
    tma_q_sf_desc = build_rowwise_sf_desc(
        sf_q_tensor, num_tiles=_q_sf_num_tiles, sf_smem_size=SF_SMEM_SIZE_Q, num_rows_box=SF_NUM_ROWS_Q, num_heads=QH, num_batches=_B_SF
    )
    tma_k_sf_desc = build_rowwise_sf_desc(
        sf_k_tensor,
        num_tiles=_kv_sf_num_tiles,
        sf_smem_size=SF_SMEM_SIZE_K,
        num_rows_box=SF_NUM_ROWS_K // CFG.CTA_MMA,
        num_heads=KH,
        num_batches=_kv_sf_batches,
    )
    tma_v_sf_desc = build_rowwise_sf_desc(
        sf_v_tensor,
        num_tiles=_kv_sf_num_tiles,
        sf_smem_size=SF_SMEM_SIZE_V,
        num_rows_box=SF_NUM_ROWS_V // CFG.CTA_MMA,
        num_heads=KH,
        num_batches=_kv_sf_batches,
    )

    rows_per_cluster = CFG.TILES_Q * CFG.TILE_M * CFG.CTA_MMA
    q_clusters = (SQ + rows_per_cluster - 1) // rows_per_cluster
    grid_q_supers = q_clusters * CFG.CTA_MMA
    q_supers = grid_q_supers
    if cutlass.const_expr(CFG.THD_VARLEN):
        # THD: build the per-batch O descriptor array (reuse tma_o_desc over the
        # packed [1,T,QH,D_v] O as base), then launch the exact flat
        # batch-outermost grid (n_thd_units = Σ_b ceil(S_q_b/CGA_TILE_M)*QH,
        # host-computed); grid_x = n_thd_units * CGA_M.  Works at cga1 (CGA_M=1).
        _build_thd_meta_o_descs_kernel(
            o_tensor,
            tma_o_desc,
            o_desc_words,
            seq_kv_lens_tensor,
            cutlass.Int32(QH),
            cutlass.Int32(B),
            cutlass.Int32(CFG.TILE_O),
        ).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)
        grid_shape = (n_thd_units * cutlass.Int32(CFG.CGA_M), cutlass.Int32(1), cutlass.Int32(1))
    else:
        grid_shape = (
            (grid_q_supers, QH, B * SPLIT_KV) if cutlass.const_expr(CFG.SCHEDULER_POLICY == SCHED_NATURAL) else (grid_q_supers * QH * B * SPLIT_KV, 1, 1)
        )
    _kernel(
        tma_q_desc,
        tma_k_desc,
        tma_v_desc,
        tma_o_desc,
        tma_q_sf_desc,
        tma_k_sf_desc,
        tma_v_sf_desc,
        lse_tensor,
        amax_o_tensor,
        sinks_tensor,
        seq_kv_lens_tensor,
        o_desc_words,
        cutlass.Int32(SQ),
        cutlass.Int32(SKV),
        cutlass.Int32(q_supers),
        cutlass.Int32(QH),
        cutlass.Int32(B),
        cutlass.Int32(QH // KH),
        scale_softmax_log2,
        seq_q_lens_addr,
        scale_o_t,
        sf_o_tensor,
        sfo_plane_stride,
        sfo_row_off_b,
        sfo_col_off_h,
        sfo_cols,
        block_table_tensor=block_table_tensor,
        block_table_v_tensor=block_table_v_tensor,
        o_partial_f32=o_partial_f32,
        prepared_sfo_geometry=prepared_sfo_geometry,
    ).launch(
        grid=grid_shape,
        block=[CFG.THREADS_PER_CTA, 1, 1],
        cluster=(CFG.CTA_MMA, 1, 1),
        stream=stream,
    )


from cudnn.sdpa.fwd.kernels._mxfp8_host import host as _host_prepared


# No argument-only lru_cache here: compiled_cache keys reuse by device and records the entry each graph build serializes.
def compile_prepared(
    d_qk: int = CFG.TILE_K,
    d_v: int = CFG.TILE_O,
    has_lse: bool = True,
    lse_kind: str = "dense",
    has_amax: bool = True,
    scale_o_in_combine: bool = False,
    static_lse_strides: Optional[tuple[int, int, int]] = None,
    sfo_geometry: Optional[tuple[int, int, int, int]] = None,
    has_scale_o: bool = False,
) -> Callable:
    """Compile the pointer host for existing native scalar-output MXFP8 shapes."""
    cache_key = _template_key(globals(), locals(), "compile_prepared")
    from cudnn.sdpa.fwd.kernels._mxfp8_host import LSE_KINDS, compile_host

    if CFG.THD_VARLEN or CFG.PACK_GQA:
        raise NotImplementedError("prepared SM107 MXFP8 serves dense unpacked plans")
    if getattr(CFG, "PV_BF16", False) or getattr(CFG, "EPILOGUE_GATE", 0):
        raise NotImplementedError("prepared MXFP8 serves FP8 Q/K/V and scalar outputs")
    if bool(getattr(CFG, "O_BLOCK_SCALE", 0)) != (sfo_geometry is not None):
        raise ValueError("prepared block-output geometry must match the specialization")
    if sfo_geometry is not None and (CFG.THD_VARLEN or CFG.SPLIT_KV > 1 or CFG.PACK_GQA):
        raise NotImplementedError("prepared block outputs require dense unsplit, unpacked plans")
    if (d_qk, d_v) != (CFG.TILE_K, CFG.TILE_O):
        raise ValueError("prepared MXFP8 keeps the native head-dimension contract")
    if scale_o_in_combine:
        raise ValueError("MXFP8 has no per-tensor output scale")
    if lse_kind not in LSE_KINDS:
        raise ValueError(f"invalid prepared MXFP8 Stats layout: {lse_kind}")
    if has_lse and (lse_kind == "dense") == bool(CFG.THD_VARLEN):
        raise ValueError("prepared MXFP8 Stats layout must match dense or THD")
    return compile_host(
        _host,
        CFG,
        STORAGE_DTYPE,
        OUT_STORAGE_DTYPE,
        (SF_SMEM_SIZE_Q, SF_SMEM_SIZE_K, SF_SMEM_SIZE_V),
        cache_key,
        d_qk,
        d_v,
        has_lse,
        lse_kind,
        static_lse_strides=static_lse_strides,
        sfo_geometry=sfo_geometry,
        has_scale_o=has_scale_o,
        partial_slot=True,
        thd_slots=False,
        has_amax=has_amax,
        optional_amax=True,
    )
