# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""pre-upstream DSL qwen prefill SDPA MXFP8 kernel (d_qk = d_v = 256).

Qwen pipeline: TILES_Q=1, single softmax wg, Q∪O SMEM alias, Q*K(i+1)→S*V(i)
lookahead, parity-keyed S_acc/P, bootstrap-only-lo-parity bmm2_ready in
correction, P14 end-of-tile catch-up flip on bmm2_done_phase, LSE written in
correction.

MXFP8 layer: 4 SF SMEM buffers (Q/K/P/V Int8, alignment=1024); SF TMEM cols
parked after O accumulator and before Stats; SF TMA rides the same
cta_group=CTA_MMA collective TMA as Q/K/V; block-scale mma_ss / mma_ts_step
with is_block_scale=True; MMA kind MXF8F6F4; only DTYPE_QKV ∈ {0,1} accepted.

d=256 BMM2 N-block split: under cga1 issues TWO mma_ts_step calls per kv iter
(one per 128 N-rows of O with shifted tmem_O / tmem_SF_V views + shifted
desc_V); under cga2 the collective MMA covers full d_v in one call.

The scheduler rings take the CONFIG's arriver count (CFG.READ_TILE_ARRIVERS,
11 at cga1 = 10 compute / service warps + the TMA-STG warp, pinned against
this body by config_sm107._validate_warp_layout); the barrier-table delta of
the THD port is written out below, next to the TMEM layout.

THD / varlen (CFG.THD_VARLEN=1, E4M3/E5M2) rides the FROST THD contract the
f16 / per-tensor FP8 siblings carry: the 14-arg build_thd_meta_o_descs_kernel
setup launch (4B+4 metadata with batch_remap, the per-sequence O descriptors,
the packed-total-CLAMPED runtime K/V descriptors, the live-unit total and the
claim counter), the persistent claim-counter scheduler, the dead-unit O-store
guard, and the three Stats arms (token-major rank-2, per-batch padded rank-4,
head-major rank-3).  Q/K/V data ride the packed [1,T,H,D] + cu_seqlens coord
path; the MXFP8 SF tensors are PACKED per-sequence-TILE-padded ([1, H,
Σ_b ceil(S_b/128), SF_SMEM] in cu_seqlens order, the same convention the
SM100 MXFP8 forward and the sm107 MXFP8 backward use): the SF descriptors
take B=1 and the tile extent of the bound SF tensor (sf_*_tensor.shape[2],
which the native binder derives from the buffer's byte size -- a buffer with
SLACK tiles past the live total is fine, every kernel coordinate stays below
cu_sf[B]), and every SF load adds the per-sequence SF-tile prefix base
(cu_sf_q/k from _thd_sf_tile_bases) to its tile coordinate; V's two D-planes
of a (head, tile) are plane-ADJACENT under THD (build_columnwise_sf_desc
thd_varlen=True).  THD is served at cga1 (the row's cgas_by_d_shape; the
cga1 BMM2 N-block split walks V_SF_PLANES_PER_PEER = 2 planes per box); the
cga2 THD arm traces but is UNTESTED.  Dense unsplit queries run the cga2 pair
by default on cc 10.7 (config_sm100.d256_mxfp8_pair_leg: -8..-13 % dense, -6..-7 %
causal vs one CTA, O bitwise identical); THD, split-KV and paged graphs stay at cga1.  Dense path (THD_VARLEN=0) folds to
identity (cu_sf=0, tma_batch=batch_idx) -- byte-identical cubin, pinned.

Epilogue gate (``CFG.EPILOGUE_GATE``, from ``TemplateParams.epilogue_gate``):
``O := O * sigmoid(G)`` with a bf16 ``G`` of O's shape -- the SAME hook the
d256 f16 / per-tensor FP8 siblings carry (``_common_blackwell``: gate_geometry,
issue_gate_load, gate_epilogue_pairs), the same 16 ``EPILOGUE_FUSION_SEAM``
tokens, folding out byte-for-byte at ``EPILOGUE_GATE=0``.  The TMA-LDG warp
stages one ``[TILE_M, TILE_O]`` bf16 gate tile into a 64 KiB SMEM buffer after
the KV loop (two LOCAL mbarriers, ``mb_gate_full`` / ``mb_gate_empty``), and the
correction epilogue folds ``sigmoid`` into the ``o * inv_sum`` scale it already
applies (``h*tanh(g/2) + h``, packed f32x2), BEFORE the dead-row select and the
output cast.  What is MXFP8-specific: the gate ``SmemTile`` is declared AFTER
``sV_SF_raw``, the LAST scale-factor tile.  That order is LOAD-BEARING: with a
bf16 O at STAGES_KV=2 a 64 KiB gate declared before the SF tiles would put
``sQ_SF`` at exactly 262144, past the 14-bit version-0 tcgen05 descriptor
window this module pins (``DESC_VERSION = 0``), and the UTCCP would copy DATA
bytes into the SF TMEM columns (LSE = +inf, O = NaN on every cell).  The
import-time guard below (``_LAST_SF_TILE_START``) proves the loaded config's
last SF tile sits under the window.  An e4m3 ``O`` is written UNSCALED (this
kernel has no ``o_scale``: per-block SF replaces the per-tensor scale), so a
quantized gated O carries no ``scale_o`` -- the adapter documents the same.

``Amax_O`` is a compile-time fact: ``compile(has_amax=False)`` None-specializes
``amax_o_tensor`` and folds the per-element |o| fold and the atomicMax out (a
graph that does not request ``Amax_O`` pays nothing for it).  When present, the
amax is of the UNGATED, dead-row-SELECTED fp32 pre-cast O in the O's OWN units
(this kernel has no per-tensor ``scale_o`` -- the block scales dequantize
in-MMA -- so it is the amax of the UNSCALED normalised O, the same units the
ungated MXFP8 row has always published) -- the sdpa NODE's output, which on the
graph precedes the ``sigmoid``/``mul`` tail, so requesting ``Amax_O`` and
changing G cannot move it (one contract for the graph path and the standalone
``sample_gate`` adapter, and the same contract the per-tensor FP8 sibling
carries).  Gated, the epilogue folds |h| with h = o*(inv_sum/2) -- EXACTLY half
the ungated value -- and doubles the running max once per tile (corr_release).
"""

from cudnn.frost.compiled_cache import template_key as _template_key
import os
import sys
from functools import lru_cache
from typing import Callable, Optional, Tuple


from cutlass.experimental import primitives as nvvm
from cutlass.experimental.primitives import vote_sync, VoteSync
from cutlass._mlir.dialects import arith

import cutlass
from cutlass.experimental import primitives as prims
import cutlass.cute as cute
from cutlass.base_dsl.typing import Pointer
from cutlass.experimental.cuda import tensor_map as tmap
import cuda.bindings.driver as _cuda_driver  # noqa: F401

from dataclasses import dataclass
from typing import NamedTuple

# Config comes from the FROST template loader, NOT an env var: the pre-upstream
# kernels picked a flavor with an env var + a sdpa_config_<flavor> module, which the
# FROST engine contract forbids ("no environment variables for configuration" --
# parameters travel as typed dataclasses). The loader injects
# FROST_TEMPLATE_PARAMS before this body runs; the default keeps a plain
# `import` usable as a standalone driver.
from cudnn.sdpa.fwd.config_common import E4M3_P_CAST_LOG2_SCALE
from cudnn.sdpa.fwd.config_sm107 import TCGEN05_V0_ADDR_LIMIT, TemplateParams, make_cfg_d256_mxfp8
from cudnn.sdpa.fwd.kernels.sm107.d256_mxfp8_single_q import contract as _implementation_contract

TEMPLATE_NAME = _implementation_contract.TEMPLATE_NAME

PARAMS: TemplateParams = globals().get("FROST_TEMPLATE_PARAMS", TemplateParams())
CFG, _TMA = make_cfg_d256_mxfp8(PARAMS)
# Paged KV (CFG.PAGED_KV): K/V and their F8_128x4 scale-factor pools are addressed through the block tables -- the page
# id is the TMA batch coordinate of the K/V AND SF descriptors and the tile inside the page the SF tile coordinate (the
# SM100 sibling's specialization, sm100/d256_mxfp8_single_q/kernel.py; V's columnwise SF keeps its D-plane-major layout ACROSS
# THE POOL: group (page * KH + head) * tiles_per_page + tile); page -1 past a sequence's live pages is TMA-OOB zero
# fill.  A page holds whole 128-row SF atom sets, so PAGE_SIZE is a multiple of TILE_N (config_sm107 backstops it).
# Paging changes the TMA-LDG warp's coordinates and the host's descriptor extents only: no SMEM, so the version-0
# descriptor window (d256_mxfp8_last_sf_tile_start) is untouched.
PAGED_KV = bool(CFG.PAGED_KV)
PAGE_SIZE = CFG.PAGE_SIZE if PAGED_KV else 0
if PAGED_KV and PAGE_SIZE % CFG.TILE_N != 0:
    raise ValueError(f"prefill_d256_mxfp8_sm107: paged_kv needs page_size to be a multiple of {CFG.TILE_N}; got {PAGE_SIZE}")
TILES_PER_PAGE = PAGE_SIZE // CFG.TILE_N if PAGED_KV else 1

# tcgen05 SMEM-descriptor version for EVERY SmemTile in this module -- ONE
# decision point, wired into every construction below rather than repeated as a
# per-tile literal.  A version-0 descriptor's ``start_address`` is 14 bits = a
# 256 KiB window; Rubin raises the per-CTA SMEM cap to 327 KiB, so an operand
# buffer at or above 256 KiB wraps to offset 0 and the MMA multiplies whatever
# sits at the bottom of SMEM.  This flavor's buffers all stay below the line at
# the engine path's STAGES_KV=2 -- the SF-root guard below (_LAST_SF_TILE_START)
# PROVES it at import for the loaded config instead of assuming it, because
# the version bit is pinned here (version 1 turned 21 green d128/d256 MXFP8
# tests red, rules/mma-tma-matrix.md S6) and cannot be derived away.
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
# Measured: neutral on the 12-warp d256 layout (+0.4 % @ S=2K, +0.2 % @32K with every wait spun, inside the control
# pair); at its production cta_mma 1 the kernel keeps the sleeping form.
SPIN_RING_WAITS: bool = False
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

# MXFP8 inputs are FP8 storage with E8M0 SF — only E4M3 (0) / E5M2 (1) valid.
if CFG.DTYPE_QKV not in (0, 1):
    raise ValueError(f"prefill_sdpa_d256_mxfp8: DTYPE_QKV must be 0 (E4M3) or 1 (E5M2); " f"got {CFG.DTYPE_QKV}.  Use prefill_sdpa_d256_f16.py for BF16/FP16.")

# O TMA box follows O swizzle, not V.
TMA_O_GRANU_ELEMS_HOST = CFG.O_SWZ_BYTES // CFG.BPE_O
TMA_O_ITERS_HOST = (CFG.TILE_O * CFG.BPE_O) // CFG.O_SWZ_BYTES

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
    scheduler_warp_loop_persistent,
    read_tile_id_arrive,
    read_clc_payload,
    SCHED_NATURAL,
    SCHED_LPT,
    SCHED_LPT_L2,
)
from cudnn.frost.tile_dsl.pointwise import (
    opaque_f32_zero,
    fmax_f32,
    tmem_load_max_reduction_x64,
    row_reduction_pair_64,
    row_max_reduction_64,
    vec_scale_pair,
)
from cudnn.frost.tile_dsl import softmax_f16 as _softmax_f16
from cudnn.frost.tile_dsl.mma import mma_ss, mma_ts_step
from cudnn.sdpa.kernels._mxfp8_sf import build_columnwise_sf_desc, build_rowwise_sf_desc, sf_peer_split, sf_tma_rows
from cudnn.frost.tile_dsl.tma import (
    tma_load_tile,
    tma_store_tile,
    tma_store_commit,
    tma_store_wait,
    tma_tensormap_acquire,
    bulk_copy,
    bulk_copy_multicast,
)
from cudnn.frost.tile_dsl.handles import MmaDesc, SmemTile, GmemTileTma, tma_slice_runtime_desc
from cudnn.frost.tile_dsl.tmem import tmem_alloc, tmem_dealloc
from cudnn.frost.tile_dsl.mask import (
    swa_first_page,
    apply_mask_chunk,
    MASK_NONE,
    MASK_PADDED,
    MASK_CAUSAL,
    MASK_SWA,
)

if CFG.DTYPE_QKV == 0:
    STORAGE_DTYPE = cutlass.Float8E4M3FN
    P_STORAGE_DTYPE = cutlass.Float8E4M3FN
elif CFG.DTYPE_QKV == 1:
    STORAGE_DTYPE = cutlass.Float8E5M2
    P_STORAGE_DTYPE = cutlass.Float8E5M2

MMA_KIND = nvvm.MMABlockScaleKind.MXF8F6F4
# softmax_precision=cudnn.data_type.HALF (TemplateParams.softmax_f16): the exponent runs as MUFU EX2.F16x2 on packed
# pairs and P casts straight from f16x2 to the FP8 pair format (the d128 MXFP8 sibling's arm).  This kernel normalizes O
# with a REGISTER row-sum (no ones-MMA Sigma), so the stats-less HALF arm sums the f16x2 P words it stores (an HADD2 pair
# tree: self-consistent with the P the MMA consumes, below the FP8 P noise) and the Stats specialization keeps the EXACT
# f32 sum for O and the published LSE (honored, not faster).  Default stays the f32 chain.
SOFTMAX_F16 = int(PARAMS.softmax_f16)
# softmax_scale_prefolded: the caller multiplied Q by attn_scale * log2(e), so the kernel takes the RAW tile max and
# shifts by it (no per-score FFMA2 by the scale; scale_log2 stays a dead runtime argument pinned to 1.0).  The published
# Stats, the sink fold and the LSE consume the same log2-domain max as the scaled chain, so they are unchanged.
SCALE_PREFOLDED = int(PARAMS.softmax_scale_prefolded)
# With BOTH set and no Stats, the shift and the f32->f16 convert fuse into ONE instruction per pair (nvvm sub.packed
# f16x2 <- f32x2 - f32x2; SASS FHADD2 .FTZ.RZ) on the RAW scores -- softmax_f16.FUSED_SHIFT_CVT_AVAILABLE gates the DSL
# op; without it the unfused HALF arm runs (same numerics as HALF alone).  The Stats specialization needs the shifted f32
# scores for the exact denominator and never takes the fused arm.  Tests read this constant by name.
_FUSED_SHIFT_CVT = bool(SOFTMAX_F16 and SCALE_PREFOLDED and _softmax_f16.FUSED_SHIFT_CVT_AVAILABLE)
_FP8_TAG_P = _softmax_f16.fp8_pair_tag(CFG.DTYPE_QKV)
SCALE_VEC_SIZE = nvvm.Tcgen05MMAScaleVecSize.BLOCK32


# DTYPE_O independent of DTYPE_QKV — MXFP8 input may write BF16/FP16 O so a
# downstream consumer skips a dequant.  BPE_O ∈ {1, 2}; epilogue already casts
# via .to(OUT_STORAGE_DTYPE) + store_swizzled (dtype-generic).  The Q∪O SMEM
# alias is byte-sized for max(Q@BPE, O@BPE_O) so BF16 O doesn't overflow it.
if CFG.DTYPE_O == 0:
    OUT_STORAGE_DTYPE = cutlass.Float8E4M3FN
elif CFG.DTYPE_O == 1:
    OUT_STORAGE_DTYPE = cutlass.Float8E5M2
elif CFG.DTYPE_O == 2:
    OUT_STORAGE_DTYPE = cutlass.BFloat16
elif CFG.DTYPE_O == 3:
    OUT_STORAGE_DTYPE = cutlass.Float16
else:
    raise ValueError(f"prefill_sdpa_d256_mxfp8: DTYPE_O={CFG.DTYPE_O} not supported " f"(expected 0=E4M3 / 1=E5M2 / 2=BF16 / 3=FP16)")

# E4M3 P is cast as P * 2**P_CAST_LOG2_SCALE (config_common.E4M3_P_CAST_LOG2_SCALE) so a long row's
# small probabilities stay above the subnormal floor. The bias rides the exp offset and total_sum
# carries the same factor, so O_acc / total_sum cancels it; the published max is lowered to match,
# which keeps the LSE and the sink fold unchanged.
P_CAST_LOG2_SCALE = E4M3_P_CAST_LOG2_SCALE if CFG.DTYPE_QKV == 0 else 0.0


def _p_cast_offset(row_max):
    return row_max - cutlass.Float32(P_CAST_LOG2_SCALE) if P_CAST_LOG2_SCALE else row_max


# === MXFP8 SF constants (trace-time folded) ===
BITS_PER_SF_ELEMENT = 8  # E8M0
BLOCK_SCALE_BLOCK_SIZE = 32  # 32 elems share one SF byte
SF_BLOCK_DIM_NON_K = 128
SF_BLOCK_DIM_K = 4
SF_SWIZZLED_BLOCK_DIM_K = 16
SF_BYTES_PER_BLOCK = SF_BLOCK_DIM_NON_K * SF_BLOCK_DIM_K * BITS_PER_SF_ELEMENT // 8  # 512


def _round_up(a: int, b: int) -> int:
    return (a + b - 1) // b * b


SF_NUM_BLOCKS_M = CFG.TILE_M // SF_BLOCK_DIM_NON_K
SF_NUM_BLOCKS_N = CFG.TILE_N // SF_BLOCK_DIM_NON_K
SF_NUM_BLOCKS_K = _round_up(CFG.TILE_K, 128) // BLOCK_SCALE_BLOCK_SIZE // SF_BLOCK_DIM_K

SF_REGISTERS_PER_BLOCK = SF_SWIZZLED_BLOCK_DIM_K * BITS_PER_SF_ELEMENT // 32

SF_TMEM_COLS_Q = SF_NUM_BLOCKS_M * SF_NUM_BLOCKS_K * SF_REGISTERS_PER_BLOCK
SF_TMEM_COLS_K = SF_NUM_BLOCKS_N * SF_NUM_BLOCKS_K * SF_REGISTERS_PER_BLOCK

SF_SMEM_SIZE_Q = CFG.TILE_M * _round_up(CFG.TILE_K, 128) // BLOCK_SCALE_BLOCK_SIZE
SF_SMEM_SIZE_K = CFG.TILE_N * _round_up(CFG.TILE_K, 128) // BLOCK_SCALE_BLOCK_SIZE

# BMM2 SF: P softmax-filled with constant 1.0; V from GMEM.
SF_NUM_BLOCKS_P = CFG.TILE_M // SF_BLOCK_DIM_NON_K
SF_NUM_BLOCKS_V = _round_up(CFG.TILE_O, 128) // SF_BLOCK_DIM_NON_K
SF_NUM_BLOCKS_K_BMM2 = CFG.TILE_N // BLOCK_SCALE_BLOCK_SIZE // SF_BLOCK_DIM_K
SF_TMEM_COLS_P = SF_NUM_BLOCKS_P * SF_NUM_BLOCKS_K_BMM2 * SF_REGISTERS_PER_BLOCK
SF_TMEM_COLS_V = SF_NUM_BLOCKS_V * SF_NUM_BLOCKS_K_BMM2 * SF_REGISTERS_PER_BLOCK
SF_SMEM_SIZE_P = _round_up(CFG.TILE_M, 128) * CFG.TILE_N // BLOCK_SCALE_BLOCK_SIZE
SF_SMEM_SIZE_V = _round_up(CFG.TILE_O, 128) * CFG.TILE_N // BLOCK_SCALE_BLOCK_SIZE

# V's SF D-planes are the cga peer split unit (see the V SF descriptor in
# _host): each CTA of the pair owns a contiguous run of D-planes, matching the
# V data columns it holds.
if SF_NUM_BLOCKS_V % CFG.CTA_MMA != 0:
    raise ValueError(
        f"prefill_sdpa_d256_mxfp8: V SF D-plane count {SF_NUM_BLOCKS_V} is not " f"divisible by CTA_MMA={CFG.CTA_MMA}; the cga peer split walks whole D-planes"
    )
V_SF_PLANES_PER_PEER = SF_NUM_BLOCKS_V // CFG.CTA_MMA

# E8M0 1.0 (=2^0) — fills P_SF SMEM.
SF_CONST_VALUE = 0x7F


# --- Descriptor-window guard for the scale-factor tiles (DERIVED, not asserted) ---
# The four SF slabs are declared AFTER sQO | sK ring | sV ring and are read by
# the UTCCP through ``SmemTile.desc()``, so their byte OFFSET -- not their size
# -- has to stay inside the window DESC_VERSION=0 can address: a version-0
# tcgen05 descriptor carries a 14-bit ``start_address`` (a 256 KiB window) while
# Rubin's per-CTA budget is 327 KiB.  A slab at or past 262144 wraps to offset 0
# and the UTCCP copies Q DATA bytes into the SF TMEM columns -- LSE = +inf and
# O = NaN on 100 % of cells at EVERY shape, with the SF values provably
# irrelevant (the d512 MXFP8 failure, rules/mma-tma-matrix.md S6).
#
# Compute the offset the way the allocator does (declaration order, each slab
# 1024-B aligned; the 512 B sP_SF is padded to the next KiB) rather than
# restating a number in prose.  The HIGHEST address any SF descriptor names is
# the LAST V-SF stage, so that is the one checked.  The epilogue gate's staging
# tile is declared AFTER sV_SF_raw and is never a descriptor-fed operand, so it
# does not enter this sum -- declaring it BEFORE the SF tiles would (bf16 O at
# STAGES_KV=2: 64 + 64 + 64 + 64 KiB puts sQ_SF at exactly 262144).
# ``config_sm107.d256_mxfp8_last_sf_tile_start`` is the config-side twin
# (the config raises first, at make_cfg_d256_mxfp8); this is the kernel's own
# backstop and a test pins that the two agree.  The 256 KiB window itself is
# ONE constant, ``config_sm107.TCGEN05_V0_ADDR_LIMIT`` (imported above) -- the
# slab walk is duplicated on purpose (independent backstop), the number is not.


def _align_kib(nbytes: int) -> int:
    return ((nbytes + 1023) // 1024) * 1024


def _last_sf_tile_start(cfg) -> int:
    """Byte offset of the LAST scale-factor stage (sV_SF[STAGES_KV-1]) for ``cfg``.

    Q(u)O is the byte-max of the two views (a BF16/FP16 O doubles it), the K/V
    rings are per-CTA (divided by CTA_MMA), the SF slabs are full-size (the cga2
    peers pull halves into the same buffer).  SF sizes are re-derived from the
    tile geometry so a test can evaluate this at a different STAGES_KV / BPE_O.
    """
    sf_q = cfg.TILE_M * _round_up(cfg.TILE_K, 128) // BLOCK_SCALE_BLOCK_SIZE
    sf_k = cfg.TILE_N * _round_up(cfg.TILE_K, 128) // BLOCK_SCALE_BLOCK_SIZE
    sf_p = _round_up(cfg.TILE_M, 128) * cfg.TILE_N // BLOCK_SCALE_BLOCK_SIZE
    sf_v = _round_up(cfg.TILE_O, 128) * cfg.TILE_N // BLOCK_SCALE_BLOCK_SIZE
    off = 0
    for nbytes in (
        max(cfg.TILE_M * cfg.TILE_K * cfg.BPE, cfg.TILE_M * cfg.TILE_O * cfg.BPE_O),  # sQO alias
        cfg.STAGES_KV * (cfg.TILE_N * cfg.TILE_K // cfg.CTA_MMA) * cfg.BPE,  # sK ring
        cfg.STAGES_KV * (cfg.TILE_O * cfg.TILE_N // cfg.CTA_MMA) * cfg.BPE,  # sV ring
        sf_q,  # sQ_SF
        cfg.STAGES_KV * sf_k,  # sK_SF ring
        sf_p,  # sP_SF (512 B, padded to the 1 KiB alignment of the next slab)
    ):
        off = _align_kib(off + nbytes)
    return off + (cfg.STAGES_KV - 1) * sf_v  # sV_SF_raw start + the last stage


_LAST_SF_TILE_START = _last_sf_tile_start(CFG)
if DESC_VERSION == 0 and _LAST_SF_TILE_START >= TCGEN05_V0_ADDR_LIMIT:
    raise ValueError(
        f"{__name__}: the last scale-factor tile starts at {_LAST_SF_TILE_START} B, at or past the "
        f"{TCGEN05_V0_ADDR_LIMIT} B version-0 tcgen05 descriptor window (STAGES_KV={CFG.STAGES_KV}, "
        f"BPE_O={CFG.BPE_O}, CTA_MMA={CFG.CTA_MMA}); its descriptor would wrap to offset 0 and the UTCCP "
        f"would copy Q DATA bytes into the SF TMEM columns (LSE = +inf, O = NaN on every cell). "
        f"Reduce STAGES_KV or write an e4m3 O; the epilogue gate tile is declared AFTER the SF tiles and "
        f"does not move them.  Moving to DESC_VERSION=1 needs re-validation -- version 1 is NOT a "
        f"transparent widening (rules/mma-tma-matrix.md S6)."
    )


# === d=256 BMM2 N-block split ===
# Block-scale mma_ts_step cycles SF B only along K, so V's d_v > 128 needs one
# MMA per V SF N-block (cga1 d_v=256 → 2 calls; cga2 collective covers full).
SF_BMM2_N_BLOCKS = _round_up(CFG.TILE_O, 128) // 128
BMM2_LOOP_N_BLOCKS = SF_BMM2_N_BLOCKS // CFG.CTA_MMA
BMM2_N_PER_CALL = CFG.TILE_O // BMM2_LOOP_N_BLOCKS
BMM2_N_PER_CALL_PER_CTA = BMM2_N_PER_CALL // CFG.CTA_MMA
BMM2_N_BLOCK_BYTE_STRIDE = CFG.TILE_N * CFG.V_SWZ_BYTES


from cudnn.sdpa.fwd.kernels._common_blackwell import (
    D256Bars as Bars,
    KvLoopBounds,
    make_d256_bars,
    compute_kv_loop_bounds,
    lpt_tile_coords,
    make_sdpa_helpers,
    assert_tile_n_supported,
    running_max_step_finite_sentinel,
    # Epilogue gate hook (shared with the d256 f16 / per-tensor FP8 siblings).
    gate_geometry,
    issue_gate_load,
    gate_chunk_smem_offset,
    load_gate_chunk,
    gate_epilogue_pairs,
    gate_inv_sum,
    gate_half_opaque,
)

assert_tile_n_supported(CFG)

CGA_SIZE = CFG.CGA_M * CFG.CGA_N
CTA_GROUP_KIND = nvvm.CTAGroup.CTA_2 if CFG.CTA_MMA == 2 else nvvm.CTAGroup.CTA_1

qBufferElems = CFG.TILE_M * CFG.TILE_K
kBufferElems = CFG.TILE_N * CFG.TILE_K // CFG.CTA_MMA
vBufferElems = CFG.TILE_O * CFG.TILE_N // CFG.CTA_MMA
oBufferElems = CFG.TILE_M * CFG.TILE_O
qoAliasBytes = max(qBufferElems * CFG.BPE, oBufferElems * CFG.BPE_O)

qTmaTransactionBytes = qBufferElems * CFG.BPE * CFG.CTA_MMA
kTmaTransactionBytes = kBufferElems * CFG.BPE * CFG.CTA_MMA
vTmaTransactionBytes = vBufferElems * CFG.BPE * CFG.CTA_MMA

# SF expect_tx bytes per TMA call.
Q_SF_EXPECT_BYTES = SF_SMEM_SIZE_Q * CFG.CTA_MMA
K_SF_EXPECT_BYTES = SF_SMEM_SIZE_K * CFG.CTA_MMA
V_SF_EXPECT_BYTES = SF_SMEM_SIZE_V * CFG.CTA_MMA

N_O_CHUNKS = (CFG.TILE_O * CFG.BPE_O + 127) // 128

CGA_TILE_M = CFG.TILES_Q * CFG.TILE_M * CFG.CTA_MMA
# THD launches a PERSISTENT grid that pulls units from the device-bounded claim
# counter (scheduler_warp_loop_persistent below), not the CLC envelope: the
# adapter caps the launch at min(envelope, SMs / CGA_SIZE) and the setup kernel
# publishes the live unit total the claims stop at.  The declaration is what
# arms that cap -- a body that runs the claim loop WITHOUT it is launched at the
# full plan-time envelope, the counter starts at or past the live total, and no
# CTA ever claims a second unit (the claim loop is then dead code and every
# unit past the live total is a dead initial unit).  Read by the adapter only:
# the cubin is unchanged by it.
THD_PERSISTENT = True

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
# factory; the 14-arg setup kernel (metadata + per-sequence O descriptors +
# the packed-total-clamped K/V descriptors + the persistent scheduler's live
# total and claim counter), TENSOR_MAP_QWORDS and the setup block size from the
# shared THD helper.  Gated by CFG.THD_VARLEN (folds out otherwise).  Served at
# cga1 (the row's cgas_by_d_shape for d256 MXFP8); the cga2 arm traces but is
# untested.  seq_kv_lens is overloaded as the THD metadata buffer the shared
# decode reads (int32 len 4B+4, tile_dsl/thd.py): [0..B-1]=seq_kv_lens
# [B..2B]=cu_q(B+1) [2B+1..3B+1]=cu_k(B+1) [3B+2..4B+1]=batch_remap(B)
# [4B+2]=live units [4B+3]=claim counter; o_desc_words holds B+3 descriptor
# slots: [0..B-1] per-sequence O, [B] the never-built dead-unit pad slot,
# [B+1] / [B+2] the packed-total-clamped K / V maps.
# MXFP8-only: _thd_sf_tile_bases returns the per-sequence SF-tile prefix bases
# (cu_sf_q_base / cu_sf_k_base) for the packed scale-factor layout.
from cudnn.sdpa.fwd.kernels.thd_helpers import build_thd_meta_o_descs_kernel as _build_thd_meta_o_descs_kernel, TENSOR_MAP_QWORDS, THD_SETUP_THREADS

from cudnn.sdpa.fwd.kernels.thd_origins import build_thd_origins, origin_map_ptr, origin_tensors, origin_tma_slice
from cudnn.frost.tile_dsl.thd import thd_port_origin, exit_if_dead_thd_cluster

_TENSOR_MAP_QWORDS = TENSOR_MAP_QWORDS
_dispatch_decode_initial = _sdpa_h.dispatch_decode_initial
_dispatch_decode_payload = _sdpa_h.dispatch_decode_payload
_thd_tma_offsets = _sdpa_h.thd_tma_offsets
_thd_sf_tile_bases = _sdpa_h.thd_sf_tile_bases


# Kernel TMEM layout (TOTAL=576 Rubin cap; Stats parked outside S_acc/O range,
# P aliases S_acc tail, SF cols between O accumulator and Stats).
@dataclass(frozen=True)
class KernelTmemLayout:
    TOTAL_COLS: int = 576

    S_ACC_EVEN_OFF: int = 0
    S_ACC_ODD_OFF: int = 128

    P_EVEN_OFF: int = 96
    P_ODD_OFF: int = 224

    O_OFF: int = 256

    SF_Q_OFF: int = 512
    SF_K_OFF: int = 512 + SF_TMEM_COLS_Q
    SF_P_OFF: int = 512 + SF_TMEM_COLS_Q + SF_TMEM_COLS_K
    SF_V_OFF: int = 512 + SF_TMEM_COLS_Q + SF_TMEM_COLS_K + SF_TMEM_COLS_P

    STATS_OFF: int = 544


LAYOUT = KernelTmemLayout()
assert LAYOUT.SF_V_OFF + SF_TMEM_COLS_V <= LAYOUT.STATS_OFF, "TMEM SF region collides with Stats — re-check SF_*_TMEM_COLS"


# BARRIER TABLE -- the THD port's DELTA (cga1; every other row: make_d256_bars,
# plus the two gate rows in the EPILOGUE_FUSION_SEAM(smem) block of _kernel).
# The port adds NO mbarrier and changes NO init count: it changes WHO arrives
# on the two scheduler rings and adds one PATH (the dead unit) that must
# advance every ring the epilogue drains (P14).  Lane arithmetic written out
# for CGA_SIZE = CTA_MMA = 1, the only width the row serves THD at.
#
# mb_scheduler[s], s < SCHEDULER_STAGES    init CFG.ONE_LANE = 1    scope LOCAL
#     dense (the CLC scheduler loop): ONE elected lane of the first CTA's scheduler
#     warp arms arrive_expect_tx(16) and the CLC try_cancel response delivers
#     the 16 payload bytes -> 1 arrive + 16 tx per phase.  THD (the persistent
#     claim-counter scheduler loop): at cga1 the cga_size > 1 expect_tx arm
#     FOLDS OUT; the first CTA's elected lane (`if nvvm.elect_sync() and
#     is_cga_first_cta`) claims uid = atomicAdd(meta[4B+3]), compares it with
#     live = meta[4B+2], writes the 4-word payload through ordinary SMEM and
#     fires ONE plain nvvm.mbarrier_arrive -> SUM(issuing lanes) 1 == init 1.
#     Consumer: the scheduler warp's own PipelineState.start() (phase 0,
#     wait-then-arrive) reads is_valid; the five role warps wait the same
#     ring before read_clc_payload -- unchanged by the port.
# mb_read_tile_id[s], s < SCHEDULER_STAGES    init CFG.READ_TILE_ARRIVERS    scope LOCAL
#     read_tile_id_arrive(mb, CGA_SIZE) at cga1 = `if nvvm.elect_sync():
#     nvvm.mbarrier_arrive(mb)`: ONE lane per calling WARP.  Calling warps per
#     work item: TMALDG (1) + TMASTG (1) + MMA (1) + softmax
#     (SOFTMAX_WARPGROUPS * SOFTMAX_WG_WARPS = 4) + correction (CORRECTION_WARPS
#     = 4) = 11 == CFG.READ_TILE_ARRIVERS = config_sm107._d256_read_tile_arrivers(1)
#     = ((1*4)+4+2)*1 + 1 = 11, pinned against this body by
#     _validate_warp_layout.  The credit for slot 0 fires right after the
#     INITIAL blockIdx decode, which is what lets the scheduler's first
#     wait(mb_read_tile_id[0], phase 0) return -- identical in both loops, so
#     the bootstrap is untouched.  Consumer: the scheduler warp's top-of-
#     iteration wait -- unchanged.  (A module-level MXFP8-specific arriver
#     "override" used to sit here: defined, never read -- dead code that
#     happened to equal 11 at cga1 and would have said 22 against the
#     config's 21 at cga2.  The live count is the config's, and only it.)
# dead-unit path (no mbar): batch_idx == n_batch, the sentinel the shared
#     _thd_decode returns for the over-launched persistent grid's units
#     u >= live (THD_PERSISTENT = True above: the adapter sizes the grid at
#     units = min(envelope, resident), so initial units are dead only while
#     the live total is below the resident CTA count); the persistent loop's
#     valid = 0 handout ends each CTA.  Every role runs the
#     SAME iteration protocol as a live unit: _resolve_seqlen_kv(meta,
#     n_batch, ...) reads meta[n_batch] = cu_q[0] = 0, so _bounds_for_tile
#     yields an EMPTY KV range -- this IS the s_kv = 0 sequence path
#     (_kv_empty), whose ring advances the body already carries (P14:
#     empty_mainloop / bmm2_done[0] / stat_full + stat_empty / o_full +
#     o_empty / tmastg_go / q_o_alias all fire exactly once per tile, empty
#     tiles included).  The O store is SKIPPED by `if batch_idx < n_batch:`
#     in the TMA-STG warp (descriptor slot n_batch is the never-built pad
#     slot), and the Stats / amax row predicate folds `batch_idx < n_batch` in
#     explicitly (its per-sequence length cu[2B+1] - cu[2B] = cu_k[0] - cu_q[B]
#     <= 0 already excludes every row; the explicit term is the written-down
#     guard, as in the per-tensor FP8 sibling).


_SWZ_ENUM = {128: 2, 64: 4, 32: 6}
SMEM_LAYOUT_Q = _SWZ_ENUM[CFG.Q_SWZ_BYTES]
SMEM_LAYOUT_K = _SWZ_ENUM[CFG.K_SWZ_BYTES]
SMEM_LAYOUT_V = _SWZ_ENUM[CFG.V_SWZ_BYTES]
SMEM_LAYOUT_O = _SWZ_ENUM[CFG.O_SWZ_BYTES]
SMEM_LAYOUT_QKO = SMEM_LAYOUT_Q

# SF SmemDesc — no swizzle, leading=16, stride=128 (utccp_32x128b_warpx4).
SMEM_LAYOUT_SF = 0
SF_LEADING_BYTE_OFFSET = 16
SF_STRIDE_BYTE_OFFSET = 128

_O_SWZ_B = {128: 3, 64: 2, 32: 1}[CFG.O_SWZ_BYTES]
_O_SMEM_SWIZZLE = cutlass.Swizzle(_O_SWZ_B, 4, 3)

# == EPILOGUE_FUSION_SEAM(cfg) ==
# GATE tile geometry: its OWN, from GATE_BPE -- NEVER from O's e4m3 geometry.
# The gate is bf16 (2 B/elem) while O may be e4m3 (1 B/elem): a 256-wide bf16
# row is 512 B = FOUR s128b subtiles of 64 elems, the e4m3 O row is 256 B = two
# subtiles of 128.  With a bf16 O the two geometries coincide (4 x 64), so a
# mis-derivation from BPE_O / O_SWZ_BYTES would pass every bf16-O test and fail
# only e4m3-O (frost-gotchas: "a fused operand whose dtype differs from the
# OUTPUT's cannot share the output's SMEM offset / swizzle / subtile walk").
#
# The gate dtype is pinned bf16 here (TemplateParams carries no gate dtype; the
# MXFP8 engine row claims epilogue_gate_dtypes={BFLOAT16}); CFG.GATE_BPE is the
# config's byte width of the same fact, so the pair is tripwired below.
#
# gateTmaTransactionBytes has NO CTA_MMA factor (contrast qTmaTransactionBytes
# above): the gate is loaded with cta_group=1 -> cp.async.bulk.tensor.shared::cta,
# every byte lands on THIS CTA's mbar (P9's leader routing is the cta_group::2
# tensor form only), and each CTA owns its full-width 128-row Q block.
GATE_STORAGE_DTYPE = cutlass.BFloat16
if CFG.EPILOGUE_GATE and CFG.GATE_BPE != GATE_STORAGE_DTYPE.width // 8:
    raise ValueError(f"{__name__}: the epilogue gate is bf16 (2 B) in this body; CFG.GATE_BPE={CFG.GATE_BPE} disagrees")
_GG = gate_geometry(CFG, gate_bpe=CFG.GATE_BPE, swz_enum=_SWZ_ENUM)
gateBufferElems = _GG.buffer_elems  # TILES_Q * TILE_M * TILE_O = 32768 elems
gateTmaTransactionBytes = _GG.tx_bytes  # 64 KiB, all to this CTA's mbar
# Swizzle(3, 4, 3): s128b TMA writes it (job 1: match the descriptor) AND lanes
# read it at a per-lane stride of 64 elems x 2 B = 128 B = one full bank cycle,
# so an unswizzled tile would be a 32-way conflict (job 2; MBase + SShift = 7 =
# log2(128 B), frost-kernels.md S5).  Both jobs met by the same swizzle.
SMEM_LAYOUT_GATE = _GG.layout_enum
_GATE_SMEM_SWIZZLE = _GG.smem_swizzle

LEADING_BYTE_OFFSET_QK = 0
STRIDE_BYTE_OFFSET_QK = 8 * CFG.Q_SWZ_BYTES

_CORE_MATRIX_ROWS = 8
_V_PC_COLS = CFG.TILE_O // CFG.CTA_MMA
# leading_byte_offset = 0 when (TILE_O/CTA_MMA)/8 <= 8 else TILE_N*V_SWZ_BYTES
LEADING_BYTE_OFFSET_PV = 0 if (_V_PC_COLS // _CORE_MATRIX_ROWS) <= 8 else CFG.TILE_N * CFG.V_SWZ_BYTES
STRIDE_BYTE_OFFSET_PV = 8 * CFG.V_SWZ_BYTES

NUM_KPHASES_PV = CFG.TILE_N // _MXFP8_TILE_K_HW
NUM_KPHASES_PV_PER_CHUNK = NUM_KPHASES_PV // CFG.N_BMM2_CHUNKS

SF_V_COLS_PER_NBLOCK = SF_NUM_BLOCKS_K_BMM2 * SF_REGISTERS_PER_BLOCK


# === Kernel entry ===


@cute.kernel
def _kernel(
    tma_q_desc: cutlass.GridConstant[tmap.TensorMap],
    tma_k_desc: cutlass.GridConstant[tmap.TensorMap],
    tma_v_desc: cutlass.GridConstant[tmap.TensorMap],
    tma_o_desc: cutlass.GridConstant[tmap.TensorMap],
    # == EPILOGUE_FUSION_SEAM(kernel_params) ==
    # A LOAD descriptor over the bf16 gate tensor (its own box + swizzle, _GG).
    # Always a valid tensor map: the gate-off compile aliases it to tma_o_desc
    # rather than passing None, so the GridConstant never has to be Optional;
    # CFG.EPILOGUE_GATE (and the None-specialized gate_tensor below) fold the
    # feature in or out.  _host calls _kernel POSITIONALLY, so inserting here is
    # safe; seq_q_lens_addr stays the last POSITIONAL parameter (the paged block
    # tables after it are keyword-only in effect).
    tma_gate_desc: cutlass.GridConstant[tmap.TensorMap],
    tma_q_sf_desc: cutlass.GridConstant[tmap.TensorMap],
    tma_k_sf_desc: cutlass.GridConstant[tmap.TensorMap],
    tma_v_sf_desc: cutlass.GridConstant[tmap.TensorMap],
    lse_tensor: Optional[cute.Tensor],
    # FROST's MXFP8 ABI puts amax_o RIGHT AFTER lse (position 9).  None-specialized
    # when compile(has_amax=False): the |o| fold and the atomicMax fold out under
    # const_expr(amax_o_tensor is not None), the way a None lse_tensor folds the
    # Stats store out.
    amax_o_tensor: Optional[cute.Tensor],
    sinks_tensor: cute.Tensor,
    seq_kv_lens_tensor: cute.Tensor,
    o_desc_words: cute.Tensor,
    gate_tensor: Optional[cute.Tensor],
    seqlen_q: cutlass.Int32,
    seqlen_kv: cutlass.Int32,
    n_q_supers: cutlass.Int32,
    n_qh: cutlass.Int32,
    n_batch: cutlass.Int32,
    qh_per_kh: cutlass.Int32,
    scale_softmax_log2: cutlass.Float32,
    seq_q_lens_addr: cutlass.Int64 = 0,
    # Paged KV (PAGED_KV): the (B, max_pages) int32 block tables of K and V (None folds the page walk out); passed by
    # keyword by _host, so seq_q_lens_addr keeps its positional slot.
    block_table_tensor: Optional[cute.Tensor] = None,
    block_table_v_tensor: Optional[cute.Tensor] = None,
    thd_origins: Optional[cute.Tensor] = None,
) -> None:

    if cutlass.const_expr(thd_origins is not None):
        exit_if_dead_thd_cluster(seq_kv_lens_tensor, n_batch, CFG.CGA_M)
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    tidx, _, _ = cute.arch.thread_idx()

    bidx = cute.arch.block_idx()[0]
    bidy = cute.arch.block_idx()[1]
    bidz = cute.arch.block_idx()[2]

    # Q∪O alias byte-sized to max(Q@BPE, O@BPE_O) — STORAGE_DTYPE is FP8 (1 B)
    # so element count == byte count; BF16/FP16 O (BPE_O=2) would otherwise
    # overflow a qBufferElems-only allocation.
    _QO_ALIAS_ELEMS = max(qBufferElems * CFG.BPE, oBufferElems * CFG.BPE_O)
    sQO_raw = cutlass.Array(STORAGE_DTYPE, _QO_ALIAS_ELEMS, alignment=1024, space=cutlass.AddressSpace.smem)
    sK_raw = cutlass.Array(STORAGE_DTYPE, CFG.STAGES_KV * kBufferElems, alignment=1024, space=cutlass.AddressSpace.smem)
    sV_raw = cutlass.Array(STORAGE_DTYPE, CFG.STAGES_KV * vBufferElems, alignment=1024, space=cutlass.AddressSpace.smem)
    # OUT_STORAGE_DTYPE view of the Q∪O backing — epilogue store offsets then
    # advance in BPE_O units (no-op recast for FP8 output).
    sO_raw = cutlass.Array(sQO_raw.data_ptr(), shape=oBufferElems, dtype=OUT_STORAGE_DTYPE)

    # SF buffers Int8 alignment=1024; Q_SF/P_SF single-stage.
    sQ_SF_raw = cutlass.Array(cutlass.Int8, SF_SMEM_SIZE_Q, alignment=1024, space=cutlass.AddressSpace.smem)
    sK_SF_raw = cutlass.Array(cutlass.Int8, CFG.STAGES_KV * SF_SMEM_SIZE_K, alignment=1024, space=cutlass.AddressSpace.smem)
    sP_SF_raw = cutlass.Array(cutlass.Int8, SF_SMEM_SIZE_P, alignment=1024, space=cutlass.AddressSpace.smem)
    sV_SF_raw = cutlass.Array(cutlass.Int8, CFG.STAGES_KV * SF_SMEM_SIZE_V, alignment=1024, space=cutlass.AddressSpace.smem)

    sQ = SmemTile(
        base=sQO_raw,
        elems_per_stage=qBufferElems,
        stages=1,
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
    # sO shares backing with sQ (Q∪O alias) — OUT_STORAGE_DTYPE view for BPE_O offsets.
    sO = SmemTile(
        base=sO_raw,
        elems_per_stage=oBufferElems,
        stages=1,
        leading_byte_offset=0,
        stride_byte_offset=0,
        layout=SMEM_LAYOUT_O,
        tma_loads_per_tile=TMA_O_ITERS_HOST,
        tma_granu_elems=TMA_O_GRANU_ELEMS_HOST,
        tma_subtile_stride_elems=CFG.TILE_M * TMA_O_GRANU_ELEMS_HOST,
        desc_version=DESC_VERSION,
    )

    sQ_SF = SmemTile(
        base=sQ_SF_raw,
        elems_per_stage=SF_SMEM_SIZE_Q,
        stages=1,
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
        stages=1,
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

    # == EPILOGUE_FUSION_SEAM(smem) ==
    # GATE staging tile.  Allocated AFTER sV_SF_raw -- the LAST scale-factor
    # slab -- and BEFORE tmem_ptr_i32 / the scheduler arrays / the bars' own
    # allocations (harmless: none of those is an MMA/UTCCP operand).  The order
    # relative to the SF tiles is LOAD-BEARING (PR-B D7): this module pins
    # DESC_VERSION=0, so every descriptor-fed slab (sQO, sK, sV and the four SF
    # slabs) must start under the 256 KiB version-0 window, and a 64 KiB gate
    # declared BEFORE the SF tiles with a bf16 O at STAGES_KV=2 would put sQ_SF
    # at exactly 64 + 64 + 64 + 64 KiB = 262144 -> the SF descriptor wraps and
    # the UTCCP copies Q data as scale factors (LSE = +inf, O = NaN).  Declared
    # here, the gate moves nothing _LAST_SF_TILE_START sums.  TMA-written and
    # lane-read, never a descriptor-fed operand, so its own start address is
    # unconstrained.  SMEM: +64 KiB -> ~230 KiB (e4m3 O) / ~262 KiB (bf16 O) at
    # STAGES_KV=2, inside the 320 KiB usable carveout; config_sm107._validate_smem
    # carries the SF and gate terms and raises on a depth that does not fit.
    #
    # BARRIER TABLE -- the two rows this feature adds (the rest: make_d256_bars)
    # ---------------------------------------------------------------------
    # mb_gate_full   producer TMA_LOAD   scope LOCAL   ISSUING LANES: 1
    #     arrive(n_bytes=gateTmaTransactionBytes, pred=nvvm.elect_sync()) from
    #     the TMA-LDG warp (one warp) -> exactly one lane x 1 call/tile = 1.
    #     init = CFG.ONE_LANE = 1.  SUM(issuing lanes) 1 == init 1.  OK.
    #     Bytes: _GG.tma_iters (4) cta_group=1 subtile copies of TILE_M x 64
    #     bf16 = 16 KiB each, all to THIS CTA's mbar, summing to the 64 KiB
    #     expect_tx (tma_load_tile elects per subtile internally; the pred on
    #     the arrive is the caller's ONE gate -- no enclosing elect, P3/P16).
    #     The SF loads ride mb_q/k/v_full, NOT this bar: the gate's expect_tx
    #     carries no SF bytes and the SF expect_tx carry no gate bytes.
    #     Consumer: the correction warpgroup, all 128 lanes wait, phase 0
    #     (wait-then-arrive, P2), ONE wait per tile before the chunk loop.
    # mb_gate_empty  producer THREAD     scope LOCAL   ISSUING LANES: 128
    #     bare .arrive() from every correction lane once per tile, after the
    #     last gate LDS -- no elect, exactly like this warpgroup's mb_o_full
    #     arrive (THREAD has no pred= path; barrier.py raises on one).
    #     init = CFG.CORR_LANES = 128.  SUM(issuing lanes) 4 warps x 32 = 128
    #     == init 128.  OK.  Consumer: the TMA-LDG warp, ONE wait per tile at
    #     the TOP of its iteration, phase PRE-ARMED at 1 (P5b) so tile 0 needs
    #     no bootstrap arrive.
    #     Balance (P14): the load is issued on BOTH arms of the empty-mainloop
    #     branch, and the epilogue (which consumes mb_stat_full on EVERY tile,
    #     empty-KV and padded-Q-trimmed included) waits full / arrives empty
    #     on EVERY tile -> exactly one wait and one arrive per tile on both bars
    #     at every shape.  Both LOCAL (no DSMEM arrive, no multicast commit) ->
    #     no P15 drain owed at exit; the mb_tmem_dealloc exit path is untouched.
    # Rows the splices TOUCH but do not change (counts unchanged):
    #     mb_q_o_alias  THREAD  init ONE_LANE: the pre-armed mb_gate_empty wait
    #         sits right after its wait+flip at the top of the TMA-LDG iter; no
    #         arrive added.  mb_tmastg_go THREAD init ONE_LANE: still fires once
    #         per tile after both arms.  mb_stat_full/empty, mb_o_full[chunk] /
    #         mb_o_empty: untouched (the gate LDS reads sGate, not sO).
    sGate_raw = (
        cutlass.Array(GATE_STORAGE_DTYPE, gateBufferElems, alignment=1024, space=cutlass.AddressSpace.smem) if cutlass.const_expr(CFG.EPILOGUE_GATE) else None
    )
    sGate = (
        SmemTile(
            base=sGate_raw,
            elems_per_stage=gateBufferElems,
            stages=1,
            leading_byte_offset=0,
            stride_byte_offset=0,
            layout=SMEM_LAYOUT_GATE,
            tma_loads_per_tile=_GG.tma_iters,
            tma_granu_elems=_GG.tma_granu_elems,
            tma_subtile_stride_elems=CFG.TILE_M * _GG.tma_granu_elems,
            desc_version=DESC_VERSION,
        )
        if cutlass.const_expr(CFG.EPILOGUE_GATE)
        else None
    )

    # == EPILOGUE_FUSION_SEAM(bars) ==
    bars = make_d256_bars(CFG, N_O_CHUNKS=N_O_CHUNKS, epilogue_gate=bool(CFG.EPILOGUE_GATE))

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

    if warp_idx == 0:
        if nvvm.elect_sync():
            # Init counts baked into make_d256_bars(...); kernel calls .init()
            # per stage.  range_constexpr keeps loop vars Python int.
            bars.mb_q_full.init()
            bars.mb_q_o_alias.init()
            bars.mb_tmastg_go.init()
            for p in cutlass.range_constexpr(2):
                bars.mb_bmm1_done[p].init()
                bars.mb_bmm2_done[p].init()
                for c in cutlass.range_constexpr(CFG.N_BMM2_CHUNKS):
                    bars.mb_bmm2_ready[p * CFG.N_BMM2_CHUNKS + c].init()
            bars.mb_stat_full.init()
            bars.mb_stat_empty.init()
            for chunk in cutlass.range_constexpr(N_O_CHUNKS):
                bars.mb_o_full[chunk].init()
            bars.mb_o_empty.init()
            for ks in cutlass.range_constexpr(CFG.STAGES_KV):
                bars.mb_k_full[ks].init()
                bars.mb_k_empty[ks].init()
                bars.mb_v_full[ks].init()
                bars.mb_v_empty[ks].init()
            for s in range(CFG.SCHEDULER_STAGES):
                nvvm.mbarrier_init(sched.mb_scheduler.subview(s), CFG.ONE_LANE)
                # MXFP8 quiet warp matches FP8 minimal — keep CFG arriver count.
                nvvm.mbarrier_init(sched.mb_read_tile_id.subview(s), CFG.READ_TILE_ARRIVERS)
            bars.mb_empty_mainloop.init()
            bars.mb_tmem_dealloc.init()
            # == EPILOGUE_FUSION_SEAM(init) ==
            # Same single warp, same elected lane as every init above (P4).
            if cutlass.const_expr(CFG.EPILOGUE_GATE):
                bars.mb_gate_full.init()
                bars.mb_gate_empty.init()

            # Bootstrap pre-armed so first wait passes immediately (no prior O).
            bars.mb_q_o_alias.arrive()

    # P_SF SMEM fill with 0x7F (E8M0 1.0) — MUST precede cga_arrive/cga_wait
    # so both cga2 peers see filled SMEM before any cta_group::2 MMA.
    _SF_P_ITERS = (SF_SMEM_SIZE_P + CFG.THREADS_PER_CTA - 1) // CFG.THREADS_PER_CTA
    for _i in cutlass.range_constexpr(_SF_P_ITERS):
        _off = tidx + cutlass.Int32(_i * CFG.THREADS_PER_CTA)
        if _off < cutlass.Int32(SF_SMEM_SIZE_P):
            sP_SF_raw.subview(_off).store(cutlass.Int8(0x7F))

    # The fill above is a generic-proxy SMEM store that tcgen05.cp (async proxy)
    # reads; fence_mbarrier_init orders mbarrier init and barrier_cta_sync is a
    # CTA barrier -- neither publishes the stores to the async proxy
    # (frost-tile-dsl.md S1).  Without it a first launch can copy a
    # partially-visible scale-factor tile and pass on the second.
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
    sf_mcast_mask = cutlass.Int16(3) if cutlass.const_expr(CFG.CTA_MMA == 2) else cutlass.Int16(0)
    is_leader = cta_in_pair == cutlass.Int32(0)

    # Warp layout: 0..3 softmax wg, 4..7 correction, 8 MMA, 9 TMALDG,
    # 10 TMASTG, 11 scheduler.
    # Service roles form one warpgroup and must release at one common
    # instruction before branching into MMA, load, store and scheduler.
    if warp_idx >= CFG.MMA_WARP_ID:
        nvvm.setmaxregister(CFG.OTHER_REGS, nvvm.SetMaxRegisterAction.DECREASE)

    if warp_idx >= CFG.SOFTMAX_WG0_BASE and warp_idx < CFG.SOFTMAX_WG0_BASE + CFG.SOFTMAX_WG_WARPS:
        nvvm.setmaxregister(CFG.SOFTMAX_REGS, nvvm.SetMaxRegisterAction.INCREASE)
        _softmax_warp_group(
            seqlen_q=seqlen_q,
            seqlen_kv=seqlen_kv,
            scale_log2=scale_softmax_log2,
            tmem_ptr_i32=tmem_ptr_i32,
            bars=bars,
            sched=sched,
            lse_tensor=lse_tensor,
            has_lse=lse_tensor is not None,
            amax_o_tensor=amax_o_tensor,
            sinks_tensor=sinks_tensor,
            seq_kv_lens_tensor=seq_kv_lens_tensor,
            seq_q_lens_addr=seq_q_lens_addr,
            n_q_supers=n_q_supers,
            n_qh=n_qh,
            n_batch=n_batch,
            leader_cta_id=leader_cta_id,
            cta_in_pair=cta_in_pair,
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
            sinks_tensor=sinks_tensor,
            seq_kv_lens_tensor=seq_kv_lens_tensor,
            seq_q_lens_addr=seq_q_lens_addr,
            n_q_supers=n_q_supers,
            n_qh=n_qh,
            n_batch=n_batch,
            leader_cta_id=leader_cta_id,
            cta_in_pair=cta_in_pair,
            cta_id_x=cta_id_x,
            # == EPILOGUE_FUSION_SEAM(dispatch_corr) ==
            sGate=sGate,
            thd_origins=thd_origins,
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
            )

    elif warp_idx == CFG.TMALDG_WARP_ID:
        nvvm.prefetch_tensormap(tma_q_desc.get_ptr())
        nvvm.prefetch_tensormap(tma_k_desc.get_ptr())
        nvvm.prefetch_tensormap(tma_v_desc.get_ptr())
        nvvm.prefetch_tensormap(tma_q_sf_desc.get_ptr())
        nvvm.prefetch_tensormap(tma_k_sf_desc.get_ptr())
        nvvm.prefetch_tensormap(tma_v_sf_desc.get_ptr())
        # == EPILOGUE_FUSION_SEAM(dispatch_tmaldg) ==
        if cutlass.const_expr(CFG.EPILOGUE_GATE):
            nvvm.prefetch_tensormap(tma_gate_desc.get_ptr())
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
            tma_gate_desc=tma_gate_desc,
            sGate=sGate,
            o_desc_words=o_desc_words,
            block_table_tensor=block_table_tensor,
            block_table_v_tensor=block_table_v_tensor,
            thd_origins=thd_origins,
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
        )

    else:  # warp_idx == CFG.SCHED_WARP_ID
        is_cga_first_cta = cta_id_x == cutlass.Int32(0)
        if cutlass.const_expr(CFG.THD_VARLEN):
            # THD: persistent grid + the device claim counter in the 4B+4
            # metadata's last two slots.  The dense CLC path hands out tiles
            # against a grid that is the persistent cluster count, not the work
            # list, so every tile->unit mapping is off without this.
            scheduler_warp_loop_persistent(
                sched,
                CFG.SCHEDULER_STAGES,
                is_cga_first_cta,
                seq_kv_lens_tensor,
                cutlass.Int32(4) * n_batch + cutlass.Int32(3),
                cutlass.Int32(4) * n_batch + cutlass.Int32(2),
                CGA_SIZE,
                CFG.CGA_M,
            )
        else:
            scheduler_warp_loop(sched, CFG.SCHEDULER_STAGES, is_cga_first_cta, CGA_SIZE)


_kernel.set_name_prefix("cudnn", remove_cutlass_symbol=True)
_kernel.set_name_prefix(f"cudnn_{_implementation_contract.NAME}", remove_cutlass_symbol=True)


# === TMA-LDG warp group ===


# Only the common dense CLC path has a single scheduler publisher.
# THD/predecode retains local schedulers and broadcast credits.
if not CFG.THD_VARLEN:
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
    """TMA coordinates of KV tile ``kv_tile``: (k_row, k_page, k_sf_tile, v_row, v_page, v_sf_tile).  V's columnwise
    SF group (``v_page * n_kh + kv_head_idx`` under paging, ``tma_batch * n_kh + kv_head_idx`` dense) is formed at the
    call site.  Dense graphs use the batch as the page (today's expressions, so the dense trace is unchanged)."""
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
    # Epilogue gate (appended, called by keyword): None when CFG.EPILOGUE_GATE=0.
    tma_gate_desc=None,
    sGate=None,
    # THD (appended, called by keyword): the setup kernel's descriptor array -- slots
    # n_batch+1 / n_batch+2 hold the packed-total-clamped K / V maps this warp
    # loads through.  None on the dense build (the static GridConstant maps serve).
    o_desc_words=None,
    # Paged KV (appended, called by keyword): None when PAGED_KV is off.
    block_table_tensor=None,
    block_table_v_tensor=None,
    thd_origins: Optional[cute.Tensor] = None,
):
    """Q/K/V/SF TMA loads with cga2 SF split-half multicast.

    Per-tile SF TMA loads ride the SAME mb_q/k/v_full mbar — SF expect_tx
    adds Q_SF_EXPECT_BYTES / K_SF_EXPECT_BYTES / V_SF_EXPECT_BYTES.  Under
    cga2 each peer pulls HALF of K_SF / V_SF via bulk_copy_multicast
    (mcast=Int16(3) distributes the half to both peers).  With the epilogue
    gate it also stages one bf16 gate tile per tile (after the KV loop -- the
    one load with slack goes LAST in the TMA queue); the gate rides its OWN
    mbar (mb_gate_full), never the SF-carrying mb_q/k/v_full.
    """
    q_o_alias_phase = cutlass.Int32(0)
    kv_state = PipelineState.start(phase=1)
    # == EPILOGUE_FUSION_SEAM(tmaldg_state) ==
    # mb_gate_empty consumer phase, PRE-ARMED at 1 (P5b): tile 0's staging
    # buffer is untouched, so the first wait must return with no producer arrive.
    gate_empty_phase = cutlass.Int32(1)
    # REGISTER NOTE (measured 2026-09-15, sm_107a trace-compile on the A100 box,
    # b=2 h=8 hkv=2 s=512, bf16 O, has_amax; re-measured by the S7 fixer with the
    # same result): the GATED module's SASS carries 25 STL/LDL (11 STL + 14 LDL)
    # against the ungated 6 (3 + 3); the f16 / per-tensor fp8 gated bodies
    # stay at their ungated 6.  WHAT the words are: the initial tile coordinates
    # SR_CTAID.{X,Y,Z} (sched.bid{x,y,z}_init), stored at kernel ENTRY -- before
    # any role's USETMAXREG.DEALLOC -- into three local slots that the 40-register
    # roles refill and re-spill: this warp 8x inside the KV loop, right after the
    # ring waits, feeding the UTMALDG coordinate URs; plus the TMA-STG and
    # scheduler regions; 0 in the gate math (the correction warps' gate chunk).
    # WHY: the refill sites also carry MOV.SPILL UR -> R (5 gated vs
    # 0 ungated), so the pressure starts in the UNIFORM register file --
    # the gate adds a 64-bit descriptor address and keeps head_idx / q_row /
    # tma_batch live across the whole KV loop for the after-the-loop issue -- and
    # cascades into the 40-reg vector budget.  The split IS applied
    # (USETMAXREG.TRY_ALLOC 0xf0 + five DEALLOC 0x60 / 0x28 in the sm_107a SASS,
    # so the 40 is real; frost-gotchas asked whether SDPA kernels emit it -- they
    # do).  Three levers were tried and none moved it, so do not retry them:
    # OTHER_REGS 40 -> 48 on all four roles (still 25 -- consistent with the UR
    # file being the binding one; setmaxnreg governs vector registers only),
    # rematerializing `tma_gate` at the two issue sites (still 25 -- LLVM hoists it
    # back), issuing the gate load BEFORE the KV loop (23, and -2.4 % on the fp8
    # sibling for the queue order).  Correctness is unaffected (Rubin e2e green);
    # the cost is an L1-resident local refill per KV iteration on a warp that
    # mostly waits on mbarriers -- UNMEASURED: quantify on the perf node (gated vs
    # ungated MXFP8, and vs the gated fp8 kernel) before spending more on it.
    # Untried: shrinking this warp's UNIFORM live set (seven descriptor
    # addresses, the cga1 SF peer offsets), or issuing the gate from the TMA-STG
    # warp, which holds the same coordinates for the O store and idles through the
    # mainloop (a barrier-table change: mb_gate_full/_empty move roles).

    if cutlass.const_expr(thd_origins is not None):
        tma_q = lambda d, h, r, b: origin_tma_slice(o_desc_words, 1, n_batch, b, d, h, r)  # noqa: E731
        tma_k = lambda d, h, r, b: origin_tma_slice(o_desc_words, 2, n_batch, b, d, h, r)  # noqa: E731
        tma_v = lambda d, h, r, b: origin_tma_slice(o_desc_words, 3, n_batch, b, d, h, r)  # noqa: E731
    else:
        tma_q = GmemTileTma(tma_q_desc)
    tma_gate = GmemTileTma(tma_gate_desc) if cutlass.const_expr(CFG.EPILOGUE_GATE) else None
    if cutlass.const_expr(thd_origins is None and CFG.THD_VARLEN):
        # THD: K/V ride the setup kernel's packed-total-CLAMPED runtime
        # descriptors (o_desc_words slots n_batch+1 / n_batch+2).  The plan-time
        # descriptors describe the buffer's CAPACITY, so the last sequence's
        # tile-tail would read caller-owned bytes past cu_k[B]; a NaN there wipes
        # the tile through BMM2 (0 * NaN == NaN).  Clamped, those rows are
        # TMA-OOB and land as EXACT ZEROS.  The SF loads keep their static
        # GridConstant maps: a tile-tail SF row past the live total reads the
        # producer's zero-filled slack (never past the bound buffer: every SF
        # coordinate stays below cu_sf[B], and the clamped V tail multiplies
        # those scales by exact zeros).
        _k_rt_ptr = (o_desc_words.iterator.raw_ptr() + (n_batch + cutlass.Int32(1)) * cutlass.Int32(_TENSOR_MAP_QWORDS)).tospace(cutlass.AddressSpace.generic)
        _v_rt_ptr = (o_desc_words.iterator.raw_ptr() + (n_batch + cutlass.Int32(2)) * cutlass.Int32(_TENSOR_MAP_QWORDS)).tospace(cutlass.AddressSpace.generic)
        # Setup publishes immutable packed-total maps for this launch (one
        # GENERIC -> TENSORMAP release there); each loader warp acquires both
        # maps ONCE before consuming any tile and the per-tile slices pass
        # acquire=False (the hoist every THD kernel carries).
        tma_tensormap_acquire(_k_rt_ptr)
        tma_tensormap_acquire(_v_rt_ptr)
        tma_k = lambda *coords: tma_slice_runtime_desc(_k_rt_ptr, *coords)  # noqa: E731
        tma_v = lambda *coords: tma_slice_runtime_desc(_v_rt_ptr, *coords)  # noqa: E731
    elif cutlass.const_expr(thd_origins is None):
        tma_k = GmemTileTma(tma_k_desc)
        tma_v = GmemTileTma(tma_v_desc)
    tma_q_sf = GmemTileTma(tma_q_sf_desc)
    tma_k_sf = GmemTileTma(tma_k_sf_desc)
    tma_v_sf = GmemTileTma(tma_v_sf_desc)

    # cga2 peer split of the K / V SF slabs -- bytes in SMEM, 128-B rows in the
    # descriptor (sdpa/kernels/_mxfp8_sf.py); the offsets fold to 0 under cga1.
    K_SF_SPLIT = sf_peer_split(SF_SMEM_SIZE_K, CFG.CTA_MMA)
    V_SF_SPLIT = sf_peer_split(SF_SMEM_SIZE_V, CFG.CTA_MMA)
    k_sf_peer_off = cta_in_pair * cutlass.Int32(K_SF_SPLIT.bytes_per_peer)
    v_sf_peer_off = cta_in_pair * cutlass.Int32(V_SF_SPLIT.bytes_per_peer)
    k_sf_peer_row = cta_in_pair * cutlass.Int32(K_SF_SPLIT.rows_per_peer)
    # V's SF descriptor is D-plane-major (host), so the peer split is a plane
    # coord, not a row offset (K, being rowwise, keeps the row form).
    v_sf_peer_plane = cta_in_pair * cutlass.Int32(V_SF_PLANES_PER_PEER)
    n_kh = n_qh // qh_per_kh

    q_super_idx, head_idx, batch_idx = _dispatch_decode_initial(
        sched.bidx_init,
        sched.bidy_init,
        sched.bidz_init,
        cta_in_pair,
        n_q_supers,
        n_qh,
        n_batch,
        seq_kv_lens_tensor,
    )
    kv_head_idx = cute.arch.make_warp_uniform(head_idx // qh_per_kh)
    q_row_base = cute.arch.make_warp_uniform(q_super_idx * cutlass.Int32(CFG.TILES_Q * CFG.TILE_M))
    # THD packed-tensor seq offsets (fold to (0,0,batch_idx) dense); SF-tile bases
    # fold to (0,0) dense.
    q_seq_off, kv_seq_off, tma_batch = _thd_tma_offsets(seq_kv_lens_tensor, batch_idx, n_batch)
    if cutlass.const_expr(thd_origins is not None):
        q_seq_off, kv_seq_off = cutlass.Int32(0), cutlass.Int32(0)
    cu_sf_q_base, cu_sf_k_base = _thd_sf_tile_bases(seq_kv_lens_tensor, batch_idx, n_batch)

    if cutlass.const_expr(CFG.MASK_FLAGS == 0):
        kv_left = cutlass.Int32(0)
        kv_right = seqlen_kv // cutlass.Int32(CFG.TILE_N)
    else:
        eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
        eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
        bounds_init = _bounds_for_tile(q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx)
        kv_left = bounds_init.left
        kv_right = bounds_init.right

    # eff_seqlen_kv exists here because PAGED_KV implies MASK_PADDED (config / mismatch backstops).
    n_pages_b = cutlass.Int32(0)
    first_page_b = cutlass.Int32(0)
    if cutlass.const_expr(PAGED_KV):
        n_pages_b = (eff_seqlen_kv + cutlass.Int32(PAGE_SIZE - 1)) // cutlass.Int32(PAGE_SIZE)
        first_page_b = swa_first_page(eff_seqlen_q, eff_seqlen_kv, CFG.WINDOW_LEFT, CFG.MASK_FLAGS, PAGE_SIZE, bool(CFG.BOTTOM_RIGHT))

    is_valid_tile = cutlass.Int32(1)
    sched_state = PipelineState.start()

    K_ROW_OFFSET_PEER = cta_in_pair * cutlass.Int32(CFG.TILE_N // CFG.CTA_MMA)
    V_COL_OFFSET_PEER = cta_in_pair * cutlass.Int32(CFG.TILE_O // CFG.CTA_MMA)

    while is_valid_tile > cutlass.Int32(0):
        if cutlass.const_expr(thd_origins is not None):
            tma_tensormap_acquire(origin_map_ptr(o_desc_words, 1, n_batch, batch_idx))
            tma_tensormap_acquire(origin_map_ptr(o_desc_words, 2, n_batch, batch_idx))
            tma_tensormap_acquire(origin_map_ptr(o_desc_words, 3, n_batch, batch_idx))
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE)

        # Wait q_o_alias before clobbering Q∪O with next tile's Q.
        bars.mb_q_o_alias.wait(q_o_alias_phase, spin=SPIN_RING_WAITS)
        q_o_alias_phase = q_o_alias_phase ^ cutlass.Int32(1)

        # == EPILOGUE_FUSION_SEAM(tmaldg_issue) ==
        # The pre-armed mb_gate_empty wait stays at the TOP of the iteration: a
        # pre-armed wait placed mid-iter crash-failed with cudaErrorLaunchFailure
        # on the pre-upstream toolchain (never root-caused).  Free in practice -- the
        # mb_q_o_alias wait above already parks this warp behind the previous
        # tile's O store, which follows the epilogue's gate consume.  The load
        # itself is issued below on BOTH arms of the empty-mainloop branch.
        if cutlass.const_expr(CFG.EPILOGUE_GATE):
            bars.mb_gate_empty.wait(gate_empty_phase, spin=SPIN_RING_WAITS)
            gate_empty_phase = gate_empty_phase ^ cutlass.Int32(1)

        if cutlass.const_expr(CFG.MASK_FLAGS != 0) and (kv_right <= kv_left):
            # Empty mainloop — skip Q/K/V/SF loads; mb_tmastg_go still fires at end-of-iter.
            # The gate tile is still consumed: this tile still runs an epilogue
            # (writing the selected zeros) and still waits mb_gate_full (P14).
            # Q's coordinates; folds to nothing at EPILOGUE_GATE=0.
            issue_gate_load(sGate, tma_gate, bars.mb_gate_full, gateTmaTransactionBytes, head_idx, q_row_base + q_seq_off, tma_batch)
        else:
            q_sf_tile_base = q_row_base // cutlass.Int32(CFG.TILE_M)

            # P9 — cga2 collective TMA routes mbar arrives to leader.
            if cutlass.const_expr(CFG.CTA_MMA == 2):
                bars.mb_q_full.arrive(n_bytes=qTmaTransactionBytes + Q_SF_EXPECT_BYTES, pred=is_leader & nvvm.elect_sync())
            else:
                bars.mb_q_full.arrive(n_bytes=qTmaTransactionBytes + Q_SF_EXPECT_BYTES, pred=nvvm.elect_sync())
            tma_load_tile(
                sQ[0],
                tma_q(cutlass.Int32(0), head_idx, q_row_base + q_seq_off, batch_idx if cutlass.const_expr(thd_origins is not None) else tma_batch),
                bars.mb_q_full.smem_ptr,
                cta_group=CFG.CTA_MMA,
                mcast_mask=tma_mcast_mask,
                acquire=thd_origins is None,
            )
            tma_load_tile(
                sQ_SF[0],
                tma_q_sf(cutlass.Int32(0), cu_sf_q_base + q_sf_tile_base, head_idx, tma_batch, coord_0=cutlass.Int32(0)),
                bars.mb_q_full.smem_ptr,
                cta_group=CFG.CTA_MMA,
                mcast_mask=tma_mcast_mask,
            )

            for kv_loop in cutlass.range(kv_left, kv_right, 1, unroll=1):
                k_row, k_page, k_sf_tile, v_row, v_page, v_sf_tile = _kv_tile_coords(
                    kv_loop, batch_idx, tma_batch, kv_seq_off, cu_sf_k_base, n_pages_b, first_page_b, block_table_tensor, block_table_v_tensor
                )

                bars.mb_k_empty[kv_state.idx].wait(kv_state.phase, spin=SPIN_RING_WAITS)
                if cutlass.const_expr(CFG.CTA_MMA == 2):
                    bars.mb_k_full[kv_state.idx].arrive(n_bytes=kTmaTransactionBytes + K_SF_EXPECT_BYTES, pred=is_leader & nvvm.elect_sync())
                else:
                    bars.mb_k_full[kv_state.idx].arrive(n_bytes=kTmaTransactionBytes + K_SF_EXPECT_BYTES, pred=nvvm.elect_sync())
                tma_load_tile(
                    sK[kv_state.idx],
                    tma_k(cutlass.Int32(0), kv_head_idx, k_row + K_ROW_OFFSET_PEER, batch_idx if cutlass.const_expr(thd_origins is not None) else k_page),
                    bars.mb_k_full[kv_state.idx].smem_ptr,
                    cta_group=CFG.CTA_MMA,
                    mcast_mask=tma_mcast_mask,
                    acquire=not CFG.THD_VARLEN,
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
                    bars.mb_v_full[kv_state.idx].arrive(n_bytes=vTmaTransactionBytes + V_SF_EXPECT_BYTES, pred=is_leader & nvvm.elect_sync())
                else:
                    bars.mb_v_full[kv_state.idx].arrive(n_bytes=vTmaTransactionBytes + V_SF_EXPECT_BYTES, pred=nvvm.elect_sync())
                tma_load_tile(
                    sV[kv_state.idx],
                    tma_v(V_COL_OFFSET_PEER, kv_head_idx, v_row, batch_idx if cutlass.const_expr(thd_origins is not None) else v_page),
                    bars.mb_v_full[kv_state.idx].smem_ptr,
                    cta_group=CFG.CTA_MMA,
                    mcast_mask=tma_mcast_mask,
                    acquire=not CFG.THD_VARLEN,
                )
                tma_load_tile(
                    sV_SF[kv_state.idx].shifted(v_sf_peer_off),
                    tma_v_sf(cutlass.Int32(0), v_sf_peer_plane, v_sf_tile, v_page * n_kh + kv_head_idx, coord_0=cutlass.Int32(0)),
                    bars.mb_v_full[kv_state.idx].smem_ptr,
                    cta_group=CFG.CTA_MMA,
                    mcast_mask=sf_mcast_mask,
                )

                kv_state = advance(kv_state, CFG.STAGES_KV)

            # Epilogue gate: issued AFTER the kv loop (the TMA engine serves in
            # order; the gate is consumed only in the epilogue, so it goes behind
            # every operand + scale factor the mainloop blocks on -- after_q
            # measured -2.4 % on the fp8 sibling).  Same coordinates as Q.  A
            # tail tile's rows past seqlen_q are TMA zero-filled and still
            # deliver the FULL box's bytes, which is why the expect_tx is the
            # full 64 KiB.  Folds to nothing at EPILOGUE_GATE=0.
            issue_gate_load(sGate, tma_gate, bars.mb_gate_full, gateTmaTransactionBytes, head_idx, q_row_base + q_seq_off, tma_batch)

        # mb_tmastg_go fires on both normal and empty-mainloop tiles
        if nvvm.elect_sync():
            bars.mb_tmastg_go.arrive()
        nvvm.bar_warp_sync(cute.arch.FULL_MASK)

        wait(sched.mb_scheduler.subview(sched_state.idx), sched_state.phase)
        nxt_q, nxt_hb, nxt_v = read_clc_payload(sched, sched_state.idx * cutlass.Int32(8))
        nxt_q = cute.arch.make_warp_uniform(nxt_q)
        nxt_hb = cute.arch.make_warp_uniform(nxt_hb)
        nxt_v = cute.arch.make_warp_uniform(nxt_v)
        q_super_idx, head_idx, batch_idx = _dispatch_decode_payload(
            nxt_q,
            nxt_hb,
            cta_in_pair,
            n_q_supers,
            n_qh,
            n_batch,
            seq_kv_lens_tensor,
        )
        kv_head_idx = cute.arch.make_warp_uniform(head_idx // qh_per_kh)
        q_row_base = cute.arch.make_warp_uniform(q_super_idx * cutlass.Int32(CFG.TILES_Q * CFG.TILE_M))
        q_seq_off, kv_seq_off, tma_batch = _thd_tma_offsets(seq_kv_lens_tensor, batch_idx, n_batch)
        if cutlass.const_expr(thd_origins is not None):
            q_seq_off, kv_seq_off = cutlass.Int32(0), cutlass.Int32(0)
        cu_sf_q_base, cu_sf_k_base = _thd_sf_tile_bases(seq_kv_lens_tensor, batch_idx, n_batch)
        is_valid_tile = nxt_v & cutlass.Int32(1)
        sched_state = advance(sched_state, CFG.SCHEDULER_STAGES)
        if cutlass.const_expr(CFG.MASK_FLAGS != 0):
            eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
            eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
            bounds_next = _bounds_for_tile(q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx)
            kv_left = bounds_next.left
            kv_right = bounds_next.right
            if cutlass.const_expr(PAGED_KV):
                n_pages_b = (eff_seqlen_kv + cutlass.Int32(PAGE_SIZE - 1)) // cutlass.Int32(PAGE_SIZE)
                first_page_b = swa_first_page(eff_seqlen_q, eff_seqlen_kv, CFG.WINDOW_LEFT, CFG.MASK_FLAGS, PAGE_SIZE, bool(CFG.BOTTOM_RIGHT))

    if cutlass.const_expr(CFG.CTA_MMA == 2):
        for _ks in cutlass.range_constexpr(CFG.STAGES_KV):
            bars.mb_k_empty[kv_state.idx].wait(kv_state.phase)
            bars.mb_v_empty[kv_state.idx].wait(kv_state.phase)
            kv_state = advance(kv_state, CFG.STAGES_KV)
        nvvm.bar_warp_sync(cute.arch.FULL_MASK)


# === TMA-STG warp group ===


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
):
    """TMA-STG warp — no SF channel on the O store path."""
    tmastg_go_phase = cutlass.Int32(0)
    o_full_phase = cutlass.Int32(0)
    tma_o = GmemTileTma(tma_o_desc)

    q_super_idx, head_idx, batch_idx = _dispatch_decode_initial(
        sched.bidx_init,
        sched.bidy_init,
        sched.bidz_init,
        cta_in_pair,
        n_q_supers,
        n_qh,
        n_batch,
        seq_kv_lens_tensor,
    )
    is_valid_tile = cutlass.Int32(1)
    sched_state = PipelineState.start()

    while is_valid_tile > cutlass.Int32(0):
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE)

        bars.mb_tmastg_go.wait(tmastg_go_phase)
        tmastg_go_phase = tmastg_go_phase ^ cutlass.Int32(1)

        for chunk in cutlass.range_constexpr(N_O_CHUNKS):
            bars.mb_o_full[chunk].wait(o_full_phase)

        q_row_coord = q_super_idx * cutlass.Int32(CFG.TILES_Q * CFG.TILE_M)

        if cutlass.const_expr(CFG.THD_VARLEN):
            # THD: store through this batch's pre-built descriptor (seq extent
            # = S_q_b → box past S_q_b OOB-clipped).  q_row_coord seq-local; batch→0.
            # DEAD unit (batch_idx == n_batch, the over-launched persistent grid's
            # sentinel): no O rows exist and descriptor slot n_batch is never
            # built, so skip only the store -- the barrier protocol still runs.
            if batch_idx < n_batch:
                o_desc_ptr = (o_desc_words.iterator.raw_ptr() + batch_idx * cutlass.Int32(_TENSOR_MAP_QWORDS)).tospace(cutlass.AddressSpace.generic)
                o_slice = tma_slice_runtime_desc(o_desc_ptr, cutlass.Int32(0), head_idx, q_row_coord, cutlass.Int32(0))
                tma_store_tile(sO[0], o_slice)
        else:
            tma_store_tile(
                sO[0],
                tma_o(cutlass.Int32(0), head_idx, q_row_coord, batch_idx),
            )
        tma_store_commit()
        tma_store_wait(0)

        bars.mb_o_empty.arrive()
        if nvvm.elect_sync():
            bars.mb_q_o_alias.arrive()

        o_full_phase = o_full_phase ^ cutlass.Int32(1)

        wait(sched.mb_scheduler.subview(sched_state.idx), sched_state.phase)
        nxt_q, nxt_hb, nxt_v = read_clc_payload(sched, sched_state.idx * cutlass.Int32(8))
        q_super_idx, head_idx, batch_idx = _dispatch_decode_payload(
            nxt_q,
            nxt_hb,
            cta_in_pair,
            n_q_supers,
            n_qh,
            n_batch,
            seq_kv_lens_tensor,
        )
        is_valid_tile = nxt_v & cutlass.Int32(1)
        sched_state = advance(sched_state, CFG.SCHEDULER_STAGES)


# === MMA warp group (+ quiet warp for cga2 non-leader) ===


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
    """Quiet MMA warp (cga2 non-leader).

    P9 — cga2 collective TMA routes ALL byte arrives to the leader's mbar,
    so peer's mb_q_full never receives bytes.  SF split-half multicast
    (sf_mcast_mask=Int16(3)) delivers SF to both peers, so no peer DSMEM
    forward needed.  Minimal: tmem_alloc → 2× barrier_arrive → wait dealloc
    → tmem_dealloc.
    """
    tmem_alloc(tmem_ptr_i32, LAYOUT.TOTAL_COLS, CTA_GROUP_KIND, is_exclusive=True)
    nvvm.barrier_cta_arrive(1, 32 * (CFG.SOFTMAX_WARPGROUPS * CFG.SOFTMAX_WG_WARPS + 1))
    nvvm.barrier_cta_arrive(2, 32 * (CFG.CORRECTION_WARPS + 1))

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
):
    """Block-scale MMA stream for BMM1 + BMM2 (Q*K(i+1) → S*V(i) lookahead).

    Prologue: copy_sf(SF_Q,SF_K) → Q*K(lo) → bmm1_done[lo&1].
    Mainloop: copy_sf(SF_K) → Q*K(kv+1); copy_sf(SF_V) → BMM2 N-block loop
    with bmm2_ready[parity_cur][chunk] gates.
    Epilogue: copy_sf(SF_V) → S*V(hi-1) BMM2 N-block loop.
    """
    tmem_alloc(tmem_ptr_i32, LAYOUT.TOTAL_COLS, CTA_GROUP_KIND, is_exclusive=True)
    nvvm.barrier_cta_arrive(1, 32 * (CFG.SOFTMAX_WARPGROUPS * CFG.SOFTMAX_WG_WARPS + 1))
    nvvm.barrier_cta_arrive(2, 32 * (CFG.CORRECTION_WARPS + 1))

    # Int8 pointer typing — Float16 typing strides in fp16 elems not cols.
    tmem_raw = nvvm.make_tmem_ptr(tmem_ptr_i32.load(), cutlass.Int8)

    idesc_qk_bs = prims.Tcgen05MxInstrDesc.build(
        a_dtype=STORAGE_DTYPE,
        b_dtype=STORAGE_DTYPE,
        n_dim=CFG.TILE_N,
        m_dim=CFG.TILE_M * CFG.CTA_MMA,
        k_dim=_MXFP8_K_DIM,
        a_negate=int(PARAMS.negate_scores),
    )
    # BMM2 N = BMM2_N_PER_CALL (per N-block).
    idesc_pv_bs = prims.Tcgen05MxInstrDesc.build(
        a_dtype=STORAGE_DTYPE,
        b_dtype=STORAGE_DTYPE,
        n_dim=BMM2_N_PER_CALL,
        m_dim=CFG.TILE_M * CFG.CTA_MMA,
        b_major=1,
        k_dim=_MXFP8_K_DIM,
    )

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
        N=BMM2_N_PER_CALL,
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

    desc_Q = sQ[0].desc()
    desc_Q_SF = sQ_SF[0].desc()
    desc_P_SF = sP_SF[0].desc()

    tmem_SF_Q = tmem_raw.subview(LAYOUT.SF_Q_OFF)
    tmem_SF_K = tmem_raw.subview(LAYOUT.SF_K_OFF)
    tmem_SF_P = tmem_raw.subview(LAYOUT.SF_P_OFF)
    tmem_SF_V = tmem_raw.subview(LAYOUT.SF_V_OFF)

    # One-shot copy_sf SMEM(P_SF) → TMEM(SF_P) — P_SF constant 1.0.
    if nvvm.elect_sync():
        nvvm.tcgen05_cp(
            nvvm.Tcgen05CpShape.SHAPE_32X128B,
            tmem_SF_P,
            desc_P_SF,
            group=CTA_GROUP_KIND,
            multicast=nvvm.Tcgen05CpMulticast.WARPX4,
        )

    if cutlass.const_expr(CFG.MASK_FLAGS == 0):
        kv_left = cutlass.Int32(0)
        kv_right = seqlen_kv // cutlass.Int32(CFG.TILE_N)
    else:
        q_super_idx, _hd, batch_idx = _dispatch_decode_initial(
            sched.bidx_init,
            sched.bidy_init,
            sched.bidz_init,
            cta_in_pair,
            n_q_supers,
            n_qh,
            n_batch,
            seq_kv_lens_tensor,
        )
        eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
        eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
        bounds_init = _bounds_for_tile(q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx)
        kv_left = bounds_init.left
        kv_right = bounds_init.right

    q_full_phase = cutlass.Int32(0)
    kv_state_K = PipelineState.start(phase=0)
    kv_state_V = PipelineState.start(phase=0)
    bmm2_ready_phase_pair = cutlass.Int32(0)
    empty_mainloop_phase = cutlass.Int32(0)

    is_valid_tile = cutlass.Int32(1)
    sched_state = PipelineState.start()

    while is_valid_tile > cutlass.Int32(0):
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE)

        if cutlass.const_expr(CFG.MASK_FLAGS != 0) and (kv_right <= kv_left):
            bars.mb_empty_mainloop.wait(empty_mainloop_phase, spin=SPIN_RING_WAITS)
            empty_mainloop_phase = empty_mainloop_phase ^ cutlass.Int32(1)
            elect_p = nvvm.elect_sync()
            bars.mb_bmm2_done[0].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
        else:
            bars.mb_q_full.wait(q_full_phase, spin=SPIN_RING_WAITS)
            q_full_phase = q_full_phase ^ cutlass.Int32(1)

            lo_parity_runtime = kv_left & cutlass.Int32(1)
            parity_lo_is_even = lo_parity_runtime == cutlass.Int32(0)
            tmem_S_acc_lo_addr = cutlass.Int32(
                arith.select(
                    parity_lo_is_even.ir_value(),
                    cutlass.Int32(LAYOUT.S_ACC_EVEN_OFF).ir_value(),
                    cutlass.Int32(LAYOUT.S_ACC_ODD_OFF).ir_value(),
                )
            )

            bars.mb_k_full[kv_state_K.idx].wait(kv_state_K.phase, spin=SPIN_RING_WAITS)
            desc_K = sK[kv_state_K.idx].desc()
            desc_K_SF = sK_SF[kv_state_K.idx].desc()
            if nvvm.elect_sync():
                for _sf_k in cutlass.range_constexpr(SF_NUM_BLOCKS_K):
                    nvvm.tcgen05_cp(
                        nvvm.Tcgen05CpShape.SHAPE_32X128B,
                        tmem_SF_Q.subview(_sf_k * SF_REGISTERS_PER_BLOCK),
                        desc_Q_SF + _sf_k * (SF_BYTES_PER_BLOCK // 16),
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
            mma_ss(bmm1_desc, desc_Q, desc_K, (tmem_raw.subview(tmem_S_acc_lo_addr)), tmem_sf_a=tmem_SF_Q, tmem_sf_b=tmem_SF_K)
            elect_p = nvvm.elect_sync()
            bars.mb_bmm1_done[lo_parity_runtime].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
            bars.mb_k_empty[kv_state_K.idx].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
            kv_state_K = advance(kv_state_K, CFG.STAGES_KV)

            k_per_chunk = NUM_KPHASES_PV_PER_CHUNK

            for kv_loop in cutlass.range(kv_left, kv_right - cutlass.Int32(1), 1, unroll=1):
                parity_cur_rt = kv_loop & cutlass.Int32(1)
                parity_next_rt = (kv_loop + cutlass.Int32(1)) & cutlass.Int32(1)
                cur_is_even = parity_cur_rt == cutlass.Int32(0)
                next_is_even = parity_next_rt == cutlass.Int32(0)

                tmem_S_acc_next_addr = cutlass.Int32(
                    arith.select(
                        next_is_even.ir_value(),
                        cutlass.Int32(LAYOUT.S_ACC_EVEN_OFF).ir_value(),
                        cutlass.Int32(LAYOUT.S_ACC_ODD_OFF).ir_value(),
                    )
                )
                tmem_P_cur_addr = cutlass.Int32(
                    arith.select(
                        cur_is_even.ir_value(),
                        cutlass.Int32(LAYOUT.P_EVEN_OFF).ir_value(),
                        cutlass.Int32(LAYOUT.P_ODD_OFF).ir_value(),
                    )
                )
                bmm2_ready_phase_cur = (bmm2_ready_phase_pair >> parity_cur_rt) & cutlass.Int32(1)

                bars.mb_k_full[kv_state_K.idx].wait(kv_state_K.phase, spin=SPIN_RING_WAITS)
                desc_K = sK[kv_state_K.idx].desc()
                desc_K_SF = sK_SF[kv_state_K.idx].desc()
                if nvvm.elect_sync():
                    for _sf_k in cutlass.range_constexpr(SF_NUM_BLOCKS_K):
                        nvvm.tcgen05_cp(
                            nvvm.Tcgen05CpShape.SHAPE_32X128B,
                            tmem_SF_K.subview(_sf_k * SF_REGISTERS_PER_BLOCK),
                            desc_K_SF + _sf_k * (SF_BYTES_PER_BLOCK // 16),
                            group=CTA_GROUP_KIND,
                            multicast=nvvm.Tcgen05CpMulticast.WARPX4,
                        )
                mma_ss(bmm1_desc, desc_Q, desc_K, (tmem_raw.subview(tmem_S_acc_next_addr)), tmem_sf_a=tmem_SF_Q, tmem_sf_b=tmem_SF_K)
                elect_p = nvvm.elect_sync()
                bars.mb_bmm1_done[parity_next_rt].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
                bars.mb_k_empty[kv_state_K.idx].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
                kv_state_K = advance(kv_state_K, CFG.STAGES_KV)

                bars.mb_v_full[kv_state_V.idx].wait(kv_state_V.phase, spin=SPIN_RING_WAITS)
                desc_V = sV[kv_state_V.idx].desc()
                desc_V_SF = sV_SF[kv_state_V.idx].desc()
                if nvvm.elect_sync():
                    # SF V SMEM→TMEM needs per-N-block loop when SF_NUM_BLOCKS_V>1.
                    for _sf_n in cutlass.range_constexpr(SF_NUM_BLOCKS_V):
                        nvvm.tcgen05_cp(
                            nvvm.Tcgen05CpShape.SHAPE_32X128B,
                            tmem_SF_V.subview(_sf_n * SF_REGISTERS_PER_BLOCK),
                            desc_V_SF + _sf_n * (SF_BYTES_PER_BLOCK // 16),
                            group=CTA_GROUP_KIND,
                            multicast=nvvm.Tcgen05CpMulticast.WARPX4,
                        )

                scaleC = cutlass.Boolean(kv_loop != kv_left)
                for nblk in cutlass.range_constexpr(BMM2_LOOP_N_BLOCKS):
                    tmem_O_n = tmem_raw.subview(cutlass.Int32(LAYOUT.O_OFF + nblk * BMM2_N_PER_CALL))
                    tmem_SF_V_n = tmem_SF_V.subview(cutlass.Int32(nblk * SF_V_COLS_PER_NBLOCK))
                    accum_b2 = scaleC
                    for k in cutlass.range_constexpr(NUM_KPHASES_PV):
                        if nblk == 0 and k % k_per_chunk == 0:
                            chunk_id = k // k_per_chunk
                            bars.mb_bmm2_ready[parity_cur_rt * cutlass.Int32(CFG.N_BMM2_CHUNKS) + cutlass.Int32(chunk_id)].wait(
                                bmm2_ready_phase_cur, spin=SPIN_RING_WAITS
                            )
                        mma_ts_step(bmm2_desc, (tmem_raw.subview(tmem_P_cur_addr)), desc_V, tmem_O_n, k, accum_b2, tmem_sf_a=tmem_SF_P, tmem_sf_b=tmem_SF_V_n)
                        accum_b2 = cutlass.Boolean(True)
                    if cutlass.const_expr(BMM2_LOOP_N_BLOCKS > 1):
                        if nblk + 1 < BMM2_LOOP_N_BLOCKS:
                            desc_V = desc_V + cutlass.Int32(BMM2_N_BLOCK_BYTE_STRIDE // 16)
                if cutlass.const_expr(BMM2_LOOP_N_BLOCKS > 1):
                    desc_V = desc_V - cutlass.Int32((BMM2_LOOP_N_BLOCKS - 1) * BMM2_N_BLOCK_BYTE_STRIDE // 16)
                elect_p = nvvm.elect_sync()
                bars.mb_bmm2_done[parity_cur_rt].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
                bars.mb_v_empty[kv_state_V.idx].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
                bmm2_ready_phase_pair = bmm2_ready_phase_pair ^ (cutlass.Int32(1) << parity_cur_rt)
                kv_state_V = advance(kv_state_V, CFG.STAGES_KV)

            kv_last = kv_right - cutlass.Int32(1)
            parity_last_rt = kv_last & cutlass.Int32(1)
            last_is_even = parity_last_rt == cutlass.Int32(0)
            tmem_P_last_addr = cutlass.Int32(
                arith.select(
                    last_is_even.ir_value(),
                    cutlass.Int32(LAYOUT.P_EVEN_OFF).ir_value(),
                    cutlass.Int32(LAYOUT.P_ODD_OFF).ir_value(),
                )
            )
            bmm2_ready_phase_last = (bmm2_ready_phase_pair >> parity_last_rt) & cutlass.Int32(1)

            bars.mb_v_full[kv_state_V.idx].wait(kv_state_V.phase, spin=SPIN_RING_WAITS)
            desc_V = sV[kv_state_V.idx].desc()
            desc_V_SF = sV_SF[kv_state_V.idx].desc()
            if nvvm.elect_sync():
                for _sf_n in cutlass.range_constexpr(SF_NUM_BLOCKS_V):
                    nvvm.tcgen05_cp(
                        nvvm.Tcgen05CpShape.SHAPE_32X128B,
                        tmem_SF_V.subview(_sf_n * SF_REGISTERS_PER_BLOCK),
                        desc_V_SF + _sf_n * (SF_BYTES_PER_BLOCK // 16),
                        group=CTA_GROUP_KIND,
                        multicast=nvvm.Tcgen05CpMulticast.WARPX4,
                    )

            n_kv_eff = kv_right - kv_left
            scaleC_epi = cutlass.Boolean(n_kv_eff != cutlass.Int32(1))
            for nblk in cutlass.range_constexpr(BMM2_LOOP_N_BLOCKS):
                tmem_O_n = tmem_raw.subview(cutlass.Int32(LAYOUT.O_OFF + nblk * BMM2_N_PER_CALL))
                tmem_SF_V_n = tmem_SF_V.subview(cutlass.Int32(nblk * SF_V_COLS_PER_NBLOCK))
                accum_b2 = scaleC_epi
                for k in cutlass.range_constexpr(NUM_KPHASES_PV):
                    if nblk == 0 and k % k_per_chunk == 0:
                        chunk_id = k // k_per_chunk
                        bars.mb_bmm2_ready[parity_last_rt * cutlass.Int32(CFG.N_BMM2_CHUNKS) + cutlass.Int32(chunk_id)].wait(
                            bmm2_ready_phase_last, spin=SPIN_RING_WAITS
                        )
                    mma_ts_step(bmm2_desc, (tmem_raw.subview(tmem_P_last_addr)), desc_V, tmem_O_n, k, accum_b2, tmem_sf_a=tmem_SF_P, tmem_sf_b=tmem_SF_V_n)
                    accum_b2 = cutlass.Boolean(True)
                if cutlass.const_expr(BMM2_LOOP_N_BLOCKS > 1):
                    if nblk + 1 < BMM2_LOOP_N_BLOCKS:
                        desc_V = desc_V + cutlass.Int32(BMM2_N_BLOCK_BYTE_STRIDE // 16)
            if cutlass.const_expr(BMM2_LOOP_N_BLOCKS > 1):
                desc_V = desc_V - cutlass.Int32((BMM2_LOOP_N_BLOCKS - 1) * BMM2_N_BLOCK_BYTE_STRIDE // 16)
            elect_p = nvvm.elect_sync()
            bars.mb_bmm2_done[parity_last_rt].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
            bars.mb_v_empty[kv_state_V.idx].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
            bmm2_ready_phase_pair = bmm2_ready_phase_pair ^ (cutlass.Int32(1) << parity_last_rt)
            kv_state_V = advance(kv_state_V, CFG.STAGES_KV)

        nvvm.bar_warp_sync(cute.arch.FULL_MASK)

        wait(sched.mb_scheduler.subview(sched_state.idx), sched_state.phase)
        if cutlass.const_expr(CFG.MASK_FLAGS == 0):
            _nq, _nh, nxt_v = read_clc_payload(sched, sched_state.idx * cutlass.Int32(8))
            is_valid_tile = nxt_v & cutlass.Int32(1)
        else:
            nxt_q, nxt_hb, nxt_v = read_clc_payload(sched, sched_state.idx * cutlass.Int32(8))
            nxt_q = cute.arch.make_warp_uniform(nxt_q)
            nxt_hb = cute.arch.make_warp_uniform(nxt_hb)
            nxt_v = cute.arch.make_warp_uniform(nxt_v)
            q_super_idx, _hd, batch_idx = _dispatch_decode_payload(
                nxt_q,
                nxt_hb,
                cta_in_pair,
                n_q_supers,
                n_qh,
                n_batch,
                seq_kv_lens_tensor,
            )
            is_valid_tile = nxt_v & cutlass.Int32(1)
            eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
            eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
            bounds_next = _bounds_for_tile(q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx)
            kv_left = bounds_next.left
            kv_right = bounds_next.right
        sched_state = advance(sched_state, CFG.SCHEDULER_STAGES)

    bars.mb_tmem_dealloc.wait(cutlass.Int32(0))
    tmem_dealloc(tmem_ptr_i32, LAYOUT.TOTAL_COLS, CTA_GROUP_KIND)


# === Softmax warp group (single wg — TILES_Q=1) ===


@cute.jit
def _softmax_tail(
    has_lse: cutlass.Constexpr[bool],
    reg_S_a,
    reg_S_b,
    max_a,
    max_b,
    scale_log2,
    total_max,
    total_sum,
    p_addr_a,
    p_addr_b,
    stats_addr,
    parity_rt,
    bars,
    leader_cta_id,
):
    """Per-kv-tile softmax tail shared by the four loop segments (dense, left-masked, unmasked interior,
    right-masked): running max + alpha publish, the exponent / FP8 cast / P publish of both 64-wide chunks,
    and the register row-sum update.  Returns ``(total_max, total_sum)``.  Everything arrives as an
    argument (no closure), which is what lets the tracer call it from inside ``cutlass.range``.

    Compile-time arms:

    * FLOAT (default): f32 ``exp2`` per score, f32 -> FP8 pair cast, f32 register row-sum of the
      unquantized P -- the chain this kernel always ran, identical with and without Stats.
    * HALF without Stats: ``f16_exp_chunk_f16sum`` (CVT pairs, MUFU EX2.F16x2, f16x2 -> FP8 cast); O's
      denominator is the HADD2 pair-tree sum of the SAME f16x2 P words the MMA consumes.  With the
      pre-folded scale and the fused op available, ``fused_shift_f16_exp_chunk_f16sum`` runs on the RAW
      scores (shift + convert in one FHADD2 per pair).
    * HALF with Stats: ``f16_exp_chunk_sum`` -- the f16 P words plus the EXACT f32 row-sum, so O and the
      published LSE keep the f32 denominator (honored, not faster than FLOAT).

    Under SCALE_PREFOLDED the running max is the RAW tile max (Q already carries attn_scale * log2 e) and
    the shift is a plain subtract.  A fully-masked tile leaves the raw max exactly at the finite mask sentinel
    (== NEG_INF); ahead of the row's first live key such a tile is DEAD and running_max_step_finite_sentinel
    selects it out of the row's state (total_max stays NEG_INF, alpha = 1, shift 0 -> P = 0), so the first live
    tile starts the online softmax through is_first on every arm.  A row with no live key at all ends the loop
    at (NEG_INF, 0) and is overridden by the correction's _kv_empty select.

    Order: the chunk-a P publish precedes chunk b's exponent (the MMA starts PV on chunk a early) and the
    ``total_sum`` accumulate follows both publishes, as in the bodies this replaced.  The f16-sum helpers
    return a chunk's words and its pair-tree sum together, so that tree is traced with the chunk's exponent.
    """
    CHUNK = 64
    NEG_INF = cutlass.Float32(-3.4028235e38)
    RESCALE_THRESHOLD = cutlass.Float32(CFG.RESCALE_THRESHOLD)

    # The tile's RAW row max -- exactly NEG_INF (the finite mask sentinel) iff every column of this tile is masked.
    raw_max = cute.math.max(max_a, max_b)
    if cutlass.const_expr(SCALE_PREFOLDED):
        current_max = raw_max
    else:
        current_max = raw_max * scale_log2

    # Running max, alpha and the exp2 shift of this tile.  A tile fully masked ahead of the row's first live key is selected
    # out of the state (total_max stays NEG_INF, alpha = 1, shift 0 -> P = 0): the sentinel never becomes the running max
    # (scaled by scale_log2 > 1 it overflowed to -inf and the shift read -inf - (-inf) = NaN; below that P = 1 per column).
    total_max, alpha, new_total_max = running_max_step_finite_sentinel(
        raw_max, current_max, total_max, NEG_INF, RESCALE_THRESHOLD, masked=CFG.MASK_FLAGS != MASK_NONE
    )
    new_total_max = _p_cast_offset(new_total_max)
    alpha_vec = cutlass.Vector.from_elements((alpha,), cutlass.Float32)
    nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(stats_addr, cutlass.Float32), alpha_vec)
    nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
    bars.mb_stat_full.arrive()

    if cutlass.const_expr(_FUSED_SHIFT_CVT and not has_lse):
        # Fused arm (stats-less): RAW scores -> FHADD2 (shift + f32->f16 per pair) -> MUFU EX2.F16x2 -> FP8 words,
        # plus the f16 pair-tree sum of those words.  No shifted f32 copy of the scores exists.
        p_words_a, p_sum_a = _softmax_f16.fused_shift_f16_exp_chunk_f16sum(reg_S_a, new_total_max, _FP8_TAG_P, CHUNK)
        nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(p_addr_a, cutlass.Int32), p_words_a)
        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
        bars.mb_bmm2_ready[parity_rt * cutlass.Int32(CFG.N_BMM2_CHUNKS) + cutlass.Int32(0)].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)

        p_words_b, p_sum_b = _softmax_f16.fused_shift_f16_exp_chunk_f16sum(reg_S_b, new_total_max, _FP8_TAG_P, CHUNK)
        nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(p_addr_b, cutlass.Int32), p_words_b)
        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
        bars.mb_bmm2_ready[parity_rt * cutlass.Int32(CFG.N_BMM2_CHUNKS) + cutlass.Int32(1)].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)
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
                p_words_a, p_sum_a = _softmax_f16.f16_exp_chunk_f16sum(reg_S_a, _FP8_TAG_P, CHUNK)
            nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(p_addr_a, cutlass.Int32), p_words_a)
        else:
            reg_P_a = cute.math.exp2(reg_S_a, fastmath=True)
            p_a_fp8 = reg_P_a.to(STORAGE_DTYPE)
            nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(p_addr_a, cutlass.Float32), p_a_fp8)
        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
        bars.mb_bmm2_ready[parity_rt * cutlass.Int32(CFG.N_BMM2_CHUNKS) + cutlass.Int32(0)].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)

        if cutlass.const_expr(SOFTMAX_F16):
            if cutlass.const_expr(has_lse):
                p_words_b, p_sum_b = _softmax_f16.f16_exp_chunk_sum(reg_S_b, _FP8_TAG_P, CHUNK)
            else:
                p_words_b, p_sum_b = _softmax_f16.f16_exp_chunk_f16sum(reg_S_b, _FP8_TAG_P, CHUNK)
            nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(p_addr_b, cutlass.Int32), p_words_b)
        else:
            reg_P_b = cute.math.exp2(reg_S_b, fastmath=True)
            p_b_fp8 = reg_P_b.to(STORAGE_DTYPE)
            nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(p_addr_b, cutlass.Float32), p_b_fp8)
        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
        bars.mb_bmm2_ready[parity_rt * cutlass.Int32(CFG.N_BMM2_CHUNKS) + cutlass.Int32(1)].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)

        if cutlass.const_expr(not SOFTMAX_F16):
            # FLOAT: the f32 register row-sum of the unquantized P, after both publishes (the chain's original order).
            p_sum_a = row_reduction_pair_64(reg_P_a)
            p_sum_b = row_reduction_pair_64(reg_P_b)

    alpha_pair = cutlass.Vector.from_elements((alpha, alpha), cutlass.Float32)
    total_sum = total_sum * alpha_pair + (p_sum_a + p_sum_b)
    return total_max, total_sum


@cute.jit
def _softmax_warp_group(
    seqlen_q,
    seqlen_kv,
    scale_log2: cutlass.Float32,
    tmem_ptr_i32,
    bars,
    sched,
    lse_tensor: Optional[cute.Tensor],
    # Stats requested (lse_tensor is not None), threaded as a compile-time flag: it picks the row-sum source of the
    # HALF arms in _softmax_tail (exact f32 sum with Stats, f16 pair-tree sum without) and keeps the fused arm stats-less.
    has_lse: cutlass.Constexpr[bool],
    # FROST's MXFP8 ABI puts amax_o RIGHT AFTER lse (position 9).  None-specialized
    # when compile(has_amax=False): the |o| fold and the atomicMax fold out under
    # const_expr(amax_o_tensor is not None), the way a None lse_tensor folds the
    # Stats store out.
    amax_o_tensor: Optional[cute.Tensor],
    sinks_tensor: cute.Tensor,
    seq_kv_lens_tensor,
    seq_q_lens_addr,
    n_q_supers,
    n_qh,
    n_batch,
    leader_cta_id,
    cta_in_pair,
):
    """Softmax: reads S_acc, writes P (FP8 cast).

    SF_P is the constant 1.0 already in tmem.SF_P (filled once at MMA
    warp start).  3-segment kv loop: LEFT-masked / unmasked / RIGHT-masked.
    Every segment ends in the ONE shared tail (_softmax_tail: running max,
    alpha publish, exponent arm, P publish, register row-sum), so the softmax
    levers (SOFTMAX_F16 / SCALE_PREFOLDED / _FUSED_SHIFT_CVT) exist once.
    """
    nvvm.barrier_cta_sync(barrier_id=1, thread_count=32 * (CFG.SOFTMAX_WARPGROUPS * CFG.SOFTMAX_WG_WARPS + 1))

    bmm1_done_phase_pair = cutlass.Int32(0)
    stat_empty_phase = cutlass.Int32(1)
    epilogue_state = cutlass.Int32(1)

    NEG_INF = cutlass.Float32(-3.4028235e38)

    q_super_idx, head_idx, batch_idx = _dispatch_decode_initial(
        sched.bidx_init,
        sched.bidy_init,
        sched.bidz_init,
        cta_in_pair,
        n_q_supers,
        n_qh,
        n_batch,
        seq_kv_lens_tensor,
    )
    is_valid_tile = cutlass.Int32(1)
    sched_state = PipelineState.start()

    eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
    eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
    bounds = _bounds_for_tile(q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx)

    tid_in_wg = cute.arch.thread_idx()[0] - cutlass.Int32(CFG.SOFTMAX_WG0_BASE * 32)

    while is_valid_tile > cutlass.Int32(0):
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE)

        total_max = NEG_INF
        total_sum = cutlass.Vector.from_elements(
            (cutlass.Float32(0.0), cutlass.Float32(0.0)),
            cutlass.Float32,
        )
        q_row_coord = q_super_idx * cutlass.Int32(CFG.TILES_Q * CFG.TILE_M)
        q_abs = q_row_coord + tid_in_wg

        bars.mb_o_empty.wait(epilogue_state, spin=SPIN_RING_WAITS)
        bars.mb_stat_empty.wait(stat_empty_phase, spin=SPIN_RING_WAITS)
        stat_empty_phase = stat_empty_phase ^ cutlass.Int32(1)
        epilogue_state = epilogue_state ^ cutlass.Int32(1)

        # The per-segment preamble (parity, TMEM addresses, S load, mask, tile max) stays inlined per segment; the
        # tail is the module-level @cute.jit _softmax_tail, which takes every value as an argument (no closure) so
        # the tracer dispatches it through cutlass.range.
        CHUNK = 64
        P_COLS_PER_CHUNK = CHUNK // 4  # fp8 packed 4:1 into FP32 cells

        if cutlass.const_expr(CFG.MASK_FLAGS == MASK_NONE):
            for kv_loop in cutlass.range(bounds.left, bounds.right, 1, unroll=1):
                parity_rt = kv_loop & cutlass.Int32(1)
                parity_is_even = parity_rt == cutlass.Int32(0)
                s_off_rt = cutlass.Int32(
                    arith.select(parity_is_even.ir_value(), cutlass.Int32(LAYOUT.S_ACC_EVEN_OFF).ir_value(), cutlass.Int32(LAYOUT.S_ACC_ODD_OFF).ir_value())
                )
                p_off_rt = cutlass.Int32(
                    arith.select(parity_is_even.ir_value(), cutlass.Int32(LAYOUT.P_EVEN_OFF).ir_value(), cutlass.Int32(LAYOUT.P_ODD_OFF).ir_value())
                )
                bmm1_phase = (bmm1_done_phase_pair >> parity_rt) & cutlass.Int32(1)
                bars.mb_bmm1_done[parity_rt].wait(bmm1_phase, spin=SPIN_RING_WAITS)
                bmm1_done_phase_pair = bmm1_done_phase_pair ^ (cutlass.Int32(1) << parity_rt)

                tmem_base = tmem_ptr_i32.load()
                s_addr_a = tmem_base + s_off_rt
                s_addr_b = tmem_base + s_off_rt + cutlass.Int32(CHUNK)
                p_addr_a = tmem_base + p_off_rt
                p_addr_b = tmem_base + p_off_rt + cutlass.Int32(P_COLS_PER_CHUNK)
                stats_addr = tmem_base + cutlass.Int32(LAYOUT.STATS_OFF)

                res_a = tmem_load_max_reduction_x64(s_addr_a)
                res_b = tmem_load_max_reduction_x64(s_addr_b)
                reg_S_a = cutlass.Vector.from_elements(tuple(res_a[:CHUNK]), cutlass.Int32).bitcast(cutlass.Float32)
                reg_S_b = cutlass.Vector.from_elements(tuple(res_b[:CHUNK]), cutlass.Int32).bitcast(cutlass.Float32)
                max_a = cutlass.Vector.from_elements((res_a[CHUNK],), cutlass.Int32).bitcast(cutlass.Float32)[0]
                max_b = cutlass.Vector.from_elements((res_b[CHUNK],), cutlass.Int32).bitcast(cutlass.Float32)[0]
                total_max, total_sum = _softmax_tail(
                    has_lse,
                    reg_S_a,
                    reg_S_b,
                    max_a,
                    max_b,
                    scale_log2,
                    total_max,
                    total_sum,
                    p_addr_a,
                    p_addr_b,
                    stats_addr,
                    parity_rt,
                    bars,
                    leader_cta_id,
                )

                bars.mb_stat_empty.wait(stat_empty_phase, spin=SPIN_RING_WAITS)
                stat_empty_phase = stat_empty_phase ^ cutlass.Int32(1)
        else:
            for kv_loop in cutlass.range(bounds.left, bounds.unmasked_lo, 1, unroll=1):
                parity_rt = kv_loop & cutlass.Int32(1)
                parity_is_even = parity_rt == cutlass.Int32(0)
                s_off_rt = cutlass.Int32(
                    arith.select(parity_is_even.ir_value(), cutlass.Int32(LAYOUT.S_ACC_EVEN_OFF).ir_value(), cutlass.Int32(LAYOUT.S_ACC_ODD_OFF).ir_value())
                )
                p_off_rt = cutlass.Int32(
                    arith.select(parity_is_even.ir_value(), cutlass.Int32(LAYOUT.P_EVEN_OFF).ir_value(), cutlass.Int32(LAYOUT.P_ODD_OFF).ir_value())
                )
                bmm1_phase = (bmm1_done_phase_pair >> parity_rt) & cutlass.Int32(1)
                bars.mb_bmm1_done[parity_rt].wait(bmm1_phase, spin=SPIN_RING_WAITS)
                bmm1_done_phase_pair = bmm1_done_phase_pair ^ (cutlass.Int32(1) << parity_rt)
                tmem_base = tmem_ptr_i32.load()
                s_addr_a = tmem_base + s_off_rt
                s_addr_b = tmem_base + s_off_rt + cutlass.Int32(CHUNK)
                p_addr_a = tmem_base + p_off_rt
                p_addr_b = tmem_base + p_off_rt + cutlass.Int32(P_COLS_PER_CHUNK)
                stats_addr = tmem_base + cutlass.Int32(LAYOUT.STATS_OFF)
                reg_S_a = nvvm.tcgen05_ld("32x32b", nvvm.make_tmem_ptr(s_addr_a, cutlass.Float32), num=CHUNK)
                reg_S_b = nvvm.tcgen05_ld("32x32b", nvvm.make_tmem_ptr(s_addr_b, cutlass.Float32), num=CHUNK)
                kv_col_base_a = kv_loop * cutlass.Int32(CFG.TILE_N)
                kv_col_base_b = kv_col_base_a + cutlass.Int32(CHUNK)
                # Bottom-right causal: runtime SKV-SQ diagonal offset (folds out when
                # CFG.BOTTOM_RIGHT is 0 — top-left masking is unchanged).
                causal_diag = eff_seqlen_kv - eff_seqlen_q if cutlass.const_expr(CFG.BOTTOM_RIGHT) else None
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
                total_max, total_sum = _softmax_tail(
                    has_lse,
                    reg_S_a,
                    reg_S_b,
                    max_a,
                    max_b,
                    scale_log2,
                    total_max,
                    total_sum,
                    p_addr_a,
                    p_addr_b,
                    stats_addr,
                    parity_rt,
                    bars,
                    leader_cta_id,
                )
                bars.mb_stat_empty.wait(stat_empty_phase, spin=SPIN_RING_WAITS)
                stat_empty_phase = stat_empty_phase ^ cutlass.Int32(1)
            for kv_loop in cutlass.range(bounds.unmasked_lo, bounds.unmasked_hi, 1, unroll=1):
                parity_rt = kv_loop & cutlass.Int32(1)
                parity_is_even = parity_rt == cutlass.Int32(0)
                s_off_rt = cutlass.Int32(
                    arith.select(parity_is_even.ir_value(), cutlass.Int32(LAYOUT.S_ACC_EVEN_OFF).ir_value(), cutlass.Int32(LAYOUT.S_ACC_ODD_OFF).ir_value())
                )
                p_off_rt = cutlass.Int32(
                    arith.select(parity_is_even.ir_value(), cutlass.Int32(LAYOUT.P_EVEN_OFF).ir_value(), cutlass.Int32(LAYOUT.P_ODD_OFF).ir_value())
                )
                bmm1_phase = (bmm1_done_phase_pair >> parity_rt) & cutlass.Int32(1)
                bars.mb_bmm1_done[parity_rt].wait(bmm1_phase, spin=SPIN_RING_WAITS)
                bmm1_done_phase_pair = bmm1_done_phase_pair ^ (cutlass.Int32(1) << parity_rt)
                tmem_base = tmem_ptr_i32.load()
                s_addr_a = tmem_base + s_off_rt
                s_addr_b = tmem_base + s_off_rt + cutlass.Int32(CHUNK)
                p_addr_a = tmem_base + p_off_rt
                p_addr_b = tmem_base + p_off_rt + cutlass.Int32(P_COLS_PER_CHUNK)
                stats_addr = tmem_base + cutlass.Int32(LAYOUT.STATS_OFF)
                res_a = tmem_load_max_reduction_x64(s_addr_a)
                res_b = tmem_load_max_reduction_x64(s_addr_b)
                reg_S_a = cutlass.Vector.from_elements(tuple(res_a[:CHUNK]), cutlass.Int32).bitcast(cutlass.Float32)
                reg_S_b = cutlass.Vector.from_elements(tuple(res_b[:CHUNK]), cutlass.Int32).bitcast(cutlass.Float32)
                max_a = cutlass.Vector.from_elements((res_a[CHUNK],), cutlass.Int32).bitcast(cutlass.Float32)[0]
                max_b = cutlass.Vector.from_elements((res_b[CHUNK],), cutlass.Int32).bitcast(cutlass.Float32)[0]
                total_max, total_sum = _softmax_tail(
                    has_lse,
                    reg_S_a,
                    reg_S_b,
                    max_a,
                    max_b,
                    scale_log2,
                    total_max,
                    total_sum,
                    p_addr_a,
                    p_addr_b,
                    stats_addr,
                    parity_rt,
                    bars,
                    leader_cta_id,
                )
                bars.mb_stat_empty.wait(stat_empty_phase, spin=SPIN_RING_WAITS)
                stat_empty_phase = stat_empty_phase ^ cutlass.Int32(1)
            for kv_loop in cutlass.range(bounds.unmasked_hi, bounds.right, 1, unroll=1):
                parity_rt = kv_loop & cutlass.Int32(1)
                parity_is_even = parity_rt == cutlass.Int32(0)
                s_off_rt = cutlass.Int32(
                    arith.select(parity_is_even.ir_value(), cutlass.Int32(LAYOUT.S_ACC_EVEN_OFF).ir_value(), cutlass.Int32(LAYOUT.S_ACC_ODD_OFF).ir_value())
                )
                p_off_rt = cutlass.Int32(
                    arith.select(parity_is_even.ir_value(), cutlass.Int32(LAYOUT.P_EVEN_OFF).ir_value(), cutlass.Int32(LAYOUT.P_ODD_OFF).ir_value())
                )
                bmm1_phase = (bmm1_done_phase_pair >> parity_rt) & cutlass.Int32(1)
                bars.mb_bmm1_done[parity_rt].wait(bmm1_phase, spin=SPIN_RING_WAITS)
                bmm1_done_phase_pair = bmm1_done_phase_pair ^ (cutlass.Int32(1) << parity_rt)
                tmem_base = tmem_ptr_i32.load()
                s_addr_a = tmem_base + s_off_rt
                s_addr_b = tmem_base + s_off_rt + cutlass.Int32(CHUNK)
                p_addr_a = tmem_base + p_off_rt
                p_addr_b = tmem_base + p_off_rt + cutlass.Int32(P_COLS_PER_CHUNK)
                stats_addr = tmem_base + cutlass.Int32(LAYOUT.STATS_OFF)
                reg_S_a = nvvm.tcgen05_ld("32x32b", nvvm.make_tmem_ptr(s_addr_a, cutlass.Float32), num=CHUNK)
                reg_S_b = nvvm.tcgen05_ld("32x32b", nvvm.make_tmem_ptr(s_addr_b, cutlass.Float32), num=CHUNK)
                kv_col_base_a = kv_loop * cutlass.Int32(CFG.TILE_N)
                kv_col_base_b = kv_col_base_a + cutlass.Int32(CHUNK)
                # Bottom-right causal: runtime SKV-SQ diagonal offset (folds out when
                # CFG.BOTTOM_RIGHT is 0 — top-left masking is unchanged).
                causal_diag = eff_seqlen_kv - eff_seqlen_q if cutlass.const_expr(CFG.BOTTOM_RIGHT) else None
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
                total_max, total_sum = _softmax_tail(
                    has_lse,
                    reg_S_a,
                    reg_S_b,
                    max_a,
                    max_b,
                    scale_log2,
                    total_max,
                    total_sum,
                    p_addr_a,
                    p_addr_b,
                    stats_addr,
                    parity_rt,
                    bars,
                    leader_cta_id,
                )
                bars.mb_stat_empty.wait(stat_empty_phase, spin=SPIN_RING_WAITS)
                stat_empty_phase = stat_empty_phase ^ cutlass.Int32(1)

        total_sum_scalar = total_sum[0] + total_sum[1]
        stats_addr_epi = tmem_ptr_i32.load() + cutlass.Int32(LAYOUT.STATS_OFF)
        stats_vec_epi = cutlass.Vector.from_elements((_p_cast_offset(total_max), total_sum_scalar), cutlass.Float32)
        nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(stats_addr_epi, cutlass.Float32), stats_vec_epi)
        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
        bars.mb_stat_full.arrive()

        wait(sched.mb_scheduler.subview(sched_state.idx), sched_state.phase)
        nxt_q, nxt_hb, nxt_v = read_clc_payload(sched, sched_state.idx * cutlass.Int32(8))
        nxt_q = cute.arch.make_warp_uniform(nxt_q)
        nxt_hb = cute.arch.make_warp_uniform(nxt_hb)
        nxt_v = cute.arch.make_warp_uniform(nxt_v)
        q_super_idx, head_idx, batch_idx = _dispatch_decode_payload(
            nxt_q,
            nxt_hb,
            cta_in_pair,
            n_q_supers,
            n_qh,
            n_batch,
            seq_kv_lens_tensor,
        )
        is_valid_tile = nxt_v & cutlass.Int32(1)
        sched_state = advance(sched_state, CFG.SCHEDULER_STAGES)
        eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
        eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
        bounds = _bounds_for_tile(q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx)


# === Correction warp group ===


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
    # FROST's MXFP8 ABI puts amax_o RIGHT AFTER lse (position 9).  None-specialized
    # when compile(has_amax=False): the |o| fold and the atomicMax fold out under
    # const_expr(amax_o_tensor is not None), the way a None lse_tensor folds the
    # Stats store out.
    amax_o_tensor: Optional[cute.Tensor],
    sinks_tensor: cute.Tensor,
    seq_kv_lens_tensor,
    seq_q_lens_addr,
    n_q_supers,
    n_qh,
    n_batch,
    leader_cta_id,
    cta_in_pair,
    cta_id_x,
    # Epilogue gate (appended, called by keyword): None when CFG.EPILOGUE_GATE=0.
    # The gate barriers ride `bars`.
    sGate=None,
    thd_origins: Optional[cute.Tensor] = None,
):
    """Correction: α-rescale O, sink-aware LSE, cast→store_swizzled.

    MXFP8 inv_sum drops o_scale_fused (per-block SF replaces per-tensor
    scale) -- so a gated e4m3 O is UNSCALED (PR-B D8).  P14 catch-up flip on
    bmm2_done_phase_pair at end-of-tile is REQUIRED for multi-wave n_kv=1.
    Epilogue gate: O := O * sigmoid(G) folded into the o*inv_sum scale, before
    the dead-row select and the output cast; Amax_O (when requested) is of the
    UNGATED, selected value -- the sdpa node's O, pre-gate and pre-quant, in
    the O's own units (no per-tensor scale_o on this path).
    """
    nvvm.barrier_cta_sync(barrier_id=2, thread_count=32 * (CFG.CORRECTION_WARPS + 1))

    tid_raw = cute.arch.thread_idx()[0]
    tid_in_wg = tid_raw - cutlass.Int32(CFG.CORR_WARP_BASE * 32)

    bmm2_done_phase_pair = cutlass.Int32(0)
    stat_mbar_state = cutlass.Int32(0)
    # == EPILOGUE_FUSION_SEAM(corr_state) ==
    gate_full_phase = cutlass.Int32(0)  # mb_gate_full consumer: wait-then-arrive (P2)
    epilogue_state = cutlass.Int32(1)

    q_super_idx, head_idx, batch_idx = _dispatch_decode_initial(
        sched.bidx_init,
        sched.bidy_init,
        sched.bidz_init,
        cta_in_pair,
        n_q_supers,
        n_qh,
        n_batch,
        seq_kv_lens_tensor,
    )
    is_valid_tile = cutlass.Int32(1)
    sched_state = PipelineState.start()

    eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
    eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
    bounds = _bounds_for_tile(q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx)

    O_CHUNK = 16
    N_CHUNKS_O = CFG.TILE_O // O_CHUNK
    TMA_O_ITERS_LOCAL = (CFG.TILE_O * CFG.BPE_O) // CFG.O_SWZ_BYTES
    D_BLOCK_SIZE = CFG.TILE_O // TMA_O_ITERS_LOCAL
    TMA_O_GRANU_ELEMS_LOCAL = CFG.TILE_M * D_BLOCK_SIZE

    while is_valid_tile > cutlass.Int32(0):
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE)

        if bounds.right > bounds.left:
            # Bootstrap-only-lo-parity: arm bmm2_ready[lo_parity * N_CHUNKS + 0]
            # (NOT both parities).
            lo_parity_rt = bounds.left & cutlass.Int32(1)
            bars.mb_bmm2_ready[lo_parity_rt * cutlass.Int32(CFG.N_BMM2_CHUNKS)].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)

            bars.mb_stat_full.wait(stat_mbar_state, spin=SPIN_RING_WAITS)
            bars.mb_stat_empty.arrive()
            stat_mbar_state = stat_mbar_state ^ cutlass.Int32(1)
        else:
            # Empty-mainloop — MMA waits then fires bmm2_done[0] via multicast.
            bars.mb_empty_mainloop.arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)

        for kv_loop in cutlass.range(bounds.left + cutlass.Int32(1), bounds.right, 1, unroll=1):
            parity_prev_rt = (kv_loop - cutlass.Int32(1)) & cutlass.Int32(1)
            parity_cur_rt = kv_loop & cutlass.Int32(1)
            tmem_base_iter = tmem_ptr_i32.load()

            bars.mb_stat_full.wait(stat_mbar_state, spin=SPIN_RING_WAITS)

            stats_addr = tmem_base_iter + cutlass.Int32(LAYOUT.STATS_OFF)
            stats_vec = nvvm.tcgen05_ld(
                "32x32b",
                nvvm.make_tmem_ptr(stats_addr, cutlass.Float32),
                num=2,
            )
            nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
            alpha = stats_vec[0]

            alpha_is_one = alpha == cutlass.Float32(1.0)
            all_alpha_one = vote_sync(0xFFFFFFFF, alpha_is_one, VoteSync.ALL)

            bars.mb_stat_empty.arrive()

            bmm2_done_phase_prev = (bmm2_done_phase_pair >> parity_prev_rt) & cutlass.Int32(1)
            bars.mb_bmm2_done[parity_prev_rt].wait(bmm2_done_phase_prev, spin=SPIN_RING_WAITS)
            bmm2_done_phase_pair = bmm2_done_phase_pair ^ (cutlass.Int32(1) << parity_prev_rt)

            if ~all_alpha_one:
                for chunk_idx in cutlass.range_constexpr(N_CHUNKS_O):
                    o_addr = tmem_base_iter + cutlass.Int32(LAYOUT.O_OFF + chunk_idx * O_CHUNK)
                    o_chunk = nvvm.tcgen05_ld(
                        "32x32b",
                        nvvm.make_tmem_ptr(o_addr, cutlass.Float32),
                        num=O_CHUNK,
                    )
                    o_scaled = vec_scale_pair(o_chunk, alpha, O_CHUNK)
                    nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(o_addr, cutlass.Float32), o_scaled)
            nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)

            bars.mb_bmm2_ready[parity_cur_rt * cutlass.Int32(CFG.N_BMM2_CHUNKS)].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)

            stat_mbar_state = stat_mbar_state ^ cutlass.Int32(1)

        tmem_base_epi = tmem_ptr_i32.load()

        # Pre-declare for DSL if-staging — names used after the conditional
        # must be bound on every path.
        total_max_scaled = cutlass.Float32(0.0)
        total_sum = cutlass.Float32(0.0)
        # Consumed for EVERY tile: the softmax publishes the end-of-tile stats and waits stat_empty at the next
        # tile start unconditionally, so skipping this on an empty range (zero KV, or a Q-trim-collapsed tile)
        # leaves one stat_full unconsumed and deadlocks the next tile of a persistent worker. The empty tile's
        # (-FLT_MAX, 0) stats fall into the _kv_empty selects below.
        bars.mb_stat_full.wait(stat_mbar_state, spin=SPIN_RING_WAITS)
        stats_addr_epi = tmem_base_epi + cutlass.Int32(LAYOUT.STATS_OFF)
        stats_vec_epi = nvvm.tcgen05_ld(
            "32x32b",
            nvvm.make_tmem_ptr(stats_addr_epi, cutlass.Float32),
            num=2,
        )
        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
        total_max_scaled = stats_vec_epi[0]
        total_sum = stats_vec_epi[1]
        bars.mb_stat_empty.arrive()
        stat_mbar_state = stat_mbar_state ^ cutlass.Int32(1)

        LN2 = cutlass.Float32(0.6931471805599453)
        total_max_nat = total_max_scaled * LN2
        lse_val = cutlass.Float32(0.0)
        inv_sum = cutlass.Float32(0.0)
        if cutlass.const_expr(CFG.HAS_SINK):
            sinks_arr = cutlass.make_array_view(sinks_tensor)
            sink_logit = sinks_arr[head_idx]
            new_max = cute.math.max(total_max_nat, sink_logit)
            scale = cute.math.exp(total_max_nat - new_max, fastmath=True)
            new_sum = total_sum * scale + cute.math.exp(sink_logit - new_max, fastmath=True)
            lse_val = new_max + cute.math.log(new_sum, fastmath=True)
            inv_sum = scale / new_sum
        else:
            lse_val = total_max_nat + cute.math.log(cute.math.max(total_sum, cutlass.Float32(1e-30)), fastmath=True)
            inv_sum = cutlass.Float32(1.0) / cute.math.max(total_sum, cutlass.Float32(1e-30))

        # --- empty KV range (zero-length sequence under the padding mask) ---
        # Same guard as the d256 FP8 sibling: with an empty mainloop
        # total_max/total_sum stay 0, so the 1e-30 floor makes LSE log(1e-30) =
        # -69.08 and inv_sum +inf, and O becomes (TMEM residue) * inf -- NaN,
        # since the residue can be a NaN bit pattern.  Zero O with a SELECT.
        q_row_global = q_super_idx * cutlass.Int32(CFG.TILES_Q * CFG.TILE_M) + tid_in_wg
        _kv_empty = bounds.right <= bounds.left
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
        if cutlass.const_expr(CFG.STATS_LOG2):
            lse_val = lse_val * cutlass.Float32(1.4426950408889634)
        # ONE row-validity predicate for BOTH the LSE write and the amax atomic
        # below.  They must stay tied: amax is an atomicMax, which only GROWS, so
        # a single padded row folded in permanently inflates the graph's Amax_O
        # for the whole tensor and no per-row check ever shows it.  Under THD
        # `seqlen_q` is the PACKED TOTAL, so comparing against it would let rows
        # that belong to a LATER sequence -- and every row of a dead unit from
        # the over-launched persistent grid -- count as valid: use the
        # sequence's own S_q_b and fold the dead-unit sentinel in explicitly
        # (sdpa-invariants S5; the per-tensor FP8 sibling's predicate).
        if cutlass.const_expr(CFG.THD_VARLEN):
            # THD: sequence-local row; Stats written in the CALLER's layout below.
            _cu = cutlass.make_array_view(seq_kv_lens_tensor)
            _cu_q_b = cutlass.Int32(_cu[n_batch + batch_idx])
            _s_q_b = cutlass.Int32(_cu[n_batch + batch_idx + cutlass.Int32(1)]) - _cu_q_b
            _row_valid = (q_row_global < _s_q_b) & (batch_idx < n_batch)
            if cutlass.const_expr(lse_tensor is not None):
                if _row_valid:
                    lse_arr = cutlass.make_array_view(lse_tensor)
                    # Written in the CALLER's layout, picked by the STATIC rank the
                    # prepared host's lse_kind baked in: token-major rank-2 [T, QH]
                    # (the DEFAULT), per-batch padded rank-4 [B, QH, s_max, 1] in the
                    # declared strides (no ragged offsets), or head-major rank-3
                    # [1, QH, head_stride].  Serving only the rank-3 arm transposes
                    # every LSE on the common path.
                    _stats_base = thd_port_origin(thd_origins, 4, batch_idx, _cu_q_b) if cutlass.const_expr(thd_origins is not None) else _cu_q_b
                    if cutlass.const_expr(len(lse_tensor.shape) == 2):
                        lse_arr[_stats_base + q_row_global, head_idx] = lse_val
                    else:
                        if cutlass.const_expr(len(lse_tensor.shape) == 4):
                            lse_arr[batch_idx, head_idx, q_row_global, 0] = lse_val
                        else:
                            lse_arr[cutlass.Int32(0), head_idx, _stats_base + q_row_global] = lse_val
        else:
            _row_valid = q_row_global < seqlen_q
            if cutlass.const_expr(lse_tensor is not None):
                if _row_valid:
                    lse_arr = cutlass.make_array_view(lse_tensor)
                    lse_arr[batch_idx, head_idx, q_row_global] = lse_val

        parity_last_rt = cutlass.Int32(0)
        if bounds.right > bounds.left:
            parity_last_rt = (bounds.right - cutlass.Int32(1)) & cutlass.Int32(1)
        bmm2_done_phase_last = (bmm2_done_phase_pair >> parity_last_rt) & cutlass.Int32(1)
        bars.mb_bmm2_done[parity_last_rt].wait(bmm2_done_phase_last, spin=SPIN_RING_WAITS)
        # P14 catch-up flip — bmm2_done_phase ^= 1 AFTER epilogue wait, BEFORE
        # next-tile sched advance.
        bmm2_done_phase_pair = bmm2_done_phase_pair ^ (cutlass.Int32(1) << parity_last_rt)

        # Block grouping = 64 elems (= 4 O_CHUNK loads) to preserve the
        # mb_o_full[chunk/2] firing schedule (one barrier per 2 epi blocks).
        O_EPI_BLK = 64
        N_BLOCKS_EPI = CFG.TILE_O // O_EPI_BLK
        CHUNKS_PER_BLK = O_EPI_BLK // O_CHUNK

        # amax_o over VALID rows of |o| (fp32, pre-cast).  atomicMax only grows,
        # so a padded row would permanently inflate the graph's Amax_O -- gate
        # the atomic exactly like the LSE write above.  compile(has_amax=False)
        # None-specializes the tensor and folds the pointer, the fold and the
        # atomic out; the local stays unconditional (cheap, keeps the fold's
        # code shape).
        _amax_o_ptr = Pointer(amax_o_tensor.iterator.raw_ptr(), dtype=cutlass.Int32) if cutlass.const_expr(amax_o_tensor is not None) else None
        _amax_o_local = opaque_f32_zero()  # not a constant: it feeds fmax_f32's inline_ptx

        sO_base = sO[0].base
        epi_o_full_block_idx = 0

        # == EPILOGUE_FUSION_SEAM(corr_prologue) ==
        # sigmoid(g) = tanh(g/2)/2 + 1/2, so  o*inv_sum*sigmoid(g) = h*tanh(g/2) + h
        # with h = o*(inv_sum/2): both of sigmoid's constants vanish into a scale
        # the epilogue applies anyway.  inv_sum is the plain 1/sum here (no
        # per-tensor scale_o on the MXFP8 path: the block scales dequantized
        # in-MMA), so `h` is in OUTPUT units and an e4m3 O quantizes the gated
        # value UNSCALED (PR-B D8).  The 1/2 fed to fmul2 must be OPAQUE (a
        # constant float into inline_ptx ICEs libNVVM, frost-tile-dsl.md S7);
        # hoisted here: one per tile, not per chunk.
        _gate_inv_sum = gate_inv_sum(inv_sum) if cutlass.const_expr(CFG.EPILOGUE_GATE) else inv_sum
        _half_opaque = gate_half_opaque() if cutlass.const_expr(CFG.EPILOGUE_GATE) else cutlass.Float32(0.0)
        # One mb_gate_full wait per tile, before the chunk loop.  The TMA-LDG
        # warp issued this tile's gate load after its kv loop, so by here it has
        # had the BMM1/BMM2 mainloop to land and the wait is normally satisfied.
        if cutlass.const_expr(CFG.EPILOGUE_GATE):
            bars.mb_gate_full.wait(gate_full_phase, spin=SPIN_RING_WAITS)
            gate_full_phase = gate_full_phase ^ cutlass.Int32(1)
        sGate_base = sGate[0].base if cutlass.const_expr(CFG.EPILOGUE_GATE) else None

        for block_idx in cutlass.range_constexpr(N_BLOCKS_EPI):
            for sub in cutlass.range_constexpr(CHUNKS_PER_BLK):
                chunk_idx_total = block_idx * CHUNKS_PER_BLK + sub
                o_addr = tmem_base_epi + cutlass.Int32(LAYOUT.O_OFF + chunk_idx_total * O_CHUNK)
                o_chunk = nvvm.tcgen05_ld(
                    "32x32b",
                    nvvm.make_tmem_ptr(o_addr, cutlass.Float32),
                    num=O_CHUNK,
                )
                nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
                # == EPILOGUE_FUSION_SEAM(corr_chunk) ==
                # `_gate_inv_sum` carries sigmoid's 1/2 when gating, so o_scaled
                # is `h` (corr_prologue); ungated it is the plain o*inv_sum.
                o_scaled = o_chunk * _gate_inv_sum
                # Gate read: the SAME 16 columns of this lane's q row, on the
                # gate's OWN bf16 subtile walk (_GG: 4 subtiles of 64 elems --
                # NOT O's D_BLOCK_SIZE, which is 128 for an e4m3 O).  16 bf16 =
                # 32 B = two LDS.128 under Swizzle(3, 4, 3), conflict-free
                # because the 128 B per-lane stride is exactly the swizzle's row.
                # No row clamp: a tail tile's rows past seqlen_q were TMA
                # zero-filled, and the O store clips the same rows.  This first
                # gate LDS precedes the mb_o_empty wait below -- a different
                # buffer, no hazard.  Then PAIRWISE: fmul2 (g/2) + MUFU.TANH x2
                # + ffma2 (h*t + h) per pair; `h` is both multiplicand and addend.
                _vals = []
                if cutlass.const_expr(CFG.EPILOGUE_GATE):
                    _g = load_gate_chunk(sGate_base, gate_chunk_smem_offset(chunk_idx_total, O_CHUNK, _GG, tid_in_wg), _GG, O_CHUNK)
                    _vals = gate_epilogue_pairs(o_scaled, _g, _half_opaque, O_CHUNK)
                else:
                    for _i in cutlass.range_constexpr(O_CHUNK):
                        _vals.append(o_scaled[_i])
                # SELECT the zero for an empty KV range -- see _kv_empty above.
                # PER ELEMENT and AFTER the gate fma: the TMEM residue behind `h`
                # can be a NaN bit pattern and NaN * 0 = NaN, so the gate must
                # never be folded into the scale as a multiply-by-zero
                # (sdpa-invariants.md S2).  The select also keeps the NaN out of
                # the ungated amax fold, which would otherwise poison the graph's
                # Amax_O for every other row.  Order per element on the UNGATED
                # arm: SELECT -> [amax fold iff requested] -> output cast
                # (`.to(...)`, for e4m3 cvt.rn.satfinite -- never
                # fp32_to_fp8_pack + store_swizzled, which VALUE-casts the packed
                # words); the gated arm folds |h| BEFORE the select and selects
                # the finished accumulator once per tile at corr_release (below).
                #
                # Amax_O is the amax of the UNGATED normalised O -- the sdpa
                # NODE's output, which on the graph PRECEDES the sigmoid/mul
                # tail, so changing G must not move it (it is a statistic of
                # the upstream node; the quantized O is still the gated value).
                # Units: this kernel has no per-tensor scale_o (the block scales
                # dequantize in-MMA), so the amax is of the UNSCALED normalised O
                # -- the O's own units, exactly what the ungated MXFP8 row has
                # always published (the per-tensor FP8 sibling's is in scale_o
                # units; the contract is otherwise the same, PR #1102 round 1).
                # Ungated arm: fold the selected `_e`, unchanged.  Gated arm:
                # `_e` is h*tanh(g/2) + h, so fold |h| = |o_scaled[i]| instead.
                # Exact: h = o * (inv_sum * 0.5) rounds to 0.5 * RN(o * inv_sum)
                # because a power-of-two scale commutes with fp32 rounding (no
                # subnormals at these magnitudes: inv_sum <= 1 since sum >= 1
                # -- an upper bound only; under HAS_SINK the sink can shrink
                # inv_sum without limit, and the argument needs just the tile's
                # max element to be a normal fp32), and max is positively
                # homogeneous, so
                # 2 * max|h| == max|u| bit-exactly.  The x2 and the dead-row
                # select land ONCE per tile at corr_release (h is the
                # UN-selected value, whose residue can be NaN on a dead row) --
                # zero extra per-element ops versus the gated-value fold.
                # Statement-level loop: range_constexpr is not preprocessed
                # inside a comprehension.
                _o_elems = []
                for _i in cutlass.range_constexpr(O_CHUNK):
                    _e = cutlass.Float32(arith.select(_kv_empty.ir_value(), cutlass.Float32(0.0).ir_value(), _vals[_i].ir_value()))
                    if cutlass.const_expr(amax_o_tensor is not None):
                        _a = o_scaled[_i] if cutlass.const_expr(CFG.EPILOGUE_GATE) else _e
                        _amax_o_local = fmax_f32(_amax_o_local, cute.math.abs(_a))
                    _o_elems.append(_e)
                o_out = cutlass.Vector.from_elements(tuple(_o_elems), cutlass.Float32).to(OUT_STORAGE_DTYPE)

                col_offset_const = (chunk_idx_total * O_CHUNK) % D_BLOCK_SIZE
                block_offset_const = ((chunk_idx_total * O_CHUNK) // D_BLOCK_SIZE) * TMA_O_GRANU_ELEMS_LOCAL
                smem_offset = cutlass.Int32(block_offset_const + col_offset_const) + tid_in_wg * cutlass.Int32(D_BLOCK_SIZE)
                smem_ptr = sO_base.subview(smem_offset).data_ptr()

                if block_idx == 0 and sub == 0:
                    bars.mb_o_empty.wait(epilogue_state, spin=SPIN_RING_WAITS)
                smem_ptr.store_swizzled(o_out, alignment=64, swizzle=_O_SMEM_SWIZZLE)

            # One mb_o_full per TMA-O store chunk.  BF16/FP16 O (BPE_O=2) doubles
            # N_O_CHUNKS so _BLOCKS_PER_OCHUNK drops 2→1 (fire every block);
            # keeps the TMA-STG consumer's N_O_CHUNKS waits balanced (FP8 unchanged).
            _BLOCKS_PER_OCHUNK = N_BLOCKS_EPI // N_O_CHUNKS
            fire_now = (block_idx + 1) % _BLOCKS_PER_OCHUNK == 0
            if cutlass.const_expr(fire_now):
                # fence_proxy needed before TMA reads SMEM written by swizzled store.
                nvvm.fence_proxy("async.shared", space="cta")
                bars.mb_o_full[block_idx // _BLOCKS_PER_OCHUNK].arrive()

        # == EPILOGUE_FUSION_SEAM(corr_release) ==
        # Every correction lane releases the staging buffer -> the count is
        # CORR_LANES (128): a bare arrive, no elect, exactly like the mb_o_full
        # arrive above (THREAD has no pred= path).  All 4 warps arriving is what
        # makes "the whole warpgroup is done reading" true without a named
        # barrier.  Generic LDS -> arrive -> producer wait -> TMA write needs no
        # proxy fence (the async write follows the mbar-ordered wait).
        if cutlass.const_expr(CFG.EPILOGUE_GATE):
            bars.mb_gate_empty.arrive()

        if cutlass.const_expr(amax_o_tensor is not None):
            if cutlass.const_expr(CFG.EPILOGUE_GATE):
                # Gated: the per-chunk fold consumed |h| (corr_chunk), so the
                # tile's ungated amax is 2 * max|h| -- exact (h == u/2 in fp32,
                # x2 is exact).  The dead-row / empty-KV select the ungated arm
                # applies per element is applied HERE once per tile instead:
                # `_kv_empty` is per lane (= per q row) and includes the
                # padded-Q trim, whose rows pass `q_row_global < q_row_limit`
                # under the dense `seqlen_q` yet must contribute 0 (their h is
                # inv_sum=0 times a residue that can be NaN), exactly as their
                # selected `_e` does on the ungated arm.  cute.math.max lowers
                # to maxnumf (NaN-ignoring), so a NaN h is dropped by the fold
                # anyway; the select is what keeps the 1e-30 floor's
                # residue*1e30 (finite or inf) of a bounds-empty lane out of the
                # atomic.  Folds out at EPILOGUE_GATE=0.
                _amax_o_local = cutlass.Float32(
                    arith.select(_kv_empty.ir_value(), cutlass.Float32(0.0).ir_value(), (_amax_o_local * cutlass.Float32(2.0)).ir_value())
                )
            if _row_valid:
                nvvm.atomicrmw(nvvm.AtomicOp.MAX, _amax_o_ptr, _amax_o_local.bitcast(cutlass.Int32))

        epilogue_state = epilogue_state ^ cutlass.Int32(1)

        wait(sched.mb_scheduler.subview(sched_state.idx), sched_state.phase)
        nxt_q, nxt_hb, nxt_v = read_clc_payload(sched, sched_state.idx * cutlass.Int32(8))
        q_super_idx, head_idx, batch_idx = _dispatch_decode_payload(
            nxt_q,
            nxt_hb,
            cta_in_pair,
            n_q_supers,
            n_qh,
            n_batch,
            seq_kv_lens_tensor,
        )
        is_valid_tile = nxt_v & cutlass.Int32(1)
        sched_state = advance(sched_state, CFG.SCHEDULER_STAGES)
        eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
        eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
        bounds = _bounds_for_tile(q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx)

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
    # FROST's MXFP8 ABI puts amax_o RIGHT AFTER lse (position 9).  None-specialized
    # when compile(has_amax=False): the |o| fold and the atomicMax fold out under
    # const_expr(amax_o_tensor is not None), the way a None lse_tensor folds the
    # Stats store out.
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
    # THD device metadata build: the CALLER's Q/KV length tensors, (B,) lengths
    # or (B+1,) cu prefix sums per side via thd_lens_form.  Consumed only by the
    # setup kernel, which writes the metadata buffer device-side.  They sit
    # right after seq_q_lens_addr because the prepared pointer host passes them
    # POSITIONALLY in exactly this order (_mxfp8_host._launch): the slot order
    # is the ABI.  (The SF tile extents are NOT host parameters: the
    # descriptors read them off the bound SF tensors, below.)
    thd_q_lens_tensor: Optional[cute.Tensor] = None,
    thd_kv_lens_tensor: Optional[cute.Tensor] = None,
    thd_lens_form: Optional[cutlass.Int32] = None,
    # Paged KV (PAGED_KV): the (B, max_pages) int32 block tables of K and V, passed by KEYWORD by the prepared host
    # (_mxfp8_host._launch, which every SM107 MXFP8 execution goes through); None folds the page walk out.  Keyword-only
    # in effect: they sit after the three THD length slots (the last parameters that host passes positionally) and
    # BEFORE stream, like the SM100 hosts, so gate_tensor stays the first parameter after stream (the append-only pin
    # test_sm107_gate_kernel_signatures_are_append_only, which also pins the THD slots right after seq_q_lens_addr).
    block_table_tensor: Optional[cute.Tensor] = None,
    block_table_v_tensor: Optional[cute.Tensor] = None,
    # FROST plans must run on the caller's stream (engine contract; there is a
    # dedicated stream-respect test).  Threaded exactly as the shipped
    # sm107/d128_fp8_multi_q/kernel.py sibling does.
    stream: _cuda_driver.CUstream = None,
    # == EPILOGUE_FUSION_SEAM(host_desc) ==
    # Epilogue gate, APPENDED after `stream` so no existing positional moves
    # (the adapter passes stream= by keyword and everything before it
    # positionally, so after `stream` + keyword-only is the safe slot).
    # bf16 [B, S, H_q, D_v] (compact or at the caller's DECLARED strides),
    # TMA-staged once per tile.  Presence must match CFG.EPILOGUE_GATE (guarded
    # below); None at gate-off.
    gate_tensor: Optional[cute.Tensor] = None,
    # Accepted-but-unused, exactly as the per-tensor FP8 and SM100 MXFP8 twins:
    # the prepared pointer host passes prepared=True under THD
    # (_mxfp8_host._launch), and without the kwarg the FIRST prepared THD launch
    # dies with a bare TypeError the dense suite never sees.
    prepared: cutlass.Constexpr[bool] = False,
    thd_origin_ptrs=None,
    thd_origin_specs: cutlass.Constexpr = None,
) -> None:
    """MXFP8 host launcher — builds TMA descriptors for Q/K/V/O + SF tensors.

    THD/varlen: q/k/v/o/lse/SF are PACKED with batch dim 1; the SF descriptors use
    B=1 + the bound SF tensors' tile extent (per-sequence-TILE-padded SF layout,
    sf_*_tensor.shape[2]); O uses a per-batch descriptor array and K/V the
    packed-total-clamped runtime descriptors (build_thd_meta_o_descs_kernel)."""
    B, QH, KH, SQ, SKV, _ = problem_size
    if cutlass.const_expr(CFG.THD_VARLEN):
        # Packed token totals are RUNTIME values (the bound buffers' row spans):
        # take them from the tensors, never from the problem_size seq slots,
        # which the THD contract leaves to the caller.  Without this a THD
        # launch at SQ = SKV = 0 collapses every descriptor extent, loop bound
        # and tile count -- uniformly wrong output with no crash.
        SQ = q_tensor.shape[1]
        SKV = k_tensor.shape[1]
    if cutlass.const_expr(PAGED_KV):
        # The masks clamp against what the block table can address, not the declared skv.
        SKV = block_table_tensor.shape[1] * cutlass.Int32(PAGE_SIZE)

    _O_GRANU_ELEMS = CFG.O_SWZ_BYTES // CFG.BPE_O
    qk_box_q = (1, CFG.TILE_M, 1, TMA_QK_GRANU_ELEMS)
    qk_box_k = (1, CFG.TILE_N // CFG.CTA_MMA, 1, TMA_QK_GRANU_ELEMS)
    vo_box_v = (1, CFG.TILE_N, 1, TMA_VO_GRANU_ELEMS)
    vo_box_o = (1, CFG.TILE_M, 1, _O_GRANU_ELEMS)
    stride_order = (3, 2, 1, 0)

    SF_NUM_ROWS_Q = sf_tma_rows(SF_SMEM_SIZE_Q)
    SF_NUM_ROWS_K = sf_tma_rows(SF_SMEM_SIZE_K)
    SF_NUM_ROWS_V = sf_tma_rows(SF_SMEM_SIZE_V)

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
    tma_o_desc = tmap.create_tensor_map_tiled_from_view(
        o_tensor,
        box_dims=vo_box_o,
        stride_order=stride_order,
        swizzle=_tma_swz(CFG.O_SWZ_BYTES),
        l2_promotion=tmap.TensorMapL2Promotion.l2_128b,
    )

    # Epilogue gate: the gate's OWN descriptor -- bf16, _GG.tma_iters (4)
    # subtiles of 64 elems under s128b -- NOT O's box (two subtiles of 128 for
    # an e4m3 O).  With no gate we pass tma_o_desc itself rather than None: a
    # GridConstant tensor map is always a valid one, and CFG.EPILOGUE_GATE / the
    # None-specialized gate_tensor stay the compile-time flags.  Trace-time
    # guard: a gate tensor on an ungated module (or none on a gated one) is a
    # caller bug -- the kernel would silently ignore the gate, or TMA-load
    # through an O-shaped descriptor -- so it raises here rather than deep in
    # the trace.
    if cutlass.const_expr((gate_tensor is not None) != bool(CFG.EPILOGUE_GATE)):
        raise ValueError(f"{__name__}: gate_tensor presence ({gate_tensor is not None}) must match CFG.EPILOGUE_GATE={CFG.EPILOGUE_GATE}")
    tma_gate_desc = (
        tmap.create_tensor_map_tiled_from_view(
            gate_tensor,
            box_dims=_GG.box_dims,
            stride_order=stride_order,
            swizzle=_tma_swz(_GG.swz_bytes),
            l2_promotion=tmap.TensorMapL2Promotion.l2_128b,
        )
        if cutlass.const_expr(gate_tensor is not None)
        else tma_o_desc
    )

    # SF TMA — 5-D explicit layout.  V_SF SMEM concatenates SF_NUM_BLOCKS_V
    # non-K blocks contiguously per tile (no padding between blocks at
    # TILE_N=128); the kernel's mma_ts_step nblk loop walks blocks via
    # tmem_SF_V_n = tmem_SF_V + nblk * SF_V_COLS_PER_NBLOCK.
    # Dense: per-batch tile counts (SQ/TILE_M, SKV/TILE_N), B-extent = B.  THD:
    # the SF tensor is PACKED (batch dim 1) and per-sequence-TILE-padded, so the
    # descriptor uses B = 1 and num_tiles = the bound tensor's tile extent
    # (sf_*_tensor.shape[2] >= Σ_b ceil(S_b/TILE): the native binder derives it
    # from the buffer's byte size, so a producer that hands SLACK tiles past the
    # live total is served -- every kernel SF coordinate stays below cu_sf[B]).
    # Reading the extent off the tensor is what keeps the _host ABI identical
    # to the prepared pointer host's positional tail; a host parameter for it
    # would default to 0 there and build a ZERO-extent descriptor (a TMA
    # cudaErrorIllegalInstruction at the first SF load, not an empty read).
    # _B_SF folds to the const 1 under THD so the descriptor's batch extent is correct.
    sq_sf_tiles = (SQ + CFG.TILE_M - 1) // CFG.TILE_M
    skv_sf_tiles = (SKV + CFG.TILE_N - 1) // CFG.TILE_N
    _B_SF = 1 if cutlass.const_expr(CFG.THD_VARLEN) else B
    _q_sf_num_tiles = sf_q_tensor.shape[2] if cutlass.const_expr(CFG.THD_VARLEN) else sq_sf_tiles
    _kv_sf_num_tiles = sf_k_tensor.shape[2] if cutlass.const_expr(CFG.THD_VARLEN) else skv_sf_tiles
    _kv_sf_batches = _B_SF
    if cutlass.const_expr(PAGED_KV):
        # The K/V SF pools page with K/V: one descriptor batch per POOL PAGE, TILES_PER_PAGE atom sets each (the
        # loader's K-SF coordinates are (tile_in_page, head, page); V's columnwise group is page * KH + head, and the
        # shared builder derives the pool-wide plane stride n_pages * KH * TILES_PER_PAGE atoms from these extents).
        _kv_sf_batches = k_tensor.shape[0]
        _kv_sf_num_tiles = TILES_PER_PAGE

    # SF TMA descriptors (sdpa/kernels/_mxfp8_sf.py).  Q / K are ROWWISE: their
    # atom grid is per-(b, h, s_tile) contiguous, one tile's slab per box.  V's SF
    # is the COLUMNWISE (transposed-operand) quantization whose D-plane index is
    # the OUTER atom index -- the SF_NUM_BLOCKS_V planes of one tile sit a whole
    # plane of `b * KH * tiles` atoms apart, a stride that GROWS WITH S (dense);
    # THD packs both planes of a (head, sequence tile) contiguously.  At d=128 the
    # two layouts coincide (the d128 sibling reads V through the rowwise form);
    # d256 was correct at S=128 (one KV tile => one group) and wrong from S=256 on
    # until it took the columnwise form.  Mirrors sm100/d256_mxfp8_single_q/kernel.py's
    # dense/THD stride split.  The box walks V_SF_PLANES_PER_PEER planes per load.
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
    tma_v_sf_desc = build_columnwise_sf_desc(
        sf_v_tensor,
        num_tiles=_kv_sf_num_tiles,
        num_heads=KH,
        num_batches=_kv_sf_batches,
        num_planes=SF_NUM_BLOCKS_V,
        planes_per_box=V_SF_PLANES_PER_PEER,
        sf_bytes_per_block=SF_BYTES_PER_BLOCK,
        sf_smem_size=SF_SMEM_SIZE_V,
        thd_varlen=bool(CFG.THD_VARLEN),
    )

    rows_per_cluster = CFG.TILES_Q * CFG.TILE_M * CFG.CTA_MMA
    q_clusters = (SQ + rows_per_cluster - 1) // rows_per_cluster
    grid_q_supers = q_clusters * CFG.CTA_MMA
    q_supers = grid_q_supers
    if cutlass.const_expr(CFG.THD_VARLEN):
        # THD: build the 4B+4 metadata, the per-batch O descriptor array (tma_o_desc
        # over the packed [1,T,QH,D_v] O as base), the packed-total-clamped K/V
        # descriptors and the persistent scheduler's live total + claim counter,
        # then launch the occupancy-sized persistent grid (n_thd_units
        # host-computed); grid_x = units*CGA_M.  The unit is CGA_TILE_M Q rows of
        # one head (128 at cga1), the same count _thd_decode walks.
        if cutlass.const_expr(thd_origin_ptrs is not None):
            o_desc_words, origins, offsets = origin_tensors(o_desc_words.iterator, thd_origin_ptrs, cutlass.Int32(B))
            build_thd_origins(
                (q_tensor, k_tensor, v_tensor, o_tensor),
                tma_q_desc,
                tma_k_desc,
                tma_v_desc,
                tma_o_desc,
                o_desc_words,
                origins,
                offsets,
                thd_origin_specs,
                seq_kv_lens_tensor,
                thd_q_lens_tensor,
                thd_kv_lens_tensor,
                thd_lens_form,
                cutlass.Int32(B),
                cutlass.Int32(QH),
                cutlass.Int32(CGA_TILE_M),
                n_thd_units,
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
                cutlass.Int32(QH),
                cutlass.Int32(B),
                cutlass.Int64(o_tensor.stride[1]),
                cutlass.Int32(CGA_TILE_M),
                n_thd_units,
            ).launch(grid=(1, 1, 1), block=(THD_SETUP_THREADS, 1, 1), stream=stream)
        grid_shape = (n_thd_units * cutlass.Int32(CFG.CGA_M), cutlass.Int32(1), cutlass.Int32(1))
    else:
        grid_shape = (grid_q_supers, QH, B) if cutlass.const_expr(CFG.SCHEDULER_POLICY == SCHED_NATURAL) else (grid_q_supers * QH * B, 1, 1)
    # == EPILOGUE_FUSION_SEAM(host_launch) ==
    _kernel(
        tma_q_desc,
        tma_k_desc,
        tma_v_desc,
        tma_o_desc,
        tma_gate_desc,
        tma_q_sf_desc,
        tma_k_sf_desc,
        tma_v_sf_desc,
        lse_tensor,
        amax_o_tensor,
        sinks_tensor,
        seq_kv_lens_tensor,
        o_desc_words,
        gate_tensor,
        cutlass.Int32(SQ),
        cutlass.Int32(SKV),
        cutlass.Int32(q_supers),
        cutlass.Int32(QH),
        cutlass.Int32(B),
        cutlass.Int32(QH // KH),
        scale_softmax_log2,
        seq_q_lens_addr,
        block_table_tensor=block_table_tensor,
        block_table_v_tensor=block_table_v_tensor,
        thd_origins=origins if cutlass.const_expr(thd_origin_ptrs is not None) else None,
    ).launch(
        grid=grid_shape,
        block=[CFG.THREADS_PER_CTA, 1, 1],
        cluster=(CFG.CTA_MMA, 1, 1),
        stream=stream,
    )


def _main():
    """Minimal CLI for compile-check / perf bring-up."""
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--b", type=int, default=1)
    parser.add_argument("--hq", type=int, default=1)
    parser.add_argument("--hk", type=int, default=1)
    parser.add_argument("--sq", type=int, default=256)
    parser.add_argument("--skv", type=int, default=128)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--iters", type=int, default=0)
    args = parser.parse_args()

    print(f"[d256_mxfp8] compile b={args.b} qh={args.hq} kh={args.hk} " f"sq={args.sq} skv={args.skv}", flush=True)
    fn = compile_prepared()
    print(f"[d256_mxfp8] compile OK: {fn}", flush=True)
    if args.validate:
        print("[d256_mxfp8] --validate: see tests/run_python_sweep.py")
    return 0


from cudnn.sdpa.fwd.kernels._mxfp8_host import host as _host_prepared


@lru_cache(maxsize=None)
# == EPILOGUE_FUSION_SEAM(compile) ==
def compile_prepared(
    d_qk: int = CFG.TILE_K,
    d_v: int = CFG.TILE_O,
    has_lse: bool = True,
    lse_kind: str = "dense",
    has_amax: bool = True,
    scale_o_in_combine: bool = False,
    static_lse_strides: Optional[tuple[int, int, int]] = None,
    thd_origin_specs: Optional[tuple] = None,
) -> Callable:
    """Compile the pointer host for existing native scalar-output MXFP8 shapes."""
    cache_key = _template_key(globals(), locals(), "compile_prepared")
    from cudnn.sdpa.fwd.kernels._mxfp8_host import LSE_KINDS, compile_host

    if CFG.SPLIT_KV > 1 or CFG.PACK_GQA:
        raise NotImplementedError("prepared SM107 MXFP8 serves unsplit, unpacked plans (dense or THD)")
    if getattr(CFG, "O_BLOCK_SCALE", 0) or getattr(CFG, "PV_BF16", False):
        raise NotImplementedError("prepared MXFP8 serves FP8 Q/K/V and scalar outputs")
    if (d_qk, d_v) != (CFG.TILE_K, CFG.TILE_O):
        raise ValueError("prepared MXFP8 keeps the native head-dimension contract")
    if scale_o_in_combine:
        raise ValueError("MXFP8 has no per-tensor output scale")
    if lse_kind not in LSE_KINDS:
        raise ValueError(f"invalid prepared MXFP8 Stats layout: {lse_kind}")
    if has_lse and (lse_kind == "dense") == bool(CFG.THD_VARLEN):
        raise ValueError("prepared MXFP8 Stats layout must match dense or THD")
    if thd_origin_specs is not None and (not CFG.THD_VARLEN or CFG.SPLIT_KV != 1 or len(thd_origin_specs) != 5):
        raise ValueError("physical origins require unsplit THD and five port specifications")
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
        partial_slot=False,
        # THD: the pointer host appends (thd_q_lens, thd_kv_lens, thd_lens_form) to
        # its positional tail and passes prepared=True -- both must match _host.
        thd_slots=bool(CFG.THD_VARLEN),
        has_amax=has_amax,
        optional_amax=True,
        thd_origin_specs=thd_origin_specs,
    )


if __name__ == "__main__":
    raise SystemExit(_main())
