# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""
DSL prefill SDPA kernel — classic pipeline, per-tensor FP8 (E4M3 / E5M2), d=64/128 and paged D192/V128, SM107 (Rubin).

Verbatim sibling of ``sm100/prefill_d128_fp8.py`` (at 923fcb1a9; now ``sm100/d128_fp8_multi_q/kernel.py``) with the
Rubin-specific deltas baked in — the ``_rubin`` sibling-module pattern from
skills/cutedsl-kernel-integration (grouped_gemm precedent), so Rubin levers
never touch the shipping Blackwell kernel:

  1. **Dense FP8 MMA at K=64 per instruction** (idesc ``k_dim=1`` +
     ``TILE_K_HW=64``, the Rubin 2xFP8 path; K=32 would idle half the MMA
     rate here, while ``k_dim=1`` is silently WRONG on Blackwell — which is
     why this cannot be a shared-file flag default).
  2. **KV ring deepened to 9 stages** (GR100 SMEM; Blackwell fp8 fits 4).

Original header follows.

Classic 2-sub-tile pipeline (TILES_Q=2, two softmax warpgroups, four correction
warps, persistent try_cancel scheduler).  Per-tensor descales are LOADED
IN-KERNEL from 1-element device tensors and folded into scale_softmax_log2 /
o_scale_fused (Rule 3 — no host readback); o_scale_fused feeds the correction
epilogue's threshold_beta.  scale_s * descale_s scales O like descale_v; P keeps
the kernel's own cast bias.
Optional output dtype (DTYPE_O): FP8 in → E4M3 / E5M2 / BF16 / FP16 O.  Shares the
f16 / mxfp8 SM100 d=128 layout plus the FP8-on-Blackwell K-path:
  1. **cga2-only, STAGES_KV=4** (config; FP8 BPE=1 → 128..160 KiB SMEM).
  2. **512-col TMEM** with per-sub-tile stats on the S_acc heads (col 0/128;
     FP8 P is 4:1-packed at the S_acc tails 96/224, so the heads are free).
  3. **Manual row-max** (no LDTM.STAT).
  4. **FP8 MMA uses the Blackwell K=32 QMMA path** — idesc ``k_dim=0`` +
     ``TILE_K_HW=32`` (config).  ``NUM_KPHASES_PV`` derives from
     ``CFG.TILE_K_HW_BMM2`` (→ 4 k-steps at TILE_K_HW=32).  Confirmed by the
     cuDNN f8 reference (UTCMMA_TILE_K=32, BMM_XMMAS_K=4, kind::f8f6f4).

THD / varlen (``CFG.THD_VARLEN=1``) follows the device-built-metadata +
plan-time-envelope design (``write_thd_meta``, issue #552 / PRs #606, #608)
used by the f16 kernels — FP8 is element-addressed (no block-scale SF), so it
rides the same path: packed ``[1,T,H,D]`` with DYNAMIC token extents (the
packed totals never reach the host), the setup kernel builds the
[kv|cu_q|cu_k] metadata + per-batch O TMA descriptors device-side, and the
launch grid is sized to the MACHINE and bounded by a device-read live unit
count (issue #618; units past that total decode the batch == n_batch sentinel
and drain without loads or stores).
Ragged Stats ride the caller's declared layout (token-major (T, H) or
head-major); the amax_o atomicMax is gated on live rows. Dense path
byte-identical. Hunk-symmetric with sm100/d128_fp8_multi_q/kernel.py.
"""

from cudnn.sdpa.fwd.config_common import E4M3_P_CAST_LOG2_SCALE
from cudnn.sdpa.fwd.kernels._quantized import _descale_qk_negate_bit, _initialize_split_amax, _scale_or_one, _s_gain

from cudnn.frost.compiled_cache import template_key as _template_key
import sys
from typing import Callable, Optional, Tuple


from cutlass.base_dsl.typing import Pointer  # was the legacy DSL Pointer pre-DSL-bump
from cutlass.experimental import primitives as nvvm
from cutlass.experimental.primitives import vote_sync, VoteSync
from cutlass.experimental.cuda import tensor_map as tmap
from cutlass._mlir.dialects import arith

import cutlass
from cutlass.experimental import primitives as prims
import cutlass.cute as cute
from cudnn.frost.tile_dsl.mask import _div_up
import cuda.bindings.driver as _cuda_driver  # noqa: F401  (cute.compile pulls cuda)

from dataclasses import dataclass

from cudnn.sdpa.fwd.kernels.sm107.d128_fp8_multi_q.config import TemplateParams, make_cfg_d64, make_cfg_d128, make_cfg_d192_paged

TEMPLATE_NAME = "prefill_d128_fp8"

# The template loader (api_dsl._load_kernel_module) injects FROST_TEMPLATE_PARAMS
# as a module global before this body runs; the default keeps direct import usable.
PARAMS: TemplateParams = globals().get("FROST_TEMPLATE_PARAMS", TemplateParams(dtype_qkv=0, dtype_o=0))
CFG, _TMA = {64: make_cfg_d64, 192: make_cfg_d192_paged}.get(PARAMS.d_flavor, make_cfg_d128)(PARAMS)
if PARAMS.dual_kv_stream:
    raise ValueError("sm107/prefill_d128_fp8: dual_kv_stream (two KV streams over one Q tile) is served by sm100/d128_fp8_dual_kv/kernel.py only")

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
# Measured: spinning the ring waits is -5.8 % @ S=2K and -2.5 % @32K (dense H128; GQA 64/8 -2.7 % @32K) on this kernel,
# the most softmax-issue-bound of the family; the loss follows the hint-less first check on the ring waits (spinning
# only the idle waits is neutral, keeping the sleeping retry after a hint-less first check still loses).  Stays on the
# sleeping form until the mechanism is understood; a finding there flips this constant in one line.
SPIN_RING_WAITS: bool = False
# Rubin's dense-FP8 MMA runs K=64 per instruction, and every
# ``Tcgen05InstrDesc.build`` site in this body hardcodes the matching idesc
# ``k_dim=1``.  ``config_sm107.tile_k_hw()`` derives the 64; this guard is the
# tripwire for the pairing, which is arch-OPPOSITE (Blackwell wants k_dim=0 with
# TILE_K_HW=32) and fails SILENTLY -- a mismatch scrambles rows of the
# accumulator rather than raising (rules/mma-tma-matrix.md S1).
if CFG.TILE_K_HW_BMM1 != 64 or CFG.TILE_K_HW_BMM2 != 64:
    raise ValueError(f"{__name__}: this body's idesc k_dim=1 requires TILE_K_HW=64 on Rubin; " f"got BMM1={CFG.TILE_K_HW_BMM1} BMM2={CFG.TILE_K_HW_BMM2}")
Cfg = type(CFG)

# Static SMEM accounting for the Rubin geometry.  The 9-stage ring
# with BF16/FP16 O (~241 KiB) exceeds the STANDARD sm_10x 227 KiB per-CTA
# opt-in, and is legal on GR100 only through the sm107 oversized-SMEM
# launch mode (function attribute 16), which the required internal
# cutlass-dsl toolchain enables for its sm_107a kernels — board-validated
# e4m3->bf16 across the full suite.  The guard below is against the GR100
# HARDWARE budget so a future geometry bump fails at import with a clear
# message instead of at launch.
_GR100_SMEM_BUDGET = 320 * 1024  # usable per-CTA carveout (327 KiB capacity minus reserves)
_SMEM_BYTES = (
    CFG.TILES_Q * CFG.TILE_M * CFG.TILE_K * CFG.BPE  # Q slabs
    + CFG.STAGES_KV * (CFG.TILE_N * CFG.TILE_K // CFG.CTA_MMA) * CFG.BPE  # K ring
    + CFG.STAGES_KV * (CFG.TILE_O * CFG.TILE_N // CFG.CTA_MMA) * CFG.BPE  # V ring
    + CFG.TILES_Q * CFG.TILE_M * CFG.TILE_O * CFG.BPE_O  # O slabs
    + CFG.TILES_Q * CFG.TILE_M * 2 * 4  # row stats
    + 2048  # barriers + scheduler + tmem-ptr slack (upper bound)
)
if _SMEM_BYTES > _GR100_SMEM_BUDGET:
    raise ValueError(f"prefill_d128_fp8_sm107: SMEM {_SMEM_BYTES} B exceeds the GR100 budget ({_GR100_SMEM_BUDGET} B) — shrink STAGES_KV")
TMA_QK_ITERS = _TMA.QK_ITERS
TMA_VO_ITERS = _TMA.VO_ITERS
TMA_QK_GRANU_ELEMS = _TMA.QK_GRANU_ELEMS
TMA_VO_GRANU_ELEMS = _TMA.VO_GRANU_ELEMS

# Paged KV: a K tile (TILE_N / CTA_MMA rows per CTA) and a V tile (TILE_N rows, half the D columns per CTA under
# CGA2) load as stacks of page-row boxes, so no box straddles a page (tile_dsl.tma.tma_load_paged_tile).
PAGED_KV = bool(PARAMS.paged_kv)
PAGE_SIZE = int(PARAMS.page_size) if PAGED_KV else 0
_K_TILE_ROWS = CFG.TILE_N // CFG.CTA_MMA
K_BOX_ROWS = min(PAGE_SIZE, _K_TILE_ROWS) if PAGED_KV else _K_TILE_ROWS
V_BOX_ROWS = min(PAGE_SIZE, CFG.TILE_N) if PAGED_KV else CFG.TILE_N
K_BOXES = _K_TILE_ROWS // K_BOX_ROWS
V_BOXES = CFG.TILE_N // V_BOX_ROWS
if PAGED_KV and (K_BOX_ROWS % 8 or _K_TILE_ROWS % K_BOX_ROWS or (PAGE_SIZE > _K_TILE_ROWS and PAGE_SIZE % CFG.TILE_N)):
    raise ValueError(f"prefill_d128_fp8_sm107: page_size {PAGE_SIZE} must be a multiple of 8 dividing {_K_TILE_ROWS}, or a multiple of {CFG.TILE_N}")

# O's TMA box follows O's swizzle, not V's (under cga2 V may drop to a narrower swizzle).
# Sized in BPE_O (output dtype) — O may be written at BF16/FP16 when DTYPE_O != DTYPE_QKV.
TMA_O_GRANU_ELEMS_HOST = CFG.O_SWZ_BYTES // CFG.BPE_O
# O row bytes: TILE_O storage elements / O_PACK_DIV (E2M1 packs two per byte).
O_ROW_BYTES = CFG.TILE_O * CFG.BPE_O // CFG.O_PACK_DIV
TMA_O_ITERS_HOST = O_ROW_BYTES // CFG.O_SWZ_BYTES

from typing import NamedTuple

from cudnn.frost.tile_dsl.barrier import (
    MBarrier,
    Producer,
    Scope,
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
    abs_max_tree,
    warp_abs_max_f32,
    # SM107 fuses the MASK_NONE S load + row-max into one LDTM.STAT,
    # (tmem_load_max_reduction_x64); masked iters keep the software reduction.,
    row_max_reduction,
    tmem_load_max_reduction_x64,
    vec_scale_pair,
    fp32_to_fp8_pack,
    fp32_to_e2m1_pack,
    e4m3_scale_rcp,
    amax_to_ue8m0_rp,
    row_reduction_pair,
)
from cudnn.frost.tile_dsl import softmax_f16 as _softmax_f16
from cudnn.frost.tile_dsl.regtile import RegTile, vec_concat
from cudnn.frost.tile_dsl.mma import mma_ss, mma_ts, mma_ts_step
from cudnn.frost.tile_dsl.tma import tma_load_tile, tma_load_paged_tile, tma_store_tile, tma_store_commit, tma_store_wait, tma_tensormap_acquire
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

# Storage dtype + MMA kind dispatch keyed off CFG.DTYPE_QKV.
if CFG.DTYPE_QKV == 0:
    STORAGE_DTYPE = cutlass.Float8E4M3FN
    P_STORAGE_DTYPE = cutlass.Float8E4M3FN
    MMA_KIND = nvvm.Tcgen05MMAKind.F8F6F4
elif CFG.DTYPE_QKV == 1:
    STORAGE_DTYPE = cutlass.Float8E5M2
    P_STORAGE_DTYPE = cutlass.Float8E5M2
    MMA_KIND = nvvm.Tcgen05MMAKind.F8F6F4
else:
    raise ValueError(
        f"prefill_sdpa_fp8: DTYPE_QKV={CFG.DTYPE_QKV} not supported "
        f"(expected 0=E4M3 or 1=E5M2; use the DSL backend with --bf16/--fp16 "
        f"for the f16 kernel, or extend this dispatch for new fp8 variants)"
    )

# P -> fp8 cast bias (internal; the graph's Scale_S/Descale_S only scale O). P is quantized as
# P * 2**P_CAST_LOG2_SCALE. The lazy-rescale skip bounds P by 2**RESCALE_THRESHOLD
# (config_common.rescale_threshold), so the cast peaks at 2^(8 + 0.75) < 448 for E4M3 and
# 2^(4 + 4) for E5M2, while P down to 2^-17 (E4M3) of the row max stays above the subnormal
# floor. The bias rides the exp2 argument, so total_sum accumulates in the same scaled units
# and O_acc / total_sum cancels it; only the LSE subtracts it and the sink term is scaled to
# match. Invariant: RESCALE_THRESHOLD + P_CAST_LOG2_SCALE <= log2(448).
P_CAST_LOG2_SCALE = E4M3_P_CAST_LOG2_SCALE if CFG.DTYPE_QKV == 0 else 4.0

# DTYPE_O is independent of DTYPE_QKV (mirrors C++ Cfg::DTYPE_O — defaults to
# DTYPE_QKV but may be promoted to BF16/FP16 so a downstream consumer skips a
# dequant).  BPE_O ∈ {1, 2}.  The epilogue keeps the bit-identical hand-rolled
# 16:4 FP8 pack for DTYPE_O ∈ {0, 1}; BF16/FP16 take a generic cast + swizzled
# store (see _correction_warp_group).
if CFG.DTYPE_O == 0:
    OUT_STORAGE_DTYPE = cutlass.Float8E4M3FN
elif CFG.DTYPE_O == 1:
    OUT_STORAGE_DTYPE = cutlass.Float8E5M2
elif CFG.DTYPE_O == 2:
    OUT_STORAGE_DTYPE = cutlass.BFloat16
elif CFG.DTYPE_O == 3:
    OUT_STORAGE_DTYPE = cutlass.Float16
elif CFG.DTYPE_O in (4, 5):
    # Block-scaled O: byte containers (E2M1 packed two per byte at 4, E4M3 at
    # 5) staged through the fp8 SMEM/TMA store path; the per-block scale
    # factors go straight to gmem from the correction warps (SF_O).
    OUT_STORAGE_DTYPE = cutlass.Float8E4M3FN
else:
    raise ValueError(f"prefill_sdpa_fp8: DTYPE_O={CFG.DTYPE_O} not supported (expected 0=E4M3 / 1=E5M2 / 2=BF16 / 3=FP16 / 4=NVFP4 / 5=MXFP8)")


from cudnn.sdpa.fwd.kernels._common_blackwell import (
    make_split_helpers,
    store_fp32_partial_tile as _store_fp32_partial_tile,
    Bars,
    KvLoopBounds,
    make_classic_bars,
    compute_kv_loop_bounds,
    lpt_tile_coords,
    make_sdpa_helpers,
    running_max_step_finite_sentinel,
)

CGA_SIZE = CFG.CGA_M * CFG.CGA_N

CTA_GROUP_KIND = nvvm.CTAGroup.CTA_2 if CFG.CTA_MMA == 2 else nvvm.CTAGroup.CTA_1

# K (split along seq rows) and V (split along d_v cols) shrink by CTA_MMA;
# Q / O are per-CTA full.  At cga2 leader's expect_tx = per-CTA bytes × CTA_MMA.
qBufferElems = CFG.TILE_M * CFG.TILE_K
kBufferElems = CFG.TILE_N * CFG.TILE_K // CFG.CTA_MMA
vBufferElems = CFG.TILE_O * CFG.TILE_N // CFG.CTA_MMA
oBufferElems = CFG.TILE_M * CFG.TILE_O // CFG.O_PACK_DIV
_E11 = True
_E14B = True

kTmaTransactionBytes = kBufferElems * CFG.BPE * CFG.CTA_MMA
vTmaTransactionBytes = vBufferElems * CFG.BPE * CFG.CTA_MMA


CGA_TILE_M = CFG.TILES_Q * CFG.TILE_M * CFG.CTA_MMA
# THD uses a persistent grid + device-bounded claim counter (not the CLC
# envelope). The adapter caps the launch at min(envelope, SMs / CGA_SIZE)
# and the setup kernel publishes the live unit total it stops at.
THD_PERSISTENT = True


# SM100 llama is always cga2 → LPT reverse-row count in CGA-tile units.
_sdpa_h = make_sdpa_helpers(CFG, lpt_q_tiles_in_cga_units=True)
_decode_initial = _sdpa_h.decode_initial
_decode_payload = _sdpa_h.decode_payload
# qtrim variant: collapses the KV loop for CGA tiles entirely past the
# per-batch actual Q length (SEQ_Q_LENS_PRESENT; folds to plain bounds otherwise).
_bounds_for_tile = _sdpa_h.bounds_for_tile_qtrim
_resolve_seqlen_kv = _sdpa_h.resolve_seqlen_kv
_resolve_seqlen_q = _sdpa_h.resolve_seqlen_q

# THD / varlen — shared helpers (FP8 element-addressed like f16, per-tensor
# dequant scales, no block-scale SF).  Gated by CFG.THD_VARLEN (folds out:
# _thd_tma_offsets is (0, 0, batch_idx) dense — TMA coords byte-identical).
# TILES_Q=2: q_seq_off applies to BOTH Q slabs + both O-store slabs.
# seq_kv_lens overloaded as the THD metadata buffer (int32 len 4B+4):
#   [0..B-1]=seq_kv_lens  [B..2B]=cu_q(B+1)  [2B+1..3B+1]=cu_k(B+1)
#   [3B+2..4B+1]=batch_remap(B)  [4B+2]=live units  [4B+3]=claim counter
# The decode walks batch_remap on EVERY THD flavor, so the setup kernel must
# fill it; the trailing two words are read only by the persistent schedulers.
# The setup kernel builds it DEVICE-side from the caller's length tensors
# (issue #552) — no length ever reaches the host — and publishes the live unit
# total + claim counter, so the adapter launches a MACHINE-sized grid rather
# than the plan-time envelope (issue #618).
from cudnn.sdpa.fwd.kernels.thd_helpers import build_thd_meta_o_kv_descs_kernel as _build_thd_meta_o_kv_descs_kernel, TENSOR_MAP_QWORDS, THD_SETUP_THREADS
from cudnn.sdpa.fwd.kernels.thd_origins import build_thd_origins, origin_map_ptr, origin_tensors, origin_tma_slice
from cudnn.frost.tile_dsl.thd import thd_port_origin, exit_if_dead_thd_cluster

_TENSOR_MAP_QWORDS = TENSOR_MAP_QWORDS
_dispatch_decode_initial = _sdpa_h.dispatch_decode_initial
_dispatch_decode_payload = _sdpa_h.dispatch_decode_payload
_thd_tma_offsets = _sdpa_h.thd_tma_offsets


# === KV split ===
#
# Mechanics live in _common_blackwell.make_split_helpers, shared with the other
# SM100-line prefill flavors: each Q tile's KV loop range is cut into SPLIT_KV
# contiguous chunks, each run as its own persistent tile, and each writing a
# normalized partial O + its own LSE into a split-major workspace that
# sm100/split_combine folds with the exact log-sum-exp identity.  At
# SPLIT_KV == 1 every closure folds away and this is the classic kernel.


_split_h = make_split_helpers(
    CFG,
    bounds_for_tile=_bounds_for_tile,
    dispatch_decode_initial=_dispatch_decode_initial,
    dispatch_decode_payload=_dispatch_decode_payload,
)
SPLIT_KV = _split_h.SPLIT_KV
# A split writes fp32 partials, replacing the SMEM/TMA O path rather than
# widening it; the combine performs the only cast to O's dtype.
_FP32_PARTIALS = SPLIT_KV > 1
MAY_BE_EMPTY = _split_h.MAY_BE_EMPTY
_decode_initial_split = _split_h.decode_initial_split
_decode_payload_split = _split_h.decode_payload_split
_bounds_for_tile_split = _split_h.bounds_for_tile_split
_nomask_range_split = _split_h.nomask_range_split
_partial_batch = _split_h.partial_batch


# === PackGQA ===
HEADS_PER_TILE = CFG.QH_PER_KH if CFG.PACK_GQA else 1
TOKENS_PER_TILE = CFG.TILE_M // HEADS_PER_TILE
# A packed group that does not divide TILE_M leaves dead tail rows: the Q box
# fills LIVE_Q_ROWS, the tail is zeroed once, and no per-row store reads it.
LIVE_Q_ROWS = TOKENS_PER_TILE * HEADS_PER_TILE
CGA_TOKENS = CFG.TILES_Q * TOKENS_PER_TILE * CFG.CTA_MMA
qTmaTransactionBytes = LIVE_Q_ROWS * CFG.TILE_K * CFG.BPE * CFG.CTA_MMA


@dataclass(frozen=True)
class KernelTmemLayout:
    """Column offsets for the classic 2-sub-tile SDPA pipeline (FP8).

    Stats sit outside S_acc/O ranges so BMM1's next-iter write doesn't clobber them.
    P aliases the tail of S_acc[qs] (BMM1 finishes before P is written).
    """

    # Blackwell SM10.0 512-col TMEM cap.
    TOTAL_COLS: int = 512

    S0_OFF: int = 0
    S1_OFF: int = 128

    O0_OFF: int = 256
    O1_OFF: int = 384

    # P (FP8 4:1 packed, 32 cols each) aliases S_acc tail at 96 / 224.
    P0_OFF: int = 96
    P1_OFF: int = 224

    # SM100: stats ride the head of sub-tile qs's S_acc slot (col 0 / 128); FP8
    # P is 4:1-packed at the tails (96 / 224), so the heads are free after S is
    # read.  stats_off = STATS_OFF + qs*STATS_STRIDE.
    STATS_OFF: int = 0
    STATS_STRIDE: int = 128


# Row-sum-in-MMA: each O slot includes 16 Sigma columns after TILE_O; the sm107
# EXCLUSIVE TMEM allocation grants all 576 columns regardless of the request
# and dealloc must return the grant, so TOTAL_COLS carries it.
LAYOUT = KernelTmemLayout(TOTAL_COLS=576, O1_OFF=384, P0_OFF=512, P1_OFF=544) if _E11 else KernelTmemLayout(TOTAL_COLS=576, O1_OFF=400)

# Sigma columns ride right after each sub-tile's O so the correction warp's
# alpha-rescale covers them in the same contiguous span.
_SUM0_OFF = LAYOUT.O0_OFF + CFG.TILE_O
_SUM1_OFF = LAYOUT.O1_OFF + CFG.TILE_O

# fp8 1.0 bit pattern x4 for the ones tile (e4m3 0x38 / e5m2 0x3C).
_ONES_I32 = 0x38383838 if CFG.DTYPE_QKV == 0 else 0x3C3C3C3C

# Ones-tile geometry.  Rows = the per-CTA N-half of the Sigma MMA's N=16 B
# operand (parametrized on CTA_MMA so a future cga1 config supplies all 16
# rows from real ones instead of walking the descriptor past the tile into
# neighboring SMEM — functionally masked today only because the epilogue
# reads Sigma column 0 alone; do not rely on that).
#
# Row bytes are the sum-MMA's OWN K extent, and the tile carries its OWN
# descriptor constants (SMEM_LAYOUT_ONES / STRIDE_BYTE_OFFSET_ONES) rather than
# borrowing Q's.  Borrowing them silently coupled this buffer to a swizzle
# chosen for a DIFFERENT one: the FP8 Q swizzle is 128 B only while TILE_K * BPE
# is a multiple of 128, and at d_qk = 192 it drops to 64 B (config_sm107
# .q_swz_bytes) — too narrow for the 128 B K extent, so the descriptor would
# walk past the tile into neighbouring SMEM.  Re-swizzling is free here because
# every byte in the tile is the same value: an all-ones tile is invariant under
# any byte permutation, so only the WIDTH is load-bearing.  At d128 this is the
# same 128 B the Q atom happened to supply, so the shipped geometry is unchanged.
_ONES_ROWS = 16 // CFG.CTA_MMA
_ONES_ROW_BYTES = CFG.TILE_N * CFG.BPE
if _ONES_ROW_BYTES not in (128, 64, 32):
    raise ValueError(f"prefill_d128_fp8_sm107: ones-tile row ({_ONES_ROW_BYTES} B) is not a legal tcgen05 swizzle atom (128/64/32)")
# ...and the FILL must cover the whole tile.  The loop below stores 512 B per
# iteration (32 lanes x 16 B) and trip-counts as a floor division, so a tile
# smaller than 512 B would be left UNWRITTEN -- an all-ones operand that is not
# all ones, i.e. silently wrong row sums.  Always true today (TILE_N=128, BPE=1
# -> 1024 B at cga2), but the atom check above alone would wave through a 32 B
# row that the loop cannot fill.
if (_ONES_ROWS * _ONES_ROW_BYTES) % 512 != 0:
    raise ValueError(
        f"prefill_d128_fp8_sm107: ones tile is {_ONES_ROWS} x {_ONES_ROW_BYTES} B = "
        f"{_ONES_ROWS * _ONES_ROW_BYTES} B, not a multiple of the 512 B the fill loop stores per iteration"
    )


# --- Descriptor-window guard for the ones tile (DERIVED, not asserted) ------
# sOnes is allocated LAST and is read as an MMA operand through
# `SmemTile.desc()`, so its byte OFFSET -- not just its size -- has to stay
# inside the window this module's DESC_VERSION can address.  A version-0
# tcgen05 descriptor carries a 14-bit `start_address` (a 256 KiB window) while
# Rubin's per-CTA budget is 327 KiB, so a tile at or past 256 KiB wraps to
# offset 0 and the Sigma row-sum MMA multiplies whatever sits at the bottom of
# SMEM -- here that is sQ, so `total_sum` silently becomes a function of Q.
# No crash, no NaN: just wrong LSE and wrong O on every row
# (rules/mma-tma-matrix.md S6).
#
# Compute the offset the way the allocator does (declaration order, each slab
# 1024-B aligned) rather than restating a number in prose.  A prose figure is
# exactly what failed here: the first version of this file's docstring argued
# cga1 was safe at "208 KiB", which was Q+K+V with sO and sOnes left out -- at
# cga1 with a HALF-PRECISION O the ring halves do not apply and sOnes really
# starts at 272 KiB.  Derived, this guard covers every future config too.
def _smem_offset_of_ones() -> int:
    off = 0
    for nbytes in (
        CFG.TILES_Q * CFG.TILE_M * CFG.TILE_K * CFG.BPE,  # sQ
        CFG.STAGES_KV * (CFG.TILE_N * CFG.TILE_K // CFG.CTA_MMA) * CFG.BPE,  # sK
        CFG.STAGES_KV * (CFG.TILE_O * CFG.TILE_N // CFG.CTA_MMA) * CFG.BPE,  # sV
        CFG.TILES_Q * CFG.TILE_M * CFG.TILE_O * CFG.BPE_O,  # sO
    ):
        off = ((off + 1023) // 1024) * 1024 + nbytes
    return ((off + 1023) // 1024) * 1024


_ONES_SMEM_OFFSET = _smem_offset_of_ones()
_DESC_V0_WINDOW = 256 * 1024
if DESC_VERSION == 0 and _ONES_SMEM_OFFSET >= _DESC_V0_WINDOW:
    raise ValueError(
        f"prefill_d128_fp8_sm107: the ones tile starts at {_ONES_SMEM_OFFSET} B, at or past the "
        f"{_DESC_V0_WINDOW} B version-0 tcgen05 descriptor window (CTA_MMA={CFG.CTA_MMA}, "
        f"BPE_O={CFG.BPE_O}); its descriptor would wrap to offset 0 and the row-sum MMA "
        f"would read Q as its all-ones operand (silently wrong LSE and O). "
        f"Serve this config at CTA_MMA=2, or move the kernel to DESC_VERSION=1 and "
        f"re-validate -- version 1 is NOT a transparent widening (rules/mma-tma-matrix.md S6)."
    )


# === Kernel ===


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
    o_scale_fused: cutlass.Float32,
    # 1-element fp32 DEVICE scales (Rule 3): the descale/scale factors are
    # loaded and folded HERE — scale_softmax_log2 arrives as attn_scale*log2(e)
    # and o_scale_fused as 1.0; no host readback exists anywhere. descale_s_t /
    # scale_s_t (keyword arguments) scale O by their product.
    descale_q_t: cute.Tensor,
    descale_k_t: cute.Tensor,
    descale_v_t: cute.Tensor,
    scale_o_t: Optional[cute.Tensor],
    amax_o_tensor: Optional[cute.Tensor],
    seq_q_lens_addr: cutlass.Int64 = 0,
    o_partial_f32: Optional[cute.Tensor] = None,
    # Block-scaled O (CFG.O_BLOCK_SCALE > 0): SF_O byte buffer + its 128x4-atom
    # geometry (see _correction_warp_group). None / 0 when the mode is off.
    sf_o_tensor: Optional[cute.Tensor] = None,
    sfo_plane_stride: cutlass.Int64 = 0,
    sfo_row_off_b: cutlass.Int64 = 0,
    sfo_col_off_h: cutlass.Int64 = 0,
    sfo_cols: cutlass.Int64 = 0,
    prepared_sfo_geometry: cutlass.Constexpr = None,
    thd_origins: Optional[cute.Tensor] = None,
    block_table_tensor: Optional[cute.Tensor] = None,
    block_table_v_tensor: Optional[cute.Tensor] = None,
    paged_hnd: cutlass.Constexpr[bool] = False,
    descale_s_t: Optional[cute.Tensor] = None,
    scale_s_t: Optional[cute.Tensor] = None,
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
    if cutlass.const_expr(thd_origins is not None):
        # Setup publishes maps only for live sequences. Dead initial clusters
        # must exit before any role acquires a sentinel batch's descriptor.
        exit_if_dead_thd_cluster(seq_kv_lens_tensor, n_batch, CFG.CGA_M)
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    tidx, _, _ = cute.arch.thread_idx()

    bidx = cute.arch.block_idx()[0]
    bidy = cute.arch.block_idx()[1]
    bidz = cute.arch.block_idx()[2]

    # Q/K/V/O order matters: Tcgen05SmemDesc.build truncates start_address past
    # ~256 KiB so high-offset tiles alias to low SMEM in BMM2.
    sQ_raw = cutlass.Array(STORAGE_DTYPE, CFG.TILES_Q * qBufferElems, alignment=1024, space=cutlass.AddressSpace.smem)
    sK_raw = cutlass.Array(STORAGE_DTYPE, CFG.STAGES_KV * kBufferElems, alignment=1024, space=cutlass.AddressSpace.smem)
    sV_raw = cutlass.Array(STORAGE_DTYPE, CFG.STAGES_KV * vBufferElems, alignment=1024, space=cutlass.AddressSpace.smem)
    sO_raw = cutlass.Array(OUT_STORAGE_DTYPE, CFG.TILES_Q * oBufferElems, alignment=1024, space=cutlass.AddressSpace.smem)
    # Constant all-ones B tile for the Sigma MMA — the per-CTA N-half of
    # N=16 (_ONES_ROWS) x 128 B, K-major like a K stage; written once at
    # init, never touched by TMA.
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
        # V split along d_v under cga2 → tma_loads_per_tile shrinks by CTA_MMA.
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

    bars = make_classic_bars(CFG)
    if cutlass.const_expr(_E14B):
        sTileDec_raw = cutlass.Array(cutlass.Int32, CFG.SCHEDULER_STAGES * 16, alignment=16, space=cutlass.AddressSpace.smem)
        mb_tile_dec = MBarrier(
            cutlass.Array(cutlass.Int64, CFG.SCHEDULER_STAGES, alignment=16, space=cutlass.AddressSpace.smem),
            stages=CFG.SCHEDULER_STAGES,
            init_count=CFG.ONE_LANE,
            producer=Producer.THREAD,
        )
    else:
        sTileDec_raw = None
        mb_tile_dec = None
    if cutlass.const_expr(_E11):
        mb_s_read = MBarrier(
            cutlass.Array(cutlass.Int64, CFG.TILES_Q, alignment=16, space=cutlass.AddressSpace.smem),
            stages=CFG.TILES_Q,
            init_count=CFG.SOFTMAX_LANES * CFG.CTA_MMA,
            producer=Producer.LEADER,
            scope=Scope.LEADER,
        )
        sStats_raw = cutlass.Array(cutlass.Float32, CFG.TILES_Q * CFG.TILE_M * 2, alignment=16, space=cutlass.AddressSpace.smem)
    else:
        mb_s_read = None
        sStats_raw = None

    tmem_ptr_i32 = cutlass.Array(cutlass.Int32, 1, alignment=16, space=cutlass.AddressSpace.smem)

    # tile_id_smem stride 8 Int32/stage: 16 B try_cancel.async payload + 16 B padding.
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

    # CGA-aware mbar init counts; at CTA_MMA=1 collapse to cga1 baselines.
    READ_TILE_ARRIVERS_TOTAL = ((CFG.SOFTMAX_WARPGROUPS * CFG.SOFTMAX_WG_WARPS) + CFG.CORRECTION_WARPS + 1 + 1) * CGA_SIZE + (CFG.CGA_M // CFG.CTA_MMA)

    if warp_idx == 0:
        if nvvm.elect_sync():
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
                if cutlass.const_expr(not _E11):
                    bars.mb_stats_read[qs].init()
                bars.mb_o_full[qs].init()
                bars.mb_o_empty[qs].init()
                if cutlass.const_expr(_E11):
                    mb_s_read[qs].init()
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
            if cutlass.const_expr(_E14B):
                for _ds in range(CFG.SCHEDULER_STAGES):
                    mb_tile_dec[_ds].init()
            bars.mb_empty_mainloop.init()

    # All 32 lanes of warp 0 fill the ones tile (v4 stores, _ONES_ROWS // 4
    # iterations at 512 B per pass); the barrier below orders it before any
    # MMA reads it.
    if warp_idx == 0:
        _ones_vec = cutlass.Vector.from_elements(
            (cutlass.Int32(_ONES_I32), cutlass.Int32(_ONES_I32), cutlass.Int32(_ONES_I32), cutlass.Int32(_ONES_I32)), cutlass.Int32
        )
        for _i in cutlass.range_constexpr((_ONES_ROWS * _ONES_ROW_BYTES) // 512):
            _ones_ptr = Pointer(sOnes_raw.subview(tidx * cutlass.Int32(16) + cutlass.Int32(_i * 512)).data_ptr(), dtype=cutlass.Int32)
            _ones_ptr.store(_ones_vec, alignment=16)

    # The ones tile is written by plain SMEM stores above and then read as a
    # tcgen05 MMA operand (desc_ones) -- a generic-proxy -> async-proxy
    # boundary, which needs a REAL fence.  fence_mbarrier_init orders mbarrier
    # init and barrier_cta_sync is a CTA barrier; neither publishes the stores
    # to the async proxy (frost-tile-dsl.md S1).  Without it the first launch
    # can feed the row-sum MMA a partially-visible tile and pass on the second.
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
                    (sub // cutlass.Int32(TMA_QK_ITERS)) * cutlass.Int32(qBufferElems)
                    + (sub % cutlass.Int32(TMA_QK_ITERS)) * cutlass.Int32(CFG.TILE_M * TMA_QK_GRANU_ELEMS)
                    + cutlass.Int32(LIVE_Q_ROWS * TMA_QK_GRANU_ELEMS)
                    + within * cutlass.Int32(16 // CFG.BPE)
                )
                Pointer(sQ_raw.subview(elem_off).data_ptr(), dtype=cutlass.Int32).store(zero4, alignment=16)
    nvvm.fence_proxy("async.shared", space="cta")
    nvvm.fence_mbarrier_init()
    nvvm.barrier_cta_sync()

    # P4 cluster fence — gates cga2 cross-CTA arrives on peer init.
    if cutlass.const_expr(CFG.CTA_MMA == 2):
        cga_arrive()
        cga_wait()

    # const_expr wrap — without it the DSL stages if/else and post-branch reads NameError.
    cta_id_x = cute.arch.block_idx_in_cluster() if cutlass.const_expr(CFG.CTA_MMA == 2) else cutlass.Int32(0)
    cta_in_pair = (cta_id_x & cutlass.Int32(1)) if cutlass.const_expr(CFG.CTA_MMA == 2) else cutlass.Int32(0)
    leader_cta_id = (cta_id_x & cutlass.Int32(~1 & 0xFFFFFFFF)) if cutlass.const_expr(CFG.CTA_MMA == 2) else cutlass.Int32(0)
    mcast_mask = (cutlass.Int32(3) << leader_cta_id) if cutlass.const_expr(CFG.CTA_MMA == 2) else cutlass.Int32(0)
    # tma_mcast_mask = 1 << cta_rank — cta_group::2 routing strips bit-24 onto leader.
    tma_mcast_mask = (cutlass.Int16(1) << cta_in_pair) if cutlass.const_expr(CFG.CTA_MMA == 2) else cutlass.Int16(0)
    is_leader = cta_in_pair == cutlass.Int32(0)

    # Fold the Q/K descales into the softmax scale. The output scale is
    # folded in the correction role below so it does not live across the
    # common service-register release.
    _dsc_q = cutlass.Float32(cutlass.make_array_view(descale_q_t)[0])
    _dsc_k = cutlass.Float32(cutlass.make_array_view(descale_k_t)[0])
    scale_softmax_log2 = cute.math.abs(scale_softmax_log2 * _dsc_q * _dsc_k)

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
            mb_s_read=mb_s_read,
            sStats_raw=sStats_raw,
            sTileDec_raw=sTileDec_raw,
            mb_tile_dec=mb_tile_dec,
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
            mb_s_read=mb_s_read,
            sStats_raw=sStats_raw,
            sTileDec_raw=sTileDec_raw,
            mb_tile_dec=mb_tile_dec,
        )

    elif warp_idx >= CFG.CORR_WARP_BASE and warp_idx < CFG.CORR_WARP_BASE + CFG.CORRECTION_WARPS:
        nvvm.setmaxregister(CFG.CORRECTION_REGS, nvvm.SetMaxRegisterAction.DECREASE)
        # Only the correction role uses this scale; retain the original multiply order.
        _dsc_v = cutlass.Float32(cutlass.make_array_view(descale_v_t)[0]) * _s_gain(scale_s_t, descale_s_t)
        _scl_o = _scale_or_one(scale_o_t)
        correction_scale = o_scale_fused * _dsc_v * _scl_o
        _correction_warp_group(
            seqlen_q=seqlen_q,
            seqlen_kv=seqlen_kv,
            sO=sO,
            tmem_ptr_i32=tmem_ptr_i32,
            tidx=tidx,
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
            cta_id_x=cta_id_x,
            o_scale_fused=correction_scale,
            amax_o_tensor=amax_o_tensor,
            qh_per_kh=qh_per_kh,
            o_partial_f32=o_partial_f32,
            sf_o_tensor=sf_o_tensor,
            sfo_plane_stride=sfo_plane_stride,
            sfo_row_off_b=sfo_row_off_b,
            sfo_col_off_h=sfo_col_off_h,
            sfo_cols=sfo_cols,
            sStats_raw=sStats_raw,
            thd_origins=thd_origins,
        )

    # cga2 non-leader runs quiet body (alloc+dealloc only); cga1 folds to full path.
    elif warp_idx == CFG.MMA_WARP_ID:
        if cutlass.const_expr(CFG.CTA_MMA == 2):
            if is_leader:
                _mma_warp_group(
                    seqlen_q=seqlen_q,
                    seqlen_kv=seqlen_kv,
                    sQ=sQ,
                    sK=sK,
                    sV=sV,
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
                    descale_q_t=descale_q_t,
                    descale_k_t=descale_k_t,
                    mb_s_read=mb_s_read,
                )
            else:
                _mma_warp_quiet(tmem_ptr_i32, bars)
        else:
            _mma_warp_group(
                seqlen_q=seqlen_q,
                seqlen_kv=seqlen_kv,
                sQ=sQ,
                sK=sK,
                sV=sV,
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
                descale_q_t=descale_q_t,
                descale_k_t=descale_k_t,
                mb_s_read=mb_s_read,
            )

    elif warp_idx == CFG.TMALDG_WARP_ID:
        # Warm descriptor cache.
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
            o_desc_words=o_desc_words,
            n_q_supers=n_q_supers,
            n_qh=n_qh,
            n_batch=n_batch,
            qh_per_kh=qh_per_kh,
            is_leader=is_leader,
            cta_in_pair=cta_in_pair,
            tma_mcast_mask=tma_mcast_mask,
            sTileDec_raw=sTileDec_raw,
            mb_tile_dec=mb_tile_dec,
            thd_origins=thd_origins,
            block_table_tensor=block_table_tensor,
            block_table_v_tensor=block_table_v_tensor,
            paged_hnd=paged_hnd,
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
        # try_cancel.multicast::cluster::all — only CGA's (0,0,0) CTA issues.
        is_cga_first_cta = cta_id_x == cutlass.Int32(0)
        if cutlass.const_expr(CFG.THD_VARLEN):
            # THD: persistent grid + device-bounded claim counter, so no unit
            # past the live total is ever handed out (the CLC path would need
            # the grid to BE the work list, i.e. the plan-time envelope).
            # n_batch is a kernel argument -- do NOT re-derive it from the
            # metadata tensor's layout.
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


_kernel.set_name_prefix("cudnn")


# === TMA-LDG warp ===


# Only the common dense CLC path has a single scheduler publisher.
# THD/predecode retains local schedulers and broadcast credits.
if not CFG.THD_VARLEN:
    from cudnn.frost.tile_dsl.scheduler import read_tile_id_arrive_on_leader as read_tile_id_arrive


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
    o_desc_words,
    n_q_supers,
    n_qh,
    n_batch,
    qh_per_kh,
    is_leader,
    cta_in_pair,
    tma_mcast_mask,
    sTileDec_raw=None,
    mb_tile_dec=None,
    thd_origins: Optional[cute.Tensor] = None,
    block_table_tensor=None,
    block_table_v_tensor=None,
    paged_hnd: cutlass.Constexpr[bool] = False,
):
    """Unified TMA-LDG warp — cga1/cga2 × MASK_NONE/PADDED/CAUSAL/SWA.

    Spill-free in OTHER_REGS (40) via the q_row_base trick: pre-multiplying
    q_super_idx into q_row_base after each scheduler decode keeps the LDS.128
    result in uniform registers instead of getting STL'd to local stack.
    """
    q_empty_phase = cutlass.Int32(1)
    kv_state = PipelineState.start(phase=1)

    if cutlass.const_expr(thd_origins is not None):
        tma_q = lambda d, h, r, b: origin_tma_slice(o_desc_words, 1, n_batch, b, d, h, r)  # noqa: E731
        tma_k = lambda d, h, r, b: origin_tma_slice(o_desc_words, 2, n_batch, b, d, h, r)  # noqa: E731
        tma_v = lambda d, h, r, b: origin_tma_slice(o_desc_words, 3, n_batch, b, d, h, r)  # noqa: E731
    else:
        tma_q = GmemTileTma(tma_q_desc)
    if cutlass.const_expr(thd_origins is None and CFG.THD_VARLEN):
        # THD: K/V ride the setup kernel's RUNTIME descriptors (o_desc_words
        # slots n_batch+1 / n_batch+2), whose seq extent is clamped to the
        # packed KV total cu_k[B]. The last sequence's tile steps past that
        # total into the buffer's capacity tail; through the clamped
        # descriptors those rows are TMA-OOB and land as EXACT ZEROS — a NaN
        # tail (test_mhas_v2 poisons it) would otherwise wipe the tile via
        # BMM2's P·V (0 · NaN == NaN). Same closure shape as the dense
        # GmemTileTma, so every load site below is branch-free.
        _k_rt_ptr = (o_desc_words.iterator.raw_ptr() + (n_batch + cutlass.Int32(1)) * cutlass.Int32(_TENSOR_MAP_QWORDS)).tospace(cutlass.AddressSpace.generic)
        _v_rt_ptr = (o_desc_words.iterator.raw_ptr() + (n_batch + cutlass.Int32(2)) * cutlass.Int32(_TENSOR_MAP_QWORDS)).tospace(cutlass.AddressSpace.generic)
        # Setup publishes immutable packed-total maps for this launch.
        # Each loader warp acquires both maps before consuming any tile.
        tma_tensormap_acquire(_k_rt_ptr)
        tma_tensormap_acquire(_v_rt_ptr)
        tma_k = lambda *coords: tma_slice_runtime_desc(_k_rt_ptr, *coords)  # noqa: E731
        tma_v = lambda *coords: tma_slice_runtime_desc(_v_rt_ptr, *coords)  # noqa: E731
    elif cutlass.const_expr(thd_origins is None and PAGED_KV and paged_hnd):
        # HND pools: _host built the descriptors with dims (D, row, H_kv, page).
        _tk, _tv = GmemTileTma(tma_k_desc), GmemTileTma(tma_v_desc)
        tma_k = lambda d, h, r, p: _tk(d, r, h, p)  # noqa: E731
        tma_v = lambda d, h, r, p: _tv(d, r, h, p)  # noqa: E731
    elif cutlass.const_expr(thd_origins is None):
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
    )
    # GQA: K/V are indexed by kv-head, not Q-head; with PackGQA the decoded
    # head_idx is the PACKED head (Q head base = head_idx * G) and q_row_base is
    # in TOKEN units (rows // G).
    q_head_idx = head_idx * cutlass.Int32(HEADS_PER_TILE)
    kv_head_idx = cute.arch.make_warp_uniform(head_idx if cutlass.const_expr(CFG.PACK_GQA) else head_idx // qh_per_kh)
    q_row_base = cute.arch.make_warp_uniform(q_super_idx * cutlass.Int32(CFG.TILES_Q * TOKENS_PER_TILE))
    q_seq_off, kv_seq_off, tma_batch = _thd_tma_offsets(seq_kv_lens_tensor, batch_idx, n_batch)
    if cutlass.const_expr(thd_origins is not None):
        q_seq_off, kv_seq_off, tma_batch = cutlass.Int32(0), cutlass.Int32(0), batch_idx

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

    # Paged KV implies a padding mask (config), so eff_seqlen_kv exists here.
    n_pages_b = cutlass.Int32(0)
    first_page_b = cutlass.Int32(0)
    if cutlass.const_expr(PAGED_KV):
        n_pages_b = _div_up(eff_seqlen_kv, PAGE_SIZE)
        first_page_b = swa_first_page(eff_seqlen_q, eff_seqlen_kv, CFG.WINDOW_LEFT, CFG.MASK_FLAGS, PAGE_SIZE, bool(CFG.BOTTOM_RIGHT))

    is_valid_tile = cutlass.Int32(1)
    sched_state = PipelineState.start()

    # The DSL TMA descriptor coord is in ELEMENTS, not bytes (C++ uses UINT8 desc).
    K_ROW_OFFSET_PEER = cta_in_pair * cutlass.Int32(CFG.TILE_N // CFG.CTA_MMA)
    V_COL_OFFSET_PEER = cta_in_pair * cutlass.Int32(CFG.TILE_O // CFG.CTA_MMA)

    while is_valid_tile > cutlass.Int32(0):
        if cutlass.const_expr(thd_origins is not None):
            # The persistent loader may switch sequences after each tile.
            tma_tensormap_acquire(origin_map_ptr(o_desc_words, 1, n_batch, batch_idx))
            tma_tensormap_acquire(origin_map_ptr(o_desc_words, 2, n_batch, batch_idx))
            tma_tensormap_acquire(origin_map_ptr(o_desc_words, 3, n_batch, batch_idx))
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE)

        if cutlass.const_expr(MAY_BE_EMPTY) and (kv_right <= kv_left):
            pass
        else:
            # Prologue interleave: Q[0] → K[first] → Q[1] → V[first] → mainloop.
            kv_row_base = kv_left * CFG.TILE_N

            bars.mb_q_empty[0].wait(q_empty_phase, spin=SPIN_RING_WAITS)
            if cutlass.const_expr(CFG.CTA_MMA == 2):
                bars.mb_q_full[0].arrive(n_bytes=qTmaTransactionBytes, pred=is_leader & nvvm.elect_sync())
            else:
                bars.mb_q_full[0].arrive(n_bytes=qTmaTransactionBytes, pred=nvvm.elect_sync())
            tma_load_tile(
                sQ[0],
                tma_q(
                    cutlass.Int32(0),
                    q_head_idx,
                    q_row_base + cutlass.Int32(0 * TOKENS_PER_TILE) + q_seq_off,
                    tma_batch,
                ),
                bars.mb_q_full[0].smem_ptr,
                cta_group=CFG.CTA_MMA,
                mcast_mask=tma_mcast_mask,
            )

            bars.mb_k_empty[kv_state.idx].wait(kv_state.phase, spin=SPIN_RING_WAITS)
            if cutlass.const_expr(CFG.CTA_MMA == 2):
                bars.mb_k_full[kv_state.idx].arrive(n_bytes=kTmaTransactionBytes, pred=is_leader & nvvm.elect_sync())
            else:
                bars.mb_k_full[kv_state.idx].arrive(n_bytes=kTmaTransactionBytes, pred=nvvm.elect_sync())
            if cutlass.const_expr(PAGED_KV):
                tma_load_paged_tile(
                    sK[kv_state.idx],
                    tma_k,
                    block_table_tensor,
                    batch_idx,
                    kv_head_idx,
                    n_pages_b,
                    kv_left,
                    K_ROW_OFFSET_PEER,
                    cutlass.Int32(0),
                    bars.mb_k_full[kv_state.idx].smem_ptr,
                    tma_mcast_mask,
                    CFG.TILE_N,
                    PAGE_SIZE,
                    K_BOX_ROWS,
                    K_BOXES,
                    TMA_QK_GRANU_ELEMS,
                    CFG.CTA_MMA,
                    first_page_b=first_page_b,
                )
            else:
                tma_load_tile(
                    sK[kv_state.idx],
                    # kv_seq_off / tma_batch fold to (0, batch_idx) — dense-identity
                    # with the THD leg removed.
                    tma_k(cutlass.Int32(0), kv_head_idx, kv_row_base + K_ROW_OFFSET_PEER + kv_seq_off, tma_batch),
                    bars.mb_k_full[kv_state.idx].smem_ptr,
                    cta_group=CFG.CTA_MMA,
                    mcast_mask=tma_mcast_mask,
                    acquire=not CFG.THD_VARLEN,
                )

            bars.mb_q_empty[1].wait(q_empty_phase, spin=SPIN_RING_WAITS)
            if cutlass.const_expr(CFG.CTA_MMA == 2):
                bars.mb_q_full[1].arrive(n_bytes=qTmaTransactionBytes, pred=is_leader & nvvm.elect_sync())
            else:
                bars.mb_q_full[1].arrive(n_bytes=qTmaTransactionBytes, pred=nvvm.elect_sync())
            tma_load_tile(
                sQ[1],
                tma_q(
                    cutlass.Int32(0),
                    q_head_idx,
                    q_row_base + cutlass.Int32(1 * TOKENS_PER_TILE) + q_seq_off,
                    tma_batch,
                ),
                bars.mb_q_full[1].smem_ptr,
                cta_group=CFG.CTA_MMA,
                mcast_mask=tma_mcast_mask,
            )
            q_empty_phase = q_empty_phase ^ 1

            bars.mb_v_empty[kv_state.idx].wait(kv_state.phase, spin=SPIN_RING_WAITS)
            if cutlass.const_expr(CFG.CTA_MMA == 2):
                bars.mb_v_full[kv_state.idx].arrive(n_bytes=vTmaTransactionBytes, pred=is_leader & nvvm.elect_sync())
            else:
                bars.mb_v_full[kv_state.idx].arrive(n_bytes=vTmaTransactionBytes, pred=nvvm.elect_sync())
            if cutlass.const_expr(PAGED_KV):
                tma_load_paged_tile(
                    sV[kv_state.idx],
                    tma_v,
                    block_table_v_tensor,
                    batch_idx,
                    kv_head_idx,
                    n_pages_b,
                    kv_left,
                    cutlass.Int32(0),
                    V_COL_OFFSET_PEER,
                    bars.mb_v_full[kv_state.idx].smem_ptr,
                    tma_mcast_mask,
                    CFG.TILE_N,
                    PAGE_SIZE,
                    V_BOX_ROWS,
                    V_BOXES,
                    TMA_VO_GRANU_ELEMS,
                    CFG.CTA_MMA,
                    first_page_b=first_page_b,
                )
            else:
                tma_load_tile(
                    sV[kv_state.idx],
                    tma_v(V_COL_OFFSET_PEER, kv_head_idx, kv_row_base + kv_seq_off, tma_batch),
                    bars.mb_v_full[kv_state.idx].smem_ptr,
                    cta_group=CFG.CTA_MMA,
                    mcast_mask=tma_mcast_mask,
                    acquire=not CFG.THD_VARLEN,
                )
            kv_state = advance(kv_state, CFG.STAGES_KV)

            for kv_loop in cutlass.range(kv_left + cutlass.Int32(1), kv_right, 1, unroll=1):
                kv_row_base = kv_loop * CFG.TILE_N

                bars.mb_k_empty[kv_state.idx].wait(kv_state.phase, spin=SPIN_RING_WAITS)
                if cutlass.const_expr(CFG.CTA_MMA == 2):
                    bars.mb_k_full[kv_state.idx].arrive(n_bytes=kTmaTransactionBytes, pred=is_leader & nvvm.elect_sync())
                else:
                    bars.mb_k_full[kv_state.idx].arrive(n_bytes=kTmaTransactionBytes, pred=nvvm.elect_sync())
                if cutlass.const_expr(PAGED_KV):
                    tma_load_paged_tile(
                        sK[kv_state.idx],
                        tma_k,
                        block_table_tensor,
                        batch_idx,
                        kv_head_idx,
                        n_pages_b,
                        kv_loop,
                        K_ROW_OFFSET_PEER,
                        cutlass.Int32(0),
                        bars.mb_k_full[kv_state.idx].smem_ptr,
                        tma_mcast_mask,
                        CFG.TILE_N,
                        PAGE_SIZE,
                        K_BOX_ROWS,
                        K_BOXES,
                        TMA_QK_GRANU_ELEMS,
                        CFG.CTA_MMA,
                        first_page_b=first_page_b,
                    )
                else:
                    tma_load_tile(
                        sK[kv_state.idx],
                        tma_k(cutlass.Int32(0), kv_head_idx, kv_row_base + K_ROW_OFFSET_PEER + kv_seq_off, tma_batch),
                        bars.mb_k_full[kv_state.idx].smem_ptr,
                        cta_group=CFG.CTA_MMA,
                        mcast_mask=tma_mcast_mask,
                        acquire=not CFG.THD_VARLEN,
                    )

                bars.mb_v_empty[kv_state.idx].wait(kv_state.phase, spin=SPIN_RING_WAITS)
                if cutlass.const_expr(CFG.CTA_MMA == 2):
                    bars.mb_v_full[kv_state.idx].arrive(n_bytes=vTmaTransactionBytes, pred=is_leader & nvvm.elect_sync())
                else:
                    bars.mb_v_full[kv_state.idx].arrive(n_bytes=vTmaTransactionBytes, pred=nvvm.elect_sync())
                if cutlass.const_expr(PAGED_KV):
                    tma_load_paged_tile(
                        sV[kv_state.idx],
                        tma_v,
                        block_table_v_tensor,
                        batch_idx,
                        kv_head_idx,
                        n_pages_b,
                        kv_loop,
                        cutlass.Int32(0),
                        V_COL_OFFSET_PEER,
                        bars.mb_v_full[kv_state.idx].smem_ptr,
                        tma_mcast_mask,
                        CFG.TILE_N,
                        PAGE_SIZE,
                        V_BOX_ROWS,
                        V_BOXES,
                        TMA_VO_GRANU_ELEMS,
                        CFG.CTA_MMA,
                        first_page_b=first_page_b,
                    )
                else:
                    tma_load_tile(
                        sV[kv_state.idx],
                        tma_v(V_COL_OFFSET_PEER, kv_head_idx, kv_row_base + kv_seq_off, tma_batch),
                        bars.mb_v_full[kv_state.idx].smem_ptr,
                        cta_group=CFG.CTA_MMA,
                        mcast_mask=tma_mcast_mask,
                        acquire=not CFG.THD_VARLEN,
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
        q_head_idx = head_idx * cutlass.Int32(HEADS_PER_TILE)
        kv_head_idx = cute.arch.make_warp_uniform(head_idx if cutlass.const_expr(CFG.PACK_GQA) else head_idx // qh_per_kh)
        # q_row_base after decode drives ptxas R2UR (keeps nxt_q live before back-edge).
        q_row_base = cute.arch.make_warp_uniform(q_super_idx * cutlass.Int32(CFG.TILES_Q * TOKENS_PER_TILE))
        q_seq_off, kv_seq_off, tma_batch = _thd_tma_offsets(seq_kv_lens_tensor, batch_idx, n_batch)
        if cutlass.const_expr(thd_origins is not None):
            q_seq_off, kv_seq_off, tma_batch = cutlass.Int32(0), cutlass.Int32(0), batch_idx
        is_valid_tile = nxt_v & cutlass.Int32(1)
        if cutlass.const_expr(_E14B):
            _dkv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
            _dq = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
            _db = _bounds_for_tile_split(q_super_idx, _dq, _dkv, cta_in_pair, seq_q_lens_addr, batch_idx, split_idx, CFG.QH_PER_KH)
            if nvvm.elect_sync():
                _dw = Pointer(sTileDec_raw.subview(sched_state.idx * cutlass.Int32(16)).data_ptr(), dtype=cutlass.Int32)
                _dw.store(q_super_idx, alignment=4)
                Pointer(sTileDec_raw.subview(sched_state.idx * cutlass.Int32(16) + cutlass.Int32(1)).data_ptr(), dtype=cutlass.Int32).store(
                    head_idx, alignment=4
                )
                Pointer(sTileDec_raw.subview(sched_state.idx * cutlass.Int32(16) + cutlass.Int32(2)).data_ptr(), dtype=cutlass.Int32).store(
                    batch_idx, alignment=4
                )
                Pointer(sTileDec_raw.subview(sched_state.idx * cutlass.Int32(16) + cutlass.Int32(3)).data_ptr(), dtype=cutlass.Int32).store(
                    split_idx, alignment=4
                )
                Pointer(sTileDec_raw.subview(sched_state.idx * cutlass.Int32(16) + cutlass.Int32(4)).data_ptr(), dtype=cutlass.Int32).store(
                    is_valid_tile, alignment=4
                )
                Pointer(sTileDec_raw.subview(sched_state.idx * cutlass.Int32(16) + cutlass.Int32(5)).data_ptr(), dtype=cutlass.Int32).store(_dkv, alignment=4)
                Pointer(sTileDec_raw.subview(sched_state.idx * cutlass.Int32(16) + cutlass.Int32(6)).data_ptr(), dtype=cutlass.Int32).store(_dq, alignment=4)
                Pointer(sTileDec_raw.subview(sched_state.idx * cutlass.Int32(16) + cutlass.Int32(7)).data_ptr(), dtype=cutlass.Int32).store(
                    _db.left, alignment=4
                )
                Pointer(sTileDec_raw.subview(sched_state.idx * cutlass.Int32(16) + cutlass.Int32(8)).data_ptr(), dtype=cutlass.Int32).store(
                    _db.unmasked_lo, alignment=4
                )
                Pointer(sTileDec_raw.subview(sched_state.idx * cutlass.Int32(16) + cutlass.Int32(9)).data_ptr(), dtype=cutlass.Int32).store(
                    _db.unmasked_hi, alignment=4
                )
                Pointer(sTileDec_raw.subview(sched_state.idx * cutlass.Int32(16) + cutlass.Int32(10)).data_ptr(), dtype=cutlass.Int32).store(
                    _db.right, alignment=4
                )
                mb_tile_dec[sched_state.idx].arrive()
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

    # cga2: drain trailing empty mbar arrives before SMEM teardown.
    if cutlass.const_expr(CFG.CTA_MMA == 2):
        for _qs in cutlass.range_constexpr(CFG.TILES_Q):
            bars.mb_q_empty[_qs].wait(q_empty_phase)
        q_empty_phase = q_empty_phase ^ cutlass.Int32(1)
        for _ks in cutlass.range_constexpr(CFG.STAGES_KV):
            bars.mb_k_empty[kv_state.idx].wait(kv_state.phase)
            bars.mb_v_empty[kv_state.idx].wait(kv_state.phase)
            kv_state = advance(kv_state, CFG.STAGES_KV)
        nvvm.bar_warp_sync(cute.arch.FULL_MASK)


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
    seq_q_lens_addr,
    o_desc_words,
    seqlen_kv,
    qh_per_kh,
):
    """Persistent O-store warp; tiles claimed via scheduler's try_cancel.async."""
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

    # Per-sequence O descriptors stay immutable during this launch.
    last_o_batch = cutlass.Int32(-1)
    while is_valid_tile > cutlass.Int32(0):
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE)

        q_row_base = q_super_idx * cutlass.Int32(CFG.TILES_Q * TOKENS_PER_TILE)
        q_head_idx = head_idx * cutlass.Int32(HEADS_PER_TILE)
        # KV split: partials are stacked split-major on the workspace BATCH axis
        # (extent B*SPLIT_KV), so the store needs no new descriptor — only a
        # shifted batch coord.  Folds to batch_idx at SPLIT_KV == 1.
        o_batch = _partial_batch(batch_idx, split_idx, n_batch)

        for qs in cutlass.range_constexpr(CFG.TILES_Q):
            bars.mb_o_full[qs].wait(o_full_phase)
            # fp32 partials wrote the workspace directly, so nothing is staged
            # to copy.  Skip ONLY the store: the arrive below and any QO_ALIAS
            # handshake after it must still run, or this warp laps the loader
            # and the parity waits deadlock.
            if cutlass.const_expr(not _FP32_PARTIALS):
                # O TMA params follow O's swizzle, not V's (V and O swizzles may differ).
                if cutlass.const_expr(CFG.THD_VARLEN):
                    # THD: store each Q slab through this batch's pre-built descriptor
                    # (base at the sequence's packed row, seq extent = S_q_b → a box
                    # past S_q_b is OOB-clipped).  q_row coord is sequence-local; the
                    # batch coord collapses to 0.  Both slabs share one descriptor.
                    # DEAD unit (batch == n_batch, over-launched envelope grid —
                    # issue #552): no O rows exist and descriptor slot n_batch is
                    # never built, so skip the store; the barrier protocol below
                    # still runs.
                    if batch_idx < n_batch:
                        o_desc_ptr = (o_desc_words.iterator.raw_ptr() + batch_idx * cutlass.Int32(_TENSOR_MAP_QWORDS)).tospace(cutlass.AddressSpace.generic)
                        o_slice = tma_slice_runtime_desc(o_desc_ptr, cutlass.Int32(0), head_idx, q_row_base + cutlass.Int32(qs * CFG.TILE_M), cutlass.Int32(0))
                        if batch_idx != last_o_batch:
                            tma_tensormap_acquire(o_slice.desc_ptr)
                            last_o_batch = batch_idx
                        tma_store_tile(sO[qs], o_slice, acquire=False)
                else:
                    tma_store_tile(
                        sO[qs],
                        tma_o(cutlass.Int32(0), q_head_idx, q_row_base + cutlass.Int32(qs * TOKENS_PER_TILE), o_batch),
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


# Swizzle byte width → nvvm.Tcgen05SmemSwizzle enum.
_SWZ_ENUM = {128: 2, 64: 4, 32: 6}
SMEM_LAYOUT_Q = _SWZ_ENUM[CFG.Q_SWZ_BYTES]
SMEM_LAYOUT_K = _SWZ_ENUM[CFG.K_SWZ_BYTES]
SMEM_LAYOUT_V = _SWZ_ENUM[CFG.V_SWZ_BYTES]
SMEM_LAYOUT_O = _SWZ_ENUM[CFG.O_SWZ_BYTES]
SMEM_LAYOUT_QKO = SMEM_LAYOUT_Q
# The ones tile is descriptor-independent of Q/K (see _ONES_ROW_BYTES above).
SMEM_LAYOUT_ONES = _SWZ_ENUM[_ONES_ROW_BYTES]

# O SMEM Swizzle preset (B, 4, 3): Swz128B=(3,4,3) etc.  Third param is XOR shift, NOT B.
_O_SWZ_B = {128: 3, 64: 2, 32: 1}[CFG.O_SWZ_BYTES]
_O_SMEM_SWIZZLE = cutlass.Swizzle(_O_SWZ_B, 4, 3)
LEADING_BYTE_OFFSET_QK = 0
# SM107/Rubin FP8: K=64 dense steps.  Derive from CFG.TILE_K_HW_BMM2 (=64)
# so NUM_KPHASES_PV = TILE_N/64 = 2 k-steps stays in lockstep with the idesc
# (cf. rules §16).
_MMA_K_FP8 = CFG.TILE_K_HW_BMM2
STRIDE_BYTE_OFFSET_QK = 8 * CFG.Q_SWZ_BYTES
STRIDE_BYTE_OFFSET_ONES = 8 * _ONES_ROW_BYTES

# leading_byte_offset = 0 when (TILE_O/CTA_MMA)/8 <= 8 else TILE_N*V_SWZ_BYTES.
_CORE_MATRIX_ROWS = 8
_V_PC_COLS = CFG.TILE_O // CFG.CTA_MMA
LEADING_BYTE_OFFSET_PV = 0 if (_V_PC_COLS // _CORE_MATRIX_ROWS) <= 8 else CFG.TILE_N * CFG.V_SWZ_BYTES
STRIDE_BYTE_OFFSET_PV = 8 * CFG.V_SWZ_BYTES

NUM_KPHASES_PV = CFG.TILE_N // _MMA_K_FP8
NUM_KPHASES_PV_PER_CHUNK = NUM_KPHASES_PV // CFG.N_BMM2_CHUNKS

# softmax_precision=cudnn.data_type.HALF (TemplateParams.softmax_f16): the exponent runs as MUFU EX2.F16x2
# pairs and P casts straight from f16x2 to the FP8 pair format (the shared arms in
# cudnn.frost.tile_dsl.softmax_f16).  Exp args are bounded by RESCALE_THRESHOLD + P_CAST_LOG2_SCALE (<= 8.75, so
# P < 448): f16 range is exact there and the satfinite cast never clips (e4m3 max 448).  Default stays
# the f32 chain.  The pre-folded scale is NOT served on per-tensor FP8 (descale_q * descale_k is folded into the
# softmax scale in-kernel, see _kernel), so there is no SCALE_PREFOLDED arm and no fused shift+convert here.
SOFTMAX_F16 = int(PARAMS.softmax_f16)
_FP8_TAG_P = _softmax_f16.fp8_pair_tag(CFG.DTYPE_QKV)
_FUSED_SHIFT_CVT = False


@cute.jit
def _mma_warp_quiet(tmem_ptr_i32, bars):
    """Non-leader CTA's MMA-warp body under cga2: alloc + named-bar arrive +
    tmem_dealloc wait + dealloc.  Peer's TMEM stays allocated because leader
    reads through the cluster crossbar during collective MMA.
    """
    # All-lanes warp-collective ops — NO elect_sync gating.
    tmem_alloc(tmem_ptr_i32, LAYOUT.TOTAL_COLS, CTA_GROUP_KIND, is_exclusive=True)
    # Must match lead MMA's +1 arrive on softmax (id=1) and correction (id=2) bars.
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
    descale_q_t,
    descale_k_t,
    mb_s_read=None,
):
    """Unified MMA warp (cga1 / cga2-leader; MASK_NONE/PADDED/CAUSAL/SWA).

    Spill-free in OTHER_REGS (40).  Non-leader cga2 CTA uses _mma_warp_quiet.
    """
    tmem_alloc(tmem_ptr_i32, LAYOUT.TOTAL_COLS, CTA_GROUP_KIND, is_exclusive=True)
    nvvm.barrier_cta_arrive(1, 32 * (CFG.SOFTMAX_WARPGROUPS * CFG.SOFTMAX_WG_WARPS + 1))
    nvvm.barrier_cta_arrive(2, 32 * (CFG.CORRECTION_WARPS + 1))

    tmem_raw = nvvm.make_tmem_ptr(tmem_ptr_i32.load(), cutlass.Int8)

    # SM107/Rubin FP8: k_dim=1 = the dense K=64 (2xFP8) path — Rubin's native
    # rate; the Blackwell sibling uses k_dim=0 (K=32 QMMA), where k_dim=1 is
    # silently wrong (cuda-kernels rules §16).  Must stay in lockstep with
    # CFG.TILE_K_HW_* (=64 here) or the SMEM-desc stepping and the
    # instruction K disagree.
    idesc_qk = prims.Tcgen05InstrDesc.build(
        c_dtype=cutlass.Float32,
        a_dtype=STORAGE_DTYPE,
        b_dtype=STORAGE_DTYPE,
        n_dim=CFG.TILE_N,
        m_dim=CFG.TILE_M * CFG.CTA_MMA,
        k_dim=1,
        a_negate=int(PARAMS.negate_scores),
    )
    idesc_qk = idesc_qk ^ _descale_qk_negate_bit(descale_q_t, descale_k_t)
    idesc_pv = prims.Tcgen05InstrDesc.build(
        c_dtype=cutlass.Float32,
        a_dtype=STORAGE_DTYPE,
        b_dtype=STORAGE_DTYPE,
        n_dim=CFG.TILE_O,
        m_dim=CFG.TILE_M * CFG.CTA_MMA,
        b_major=1,
        k_dim=1,
    )
    bmm1_desc = MmaDesc(
        M=CFG.TILE_M * CFG.CTA_MMA,
        N=CFG.TILE_N,
        K=CFG.TILE_K,
        bpe_a=CFG.BPE,
        bpe_b=CFG.BPE,
        tile_k_hw=CFG.TILE_K_HW_BMM1,
        btranspose=False,
        cta_group=CFG.CTA_MMA,
        idesc=idesc_qk,
        kind=MMA_KIND,
    )
    bmm2_desc = MmaDesc(
        M=CFG.TILE_M * CFG.CTA_MMA,
        N=CFG.TILE_O,
        K=CFG.TILE_N,
        bpe_a=CFG.BPE,
        bpe_b=CFG.BPE,
        tile_k_hw=CFG.TILE_K_HW_BMM2,
        btranspose=True,
        k_subtile=CFG.V_SWZ_BYTES // CFG.BPE,
        cta_group=CFG.CTA_MMA,
        idesc=idesc_pv,
        kind=MMA_KIND,
    )

    desc_Q0 = sQ[0].desc()
    desc_Q1 = sQ[1].desc()

    # Row-sum in MMA: an N=16 ones-BMM (P x ones) accumulates the softmax
    # denominator into the Sigma columns beside O.  B rides the constant
    # K-major ones tile (any N-split of an all-ones matrix is all-ones, so
    # the cga2 halves are symmetric for free).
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
        kind=MMA_KIND,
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
    sf_phase = cutlass.Int32(0)
    # Init unconditionally so type stays stable across const_expr branches.
    empty_mainloop_phase = cutlass.Int32(0)
    # Stats-consumed gate (one flip per tile per sub-tile): the prologue BMM1
    # overwrites the S_acc HEAD where the PREVIOUS tile's final
    # (total_max, total_sum) stats live until the correction epilogue has read
    # them.  q_full/k_full alone do NOT order that read before the BMM1 (Q/K
    # can be resident well before correction finishes its epilogue — the fp8
    # epilogue's amax reductions + LSE/O gmem stores widen the window on
    # multi-wave grids, corrupting the next tile's stats/O nondeterministically).
    # Bootstrap phase 1: the first tile has no prior stats to protect, so the
    # wait passes immediately.
    stats_read_phase = cutlass.Int32(1)

    is_valid_tile = cutlass.Int32(1)
    sched_state = PipelineState.start()

    while is_valid_tile > cutlass.Int32(0):
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE)

        if cutlass.const_expr(MAY_BE_EMPTY) and (kv_right <= kv_left):
            # Empty-kv tile: fire bmm2_done so softmax/corr phases stay in lockstep.
            bars.mb_empty_mainloop.wait(empty_mainloop_phase, spin=SPIN_RING_WAITS)
            empty_mainloop_phase = empty_mainloop_phase ^ cutlass.Int32(1)
            # Keep the stats-read gate in lockstep — correction's epilogue
            # (and its mb_stats_read arrive) runs for empty tiles too.
            if cutlass.const_expr(not _E11):
                bars.mb_stats_read[0].wait(stats_read_phase, spin=SPIN_RING_WAITS)
                bars.mb_stats_read[1].wait(stats_read_phase, spin=SPIN_RING_WAITS)
            elect_p = nvvm.elect_sync()
            bars.mb_bmm2_done[0].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
            bars.mb_bmm2_done[1].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
        else:
            # mb_stats_read[qs] gates each prologue BMM1 on the correction
            # epilogue having READ the previous tile's final stats from the
            # S_acc head this BMM1 is about to overwrite (q_full/k_full don't
            # order that).
            bars.mb_q_full[0].wait(q_full_phase, spin=SPIN_RING_WAITS)
            bars.mb_k_full[kv_state.idx].wait(kv_state.phase, spin=SPIN_RING_WAITS)
            if cutlass.const_expr(not _E11):
                bars.mb_stats_read[0].wait(stats_read_phase, spin=SPIN_RING_WAITS)
            desc_K = sK[kv_state.idx].desc()
            mma_ss(bmm1_desc, desc_Q0, desc_K, (tmem_raw.subview(LAYOUT.S0_OFF)))
            elect_p = nvvm.elect_sync()
            bars.mb_bmm1_done[0].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)

            bars.mb_q_full[1].wait(q_full_phase, spin=SPIN_RING_WAITS)
            if cutlass.const_expr(not _E11):
                bars.mb_stats_read[1].wait(stats_read_phase, spin=SPIN_RING_WAITS)
            mma_ss(bmm1_desc, desc_Q1, desc_K, (tmem_raw.subview(LAYOUT.S1_OFF)))
            elect_p = nvvm.elect_sync()
            bars.mb_bmm1_done[1].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
            bars.mb_k_empty[kv_state.idx].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)

            q_full_phase = q_full_phase ^ 1

            if cutlass.const_expr(_E11):
                for kv_loop in cutlass.range(kv_left + cutlass.Int32(1), kv_right, 1, unroll=1):
                    old_state = kv_state
                    kv_state = advance(kv_state, CFG.STAGES_KV)

                    bars.mb_v_full[old_state.idx].wait(old_state.phase, spin=SPIN_RING_WAITS)
                    desc_V = sV[old_state.idx].desc()
                    is_not_first_bmm2 = cutlass.Boolean(kv_loop != (kv_left + cutlass.Int32(1)))

                    mb_s_read[0].wait(sf_phase, spin=SPIN_RING_WAITS)
                    bars.mb_k_full[kv_state.idx].wait(kv_state.phase, spin=SPIN_RING_WAITS)
                    desc_K = sK[kv_state.idx].desc()
                    mma_ss(bmm1_desc, desc_Q0, desc_K, (tmem_raw.subview(LAYOUT.S0_OFF)))
                    elect_p = nvvm.elect_sync()
                    bars.mb_bmm1_done[0].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)

                    bars.mb_bmm2_ready[0 * CFG.N_BMM2_CHUNKS + 0].wait(bmm2_ready_phase, spin=SPIN_RING_WAITS)
                    accum_b2 = is_not_first_bmm2
                    for local_k in cutlass.range_constexpr(NUM_KPHASES_PV_PER_CHUNK):
                        mma_ts_step(bmm2_desc, (tmem_raw.subview(LAYOUT.P0_OFF)), desc_V, (tmem_raw.subview(LAYOUT.O0_OFF)), local_k, accum_b2)
                        accum_b2 = cutlass.Boolean(True)
                    # Chunk 1 folds out at N_BMM2_CHUNKS=1 (full NUM_KPHASES_PV in chunk 0).
                    if cutlass.const_expr(CFG.N_BMM2_CHUNKS == 2):
                        bars.mb_bmm2_ready[0 * CFG.N_BMM2_CHUNKS + 1].wait(bmm2_ready_phase, spin=SPIN_RING_WAITS)
                        for local_k in cutlass.range_constexpr(NUM_KPHASES_PV_PER_CHUNK):
                            mma_ts_step(
                                bmm2_desc,
                                (tmem_raw.subview(LAYOUT.P0_OFF)),
                                desc_V,
                                (tmem_raw.subview(LAYOUT.O0_OFF)),
                                NUM_KPHASES_PV_PER_CHUNK + local_k,
                                cutlass.Boolean(True),
                            )
                    if cutlass.const_expr(not _E11):
                        mma_ts(sum_desc, (tmem_raw.subview(LAYOUT.P0_OFF)), desc_ones, (tmem_raw.subview(_SUM0_OFF)), accumulate=is_not_first_bmm2)
                    elect_p = nvvm.elect_sync()
                    bars.mb_bmm2_done[0].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)

                    mb_s_read[1].wait(sf_phase, spin=SPIN_RING_WAITS)
                    mma_ss(bmm1_desc, desc_Q1, desc_K, (tmem_raw.subview(LAYOUT.S1_OFF)))
                    elect_p = nvvm.elect_sync()
                    bars.mb_bmm1_done[1].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
                    bars.mb_k_empty[kv_state.idx].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)

                    sf_phase = sf_phase ^ 1
                    bars.mb_bmm2_ready[1 * CFG.N_BMM2_CHUNKS + 0].wait(bmm2_ready_phase, spin=SPIN_RING_WAITS)
                    accum_b2 = is_not_first_bmm2
                    for local_k in cutlass.range_constexpr(NUM_KPHASES_PV_PER_CHUNK):
                        mma_ts_step(bmm2_desc, (tmem_raw.subview(LAYOUT.P1_OFF)), desc_V, (tmem_raw.subview(LAYOUT.O1_OFF)), local_k, accum_b2)
                        accum_b2 = cutlass.Boolean(True)
                    if cutlass.const_expr(CFG.N_BMM2_CHUNKS == 2):
                        bars.mb_bmm2_ready[1 * CFG.N_BMM2_CHUNKS + 1].wait(bmm2_ready_phase, spin=SPIN_RING_WAITS)
                        for local_k in cutlass.range_constexpr(NUM_KPHASES_PV_PER_CHUNK):
                            mma_ts_step(
                                bmm2_desc,
                                (tmem_raw.subview(LAYOUT.P1_OFF)),
                                desc_V,
                                (tmem_raw.subview(LAYOUT.O1_OFF)),
                                NUM_KPHASES_PV_PER_CHUNK + local_k,
                                cutlass.Boolean(True),
                            )
                    if cutlass.const_expr(not _E11):
                        mma_ts(sum_desc, (tmem_raw.subview(LAYOUT.P1_OFF)), desc_ones, (tmem_raw.subview(_SUM1_OFF)), accumulate=is_not_first_bmm2)
                    elect_p = nvvm.elect_sync()
                    bars.mb_bmm2_done[1].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
                    bars.mb_v_empty[old_state.idx].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)

                    bmm2_ready_phase = bmm2_ready_phase ^ 1
            else:
                for kv_loop in cutlass.range(kv_left + cutlass.Int32(1), kv_right, 1, unroll=1):
                    old_state = kv_state
                    kv_state = advance(kv_state, CFG.STAGES_KV)

                    bars.mb_v_full[old_state.idx].wait(old_state.phase, spin=SPIN_RING_WAITS)
                    desc_V = sV[old_state.idx].desc()
                    is_not_first_bmm2 = cutlass.Boolean(kv_loop != (kv_left + cutlass.Int32(1)))

                    bars.mb_bmm2_ready[0 * CFG.N_BMM2_CHUNKS + 0].wait(bmm2_ready_phase, spin=SPIN_RING_WAITS)
                    accum_b2 = is_not_first_bmm2
                    for local_k in cutlass.range_constexpr(NUM_KPHASES_PV_PER_CHUNK):
                        mma_ts_step(bmm2_desc, (tmem_raw.subview(LAYOUT.P0_OFF)), desc_V, (tmem_raw.subview(LAYOUT.O0_OFF)), local_k, accum_b2)
                        accum_b2 = cutlass.Boolean(True)
                    # Chunk 1 folds out at N_BMM2_CHUNKS=1 (full NUM_KPHASES_PV in chunk 0).
                    if cutlass.const_expr(CFG.N_BMM2_CHUNKS == 2):
                        bars.mb_bmm2_ready[0 * CFG.N_BMM2_CHUNKS + 1].wait(bmm2_ready_phase, spin=SPIN_RING_WAITS)
                        for local_k in cutlass.range_constexpr(NUM_KPHASES_PV_PER_CHUNK):
                            mma_ts_step(
                                bmm2_desc,
                                (tmem_raw.subview(LAYOUT.P0_OFF)),
                                desc_V,
                                (tmem_raw.subview(LAYOUT.O0_OFF)),
                                NUM_KPHASES_PV_PER_CHUNK + local_k,
                                cutlass.Boolean(True),
                            )
                    if cutlass.const_expr(not _E11):
                        mma_ts(sum_desc, (tmem_raw.subview(LAYOUT.P0_OFF)), desc_ones, (tmem_raw.subview(_SUM0_OFF)), accumulate=is_not_first_bmm2)
                    elect_p = nvvm.elect_sync()
                    bars.mb_bmm2_done[0].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)

                    bars.mb_k_full[kv_state.idx].wait(kv_state.phase, spin=SPIN_RING_WAITS)
                    desc_K = sK[kv_state.idx].desc()
                    mma_ss(bmm1_desc, desc_Q0, desc_K, (tmem_raw.subview(LAYOUT.S0_OFF)))
                    elect_p = nvvm.elect_sync()
                    bars.mb_bmm1_done[0].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)

                    bars.mb_bmm2_ready[1 * CFG.N_BMM2_CHUNKS + 0].wait(bmm2_ready_phase, spin=SPIN_RING_WAITS)
                    accum_b2 = is_not_first_bmm2
                    for local_k in cutlass.range_constexpr(NUM_KPHASES_PV_PER_CHUNK):
                        mma_ts_step(bmm2_desc, (tmem_raw.subview(LAYOUT.P1_OFF)), desc_V, (tmem_raw.subview(LAYOUT.O1_OFF)), local_k, accum_b2)
                        accum_b2 = cutlass.Boolean(True)
                    if cutlass.const_expr(CFG.N_BMM2_CHUNKS == 2):
                        bars.mb_bmm2_ready[1 * CFG.N_BMM2_CHUNKS + 1].wait(bmm2_ready_phase, spin=SPIN_RING_WAITS)
                        for local_k in cutlass.range_constexpr(NUM_KPHASES_PV_PER_CHUNK):
                            mma_ts_step(
                                bmm2_desc,
                                (tmem_raw.subview(LAYOUT.P1_OFF)),
                                desc_V,
                                (tmem_raw.subview(LAYOUT.O1_OFF)),
                                NUM_KPHASES_PV_PER_CHUNK + local_k,
                                cutlass.Boolean(True),
                            )
                    if cutlass.const_expr(not _E11):
                        mma_ts(sum_desc, (tmem_raw.subview(LAYOUT.P1_OFF)), desc_ones, (tmem_raw.subview(_SUM1_OFF)), accumulate=is_not_first_bmm2)
                    elect_p = nvvm.elect_sync()
                    bars.mb_bmm2_done[1].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
                    bars.mb_v_empty[old_state.idx].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)

                    mma_ss(bmm1_desc, desc_Q1, desc_K, (tmem_raw.subview(LAYOUT.S1_OFF)))
                    elect_p = nvvm.elect_sync()
                    bars.mb_bmm1_done[1].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
                    bars.mb_k_empty[kv_state.idx].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)

                    bmm2_ready_phase = bmm2_ready_phase ^ 1

            # Epilogue BMM2 always runs (n_kv >= 1).
            elect_p = nvvm.elect_sync()
            for qs in cutlass.range_constexpr(CFG.TILES_Q):
                bars.mb_q_empty[qs].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)

            bars.mb_v_full[kv_state.idx].wait(kv_state.phase, spin=SPIN_RING_WAITS)
            desc_V = sV[kv_state.idx].desc()
            is_not_first_bmm2_epi = cutlass.Boolean((kv_right - kv_left) != cutlass.Int32(1))

            bars.mb_bmm2_ready[0 * CFG.N_BMM2_CHUNKS + 0].wait(bmm2_ready_phase, spin=SPIN_RING_WAITS)
            accum_b2 = is_not_first_bmm2_epi
            for local_k in cutlass.range_constexpr(NUM_KPHASES_PV_PER_CHUNK):
                mma_ts_step(bmm2_desc, (tmem_raw.subview(LAYOUT.P0_OFF)), desc_V, (tmem_raw.subview(LAYOUT.O0_OFF)), local_k, accum_b2)
                accum_b2 = cutlass.Boolean(True)
            if cutlass.const_expr(CFG.N_BMM2_CHUNKS == 2):
                bars.mb_bmm2_ready[0 * CFG.N_BMM2_CHUNKS + 1].wait(bmm2_ready_phase, spin=SPIN_RING_WAITS)
                for local_k in cutlass.range_constexpr(NUM_KPHASES_PV_PER_CHUNK):
                    mma_ts_step(
                        bmm2_desc,
                        (tmem_raw.subview(LAYOUT.P0_OFF)),
                        desc_V,
                        (tmem_raw.subview(LAYOUT.O0_OFF)),
                        NUM_KPHASES_PV_PER_CHUNK + local_k,
                        cutlass.Boolean(True),
                    )
            if cutlass.const_expr(not _E11):
                mma_ts(sum_desc, (tmem_raw.subview(LAYOUT.P0_OFF)), desc_ones, (tmem_raw.subview(_SUM0_OFF)), accumulate=is_not_first_bmm2_epi)
            elect_p = nvvm.elect_sync()
            bars.mb_bmm2_done[0].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)

            bars.mb_bmm2_ready[1 * CFG.N_BMM2_CHUNKS + 0].wait(bmm2_ready_phase, spin=SPIN_RING_WAITS)
            accum_b2 = is_not_first_bmm2_epi
            for local_k in cutlass.range_constexpr(NUM_KPHASES_PV_PER_CHUNK):
                mma_ts_step(bmm2_desc, (tmem_raw.subview(LAYOUT.P1_OFF)), desc_V, (tmem_raw.subview(LAYOUT.O1_OFF)), local_k, accum_b2)
                accum_b2 = cutlass.Boolean(True)
            if cutlass.const_expr(CFG.N_BMM2_CHUNKS == 2):
                bars.mb_bmm2_ready[1 * CFG.N_BMM2_CHUNKS + 1].wait(bmm2_ready_phase, spin=SPIN_RING_WAITS)
                for local_k in cutlass.range_constexpr(NUM_KPHASES_PV_PER_CHUNK):
                    mma_ts_step(
                        bmm2_desc,
                        (tmem_raw.subview(LAYOUT.P1_OFF)),
                        desc_V,
                        (tmem_raw.subview(LAYOUT.O1_OFF)),
                        NUM_KPHASES_PV_PER_CHUNK + local_k,
                        cutlass.Boolean(True),
                    )
            if cutlass.const_expr(not _E11):
                mma_ts(sum_desc, (tmem_raw.subview(LAYOUT.P1_OFF)), desc_ones, (tmem_raw.subview(_SUM1_OFF)), accumulate=is_not_first_bmm2_epi)
            elect_p = nvvm.elect_sync()
            bars.mb_bmm2_done[1].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
            bars.mb_v_empty[kv_state.idx].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)

            bmm2_ready_phase = bmm2_ready_phase ^ 1
            kv_state = advance(kv_state, CFG.STAGES_KV)

        # One correction-epilogue arrive per tile per sub-tile — flip once per tile.
        stats_read_phase = stats_read_phase ^ 1
        if cutlass.const_expr(_E11):
            if kv_right > kv_left:
                mb_s_read[0].wait(sf_phase, spin=SPIN_RING_WAITS)
                mb_s_read[1].wait(sf_phase, spin=SPIN_RING_WAITS)
                sf_phase = sf_phase ^ 1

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
    if cutlass.const_expr(not _E11):
        for _qs in cutlass.range_constexpr(CFG.TILES_Q):
            bars.mb_stats_read[_qs].wait(stats_read_phase)

    bars.mb_tmem_dealloc.wait(cutlass.Int32(0))
    tmem_dealloc(tmem_ptr_i32, LAYOUT.TOTAL_COLS, CTA_GROUP_KIND)


@cute.jit
def _softmax_kv_body(
    apply_mask: cutlass.Constexpr[bool],
    sub_tile_id: cutlass.Constexpr[int],
    has_lse: cutlass.Constexpr[bool],
    kv_loop,
    tmem_ptr_i32,
    bars,
    q_abs,
    eff_seqlen_kv,
    eff_seqlen_q,
    scale_log2,
    total_max,
    total_sum,
    leader_cta_id,
    tid_in_wg=None,
    p_free_phase=None,
    mb_s_read=None,
    sStats_raw=None,
):
    """Per-kv-iter softmax body; returns updated (total_max, total_sum).

    ``has_lse`` (stats requested) re-enables the fp32 register row-sum of the
    unquantized P into ``total_sum`` -- the exact denominator of the PUBLISHED
    LSE; O is normalized by Sigma in both specializations.

    Compile-time apply_mask picks the load+max strategy:
    - False: tcgen05.ld.red.f32.max fast path (fused HW row-max).
    - True: chunked load + apply_mask_chunk + sw row_max_reduction.
    HW max can't observe NEG_INFINITY written after the load, so masked
    iters fall back; 3-segment kv-loop keeps the fast path on interior iters.

    Phase tracking for mb_bmm1_done / mb_stat_empty is hoisted to the caller
    so ptxas places phases in URs (lowers to USYNCS.PHASECHK.TRANS64 instead
    of per-thread SYNCS+NANOSLEEP).
    """
    tmem_S_off = LAYOUT.S0_OFF if sub_tile_id == 0 else LAYOUT.S1_OFF
    tmem_P_off = LAYOUT.P0_OFF if sub_tile_id == 0 else LAYOUT.P1_OFF
    stats_off = LAYOUT.STATS_OFF + sub_tile_id * LAYOUT.STATS_STRIDE
    CHUNK = 64
    P_COLS_PER_CHUNK = CHUNK // 4
    N_CHUNKS = CFG.N_BMM2_CHUNKS
    NEG_INF = cutlass.Float32(-3.4028235e38)
    RESCALE_THRESHOLD = cutlass.Float32(CFG.RESCALE_THRESHOLD)

    # tcgen05.ld/st auto-derives row from warp_id; address needs col only.
    tmem_base = tmem_ptr_i32.load()
    s_addr_base = tmem_base + cutlass.Int32(tmem_S_off)
    p_addr_base = tmem_base + cutlass.Int32(tmem_P_off)
    stats_addr = tmem_base + cutlass.Int32(stats_off)

    # const_expr wrap — without it MLIR cf.if NameErrors reg_S_vec post-branch.
    if cutlass.const_expr(apply_mask):
        # Comprehensions (not for+append) so the tracer sees fully-formed lists.
        kv_col_base = kv_loop * cutlass.Int32(CFG.TILE_N)
        raw_chunks = [
            nvvm.tcgen05_ld(
                "32x32b",
                nvvm.make_tmem_ptr(s_addr_base + cutlass.Int32(c * CHUNK), cutlass.Float32),
                num=CHUNK,
            )
            for c in range(N_CHUNKS)
        ]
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
                window_right=CFG.WINDOW_RIGHT,
            )
            for c in range(N_CHUNKS)
        ]
        chunks_max = [row_max_reduction(chunks_S[c]) for c in range(N_CHUNKS)]
        reg_S_vec = vec_concat(chunks_S)
        current_max_unscaled = chunks_max[0]
        for m in chunks_max[1:]:
            current_max_unscaled = cute.math.max(current_max_unscaled, m)
    else:
        # SM107 has LDTM.STAT: one tcgen05.ld.red.f32.max per 64-col chunk does
        # the S_acc load AND the row-max in one op (data regs + max at index
        # CHUNK).  Unmasked iters only — the fused max reduces before a mask
        # could be applied (masked iters take the software path above).
        res_chunks = [tmem_load_max_reduction_x64(s_addr_base + cutlass.Int32(c * CHUNK)) for c in range(N_CHUNKS)]
        raw_chunks = [cutlass.Vector.from_elements(tuple(r[:CHUNK]), cutlass.Int32).bitcast(cutlass.Float32) for r in res_chunks]
        chunks_max = [cutlass.Vector.from_elements((r[CHUNK],), cutlass.Int32).bitcast(cutlass.Float32)[0] for r in res_chunks]
        reg_S_vec = vec_concat(raw_chunks)
        current_max_unscaled = chunks_max[0]
        for m in chunks_max[1:]:
            current_max_unscaled = cute.math.max(current_max_unscaled, m)

    # size= explicit — Vector.shape[0] is MLIR-typed after vec_concat.
    reg_S = RegTile(reg_S_vec, size=CFG.TILE_N)
    # current_max_unscaled is the tile's RAW row max -- exactly NEG_INF (the finite mask sentinel) iff every column of
    # this tile is masked; running_max_step_finite_sentinel keys its dead-tile select on it.  scale_log2 carries the
    # per-tensor descale fold, so the scaled sentinel stays finite under the quantizer's descales and overflows under unit ones.
    current_max = current_max_unscaled * scale_log2

    # sync the warpgroups before the stat-store.
    if sub_tile_id == 1:
        nvvm.barrier_cta_sync(barrier_id=8, thread_count=256)

    # Online softmax with the RESCALE_THRESHOLD skip: the running max, alpha and the exp2 shift of this tile.  A tile that
    # is fully masked AHEAD of the row's first live key is selected out of the state (total_max stays NEG_INF, alpha = 1,
    # shift 0 -> P = 0 on every column): the finite mask sentinel never becomes the running max (scaled by scale_log2 > 1
    # it overflowed to -inf and the shift read -inf - (-inf) = NaN into P; below that every masked
    # column published P = 1, mass that only alpha = 0 at the next live tile wiped -- a multiply by zero).  Folded out
    # of the MASK_NONE build; a row with no live key at all still ends its loop at (NEG_INF, 0) and is published by the
    # epilogue's row_dead / _kv_empty select.
    total_max, alpha, new_total_max = running_max_step_finite_sentinel(
        current_max_unscaled, current_max, total_max, NEG_INF, RESCALE_THRESHOLD, masked=CFG.MASK_FLAGS != MASK_NONE
    )

    if cutlass.const_expr(_E11):
        Pointer(sStats_raw.subview((cutlass.Int32(sub_tile_id * CFG.TILE_M) + tid_in_wg) * cutlass.Int32(2)).data_ptr(), dtype=cutlass.Float32).store(
            alpha, alignment=4
        )
    else:
        alpha_vec = cutlass.Vector.from_elements((alpha,), cutlass.Float32)
        nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(stats_addr, cutlass.Float32), alpha_vec)
        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
    bars.mb_stat_full[sub_tile_id].arrive()
    if cutlass.const_expr(_E11):
        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
        mb_s_read[sub_tile_id].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)
        bars.mb_bmm2_done[sub_tile_id].wait(p_free_phase, spin=SPIN_RING_WAITS)
        p_free_phase = p_free_phase ^ 1

    # Manual unroll — tracer intercepts range_constexpr in ways that break
    # slice.indices() inside RegTile[]; N_CHUNKS ∈ {1,2} so explicit is cleaner.
    # P-cast bias: exp2(x + P_CAST_LOG2_SCALE) = 2^4 * P — the sum picks up
    # the same factor, so normalization cancels it (see P_CAST_LOG2_SCALE).
    reg_S = reg_S * scale_log2 - (new_total_max - cutlass.Float32(P_CAST_LOG2_SCALE))

    chunk_S_0 = reg_S[0:CHUNK].vec
    if cutlass.const_expr(SOFTMAX_F16):
        if cutlass.const_expr(has_lse or _E11):
            p_words_0, p_sum_0 = _softmax_f16.f16_exp_chunk_sum(chunk_S_0, _FP8_TAG_P)
        else:
            p_words_0 = _softmax_f16.f16_exp_chunk(chunk_S_0, _FP8_TAG_P)
        nvvm.tcgen05_st(
            "32x32b",
            nvvm.make_tmem_ptr(p_addr_base, cutlass.Int32),
            p_words_0,
        )
    else:
        chunk_P_0 = cute.math.exp2(chunk_S_0, fastmath=True)
        chunk_P_0_fp8 = chunk_P_0.to(STORAGE_DTYPE)
        nvvm.tcgen05_st(
            "32x32b",
            nvvm.make_tmem_ptr(p_addr_base, cutlass.Float32),
            chunk_P_0_fp8,
        )
    nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
    bars.mb_bmm2_ready[sub_tile_id * N_CHUNKS + 0].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)

    if cutlass.const_expr(N_CHUNKS == 2):
        chunk_S_1 = reg_S[CHUNK : 2 * CHUNK].vec
        if cutlass.const_expr(SOFTMAX_F16):
            if cutlass.const_expr(has_lse or _E11):
                p_words_1, p_sum_1 = _softmax_f16.f16_exp_chunk_sum(chunk_S_1, _FP8_TAG_P)
            else:
                p_words_1 = _softmax_f16.f16_exp_chunk(chunk_S_1, _FP8_TAG_P)
            nvvm.tcgen05_st(
                "32x32b",
                nvvm.make_tmem_ptr(
                    p_addr_base + cutlass.Int32(P_COLS_PER_CHUNK),
                    cutlass.Int32,
                ),
                p_words_1,
            )
        else:
            chunk_P_1 = cute.math.exp2(chunk_S_1, fastmath=True)
            chunk_P_1_fp8 = chunk_P_1.to(STORAGE_DTYPE)
            nvvm.tcgen05_st(
                "32x32b",
                nvvm.make_tmem_ptr(
                    p_addr_base + cutlass.Int32(P_COLS_PER_CHUNK),
                    cutlass.Float32,
                ),
                chunk_P_1_fp8,
            )
        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
        bars.mb_bmm2_ready[sub_tile_id * N_CHUNKS + 1].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)

    if sub_tile_id == 0:
        nvvm.barrier_cta_sync(barrier_id=8, thread_count=256)

    if cutlass.const_expr(has_lse or _E11):
        # Stats requested: the PUBLISHED LSE needs the EXACT fp32 denominator, so the
        # register-file row-sum of the UNQUANTIZED P comes back for this specialization
        # only.  Sigma (the ones-MMA over the quantized P) still normalizes O -- summing
        # the QUANTIZED P is right for O's numerator but off by up to ~1e-2 in the LSE
        # (3 mantissa bits; rms 3e-3, no P scale fixes it), and cuDNN's fp8 backward
        # recomputes P = exp(S - LSE) from the published stats: test_mhas_v2
        # fp8_bwd_ragged test31 (Rubin CI) lost one dK row to an fp8 dS rounding flip.
        # Placed AFTER both P publishes so the reduction never delays them; the
        # stats-less (inference) specialization traces none of this.
        if cutlass.const_expr(SOFTMAX_F16):
            new_p_sum_pair = p_sum_0
            if cutlass.const_expr(N_CHUNKS == 2):
                new_p_sum_pair = new_p_sum_pair + p_sum_1
        else:
            new_p_sum_pair = row_reduction_pair(chunk_P_0)
            if cutlass.const_expr(N_CHUNKS == 2):
                new_p_sum_pair = new_p_sum_pair + row_reduction_pair(chunk_P_1)
        alpha_pair = cutlass.Vector.from_elements((alpha, alpha), cutlass.Float32)
        total_sum = total_sum * alpha_pair + new_p_sum_pair
    # Without stats total_sum stays zeros -- the final stats store's sum word is
    # dead (the correction reads the Sigma column for O in both specializations).
    return total_max, total_sum, p_free_phase


@cute.jit
def _softmax_warp_group(
    sub_tile_id: cutlass.Constexpr[int],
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
    mb_s_read=None,
    sStats_raw=None,
    sTileDec_raw=None,
    mb_tile_dec=None,
):
    """Softmax warp group: online softmax per kv iter, one lane per S_acc row.

    Tracks (total_max, total_sum) with RESCALE_THRESHOLD skip, publishes alpha
    to corr, writes P at S_acc tail, fires bmm2_ready[sub][chunk].
    """
    # Wait on MMA's TMEM-publish bar BEFORE tmem_ptr_i32.load() — else stale base.
    nvvm.barrier_cta_sync(barrier_id=1, thread_count=32 * (CFG.SOFTMAX_WARPGROUPS * CFG.SOFTMAX_WG_WARPS + 1))

    tmem_S_off = LAYOUT.S0_OFF if sub_tile_id == 0 else LAYOUT.S1_OFF
    tmem_P_off = LAYOUT.P0_OFF if sub_tile_id == 0 else LAYOUT.P1_OFF

    NEG_INF = cutlass.Float32(-3.4028235e38)

    CHUNK = 64
    P_COLS_PER_CHUNK = CHUNK // 4
    stats_off = LAYOUT.STATS_OFF + sub_tile_id * LAYOUT.STATS_STRIDE

    # Phase trackers persist (XOR) across tile boundaries.
    bmm1_phase = cutlass.Int32(0)
    stat_empty_phase = cutlass.Int32(1)  # bootstrap pre-armed at phase 1 so first wait passes
    # init phase=1, XOR after; each softmax wg waits its own O slot (see the top-of-tile wait).
    epilogue_state = cutlass.Int32(1)

    # total_sum is Vector[Float32, 2] (even/odd partials) so per-iter update
    # lowers to packed FMUL2+FADD2; folded to scalar once outside the kv loop.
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
    p_free_phase = cutlass.Int32(1)

    while is_valid_tile > cutlass.Int32(0):
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE)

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
        # PackGQA: q_abs is the row's TOKEN index (row // G): every mask
        # predicate downstream is a token-space compare, and all G rows of one
        # token share it.
        q_row_coord = q_super_idx * cutlass.Int32(CFG.TILES_Q * TOKENS_PER_TILE)
        q_abs = q_row_coord + cutlass.Int32(sub_tile_id * TOKENS_PER_TILE) + (tid_in_wg // cutlass.Int32(HEADS_PER_TILE))
        # Bootstrap stat_empty wait lifts wait off per-iter critical path so
        # α publish + stat_full fire back-to-back.
        bars.mb_stat_empty[sub_tile_id].wait(stat_empty_phase, spin=SPIN_RING_WAITS)
        stat_empty_phase = stat_empty_phase ^ 1
        # 3-segment kv loop: LEFT-masked | unmasked (fast HW max) | RIGHT-masked.
        # MASK_NONE folds masked sub-loops out at trace time.
        if cutlass.const_expr(CFG.MASK_FLAGS == MASK_NONE):
            for kv_loop in cutlass.range(bounds.left, bounds.right, 1, unroll=1):
                bars.mb_bmm1_done[sub_tile_id].wait(bmm1_phase, spin=SPIN_RING_WAITS)
                bmm1_phase = bmm1_phase ^ 1
                total_max, total_sum, p_free_phase = _softmax_kv_body(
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
                    leader_cta_id,
                    tid_in_wg,
                    p_free_phase,
                    mb_s_read,
                    sStats_raw,
                )
                bars.mb_stat_empty[sub_tile_id].wait(stat_empty_phase, spin=SPIN_RING_WAITS)
                stat_empty_phase = stat_empty_phase ^ 1
        else:
            for kv_loop in cutlass.range(bounds.left, bounds.unmasked_lo, 1, unroll=1):
                bars.mb_bmm1_done[sub_tile_id].wait(bmm1_phase, spin=SPIN_RING_WAITS)
                bmm1_phase = bmm1_phase ^ 1
                total_max, total_sum, p_free_phase = _softmax_kv_body(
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
                    leader_cta_id,
                    tid_in_wg,
                    p_free_phase,
                    mb_s_read,
                    sStats_raw,
                )
                bars.mb_stat_empty[sub_tile_id].wait(stat_empty_phase, spin=SPIN_RING_WAITS)
                stat_empty_phase = stat_empty_phase ^ 1
            for kv_loop in cutlass.range(bounds.unmasked_lo, bounds.unmasked_hi, 1, unroll=1):
                bars.mb_bmm1_done[sub_tile_id].wait(bmm1_phase, spin=SPIN_RING_WAITS)
                bmm1_phase = bmm1_phase ^ 1
                total_max, total_sum, p_free_phase = _softmax_kv_body(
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
                    leader_cta_id,
                    tid_in_wg,
                    p_free_phase,
                    mb_s_read,
                    sStats_raw,
                )
                bars.mb_stat_empty[sub_tile_id].wait(stat_empty_phase, spin=SPIN_RING_WAITS)
                stat_empty_phase = stat_empty_phase ^ 1
            for kv_loop in cutlass.range(bounds.unmasked_hi, bounds.right, 1, unroll=1):
                bars.mb_bmm1_done[sub_tile_id].wait(bmm1_phase, spin=SPIN_RING_WAITS)
                bmm1_phase = bmm1_phase ^ 1
                total_max, total_sum, p_free_phase = _softmax_kv_body(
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
                    leader_cta_id,
                    tid_in_wg,
                    p_free_phase,
                    mb_s_read,
                    sStats_raw,
                )
                bars.mb_stat_empty[sub_tile_id].wait(stat_empty_phase, spin=SPIN_RING_WAITS)
                stat_empty_phase = stat_empty_phase ^ 1

        if cutlass.const_expr(_E11 and MAY_BE_EMPTY):
            if bounds.right <= bounds.left:
                p_free_phase = p_free_phase ^ 1
        # End-of-kv: publish (total_max, total_sum_final) — corr does LSE.
        total_sum_scalar = total_sum[0] + total_sum[1]

        stats_vec_epi = cutlass.Vector.from_elements((total_max, total_sum_scalar), cutlass.Float32)
        if cutlass.const_expr(_E11):
            Pointer(sStats_raw.subview((cutlass.Int32(sub_tile_id * CFG.TILE_M) + tid_in_wg) * cutlass.Int32(2)).data_ptr(), dtype=cutlass.Float32).store(
                stats_vec_epi, alignment=8
            )
        else:
            stats_addr_epi = tmem_ptr_i32.load() + cutlass.Int32(stats_off)
            nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(stats_addr_epi, cutlass.Float32), stats_vec_epi)
            nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
        bars.mb_stat_full[sub_tile_id].arrive()

        # make_warp_uniform keeps scheduler payload in URs across the back-edge.
        if cutlass.const_expr(_E14B):
            mb_tile_dec[sched_state.idx].wait(sched_state.phase, spin=SPIN_RING_WAITS)
            q_super_idx = cute.arch.make_warp_uniform(
                cutlass.Int32(
                    Pointer(sTileDec_raw.subview(sched_state.idx * cutlass.Int32(16) + cutlass.Int32(0)).data_ptr(), dtype=cutlass.Int32).load(alignment=4)
                )
            )
            head_idx = cute.arch.make_warp_uniform(
                cutlass.Int32(
                    Pointer(sTileDec_raw.subview(sched_state.idx * cutlass.Int32(16) + cutlass.Int32(1)).data_ptr(), dtype=cutlass.Int32).load(alignment=4)
                )
            )
            batch_idx = cute.arch.make_warp_uniform(
                cutlass.Int32(
                    Pointer(sTileDec_raw.subview(sched_state.idx * cutlass.Int32(16) + cutlass.Int32(2)).data_ptr(), dtype=cutlass.Int32).load(alignment=4)
                )
            )
            split_idx = cute.arch.make_warp_uniform(
                cutlass.Int32(
                    Pointer(sTileDec_raw.subview(sched_state.idx * cutlass.Int32(16) + cutlass.Int32(3)).data_ptr(), dtype=cutlass.Int32).load(alignment=4)
                )
            )
            is_valid_tile = cute.arch.make_warp_uniform(
                cutlass.Int32(
                    Pointer(sTileDec_raw.subview(sched_state.idx * cutlass.Int32(16) + cutlass.Int32(4)).data_ptr(), dtype=cutlass.Int32).load(alignment=4)
                )
            )
            eff_seqlen_kv = cute.arch.make_warp_uniform(
                cutlass.Int32(
                    Pointer(sTileDec_raw.subview(sched_state.idx * cutlass.Int32(16) + cutlass.Int32(5)).data_ptr(), dtype=cutlass.Int32).load(alignment=4)
                )
            )
            eff_seqlen_q = cute.arch.make_warp_uniform(
                cutlass.Int32(
                    Pointer(sTileDec_raw.subview(sched_state.idx * cutlass.Int32(16) + cutlass.Int32(6)).data_ptr(), dtype=cutlass.Int32).load(alignment=4)
                )
            )
            bounds = KvLoopBounds(
                left=cute.arch.make_warp_uniform(
                    cutlass.Int32(
                        Pointer(sTileDec_raw.subview(sched_state.idx * cutlass.Int32(16) + cutlass.Int32(7)).data_ptr(), dtype=cutlass.Int32).load(alignment=4)
                    )
                ),
                unmasked_lo=cute.arch.make_warp_uniform(
                    cutlass.Int32(
                        Pointer(sTileDec_raw.subview(sched_state.idx * cutlass.Int32(16) + cutlass.Int32(8)).data_ptr(), dtype=cutlass.Int32).load(alignment=4)
                    )
                ),
                unmasked_hi=cute.arch.make_warp_uniform(
                    cutlass.Int32(
                        Pointer(sTileDec_raw.subview(sched_state.idx * cutlass.Int32(16) + cutlass.Int32(9)).data_ptr(), dtype=cutlass.Int32).load(alignment=4)
                    )
                ),
                right=cute.arch.make_warp_uniform(
                    cutlass.Int32(
                        Pointer(sTileDec_raw.subview(sched_state.idx * cutlass.Int32(16) + cutlass.Int32(10)).data_ptr(), dtype=cutlass.Int32).load(alignment=4)
                    )
                ),
            )
            sched_state = advance(sched_state, CFG.SCHEDULER_STAGES)
        else:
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
    sinks_tensor: cute.Tensor,
    seq_kv_lens_tensor,
    seq_q_lens_addr,
    n_q_supers,
    n_qh,
    n_batch,
    leader_cta_id,
    cta_in_pair,
    cta_id_x,
    o_scale_fused,
    amax_o_tensor,
    qh_per_kh,
    o_partial_f32=None,
    sf_o_tensor=None,
    sfo_plane_stride=0,
    sfo_row_off_b=0,
    sfo_col_off_h=0,
    sfo_cols=0,
    sStats_raw=None,
    thd_origins: Optional[cute.Tensor] = None,
):
    """Correction warp group: 4 warps × 32 lanes = 128, one lane per O row.

    Per-kv rescales O by α (skipped via all_alpha_one ballot).  Per-tile
    epilogue normalizes O by 1/total_sum, casts to fp8, swizzled-stores to sO,
    fires o_full.  Holds the P14 end-of-tile catch-up flip on bmm2_done_phase.
    """
    # Wait on MMA TMEM-publish bar BEFORE tmem_ptr_i32.load() — else stale base.
    nvvm.barrier_cta_sync(barrier_id=2, thread_count=32 * (CFG.CORRECTION_WARPS + 1))

    tid_raw = cute.arch.thread_idx()[0]
    tid_in_wg = tid_raw - cutlass.Int32(CFG.CORR_WARP_BASE * 32)

    # O_CHUNK=16 keeps live range short — O_CHUNK=32 spilled correction-warp regs.
    O_CHUNK = 16
    N_CHUNKS_O = CFG.TILE_O // O_CHUNK
    # The alpha-rescale must also cover the 16 Sigma columns right after O
    # (the running denominator rescales exactly like O); the epilogue store
    # loops keep the real TILE_O width.
    N_CHUNKS_O_RESCALE = (CFG.TILE_O + (0 if _E11 else 16)) // O_CHUNK
    O_CHUNK_EPI = 64
    N_CHUNKS_O_EPI = CFG.TILE_O // O_CHUNK_EPI
    # D_BLOCK_SIZE must use O_SWZ_B not V_SWZ_B (under cga2 V may drop swizzle).
    # Sized in BPE_O so it stays consistent with the BPE_O-derived O_SWZ_BYTES
    # (these feed the FP8 store branch only; the BF16/FP16 branch is self-contained).
    TMA_O_ITERS = O_ROW_BYTES // CFG.O_SWZ_BYTES
    D_BLOCK_SIZE = CFG.TILE_O // TMA_O_ITERS
    TMA_O_GRANU_ELEMS = CFG.TILE_M * D_BLOCK_SIZE

    stat_full_phase = cutlass.Int32(0)
    # bmm2_done starts at phase=0; iter 0 skipped — first wait at kv_loop=1.
    bmm2_done_phase = cutlass.Int32(0)
    o_empty_phase = cutlass.Int32(1)  # bootstrap pre-armed at phase 1 so first wait passes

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
    # Carry the CTA's Q row base as a uniform value through the tile loop.
    # Only the per-thread offset in the epilogue varies within the warp.
    q_row_base = cute.arch.make_warp_uniform(q_super_idx * cutlass.Int32(CFG.TILES_Q * TOKENS_PER_TILE))
    is_valid_tile = cutlass.Int32(1)
    sched_state = PipelineState.start()

    eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)

    eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
    bounds = _bounds_for_tile_split(q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx, split_idx, CFG.QH_PER_KH)

    while is_valid_tile > cutlass.Int32(0):
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE)
        # Iter-0 skip: MMA's iter-0 BMM2 uses init_d=False so α-rescale is unneeded.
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

                if cutlass.const_expr(_E11):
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

                # all_alpha_one ballot: rescale skipped once softmax stops bumping max.
                alpha_is_one = alpha == cutlass.Float32(1.0)
                all_alpha_one = vote_sync(0xFFFFFFFF, alpha_is_one, VoteSync.ALL)

                bars.mb_stat_empty[qs].arrive()

                bars.mb_bmm2_done[qs].wait(bmm2_done_phase, spin=SPIN_RING_WAITS)

                # Split O_CHUNK=16 into 2× O_HALF=8 LDTM/STTM issued back-to-back —
                # distinct scoreboard slots overlap second LDTM with first's wait.
                # vec_scale_pair emits mul_packed_f32x2 → SASS FMUL2.
                O_HALF = O_CHUNK // 2
                if ~all_alpha_one:
                    for chunk_idx in cutlass.range_constexpr(N_CHUNKS_O_RESCALE):
                        o_addr_a = tmem_base_iter + cutlass.Int32(tmem_O_off + chunk_idx * O_CHUNK)
                        o_addr_b = tmem_base_iter + cutlass.Int32(tmem_O_off + chunk_idx * O_CHUNK + O_HALF)
                        o_a = nvvm.tcgen05_ld(
                            "32x32b",
                            nvvm.make_tmem_ptr(o_addr_a, cutlass.Float32),
                            num=O_HALF,
                        )
                        o_b = nvvm.tcgen05_ld(
                            "32x32b",
                            nvvm.make_tmem_ptr(o_addr_b, cutlass.Float32),
                            num=O_HALF,
                        )
                        s_a = vec_scale_pair(o_a, alpha, O_HALF)
                        s_b = vec_scale_pair(o_b, alpha, O_HALF)
                        nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(o_addr_a, cutlass.Float32), s_a)
                        nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(o_addr_b, cutlass.Float32), s_b)
                nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)

                bars.mb_bmm2_ready[qs * CFG.N_BMM2_CHUNKS + 0].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)

            stat_full_phase = stat_full_phase ^ 1
            bmm2_done_phase = bmm2_done_phase ^ 1

        tmem_base_epi = tmem_ptr_i32.load()
        for qs in cutlass.range_constexpr(CFG.TILES_Q):
            stats_off = LAYOUT.STATS_OFF + qs * LAYOUT.STATS_STRIDE
            tmem_O_off = LAYOUT.O0_OFF if qs == 0 else LAYOUT.O1_OFF

            bars.mb_bmm2_done[qs].wait(bmm2_done_phase, spin=SPIN_RING_WAITS)

            # softmax fires stat_full once more after kv loop for (total_max, total_sum_final).
            bars.mb_stat_full[qs].wait(stat_full_phase, spin=SPIN_RING_WAITS)

            if cutlass.const_expr(_E11):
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
            total_max_scaled = stats_vec[0]  # log2-units
            # The denominator lives in the Sigma column (alpha-consistent via
            # the shared rescale); the stats word 1 is dead.  bmm2_done above
            # ordered the last ones-MMA.  Empty-kv tiles never ran a BMM2, so
            # Sigma is stale there — max == -inf marks them; fall back to 0
            # (the LSE = -inf convention).
            if cutlass.const_expr(_E11):
                _sum_word = stats_vec[1]
            else:
                _sum_vec = nvvm.tcgen05_ld(
                    "32x32b",
                    nvvm.make_tmem_ptr(tmem_base_epi + cutlass.Int32(tmem_O_off + CFG.TILE_O), cutlass.Float32),
                    num=1,
                )
                nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
                _sum_word = _sum_vec[0]
            _NEG_INF_EPI = cutlass.Float32(-3.4028235e38)
            total_sum = cutlass.Float32(
                arith.select(
                    (total_max_scaled == _NEG_INF_EPI).ir_value(),
                    cutlass.Float32(0.0).ir_value(),
                    _sum_word.ir_value(),
                )
            )
            # The LSE's denominator is the EXACT fp32 row-sum the softmax warps publish in
            # stats word 1 when stats are requested (see _softmax_kv_body has_lse); Sigma
            # above sums the fp8-QUANTIZED P, which normalizes O but is not the LSE cuDNN's
            # backward recomputes P from.  Word 1 is dead (zeros) without stats.  Same
            # empty-tile select as Sigma so the -inf convention below holds on both.
            total_sum_lse = total_sum
            if cutlass.const_expr(lse_tensor is not None):
                total_sum_lse = cutlass.Float32(
                    arith.select(
                        (total_max_scaled == _NEG_INF_EPI).ir_value(),
                        cutlass.Float32(0.0).ir_value(),
                        stats_vec[1].ir_value(),
                    )
                )

            bars.mb_stat_empty[qs].arrive()
            # Release MMA's NEXT-tile prologue BMM1 into this S_acc slot: the
            # final stats ride the slot HEAD and are now safely in registers
            # (tcgen05_wait LOAD above).  Cross-CTA arrive on the leader under
            # cga2 — the collective BMM1 writes both peers' TMEM.
            if cutlass.const_expr(not _E11):
                bars.mb_stats_read[qs].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)

            inv_sum = cutlass.Float32(0.0)  # pre-declare for DSL if-staging
            # Same reason: row_dead is only bound under some mask/sink configs, but
            # the fp32-partial store reads it unconditionally.  False here means
            # 'not dead'; the branches below override it where it is meaningful.
            row_dead = cutlass.Float32(0.0) > cutlass.Float32(1.0)
            lse_val = cutlass.Float32(0.0)  # pre-declare; computed in both branches
            q_row_global = q_row_base + cutlass.Int32(qs * TOKENS_PER_TILE) + (tid_in_wg // cutlass.Int32(HEADS_PER_TILE))
            row_head_idx = head_idx * cutlass.Int32(HEADS_PER_TILE) + (tid_in_wg % cutlass.Int32(HEADS_PER_TILE))
            LN2 = cutlass.Float32(0.6931471805599453)
            total_max_nat = total_max_scaled * LN2
            # Dead row (no valid KV column at all): O := 0 in BOTH branches
            # (with a sink the denominator is finite but the O numerator is an
            # empty sum).  total_sum >= 2^P_CAST_LOG2_SCALE for any alive row
            # so this never fires spuriously.
            row_dead = total_sum <= cutlass.Float32(0.0)
            if cutlass.const_expr(CFG.HAS_SINK):
                sinks_arr = cutlass.make_array_view(sinks_tensor)
                sink_logit = sinks_arr[row_head_idx]
                new_max = cute.math.max(total_max_nat, sink_logit)
                scale = cute.math.exp(total_max_nat - new_max, fastmath=True)
                # total_sum is in 2^P_CAST_LOG2_SCALE units — lift the sink term
                # into the same units, then take the constant back out of the LSE.
                new_sum = total_sum * scale + cute.math.exp(sink_logit - new_max, fastmath=True) * cutlass.Float32(2.0**P_CAST_LOG2_SCALE)
                new_sum_lse = total_sum_lse * scale + cute.math.exp(sink_logit - new_max, fastmath=True) * cutlass.Float32(2.0**P_CAST_LOG2_SCALE)
                lse_val = new_max + cute.math.log(new_sum_lse, fastmath=True) - cutlass.Float32(P_CAST_LOG2_SCALE) * LN2
                inv_sum = (scale * o_scale_fused) / new_sum
            else:
                # total_sum carries 2^P_CAST_LOG2_SCALE — subtract the constant.
                lse_val = total_max_nat + cute.math.log(total_sum_lse, fastmath=True) - cutlass.Float32(P_CAST_LOG2_SCALE) * LN2
                # Safe inverse: avoid div by 0 on fully-masked rows.
                inv_sum = o_scale_fused / cute.math.max(total_sum, cutlass.Float32(1e-30))
                # Dead row without a sink: LSE := -inf on top of O := 0.
                neg_inf_lse = cutlass.Float32(float("-inf"))
                lse_val = cutlass.Float32(arith.select(row_dead.ir_value(), neg_inf_lse.ir_value(), lse_val.ir_value()))
                inv_sum = cutlass.Float32(arith.select(row_dead.ir_value(), cutlass.Float32(0.0).ir_value(), inv_sum.ir_value()))

            if cutlass.const_expr(CFG.SEQ_Q_LENS_PRESENT):
                # Dense padded-Q trim: q rows >= seq_len_q[b] write O := 0 / LSE := -inf,
                # applied AFTER the sink branch (a trimmed row is dead even with a sink);
                # folded into row_dead so the O store's select sanitizes NaN padding.
                _sq_arr = cute.make_tensor(cute.make_ptr(cutlass.Int32, seq_q_lens_addr, cute.AddressSpace.gmem, assumed_align=4), cute.make_layout(1 << 24))
                row_trim = q_row_global >= cutlass.Int32(_sq_arr[cutlass.Int32(batch_idx)])
                lse_val = cutlass.Float32(arith.select(row_trim.ir_value(), cutlass.Float32(float("-inf")).ir_value(), lse_val.ir_value()))
                inv_sum = cutlass.Float32(arith.select(row_trim.ir_value(), cutlass.Float32(0.0).ir_value(), inv_sum.ir_value()))
                row_dead = row_dead | row_trim

            # Base-2 Stats; split-KV partials are configured to remain natural.
            if cutlass.const_expr(CFG.STATS_LOG2 and SPLIT_KV == 1):
                lse_val = lse_val * cutlass.Float32(1.4426950408889634)

            # cga2 OOB-row guard: cluster Q rows can exceed seqlen_q.
            if cutlass.const_expr(CFG.THD_VARLEN):
                # THD: q_row_global is sequence-local; the row is valid against
                # the per-sequence Q length from the device metadata (negative
                # for the dead-unit sentinel batch == n_batch — issue #552 —
                # so no dead-unit row ever writes LSE or feeds amax_o). The
                # packed ragged-Stats LSE is written in the caller's declared
                # layout — token-major rank-2 [T, QH] (index
                # [cu_q[b] + local, head]) or head-major rank-3
                # [1, QH, head_stride] (index [0, head, cu_q[b] + local]).
                _cu = cutlass.make_array_view(seq_kv_lens_tensor)
                _cu_q_b = cutlass.Int32(_cu[n_batch + batch_idx])
                _s_q_b = cutlass.Int32(_cu[n_batch + batch_idx + cutlass.Int32(1)]) - _cu_q_b
                _row_valid = q_row_global < _s_q_b
                if cutlass.const_expr(LIVE_Q_ROWS < CFG.TILE_M):
                    # A dead row's row // G names the next tile's first token: it must not store anything.
                    _row_valid = _row_valid & (tid_in_wg < cutlass.Int32(LIVE_Q_ROWS))
                if cutlass.const_expr(lse_tensor is not None):
                    if _row_valid:
                        lse_arr = cutlass.make_array_view(lse_tensor)
                        _stats_base = _cu_q_b
                        if cutlass.const_expr(thd_origins is not None):
                            _stats_base = thd_port_origin(thd_origins, 4, batch_idx, _cu_q_b)
                        if cutlass.const_expr(len(lse_tensor.shape) == 2):
                            lse_arr[_stats_base + q_row_global, head_idx] = lse_val
                        else:
                            if cutlass.const_expr(len(lse_tensor.shape) == 4):
                                # rank-4 = per-batch padded Stats (B, QH, s_max, 1) in the declared strides, no ragged offsets
                                lse_arr[batch_idx, head_idx, q_row_global, 0] = lse_val
                            else:
                                lse_arr[cutlass.Int32(0), head_idx, _stats_base + q_row_global] = lse_val
            else:
                _row_valid = q_row_global < seqlen_q
                if cutlass.const_expr(LIVE_Q_ROWS < CFG.TILE_M):
                    _row_valid = _row_valid & (tid_in_wg < cutlass.Int32(LIVE_Q_ROWS))
                if _row_valid:
                    if cutlass.const_expr(lse_tensor is not None):
                        lse_arr = cutlass.make_array_view(lse_tensor)
                        # This chunk's LSE goes to its own split-major slot, matching where
                        # TMA-STG put the chunk's O.  The pair (O_s, lse_s) is everything
                        # the combine needs.  Folds to batch_idx at SPLIT_KV == 1.
                        lse_batch = _partial_batch(batch_idx, split_idx, n_batch)
                        lse_arr[lse_batch, row_head_idx, q_row_global] = lse_val

            # amax_o = max over valid rows of |o_scaled| (the fp32 pre-cast output). Divided
            # by scale_o in api to give the pre-quant output amax (cuDNN FP8 ref, in-kernel).
            if cutlass.const_expr(amax_o_tensor is not None):
                _amax_o_ptr = Pointer(amax_o_tensor.iterator.raw_ptr(), dtype=cutlass.Int32)
                _amax_o_local = opaque_f32_zero()  # not a constant: it feeds fmax_f32's inline_ptx

            sO_sub_base = sO[qs].base

            if cutlass.const_expr(_FP32_PARTIALS):
                # fp32 partials: the accumulator goes straight to the workspace,
                # bypassing the SMEM O tile and its TMA store.
                _store_fp32_partial_tile(
                    o_partial_f32,
                    tmem_base_epi,
                    tmem_O_off,
                    inv_sum,
                    row_dead,
                    _row_valid,
                    _partial_batch(batch_idx, split_idx, n_batch),
                    q_row_global,
                    row_head_idx,
                    CFG.TILE_O,
                    O_CHUNK,
                )
                bars.mb_o_empty[qs].wait(o_empty_phase, spin=SPIN_RING_WAITS)
            else:
                if cutlass.const_expr(CFG.DTYPE_O <= 1):
                    # FP8 output (DTYPE_O ∈ {0,1}): hand-rolled 16:4 fp8 pack +
                    # STS.128 — forces F2FP outputs into a register quad so STS.128
                    # needs no PRMT to gather them (vs the DSL store_swizzled which
                    # folds the swizzle XOR via byte-level PRMT).  Bit-identical to
                    # the DTYPE_O == DTYPE_QKV path.
                    _SWZ_BYTES_C = CFG.O_SWZ_BYTES
                    _SWZ_SHIFT_C = 3 - _O_SWZ_B
                    _SWZ_MASK_C = (1 << _O_SWZ_B) - 1
                    _SUBTILE_BYTES_C = CFG.TILE_M * _SWZ_BYTES_C

                    row_base_bytes = tid_in_wg * cutlass.Int32(_SWZ_BYTES_C)
                    row_xor_field = ((tid_in_wg >> cutlass.Int32(_SWZ_SHIFT_C)) & cutlass.Int32(_SWZ_MASK_C)) << cutlass.Int32(4)

                    for chunk_pair in cutlass.range_constexpr(N_CHUNKS_O // 2):
                        o_pair = [
                            nvvm.tcgen05_ld(
                                "32x32b",
                                nvvm.make_tmem_ptr(tmem_base_epi + cutlass.Int32(tmem_O_off + (2 * chunk_pair + j) * O_CHUNK), cutlass.Float32),
                                num=O_CHUNK,
                            )
                            for j in range(2)
                        ]
                        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
                        for chunk_j in cutlass.range_constexpr(2):
                            chunk_idx = 2 * chunk_pair + chunk_j
                            o_chunk = o_pair[chunk_j]
                            o_scaled = o_chunk * inv_sum
                            o_elems = [o_scaled[i] for i in range(O_CHUNK)]

                            if cutlass.const_expr(amax_o_tensor is not None):
                                _amax_o_local = fmax_f32(_amax_o_local, abs_max_tree(o_elems))

                            o_packed_raw = fp32_to_fp8_pack(o_elems, dtype=OUT_STORAGE_DTYPE)
                            _zero_i = cutlass.Int32(0)
                            o_packed_v = cutlass.Vector.from_elements(
                                tuple(cutlass.Int32(arith.select(row_dead.ir_value(), _zero_i.ir_value(), o_packed_raw[i].ir_value())) for i in range(4)),
                                cutlass.Int32,
                            )

                            col_elems = chunk_idx * O_CHUNK
                            block_idx = col_elems // D_BLOCK_SIZE
                            col_in_block_bytes = (col_elems % D_BLOCK_SIZE) * CFG.BPE_O
                            block_off_bytes = block_idx * _SUBTILE_BYTES_C

                            swizzled_in_row = row_xor_field ^ cutlass.Int32(col_in_block_bytes)
                            addr_off_bytes = cutlass.Int32(block_off_bytes) + row_base_bytes + swizzled_in_row

                            # Re-type pointer to Int32 so 4-i32 store maps to one st.shared.v4.b32.
                            fp8_ptr = sO_sub_base.subview(addr_off_bytes).data_ptr()
                            i32_ptr = Pointer(fp8_ptr, dtype=cutlass.Int32)
                            if chunk_idx == 0:
                                bars.mb_o_empty[qs].wait(o_empty_phase, spin=SPIN_RING_WAITS)
                            i32_ptr.store(o_packed_v, alignment=16)
                elif cutlass.const_expr(CFG.O_BLOCK_SCALE > 0):
                    # Block-scaled O (DTYPE_O 4 = E2M1 + E4M3 SF per 16 d, 5 = E4M3 +
                    # UE8M0 SF per 32 d) -- verbatim port of the SM100 sibling's
                    # branch.  One lane owns a whole O row in 16-column TMEM chunks,
                    # so a scale block's amax is thread-local.  Data rides the fp8
                    # SMEM/TMA store (E2M1 packed two per byte, 64 B rows); the SF
                    # byte goes straight to gmem in the 128x4 atom:
                    #   off(r, c) = plane + (r//128)*128*C + (c//4)*512
                    #             + (r%32)*16 + ((r//32)%4)*4 + c%4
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
                    _sfo_c0 = row_head_idx * sfo_col_off_h
                    _sfo_plane = (cutlass.Int64(batch_idx) * (cutlass.Int64(n_qh) * HEADS_PER_TILE) + row_head_idx) * sfo_plane_stride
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
                        return [cutlass.Float32(arith.select(row_dead.ir_value(), _zero_f.ir_value(), o_scaled[i].ir_value())) for i in range(O_CHUNK)]

                    for g in cutlass.range_constexpr(_N_GROUPS):
                        if cutlass.const_expr(_CHUNKS_PER_GROUP == 1):
                            o_elems = _load_o_chunk_scaled(g)
                        else:
                            o_elems = _load_o_chunk_scaled(2 * g) + _load_o_chunk_scaled(2 * g + 1)

                        g_amax = cutlass.Float32(0.0)
                        for _i in cutlass.range_constexpr(_GROUP):
                            _e = o_elems[_i]
                            g_amax = cute.math.max(g_amax, cute.math.max(_e, -_e))
                        if cutlass.const_expr(amax_o_tensor is not None):
                            _amax_o_local = cute.math.max(_amax_o_local, g_amax)

                        if cutlass.const_expr(CFG.DTYPE_O == 4):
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
                                i32_ptr.store(fp32_to_e2m1_pack([q_elems[cj * O_CHUNK + i] for i in range(O_CHUNK)]), alignment=8)
                            else:
                                i32_ptr.store(fp32_to_fp8_pack([q_elems[cj * O_CHUNK + i] for i in range(O_CHUNK)], dtype=cutlass.Float8E4M3FN), alignment=16)

                        _sfo_c = _sfo_c0 + cutlass.Int32(g)
                        _sfo_off = _sfo_row_part + (_sfo_c >> cutlass.Int32(2)) * cutlass.Int32(512) + (_sfo_c & cutlass.Int32(3))
                        _sf_ptr = Pointer((_sfo_base + _sfo_off).tospace(cutlass.AddressSpace.generic), dtype=cutlass.Int8)
                        if _row_valid:
                            _sf_ptr.store(cutlass.Int8(sf_byte))
                        else:
                            # Pad rows exist only inside the plane's 128-row-padded
                            # extent; a fully OOB cluster tile (r >= that) owns no bytes.
                            if sfo_row_off_b == cutlass.Int32(0):
                                if _sfo_r < _sfo_rows_pad:
                                    _sf_ptr.store(cutlass.Int8(_zero_i))
                else:
                    # BF16 / FP16 output (DTYPE_O ∈ {2,3}): the 16:4 fp8 pack does
                    # not apply — cast fp32 → OUT_STORAGE_DTYPE and swizzled-store,
                    # matching the BPE_O-sized TMA-O box.  Mirrors the dsv4 d512 fp8
                    # generic epilogue (prefill_sdpa_d512_fp8.py).
                    O_EPI_BLOCK_SIZE = 64 // CFG.BPE_O  # 32 elems (half-out)
                    O_D_BLOCK = CFG.O_SWZ_BYTES // CFG.BPE_O  # TMA chunk elems
                    O_TMA_GRANU_ELEMS = CFG.TILE_M * O_D_BLOCK
                    for b in cutlass.range_constexpr(CFG.TILE_O // O_EPI_BLOCK_SIZE):
                        o_addr = tmem_base_epi + cutlass.Int32(tmem_O_off + b * O_EPI_BLOCK_SIZE)
                        o_chunk = nvvm.tcgen05_ld(
                            "32x32b",
                            nvvm.make_tmem_ptr(o_addr, cutlass.Float32),
                            num=O_EPI_BLOCK_SIZE,
                        )
                        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
                        o_scaled_h = o_chunk * inv_sum
                        # Dead-row sanitize — see the fp8-pack path above.
                        _zero_f = cutlass.Float32(0.0)
                        o_scaled_h = cutlass.Vector.from_elements(
                            tuple(
                                cutlass.Float32(arith.select(row_dead.ir_value(), _zero_f.ir_value(), o_scaled_h[i].ir_value()))
                                for i in range(O_EPI_BLOCK_SIZE)
                            ),
                            cutlass.Float32,
                        )
                        if cutlass.const_expr(amax_o_tensor is not None):
                            _amax_o_local = fmax_f32(_amax_o_local, abs_max_tree([o_scaled_h[_i] for _i in range(O_EPI_BLOCK_SIZE)]))
                        o_half = o_scaled_h.to(OUT_STORAGE_DTYPE)

                        col_offset_const = (b * O_EPI_BLOCK_SIZE) % O_D_BLOCK
                        block_idx_const = (b * O_EPI_BLOCK_SIZE) // O_D_BLOCK
                        block_offset_const = block_idx_const * O_TMA_GRANU_ELEMS
                        smem_offset = cutlass.Int32(block_offset_const + col_offset_const) + tid_in_wg * cutlass.Int32(O_D_BLOCK)
                        smem_ptr = sO_sub_base.subview(smem_offset).data_ptr()
                        if b == 0:
                            bars.mb_o_empty[qs].wait(o_empty_phase, spin=SPIN_RING_WAITS)
                        smem_ptr.store_swizzled(o_half, alignment=64, swizzle=_O_SMEM_SWIZZLE)

                # Under KV split this epilogue sees only its OWN partial, and the
                # recombined O is a convex combination of the partials -- so a max
                # over partials over-reports the output amax (~2.9x at 8 splits).
                # sm100/split_combine computes it over the recombined O instead;
                # this write has to stay out of the way, since atomicMax only grows.
                if cutlass.const_expr(SPLIT_KV == 1 and amax_o_tensor is not None):
                    _amax_o_local = cutlass.Float32(arith.select(_row_valid.ir_value(), _amax_o_local.ir_value(), cutlass.Float32(0.0).ir_value()))
                    _amax_o_local = warp_abs_max_f32(_amax_o_local)
                    if (tid_in_wg & cutlass.Int32(31)) == cutlass.Int32(0):
                        nvvm.atomicrmw(nvvm.AtomicOp.MAX, _amax_o_ptr, _amax_o_local.bitcast(cutlass.Int32))

                # fence_proxy needed before TMA reads SMEM written by stores above.
                nvvm.fence_proxy("async.shared", space="cta")

            bars.mb_o_full[qs].arrive()

        stat_full_phase = stat_full_phase ^ 1
        o_empty_phase = o_empty_phase ^ 1
        # P14 catch-up flip — bmm2_done_phase ^= 1 AFTER epilogue wait.
        # n_kv=1 multi-wave deadlocks on the 2nd tile without this.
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
        q_row_base = cute.arch.make_warp_uniform(q_super_idx * cutlass.Int32(CFG.TILES_Q * TOKENS_PER_TILE))
        is_valid_tile = nxt_v & cutlass.Int32(1)
        sched_state = advance(sched_state, CFG.SCHEDULER_STAGES)
        eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
        eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
        bounds = _bounds_for_tile_split(q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx, split_idx, CFG.QH_PER_KH)

    # tmem_dealloc fan-out: fire one arrive per lane; cga2 also DSMEM-arrives
    # on the peer so peer's local mbar accumulates the full CGA count.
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
    lse_tensor: Optional[cute.Tensor],
    sinks_tensor: cute.Tensor,
    seq_kv_lens_tensor: cute.Tensor,
    o_desc_words: cute.Tensor,
    problem_size: Tuple[int, int, int, int, int, int],
    scale_softmax_log2: cutlass.Float32,
    o_scale_fused: cutlass.Float32,
    n_thd_units: cutlass.Int32,
    # 1-element fp32 device scales (Rule 3 — see _kernel).
    descale_q_t: cute.Tensor,
    descale_k_t: cute.Tensor,
    descale_v_t: cute.Tensor,
    scale_o_t: Optional[cute.Tensor],
    amax_o_tensor: Optional[cute.Tensor],
    # Dense padded-Q trim: separate (B,)-int32 per-batch Q lengths, passed
    # POSITIONALLY by the adapter right here; None folds the parameter and
    # every consumer out when the specialization is off.
    seq_q_lens_addr: cutlass.Int64 = 0,
    # THD device metadata build (issue #552): the CALLER's Q/KV length
    # tensors — (B,) per-batch lengths or (B+1,) cu prefix sums, per side via
    # thd_lens_form (bit 0: Q is cu, bit 1: KV is cu) — consumed only by the
    # setup kernel, which writes the [kv|cu_q|cu_k] metadata buffer
    # (seq_kv_lens_tensor) device-side. None (folded out of the ABI) for
    # dense graphs.
    thd_q_lens_tensor: Optional[cute.Tensor] = None,
    thd_kv_lens_tensor: Optional[cute.Tensor] = None,
    thd_lens_form: Optional[cutlass.Int32] = None,
    o_partial_f32: Optional[cute.Tensor] = None,
    # Block-scaled O: SF_O byte buffer + 128x4-atom geometry (None / 0 when off).
    sf_o_tensor: Optional[cute.Tensor] = None,
    sfo_plane_stride: cutlass.Int64 = 0,
    sfo_row_off_b: cutlass.Int64 = 0,
    sfo_col_off_h: cutlass.Int64 = 0,
    sfo_cols: cutlass.Int64 = 0,
    descale_s_t: Optional[cute.Tensor] = None,
    scale_s_t: Optional[cute.Tensor] = None,
    stream: _cuda_driver.CUstream = None,
    prepared: cutlass.Constexpr[bool] = False,
    prepared_sfo_geometry: cutlass.Constexpr = None,
    thd_origin_ptrs=None,
    thd_origin_specs: cutlass.Constexpr = None,
    block_table_tensor: Optional[cute.Tensor] = None,
    block_table_v_tensor: Optional[cute.Tensor] = None,
    paged_hnd_prepared: cutlass.Constexpr[bool] = False,
) -> None:
    B, QH, KH, SQ, SKV, _ = problem_size
    if cutlass.const_expr(CFG.THD_VARLEN):
        # Packed token totals are runtime values (dynamic extents); the
        # problem_size slots are 0 by contract.
        SQ = q_tensor.shape[1]
        SKV = k_tensor.shape[1]

    if cutlass.const_expr(CFG.PACK_GQA and not prepared):
        # nested: `and` is staged by the DSL, and under dynamic_bhk the head extents
        # are runtime values -- PackGQA is dense-only, so this branch never sees them
        if cutlass.const_expr(q_tensor.shape[2] != k_tensor.shape[2] * CFG.QH_PER_KH):
            raise ValueError(f"CFG.QH_PER_KH ({CFG.QH_PER_KH}) does not match tensor head extents H_q={q_tensor.shape[2]}, H_kv={k_tensor.shape[2]}")

    # K box rows are per-CTA (TILE_N/CTA_MMA); O box inner must match O's swizzle, not V's.
    # O box sized in BPE_O — O may be written at BF16/FP16 (DTYPE_O != DTYPE_QKV).
    _O_GRANU_ELEMS = CFG.O_SWZ_BYTES // CFG.BPE_O
    qk_box_q = (1, CFG.TILE_M // HEADS_PER_TILE, HEADS_PER_TILE, TMA_QK_GRANU_ELEMS)
    qk_box_k = (1, K_BOX_ROWS, 1, TMA_QK_GRANU_ELEMS)
    vo_box_v = (1, V_BOX_ROWS, 1, TMA_VO_GRANU_ELEMS)
    vo_box_o = (1, CFG.TILE_M // HEADS_PER_TILE, HEADS_PER_TILE, _O_GRANU_ELEMS)
    stride_order = (3, 2, 1, 0)
    # HND page pools keep the in-page row stride below the head stride.
    kv_stride_order = (3, 1, 2, 0) if paged_hnd_prepared else stride_order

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
        stride_order=kv_stride_order,
        swizzle=_tma_swz(CFG.K_SWZ_BYTES),
        l2_promotion=tmap.TensorMapL2Promotion.l2_128b,
    )
    # V TMA swizzle tracks per-CTA inner bytes.
    tma_v_desc = tmap.create_tensor_map_tiled_from_view(
        v_tensor,
        box_dims=vo_box_v,
        stride_order=kv_stride_order,
        swizzle=_tma_swz(CFG.V_SWZ_BYTES),
        l2_promotion=tmap.TensorMapL2Promotion.l2_128b,
    )
    # Unused under fp32 partials, but it must still BUILD: an fp32 element
    # doubles the box's inner byte width past what the O swizzle allows.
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

    # Cluster-wide divisor mandatory: without it cga2 over-launches and OOB
    # clusters collide with valid clusters' GMEM slots at all but smallest SQ.
    # PackGQA: SQ*G packed rows per packed head, and QH/G packed heads.
    q_clusters = (SQ + CGA_TOKENS - 1) // CGA_TOKENS
    grid_q_supers = q_clusters * CFG.CTA_MMA
    q_supers = grid_q_supers
    if cutlass.const_expr(CFG.THD_VARLEN):
        # THD setup launch: build the [kv|cu_q|cu_k] metadata buffer
        # DEVICE-side from the caller's length tensors (no host cumsum, no
        # H2D — issue #552), then the per-batch O descriptor array (reuse
        # tma_o_desc over the packed [1,T,QH,D_v] O as base). Main grid: the
        # PERSISTENT cluster count — the adapter hands down n_thd_units
        # already capped to what the device holds resident, min(plan-time
        # envelope, SMs / CGA_SIZE), NOT the envelope itself (issue #618). It
        # doubles as the claim counter's seed: cluster c runs unit c off its
        # blockIdx, then pulls from the counter, so the grid and the seed must
        # be the same number. Dispatching past the live total stays safe — such
        # a unit decodes the batch == n_batch sentinel and drains without loads
        # or stores. grid_x = n_thd_units * CGA_M.
        # Per-token element stride of packed O (o_tensor.stride[1] = QH * d_v)
        # — NOT CFG.TILE_O, which is only coincidentally right at QH == 1.
        # The FP8 setup variant also clamps runtime K/V descriptors to the
        # packed KV total (slots n_batch+1/+2 of o_desc_words) so tile-tail
        # loads past it zero-fill instead of reading the buffer's capacity
        # tail — a NaN tail would poison BMM2's P·V (0 · NaN == NaN).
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
                cutlass.Int32(QH // HEADS_PER_TILE),
                cutlass.Int32(CGA_TOKENS),
                n_thd_units,
            ).launch(grid=(1, 1, 1), block=(THD_SETUP_THREADS, 1, 1), stream=stream)
        else:
            _build_thd_meta_o_kv_descs_kernel(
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
                cutlass.Int32(CGA_TILE_M),
                n_thd_units,
            ).launch(grid=(1, 1, 1), block=(THD_SETUP_THREADS, 1, 1), stream=stream)
        grid_shape = (n_thd_units * cutlass.Int32(CFG.CGA_M), cutlass.Int32(1), cutlass.Int32(1))
    else:
        # KV split rides the BATCH axis: z = batch + split*B.  The decode
        # already recovers the batch coord on both the blockIdx and the
        # scheduler-handout paths, so the split travels with it for free.
        grid_shape = (
            (grid_q_supers, QH // HEADS_PER_TILE, B * SPLIT_KV)
            if cutlass.const_expr(CFG.SCHEDULER_POLICY == SCHED_NATURAL)
            else (grid_q_supers * (QH // HEADS_PER_TILE) * B * SPLIT_KV, 1, 1)
        )
    _kernel(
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
        o_scale_fused,
        descale_q_t,
        descale_k_t,
        descale_v_t,
        scale_o_t,
        amax_o_tensor,
        seq_q_lens_addr,
        o_partial_f32,
        sf_o_tensor,
        sfo_plane_stride,
        sfo_row_off_b,
        sfo_col_off_h,
        sfo_cols,
        prepared_sfo_geometry=prepared_sfo_geometry,
        thd_origins=origins if cutlass.const_expr(thd_origin_ptrs is not None) else None,
        block_table_tensor=block_table_tensor,
        block_table_v_tensor=block_table_v_tensor,
        paged_hnd=paged_hnd_prepared,
        descale_s_t=descale_s_t,
        scale_s_t=scale_s_t,
    ).launch(
        grid=grid_shape,
        block=[CFG.THREADS_PER_CTA, 1, 1],
        cluster=(CFG.CTA_MMA, 1, 1),
        stream=stream,
    )


from cudnn.sdpa.fwd.kernels._fp8_host import host as _host_prepared


# Pointer geometry/scales bind through one shared host; this module owns
# its architecture-specific descriptor lowering and device kernel.
# No argument-only lru_cache here: compiled_cache keys reuse by device and records the entry each graph build serializes.
def compile_prepared(
    d_qk: int = CFG.TILE_K,
    d_v: int = CFG.TILE_O,
    has_lse: bool = True,
    lse_kind: str = "dense",
    paged_hnd: bool = False,
    has_amax: bool = True,
    scale_o_in_combine: bool = False,
    sfo_geometry: Optional[tuple[int, int, int, int]] = None,
    thd_origin_specs: Optional[tuple] = None,
) -> Callable:
    cache_key = _template_key(globals(), locals(), "compile_prepared")
    from cudnn.sdpa.fwd.kernels._fp8_host import LSE_KINDS, compile_host

    if bool(getattr(CFG, "O_BLOCK_SCALE", 0)) != (sfo_geometry is not None):
        raise ValueError("prepared block-output geometry must match the specialization")
    if sfo_geometry is not None and (CFG.THD_VARLEN or CFG.SPLIT_KV > 1 or CFG.PACK_GQA or PARAMS.paged_kv):
        raise NotImplementedError("prepared block outputs require dense unsplit, unpacked plans")
    if not (0 < d_qk <= CFG.TILE_K and 0 < d_v <= CFG.TILE_O):
        raise ValueError("prepared FP8 head dimensions exceed the kernel envelope")
    if sfo_geometry is not None and d_v != CFG.TILE_O:
        raise ValueError("prepared block outputs require d_v == CFG.TILE_O")
    if d_qk * CFG.BPE % 16 or d_v * CFG.BPE % 16 or d_v * CFG.BPE_O % 16:
        raise ValueError("prepared FP8 head strides must be 16-byte multiples")
    if lse_kind not in LSE_KINDS:
        raise ValueError(f"lse_kind must be one of {LSE_KINDS}; got {lse_kind!r}")
    if has_lse and (lse_kind == "dense") == bool(CFG.THD_VARLEN):
        raise ValueError("lse_kind 'dense' is the dense form; 'token' / 'head' / 'padded' are the THD forms")
    if paged_hnd and not PARAMS.paged_kv:
        raise ValueError("paged_hnd requires a paged-KV specialization")
    if thd_origin_specs is not None and (not CFG.THD_VARLEN or CFG.SPLIT_KV != 1 or len(thd_origin_specs) != 5):
        raise ValueError("physical origins require unsplit THD and five port specifications")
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
        sfo_geometry=sfo_geometry,
        optional_amax=True,
        thd_origin_specs=thd_origin_specs,
    )
