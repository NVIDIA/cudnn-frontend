# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""pre-upstream DSL qwen prefill SDPA kernel (d_qk=d_v=256, FP8 E4M3/E5M2).

Qwen pipeline: TILES_Q=1, single softmax wg, Q∪O SMEM alias with two
extra barriers (mb_q_o_alias TMASTG→TMA bootstrap-armed; mb_tmastg_go
TMA→TMASTG empty-mainloop cover).  Q·K(i+1) → S·V(i) lookahead MMA
stream with two parity S_acc TMEM slots; P_cast aliases each slot's
tail.  Bootstrap-only-lo-parity correction arrive on mb_bmm2_ready.

THD / varlen (``CFG.THD_VARLEN=1``) supported (E4M3/E5M2) via the shared
mechanism (FP8 element-addressed, no block-scale SF; same path as f16); dense
byte-identical.  Public-API fp8 THD glue is a follow-up (THD-aware quantizer).

``softmax_precision=HALF`` (``TemplateParams.softmax_f16`` -> ``SOFTMAX_F16``): the
exponent runs as MUFU EX2.F16x2 on packed pairs and P casts straight from f16x2 to
the FP8 pair format (the shared arm in ``cudnn.frost.tile_dsl.softmax_f16``).  This
kernel normalizes O with a REGISTER row-sum, so the stats-less HALF build sums the
f16x2 P words it stores (an HADD2 pair tree) and the Stats build keeps the exact f32
sum for the published LSE.  The pre-folded softmax scale is NOT served here:
``descale_q * descale_k`` is folded into ``scale_softmax_log2`` in-kernel from the
device scale tensors, so the per-score FFMA2 stays and the fused shift+convert arm
never traces (``_FUSED_SHIFT_CVT`` is False); ``make_cfg_d256`` rejects
``softmax_scale_prefolded`` for the flavor.  One P tail (``_softmax_p_tail``) serves
the four inlined softmax segments.

Epilogue gate (``CFG.EPILOGUE_GATE``, from ``TemplateParams.epilogue_gate``):
``O := O * sigmoid(G)`` with a bf16 ``G`` of O's shape.  The TMA-LDG warp stages
one ``[TILE_M, TILE_O]`` bf16 gate tile into a 64 KiB SMEM buffer after the KV
loop (two LOCAL mbarriers, ``mb_gate_full`` / ``mb_gate_empty``), and the
correction epilogue folds ``sigmoid`` into the ``o * inv_sum`` scale it already
applies (``h*tanh(g/2) + h``, packed f32x2), BEFORE the dead-row select and the
output cast -- so an e4m3 O quantizes the GATED value.  The gate has its OWN
geometry (bf16, 4 subtiles of 64 elems under s128b) and never borrows O's: with
an e4m3 O the two differ (O is 2 subtiles of 128).  Every splice carries a
named ``EPILOGUE_FUSION_SEAM`` comment token and folds out at ``EPILOGUE_GATE=0``
(the one residual is an unread ``tma_gate_desc`` GridConstant aliased to
``tma_o_desc``).  The shared hook lives in ``_common_blackwell``.

``Amax_O`` is a compile-time fact: ``compile(has_amax=False)`` None-specializes
``amax_o_tensor`` and folds the per-element |o| fold and the atomicMax out (a
graph that does not request ``Amax_O`` pays nothing for it).  When present, the
amax is of the UNGATED, dead-row-SELECTED fp32 pre-cast O in ``scale_o`` units
-- the sdpa NODE's output, which on the graph precedes the ``sigmoid``/``mul``
tail, so requesting ``Amax_O`` and changing G cannot move it (one contract for
the graph path and the standalone ``sample_gate`` adapter).  Gated, the
epilogue folds |h| with h = o*(inv_sum/2) -- EXACTLY half the ungated value --
and doubles the running max once per tile (corr_release).
"""

from cudnn.frost.compiled_cache import template_key as _template_key
import os
import sys
from typing import Callable, Optional, Tuple


from cutlass.experimental import primitives as nvvm
from cutlass.experimental.primitives import vote_sync, VoteSync
from cutlass._mlir.dialects import arith

import cutlass
from cutlass.experimental import primitives as prims
import cutlass.cute as cute
from cudnn.frost.tile_dsl.mask import _div_up
from cudnn.sdpa.fwd.config_common import E4M3_P_CAST_LOG2_SCALE
from cudnn.sdpa.fwd.kernels._quantized import _descale_qk_negate_bit, _s_gain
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
from cudnn.sdpa.fwd.kernels.sm107.d256_fp8_single_q.config import TemplateParams, make_cfg_d256

TEMPLATE_NAME = "prefill_d256_fp8"

PARAMS: TemplateParams = globals().get("FROST_TEMPLATE_PARAMS", TemplateParams(dtype_qkv=0, dtype_o=0))
CFG, _TMA = make_cfg_d256(PARAMS)

# tcgen05 SMEM-descriptor version for EVERY SmemTile in this module -- ONE
# decision point, wired into every construction below rather than repeated as a
# per-tile literal.  A version-0 descriptor's ``start_address`` is 14 bits = a
# 256 KiB window; Rubin raises the per-CTA SMEM cap to 327 KiB, so an operand
# buffer at or above 256 KiB wraps to offset 0 and the MMA multiplies whatever
# sits at the bottom of SMEM.
#
# DERIVED from the layout, as the f16 sibling does (d256_f16_lookahead/kernel.py), not a
# literal: STAGES_KV moves the last V stage.  Declaration order in _kernel is
# sQO_raw | sK_raw[STAGES_KV] | sV_raw[STAGES_KV], and the Q∪O alias is
# byte-sized for max(Q@BPE, O@BPE_O) -- a BF16/FP16 O doubles it.  With an
# e4m3 O the depth-4 last V stage starts at EXACTLY 262144 (32 + 4x32 + 3x32
# KiB), with a bf16 O at 288 KiB; depth 2 (the engine path) and 3 stay under.
# The depth-4 version-1 arm is DERIVED, NOT VALIDATED on this fp8 body: no
# cta_mma=1 / STAGES_KV=4 config has ever launched it (TemplateParams carries
# no stages_kv, so it is reachable only through a _ParamsWithStagesKv-style
# test subclass), and mma-tma-matrix.md S6 records that the v1 bit is not a
# transparent widening (it turned 21 green d128/d256 MXFP8 tests red), so the
# f16 sibling's depth-4 measurement does NOT transfer.  Run one cos-vs-fp32
# check (n_kv = 2 / 3 / 4 / 8) on the dev node before relying on that arm.
# The gate staging tile (EPILOGUE_GATE) is declared AFTER the operands and is
# never an MMA/UTCCP operand, so it moves nothing this derivation reads.
#
# Do NOT re-literal this at a call site: the d512 MXFP8 sibling shipped NaN on
# 100% of cells because its scale-factor tiles were declared UNDER a comment
# claiming "every operand tile here carries desc_version=1" -- without the
# kwarg.  A single constant makes that class of drift impossible, and
# test_sm107_descriptor_version_matches_the_smem_budget asserts it.
_TCGEN05_V0_ADDR_LIMIT = 262144  # 14-bit start_address window


def _needs_desc_v1(cfg) -> bool:
    """True when any MMA-operand buffer starts at or past the v0 address limit.

    Uses the START of the last V stage, not the total: a buffer that merely
    ENDS past the line is fine, it is the start address that gets truncated.
    The Q∪O alias is the byte-max of the two views (see _kernel), so a
    BF16/FP16 O (BPE_O=2) pushes every K/V stage up by TILE_M*TILE_O bytes.
    """
    qo_alias_bytes = max(cfg.TILE_M * cfg.TILE_K * cfg.BPE, cfg.TILE_M * cfg.TILE_O * cfg.BPE_O)
    k_ring_bytes = cfg.STAGES_KV * (cfg.TILE_N * cfg.TILE_K // cfg.CTA_MMA) * cfg.BPE
    v_stage_bytes = (cfg.TILE_O * cfg.TILE_N // cfg.CTA_MMA) * cfg.BPE
    last_v_start = qo_alias_bytes + k_ring_bytes + (cfg.STAGES_KV - 1) * v_stage_bytes
    return last_v_start >= _TCGEN05_V0_ADDR_LIMIT


DESC_VERSION: int = 1 if _needs_desc_v1(CFG) else 0
# Retry form of the per-KV-iteration RING waits (k/v/q _full/_empty, bmm1_done / bmm2_ready / bmm2_done, stat_* / xfer_*,
# s_acc / o_empty, empty_mainloop): every such site is spelled ``.wait(..., spin=SPIN_RING_WAITS)``; the waits a warp
# parks in for a whole tile (scheduler payload, tmem_dealloc, the TMA-STG's O-ready wait) and the end-of-kernel drains
# keep the default sleeping form.  ``spin=True`` is the hint-less uniform spin (tile_dsl.barrier.wait); the decision is
# a MEASURED per-kernel fact (Rubin node locked at 2376 MHz, A/B/A x3, control pair, TFLOPS ratios vs the sleeping
# form), so it lives here once, like DESC_VERSION, and never as a literal at a call site
# (test_sm107_ring_waits_take_the_module_spin_constant).  Flipping this constant IS the whole experiment.
# Measured: neutral on the 12-warp d256 layout (+0.6 % @ S=2K, +0.5 % @32K, causal LPT +0.3 % with every wait spun, all
# inside the control pair); at its production cta_mma 1 the kernel keeps the sleeping form.
SPIN_RING_WAITS: bool = False
Cfg = type(CFG)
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
    raise ValueError(f"prefill_d256_fp8_sm107: page_size {PAGE_SIZE} must be a multiple of 8 dividing {_K_TILE_ROWS}, or a multiple of {CFG.TILE_N}")

# Rubin's dense-FP8 MMA runs K=64 per instruction, and every
# ``Tcgen05InstrDesc.build`` site in this body hardcodes the matching idesc
# ``k_dim=1``.  ``config_sm107.tile_k_hw()`` derives the 64; this guard is the
# tripwire for the pairing, which is arch-OPPOSITE (Blackwell wants k_dim=0 with
# TILE_K_HW=32) and fails SILENTLY -- a mismatch scrambles rows of the
# accumulator rather than raising (rules/mma-tma-matrix.md S1).
if CFG.TILE_K_HW_BMM1 != 64 or CFG.TILE_K_HW_BMM2 != 64:
    raise ValueError(f"{__name__}: this body's idesc k_dim=1 requires TILE_K_HW=64 on Rubin; " f"got BMM1={CFG.TILE_K_HW_BMM1} BMM2={CFG.TILE_K_HW_BMM2}")

if CFG.DTYPE_QKV not in (0, 1):
    raise ValueError(f"prefill_sdpa_d256_fp8: DTYPE_QKV must be 0 (E4M3) or 1 (E5M2); " f"got {CFG.DTYPE_QKV}.  Use prefill_sdpa_d256_f16.py for BF16/FP16.")

TMA_O_GRANU_ELEMS_HOST = CFG.O_SWZ_BYTES // CFG.BPE_O
TMA_O_ITERS_HOST = (CFG.TILE_O * CFG.BPE_O) // CFG.O_SWZ_BYTES

from cudnn.frost.tile_dsl.barrier import (
    PipelineState,
    advance,
    cga_arrive,
    cga_wait,
    MBarrier,
    Producer,
    Scope,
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
    tmem_load_max_reduction,
    tmem_load_max_reduction_tile,
    row_reduction_pair,
    row_max_reduction,
    vec_scale_pair,
)
from cudnn.frost.tile_dsl import softmax_f16 as _softmax_f16
from cudnn.frost.tile_dsl.regtile import RegTile, vec_concat
from cudnn.frost.tile_dsl.mma import mma_ss, mma_ts, mma_ts_step, desc_opaque
from cudnn.frost.tile_dsl.tma import tma_load_tile, tma_load_paged_tile, tma_store_tile, tma_store_commit, tma_store_wait, tma_tensormap_acquire
from cudnn.frost.tile_dsl.handles import MmaDesc, SmemTile, GmemTileTma, tma_slice_runtime_desc
from cudnn.frost.tile_dsl.tmem import tmem_alloc, tmem_dealloc
from cudnn.frost.tile_dsl.consume import consume_then_arrive, release_zero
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
    MMA_KIND = nvvm.Tcgen05MMAKind.F8F6F4
elif CFG.DTYPE_QKV == 1:
    STORAGE_DTYPE = cutlass.Float8E5M2
    P_STORAGE_DTYPE = cutlass.Float8E5M2
    MMA_KIND = nvvm.Tcgen05MMAKind.F8F6F4

# softmax_precision=cudnn.data_type.HALF (TemplateParams.softmax_f16): the exponent runs as MUFU EX2.F16x2 on
# packed pairs and P casts straight from f16x2 to the FP8 pair format -- the shared arm of
# cudnn.frost.tile_dsl.softmax_f16 (helpers are called, never copied here).  Exp arguments are bounded (<=
# RESCALE_THRESHOLD, so P <= 2^RESCALE_THRESHOLD): f16 range is exact where it matters and P quantizes to FP8
# either way.  This kernel's O denominator is the REGISTER row-sum (no ones-MMA Sigma column), so the stats-less
# HALF build sums the f16x2 P words it stores (f16_exp_chunk_f16sum -- an HADD2 pair tree, self-consistent with
# the P the MMA consumes) and the Stats build keeps the exact f32 sum of a second f32 exp2 (f16_exp_chunk_sum)
# for the published LSE -- honored, not faster.  Default stays the f32 chain.  Arm selection: _softmax_p_tail.
SOFTMAX_F16 = int(PARAMS.softmax_f16)
# The pre-folded softmax scale (TemplateParams.softmax_scale_prefolded) is NOT served on per-tensor FP8: _kernel
# folds descale_q * descale_k into scale_softmax_log2 from the device scale tensors, so the per-score FFMA2 by the
# scale stays and the fused shift+convert arm of the MXFP8 siblings never traces here (make_cfg_d256 rejects the
# flag for this flavor).  The constant keeps the siblings' name so one check reads every quantized kernel.
_FUSED_SHIFT_CVT = False
_FP8_TAG_P = _softmax_f16.fp8_pair_tag(CFG.DTYPE_QKV)

# DTYPE_O independent of DTYPE_QKV — FP8 input may write BF16/FP16 O so a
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
    raise ValueError(f"prefill_sdpa_d256_fp8: DTYPE_O={CFG.DTYPE_O} not supported " f"(expected 0=E4M3 / 1=E5M2 / 2=BF16 / 3=FP16)")

# E4M3 P is cast as P * 2**P_CAST_LOG2_SCALE (config_common.E4M3_P_CAST_LOG2_SCALE) so a long row's
# small probabilities stay above the subnormal floor. The bias rides the exp offset and total_sum
# carries the same factor, so O_acc / total_sum cancels it; the published max is lowered to match,
# which keeps the LSE and the sink fold unchanged.
P_CAST_LOG2_SCALE = E4M3_P_CAST_LOG2_SCALE if CFG.DTYPE_QKV == 0 else 0.0


def _p_cast_offset(row_max):
    return row_max - cutlass.Float32(P_CAST_LOG2_SCALE) if P_CAST_LOG2_SCALE else row_max


from cudnn.sdpa.fwd.kernels._common_blackwell import (
    make_split_helpers,
    store_fp32_partial_tile as _store_fp32_partial_tile,
    D256Bars as Bars,
    KvLoopBounds,
    make_d256_bars,
    compute_kv_loop_bounds,
    lpt_tile_coords,
    make_sdpa_helpers,
    running_max_step_finite_sentinel,
    # Epilogue gate hook (shared with the f16 sibling): geometry, the TMA issue,
    # the chunk-offset walk and the packed sigmoid math.
    gate_geometry,
    issue_gate_load,
    gate_chunk_smem_offset,
    load_gate_chunk,
    gate_epilogue_pairs,
    gate_inv_sum,
    gate_half_opaque,
)

from cudnn.sdpa.fwd.kernels._quantized import _initialize_split_amax, _scale_or_one

CGA_SIZE = CFG.CGA_M * CFG.CGA_N

CTA_GROUP_KIND = nvvm.CTAGroup.CTA_2 if CFG.CTA_MMA == 2 else nvvm.CTAGroup.CTA_1

qBufferElems = CFG.TILE_M * CFG.TILE_K
kBufferElems = CFG.TILE_N * CFG.TILE_K // CFG.CTA_MMA
vBufferElems = CFG.TILE_O * CFG.TILE_N // CFG.CTA_MMA
oBufferElems = CFG.TILE_M * CFG.TILE_O
qoAliasBytes = max(qBufferElems * CFG.BPE, oBufferElems * CFG.BPE_O)

kTmaTransactionBytes = kBufferElems * CFG.BPE * CFG.CTA_MMA
vTmaTransactionBytes = vBufferElems * CFG.BPE * CFG.CTA_MMA

N_O_CHUNKS = (CFG.TILE_O * CFG.BPE_O + 127) // 128

HEADS_PER_TILE = CFG.QH_PER_KH if CFG.PACK_GQA else 1
TOKENS_PER_TILE = CFG.TILE_M // HEADS_PER_TILE
CGA_TILE_M = CFG.TILES_Q * CFG.TILE_M * CFG.CTA_MMA
# A packed group that does not divide TILE_M leaves dead tail rows: the Q box
# fills LIVE_Q_ROWS. The tail starts zeroed and, after a persistent CTA's first
# tile, holds that tile's O (Q and O alias). Rows never mix, so those bytes
# reach only dead rows, and no O, Stats, partial or amax store reads one.
LIVE_Q_ROWS = TOKENS_PER_TILE * HEADS_PER_TILE
CGA_TOKENS = CFG.TILES_Q * TOKENS_PER_TILE * CFG.CTA_MMA
qTmaTransactionBytes = LIVE_Q_ROWS * CFG.TILE_K * CFG.BPE * CFG.CTA_MMA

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
_resolve_seqlen_kv = _sdpa_h.resolve_seqlen_kv
# Q-side per-sequence length.  Under THD `seqlen_q` is the PACKED TOTAL, so
# every BOTTOM_RIGHT diagonal needs the sequence's own S_q_b instead.
_resolve_seqlen_q = _sdpa_h.resolve_seqlen_q

# THD / varlen — shared helpers (FP8 is element-addressed like f16; per-tensor
# dequant scalars, no block-scale SF).  Gated by CFG.THD_VARLEN (folds out).
from cudnn.sdpa.fwd.kernels.thd_helpers import build_thd_meta_o_descs_kernel as _build_thd_meta_o_descs_kernel, TENSOR_MAP_QWORDS, THD_SETUP_THREADS

from cudnn.sdpa.fwd.kernels.thd_origins import build_thd_origins, origin_map_ptr, origin_tensors, origin_tma_slice
from cudnn.frost.tile_dsl.thd import thd_port_origin, exit_if_dead_thd_cluster

_TENSOR_MAP_QWORDS = TENSOR_MAP_QWORDS
_dispatch_decode_initial = _sdpa_h.dispatch_decode_initial
_dispatch_decode_payload = _sdpa_h.dispatch_decode_payload
_thd_tma_offsets = _sdpa_h.thd_tma_offsets

# Every warp decodes the same split-major work item and narrowed KV bounds.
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

# === CTA-pair pipeline (CFG.SOFTMAX_WARPGROUPS == 2): two ping-pong softmax warpgroups, Q resident in TMEM, QK four steps ahead ===
# The per-tensor FP8 d256 body at cta_mma=2 (config ``pair``): 16 warps -- softmax WG0 (warps 0-3) runs the EVEN kv steps, WG1 (4-7)
# the ODD ones, correction 8-11, MMA 12, TMA-LDG 13, TMA-STG 14, scheduler 15.  The leader MMA warp copies the Q tile SMEM -> TMEM once
# per tile (_Q_UTCCP_N_CALLS x tcgen05.cp 128x256b through sQ's own tcgen05 SMEM descriptor, cta_group 2 moving both CTAs' halves) and
# issues every QK as an A-from-TMEM MMA, so a QK k-step reads only K from SMEM.  Stream order QK(l..l+3) | PV(k) QK(k+4) ... (PV(k)
# needs P(k), stored only after S(k+2) is in registers: with four, PV(k-1) and QK(k+3) hide that latency).  P(k) is written into the FRONT of its own S slot (k & 1) only after S(k+2) of that slot sits in registers (the parity's last step
# writes the slot's upper half instead), the running max is handed between the warpgroups through SMEM, alpha and the final stats
# travel through SMEM (TMEM has no spare column: S0 + S1 + O + Q = 576), and the TMA K ring runs KV_LOOKAHEAD tiles ahead of the V
# ring.  Unsplit, non-THD, HALF softmax only (dense and masked records); every other record keeps the 12-warp body byte for byte.
PAIR = int(CFG.SOFTMAX_WARPGROUPS == 2)
# The pair build's MMA warp polls its ring waits tightly: its wake-up sits on the issue path of every PV and QK.
SPIN_PAIR_MMA: bool = True
_EXP_SUB = 32  # keys per emitted exponent sub-chunk
_PP_BAR_BASE = 9  # PAIR: named barriers 9 / 10 = "softmax warpgroup 0 / 1 may start its exponent section"
KV_LOOKAHEAD = int(getattr(CFG, "KV_LOOKAHEAD", 1))
_O_READY_STAGES = 4  # PAIR: mb_o_ready ring (>= KV_LOOKAHEAD, power of two: stage = step & 3)
assert _O_READY_STAGES >= KV_LOOKAHEAD
Q_TS = int(getattr(CFG, "Q_IN_TMEM", 0) == 1)
if PAIR and not (
    CFG.CTA_MMA == 2
    and not CFG.THD_VARLEN
    and SPLIT_KV == 1
    and SOFTMAX_F16
    and Q_TS
    and KV_LOOKAHEAD == 4
    and CFG.STAGES_KV >= KV_LOOKAHEAD
    and not CFG.EPILOGUE_GATE
    and not CFG.PACK_GQA
    and CFG.N_BMM2_CHUNKS == 2
    and CFG.TILE_N == 128
):
    raise ValueError(
        f"{__name__}: the two-warpgroup pipeline serves the dense unsplit cta_mma=2 HALF-softmax build with Q in TMEM, lookahead 4 and STAGES_KV >= 4"
    )
if Q_TS and not PAIR:
    raise ValueError(f"{__name__}: Q_IN_TMEM is wired on the two-warpgroup pipeline only")
if not PAIR and (KV_LOOKAHEAD != 1 or CFG.SOFTMAX_WARPGROUPS != 1):
    raise ValueError(f"{__name__}: the single-warpgroup body runs KV_LOOKAHEAD 1")


@dataclass(frozen=True)
class KernelTmemLayout:
    """Column offsets for the qwen 2-parity-slot SDPA pipeline (FP8 d=256).

    P aliases the TAIL of each parity's S_acc slot.  Stats parked at col
    544 (DSL-only — outside S_acc/O range) vs C++ col 512.
    """

    TOTAL_COLS: int = 576

    S_ACC_EVEN_OFF: int = 0
    S_ACC_ODD_OFF: int = 128

    P_EVEN_OFF: int = 96
    P_ODD_OFF: int = 224

    O_OFF: int = 256

    STATS_OFF: int = 544

    # PAIR: Q resident in TMEM behind O (TILE_K x BPE / 4 = 64 columns); P aliases its S slot -- P_PAIR_MAIN (the front 32
    # columns, written only after the slot's NEXT S is in registers) or P_PAIR_TAIL (the parity's last step, written at once).
    # STATS_OFF is dead on that build (the stats travel through SMEM) -- it overlaps Q.
    Q_OFF: int = 512
    Q_COLS: int = 64
    P_PAIR_MAIN: int = 0
    P_PAIR_TAIL: int = 64


LAYOUT = KernelTmemLayout()
if PAIR:
    _P_PAIR_COLS = (CFG.TILE_N * CFG.BPE) // 4
    assert LAYOUT.Q_OFF >= LAYOUT.O_OFF + CFG.TILE_O and LAYOUT.Q_OFF + LAYOUT.Q_COLS <= LAYOUT.TOTAL_COLS, "PAIR: Q columns collide with O or the TMEM cap"
    assert LAYOUT.Q_COLS == (CFG.TILE_K * CFG.BPE) // 4, "PAIR: Q_COLS must hold TILE_K fp8 elements per lane"
    assert (
        abs(LAYOUT.P_PAIR_MAIN - LAYOUT.P_PAIR_TAIL) >= _P_PAIR_COLS and max(LAYOUT.P_PAIR_MAIN, LAYOUT.P_PAIR_TAIL) + _P_PAIR_COLS <= CFG.TILE_N
    ), "PAIR: the two P homes must not overlap inside the S slot"

# PAIR: the Q UTCCP -- tcgen05.cp 128x256b moves 128 lanes x 32 B per call = 8 fp32 columns; _Q_UTCCP_PER_SUBTILE calls walk one
# 128 B swizzle atom of the Q row, the row's next 128 B (the second TMA subtile) sits TILE_M x 128 B further in SMEM.  The copy goes
# through sQ's tcgen05 SMEM descriptor (start address in 16 B units), the same descriptor the SS MMA would read Q through.
_Q_UTCCP_BYTES_PER_CALL = 32
_Q_UTCCP_COLS_PER_CALL = _Q_UTCCP_BYTES_PER_CALL // 4
_Q_UTCCP_PER_SUBTILE = CFG.Q_SWZ_BYTES // _Q_UTCCP_BYTES_PER_CALL
_Q_UTCCP_N_CALLS = (CFG.TILE_K * CFG.BPE) // _Q_UTCCP_BYTES_PER_CALL
_Q_UTCCP_SUBTILE_DESC_STRIDE = (CFG.TILE_M * CFG.Q_SWZ_BYTES) >> 4
if PAIR and _Q_UTCCP_N_CALLS * _Q_UTCCP_COLS_PER_CALL != LAYOUT.Q_COLS:
    raise ValueError(f"{__name__}: {_Q_UTCCP_N_CALLS} UTCCP calls x {_Q_UTCCP_COLS_PER_CALL} columns != Q_COLS {LAYOUT.Q_COLS}")


_SWZ_ENUM = {128: 2, 64: 4, 32: 6}
SMEM_LAYOUT_Q = _SWZ_ENUM[CFG.Q_SWZ_BYTES]
SMEM_LAYOUT_K = _SWZ_ENUM[CFG.K_SWZ_BYTES]
SMEM_LAYOUT_V = _SWZ_ENUM[CFG.V_SWZ_BYTES]
SMEM_LAYOUT_O = _SWZ_ENUM[CFG.O_SWZ_BYTES]
SMEM_LAYOUT_QKO = SMEM_LAYOUT_Q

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
# fp8 engine row claims epilogue_gate_dtypes={BFLOAT16}); CFG.GATE_BPE is the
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

# leading_byte_offset = 0 when (TILE_O/CTA_MMA)/8 <= 8 else TILE_N*V_SWZ_BYTES
_CORE_MATRIX_ROWS = 8
_V_PC_COLS = CFG.TILE_O // CFG.CTA_MMA
LEADING_BYTE_OFFSET_PV = 0 if (_V_PC_COLS // _CORE_MATRIX_ROWS) <= 8 else CFG.TILE_N * CFG.V_SWZ_BYTES
STRIDE_BYTE_OFFSET_PV = 8 * CFG.V_SWZ_BYTES

# Derived, never a literal: NUM_KPHASES_PV must track the SAME k-step size
# the MmaDesc below is built with, or the BMM2 k-loop and the descriptor's
# num_k_steps disagree and half of V's K is silently dropped.
_MMA_K_FP8 = CFG.TILE_K_HW_BMM2
NUM_KPHASES_PV = CFG.TILE_N // _MMA_K_FP8
NUM_KPHASES_PV_PER_CHUNK = NUM_KPHASES_PV // CFG.N_BMM2_CHUNKS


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
    # safe; the defaulted tail (seq_q_lens_addr ...) stays last.
    tma_gate_desc: cutlass.GridConstant[tmap.TensorMap],
    lse_tensor: Optional[cute.Tensor],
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
    o_scale_fused: cutlass.Float32,
    # FROST's quantized ABI: the four 1-element fp32 scales arrive as DEVICE
    # TENSORS and the amax of O is an OUTPUT.  The pre-upstream contract pre-folded the scales on
    # the host and produced no amax -- that gap is what this closes.  Template:
    # the shipped sm107/d128_fp8_multi_q/kernel.py sibling (same lineage).
    descale_q_t: cute.Tensor,
    descale_k_t: cute.Tensor,
    descale_v_t: cute.Tensor,
    scale_o_t: Optional[cute.Tensor],
    # None-specialized when compile(has_amax=False): the |o| fold and the
    # atomicMax fold out under const_expr(amax_o_tensor is not None), the same
    # way a None lse_tensor folds the Stats store out.
    amax_o_tensor: Optional[cute.Tensor],
    rz_arg: cutlass.Int32,  # release-zero of tile_dsl.consume; _host passes the literal 0
    seq_q_lens_addr: cutlass.Int64 = 0,
    o_partial_f32: Optional[cute.Tensor] = None,
    thd_origins: Optional[cute.Tensor] = None,
    block_table_tensor: Optional[cute.Tensor] = None,
    block_table_v_tensor: Optional[cute.Tensor] = None,
    paged_hnd: cutlass.Constexpr[bool] = False,
    descale_s_t: Optional[cute.Tensor] = None,
    scale_s_t: Optional[cute.Tensor] = None,
) -> None:

    if cutlass.const_expr(_FP32_PARTIALS and amax_o_tensor is not None):
        _initialize_split_amax(amax_o_tensor)
    if cutlass.const_expr(thd_origins is not None):
        exit_if_dead_thd_cluster(seq_kv_lens_tensor, n_batch, CFG.CGA_M)
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    tidx, _, _ = cute.arch.thread_idx()
    rz = release_zero(rz_arg)

    bidx = cute.arch.block_idx()[0]
    bidy = cute.arch.block_idx()[1]
    bidz = cute.arch.block_idx()[2]

    # Device-scale fold: every thread loads the same four 1-element fp32 scales
    # (identical addresses -> L2 broadcast, negligible) and folds them into the
    # softmax scale and the output scale, exactly as the shipped d128 sibling.
    _dsc_q = cutlass.Float32(cutlass.make_array_view(descale_q_t)[0])
    _dsc_k = cutlass.Float32(cutlass.make_array_view(descale_k_t)[0])
    _dsc_v = cutlass.Float32(cutlass.make_array_view(descale_v_t)[0]) * _s_gain(scale_s_t, descale_s_t)
    _scl_o = _scale_or_one(scale_o_t)
    scale_softmax_log2 = cute.math.abs(scale_softmax_log2 * _dsc_q * _dsc_k)
    o_scale_fused = o_scale_fused * _dsc_v * _scl_o

    # Q∪O alias byte-sized to max(Q@BPE, O@BPE_O) — STORAGE_DTYPE is FP8 (1 B)
    # so the element count == byte count.  BF16/FP16 O (BPE_O=2) would overflow
    # a qBufferElems-only allocation, so size for the larger of the two views.
    _QO_ALIAS_ELEMS = max(qBufferElems * CFG.BPE, oBufferElems * CFG.BPE_O)
    sQO_raw = cutlass.Array(STORAGE_DTYPE, _QO_ALIAS_ELEMS, alignment=1024, space=cutlass.AddressSpace.smem)
    sK_raw = cutlass.Array(STORAGE_DTYPE, CFG.STAGES_KV * kBufferElems, alignment=1024, space=cutlass.AddressSpace.smem)
    sV_raw = cutlass.Array(STORAGE_DTYPE, CFG.STAGES_KV * vBufferElems, alignment=1024, space=cutlass.AddressSpace.smem)
    # OUT_STORAGE_DTYPE view of the Q∪O backing — element offsets in the
    # epilogue store then advance in BPE_O units (BF16/FP16 O).  No-op recast
    # for FP8 output (same dtype).
    sO_raw = cutlass.Array(sQO_raw.data_ptr(), shape=oBufferElems, dtype=OUT_STORAGE_DTYPE)

    # sQ / sO share Q∪O backing; separate SmemTile wrappers for per-site TMA params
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

    # == EPILOGUE_FUSION_SEAM(smem) ==
    # GATE staging tile.  Allocated AFTER sV_raw (sQO | sK ring | sV ring keep
    # their addresses, so the DESC_VERSION derivation above is unaffected) and
    # BEFORE tmem_ptr_i32 / the scheduler arrays / the bars' own allocations --
    # harmless, none of those is an MMA/UTCCP operand either.  TMA-written and
    # lane-read, never a descriptor-fed MMA operand, so its own start address is
    # unconstrained.  SMEM: +64 KiB -> 226 KiB (e4m3 O) / 258 KiB (bf16 O) at
    # STAGES_KV=2, inside the 327 KiB Rubin carveout; config_sm107._validate_smem
    # carries the gate term and raises on a depth that does not fit.
    #
    # BARRIER TABLE -- the two rows this feature adds (the rest: make_d256_bars)
    # ---------------------------------------------------------------------
    # mb_gate_full   producer TMA_LOAD   scope LOCAL   ISSUING LANES: 1
    #     arrive(n_bytes=gateTmaTransactionBytes, pred=nvvm.elect_sync()) from
    #     the TMA-LDG warp (one warp) -> exactly one lane x 1 call/tile = 1.
    #     init = CFG.ONE_LANE = 1.  OK.
    #     Bytes: _GG.tma_iters (4) cta_group=1 subtile copies of TILE_M x 64
    #     bf16 = 16 KiB each, all to THIS CTA's mbar, summing to the 64 KiB
    #     expect_tx (tma_load_tile elects per subtile internally; the pred on
    #     the arrive is the caller's ONE gate -- no enclosing elect, P3/P16).
    #     Consumer: the correction warpgroup, all 128 lanes wait, phase 0
    #     (wait-then-arrive, P2), ONE wait per tile before the chunk loop.
    # mb_gate_empty  producer THREAD     scope LOCAL   ISSUING LANES: 128
    #     bare .arrive() from every correction lane once per tile, after the
    #     last gate LDS -- no elect, exactly like this warpgroup's mb_o_full
    #     arrive (THREAD has no pred= path; barrier.py raises on one).
    #     init = CFG.CORR_LANES = 128.  OK.  Consumer: the TMA-LDG warp, ONE
    #     wait per tile at the TOP of its iteration, phase PRE-ARMED at 1 (P5b)
    #     so tile 0 needs no bootstrap arrive.
    #     Balance (P14): the load is issued on BOTH arms of the empty-mainloop
    #     branch, and the epilogue (which consumes mb_stat_full on EVERY tile,
    #     empty-KV and padded-Q-trimmed included) waits full / arrives empty
    #     on EVERY tile -> exactly one wait and one arrive per tile on both bars
    #     at every shape.  Both LOCAL (no DSMEM arrive, no multicast commit) ->
    #     no P15 drain owed at exit; the mb_tmem_dealloc exit path is untouched.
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

    # PAIR: the two softmax warpgroups' handoffs and the correction's per-step alpha, all through SMEM.
    #   softmax_exchange [parity][TILE_M]  running max of step k, read by the other warpgroup at step k+1 (mb_softmax_max[p])
    #   alpha_smem       [parity][TILE_M]  alpha(k) for the correction (mb_alpha_full[p] / mb_alpha_empty[p])
    #   stats_smem       [4][TILE_M]       final max, final sum, WG0 partial sum, WG1 partial sum (named barrier 8 + mb_stat_full)
    #   mb_s_free[p]     softmax p -> leader MMA: S(k) of slot p is in registers (one arrive per step; the MMA waits before every QK)
    _pair_f32 = lambda n: cutlass.Array(cutlass.Float32, n * CFG.TILE_M, alignment=16, space=cutlass.AddressSpace.smem)  # noqa: E731
    _pair_mb = lambda count, producer, scope: MBarrier(  # noqa: E731
        cutlass.Array(cutlass.Int64, 2, alignment=16, space=cutlass.AddressSpace.smem), stages=2, init_count=count, producer=producer, scope=scope
    )
    softmax_exchange = _pair_f32(2) if cutlass.const_expr(PAIR) else None
    alpha_smem = _pair_f32(2) if cutlass.const_expr(PAIR) else None
    stats_smem = _pair_f32(4) if cutlass.const_expr(PAIR) else None
    mb_softmax_max = _pair_mb(CFG.SOFTMAX_LANES, Producer.THREAD, Scope.LOCAL) if cutlass.const_expr(PAIR) else None
    mb_alpha_full = _pair_mb(CFG.SOFTMAX_LANES, Producer.THREAD, Scope.LOCAL) if cutlass.const_expr(PAIR) else None
    mb_alpha_empty = _pair_mb(CFG.CORR_LANES, Producer.THREAD, Scope.LOCAL) if cutlass.const_expr(PAIR) else None
    mb_s_free = _pair_mb(CFG.SOFTMAX_LANES * CFG.CTA_MMA, Producer.LEADER, Scope.LEADER) if cutlass.const_expr(PAIR) else None
    #   mb_p_ready[p]    softmax p -> leader MMA: P(k-2) stored into the front of slot p (one arrive per step from the third on)
    #   mb_p_tail[p]     softmax p -> leader MMA: P(k) of the parity's LAST step, stored at once into the slot's upper half
    #   mb_o_ready[k & 3] correction -> leader MMA: O carries alpha(k) (one arrive per step).  Four stages, not two: the
    #   correction's arrive for step k + 2 needs only QK(k + 2), issued two iterations before the MMA waits for PV(k), so a
    #   two-stage ring could complete twice before that wait and alias its parity; the arrive for step k + 4 needs QK(k + 4),
    #   issued after PV(k), so a stage per lookahead slot never runs ahead of its consumer.
    #   One producer per barrier: a barrier shared by two producers with different lead (the P(k-2) store trails the O(k) rescale
    #   by two steps) completes a phase from one CTA's two arrivals before the peer CTA's first, and the same holds for the tail
    #   step, where the softmax arrives twice in a row.
    mb_p_ready = _pair_mb(CFG.SOFTMAX_LANES * CFG.CTA_MMA, Producer.LEADER, Scope.LEADER) if cutlass.const_expr(PAIR) else None
    mb_p_tail = _pair_mb(CFG.SOFTMAX_LANES * CFG.CTA_MMA, Producer.LEADER, Scope.LEADER) if cutlass.const_expr(PAIR) else None
    mb_o_ready = (
        MBarrier(
            cutlass.Array(cutlass.Int64, _O_READY_STAGES, alignment=16, space=cutlass.AddressSpace.smem),
            stages=_O_READY_STAGES,
            init_count=CFG.CORR_LANES * CFG.CTA_MMA,
            producer=Producer.LEADER,
            scope=Scope.LEADER,
        )
        if cutlass.const_expr(PAIR)
        else None
    )
    #   mb_pv_done[k & 3] leader MMA commit (multicast) -> MMA drain + correction: PV(k) complete.  Four stages instead of the
    #   shared two-stage mb_bmm2_done: the correction advances its view every step but waits only when it rescales (and at the
    #   epilogue), so it runs ahead of the completions; a parity wait is valid only one phase ahead, and the correction is never
    #   more than three steps ahead of a completion (alpha(k) needs QK(k), issued after PV(k-4)).
    mb_pv_done = (
        MBarrier(
            cutlass.Array(cutlass.Int64, _O_READY_STAGES, alignment=16, space=cutlass.AddressSpace.smem),
            stages=_O_READY_STAGES,
            init_count=CFG.ONE_LANE,
            producer=Producer.MMA_COMMIT,
        )
        if cutlass.const_expr(PAIR)
        else None
    )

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

    READ_TILE_ARRIVERS_TOTAL = CFG.READ_TILE_ARRIVERS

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
                nvvm.mbarrier_init(sched.mb_read_tile_id.subview(s), READ_TILE_ARRIVERS_TOTAL)
            bars.mb_empty_mainloop.init()
            bars.mb_tmem_dealloc.init()
            if cutlass.const_expr(PAIR):
                for p in cutlass.range_constexpr(2):
                    mb_softmax_max[p].init()
                    mb_alpha_full[p].init()
                    mb_alpha_empty[p].init()
                    mb_s_free[p].init()
                    mb_p_ready[p].init()
                    mb_p_tail[p].init()
                for p in range(_O_READY_STAGES):
                    mb_o_ready[p].init()
                    mb_pv_done[p].init()
            # == EPILOGUE_FUSION_SEAM(init) ==
            # Same single warp, same elected lane as every init above (P4).
            if cutlass.const_expr(CFG.EPILOGUE_GATE):
                bars.mb_gate_full.init()
                bars.mb_gate_empty.init()

            # bootstrap mb_q_o_alias so first TMA wait passes
            bars.mb_q_o_alias.arrive()

    if cutlass.const_expr(LIVE_Q_ROWS < CFG.TILE_M):
        zero4 = cutlass.Vector.from_elements(tuple(cutlass.Int32(0) for _ in range(4)), cutlass.Int32)
        _tail_chunks = (CFG.TILE_M - LIVE_Q_ROWS) * (TMA_QK_GRANU_ELEMS * CFG.BPE // 16)
        _n_chunks = TMA_QK_ITERS * _tail_chunks
        for it in cutlass.range_constexpr((_n_chunks + CFG.THREADS_PER_CTA - 1) // CFG.THREADS_PER_CTA):
            chunk = cutlass.Int32(it * CFG.THREADS_PER_CTA) + tidx
            if chunk < cutlass.Int32(_n_chunks):
                elem_off = (
                    (chunk // cutlass.Int32(_tail_chunks)) * cutlass.Int32(CFG.TILE_M * TMA_QK_GRANU_ELEMS)
                    + cutlass.Int32(LIVE_Q_ROWS * TMA_QK_GRANU_ELEMS)
                    + (chunk % cutlass.Int32(_tail_chunks)) * cutlass.Int32(16 // CFG.BPE)
                )
                Pointer(sQO_raw.subview(elem_off).data_ptr(), dtype=cutlass.Int32).store(zero4, alignment=16)
        nvvm.fence_proxy("async.shared", space="cta")

    nvvm.fence_mbarrier_init()
    nvvm.barrier_cta_sync()

    # P4 cluster fence after mbar init for cga2 cross-CTA arrives
    if cutlass.const_expr(CFG.CTA_MMA == 2):
        cga_arrive()
        cga_wait()

    cta_id_x = cute.arch.block_idx_in_cluster() if cutlass.const_expr(CFG.CTA_MMA == 2) else cutlass.Int32(0)
    cta_in_pair = (cta_id_x & cutlass.Int32(1)) if cutlass.const_expr(CFG.CTA_MMA == 2) else cutlass.Int32(0)
    leader_cta_id = (cta_id_x & cutlass.Int32(~1 & 0xFFFFFFFF)) if cutlass.const_expr(CFG.CTA_MMA == 2) else cutlass.Int32(0)
    mcast_mask = (cutlass.Int32(3) << leader_cta_id) if cutlass.const_expr(CFG.CTA_MMA == 2) else cutlass.Int32(0)
    tma_mcast_mask = (cutlass.Int16(1) << cta_in_pair) if cutlass.const_expr(CFG.CTA_MMA == 2) else cutlass.Int16(0)
    is_leader = cta_in_pair == cutlass.Int32(0)

    # Warp layout: 0..3 softmax wg, 4..7 correction, 8 MMA, 9 TMALDG, 10 TMASTG, 11 sched.
    # Service roles form one warpgroup and must release at one common
    # instruction before branching into MMA, load, store and scheduler.
    if warp_idx >= CFG.MMA_WARP_ID:
        nvvm.setmaxregister(CFG.OTHER_REGS, nvvm.SetMaxRegisterAction.DECREASE)

    if warp_idx >= CFG.SOFTMAX_WG0_BASE and warp_idx < CFG.SOFTMAX_WG0_BASE + CFG.SOFTMAX_WARPGROUPS * CFG.SOFTMAX_WG_WARPS:
        nvvm.setmaxregister(CFG.SOFTMAX_REGS, nvvm.SetMaxRegisterAction.INCREASE)
        if cutlass.const_expr(PAIR):
            # The parity a warpgroup serves is a compile-time fact: two traced bodies, the static test INSIDE the dynamic branch.
            if warp_idx < CFG.SOFTMAX_WG1_BASE:
                _softmax_warp_group_pair(
                    softmax_half=0,
                    seqlen_q=seqlen_q,
                    seqlen_kv=seqlen_kv,
                    scale_log2=scale_softmax_log2,
                    has_lse=lse_tensor is not None,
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
                    softmax_exchange=softmax_exchange,
                    mb_softmax_max=mb_softmax_max,
                    mb_alpha_full=mb_alpha_full,
                    mb_alpha_empty=mb_alpha_empty,
                    mb_s_free=mb_s_free,
                    mb_p_ready=mb_p_ready,
                    mb_p_tail=mb_p_tail,
                    alpha_smem=alpha_smem,
                    stats_smem=stats_smem,
                    rz=rz,
                )
            else:
                _softmax_warp_group_pair(
                    softmax_half=1,
                    seqlen_q=seqlen_q,
                    seqlen_kv=seqlen_kv,
                    scale_log2=scale_softmax_log2,
                    has_lse=lse_tensor is not None,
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
                    softmax_exchange=softmax_exchange,
                    mb_softmax_max=mb_softmax_max,
                    mb_alpha_full=mb_alpha_full,
                    mb_alpha_empty=mb_alpha_empty,
                    mb_s_free=mb_s_free,
                    mb_p_ready=mb_p_ready,
                    mb_p_tail=mb_p_tail,
                    alpha_smem=alpha_smem,
                    stats_smem=stats_smem,
                    rz=rz,
                )
        else:
            _softmax_warp_group(
                seqlen_q=seqlen_q,
                seqlen_kv=seqlen_kv,
                scale_log2=scale_softmax_log2,
                has_lse=lse_tensor is not None,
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
            sinks_tensor=sinks_tensor,
            seq_kv_lens_tensor=seq_kv_lens_tensor,
            seq_q_lens_addr=seq_q_lens_addr,
            n_q_supers=n_q_supers,
            n_qh=n_qh,
            n_batch=n_batch,
            leader_cta_id=leader_cta_id,
            cta_in_pair=cta_in_pair,
            cta_id_x=cta_id_x,
            o_scale_fused=o_scale_fused,
            amax_o_tensor=amax_o_tensor,
            o_partial_f32=o_partial_f32,
            # == EPILOGUE_FUSION_SEAM(dispatch_corr) ==
            sGate=sGate,
            thd_origins=thd_origins,
            mb_alpha_full=mb_alpha_full,
            mb_alpha_empty=mb_alpha_empty,
            alpha_smem=alpha_smem,
            stats_smem=stats_smem,
            mb_o_ready=mb_o_ready,
            mb_pv_done=mb_pv_done,
            rz=rz,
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
                    descale_q_t=descale_q_t,
                    descale_k_t=descale_k_t,
                    mb_s_free=mb_s_free,
                    mb_p_ready=mb_p_ready,
                    mb_p_tail=mb_p_tail,
                    mb_o_ready=mb_o_ready,
                    mb_pv_done=mb_pv_done,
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
                descale_q_t=descale_q_t,
                descale_k_t=descale_k_t,
                mb_s_free=mb_s_free,
                mb_p_ready=mb_p_ready,
                mb_p_tail=mb_p_tail,
                mb_o_ready=mb_o_ready,
                mb_pv_done=mb_pv_done,
            )

    elif warp_idx == CFG.TMALDG_WARP_ID:
        nvvm.prefetch_tensormap(tma_q_desc.get_ptr())
        nvvm.prefetch_tensormap(tma_k_desc.get_ptr())
        nvvm.prefetch_tensormap(tma_v_desc.get_ptr())
        # == EPILOGUE_FUSION_SEAM(dispatch_tmaldg) ==
        if cutlass.const_expr(CFG.EPILOGUE_GATE):
            nvvm.prefetch_tensormap(tma_gate_desc.get_ptr())
        _tmaldg_warp_group(
            tma_q_desc=tma_q_desc,
            tma_k_desc=tma_k_desc,
            tma_v_desc=tma_v_desc,
            o_desc_words=o_desc_words,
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
            is_leader=is_leader,
            cta_in_pair=cta_in_pair,
            tma_mcast_mask=tma_mcast_mask,
            tma_gate_desc=tma_gate_desc,
            sGate=sGate,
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


_kernel.set_name_prefix("cudnn")


# === TMA-LDG warp group ===


# Only the common dense CLC path has a single scheduler publisher.
# THD/predecode retains local schedulers and broadcast credits.
if not CFG.THD_VARLEN:
    from cudnn.frost.tile_dsl.scheduler import read_tile_id_arrive_on_leader as read_tile_id_arrive


@cute.jit
def _tmaldg_warp_group(
    tma_q_desc,
    tma_k_desc,
    tma_v_desc,
    o_desc_words,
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
    is_leader,
    cta_in_pair,
    tma_mcast_mask,
    # Epilogue gate (appended, called by keyword): None when CFG.EPILOGUE_GATE=0.
    tma_gate_desc=None,
    sGate=None,
    thd_origins: Optional[cute.Tensor] = None,
    block_table_tensor=None,
    block_table_v_tensor=None,
    paged_hnd: cutlass.Constexpr[bool] = False,
):
    """Qwen TMA-LDG warp: single Q load gated on mb_q_o_alias, fires
    mb_tmastg_go each tile end (covers empty-mainloop branch).  With the
    epilogue gate it also stages one bf16 gate tile per tile (after the KV
    loop -- the one load with slack goes LAST in the TMA queue)."""

    q_o_alias_phase = cutlass.Int32(0)
    kv_state = PipelineState.start(phase=1)  # bootstrap pre-armed at phase 1
    kv_state_K = PipelineState.start(phase=1)  # PAIR: the K ring, KV_LOOKAHEAD tiles ahead of the V ring
    kv_state_V = PipelineState.start(phase=1)
    # == EPILOGUE_FUSION_SEAM(tmaldg_state) ==
    # mb_gate_empty consumer phase, PRE-ARMED at 1 (P5b): tile 0's staging
    # buffer is untouched, so the first wait must return with no producer arrive.
    gate_empty_phase = cutlass.Int32(1)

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
        # TMA-OOB and land as EXACT ZEROS.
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
    )
    kv_head_idx = cute.arch.make_warp_uniform(head_idx if cutlass.const_expr(CFG.PACK_GQA) else head_idx // qh_per_kh)
    q_row_base = cute.arch.make_warp_uniform(q_super_idx * cutlass.Int32(CFG.TILES_Q * TOKENS_PER_TILE))
    q_seq_off, kv_seq_off, tma_batch = _thd_tma_offsets(seq_kv_lens_tensor, batch_idx, n_batch)
    if cutlass.const_expr(thd_origins is not None):
        q_seq_off, kv_seq_off, tma_batch = cutlass.Int32(0), cutlass.Int32(0), batch_idx

    if cutlass.const_expr(CFG.MASK_FLAGS == 0 and SPLIT_KV == 1):
        kv_left, kv_right = _nomask_range_split(seqlen_kv, split_idx)
    else:
        eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
        eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
        bounds_init = _bounds_for_tile_split(q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx, split_idx, HEADS_PER_TILE)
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

    K_ROW_OFFSET_PEER = cta_in_pair * cutlass.Int32(CFG.TILE_N // CFG.CTA_MMA)
    V_COL_OFFSET_PEER = cta_in_pair * cutlass.Int32(CFG.TILE_O // CFG.CTA_MMA)

    while is_valid_tile > cutlass.Int32(0):
        if cutlass.const_expr(thd_origins is not None):
            tma_tensormap_acquire(origin_map_ptr(o_desc_words, 1, n_batch, batch_idx))
            tma_tensormap_acquire(origin_map_ptr(o_desc_words, 2, n_batch, batch_idx))
            tma_tensormap_acquire(origin_map_ptr(o_desc_words, 3, n_batch, batch_idx))
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE)

        # Run unconditionally — covers both normal and empty-mainloop branches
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

        if cutlass.const_expr(MAY_BE_EMPTY) and (kv_right <= kv_left):
            # Empty mainloop — skip Q/K/V loads; mb_tmastg_go still fires at end-of-iter.
            # The gate tile is still consumed: this tile still runs an epilogue
            # (writing the selected zeros) and still waits mb_gate_full (P14).
            # Q's coordinates; folds to nothing at EPILOGUE_GATE=0.
            issue_gate_load(sGate, tma_gate, bars.mb_gate_full, gateTmaTransactionBytes, head_idx, q_row_base + q_seq_off, tma_batch)
        else:
            # P9 — leader-only arrive_expect_tx under cga2 (TMA bytes routed to leader mbar)
            if cutlass.const_expr(CFG.CTA_MMA == 2):
                bars.mb_q_full.arrive(n_bytes=qTmaTransactionBytes, pred=is_leader & nvvm.elect_sync())
            else:
                bars.mb_q_full.arrive(n_bytes=qTmaTransactionBytes, pred=nvvm.elect_sync())
            tma_load_tile(
                sQ[0],
                tma_q(cutlass.Int32(0), head_idx * cutlass.Int32(HEADS_PER_TILE), q_row_base + q_seq_off, tma_batch),
                bars.mb_q_full.smem_ptr,
                cta_group=CFG.CTA_MMA,
                mcast_mask=tma_mcast_mask,
                acquire=thd_origins is None,
            )

            if cutlass.const_expr(PAIR):
                # K ring KV_LOOKAHEAD tiles ahead of the V ring: K(l .. l+LA-1) | (K(k+LA), V(k)) | V(right-LA .. right-1); the
                # dynamic loop bounds fold the short tiles (n_kv < LA + 1) without a conditional.
                n_kv_pair = kv_right - kv_left
                la_pair = cute.math.min(cutlass.Int32(KV_LOOKAHEAD), n_kv_pair)
                for kv_pro in cutlass.range(kv_left, kv_left + la_pair, 1, unroll=1):
                    kv_row_base_k = (kv_pro) * cutlass.Int32(CFG.TILE_N)
                    bars.mb_k_empty[kv_state_K.idx].wait(kv_state_K.phase, spin=SPIN_RING_WAITS)
                    if cutlass.const_expr(CFG.CTA_MMA == 2):
                        bars.mb_k_full[kv_state_K.idx].arrive(n_bytes=kTmaTransactionBytes, pred=is_leader & nvvm.elect_sync())
                    else:
                        bars.mb_k_full[kv_state_K.idx].arrive(n_bytes=kTmaTransactionBytes, pred=nvvm.elect_sync())
                    tma_load_tile(
                        sK[kv_state_K.idx],
                        tma_k(cutlass.Int32(0), kv_head_idx, kv_row_base_k + K_ROW_OFFSET_PEER + kv_seq_off, tma_batch),
                        bars.mb_k_full[kv_state_K.idx].smem_ptr,
                        cta_group=CFG.CTA_MMA,
                        mcast_mask=tma_mcast_mask,
                        acquire=not CFG.THD_VARLEN,
                    )
                    kv_state_K = advance(kv_state_K, CFG.STAGES_KV)
                for kv_loop in cutlass.range(kv_left, kv_right - cutlass.Int32(KV_LOOKAHEAD), 1, unroll=1):
                    kv_row_base_v = (kv_loop) * cutlass.Int32(CFG.TILE_N)
                    bars.mb_v_empty[kv_state_V.idx].wait(kv_state_V.phase, spin=SPIN_RING_WAITS)
                    if cutlass.const_expr(CFG.CTA_MMA == 2):
                        bars.mb_v_full[kv_state_V.idx].arrive(n_bytes=vTmaTransactionBytes, pred=is_leader & nvvm.elect_sync())
                    else:
                        bars.mb_v_full[kv_state_V.idx].arrive(n_bytes=vTmaTransactionBytes, pred=nvvm.elect_sync())
                    tma_load_tile(
                        sV[kv_state_V.idx],
                        tma_v(V_COL_OFFSET_PEER, kv_head_idx, kv_row_base_v + kv_seq_off, tma_batch),
                        bars.mb_v_full[kv_state_V.idx].smem_ptr,
                        cta_group=CFG.CTA_MMA,
                        mcast_mask=tma_mcast_mask,
                        acquire=not CFG.THD_VARLEN,
                    )
                    kv_state_V = advance(kv_state_V, CFG.STAGES_KV)
                    kv_row_base_k = (kv_loop + cutlass.Int32(KV_LOOKAHEAD)) * cutlass.Int32(CFG.TILE_N)
                    bars.mb_k_empty[kv_state_K.idx].wait(kv_state_K.phase, spin=SPIN_RING_WAITS)
                    if cutlass.const_expr(CFG.CTA_MMA == 2):
                        bars.mb_k_full[kv_state_K.idx].arrive(n_bytes=kTmaTransactionBytes, pred=is_leader & nvvm.elect_sync())
                    else:
                        bars.mb_k_full[kv_state_K.idx].arrive(n_bytes=kTmaTransactionBytes, pred=nvvm.elect_sync())
                    tma_load_tile(
                        sK[kv_state_K.idx],
                        tma_k(cutlass.Int32(0), kv_head_idx, kv_row_base_k + K_ROW_OFFSET_PEER + kv_seq_off, tma_batch),
                        bars.mb_k_full[kv_state_K.idx].smem_ptr,
                        cta_group=CFG.CTA_MMA,
                        mcast_mask=tma_mcast_mask,
                        acquire=not CFG.THD_VARLEN,
                    )
                    kv_state_K = advance(kv_state_K, CFG.STAGES_KV)
                for kv_loop in cutlass.range(cute.math.max(kv_left, kv_right - cutlass.Int32(KV_LOOKAHEAD)), kv_right, 1, unroll=1):
                    kv_row_base_v = (kv_loop) * cutlass.Int32(CFG.TILE_N)
                    bars.mb_v_empty[kv_state_V.idx].wait(kv_state_V.phase, spin=SPIN_RING_WAITS)
                    if cutlass.const_expr(CFG.CTA_MMA == 2):
                        bars.mb_v_full[kv_state_V.idx].arrive(n_bytes=vTmaTransactionBytes, pred=is_leader & nvvm.elect_sync())
                    else:
                        bars.mb_v_full[kv_state_V.idx].arrive(n_bytes=vTmaTransactionBytes, pred=nvvm.elect_sync())
                    tma_load_tile(
                        sV[kv_state_V.idx],
                        tma_v(V_COL_OFFSET_PEER, kv_head_idx, kv_row_base_v + kv_seq_off, tma_batch),
                        bars.mb_v_full[kv_state_V.idx].smem_ptr,
                        cta_group=CFG.CTA_MMA,
                        mcast_mask=tma_mcast_mask,
                        acquire=not CFG.THD_VARLEN,
                    )
                    kv_state_V = advance(kv_state_V, CFG.STAGES_KV)
            else:
                for kv_loop in cutlass.range(kv_left, kv_right, 1, unroll=1):
                    kv_row_base = kv_loop * cutlass.Int32(CFG.TILE_N)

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

                    # V split along d_v under cga2 via V_COL_OFFSET_PEER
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

            # Epilogue gate: issued AFTER the kv loop (the TMA engine serves in
            # order; the gate is consumed only in the epilogue, so it goes behind
            # every operand the mainloop blocks on -- after_q measured -2.4 %).
            # Same coordinates as Q.  A tail tile's rows past seqlen_q are TMA
            # zero-filled and still deliver the FULL box's bytes, which is why
            # the expect_tx is the full 64 KiB.  Folds to nothing at EPILOGUE_GATE=0.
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
        q_super_idx, head_idx, batch_idx, split_idx = _decode_payload_split(
            nxt_q,
            nxt_hb,
            cta_in_pair,
            n_q_supers,
            n_qh,
            n_batch,
            seq_kv_lens_tensor,
        )
        kv_head_idx = cute.arch.make_warp_uniform(head_idx if cutlass.const_expr(CFG.PACK_GQA) else head_idx // qh_per_kh)
        q_row_base = cute.arch.make_warp_uniform(q_super_idx * cutlass.Int32(CFG.TILES_Q * TOKENS_PER_TILE))
        q_seq_off, kv_seq_off, tma_batch = _thd_tma_offsets(seq_kv_lens_tensor, batch_idx, n_batch)
        if cutlass.const_expr(thd_origins is not None):
            q_seq_off, kv_seq_off, tma_batch = cutlass.Int32(0), cutlass.Int32(0), batch_idx
        is_valid_tile = nxt_v & cutlass.Int32(1)
        sched_state = advance(sched_state, CFG.SCHEDULER_STAGES)
        if cutlass.const_expr(MAY_BE_EMPTY):
            eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
            eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
            bounds_next = _bounds_for_tile_split(q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx, split_idx, HEADS_PER_TILE)
            kv_left = bounds_next.left
            kv_right = bounds_next.right
        if cutlass.const_expr(PAGED_KV):
            n_pages_b = _div_up(eff_seqlen_kv, PAGE_SIZE)
            first_page_b = swa_first_page(eff_seqlen_q, eff_seqlen_kv, CFG.WINDOW_LEFT, CFG.MASK_FLAGS, PAGE_SIZE, bool(CFG.BOTTOM_RIGHT))

    # cga2 drain — trailing empty mbar arrives from leader's multicast commits
    if cutlass.const_expr(CFG.CTA_MMA == 2):
        if cutlass.const_expr(PAIR):
            for _ in cutlass.range_constexpr(CFG.STAGES_KV):
                bars.mb_k_empty[kv_state_K.idx].wait(kv_state_K.phase)
                kv_state_K = advance(kv_state_K, CFG.STAGES_KV)
            for _ in cutlass.range_constexpr(CFG.STAGES_KV):
                bars.mb_v_empty[kv_state_V.idx].wait(kv_state_V.phase)
                kv_state_V = advance(kv_state_V, CFG.STAGES_KV)
        else:
            for _ in cutlass.range_constexpr(CFG.STAGES_KV):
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
    """Qwen TMA-STG warp: waits mb_tmastg_go before per-chunk mb_o_full
    (covers empty-mainloop); fires mb_q_o_alias at end-of-tile to release
    Q∪O for the next persistent tile."""

    tmastg_go_phase = cutlass.Int32(0)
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
    )
    is_valid_tile = cutlass.Int32(1)
    sched_state = PipelineState.start()

    while is_valid_tile > cutlass.Int32(0):
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE)

        bars.mb_tmastg_go.wait(tmastg_go_phase)
        tmastg_go_phase = tmastg_go_phase ^ cutlass.Int32(1)

        for chunk in cutlass.range_constexpr(N_O_CHUNKS):
            bars.mb_o_full[chunk].wait(o_full_phase)

        if cutlass.const_expr(not _FP32_PARTIALS):
            q_row_coord = q_super_idx * cutlass.Int32(CFG.TILES_Q * TOKENS_PER_TILE)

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
                    tma_o(cutlass.Int32(0), head_idx * cutlass.Int32(HEADS_PER_TILE), q_row_coord, batch_idx),
                )
            tma_store_commit()
            tma_store_wait(0)

        bars.mb_o_empty.arrive()
        if nvvm.elect_sync():
            bars.mb_q_o_alias.arrive()

        o_full_phase = o_full_phase ^ cutlass.Int32(1)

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
        )
        is_valid_tile = nxt_v & cutlass.Int32(1)
        sched_state = advance(sched_state, CFG.SCHEDULER_STAGES)


# === MMA warp group (+ quiet warp for cga2 non-leader) ===


@cute.jit
def _q_to_tmem_pair(tmem_q_i32, desc_q, anchor):
    """PAIR, leader MMA warp, once per tile right after mb_q_full: Q SMEM -> TMEM as _Q_UTCCP_N_CALLS x tcgen05.cp 128x256b (cta_group 2
    copies both CTAs' 128-row halves) through sQ's tcgen05 SMEM descriptor; the QK MMAs that follow are issued by the same elected lane and
    queue behind the copy in the tensor-core pipe, so no wait and no fence (TMA-written source: async -> async).  Runtime loop over one
    loop-carried descriptor (the d128 f16 kernel's _q_to_tmem form) so ptxas does not hold eight 64-bit descriptors in the 48-register warp;
    ``anchor`` (the tile's q_full_phase) keeps the base's opaque mov inside the tile."""
    if nvvm.elect_sync():
        dq = cutlass.Int64(desc_opaque(desc_q, anchor))
        for i in cutlass.range(cutlass.Int32(0), cutlass.Int32(_Q_UTCCP_N_CALLS), 1, unroll=1):
            sub_i = i // cutlass.Int32(_Q_UTCCP_PER_SUBTILE)
            within_i = i - sub_i * cutlass.Int32(_Q_UTCCP_PER_SUBTILE)
            off16 = sub_i * cutlass.Int32(_Q_UTCCP_SUBTILE_DESC_STRIDE) + within_i * cutlass.Int32(_Q_UTCCP_BYTES_PER_CALL >> 4)
            nvvm.tcgen05_cp(
                nvvm.Tcgen05CpShape.SHAPE_128X256B,
                nvvm.make_tmem_ptr(tmem_q_i32 + i * cutlass.Int32(_Q_UTCCP_COLS_PER_CALL), cutlass.Int8),
                dq + cutlass.Int64(off16),
                group=CTA_GROUP_KIND,
            )


@cute.jit
def _mma_warp_quiet(tmem_ptr_i32, bars):
    """Quiet MMA-warp body for cga2 non-leader: alloc TMEM, no MMA, dealloc."""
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
    descale_q_t,
    descale_k_t,
    mb_s_free=None,
    mb_p_ready=None,
    mb_p_tail=None,
    mb_o_ready=None,
    mb_pv_done=None,
):
    """Qwen MMA warp: Q*K(i+1) → S*V(i) lookahead stream.
    Prologue Q*K(lo); mainloop kv=lo..hi-2 runs Q*K(kv+1) then chunked
    S*V(kv) gated on bmm2_ready; epilogue S*V(hi-1).
    """
    tmem_alloc(tmem_ptr_i32, LAYOUT.TOTAL_COLS, CTA_GROUP_KIND, is_exclusive=True)
    nvvm.barrier_cta_arrive(1, 32 * (CFG.SOFTMAX_WARPGROUPS * CFG.SOFTMAX_WG_WARPS + 1))
    nvvm.barrier_cta_arrive(2, 32 * (CFG.CORRECTION_WARPS + 1))

    tmem_raw = nvvm.make_tmem_ptr(tmem_ptr_i32.load(), cutlass.Int8)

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

    desc_Q = sQ[0].desc()
    # PAIR: Q's TMEM home (the UTCCP destination and BMM1's A operand).
    tmem_Q = tmem_raw.subview(cutlass.Int32(LAYOUT.Q_OFF)) if cutlass.const_expr(PAIR) else None
    tmem_q_i32 = (tmem_ptr_i32.load() + cutlass.Int32(LAYOUT.Q_OFF)) if cutlass.const_expr(PAIR) else None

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
        )
        eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
        eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
        bounds_init = _bounds_for_tile_split(q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx, split_idx, HEADS_PER_TILE)
        kv_left = bounds_init.left
        kv_right = bounds_init.right

    q_full_phase = cutlass.Int32(0)
    kv_state_K = PipelineState.start(phase=0)
    kv_state_V = PipelineState.start(phase=0)
    # bit p = next-wait phase for that parity
    bmm2_ready_phase_pair = cutlass.Int32(0)
    s_free_phase_pair = cutlass.Int32(3)  # PAIR: both S slots start free (pre-armed)
    bmm2_done_mma_phase_pair = cutlass.Int32(0)  # PAIR: bit s = the MMA warp's next-wait phase of mb_pv_done stage s (drain)
    p_ready_phase_pair = cutlass.Int32(0)  # PAIR: next-wait phase of mb_p_ready per parity
    p_tail_phase_pair = cutlass.Int32(0)  # PAIR: next-wait phase of mb_p_tail per parity
    o_ready_phase_pair = cutlass.Int32(0)  # PAIR: bit s = next-wait phase of mb_o_ready stage s
    empty_mainloop_phase = cutlass.Int32(0)

    is_valid_tile = cutlass.Int32(1)
    sched_state = PipelineState.start()

    while is_valid_tile > cutlass.Int32(0):
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE)

        if cutlass.const_expr(MAY_BE_EMPTY) and (kv_right <= kv_left):
            bars.mb_empty_mainloop.wait(empty_mainloop_phase, spin=SPIN_RING_WAITS)
            empty_mainloop_phase = empty_mainloop_phase ^ cutlass.Int32(1)
            elect_p = nvvm.elect_sync()
            if cutlass.const_expr(PAIR):
                mb_pv_done[0].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
                bmm2_done_mma_phase_pair = bmm2_done_mma_phase_pair ^ cutlass.Int32(1)
            else:
                bars.mb_bmm2_done[0].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
        else:
            if cutlass.const_expr(PAIR):
                bars.mb_q_full.wait(q_full_phase, spin=SPIN_RING_WAITS)
                q_full_phase = q_full_phase ^ cutlass.Int32(1)
                nvvm.tcgen05_fence(kind=nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)
                # Q -> TMEM once per tile; every QK below is an A-from-TMEM MMA queued behind the copy by the same lane.
                _q_to_tmem_pair(tmem_q_i32, desc_Q, q_full_phase)
                n_kv_pair = kv_right - kv_left
                la_pair = cute.math.min(cutlass.Int32(KV_LOOKAHEAD), n_kv_pair)
                # Prologue QK(l) .. QK(l + la - 1), then pairs PV(k) PV(k+1) QK(k+4) QK(k+5), then the remainder.  Every QK waits mb_s_free of its
                # S slot (the slot's previous S is in registers; pre-armed on the kernel's first use); every PV waits mb_p_ready (or
                # mb_p_tail at the parity's last step) and mb_o_ready of its parity.
                for kv_pro in cutlass.range(kv_left, kv_left + la_pair, 1, unroll=1):
                    qk_slot = (kv_pro) & cutlass.Int32(1)
                    s_free_phase_q = (s_free_phase_pair >> qk_slot) & cutlass.Int32(1)
                    mb_s_free[qk_slot].wait(s_free_phase_q, spin=SPIN_PAIR_MMA)
                    s_free_phase_pair = s_free_phase_pair ^ (cutlass.Int32(1) << qk_slot)
                    tmem_S_qk_addr = cutlass.Int32(
                        arith.select(
                            (qk_slot == cutlass.Int32(0)).ir_value(),
                            cutlass.Int32(LAYOUT.S_ACC_EVEN_OFF).ir_value(),
                            cutlass.Int32(LAYOUT.S_ACC_ODD_OFF).ir_value(),
                        )
                    )
                    bars.mb_k_full[kv_state_K.idx].wait(kv_state_K.phase, spin=SPIN_PAIR_MMA)
                    nvvm.tcgen05_fence(kind=nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)
                    desc_K = sK[kv_state_K.idx].desc()
                    mma_ts(bmm1_desc, tmem_Q, desc_K, (tmem_raw.subview(tmem_S_qk_addr)))
                    elect_p = nvvm.elect_sync()
                    bars.mb_bmm1_done[qk_slot].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
                    bars.mb_k_empty[kv_state_K.idx].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
                    kv_state_K = advance(kv_state_K, CFG.STAGES_KV)
                # Steady state in PAIRS of steps: PV(k) PV(k+1) QK(k+4) QK(k+5).  The tensor pipe does not order an A-from-TMEM read
                # (PV(k) reading P(k) in slot k & 1) against the accumulator write of the NEXT instruction into the same columns
                # (QK(k+4)); the pair order keeps one unrelated MMA between the two instead of draining the pipe every step.
                n_pairs = cute.math.max(cutlass.Int32(0), (kv_right - kv_left - cutlass.Int32(4)) >> 1)
                kv_pairs_end = kv_left + (n_pairs << 1)
                for kv_loop in cutlass.range(kv_left, kv_pairs_end, 2, unroll=1):
                    for j_pv in cutlass.range_constexpr(2):
                        kv_pv = kv_loop + cutlass.Int32(j_pv)
                        pv_slot = kv_pv & cutlass.Int32(1)
                        pv_stage = kv_pv & cutlass.Int32(_O_READY_STAGES - 1)
                        # k + 3 < kv_right here: neither step is its parity's last -> P at P_PAIR_MAIN.
                        tmem_P_pv_addr = cutlass.Int32(
                            arith.select(
                                (pv_slot == cutlass.Int32(0)).ir_value(),
                                cutlass.Int32(LAYOUT.S_ACC_EVEN_OFF).ir_value(),
                                cutlass.Int32(LAYOUT.S_ACC_ODD_OFF).ir_value(),
                            )
                        ) + cutlass.Int32(LAYOUT.P_PAIR_MAIN)
                        mb_p_ready[pv_slot].wait((p_ready_phase_pair >> pv_slot) & cutlass.Int32(1), spin=SPIN_PAIR_MMA)
                        p_ready_phase_pair = p_ready_phase_pair ^ (cutlass.Int32(1) << pv_slot)
                        mb_o_ready[pv_stage].wait((o_ready_phase_pair >> pv_stage) & cutlass.Int32(1), spin=SPIN_PAIR_MMA)
                        o_ready_phase_pair = o_ready_phase_pair ^ (cutlass.Int32(1) << pv_stage)
                        bars.mb_v_full[kv_state_V.idx].wait(kv_state_V.phase, spin=SPIN_PAIR_MMA)
                        nvvm.tcgen05_fence(kind=nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)
                        desc_V = sV[kv_state_V.idx].desc()
                        accum_b2 = cutlass.Boolean(kv_pv != kv_left)
                        for kk in cutlass.range_constexpr(NUM_KPHASES_PV):
                            mma_ts_step(bmm2_desc, (tmem_raw.subview(tmem_P_pv_addr)), desc_V, (tmem_raw.subview(cutlass.Int32(LAYOUT.O_OFF))), kk, accum_b2)
                            accum_b2 = cutlass.Boolean(True)
                        elect_p = nvvm.elect_sync()
                        mb_pv_done[pv_stage].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
                        bars.mb_v_empty[kv_state_V.idx].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
                        kv_state_V = advance(kv_state_V, CFG.STAGES_KV)
                        # This PV's completion phase passes unobserved: keep the MMA's view of mb_pv_done in step.
                        bmm2_done_mma_phase_pair = bmm2_done_mma_phase_pair ^ (cutlass.Int32(1) << pv_stage)
                    for j_qk in cutlass.range_constexpr(2):
                        kv_qk = kv_loop + cutlass.Int32(KV_LOOKAHEAD + j_qk)
                        qk_slot = kv_qk & cutlass.Int32(1)
                        s_free_phase_q = (s_free_phase_pair >> qk_slot) & cutlass.Int32(1)
                        mb_s_free[qk_slot].wait(s_free_phase_q, spin=SPIN_PAIR_MMA)
                        s_free_phase_pair = s_free_phase_pair ^ (cutlass.Int32(1) << qk_slot)
                        tmem_S_qk_addr = cutlass.Int32(
                            arith.select(
                                (qk_slot == cutlass.Int32(0)).ir_value(),
                                cutlass.Int32(LAYOUT.S_ACC_EVEN_OFF).ir_value(),
                                cutlass.Int32(LAYOUT.S_ACC_ODD_OFF).ir_value(),
                            )
                        )
                        bars.mb_k_full[kv_state_K.idx].wait(kv_state_K.phase, spin=SPIN_PAIR_MMA)
                        nvvm.tcgen05_fence(kind=nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)
                        desc_K = sK[kv_state_K.idx].desc()
                        mma_ts(bmm1_desc, tmem_Q, desc_K, (tmem_raw.subview(tmem_S_qk_addr)))
                        elect_p = nvvm.elect_sync()
                        bars.mb_bmm1_done[qk_slot].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
                        bars.mb_k_empty[kv_state_K.idx].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
                        kv_state_K = advance(kv_state_K, CFG.STAGES_KV)
                # Remainder: at most one unpaired step that still has a QK (the pipe is drained before it) and the lookahead's PV
                # tail; the tile's last PV is drained too (the next tile's first QK may land in its slot).
                for kv_loop in cutlass.range(kv_pairs_end, kv_right, 1, unroll=1):
                    pv_slot = (kv_loop) & cutlass.Int32(1)
                    pv_stage = kv_loop & cutlass.Int32(_O_READY_STAGES - 1)
                    pv_is_tail = ((kv_loop) + cutlass.Int32(2)) >= kv_right
                    tmem_P_pv_addr = cutlass.Int32(
                        arith.select(
                            (pv_slot == cutlass.Int32(0)).ir_value(),
                            cutlass.Int32(LAYOUT.S_ACC_EVEN_OFF).ir_value(),
                            cutlass.Int32(LAYOUT.S_ACC_ODD_OFF).ir_value(),
                        )
                    ) + cutlass.Int32(
                        arith.select(pv_is_tail.ir_value(), cutlass.Int32(LAYOUT.P_PAIR_TAIL).ir_value(), cutlass.Int32(LAYOUT.P_PAIR_MAIN).ir_value())
                    )
                    if pv_is_tail:
                        mb_p_tail[pv_slot].wait((p_tail_phase_pair >> pv_slot) & cutlass.Int32(1), spin=SPIN_PAIR_MMA)
                        p_tail_phase_pair = p_tail_phase_pair ^ (cutlass.Int32(1) << pv_slot)
                    else:
                        mb_p_ready[pv_slot].wait((p_ready_phase_pair >> pv_slot) & cutlass.Int32(1), spin=SPIN_PAIR_MMA)
                        p_ready_phase_pair = p_ready_phase_pair ^ (cutlass.Int32(1) << pv_slot)
                    mb_o_ready[pv_stage].wait((o_ready_phase_pair >> pv_stage) & cutlass.Int32(1), spin=SPIN_PAIR_MMA)
                    o_ready_phase_pair = o_ready_phase_pair ^ (cutlass.Int32(1) << pv_stage)
                    bars.mb_v_full[kv_state_V.idx].wait(kv_state_V.phase, spin=SPIN_PAIR_MMA)
                    nvvm.tcgen05_fence(kind=nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)
                    desc_V = sV[kv_state_V.idx].desc()
                    accum_b2 = cutlass.Boolean((kv_loop) != kv_left)
                    for kk in cutlass.range_constexpr(NUM_KPHASES_PV):
                        mma_ts_step(bmm2_desc, (tmem_raw.subview(tmem_P_pv_addr)), desc_V, (tmem_raw.subview(cutlass.Int32(LAYOUT.O_OFF))), kk, accum_b2)
                        accum_b2 = cutlass.Boolean(True)
                    elect_p = nvvm.elect_sync()
                    mb_pv_done[pv_stage].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
                    bars.mb_v_empty[kv_state_V.idx].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
                    kv_state_V = advance(kv_state_V, CFG.STAGES_KV)
                    has_qk = (kv_loop + cutlass.Int32(KV_LOOKAHEAD)) < kv_right
                    if has_qk | (kv_loop == (kv_right - cutlass.Int32(1))):
                        mb_pv_done[pv_stage].wait((bmm2_done_mma_phase_pair >> pv_stage) & cutlass.Int32(1), spin=SPIN_PAIR_MMA)
                        nvvm.tcgen05_fence(kind=nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)
                    bmm2_done_mma_phase_pair = bmm2_done_mma_phase_pair ^ (cutlass.Int32(1) << pv_stage)
                    if has_qk:
                        qk_slot = (kv_loop + cutlass.Int32(KV_LOOKAHEAD)) & cutlass.Int32(1)
                        s_free_phase_q = (s_free_phase_pair >> qk_slot) & cutlass.Int32(1)
                        mb_s_free[qk_slot].wait(s_free_phase_q, spin=SPIN_PAIR_MMA)
                        s_free_phase_pair = s_free_phase_pair ^ (cutlass.Int32(1) << qk_slot)
                        tmem_S_qk_addr = cutlass.Int32(
                            arith.select(
                                (qk_slot == cutlass.Int32(0)).ir_value(),
                                cutlass.Int32(LAYOUT.S_ACC_EVEN_OFF).ir_value(),
                                cutlass.Int32(LAYOUT.S_ACC_ODD_OFF).ir_value(),
                            )
                        )
                        bars.mb_k_full[kv_state_K.idx].wait(kv_state_K.phase, spin=SPIN_PAIR_MMA)
                        nvvm.tcgen05_fence(kind=nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)
                        desc_K = sK[kv_state_K.idx].desc()
                        mma_ts(bmm1_desc, tmem_Q, desc_K, (tmem_raw.subview(tmem_S_qk_addr)))
                        elect_p = nvvm.elect_sync()
                        bars.mb_bmm1_done[qk_slot].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
                        bars.mb_k_empty[kv_state_K.idx].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
                        kv_state_K = advance(kv_state_K, CFG.STAGES_KV)
            else:
                bars.mb_q_full.wait(q_full_phase, spin=SPIN_RING_WAITS)
                q_full_phase = q_full_phase ^ cutlass.Int32(1)

                # Prologue: Q*K(lo) → S_acc[lo&1]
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
                mma_ss(bmm1_desc, desc_Q, desc_K, (tmem_raw.subview(tmem_S_acc_lo_addr)))
                elect_p = nvvm.elect_sync()
                bars.mb_bmm1_done[lo_parity_runtime].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
                bars.mb_k_empty[kv_state_K.idx].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
                kv_state_K = advance(kv_state_K, CFG.STAGES_KV)

                # Mainloop kv=lo..hi-2: Q*K(kv+1) then S*V(kv)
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

                    # Q*K(kv+1) → S_acc[parity_next]
                    bars.mb_k_full[kv_state_K.idx].wait(kv_state_K.phase, spin=SPIN_RING_WAITS)
                    desc_K = sK[kv_state_K.idx].desc()
                    mma_ss(bmm1_desc, desc_Q, desc_K, (tmem_raw.subview(tmem_S_acc_next_addr)))
                    elect_p = nvvm.elect_sync()
                    bars.mb_bmm1_done[parity_next_rt].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
                    bars.mb_k_empty[kv_state_K.idx].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
                    kv_state_K = advance(kv_state_K, CFG.STAGES_KV)

                    # S*V(kv) — chunked k-loop with bmm2_ready gates
                    bars.mb_v_full[kv_state_V.idx].wait(kv_state_V.phase, spin=SPIN_RING_WAITS)
                    desc_V = sV[kv_state_V.idx].desc()

                    # scaleC=False on iter lo (first k-step overwrites O), else accumulate
                    scaleC = cutlass.Boolean(kv_loop != kv_left)
                    accum_b2 = scaleC
                    for k in cutlass.range_constexpr(NUM_KPHASES_PV):
                        if k % k_per_chunk == 0:
                            chunk_id = k // k_per_chunk
                            bars.mb_bmm2_ready[parity_cur_rt * cutlass.Int32(CFG.N_BMM2_CHUNKS) + cutlass.Int32(chunk_id)].wait(
                                bmm2_ready_phase_cur, spin=SPIN_RING_WAITS
                            )
                        mma_ts_step(bmm2_desc, (tmem_raw.subview(tmem_P_cur_addr)), desc_V, (tmem_raw.subview(cutlass.Int32(LAYOUT.O_OFF))), k, accum_b2)
                        accum_b2 = cutlass.Boolean(True)
                    elect_p = nvvm.elect_sync()
                    bars.mb_bmm2_done[parity_cur_rt].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
                    bars.mb_v_empty[kv_state_V.idx].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
                    bmm2_ready_phase_pair = bmm2_ready_phase_pair ^ (cutlass.Int32(1) << parity_cur_rt)
                    kv_state_V = advance(kv_state_V, CFG.STAGES_KV)

                # Epilogue: S*V(hi-1) → O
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
                n_kv_eff = kv_right - kv_left
                scaleC_epi = cutlass.Boolean(n_kv_eff != cutlass.Int32(1))
                accum_b2 = scaleC_epi
                for k in cutlass.range_constexpr(NUM_KPHASES_PV):
                    if k % k_per_chunk == 0:
                        chunk_id = k // k_per_chunk
                        bars.mb_bmm2_ready[parity_last_rt * cutlass.Int32(CFG.N_BMM2_CHUNKS) + cutlass.Int32(chunk_id)].wait(
                            bmm2_ready_phase_last, spin=SPIN_RING_WAITS
                        )
                    mma_ts_step(bmm2_desc, (tmem_raw.subview(tmem_P_last_addr)), desc_V, (tmem_raw.subview(cutlass.Int32(LAYOUT.O_OFF))), k, accum_b2)
                    accum_b2 = cutlass.Boolean(True)
                elect_p = nvvm.elect_sync()
                bars.mb_bmm2_done[parity_last_rt].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
                bars.mb_v_empty[kv_state_V.idx].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
                bmm2_ready_phase_pair = bmm2_ready_phase_pair ^ (cutlass.Int32(1) << parity_last_rt)
                kv_state_V = advance(kv_state_V, CFG.STAGES_KV)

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
            )
            is_valid_tile = nxt_v & cutlass.Int32(1)
            eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
            eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
            bounds_next = _bounds_for_tile_split(q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx, split_idx, HEADS_PER_TILE)
            kv_left = bounds_next.left
            kv_right = bounds_next.right
        sched_state = advance(sched_state, CFG.SCHEDULER_STAGES)

    bars.mb_tmem_dealloc.wait(cutlass.Int32(0))
    tmem_dealloc(tmem_ptr_i32, LAYOUT.TOTAL_COLS, CTA_GROUP_KIND)


# === Softmax warp group (single wg — qwen TILES_Q=1) ===


@cute.jit
def _softmax_p_tail(has_lse: cutlass.Constexpr[bool], reg_S, new_total_max, alpha, scale_log2, total_sum, p_addr_base, parity_rt, bars, leader_cta_id):
    """P tail of one kv-step, shared by the four inlined softmax segments (dense HW-max loop, masked prologue,
    unmasked interior, masked tail -- they differ only in how S is loaded and the row max is formed): shift the
    TILE_N scores into the exp2 domain (``reg_S * scale_log2 - m``; ``scale_log2`` carries attn_scale * log2 e *
    descale_q * descale_k, folded in _kernel), run the exponent per 64-wide chunk, publish each chunk's P to its
    TMEM slot (mb_bmm2_ready arrive), and fold the chunk row-sums into ``total_sum`` under ``alpha``.  Returns the
    updated ``total_sum`` (the (even, odd) f32 pair the end-of-tile publish adds up).

    A ``@cute.jit`` helper (device code stays jit-traced, per the kernel-body rule) called at each site, so the arm
    selection below exists ONCE (``has_lse`` = Stats requested, a compile-time constant):

    * default -- the f32 chain: ``exp2`` per score, f32 row-sum pair of the UNQUANTIZED P, ``.to(STORAGE_DTYPE)``
      FP8 pack, Float32 TMEM pointer;
    * ``SOFTMAX_F16`` without Stats -- ``softmax_f16.f16_exp_chunk_f16sum``: f32 pairs pack to f16x2 (CVT), the
      exponent runs as MUFU EX2.F16x2, P casts straight from f16x2 to the FP8 pair format, and the row-sum is the
      HADD2 pair tree over those SAME P words (this kernel normalizes O with the register sum -- there is no
      ones-MMA Sigma column -- so the denominator stays self-consistent with the P the MMA consumes);
    * ``SOFTMAX_F16`` with Stats -- ``softmax_f16.f16_exp_chunk_sum``: the same P words, plus the exact f32
      row-sum of a second f32 ``exp2`` of the shifted scores, which the correction warp turns into the published
      LSE (and O's denominator) -- honored, not faster than the f32 chain.

    The f16 arms' packed FP8 words follow ``fp32_to_fp8_pack``'s byte order, so they are stored through an Int32
    TMEM pointer into the same 16 cells per chunk the f32 arm fills; the MMA warp's Int8 view of P is unchanged.
    Every S column of the step is already in registers when this runs (P aliases the tail of the parity S slot).
    """
    CHUNK = 64
    P_COLS_PER_CHUNK = CHUNK // 4  # fp8 packed 4:1 into FP32 cells
    N_CHUNKS = CFG.N_BMM2_CHUNKS  # 2 at TILE_N=128, 1 at TILE_N=64
    reg_S = reg_S * scale_log2 - new_total_max
    if cutlass.const_expr(SOFTMAX_F16):
        chunk_sums = []
        for c in cutlass.range_constexpr(N_CHUNKS):
            chunk_S = reg_S[c * CHUNK : (c + 1) * CHUNK].vec
            if cutlass.const_expr(has_lse):
                p_words, p_sum = _softmax_f16.f16_exp_chunk_sum(chunk_S, _FP8_TAG_P, CHUNK)
            else:
                p_words, p_sum = _softmax_f16.f16_exp_chunk_f16sum(chunk_S, _FP8_TAG_P, CHUNK)
            p_addr = p_addr_base if c == 0 else p_addr_base + cutlass.Int32(c * P_COLS_PER_CHUNK)
            nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(p_addr, cutlass.Int32), p_words)
            nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
            bars.mb_bmm2_ready[parity_rt * cutlass.Int32(N_CHUNKS) + cutlass.Int32(c)].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)
            chunk_sums.append(p_sum)
        new_p_sum_pair = chunk_sums[0]
        for ci in cutlass.range_constexpr(1, N_CHUNKS):
            new_p_sum_pair = new_p_sum_pair + chunk_sums[ci]
    else:
        # The f32 chain, statement order kept as it was inlined: chunk 0's row-sum is hoisted ahead of its P
        # store, chunk 1's is deferred behind its arrive.
        chunk_S_0 = reg_S[0:CHUNK].vec
        chunk_P_0 = cute.math.exp2(chunk_S_0, fastmath=True)
        hoisted_sum = row_reduction_pair(chunk_P_0)
        chunk_P_0_pack = chunk_P_0.to(STORAGE_DTYPE)
        nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(p_addr_base, cutlass.Float32), chunk_P_0_pack)
        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
        bars.mb_bmm2_ready[parity_rt * cutlass.Int32(N_CHUNKS) + cutlass.Int32(0)].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)
        deferred_P_1 = None
        if cutlass.const_expr(N_CHUNKS == 2):
            chunk_S_1 = reg_S[CHUNK : 2 * CHUNK].vec
            deferred_P_1 = cute.math.exp2(chunk_S_1, fastmath=True)
            chunk_P_1_pack = deferred_P_1.to(STORAGE_DTYPE)
            nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(p_addr_base + cutlass.Int32(P_COLS_PER_CHUNK), cutlass.Float32), chunk_P_1_pack)
            nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
            bars.mb_bmm2_ready[parity_rt * cutlass.Int32(N_CHUNKS) + cutlass.Int32(1)].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)
        new_p_sum_pair = hoisted_sum
        if cutlass.const_expr(N_CHUNKS == 2):
            new_p_sum_pair = new_p_sum_pair + row_reduction_pair(deferred_P_1)
    alpha_pair = cutlass.Vector.from_elements((alpha, alpha), cutlass.Float32)
    return total_sum * alpha_pair + new_p_sum_pair


@cute.jit
def _softmax_warp_group(
    seqlen_q,
    seqlen_kv,
    scale_log2: cutlass.Float32,
    has_lse: cutlass.Constexpr[bool],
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
):
    """Qwen softmax warp: single wg, parity-keyed (kv&1) S_acc/P selectors,
    publishes (total_max, total_sum) in end-of-tile epilogue."""
    nvvm.barrier_cta_sync(barrier_id=1, thread_count=32 * (CFG.SOFTMAX_WARPGROUPS * CFG.SOFTMAX_WG_WARPS + 1))

    bmm1_done_phase_pair = cutlass.Int32(0)  # bit p = next-wait phase for parity p
    stat_empty_phase = cutlass.Int32(1)  # bootstrap pre-armed at phase 1
    epilogue_state = cutlass.Int32(1)

    NEG_INF = cutlass.Float32(-3.4028235e38)

    q_super_idx, head_idx, batch_idx, split_idx = _decode_initial_split(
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
    bounds = _bounds_for_tile_split(q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx, split_idx, HEADS_PER_TILE)

    tid_in_wg = cute.arch.thread_idx()[0] - cutlass.Int32(CFG.SOFTMAX_WG0_BASE * 32)

    while is_valid_tile > cutlass.Int32(0):
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE)

        total_max = NEG_INF
        total_sum = cutlass.Vector.from_elements(
            (cutlass.Float32(0.0), cutlass.Float32(0.0)),
            cutlass.Float32,
        )
        q_row_coord = q_super_idx * cutlass.Int32(CFG.TILES_Q * TOKENS_PER_TILE)
        q_abs = q_row_coord + tid_in_wg // cutlass.Int32(HEADS_PER_TILE)

        bars.mb_o_empty.wait(epilogue_state, spin=SPIN_RING_WAITS)
        bars.mb_stat_empty.wait(stat_empty_phase, spin=SPIN_RING_WAITS)
        stat_empty_phase = stat_empty_phase ^ cutlass.Int32(1)
        epilogue_state = epilogue_state ^ cutlass.Int32(1)

        # Load + row-max inlined per-segment so the DSL tracer can dispatch through
        # cutlass.range without hitting the closure check; the P tail (shift, exponent,
        # FP8 pack, TMEM publish, row-sum) is the ONE module-level _softmax_p_tail, traced
        # inline at the four sites below -- the softmax_f16 arm selection lives there once.
        CHUNK = 64
        N_CHUNKS = CFG.N_BMM2_CHUNKS  # 2 at TILE_N=128, 1 at TILE_N=64
        RESCALE_THRESHOLD = cutlass.Float32(CFG.RESCALE_THRESHOLD)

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
                s_addr_base = tmem_base + s_off_rt
                p_addr_base = tmem_base + p_off_rt
                stats_addr = tmem_base + cutlass.Int32(LAYOUT.STATS_OFF)

                # Fast path: fused TMEM load + HW row-max
                reg_S_tile, current_max_unscaled = tmem_load_max_reduction_tile(
                    s_addr_base,
                    num_elems=CFG.TILE_N,
                )
                reg_S = RegTile(reg_S_tile.vec, size=CFG.TILE_N)
                current_max = current_max_unscaled * scale_log2

                # Running max / alpha / exp2 shift; a tile fully masked ahead of the row's first live key is selected out of the
                # state (total_max stays NEG_INF, alpha = 1, shift 0 -> P = 0) -- the sentinel never becomes the running max.
                total_max, alpha, new_total_max = running_max_step_finite_sentinel(
                    current_max_unscaled, current_max, total_max, NEG_INF, RESCALE_THRESHOLD, masked=CFG.MASK_FLAGS != MASK_NONE
                )
                new_total_max = _p_cast_offset(new_total_max)
                alpha_vec = cutlass.Vector.from_elements((alpha,), cutlass.Float32)
                nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(stats_addr, cutlass.Float32), alpha_vec)
                nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
                bars.mb_stat_full.arrive()

                total_sum = _softmax_p_tail(has_lse, reg_S, new_total_max, alpha, scale_log2, total_sum, p_addr_base, parity_rt, bars, leader_cta_id)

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
                s_addr_base = tmem_base + s_off_rt
                p_addr_base = tmem_base + p_off_rt
                stats_addr = tmem_base + cutlass.Int32(LAYOUT.STATS_OFF)
                kv_col_base = kv_loop * cutlass.Int32(CFG.TILE_N)
                raw_chunks = [
                    nvvm.tcgen05_ld("32x32b", nvvm.make_tmem_ptr(s_addr_base + cutlass.Int32(c * CHUNK), cutlass.Float32), num=CHUNK) for c in range(N_CHUNKS)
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
                reg_S = RegTile(reg_S_vec, size=CFG.TILE_N)
                current_max = current_max_unscaled * scale_log2

                # Running max / alpha / exp2 shift; a tile fully masked ahead of the row's first live key is selected out of the
                # state (total_max stays NEG_INF, alpha = 1, shift 0 -> P = 0) -- the sentinel never becomes the running max.
                total_max, alpha, new_total_max = running_max_step_finite_sentinel(
                    current_max_unscaled, current_max, total_max, NEG_INF, RESCALE_THRESHOLD, masked=CFG.MASK_FLAGS != MASK_NONE
                )
                new_total_max = _p_cast_offset(new_total_max)
                alpha_vec = cutlass.Vector.from_elements((alpha,), cutlass.Float32)
                nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(stats_addr, cutlass.Float32), alpha_vec)
                nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
                bars.mb_stat_full.arrive()
                total_sum = _softmax_p_tail(has_lse, reg_S, new_total_max, alpha, scale_log2, total_sum, p_addr_base, parity_rt, bars, leader_cta_id)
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
                s_addr_base = tmem_base + s_off_rt
                p_addr_base = tmem_base + p_off_rt
                stats_addr = tmem_base + cutlass.Int32(LAYOUT.STATS_OFF)
                reg_S_tile, current_max_unscaled = tmem_load_max_reduction_tile(
                    s_addr_base,
                    num_elems=CFG.TILE_N,
                )
                reg_S = RegTile(reg_S_tile.vec, size=CFG.TILE_N)
                current_max = current_max_unscaled * scale_log2

                # Running max / alpha / exp2 shift; a tile fully masked ahead of the row's first live key is selected out of the
                # state (total_max stays NEG_INF, alpha = 1, shift 0 -> P = 0) -- the sentinel never becomes the running max.
                total_max, alpha, new_total_max = running_max_step_finite_sentinel(
                    current_max_unscaled, current_max, total_max, NEG_INF, RESCALE_THRESHOLD, masked=CFG.MASK_FLAGS != MASK_NONE
                )
                new_total_max = _p_cast_offset(new_total_max)
                alpha_vec = cutlass.Vector.from_elements((alpha,), cutlass.Float32)
                nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(stats_addr, cutlass.Float32), alpha_vec)
                nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
                bars.mb_stat_full.arrive()
                total_sum = _softmax_p_tail(has_lse, reg_S, new_total_max, alpha, scale_log2, total_sum, p_addr_base, parity_rt, bars, leader_cta_id)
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
                s_addr_base = tmem_base + s_off_rt
                p_addr_base = tmem_base + p_off_rt
                stats_addr = tmem_base + cutlass.Int32(LAYOUT.STATS_OFF)
                kv_col_base = kv_loop * cutlass.Int32(CFG.TILE_N)
                raw_chunks = [
                    nvvm.tcgen05_ld("32x32b", nvvm.make_tmem_ptr(s_addr_base + cutlass.Int32(c * CHUNK), cutlass.Float32), num=CHUNK) for c in range(N_CHUNKS)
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
                reg_S = RegTile(reg_S_vec, size=CFG.TILE_N)
                current_max = current_max_unscaled * scale_log2

                # Running max / alpha / exp2 shift; a tile fully masked ahead of the row's first live key is selected out of the
                # state (total_max stays NEG_INF, alpha = 1, shift 0 -> P = 0) -- the sentinel never becomes the running max.
                total_max, alpha, new_total_max = running_max_step_finite_sentinel(
                    current_max_unscaled, current_max, total_max, NEG_INF, RESCALE_THRESHOLD, masked=CFG.MASK_FLAGS != MASK_NONE
                )
                new_total_max = _p_cast_offset(new_total_max)
                alpha_vec = cutlass.Vector.from_elements((alpha,), cutlass.Float32)
                nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(stats_addr, cutlass.Float32), alpha_vec)
                nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
                bars.mb_stat_full.arrive()
                total_sum = _softmax_p_tail(has_lse, reg_S, new_total_max, alpha, scale_log2, total_sum, p_addr_base, parity_rt, bars, leader_cta_id)
                bars.mb_stat_empty.wait(stat_empty_phase, spin=SPIN_RING_WAITS)
                stat_empty_phase = stat_empty_phase ^ cutlass.Int32(1)

        # End-of-tile: publish final (total_max, total_sum)
        total_sum_scalar = total_sum[0] + total_sum[1]
        stats_addr_epi = tmem_ptr_i32.load() + cutlass.Int32(LAYOUT.STATS_OFF)
        stats_vec_epi = cutlass.Vector.from_elements((_p_cast_offset(total_max), total_sum_scalar), cutlass.Float32)
        nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(stats_addr_epi, cutlass.Float32), stats_vec_epi)
        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
        bars.mb_stat_full.arrive()

        # LSE write deferred to correction warp epilogue (qwen-specific)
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
        )
        is_valid_tile = nxt_v & cutlass.Int32(1)
        sched_state = advance(sched_state, CFG.SCHEDULER_STAGES)
        eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
        eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
        bounds = _bounds_for_tile_split(q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx, split_idx, HEADS_PER_TILE)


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
    amax_o_tensor: Optional[cute.Tensor],
    # Epilogue gate (appended, called by keyword): None when CFG.EPILOGUE_GATE=0.
    # The gate barriers ride `bars`.
    sGate=None,
    o_partial_f32=None,
    thd_origins: Optional[cute.Tensor] = None,
    mb_alpha_full=None,
    mb_alpha_empty=None,
    alpha_smem=None,
    stats_smem=None,
    mb_o_ready=None,
    mb_pv_done=None,
    rz=None,
):
    """Qwen correction warp: bootstrap-only-lo-parity bmm2_ready arrive,
    per-parity bmm2_done_phase_pair, LSE+sink fold lives here (not softmax),
    P14 catch-up flip on bmm2_done_phase_pair after the epilogue wait.
    Epilogue gate: O := O * sigmoid(G) folded into the o*inv_sum scale, before
    the dead-row select and the output cast; Amax_O (when requested) is of the
    UNGATED, selected value -- the sdpa node's O, pre-gate and pre-quant."""
    nvvm.barrier_cta_sync(barrier_id=2, thread_count=32 * (CFG.CORRECTION_WARPS + 1))

    tid_raw = cute.arch.thread_idx()[0]
    tid_in_wg = tid_raw - cutlass.Int32(CFG.CORR_WARP_BASE * 32)

    bmm2_done_phase_pair = cutlass.Int32(0)  # bit p = next-wait phase for parity p
    pv_done_phase_pair = cutlass.Int32(0)  # PAIR: bit s = next-wait phase of mb_pv_done stage s
    stat_mbar_state = cutlass.Int32(0)
    alpha_full_phase_pair = cutlass.Int32(0)  # PAIR: bit p = next-wait phase of mb_alpha_full[p]
    # == EPILOGUE_FUSION_SEAM(corr_state) ==
    gate_full_phase = cutlass.Int32(0)  # mb_gate_full consumer: wait-then-arrive (P2)
    # bootstrap pre-armed at phase 1 so first wait passes immediately
    epilogue_state = cutlass.Int32(1)

    q_super_idx, head_idx, batch_idx, split_idx = _decode_initial_split(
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
    bounds = _bounds_for_tile_split(q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx, split_idx, HEADS_PER_TILE)

    O_CHUNK = 16
    N_CHUNKS_O = CFG.TILE_O // O_CHUNK
    TMA_O_ITERS_LOCAL = (CFG.TILE_O * CFG.BPE_O) // CFG.O_SWZ_BYTES
    D_BLOCK_SIZE = CFG.TILE_O // TMA_O_ITERS_LOCAL
    TMA_O_GRANU_ELEMS_LOCAL = CFG.TILE_M * D_BLOCK_SIZE

    while is_valid_tile > cutlass.Int32(0):
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE)

        if cutlass.const_expr(PAIR):
            # Step l: alpha(l) is 1 by construction -- consume it and hand O to PV(l).  Per step k > l: alpha(k) from SMEM, rescale O
            # (after PV(k-1) completed) only when some row of the warp needs it, then hand O to PV(k) through mb_o_ready.
            # Every PV completion phase is observed exactly once: before the rescale when a row needs it, otherwise behind the
            # O-ready arrive (off the MMA's issue path), so the stage's next commit always follows a waited phase.
            if bounds.right > bounds.left:
                lo_parity_rt = bounds.left & cutlass.Int32(1)
                alpha_phase_lo = (alpha_full_phase_pair >> lo_parity_rt) & cutlass.Int32(1)
                mb_alpha_full[lo_parity_rt].wait(alpha_phase_lo, spin=SPIN_RING_WAITS)
                alpha_full_phase_pair = alpha_full_phase_pair ^ (cutlass.Int32(1) << lo_parity_rt)
                mb_alpha_empty[lo_parity_rt].arrive()
                nvvm.tcgen05_fence(kind=nvvm.Tcgen05Fence.BEFORE_THREAD_SYNC)
                mb_o_ready[bounds.left & cutlass.Int32(_O_READY_STAGES - 1)].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)
            else:
                bars.mb_empty_mainloop.arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)
            for kv_loop in cutlass.range(bounds.left + cutlass.Int32(1), bounds.right, 1, unroll=1):
                parity_cur_rt = kv_loop & cutlass.Int32(1)
                tmem_base_iter = tmem_ptr_i32.load()
                alpha_phase_cur = (alpha_full_phase_pair >> parity_cur_rt) & cutlass.Int32(1)
                mb_alpha_full[parity_cur_rt].wait(alpha_phase_cur, spin=SPIN_RING_WAITS)
                alpha_full_phase_pair = alpha_full_phase_pair ^ (cutlass.Int32(1) << parity_cur_rt)
                alpha = alpha_smem.subview(parity_cur_rt * cutlass.Int32(CFG.TILE_M) + tid_in_wg).load()
                consume_then_arrive(mb_alpha_empty[parity_cur_rt], alpha, rz)
                alpha_is_one = alpha == cutlass.Float32(1.0)
                all_alpha_one = vote_sync(0xFFFFFFFF, alpha_is_one, VoteSync.ALL)
                pv_stage_prev = (kv_loop - cutlass.Int32(1)) & cutlass.Int32(_O_READY_STAGES - 1)
                pv_phase_prev = (pv_done_phase_pair >> pv_stage_prev) & cutlass.Int32(1)
                if ~all_alpha_one:
                    mb_pv_done[pv_stage_prev].wait(pv_phase_prev, spin=SPIN_RING_WAITS)
                    nvvm.tcgen05_fence(kind=nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)
                    for chunk_idx in cutlass.range_constexpr(N_CHUNKS_O):
                        o_addr = tmem_base_iter + cutlass.Int32(LAYOUT.O_OFF + chunk_idx * O_CHUNK)
                        o_chunk = nvvm.tcgen05_ld(
                            "32x32b",
                            nvvm.make_tmem_ptr(o_addr, cutlass.Float32),
                            num=O_CHUNK,
                        )
                        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
                        o_scaled = vec_scale_pair(o_chunk, alpha, O_CHUNK)
                        nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(o_addr, cutlass.Float32), o_scaled)
                    nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
                pv_done_phase_pair = pv_done_phase_pair ^ (cutlass.Int32(1) << pv_stage_prev)
                nvvm.tcgen05_fence(kind=nvvm.Tcgen05Fence.BEFORE_THREAD_SYNC)
                mb_o_ready[kv_loop & cutlass.Int32(_O_READY_STAGES - 1)].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)
                if all_alpha_one:
                    mb_pv_done[pv_stage_prev].wait(pv_phase_prev, spin=SPIN_RING_WAITS)
        else:
            if bounds.right > bounds.left:
                # Bootstrap arrive on ONE parity (qwen-specific — NOT both)
                lo_parity_rt = bounds.left & cutlass.Int32(1)
                bars.mb_bmm2_ready[lo_parity_rt * cutlass.Int32(CFG.N_BMM2_CHUNKS)].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)

                # Iter-0 stat_full consume (no rescale — softmax(lo) just signaled)
                bars.mb_stat_full.wait(stat_mbar_state, spin=SPIN_RING_WAITS)
                bars.mb_stat_empty.arrive()
                stat_mbar_state = stat_mbar_state ^ cutlass.Int32(1)
            else:
                # Empty-mainloop: MMA waits mb_empty_mainloop then fires bmm2_done[0]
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

        # Epilogue: always run (stores garbage on empty-mainloop — TMASTG ignores)
        tmem_base_epi = tmem_ptr_i32.load()

        # Pre-declare for DSL if-staging — names used after conditional must
        # be bound on every path
        total_max_scaled = cutlass.Float32(0.0)
        total_sum = cutlass.Float32(0.0)
        # Consumed for EVERY tile: the softmax publishes the end-of-tile stats and waits stat_empty at the next
        # tile start unconditionally, so skipping this on an empty range (zero KV, or a Q-trim-collapsed tile)
        # leaves one stat_full unconsumed and deadlocks the next tile of a persistent worker. The empty tile's
        # (-FLT_MAX, 0) stats fall into the _kv_empty selects below.
        bars.mb_stat_full.wait(stat_mbar_state, spin=SPIN_RING_WAITS)
        if cutlass.const_expr(PAIR):
            # The final (max, sum) came through SMEM (the TMEM stats columns are Q's on this build).
            total_max_scaled = stats_smem.subview(tid_in_wg).load()
            total_sum = stats_smem.subview(cutlass.Int32(CFG.TILE_M) + tid_in_wg).load()
            consume_then_arrive(bars.mb_stat_empty, (total_max_scaled, total_sum), rz)
        else:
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

        row_head_idx = head_idx * cutlass.Int32(HEADS_PER_TILE) + tid_in_wg % cutlass.Int32(HEADS_PER_TILE)

        # Sink fold + LSE compute (qwen: corr writes LSE)
        LN2 = cutlass.Float32(0.6931471805599453)
        total_max_nat = total_max_scaled * LN2
        lse_val = cutlass.Float32(0.0)
        inv_sum = cutlass.Float32(0.0)
        if cutlass.const_expr(CFG.HAS_SINK and SPLIT_KV == 1):
            sinks_arr = cutlass.make_array_view(sinks_tensor)
            sink_logit = sinks_arr[row_head_idx]
            new_max = cute.math.max(total_max_nat, sink_logit)
            scale = cute.math.exp(total_max_nat - new_max, fastmath=True)
            new_sum = total_sum * scale + cute.math.exp(sink_logit - new_max, fastmath=True)
            lse_val = new_max + cute.math.log(new_sum, fastmath=True)
            inv_sum = (scale * o_scale_fused) / new_sum
        else:
            lse_val = total_max_nat + cute.math.log(cute.math.max(total_sum, cutlass.Float32(1e-30)), fastmath=True)
            inv_sum = o_scale_fused / cute.math.max(total_sum, cutlass.Float32(1e-30))

        # --- empty KV range (zero-length sequence under the padding mask) ---
        # bounds.right <= bounds.left means the mainloop never ran, so
        # total_max/total_sum are still 0 and the 1e-30 denominator floor above
        # turns LSE into log(1e-30) = -69.08 and inv_sum into o_scale/1e-30,
        # which overflows to +inf.  O is then (TMEM residue) * inf.
        #
        # The residue is genuinely NaN, not merely stale: the suite poisons TMEM
        # before execute on purpose (poison_tmem_before_execute), so O must be
        # zeroed with a SELECT and never with a multiply by zero -- NaN * 0 is
        # NaN (rules/frost-gotchas.md, the empty-reduction-axis row).
        q_row_global = q_super_idx * cutlass.Int32(CFG.TILES_Q * TOKENS_PER_TILE) + tid_in_wg // cutlass.Int32(HEADS_PER_TILE)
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
            if cutlass.const_expr(_FP32_PARTIALS):
                _first_k = cute.math.max(_first_k, bounds.left * cutlass.Int32(CFG.TILE_N))
                _last_k = cute.math.min(_last_k, bounds.right * cutlass.Int32(CFG.TILE_N) - cutlass.Int32(1))
            _kv_empty = _kv_empty | (_first_k > _last_k)
        if cutlass.const_expr(not CFG.HAS_SINK or SPLIT_KV > 1):
            # With a sink the row still has mass (the sink logit itself), and the
            # branch above already yields LSE = sink_logit correctly because
            # total_sum == 0 kills its other term.  Without one, an empty row has
            # no mass at all and LSE is -inf.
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
        if cutlass.const_expr(CFG.THD_VARLEN):
            # THD: sequence-local row; LSE packed [1,QH,T] → [0, head, cu_q[b]+local].
            _cu = cutlass.make_array_view(seq_kv_lens_tensor)
            _cu_q_b = cutlass.Int32(_cu[n_batch + batch_idx])
            _s_q_b = cutlass.Int32(_cu[n_batch + batch_idx + cutlass.Int32(1)]) - _cu_q_b
            if cutlass.const_expr(lse_tensor is not None):
                if q_row_global < _s_q_b:
                    lse_arr = cutlass.make_array_view(lse_tensor)
                    # Written in the CALLER's layout, picked by the STATIC rank compile()
                    # baked in: token-major rank-2 [T, QH] (the DEFAULT) or head-major
                    # rank-3 [1, QH, head_stride].  Serving only the rank-3 arm
                    # transposes every LSE on the common path.
                    _stats_base = thd_port_origin(thd_origins, 4, batch_idx, _cu_q_b) if cutlass.const_expr(thd_origins is not None) else _cu_q_b
                    if cutlass.const_expr(len(lse_tensor.shape) == 2):
                        lse_arr[_stats_base + q_row_global, head_idx] = lse_val
                    else:
                        if cutlass.const_expr(len(lse_tensor.shape) == 4):
                            # rank-4 = per-batch padded Stats (B, QH, s_max, 1) in the declared strides, no ragged offsets
                            lse_arr[batch_idx, head_idx, q_row_global, 0] = lse_val
                        else:
                            lse_arr[cutlass.Int32(0), head_idx, _stats_base + q_row_global] = lse_val
        else:
            if cutlass.const_expr(lse_tensor is not None):
                _stats_live = q_row_global < seqlen_q
                if cutlass.const_expr(LIVE_Q_ROWS < CFG.TILE_M):
                    # A dead lane's row names the next tile's first token; its Stats would overwrite that live row.
                    _stats_live = _stats_live & (tid_in_wg < cutlass.Int32(LIVE_Q_ROWS))
                if _stats_live:
                    lse_arr = cutlass.make_array_view(lse_tensor)
                    lse_arr[_partial_batch(batch_idx, split_idx, n_batch), row_head_idx, q_row_global] = lse_val

        if cutlass.const_expr(PAIR):
            pv_stage_last = cutlass.Int32(0)
            if bounds.right > bounds.left:
                pv_stage_last = (bounds.right - cutlass.Int32(1)) & cutlass.Int32(_O_READY_STAGES - 1)
            mb_pv_done[pv_stage_last].wait((pv_done_phase_pair >> pv_stage_last) & cutlass.Int32(1), spin=SPIN_RING_WAITS)
            pv_done_phase_pair = pv_done_phase_pair ^ (cutlass.Int32(1) << pv_stage_last)
            nvvm.tcgen05_fence(kind=nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)
        else:
            parity_last_rt = cutlass.Int32(0)
            if bounds.right > bounds.left:
                parity_last_rt = (bounds.right - cutlass.Int32(1)) & cutlass.Int32(1)
            bmm2_done_phase_last = (bmm2_done_phase_pair >> parity_last_rt) & cutlass.Int32(1)
            bars.mb_bmm2_done[parity_last_rt].wait(bmm2_done_phase_last, spin=SPIN_RING_WAITS)
            # P14 catch-up flip — bmm2_done_phase_pair ^= (1u<<parity_last) AFTER epilogue wait
            bmm2_done_phase_pair = bmm2_done_phase_pair ^ (cutlass.Int32(1) << parity_last_rt)

        # Epilogue store: block granularity = 64 elems (4 × O_CHUNK) so we
        # can fire mb_o_full[block/2] every 2 blocks
        O_EPI_BLK = 64
        N_BLOCKS_EPI = CFG.TILE_O // O_EPI_BLK
        CHUNKS_PER_BLK = O_EPI_BLK // O_CHUNK

        sO_base = sO[0].base
        epi_o_full_block_idx = 0

        # == EPILOGUE_FUSION_SEAM(corr_prologue) ==
        # sigmoid(g) = tanh(g/2)/2 + 1/2, so  o*inv_sum*sigmoid(g) = h*tanh(g/2) + h
        # with h = o*(inv_sum/2): both of sigmoid's constants vanish into a scale
        # the epilogue applies anyway.  inv_sum already carries descale_v*scale_o
        # (the device fold at kernel entry) AND the padded-Q trim select above,
        # so `h` is in scale_o (quantized-output) units and the output cast
        # below needs no further scale.  The 1/2 fed to fmul2 must be OPAQUE (a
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

        # amax_o = max over VALID rows of |o| (the fp32 pre-cast output).  A
        # padded/dead row holds garbage, so the atomic is gated the same way
        # the LSE write above is -- an ungated max would silently inflate the
        # graph's Amax_O output.  compile(has_amax=False) None-specializes the
        # tensor and folds the pointer, the fold and the atomic out; the local
        # stays unconditional (cheap, keeps the fold's code shape).
        _amax_o_ptr = Pointer(amax_o_tensor.iterator.raw_ptr(), dtype=cutlass.Int32) if cutlass.const_expr(amax_o_tensor is not None) else None
        _amax_o_local = opaque_f32_zero()  # not a constant: it feeds fmax_f32's inline_ptx
        # Row validity gates BOTH the Stats write and the amax atomic.  Under THD
        # `seqlen_q` is the PACKED TOTAL, so comparing against it lets rows that
        # belong to a LATER sequence -- and every row of a dead unit from the
        # over-launched persistent grid -- count as valid.  atomicMax only grows,
        # so those rows silently inflate the graph's Amax_O while O itself stays
        # correct (sdpa-invariants.md S5).  Use the sequence's own S_q_b.
        if cutlass.const_expr(CFG.THD_VARLEN):
            _cu_rv = cutlass.make_array_view(seq_kv_lens_tensor)
            _cu_q_b_rv = cutlass.Int32(_cu_rv[n_batch + batch_idx])
            _s_q_b_rv = cutlass.Int32(_cu_rv[n_batch + batch_idx + cutlass.Int32(1)]) - _cu_q_b_rv
            _row_valid = (q_row_global < _s_q_b_rv) & (batch_idx < n_batch)
        else:
            _row_valid = q_row_global < seqlen_q
        if cutlass.const_expr(LIVE_Q_ROWS < CFG.TILE_M):
            # A dead row's row // G names the next tile's first token: it must not store anything.
            _row_valid = _row_valid & (tid_in_wg < cutlass.Int32(LIVE_Q_ROWS))

        if cutlass.const_expr(_FP32_PARTIALS):
            _store_fp32_partial_tile(
                o_partial_f32,
                tmem_base_epi,
                LAYOUT.O_OFF,
                inv_sum,
                _kv_empty,
                _row_valid,
                _partial_batch(batch_idx, split_idx, n_batch),
                q_row_global,
                row_head_idx,
                CFG.TILE_O,
                O_CHUNK,
            )
            # The store warp still consumes all full credits, then releases
            # mb_o_empty and the Q/O alias before the next persistent tile.
            bars.mb_o_empty.wait(epilogue_state, spin=SPIN_RING_WAITS)
            for _chunk in cutlass.range_constexpr(N_O_CHUNKS):
                bars.mb_o_full[_chunk].arrive()
        else:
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
                    # Ungated arm: fold the selected `_e`, unchanged.  Gated arm:
                    # `_e` is h*tanh(g/2) + h, so fold |h| = |o_scaled[i]| instead.
                    # Exact: h = o * (inv_sum * 0.5) rounds to 0.5 * RN(o * inv_sum)
                    # because a power-of-two scale commutes with fp32 rounding (no
                    # subnormals at these magnitudes: inv_sum <= scale_o*descale_v
                    # since sum >= 1 -- an upper bound only; under HAS_SINK the sink
                    # can shrink inv_sum without limit, and the argument needs just
                    # the tile's max element to be a normal fp32), and max is
                    # positively homogeneous, so
                    # 2 * max|h| == max|u| bit-exactly.  The x2 and the dead-row
                    # select land ONCE per tile at corr_release (h is the
                    # UN-selected value, whose residue can be NaN on a dead row) --
                    # zero extra per-element ops versus the gated-value fold.
                    _o_elems = []
                    for _i in cutlass.range_constexpr(O_CHUNK):
                        _e = cutlass.Float32(arith.select(_kv_empty.ir_value(), cutlass.Float32(0.0).ir_value(), _vals[_i].ir_value()))
                        if cutlass.const_expr(amax_o_tensor is not None and SPLIT_KV == 1):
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

                # Fire one mb_o_full per TMA-O store chunk.  There are N_O_CHUNKS
                # chunks across N_BLOCKS_EPI epilogue blocks; BF16/FP16 O doubles
                # the chunk count (BPE_O=2) so _BLOCKS_PER_OCHUNK drops 2→1 and we
                # fire every block instead of every other one — keeps the TMA-STG
                # consumer's N_O_CHUNKS waits balanced (FP8 path unchanged).
                _BLOCKS_PER_OCHUNK = N_BLOCKS_EPI // N_O_CHUNKS
                fire_now = (block_idx + 1) % _BLOCKS_PER_OCHUNK == 0
                if cutlass.const_expr(fire_now):
                    # fence_proxy needed before TMA reads SMEM written by store_swizzled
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

        if cutlass.const_expr(amax_o_tensor is not None and SPLIT_KV == 1):
            if cutlass.const_expr(CFG.EPILOGUE_GATE):
                # Gated: the per-chunk fold consumed |h| (corr_chunk), so the
                # tile's ungated amax is 2 * max|h| -- exact (h == u/2 in fp32,
                # x2 is exact).  The dead-row / empty-KV select the ungated arm
                # applies per element is applied HERE once per tile instead:
                # `_kv_empty` is per lane (= per q row) and includes the
                # padded-Q trim, whose rows are `_row_valid` under the dense
                # `seqlen_q` yet must contribute 0 (their h is inv_sum=0 times
                # a residue that can be NaN), exactly as their selected `_e`
                # does on the ungated arm.  cute.math.max lowers to maxnumf
                # (NaN-ignoring), so a NaN h is dropped by the fold anyway; the
                # select is what keeps the 1e-30 floor's residue*1e30 (finite
                # or inf) of a bounds-empty lane out of the atomic.  Folds out
                # at EPILOGUE_GATE=0.
                _amax_o_local = cutlass.Float32(
                    arith.select(_kv_empty.ir_value(), cutlass.Float32(0.0).ir_value(), (_amax_o_local * cutlass.Float32(2.0)).ir_value())
                )
            if _row_valid:
                nvvm.atomicrmw(nvvm.AtomicOp.MAX, _amax_o_ptr, _amax_o_local.bitcast(cutlass.Int32))

        epilogue_state = epilogue_state ^ cutlass.Int32(1)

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
        )
        is_valid_tile = nxt_v & cutlass.Int32(1)
        sched_state = advance(sched_state, CFG.SCHEDULER_STAGES)
        eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
        eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
        bounds = _bounds_for_tile_split(q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx, split_idx, HEADS_PER_TILE)

    if cutlass.const_expr(CFG.CTA_MMA == 2):
        peer_cta = cta_id_x ^ cutlass.Int32(1)
        bars.mb_tmem_dealloc.arrive_on_peer(peer_cta)
    bars.mb_tmem_dealloc.arrive()


# === Two-warpgroup softmax (PAIR) ===


@cute.jit
def _softmax_pair_exp(has_lse: cutlass.Constexpr[bool], reg_S, new_total_max, scale_log2):
    """PAIR: the exponent of one 128-key step -> (P words of keys 0-63, P words of keys 64-127, f32 row-sum pair); nothing is stored.
    HALF arms only (the pair build pins SOFTMAX_F16): stats-less = the f16 pair-tree sum of the stored P words, Stats = the exact f32 sum."""
    CHUNK = 64
    if cutlass.const_expr(has_lse):
        shifted = reg_S * scale_log2 - new_total_max
        p_lo, s_lo = _softmax_f16.f16_exp_chunk_sum(shifted[0:CHUNK].vec, _FP8_TAG_P, CHUNK)
        p_hi, s_hi = _softmax_f16.f16_exp_chunk_sum(shifted[CHUNK : 2 * CHUNK].vec, _FP8_TAG_P, CHUNK)
        return p_lo, p_hi, s_lo + s_hi
    # 16-key sub-chunks: shift (FFMA2), f16x2 pack, EX2 and fp8 pack of one sub-chunk are emitted together so the next sub-chunk's
    # ALU work can issue under the MUFU latency of this one; one f16 row-sum tree over all 64 P words.
    words_all = []
    pairs_all = []
    for c in cutlass.range_constexpr(CFG.TILE_N // _EXP_SUB):
        shifted_c = reg_S[c * _EXP_SUB : (c + 1) * _EXP_SUB] * scale_log2 - new_total_max
        words_c, pairs_c = _softmax_f16.f16_exp_values([shifted_c.vec[i] for i in range(_EXP_SUB)], _FP8_TAG_P, _EXP_SUB)
        words_all.extend(words_c)
        pairs_all.extend(pairs_c)
    p_lo = cutlass.Vector.from_elements(tuple(words_all[: CHUNK // 4]), cutlass.Int32)
    p_hi = cutlass.Vector.from_elements(tuple(words_all[CHUNK // 4 :]), cutlass.Int32)
    return p_lo, p_hi, _softmax_f16.f16_pairs_sum_pair(pairs_all)


@cute.jit
def _softmax_pair_store_async(p_lo, p_hi, p_addr):
    """PAIR: both P chunks of one step into TMEM at ``p_addr``; completion is waited later (tcgen05.wait::st)."""
    nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(p_addr, cutlass.Int32), p_lo)
    nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(p_addr + cutlass.Int32(16), cutlass.Int32), p_hi)


@cute.jit
def _softmax_pair_store(p_lo, p_hi, p_addr):
    """PAIR: both 16-column P chunks of one step into TMEM at ``p_addr`` (the f16 arms' packed FP8 words ride an Int32 pointer)."""
    nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(p_addr, cutlass.Int32), p_lo)
    nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(p_addr + cutlass.Int32(16), cutlass.Int32), p_hi)
    nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)


@cute.jit
def _softmax_warp_group_pair(
    softmax_half: cutlass.Constexpr[int],
    seqlen_q,
    seqlen_kv,
    scale_log2: cutlass.Float32,
    has_lse: cutlass.Constexpr[bool],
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
    softmax_exchange,
    mb_softmax_max,
    mb_alpha_full,
    mb_alpha_empty,
    mb_s_free,
    mb_p_ready,
    mb_p_tail,
    alpha_smem,
    stats_smem,
    rz,
):
    """PAIR softmax warpgroup ``softmax_half``: the kv steps of its parity, dense loop only.  Per step k:
    wait S(k) -> load it (two LDTM.red x64) -> release the slot (mb_s_free) -> store P(k-2) into the slot's front (mb_p_ready)
    -> take the running max of step k-1 from the other warpgroup -> max / alpha -> publish max (k+1) and alpha (correction) ->
    exponent -> keep P(k) in registers (or store it into the slot's upper half when k is the parity's last step).
    End of tile: the two partial sums meet in stats_smem; the warpgroup that ran the last step publishes (max, sum)."""
    nvvm.barrier_cta_sync(barrier_id=1, thread_count=32 * (CFG.SOFTMAX_WARPGROUPS * CFG.SOFTMAX_WG_WARPS + 1))

    stat_empty_phase = cutlass.Int32(1)  # bootstrap pre-armed at phase 1
    epilogue_state = cutlass.Int32(1)
    bmm1_phase = cutlass.Int32(0)  # this warpgroup's parity slot of mb_bmm1_done
    max_phase = cutlass.Int32(0)  # next-wait phase of the OTHER warpgroup's mb_softmax_max slot
    alpha_empty_phase = cutlass.Int32(1)  # pre-armed: alpha_smem[half] starts free

    NEG_INF = cutlass.Float32(-3.4028235e38)
    CHUNK = 64
    RESCALE_THRESHOLD = cutlass.Float32(CFG.RESCALE_THRESHOLD)
    S_OFF_PP = cutlass.Int32(LAYOUT.S_ACC_EVEN_OFF if softmax_half == 0 else LAYOUT.S_ACC_ODD_OFF)
    MY_SLOT_PP = cutlass.Int32(softmax_half * CFG.TILE_M)
    OTHER_SLOT_PP = cutlass.Int32((1 - softmax_half) * CFG.TILE_M)
    softmax_wg_base = CFG.SOFTMAX_WG0_BASE if softmax_half == 0 else CFG.SOFTMAX_WG1_BASE
    tid_in_wg = cute.arch.thread_idx()[0] - cutlass.Int32(softmax_wg_base * 32)
    ZERO_RED = cutlass.Vector.from_elements(tuple(cutlass.Int32(0) for _ in range(CHUNK + 1)), cutlass.Int32)

    q_super_idx, head_idx, batch_idx, split_idx = _decode_initial_split(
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
    bounds = _bounds_for_tile_split(q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx, split_idx, HEADS_PER_TILE)

    while is_valid_tile > cutlass.Int32(0):
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE)

        total_max = NEG_INF
        my_prev_max = NEG_INF
        alpha_own_last = cutlass.Float32(1.0)
        total_sum = cutlass.Vector.from_elements((cutlass.Float32(0.0), cutlass.Float32(0.0)), cutlass.Float32)

        bars.mb_o_empty.wait(epilogue_state, spin=SPIN_RING_WAITS)
        bars.mb_stat_empty.wait(stat_empty_phase, spin=SPIN_RING_WAITS)
        stat_empty_phase = stat_empty_phase ^ cutlass.Int32(1)
        epilogue_state = epilogue_state ^ cutlass.Int32(1)

        start_pp = bounds.left + ((bounds.left & cutlass.Int32(1)) ^ cutlass.Int32(softmax_half))
        last_step_pp = bounds.right - cutlass.Int32(1)
        q_row_coord = q_super_idx * cutlass.Int32(CFG.TILES_Q * TOKENS_PER_TILE)
        q_abs = q_row_coord + tid_in_wg // cutlass.Int32(HEADS_PER_TILE)
        causal_diag = eff_seqlen_kv - eff_seqlen_q if cutlass.const_expr(CFG.BOTTOM_RIGHT) else None
        # The low chunk of S(start) ahead of the loop; every later step loads the low chunk of S(k+2) at its end, as soon as
        # QK(k+2) lands, and stores P(k) into the slot's front right behind it.
        tmem_base_tile = tmem_ptr_i32.load()
        raw_lo = ZERO_RED
        if start_pp < bounds.right:
            bars.mb_bmm1_done[softmax_half].wait(bmm1_phase, spin=SPIN_RING_WAITS)
            bmm1_phase = bmm1_phase ^ cutlass.Int32(1)
            nvvm.tcgen05_fence(kind=nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)
            raw_lo = tmem_load_max_reduction(tmem_base_tile + S_OFF_PP, num=CHUNK)
        for kv_loop in cutlass.range(start_pp, bounds.right, 2, unroll=1):
            s_addr_base = tmem_base_tile + S_OFF_PP
            has_prev2 = (kv_loop - cutlass.Int32(2)) >= bounds.left
            # High chunk of S(k) in flight while P(k-2) (stored behind the low chunk at the end of the previous step) completes.
            raw_hi = tmem_load_max_reduction(s_addr_base + cutlass.Int32(CHUNK), num=CHUNK)
            if has_prev2:
                nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
                nvvm.tcgen05_fence(kind=nvvm.Tcgen05Fence.BEFORE_THREAD_SYNC)
                mb_p_ready[softmax_half].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)
            nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
            nvvm.tcgen05_fence(kind=nvvm.Tcgen05Fence.BEFORE_THREAD_SYNC)
            mb_s_free[softmax_half].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)
            data_lo = cutlass.Vector.from_elements(tuple(raw_lo[:CHUNK]), cutlass.Int32).bitcast(cutlass.Float32)
            data_hi = cutlass.Vector.from_elements(tuple(raw_hi[:CHUNK]), cutlass.Int32).bitcast(cutlass.Float32)
            max_lo = cutlass.Vector.from_elements((raw_lo[CHUNK],), cutlass.Int32).bitcast(cutlass.Float32)[0]
            max_hi = cutlass.Vector.from_elements((raw_hi[CHUNK],), cutlass.Int32).bitcast(cutlass.Float32)[0]
            raw_max = cute.math.max(max_lo, max_hi)
            if cutlass.const_expr(CFG.MASK_FLAGS != MASK_NONE):
                step_masked = (kv_loop < bounds.unmasked_lo) | (kv_loop >= bounds.unmasked_hi)
                if step_masked:
                    kv_col_base = kv_loop * cutlass.Int32(CFG.TILE_N)
                    data_lo = apply_mask_chunk(
                        data_lo,
                        q_abs,
                        kv_col_base,
                        eff_seqlen_kv,
                        CFG.WINDOW_LEFT,
                        CFG.MASK_FLAGS,
                        N=CHUNK,
                        bottom_right=CFG.BOTTOM_RIGHT,
                        causal_diag=causal_diag,
                        window_right=CFG.WINDOW_RIGHT,
                    )
                    data_hi = apply_mask_chunk(
                        data_hi,
                        q_abs,
                        kv_col_base + cutlass.Int32(CHUNK),
                        eff_seqlen_kv,
                        CFG.WINDOW_LEFT,
                        CFG.MASK_FLAGS,
                        N=CHUNK,
                        bottom_right=CFG.BOTTOM_RIGHT,
                        causal_diag=causal_diag,
                        window_right=CFG.WINDOW_RIGHT,
                    )
                    raw_max = cute.math.max(row_max_reduction(data_lo), row_max_reduction(data_hi))
            # The running max of step k-1 from the other warpgroup (the tile's first step has none).
            is_first = kv_loop == bounds.left
            total_max = NEG_INF
            if ~is_first:
                mb_softmax_max[1 - softmax_half].wait(max_phase, spin=SPIN_RING_WAITS)
                max_phase = max_phase ^ cutlass.Int32(1)
                total_max = softmax_exchange.subview(OTHER_SLOT_PP + tid_in_wg).load()
            prev_max = total_max
            current_max = raw_max * scale_log2
            reg_S = RegTile(vec_concat([data_lo, data_hi]), size=CFG.TILE_N)
            # The shared running-max step, on the max handed over from the other warpgroup.
            total_max, alpha, exp_shift = running_max_step_finite_sentinel(
                raw_max, current_max, total_max, NEG_INF, RESCALE_THRESHOLD, masked=CFG.MASK_FLAGS != MASK_NONE
            )
            exp_shift = _p_cast_offset(exp_shift)
            is_last = kv_loop == last_step_pp
            # Publish the running max: the other warpgroup's step k+1 waits for it.
            if ~is_last:
                softmax_exchange.subview(MY_SLOT_PP + tid_in_wg).store(total_max)
                consume_then_arrive(mb_softmax_max[softmax_half], prev_max, rz)
            # This warpgroup's partial sum is scaled to its own previous step's max; the other warpgroup's step k-1 may have raised it.
            alpha_prev_in = cutlass.Float32(arith.select(has_prev2.ir_value(), (my_prev_max - prev_max).ir_value(), cutlass.Float32(0.0).ir_value()))
            alpha_sum = cute.math.exp2(alpha_prev_in, fastmath=True) * alpha
            my_prev_max = total_max
            alpha_own_last = alpha
            # Ping-pong: the two warpgroups' exponent sections never overlap -- one owns the MUFU while the other loads, stores and
            # hands off.  Wait for the other warpgroup's exp(k-1) unless k is the tile's first step; release it after exp(k) unless
            # k is the tile's last step (counts: 128 arrive + 128 sync per hand-over).
            if ~is_first:
                nvvm.barrier_cta_sync(barrier_id=_PP_BAR_BASE + softmax_half, thread_count=2 * 32 * CFG.SOFTMAX_WG_WARPS)
            p_lo, p_hi, p_sum = _softmax_pair_exp(has_lse, reg_S, exp_shift, scale_log2)
            # Release the other warpgroup's exponent as soon as ours is issued; the row sum below drains while it starts.
            if ~is_last:
                nvvm.barrier_cta_arrive(barrier_id=_PP_BAR_BASE + (1 - softmax_half), thread_count=2 * 32 * CFG.SOFTMAX_WG_WARPS)
            # alpha(k) to the correction (consumed two steps later), then the next step's S: wait for QK(k+2) unless k is the
            # parity's last step, and load the low chunk of the slot either way (at the tail it is a harmless re-read of S(k)).
            mb_alpha_empty[softmax_half].wait(alpha_empty_phase, spin=SPIN_RING_WAITS)
            alpha_empty_phase = alpha_empty_phase ^ cutlass.Int32(1)
            alpha_smem.subview(MY_SLOT_PP + tid_in_wg).store(alpha)
            mb_alpha_full[softmax_half].arrive()
            is_tail = (kv_loop + cutlass.Int32(2)) >= bounds.right
            if ~is_tail:
                bars.mb_bmm1_done[softmax_half].wait(bmm1_phase, spin=SPIN_RING_WAITS)
                bmm1_phase = bmm1_phase ^ cutlass.Int32(1)
                nvvm.tcgen05_fence(kind=nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)
            raw_lo = tmem_load_max_reduction(s_addr_base, num=CHUNK)
            alpha_sum_pair = cutlass.Vector.from_elements((alpha_sum, alpha_sum), cutlass.Float32)
            total_sum = total_sum * alpha_sum_pair + p_sum
            if is_tail:
                # The parity's last step: no S(k+2) will free the front, the upper half of the slot is dead -> store now.
                _softmax_pair_store(p_lo, p_hi, s_addr_base + cutlass.Int32(LAYOUT.P_PAIR_TAIL))
                nvvm.tcgen05_fence(kind=nvvm.Tcgen05Fence.BEFORE_THREAD_SYNC)
                mb_p_tail[softmax_half].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)
            else:
                # S(k+2)'s low chunk landed: P(k) takes the slot's front (PV(k-2), the previous reader of those columns, completed
                # before QK(k+2) did).  Completion is waited at the next step's top.
                nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
                _softmax_pair_store_async(p_lo, p_hi, s_addr_base + cutlass.Int32(LAYOUT.P_PAIR_MAIN))

        # End of tile: both partial sums are scaled to their warpgroup's last max; the warpgroup that ran the last step brings
        # the other's up with its own last alpha and publishes (max, sum) through stats_smem + mb_stat_full.
        my_sum_pp = total_sum[0] + total_sum[1]
        stats_smem.subview(cutlass.Int32((2 + softmax_half) * CFG.TILE_M) + tid_in_wg).store(my_sum_pp)
        nvvm.barrier_cta_sync(barrier_id=8, thread_count=32 * 2 * CFG.SOFTMAX_WG_WARPS)
        if ((bounds.right - cutlass.Int32(1)) & cutlass.Int32(1)) == cutlass.Int32(softmax_half):
            other_sum_pp = stats_smem.subview(cutlass.Int32((2 + (1 - softmax_half)) * CFG.TILE_M) + tid_in_wg).load()
            final_sum_pp = my_sum_pp + alpha_own_last * other_sum_pp
            stats_smem.subview(tid_in_wg).store(_p_cast_offset(total_max))
            stats_smem.subview(cutlass.Int32(CFG.TILE_M) + tid_in_wg).store(final_sum_pp)
            bars.mb_stat_full.arrive()
        nvvm.barrier_cta_sync(barrier_id=8, thread_count=32 * 2 * CFG.SOFTMAX_WG_WARPS)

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
        )
        is_valid_tile = nxt_v & cutlass.Int32(1)
        sched_state = advance(sched_state, CFG.SCHEDULER_STAGES)
        eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
        eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
        bounds = _bounds_for_tile_split(q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx, split_idx, HEADS_PER_TILE)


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
    # FROST's quantized ABI: the four 1-element fp32 scales arrive as DEVICE
    # TENSORS and the amax of O is an OUTPUT.  The pre-upstream contract pre-folded the scales on
    # the host and produced no amax -- that gap is what this closes.  Template:
    # the shipped sm107/d128_fp8_multi_q/kernel.py sibling (same lineage).
    descale_q_t: cute.Tensor,
    descale_k_t: cute.Tensor,
    descale_v_t: cute.Tensor,
    scale_o_t: Optional[cute.Tensor],
    # None when compile(has_amax=False): no Amax_O output, the fold + atomic
    # compile out (the same None-specialization the LSE uses).
    amax_o_tensor: Optional[cute.Tensor],
    # Dense padded-Q trim: separate (B,)-int32 per-batch Q lengths, passed
    # POSITIONALLY by the adapter right here; None folds the parameter and
    # every consumer out when the specialization is off.
    seq_q_lens_addr: cutlass.Int64 = 0,
    # FROST plans must run on the caller's stream (engine contract; there is a
    # dedicated stream-respect test).  Threaded exactly as the shipped
    # sm107/d128_fp8_multi_q/kernel.py sibling does.
    # THD device metadata build: the CALLER's Q/KV length tensors, (B,) lengths
    # or (B+1,) cu prefix sums per side via thd_lens_form.  Consumed only by the
    # setup kernel, which writes the metadata buffer device-side.
    thd_q_lens_tensor: Optional[cute.Tensor] = None,
    thd_kv_lens_tensor: Optional[cute.Tensor] = None,
    thd_lens_form: Optional[cutlass.Int32] = None,
    descale_s_t: Optional[cute.Tensor] = None,
    scale_s_t: Optional[cute.Tensor] = None,
    stream: _cuda_driver.CUstream = None,
    # == EPILOGUE_FUSION_SEAM(host_desc) ==
    # Epilogue gate, APPENDED LAST so no existing positional moves (the adapter
    # passes stream= by keyword and seq_q_lens_addr positionally, so after
    # `stream` + keyword-only is the one safe slot).  bf16 [B, S, H_q, D_v]
    # (compact or at the caller's DECLARED strides), TMA-staged once per tile.
    # Presence must match CFG.EPILOGUE_GATE (guarded below); None at gate-off.
    gate_tensor: Optional[cute.Tensor] = None,
    prepared: cutlass.Constexpr[bool] = False,
    o_partial_f32: Optional[cute.Tensor] = None,
    thd_origin_ptrs=None,
    thd_origin_specs: cutlass.Constexpr = None,
    block_table_tensor: Optional[cute.Tensor] = None,
    block_table_v_tensor: Optional[cute.Tensor] = None,
    paged_hnd_prepared: cutlass.Constexpr[bool] = False,
) -> None:
    B, QH, KH, SQ, SKV, _ = problem_size
    if cutlass.const_expr(CFG.THD_VARLEN):
        # Packed token totals are RUNTIME values: the adapter passes 0 in the
        # problem_size seq slots by THD contract.  Without this the kernel runs
        # at SQ = SKV = 0 -- descriptor extents, loop bounds and the tile count
        # all collapse, and the output is uniformly wrong with no crash.
        SQ = q_tensor.shape[1]
        SKV = k_tensor.shape[1]

    if cutlass.const_expr(CFG.PACK_GQA and not prepared):
        if cutlass.const_expr(q_tensor.shape[2] != k_tensor.shape[2] * CFG.QH_PER_KH):
            raise ValueError(f"CFG.QH_PER_KH ({CFG.QH_PER_KH}) does not match tensor head extents H_q={q_tensor.shape[2]}, H_kv={k_tensor.shape[2]}")
    _O_GRANU_ELEMS = CFG.O_SWZ_BYTES // CFG.BPE_O
    qk_box_q = (1, TOKENS_PER_TILE, HEADS_PER_TILE, TMA_QK_GRANU_ELEMS)
    qk_box_k = (1, K_BOX_ROWS, 1, TMA_QK_GRANU_ELEMS)
    vo_box_v = (1, V_BOX_ROWS, 1, TMA_VO_GRANU_ELEMS)
    vo_box_o = (1, TOKENS_PER_TILE, HEADS_PER_TILE, _O_GRANU_ELEMS)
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
    tma_v_desc = tmap.create_tensor_map_tiled_from_view(
        v_tensor,
        box_dims=vo_box_v,
        stride_order=kv_stride_order,
        swizzle=_tma_swz(CFG.V_SWZ_BYTES),
        l2_promotion=tmap.TensorMapL2Promotion.l2_128b,
    )
    # Unused for direct FP32 stores, but the descriptor must remain legal.
    o_box = list(vo_box_o)
    if _FP32_PARTIALS:
        o_box[-1] = max(1, o_box[-1] * CFG.BPE_O // 4)
    tma_o_desc = tmap.create_tensor_map_tiled_from_view(
        o_tensor,
        box_dims=tuple(o_box),
        stride_order=stride_order,
        swizzle=_tma_swz(CFG.O_SWZ_BYTES),
        l2_promotion=tmap.TensorMapL2Promotion.l2_128b,
    )

    # Epilogue gate: the gate's OWN descriptor -- bf16, _GG.tma_iters (4)
    # subtiles of 64 elems under s128b -- NOT O's e4m3 box.  With no gate we
    # pass tma_o_desc itself rather than None: a GridConstant tensor map is
    # always a valid one, and CFG.EPILOGUE_GATE / the None-specialized
    # gate_tensor stay the compile-time flags.  Trace-time guard: a gate tensor
    # on an ungated module (or none on a gated one) is a caller bug -- the
    # kernel would silently ignore the gate, or TMA-load through an O-shaped
    # descriptor -- so it raises here rather than deep in the trace.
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

    q_clusters = (SQ + CGA_TOKENS - 1) // CGA_TOKENS
    grid_q_supers = q_clusters * CFG.CTA_MMA
    q_supers = grid_q_supers
    if cutlass.const_expr(CFG.THD_VARLEN):
        # THD: build the per-batch O descriptor array, then launch the exact
        # flat batch-outermost grid (n_thd_units host-computed); grid_x = units*CGA_M.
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
        grid_shape = (
            (grid_q_supers, QH // HEADS_PER_TILE, B * SPLIT_KV)
            if cutlass.const_expr(CFG.SCHEDULER_POLICY == SCHED_NATURAL)
            else (grid_q_supers * (QH // HEADS_PER_TILE) * B * SPLIT_KV, 1, 1)
        )
    # == EPILOGUE_FUSION_SEAM(host_launch) ==
    _kernel(
        tma_q_desc,
        tma_k_desc,
        tma_v_desc,
        tma_o_desc,
        tma_gate_desc,
        lse_tensor,
        sinks_tensor,
        seq_kv_lens_tensor,
        o_desc_words,
        gate_tensor,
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
        cutlass.Int32(0),
        seq_q_lens_addr,
        o_partial_f32,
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
    thd_origin_specs: Optional[tuple] = None,
) -> Callable:
    cache_key = _template_key(globals(), locals(), "compile_prepared")
    # == EPILOGUE_FUSION_SEAM(compile) ==
    from cudnn.sdpa.fwd.kernels._fp8_host import LSE_KINDS, compile_host

    if getattr(CFG, "O_BLOCK_SCALE", 0):
        raise NotImplementedError("prepared FP8 serves scalar-scaled outputs")
    if not (0 < d_qk <= CFG.TILE_K and 0 < d_v <= CFG.TILE_O and d_qk % 16 == 0 and d_v % 16 == 0):
        raise NotImplementedError("prepared FP8 head dimensions must be positive multiples of 16 within the D256 tile")
    if CFG.THD_VARLEN and (d_qk, d_v) != (CFG.TILE_K, CFG.TILE_O):
        raise NotImplementedError("prepared FP8 THD requires the native head dimensions")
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
        partial_slot=True,
        optional_amax=True,
        thd_origin_specs=thd_origin_specs,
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

    print(
        f"[d256_fp8] compile shape-generic prepared host; CLI shape (not specialized): b={args.b} qh={args.hq} kh={args.hk} " f"sq={args.sq} skv={args.skv}",
        flush=True,
    )
    fn = compile_prepared()
    print(f"[d256_fp8] compile OK: {fn}", flush=True)
    if args.validate:
        print("[d256_fp8] --validate: run via the test driver, not this CLI.")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
