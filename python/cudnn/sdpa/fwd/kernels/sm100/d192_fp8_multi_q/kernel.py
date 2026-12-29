# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""
DSL prefill SDPA kernel — per-tensor FP8 (E4M3 / E5M2), d_qk=192, d_v=128, SM100.

Classic 2-sub-tile pipeline (TILES_Q=2, two softmax warpgroups, four correction
warps, persistent tile scheduler).  Per-tensor descales fold into
scale_softmax_log2; o_scale_fused feeds the correction epilogue's threshold_beta.
Optional output dtype (DTYPE_O): FP8 in → E4M3 / E5M2 / BF16 / FP16 O. The
initial implementation extends the d128 per-tensor FP8 pipeline to exact
d_qk=192/d_v=128 while preserving the FP8-on-Blackwell K-path:
  1. **cga1/cga2, STAGES_KV=2/4** (config; FP8 BPE=1).
  2. **512-col TMEM** with per-sub-tile stats on the S_acc heads (col 0/128;
     FP8 P is 4:1-packed at the S_acc tails 96/224, so the heads are free).
  3. **Row-max**: fused LDTM.STAT (``tcgen05.ld.red.f32.max``) on cc10.3+ for
     unmasked tiles; manual ``tcgen05_ld`` + software reduction on cc10.0 and
     on every masked tile.
  4. **FP8 MMA uses the Blackwell K=32 QMMA path** — idesc ``k_dim=0`` +
     ``TILE_K_HW=32`` (config).  ``NUM_KPHASES_PV`` derives from
     ``CFG.TILE_K_HW_BMM2`` (→ 4 k-steps at TILE_K_HW=32).  Confirmed by the
     cuDNN f8 reference (UTCMMA_TILE_K=32, BMM_XMMAS_K=4, kind::f8f6f4).
  5. **exp2 split MUFU / FMA** (``_E2E_ENABLED``, **cc 10.0 only**): a slice of
     each P burst takes the FMA-pipe ``ex2_emulation_2`` instead of MUFU.EX2.
     ``PARAMS.exp2_fma_split`` (auto-set from the build device) folds it out
     everywhere the split loses — cc 10.3's doubled MUFU.EX2 rate makes every
     emulated exponential a net cost there.

THD / varlen (``CFG.THD_VARLEN=1``) follows the device-built-metadata and
persistent-grid design used by the d128 FP8 and d192 f16 siblings: packed
``[1,T,H,D]`` operands with dynamic token extents, device-built sequence
metadata and runtime TMA descriptors, and a device-bounded work counter. Dense
specializations fold the THD path out.
"""

from cudnn.frost.compiled_cache import template_key as _template_key
from typing import Callable, NamedTuple, Optional, Tuple


from cutlass.base_dsl.typing import Pointer  # was the legacy DSL Pointer pre-DSL-bump
from cutlass.experimental import primitives as nvvm
from cutlass.experimental.primitives import vote_sync, VoteSync
from cutlass.experimental.cuda import tensor_map as tmap
from cutlass._mlir.dialects import arith

import cutlass
from cutlass.experimental import primitives as prims
import cutlass.cute as cute
from cudnn.frost.tile_dsl.mask import _div_up
from cudnn.sdpa.fwd.config_common import E4M3_P_CAST_LOG2_SCALE
from cudnn.sdpa.fwd.kernels._quantized import _descale_qk_negate_bit, _initialize_split_amax, _scale_or_one, _s_gain
import cuda.bindings.driver as _cuda_driver  # noqa: F401  (cute.compile pulls cuda)

from dataclasses import dataclass

from cudnn.sdpa.fwd.kernels.sm100.d192_fp8_multi_q.config import TemplateParams, make_cfg_d192
from cudnn.sdpa.fwd.kernels.sm100.d192_fp8_multi_q import contract as _implementation_contract

TEMPLATE_NAME = _implementation_contract.TEMPLATE_NAME

# The template loader (api_dsl._load_kernel_module) injects FROST_TEMPLATE_PARAMS
# as a module global before this body runs; the default keeps direct import usable.
PARAMS: TemplateParams = globals().get("FROST_TEMPLATE_PARAMS", TemplateParams(dtype_qkv=0, dtype_o=0))
CFG, _TMA = make_cfg_d192(PARAMS)
# Test-only schedule skew; no plan/runtime API sets this, so ordinary builds
# compile the delay out. Detector: test_fp8_d192_final_p1_reuse_under_mma_skew.
_DEBUG_MMA_P1_DELAY_US = int(globals().get("FROST_D192_FP8_DEBUG_MMA_P1_DELAY_US", 0))
PAGED_KV = bool(CFG.PAGED_KV)
PAGE_SIZE = CFG.PAGE_SIZE if PAGED_KV else 0
_K_TILE_ROWS = CFG.TILE_N // CFG.CTA_MMA
K_BOX_ROWS = min(PAGE_SIZE, _K_TILE_ROWS) if PAGED_KV else _K_TILE_ROWS
V_BOX_ROWS = min(PAGE_SIZE, CFG.TILE_N) if PAGED_KV else CFG.TILE_N
Cfg = type(CFG)
TMA_QK_ITERS = _TMA.QK_ITERS
TMA_VO_ITERS = _TMA.VO_ITERS
TMA_QK_GRANU_ELEMS = _TMA.QK_GRANU_ELEMS
TMA_VO_GRANU_ELEMS = _TMA.VO_GRANU_ELEMS

# O's TMA box follows O's swizzle, not V's (under cga2 V may drop to a narrower swizzle).
# Sized in BPE_O (output dtype) — O may be written at BF16/FP16 when DTYPE_O != DTYPE_QKV.
TMA_O_GRANU_ELEMS_HOST = CFG.O_SWZ_BYTES // CFG.BPE_O
TMA_O_ITERS_HOST = (CFG.TILE_O * CFG.BPE_O) // CFG.O_SWZ_BYTES

from cudnn.frost.tile_dsl.barrier import (
    MBarrier,
    PipelineState,
    Producer,
    Scope,
    advance,
    arrive_expect_tx,
    cga_arrive,
    cga_wait,
    # `wait` (free fn) — still used for sched.mb_* (Sched not in Bars).
    wait,
)
from cudnn.frost.tile_dsl.scheduler import (
    read_tile_id_arrive,
    read_clc_payload as _read_clc_payload,
    SCHED_NATURAL,
)
from cudnn.frost.tile_dsl.pointwise import (
    # cc10.3+ fuses the MASK_NONE S load + row-max into one LDTM.STAT
    # (tmem_load_max_reduction_x64); cc10.0 and every masked iter keep the
    # manual tcgen05_ld + software row_max_reduction (see _softmax_kv_body).
    row_reduction_pair,
    row_max_reduction,
    tmem_load_max_reduction_x64,
    vec_scale_pair,
    fp32_to_fp8_pack,
)
from cudnn.frost.tile_dsl.regtile import RegTile, vec_concat
from cudnn.frost.tile_dsl.mma import mma_ss, mma_ts_step
from cudnn.frost.tile_dsl.tma import tma_load_tile, tma_store_tile, tma_store_commit, tma_store_wait, tma_tensormap_acquire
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

from cudnn.block_sparse_attention.csrc.utils.kernel_utils import ex2_emulation_2

_PADDED_CAUSAL = CFG.MASK_FLAGS == (MASK_CAUSAL | MASK_PADDED) and CFG.WINDOW_RIGHT == 0
_REUSE_BMM2_ELECT = (not CFG.THD_VARLEN and CFG.MASK_FLAGS == MASK_NONE) or (CFG.THD_VARLEN and CFG.DTYPE_QKV == 1)
_ROLE_LOCAL_E4_SCALES = CFG.DTYPE_QKV == 0 and CFG.THD_VARLEN
MERGE_SOFTMAX_WGS = not CFG.THD_VARLEN and CFG.MASK_FLAGS == MASK_CAUSAL and CFG.WINDOW_RIGHT == 0 and not CFG.BOTTOM_RIGHT and not CFG.HAS_SINK
_FAST_E4_DENSE_MHA = MERGE_SOFTMAX_WGS and CFG.SPLIT_KV == 1 and CFG.QH_PER_KH == 1
# exp2 MUFU / FMA split — the ex2_emulation_2 mix in _exp2_chunk0_mask_aware /
# _exp2_mixed_late / _exp2_emulated_scalar. Claimed per kernel and per arch by
# api_dsl._exp2_fma_split_for: on for cc 10.0, where a few emulated exponentials
# relieve a saturated MUFU.EX2; off elsewhere (cc 10.3's doubled MUFU.EX2 rate
# turns the emulated ones into a net loss), when every element takes the plain
# MUFU exp2. Folded at trace time; a distinct value is a distinct specialization.
_E2E_ENABLED = bool(PARAMS.exp2_fma_split)
# LDTM.STAT — fused `tcgen05.ld.red.f32.max` (S_acc load + row-max in one op) — is a
# cc10.3+ capability; cc10.0 lacks it and uses the manual tcgen05_ld + software
# row_max_reduction (default 0). api_dsl sets this from the device capability at
# compile time; a distinct value yields a distinct kernel specialization (cache key).
FUSED_LDTM_STAT = int(PARAMS.fused_ldtm_stat)


@cute.jit
def _wait_ptr(mb, phase):
    while not nvvm.mbarrier_wait_parity(mb, phase, nvvm.MBarrierWait.TRY):
        pass


@cute.jit
def _wait_mbarrier(mb, phase):
    _wait_ptr(mb.smem_ptr, phase)


def _max_abs_reduction(vec):
    """Balanced max(abs(vec)) without materializing an abs vector."""
    n = int(vec.shape[0])
    maxima = [vec[i] for i in range(n)]
    minima = list(maxima)
    while len(maxima) > 1:
        next_maxima = []
        next_minima = []
        for i in range(0, len(maxima), 3):
            max_group = maxima[i : i + 3]
            min_group = minima[i : i + 3]
            max_acc = max_group[0]
            min_acc = min_group[0]
            for value in max_group[1:]:
                max_acc = cute.math.max(max_acc, value, ftz=True)
            for value in min_group[1:]:
                min_acc = cute.math.min(min_acc, value, ftz=True)
            next_maxima.append(max_acc)
            next_minima.append(min_acc)
        maxima = next_maxima
        minima = next_minima
    return cute.math.max(maxima[0], -minima[0], ftz=True)


def _exp2_chunk0_mask_aware(vec, apply_mask):
    """Evaluate softmax chunk 0 with the precision required by each static path.

    Mask-boundary tiles use native EXP2: emulation can move a probability
    across an FP8 midpoint, which is amplified when a row has few valid keys.
    The repeated unmasked path retains its tuned emulation mix.
    With the split off (_E2E_ENABLED, cc != 10.0) every element takes native EXP2.
    """
    values = []
    for i in range(0, int(vec.shape[0]), 2):
        if not _E2E_ENABLED or apply_mask:
            x = cute.math.exp2(vec[i], fastmath=True)
            y = cute.math.exp2(vec[i + 1], fastmath=True)
        elif CFG.DTYPE_QKV == 1 and i < 32:
            x, y = ex2_emulation_2(vec[i], vec[i + 1], poly_degree=2)
        elif CFG.DTYPE_QKV == 0 and i < 32 and i % 10 < 4:
            degree = 2 if _FAST_E4_DENSE_MHA else 3
            x, y = ex2_emulation_2(vec[i], vec[i + 1], poly_degree=degree)
        else:
            x = cute.math.exp2(vec[i], fastmath=True)
            y = cute.math.exp2(vec[i + 1], fastmath=True)
        values.extend((x, y))
    return cutlass.Vector.from_elements(tuple(values), cutlass.Float32)


def _exp2_mixed_late(vec):
    tail_start = 36 if _FAST_E4_DENSE_MHA else 56
    values = []
    for i in range(0, int(vec.shape[0]), 2):
        if _E2E_ENABLED and i >= tail_start:
            x, y = ex2_emulation_2(vec[i], vec[i + 1], poly_degree=2)
        else:
            x = cute.math.exp2(vec[i], fastmath=True)
            y = cute.math.exp2(vec[i + 1], fastmath=True)
        values.extend((x, y))
    return cutlass.Vector.from_elements(tuple(values), cutlass.Float32)


def _exp2_emulated_scalar(x):
    if not _E2E_ENABLED:
        return cute.math.exp2(x, fastmath=True)
    value, _ = ex2_emulation_2(x, x, poly_degree=2)
    return value


@cute.jit
def _apply_padding_mask_if_needed(reg_s, kv_col_base, eff_seqlen_kv, mask_value: cutlass.Constexpr[float]):
    """Apply the per-element padding predicate only to a partial KV chunk."""
    result = reg_s
    if kv_col_base + cutlass.Int32(int(reg_s.shape[0])) > eff_seqlen_kv:
        result = apply_mask_chunk(
            reg_s,
            cutlass.Int32(0),
            kv_col_base,
            eff_seqlen_kv,
            0,
            MASK_PADDED,
            N=int(reg_s.shape[0]),
            mask_value=mask_value,
        )
    return result


# Sink-seeded maxima shift the quantized-P trajectory. E4M3 keeps the first
# real-KV max for every output; E5M2 does so only for wide outputs because its
# FP8-output path is more accurate with the sink-seeded max.
_FIRST_REAL_KV_MAX = CFG.HAS_SINK and (CFG.DTYPE_QKV == 0 or CFG.DTYPE_O >= 2)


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

# E4M3 P is cast as P * 2**P_CAST_LOG2_SCALE (config_common.E4M3_P_CAST_LOG2_SCALE) so a long row's
# small probabilities stay above the subnormal floor. The bias rides the exp2 argument: total_sum
# (and the sink seed) carry the same factor, O_acc / total_sum cancels it, and the LSE subtracts it.
P_CAST_LOG2_SCALE = E4M3_P_CAST_LOG2_SCALE if CFG.DTYPE_QKV == 0 else 0.0

_P_FP8_TAG = "e4m3" if CFG.DTYPE_QKV == 0 else "e5m2"


def _fp32x4_to_fp8_word(v0, v1, v2, v3):
    return nvvm.inline_ptx(
        "{ .reg .b16 lo, hi;\n"
        f"cvt.rn.satfinite.{_P_FP8_TAG}x2.f32 lo, $2, $1;\n"
        f"cvt.rn.satfinite.{_P_FP8_TAG}x2.f32 hi, $4, $3;\n"
        "mov.b32 $0, {lo, hi}; }",
        write_only_types=[cutlass.Int32],
        read_only_args=[v0, v1, v2, v3],
    )


def _pack_fp8_vec(vec):
    words = [_fp32x4_to_fp8_word(vec[i], vec[i + 1], vec[i + 2], vec[i + 3]) for i in range(0, int(vec.shape[0]), 4)]
    return cutlass.Vector.from_elements(tuple(words), cutlass.Int32).bitcast(STORAGE_DTYPE)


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
else:
    raise ValueError(f"prefill_sdpa_fp8: DTYPE_O={CFG.DTYPE_O} not supported " f"(expected 0=E4M3 / 1=E5M2 / 2=BF16 / 3=FP16)")

from cudnn.sdpa.fwd.kernels._common_blackwell import (
    KvLoopBounds,
    make_split_helpers,
    store_fp32_partial_tile as _store_fp32_partial_tile,
    make_classic_bars,
    make_sdpa_helpers,
)

CGA_SIZE = CFG.CGA_M * CFG.CGA_N

CTA_GROUP_KIND = nvvm.CTAGroup.CTA_2 if CFG.CTA_MMA == 2 else nvvm.CTAGroup.CTA_1

# K (split along seq rows) and V (split along d_v cols) shrink by CTA_MMA;
# Q / O are per-CTA full.  At cga2 leader's expect_tx = per-CTA bytes × CTA_MMA.
qBufferElems = CFG.TILE_M * CFG.TILE_K
kBufferElems = CFG.TILE_N * CFG.TILE_K // CFG.CTA_MMA
vBufferElems = CFG.TILE_O * CFG.TILE_N // CFG.CTA_MMA
oBufferElems = CFG.TILE_M * CFG.TILE_O

qTmaTransactionBytes = qBufferElems * CFG.BPE * CFG.CTA_MMA
kTmaTransactionBytes = kBufferElems * CFG.BPE * CFG.CTA_MMA
vTmaTransactionBytes = vBufferElems * CFG.BPE * CFG.CTA_MMA


CGA_TILE_M = CFG.TILES_Q * CFG.TILE_M * CFG.CTA_MMA
# The adapter uses a machine-sized THD grid; the setup kernel publishes the
# live work-unit total and the first unit not covered by the initial grid.
THD_PERSISTENT = True


# LPT reverse-row counts are expressed in the selected CGA tile units.
_sdpa_h = make_sdpa_helpers(
    CFG,
    lpt_q_tiles_in_cga_units=True,
    grouped_lpt=True,
    lpt_head_group=PARAMS.lpt_head_group,
    lpt_q_tiles=PARAMS.lpt_q_tiles,
)
_decode_initial = _sdpa_h.decode_initial
_decode_payload = _sdpa_h.decode_payload
# qtrim variant: collapses the KV loop for CGA tiles entirely past the
# per-batch actual Q length (SEQ_Q_LENS_PRESENT; folds to plain bounds otherwise).
_bounds_for_tile = _sdpa_h.bounds_for_tile_qtrim
_resolve_seqlen_q = _sdpa_h.resolve_seqlen_q


@cute.jit
def _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, scalar_seqlen_kv):
    if cutlass.const_expr(CFG.SEQ_KV_LENS_PRESENT == 1):
        arr = cutlass.make_array_view(seq_kv_lens_tensor)
        return cutlass.Int32(arr[cutlass.Int32(batch_idx)])
    return scalar_seqlen_kv


# Flat-grid decode dispatch + sequence offsets from the shared factory.
_dispatch_decode_initial = _sdpa_h.dispatch_decode_initial
_dispatch_decode_payload = _sdpa_h.dispatch_decode_payload
_thd_tma_offsets = _sdpa_h.thd_tma_offsets

# THD metadata and descriptor setup. D192 exposes K as a rank-5 tensor map
# (three 64-element D chunks), so its sequence extent is descriptor dimension
# 1; V remains rank-4 with sequence extent dimension 2.
from cudnn.sdpa.fwd.kernels.thd_origins import build_thd_origins, origin_map_ptr, origin_tensors, origin_tma_slice
from cudnn.frost.tile_dsl.thd import thd_port_origin, exit_if_dead_thd_cluster
from cudnn.sdpa.fwd.kernels.thd_helpers import build_thd_meta_o_kv_descs_kernel as _build_thd_meta_o_kv_descs_kernel, TENSOR_MAP_QWORDS, THD_SETUP_THREADS

_TENSOR_MAP_QWORDS = TENSOR_MAP_QWORDS

# PackGQA geometry: query heads sharing one Q tile and the tokens the tile
# covers.  At HEADS_PER_TILE == 1 (unpacked) packed arithmetic (//, %, *)
# is the identity.
HEADS_PER_TILE = CFG.QH_PER_KH if CFG.PACK_GQA else 1
TOKENS_PER_TILE = CFG.TILE_M // HEADS_PER_TILE

_MASK_TOKENS_PER_CGA = CFG.TILES_Q * TOKENS_PER_TILE * CFG.CTA_MMA
_SWA_ONE_SIDED_GEOMETRY = bool(
    CFG.THD_VARLEN
    and (CFG.MASK_FLAGS & MASK_SWA)
    and (CFG.MASK_FLAGS & MASK_CAUSAL)
    and CFG.WINDOW_LEFT + CFG.WINDOW_RIGHT >= _MASK_TOKENS_PER_CGA + CFG.TILE_N - 2
)
_DENSE_ORDINARY_STORE_P_BEFORE_REDUCE = bool(
    not CFG.THD_VARLEN and not CFG.BOTTOM_RIGHT and not (CFG.MASK_FLAGS & MASK_SWA) and (CFG.DTYPE_QKV == 1 or CFG.WINDOW_RIGHT == 0)
)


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

_sdpa_h_mma_runtime = make_sdpa_helpers(
    CFG,
    lpt_q_tiles_in_cga_units=True,
    grouped_lpt=True,
    lpt_head_group=PARAMS.lpt_head_group,
)
_dispatch_decode_initial_mma = _sdpa_h_mma_runtime.dispatch_decode_initial
_dispatch_decode_payload_mma = _sdpa_h_mma_runtime.dispatch_decode_payload

_split_h_mma_runtime = make_split_helpers(
    CFG,
    bounds_for_tile=_bounds_for_tile,
    dispatch_decode_initial=_dispatch_decode_initial_mma,
    dispatch_decode_payload=_dispatch_decode_payload_mma,
)
_decode_initial_split_mma = _split_h_mma_runtime.decode_initial_split
_decode_payload_split_mma = _split_h_mma_runtime.decode_payload_split

# The hardware cancellation payload occupies four words. The scheduler stores
# decoded coordinates beside it. THD also predecodes effective sequence lengths
# once per work unit so every pipeline role does not repeat the same GMEM loads.
_PREDECODE_THD_LENGTHS = bool(CFG.THD_VARLEN and CFG.MASK_FLAGS != MASK_NONE)
_PREDECODE_THD_SWA_SEGMENTS = bool(CFG.DTYPE_QKV == 0 and CFG.THD_VARLEN and SPLIT_KV == 1 and not CFG.BOTTOM_RIGHT and _SWA_ONE_SIDED_GEOMETRY)
SCHED_PAYLOAD_WORDS = 16 if _PREDECODE_THD_SWA_SEGMENTS else 12 if SPLIT_KV > 1 or _PREDECODE_THD_LENGTHS else 8
INITIAL_DECODED_WORDS = 12 if _PREDECODE_THD_SWA_SEGMENTS else 8 if _PREDECODE_THD_LENGTHS else 4


@cute.jit
def _load_effective_lengths(
    initial: cutlass.Constexpr[bool],
    sched,
    decoded_base,
    batch_idx,
    seq_kv_lens_tensor,
    seqlen_q,
    seqlen_kv,
    n_batch,
    seq_q_lens_addr=None,
):
    if cutlass.const_expr(_PREDECODE_THD_LENGTHS):
        if cutlass.const_expr(initial):
            eff_seqlen_kv = cute.arch.make_warp_uniform(sched.initial_decoded_smem.subview(4).load())
            if cutlass.const_expr(CFG.BOTTOM_RIGHT):
                eff_seqlen_q = cute.arch.make_warp_uniform(sched.initial_decoded_smem.subview(5).load())
        else:
            eff_seqlen_kv = cute.arch.make_warp_uniform(_read_predecoded_word(sched, decoded_base + cutlass.Int32(5)))
            if cutlass.const_expr(CFG.BOTTOM_RIGHT):
                eff_seqlen_q = cute.arch.make_warp_uniform(_read_predecoded_word(sched, decoded_base + cutlass.Int32(6)))
        if cutlass.const_expr(not CFG.BOTTOM_RIGHT):
            eff_seqlen_q = seqlen_q
        return eff_seqlen_q, eff_seqlen_kv
    return (
        _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr),
        _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv),
    )


@cute.jit
def _swa_segment_bounds(q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair):
    bounds = _bounds_for_tile_split(
        q_super_idx,
        eff_seqlen_q,
        eff_seqlen_kv,
        cta_in_pair,
        None,  # THD-only predecode segment: no dense Q lengths in scope (SEQ_Q_LENS_PRESENT is dense-only)
        None,
        cutlass.Int32(0),
        CFG.QH_PER_KH,
    )
    cga_mask_row_coord = (q_super_idx - cta_in_pair) * cutlass.Int32(CFG.TILES_Q * TOKENS_PER_TILE)
    if cutlass.const_expr(CFG.BOTTOM_RIGHT):
        cga_mask_row_coord = cga_mask_row_coord + eff_seqlen_kv - eff_seqlen_q
    lower_anchor = cga_mask_row_coord + cutlass.Int32(_MASK_TOKENS_PER_CGA - 1 - CFG.WINDOW_LEFT)
    lower_end_if_positive = (lower_anchor + cutlass.Int32(CFG.TILE_N - 1)) // cutlass.Int32(CFG.TILE_N)
    lower_end_raw = cutlass.Int32(
        arith.select(
            (lower_anchor > cutlass.Int32(0)).ir_value(),
            lower_end_if_positive.ir_value(),
            cutlass.Int32(0).ir_value(),
        )
    )
    swa_left_end = cute.math.min(cute.math.max(lower_end_raw, bounds.left), bounds.right)
    pad_start = eff_seqlen_kv // cutlass.Int32(CFG.TILE_N) if cutlass.const_expr(CFG.MASK_FLAGS & MASK_PADDED) else bounds.right
    swa_left_pad_start = cute.math.min(cute.math.max(pad_start, bounds.left), swa_left_end)
    causal_start = (cga_mask_row_coord + cutlass.Int32(CFG.WINDOW_RIGHT)) // cutlass.Int32(CFG.TILE_N)
    right_start_raw = cute.math.min(causal_start, pad_start)
    swa_right_start = cute.math.min(
        cute.math.max(cute.math.max(right_start_raw, swa_left_end), bounds.left),
        bounds.right,
    )
    return bounds.left, swa_left_pad_start, swa_left_end, swa_right_start, bounds.right


@cute.jit
def _load_swa_segment_bounds(initial: cutlass.Constexpr[bool], sched, decoded_base):
    segment_base = cutlass.Int32(6) if cutlass.const_expr(initial) else decoded_base + cutlass.Int32(7)
    return tuple(
        (
            cute.arch.make_warp_uniform(sched.initial_decoded_smem.subview(segment_base + cutlass.Int32(i)).load())
            if cutlass.const_expr(initial)
            else cute.arch.make_warp_uniform(_read_predecoded_word(sched, segment_base + cutlass.Int32(i)))
        )
        for i in range(5)
    )


class _PredecodedSched(NamedTuple):
    mb_scheduler: object
    mb_read_tile_id: object
    mb_decoded: object
    tile_id_smem: object
    initial_decoded_smem: object
    bidx_init: object
    bidy_init: object
    bidz_init: object


class _ScoreOwnershipBars(NamedTuple):
    mb_s_empty: object
    mb_s_consumed: object


def _make_score_ownership_bars() -> _ScoreOwnershipBars:
    def _alloc():
        return cutlass.Array(cutlass.Int64, CFG.TILES_Q, alignment=16, space=cutlass.AddressSpace.smem)

    return _ScoreOwnershipBars(
        # BMM1 is a CTA2 collective: the leader must observe score loads from
        # both CTAs before it overwrites either CTA's score TMEM.
        mb_s_empty=MBarrier(
            _alloc(),
            stages=CFG.TILES_Q,
            init_count=CFG.SOFTMAX_LANES * CFG.CTA_MMA,
            producer=Producer.LEADER,
            scope=Scope.LEADER,
        ),
        mb_s_consumed=MBarrier(
            _alloc(),
            stages=CFG.TILES_Q,
            init_count=CFG.SOFTMAX_LANES,
            producer=Producer.THREAD,
        ),
    )


@cute.jit
def read_clc_payload(sched, base_word):
    return _read_clc_payload(sched, base_word, warp_broadcast=bool(CFG.THD_VARLEN))


@cute.jit
def _read_predecoded_word(sched, word):
    if cutlass.const_expr(CFG.THD_VARLEN):
        # All lanes must hold each field before the elected slot-credit
        # arrival lets the producer overwrite the scheduler slot.
        value = cutlass.Int32(0)
        if (cute.arch.thread_idx()[0] & cutlass.Int32(31)) == 0:
            value = sched.tile_id_smem.subview(word).load()
        return cute.arch.shuffle_sync(value, 0)
    return sched.tile_id_smem.subview(word).load()


@cute.jit
def _scheduler_warp_loop_predecode(
    sched,
    sched_stages,
    is_cga_first_cta,
    cta_in_pair,
    n_q_supers,
    n_qh,
    n_batch,
    seq_kv_lens_tensor,
    seqlen_q,
    seqlen_kv,
):
    if cutlass.const_expr(CFG.THD_VARLEN):
        meta = cutlass.make_array_view(seq_kv_lens_tensor)
        ctr_ptr = Pointer(seq_kv_lens_tensor.iterator.raw_ptr(), dtype=cutlass.Int32) + cutlass.Int32(4) * n_batch + cutlass.Int32(3)
        live_off = cutlass.Int32(4) * n_batch + cutlass.Int32(2)

    state = PipelineState.start()
    is_valid = cutlass.Int32(1)

    while is_valid > cutlass.Int32(0):
        wait(sched.mb_read_tile_id.subview(state.idx), state.phase)

        # Multi-CTA THD_VARLEN hands the payload over with per-peer DSMEM
        # stores, so each CTA arms its own barrier. CGA1 publishes locally.
        # The CLC
        # branch below instead has the leader arm every CTA (see the
        # canonical-ordering note in scheduler_warp_loop).
        if cutlass.const_expr(CFG.THD_VARLEN and CGA_SIZE > 1):
            if nvvm.elect_sync():
                arrive_expect_tx(sched.mb_scheduler.subview(state.idx), 16)

        if nvvm.elect_sync() and is_cga_first_cta:
            if cutlass.const_expr(CFG.THD_VARLEN):
                uid = cutlass.Int32(nvvm.atomicrmw(nvvm.AtomicOp.ADD, ctr_ptr, cutlass.Int32(1)))
                live = cutlass.Int32(meta[live_off])
                valid = cutlass.Int32(
                    arith.select(
                        (uid < live).ir_value(),
                        cutlass.Int32(1).ir_value(),
                        cutlass.Int32(0).ir_value(),
                    )
                )
                tile_ptr = cute.make_ptr(
                    cutlass.Int32,
                    sched.tile_id_smem.subview(state.idx * cutlass.Int32(SCHED_PAYLOAD_WORDS)).data_ptr().toint(cutlass.Int32),
                    cutlass.AddressSpace.smem,
                    assumed_align=16,
                )
                mbar_ptr = cute.make_ptr(
                    cutlass.Int64,
                    sched.mb_scheduler.subview(state.idx).data_ptr().toint(cutlass.Int32),
                    cutlass.AddressSpace.smem,
                    assumed_align=8,
                )
                payload = (uid * cutlass.Int32(CFG.CGA_M), cutlass.Int32(0), valid, cutlass.Int32(0))
                if cutlass.const_expr(CGA_SIZE == 1):
                    # DSMEM async stores require a multi-CTA cluster even at rank zero.
                    # Publish a single-CTA payload with ordinary shared stores and arrival.
                    tile = cute.make_tensor(tile_ptr, cute.make_layout(4))
                    for word in cutlass.range_constexpr(4):
                        tile[word] = payload[word]
                    nvvm.mbarrier_arrive(sched.mb_scheduler.subview(state.idx))
                else:
                    for cta_rank in cutlass.range_constexpr(CGA_SIZE):
                        for word in cutlass.range_constexpr(4):
                            cute.arch.store_async_dsmem(tile_ptr + word, payload[word], mbar_ptr, cta_rank)
            else:
                for cta_rank in cutlass.range_constexpr(CGA_SIZE):
                    if cutlass.const_expr(cta_rank == 0):
                        arrive_expect_tx(sched.mb_scheduler.subview(state.idx), 16)
                    else:
                        peer_mb = nvvm.mapa(sched.mb_scheduler.subview(state.idx), cutlass.Int32(cta_rank))
                        # Local copy of tile_dsl/scheduler.py's leader arm: it only has to be program-ordered before the
                        # multicast try_cancel issued below by the SAME thread, and a complete-tx that lands before the
                        # arm leaves the tx-count transiently negative, which the mbarrier permits.  A cluster-scope
                        # release here is a GPU-scope drain (MEMBAR.ALL.GPU + ERRBAR + CGAERRBAR) per tile; CTA scope is not.
                        nvvm.mbarrier_arrive_expect_tx(peer_mb, 16, scope=nvvm.MemScope.CTA)
                nvvm.clusterlaunchcontrol_try_cancel(
                    sched.tile_id_smem.subview(state.idx * cutlass.Int32(SCHED_PAYLOAD_WORDS)),
                    sched.mb_scheduler.subview(state.idx),
                    multicast=1,
                )
        if cutlass.const_expr(not CFG.THD_VARLEN):
            nvvm.fence_proxy("async.shared", space="cta")
        nvvm.bar_warp_sync(cute.arch.FULL_MASK)

        wait(sched.mb_scheduler.subview(state.idx), state.phase)
        payload_base = state.idx * cutlass.Int32(SCHED_PAYLOAD_WORDS)
        nxt_q, nxt_hb, nxt_v = read_clc_payload(sched, payload_base)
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
            CFG.QH_PER_KH,
            seqlen_kv,
        )
        is_valid = nxt_v & cutlass.Int32(1)
        if cutlass.const_expr(_PREDECODE_THD_LENGTHS):
            eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
            if cutlass.const_expr(CFG.BOTTOM_RIGHT):
                eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch)
            else:
                eff_seqlen_q = seqlen_q
            if cutlass.const_expr(_PREDECODE_THD_SWA_SEGMENTS):
                swa_segments = _swa_segment_bounds(q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair)

        if nvvm.elect_sync():
            sched.tile_id_smem.subview(payload_base + cutlass.Int32(4)).store(q_super_idx)
            sched.tile_id_smem.subview(payload_base + cutlass.Int32(5)).store(head_idx)
            sched.tile_id_smem.subview(payload_base + cutlass.Int32(6)).store(batch_idx)
            sched.tile_id_smem.subview(payload_base + cutlass.Int32(7)).store(is_valid)
            if cutlass.const_expr(SPLIT_KV > 1):
                sched.tile_id_smem.subview(payload_base + cutlass.Int32(8)).store(split_idx)
            if cutlass.const_expr(_PREDECODE_THD_LENGTHS):
                sched.tile_id_smem.subview(payload_base + cutlass.Int32(9)).store(eff_seqlen_kv)
                if cutlass.const_expr(CFG.BOTTOM_RIGHT):
                    sched.tile_id_smem.subview(payload_base + cutlass.Int32(10)).store(eff_seqlen_q)
                if cutlass.const_expr(_PREDECODE_THD_SWA_SEGMENTS):
                    for i in cutlass.range_constexpr(5):
                        sched.tile_id_smem.subview(payload_base + cutlass.Int32(11 + i)).store(swa_segments[i])
            nvvm.mbarrier_arrive(sched.mb_decoded.subview(state.idx))

        state = advance(state, sched_stages)


@dataclass(frozen=True)
class KernelTmemLayout:
    """Column offsets for the cross-inplace 2-sub-tile FP8 pipeline.

    P0 aliases the tail of S1 and P1 aliases the tail of S0.  Statistics use
    independent SMEM because the lookahead BMM1 overwrites the next S slot
    before correction consumes the previous iteration's alpha.
    """

    # Blackwell SM10.0 512-col TMEM cap.
    TOTAL_COLS: int = 512

    S0_OFF: int = 0
    S1_OFF: int = 128

    O0_OFF: int = 256
    O1_OFF: int = 384

    # P (FP8 4:1 packed, 32 cols each) rotates onto the peer S tail.
    P0_OFF: int = 224
    P1_OFF: int = 96

    # SM100: stats ride the head of sub-tile qs's S_acc slot (col 0 / 128); FP8
    # P is 4:1-packed at the tails (96 / 224), so the heads are free after S is
    # read.  stats_off = STATS_OFF + qs*STATS_STRIDE.
    STATS_OFF: int = 0
    STATS_STRIDE: int = 128


LAYOUT = KernelTmemLayout()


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
    descale_q_t: cute.Tensor,
    descale_k_t: cute.Tensor,
    descale_v_t: cute.Tensor,
    scale_o_t: Optional[cute.Tensor],
    amax_o_tensor: cute.Tensor,
    seq_q_lens_addr: cutlass.Int64 = 0,
    o_partial_f32: Optional[cute.Tensor] = None,
    k_rank4: cutlass.Constexpr[bool] = False,
    thd_origins: Optional[cute.Tensor] = None,
    block_table_tensor: Optional[cute.Tensor] = None,
    block_table_v_tensor: Optional[cute.Tensor] = None,
    descale_s_t: Optional[cute.Tensor] = None,
    scale_s_t: Optional[cute.Tensor] = None,
) -> None:

    if cutlass.const_expr(CFG.SPLIT_KV > 1):
        _initialize_split_amax(amax_o_tensor)
    if cutlass.const_expr(thd_origins is not None):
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
    sStats_raw = cutlass.Array(
        cutlass.Float32,
        CFG.TILES_Q * 2 * CFG.TILE_M,
        alignment=128,
        space=cutlass.AddressSpace.smem,
    )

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
        tma_loads_per_tile=TMA_QK_ITERS if k_rank4 else 1,
        tma_granu_elems=TMA_QK_GRANU_ELEMS,
        tma_subtile_stride_elems=(CFG.TILE_N // CFG.CTA_MMA) * TMA_QK_GRANU_ELEMS,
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
    )

    bars = make_classic_bars(CFG)
    score_bars = _make_score_ownership_bars()

    tmem_ptr_i32 = cutlass.Array(cutlass.Int32, 1, alignment=16, space=cutlass.AddressSpace.smem)

    # Four-word try_cancel payload followed by the predecoded tile coordinates.
    sched = _PredecodedSched(
        **{
            "mb_scheduler": cutlass.Array(cutlass.Int64, CFG.SCHEDULER_STAGES, alignment=16, space=cutlass.AddressSpace.smem),
            "mb_read_tile_id": cutlass.Array(cutlass.Int64, CFG.SCHEDULER_STAGES, alignment=16, space=cutlass.AddressSpace.smem),
            "mb_decoded": cutlass.Array(cutlass.Int64, CFG.SCHEDULER_STAGES, alignment=16, space=cutlass.AddressSpace.smem),
            "tile_id_smem": cutlass.Array(cutlass.Int32, CFG.SCHEDULER_STAGES * SCHED_PAYLOAD_WORDS, alignment=16, space=cutlass.AddressSpace.smem),
            "initial_decoded_smem": cutlass.Array(cutlass.Int32, INITIAL_DECODED_WORDS, alignment=16, space=cutlass.AddressSpace.smem),
            "bidx_init": bidx,
            "bidy_init": bidy,
            "bidz_init": bidz,
        }
    )

    # CGA-aware mbar init counts; at CTA_MMA=1 collapse to cga1 baselines.
    READ_TILE_ARRIVERS_TOTAL = ((CFG.SOFTMAX_WARPGROUPS * CFG.SOFTMAX_WG_WARPS) + CFG.CORRECTION_WARPS + 1 + 1) * CGA_SIZE + (CFG.CGA_M // CFG.CTA_MMA)

    cta_id_x = cute.arch.block_idx_in_cluster() if cutlass.const_expr(CFG.CTA_MMA == 2) else cutlass.Int32(0)
    cta_in_pair = (cta_id_x & cutlass.Int32(1)) if cutlass.const_expr(CFG.CTA_MMA == 2) else cutlass.Int32(0)

    if warp_idx == 0:
        initial_q, initial_head, initial_batch, initial_split = _decode_initial_split(
            bidx,
            bidy,
            bidz,
            cta_in_pair,
            n_q_supers,
            n_qh,
            n_batch,
            seq_kv_lens_tensor,
            CFG.QH_PER_KH,
            seqlen_kv,
        )
        if nvvm.elect_sync():
            # range_constexpr → Python-int loop var (required for the
            # mb_bmm2_ready tuple-init lookup).  Bounds are small —
            # unroll is free.
            for qs in cutlass.range_constexpr(CFG.TILES_Q):
                bars.mb_q_full[qs].init()
                bars.mb_q_empty[qs].init()
                bars.mb_bmm1_done[qs].init()
                bars.mb_bmm2_done[qs].init()
                score_bars.mb_s_empty[qs].init()
                score_bars.mb_s_consumed[qs].init()
                bars.mb_stat_full[qs].init()
                bars.mb_stat_empty[qs].init()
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
                nvvm.mbarrier_init(sched.mb_decoded.subview(s), CFG.ONE_LANE)
            bars.mb_tmem_dealloc.init()
            bars.mb_empty_mainloop.init()
            sched.initial_decoded_smem.subview(0).store(initial_q)
            sched.initial_decoded_smem.subview(1).store(initial_head)
            sched.initial_decoded_smem.subview(2).store(initial_batch)
            if cutlass.const_expr(SPLIT_KV > 1):
                sched.initial_decoded_smem.subview(3).store(initial_split)
            if cutlass.const_expr(_PREDECODE_THD_LENGTHS):
                initial_eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, initial_batch, seqlen_kv)
                sched.initial_decoded_smem.subview(4).store(initial_eff_seqlen_kv)
                if cutlass.const_expr(CFG.BOTTOM_RIGHT):
                    initial_eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, initial_batch, seqlen_q, n_batch)
                    sched.initial_decoded_smem.subview(5).store(initial_eff_seqlen_q)
                else:
                    initial_eff_seqlen_q = seqlen_q
                if cutlass.const_expr(_PREDECODE_THD_SWA_SEGMENTS):
                    initial_swa_segments = _swa_segment_bounds(
                        initial_q,
                        initial_eff_seqlen_q,
                        initial_eff_seqlen_kv,
                        cta_in_pair,
                    )
                    for i in cutlass.range_constexpr(5):
                        sched.initial_decoded_smem.subview(6 + i).store(initial_swa_segments[i])

    nvvm.fence_mbarrier_init()
    nvvm.barrier_cta_sync()

    # P4 cluster fence — gates cga2 cross-CTA arrives on peer init.
    if cutlass.const_expr(CFG.CTA_MMA == 2):
        cga_arrive()
        cga_wait()

    # const_expr wrap — without it the DSL stages if/else and post-branch reads NameError.
    leader_cta_id = (cta_id_x & cutlass.Int32(~1 & 0xFFFFFFFF)) if cutlass.const_expr(CFG.CTA_MMA == 2) else cutlass.Int32(0)
    mcast_mask = (cutlass.Int32(3) << leader_cta_id) if cutlass.const_expr(CFG.CTA_MMA == 2) else cutlass.Int32(0)
    # tma_mcast_mask = 1 << cta_rank — cta_group::2 routing strips bit-24 onto leader.
    tma_mcast_mask = (cutlass.Int16(1) << cta_in_pair) if cutlass.const_expr(CFG.CTA_MMA == 2) else cutlass.Int16(0)
    is_leader = cta_in_pair == cutlass.Int32(0)

    # E4M3 THD's metadata pressure benefits from keeping each scale pair local
    # to its consumer. Other specializations retain the pre-dispatch schedule.
    if cutlass.const_expr(not _ROLE_LOCAL_E4_SCALES):
        _pre_dsc_q = cutlass.Float32(cutlass.make_array_view(descale_q_t)[0])
        _pre_dsc_k = cutlass.Float32(cutlass.make_array_view(descale_k_t)[0])
        _pre_dsc_v = cutlass.Float32(cutlass.make_array_view(descale_v_t)[0]) * _s_gain(scale_s_t, descale_s_t)
        _pre_scl_o = _scale_or_one(scale_o_t)
        scale_softmax_log2 = cute.math.abs(scale_softmax_log2 * _pre_dsc_q * _pre_dsc_k)
        o_scale_fused = o_scale_fused * _pre_dsc_v * _pre_scl_o

    softmax_first_end = CFG.CORR_WARP_BASE if cutlass.const_expr(MERGE_SOFTMAX_WGS) else CFG.SOFTMAX_WG0_BASE + CFG.SOFTMAX_WG_WARPS
    # Service roles form one warpgroup and must release at one common
    # instruction before branching into MMA, load, store and scheduler.
    if warp_idx >= CFG.MMA_WARP_ID:
        nvvm.setmaxregister(CFG.OTHER_REGS, nvvm.SetMaxRegisterAction.DECREASE)

    if warp_idx >= CFG.SOFTMAX_WG0_BASE and warp_idx < softmax_first_end:
        nvvm.setmaxregister(CFG.SOFTMAX_REGS, nvvm.SetMaxRegisterAction.INCREASE)
        if cutlass.const_expr(_ROLE_LOCAL_E4_SCALES):
            _wg0_dsc_q = cutlass.Float32(cutlass.make_array_view(descale_q_t)[0])
            _wg0_dsc_k = cutlass.Float32(cutlass.make_array_view(descale_k_t)[0])
            scale_log2 = cute.math.abs(scale_softmax_log2 * _wg0_dsc_q * _wg0_dsc_k)
        else:
            scale_log2 = scale_softmax_log2
        if cutlass.const_expr(MERGE_SOFTMAX_WGS):
            sub_tile_id = (warp_idx - cutlass.Int32(CFG.SOFTMAX_WG0_BASE)) // cutlass.Int32(CFG.SOFTMAX_WG_WARPS)
        else:
            sub_tile_id = 0
        _softmax_warp_group(
            sub_tile_id=sub_tile_id,
            seqlen_q=seqlen_q,
            seqlen_kv=seqlen_kv,
            scale_log2=scale_log2,
            tmem_ptr_i32=tmem_ptr_i32,
            sQ=sQ,
            sinks_tensor=sinks_tensor,
            sStats_raw=sStats_raw,
            bars=bars,
            score_bars=score_bars,
            sched=sched,
            seq_kv_lens_tensor=seq_kv_lens_tensor,
            seq_q_lens_addr=seq_q_lens_addr,
            n_q_supers=n_q_supers,
            n_qh=n_qh,
            n_batch=n_batch,
            leader_cta_id=leader_cta_id,
            cta_in_pair=cta_in_pair,
        )

    elif warp_idx >= CFG.SOFTMAX_WG1_BASE and warp_idx < CFG.CORR_WARP_BASE:
        nvvm.setmaxregister(CFG.SOFTMAX_REGS, nvvm.SetMaxRegisterAction.INCREASE)
        if cutlass.const_expr(_ROLE_LOCAL_E4_SCALES):
            _wg1_dsc_q = cutlass.Float32(cutlass.make_array_view(descale_q_t)[0])
            _wg1_dsc_k = cutlass.Float32(cutlass.make_array_view(descale_k_t)[0])
            scale_log2 = cute.math.abs(scale_softmax_log2 * _wg1_dsc_q * _wg1_dsc_k)
        else:
            scale_log2 = scale_softmax_log2
        _softmax_warp_group(
            sub_tile_id=1,
            seqlen_q=seqlen_q,
            seqlen_kv=seqlen_kv,
            scale_log2=scale_log2,
            tmem_ptr_i32=tmem_ptr_i32,
            sQ=sQ,
            sinks_tensor=sinks_tensor,
            sStats_raw=sStats_raw,
            bars=bars,
            score_bars=score_bars,
            sched=sched,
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
        if cutlass.const_expr(_ROLE_LOCAL_E4_SCALES):
            _corr_dsc_v = cutlass.Float32(cutlass.make_array_view(descale_v_t)[0]) * _s_gain(scale_s_t, descale_s_t)
            _corr_scl_o = _scale_or_one(scale_o_t)
            o_scale_corr = o_scale_fused * _corr_dsc_v * _corr_scl_o
        else:
            o_scale_corr = o_scale_fused
        _correction_warp_group(
            seqlen_q=seqlen_q,
            seqlen_kv=seqlen_kv,
            sO=sO,
            sStats_raw=sStats_raw,
            tmem_ptr_i32=tmem_ptr_i32,
            tidx=tidx,
            bars=bars,
            score_bars=score_bars,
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
            o_scale_fused=o_scale_corr,
            amax_o_tensor=amax_o_tensor,
            o_partial_f32=o_partial_f32,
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
                    tmem_ptr_i32=tmem_ptr_i32,
                    bars=bars,
                    score_bars=score_bars,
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
                score_bars=score_bars,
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
            block_table_tensor=block_table_tensor,
            block_table_v_tensor=block_table_v_tensor,
            k_rank4=k_rank4,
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
        # try_cancel.multicast::cluster::all — only CGA's (0,0,0) CTA issues.
        is_cga_first_cta = cta_id_x == cutlass.Int32(0)
        _scheduler_warp_loop_predecode(
            sched,
            CFG.SCHEDULER_STAGES,
            is_cga_first_cta,
            cta_in_pair,
            n_q_supers,
            n_qh,
            n_batch,
            seq_kv_lens_tensor,
            seqlen_q,
            seqlen_kv,
        )


_kernel.set_name_prefix("cudnn")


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
    row_off,
    d_coord,
    mbar,
    tma_mcast_mask,
    box_rows: cutlass.Constexpr[int],
    n_boxes: cutlass.Constexpr[int],
    granu_elems: cutlass.Constexpr[int],
):
    """Issue one paged K or V tile as ``n_boxes`` row boxes through the block table.

    Box ``j`` covers sequence rows ``[kv_tile*TILE_N + row_off + j*box_rows, +box_rows)``
    and lands at that row offset in SMEM (``shifted`` keeps the D-subtile
    iteration of ``tma_load_tile`` intact; 128 B swizzle repeats every 8 rows
    and box_rows is a multiple of 8, so stacked boxes equal one tall box).  A
    box whose page slot is at or past this batch's live page count, or before
    ``first_page_b`` (wholly before the window), gets page ``-1``: TMA-OOB,
    zero-filled, bytes still credited to ``mbar``.  The block
    table read itself is clamped into the live range so it never leaves the
    row, whatever the caller left in the padding slots.  Same body as the f16
    kernel's (a @cute.jit helper, per python/cudnn/AGENTS.md "CuTeDSL kernel
    bodies"); only ``granu_elems`` differs by BPE and rides in as a parameter.
    """
    bt = cutlass.make_array_view(block_table_tensor)
    last_live = cute.math.max(n_pages_b - cutlass.Int32(1), cutlass.Int32(0))
    if cutlass.const_expr(n_boxes > 1):
        # Match the half loader: one coalesced page-table read supplies all
        # row boxes. Extra lanes repeat the last box, retaining the live clamp.
        lane_box = cute.math.min((cute.arch.thread_idx()[0] % cutlass.Int32(32)), cutlass.Int32(n_boxes - 1))
        lane_row = kv_tile * cutlass.Int32(CFG.TILE_N) + row_off + lane_box * cutlass.Int32(box_rows)
        lane_slot = lane_row // cutlass.Int32(PAGE_SIZE)
        lane_page = cutlass.Int32(bt[batch_idx, cute.math.min(lane_slot, last_live)])
    for j in cutlass.range_constexpr(n_boxes):
        g = kv_tile * cutlass.Int32(CFG.TILE_N) + row_off + cutlass.Int32(j * box_rows)
        slot = g // cutlass.Int32(PAGE_SIZE)
        row_in_page = g % cutlass.Int32(PAGE_SIZE)
        if cutlass.const_expr(n_boxes > 1):
            page_live = cute.arch.shuffle_sync(lane_page, j)
        else:
            page_live = cutlass.Int32(bt[batch_idx, cute.math.min(slot, last_live)])
        in_range = (slot >= first_page_b) & (slot < n_pages_b)
        page = cutlass.Int32(arith.select(in_range.ir_value(), page_live.ir_value(), cutlass.Int32(-1).ir_value()))
        tma_load_tile(
            smem_tile.shifted(j * box_rows * granu_elems),
            tma(d_coord, kv_head_idx, row_in_page, page),
            mbar,
            cta_group=CFG.CTA_MMA,
            mcast_mask=tma_mcast_mask,
        )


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
    k_rank4: cutlass.Constexpr[bool],
    thd_origins: Optional[cute.Tensor] = None,
    block_table_tensor: Optional[cute.Tensor] = None,
    block_table_v_tensor: Optional[cute.Tensor] = None,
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
        tma_k = lambda d, r, c, h, b: tma_slice_runtime_desc(origin_map_ptr(o_desc_words, 2, n_batch, b), d, r, c, h, cutlass.Int32(0))  # noqa: E731
        tma_v = lambda d, h, r, b: origin_tma_slice(o_desc_words, 3, n_batch, b, d, h, r)  # noqa: E731
    else:
        tma_q = GmemTileTma(tma_q_desc)
        if cutlass.const_expr(CFG.THD_VARLEN):
            _k_rt_ptr = (o_desc_words.iterator.raw_ptr() + (n_batch + cutlass.Int32(1)) * cutlass.Int32(_TENSOR_MAP_QWORDS)).tospace(
                cutlass.AddressSpace.generic
            )
            _v_rt_ptr = (o_desc_words.iterator.raw_ptr() + (n_batch + cutlass.Int32(2)) * cutlass.Int32(_TENSOR_MAP_QWORDS)).tospace(
                cutlass.AddressSpace.generic
            )
            tma_tensormap_acquire(_k_rt_ptr)
            tma_tensormap_acquire(_v_rt_ptr)
            tma_k = lambda *coords: tma_slice_runtime_desc(_k_rt_ptr, *coords)  # noqa: E731
            tma_v = lambda *coords: tma_slice_runtime_desc(_v_rt_ptr, *coords)  # noqa: E731
        else:
            tma_k = GmemTileTma(tma_k_desc)
            tma_v = GmemTileTma(tma_v_desc)
    kv_l2_hint = nvvm.inline_ptx(
        "createpolicy.fractional.L2::evict_last.b64 {$w0}, 1.0;",
        write_only_types=[cutlass.Int64],
    )

    q_super_idx = cute.arch.make_warp_uniform(sched.initial_decoded_smem.subview(0).load())
    head_idx = cute.arch.make_warp_uniform(sched.initial_decoded_smem.subview(1).load())
    batch_idx = cute.arch.make_warp_uniform(sched.initial_decoded_smem.subview(2).load())
    split_idx = cutlass.Int32(0)
    if cutlass.const_expr(SPLIT_KV > 1):
        split_idx = cute.arch.make_warp_uniform(sched.initial_decoded_smem.subview(3).load())
    # GQA: K/V are indexed by kv-head, not Q-head.  Under PackGQA the decoded
    # head_idx is the PACKED head (Q head base = head_idx * G) and q_row_base is
    # in TOKEN units.
    q_head_idx = head_idx * cutlass.Int32(HEADS_PER_TILE)
    kv_head_idx = cute.arch.make_warp_uniform(head_idx if cutlass.const_expr(CFG.PACK_GQA) else head_idx // qh_per_kh)
    q_row_base = cute.arch.make_warp_uniform(q_super_idx * cutlass.Int32(CFG.TILES_Q * TOKENS_PER_TILE))
    q_seq_off, kv_seq_off, tma_batch = _thd_tma_offsets(seq_kv_lens_tensor, batch_idx, n_batch)
    if cutlass.const_expr(thd_origins is not None):
        # Sequence-local maps use rows relative to this sequence.
        q_seq_off, kv_seq_off, tma_batch = cutlass.Int32(0), cutlass.Int32(0), batch_idx

    if cutlass.const_expr(CFG.MASK_FLAGS == 0 and SPLIT_KV == 1):
        kv_left = cutlass.Int32(0)
        kv_right = seqlen_kv // cutlass.Int32(CFG.TILE_N)
    elif cutlass.const_expr(CFG.MASK_FLAGS == 0):
        kv_left, kv_right = _nomask_range_split(seqlen_kv, split_idx)
    else:
        eff_seqlen_q, eff_seqlen_kv = _load_effective_lengths(
            True, sched, cutlass.Int32(0), batch_idx, seq_kv_lens_tensor, seqlen_q, seqlen_kv, n_batch, seq_q_lens_addr
        )
        bounds_init = _bounds_for_tile_split(q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx, split_idx, CFG.QH_PER_KH)
        kv_left = bounds_init.left
        kv_right = bounds_init.right

    is_valid_tile = cutlass.Int32(1)
    sched_state = PipelineState.start()

    # The DSL TMA descriptor coord is in ELEMENTS, not bytes (C++ uses UINT8 desc).
    K_ROW_OFFSET_PEER = cta_in_pair * cutlass.Int32(CFG.TILE_N // CFG.CTA_MMA)
    V_COL_OFFSET_PEER = cta_in_pair * cutlass.Int32(CFG.TILE_O // CFG.CTA_MMA)

    while is_valid_tile > cutlass.Int32(0):
        if cutlass.const_expr(thd_origins is not None):
            for kind in cutlass.range_constexpr(1, 4):
                tma_tensormap_acquire(origin_map_ptr(o_desc_words, kind, n_batch, batch_idx))
        if cutlass.const_expr(PAGED_KV):
            live_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
            n_pages_b = _div_up(live_kv, PAGE_SIZE)
            live_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
            first_page_b = swa_first_page(live_q, live_kv, CFG.WINDOW_LEFT, CFG.MASK_FLAGS, PAGE_SIZE, bool(CFG.BOTTOM_RIGHT))
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE)

        if cutlass.const_expr(MAY_BE_EMPTY) and (kv_right <= kv_left):
            pass
        else:
            # Prologue interleave: Q[0] → K[first] → Q[1] → V[first] → mainloop.
            kv_row_base = kv_left * CFG.TILE_N

            _wait_mbarrier(bars.mb_q_empty[0], q_empty_phase)
            if cutlass.const_expr(CFG.CTA_MMA == 2):
                bars.mb_q_full[0].arrive(n_bytes=qTmaTransactionBytes, pred=is_leader & nvvm.elect_sync())
            else:
                bars.mb_q_full[0].arrive(n_bytes=qTmaTransactionBytes, pred=nvvm.elect_sync())
            tma_load_tile(
                sQ[0],
                tma_q(cutlass.Int32(0), q_head_idx, q_row_base + cutlass.Int32(0 * TOKENS_PER_TILE) + q_seq_off, tma_batch),
                bars.mb_q_full[0].smem_ptr,
                cta_group=CFG.CTA_MMA,
                mcast_mask=tma_mcast_mask,
            )

            _wait_mbarrier(bars.mb_k_empty[kv_state.idx], kv_state.phase)
            if cutlass.const_expr(CFG.CTA_MMA == 2):
                bars.mb_k_full[kv_state.idx].arrive(n_bytes=kTmaTransactionBytes, pred=is_leader & nvvm.elect_sync())
            else:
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
                    kv_left,
                    K_ROW_OFFSET_PEER,
                    cutlass.Int32(0),
                    bars.mb_k_full[kv_state.idx].smem_ptr,
                    tma_mcast_mask,
                    K_BOX_ROWS,
                    _K_TILE_ROWS // K_BOX_ROWS,
                    TMA_QK_GRANU_ELEMS,
                )
            else:
                tma_load_tile(
                    sK[kv_state.idx],
                    # THD: prologue K load MUST apply the per-sequence kv offset
                    # (kv_seq_off) + packed batch coord (tma_batch), like the mainloop
                    # K load + the V loads.  The old `+ K_ROW_OFFSET_PEER, batch_idx`
                    # is byte-identical for dense but reads the wrong packed location
                    # for THD batch>=1 (see the f16 kernel's prologue K-load fix).
                    tma_k(
                        *(
                            (cutlass.Int32(0), kv_head_idx, kv_row_base + K_ROW_OFFSET_PEER + kv_seq_off, tma_batch)
                            if cutlass.const_expr(k_rank4)
                            else (cutlass.Int32(0), kv_row_base + K_ROW_OFFSET_PEER + kv_seq_off, cutlass.Int32(0), kv_head_idx, tma_batch)
                        )
                    ),
                    bars.mb_k_full[kv_state.idx].smem_ptr,
                    cta_group=CFG.CTA_MMA,
                    mcast_mask=tma_mcast_mask,
                    acquire=False,
                    l2_cache_hint=kv_l2_hint,
                )

            _wait_mbarrier(bars.mb_q_empty[1], q_empty_phase)
            if cutlass.const_expr(CFG.CTA_MMA == 2):
                bars.mb_q_full[1].arrive(n_bytes=qTmaTransactionBytes, pred=is_leader & nvvm.elect_sync())
            else:
                bars.mb_q_full[1].arrive(n_bytes=qTmaTransactionBytes, pred=nvvm.elect_sync())
            tma_load_tile(
                sQ[1],
                tma_q(cutlass.Int32(0), q_head_idx, q_row_base + cutlass.Int32(1 * TOKENS_PER_TILE) + q_seq_off, tma_batch),
                bars.mb_q_full[1].smem_ptr,
                cta_group=CFG.CTA_MMA,
                mcast_mask=tma_mcast_mask,
            )
            q_empty_phase = q_empty_phase ^ 1

            _wait_mbarrier(bars.mb_v_empty[kv_state.idx], kv_state.phase)
            if cutlass.const_expr(CFG.CTA_MMA == 2):
                bars.mb_v_full[kv_state.idx].arrive(n_bytes=vTmaTransactionBytes, pred=is_leader & nvvm.elect_sync())
            else:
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
                    kv_left,
                    cutlass.Int32(0),
                    V_COL_OFFSET_PEER,
                    bars.mb_v_full[kv_state.idx].smem_ptr,
                    tma_mcast_mask,
                    V_BOX_ROWS,
                    CFG.TILE_N // V_BOX_ROWS,
                    TMA_VO_GRANU_ELEMS,
                )
            else:
                tma_load_tile(
                    sV[kv_state.idx],
                    tma_v(V_COL_OFFSET_PEER, kv_head_idx, kv_row_base + kv_seq_off, tma_batch),
                    bars.mb_v_full[kv_state.idx].smem_ptr,
                    cta_group=CFG.CTA_MMA,
                    mcast_mask=tma_mcast_mask,
                    acquire=False,
                    l2_cache_hint=kv_l2_hint,
                )
            kv_state = advance(kv_state, CFG.STAGES_KV)

            for kv_loop in cutlass.range(kv_left + cutlass.Int32(1), kv_right, 1, unroll=3):
                kv_row_base = kv_loop * CFG.TILE_N

                _wait_mbarrier(bars.mb_k_empty[kv_state.idx], kv_state.phase)
                if cutlass.const_expr(CFG.CTA_MMA == 2):
                    bars.mb_k_full[kv_state.idx].arrive(n_bytes=kTmaTransactionBytes, pred=is_leader & nvvm.elect_sync())
                else:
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
                        K_ROW_OFFSET_PEER,
                        cutlass.Int32(0),
                        bars.mb_k_full[kv_state.idx].smem_ptr,
                        tma_mcast_mask,
                        K_BOX_ROWS,
                        _K_TILE_ROWS // K_BOX_ROWS,
                        TMA_QK_GRANU_ELEMS,
                    )
                else:
                    tma_load_tile(
                        sK[kv_state.idx],
                        tma_k(
                            *(
                                (cutlass.Int32(0), kv_head_idx, kv_row_base + K_ROW_OFFSET_PEER + kv_seq_off, tma_batch)
                                if cutlass.const_expr(k_rank4)
                                else (cutlass.Int32(0), kv_row_base + K_ROW_OFFSET_PEER + kv_seq_off, cutlass.Int32(0), kv_head_idx, tma_batch)
                            )
                        ),
                        bars.mb_k_full[kv_state.idx].smem_ptr,
                        cta_group=CFG.CTA_MMA,
                        mcast_mask=tma_mcast_mask,
                        acquire=False,
                        l2_cache_hint=kv_l2_hint,
                    )

                _wait_mbarrier(bars.mb_v_empty[kv_state.idx], kv_state.phase)
                if cutlass.const_expr(CFG.CTA_MMA == 2):
                    bars.mb_v_full[kv_state.idx].arrive(n_bytes=vTmaTransactionBytes, pred=is_leader & nvvm.elect_sync())
                else:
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
                        cutlass.Int32(0),
                        V_COL_OFFSET_PEER,
                        bars.mb_v_full[kv_state.idx].smem_ptr,
                        tma_mcast_mask,
                        V_BOX_ROWS,
                        CFG.TILE_N // V_BOX_ROWS,
                        TMA_VO_GRANU_ELEMS,
                    )
                else:
                    tma_load_tile(
                        sV[kv_state.idx],
                        tma_v(V_COL_OFFSET_PEER, kv_head_idx, kv_row_base + kv_seq_off, tma_batch),
                        bars.mb_v_full[kv_state.idx].smem_ptr,
                        cta_group=CFG.CTA_MMA,
                        mcast_mask=tma_mcast_mask,
                        acquire=False,
                        l2_cache_hint=kv_l2_hint,
                    )

                kv_state = advance(kv_state, CFG.STAGES_KV)

        nvvm.bar_warp_sync(cute.arch.FULL_MASK)

        wait(sched.mb_decoded.subview(sched_state.idx), sched_state.phase)
        decoded_base = sched_state.idx * cutlass.Int32(SCHED_PAYLOAD_WORDS) + cutlass.Int32(4)
        q_super_idx = cute.arch.make_warp_uniform(_read_predecoded_word(sched, decoded_base))
        head_idx = cute.arch.make_warp_uniform(_read_predecoded_word(sched, decoded_base + cutlass.Int32(1)))
        batch_idx = cute.arch.make_warp_uniform(_read_predecoded_word(sched, decoded_base + cutlass.Int32(2)))
        is_valid_tile = cute.arch.make_warp_uniform(_read_predecoded_word(sched, decoded_base + cutlass.Int32(3)))
        if cutlass.const_expr(SPLIT_KV > 1):
            split_idx = cute.arch.make_warp_uniform(_read_predecoded_word(sched, decoded_base + cutlass.Int32(4)))
        q_head_idx = head_idx * cutlass.Int32(HEADS_PER_TILE)
        kv_head_idx = cute.arch.make_warp_uniform(head_idx if cutlass.const_expr(CFG.PACK_GQA) else head_idx // qh_per_kh)
        # q_row_base after decode drives ptxas R2UR (keeps nxt_q live before back-edge).
        q_row_base = cute.arch.make_warp_uniform(q_super_idx * cutlass.Int32(CFG.TILES_Q * TOKENS_PER_TILE))
        q_seq_off, kv_seq_off, tma_batch = _thd_tma_offsets(seq_kv_lens_tensor, batch_idx, n_batch)
        if cutlass.const_expr(thd_origins is not None):
            # Sequence-local maps use rows relative to this sequence.
            q_seq_off, kv_seq_off, tma_batch = cutlass.Int32(0), cutlass.Int32(0), batch_idx
        sched_state = advance(sched_state, CFG.SCHEDULER_STAGES)
        if cutlass.const_expr(CFG.MASK_FLAGS == 0 and SPLIT_KV > 1):
            kv_left, kv_right = _nomask_range_split(seqlen_kv, split_idx)
        elif cutlass.const_expr(CFG.MASK_FLAGS != 0):
            if cutlass.const_expr(_PREDECODE_THD_SWA_SEGMENTS):
                segment_base = decoded_base + cutlass.Int32(7)
                kv_left = cute.arch.make_warp_uniform(_read_predecoded_word(sched, segment_base))
                kv_right = cute.arch.make_warp_uniform(_read_predecoded_word(sched, segment_base + cutlass.Int32(4)))
            else:
                eff_seqlen_q, eff_seqlen_kv = _load_effective_lengths(
                    False, sched, decoded_base, batch_idx, seq_kv_lens_tensor, seqlen_q, seqlen_kv, n_batch, seq_q_lens_addr
                )
                bounds_next = _bounds_for_tile_split(
                    q_super_idx,
                    eff_seqlen_q,
                    eff_seqlen_kv,
                    cta_in_pair,
                    seq_q_lens_addr,
                    batch_idx,
                    split_idx,
                    CFG.QH_PER_KH,
                )
                kv_left = bounds_next.left
                kv_right = bounds_next.right

    # cga2: drain trailing empty mbar arrives before SMEM teardown.
    if cutlass.const_expr(CFG.CTA_MMA == 2):
        for _qs in cutlass.range_constexpr(CFG.TILES_Q):
            _wait_mbarrier(bars.mb_q_empty[_qs], q_empty_phase)
        q_empty_phase = q_empty_phase ^ cutlass.Int32(1)
        for _ks in cutlass.range_constexpr(CFG.STAGES_KV):
            _wait_mbarrier(bars.mb_k_empty[kv_state.idx], kv_state.phase)
            _wait_mbarrier(bars.mb_v_empty[kv_state.idx], kv_state.phase)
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
):
    """Persistent O-store warp; tiles claimed via scheduler's try_cancel.async."""
    o_full_phase = cutlass.Int32(0)

    tma_o = GmemTileTma(tma_o_desc)

    q_super_idx = sched.initial_decoded_smem.subview(0).load()
    head_idx = sched.initial_decoded_smem.subview(1).load()
    batch_idx = sched.initial_decoded_smem.subview(2).load()
    split_idx = cutlass.Int32(0)
    if cutlass.const_expr(SPLIT_KV > 1):
        split_idx = sched.initial_decoded_smem.subview(3).load()
    is_valid_tile = cutlass.Int32(1)
    sched_state = PipelineState.start()

    while is_valid_tile > cutlass.Int32(0):
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE)

        q_row_base = q_super_idx * cutlass.Int32(CFG.TILES_Q * TOKENS_PER_TILE)
        q_head_idx = head_idx * cutlass.Int32(HEADS_PER_TILE)

        for qs in cutlass.range_constexpr(CFG.TILES_Q):
            _wait_mbarrier(bars.mb_o_full[qs], o_full_phase)

            # fp32 partials wrote the workspace directly, so nothing is staged
            # to copy.  Skip ONLY the store: the arrive and any QO_ALIAS
            # handshake after it must still run or the loader deadlocks.
            if cutlass.const_expr(not _FP32_PARTIALS):
                # THD uses one runtime O descriptor per logical sequence. Its base
                # is the packed cu_q offset and its row extent is the sequence's
                # own Q length, so tail rows are hardware-clipped. Envelope-only
                # dead units decode batch_idx == n_batch and skip the store while
                # preserving the barrier protocol.
                if cutlass.const_expr(CFG.THD_VARLEN):
                    if batch_idx < n_batch:
                        o_desc_ptr = (o_desc_words.iterator.raw_ptr() + batch_idx * cutlass.Int32(_TENSOR_MAP_QWORDS)).tospace(cutlass.AddressSpace.generic)
                        o_slice = tma_slice_runtime_desc(
                            o_desc_ptr,
                            cutlass.Int32(0),
                            q_head_idx,
                            q_row_base + cutlass.Int32(qs * TOKENS_PER_TILE),
                            cutlass.Int32(0),
                        )
                        # All Q slabs of this work item share an immutable O map.
                        tma_store_tile(sO[qs], o_slice, acquire=(qs == 0))
                else:
                    o_batch = _partial_batch(batch_idx, split_idx, n_batch)
                    tma_store_tile(
                        sO[qs],
                        tma_o(cutlass.Int32(0), q_head_idx, q_row_base + cutlass.Int32(qs * TOKENS_PER_TILE), o_batch),
                    )

                tma_store_commit()
                tma_store_wait(0)

            bars.mb_o_empty[qs].arrive()

        o_full_phase = o_full_phase ^ 1

        wait(sched.mb_decoded.subview(sched_state.idx), sched_state.phase)
        decoded_base = sched_state.idx * cutlass.Int32(SCHED_PAYLOAD_WORDS) + cutlass.Int32(4)
        q_super_idx = _read_predecoded_word(sched, decoded_base)
        head_idx = _read_predecoded_word(sched, decoded_base + cutlass.Int32(1))
        batch_idx = _read_predecoded_word(sched, decoded_base + cutlass.Int32(2))
        is_valid_tile = _read_predecoded_word(sched, decoded_base + cutlass.Int32(3))
        if cutlass.const_expr(SPLIT_KV > 1):
            split_idx = _read_predecoded_word(sched, decoded_base + cutlass.Int32(4))
        sched_state = advance(sched_state, CFG.SCHEDULER_STAGES)


# Swizzle byte width → nvvm.Tcgen05SmemSwizzle enum.
_SWZ_ENUM = {128: 2, 64: 4, 32: 6}
SMEM_LAYOUT_Q = _SWZ_ENUM[CFG.Q_SWZ_BYTES]
SMEM_LAYOUT_K = _SWZ_ENUM[CFG.K_SWZ_BYTES]
SMEM_LAYOUT_V = _SWZ_ENUM[CFG.V_SWZ_BYTES]
SMEM_LAYOUT_O = _SWZ_ENUM[CFG.O_SWZ_BYTES]
SMEM_LAYOUT_QKO = SMEM_LAYOUT_Q

# O SMEM Swizzle preset (B, 4, 3): Swz128B=(3,4,3) etc.  Third param is XOR shift, NOT B.
_O_SWZ_B = {128: 3, 64: 2, 32: 1}[CFG.O_SWZ_BYTES]
_O_SMEM_SWIZZLE = cutlass.Swizzle(_O_SWZ_B, 4, 3)
LEADING_BYTE_OFFSET_QK = 0
# SM100/Blackwell FP8: K=32 QMMA path.  Derive from
# CFG.TILE_K_HW_BMM2 (=32) so NUM_KPHASES_PV = TILE_N/32 = 4 k-steps; a hardcoded
# 64 would issue only 2 steps and silently drop half of V's K (cf. rules §16).
_MMA_K_FP8 = CFG.TILE_K_HW_BMM2
STRIDE_BYTE_OFFSET_QK = 8 * CFG.Q_SWZ_BYTES

# leading_byte_offset = 0 when (TILE_O/CTA_MMA)/8 <= 8 else TILE_N*V_SWZ_BYTES.
_CORE_MATRIX_ROWS = 8
_V_PC_COLS = CFG.TILE_O // CFG.CTA_MMA
LEADING_BYTE_OFFSET_PV = 0 if (_V_PC_COLS // _CORE_MATRIX_ROWS) <= 8 else CFG.TILE_N * CFG.V_SWZ_BYTES
STRIDE_BYTE_OFFSET_PV = 8 * CFG.V_SWZ_BYTES

NUM_KPHASES_PV = CFG.TILE_N // _MMA_K_FP8
NUM_KPHASES_PV_PER_CHUNK = NUM_KPHASES_PV // CFG.N_BMM2_CHUNKS


@cute.jit
def _mma_warp_quiet(tmem_ptr_i32, bars):
    """Non-leader CTA's MMA-warp body under cga2: alloc + named-bar arrive +
    tmem_dealloc wait + dealloc.  Peer's TMEM stays allocated because leader
    reads through the cluster crossbar during collective MMA.
    """
    # All-lanes warp-collective ops — NO elect_sync gating.
    tmem_alloc(tmem_ptr_i32, LAYOUT.TOTAL_COLS, CTA_GROUP_KIND)
    # Must match lead MMA's +1 arrive on softmax (id=1) and correction (id=2) bars.
    nvvm.barrier_cta_arrive(1, 32 * (CFG.SOFTMAX_WARPGROUPS * CFG.SOFTMAX_WG_WARPS + 1))
    nvvm.barrier_cta_arrive(2, 32 * (CFG.CORRECTION_WARPS + 1))

    _wait_mbarrier(bars.mb_tmem_dealloc, cutlass.Int32(0))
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
    score_bars,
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
):
    """Unified MMA warp (cga1 / cga2-leader; MASK_NONE/PADDED/CAUSAL/SWA).

    Spill-free in OTHER_REGS (40).  Non-leader cga2 CTA uses _mma_warp_quiet.
    """
    tmem_alloc(tmem_ptr_i32, LAYOUT.TOTAL_COLS, CTA_GROUP_KIND)
    nvvm.barrier_cta_arrive(1, 32 * (CFG.SOFTMAX_WARPGROUPS * CFG.SOFTMAX_WG_WARPS + 1))
    nvvm.barrier_cta_arrive(2, 32 * (CFG.CORRECTION_WARPS + 1))

    tmem_raw = nvvm.make_tmem_ptr(tmem_ptr_i32.load(), cutlass.Int8)

    # SM100/Blackwell FP8: k_dim=0 = K=32 QMMA path (NOT the k_dim=1 K=64
    # fast path, which is silently WRONG on Blackwell — cuda-kernels rules §16).
    idesc_qk = prims.Tcgen05InstrDesc.build(
        c_dtype=cutlass.Float32,
        a_dtype=STORAGE_DTYPE,
        b_dtype=STORAGE_DTYPE,
        n_dim=CFG.TILE_N,
        m_dim=CFG.TILE_M * CFG.CTA_MMA,
        k_dim=0,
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
        k_dim=0,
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

    if cutlass.const_expr(CFG.MASK_FLAGS == 0 and SPLIT_KV == 1):
        kv_left = cutlass.Int32(0)
        kv_right = seqlen_kv // cutlass.Int32(CFG.TILE_N)
    else:
        q_super_idx, _hd, batch_idx, split_idx = _decode_initial_split_mma(
            sched.bidx_init,
            sched.bidy_init,
            sched.bidz_init,
            cta_in_pair,
            n_q_supers,
            n_qh,
            n_batch,
            seq_kv_lens_tensor,
            CFG.QH_PER_KH,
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
    s0_empty_phase = cutlass.Int32(1)
    s1_empty_phase = cutlass.Int32(1)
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
            _wait_mbarrier(bars.mb_empty_mainloop, empty_mainloop_phase)
            empty_mainloop_phase = empty_mainloop_phase ^ cutlass.Int32(1)
            # Keep the stats-read gate in lockstep — correction's epilogue
            # (and its mb_stats_read arrive) runs for empty tiles too.
            _wait_mbarrier(bars.mb_stats_read[0], stats_read_phase)
            _wait_mbarrier(bars.mb_stats_read[1], stats_read_phase)
            elect_p = nvvm.elect_sync()
            bars.mb_bmm2_done[0].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
            bars.mb_bmm2_done[1].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
        else:
            # mb_stats_read[qs] gates each prologue BMM1 on the correction
            # epilogue having READ the previous tile's final stats from the
            # S_acc head this BMM1 is about to overwrite (q_full/k_full don't
            # order that).
            _wait_mbarrier(bars.mb_q_full[0], q_full_phase)
            _wait_mbarrier(bars.mb_k_full[kv_state.idx], kv_state.phase)
            _wait_mbarrier(bars.mb_stats_read[0], stats_read_phase)
            _wait_mbarrier(score_bars.mb_s_empty[0], s0_empty_phase)
            s0_empty_phase = s0_empty_phase ^ cutlass.Int32(1)
            desc_K = sK[kv_state.idx].desc()
            mma_ss(bmm1_desc, desc_Q0, desc_K, (tmem_raw.subview(LAYOUT.S0_OFF)))
            elect_p = nvvm.elect_sync()
            bars.mb_bmm1_done[0].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)

            _wait_mbarrier(bars.mb_q_full[1], q_full_phase)
            _wait_mbarrier(bars.mb_stats_read[1], stats_read_phase)
            _wait_mbarrier(score_bars.mb_s_empty[1], s1_empty_phase)
            s1_empty_phase = s1_empty_phase ^ cutlass.Int32(1)
            mma_ss(bmm1_desc, desc_Q1, desc_K, (tmem_raw.subview(LAYOUT.S1_OFF)))
            elect_p = nvvm.elect_sync()
            bars.mb_bmm1_done[1].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
            bars.mb_k_empty[kv_state.idx].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)

            q_full_phase = q_full_phase ^ 1

            for kv_loop in cutlass.range(kv_left + cutlass.Int32(1), kv_right, 1, unroll=1):
                old_state = kv_state
                kv_state = advance(kv_state, CFG.STAGES_KV)

                # Rotated steady state: S0[i], P0[i-1], S1[i], P1[i-1].
                # P1[i-1] is produced only after softmax0 consumes S0[i], so
                # this lookahead cannot overwrite a live probability tile.
                _wait_mbarrier(bars.mb_k_full[kv_state.idx], kv_state.phase)
                _wait_mbarrier(score_bars.mb_s_empty[0], s0_empty_phase)
                s0_empty_phase = s0_empty_phase ^ cutlass.Int32(1)
                desc_K = sK[kv_state.idx].desc()
                mma_ss(bmm1_desc, desc_Q0, desc_K, (tmem_raw.subview(LAYOUT.S0_OFF)))
                elect_p = nvvm.elect_sync()
                bars.mb_bmm1_done[0].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)

                _wait_mbarrier(bars.mb_v_full[old_state.idx], old_state.phase)
                desc_V = sV[old_state.idx].desc()
                is_not_first_bmm2 = cutlass.Boolean(kv_loop != (kv_left + cutlass.Int32(1)))

                _wait_mbarrier(bars.mb_bmm2_ready[0 * CFG.N_BMM2_CHUNKS + 0], bmm2_ready_phase)
                accum_b2 = is_not_first_bmm2
                for local_k in cutlass.range_constexpr(NUM_KPHASES_PV_PER_CHUNK):
                    mma_ts_step(
                        bmm2_desc,
                        (tmem_raw.subview(LAYOUT.P0_OFF)),
                        desc_V,
                        (tmem_raw.subview(LAYOUT.O0_OFF)),
                        local_k,
                        accum_b2,
                        issue_mma=elect_p if cutlass.const_expr(_REUSE_BMM2_ELECT) else None,
                    )
                    accum_b2 = cutlass.Boolean(True)
                # Chunk 1 folds out at N_BMM2_CHUNKS=1 (full NUM_KPHASES_PV in chunk 0).
                if cutlass.const_expr(CFG.N_BMM2_CHUNKS == 2):
                    _wait_mbarrier(bars.mb_bmm2_ready[0 * CFG.N_BMM2_CHUNKS + 1], bmm2_ready_phase)
                    for local_k in cutlass.range_constexpr(NUM_KPHASES_PV_PER_CHUNK):
                        mma_ts_step(
                            bmm2_desc,
                            (tmem_raw.subview(LAYOUT.P0_OFF)),
                            desc_V,
                            (tmem_raw.subview(LAYOUT.O0_OFF)),
                            NUM_KPHASES_PV_PER_CHUNK + local_k,
                            cutlass.Boolean(True),
                            issue_mma=elect_p if cutlass.const_expr(_REUSE_BMM2_ELECT) else None,
                        )
                bars.mb_bmm2_done[0].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)

                _wait_mbarrier(score_bars.mb_s_empty[1], s1_empty_phase)
                s1_empty_phase = s1_empty_phase ^ cutlass.Int32(1)
                mma_ss(bmm1_desc, desc_Q1, desc_K, (tmem_raw.subview(LAYOUT.S1_OFF)))
                bars.mb_bmm1_done[1].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
                bars.mb_k_empty[kv_state.idx].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)

                if cutlass.const_expr(_DEBUG_MMA_P1_DELAY_US > 0):
                    for _us in cutlass.range(_DEBUG_MMA_P1_DELAY_US, unroll=1):
                        nvvm.inline_ptx("nanosleep.u32 1000;", read_only_args=[])
                _wait_mbarrier(bars.mb_bmm2_ready[1 * CFG.N_BMM2_CHUNKS + 0], bmm2_ready_phase)
                desc_V = sV[old_state.idx].desc()
                accum_b2 = is_not_first_bmm2
                for local_k in cutlass.range_constexpr(NUM_KPHASES_PV_PER_CHUNK):
                    mma_ts_step(
                        bmm2_desc,
                        (tmem_raw.subview(LAYOUT.P1_OFF)),
                        desc_V,
                        (tmem_raw.subview(LAYOUT.O1_OFF)),
                        local_k,
                        accum_b2,
                        issue_mma=elect_p if cutlass.const_expr(_REUSE_BMM2_ELECT) else None,
                    )
                    accum_b2 = cutlass.Boolean(True)
                if cutlass.const_expr(CFG.N_BMM2_CHUNKS == 2):
                    _wait_mbarrier(bars.mb_bmm2_ready[1 * CFG.N_BMM2_CHUNKS + 1], bmm2_ready_phase)
                    for local_k in cutlass.range_constexpr(NUM_KPHASES_PV_PER_CHUNK):
                        mma_ts_step(
                            bmm2_desc,
                            (tmem_raw.subview(LAYOUT.P1_OFF)),
                            desc_V,
                            (tmem_raw.subview(LAYOUT.O1_OFF)),
                            NUM_KPHASES_PV_PER_CHUNK + local_k,
                            cutlass.Boolean(True),
                            issue_mma=elect_p if cutlass.const_expr(_REUSE_BMM2_ELECT) else None,
                        )
                elect_p = nvvm.elect_sync()
                bars.mb_bmm2_done[1].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
                bars.mb_v_empty[old_state.idx].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)

                bmm2_ready_phase = bmm2_ready_phase ^ 1

            # Epilogue BMM2 always runs (n_kv >= 1).
            elect_p = nvvm.elect_sync()
            for qs in cutlass.range_constexpr(CFG.TILES_Q):
                bars.mb_q_empty[qs].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)

            _wait_mbarrier(bars.mb_v_full[kv_state.idx], kv_state.phase)
            desc_V = sV[kv_state.idx].desc()
            is_not_first_bmm2_epi = cutlass.Boolean((kv_right - kv_left) != cutlass.Int32(1))

            _wait_mbarrier(bars.mb_bmm2_ready[0 * CFG.N_BMM2_CHUNKS + 0], bmm2_ready_phase)
            accum_b2 = is_not_first_bmm2_epi
            for local_k in cutlass.range_constexpr(NUM_KPHASES_PV_PER_CHUNK):
                mma_ts_step(
                    bmm2_desc,
                    (tmem_raw.subview(LAYOUT.P0_OFF)),
                    desc_V,
                    (tmem_raw.subview(LAYOUT.O0_OFF)),
                    local_k,
                    accum_b2,
                    issue_mma=elect_p if cutlass.const_expr(_REUSE_BMM2_ELECT) else None,
                )
                accum_b2 = cutlass.Boolean(True)
            if cutlass.const_expr(CFG.N_BMM2_CHUNKS == 2):
                _wait_mbarrier(bars.mb_bmm2_ready[0 * CFG.N_BMM2_CHUNKS + 1], bmm2_ready_phase)
                for local_k in cutlass.range_constexpr(NUM_KPHASES_PV_PER_CHUNK):
                    mma_ts_step(
                        bmm2_desc,
                        (tmem_raw.subview(LAYOUT.P0_OFF)),
                        desc_V,
                        (tmem_raw.subview(LAYOUT.O0_OFF)),
                        NUM_KPHASES_PV_PER_CHUNK + local_k,
                        cutlass.Boolean(True),
                        issue_mma=elect_p if cutlass.const_expr(_REUSE_BMM2_ELECT) else None,
                    )
            elect_p = nvvm.elect_sync()
            bars.mb_bmm2_done[0].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)

            _wait_mbarrier(bars.mb_bmm2_ready[1 * CFG.N_BMM2_CHUNKS + 0], bmm2_ready_phase)
            accum_b2 = is_not_first_bmm2_epi
            for local_k in cutlass.range_constexpr(NUM_KPHASES_PV_PER_CHUNK):
                mma_ts_step(
                    bmm2_desc,
                    (tmem_raw.subview(LAYOUT.P1_OFF)),
                    desc_V,
                    (tmem_raw.subview(LAYOUT.O1_OFF)),
                    local_k,
                    accum_b2,
                    issue_mma=elect_p if cutlass.const_expr(_REUSE_BMM2_ELECT) else None,
                )
                accum_b2 = cutlass.Boolean(True)
            if cutlass.const_expr(CFG.N_BMM2_CHUNKS == 2):
                _wait_mbarrier(bars.mb_bmm2_ready[1 * CFG.N_BMM2_CHUNKS + 1], bmm2_ready_phase)
                for local_k in cutlass.range_constexpr(NUM_KPHASES_PV_PER_CHUNK):
                    mma_ts_step(
                        bmm2_desc,
                        (tmem_raw.subview(LAYOUT.P1_OFF)),
                        desc_V,
                        (tmem_raw.subview(LAYOUT.O1_OFF)),
                        NUM_KPHASES_PV_PER_CHUNK + local_k,
                        cutlass.Boolean(True),
                        issue_mma=elect_p if cutlass.const_expr(_REUSE_BMM2_ELECT) else None,
                    )
            elect_p = nvvm.elect_sync()
            bars.mb_bmm2_done[1].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
            bars.mb_v_empty[kv_state.idx].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)

            bmm2_ready_phase = bmm2_ready_phase ^ 1
            kv_state = advance(kv_state, CFG.STAGES_KV)

        # One correction-epilogue arrive per tile per sub-tile — flip once per tile.
        stats_read_phase = stats_read_phase ^ 1

        nvvm.bar_warp_sync(cute.arch.FULL_MASK)

        wait(sched.mb_scheduler.subview(sched_state.idx), sched_state.phase)
        if cutlass.const_expr(CFG.MASK_FLAGS == 0 and SPLIT_KV == 1):
            _nq, _nh, nxt_v = read_clc_payload(sched, sched_state.idx * cutlass.Int32(SCHED_PAYLOAD_WORDS))
            is_valid_tile = nxt_v & cutlass.Int32(1)
        else:
            nxt_q, nxt_hb, nxt_v = read_clc_payload(sched, sched_state.idx * cutlass.Int32(SCHED_PAYLOAD_WORDS))
            nxt_q = cute.arch.make_warp_uniform(nxt_q)
            nxt_hb = cute.arch.make_warp_uniform(nxt_hb)
            nxt_v = cute.arch.make_warp_uniform(nxt_v)
            q_super_idx, _hd, batch_idx, split_idx = _decode_payload_split_mma(
                nxt_q,
                nxt_hb,
                cta_in_pair,
                n_q_supers,
                n_qh,
                n_batch,
                seq_kv_lens_tensor,
                CFG.QH_PER_KH,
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

    _wait_mbarrier(bars.mb_tmem_dealloc, cutlass.Int32(0))
    tmem_dealloc(tmem_ptr_i32, LAYOUT.TOTAL_COLS, CTA_GROUP_KIND)


@cute.jit
def _softmax_kv_body(
    apply_mask: cutlass.Constexpr[bool],
    may_need_padding: cutlass.Constexpr[bool],
    body_mask_flags: cutlass.Constexpr[int],
    sub_tile_id,
    kv_loop,
    is_first_real_kv,
    tmem_base,
    sStats_raw,
    bars,
    score_bars,
    tid_in_wg,
    q_abs,
    eff_seqlen_kv,
    scale_log2,
    total_max,
    total_sum,
    inplace_phase,
    leader_cta_id,
):
    """Per-kv-iter softmax body with rotated S/P ownership.

    Compile-time apply_mask picks the load+max strategy:
    - False, FUSED_LDTM_STAT (cc10.3+): tcgen05.ld.red.f32.max fast path
      (fused HW row-max, 64-wide chunks).
    - False, cc10.0: manual 32-wide tcgen05_ld + sw row_max_reduction.
    - True: chunked load + apply_mask_chunk + sw row_max_reduction.
    HW max can't observe NEG_INFINITY written after the load, so masked
    iters fall back; 3-segment kv-loop keeps the fast path on interior iters.

    Phase tracking for mb_bmm1_done / mb_stat_empty is hoisted to the caller
    so ptxas places phases in URs (lowers to USYNCS.PHASECHK.TRANS64 instead
    of per-thread SYNCS+NANOSLEEP).
    """
    if cutlass.const_expr(MERGE_SOFTMAX_WGS):
        tmem_S_off = cutlass.Int32(LAYOUT.S0_OFF) + sub_tile_id * cutlass.Int32(LAYOUT.S1_OFF - LAYOUT.S0_OFF)
        tmem_P_off = cutlass.Int32(LAYOUT.P0_OFF) + sub_tile_id * cutlass.Int32(LAYOUT.P1_OFF - LAYOUT.P0_OFF)
    else:
        tmem_S_off = LAYOUT.S0_OFF if sub_tile_id == 0 else LAYOUT.S1_OFF
        tmem_P_off = LAYOUT.P0_OFF if sub_tile_id == 0 else LAYOUT.P1_OFF
    CHUNK = 64
    P_COLS_PER_CHUNK = CHUNK // 4
    N_CHUNKS = CFG.N_BMM2_CHUNKS
    NEG_INF = cutlass.Float32(-3.4028235e38)
    RESCALE_THRESHOLD = cutlass.Float32(CFG.RESCALE_THRESHOLD * (1.4426950408889634 if CFG.HAS_SINK and CFG.DTYPE_QKV == 1 else 1.0))

    # tcgen05.ld/st auto-derives row from warp_id; address needs col only.
    s_addr_base = tmem_base + cutlass.Int32(tmem_S_off)
    p_addr_base = tmem_base + cutlass.Int32(tmem_P_off)
    stats_base = cutlass.Int32(sub_tile_id * 2 * CFG.TILE_M)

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
        mask_value = float("-inf") if CFG.HAS_SINK else -3.4028235e38
        chunk_mask_flags = body_mask_flags & ~MASK_PADDED if CFG.MASK_FLAGS & MASK_SWA else body_mask_flags
        mask_q_abs = q_abs
        if cutlass.const_expr(_PADDED_CAUSAL):
            # k <= q_shift and k < Skv is exactly k <= min(q_shift, Skv - 1).
            mask_q_abs = cute.math.min(q_abs, eff_seqlen_kv - cutlass.Int32(1))
            chunk_mask_flags = MASK_CAUSAL
        chunks_S = [
            apply_mask_chunk(
                raw_chunks[c],
                mask_q_abs - (kv_col_base + cutlass.Int32(c * CHUNK)),
                cutlass.Int32(0),
                eff_seqlen_kv - (kv_col_base + cutlass.Int32(c * CHUNK)),
                CFG.WINDOW_LEFT,
                chunk_mask_flags,
                N=CHUNK,
                mask_value=mask_value,
                window_right=CFG.WINDOW_RIGHT,
            )
            for c in range(N_CHUNKS)
        ]
        if cutlass.const_expr(may_need_padding and (CFG.MASK_FLAGS & MASK_PADDED) and (CFG.MASK_FLAGS & MASK_SWA)):
            chunks_S = [
                _apply_padding_mask_if_needed(
                    chunks_S[c],
                    kv_col_base + cutlass.Int32(c * CHUNK),
                    eff_seqlen_kv,
                    mask_value,
                )
                for c in range(N_CHUNKS)
            ]
        chunks_max = [row_max_reduction(chunks_S[c]) for c in range(N_CHUNKS)]
        reg_S_vec = vec_concat(chunks_S)
        current_max_unscaled = chunks_max[0]
        for m in chunks_max[1:]:
            current_max_unscaled = cute.math.max(current_max_unscaled, m)
    elif cutlass.const_expr(FUSED_LDTM_STAT != 0):
        # cc10.3+: fused HW row-max — one tcgen05.ld.red.f32.max per 64-col chunk
        # does the S_acc load AND the row-max in one op, returning 64 data regs
        # plus the max at index CHUNK.  Halves the LDTM count (64-wide vs the
        # 32-wide loads below) and drops the software max tree entirely.
        # Unmasked tiles only: the fused .max reduces before a mask could be
        # applied, so masked tiles keep the software path above.
        res_chunks = [tmem_load_max_reduction_x64(s_addr_base + cutlass.Int32(c * CHUNK)) for c in range(CFG.TILE_N // CHUNK)]
        raw_chunks = [cutlass.Vector.from_elements(tuple(r[:CHUNK]), cutlass.Int32).bitcast(cutlass.Float32) for r in res_chunks]
        chunks_max = [cutlass.Vector.from_elements((r[CHUNK],), cutlass.Int32).bitcast(cutlass.Float32)[0] for r in res_chunks]
        reg_S_vec = vec_concat(raw_chunks)
        current_max_unscaled = chunks_max[0]
        for m in chunks_max[1:]:
            current_max_unscaled = cute.math.max(current_max_unscaled, m)
    else:
        # Use short TMEM score loads on the unmasked steady-state path, then
        # reduce one full row so the max tree can span all four chunks.
        UNMASKED_CHUNK = 32
        raw_chunks = [
            nvvm.tcgen05_ld(
                "32x32b",
                nvvm.make_tmem_ptr(s_addr_base + cutlass.Int32(c * UNMASKED_CHUNK), cutlass.Float32),
                num=UNMASKED_CHUNK,
            )
            for c in range(CFG.TILE_N // UNMASKED_CHUNK)
        ]
        reg_S_vec = vec_concat(raw_chunks)
        current_max_unscaled = row_max_reduction(reg_S_vec)

    # size= explicit — Vector.shape[0] is MLIR-typed after vec_concat.
    reg_S = RegTile(reg_S_vec, size=CFG.TILE_N)
    current_max = current_max_unscaled * scale_log2

    # The peer P store may now reuse this S region.  Publish ownership only
    # after every score load has reached registers.
    nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
    score_bars.mb_s_empty[sub_tile_id].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)
    score_bars.mb_s_consumed[sub_tile_id].arrive()

    # Synchronize both consumer warp groups before updating shared statistics.
    if sub_tile_id == 1:
        nvvm.barrier_cta_sync(barrier_id=8, thread_count=256)

    # Online softmax with RESCALE_THRESHOLD skip.
    old_total_max = total_max
    is_first = total_max == NEG_INF
    update_cond = is_first | ((current_max - total_max) > RESCALE_THRESHOLD)
    if cutlass.const_expr(CFG.HAS_SINK):
        update_cond = update_cond & (current_max != cutlass.Float32(float("-inf")))
    if cutlass.const_expr(_FIRST_REAL_KV_MAX):
        update_cond = update_cond | (is_first_real_kv & (current_max > total_max))
    total_max = cutlass.Float32(
        arith.select(
            update_cond.ir_value(),
            current_max.ir_value(),
            total_max.ir_value(),
        )
    )
    exp_input = cutlass.Float32(
        arith.select(
            is_first.ir_value(),
            NEG_INF.ir_value(),
            (old_total_max - total_max).ir_value(),
        )
    )
    alpha = _exp2_emulated_scalar(exp_input)
    new_total_max = total_max

    sStats_raw.subview(stats_base + tid_in_wg).store(alpha)
    bars.mb_stat_full[sub_tile_id].arrive()

    # Manual unroll — tracer intercepts range_constexpr in ways that break
    # slice.indices() inside RegTile[]; N_CHUNKS ∈ {1,2} so explicit is cleaner.
    reg_S = reg_S * scale_log2 - (new_total_max - cutlass.Float32(P_CAST_LOG2_SCALE))

    chunk_S_0 = reg_S[0:CHUNK].vec
    chunk_P_0 = _exp2_chunk0_mask_aware(chunk_S_0, apply_mask)
    if cutlass.const_expr(not _DENSE_ORDINARY_STORE_P_BEFORE_REDUCE):
        hoisted_sum = row_reduction_pair(chunk_P_0)
    chunk_P_0_fp8 = _pack_fp8_vec(chunk_P_0)

    # P0[j] waits for S1[j]; P1[j] waits for S0[j+1].  WG1 discards the
    # S0[j] event at the start of each persistent tile to create that shift.
    _wait_mbarrier(score_bars.mb_s_consumed[1 - sub_tile_id], inplace_phase)
    inplace_phase = inplace_phase ^ cutlass.Int32(1)
    nvvm.tcgen05_st(
        "32x32b",
        nvvm.make_tmem_ptr(p_addr_base, cutlass.Float32),
        chunk_P_0_fp8,
    )
    nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
    bars.mb_bmm2_ready[sub_tile_id * N_CHUNKS + 0].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)
    if cutlass.const_expr(_DENSE_ORDINARY_STORE_P_BEFORE_REDUCE):
        hoisted_sum = row_reduction_pair(chunk_P_0)

    deferred_P_1 = None
    deferred_sum_1 = None
    if cutlass.const_expr(N_CHUNKS == 2):
        chunk_S_1 = reg_S[CHUNK : 2 * CHUNK].vec
        deferred_P_1 = _exp2_mixed_late(chunk_S_1)
        deferred_sum_1 = row_reduction_pair(deferred_P_1)
        chunk_P_1_fp8 = _pack_fp8_vec(deferred_P_1)
        nvvm.tcgen05_st(
            "32x32b",
            nvvm.make_tmem_ptr(
                p_addr_base + cutlass.Int32(P_COLS_PER_CHUNK),
                cutlass.Float32,
            ),
            chunk_P_1_fp8,
        )
        if sub_tile_id == 0:
            nvvm.barrier_cta_sync(barrier_id=8, thread_count=256)
        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
        bars.mb_bmm2_ready[sub_tile_id * N_CHUNKS + 1].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)

    new_p_sum_pair = hoisted_sum
    if cutlass.const_expr(N_CHUNKS == 2):
        new_p_sum_pair = new_p_sum_pair + deferred_sum_1
    alpha_pair = cutlass.Vector.from_elements((alpha, alpha), cutlass.Float32)
    total_sum = total_sum * alpha_pair + new_p_sum_pair

    return total_max, total_sum, inplace_phase


class _SoftmaxKvContext(NamedTuple):
    sub_tile_id: object
    tmem_base: object
    sStats_raw: object
    bars: object
    score_bars: object
    tid_in_wg: object
    q_abs: object
    eff_seqlen_kv: object
    scale_log2: object
    leader_cta_id: object


@cute.jit
def _softmax_kv_range(apply_mask: bool, may_need_padding: bool, body_mask_flags: int, kv_begin, kv_end, first_real_kv, context, state):
    total_max, total_sum, inplace_phase, bmm1_phase, stat_empty_phase = state
    for kv_loop in cutlass.range(kv_begin, kv_end, 1, unroll=1):
        _wait_mbarrier(context.bars.mb_bmm1_done[context.sub_tile_id], bmm1_phase)
        bmm1_phase = bmm1_phase ^ 1
        total_max, total_sum, inplace_phase = _softmax_kv_body(
            apply_mask,
            may_need_padding,
            body_mask_flags,
            context.sub_tile_id,
            kv_loop,
            kv_loop == first_real_kv,
            context.tmem_base,
            context.sStats_raw,
            context.bars,
            context.score_bars,
            context.tid_in_wg,
            context.q_abs,
            context.eff_seqlen_kv,
            context.scale_log2,
            total_max,
            total_sum,
            inplace_phase,
            context.leader_cta_id,
        )
        _wait_mbarrier(context.bars.mb_stat_empty[context.sub_tile_id], stat_empty_phase)
        stat_empty_phase = stat_empty_phase ^ 1

    return total_max, total_sum, inplace_phase, bmm1_phase, stat_empty_phase


@cute.jit
def _softmax_masked_kv_loops(one_sided_swa: bool, bounds, segment_bounds, context, state):
    if cutlass.const_expr(one_sided_swa):
        segment_left, segment_left_pad_start, segment_left_end, segment_right_start, segment_right = segment_bounds
        regions = (
            (True, False, MASK_SWA, segment_left, segment_left_pad_start, segment_left),
            (True, True, MASK_SWA, segment_left_pad_start, segment_left_end, segment_left),
            (False, False, CFG.MASK_FLAGS, segment_left_end, segment_right_start, segment_left),
            (True, True, MASK_CAUSAL, segment_right_start, segment_right, segment_left),
        )
    else:
        regions = (
            (True, False, CFG.MASK_FLAGS, bounds.left, bounds.unmasked_lo, bounds.left),
            (False, False, CFG.MASK_FLAGS, bounds.unmasked_lo, bounds.unmasked_hi, bounds.left),
            (True, True, CFG.MASK_FLAGS, bounds.unmasked_hi, bounds.right, bounds.left),
        )
    for apply_mask, may_need_padding, mask_flags, begin, end, first_real_kv in regions:
        state = _softmax_kv_range(
            apply_mask,
            may_need_padding,
            mask_flags,
            begin,
            end,
            first_real_kv,
            context,
            state,
        )
    return state


@cute.jit
def _softmax_warp_group(
    sub_tile_id,
    seqlen_q,
    seqlen_kv,
    scale_log2: cutlass.Float32,
    tmem_ptr_i32,
    sQ,
    sinks_tensor,
    sStats_raw,
    bars,
    score_bars,
    sched,
    seq_kv_lens_tensor,
    seq_q_lens_addr,
    n_q_supers,
    n_qh,
    n_batch,
    leader_cta_id,
    cta_in_pair,
):
    """Softmax warp group: online softmax per kv iter, one lane per S_acc row.

    Tracks (total_max, total_sum) with RESCALE_THRESHOLD skip, publishes alpha
    to corr, writes P at S_acc tail, fires bmm2_ready[sub][chunk].
    """
    # Wait on MMA's TMEM-publish bar BEFORE tmem_ptr_i32.load() — else stale base.
    nvvm.barrier_cta_sync(barrier_id=1, thread_count=32 * (CFG.SOFTMAX_WARPGROUPS * CFG.SOFTMAX_WG_WARPS + 1))
    tmem_base = tmem_ptr_i32.load()

    NEG_INF = cutlass.Float32(-3.4028235e38)

    # Phase trackers persist (XOR) across tile boundaries.
    bmm1_phase = cutlass.Int32(0)
    stat_empty_phase = cutlass.Int32(1)  # bootstrap pre-armed at phase 1 so first wait passes
    inplace_phase = cutlass.Int32(0)
    # init phase=1, XOR after; each softmax wg waits its own O slot (see the top-of-tile wait).
    epilogue_state = cutlass.Int32(1)

    # total_sum is Vector[Float32, 2] (even/odd partials) so per-iter update
    # lowers to packed FMUL2+FADD2; folded to scalar once outside the kv loop.
    total_max = NEG_INF
    total_sum = cutlass.Vector.from_elements(
        (cutlass.Float32(0.0), cutlass.Float32(0.0)),
        cutlass.Float32,
    )

    q_super_idx = cute.arch.make_warp_uniform(sched.initial_decoded_smem.subview(0).load())
    head_idx = cute.arch.make_warp_uniform(sched.initial_decoded_smem.subview(1).load())
    batch_idx = cute.arch.make_warp_uniform(sched.initial_decoded_smem.subview(2).load())
    split_idx = cutlass.Int32(0)
    if cutlass.const_expr(SPLIT_KV > 1):
        split_idx = cute.arch.make_warp_uniform(sched.initial_decoded_smem.subview(3).load())
    is_valid_tile = cutlass.Int32(1)
    sched_state = PipelineState.start()

    eff_seqlen_q, eff_seqlen_kv = _load_effective_lengths(
        True, sched, cutlass.Int32(0), batch_idx, seq_kv_lens_tensor, seqlen_q, seqlen_kv, n_batch, seq_q_lens_addr
    )
    if cutlass.const_expr(_PREDECODE_THD_SWA_SEGMENTS):
        decoded_swa_left, decoded_swa_left_pad_start, decoded_swa_left_end, decoded_swa_right_start, decoded_swa_right = _load_swa_segment_bounds(
            True, sched, cutlass.Int32(0)
        )
        bounds = KvLoopBounds(
            left=decoded_swa_left,
            unmasked_lo=decoded_swa_left_end,
            unmasked_hi=decoded_swa_right_start,
            right=decoded_swa_right,
        )
    else:
        bounds = _bounds_for_tile_split(q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx, split_idx, CFG.QH_PER_KH)

    if cutlass.const_expr(MERGE_SOFTMAX_WGS):
        softmax_wg_base = cutlass.Int32(CFG.SOFTMAX_WG0_BASE) + sub_tile_id * cutlass.Int32(CFG.SOFTMAX_WG1_BASE - CFG.SOFTMAX_WG0_BASE)
        tid_in_wg = cute.arch.thread_idx()[0] - softmax_wg_base * cutlass.Int32(32)
    else:
        softmax_wg_base_const = CFG.SOFTMAX_WG0_BASE if sub_tile_id == 0 else CFG.SOFTMAX_WG1_BASE
        tid_in_wg = cute.arch.thread_idx()[0] - cutlass.Int32(softmax_wg_base_const * 32)
    if cutlass.const_expr(CFG.HAS_SINK):
        sinks_arr = cutlass.make_array_view(sinks_tensor)

    while is_valid_tile > cutlass.Int32(0):
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE)

        # Each softmax warpgroup waits ITS OWN O slot.  Slot 0's producer chain (MMA bmm2_done[0] -> correction qs=0 epilogue ->
        # o_full[0] -> TMA-STG -> o_empty[0]) never passes through warpgroup 1, so TMA-STG could complete a SECOND phase of slot 0
        # before warpgroup 1 performed this parity wait -- shortest on an EMPTY (q-tile, split) unit -- and the wait aliased: warpgroup 1
        # never published that tile's stats and the correction (stat_full[1]) and TMA-STG (o_full[1]) deadlocked (GitHub #1532, #1525).
        # Slot sub_tile_id's chain runs through this warpgroup's own stats publish, so its producer is bounded to one phase ahead.
        _wait_mbarrier(bars.mb_o_empty[sub_tile_id], epilogue_state)
        epilogue_state = epilogue_state ^ cutlass.Int32(1)

        total_max = NEG_INF
        total_sum = cutlass.Vector.from_elements(
            (cutlass.Float32(0.0), cutlass.Float32(0.0)),
            cutlass.Float32,
        )
        if cutlass.const_expr(CFG.HAS_SINK):
            sink_log2 = cutlass.Float32(sinks_arr[head_idx * cutlass.Int32(HEADS_PER_TILE) + tid_in_wg % cutlass.Int32(HEADS_PER_TILE)]) * cutlass.Float32(
                1.4426950408889634
            )
            sink_is_neg_inf = sink_log2 == cutlass.Float32(float("-inf"))
            total_max = cutlass.Float32(arith.select(sink_is_neg_inf.ir_value(), NEG_INF.ir_value(), sink_log2.ir_value()))
            sink_weight = cutlass.Float32(
                arith.select(
                    sink_is_neg_inf.ir_value(),
                    cutlass.Float32(0.0).ir_value(),
                    cutlass.Float32(2.0**P_CAST_LOG2_SCALE).ir_value(),
                )
            )
            total_sum = cutlass.Vector.from_elements(
                (sink_weight, cutlass.Float32(0.0)),
                cutlass.Float32,
            )
        # PackGQA: token-unit row base; the row's token index feeds the mask
        # compares (all G rows of one token share it).
        q_row_coord = q_super_idx * cutlass.Int32(CFG.TILES_Q * TOKENS_PER_TILE)
        q_abs = q_row_coord + cutlass.Int32(sub_tile_id * TOKENS_PER_TILE) + tid_in_wg // cutlass.Int32(HEADS_PER_TILE)
        if cutlass.const_expr(CFG.BOTTOM_RIGHT):
            # Shift Q once per tile so every mask compare can use the shorter
            # top-left form: kv <= q + (S_kv - S_q).
            q_abs = q_abs + eff_seqlen_kv - eff_seqlen_q
        # Bootstrap stat_empty wait lifts wait off per-iter critical path so
        # α publish + stat_full fire back-to-back.
        _wait_mbarrier(bars.mb_stat_empty[sub_tile_id], stat_empty_phase)
        stat_empty_phase = stat_empty_phase ^ 1
        if sub_tile_id == 1:
            # Discard S0[first] so P1[j] consumes the S0[j+1] ownership event.
            _wait_mbarrier(score_bars.mb_s_consumed[0], inplace_phase)
            inplace_phase = inplace_phase ^ cutlass.Int32(1)
        # 3-segment kv loop: LEFT-masked | unmasked (fast HW max) | RIGHT-masked.
        # MASK_NONE folds masked sub-loops out at trace time.
        if cutlass.const_expr(CFG.MASK_FLAGS == MASK_NONE):
            for kv_loop in cutlass.range(bounds.left, bounds.right, 1, unroll=1):
                _wait_mbarrier(bars.mb_bmm1_done[sub_tile_id], bmm1_phase)
                bmm1_phase = bmm1_phase ^ 1
                total_max, total_sum, inplace_phase = _softmax_kv_body(
                    False,
                    False,
                    CFG.MASK_FLAGS,
                    sub_tile_id,
                    kv_loop,
                    kv_loop == bounds.left,
                    tmem_base,
                    sStats_raw,
                    bars,
                    score_bars,
                    tid_in_wg,
                    q_abs,
                    eff_seqlen_kv,
                    scale_log2,
                    total_max,
                    total_sum,
                    inplace_phase,
                    leader_cta_id,
                )
                _wait_mbarrier(bars.mb_stat_empty[sub_tile_id], stat_empty_phase)
                stat_empty_phase = stat_empty_phase ^ 1
        else:
            context = _SoftmaxKvContext(
                sub_tile_id,
                tmem_base,
                sStats_raw,
                bars,
                score_bars,
                tid_in_wg,
                q_abs,
                eff_seqlen_kv,
                scale_log2,
                leader_cta_id,
            )
            state = (total_max, total_sum, inplace_phase, bmm1_phase, stat_empty_phase)
            if cutlass.const_expr(_SWA_ONE_SIDED_GEOMETRY):
                if cutlass.const_expr(_PREDECODE_THD_SWA_SEGMENTS):
                    segment_bounds = (
                        decoded_swa_left,
                        decoded_swa_left_pad_start,
                        decoded_swa_left_end,
                        decoded_swa_right_start,
                        decoded_swa_right,
                    )
                else:
                    segment_bounds = _swa_segment_bounds(
                        q_super_idx,
                        eff_seqlen_q,
                        eff_seqlen_kv,
                        cta_in_pair,
                    )
            else:
                segment_bounds = (bounds.left, bounds.unmasked_lo, bounds.unmasked_lo, bounds.unmasked_hi, bounds.right)

            total_max, total_sum, inplace_phase, bmm1_phase, stat_empty_phase = _softmax_masked_kv_loops(
                _SWA_ONE_SIDED_GEOMETRY,
                bounds,
                segment_bounds,
                context,
                state,
            )

        if sub_tile_id == 0 and bounds.right <= bounds.left + cutlass.Int32(1):
            # No prior P1 exists for an empty/single-KV tile. Multi-KV tiles
            # release the final P1 slot from correction after prior PV drains.
            score_bars.mb_s_consumed[0].arrive()

        # End-of-kv: publish (total_max, total_sum_final) — corr does LSE.
        total_sum_scalar = total_sum[0] + total_sum[1]
        stats_base = cutlass.Int32(sub_tile_id * 2 * CFG.TILE_M)
        sStats_raw.subview(stats_base + tid_in_wg).store(total_max)
        sStats_raw.subview(stats_base + cutlass.Int32(CFG.TILE_M) + tid_in_wg).store(total_sum_scalar)
        bars.mb_stat_full[sub_tile_id].arrive()

        # make_warp_uniform keeps scheduler payload in URs across the back-edge.
        wait(sched.mb_decoded.subview(sched_state.idx), sched_state.phase)
        decoded_base = sched_state.idx * cutlass.Int32(SCHED_PAYLOAD_WORDS) + cutlass.Int32(4)
        q_super_idx = cute.arch.make_warp_uniform(_read_predecoded_word(sched, decoded_base))
        head_idx = cute.arch.make_warp_uniform(_read_predecoded_word(sched, decoded_base + cutlass.Int32(1)))
        batch_idx = cute.arch.make_warp_uniform(_read_predecoded_word(sched, decoded_base + cutlass.Int32(2)))
        is_valid_tile = cute.arch.make_warp_uniform(_read_predecoded_word(sched, decoded_base + cutlass.Int32(3)))
        if cutlass.const_expr(SPLIT_KV > 1):
            split_idx = cute.arch.make_warp_uniform(_read_predecoded_word(sched, decoded_base + cutlass.Int32(4)))
        sched_state = advance(sched_state, CFG.SCHEDULER_STAGES)
        eff_seqlen_q, eff_seqlen_kv = _load_effective_lengths(
            False, sched, decoded_base, batch_idx, seq_kv_lens_tensor, seqlen_q, seqlen_kv, n_batch, seq_q_lens_addr
        )
        if cutlass.const_expr(_PREDECODE_THD_SWA_SEGMENTS):
            decoded_swa_left, decoded_swa_left_pad_start, decoded_swa_left_end, decoded_swa_right_start, decoded_swa_right = _load_swa_segment_bounds(
                False, sched, decoded_base
            )
            bounds = KvLoopBounds(
                left=decoded_swa_left,
                unmasked_lo=decoded_swa_left_end,
                unmasked_hi=decoded_swa_right_start,
                right=decoded_swa_right,
            )
        else:
            bounds = _bounds_for_tile_split(q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx, split_idx, CFG.QH_PER_KH)


@cute.jit
def _correction_warp_group(
    seqlen_q,
    seqlen_kv,
    sO,
    sStats_raw,
    tmem_ptr_i32,
    tidx,
    bars,
    score_bars,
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
    o_partial_f32=None,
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
    # D_BLOCK_SIZE must use O_SWZ_B not V_SWZ_B (under cga2 V may drop swizzle).
    # Sized in BPE_O so it stays consistent with the BPE_O-derived O_SWZ_BYTES
    # (these feed the FP8 store branch only; the BF16/FP16 branch is self-contained).
    TMA_O_ITERS = (CFG.TILE_O * CFG.BPE_O) // CFG.O_SWZ_BYTES
    D_BLOCK_SIZE = CFG.TILE_O // TMA_O_ITERS

    stat_full_phase = cutlass.Int32(0)
    # bmm2_done starts at phase=0; iter 0 skipped — first wait at kv_loop=1.
    bmm2_done_phase = cutlass.Int32(0)
    o_empty_phase = cutlass.Int32(1)  # bootstrap pre-armed at phase 1 so first wait passes

    q_super_idx = cute.arch.make_warp_uniform(sched.initial_decoded_smem.subview(0).load())
    head_idx = cute.arch.make_warp_uniform(sched.initial_decoded_smem.subview(1).load())
    batch_idx = cute.arch.make_warp_uniform(sched.initial_decoded_smem.subview(2).load())
    split_idx = cutlass.Int32(0)
    if cutlass.const_expr(SPLIT_KV > 1):
        split_idx = cute.arch.make_warp_uniform(sched.initial_decoded_smem.subview(3).load())
    is_valid_tile = cutlass.Int32(1)
    sched_state = PipelineState.start()

    eff_seqlen_q, eff_seqlen_kv = _load_effective_lengths(
        True, sched, cutlass.Int32(0), batch_idx, seq_kv_lens_tensor, seqlen_q, seqlen_kv, n_batch, seq_q_lens_addr
    )
    bounds = _bounds_for_tile_split(q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx, split_idx, CFG.QH_PER_KH)

    while is_valid_tile > cutlass.Int32(0):
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE)
        # Iter-0 skip: MMA's iter-0 BMM2 uses init_d=False so α-rescale is unneeded.
        if bounds.right > bounds.left:
            for qs in cutlass.range_constexpr(CFG.TILES_Q):
                bars.mb_bmm2_ready[qs * CFG.N_BMM2_CHUNKS + 0].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)
            for qs in cutlass.range_constexpr(CFG.TILES_Q):
                _wait_mbarrier(bars.mb_stat_full[qs], stat_full_phase)
                bars.mb_stat_empty[qs].arrive()
            stat_full_phase = stat_full_phase ^ 1
        else:
            bars.mb_empty_mainloop.arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)

        for kv_loop in cutlass.range(bounds.left + cutlass.Int32(1), bounds.right, 1, unroll=1):
            tmem_base_iter = tmem_ptr_i32.load()
            for qs in cutlass.range_constexpr(CFG.TILES_Q):
                tmem_O_off = LAYOUT.O0_OFF if qs == 0 else LAYOUT.O1_OFF

                _wait_mbarrier(bars.mb_stat_full[qs], stat_full_phase)
                stats_base = cutlass.Int32(qs * 2 * CFG.TILE_M)
                alpha = sStats_raw.subview(stats_base + tid_in_wg).load()

                # all_alpha_one ballot: rescale skipped once softmax stops bumping max.
                alpha_is_one = alpha == cutlass.Float32(1.0)
                all_alpha_one = vote_sync(0xFFFFFFFF, alpha_is_one, VoteSync.ALL)

                bars.mb_stat_empty[qs].arrive()

                _wait_mbarrier(bars.mb_bmm2_done[qs], bmm2_done_phase)

                if cutlass.const_expr(qs == 1):
                    if kv_loop == bounds.right - cutlass.Int32(1):
                        # Final S0 lookahead is synthetic: unlike a real S0
                        # completion it does not order the previous P1 read.
                        # Both correction and softmax have 128 lanes/CTA.
                        score_bars.mb_s_consumed[0].arrive()

                # Split O_CHUNK=16 into 2× O_HALF=8 LDTM/STTM issued back-to-back —
                # distinct scoreboard slots overlap second LDTM with first's wait.
                # vec_scale_pair emits mul_packed_f32x2 → SASS FMUL2.
                O_HALF = O_CHUNK // 2
                if ~all_alpha_one:
                    for chunk_idx in cutlass.range_constexpr(N_CHUNKS_O):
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
            tmem_O_off = LAYOUT.O0_OFF if qs == 0 else LAYOUT.O1_OFF

            _wait_mbarrier(bars.mb_bmm2_done[qs], bmm2_done_phase)

            # softmax fires stat_full once more after kv loop for (total_max, total_sum_final).
            _wait_mbarrier(bars.mb_stat_full[qs], stat_full_phase)

            stats_base = cutlass.Int32(qs * 2 * CFG.TILE_M)
            total_max_scaled = sStats_raw.subview(stats_base + tid_in_wg).load()
            total_sum = sStats_raw.subview(stats_base + cutlass.Int32(CFG.TILE_M) + tid_in_wg).load()

            bars.mb_stat_empty[qs].arrive()

            inv_sum = cutlass.Float32(0.0)  # pre-declare for DSL if-staging
            # Same reason: row_dead is only bound under some mask/sink configs, but
            # the fp32-partial store reads it unconditionally.  False here means
            # 'not dead'; the branches below override it where it is meaningful.
            row_dead = cutlass.Float32(0.0) > cutlass.Float32(1.0)
            beta = cutlass.Float32(0.0)  # pre-declare for DSL if-staging
            lse_val = cutlass.Float32(0.0)  # pre-declare; computed in both branches
            LN2 = cutlass.Float32(0.6931471805599453)
            total_max_nat = total_max_scaled * LN2
            # A finite online sink makes total_sum nonzero even when no BMM2
            # produced O. A -inf sink contributes zero and can leave a masked
            # row with a zero denominator.
            if cutlass.const_expr(CFG.HAS_SINK):
                row_dead = (bounds.right <= bounds.left) | (total_sum <= cutlass.Float32(0.0))
            else:
                row_dead = total_sum <= cutlass.Float32(0.0)
            # Row identity (PackGQA): this lane's row decodes to (token,
            # head-in-group) — q_row_global is the TOKEN index and
            # row_head_idx the row's true query head (lane-varying under
            # packing; do NOT make_warp_uniform it).
            q_row_global = (
                q_super_idx * cutlass.Int32(CFG.TILES_Q * TOKENS_PER_TILE) + cutlass.Int32(qs * TOKENS_PER_TILE) + (tid_in_wg // cutlass.Int32(HEADS_PER_TILE))
            )
            row_head_idx = head_idx * cutlass.Int32(HEADS_PER_TILE) + (tid_in_wg % cutlass.Int32(HEADS_PER_TILE))
            if cutlass.const_expr(CFG.HAS_SINK):
                sinks_arr = cutlass.make_array_view(sinks_tensor)
                sink_logit = cutlass.Float32(sinks_arr[row_head_idx])
                sink_log2 = sink_logit * cutlass.Float32(1.4426950408889634)
                use_sink_lse = row_dead | (sink_log2 == cutlass.Float32(float("inf")))
                lse_val = total_max_nat + cute.math.log(total_sum, fastmath=True) - cutlass.Float32(P_CAST_LOG2_SCALE) * LN2
                lse_val = cutlass.Float32(arith.select(use_sink_lse.ir_value(), sink_logit.ir_value(), lse_val.ir_value()))
                beta = cute.arch.rcp_approx(cute.math.max(total_sum, cutlass.Float32(1e-30)))
                inv_sum = o_scale_fused * beta
            else:
                lse_val = total_max_nat + cute.math.log(total_sum, fastmath=True) - cutlass.Float32(P_CAST_LOG2_SCALE) * LN2
                # Safe inverse: avoid div by 0 on fully-masked rows.
                beta = cute.arch.rcp_approx(cute.math.max(total_sum, cutlass.Float32(1e-30)))
                beta = cutlass.Float32(
                    arith.select(
                        row_dead.ir_value(),
                        cutlass.Float32(0.0).ir_value(),
                        beta.ir_value(),
                    )
                )
                lse_val = cutlass.Float32(
                    arith.select(
                        row_dead.ir_value(),
                        cutlass.Float32(float("-inf")).ir_value(),
                        lse_val.ir_value(),
                    )
                )
                inv_sum = o_scale_fused * beta

            if cutlass.const_expr(CFG.SEQ_Q_LENS_PRESENT):
                # Dense padded-Q trim: q rows >= seq_len_q[b] write O := 0 / LSE := -inf,
                # applied AFTER the sink branch (a trimmed row is dead even with a sink).
                # Folded into row_dead so the O store's select sanitizes the row even
                # when the padded Q rows held NaN (0 * NaN is NaN).
                _sq_arr = cute.make_tensor(cute.make_ptr(cutlass.Int32, seq_q_lens_addr, cute.AddressSpace.gmem, assumed_align=4), cute.make_layout(1 << 24))
                _q_len_b = cutlass.Int32(_sq_arr[batch_idx])
                row_trim = q_row_global >= _q_len_b
                neg_inf_trim = cutlass.Float32(float("-inf"))
                lse_val = cutlass.Float32(arith.select(row_trim.ir_value(), neg_inf_trim.ir_value(), lse_val.ir_value()))
                inv_sum = cutlass.Float32(arith.select(row_trim.ir_value(), cutlass.Float32(0.0).ir_value(), inv_sum.ir_value()))
                beta = cutlass.Float32(arith.select(row_trim.ir_value(), cutlass.Float32(0.0).ir_value(), beta.ir_value()))
                row_dead = row_dead | row_trim

            # Base-2 Stats (stats_use_log2): natural LSE * log2(e); -inf stays -inf.
            if cutlass.const_expr(CFG.STATS_LOG2):
                lse_val = lse_val * cutlass.Float32(1.4426950408889634)

            # cga2 OOB-row guard: cluster Q rows can exceed the live sequence.
            if cutlass.const_expr(CFG.THD_VARLEN):
                # THD rows are sequence-local. Metadata carries cu_q, so both
                # live-row validation and ragged LSE placement stay on device;
                # a dead envelope unit has batch_idx == n_batch and therefore
                # a negative derived length, making every row invalid.
                _cu = cutlass.make_array_view(seq_kv_lens_tensor)
                _cu_q_b = cutlass.Int32(_cu[n_batch + batch_idx])
                _s_q_b = cutlass.Int32(_cu[n_batch + batch_idx + cutlass.Int32(1)]) - _cu_q_b
                _stats_base = thd_port_origin(thd_origins, 4, batch_idx, _cu_q_b) if cutlass.const_expr(thd_origins is not None) else _cu_q_b
                _row_valid = q_row_global < _s_q_b
                if cutlass.const_expr(lse_tensor is not None):
                    if _row_valid:
                        lse_arr = cutlass.make_array_view(lse_tensor)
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
                if _row_valid:
                    if cutlass.const_expr(lse_tensor is not None):
                        lse_arr = cutlass.make_array_view(lse_tensor)
                        lse_batch = _partial_batch(batch_idx, split_idx, n_batch)
                        lse_arr[lse_batch, row_head_idx, q_row_global] = lse_val

            # amax_o is defined over the fp32 pre-cast output.
            _amax_o_ptr = Pointer(amax_o_tensor.iterator.raw_ptr(), dtype=cutlass.Int32)
            _amax_o_local = cutlass.Float32(0.0)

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
                # The staged branch releases the stats slot from inside its loop; the
                # next persistent tile's prologue waits on it, so it must happen here
                # too or the second tile deadlocks.
                bars.mb_stats_read[qs].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)
                bars.mb_o_empty[qs].wait(o_empty_phase)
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

                    for chunk_idx in cutlass.range_constexpr(N_CHUNKS_O):
                        o_addr = tmem_base_epi + cutlass.Int32(tmem_O_off + chunk_idx * O_CHUNK)
                        o_chunk = nvvm.tcgen05_ld(
                            "32x32b",
                            nvvm.make_tmem_ptr(o_addr, cutlass.Float32),
                            num=O_CHUNK,
                        )
                        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
                        if cutlass.const_expr(chunk_idx == N_CHUNKS_O - 1):
                            bars.mb_stats_read[qs].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)
                        o_scaled = o_chunk * inv_sum
                        _zero_f = cutlass.Float32(0.0)
                        o_scaled = cutlass.Vector.from_elements(
                            tuple(cutlass.Float32(arith.select(row_dead.ir_value(), _zero_f.ir_value(), o_scaled[i].ir_value())) for i in range(O_CHUNK)),
                            cutlass.Float32,
                        )

                        _amax_o_local = cute.math.max(_amax_o_local, _max_abs_reduction(o_scaled), ftz=True)

                        # Plain range (not range_constexpr) — extraction at Python trace time.
                        o_packed_v = fp32_to_fp8_pack(
                            [o_scaled[i] for i in range(16)],
                            dtype=OUT_STORAGE_DTYPE,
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
                            _wait_mbarrier(bars.mb_o_empty[qs], o_empty_phase)
                        i32_ptr.store(o_packed_v, alignment=16)
                else:
                    # BF16 / FP16 output (DTYPE_O ∈ {2,3}): the 16:4 fp8 pack does
                    # not apply — cast fp32 → OUT_STORAGE_DTYPE and swizzled-store,
                    # matching the BPE_O-sized TMA-O box.  Mirrors the dsv4 d512 fp8
                    # generic epilogue (prefill_sdpa_d512_fp8.py).
                    O_EPI_BLOCK_SIZE = 64 // CFG.BPE_O  # 32 elems (half-out)
                    O_D_BLOCK = CFG.O_SWZ_BYTES // CFG.BPE_O  # TMA chunk elems
                    O_TMA_GRANU_ELEMS = CFG.TILE_M * O_D_BLOCK
                    o_addr0 = tmem_base_epi + cutlass.Int32(tmem_O_off)
                    o_addr1 = tmem_base_epi + cutlass.Int32(tmem_O_off + O_EPI_BLOCK_SIZE)
                    o_addr2 = tmem_base_epi + cutlass.Int32(tmem_O_off + 2 * O_EPI_BLOCK_SIZE)
                    o_addr3 = tmem_base_epi + cutlass.Int32(tmem_O_off + 3 * O_EPI_BLOCK_SIZE)

                    o_chunk0 = nvvm.tcgen05_ld("32x32b", nvvm.make_tmem_ptr(o_addr0, cutlass.Float32), num=O_EPI_BLOCK_SIZE)
                    nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)

                    o_chunk1 = nvvm.tcgen05_ld("32x32b", nvvm.make_tmem_ptr(o_addr1, cutlass.Float32), num=O_EPI_BLOCK_SIZE)
                    o_scaled0 = o_chunk0 * inv_sum
                    _zero_f = cutlass.Float32(0.0)
                    o_scaled0 = cutlass.Vector.from_elements(
                        tuple(cutlass.Float32(arith.select(row_dead.ir_value(), _zero_f.ir_value(), o_scaled0[i].ir_value())) for i in range(O_EPI_BLOCK_SIZE)),
                        cutlass.Float32,
                    )
                    _amax_o_local = cute.math.max(_amax_o_local, _max_abs_reduction(o_scaled0), ftz=True)
                    o_half0 = o_scaled0.to(OUT_STORAGE_DTYPE)
                    _wait_mbarrier(bars.mb_o_empty[qs], o_empty_phase)
                    sO_sub_base.subview(tid_in_wg * cutlass.Int32(O_D_BLOCK)).data_ptr().store_swizzled(o_half0, alignment=64, swizzle=_O_SMEM_SWIZZLE)
                    nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)

                    o_chunk2 = nvvm.tcgen05_ld("32x32b", nvvm.make_tmem_ptr(o_addr2, cutlass.Float32), num=O_EPI_BLOCK_SIZE)
                    o_scaled1 = o_chunk1 * inv_sum
                    o_scaled1 = cutlass.Vector.from_elements(
                        tuple(cutlass.Float32(arith.select(row_dead.ir_value(), _zero_f.ir_value(), o_scaled1[i].ir_value())) for i in range(O_EPI_BLOCK_SIZE)),
                        cutlass.Float32,
                    )
                    _amax_o_local = cute.math.max(_amax_o_local, _max_abs_reduction(o_scaled1), ftz=True)
                    o_half1 = o_scaled1.to(OUT_STORAGE_DTYPE)
                    sO_sub_base.subview(cutlass.Int32(O_EPI_BLOCK_SIZE) + tid_in_wg * cutlass.Int32(O_D_BLOCK)).data_ptr().store_swizzled(
                        o_half1, alignment=64, swizzle=_O_SMEM_SWIZZLE
                    )
                    nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)

                    o_chunk3 = nvvm.tcgen05_ld("32x32b", nvvm.make_tmem_ptr(o_addr3, cutlass.Float32), num=O_EPI_BLOCK_SIZE)
                    o_scaled2 = o_chunk2 * inv_sum
                    o_scaled2 = cutlass.Vector.from_elements(
                        tuple(cutlass.Float32(arith.select(row_dead.ir_value(), _zero_f.ir_value(), o_scaled2[i].ir_value())) for i in range(O_EPI_BLOCK_SIZE)),
                        cutlass.Float32,
                    )
                    _amax_o_local = cute.math.max(_amax_o_local, _max_abs_reduction(o_scaled2), ftz=True)
                    o_half2 = o_scaled2.to(OUT_STORAGE_DTYPE)
                    sO_sub_base.subview(cutlass.Int32(O_TMA_GRANU_ELEMS) + tid_in_wg * cutlass.Int32(O_D_BLOCK)).data_ptr().store_swizzled(
                        o_half2, alignment=64, swizzle=_O_SMEM_SWIZZLE
                    )
                    nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)

                    bars.mb_stats_read[qs].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)

                    o_scaled3 = o_chunk3 * inv_sum
                    o_scaled3 = cutlass.Vector.from_elements(
                        tuple(cutlass.Float32(arith.select(row_dead.ir_value(), _zero_f.ir_value(), o_scaled3[i].ir_value())) for i in range(O_EPI_BLOCK_SIZE)),
                        cutlass.Float32,
                    )
                    o_half3 = o_scaled3.to(OUT_STORAGE_DTYPE)
                    sO_sub_base.subview(cutlass.Int32(O_TMA_GRANU_ELEMS + O_EPI_BLOCK_SIZE) + tid_in_wg * cutlass.Int32(O_D_BLOCK)).data_ptr().store_swizzled(
                        o_half3, alignment=64, swizzle=_O_SMEM_SWIZZLE
                    )

                # fence_proxy needed before TMA reads SMEM written by stores above.
                nvvm.fence_proxy("async.shared", space="cta")

            bars.mb_o_full[qs].arrive()

            # This reads the staged epilogue's own values, which the fp32 path
            # never produces -- and it feeds an amax the combine owns under a
            # split anyway (see the SPLIT_KV == 1 guard below).
            if cutlass.const_expr(CFG.DTYPE_O > 1 and not _FP32_PARTIALS):
                _amax_o_local = cute.math.max(_amax_o_local, _max_abs_reduction(o_scaled3), ftz=True)

            if cutlass.const_expr(SPLIT_KV == 1):
                if _row_valid:
                    nvvm.atomicrmw(nvvm.AtomicOp.MAX, _amax_o_ptr, _amax_o_local.bitcast(cutlass.Int32))

        stat_full_phase = stat_full_phase ^ 1
        o_empty_phase = o_empty_phase ^ 1
        # P14 catch-up flip — bmm2_done_phase ^= 1 AFTER epilogue wait.
        # n_kv=1 multi-wave deadlocks on the 2nd tile without this.
        bmm2_done_phase = bmm2_done_phase ^ 1

        wait(sched.mb_decoded.subview(sched_state.idx), sched_state.phase)
        decoded_base = sched_state.idx * cutlass.Int32(SCHED_PAYLOAD_WORDS) + cutlass.Int32(4)
        q_super_idx = _read_predecoded_word(sched, decoded_base)
        head_idx = _read_predecoded_word(sched, decoded_base + cutlass.Int32(1))
        batch_idx = _read_predecoded_word(sched, decoded_base + cutlass.Int32(2))
        is_valid_tile = _read_predecoded_word(sched, decoded_base + cutlass.Int32(3))
        if cutlass.const_expr(SPLIT_KV > 1):
            split_idx = _read_predecoded_word(sched, decoded_base + cutlass.Int32(4))
        sched_state = advance(sched_state, CFG.SCHEDULER_STAGES)
        eff_seqlen_q, eff_seqlen_kv = _load_effective_lengths(
            False, sched, decoded_base, batch_idx, seq_kv_lens_tensor, seqlen_q, seqlen_kv, n_batch, seq_q_lens_addr
        )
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
    descale_q_t: cute.Tensor,
    descale_k_t: cute.Tensor,
    descale_v_t: cute.Tensor,
    scale_o_t: Optional[cute.Tensor],
    amax_o_tensor: cute.Tensor,
    # Dense padded-Q trim: separate (B,)-int32 lengths. None folds the
    # parameter and all consumers out when the specialization is disabled.
    seq_q_lens_addr: cutlass.Int64 = 0,
    thd_q_lens_tensor: Optional[cute.Tensor] = None,
    thd_kv_lens_tensor: Optional[cute.Tensor] = None,
    thd_lens_form: Optional[cutlass.Int32] = None,
    o_partial_f32: Optional[cute.Tensor] = None,
    descale_s_t: Optional[cute.Tensor] = None,
    scale_s_t: Optional[cute.Tensor] = None,
    stream: _cuda_driver.CUstream = None,
    prepared: cutlass.Constexpr[bool] = False,
    thd_origin_ptrs=None,
    thd_origin_specs: cutlass.Constexpr = None,
    block_table_tensor: Optional[cute.Tensor] = None,
    block_table_v_tensor: Optional[cute.Tensor] = None,
    paged_hnd_prepared: cutlass.Constexpr[bool] = False,  # Shared host ABI. Pool strides are independent runtime arguments.
) -> None:
    B, QH, KH, SQ, SKV, _ = problem_size
    if cutlass.const_expr(CFG.THD_VARLEN):
        SQ = q_tensor.shape[1]
        SKV = k_tensor.shape[1]

    # K box rows are per-CTA (TILE_N/CTA_MMA); O box inner must match O's swizzle, not V's.
    # O box sized in BPE_O — O may be written at BF16/FP16 (DTYPE_O != DTYPE_QKV).
    _O_GRANU_ELEMS = CFG.O_SWZ_BYTES // CFG.BPE_O
    if cutlass.const_expr(CFG.PACK_GQA and not prepared):
        # nested: `and` is staged by the DSL, and under dynamic_bhk the head extents
        # are runtime values -- PackGQA is dense-only, so this branch never sees them
        if cutlass.const_expr(q_tensor.shape[2] != k_tensor.shape[2] * CFG.QH_PER_KH):
            raise ValueError(f"CFG.QH_PER_KH ({CFG.QH_PER_KH}) does not match tensor head extents H_q={q_tensor.shape[2]}, H_kv={k_tensor.shape[2]}")
    if cutlass.const_expr(PAGED_KV):
        SKV = block_table_tensor.shape[1] * PAGE_SIZE
    qk_box_q = (1, CFG.TILE_M // HEADS_PER_TILE, HEADS_PER_TILE, TMA_QK_GRANU_ELEMS)
    # A paged box covers one row group in one D slab. Rank-4 maps retain each
    # pool's independent physical strides and zero-fill a partial final slab.
    # Exact-width dense K retains its single rank-5 TMA load.
    k_rank4 = PAGED_KV or k_tensor.shape[3] != CFG.TILE_K
    if cutlass.const_expr(k_rank4):
        k_tma_tensor = k_tensor
        qk_box_k = (1, K_BOX_ROWS, 1, TMA_QK_GRANU_ELEMS)
        k_stride_order = (3, 2, 1, 0)
    else:
        k_rank5_layout = cute.make_layout(
            (
                k_tensor.shape[0],
                k_tensor.shape[2],
                TMA_QK_ITERS,
                k_tensor.shape[1],
                TMA_QK_GRANU_ELEMS,
            ),
            stride=(
                k_tensor.stride[0],
                k_tensor.stride[2],
                TMA_QK_GRANU_ELEMS,
                k_tensor.stride[1],
                1,
            ),
        )
        k_tma_tensor = cute.make_tensor(k_tensor.iterator, k_rank5_layout)
        qk_box_k = (1, 1, TMA_QK_ITERS, CFG.TILE_N // CFG.CTA_MMA, TMA_QK_GRANU_ELEMS)
        k_stride_order = (4, 3, 2, 1, 0)
    vo_box_v = (1, V_BOX_ROWS, 1, TMA_VO_GRANU_ELEMS)
    vo_box_o = (1, CFG.TILE_M // HEADS_PER_TILE, HEADS_PER_TILE, _O_GRANU_ELEMS)
    stride_order = (3, 2, 1, 0)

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
        k_tma_tensor,
        box_dims=qk_box_k,
        stride_order=k_stride_order,
        swizzle=_tma_swz(CFG.K_SWZ_BYTES),
        l2_promotion=tmap.TensorMapL2Promotion.l2_128b,
    )
    # V TMA swizzle tracks per-CTA inner bytes.
    tma_v_desc = tmap.create_tensor_map_tiled_from_view(
        v_tensor,
        box_dims=vo_box_v,
        stride_order=stride_order,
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
    rows_per_cluster = CFG.TILES_Q * CFG.TILE_M * CFG.CTA_MMA
    q_clusters = (SQ * HEADS_PER_TILE + rows_per_cluster - 1) // rows_per_cluster
    grid_q_supers = q_clusters * CFG.CTA_MMA
    q_supers = grid_q_supers
    if cutlass.const_expr(CFG.THD_VARLEN):
        # Build metadata, per-sequence O descriptors, and packed-total-clamped
        # K/V descriptors on device. D192 K is rank-5, so its sequence extent
        # is TensorMap dimension 1; V remains rank-4 at dimension 2.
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
                cutlass.Int32(CGA_TILE_M),
                n_thd_units,
                row_dims=(2, 1, 2, 2),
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
                1,
                2,
            ).launch(grid=(1, 1, 1), block=(THD_SETUP_THREADS, 1, 1), stream=stream)
        grid_shape = (n_thd_units * cutlass.Int32(CFG.CGA_M), cutlass.Int32(1), cutlass.Int32(1))
    else:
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
        block_table_tensor=block_table_tensor,
        block_table_v_tensor=block_table_v_tensor,
        k_rank4=k_rank4,
        thd_origins=origins if cutlass.const_expr(thd_origin_ptrs is not None) else None,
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
    thd_origin_specs=None,
) -> Callable:
    if thd_origin_specs is not None and (not CFG.THD_VARLEN or PARAMS.paged_kv or CFG.SPLIT_KV != 1 or len(thd_origin_specs) != 5):
        raise ValueError("physical origins require unsplit nonpaged THD and five port declarations")
    cache_key = _template_key(globals(), locals(), "compile_prepared")
    from cudnn.sdpa.fwd.kernels._fp8_host import LSE_KINDS, compile_host

    if getattr(CFG, "O_BLOCK_SCALE", 0):
        raise NotImplementedError("prepared D192 FP8 requires scalar-scaled outputs")
    if not (0 < d_qk <= CFG.TILE_K and 0 < d_v <= CFG.TILE_O and d_qk % 16 == 0 and d_v % 16 == 0):
        raise NotImplementedError("prepared FP8 requires 16-aligned heads within the D192x128 tile")
    if CFG.THD_VARLEN and (d_qk, d_v) != (CFG.TILE_K, CFG.TILE_O):
        raise NotImplementedError("prepared THD FP8 requires the native head dimensions")
    if lse_kind not in LSE_KINDS:
        raise ValueError(f"lse_kind must be one of {LSE_KINDS}; got {lse_kind!r}")
    if has_lse and (lse_kind == "dense") == bool(CFG.THD_VARLEN):
        raise ValueError("lse_kind 'dense' is the dense form; 'token' / 'head' / 'padded' are the THD forms")
    if paged_hnd and not PAGED_KV:
        raise ValueError("paged_hnd requires a paged KV pool")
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
        paged_hnd=paged_hnd,
        thd_origin_specs=thd_origin_specs,
    )
