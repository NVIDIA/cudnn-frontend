# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""DSL prefill SDPA kernel - block-scale MXFP8, d_qk=192/d_v=128, SM100.

Classic 2-sub-tile pipeline (TILES_Q=2, two softmax warpgroups, four correction
warps, persistent tile scheduler); combines the production SM100 MXFP8
scale-factor pipeline with the native D192/D128 geometry:
plus the MXFP8 TMEM scale-factor (SF) relayout:
  1. **cga2-only, STAGES_KV=4** (config).
  2. **512-col TMEM.**  S(256)+O(256) fill the cap, so the SF operands cannot
     park above 512; instead they are reloaded every BMM1 into transiently-free
     S_acc scratch — prologue BMM1 uses the O region (O not yet accumulated),
     steady-state BMM1 ping-pongs into the *other* sub-tile's S_acc lower region,
     gated on that tile's softmax-LDTM-done (``mb_softmax_ldtm_done``).  BMM2
     SF_P/V ride the existing bmm2_ready wait.  Alpha and final softmax stats
     use a dedicated shared-memory array, so they do not constrain S_acc reuse.
  3. **MXFP8 MMA uses the Blackwell K=32 QMMA path** — ``_MXFP8_K_DIM=0`` +
     TILE_K_HW=32.
  4. **Row-max**: cc10.0 uses a manual tcgen05_ld + software reduction; cc10.3+
     (FUSED_LDTM_STAT, set from the device capability) fuses load + row-max into
     one tcgen05.ld.red.f32.max for unmasked tiles.
"""

TEMPLATE_NAME = "prefill_d192_d128_mxfp8"

from cudnn.sdpa.fwd.config_common import E4M3_P_CAST_LOG2_SCALE
from cudnn.sdpa.fwd.kernels._quantized import _initialize_split_amax

from cudnn.frost.compiled_cache import template_key as _template_key
from functools import lru_cache
from typing import Callable, NamedTuple, Optional, Tuple

from cutlass.experimental import primitives as nvvm
from cutlass.experimental.primitives import vote_sync, VoteSync
from cutlass.experimental.cuda import tensor_map as tmap
from cutlass._mlir.dialects import arith, vector
from cutlass._mlir.extras import types as T_
from cutlass._mlir import ir as _ir

import cutlass
from cutlass.base_dsl.typing import Pointer
from cutlass.experimental import primitives as prims
import cutlass.cute as cute
from cudnn.frost.tile_dsl.mask import _div_up
import cuda.bindings.driver as _cuda_driver  # noqa: F401

from dataclasses import dataclass
from cudnn.sdpa.fwd.config_common import TemplateParams
from cudnn.sdpa.fwd.kernels.sm100.d192_mxfp8_multi_q.config import make_cfg_d192

# The template loader (api_dsl._load_kernel_module) injects FROST_TEMPLATE_PARAMS
# as a module global before this body runs; the default keeps direct import usable.
PARAMS: TemplateParams = globals().get("FROST_TEMPLATE_PARAMS", TemplateParams())
CFG, _TMA = make_cfg_d192(PARAMS)
# Lowering of the CLC scheduler's credit arrive (``tile_dsl.scheduler.read_tile_id_arrive``, every call site below): False =
# the lane-compare BRANCH form, True = the single predicated arrive of PR #1169.  Both land the same arrives from the same
# lanes (READ_TILE_ARRIVERS unchanged), so this is a per-SPECIALIZATION tuning constant, keyed on the compile-time mask bits
# that select the dense and the masked softmax arms (``CFG.MASK_FLAGS == 0`` is this kernel's dense gate, the same bits
# MERGE_SOFTMAX_WGS below folds on): the branch form on the UNMASKED specialization, the predicated form (develop's) wherever
# a mask arm -- causal / SWA / padded -- is compiled in.  MEASURED on B200 (A/B/A x3, CUPTI medians, O / Stats / Amax_O
# bit-identical, 2026-09-22); branch form vs predicated form:
#   B=1 H=128/128 S=8K dense (MASK_FLAGS == 0), NATURAL         +6.84 % (ctrl 0.04)  -> branch form here (False)
#   d128 MXFP8 sibling, H=24/8 S=16K dense                       +8.14 % (ctrl 0.15)  -> branch form there too
#   d128 MXFP8 sibling, H=24/8 S=16K top_left causal, LPT        -5.13 % (ctrl 0.10)  -> predicated form kept on every
#                                                                                        masked specialization (this
#                                                                                        kernel's masked cells: not measured)
# Mechanism OPEN: a kernel-wide ptxas reschedule of the softmax body (the predicated form moves the dense arm's stats
# publish; the branch form is what loses on the d128 sibling's masked body).  Per-specialization tuning constant;
# re-measure before changing.  Pinned by test_sdpa_fwd_mxfp8_sm100.py: the source scan (this exact expression, every site
# passes it, no other sm100 kernel passes the kwarg) and the module value per specialization.
PREDICATED_CREDIT_ARRIVE: bool = CFG.MASK_FLAGS != 0

Cfg = type(CFG)
# LDTM.STAT — fused `tcgen05.ld.red.f32.max` (S_acc load + row-max in one op) — is a
# cc10.3+ capability; cc10.0 lacks it and uses the manual tcgen05_ld + software
# row_max_reduction_64 (default 0). api_dsl sets this from the device capability at
# compile time; a distinct value yields a distinct kernel specialization (cache key).
FUSED_LDTM_STAT = int(PARAMS.fused_ldtm_stat)
# exp2 MUFU / FMA split -- the ex2_emulation_2 mix in _exp2_chunk0_mask_aware /
# _exp2_chunk0_e4_6pairs / _exp2_mixed_late / _exp2_emulated_scalar.  Claimed per
# kernel and per arch by api_dsl._exp2_fma_split_for: on for cc 10.0, where a few
# emulated exponentials relieve a saturated MUFU.EX2; off elsewhere (cc 10.3's
# doubled MUFU.EX2 rate turns the emulated ones into a net loss), when every
# element takes the plain MUFU exp2.  Folded at trace time; a distinct value is a
# distinct specialization.
_E2E_ENABLED = bool(PARAMS.exp2_fma_split)
# THD / varlen follows the device-built-metadata + persistent-grid design used
# by the sibling FP8-family kernels. Q/K/V/O are packed with dynamic token
# extents; MXFP8 scale factors are packed per-sequence and tile-padded.
TMA_QK_ITERS = _TMA.QK_ITERS
TMA_VO_ITERS = _TMA.VO_ITERS
TMA_QK_GRANU_ELEMS = _TMA.QK_GRANU_ELEMS
TMA_VO_GRANU_ELEMS = _TMA.VO_GRANU_ELEMS
# Merging the masked softmax callsites cuts code size; no-mask keeps static
# callsites because runtime TMEM offsets regress its compiler schedule.
MERGE_SOFTMAX_WGS = CFG.MASK_FLAGS != 0

# O TMA box params follow O's swizzle, not V's — required when V_SWZ_B != O_SWZ_B.
# Sized in BPE_O — O may be written at BF16/FP16 when DTYPE_O != DTYPE_QKV.
TMA_O_GRANU_ELEMS_HOST = CFG.O_SWZ_BYTES // CFG.BPE_O
TMA_O_ITERS_HOST = (CFG.TILE_O * CFG.BPE_O) // CFG.O_SWZ_BYTES

from cudnn.frost.tile_dsl.barrier import (
    PipelineState,
    advance,
    cga_arrive,
    cga_wait,
    # `wait` (free fn) — still used for sched.mb_* + mb_softmax_ldtm (not in Bars).
    wait,
    arrive_expect_tx,
    arrive_on_leader,
)
from cudnn.frost.tile_dsl.scheduler import (
    Sched,
    scheduler_warp_loop,
    scheduler_warp_loop_persistent,
    read_tile_id_arrive,
    read_clc_payload as _read_clc_payload,
    SCHED_NATURAL,
)
from cudnn.frost.tile_dsl.pointwise import (
    # cc10.0: the MASK_NONE fast path uses manual tcgen05_ld + row_max_reduction_64.
    # cc10.3+ (FUSED_LDTM_STAT) fuses load + row-max into tmem_load_max_reduction_x64.
    row_reduction_pair_64,
    row_max_reduction_64,
    tmem_load_max_reduction_x64,
    vec_scale_pair,
)
from cudnn.frost.tile_dsl.mma import mma_ss, mma_ts_step
from cudnn.frost.tile_dsl.tma import (
    tma_load_tile,
    tma_store_tile,
    tma_store_commit,
    tma_store_wait,
    tma_tensormap_acquire,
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

_PADDED_CAUSAL = CFG.MASK_FLAGS == (MASK_CAUSAL | MASK_PADDED) and CFG.WINDOW_RIGHT == 0
_THD_HEAVY_ROWS_FIRST = CFG.THD_VARLEN and bool(CFG.MASK_FLAGS & MASK_CAUSAL)
_DENSE_NATURAL_HEAVY_ROWS_FIRST = (
    not CFG.THD_VARLEN
    and CFG.DTYPE_QKV == 1
    and CFG.SCHEDULER_POLICY == SCHED_NATURAL
    and CFG.CTA_MMA == 1
    and CFG.SPLIT_KV == 1
    and CFG.MASK_FLAGS == MASK_CAUSAL
    and CFG.WINDOW_RIGHT == 0
    and not CFG.BOTTOM_RIGHT
)
_DENSE_NATURAL_BALANCED_ROWS = (
    not CFG.THD_VARLEN
    and CFG.DTYPE_QKV == 0
    and CFG.SCHEDULER_POLICY == SCHED_NATURAL
    and CFG.CTA_MMA == 1
    and CFG.SPLIT_KV == 1
    and CFG.MASK_FLAGS == MASK_CAUSAL
    and CFG.WINDOW_RIGHT == 0
    and not CFG.BOTTOM_RIGHT
)
_THD_MASKED_CORRECTION_HEAVY = CFG.THD_VARLEN and CFG.MASK_FLAGS != MASK_NONE and (CFG.DTYPE_QKV == 1 or (CFG.DTYPE_QKV == 0 and CFG.BOTTOM_RIGHT))
_THD_SWA_STORE_P_BEFORE_REDUCE = (
    CFG.THD_VARLEN
    and bool(CFG.MASK_FLAGS & MASK_SWA)
    and (CFG.DTYPE_QKV == 0 or CFG.WINDOW_LEFT + CFG.WINDOW_RIGHT >= CFG.TILES_Q * CFG.TILE_M * CFG.CTA_MMA + CFG.TILE_N - 2)
)
_E5_THD_WIDE_SWA_TREE_REDUCE = CFG.DTYPE_QKV == 1 and _THD_SWA_STORE_P_BEFORE_REDUCE
_E4_THD_WIDE_SWA_SEGMENTED_REDUCE = (
    CFG.DTYPE_QKV == 0 and _THD_SWA_STORE_P_BEFORE_REDUCE and CFG.WINDOW_LEFT + CFG.WINDOW_RIGHT >= CFG.TILES_Q * CFG.TILE_M * CFG.CTA_MMA + CFG.TILE_N - 2
)
_REUSE_BMM2_ISSUE_ELECTION = CFG.THD_VARLEN or (
    not CFG.BOTTOM_RIGHT and ((CFG.MASK_FLAGS == MASK_NONE and CFG.DTYPE_QKV == 0) or bool(CFG.MASK_FLAGS & MASK_SWA))
)

from cudnn.block_sparse_attention.csrc.utils.kernel_utils import ex2_emulation_2


def _row_reduction_pair_64_tree(vec64):
    paired_ty = _ir.VectorType.get([32, 2], T_.f32())
    paired = vector.shape_cast(paired_ty, vec64.ir_value())
    nodes = [vector.extract(paired, dynamic_position=[], static_position=[i]) for i in range(32)]
    while len(nodes) > 1:
        reduced = []
        for i in range(0, len(nodes), 4):
            group = nodes[i : i + 4]
            acc = group[0]
            for value in group[1:]:
                acc = arith.addf(acc, value)
            reduced.append(acc)
        nodes = reduced
    return cutlass.Vector(nodes[0], dtype=cutlass.Float32)


def _row_reduction_pair_64_segmented(vec64):
    paired_ty = _ir.VectorType.get([32, 2], T_.f32())
    paired = vector.shape_cast(paired_ty, vec64.ir_value())
    acc0 = vector.extract(paired, dynamic_position=[], static_position=[0])
    acc1 = vector.extract(paired, dynamic_position=[], static_position=[1])
    acc2 = vector.extract(paired, dynamic_position=[], static_position=[2])
    acc3 = vector.extract(paired, dynamic_position=[], static_position=[3])
    for i in range(4, 32, 4):
        acc0 = arith.addf(acc0, vector.extract(paired, dynamic_position=[], static_position=[i]))
        acc1 = arith.addf(acc1, vector.extract(paired, dynamic_position=[], static_position=[i + 1]))
        acc2 = arith.addf(acc2, vector.extract(paired, dynamic_position=[], static_position=[i + 2]))
        acc3 = arith.addf(acc3, vector.extract(paired, dynamic_position=[], static_position=[i + 3]))
    sum01 = arith.addf(acc0, acc1)
    sum23 = arith.addf(acc2, acc3)
    return cutlass.Vector(arith.addf(sum01, sum23), dtype=cutlass.Float32)


# Only the common dense CLC path has a single scheduler publisher.
# THD/predecode retains local schedulers and broadcast credits.
if not CFG.THD_VARLEN:
    from cudnn.frost.tile_dsl.scheduler import read_tile_id_arrive_on_leader as read_tile_id_arrive


@cute.jit
def _apply_padding_mask_if_needed(reg_s, kv_col_base, eff_seqlen_kv):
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
        )
    return result


def _max_abs_reduction(vec):
    maxima = [vec[i] for i in range(int(vec.shape[0]))]
    minima = list(maxima)
    while len(maxima) > 1:
        next_maxima = []
        next_minima = []
        for i in range(0, len(maxima), 4):
            max_group = maxima[i : i + 4]
            min_group = minima[i : i + 4]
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
    values = []
    for i in range(0, int(vec.shape[0]), 2):
        if not _E2E_ENABLED or (CFG.DTYPE_QKV == 1 and apply_mask):
            x = cute.math.exp2(vec[i], fastmath=True)
            y = cute.math.exp2(vec[i + 1], fastmath=True)
        elif CFG.DTYPE_QKV == 1 and i < 32:
            x, y = ex2_emulation_2(vec[i], vec[i + 1], poly_degree=2)
        elif CFG.DTYPE_QKV == 0 and i < 32 and i % 10 < 4:
            x, y = ex2_emulation_2(vec[i], vec[i + 1])
        else:
            x = cute.math.exp2(vec[i], fastmath=True)
            y = cute.math.exp2(vec[i + 1], fastmath=True)
        values.extend((x, y))
    return cutlass.Vector.from_elements(tuple(values), cutlass.Float32)


def _exp2_chunk0_e4_6pairs(vec):
    values = []
    for i in range(0, int(vec.shape[0]), 2):
        if _E2E_ENABLED and i < 30 and i % 10 < 4:
            x, y = ex2_emulation_2(vec[i], vec[i + 1])
        else:
            x = cute.math.exp2(vec[i], fastmath=True)
            y = cute.math.exp2(vec[i + 1], fastmath=True)
        values.extend((x, y))
    return cutlass.Vector.from_elements(tuple(values), cutlass.Float32)


def _exp2_mixed_late(vec):
    values = []
    for i in range(0, int(vec.shape[0]), 2):
        if _E2E_ENABLED and i >= 48:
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


# MXFP8 storage dtype dispatch — keyed off CFG.DTYPE_QKV (0=E4M3, 1=E5M2).
if CFG.DTYPE_QKV == 0:
    STORAGE_DTYPE = cutlass.Float8E4M3FN
elif CFG.DTYPE_QKV == 1:
    STORAGE_DTYPE = cutlass.Float8E5M2
else:
    raise ValueError(f"prefill_sdpa_mxfp8: DTYPE_QKV={CFG.DTYPE_QKV} not supported " f"(expected 0=E4M3 or 1=E5M2)")

# Q/K stay MXFP8.  The hybrid specialization changes only the P leg: P is
# retained in TMEM as BF16 and V is fetched/stored as BF16, so BMM2 is a
# non-block-scale BF16 MMA.  The Q/K SF machinery below remains unchanged.
P_STORAGE_DTYPE = cutlass.BFloat16 if CFG.PV_BF16 else STORAGE_DTYPE
# E4M3 P is cast as P * 2**P_CAST_LOG2_SCALE (config_common.E4M3_P_CAST_LOG2_SCALE) so a long row's
# small probabilities stay above the subnormal floor. The bias rides the exp offset and total_sum
# carries the same factor, so O_acc / total_sum cancels it; the published max is lowered to match,
# which keeps the LSE and the sink fold unchanged. A BF16 P is unbiased.
P_CAST_LOG2_SCALE = E4M3_P_CAST_LOG2_SCALE if CFG.DTYPE_QKV == 0 and not CFG.PV_BF16 else 0.0
DYNAMIC_SF_P: bool = CFG.DTYPE_QKV == 0 and not CFG.PV_BF16


def _p_cast_offset(row_max):
    return row_max - cutlass.Float32(P_CAST_LOG2_SCALE) if P_CAST_LOG2_SCALE else row_max


V_STORAGE_DTYPE = cutlass.BFloat16 if CFG.PV_BF16 else STORAGE_DTYPE

MMA_KIND = nvvm.MMABlockScaleKind.MXF8F6F4
SCALE_VEC_SIZE = nvvm.Tcgen05MMAScaleVecSize.BLOCK32

# SM100/Blackwell MXFP8: k_dim=0 = K=32 QMMA path (NOT the k_dim=1 K=64
# fast path, which is silently WRONG on Blackwell — cuda-kernels rules §16).
# BMM1 = TILE_K/32 k-steps, BMM2 = TILE_N/32 (both derive from _MXFP8_TILE_K_HW).
_MXFP8_K_DIM = 0
_MXFP8_TILE_K_HW = 32 if _MXFP8_K_DIM == 0 else 64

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
else:
    raise ValueError(f"prefill_sdpa_mxfp8: DTYPE_O={CFG.DTYPE_O} not supported " f"(expected 0=E4M3 / 1=E5M2 / 2=BF16 / 3=FP16)")


# MXFP8 SF constants — E8M0 scale factor, 32 elems share one SF.
BITS_PER_SF_ELEMENT = 8
BLOCK_SCALE_BLOCK_SIZE = 32
SF_BLOCK_DIM_NON_K = 128
SF_BLOCK_DIM_K = 4
SF_SWIZZLED_BLOCK_DIM_K = 16
SF_BYTES_PER_BLOCK = SF_BLOCK_DIM_NON_K * SF_BLOCK_DIM_K * BITS_PER_SF_ELEMENT // 8


def _round_up(a: int, b: int) -> int:
    return (a + b - 1) // b * b


# SF_NUM_BLOCKS_K: 2 (TILE_K=192 rounds to 256 in the SF layout).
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
SF_SMEM_SIZE_P = _round_up(CFG.TILE_M, 128) * CFG.TILE_N // BLOCK_SCALE_BLOCK_SIZE
SF_SMEM_SIZE_V = _round_up(CFG.TILE_O, 128) * CFG.TILE_N // BLOCK_SCALE_BLOCK_SIZE

# 0x7F = E8M0 representation of 2^0 = 1.0.
SF_CONST_VALUE = 0x7F


from cudnn.sdpa.fwd.kernels._common_blackwell import (
    make_split_helpers,
    store_fp32_partial_tile as _store_fp32_partial_tile,
    make_classic_bars,
    make_sdpa_helpers,
    assert_tile_n_supported,
    sanitize_mxfp8_thd_v_sf_padding,
    sanitize_mxfp8_v_sf_padding_pair,
    mxfp8_p_dynamic_shift,
    mxfp8_store_tmem_sf_p,
    mxfp8_scale_from_e8m0,
    mxfp8_unpack_alpha_pscale,
    mxfp8_e8m0_from_packed_alpha,
)

assert_tile_n_supported(CFG)


CGA_SIZE = CFG.CGA_M * CFG.CGA_N
CTA_GROUP_KIND = nvvm.CTAGroup.CTA_2 if CFG.CTA_MMA == 2 else nvvm.CTAGroup.CTA_1

qBufferElems = CFG.TILE_M * CFG.TILE_K
kBufferElems = CFG.TILE_N * CFG.TILE_K // CFG.CTA_MMA
vBufferElems = CFG.TILE_O * CFG.TILE_N // CFG.CTA_MMA
oBufferElems = CFG.TILE_M * CFG.TILE_O

qTmaTransactionBytes = qBufferElems * CFG.BPE * CFG.CTA_MMA
kTmaTransactionBytes = kBufferElems * CFG.BPE * CFG.CTA_MMA
vTmaTransactionBytes = vBufferElems * CFG.BPE_V * CFG.CTA_MMA

CGA_TILE_M = CFG.TILES_Q * CFG.TILE_M * CFG.CTA_MMA
# The adapter uses a machine-sized THD grid; the setup kernel publishes the
# live work-unit total and the first unit not covered by the initial grid.
THD_PERSISTENT = True
_SWA_ONE_SIDED_GEOMETRY = bool(
    (CFG.MASK_FLAGS & MASK_SWA)
    and (CFG.MASK_FLAGS & MASK_CAUSAL)
    and (not CFG.THD_VARLEN or CFG.DTYPE_QKV == 1)
    and CFG.WINDOW_LEFT + CFG.WINDOW_RIGHT >= CGA_TILE_M + CFG.TILE_N - 2
)


# SM100 is always cga2 → LPT reverse-row count in CGA-tile units.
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
_resolve_seqlen_kv = _sdpa_h.resolve_seqlen_kv
_resolve_seqlen_q = _sdpa_h.resolve_seqlen_q

# THD flat-grid decode, packed offsets, and runtime descriptor setup. The
# helpers fold to dense identity when THD is disabled.
from cudnn.sdpa.fwd.kernels.thd_origins import build_thd_origins, origin_map_ptr, origin_tensors, origin_tma_slice
from cudnn.frost.tile_dsl.thd import thd_port_origin, exit_if_dead_thd_cluster
from cudnn.sdpa.fwd.kernels.thd_helpers import (
    THD_SETUP_THREADS,
    build_thd_meta_o_kv_descs_kernel as _build_thd_meta_o_kv_descs_kernel,
    thd_decode_unit_prefix,
    TENSOR_MAP_QWORDS,
)

_TENSOR_MAP_QWORDS = TENSOR_MAP_QWORDS
_thd_tma_offsets = _sdpa_h.thd_tma_offsets
_thd_sf_tile_bases = _sdpa_h.thd_sf_tile_bases


@cute.jit
def _thd_decode_causal(linear_cta, seq_kv_lens_t, n_batch, n_qh, cta_in_pair):
    """THD unit decode for the padded top-left causal flavors.

    The prefix decode with the rows reversed (the diagonal-heavy tiles of a
    sequence come first); when a full group of four heads is available, the
    (head, tile) pair is re-interleaved so consecutive units sweep that group's
    diagonal tiles together.  Returns ``(q_super, head, batch)``; a unit past
    the live total keeps ``batch == n_batch``.
    """
    unit = linear_cta // cutlass.Int32(CFG.CGA_M)
    q_tile, batch, head = thd_decode_unit_prefix(
        cutlass.make_array_view(seq_kv_lens_t),
        n_batch,
        unit,
        n_qh,
        cutlass.Int32(CGA_TILE_M),
        True,
    )
    return q_tile * cutlass.Int32(CFG.CTA_MMA) + cta_in_pair, head, batch


@cute.jit
def _balance_dense_natural_q(q, n_q_supers):
    q_half = q // cutlass.Int32(2)
    balanced_q = q_half
    if q % cutlass.Int32(2) == cutlass.Int32(0):
        balanced_q = n_q_supers - cutlass.Int32(1) - q_half
    return balanced_q


@cute.jit
def _dispatch_decode_initial(bidx, bidy, bidz, cta_in_pair, n_q_supers, n_qh, n_batch, seq_kv_lens_t, qh_per_kh=None, seqlen_kv=None):
    if cutlass.const_expr(_THD_HEAVY_ROWS_FIRST):
        return _thd_decode_causal(bidx, seq_kv_lens_t, n_batch, n_qh, cta_in_pair)
    q, h, b = _sdpa_h.dispatch_decode_initial(bidx, bidy, bidz, cta_in_pair, n_q_supers, n_qh, n_batch, seq_kv_lens_t, qh_per_kh, seqlen_kv)
    if cutlass.const_expr(_DENSE_NATURAL_HEAVY_ROWS_FIRST):
        q = n_q_supers - cutlass.Int32(1) - q
    elif cutlass.const_expr(_DENSE_NATURAL_BALANCED_ROWS):
        q = _balance_dense_natural_q(q, n_q_supers)
    return q, h, b


@cute.jit
def _dispatch_decode_payload(t0, t1, cta_in_pair, n_q_supers, n_qh, n_batch, seq_kv_lens_t, qh_per_kh=None, seqlen_kv=None):
    if cutlass.const_expr(_THD_HEAVY_ROWS_FIRST):
        return _thd_decode_causal(t0, seq_kv_lens_t, n_batch, n_qh, cta_in_pair)
    q, h, b = _sdpa_h.dispatch_decode_payload(t0, t1, cta_in_pair, n_q_supers, n_qh, n_batch, seq_kv_lens_t, qh_per_kh, seqlen_kv)
    if cutlass.const_expr(_DENSE_NATURAL_HEAVY_ROWS_FIRST):
        q = n_q_supers - cutlass.Int32(1) - q
    elif cutlass.const_expr(_DENSE_NATURAL_BALANCED_ROWS):
        q = _balance_dense_natural_q(q, n_q_supers)
    return q, h, b


# MXFP8 scale-factor atoms group 128 rows from one head and cannot represent
# the interleaved row gather required by PackGQA without a repack pass.
if CFG.PACK_GQA:
    raise ValueError("prefill_d192_d128_mxfp8_sm100: PACK_GQA is unsupported (F8_128x4 sf_q atom is not TMA-gatherable at token granularity)")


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

PAGED_KV = bool(CFG.PAGED_KV)
# Replace the tail tile's fully padded V scale blocks before BMM2: THD, and the padded mask compiled against the scalar
# S_kv with no lengths buffer (kv_tail_mask).  Not in the BF16-PV build, which has no V scale slab (sV_SF aliases sK_SF).
SANITIZE_V_SF_TAIL: bool = (not CFG.PV_BF16) and (bool(CFG.THD_VARLEN) or ((CFG.MASK_FLAGS & MASK_PADDED) != 0 and not CFG.SEQ_KV_LENS_PRESENT))
PAGE_SIZE = CFG.PAGE_SIZE if PAGED_KV else 0
if PAGED_KV and PAGE_SIZE % CFG.TILE_N != 0:
    # A page holds whole 128-row F8_128x4 SF atoms (config_sm100 cannot tell MXFP8 from per-tensor FP8).
    raise ValueError(f"prefill_d192_d128_mxfp8_sm100: paged_kv needs page_size to be a multiple of {CFG.TILE_N}; got {PAGE_SIZE}")
TILES_PER_PAGE = PAGE_SIZE // CFG.TILE_N if PAGED_KV else 1
_decode_initial_split = _split_h.decode_initial_split
_decode_payload_split = _split_h.decode_payload_split
_bounds_for_tile_split = _split_h.bounds_for_tile_split
_nomask_range_split = _split_h.nomask_range_split
_partial_batch = _split_h.partial_batch

# E4M3 THD's scheduler warp decodes each four-word work payload once and
# publishes coordinates beside it so every pipeline role does not rescan the
# packed batch metadata. E5M2 keeps the original role-local decode because
# scheduler-side decode lengthens its measured critical path. Split-KV needs
# one additional decoded word when predecode is enabled.
_PREDECODE_THD_COORDS = CFG.THD_VARLEN and CFG.DTYPE_QKV == 0
SCHED_PAYLOAD_WORDS = 12 if _PREDECODE_THD_COORDS and SPLIT_KV > 1 else 8


class _PredecodedSched(NamedTuple):
    mb_scheduler: object
    mb_read_tile_id: object
    mb_decoded: object
    tile_id_smem: object
    initial_decoded_smem: object
    bidx_init: object
    bidy_init: object
    bidz_init: object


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
def _scheduler_warp_loop_thd_predecode(
    sched,
    sched_stages,
    is_cga_first_cta,
    cta_in_pair,
    n_q_supers,
    n_qh,
    n_batch,
    seq_kv_lens_tensor,
    seqlen_kv,
):
    meta = cutlass.make_array_view(seq_kv_lens_tensor)
    ctr_ptr = Pointer(seq_kv_lens_tensor.iterator.raw_ptr(), dtype=cutlass.Int32) + cutlass.Int32(4) * n_batch + cutlass.Int32(3)
    live_off = cutlass.Int32(4) * n_batch + cutlass.Int32(2)
    state = PipelineState.start()
    is_valid = cutlass.Int32(1)

    while is_valid > cutlass.Int32(0):
        wait(sched.mb_read_tile_id.subview(state.idx), state.phase)

        if cutlass.const_expr(CGA_SIZE > 1):
            if nvvm.elect_sync():
                arrive_expect_tx(sched.mb_scheduler.subview(state.idx), 16)

        if nvvm.elect_sync() and is_cga_first_cta:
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

        if nvvm.elect_sync():
            sched.tile_id_smem.subview(payload_base + cutlass.Int32(4)).store(q_super_idx)
            sched.tile_id_smem.subview(payload_base + cutlass.Int32(5)).store(head_idx)
            sched.tile_id_smem.subview(payload_base + cutlass.Int32(6)).store(batch_idx)
            sched.tile_id_smem.subview(payload_base + cutlass.Int32(7)).store(is_valid)
            if cutlass.const_expr(SPLIT_KV > 1):
                sched.tile_id_smem.subview(payload_base + cutlass.Int32(8)).store(split_idx)
            nvvm.mbarrier_arrive(sched.mb_decoded.subview(state.idx))

        state = advance(state, sched_stages)


@cute.jit
def _load_initial_coords(sched, bidx, bidy, bidz, cta_in_pair, n_q_supers, n_qh, n_batch, seq_kv_lens_tensor, seqlen_kv):
    if cutlass.const_expr(_PREDECODE_THD_COORDS):
        q_super_idx = cute.arch.make_warp_uniform(sched.initial_decoded_smem.subview(0).load())
        head_idx = cute.arch.make_warp_uniform(sched.initial_decoded_smem.subview(1).load())
        batch_idx = cute.arch.make_warp_uniform(sched.initial_decoded_smem.subview(2).load())
        split_idx = cutlass.Int32(0)
        if cutlass.const_expr(SPLIT_KV > 1):
            split_idx = cute.arch.make_warp_uniform(sched.initial_decoded_smem.subview(3).load())
        return q_super_idx, head_idx, batch_idx, split_idx
    return _decode_initial_split(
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


@cute.jit
def _load_next_coords(sched, sched_state, cta_in_pair, n_q_supers, n_qh, n_batch, seq_kv_lens_tensor, seqlen_kv):
    if cutlass.const_expr(_PREDECODE_THD_COORDS):
        wait(sched.mb_decoded.subview(sched_state.idx), sched_state.phase)
        decoded_base = sched_state.idx * cutlass.Int32(SCHED_PAYLOAD_WORDS) + cutlass.Int32(4)
        q_super_idx = cute.arch.make_warp_uniform(_read_predecoded_word(sched, decoded_base))
        head_idx = cute.arch.make_warp_uniform(_read_predecoded_word(sched, decoded_base + cutlass.Int32(1)))
        batch_idx = cute.arch.make_warp_uniform(_read_predecoded_word(sched, decoded_base + cutlass.Int32(2)))
        is_valid = cute.arch.make_warp_uniform(_read_predecoded_word(sched, decoded_base + cutlass.Int32(3)))
        split_idx = cutlass.Int32(0)
        if cutlass.const_expr(SPLIT_KV > 1):
            split_idx = cute.arch.make_warp_uniform(_read_predecoded_word(sched, decoded_base + cutlass.Int32(4)))
        return q_super_idx, head_idx, batch_idx, split_idx, is_valid

    wait(sched.mb_scheduler.subview(sched_state.idx), sched_state.phase)
    payload_base = sched_state.idx * cutlass.Int32(SCHED_PAYLOAD_WORDS)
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
    return q_super_idx, head_idx, batch_idx, split_idx, nxt_v & cutlass.Int32(1)


# Kernel TMEM layout: each logical P cross-inplaces the opposite S_acc tail
# (4:1 FP8 pack), while block-scale operands reuse transiently dead regions
# within the 512-column limit.  This lets the next score MMA issue before the
# preceding PV MMA, guarded by the softmax score-loaded handoff.
@dataclass(frozen=True)
class KernelTmemLayout:
    # Blackwell SM10.0 512-col TMEM cap.
    TOTAL_COLS: int = 512

    S0_OFF: int = 0
    S1_OFF: int = 128

    O0_OFF: int = 256
    O1_OFF: int = 384

    # Logical P0 occupies physical S_acc_1; logical P1 occupies S_acc_0.
    # BF16 P needs twice the TMEM footprint of FP8 P, so move each start back
    # by 32 columns without touching Q/K SF scratch at the slot heads.
    P0_OFF: int = 192 if CFG.PV_BF16 else 224
    P1_OFF: int = 64 if CFG.PV_BF16 else 96

    SF_HEAD_OFFSET: int = 8
    SF_AFTER_P_OFFSET: int = 32

    # --- MXFP8 SF operands.  512-col cap leaves no room above S∪O, so SF is
    # RELOADED every MMA into transiently-free scratch (all offsets derive from
    # SF_TMEM_COLS_*).
    #
    # Steady-state BMM1: SF_Q/K ping-pong into the OTHER sub-tile's S_acc lower
    # region, gated on that tile's softmax-LDTM-done (mb_softmax_ldtm_done):
    #   sub0 (writes S_acc_0) -> hides SF in S_acc_1 head; sub1 -> S_acc_0 head.
    SF_Q0_OFF: int = 128 + SF_HEAD_OFFSET  # 136
    SF_K0_OFF: int = 128 + SF_HEAD_OFFSET + SF_TMEM_COLS_Q  # 144
    SF_Q1_OFF: int = SF_HEAD_OFFSET  # 8
    SF_K1_OFF: int = SF_HEAD_OFFSET + SF_TMEM_COLS_Q  # 16
    # cc 10.0 prologue BMM1 scratch: O not yet accumulated -> the O_0 head is dead (the first BMM2 overwrites it
    # with accumulate=False); the mb_stats_read gate orders it after the previous tile's O drain.  cc 10.3 stages
    # the prologue SF in the steady-state S_acc scratch instead (see _mma_warp_group).
    SF_Q0_PRO_OFF: int = 256  # O_0 head
    SF_K0_PRO_OFF: int = 256 + SF_TMEM_COLS_Q  # 264
    SF_Q1_PRO_OFF: int = 256 + SF_TMEM_COLS_Q + SF_TMEM_COLS_K  # 272
    SF_K1_PRO_OFF: int = 256 + 2 * SF_TMEM_COLS_Q + SF_TMEM_COLS_K  # 280
    # BMM2 SF_P/V follow their cross-inplaced logical P operands.
    SF_P0_OFF: int = 128 + SF_AFTER_P_OFFSET  # 160
    SF_V0_OFF: int = 128 + SF_AFTER_P_OFFSET + SF_TMEM_COLS_P  # 164
    SF_P1_OFF: int = SF_AFTER_P_OFFSET  # 32
    SF_V1_OFF: int = SF_AFTER_P_OFFSET + SF_TMEM_COLS_P  # 36


LAYOUT = KernelTmemLayout()


_SWZ_ENUM = {128: 2, 64: 4, 32: 6}
SMEM_LAYOUT_Q = _SWZ_ENUM[CFG.Q_SWZ_BYTES]
SMEM_LAYOUT_K = _SWZ_ENUM[CFG.K_SWZ_BYTES]
SMEM_LAYOUT_V = _SWZ_ENUM[CFG.V_SWZ_BYTES]
SMEM_LAYOUT_O = _SWZ_ENUM[CFG.O_SWZ_BYTES]
SMEM_LAYOUT_QKO = SMEM_LAYOUT_Q

# SF SmemDesc layout: NONE=0 is real no-swizzle (NOT value 1 which is SWIZZLE_128B_ATOM_32B).
SMEM_LAYOUT_SF = 0
SF_LEADING_BYTE_OFFSET = 16
SF_STRIDE_BYTE_OFFSET = 128

_O_SWZ_B = {128: 3, 64: 2, 32: 1}[CFG.O_SWZ_BYTES]
_O_SMEM_SWIZZLE = cutlass.Swizzle(_O_SWZ_B, 4, 3)
LEADING_BYTE_OFFSET_QK = 0

_MMA_K_PV = CFG.TILE_K_HW_BMM2
STRIDE_BYTE_OFFSET_QK = 8 * CFG.Q_SWZ_BYTES

# leading_byte_offset = 0 when (TILE_O/CTA_MMA)/8 <= 8 else TILE_N*V_SWZ_BYTES
_CORE_MATRIX_ROWS = 8
_V_PC_COLS = CFG.TILE_O // CFG.CTA_MMA
LEADING_BYTE_OFFSET_PV = 0 if (_V_PC_COLS // _CORE_MATRIX_ROWS) <= 8 else CFG.TILE_N * CFG.V_SWZ_BYTES
STRIDE_BYTE_OFFSET_PV = 8 * CFG.V_SWZ_BYTES

NUM_KPHASES_PV = CFG.TILE_N // _MMA_K_PV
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
    amax_o_tensor: cute.Tensor,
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
    o_partial_f32: Optional[cute.Tensor] = None,
    block_table_tensor: Optional[cute.Tensor] = None,
    block_table_v_tensor: Optional[cute.Tensor] = None,
    thd_origins: Optional[cute.Tensor] = None,
) -> None:

    if cutlass.const_expr(SPLIT_KV > 1):
        _initialize_split_amax(amax_o_tensor)
    if cutlass.const_expr(thd_origins is not None):
        exit_if_dead_thd_cluster(seq_kv_lens_tensor, n_batch, CFG.CGA_M)
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    tidx, _, _ = cute.arch.thread_idx()

    bidx = cute.arch.block_idx()[0]
    bidy = cute.arch.block_idx()[1]
    bidz = cute.arch.block_idx()[2]

    sQ_raw = cutlass.Array(STORAGE_DTYPE, CFG.TILES_Q * qBufferElems, alignment=1024, space=cutlass.AddressSpace.smem)
    sK_raw = cutlass.Array(STORAGE_DTYPE, CFG.STAGES_KV * kBufferElems, alignment=1024, space=cutlass.AddressSpace.smem)
    sV_raw = cutlass.Array(V_STORAGE_DTYPE, CFG.STAGES_KV * vBufferElems, alignment=1024, space=cutlass.AddressSpace.smem)
    sO_raw = cutlass.Array(OUT_STORAGE_DTYPE, CFG.TILES_Q * oBufferElems, alignment=1024, space=cutlass.AddressSpace.smem)
    sStats_raw = cutlass.Array(
        cutlass.Float32,
        CFG.TILES_Q * 2 * CFG.TILE_M,
        alignment=128,
        space=cutlass.AddressSpace.smem,
    )

    # SF buffers sized in BYTES (uint8 storage).
    sQ_SF_raw = cutlass.Array(cutlass.Int8, CFG.TILES_Q * SF_SMEM_SIZE_Q, alignment=1024, space=cutlass.AddressSpace.smem)
    sK_SF_raw = cutlass.Array(cutlass.Int8, CFG.STAGES_KV * SF_SMEM_SIZE_K, alignment=1024, space=cutlass.AddressSpace.smem)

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
        tma_loads_per_tile=1,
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

    # SF SmemTiles: no-swizzle, leading=16, stride=128. TMA-LDG warp issues one 5-D bulk.tensor per slab.
    sQ_SF = SmemTile(
        base=sQ_SF_raw,
        elems_per_stage=SF_SMEM_SIZE_Q,
        stages=CFG.TILES_Q,
        leading_byte_offset=SF_LEADING_BYTE_OFFSET,
        stride_byte_offset=SF_STRIDE_BYTE_OFFSET,
        layout=SMEM_LAYOUT_SF,
    )
    sK_SF = SmemTile(
        base=sK_SF_raw,
        elems_per_stage=SF_SMEM_SIZE_K,
        stages=CFG.STAGES_KV,
        leading_byte_offset=SF_LEADING_BYTE_OFFSET,
        stride_byte_offset=SF_STRIDE_BYTE_OFFSET,
        layout=SMEM_LAYOUT_SF,
    )
    if cutlass.const_expr(CFG.PV_BF16):
        # BF16 BMM2 has no scale operands. Preserve the generic helper
        # signatures by borrowing Q/K SF tiles; hybrid code never reads them.
        sP_SF = sQ_SF
        sV_SF = sK_SF
    else:
        sP_SF_raw = cutlass.Array(cutlass.Int8, CFG.STAGES_KV * SF_SMEM_SIZE_P, alignment=1024, space=cutlass.AddressSpace.smem)
        sV_SF_raw = cutlass.Array(cutlass.Int8, CFG.STAGES_KV * SF_SMEM_SIZE_V, alignment=1024, space=cutlass.AddressSpace.smem)
        sP_SF = SmemTile(
            base=sP_SF_raw,
            elems_per_stage=SF_SMEM_SIZE_P,
            stages=CFG.STAGES_KV,
            leading_byte_offset=SF_LEADING_BYTE_OFFSET,
            stride_byte_offset=SF_STRIDE_BYTE_OFFSET,
            layout=SMEM_LAYOUT_SF,
        )
        sV_SF = SmemTile(
            base=sV_SF_raw,
            elems_per_stage=SF_SMEM_SIZE_V,
            stages=CFG.STAGES_KV,
            leading_byte_offset=SF_LEADING_BYTE_OFFSET,
            stride_byte_offset=SF_STRIDE_BYTE_OFFSET,
            layout=SMEM_LAYOUT_SF,
        )

    bars = make_classic_bars(CFG)

    # SM100 mxfp8-only cross-CTA barrier (not in the shared Bars NamedTuple):
    # softmax[sub] signals "S_acc[sub] LDTM into registers is done" so the leader
    # MMA may reload SF_Q/K into that tile's S_acc scratch (steady-state ping-pong).
    # Leader-waited (P8): both CTAs' softmax arrive_on_leader → init = CTA_MMA.
    mb_softmax_ldtm = cutlass.Array(cutlass.Int64, CFG.TILES_Q, alignment=16, space=cutlass.AddressSpace.smem)

    # Per-CTA one-way handoffs guarding cross-inplaced P stores.  Each score
    # stream publishes one token after its four softmax warps have completed
    # TMEM->register loads.  P0 consumes S1 tokens; P1 consumes S0 tokens one
    # phase later so next-S0 can issue before prior-P0V.
    mb_p_inplace = cutlass.Array(cutlass.Int64, CFG.TILES_Q, alignment=16, space=cutlass.AddressSpace.smem)

    tmem_ptr_i32 = cutlass.Array(cutlass.Int32, 1, alignment=16, space=cutlass.AddressSpace.smem)

    cta_id_x = cute.arch.block_idx_in_cluster() if cutlass.const_expr(CFG.CTA_MMA == 2) else cutlass.Int32(0)
    cta_in_pair = (cta_id_x & cutlass.Int32(1)) if cutlass.const_expr(CFG.CTA_MMA == 2) else cutlass.Int32(0)

    if cutlass.const_expr(_PREDECODE_THD_COORDS):
        sched = _PredecodedSched(
            **{
                "mb_scheduler": cutlass.Array(cutlass.Int64, CFG.SCHEDULER_STAGES, alignment=16, space=cutlass.AddressSpace.smem),
                "mb_read_tile_id": cutlass.Array(cutlass.Int64, CFG.SCHEDULER_STAGES, alignment=16, space=cutlass.AddressSpace.smem),
                "mb_decoded": cutlass.Array(cutlass.Int64, CFG.SCHEDULER_STAGES, alignment=16, space=cutlass.AddressSpace.smem),
                "tile_id_smem": cutlass.Array(cutlass.Int32, CFG.SCHEDULER_STAGES * SCHED_PAYLOAD_WORDS, alignment=16, space=cutlass.AddressSpace.smem),
                "initial_decoded_smem": cutlass.Array(cutlass.Int32, 4, alignment=16, space=cutlass.AddressSpace.smem),
                "bidx_init": bidx,
                "bidy_init": bidy,
                "bidz_init": bidz,
            }
        )
    else:
        sched = Sched(
            **{
                "mb_scheduler": cutlass.Array(cutlass.Int64, CFG.SCHEDULER_STAGES, alignment=16, space=cutlass.AddressSpace.smem),
                "mb_read_tile_id": cutlass.Array(cutlass.Int64, CFG.SCHEDULER_STAGES, alignment=16, space=cutlass.AddressSpace.smem),
                "tile_id_smem": cutlass.Array(cutlass.Int32, CFG.SCHEDULER_STAGES * SCHED_PAYLOAD_WORDS, alignment=16, space=cutlass.AddressSpace.smem),
                "bidx_init": bidx,
                "bidy_init": bidy,
                "bidz_init": bidz,
            }
        )

    # READ_TILE_ARRIVERS = 15 × CGA_M × CGA_N (softmax(8) + corr(4) + MMA + TMALDG + TMASTG).
    READ_TILE_ARRIVERS_TOTAL = ((CFG.SOFTMAX_WARPGROUPS * CFG.SOFTMAX_WG_WARPS) + CFG.CORRECTION_WARPS + 1 + 1 + 1) * CGA_SIZE

    if warp_idx == 0:
        if cutlass.const_expr(_PREDECODE_THD_COORDS):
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
                if cutlass.const_expr(_PREDECODE_THD_COORDS):
                    nvvm.mbarrier_init(sched.mb_decoded.subview(s), CFG.ONE_LANE)
            for qs in cutlass.range_constexpr(CFG.TILES_Q):
                # Leader-waited (P8): each softmax warp elect-arrives after its own
                # S_acc LDTM+wait → SOFTMAX_WG_WARPS arrives per CTA × CTA_MMA CTAs.
                nvvm.mbarrier_init(mb_softmax_ldtm.subview(qs), CFG.SOFTMAX_WG_WARPS * CFG.CTA_MMA)
                nvvm.mbarrier_init(mb_p_inplace.subview(qs), CFG.SOFTMAX_WG_WARPS)
            bars.mb_tmem_dealloc.init()
            bars.mb_empty_mainloop.init()
            if cutlass.const_expr(_PREDECODE_THD_COORDS):
                sched.initial_decoded_smem.subview(0).store(initial_q)
                sched.initial_decoded_smem.subview(1).store(initial_head)
                sched.initial_decoded_smem.subview(2).store(initial_batch)
                if cutlass.const_expr(SPLIT_KV > 1):
                    sched.initial_decoded_smem.subview(3).store(initial_split)

    # P_SF SMEM fill 0x7F (constant 1.0); MUST happen BEFORE cga_arrive so both peers see filled SMEM.
    if cutlass.const_expr(not CFG.PV_BF16 and not DYNAMIC_SF_P):
        SF_TOTAL_BYTES_P = SF_SMEM_SIZE_P * CFG.STAGES_KV
        _SF_P_ITERS = (SF_TOTAL_BYTES_P + CFG.THREADS_PER_CTA - 1) // CFG.THREADS_PER_CTA
        for _i in cutlass.range_constexpr(_SF_P_ITERS):
            _off = tidx + cutlass.Int32(_i * CFG.THREADS_PER_CTA)
            if _off < cutlass.Int32(SF_TOTAL_BYTES_P):
                sP_SF_raw.subview(_off).store(cutlass.Int8(0x7F))

    nvvm.fence_mbarrier_init()
    nvvm.barrier_cta_sync()

    if cutlass.const_expr(CFG.CTA_MMA == 2):
        cga_arrive()
        cga_wait()

    leader_cta_id = (cta_id_x & cutlass.Int32(~1 & 0xFFFFFFFF)) if cutlass.const_expr(CFG.CTA_MMA == 2) else cutlass.Int32(0)
    mcast_mask = (cutlass.Int32(3) << leader_cta_id) if cutlass.const_expr(CFG.CTA_MMA == 2) else cutlass.Int32(0)
    tma_mcast_mask = (cutlass.Int16(1) << cta_in_pair) if cutlass.const_expr(CFG.CTA_MMA == 2) else cutlass.Int16(0)
    # 0b11 delivers each peer's K_SF/V_SF half to BOTH peers' SMEM.
    sf_mcast_mask = cutlass.Int16(3) if cutlass.const_expr(CFG.CTA_MMA == 2) else cutlass.Int16(0)
    is_leader = cta_in_pair == cutlass.Int32(0)

    softmax_first_end = CFG.CORR_WARP_BASE if cutlass.const_expr(MERGE_SOFTMAX_WGS) else CFG.SOFTMAX_WG0_BASE + CFG.SOFTMAX_WG_WARPS
    # Service roles form one warpgroup and must release at one common
    # instruction before branching into MMA, load, store and scheduler.
    if warp_idx >= CFG.MMA_WARP_ID:
        nvvm.setmaxregister(CFG.OTHER_REGS, nvvm.SetMaxRegisterAction.DECREASE)

    if warp_idx >= CFG.SOFTMAX_WG0_BASE and warp_idx < softmax_first_end:
        if cutlass.const_expr(CFG.DTYPE_QKV == 1 and CFG.MASK_FLAGS == 0):
            nvvm.setmaxregister(200, nvvm.SetMaxRegisterAction.INCREASE)
        elif cutlass.const_expr(_THD_MASKED_CORRECTION_HEAVY):
            nvvm.setmaxregister(176, nvvm.SetMaxRegisterAction.INCREASE)
        elif cutlass.const_expr(CFG.DTYPE_QKV == 0 and CFG.MASK_FLAGS != 0):
            nvvm.setmaxregister(184 if CFG.THD_VARLEN else 192, nvvm.SetMaxRegisterAction.INCREASE)
        else:
            nvvm.setmaxregister(CFG.SOFTMAX_REGS, nvvm.SetMaxRegisterAction.INCREASE)
        if cutlass.const_expr(MERGE_SOFTMAX_WGS):
            sub_tile_id = (warp_idx - cutlass.Int32(CFG.SOFTMAX_WG0_BASE)) // cutlass.Int32(CFG.SOFTMAX_WG_WARPS)
        else:
            sub_tile_id = 0
        _softmax_warp_group(
            sub_tile_id=sub_tile_id,
            seqlen_q=seqlen_q,
            seqlen_kv=seqlen_kv,
            scale_log2=scale_softmax_log2,
            tmem_ptr_i32=tmem_ptr_i32,
            sQ=sQ,
            sStats_raw=sStats_raw,
            bars=bars,
            sched=sched,
            mb_softmax_ldtm=mb_softmax_ldtm,
            mb_p_inplace=mb_p_inplace,
            seq_kv_lens_tensor=seq_kv_lens_tensor,
            seq_q_lens_addr=seq_q_lens_addr,
            n_q_supers=n_q_supers,
            n_qh=n_qh,
            n_batch=n_batch,
            leader_cta_id=leader_cta_id,
            cta_in_pair=cta_in_pair,
        )

    elif warp_idx >= CFG.SOFTMAX_WG1_BASE and warp_idx < CFG.CORR_WARP_BASE:
        if cutlass.const_expr(CFG.DTYPE_QKV == 1 and CFG.MASK_FLAGS == 0):
            nvvm.setmaxregister(200, nvvm.SetMaxRegisterAction.INCREASE)
        elif cutlass.const_expr(_THD_MASKED_CORRECTION_HEAVY):
            nvvm.setmaxregister(176, nvvm.SetMaxRegisterAction.INCREASE)
        elif cutlass.const_expr(CFG.DTYPE_QKV == 0 and CFG.MASK_FLAGS != 0):
            nvvm.setmaxregister(184 if CFG.THD_VARLEN else 192, nvvm.SetMaxRegisterAction.INCREASE)
        else:
            nvvm.setmaxregister(CFG.SOFTMAX_REGS, nvvm.SetMaxRegisterAction.INCREASE)
        _softmax_warp_group(
            sub_tile_id=1,
            seqlen_q=seqlen_q,
            seqlen_kv=seqlen_kv,
            scale_log2=scale_softmax_log2,
            tmem_ptr_i32=tmem_ptr_i32,
            sQ=sQ,
            sStats_raw=sStats_raw,
            bars=bars,
            sched=sched,
            mb_softmax_ldtm=mb_softmax_ldtm,
            mb_p_inplace=mb_p_inplace,
            seq_kv_lens_tensor=seq_kv_lens_tensor,
            seq_q_lens_addr=seq_q_lens_addr,
            n_q_supers=n_q_supers,
            n_qh=n_qh,
            n_batch=n_batch,
            leader_cta_id=leader_cta_id,
            cta_in_pair=cta_in_pair,
        )

    elif warp_idx >= CFG.CORR_WARP_BASE and warp_idx < CFG.CORR_WARP_BASE + CFG.CORRECTION_WARPS:
        if cutlass.const_expr(CFG.DTYPE_QKV == 1 and CFG.MASK_FLAGS == 0):
            nvvm.setmaxregister(72, nvvm.SetMaxRegisterAction.DECREASE)
        elif cutlass.const_expr(_THD_MASKED_CORRECTION_HEAVY):
            nvvm.setmaxregister(120, nvvm.SetMaxRegisterAction.DECREASE)
        elif cutlass.const_expr(CFG.DTYPE_QKV == 0 and CFG.MASK_FLAGS != 0):
            nvvm.setmaxregister(104 if CFG.THD_VARLEN else 88, nvvm.SetMaxRegisterAction.DECREASE)
        else:
            nvvm.setmaxregister(CFG.CORRECTION_REGS, nvvm.SetMaxRegisterAction.DECREASE)
        _correction_warp_group(
            seqlen_q=seqlen_q,
            seqlen_kv=seqlen_kv,
            sO=sO,
            sStats_raw=sStats_raw,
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
            o_partial_f32=o_partial_f32,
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
                    mb_softmax_ldtm=mb_softmax_ldtm,
                    seq_kv_lens_tensor=seq_kv_lens_tensor,
                    seq_q_lens_addr=seq_q_lens_addr,
                    n_q_supers=n_q_supers,
                    n_qh=n_qh,
                    n_batch=n_batch,
                    mcast_mask=mcast_mask,
                    cta_in_pair=cta_in_pair,
                    leader_cta_id=leader_cta_id,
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
                mb_softmax_ldtm=mb_softmax_ldtm,
                seq_kv_lens_tensor=seq_kv_lens_tensor,
                seq_q_lens_addr=seq_q_lens_addr,
                n_q_supers=n_q_supers,
                n_qh=n_qh,
                n_batch=n_batch,
                mcast_mask=mcast_mask,
                cta_in_pair=cta_in_pair,
                leader_cta_id=leader_cta_id,
            )

    elif warp_idx == CFG.TMALDG_WARP_ID:
        nvvm.prefetch_tensormap(tma_q_desc.get_ptr())
        nvvm.prefetch_tensormap(tma_k_desc.get_ptr())
        nvvm.prefetch_tensormap(tma_v_desc.get_ptr())
        nvvm.prefetch_tensormap(tma_q_sf_desc.get_ptr())
        nvvm.prefetch_tensormap(tma_k_sf_desc.get_ptr())
        if cutlass.const_expr(not CFG.PV_BF16):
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
            o_desc_words=o_desc_words,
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
            seqlen_kv=seqlen_kv,
        )

    else:  # warp_idx == CFG.SCHED_WARP_ID
        is_cga_first_cta = cta_id_x == cutlass.Int32(0)
        if cutlass.const_expr(_PREDECODE_THD_COORDS):
            _scheduler_warp_loop_thd_predecode(
                sched,
                CFG.SCHEDULER_STAGES,
                is_cga_first_cta,
                cta_in_pair,
                n_q_supers,
                n_qh,
                n_batch,
                seq_kv_lens_tensor,
                seqlen_kv,
            )
        elif cutlass.const_expr(CFG.THD_VARLEN):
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

    if cutlass.const_expr(SANITIZE_V_SF_TAIL and CFG.CTA_MMA == 2):
        # The leader can sanitize V scales in its peer's shared slab after
        # that peer finishes its masked query rows. Retain the peer's storage
        # until all roles have finished their cross-CTA accesses.
        cga_arrive()
        cga_wait()


_kernel.set_name_prefix("cudnn")


# === Warp-group functions ===


@cute.jit
def _paged_page(block_table_tensor, batch_idx, slot, n_pages_b, first_page_b):
    """Slots past the live pages, or before the window's first page, read page -1 so TMA zero-fills instead of reading a stale page."""
    bt = cutlass.make_array_view(block_table_tensor)
    last_live = cute.math.max(n_pages_b - cutlass.Int32(1), cutlass.Int32(0))
    page_live = cutlass.Int32(bt[batch_idx, cute.math.min(slot, last_live)])
    in_range = (slot >= first_page_b) & (slot < n_pages_b)
    return cutlass.Int32(arith.select(in_range.ir_value(), page_live.ir_value(), cutlass.Int32(-1).ir_value()))


@cute.jit
def _kv_tile_coords(kv_tile, batch_idx, tma_batch, kv_seq_off, cu_sf_k_base, n_pages_b, first_page_b, block_table_tensor, block_table_v_tensor):
    """TMA coordinates of KV tile ``kv_tile``: (k_row, k_page, k_sf_tile, v_row, v_page, v_sf_tile).
    Dense graphs use the batch as the page."""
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
    o_desc_words,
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
    thd_origins: Optional[cute.Tensor] = None,
):
    """TMA-LDG warp — Q/K/V TMA loads + per-iter SF TMA loads.

    Under cga2: Q_SF — each peer pulls its own M-half (one peer in mcast),
    bytes route to leader via cta_group::2.  K_SF/V_SF — both peers
    cooperatively load HALF the slab each at peer-offset with sf_mcast_mask=3.
    """
    q_empty_phase = cutlass.Int32(1)
    kv_state = PipelineState.start(phase=1)

    # SF TMA handles 5-D (innermost = 128-B row); tma_load_tile auto-selects on coord_0.
    if cutlass.const_expr(thd_origins is not None):
        tma_q = lambda d, h, r, b: origin_tma_slice(o_desc_words, 1, n_batch, b, d, h, r)  # noqa: E731
        tma_k = lambda d, r, c, h, b: tma_slice_runtime_desc(origin_map_ptr(o_desc_words, 2, n_batch, b), d, r, c, h, cutlass.Int32(0))  # noqa: E731
        tma_v = lambda d, h, r, b: origin_tma_slice(o_desc_words, 3, n_batch, b, d, h, r)  # noqa: E731
    else:
        tma_q = GmemTileTma(tma_q_desc)
        if cutlass.const_expr(CFG.THD_VARLEN):
            # Clamp K/V to the packed KV total. The final sequence can otherwise
            # load the capacity tail, where 0 * NaN would poison BMM2.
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

    q_super_idx, head_idx, batch_idx, split_idx = _load_initial_coords(
        sched,
        sched.bidx_init,
        sched.bidy_init,
        sched.bidz_init,
        cta_in_pair,
        n_q_supers,
        n_qh,
        n_batch,
        seq_kv_lens_tensor,
        seqlen_kv,
    )
    # GQA: K/V indexed by kv-head.
    kv_head_idx = cute.arch.make_warp_uniform(head_idx // qh_per_kh)
    q_row_base = cute.arch.make_warp_uniform(q_super_idx * cutlass.Int32(CFG.TILES_Q * CFG.TILE_M))
    # THD packed-tensor seq offsets (fold to (0,0,batch_idx) dense); SF-tile bases
    # fold to (0,0) dense.
    q_seq_off, kv_seq_off, tma_batch = _thd_tma_offsets(seq_kv_lens_tensor, batch_idx, n_batch)
    if cutlass.const_expr(thd_origins is not None):
        # Sequence-local data maps do not change logical SF coordinates.
        q_seq_off, kv_seq_off = cutlass.Int32(0), cutlass.Int32(0)
    cu_sf_q_base, cu_sf_k_base = _thd_sf_tile_bases(seq_kv_lens_tensor, batch_idx, n_batch)

    if cutlass.const_expr(CFG.MASK_FLAGS == 0 and SPLIT_KV == 1):
        kv_left = cutlass.Int32(0)
        kv_right = seqlen_kv // cutlass.Int32(CFG.TILE_N)
    elif cutlass.const_expr(CFG.MASK_FLAGS == 0):
        kv_left, kv_right = _nomask_range_split(seqlen_kv, split_idx)
    else:
        eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
        eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
        bounds_init = _bounds_for_tile_split(q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx, split_idx, qh_per_kh)
        kv_left = bounds_init.left
        kv_right = bounds_init.right

    # eff_seqlen_kv exists here because PAGED_KV implies MASK_PADDED.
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
    V_SF_EXPECT_BYTES = 0 if CFG.PV_BF16 else SF_SMEM_SIZE_V * CFG.CTA_MMA

    while is_valid_tile > cutlass.Int32(0):
        if cutlass.const_expr(thd_origins is not None):
            for kind in cutlass.range_constexpr(1, 4):
                tma_tensormap_acquire(origin_map_ptr(o_desc_words, kind, n_batch, batch_idx))
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE, predicated=PREDICATED_CREDIT_ARRIVE)

        # Empty-kv tile: MMA's empty-mainloop branch handles the matching mbar phases.
        if cutlass.const_expr(MAY_BE_EMPTY) and (kv_right <= kv_left):
            pass
        else:
            q_sf_tile_base = q_row_base // cutlass.Int32(CFG.TILE_M)
            k_row, k_page, k_sf_tile, v_row, v_page, v_sf_tile = _kv_tile_coords(
                kv_left, batch_idx, tma_batch, kv_seq_off, cu_sf_k_base, n_pages_b, first_page_b, block_table_tensor, block_table_v_tensor
            )

            # Prologue: Q[0] / K[first] / Q[1] / V[first] interleaved.
            bars.mb_q_empty[0].wait(q_empty_phase)
            if cutlass.const_expr(CFG.CTA_MMA == 2):
                if is_leader:
                    if nvvm.elect_sync():
                        bars.mb_q_full[0].arrive(n_bytes=qTmaTransactionBytes + Q_SF_EXPECT_BYTES)
            else:
                if nvvm.elect_sync():
                    bars.mb_q_full[0].arrive(n_bytes=qTmaTransactionBytes + Q_SF_EXPECT_BYTES)
            tma_load_tile(
                sQ[0],
                tma_q(
                    cutlass.Int32(0),
                    head_idx,
                    q_row_base + cutlass.Int32(0 * CFG.TILE_M) + q_seq_off,
                    batch_idx if cutlass.const_expr(thd_origins is not None) else tma_batch,
                ),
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

            bars.mb_k_empty[kv_state.idx].wait(kv_state.phase)
            if cutlass.const_expr(CFG.CTA_MMA == 2):
                if cutlass.const_expr(CFG.DTYPE_QKV == 1 and CFG.MASK_FLAGS == MASK_NONE):
                    bars.mb_k_full[kv_state.idx].arrive(
                        n_bytes=kTmaTransactionBytes + K_SF_EXPECT_BYTES,
                        pred=is_leader & nvvm.elect_sync(),
                    )
                else:
                    if is_leader:
                        if nvvm.elect_sync():
                            bars.mb_k_full[kv_state.idx].arrive(n_bytes=kTmaTransactionBytes + K_SF_EXPECT_BYTES)
            else:
                if nvvm.elect_sync():
                    bars.mb_k_full[kv_state.idx].arrive(n_bytes=kTmaTransactionBytes + K_SF_EXPECT_BYTES)
            tma_load_tile(
                sK[kv_state.idx],
                tma_k(
                    cutlass.Int32(0),
                    k_row + K_ROW_OFFSET_PEER,
                    cutlass.Int32(0),
                    kv_head_idx,
                    batch_idx if cutlass.const_expr(thd_origins is not None) else k_page,
                ),
                bars.mb_k_full[kv_state.idx].smem_ptr,
                cta_group=CFG.CTA_MMA,
                mcast_mask=tma_mcast_mask,
                acquire=False,
            )
            tma_load_tile(
                sK_SF[kv_state.idx].shifted(k_sf_peer_off),
                tma_k_sf(k_sf_peer_row, k_sf_tile, kv_head_idx, k_page, coord_0=cutlass.Int32(0)),
                bars.mb_k_full[kv_state.idx].smem_ptr,
                cta_group=CFG.CTA_MMA,
                mcast_mask=sf_mcast_mask,
            )

            bars.mb_q_empty[1].wait(q_empty_phase)
            if cutlass.const_expr(CFG.CTA_MMA == 2):
                if is_leader:
                    if nvvm.elect_sync():
                        bars.mb_q_full[1].arrive(n_bytes=qTmaTransactionBytes + Q_SF_EXPECT_BYTES)
            else:
                if nvvm.elect_sync():
                    bars.mb_q_full[1].arrive(n_bytes=qTmaTransactionBytes + Q_SF_EXPECT_BYTES)
            tma_load_tile(
                sQ[1],
                tma_q(
                    cutlass.Int32(0),
                    head_idx,
                    q_row_base + cutlass.Int32(1 * CFG.TILE_M) + q_seq_off,
                    batch_idx if cutlass.const_expr(thd_origins is not None) else tma_batch,
                ),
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

            bars.mb_v_empty[kv_state.idx].wait(kv_state.phase)
            if cutlass.const_expr(CFG.CTA_MMA == 2):
                if is_leader:
                    if nvvm.elect_sync():
                        bars.mb_v_full[kv_state.idx].arrive(n_bytes=vTmaTransactionBytes + V_SF_EXPECT_BYTES)
            else:
                if nvvm.elect_sync():
                    bars.mb_v_full[kv_state.idx].arrive(n_bytes=vTmaTransactionBytes + V_SF_EXPECT_BYTES)
            tma_load_tile(
                sV[kv_state.idx],
                tma_v(V_COL_OFFSET_PEER, kv_head_idx, v_row, batch_idx if cutlass.const_expr(thd_origins is not None) else v_page),
                bars.mb_v_full[kv_state.idx].smem_ptr,
                cta_group=CFG.CTA_MMA,
                mcast_mask=tma_mcast_mask,
                acquire=False,
            )
            if cutlass.const_expr(not CFG.PV_BF16):
                tma_load_tile(
                    sV_SF[kv_state.idx].shifted(v_sf_peer_off),
                    tma_v_sf(v_sf_peer_row, v_sf_tile, kv_head_idx, v_page, coord_0=cutlass.Int32(0)),
                    bars.mb_v_full[kv_state.idx].smem_ptr,
                    cta_group=CFG.CTA_MMA,
                    mcast_mask=sf_mcast_mask,
                )
            kv_state = advance(kv_state, CFG.STAGES_KV)

            for kv_loop in cutlass.range(kv_left + cutlass.Int32(1), kv_right, 1, unroll=2):
                k_row, k_page, k_sf_tile, v_row, v_page, v_sf_tile = _kv_tile_coords(
                    kv_loop, batch_idx, tma_batch, kv_seq_off, cu_sf_k_base, n_pages_b, first_page_b, block_table_tensor, block_table_v_tensor
                )

                bars.mb_k_empty[kv_state.idx].wait(kv_state.phase)
                if cutlass.const_expr(CFG.CTA_MMA == 2):
                    if cutlass.const_expr(CFG.DTYPE_QKV == 1 and CFG.MASK_FLAGS == MASK_NONE):
                        bars.mb_k_full[kv_state.idx].arrive(
                            n_bytes=kTmaTransactionBytes + K_SF_EXPECT_BYTES,
                            pred=is_leader & nvvm.elect_sync(),
                        )
                    else:
                        if is_leader:
                            if nvvm.elect_sync():
                                bars.mb_k_full[kv_state.idx].arrive(n_bytes=kTmaTransactionBytes + K_SF_EXPECT_BYTES)
                else:
                    if nvvm.elect_sync():
                        bars.mb_k_full[kv_state.idx].arrive(n_bytes=kTmaTransactionBytes + K_SF_EXPECT_BYTES)
                tma_load_tile(
                    sK[kv_state.idx],
                    tma_k(
                        cutlass.Int32(0),
                        k_row + K_ROW_OFFSET_PEER,
                        cutlass.Int32(0),
                        kv_head_idx,
                        batch_idx if cutlass.const_expr(thd_origins is not None) else k_page,
                    ),
                    bars.mb_k_full[kv_state.idx].smem_ptr,
                    cta_group=CFG.CTA_MMA,
                    mcast_mask=tma_mcast_mask,
                    acquire=False,
                )
                tma_load_tile(
                    sK_SF[kv_state.idx].shifted(k_sf_peer_off),
                    tma_k_sf(k_sf_peer_row, k_sf_tile, kv_head_idx, k_page, coord_0=cutlass.Int32(0)),
                    bars.mb_k_full[kv_state.idx].smem_ptr,
                    cta_group=CFG.CTA_MMA,
                    mcast_mask=sf_mcast_mask,
                )

                bars.mb_v_empty[kv_state.idx].wait(kv_state.phase)
                if cutlass.const_expr(CFG.CTA_MMA == 2):
                    if cutlass.const_expr(CFG.DTYPE_QKV == 1 and CFG.MASK_FLAGS == MASK_NONE):
                        bars.mb_v_full[kv_state.idx].arrive(
                            n_bytes=vTmaTransactionBytes + V_SF_EXPECT_BYTES,
                            pred=is_leader & nvvm.elect_sync(),
                        )
                    else:
                        if is_leader:
                            if nvvm.elect_sync():
                                bars.mb_v_full[kv_state.idx].arrive(n_bytes=vTmaTransactionBytes + V_SF_EXPECT_BYTES)
                else:
                    if nvvm.elect_sync():
                        bars.mb_v_full[kv_state.idx].arrive(n_bytes=vTmaTransactionBytes + V_SF_EXPECT_BYTES)
                tma_load_tile(
                    sV[kv_state.idx],
                    tma_v(V_COL_OFFSET_PEER, kv_head_idx, v_row, batch_idx if cutlass.const_expr(thd_origins is not None) else v_page),
                    bars.mb_v_full[kv_state.idx].smem_ptr,
                    cta_group=CFG.CTA_MMA,
                    mcast_mask=tma_mcast_mask,
                    acquire=False,
                )
                if cutlass.const_expr(not CFG.PV_BF16):
                    tma_load_tile(
                        sV_SF[kv_state.idx].shifted(v_sf_peer_off),
                        tma_v_sf(v_sf_peer_row, v_sf_tile, kv_head_idx, v_page, coord_0=cutlass.Int32(0)),
                        bars.mb_v_full[kv_state.idx].smem_ptr,
                        cta_group=CFG.CTA_MMA,
                        mcast_mask=sf_mcast_mask,
                    )

                kv_state = advance(kv_state, CFG.STAGES_KV)

        nvvm.bar_warp_sync(cute.arch.FULL_MASK)

        q_super_idx, head_idx, batch_idx, split_idx, is_valid_tile = _load_next_coords(
            sched,
            sched_state,
            cta_in_pair,
            n_q_supers,
            n_qh,
            n_batch,
            seq_kv_lens_tensor,
            seqlen_kv,
        )
        kv_head_idx = cute.arch.make_warp_uniform(head_idx // qh_per_kh)
        q_row_base = cute.arch.make_warp_uniform(q_super_idx * cutlass.Int32(CFG.TILES_Q * CFG.TILE_M))
        q_seq_off, kv_seq_off, tma_batch = _thd_tma_offsets(seq_kv_lens_tensor, batch_idx, n_batch)
        if cutlass.const_expr(thd_origins is not None):
            # Sequence-local data maps do not change logical SF coordinates.
            q_seq_off, kv_seq_off = cutlass.Int32(0), cutlass.Int32(0)
        cu_sf_q_base, cu_sf_k_base = _thd_sf_tile_bases(seq_kv_lens_tensor, batch_idx, n_batch)
        sched_state = advance(sched_state, CFG.SCHEDULER_STAGES)
        if cutlass.const_expr(CFG.MASK_FLAGS == 0 and SPLIT_KV > 1):
            kv_left, kv_right = _nomask_range_split(seqlen_kv, split_idx)
        elif cutlass.const_expr(CFG.MASK_FLAGS != 0):
            eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
            eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
            bounds_next = _bounds_for_tile_split(q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx, split_idx, qh_per_kh)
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
):
    """TMA-STG warp — O SMEM→GMEM store."""
    o_full_phase = cutlass.Int32(0)

    tma_o = GmemTileTma(tma_o_desc)

    q_super_idx, head_idx, batch_idx, split_idx = _load_initial_coords(
        sched,
        sched.bidx_init,
        sched.bidy_init,
        sched.bidz_init,
        cta_in_pair,
        n_q_supers,
        n_qh,
        n_batch,
        seq_kv_lens_tensor,
        seqlen_kv,
    )
    is_valid_tile = cutlass.Int32(1)
    sched_state = PipelineState.start()

    while is_valid_tile > cutlass.Int32(0):
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE, predicated=PREDICATED_CREDIT_ARRIVE)

        q_row_base = q_super_idx * cutlass.Int32(CFG.TILES_Q * CFG.TILE_M)
        o_batch = _partial_batch(batch_idx, split_idx, n_batch)

        for qs in cutlass.range_constexpr(CFG.TILES_Q):
            bars.mb_o_full[qs].wait(o_full_phase)
            # fp32 partials wrote the workspace directly, so nothing is staged
            # to copy.  Skip ONLY the store: the arrive below and any QO_ALIAS
            # handshake after it must still run, or this warp laps the loader
            # and the parity waits deadlock.
            if cutlass.const_expr(not _FP32_PARTIALS):
                # O TMA params follow O's swizzle, NOT V's — required when V_SWZ_B != O_SWZ_B.
                if cutlass.const_expr(CFG.THD_VARLEN):
                    # The setup kernel built one packed-O descriptor per live
                    # sequence. Dead envelope units use batch == n_batch and skip.
                    if batch_idx < n_batch:
                        o_desc_ptr = (o_desc_words.iterator.raw_ptr() + batch_idx * cutlass.Int32(_TENSOR_MAP_QWORDS)).tospace(cutlass.AddressSpace.generic)
                        o_slice = tma_slice_runtime_desc(o_desc_ptr, cutlass.Int32(0), head_idx, q_row_base + cutlass.Int32(qs * CFG.TILE_M), cutlass.Int32(0))
                        # All Q slabs of this work item share an immutable O map.
                        tma_store_tile(sO[qs], o_slice, acquire=(qs == 0))
                else:
                    tma_store_tile(
                        sO[qs],
                        tma_o(cutlass.Int32(0), head_idx, q_row_base + cutlass.Int32(qs * CFG.TILE_M), o_batch),
                    )

                tma_store_commit()
                tma_store_wait(0)

            bars.mb_o_empty[qs].arrive()

        o_full_phase = o_full_phase ^ 1

        q_super_idx, head_idx, batch_idx, split_idx, is_valid_tile = _load_next_coords(
            sched,
            sched_state,
            cta_in_pair,
            n_q_supers,
            n_qh,
            n_batch,
            seq_kv_lens_tensor,
            seqlen_kv,
        )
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
    tmem_alloc(tmem_ptr_i32, LAYOUT.TOTAL_COLS, CTA_GROUP_KIND)
    nvvm.barrier_cta_arrive(1, 32 * (CFG.SOFTMAX_WARPGROUPS * CFG.SOFTMAX_WG_WARPS + 1))
    nvvm.barrier_cta_arrive(2, 32 * (CFG.CORRECTION_WARPS + 1))

    is_valid_tile = cutlass.Int32(1)
    sched_state = PipelineState.start()
    while is_valid_tile > cutlass.Int32(0):
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE, predicated=PREDICATED_CREDIT_ARRIVE)
        wait(sched.mb_scheduler.subview(sched_state.idx), sched_state.phase)
        _nq, _nh, nxt_v = read_clc_payload(sched, sched_state.idx * cutlass.Int32(SCHED_PAYLOAD_WORDS))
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
    tmem_ptr_i32,
    bars,
    sched,
    mb_softmax_ldtm,
    seq_kv_lens_tensor,
    seq_q_lens_addr,
    n_q_supers,
    n_qh,
    n_batch,
    mcast_mask,
    cta_in_pair,
    leader_cta_id,
):
    """Leader MMA warp — block-scale MMA stream for BMM1 + BMM2.

    Per-iter copy_sf into SF TMEM tiles ahead of each mma; P_SF tile is
    populated once at warp start (constant 1.0).  The inner loop covers
    SF_NUM_BLOCKS_K K-blocks.
    """
    tmem_alloc(tmem_ptr_i32, LAYOUT.TOTAL_COLS, CTA_GROUP_KIND)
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
    bmm2_desc = bmm1_desc
    if cutlass.const_expr(CFG.PV_BF16):
        idesc_pv = prims.Tcgen05InstrDesc.build(
            c_dtype=cutlass.Float32,
            a_dtype=cutlass.BFloat16,
            b_dtype=cutlass.BFloat16,
            n_dim=CFG.TILE_O,
            m_dim=CFG.TILE_M * CFG.CTA_MMA,
            b_major=1,
        )
        bmm2_desc = MmaDesc(
            M=CFG.TILE_M * CFG.CTA_MMA,
            N=CFG.TILE_O,
            K=CFG.TILE_N,
            bpe_a=2,
            bpe_b=2,
            tile_k_hw=CFG.TILE_K_HW_BMM2,
            btranspose=True,
            k_subtile=CFG.V_SWZ_BYTES // CFG.BPE_V,
            cta_group=CFG.CTA_MMA,
            idesc=idesc_pv,
            kind=nvvm.Tcgen05MMAKind.F16,
        )
    else:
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

    # SF TMEM scratch (Blackwell 512-col cap → SF reloaded every MMA, cuDNN
    # ping-pong): steady BMM1 SF_Q/K in the OTHER sub-tile's S_acc lower region;
    # prologue BMM1 SF_Q/K in the (dead) O region; BMM2 SF_P/V per sub-tile.
    tmem_SF_Q0 = tmem_raw.subview(LAYOUT.SF_Q0_OFF)  # sub0 steady (S_acc_1)
    tmem_SF_K0 = tmem_raw.subview(LAYOUT.SF_K0_OFF)
    tmem_SF_Q1 = tmem_raw.subview(LAYOUT.SF_Q1_OFF)  # sub1 steady (S_acc_0)
    tmem_SF_K1 = tmem_raw.subview(LAYOUT.SF_K1_OFF)
    # Prologue SF scratch: cc 10.3 the steady-state S_acc scratch (the port), cc 10.0 the dead O_0 head (develop).
    tmem_SF_Q0_pro = tmem_SF_Q0 if FUSED_LDTM_STAT else tmem_raw.subview(LAYOUT.SF_Q0_PRO_OFF)
    tmem_SF_K0_pro = tmem_SF_K0 if FUSED_LDTM_STAT else tmem_raw.subview(LAYOUT.SF_K0_PRO_OFF)
    tmem_SF_Q1_pro = tmem_SF_Q1 if FUSED_LDTM_STAT else tmem_raw.subview(LAYOUT.SF_Q1_PRO_OFF)
    tmem_SF_K1_pro = tmem_SF_K1 if FUSED_LDTM_STAT else tmem_raw.subview(LAYOUT.SF_K1_PRO_OFF)
    tmem_SF_P0 = tmem_raw.subview(LAYOUT.SF_P0_OFF)
    tmem_SF_V0 = tmem_raw.subview(LAYOUT.SF_V0_OFF)
    tmem_SF_P1 = tmem_raw.subview(LAYOUT.SF_P1_OFF)
    tmem_SF_V1 = tmem_raw.subview(LAYOUT.SF_V1_OFF)

    # Trace-time UTCCP macros (emit IR at the call site; caller elect-gates).
    def _utccp_bmm1_sf(tmem_sf_q, tmem_sf_k, smem_desc_q, smem_desc_k):
        # D192 has two 128-wide SF blocks after padding the K extent to 256.
        for _sf_k in cutlass.range_constexpr(SF_NUM_BLOCKS_K):
            nvvm.tcgen05_cp(
                nvvm.Tcgen05CpShape.SHAPE_32X128B,
                tmem_sf_q.subview(_sf_k * SF_REGISTERS_PER_BLOCK),
                smem_desc_q + _sf_k * (SF_BYTES_PER_BLOCK // 16),
                group=CTA_GROUP_KIND,
                multicast=nvvm.Tcgen05CpMulticast.WARPX4,
            )
            nvvm.tcgen05_cp(
                nvvm.Tcgen05CpShape.SHAPE_32X128B,
                tmem_sf_k.subview(_sf_k * SF_REGISTERS_PER_BLOCK),
                smem_desc_k + _sf_k * (SF_BYTES_PER_BLOCK // 16),
                group=CTA_GROUP_KIND,
                multicast=nvvm.Tcgen05CpMulticast.WARPX4,
            )

    def _utccp_bmm1_sf_block(tmem_sf_q, tmem_sf_k, smem_desc_q, smem_desc_k, sf_block: int):
        nvvm.tcgen05_cp(
            nvvm.Tcgen05CpShape.SHAPE_32X128B,
            tmem_sf_q.subview(sf_block * SF_REGISTERS_PER_BLOCK),
            smem_desc_q + sf_block * (SF_BYTES_PER_BLOCK // 16),
            group=CTA_GROUP_KIND,
            multicast=nvvm.Tcgen05CpMulticast.WARPX4,
        )
        nvvm.tcgen05_cp(
            nvvm.Tcgen05CpShape.SHAPE_32X128B,
            tmem_sf_k.subview(sf_block * SF_REGISTERS_PER_BLOCK),
            smem_desc_k + sf_block * (SF_BYTES_PER_BLOCK // 16),
            group=CTA_GROUP_KIND,
            multicast=nvvm.Tcgen05CpMulticast.WARPX4,
        )

    def _launch_bmm1(
        bmm1_desc_arg,
        desc_q,
        desc_k,
        tmem_s,
        tmem_sf_q,
        tmem_sf_k,
        smem_desc_q_sf,
        smem_desc_k_sf,
        interleave_bmm2_sf=False,
        interleave_bmm2_p_sf=False,
        tmem_sf_p=None,
        tmem_sf_v=None,
        smem_desc_p_sf=None,
        smem_desc_v_sf=None,
    ):
        if cutlass.const_expr(SF_NUM_BLOCKS_K == 2):
            first_k_count = 1 if cutlass.const_expr(CFG.DTYPE_QKV == 0 and CFG.MASK_FLAGS != 0) else SF_BLOCK_DIM_K
            # Block 0 covers the first four K steps.  E4 causal gives block 1
            # extra lead time; other paths delay it to the exact-use frontier.
            if nvvm.elect_sync():
                _utccp_bmm1_sf_block(tmem_sf_q, tmem_sf_k, smem_desc_q_sf, smem_desc_k_sf, 0)
            mma_ss(
                bmm1_desc_arg,
                desc_q,
                desc_k,
                tmem_s,
                tmem_sf_a=tmem_sf_q,
                tmem_sf_b=tmem_sf_k,
                k_count=first_k_count,
            )
            if cutlass.const_expr(interleave_bmm2_sf):
                if nvvm.elect_sync():
                    _utccp_bmm2_sf(tmem_sf_p, tmem_sf_v, smem_desc_p_sf, smem_desc_v_sf)
            if cutlass.const_expr(interleave_bmm2_p_sf):
                if nvvm.elect_sync():
                    _utccp_bmm2_p_sf(tmem_sf_p, smem_desc_p_sf)
            if nvvm.elect_sync():
                _utccp_bmm1_sf_block(tmem_sf_q, tmem_sf_k, smem_desc_q_sf, smem_desc_k_sf, 1)
            mma_ss(
                bmm1_desc_arg,
                desc_q,
                desc_k,
                tmem_s,
                tmem_sf_a=tmem_sf_q,
                tmem_sf_b=tmem_sf_k,
                accumulate=True,
                k_start=first_k_count,
                k_count=bmm1_desc_arg.num_k_steps - first_k_count,
            )
        else:
            if nvvm.elect_sync():
                _utccp_bmm1_sf(tmem_sf_q, tmem_sf_k, smem_desc_q_sf, smem_desc_k_sf)
            mma_ss(
                bmm1_desc_arg,
                desc_q,
                desc_k,
                tmem_s,
                tmem_sf_a=tmem_sf_q,
                tmem_sf_b=tmem_sf_k,
            )

    def _utccp_bmm2_sf(tmem_sf_p, tmem_sf_v, smem_desc_p, smem_desc_v):
        # SF_P is written directly by softmax when DYNAMIC_SF_P; SF_V is per-kv-tile.
        # desc_P_SF_0 passed explicitly (DSL-value closure capture is unstaged).
        if cutlass.const_expr(not CFG.PV_BF16):
            if cutlass.const_expr(not DYNAMIC_SF_P):
                nvvm.tcgen05_cp(nvvm.Tcgen05CpShape.SHAPE_32X128B, tmem_sf_p, smem_desc_p, group=CTA_GROUP_KIND, multicast=nvvm.Tcgen05CpMulticast.WARPX4)
            nvvm.tcgen05_cp(nvvm.Tcgen05CpShape.SHAPE_32X128B, tmem_sf_v, smem_desc_v, group=CTA_GROUP_KIND, multicast=nvvm.Tcgen05CpMulticast.WARPX4)

    def _utccp_bmm2_p_sf(tmem_sf_p, smem_desc_p):
        if cutlass.const_expr(not CFG.PV_BF16 and not DYNAMIC_SF_P):
            nvvm.tcgen05_cp(nvvm.Tcgen05CpShape.SHAPE_32X128B, tmem_sf_p, smem_desc_p, group=CTA_GROUP_KIND, multicast=nvvm.Tcgen05CpMulticast.WARPX4)

    def _utccp_bmm2_v_sf(tmem_sf_v, smem_desc_v):
        if cutlass.const_expr(not CFG.PV_BF16):
            nvvm.tcgen05_cp(nvvm.Tcgen05CpShape.SHAPE_32X128B, tmem_sf_v, smem_desc_v, group=CTA_GROUP_KIND, multicast=nvvm.Tcgen05CpMulticast.WARPX4)

    if cutlass.const_expr(CFG.MASK_FLAGS == 0 and SPLIT_KV == 1):
        kv_left = cutlass.Int32(0)
        kv_right = seqlen_kv // cutlass.Int32(CFG.TILE_N)
    else:
        q_super_idx, _hd, batch_idx, split_idx = _load_initial_coords(
            sched,
            sched.bidx_init,
            sched.bidy_init,
            sched.bidz_init,
            cta_in_pair,
            n_q_supers,
            n_qh,
            n_batch,
            seq_kv_lens_tensor,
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
    # Steady-state BMM1[sub_i] waits mb_softmax_ldtm[1-sub_i] before reloading
    # SF_Q/K into that tile's S_acc scratch (one iter behind softmax).  Per tile
    # softmax fires n_kv arrives on EACH sub-tile's ldtm mbar: [0] is consumed
    # n_kv times (prologue + steady loop), [1] only n_kv-1 times (steady loop
    # only) — the epilogue P14 drain (below) consumes the last [1] so neither
    # phase accumulates across persistent-loop wraps (else: multi-wave deadlock).
    ldtm_phase0 = cutlass.Int32(0)  # consumes softmax[0] arrives (for BMM1[sub1])
    ldtm_phase1 = cutlass.Int32(0)  # consumes softmax[1] arrives (for BMM1[sub0])
    # Prologue BMM1 stages Q/K scale factors in the previous tile's O region.
    # Wait until correction has drained that tile's final O TMEM loads.
    is_valid_tile = cutlass.Int32(1)
    sched_state = PipelineState.start()

    # cc 10.0: the prologue QK^T of sub-tile qs stages its SF in the O_0 head, so it waits mb_stats_read[qs]
    # (the correction has read that head of the previous tile's O); bootstrap parity 1 so the first tile passes.
    stats_read_phase = cutlass.Int32(1)

    while is_valid_tile > cutlass.Int32(0):
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE, predicated=PREDICATED_CREDIT_ARRIVE)

        skip_s0_tail = cutlass.Boolean(False)
        if cutlass.const_expr(CFG.MASK_FLAGS & MASK_CAUSAL):
            # Recompute for every persistent tile: scheduler payload, effective
            # sequence lengths, and therefore the causal tail all change.
            cga_q_row_base = q_super_idx * cutlass.Int32(CFG.TILES_Q * CFG.TILE_M)
            s0_last_q = cga_q_row_base + cutlass.Int32((CFG.CTA_MMA - 1) * CFG.TILES_Q * CFG.TILE_M + CFG.TILE_M - 1)
            causal_diag = eff_seqlen_kv - eff_seqlen_q if cutlass.const_expr(CFG.BOTTOM_RIGHT) else cutlass.Int32(0)
            s0_last_valid_k = s0_last_q + causal_diag + cutlass.Int32(CFG.WINDOW_RIGHT)
            tail_k_begin = (kv_right - cutlass.Int32(1)) * cutlass.Int32(CFG.TILE_N)
            skip_s0_tail = ((kv_right - kv_left) > cutlass.Int32(1)) & (tail_k_begin > s0_last_valid_k)

        if cutlass.const_expr(MAY_BE_EMPTY) and (kv_right <= kv_left):
            # Empty mainloop — keep softmax/correction phase trackers in lockstep with non-empty path.
            bars.mb_empty_mainloop.wait(empty_mainloop_phase)
            empty_mainloop_phase = empty_mainloop_phase ^ cutlass.Int32(1)
            if cutlass.const_expr(not FUSED_LDTM_STAT):
                bars.mb_stats_read[0].wait(stats_read_phase)
                bars.mb_stats_read[1].wait(stats_read_phase)
            if nvvm.elect_sync():
                bars.mb_bmm2_done[0].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA)
                bars.mb_bmm2_done[1].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA)
        else:
            # Prologue: BMM1[sub0] + BMM1[sub1] for kv=kv_left, with the steady-state SF scratch: sub0's SF_Q/K
            # in S_acc_1 (the previous tile's softmax[1] has read it -- its last LDTM arrive was consumed by the
            # P14 drain below), sub1's in S_acc_0 behind this tile's softmax[0] LDTM wait.  Nothing here touches
            # the O region or the correction epilogue, so this QK^T overlaps the previous tile's last PV and O drain.
            bars.mb_q_full[0].wait(q_full_phase)
            bars.mb_k_full[kv_state.idx].wait(kv_state.phase)
            if cutlass.const_expr(not FUSED_LDTM_STAT):
                bars.mb_stats_read[0].wait(stats_read_phase)
            desc_K = sK[kv_state.idx].desc()
            desc_K_SF = sK_SF[kv_state.idx].desc()
            _launch_bmm1(
                bmm1_desc,
                desc_Q0,
                desc_K,
                tmem_raw.subview(LAYOUT.S0_OFF),
                tmem_SF_Q0_pro,
                tmem_SF_K0_pro,
                desc_Q_SF_0,
                desc_K_SF,
            )
            if nvvm.elect_sync():
                bars.mb_bmm1_done[0].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA)

            bars.mb_q_full[1].wait(q_full_phase)
            # softmax[0] must have read this iteration's S_acc_0 before sub1's SF_Q/K land in its scratch
            # (same-iter wait, as in the steady state; it also keeps the steady-state ldtm[0] phases aligned).
            wait(mb_softmax_ldtm.subview(0), ldtm_phase0)
            ldtm_phase0 = ldtm_phase0 ^ 1
            if cutlass.const_expr(not FUSED_LDTM_STAT):
                bars.mb_stats_read[1].wait(stats_read_phase)
            _launch_bmm1(
                bmm1_desc,
                desc_Q1,
                desc_K,
                tmem_raw.subview(LAYOUT.S1_OFF),
                tmem_SF_Q1_pro,
                tmem_SF_K1_pro,
                desc_Q_SF_1,
                desc_K_SF,
            )
            if nvvm.elect_sync():
                bars.mb_bmm1_done[1].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA)
                bars.mb_k_empty[kv_state.idx].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA)

            q_full_phase = q_full_phase ^ 1

            for kv_loop in cutlass.range(kv_left + cutlass.Int32(1), kv_right, 1, unroll=1):
                old_state = kv_state
                kv_state = advance(kv_state, CFG.STAGES_KV)

                # Cross-inplace schedule: next S0 precedes prior P0V.  P0 lives
                # in physical S1, so softmax1's LDTM token proves both that the
                # Q/K-SF scratch is free and that P0 may be stored there.
                bars.mb_k_full[kv_state.idx].wait(kv_state.phase)
                desc_K = sK[kv_state.idx].desc()
                desc_K_SF = sK_SF[kv_state.idx].desc()
                wait(mb_softmax_ldtm.subview(1), ldtm_phase1)
                ldtm_phase1 = ldtm_phase1 ^ 1
                _launch_bmm1(
                    bmm1_desc,
                    desc_Q0,
                    desc_K,
                    tmem_raw.subview(LAYOUT.S0_OFF),
                    tmem_SF_Q0,
                    tmem_SF_K0,
                    desc_Q_SF_0,
                    desc_K_SF,
                    interleave_bmm2_p_sf=(CFG.MASK_FLAGS == 0 and not DYNAMIC_SF_P),
                    tmem_sf_p=tmem_SF_P0,
                    smem_desc_p_sf=desc_P_SF_0,
                )
                if nvvm.elect_sync():
                    bars.mb_bmm1_done[0].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA)

                # Keep the masked-path P-SF copy ahead of the V wait.
                bars.mb_bmm2_ready[0 * CFG.N_BMM2_CHUNKS + 0].wait(bmm2_ready_phase)
                if cutlass.const_expr(CFG.MASK_FLAGS != 0):
                    if nvvm.elect_sync():
                        _utccp_bmm2_p_sf(tmem_SF_P0, desc_P_SF_0)

                bars.mb_v_full[old_state.idx].wait(old_state.phase)
                if cutlass.const_expr(SANITIZE_V_SF_TAIL):
                    sanitize_mxfp8_v_sf_padding_pair(
                        sV_SF[old_state.idx], kv_loop - cutlass.Int32(1), eff_seqlen_kv, leader_cta_id + cutlass.Int32(1), CFG.CTA_MMA
                    )
                desc_V = sV[old_state.idx].desc()
                desc_V_SF = sV_SF[old_state.idx].desc()
                is_not_first_bmm2 = cutlass.Boolean(kv_loop != (kv_left + cutlass.Int32(1)))

                # Prior P0V consumes cross-inplaced P0/SF from physical S1.
                if nvvm.elect_sync():
                    _utccp_bmm2_v_sf(tmem_SF_V0, desc_V_SF)
                accum_b2 = is_not_first_bmm2
                bmm2_issue = nvvm.elect_sync() if cutlass.const_expr(_REUSE_BMM2_ISSUE_ELECTION) else None
                for local_k in cutlass.range_constexpr(NUM_KPHASES_PV_PER_CHUNK):
                    mma_ts_step(
                        bmm2_desc,
                        (tmem_raw.subview(LAYOUT.P0_OFF)),
                        desc_V,
                        (tmem_raw.subview(LAYOUT.O0_OFF)),
                        local_k,
                        accum_b2,
                        tmem_sf_a=tmem_SF_P0,
                        tmem_sf_b=tmem_SF_V0,
                        issue_mma=bmm2_issue,
                    )
                    accum_b2 = cutlass.Boolean(True)
                bars.mb_bmm2_ready[0 * CFG.N_BMM2_CHUNKS + 1].wait(bmm2_ready_phase)
                for local_k in cutlass.range_constexpr(NUM_KPHASES_PV_PER_CHUNK):
                    mma_ts_step(
                        bmm2_desc,
                        (tmem_raw.subview(LAYOUT.P0_OFF)),
                        desc_V,
                        (tmem_raw.subview(LAYOUT.O0_OFF)),
                        NUM_KPHASES_PV_PER_CHUNK + local_k,
                        cutlass.Boolean(True),
                        tmem_sf_a=tmem_SF_P0,
                        tmem_sf_b=tmem_SF_V0,
                        issue_mma=bmm2_issue,
                    )
                if nvvm.elect_sync():
                    bars.mb_bmm2_done[0].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA)

                # Next S1 follows prior P0V.  It waits until softmax0 has read
                # next S0; that same token lets P1 overwrite physical S0.
                wait(mb_softmax_ldtm.subview(0), ldtm_phase0)
                ldtm_phase0 = ldtm_phase0 ^ 1
                _launch_bmm1(
                    bmm1_desc,
                    desc_Q1,
                    desc_K,
                    tmem_raw.subview(LAYOUT.S1_OFF),
                    tmem_SF_Q1,
                    tmem_SF_K1,
                    desc_Q_SF_1,
                    desc_K_SF,
                    interleave_bmm2_sf=(CFG.DTYPE_QKV == 1 and CFG.MASK_FLAGS == 0),
                    tmem_sf_p=tmem_SF_P1,
                    tmem_sf_v=tmem_SF_V1,
                    smem_desc_p_sf=desc_P_SF_0,
                    smem_desc_v_sf=desc_V_SF,
                )
                if nvvm.elect_sync():
                    bars.mb_bmm1_done[1].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA)
                    bars.mb_k_empty[kv_state.idx].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA)

                if cutlass.const_expr(CFG.DTYPE_QKV == 0):
                    if nvvm.elect_sync():
                        _utccp_bmm2_sf(tmem_SF_P1, tmem_SF_V1, desc_P_SF_0, desc_V_SF)

                # E5 causal has already consumed S0 and V is resident.  Stage
                # both disjoint P1/V1 scale operands while softmax produces P1.
                if cutlass.const_expr(CFG.DTYPE_QKV == 1 and CFG.MASK_FLAGS != 0):
                    if nvvm.elect_sync():
                        _utccp_bmm2_sf(tmem_SF_P1, tmem_SF_V1, desc_P_SF_0, desc_V_SF)

                # Prior P1V consumes cross-inplaced P1/SF from physical S0.
                bars.mb_bmm2_ready[1 * CFG.N_BMM2_CHUNKS + 0].wait(bmm2_ready_phase)
                accum_b2 = is_not_first_bmm2
                bmm2_issue = nvvm.elect_sync() if cutlass.const_expr(_REUSE_BMM2_ISSUE_ELECTION) else None
                for local_k in cutlass.range_constexpr(NUM_KPHASES_PV_PER_CHUNK):
                    mma_ts_step(
                        bmm2_desc,
                        (tmem_raw.subview(LAYOUT.P1_OFF)),
                        desc_V,
                        (tmem_raw.subview(LAYOUT.O1_OFF)),
                        local_k,
                        accum_b2,
                        tmem_sf_a=tmem_SF_P1,
                        tmem_sf_b=tmem_SF_V1,
                        issue_mma=bmm2_issue,
                    )
                    accum_b2 = cutlass.Boolean(True)
                bars.mb_bmm2_ready[1 * CFG.N_BMM2_CHUNKS + 1].wait(bmm2_ready_phase)
                for local_k in cutlass.range_constexpr(NUM_KPHASES_PV_PER_CHUNK):
                    mma_ts_step(
                        bmm2_desc,
                        (tmem_raw.subview(LAYOUT.P1_OFF)),
                        desc_V,
                        (tmem_raw.subview(LAYOUT.O1_OFF)),
                        NUM_KPHASES_PV_PER_CHUNK + local_k,
                        cutlass.Boolean(True),
                        tmem_sf_a=tmem_SF_P1,
                        tmem_sf_b=tmem_SF_V1,
                        issue_mma=bmm2_issue,
                    )
                if nvvm.elect_sync():
                    bars.mb_bmm2_done[1].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA)
                    bars.mb_v_empty[old_state.idx].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA)

                bmm2_ready_phase = bmm2_ready_phase ^ 1

            # Epilogue: BMM2 for last kv (always runs — n_kv >= 1).
            if nvvm.elect_sync():
                for qs in cutlass.range_constexpr(CFG.TILES_Q):
                    bars.mb_q_empty[qs].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA)

            if cutlass.const_expr(CFG.DTYPE_QKV == 1 and CFG.MASK_FLAGS != 0):
                bars.mb_bmm2_ready[0 * CFG.N_BMM2_CHUNKS + 0].wait(bmm2_ready_phase)
                if ~skip_s0_tail:
                    if nvvm.elect_sync():
                        _utccp_bmm2_p_sf(tmem_SF_P0, desc_P_SF_0)
            bars.mb_v_full[kv_state.idx].wait(kv_state.phase)
            if cutlass.const_expr(SANITIZE_V_SF_TAIL):
                sanitize_mxfp8_v_sf_padding_pair(sV_SF[kv_state.idx], kv_right - cutlass.Int32(1), eff_seqlen_kv, leader_cta_id + cutlass.Int32(1), CFG.CTA_MMA)
            desc_V = sV[kv_state.idx].desc()
            desc_V_SF = sV_SF[kv_state.idx].desc()
            is_not_first_bmm2_epi = cutlass.Boolean((kv_right - kv_left) != cutlass.Int32(1))

            # Epilogue BMM2[sub0] → O_0.  SF_P0/V0 reload into S_acc_0 scratch.
            if cutlass.const_expr(CFG.DTYPE_QKV == 1 and CFG.MASK_FLAGS != 0):
                if ~skip_s0_tail:
                    if nvvm.elect_sync():
                        _utccp_bmm2_v_sf(tmem_SF_V0, desc_V_SF)
            else:
                bars.mb_bmm2_ready[0 * CFG.N_BMM2_CHUNKS + 0].wait(bmm2_ready_phase)
                if ~skip_s0_tail:
                    if nvvm.elect_sync():
                        _utccp_bmm2_sf(tmem_SF_P0, tmem_SF_V0, desc_P_SF_0, desc_V_SF)
            accum_b2 = is_not_first_bmm2_epi
            bmm2_issue = nvvm.elect_sync() if cutlass.const_expr(_REUSE_BMM2_ISSUE_ELECTION) else None
            if ~skip_s0_tail:
                for local_k in cutlass.range_constexpr(NUM_KPHASES_PV_PER_CHUNK):
                    mma_ts_step(
                        bmm2_desc,
                        (tmem_raw.subview(LAYOUT.P0_OFF)),
                        desc_V,
                        (tmem_raw.subview(LAYOUT.O0_OFF)),
                        local_k,
                        accum_b2,
                        tmem_sf_a=tmem_SF_P0,
                        tmem_sf_b=tmem_SF_V0,
                        issue_mma=bmm2_issue,
                    )
                    accum_b2 = cutlass.Boolean(True)
            bars.mb_bmm2_ready[0 * CFG.N_BMM2_CHUNKS + 1].wait(bmm2_ready_phase)
            if ~skip_s0_tail:
                for local_k in cutlass.range_constexpr(NUM_KPHASES_PV_PER_CHUNK):
                    mma_ts_step(
                        bmm2_desc,
                        (tmem_raw.subview(LAYOUT.P0_OFF)),
                        desc_V,
                        (tmem_raw.subview(LAYOUT.O0_OFF)),
                        NUM_KPHASES_PV_PER_CHUNK + local_k,
                        cutlass.Boolean(True),
                        tmem_sf_a=tmem_SF_P0,
                        tmem_sf_b=tmem_SF_V0,
                        issue_mma=bmm2_issue,
                    )
            if nvvm.elect_sync():
                bars.mb_bmm2_done[0].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA)

            # Epilogue BMM2[sub1] → O_1.  SF_P1/V1 reload into S_acc_1 scratch.
            bars.mb_bmm2_ready[1 * CFG.N_BMM2_CHUNKS + 0].wait(bmm2_ready_phase)
            if nvvm.elect_sync():
                _utccp_bmm2_sf(tmem_SF_P1, tmem_SF_V1, desc_P_SF_0, desc_V_SF)
            accum_b2 = is_not_first_bmm2_epi
            bmm2_issue = nvvm.elect_sync() if cutlass.const_expr(_REUSE_BMM2_ISSUE_ELECTION) else None
            for local_k in cutlass.range_constexpr(NUM_KPHASES_PV_PER_CHUNK):
                mma_ts_step(
                    bmm2_desc,
                    (tmem_raw.subview(LAYOUT.P1_OFF)),
                    desc_V,
                    (tmem_raw.subview(LAYOUT.O1_OFF)),
                    local_k,
                    accum_b2,
                    tmem_sf_a=tmem_SF_P1,
                    tmem_sf_b=tmem_SF_V1,
                    issue_mma=bmm2_issue,
                )
                accum_b2 = cutlass.Boolean(True)
            bars.mb_bmm2_ready[1 * CFG.N_BMM2_CHUNKS + 1].wait(bmm2_ready_phase)
            for local_k in cutlass.range_constexpr(NUM_KPHASES_PV_PER_CHUNK):
                mma_ts_step(
                    bmm2_desc,
                    (tmem_raw.subview(LAYOUT.P1_OFF)),
                    desc_V,
                    (tmem_raw.subview(LAYOUT.O1_OFF)),
                    NUM_KPHASES_PV_PER_CHUNK + local_k,
                    cutlass.Boolean(True),
                    tmem_sf_a=tmem_SF_P1,
                    tmem_sf_b=tmem_SF_V1,
                    issue_mma=bmm2_issue,
                )
            if nvvm.elect_sync():
                bars.mb_bmm2_done[1].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA)
                bars.mb_v_empty[kv_state.idx].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA)

            # P14 drain — rebalance mb_softmax_ldtm[1].  softmax fires one
            # arrive_on_leader(mb_softmax_ldtm[1]) per kv-iter (= n_kv/tile), but the
            # consumer flips ldtm_phase1 only n_kv-1 times (steady loop; the prologue
            # consumes softmax[0] not [1], and the epilogue has no BMM1).  ldtm_phase1
            # lives OUTSIDE the persistent tile loop, so that +1/tile surplus
            # ACCUMULATES across waves and laps the 1-bit phase -> circular NANOSLEEP
            # deadlock at high tile-count (multi-wave; small single-wave problems never
            # trip it).  This catch-up wait returns immediately — softmax's last [1]
            # arrive precedes the mb_bmm2_ready[1] arrives already awaited above — and
            # balances [1] to n_kv.  Non-empty else only (empty tiles fire/consume 0).
            wait(mb_softmax_ldtm.subview(1), ldtm_phase1)
            ldtm_phase1 = ldtm_phase1 ^ 1

            bmm2_ready_phase = bmm2_ready_phase ^ 1
            kv_state = advance(kv_state, CFG.STAGES_KV)

        stats_read_phase = stats_read_phase ^ cutlass.Int32(1)
        nvvm.bar_warp_sync(cute.arch.FULL_MASK)

        if cutlass.const_expr(CFG.MASK_FLAGS == 0 and SPLIT_KV == 1):
            wait(sched.mb_scheduler.subview(sched_state.idx), sched_state.phase)
            _nq, _nh, nxt_v = read_clc_payload(sched, sched_state.idx * cutlass.Int32(SCHED_PAYLOAD_WORDS))
            is_valid_tile = nxt_v & cutlass.Int32(1)
        else:
            q_super_idx, _hd, batch_idx, split_idx, is_valid_tile = _load_next_coords(
                sched,
                sched_state,
                cta_in_pair,
                n_q_supers,
                n_qh,
                n_batch,
                seq_kv_lens_tensor,
                seqlen_kv,
            )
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

    bars.mb_tmem_dealloc.wait(cutlass.Int32(0))
    tmem_dealloc(tmem_ptr_i32, LAYOUT.TOTAL_COLS, CTA_GROUP_KIND)


@cute.jit
def _softmax_kv_body(
    apply_mask: cutlass.Constexpr[bool],
    may_need_padding: cutlass.Constexpr[bool],
    body_mask_flags: cutlass.Constexpr[int],
    sub_tile_id,
    kv_loop,
    tmem_base,
    sStats_raw,
    bars,
    mb_softmax_ldtm,
    mb_p_inplace,
    tid_in_wg,
    q_abs,
    eff_seqlen_kv,
    eff_seqlen_q,
    scale_log2,
    total_max,
    total_sum,
    bmm1_phase,
    stat_empty_phase,
    p_inplace_phase,
    leader_cta_id,
):
    """Per-iter softmax body with cross-inplaced P ownership handoff.

    Compile-time apply_mask picks fast HW max (tcgen05.ld.red.f32.max)
    vs slow path (load → apply_mask_chunk → software row_max).  The HW
    max can't observe NEG_INF written after load, so the kv-loop is
    split into LEFT/unmasked/RIGHT segments to keep the fast path on
    every interior iter.
    """
    if cutlass.const_expr(MERGE_SOFTMAX_WGS):
        tmem_S_off = cutlass.Int32(LAYOUT.S0_OFF) + sub_tile_id * cutlass.Int32(LAYOUT.S1_OFF - LAYOUT.S0_OFF)
        tmem_P_off = cutlass.Int32(LAYOUT.P0_OFF) + sub_tile_id * cutlass.Int32(LAYOUT.P1_OFF - LAYOUT.P0_OFF)
    else:
        tmem_S_off = LAYOUT.S0_OFF if sub_tile_id == 0 else LAYOUT.S1_OFF
        tmem_P_off = LAYOUT.P0_OFF if sub_tile_id == 0 else LAYOUT.P1_OFF
    CHUNK = 64
    P_COLS_PER_CHUNK = CHUNK // (2 if CFG.PV_BF16 else 4)
    NEG_INF = cutlass.Float32(-3.4028235e38)
    RESCALE_THRESHOLD = cutlass.Float32(CFG.RESCALE_THRESHOLD)

    bars.mb_bmm1_done[sub_tile_id].wait(bmm1_phase)
    bmm1_phase = bmm1_phase ^ 1
    if cutlass.const_expr(CFG.DTYPE_QKV == 1 and CFG.MASK_FLAGS == MASK_NONE):
        bmm1_phase = cute.arch.make_warp_uniform(bmm1_phase)

    # TMEM allocation is stable for the lifetime of the persistent kernel.
    s_addr_a = tmem_base + cutlass.Int32(tmem_S_off + 0)
    s_addr_b = tmem_base + cutlass.Int32(tmem_S_off + CHUNK)
    p_addr_a = tmem_base + cutlass.Int32(tmem_P_off + 0)
    p_addr_b = tmem_base + cutlass.Int32(tmem_P_off + P_COLS_PER_CHUNK)
    stats_base = cutlass.Int32(sub_tile_id * 2 * CFG.TILE_M)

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
        causal_diag = eff_seqlen_kv - eff_seqlen_q if cutlass.const_expr(CFG.BOTTOM_RIGHT) else None
        mask_q_abs = q_abs
        mask_flags = body_mask_flags
        mask_bottom_right = CFG.BOTTOM_RIGHT
        mask_causal_diag = causal_diag
        if cutlass.const_expr(_PADDED_CAUSAL):
            if cutlass.const_expr(CFG.BOTTOM_RIGHT):
                mask_q_abs = mask_q_abs + causal_diag
            mask_q_abs = cute.math.min(mask_q_abs, eff_seqlen_kv - cutlass.Int32(1))
            mask_flags = MASK_CAUSAL
            mask_bottom_right = 0
            mask_causal_diag = None
        elif cutlass.const_expr(CFG.MASK_FLAGS & MASK_SWA):
            mask_flags = body_mask_flags & ~MASK_PADDED
        reg_S_a = apply_mask_chunk(
            reg_S_a,
            mask_q_abs - kv_col_base_a,
            cutlass.Int32(0),
            eff_seqlen_kv - kv_col_base_a,
            CFG.WINDOW_LEFT,
            mask_flags,
            N=CHUNK,
            bottom_right=mask_bottom_right,
            causal_diag=mask_causal_diag,
            window_right=CFG.WINDOW_RIGHT,
        )
        if cutlass.const_expr(may_need_padding and (CFG.MASK_FLAGS & MASK_PADDED) and (CFG.MASK_FLAGS & MASK_SWA)):
            reg_S_a = _apply_padding_mask_if_needed(reg_S_a, kv_col_base_a, eff_seqlen_kv)
            reg_S_b = _apply_padding_mask_if_needed(reg_S_b, kv_col_base_b, eff_seqlen_kv)
        reg_S_b = apply_mask_chunk(
            reg_S_b,
            mask_q_abs - kv_col_base_b,
            cutlass.Int32(0),
            eff_seqlen_kv - kv_col_base_b,
            CFG.WINDOW_LEFT,
            mask_flags,
            N=CHUNK,
            bottom_right=mask_bottom_right,
            causal_diag=mask_causal_diag,
            window_right=CFG.WINDOW_RIGHT,
        )

        max_a = row_max_reduction_64(reg_S_a)
        max_b = row_max_reduction_64(reg_S_b)
    elif cutlass.const_expr(FUSED_LDTM_STAT != 0):
        # cc10.3+: fused HW row-max — one tcgen05.ld.red.f32.max does the S_acc
        # load AND the row-max in one op, returning 64 data regs + the max at
        # index CHUNK. Unmasked tiles only (the fused .max reduces before the
        # mask would be applied; masked tiles took the software path above).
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
        max_a = cutlass.Vector.from_elements(
            (res_a[CHUNK],),
            cutlass.Int32,
        ).bitcast(
            cutlass.Float32
        )[0]
        max_b = cutlass.Vector.from_elements(
            (res_b[CHUNK],),
            cutlass.Int32,
        ).bitcast(
            cutlass.Float32
        )[0]
    else:
        # cc10.0: no fused LDTM.STAT (tmem_load_max_reduction_x64) — manual
        # tcgen05_ld + software row_max_reduction_64 (masked path sans mask).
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
        max_a = row_max_reduction_64(reg_S_a)
        max_b = row_max_reduction_64(reg_S_b)

    # SM100 mxfp8: S_acc[sub] is fully LDTM'd into registers now.  Each softmax
    # warp elect-arrives on the leader (cross-CTA, P8) so the leader MMA may
    # reload SF_Q/K into this tile's S_acc scratch (steady-state ping-pong);
    # tcgen05_wait(LOAD) proves the TMEM read drained before MMA overwrites it.
    nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
    if nvvm.elect_sync():
        arrive_on_leader(mb_softmax_ldtm.subview(sub_tile_id), leader_cta_id, CFG.CTA_MMA)
        nvvm.mbarrier_arrive(mb_p_inplace.subview(sub_tile_id))

    # The scaled max of a fully-masked tile must stay at the finite sentinel (== NEG_INF), as the pre-folded
    # arm's raw max does: at |attn_scale * log2 e| >= 1 the product overflows to -inf, the first tile's select
    # then seeds total_max = -inf and every later shift reads -inf - (-inf) = NaN, which no rescale recovers --
    # a row with legal keys behind a masked leading tile (a left window at attn_scale 1) came out NaN.  Clamped,
    # is_first re-fires on the next live tile and the masked tile contributes exp2(-inf) = 0, nothing else moves
    # (the sm107 siblings carry the same line; the d256 bodies select the dead tile out through
    # running_max_step_finite_sentinel instead).
    current_max = cute.math.max(cute.math.max(max_a, max_b) * scale_log2, NEG_INF)

    # Serialize the two E5M2 probability bursts with a one-way ping-pong.
    # Other specializations retain the original symmetric rendezvous.
    if cutlass.const_expr(CFG.DTYPE_QKV == 1):
        if sub_tile_id == 0:
            nvvm.barrier_cta_sync(barrier_id=8, thread_count=256)
        else:
            nvvm.barrier_cta_sync(barrier_id=9, thread_count=256)
    else:
        if sub_tile_id == 1:
            nvvm.barrier_cta_sync(barrier_id=8, thread_count=256)

    old_total_max = total_max
    is_first = total_max == NEG_INF
    update_cond = is_first | ((current_max - total_max) > RESCALE_THRESHOLD)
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

    base_p_offset = _p_cast_offset(new_total_max)
    if cutlass.const_expr(DYNAMIC_SF_P):
        p_offset, sf_p_exp_byte = mxfp8_p_dynamic_shift(current_max, new_total_max, base_p_offset)
        alpha = alpha * mxfp8_scale_from_e8m0(sf_p_exp_byte)
    else:
        p_offset = base_p_offset
    reg_S_a = reg_S_a * scale_log2 - p_offset
    reg_S_b = reg_S_b * scale_log2 - p_offset
    if cutlass.const_expr(CFG.DTYPE_QKV == 0 and CFG.MASK_FLAGS == MASK_NONE and sub_tile_id == 1):
        reg_P_a = _exp2_chunk0_e4_6pairs(reg_S_a)
    else:
        reg_P_a = _exp2_chunk0_mask_aware(reg_S_a, apply_mask)
    sum_a_pair = cutlass.Vector.from_elements(
        (cutlass.Float32(0.0), cutlass.Float32(0.0)),
        cutlass.Float32,
    )
    if cutlass.const_expr(not _THD_SWA_STORE_P_BEFORE_REDUCE):
        sum_a_pair = row_reduction_pair_64(reg_P_a)
    p_a_fp16 = reg_P_a.to(P_STORAGE_DTYPE)
    # P0 writes physical S1 after S1 is read.  P1 is deliberately one S0
    # token behind, so P1(i) waits for the read of next S0(i+1).
    if cutlass.const_expr(MERGE_SOFTMAX_WGS):
        p_inplace_slot = cutlass.Int32(1) - sub_tile_id
    else:
        p_inplace_slot = 1 if sub_tile_id == 0 else 0
    wait(mb_p_inplace.subview(p_inplace_slot), p_inplace_phase)
    p_inplace_phase = p_inplace_phase ^ 1
    nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(p_addr_a, cutlass.Float32), p_a_fp16)
    if cutlass.const_expr(DYNAMIC_SF_P):
        mxfp8_store_tmem_sf_p(p_addr_a + cutlass.Int32(LAYOUT.SF_P1_OFF - LAYOUT.P1_OFF), mxfp8_e8m0_from_packed_alpha(alpha))
    nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
    bars.mb_bmm2_ready[sub_tile_id * CFG.N_BMM2_CHUNKS + 0].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)
    if cutlass.const_expr(_THD_SWA_STORE_P_BEFORE_REDUCE):
        if cutlass.const_expr(_E5_THD_WIDE_SWA_TREE_REDUCE):
            sum_a_pair = _row_reduction_pair_64_tree(reg_P_a)
        elif cutlass.const_expr(_E4_THD_WIDE_SWA_SEGMENTED_REDUCE):
            sum_a_pair = _row_reduction_pair_64_segmented(reg_P_a)
        else:
            sum_a_pair = row_reduction_pair_64(reg_P_a)

    reg_P_b = _exp2_mixed_late(reg_S_b)
    p_b_fp16 = reg_P_b.to(P_STORAGE_DTYPE)
    nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(p_addr_b, cutlass.Float32), p_b_fp16)
    nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
    bars.mb_bmm2_ready[sub_tile_id * CFG.N_BMM2_CHUNKS + 1].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)

    if cutlass.const_expr(CFG.DTYPE_QKV == 1):
        if sub_tile_id == 0:
            nvvm.barrier_cta_arrive(9, 256)
        else:
            nvvm.barrier_cta_arrive(8, 256)
    else:
        if sub_tile_id == 0:
            nvvm.barrier_cta_sync(barrier_id=8, thread_count=256)

    if cutlass.const_expr(_E5_THD_WIDE_SWA_TREE_REDUCE):
        sum_b_pair = _row_reduction_pair_64_tree(reg_P_b)
    elif cutlass.const_expr(_E4_THD_WIDE_SWA_SEGMENTED_REDUCE):
        sum_b_pair = _row_reduction_pair_64_segmented(reg_P_b)
    else:
        sum_b_pair = row_reduction_pair_64(reg_P_b)
    new_p_sum_pair = sum_a_pair + sum_b_pair
    if cutlass.const_expr(DYNAMIC_SF_P):
        alpha, p_scale = mxfp8_unpack_alpha_pscale(alpha)
        new_p_sum_pair = new_p_sum_pair * cutlass.Vector.from_elements((p_scale, p_scale), cutlass.Float32)
    alpha_pair = cutlass.Vector.from_elements((alpha, alpha), cutlass.Float32)
    total_sum = total_sum * alpha_pair + new_p_sum_pair

    bars.mb_stat_empty[sub_tile_id].wait(stat_empty_phase)
    stat_empty_phase = stat_empty_phase ^ 1

    return total_max, total_sum, bmm1_phase, stat_empty_phase, p_inplace_phase


class _SoftmaxKvContext(NamedTuple):
    sub_tile_id: object
    tmem_base: object
    sStats_raw: object
    bars: object
    mb_softmax_ldtm: object
    mb_p_inplace: object
    tid_in_wg: object
    q_abs: object
    eff_seqlen_kv: object
    eff_seqlen_q: object
    scale_log2: object
    leader_cta_id: object
    sched: object
    sched_state: object


@cute.jit
def _softmax_kv_range(apply_mask: bool, may_need_padding: bool, body_mask_flags: int, kv_begin, kv_end, context, state):
    total_max, total_sum, bmm1_phase, stat_empty_phase, p_inplace_phase = state
    for kv_loop in cutlass.range(kv_begin, kv_end, 1, unroll=1):
        total_max, total_sum, bmm1_phase, stat_empty_phase, p_inplace_phase = _softmax_kv_body(
            apply_mask,
            may_need_padding,
            body_mask_flags,
            context.sub_tile_id,
            kv_loop,
            context.tmem_base,
            context.sStats_raw,
            context.bars,
            context.mb_softmax_ldtm,
            context.mb_p_inplace,
            context.tid_in_wg,
            context.q_abs,
            context.eff_seqlen_kv,
            context.eff_seqlen_q,
            context.scale_log2,
            total_max,
            total_sum,
            bmm1_phase,
            stat_empty_phase,
            p_inplace_phase,
            context.leader_cta_id,
        )

    return total_max, total_sum, bmm1_phase, stat_empty_phase, p_inplace_phase


@cute.jit
def _softmax_masked_kv_loops(one_sided_swa: bool, bounds, segment_bounds, context, state):
    if cutlass.const_expr(one_sided_swa):
        left_pad_start, left_end, right_start = segment_bounds
        regions = (
            (True, False, MASK_SWA, bounds.left, left_pad_start),
            (True, True, MASK_SWA, left_pad_start, left_end),
            (False, False, CFG.MASK_FLAGS, left_end, right_start),
            (True, True, MASK_CAUSAL, right_start, bounds.right),
        )
    else:
        regions = (
            (True, False, CFG.MASK_FLAGS, bounds.left, bounds.unmasked_lo),
            (False, False, CFG.MASK_FLAGS, bounds.unmasked_lo, bounds.unmasked_hi),
            (True, True, CFG.MASK_FLAGS, bounds.unmasked_hi, bounds.right),
        )
    for index, (apply_mask, may_need_padding, mask_flags, begin, end) in enumerate(regions):
        if cutlass.const_expr((CFG.MASK_FLAGS & MASK_CAUSAL) and index == len(regions) - 1):
            read_tile_id_arrive(context.sched.mb_read_tile_id.subview(context.sched_state.idx), CGA_SIZE, predicated=PREDICATED_CREDIT_ARRIVE)
        state = _softmax_kv_range(
            apply_mask,
            may_need_padding,
            mask_flags,
            begin,
            end,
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
    sStats_raw,
    bars,
    sched,
    mb_softmax_ldtm,
    mb_p_inplace,
    seq_kv_lens_tensor,
    seq_q_lens_addr,
    n_q_supers,
    n_qh,
    n_batch,
    leader_cta_id,
    cta_in_pair,
):
    """Softmax warp group — online softmax + α publish (LSE write owned by correction)."""
    # Wait on MMA's TMEM-publish named barrier BEFORE tmem_ptr_i32.load() — else stale base pointer.
    nvvm.barrier_cta_sync(barrier_id=1, thread_count=32 * (CFG.SOFTMAX_WARPGROUPS * CFG.SOFTMAX_WG_WARPS + 1))
    tmem_base = tmem_ptr_i32.load()

    NEG_INF = cutlass.Float32(-3.4028235e38)

    bmm1_phase = cutlass.Int32(0)
    epilogue_state = cutlass.Int32(1)  # bootstrap pre-armed at phase 1 so first wait passes immediately
    stat_empty_phase = cutlass.Int32(1)  # bootstrap pre-armed at phase 1 so first wait passes immediately
    p_inplace_phase = cutlass.Int32(0)

    # total_sum kept as Vector[Float32,2] so per-iter update lowers to packed FMUL2 + FADD2.
    total_max = NEG_INF
    total_sum = cutlass.Vector.from_elements(
        (cutlass.Float32(0.0), cutlass.Float32(0.0)),
        cutlass.Float32,
    )

    q_super_idx, _head_idx, batch_idx, split_idx = _load_initial_coords(
        sched,
        sched.bidx_init,
        sched.bidy_init,
        sched.bidz_init,
        cta_in_pair,
        n_q_supers,
        n_qh,
        n_batch,
        seq_kv_lens_tensor,
        seqlen_kv,
    )
    is_valid_tile = cutlass.Int32(1)
    sched_state = PipelineState.start()

    eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)

    eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
    bounds = _bounds_for_tile_split(q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx, split_idx, CFG.QH_PER_KH)

    if cutlass.const_expr(MERGE_SOFTMAX_WGS):
        softmax_wg_base = cutlass.Int32(CFG.SOFTMAX_WG0_BASE) + sub_tile_id * cutlass.Int32(CFG.SOFTMAX_WG1_BASE - CFG.SOFTMAX_WG0_BASE)
        tid_in_wg = cute.arch.thread_idx()[0] - softmax_wg_base * cutlass.Int32(32)
    else:
        softmax_wg_base_const = CFG.SOFTMAX_WG0_BASE if sub_tile_id == 0 else CFG.SOFTMAX_WG1_BASE
        tid_in_wg = cute.arch.thread_idx()[0] - cutlass.Int32(softmax_wg_base_const * 32)

    if cutlass.const_expr(CFG.DTYPE_QKV == 1):
        if sub_tile_id == 1:
            nvvm.barrier_cta_arrive(8, 256)

    while is_valid_tile > cutlass.Int32(0):
        if cutlass.const_expr(not (CFG.MASK_FLAGS & MASK_CAUSAL)):
            read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE, predicated=PREDICATED_CREDIT_ARRIVE)

        # cc 10.3: no top-of-tile mb_o_empty gate -- the softmax touches neither the O SMEM slab nor O's TMEM
        # columns, and its stat_empty bootstrap wait below already orders it after the correction epilogue's final-stats
        # read; the gate delayed the first S -> P of every tile by the whole O drain (B300 dsv3/kimi dense 2k -2..-3 %).
        # cc 10.0 keeps the gate: started early, the exp burst contends with the correction's F2FP conversions
        # (B200 dense 2k +1.5..2.4 % without it).  Each softmax warpgroup waits ITS OWN O slot: slot 0's producer
        # chain (MMA bmm2_done[0] -> correction qs=0 epilogue -> o_full[0] -> TMA-STG -> o_empty[0]) never passes
        # through warpgroup 1, so TMA-STG could complete a SECOND phase of slot 0 before warpgroup 1 performed this
        # parity wait -- shortest on an EMPTY (q-tile, split) unit -- and the wait aliased: warpgroup 1 never published
        # that tile's stats and the correction (stat_full[1]) and TMA-STG (o_full[1]) deadlocked (GitHub #1532, #1525).
        # Slot sub_tile_id's chain runs through this warpgroup's own stats publish, so its producer is bounded to one
        # phase ahead.
        if cutlass.const_expr(not FUSED_LDTM_STAT):
            bars.mb_o_empty[sub_tile_id].wait(epilogue_state)
            epilogue_state = epilogue_state ^ cutlass.Int32(1)

        # Seed P1 one S0 token behind.  Empty tiles produce no score tokens.
        if bounds.right > bounds.left:
            if sub_tile_id == 1:
                wait(mb_p_inplace.subview(0), p_inplace_phase)
                p_inplace_phase = p_inplace_phase ^ 1

        total_max = NEG_INF
        total_sum = cutlass.Vector.from_elements(
            (cutlass.Float32(0.0), cutlass.Float32(0.0)),
            cutlass.Float32,
        )
        q_row_coord = q_super_idx * cutlass.Int32(CFG.TILES_Q * CFG.TILE_M)
        q_abs = q_row_coord + cutlass.Int32(sub_tile_id * CFG.TILE_M) + tid_in_wg
        # Bootstrap stat_empty wait lifts the wait out of per-iter critical path.
        bars.mb_stat_empty[sub_tile_id].wait(stat_empty_phase)
        stat_empty_phase = stat_empty_phase ^ 1
        context = _SoftmaxKvContext(
            sub_tile_id,
            tmem_base,
            sStats_raw,
            bars,
            mb_softmax_ldtm,
            mb_p_inplace,
            tid_in_wg,
            q_abs,
            eff_seqlen_kv,
            eff_seqlen_q,
            scale_log2,
            leader_cta_id,
            sched,
            sched_state,
        )
        state = (total_max, total_sum, bmm1_phase, stat_empty_phase, p_inplace_phase)
        # 3-segment kv loop: LEFT-masked / unmasked (fast HW max) / RIGHT-masked.
        # MASK_NONE: bounds collapse so masked sub-loops fold out at trace time.
        if cutlass.const_expr(CFG.MASK_FLAGS == MASK_NONE):
            total_max, total_sum, bmm1_phase, stat_empty_phase, p_inplace_phase = _softmax_kv_range(
                False,
                False,
                CFG.MASK_FLAGS,
                bounds.left,
                bounds.right,
                context,
                state,
            )
        else:
            if cutlass.const_expr(_SWA_ONE_SIDED_GEOMETRY):
                cga_mask_row_coord = (q_super_idx - cta_in_pair) * cutlass.Int32(CFG.TILES_Q * CFG.TILE_M)
                if cutlass.const_expr(CFG.BOTTOM_RIGHT):
                    cga_mask_row_coord = cga_mask_row_coord + eff_seqlen_kv - eff_seqlen_q
                lower_anchor = cga_mask_row_coord + cutlass.Int32(CGA_TILE_M - 1 - CFG.WINDOW_LEFT)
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
                segment_bounds = (swa_left_pad_start, swa_left_end, swa_right_start)
            else:
                segment_bounds = (bounds.unmasked_lo, bounds.unmasked_lo, bounds.unmasked_hi)

            total_max, total_sum, bmm1_phase, stat_empty_phase, p_inplace_phase = _softmax_masked_kv_loops(
                _SWA_ONE_SIDED_GEOMETRY,
                bounds,
                segment_bounds,
                context,
                state,
            )

        # Equal-sized score streams need one final S0 token for the last P1.
        # This balances stage1's seed plus one cross-store wait per KV.
        if bounds.right > bounds.left:
            if sub_tile_id == 0:
                if nvvm.elect_sync():
                    nvvm.mbarrier_arrive(mb_p_inplace.subview(0))

        # Per-tile balance: softmax 1 bootstrap + n_kv end-of-body waits = n_kv+1 = corr fires.
        total_sum_scalar = total_sum[0] + total_sum[1]

        stats_base = cutlass.Int32(sub_tile_id * 2 * CFG.TILE_M)
        sStats_raw.subview(stats_base + tid_in_wg).store(_p_cast_offset(total_max))
        sStats_raw.subview(stats_base + cutlass.Int32(CFG.TILE_M) + tid_in_wg).store(total_sum_scalar)
        bars.mb_stat_full[sub_tile_id].arrive()

        # make_warp_uniform on scheduler loads keeps payload in uniform regs across back-edge (no STL spill).
        q_super_idx, _head_idx, batch_idx, split_idx, is_valid_tile = _load_next_coords(
            sched,
            sched_state,
            cta_in_pair,
            n_q_supers,
            n_qh,
            n_batch,
            seq_kv_lens_tensor,
            seqlen_kv,
        )
        sched_state = advance(sched_state, CFG.SCHEDULER_STAGES)
        eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
        eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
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
    sched,
    lse_tensor: Optional[cute.Tensor],
    amax_o_tensor: cute.Tensor,
    sinks_tensor: cute.Tensor,
    seq_kv_lens_tensor,
    seq_q_lens_addr,
    n_q_supers,
    n_qh,
    n_batch,
    leader_cta_id,
    cta_in_pair,
    cta_id_x,
    o_partial_f32=None,
    thd_origins: Optional[cute.Tensor] = None,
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
    # D_BLOCK_SIZE must use O_SWZ_B not V_SWZ_B — fp8 V drops to Swz64B while half O stays Swz128B.
    # Sized in BPE_O so it stays consistent with the BPE_O-derived O_SWZ_BYTES (BF16/FP16 O).
    TMA_O_ITERS = (CFG.TILE_O * CFG.BPE_O) // CFG.O_SWZ_BYTES
    D_BLOCK_SIZE = CFG.TILE_O // TMA_O_ITERS
    TMA_O_GRANU_ELEMS = CFG.TILE_M * D_BLOCK_SIZE

    stat_full_phase = cutlass.Int32(0)
    bmm2_done_phase = cutlass.Int32(0)
    o_empty_phase = cutlass.Int32(1)  # bootstrap pre-armed at phase 1 so first wait passes immediately

    q_super_idx, head_idx, batch_idx, split_idx = _load_initial_coords(
        sched,
        sched.bidx_init,
        sched.bidy_init,
        sched.bidz_init,
        cta_in_pair,
        n_q_supers,
        n_qh,
        n_batch,
        seq_kv_lens_tensor,
        seqlen_kv,
    )
    is_valid_tile = cutlass.Int32(1)
    sched_state = PipelineState.start()

    eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)

    eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
    bounds = _bounds_for_tile_split(q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx, split_idx, CFG.QH_PER_KH)

    if cutlass.const_expr(not MAY_BE_EMPTY and FUSED_LDTM_STAT):
        # First tile: both O slots start free (the steady release happens in each tile's epilogue below).
        for qs in cutlass.range_constexpr(CFG.TILES_Q):
            bars.mb_bmm2_ready[qs * CFG.N_BMM2_CHUNKS + 0].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)

    while is_valid_tile > cutlass.Int32(0):
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE, predicated=PREDICATED_CREDIT_ARRIVE)
        # Iter-0 skip — MMA's iter-0 BMM2 uses init_d=False to overwrite O, no α-rescale needed.
        if bounds.right > bounds.left:
            if cutlass.const_expr(MAY_BE_EMPTY or not FUSED_LDTM_STAT):
                # Empty tiles run the epilogue too, so the O-slot release cannot be hoisted into the previous
                # tile's epilogue here; cc 10.0 keeps the tile-top arrive as well (see the softmax gate above).
                for qs in cutlass.range_constexpr(CFG.TILES_Q):
                    bars.mb_bmm2_ready[qs * CFG.N_BMM2_CHUNKS + 0].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)
            for qs in cutlass.range_constexpr(CFG.TILES_Q):
                bars.mb_stat_full[qs].wait(stat_full_phase)
                bars.mb_stat_empty[qs].arrive()
            stat_full_phase = stat_full_phase ^ 1
        else:
            bars.mb_empty_mainloop.arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)

        for kv_loop in cutlass.range(bounds.left + cutlass.Int32(1), bounds.right, 1, unroll=1):
            for qs in cutlass.range_constexpr(CFG.TILES_Q):
                tmem_O_off = LAYOUT.O0_OFF if qs == 0 else LAYOUT.O1_OFF

                bars.mb_stat_full[qs].wait(stat_full_phase)

                stats_base = cutlass.Int32(qs * 2 * CFG.TILE_M)
                alpha = sStats_raw.subview(stats_base + tid_in_wg).load()

                # all_alpha_one ballot skips α-rescale once softmax stops bumping total_max.
                alpha_is_one = alpha == cutlass.Float32(1.0)
                all_alpha_one = vote_sync(0xFFFFFFFF, alpha_is_one, VoteSync.ALL)

                bars.mb_stat_empty[qs].arrive()
                bars.mb_bmm2_done[qs].wait(bmm2_done_phase)

                # vec_scale_pair emits mul_packed_f32x2; without it the DSL lowers to scalar FMUL inside this runtime-if.
                if ~all_alpha_one:
                    tmem_base_rescale = tmem_ptr_i32.load()
                    for chunk_idx in cutlass.range_constexpr(N_CHUNKS_O):
                        o_addr = tmem_base_rescale + cutlass.Int32(tmem_O_off + chunk_idx * O_CHUNK)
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
            tmem_O_off = LAYOUT.O0_OFF if qs == 0 else LAYOUT.O1_OFF

            # cc 10.3: the final (max, sum) are in SMEM, so the row's 1/sum and LSE are computed -- and the LSE
            # stored -- while the last PV is still in flight; only the O read below waits for it.  cc 10.0 keeps
            # develop's order (wait here).
            if cutlass.const_expr(not FUSED_LDTM_STAT):
                bars.mb_bmm2_done[qs].wait(bmm2_done_phase)
            bars.mb_stat_full[qs].wait(stat_full_phase)

            stats_base = cutlass.Int32(qs * 2 * CFG.TILE_M)
            total_max_scaled = sStats_raw.subview(stats_base + tid_in_wg).load()
            total_sum = sStats_raw.subview(stats_base + cutlass.Int32(CFG.TILE_M) + tid_in_wg).load()

            bars.mb_stat_empty[qs].arrive()

            # Pre-declare inv_sum/lse_val — without it MLIR cf.if NameErrors the tracer post-branch.
            inv_sum = cutlass.Float32(0.0)
            lse_val = cutlass.Float32(0.0)
            LN2 = cutlass.Float32(0.6931471805599453)
            total_max_nat = total_max_scaled * LN2
            # A dead row must select literal zero after normalization because
            # multiplying an unwritten TMEM NaN by zero does not sanitize it.
            q_row_global = q_super_idx * cutlass.Int32(CFG.TILES_Q * CFG.TILE_M) + cutlass.Int32(qs * CFG.TILE_M) + tid_in_wg
            row_dead = total_sum <= cutlass.Float32(0.0)
            # A row with no live key inside a live tile -- bottom-right rows above the diagonal, a left band past
            # the last key, a zero KV length -- read off the mask geometry: with the finite mask sentinel a keyless
            # row's softmax sum is N (or NaN once the scaled sentinel overflows), so total_sum cannot tell it apart.
            if cutlass.const_expr(CFG.MASK_FLAGS != 0):
                _diag = (eff_seqlen_kv - eff_seqlen_q) if cutlass.const_expr(CFG.BOTTOM_RIGHT) else cutlass.Int32(0)
                _last_k = eff_seqlen_kv - cutlass.Int32(1)
                if cutlass.const_expr(CFG.MASK_FLAGS & MASK_CAUSAL):
                    _last_k = cute.math.min(_last_k, q_row_global + _diag + cutlass.Int32(CFG.WINDOW_RIGHT))
                _first_k = cutlass.Int32(0)
                if cutlass.const_expr(CFG.MASK_FLAGS & MASK_SWA):
                    _first_k = cute.math.max(_first_k, q_row_global + _diag - cutlass.Int32(CFG.WINDOW_LEFT))
                row_dead = row_dead | (_first_k > _last_k)
            if cutlass.const_expr(CFG.HAS_SINK):
                sinks_arr = cutlass.make_array_view(sinks_tensor)
                sink_logit = sinks_arr[head_idx]
                new_max = cute.math.max(total_max_nat, sink_logit)
                scale = cute.math.exp(total_max_nat - new_max, fastmath=True)
                new_sum = total_sum * scale + cute.math.exp(sink_logit - new_max, fastmath=True)
                lse_val = new_max + cute.math.log(new_sum, fastmath=True)
                # a keyless row with a sink holds the sink's mass alone; selected, since the fold above may be NaN
                lse_val = cutlass.Float32(arith.select(row_dead.ir_value(), cutlass.Float32(sink_logit).ir_value(), lse_val.ir_value()))
                inv_sum = scale / new_sum
            else:
                lse_val = total_max_nat + cute.math.log(total_sum, fastmath=True)
                # Safe inverse: avoid div by 0 (rows fully masked).
                inv_sum = cutlass.Float32(1.0) / cute.math.max(total_sum, cutlass.Float32(1e-30))
                lse_val = cutlass.Float32(
                    arith.select(
                        row_dead.ir_value(),
                        cutlass.Float32(float("-inf")).ir_value(),
                        lse_val.ir_value(),
                    )
                )
                inv_sum = cutlass.Float32(
                    arith.select(
                        row_dead.ir_value(),
                        cutlass.Float32(0.0).ir_value(),
                        inv_sum.ir_value(),
                    )
                )

            # Base-2 Stats (stats_use_log2): natural LSE * log2(e); -inf stays -inf.
            if cutlass.const_expr(CFG.STATS_LOG2):
                lse_val = lse_val * cutlass.Float32(1.4426950408889634)

            # OOB-row guard: under cga2 cluster Q rows can exceed seqlen_q (else write aliases next head's LSE slot).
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
                row_dead = row_dead | row_trim
            # has_lse=False: the Stats store is compiled out; the amax_o
            # atomicMax below is independent of it and always live.
            if cutlass.const_expr(CFG.THD_VARLEN):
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
                if cutlass.const_expr(lse_tensor is not None):
                    if _row_valid:
                        lse_arr = cutlass.make_array_view(lse_tensor)
                        lse_batch = _partial_batch(batch_idx, split_idx, n_batch)
                        lse_arr[lse_batch, head_idx, q_row_global] = lse_val

            sO_sub_base = sO[qs].base

            if cutlass.const_expr(FUSED_LDTM_STAT):
                bars.mb_bmm2_done[qs].wait(bmm2_done_phase)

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
                    head_idx,
                    CFG.TILE_O,
                    O_CHUNK,
                )
                if cutlass.const_expr(not FUSED_LDTM_STAT):
                    # cc 10.0: release the O_0-head prologue scratch to the MMA (the staged branch does it inside
                    # its loop; the next persistent tile's prologue waits on it, or the second tile deadlocks).
                    bars.mb_stats_read[qs].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)
                bars.mb_o_empty[qs].wait(o_empty_phase)
            else:
                if cutlass.const_expr(CFG.EMIT_AMAX_O):
                    _amax_o_ptr = Pointer(amax_o_tensor.iterator.raw_ptr(), dtype=cutlass.Int32)
                    _amax_o_local = cutlass.Float32(0.0)

                for chunk_idx in cutlass.range_constexpr(N_CHUNKS_O):
                    o_addr = tmem_base_epi + cutlass.Int32(tmem_O_off + chunk_idx * O_CHUNK)
                    o_chunk = nvvm.tcgen05_ld(
                        "32x32b",
                        nvvm.make_tmem_ptr(o_addr, cutlass.Float32),
                        num=O_CHUNK,
                    )
                    nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
                    if cutlass.const_expr(chunk_idx == N_CHUNKS_O - 1 and not FUSED_LDTM_STAT):
                        bars.mb_stats_read[qs].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)
                    o_scaled = o_chunk * inv_sum
                    _zero_f = cutlass.Float32(0.0)
                    o_scaled = cutlass.Vector.from_elements(
                        tuple(cutlass.Float32(arith.select(row_dead.ir_value(), _zero_f.ir_value(), o_scaled[i].ir_value())) for i in range(O_CHUNK)),
                        cutlass.Float32,
                    )
                    if cutlass.const_expr(CFG.EMIT_AMAX_O):
                        _amax_o_local = cute.math.max(_amax_o_local, _max_abs_reduction(o_scaled), ftz=True)
                    o_out = o_scaled.to(OUT_STORAGE_DTYPE)

                    col_offset_const = (chunk_idx * O_CHUNK) % D_BLOCK_SIZE
                    block_idx_const = (chunk_idx * O_CHUNK) // D_BLOCK_SIZE
                    block_offset_const = block_idx_const * TMA_O_GRANU_ELEMS
                    smem_offset = cutlass.Int32(block_offset_const + col_offset_const) + tid_in_wg * cutlass.Int32(D_BLOCK_SIZE)

                    smem_ptr = sO_sub_base.subview(smem_offset).data_ptr()
                    # Gate FIRST SMEM store (not earlier TMEM-load loop) — keeps load/FFMA/cast overlapped with prior TMA-STG drain.
                    if chunk_idx == 0:
                        bars.mb_o_empty[qs].wait(o_empty_phase)
                    smem_ptr.store_swizzled(o_out, alignment=64, swizzle=_O_SMEM_SWIZZLE)

                # fence_proxy needed before TMA reads SMEM written by tcgen05_st.
                nvvm.fence_proxy("async.shared", space="cta")
            bars.mb_o_full[qs].arrive()
            if cutlass.const_expr(not MAY_BE_EMPTY and FUSED_LDTM_STAT):
                # O_qs is drained: the NEXT tile's first BMM2 may overwrite it (its iter-0 uses init_d=False, no
                # alpha-rescale), so release it now instead of at the next loop top (cc 10.3 only, see above).
                bars.mb_bmm2_ready[qs * CFG.N_BMM2_CHUNKS + 0].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)

            # The global amax is independent of the O TMA store.  Publish O
            # first so the store warp can overlap this atomic and the next qs.
            if cutlass.const_expr(SPLIT_KV == 1 and CFG.EMIT_AMAX_O):
                if cutlass.const_expr(CFG.DTYPE_QKV == 0 and CFG.MASK_FLAGS == 0):
                    _amax_o_warp_input = cutlass.Float32(0.0)
                    if _row_valid:
                        _amax_o_warp_input = _amax_o_local
                    _amax_o_warp = cute.arch.warp_redux_sync(_amax_o_warp_input, "fmax")
                    if (tid_in_wg & cutlass.Int32(31)) == 0:
                        nvvm.atomicrmw(nvvm.AtomicOp.MAX, _amax_o_ptr, _amax_o_warp.bitcast(cutlass.Int32))
                else:
                    if _row_valid:
                        nvvm.atomicrmw(nvvm.AtomicOp.MAX, _amax_o_ptr, _amax_o_local.bitcast(cutlass.Int32))

        stat_full_phase = stat_full_phase ^ 1
        o_empty_phase = o_empty_phase ^ 1
        # P14 catch-up flip — bmm2_done_phase ^= 1 AFTER epilogue wait (else n_kv=1 multi-wave deadlocks on tile 2).
        bmm2_done_phase = bmm2_done_phase ^ 1

        q_super_idx, head_idx, batch_idx, split_idx, is_valid_tile = _load_next_coords(
            sched,
            sched_state,
            cta_in_pair,
            n_q_supers,
            n_qh,
            n_batch,
            seq_kv_lens_tensor,
            seqlen_kv,
        )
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
    sf_v_tensor: Optional[cute.Tensor],
    lse_tensor: Optional[cute.Tensor],
    amax_o_tensor: cute.Tensor,
    sinks_tensor: cute.Tensor,
    seq_kv_lens_tensor: cute.Tensor,
    o_desc_words: cute.Tensor,
    problem_size: Tuple[int, int, int, int, int, int],
    scale_softmax_log2: cutlass.Float32,
    n_thd_units: cutlass.Int32,
    # Dense padded-Q trim: separate (B,)-int32 lengths. None folds the
    # parameter and all consumers out when the specialization is disabled.
    seq_q_lens_addr: cutlass.Int64 = 0,
    thd_q_lens_tensor: Optional[cute.Tensor] = None,
    thd_kv_lens_tensor: Optional[cute.Tensor] = None,
    thd_lens_form: Optional[cutlass.Int32] = None,
    o_partial_f32: Optional[cute.Tensor] = None,
    block_table_tensor: Optional[cute.Tensor] = None,
    block_table_v_tensor: Optional[cute.Tensor] = None,
    stream: _cuda_driver.CUstream = None,
    prepared: cutlass.Constexpr[bool] = False,
    thd_origin_ptrs=None,
    thd_origin_specs: cutlass.Constexpr = None,
) -> None:
    """Build dense or packed-THD Q/K/V/O and block-scale descriptors."""
    B, QH, KH, SQ, SKV, _ = problem_size
    if cutlass.const_expr(CFG.THD_VARLEN):
        SQ = q_tensor.shape[1]
        SKV = k_tensor.shape[1]
    if cutlass.const_expr(PAGED_KV):
        # The masks clamp against what the block table can address, not the declared skv.
        SKV = block_table_tensor.shape[1] * cutlass.Int32(PAGE_SIZE)

    _O_GRANU_ELEMS = CFG.O_SWZ_BYTES // CFG.BPE_O  # O box sized in BPE_O (BF16/FP16 O)
    qk_box_q = (1, CFG.TILE_M, 1, TMA_QK_GRANU_ELEMS)
    k_rank5_layout = cute.make_layout(
        (
            k_tensor.shape[0],
            k_tensor.shape[2],
            TMA_QK_ITERS,
            k_tensor.shape[1],
            TMA_QK_GRANU_ELEMS,
        ),
        stride=(k_tensor.stride[0], k_tensor.stride[2], TMA_QK_GRANU_ELEMS, k_tensor.stride[1], 1),
    )
    k_rank5_tensor = cute.make_tensor(k_tensor.iterator, k_rank5_layout)
    qk_box_k = (1, 1, TMA_QK_ITERS, CFG.TILE_N // CFG.CTA_MMA, TMA_QK_GRANU_ELEMS)
    vo_box_v = (1, CFG.TILE_N, 1, TMA_VO_GRANU_ELEMS)
    vo_box_o = (1, CFG.TILE_M, 1, _O_GRANU_ELEMS)
    stride_order = (3, 2, 1, 0)

    # SF TMA: 5-D, box=(128, num_rows, 1, 1, 1); cga2 K_SF/V_SF narrows to (128, num_rows//CTA_MMA, ...).
    # The D192 Q/K tile contains two adjacent 512-B SF blocks. Reinterpreting
    # the tile as flat 128-B rows keeps both blocks contiguous in this 5-D map.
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
        k_rank5_tensor,
        box_dims=qk_box_k,
        stride_order=(4, 3, 2, 1, 0),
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
    # Dense SF is batched. THD SF is one packed, per-sequence-tile-padded
    # stream whose tile extent is carried dynamically by the bound view.
    sq_sf_tiles = (SQ + CFG.TILE_M - 1) // CFG.TILE_M
    skv_sf_tiles = (SKV + CFG.TILE_N - 1) // CFG.TILE_N
    if cutlass.const_expr(CFG.THD_VARLEN):
        _B_SF = 1
        _q_sf_num_tiles = sf_q_tensor.shape[2]
        _kv_sf_num_tiles = sf_k_tensor.shape[2]
    else:
        _B_SF = B
        _q_sf_num_tiles = sq_sf_tiles
        _kv_sf_num_tiles = skv_sf_tiles
    _kv_sf_batches = _B_SF
    if cutlass.const_expr(PAGED_KV):
        _kv_sf_batches = k_tensor.shape[0]
        _kv_sf_num_tiles = TILES_PER_PAGE

    def _build_sf_desc(sf_tensor, num_tiles, sf_smem_size, num_rows_box, num_heads, num_batches):
        sf_base = cutlass.Int64(sf_tensor.iterator.toint())
        tile_stride_16 = sf_smem_size // 16
        return tmap.create_tensor_map_tiled(
            global_address=sf_base,
            dtype=cutlass.Uint8,
            global_dims=[
                SF_TMA_ROW_BYTES,
                sf_smem_size // SF_TMA_ROW_BYTES,
                num_tiles,
                num_heads,
                num_batches,
            ],
            global_strides=[
                SF_TMA_ROW_BYTES // 16,
                tile_stride_16,
                cutlass.Int64(num_tiles) * tile_stride_16,
                cutlass.Int64(num_heads) * cutlass.Int64(num_tiles) * tile_stride_16,
            ],
            box_dims=[SF_TMA_ROW_BYTES, num_rows_box, 1, 1, 1],
            swizzle=tmap.TensorMapSwizzle.none,
            l2_promotion=tmap.TensorMapL2Promotion.l2_128b,
        )

    tma_q_sf_desc = _build_sf_desc(sf_q_tensor, _q_sf_num_tiles, SF_SMEM_SIZE_Q, SF_NUM_ROWS_Q, QH, _B_SF)
    tma_k_sf_desc = _build_sf_desc(sf_k_tensor, _kv_sf_num_tiles, SF_SMEM_SIZE_K, SF_NUM_ROWS_K // CFG.CTA_MMA, KH, _kv_sf_batches)
    # The BF16 PV specialization never issues an SF_V transaction. Reuse a
    # valid descriptor for the dead kernel slot; no dummy buffer is needed.
    if cutlass.const_expr(CFG.PV_BF16):
        tma_v_sf_desc = tma_k_sf_desc
    else:
        tma_v_sf_desc = _build_sf_desc(sf_v_tensor, _kv_sf_num_tiles, SF_SMEM_SIZE_V, SF_NUM_ROWS_V // CFG.CTA_MMA, KH, _kv_sf_batches)

    rows_per_cluster = CFG.TILES_Q * CFG.TILE_M * CFG.CTA_MMA
    q_clusters = (SQ + rows_per_cluster - 1) // rows_per_cluster
    grid_q_supers = q_clusters * CFG.CTA_MMA
    q_supers = grid_q_supers
    if cutlass.const_expr(CFG.THD_VARLEN):
        # D192 K is rank-5, so its sequence extent is TensorMap dimension 1;
        # V remains rank-4 with sequence extent at dimension 2.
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
                cutlass.Int32(QH),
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
        o_partial_f32,
        block_table_tensor,
        block_table_v_tensor,
        thd_origins=origins if cutlass.const_expr(thd_origin_ptrs is not None) else None,
    ).launch(
        grid=grid_shape,
        block=[CFG.THREADS_PER_CTA, 1, 1],
        cluster=(CFG.CTA_MMA, 1, 1),
        stream=stream,
    )


from cudnn.sdpa.fwd.kernels._mxfp8_host import host as _host_prepared


@lru_cache(maxsize=None)
def compile_prepared(
    d_qk: int = CFG.TILE_K,
    d_v: int = CFG.TILE_O,
    has_lse: bool = True,
    lse_kind: str = "dense",
    has_amax: bool = True,
    scale_o_in_combine: bool = False,
    static_lse_strides: Optional[tuple[int, int, int]] = None,
    thd_origin_specs=None,
) -> Callable:
    """Compile the pointer host for existing native scalar-output MXFP8 shapes."""
    if thd_origin_specs is not None and (not CFG.THD_VARLEN or PARAMS.paged_kv or CFG.SPLIT_KV != 1 or len(thd_origin_specs) != 5):
        raise ValueError("physical origins require unsplit nonpaged THD and five port declarations")
    cache_key = _template_key(globals(), locals(), "compile_prepared")
    from cudnn.sdpa.fwd.kernels._mxfp8_host import LSE_KINDS, compile_host

    if getattr(CFG, "O_BLOCK_SCALE", 0):
        raise NotImplementedError("prepared MXFP8 serves FP8 Q/K/V and scalar outputs")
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
        has_amax=has_amax,
        static_lse_strides=static_lse_strides,
        optional_amax=bool(CFG.PV_BF16),
        partial_slot=True,
        thd_origin_specs=thd_origin_specs,
    )
