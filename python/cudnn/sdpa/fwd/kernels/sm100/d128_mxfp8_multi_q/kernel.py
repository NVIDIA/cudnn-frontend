# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""DSL prefill SDPA kernel — block-scale MXFP8 (E4M3 / E5M2), d=128, SM100 (Blackwell).

Classic 2-sub-tile pipeline (TILES_Q=2, two softmax warpgroups, four correction
warps, persistent try_cancel scheduler); shares the f16 / fp8 SM100 d=128 layout
plus the MXFP8 TMEM scale-factor (SF) relayout:
  1. **cga2-only, STAGES_KV=4** (config).
  2. **512-col TMEM.**  S(256)+O(256) fill the cap, so the SF operands cannot
     park above 512; instead they are reloaded every BMM1 into transiently-free
     S_acc scratch — prologue BMM1 uses the O region (O not yet accumulated),
     steady-state BMM1 ping-pongs into the *other* sub-tile's S_acc lower region,
     gated on that tile's softmax-LDTM-done (``mb_softmax_ldtm_done``).  BMM2
     SF_P/V ride the existing bmm2_ready wait.  Stats sit on the S_acc heads
     (col 0/128, SF_STATS_OFFSET=8 clears them).
  3. **MXFP8 MMA uses the Blackwell K=32 QMMA path** — ``_MXFP8_K_DIM=0`` +
     TILE_K_HW=32.
  4. **Row-max**: cc10.0 uses a manual tcgen05_ld + software reduction; cc10.3+
     (FUSED_LDTM_STAT, set from the device capability) fuses load + row-max into
     one tcgen05.ld.red.f32.max for unmasked tiles.
  5. **exp2 split MUFU / FMA** (``_E2E_*``): 32 of the 128 columns of every
     softmax row are evaluated on the FMA pipe by ``exp2_emul_pair`` (blocks of
     4, spread over both P chunks) so the MUFU pipe stops pacing the tile --
     97 instead of 129 MUFU.EX2 per row per KV step.  The Amax_O fold is
     ``fmax_f32`` (FMNMX3).  Together +7.83 % vs develop at B=1 H=24/8 S=16K
     dense on B200 (see below).
     The split is **cc 10.0 only**: ``PARAMS.exp2_fma_split`` (auto-set from
     the build device) folds it out on every other cc, where MUFU.EX2 runs at
     twice B200's rate and the same split loses (``_E2E_ENABLED``).
"""

TEMPLATE_NAME = "prefill_d128_mxfp8"

from cudnn.sdpa.fwd.kernels._quantized import _initialize_split_amax

from cudnn.frost.compiled_cache import template_key as _template_key
import os
import sys
from functools import lru_cache
from typing import Callable, Optional, Tuple

from cutlass.experimental import primitives as nvvm
from cutlass.experimental.primitives import vote_sync, VoteSync
from cutlass.experimental.cuda import tensor_map as tmap
from cutlass._mlir.dialects import arith, llvm

import cutlass
from cutlass.base_dsl.typing import Pointer
from cutlass.experimental import primitives as prims
import cutlass.cute as cute
from cudnn.frost.tile_dsl.mask import _div_up
import cuda.bindings.driver as _cuda_driver  # noqa: F401

from dataclasses import dataclass, replace
from typing import NamedTuple

from cudnn.sdpa.fwd.config_common import E4M3_P_CAST_LOG2_SCALE, TemplateParams
from cudnn.sdpa.fwd.kernels.sm100.d128_mxfp8_multi_q.config import make_cfg_d64, make_cfg_d128

# The template loader (api_dsl._load_kernel_module) injects FROST_TEMPLATE_PARAMS
# as a module global before this body runs; the default keeps direct import usable.
PARAMS: TemplateParams = globals().get("FROST_TEMPLATE_PARAMS", TemplateParams())
# One pipeline, two head-dim geometries: d128 and the native d64 (gpt-oss class),
# selected by TemplateParams.d_flavor exactly as in d128_f16_multi_q/kernel.py.
# The d128 flavor runs three K/V stages at cga1 (config_sm100.make_cfg_d128: the scale-factor staging still fits
# next to the aliased Q/O slab; the per-tensor fp8 sibling keeps the default two).
_MAKE_CFG = {64: make_cfg_d64, 128: lambda p: make_cfg_d128(p, cga1_kv_stages=3)}
if PARAMS.d_flavor not in _MAKE_CFG:
    raise ValueError(f"prefill_d128_mxfp8: d_flavor must be 64 or 128; got {PARAMS.d_flavor}")
CFG, _TMA = _MAKE_CFG[PARAMS.d_flavor](PARAMS)
if PARAMS.dual_kv_stream:
    raise ValueError("sm100/prefill_d128_mxfp8: dual_kv_stream (two KV streams over one Q tile) is served by sm100/d128_fp8_dual_kv/kernel.py only")
# Lowering of the CLC scheduler's credit arrive (``tile_dsl.scheduler.read_tile_id_arrive``, every call site below): False =
# the lane-compare BRANCH form, True = the single predicated arrive of PR #1169.  Both land the same arrives from the same
# lanes (READ_TILE_ARRIVERS unchanged), so this is a per-SPECIALIZATION tuning constant, keyed on the compile-time mask bits
# that select the dense and the masked softmax arms (``CFG.MASK_FLAGS == 0`` is this kernel's dense gate): the branch form on
# the UNMASKED specialization, the predicated form (develop's) wherever a mask arm -- causal / SWA / padded -- is compiled in.
# Historical broadcast-credit measurements on B200 (A/B/A x3, CUPTI medians, O / Stats / Amax_O bit-identical, 2026-09-22), stacked on this branch's exp2
# split; branch form vs predicated form:
#   B=1 H=24/8 S=16K dense (MASK_FLAGS == 0), NATURAL          +8.14 % (ctrl 0.15)  -> branch form here (False)
#   B=1 H=24/8 S=16K top_left causal, LPT (the proposed plan)  -5.13 % (ctrl 0.10)  -> predicated form kept (True)
#   the same causal cell with NATURAL pinned                   -0.84 % (ctrl 0.09)
#   d192x128 MXFP8 sibling, H=128 S=8K dense                   +6.84 % (ctrl 0.04)  -> branch form there too
# Mechanism OPEN: a kernel-wide ptxas reschedule of the softmax body (the predicated form sinks the dense arm's alpha / stats
# publish to the end of the exp burst; the branch form is what loses on the masked body).  Per-specialization tuning
# constant; re-measure before changing. With leader-only credits, the GB200 follow-up on PR #1547 also favors the dense
# branch: switching to the predicated form lost 2.5-4.1% across S=4K/8K/16K on two GPUs. A clock-limited engineering
# board showed the opposite sign, so exp2_fma_split is not a sufficient key for widening this choice to all cc 10.0.
# test_sdpa_fwd_mxfp8_sm100.py checks that every site consumes this choice and separately checks whole-kernel SASS;
# it does not freeze a performance winner or this expression.
PREDICATED_CREDIT_ARRIVE: bool = CFG.MASK_FLAGS != 0
# The named barrier that couples the two softmax warpgroups around the P stores (WG1 admitted after WG0's P
# stores, WG0 released once WG1 is ready).  Per-specialization tuning constant like PREDICATED_CREDIT_ARRIVE:
# dropping it is worth 2.4 % (S=2K) / 3.8 % (S=8K) on the causal (masked) specialization on B200 and neutral on
# B300, but the DENSE specialization loses 2.7-3.6 % without it (B200, llama GQA 2K/4K, A/B/A x2) -- so the dense
# build keeps the barrier and every masked build runs the two warpgroups uncoupled.
SOFTMAX_WG_BARRIER: bool = CFG.MASK_FLAGS == 0

if PARAMS.softmax_f16:
    raise ValueError("prefill_d128_mxfp8_sm100: softmax_f16 is per-tensor-FP8-on-SM107 only (softmax_precision knob domain)")
Cfg = type(CFG)
# LDTM.STAT — fused `tcgen05.ld.red.f32.max` (S_acc load + row-max in one op) — is a
# cc10.3+ capability; cc10.0 lacks it and uses the manual tcgen05_ld + software
# row_max_reduction_64 (default 0). api_dsl sets this from the device capability at
# compile time; a distinct value yields a distinct kernel specialization (cache key).
FUSED_LDTM_STAT = int(PARAMS.fused_ldtm_stat)
# sdpa_mxfp8(causal_exclude_own_block=B) (TemplateParams.causal_exclude_own_block; 0 = plain causal): the causal bound
# tightened to keys j < B * floor(q / B), i.e. the band's last key for row q is B * floor(q / B) - 1.  With B = 32 every
# V scale block the row reads covers fully visible tokens only (NVIDIA/TransformerEngine#3248).  Two sites read it: the
# score mask (_softmax_kv_body) and the empty-row geometry (rows 0 .. B-1 read no key: O = 0, Stats = -inf); both take
# the row's TOKEN index, so PackGQA rows are anchored correctly.  Nothing else changes: the LEFT / unmasked / RIGHT kv
# split and the phantom-step tests stay on the causal diagonal.  That stays exact for any q tile start q0: the unmasked
# segment ends at kv tile floor(q0 / TILE_N), whose first key TILE_N * floor(q0 / TILE_N) <= B * floor(q0 / B) since
# TILE_N is a multiple of B, so every unmasked tile is fully visible under the tighter bound too; a phantom tile (no key
# under the causal bound) has none under it either; and a tile that only the tighter bound empties rides the masked
# segment.  Split-KV narrows those same bounds per split (_bounds_for_tile_split).
OWN_BLOCK = int(PARAMS.causal_exclude_own_block)


def _causal_row_bound(q_abs):
    """The row index the causal band is anchored on: ``q_abs`` itself, or ``B * floor(q_abs / B) - 1`` under
    causal_exclude_own_block=B (a trace-time branch; the plain-causal rendering is unchanged)."""
    if cutlass.const_expr(OWN_BLOCK != 0):
        return (q_abs // cutlass.Int32(OWN_BLOCK)) * cutlass.Int32(OWN_BLOCK) - cutlass.Int32(1)
    return q_abs


# THD / varlen (CFG.THD_VARLEN=1) follows the device-built-metadata +
# plan-time-envelope design (write_thd_meta, issue #552 / PRs #606, #608) used
# by the f16 kernels: packed [1,T,H,D] Q/K/V/O with DYNAMIC token extents, the
# setup kernel builds the [kv|cu_q|cu_k] metadata + per-batch O TMA descriptors
# device-side, and the launch grid is machine-sized under a device-read live
# unit bound (issue #618; dead units decode the batch == n_batch sentinel and
# drain).  MXFP8-only addition: the SF
# tensors travel PACKED per-sequence-TILE-padded (the shared MXFP8 quantizer
# writes SF tiles at cu_sf[b] + local_tile; this kernel reads them with the
# matching tile base from _thd_sf_tile_bases) as [1, H, Σ_b ceil(S_b/TILE),
# SF_SMEM] with a DYNAMIC packed tile extent — the SF descriptors use B=1 and
# the bound view's tile extent.  Dense path byte-identical.
TMA_QK_ITERS = _TMA.QK_ITERS
TMA_VO_ITERS = _TMA.VO_ITERS
TMA_QK_GRANU_ELEMS = _TMA.QK_GRANU_ELEMS
TMA_VO_GRANU_ELEMS = _TMA.VO_GRANU_ELEMS

# O TMA box params follow O's swizzle, not V's — required when V_SWZ_B != O_SWZ_B.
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
    # `wait` (free fn) — still used for sched.mb_* + mb_softmax_ldtm (not in Bars).
    wait,
    arrive_on_leader,
    arrive_on_leader_release,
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
    amax_to_ue8m0_rp,
    e4m3_scale_rcp,
    fp32_to_e2m1_pack,
    fp32_to_fp8_pack,
    # cc10.0: the MASK_NONE fast path uses manual tcgen05_ld + row_max_reduction_64.
    # cc10.3+ (FUSED_LDTM_STAT) fuses load + row-max into tmem_load_max_reduction_x64.
    exp2_mixed,
    fmax_f32,
    opaque_f32_zero,
    row_reduction_pair_64,
    row_max_reduction_64,
    tmem_load_max_reduction_x64,
    vec_scale_pair,
)
from cudnn.frost.tile_dsl.mma import mma_ss, mma_ts_step
from cudnn.frost.tile_dsl.tma import (
    tma_load_tile,
    tma_store_tile,
    tma_store_subtile,
    tma_store_commit,
    tma_store_wait,
    bulk_copy,
    bulk_copy_multicast,
    tma_tensormap_acquire,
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

# In the experiment Q/K stay MXFP8 while softmax(P) and V are BF16. The two
# operand byte widths must stay independent: CFG.BPE describes Q/K, CFG.BPE_V
# describes V, and P occupies the matching BF16 TMEM packing.
V_STORAGE_DTYPE = cutlass.BFloat16 if CFG.PV_BF16 else STORAGE_DTYPE

P_STORAGE_DTYPE = cutlass.BFloat16 if CFG.PV_BF16 else STORAGE_DTYPE
# P -> fp8 cast bias (internal; MXFP8's input block SFs cover Q/K/V, while P uses its own
# internal TMEM block SF when DYNAMIC_SF_P is enabled). Base P is quantized as
# P * 2**P_CAST_LOG2_SCALE so P down to 2^-17 (E4M3) of the row max stays above the subnormal
# floor. For E5M2 (P_CAST_LOG2_SCALE = 4, RESCALE_THRESHOLD = 4), the unshifted cast peaks at
# 2^(4 + 4) = 256. For E4M3 under DYNAMIC_SF_P (P_CAST_LOG2_SCALE = 8, RESCALE_THRESHOLD = 4),
# any unrescaled per-tile excess delta = max(current_max - new_total_max, 0) in (0, 4] is rounded
# up to an integer shift k = ceil(delta) in {1, 2, 3, 4} (mxfp8_p_dynamic_shift): exp_bias increases
# by k so the pre-cast E4M3 value peaks at 2^(8 + delta - k) <= 2^8 = 256 < 448, while UE8M0
# exponent 127 + k is written to tmem_SF_P (restoring 2^k in tcgen05.mma) and new_p_sum is
# multiplied by 2^k so O_acc / total_sum, LSE, and the sink term remain invariant. A BF16 P is unbiased.
P_CAST_LOG2_SCALE = 0.0 if CFG.PV_BF16 else (E4M3_P_CAST_LOG2_SCALE if CFG.DTYPE_QKV == 0 else 4.0)
DYNAMIC_SF_P: bool = CFG.DTYPE_QKV == 0 and not CFG.PV_BF16

MMA_KIND = nvvm.MMABlockScaleKind.MXF8F6F4
SCALE_VEC_SIZE = nvvm.Tcgen05MMAScaleVecSize.BLOCK32

# exp2 split between the MUFU and the FMA pipe.  With TILE_N=128 exps per row per KV step the
# MUFU pipe (4 lanes/clk/SMSP) is the softmax warps' longest pipe on SM100 (2 warpgroups x 128
# rows x 128 exps per SM per step = 2048 clk against ~1024 clk of block-scale MMA) while the
# FP32 pipe has slack, so a compile-time subset of the columns is evaluated by
# ``tile_dsl.pointwise.exp2_emul_pair`` (6 packed FP32 / INT instructions per pair, no MUFU)
# instead of ``ex2.approx``.  Pattern: of every _E2E_FREQ consecutive columns the LAST _E2E_RES
# are emulated, none at or past _E2E_LIMIT -- the same SHAPE the cuDNN backend kernel uses; the
# distribution is re-tuned for ptxas's schedule of THIS kernel (the backend pins its interleave
# with compiler scheduling hints, here the block size and the spread are what ptxas gets to work with).
# MEASURED on B200 (B=1 H=24/8 S=16K d128 dense fwd, Stats + Amax_O, A/B/A, controls <= 0.2 %),
# speed vs the backend's own pattern (16, 8, 72) = 32 columns in blocks of 8, chunk a only:
#   (16, 4, 128)  32 columns in blocks of 4 over BOTH chunks   +1.63 %   <- shipped
#   ( 8, 2, 128)  32 columns in blocks of 2                    -0.92 %
#   (32, 8, 128)  32 columns in blocks of 8 over both chunks   -5.31 %
#   (16, 2, 128)  16 columns                                   -3.83 %
#   (20, 4, 128)  24 columns in blocks of 4                    -4.16 %   (vs (16, 4, 128))
#   (12, 4, 128)  40 columns in blocks of 4                    -6.81 %   (vs (16, 4, 128))
#   (16, 6, 128)  48 columns in blocks of 6                    -5.17 %
#   (16, 8,  96)  48 columns in blocks of 8                    -5.34 %
#   (16, 8, 128)  64 columns in blocks of 8                    -8.73 %
# and (16, 8, 72) itself is +8.15 % over the all-MUFU kernel; the shipped pattern is +9.73 % over
# it (both on the pre-#1169 base 9b9f3278 the sweep ran on -- the table's DELTAS are what carries).
# The FINAL tree vs develop (e14c9cbe; B200, A/B/A x3, CUPTI medians, one process per slot):
# +7.83 % at B=1 H=24/8 S=16K dense (2.217 -> 2.056 ms), +7.05 % at S=8K, +8.41 % at S=32K,
# +8.97 % at H=128/128 S=16K, +9.56 % causal at a pinned scheduler policy -- 6.6 % of time behind
# the cuDNN backend kernel on develop's base.  The remaining gap is the #1169 credit arrive, which
# PREDICATED_CREDIT_ARRIVE (above) restores to the branch form on the unmasked specialization.
# 32 columns is the count (24 and 40 both lose), blocks of 4 over both chunks is the shape.  At
# TILE_N=128 the shipped pattern emulates columns 12..15 of every 16 (8 blocks): MUFU.EX2 per row
# per step 129 -> 97; sm_100a SASS of the whole kernel MUFU.EX2 258 -> 194.  Numerics: the
# emulation's max relative error is 8.8e-5 (pointwise.EXP2_EMUL_MAX_REL_ERR), the kernel's LSE
# reads 6.1e-6 vs an fp64 reference (the backend 6.0e-6, the all-MUFU kernel 1.6e-6; bar 1e-4), O
# is unchanged to the bf16 output rounding.  The pattern is a ptxas-schedule property of this
# kernel: a sibling kernel needs its own sweep, not this table.
_E2E_FREQ = 16
_E2E_RES = 4
_E2E_LIMIT = CFG.TILE_N
# ARCH GATE.  The split is claimed per kernel AND per arch: it trades MUFU.EX2 pipe-time for FMA pipe-time, so
# its sign follows the part's MUFU rate.  MEASURED (2026-09-22, one CTA of independent ex2 / fma chains timed with
# %clock64, so every op is issue-bound): MUFU.EX2 = 16 elements/clk/SM on sm_100a (B200) and 32 on sm_107a
# (Rubin), the FP32 pipe ~120 lanes/clk/SM on both.  So an emulated exp2 (6 packed FP32 / INT instructions per
# pair) costs 0.96x the MUFU time it frees on B200 (+7.83 % vs develop here, S=16K) and 1.99x on Rubin, where the sm107 port of the
# same pattern MEASURED -9..-10 %.  DOCUMENTED (NVIDIA's Blackwell Ultra material, FlashAttention-4 s2.2): sm_103a
# (GB300) doubles SFU exp2 throughput to 32/clk/SM -- the Rubin regime -- so on cc 10.3 the split is INFERRED to
# lose and stays OFF.  ``PARAMS.exp2_fma_split`` is auto-set by the adapter from the BUILD device
# (api_dsl._exp2_fma_split_for: cc == (10, 0), the arch the split was measured on) and folded here at trace
# time: off, ``_E2E_PAIRS`` are empty and both exp2 sites trace ``cute.math.exp2`` -- the develop spelling
# (MUFU.EX2 258 on the whole sm_100a kernel; the SASS pin's cc 10.3 arm).  Widen the cc set only after an A/B on
# the new part.  The standalone default (``TemplateParams()``) is the all-MUFU kernel.
_E2E_ENABLED = bool(PARAMS.exp2_fma_split)
# Emulated columns per row (32 of CFG.TILE_N=128 with the gate on, 0 off), and the MUFU.EX2 the softmax still
# issues per row per KV step (the alpha exp2 plus the 96 MUFU columns = 97; 129 with the gate off).
_E2E_EMULATED_COLS = (_E2E_LIMIT // _E2E_FREQ) * _E2E_RES if _E2E_ENABLED else 0
if not (0 <= _E2E_RES <= _E2E_FREQ and _E2E_FREQ % 2 == 0 and _E2E_RES % 2 == 0 and _E2E_LIMIT % _E2E_FREQ == 0):
    raise ValueError(f"{__name__}: exp2 emulation pattern freq={_E2E_FREQ} res={_E2E_RES} limit={_E2E_LIMIT} must be even with 0 <= res <= freq | limit")
# The softmax body walks the row as two 64-wide chunks (CHUNK in _softmax_kv_body).
_SOFTMAX_CHUNK = 64


def _e2e_pairs(chunk: int, chunk_elems: int = _SOFTMAX_CHUNK) -> frozenset:
    """Pair indices (pair p = columns 2p, 2p+1 of the chunk) that ``exp2_mixed`` emulates."""
    return frozenset(
        p
        for p in range(chunk_elems // 2)
        if ((chunk * chunk_elems + 2 * p) % _E2E_FREQ) >= (_E2E_FREQ - _E2E_RES) and (chunk * chunk_elems + 2 * p) < _E2E_LIMIT
    )


_E2E_PAIRS = tuple(_e2e_pairs(c) if _E2E_ENABLED else frozenset() for c in range(CFG.TILE_N // _SOFTMAX_CHUNK))
if 2 * sum(len(p) for p in _E2E_PAIRS) != _E2E_EMULATED_COLS:
    raise ValueError(f"{__name__}: exp2 emulation pairs cover {2 * sum(len(p) for p in _E2E_PAIRS)} columns, expected {_E2E_EMULATED_COLS}")

# Amax_O fold spelling.  ``cute.math.max`` (arith.maxnumf) lowers to compare + select: 3 FSETP + 2 FSEL
# per O element per lane per tile in the correction epilogue (sm_100a SASS: 782 FSETP / 780 FSEL);
# ``fmax_f32`` (PTX max.f32) fuses to FMNMX3 with |x| in the operand modifier -- the sm107 spelling
# (PR #1129).  Same value for every finite input (the row_dead select has already zeroed garbage).
# MEASURED on B200 (B=1 H=24/8 dense, A/B/A, controls <= 0.05 % except where noted) vs the
# compare+select spelling on the exp2-split kernel: S=8K +1.84 %, S=16K +0.79 % (x3) / +1.06 % (x2,
# control 0.63 %), S=32K +0.51 % -- positive at long S here, unlike the sm107 d128 fp8 precedent
# (frost-tile-dsl.md s11).  sm_100a SASS FSETP 782 -> 19, FSEL 780 -> 270, FMNMX3 124 -> 252.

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


# SF_NUM_BLOCKS_K: 1 (TILE_K=128).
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
    store_fp32_partial_tile_coalesced as _store_fp32_partial_tile_coalesced,
    Bars,
    KvLoopBounds,
    make_classic_bars,
    compute_kv_loop_bounds,
    lpt_tile_coords,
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
oBufferElems = CFG.TILE_M * CFG.TILE_O // CFG.O_PACK_DIV

qTmaTransactionBytes = qBufferElems * CFG.BPE * CFG.CTA_MMA
kTmaTransactionBytes = kBufferElems * CFG.BPE * CFG.CTA_MMA
vTmaTransactionBytes = vBufferElems * CFG.BPE_V * CFG.CTA_MMA

CGA_TILE_M = CFG.TILES_Q * CFG.TILE_M * CFG.CTA_MMA
# THD uses a persistent grid + device-bounded claim counter (not the CLC
# envelope). The adapter caps the launch at min(envelope, SMs / CGA_SIZE)
# and the setup kernel publishes the live unit total it stops at.
THD_PERSISTENT = True


# SM100 is always cga2 → LPT reverse-row count in CGA-tile units.
_sdpa_h = make_sdpa_helpers(CFG, lpt_q_tiles_in_cga_units=True)
_decode_initial = _sdpa_h.decode_initial
_decode_payload = _sdpa_h.decode_payload
# qtrim variant: collapses the KV loop for CGA tiles entirely past the
# per-batch actual Q length (SEQ_Q_LENS_PRESENT; folds to plain bounds otherwise).
_bounds_for_tile = _sdpa_h.bounds_for_tile_qtrim
_resolve_seqlen_kv = _sdpa_h.resolve_seqlen_kv
_resolve_seqlen_q = _sdpa_h.resolve_seqlen_q

# THD / varlen — flat-grid decode + tma-offset closures (CFG-bound) from the
# factory; the setup kernel + TENSOR_MAP_QWORDS from the shared
# kernels thd_helpers.py.  Gated by CFG.THD_VARLEN (folds out: _thd_tma_offsets
# is (0, 0, batch_idx) and _thd_sf_tile_bases (0, 0) dense — TMA coords
# byte-identical).  Supported at cga1 and cga2 (TILES_Q=2 → two Q slabs /
# O stores per tile).  seq_kv_lens overloaded as the THD metadata buffer
# (int32 len 4B+4): [0..B-1]=seq_kv_lens [B..2B]=cu_q(B+1) [2B+1..3B+1]=cu_k(B+1)
# [3B+2..4B+1]=batch_remap(B) [4B+2]=live units [4B+3]=claim counter
# — built DEVICE-side by the setup kernel (issue #552).  The decode walks
# batch_remap on EVERY THD flavor, so the setup kernel must fill it; the
# trailing two words are read only by the persistent schedulers.
# MXFP8-only: _thd_sf_tile_bases returns the per-sequence SF-tile prefix bases
# (cu_sf_q_base / cu_sf_k_base) for the packed scale-factor layout.
from cudnn.sdpa.fwd.kernels.thd_origins import build_thd_origins, origin_map_ptr, origin_tensors, origin_tma_slice
from cudnn.frost.tile_dsl.thd import exit_if_dead_thd_cluster, thd_port_origin
from cudnn.sdpa.fwd.kernels.thd_helpers import build_thd_meta_o_kv_descs_kernel as _build_thd_meta_o_kv_descs_kernel, TENSOR_MAP_QWORDS, THD_SETUP_THREADS

_TENSOR_MAP_QWORDS = TENSOR_MAP_QWORDS
_dispatch_decode_initial = _sdpa_h.dispatch_decode_initial
_dispatch_decode_payload = _sdpa_h.dispatch_decode_payload
_thd_tma_offsets = _sdpa_h.thd_tma_offsets

# === PackGQA ===
# PackGQA is not supported for MXFP8 with the current SF contract: sf_q arrives
# as one opaque 512-byte F8_128x4 atom per (batch, head, 128-row tile) with
# intra-atom byte order (r%32)*16 + (r//32)*4 + c. The finest TMA-addressable
# unit inside an atom (16 B) bundles source rows {m, m+32, m+64, m+96} of one
# head, while a packed tile row j needs token j//G of head j%G — expressing that
# gather needs a 4-byte-stride dim (illegal: TMA global strides are 16-B units)
# and 6 dims (> the 5-dim TMA max).
# Unblock options (all change the contract or add a pass): a packed upstream SF
# layout, a device-side repack kernel, or an in-kernel quadrant gather + SMEM
# permute.
# PackGQA on MXFP8: a packed tile row j is token j // G of head j % G, and the G heads' scale factors
# sit in G different F8_128x4 atoms, so the TMA-LDG warp GATHERS them (one 4-byte word per row, at the
# atom's (r%32)*16 + (r//32)*4 -- see _gather_sf_q) into the SF_Q SMEM tile in the very atom order the
# tcgen05.cp expects, in place of the one-atom TMA load.  Q itself, K/V and their scale factors, P/V
# block scaling and the O store are per row or per KV head and follow the per-tensor sibling's packing.
# Under cga2 each CTA gathers its own 128 rows; the leader's mb_q_full then expects only the Q bytes
# and one extra arrive from the peer's TMA-LDG warp (make_classic_bars q_full_arrivers).  Limits of
# this first form: a plain (not block-scaled) O and dense (not THD) batches.
HEADS_PER_TILE = CFG.QH_PER_KH if CFG.PACK_GQA else 1
TOKENS_PER_TILE = CFG.TILE_M // HEADS_PER_TILE
# Per-KV-step ring waits spin (hint-less SYNCS.PHASECHK + branch) on cc10.3, as the per-tensor sibling does: the
# single-warp TMA / MMA waits sit on the S -> softmax -> P -> PV chain and the timed try_wait's wake-up latency idles
# the tensor pipe there.  Whole-tile idle waits keep the sleeping form.
SPIN_RING_WAITS: bool = bool(getattr(PARAMS, "fused_ldtm_stat", 0))
if CFG.PACK_GQA and CFG.O_BLOCK_SCALE > 0:
    raise ValueError("prefill_d128_mxfp8_sm100: PACK_GQA with a block-scaled O is unsupported")
if CFG.PACK_GQA and CFG.THD_VARLEN:
    raise ValueError("prefill_d128_mxfp8_sm100: PACK_GQA with THD is unsupported")

# === KV split ===
#
# Mechanics live in _common_blackwell.make_split_helpers, shared with the other
# SM100 prefill flavors: each Q tile's KV loop range is cut into SPLIT_KV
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
# Plain (non block-scaled, unsplit) O is published and TMA-stored per swizzle-width column block (64 bf16 columns):
# each block's cp.async.bulk.tensor leaves the SM's in-order TMA engine while the correction still converts the
# next block, instead of the whole 64 KiB tile queueing at the end ahead of the next tile's Q / K / V loads.
O_STORE_PARTS = TMA_O_ITERS_HOST if (CFG.O_BLOCK_SCALE == 0 and SPLIT_KV == 1) else 1
MAY_BE_EMPTY = _split_h.MAY_BE_EMPTY

# Phantom steps (a sub-tile's fully masked KV step) only exist under a causal or band mask: everything they add to the
# MMA and softmax warps is compiled out otherwise.
# Kept to plain fixed-length tiles: with per-batch lengths, a sink or possibly-empty tiles the extra control flow made ptxas
# run away on the causal + sink + zero-length-batch instance; the shapes that benefit (banded / causal BSHD) are plain.
PHANTOM_ENABLED: bool = (CFG.MASK_FLAGS & (MASK_CAUSAL | MASK_SWA)) != 0 and not (CFG.THD_VARLEN or CFG.SEQ_Q_LENS_PRESENT or CFG.HAS_SINK)

PAGED_KV = bool(CFG.PAGED_KV)
# Replace the tail tile's fully padded V scale blocks before BMM2: THD, and the padded mask compiled against the scalar
# S_kv with no lengths buffer (kv_tail_mask).  Not in the BF16-PV build, which has no V scale slab (sV_SF aliases sK_SF).
SANITIZE_V_SF_TAIL: bool = (not CFG.PV_BF16) and (bool(CFG.THD_VARLEN) or ((CFG.MASK_FLAGS & MASK_PADDED) != 0 and not CFG.SEQ_KV_LENS_PRESENT))
PAGE_SIZE = CFG.PAGE_SIZE if PAGED_KV else 0
if PAGED_KV and PAGE_SIZE % CFG.TILE_N != 0:
    # A page holds whole 128-row F8_128x4 SF atoms (config_sm100 cannot tell MXFP8 from per-tensor FP8).
    raise ValueError(f"prefill_d128_mxfp8_sm100: paged_kv needs page_size to be a multiple of {CFG.TILE_N}; got {PAGE_SIZE}")
TILES_PER_PAGE = PAGE_SIZE // CFG.TILE_N if PAGED_KV else 1
_decode_initial_split = _split_h.decode_initial_split
_decode_payload_split = _split_h.decode_payload_split
_bounds_for_tile_split = _split_h.bounds_for_tile_split
_nomask_range_split = _split_h.nomask_range_split
_partial_batch = _split_h.partial_batch
_thd_sf_tile_bases = _sdpa_h.thd_sf_tile_bases


# Kernel TMEM layout — P aliases S_acc tail (4:1 fp8 pack); SF tiles cols 512..543; Stats outside S/O range.
@dataclass(frozen=True)
class KernelTmemLayout:
    # Blackwell SM10.0 512-col TMEM cap.
    TOTAL_COLS: int = 512

    S0_OFF: int = 0
    S1_OFF: int = 128

    O0_OFF: int = 256
    O1_OFF: int = 384

    # FP8 P is 4:1-packed at the S_acc tails (96 / 224); the lower halves of each
    # S_acc slot (< P) are free for stats + reloaded SF (cuDNN mxfp8 scheme).
    # Each logical P cross-inplaces the OPPOSITE S_acc tail (the d192 scheme): P0 lives in S_acc_1, P1 in S_acc_0, so
    # the next QK^T[sub] can be issued before PV[sub] has consumed P[sub] -- the softmax stores P[sub] only after the
    # other sub-tile's S has been loaded (mb_p_inplace), see _softmax_kv_body / _mma_warp_group.
    P0_OFF: int = 192 if CFG.PV_BF16 else 224
    P1_OFF: int = 64 if CFG.PV_BF16 else 96

    # Stats on the S_acc heads (col 0 / 128); SF_STATS_OFFSET clears them.
    STATS_OFF: int = 0
    STATS_STRIDE: int = 128
    SF_STATS_OFFSET: int = 8
    SF_AFTER_P_OFFSET: int = 32

    # --- MXFP8 SF operands.  512-col cap leaves no room above S∪O, so SF is
    # RELOADED every MMA into transiently-free scratch (all offsets derive from
    # SF_TMEM_COLS_*).
    #
    # Steady-state BMM1: SF_Q/K ping-pong into the OTHER sub-tile's S_acc lower
    # region, gated on that tile's softmax-LDTM-done (mb_softmax_ldtm_done):
    #   sub0 (writes S_acc_0) -> hides SF in S_acc_1 head; sub1 -> S_acc_0 head.
    SF_Q0_OFF: int = 128 + SF_STATS_OFFSET  # 136
    SF_K0_OFF: int = 128 + SF_STATS_OFFSET + SF_TMEM_COLS_Q  # 140
    SF_Q1_OFF: int = SF_STATS_OFFSET  # 8
    SF_K1_OFF: int = SF_STATS_OFFSET + SF_TMEM_COLS_Q  # 12
    # Prologue BMM1: O not yet accumulated -> O_0 region is dead scratch (the
    # first BMM2 overwrites it with accumulate=False).  No LDTM wait needed.
    SF_Q0_PRO_OFF: int = 256  # O_0 head
    SF_K0_PRO_OFF: int = 256 + SF_TMEM_COLS_Q  # 260
    SF_Q1_PRO_OFF: int = 256 + SF_TMEM_COLS_Q + SF_TMEM_COLS_K  # 264
    SF_K1_PRO_OFF: int = 256 + 2 * SF_TMEM_COLS_Q + SF_TMEM_COLS_K  # 268
    # BMM2 SF_P/V per sub-tile (S_acc region + SF_AFTER_P_OFFSET); the existing
    # bmm2_ready wait already proves softmax read all of S_acc, so no extra gate.
    # BMM2 SF_P/V scratch follows its cross-inplaced P operand (S_acc_1 region for sub0, S_acc_0 for sub1).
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
    o_partial_f32: Optional[cute.Tensor] = None,
    block_table_tensor: Optional[cute.Tensor] = None,
    block_table_v_tensor: Optional[cute.Tensor] = None,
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
    sf_q_base: cutlass.Int64 = 0,
    sf_q_tiles: cutlass.Int32 = 0,
    prepared_sfo_geometry: cutlass.Constexpr = None,
    thd_origins: Optional[cute.Tensor] = None,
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
        exit_if_dead_thd_cluster(seq_kv_lens_tensor, n_batch, CFG.CGA_M)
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
    sV_raw = cutlass.Array(V_STORAGE_DTYPE, CFG.STAGES_KV * vBufferElems, alignment=1024, space=cutlass.AddressSpace.smem)
    sO_raw = cutlass.Array(OUT_STORAGE_DTYPE, CFG.TILES_Q * oBufferElems, alignment=1024, space=cutlass.AddressSpace.smem)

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
        tma_loads_per_tile=TMA_QK_ITERS,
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
    K_SF_BYTES_PER_PEER = SF_SMEM_SIZE_K // CFG.CTA_MMA
    V_SF_BYTES_PER_PEER = SF_SMEM_SIZE_V // CFG.CTA_MMA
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
        # BF16 BMM2 has no scale operands. Keep the generic helper signatures
        # intact by borrowing identically sized Q/K SF tiles; no hybrid code
        # reads them. This avoids allocating the four-stage P/V SF slabs.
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

    bars = make_classic_bars(CFG, q_full_arrivers=(CFG.CTA_MMA if CFG.PACK_GQA else 1), o_parts=O_STORE_PARTS)

    # SM100 mxfp8-only cross-CTA barrier (not in the shared Bars NamedTuple):
    # softmax[sub] signals "S_acc[sub] LDTM into registers is done" so the leader
    # MMA may reload SF_Q/K into that tile's S_acc scratch (steady-state ping-pong).
    # Leader-waited (P8): both CTAs' softmax arrive_on_leader → init = CTA_MMA.
    mb_softmax_ldtm = cutlass.Array(cutlass.Int64, CFG.TILES_Q, alignment=16, space=cutlass.AddressSpace.smem)
    # Per-CTA one-way handoffs guarding the cross-inplaced P stores: softmax[sub] publishes one token per KV step once
    # its four warps have loaded S_acc[sub] into registers; P0 consumes S1 tokens, P1 consumes S0 tokens one phase
    # later, so the next QK^T[sub0] may issue before the previous PV[sub0] (d192 scheme).
    mb_p_inplace = cutlass.Array(cutlass.Int64, CFG.TILES_Q, alignment=16, space=cutlass.AddressSpace.smem)
    # Per-sub-tile "stats(kv) consumed" gate (correction -> leader MMA, one token per steady step): BMM1[sub](kv+1) is
    # now issued before the PV[sub](kv) waits, so bmm2_ready no longer orders the correction's read of stats(kv) (S_acc
    # head) before that S overwrite; the MMA waits this token instead (one elected lane per correction warp arrives).
    mb_stat_read = cutlass.Array(cutlass.Int64, CFG.TILES_Q, alignment=16, space=cutlass.AddressSpace.smem)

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
                bars.mb_stats_read[qs].init()
                for _p in cutlass.range_constexpr(O_STORE_PARTS):
                    bars.mb_o_full[qs * O_STORE_PARTS + _p].init()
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
            for qs in cutlass.range_constexpr(CFG.TILES_Q):
                # Leader-waited (P8): each softmax warp elect-arrives after its own
                # S_acc LDTM+wait → SOFTMAX_WG_WARPS arrives per CTA × CTA_MMA CTAs.
                nvvm.mbarrier_init(mb_softmax_ldtm.subview(qs), CFG.SOFTMAX_WG_WARPS * CFG.CTA_MMA)
                nvvm.mbarrier_init(mb_p_inplace.subview(qs), CFG.SOFTMAX_WG_WARPS)
                nvvm.mbarrier_init(mb_stat_read.subview(qs), CFG.CORRECTION_WARPS * CFG.CTA_MMA)
            bars.mb_tmem_dealloc.init()
            bars.mb_empty_mainloop.init()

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
            seqlen_q=seqlen_q,
            seqlen_kv=seqlen_kv,
            scale_log2=scale_softmax_log2,
            tmem_ptr_i32=tmem_ptr_i32,
            sQ=sQ,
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
            qh_per_kh=qh_per_kh,
        )

    elif warp_idx >= CFG.SOFTMAX_WG1_BASE and warp_idx < CFG.SOFTMAX_WG1_BASE + CFG.SOFTMAX_WG_WARPS:
        nvvm.setmaxregister(CFG.SOFTMAX_REGS, nvvm.SetMaxRegisterAction.INCREASE)
        _softmax_warp_group(
            sub_tile_id=1,
            seqlen_q=seqlen_q,
            seqlen_kv=seqlen_kv,
            scale_log2=scale_softmax_log2,
            tmem_ptr_i32=tmem_ptr_i32,
            sQ=sQ,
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
            qh_per_kh=qh_per_kh,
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
            mb_stat_read=mb_stat_read,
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
            qh_per_kh=qh_per_kh,
            o_partial_f32=o_partial_f32,
            o_scale_fused=o_scale_fused,
            sf_o_tensor=sf_o_tensor,
            sfo_plane_stride=sfo_plane_stride,
            sfo_row_off_b=sfo_row_off_b,
            sfo_col_off_h=sfo_col_off_h,
            sfo_cols=sfo_cols,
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
                    mb_stat_read=mb_stat_read,
                    seq_kv_lens_tensor=seq_kv_lens_tensor,
                    seq_q_lens_addr=seq_q_lens_addr,
                    n_q_supers=n_q_supers,
                    n_qh=n_qh,
                    n_batch=n_batch,
                    mcast_mask=mcast_mask,
                    cta_in_pair=cta_in_pair,
                    qh_per_kh=qh_per_kh,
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
                mb_stat_read=mb_stat_read,
                seq_kv_lens_tensor=seq_kv_lens_tensor,
                seq_q_lens_addr=seq_q_lens_addr,
                n_q_supers=n_q_supers,
                n_qh=n_qh,
                n_batch=n_batch,
                mcast_mask=mcast_mask,
                cta_in_pair=cta_in_pair,
                qh_per_kh=qh_per_kh,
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
            sf_q_base=sf_q_base,
            sf_q_tiles=sf_q_tiles,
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
            leader_cta_id=leader_cta_id,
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
            qh_per_kh=qh_per_kh,
            seqlen_kv=seqlen_kv,
        )

    else:  # warp_idx == CFG.SCHED_WARP_ID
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

    if cutlass.const_expr(SANITIZE_V_SF_TAIL and CFG.CTA_MMA == 2):
        # The leader's V-scale tail sanitizer reads and writes its peer's
        # shared slab, including tiles whose peer query rows are all masked.
        # Keep both CTAs alive until every role has finished those accesses.
        cga_arrive()
        cga_wait()


_kernel.set_name_prefix("cudnn")


# === Warp-group functions ===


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
def _gather_sf_q(sf_smem_base, sf_q_base, sf_q_tiles, n_qh_packed, tma_batch, cu_sf_q_base, q_head_idx, tok_base, seqlen_q):
    """PackGQA: fill one sub-tile's SF_Q SMEM tile from the group's G source atoms.

    Packed row j is token ``tok_base + j // G`` of head ``q_head_idx + j % G``; its four scale factors are
    the 4-byte word at ``(r%32)*16 + (r//32)*4`` of that (batch, head, r // 128) atom, and they land at
    the same word of the packed tile (row j).  Lane l owns rows l, l+32, l+64, l+96, whose destination
    words are contiguous at byte l*16 -- one STS.128.  The proxy fence + warp sync order the stores before
    the elected lane's arrive on mb_q_full, whose expect_tx then covers only the Q bytes.

    Bounds: the SF tensor carries ceil(S_q / 128) atoms per head, but the grid is rounded up to whole
    CLUSTERS -- under cga2 the pair covers 2 x TILES_Q x TOKENS_PER_TILE tokens, so the peer CTA's tiles can
    lie entirely past S_q (G=2, S_q=128: the peer gathers tokens 128..255 while each head owns one atom).
    TMA zero-fills Q's out-of-range rows; this gather has no such check, so a row whose token is >= S_q
    reads a clamped in-range word and stores the neutral E8M0 scale 1.0 (0x7F per byte) instead.  Those
    rows are discarded by the epilogue's row-validity check (no O / LSE write); the neutral scale only keeps
    their S finite."""
    lane = cute.arch.thread_idx()[0] % cutlass.Int32(32)
    n_qh_real = n_qh_packed * cutlass.Int32(HEADS_PER_TILE)
    words = []
    for k in cutlass.range_constexpr(4):
        j = lane + cutlass.Int32(32 * k)
        tok_raw = tok_base + j // cutlass.Int32(HEADS_PER_TILE)
        row_live = tok_raw < seqlen_q
        # Clamp the address into the allocated atoms (seqlen_q >= 1), then drop the loaded word for a dead row.
        tok = cute.math.min(tok_raw, seqlen_q - cutlass.Int32(1))
        head = q_head_idx + j % cutlass.Int32(HEADS_PER_TILE)
        atom = (cutlass.Int64(tma_batch) * cutlass.Int64(n_qh_real) + cutlass.Int64(head)) * cutlass.Int64(sf_q_tiles) + cutlass.Int64(
            cu_sf_q_base + tok // cutlass.Int32(128)
        )
        r = tok % cutlass.Int32(128)
        in_atom = (r % cutlass.Int32(32)) * cutlass.Int32(16) + (r // cutlass.Int32(32)) * cutlass.Int32(4)
        byte_off = atom * cutlass.Int64(SF_SMEM_SIZE_Q) + cutlass.Int64(in_atom)
        src = cute.make_tensor(cute.make_ptr(cutlass.Int32, sf_q_base + byte_off, cute.AddressSpace.gmem, assumed_align=4), cute.make_layout(1))
        loaded = cutlass.Int32(src[0])
        words.append(cutlass.Int32(arith.select(row_live.ir_value(), loaded.ir_value(), cutlass.Int32(0x7F7F7F7F).ir_value())))
    vec = cutlass.Vector.from_elements(tuple(words), cutlass.Int32)
    Pointer(sf_smem_base.subview(lane * cutlass.Int32(16)).data_ptr(), dtype=cutlass.Int32).store(vec, alignment=16)
    nvvm.fence_proxy("async.shared", space="cta")
    nvvm.bar_warp_sync(cute.arch.FULL_MASK)


@cute.jit
def _tmaldg_warp_group(
    tma_q_desc,
    tma_k_desc,
    tma_v_desc,
    tma_q_sf_desc,
    sf_q_base,
    sf_q_tiles,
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
    leader_cta_id,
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
        tma_k = lambda d, h, r, b: origin_tma_slice(o_desc_words, 2, n_batch, b, d, h, r)  # noqa: E731
        tma_v = lambda d, h, r, b: origin_tma_slice(o_desc_words, 3, n_batch, b, d, h, r)  # noqa: E731
    else:
        tma_q = GmemTileTma(tma_q_desc)
    if cutlass.const_expr(thd_origins is None):
        if cutlass.const_expr(CFG.THD_VARLEN):
            # THD: K/V ride the setup kernel's RUNTIME descriptors (o_desc_words
            # slots n_batch+1 / n_batch+2), whose seq extent is clamped to the
            # packed KV total cu_k[B]. The last sequence's tile steps past that
            # total into the buffer's capacity tail; through the clamped
            # descriptors those rows are TMA-OOB and land as EXACT ZEROS — a NaN
            # tail (test_mhas_v2 poisons it) would otherwise wipe the tile via
            # BMM2's P·V (0 · NaN == NaN) and, on cc10.3, the pre-mask fused-LDTM
            # row-max. The SF descriptors stay grid-constant: THD SF buffers are
            # exactly the packed per-sequence-TILE-padded layout (caller
            # contract), so SF loads never leave caller-quantized bytes. Same
            # closure shape as the dense GmemTileTma — load sites are branch-free.
            _k_rt_ptr = (o_desc_words.iterator.raw_ptr() + (n_batch + cutlass.Int32(1)) * cutlass.Int32(_TENSOR_MAP_QWORDS)).tospace(
                cutlass.AddressSpace.generic
            )
            _v_rt_ptr = (o_desc_words.iterator.raw_ptr() + (n_batch + cutlass.Int32(2)) * cutlass.Int32(_TENSOR_MAP_QWORDS)).tospace(
                cutlass.AddressSpace.generic
            )
            # Setup publishes these packed-total maps once before attention.
            # Every consuming loader warp acquires them before its tile loop.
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
    q_head_idx = head_idx * cutlass.Int32(HEADS_PER_TILE)
    kv_head_idx = cute.arch.make_warp_uniform(head_idx if cutlass.const_expr(CFG.PACK_GQA) else head_idx // qh_per_kh)
    q_row_base = cute.arch.make_warp_uniform(q_super_idx * cutlass.Int32(CFG.TILES_Q * TOKENS_PER_TILE))
    # Shared-helper seq offsets / SF-tile bases — fold to (0, 0, batch_idx) and
    # (0, 0) at THD_VARLEN=0 (dense-identity; legacy THD leg removed).
    q_seq_off, kv_seq_off, tma_batch = _thd_tma_offsets(seq_kv_lens_tensor, batch_idx, n_batch)
    if cutlass.const_expr(thd_origins is not None):
        # Data maps are sequence-local; SF coordinates remain logically packed.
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
        bounds_init = _bounds_for_tile_split(q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx, split_idx, CFG.QH_PER_KH)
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
    Q_SF_EXPECT_BYTES = 0 if CFG.PACK_GQA else SF_SMEM_SIZE_Q * CFG.CTA_MMA  # PackGQA gathers SF_Q with plain loads
    K_SF_EXPECT_BYTES = SF_SMEM_SIZE_K * CFG.CTA_MMA
    V_SF_EXPECT_BYTES = 0 if CFG.PV_BF16 else SF_SMEM_SIZE_V * CFG.CTA_MMA

    while is_valid_tile > cutlass.Int32(0):
        if cutlass.const_expr(thd_origins is not None):
            for slot in cutlass.range_constexpr(1, 4):
                tma_tensormap_acquire(origin_map_ptr(o_desc_words, slot, n_batch, batch_idx))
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
            bars.mb_q_empty[0].wait(q_empty_phase, spin=SPIN_RING_WAITS)
            if cutlass.const_expr(CFG.PACK_GQA):
                _gather_sf_q(
                    sQ_SF[0].base, sf_q_base, sf_q_tiles, n_qh, tma_batch, cu_sf_q_base, q_head_idx, q_row_base + cutlass.Int32(0 * TOKENS_PER_TILE), seqlen_q
                )
            if cutlass.const_expr(CFG.CTA_MMA == 2):
                if is_leader:
                    if nvvm.elect_sync():
                        bars.mb_q_full[0].arrive(n_bytes=qTmaTransactionBytes + Q_SF_EXPECT_BYTES)
                elif cutlass.const_expr(CFG.PACK_GQA):
                    # Peer: its SF_Q tile is gathered (above) by this warp's lanes into its OWN slab, which the leader's
                    # cta_group::2 tcgen05.cp reads in place -- so the arrive must RELEASE those lane-written SMEM stores
                    # (fenced to the async proxy in _gather_sf_q); the relaxed arrive_on_leader could let the leader's
                    # acquire pass and the copy read the slab stale.
                    if nvvm.elect_sync():
                        arrive_on_leader_release(bars.mb_q_full[0].smem_ptr, leader_cta_id, CFG.CTA_MMA)
            else:
                if nvvm.elect_sync():
                    bars.mb_q_full[0].arrive(n_bytes=qTmaTransactionBytes + Q_SF_EXPECT_BYTES)
            tma_load_tile(
                sQ[0],
                tma_q(
                    cutlass.Int32(0),
                    q_head_idx,
                    q_row_base + cutlass.Int32(0 * TOKENS_PER_TILE) + q_seq_off,
                    batch_idx if cutlass.const_expr(thd_origins is not None) else tma_batch,
                ),
                bars.mb_q_full[0].smem_ptr,
                cta_group=CFG.CTA_MMA,
                mcast_mask=tma_mcast_mask,
                acquire=False,  # Q origin map is acquired at the work-item boundary.
            )
            if cutlass.const_expr(not CFG.PACK_GQA):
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

            bars.mb_q_empty[1].wait(q_empty_phase, spin=SPIN_RING_WAITS)
            if cutlass.const_expr(CFG.PACK_GQA):
                _gather_sf_q(
                    sQ_SF[1].base, sf_q_base, sf_q_tiles, n_qh, tma_batch, cu_sf_q_base, q_head_idx, q_row_base + cutlass.Int32(1 * TOKENS_PER_TILE), seqlen_q
                )
            if cutlass.const_expr(CFG.CTA_MMA == 2):
                if is_leader:
                    if nvvm.elect_sync():
                        bars.mb_q_full[1].arrive(n_bytes=qTmaTransactionBytes + Q_SF_EXPECT_BYTES)
                elif cutlass.const_expr(CFG.PACK_GQA):
                    # Peer: same release arrive as for slot 0 (lane-written SF_Q slab read by the leader's copy).
                    if nvvm.elect_sync():
                        arrive_on_leader_release(bars.mb_q_full[1].smem_ptr, leader_cta_id, CFG.CTA_MMA)
            else:
                if nvvm.elect_sync():
                    bars.mb_q_full[1].arrive(n_bytes=qTmaTransactionBytes + Q_SF_EXPECT_BYTES)
            tma_load_tile(
                sQ[1],
                tma_q(
                    cutlass.Int32(0),
                    q_head_idx,
                    q_row_base + cutlass.Int32(1 * TOKENS_PER_TILE) + q_seq_off,
                    batch_idx if cutlass.const_expr(thd_origins is not None) else tma_batch,
                ),
                bars.mb_q_full[1].smem_ptr,
                cta_group=CFG.CTA_MMA,
                mcast_mask=tma_mcast_mask,
                acquire=False,  # Q origin map is acquired at the work-item boundary.
            )
            if cutlass.const_expr(not CFG.PACK_GQA):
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
                tma_v(V_COL_OFFSET_PEER, kv_head_idx, v_row, batch_idx if cutlass.const_expr(thd_origins is not None) else v_page),
                bars.mb_v_full[kv_state.idx].smem_ptr,
                cta_group=CFG.CTA_MMA,
                mcast_mask=tma_mcast_mask,
                acquire=not CFG.THD_VARLEN,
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
                    acquire=not CFG.THD_VARLEN,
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
        q_row_base = cute.arch.make_warp_uniform(q_super_idx * cutlass.Int32(CFG.TILES_Q * TOKENS_PER_TILE))
        q_seq_off, kv_seq_off, tma_batch = _thd_tma_offsets(seq_kv_lens_tensor, batch_idx, n_batch)
        if cutlass.const_expr(thd_origins is not None):
            # Data maps are sequence-local; SF coordinates remain logically packed.
            q_seq_off, kv_seq_off = cutlass.Int32(0), cutlass.Int32(0)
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
            bars.mb_q_empty[_qs].wait(q_empty_phase, spin=SPIN_RING_WAITS)
        q_empty_phase = q_empty_phase ^ cutlass.Int32(1)
        for _ks in cutlass.range_constexpr(CFG.STAGES_KV):
            bars.mb_k_empty[kv_state.idx].wait(kv_state.phase, spin=SPIN_RING_WAITS)
            bars.mb_v_empty[kv_state.idx].wait(kv_state.phase, spin=SPIN_RING_WAITS)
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
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE, predicated=PREDICATED_CREDIT_ARRIVE)

        q_row_base = q_super_idx * cutlass.Int32(CFG.TILES_Q * TOKENS_PER_TILE)
        # KV split: partials are stacked split-major on the workspace BATCH axis
        # (extent B*SPLIT_KV), so the store needs no new descriptor — only a
        # shifted batch coord.  Folds to batch_idx at SPLIT_KV == 1.
        o_batch = _partial_batch(batch_idx, split_idx, n_batch)

        for qs in cutlass.range_constexpr(CFG.TILES_Q):
            if cutlass.const_expr(O_STORE_PARTS > 1):
                # Streamed: wait for each column block as the correction publishes it and issue its subtile store
                # right away (tma_store_subtile); one bulk group per sub-tile, waited once below.
                for _p in cutlass.range_constexpr(O_STORE_PARTS):
                    bars.mb_o_full[qs * O_STORE_PARTS + _p].wait(o_full_phase)
                    if cutlass.const_expr(CFG.THD_VARLEN):
                        if batch_idx < n_batch:
                            o_desc_ptr = (o_desc_words.iterator.raw_ptr() + batch_idx * cutlass.Int32(_TENSOR_MAP_QWORDS)).tospace(cutlass.AddressSpace.generic)
                            o_slice = tma_slice_runtime_desc(
                                o_desc_ptr, cutlass.Int32(0), head_idx, q_row_base + cutlass.Int32(qs * CFG.TILE_M), cutlass.Int32(0)
                            )
                            tma_store_subtile(sO[qs], o_slice, _p, acquire=(qs == 0 and _p == 0))
                    else:
                        tma_store_subtile(
                            sO[qs],
                            tma_o(cutlass.Int32(0), head_idx * cutlass.Int32(HEADS_PER_TILE), q_row_base + cutlass.Int32(qs * TOKENS_PER_TILE), o_batch),
                            _p,
                        )
                tma_store_commit()
                tma_store_wait(0)
                bars.mb_o_empty[qs].arrive()
                continue
            bars.mb_o_full[qs].wait(o_full_phase)
            # fp32 partials wrote the workspace directly, so nothing is staged
            # to copy.  Skip ONLY the store: the arrive below and any QO_ALIAS
            # handshake after it must still run, or this warp laps the loader
            # and the parity waits deadlock.
            if cutlass.const_expr(not _FP32_PARTIALS):
                # O TMA params follow O's swizzle, NOT V's — required when V_SWZ_B != O_SWZ_B.
                if cutlass.const_expr(CFG.THD_VARLEN):
                    # THD: store each Q slab through this batch's pre-built descriptor
                    # (base at the sequence's packed row, seq extent = S_q_b → a box
                    # past S_q_b is OOB-clipped).  q_row coord is sequence-local; the
                    # batch coord collapses to 0.  Both slabs share one descriptor.
                    # (split_kv is dense-only — the config backstop rejects THD —
                    # so o_batch never applies here.)
                    # DEAD unit (batch == n_batch, over-launched envelope grid —
                    # issue #552): no O rows exist and descriptor slot n_batch is
                    # never built, so skip the store; the barrier protocol below
                    # still runs.
                    if batch_idx < n_batch:
                        o_desc_ptr = (o_desc_words.iterator.raw_ptr() + batch_idx * cutlass.Int32(_TENSOR_MAP_QWORDS)).tospace(cutlass.AddressSpace.generic)
                        o_slice = tma_slice_runtime_desc(o_desc_ptr, cutlass.Int32(0), head_idx, q_row_base + cutlass.Int32(qs * CFG.TILE_M), cutlass.Int32(0))
                        # All Q slabs of this work item share an immutable O map.
                        tma_store_tile(sO[qs], o_slice, acquire=(qs == 0))
                else:
                    tma_store_tile(
                        sO[qs],
                        tma_o(cutlass.Int32(0), head_idx * cutlass.Int32(HEADS_PER_TILE), q_row_base + cutlass.Int32(qs * TOKENS_PER_TILE), o_batch),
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
    tmem_alloc(tmem_ptr_i32, LAYOUT.TOTAL_COLS, CTA_GROUP_KIND)
    nvvm.barrier_cta_arrive(1, 32 * (CFG.SOFTMAX_WARPGROUPS * CFG.SOFTMAX_WG_WARPS + 1))
    nvvm.barrier_cta_arrive(2, 32 * (CFG.CORRECTION_WARPS + 1))

    is_valid_tile = cutlass.Int32(1)
    sched_state = PipelineState.start()
    while is_valid_tile > cutlass.Int32(0):
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE, predicated=PREDICATED_CREDIT_ARRIVE)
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
    qh_per_kh,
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
    mb_stat_read,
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
    # Bind before staged control flow; the specialization below replaces it.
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
        idesc_pv_bs = prims.Tcgen05MxInstrDesc.build(
            a_dtype=STORAGE_DTYPE,
            b_dtype=STORAGE_DTYPE,
            n_dim=CFG.TILE_O,
            m_dim=CFG.TILE_M * CFG.CTA_MMA,
            b_major=1,
            k_dim=_MXFP8_K_DIM,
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

    # SF TMEM scratch (Blackwell 512-col cap → SF reloaded every MMA, cuDNN
    # ping-pong): steady BMM1 SF_Q/K in the OTHER sub-tile's S_acc lower region;
    # prologue BMM1 SF_Q/K in the (dead) O region; BMM2 SF_P/V per sub-tile.
    tmem_SF_Q0 = tmem_raw.subview(LAYOUT.SF_Q0_OFF)  # sub0 steady (S_acc_1)
    tmem_SF_K0 = tmem_raw.subview(LAYOUT.SF_K0_OFF)
    tmem_SF_Q1 = tmem_raw.subview(LAYOUT.SF_Q1_OFF)  # sub1 steady (S_acc_0)
    tmem_SF_K1 = tmem_raw.subview(LAYOUT.SF_K1_OFF)
    tmem_SF_Q0_pro = tmem_raw.subview(LAYOUT.SF_Q0_PRO_OFF)  # prologue (O_0, dead)
    tmem_SF_K0_pro = tmem_raw.subview(LAYOUT.SF_K0_PRO_OFF)
    tmem_SF_Q1_pro = tmem_raw.subview(LAYOUT.SF_Q1_PRO_OFF)
    tmem_SF_K1_pro = tmem_raw.subview(LAYOUT.SF_K1_PRO_OFF)
    tmem_SF_P0 = tmem_raw.subview(LAYOUT.SF_P0_OFF)
    tmem_SF_V0 = tmem_raw.subview(LAYOUT.SF_V0_OFF)
    tmem_SF_P1 = tmem_raw.subview(LAYOUT.SF_P1_OFF)
    tmem_SF_V1 = tmem_raw.subview(LAYOUT.SF_V1_OFF)

    # Trace-time UTCCP macros (emit IR at the call site; caller elect-gates).
    def _utccp_bmm1_sf(tmem_sf_q, tmem_sf_k, smem_desc_q, smem_desc_k):
        # SF_NUM_BLOCKS_K: 1 (TILE_K=128).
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

    def _utccp_bmm2_sf(tmem_sf_p, tmem_sf_v, smem_desc_p, smem_desc_v):
        # SF_P is written directly by softmax when DYNAMIC_SF_P; SF_V is per-kv-tile.
        # desc_P_SF_0 passed explicitly (DSL-value closure capture is unstaged).
        if cutlass.const_expr(not DYNAMIC_SF_P):
            nvvm.tcgen05_cp(nvvm.Tcgen05CpShape.SHAPE_32X128B, tmem_sf_p, smem_desc_p, group=CTA_GROUP_KIND, multicast=nvvm.Tcgen05CpMulticast.WARPX4)
        nvvm.tcgen05_cp(nvvm.Tcgen05CpShape.SHAPE_32X128B, tmem_sf_v, smem_desc_v, group=CTA_GROUP_KIND, multicast=nvvm.Tcgen05CpMulticast.WARPX4)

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
    # Steady-state BMM1[sub_i] waits mb_softmax_ldtm[1-sub_i] before reloading
    # SF_Q/K into that tile's S_acc scratch (one iter behind softmax).  Per tile
    # softmax fires n_kv arrives on EACH sub-tile's ldtm mbar: [0] is consumed
    # n_kv times (prologue + steady loop), [1] only n_kv-1 times (steady loop
    # only) — the epilogue P14 drain (below) consumes the last [1] so neither
    # phase accumulates across persistent-loop wraps (else: multi-wave deadlock).
    ldtm_phase0 = cutlass.Int32(0)  # consumes softmax[0] arrives (for BMM1[sub1])
    ldtm_phase1 = cutlass.Int32(0)  # consumes softmax[1] arrives (for BMM1[sub0])
    stat_read_phase0 = cutlass.Int32(0)  # consumes correction's stats_0(kv) reads (for steady BMM1[sub0](kv+1))
    stat_read_phase1 = cutlass.Int32(0)  # consumes correction's stats_1(kv) reads (for steady BMM1[sub1](kv+1))
    # Stats-consumed gate (one flip per tile per sub-tile): the prologue BMM1
    # overwrites the S_acc HEAD where the PREVIOUS tile's final
    # (total_max, total_sum) stats live until the correction epilogue has read
    # them.  q_full/k_full alone do NOT order that read before the BMM1, and
    # mb_softmax_ldtm only orders BMM1 after SOFTMAX's S reads — never after
    # CORRECTION's epilogue stats tcgen05_ld.  Bootstrap phase 1: the first
    # tile has no prior stats to protect, so the wait passes immediately.
    stats_read_phase = cutlass.Int32(1)

    is_valid_tile = cutlass.Int32(1)
    sched_state = PipelineState.start()

    while is_valid_tile > cutlass.Int32(0):
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE, predicated=PREDICATED_CREDIT_ARRIVE)

        # Fully masked sub-tile steps: a left band (MASK_SWA) can leave the union range's FIRST KV tile without a live
        # key for sub-tile 1, a causal/right band its LAST KV tile without one for sub-tile 0.  That sub-tile's P is all
        # zeros there, so its PV is skipped (the softmax still runs the step and publishes P and stats, so no barrier
        # count changes); when the skipped PV was sub-tile 1's first, the next one initialises O_1.  Under cga2 the
        # leader issues for both CTAs (the peer owns the next q super-tile), so the tests use the pair's extreme rows.
        skip_s0_tail = cutlass.Boolean(False)
        skip_s1_head = cutlass.Boolean(False)
        if cutlass.const_expr(PHANTOM_ENABLED):
            first_pv_kv_s1 = kv_left + cutlass.Int32(1)
            n_kv_steps = kv_right - kv_left
            _diag = (eff_seqlen_kv - eff_seqlen_q) if cutlass.const_expr(CFG.BOTTOM_RIGHT) else cutlass.Int32(0)
            if cutlass.const_expr(CFG.MASK_FLAGS & MASK_CAUSAL):
                s0_last_q = (q_super_idx + cutlass.Int32(CFG.CTA_MMA - 1)) * cutlass.Int32(CFG.TILES_Q * TOKENS_PER_TILE) + cutlass.Int32(TOKENS_PER_TILE - 1)
                tail_k_begin = (kv_right - cutlass.Int32(1)) * cutlass.Int32(CFG.TILE_N)
                skip_s0_tail = (n_kv_steps > cutlass.Int32(1)) & (tail_k_begin > s0_last_q + _diag + cutlass.Int32(CFG.WINDOW_RIGHT))
            if cutlass.const_expr(CFG.MASK_FLAGS & MASK_SWA):
                s1_first_q = q_super_idx * cutlass.Int32(CFG.TILES_Q * TOKENS_PER_TILE) + cutlass.Int32(TOKENS_PER_TILE)
                head_k_end = (kv_left + cutlass.Int32(1)) * cutlass.Int32(CFG.TILE_N) - cutlass.Int32(1)
                skip_s1_head = (n_kv_steps > cutlass.Int32(1)) & (head_k_end < s1_first_q + _diag - cutlass.Int32(CFG.WINDOW_LEFT))
                if skip_s1_head:
                    first_pv_kv_s1 = first_pv_kv_s1 + cutlass.Int32(1)

        if cutlass.const_expr(MAY_BE_EMPTY) and (kv_right <= kv_left):
            # Empty mainloop — keep softmax/correction phase trackers in lockstep with non-empty path.
            bars.mb_empty_mainloop.wait(empty_mainloop_phase)
            empty_mainloop_phase = empty_mainloop_phase ^ cutlass.Int32(1)
            # Keep the stats-read gate in lockstep — correction's epilogue
            # (and its mb_stats_read arrive) runs for empty tiles too.
            bars.mb_stats_read[0].wait(stats_read_phase)
            bars.mb_stats_read[1].wait(stats_read_phase)
            if nvvm.elect_sync():
                bars.mb_bmm2_done[0].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA)
                bars.mb_bmm2_done[1].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA)
        else:
            # Prologue: BMM1[sub0] + BMM1[sub1] for kv=kv_left.  SF_Q/K land in
            # the O_0 region (O not yet accumulated → dead scratch; the first BMM2
            # overwrites it with accumulate=False).  No softmax-LDTM wait needed.
            # mb_stats_read[qs] gates each prologue BMM1 on the correction
            # epilogue having READ the previous tile's final stats from the
            # S_acc head this BMM1 is about to overwrite (q_full/k_full and
            # mb_softmax_ldtm don't order that).
            bars.mb_q_full[0].wait(q_full_phase)
            bars.mb_k_full[kv_state.idx].wait(kv_state.phase, spin=SPIN_RING_WAITS)
            bars.mb_stats_read[0].wait(stats_read_phase)
            desc_K = sK[kv_state.idx].desc()
            desc_K_SF = sK_SF[kv_state.idx].desc()
            if nvvm.elect_sync():
                _utccp_bmm1_sf(tmem_SF_Q0_pro, tmem_SF_K0_pro, desc_Q_SF_0, desc_K_SF)
            mma_ss(bmm1_desc, desc_Q0, desc_K, (tmem_raw.subview(LAYOUT.S0_OFF)), tmem_sf_a=tmem_SF_Q0_pro, tmem_sf_b=tmem_SF_K0_pro)
            if nvvm.elect_sync():
                bars.mb_bmm1_done[0].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA)

            bars.mb_q_full[1].wait(q_full_phase)
            # Consume softmax[0]'s prologue-iter LDTM arrive so the steady-state
            # BMM1[sub1] ldtm[0] waits align to the SAME-iter softmax[0] (cuDNN:
            # "tile 1 waits for tile 0's softmax; tile 0 starts immediately").
            # Prologue SF is O-region-dead, so this wait is alignment-only.
            wait(mb_softmax_ldtm.subview(0), ldtm_phase0)
            ldtm_phase0 = ldtm_phase0 ^ 1
            bars.mb_stats_read[1].wait(stats_read_phase)
            # Band head with no live key for sub-tile 1: phantom step (see _softmax_phantom_step), no QK^T.
            if cutlass.const_expr(PHANTOM_ENABLED):
                if ~skip_s1_head:
                    if nvvm.elect_sync():
                        _utccp_bmm1_sf(tmem_SF_Q1_pro, tmem_SF_K1_pro, desc_Q_SF_1, desc_K_SF)
                    mma_ss(bmm1_desc, desc_Q1, desc_K, (tmem_raw.subview(LAYOUT.S1_OFF)), tmem_sf_a=tmem_SF_Q1_pro, tmem_sf_b=tmem_SF_K1_pro)
            else:
                if nvvm.elect_sync():
                    _utccp_bmm1_sf(tmem_SF_Q1_pro, tmem_SF_K1_pro, desc_Q_SF_1, desc_K_SF)
                mma_ss(bmm1_desc, desc_Q1, desc_K, (tmem_raw.subview(LAYOUT.S1_OFF)), tmem_sf_a=tmem_SF_Q1_pro, tmem_sf_b=tmem_SF_K1_pro)
            if nvvm.elect_sync():
                bars.mb_bmm1_done[1].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA)
                bars.mb_k_empty[kv_state.idx].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA)

            q_full_phase = q_full_phase ^ 1

            for kv_loop in cutlass.range(kv_left + cutlass.Int32(1), kv_right, 1, unroll=1):
                old_state = kv_state
                kv_state = advance(kv_state, CFG.STAGES_KV)

                # HOIST-K: K(kv) landed stages ago; take its full-barrier wait and descriptors off the per-step critical
                # path by doing them before the PV[sub0] P waits (no softmax dependency involved).
                bars.mb_k_full[kv_state.idx].wait(kv_state.phase, spin=SPIN_RING_WAITS)
                desc_K = sK[kv_state.idx].desc()
                desc_K_SF = sK_SF[kv_state.idx].desc()
                # QK^T[sub0](kv) BEFORE PV[sub0](kv-1): P0 lives in S_acc_1's tail, so writing S_acc_0 here is safe
                # once softmax[1] has loaded the previous S_acc_1 (SF_Q0/K0 scratch sits in its head) -- the next S is
                # produced while the softmax is still finishing the previous step.
                # The correction reads stats_0(kv-1) (S_acc_0 head) for every kv-1 > kv_left; that read is no longer
                # ordered before this S_acc_0 overwrite by the PV[sub0] waits (they now follow), so wait its token here.
                if kv_loop > kv_left + cutlass.Int32(1):
                    wait(mb_stat_read.subview(0), stat_read_phase0)
                    stat_read_phase0 = stat_read_phase0 ^ 1
                wait(mb_softmax_ldtm.subview(1), ldtm_phase1)
                ldtm_phase1 = ldtm_phase1 ^ 1
                # Causal tail with no live key for sub-tile 0: phantom step, no QK^T (the commit below still fires).
                if cutlass.const_expr(PHANTOM_ENABLED):
                    if ~(skip_s0_tail & (kv_loop == kv_right - cutlass.Int32(1))):
                        if nvvm.elect_sync():
                            _utccp_bmm1_sf(tmem_SF_Q0, tmem_SF_K0, desc_Q_SF_0, desc_K_SF)
                        mma_ss(bmm1_desc, desc_Q0, desc_K, (tmem_raw.subview(LAYOUT.S0_OFF)), tmem_sf_a=tmem_SF_Q0, tmem_sf_b=tmem_SF_K0)
                else:
                    if nvvm.elect_sync():
                        _utccp_bmm1_sf(tmem_SF_Q0, tmem_SF_K0, desc_Q_SF_0, desc_K_SF)
                    mma_ss(bmm1_desc, desc_Q0, desc_K, (tmem_raw.subview(LAYOUT.S0_OFF)), tmem_sf_a=tmem_SF_Q0, tmem_sf_b=tmem_SF_K0)
                if nvvm.elect_sync():
                    bars.mb_bmm1_done[0].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA)

                bars.mb_v_full[old_state.idx].wait(old_state.phase, spin=SPIN_RING_WAITS)
                if cutlass.const_expr(SANITIZE_V_SF_TAIL):
                    sanitize_mxfp8_v_sf_padding_pair(
                        sV_SF[old_state.idx], kv_loop - cutlass.Int32(1), eff_seqlen_kv, leader_cta_id + cutlass.Int32(1), CFG.CTA_MMA
                    )
                desc_V = sV[old_state.idx].desc()
                desc_V_SF = sV_SF[old_state.idx].desc()
                is_not_first_bmm2 = cutlass.Boolean(kv_loop != (kv_left + cutlass.Int32(1)))

                # BMM2[sub0] → O_0.  SF_P0/V0 reload into S_acc_0 scratch (32/36);
                # the bmm2_ready wait already proves softmax[0] read all of S_acc_0.
                bars.mb_bmm2_ready[0 * CFG.N_BMM2_CHUNKS + 0].wait(bmm2_ready_phase, spin=SPIN_RING_WAITS)
                if cutlass.const_expr(not CFG.PV_BF16):
                    if nvvm.elect_sync():
                        _utccp_bmm2_sf(tmem_SF_P0, tmem_SF_V0, desc_P_SF_0, desc_V_SF)
                accum_b2 = is_not_first_bmm2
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
                        tmem_sf_a=tmem_SF_P0,
                        tmem_sf_b=tmem_SF_V0,
                    )
                if nvvm.elect_sync():
                    bars.mb_bmm2_done[0].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA)

                # BMM1[sub0] next-kv → S_acc_0.  SF_Q0/K0 ping-pong into S_acc_1
                # scratch (136/140); wait tile1's softmax LDTM (ONE-behind) so its
                # read of S_acc_1 completed before the leader-broadcast UTCCP
                # (cta_group::2 self-fills both CTAs) overwrites it.
                # (the k_full wait and the K descriptors were hoisted above the PV[sub0] P waits)

                # BMM2[sub1] → O_1.  SF_P1/V1 reload into S_acc_1 scratch (160/164).
                # QK^T[sub1](kv) BEFORE PV[sub1](kv-1): P1 lives in S_acc_0's tail; PV[sub0] above consumed P0 from
                # S_acc_1's tail, and softmax[0] has loaded this step's S_acc_0 (SF_Q1/K1 scratch in its head).
                # Same gate for stats_1(kv-1) before this S_acc_1 overwrite.
                if kv_loop > kv_left + cutlass.Int32(1):
                    wait(mb_stat_read.subview(1), stat_read_phase1)
                    stat_read_phase1 = stat_read_phase1 ^ 1
                wait(mb_softmax_ldtm.subview(0), ldtm_phase0)
                ldtm_phase0 = ldtm_phase0 ^ 1
                if nvvm.elect_sync():
                    _utccp_bmm1_sf(tmem_SF_Q1, tmem_SF_K1, desc_Q_SF_1, desc_K_SF)
                mma_ss(bmm1_desc, desc_Q1, desc_K, (tmem_raw.subview(LAYOUT.S1_OFF)), tmem_sf_a=tmem_SF_Q1, tmem_sf_b=tmem_SF_K1)
                if nvvm.elect_sync():
                    bars.mb_bmm1_done[1].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA)
                    bars.mb_k_empty[kv_state.idx].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA)
                if cutlass.const_expr(PHANTOM_ENABLED):
                    skip_s1_now = skip_s1_head & (kv_loop == kv_left + cutlass.Int32(1))
                bars.mb_bmm2_ready[1 * CFG.N_BMM2_CHUNKS + 0].wait(bmm2_ready_phase, spin=SPIN_RING_WAITS)
                if cutlass.const_expr(PHANTOM_ENABLED):
                    if ~skip_s1_now:
                        if cutlass.const_expr(not CFG.PV_BF16):
                            if nvvm.elect_sync():
                                _utccp_bmm2_sf(tmem_SF_P1, tmem_SF_V1, desc_P_SF_0, desc_V_SF)
                        accum_b2 = cutlass.Boolean(kv_loop != first_pv_kv_s1)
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
                            )
                            accum_b2 = cutlass.Boolean(True)
                else:
                    if cutlass.const_expr(not CFG.PV_BF16):
                        if nvvm.elect_sync():
                            _utccp_bmm2_sf(tmem_SF_P1, tmem_SF_V1, desc_P_SF_0, desc_V_SF)
                    accum_b2 = is_not_first_bmm2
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
                        )
                        accum_b2 = cutlass.Boolean(True)

                bars.mb_bmm2_ready[1 * CFG.N_BMM2_CHUNKS + 1].wait(bmm2_ready_phase, spin=SPIN_RING_WAITS)
                if cutlass.const_expr(PHANTOM_ENABLED):
                    if ~skip_s1_now:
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
                            )
                else:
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
                        )
                if nvvm.elect_sync():
                    bars.mb_bmm2_done[1].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA)
                    bars.mb_v_empty[old_state.idx].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA)

                # BMM1[sub1] next-kv → S_acc_1.  SF_Q1/K1 ping-pong into S_acc_0
                # scratch (8/12); wait tile0's softmax LDTM (SAME-iter — BMM1[sub0]
                # above just wrote this iter's S_acc_0, which softmax[0] must read).

                bmm2_ready_phase = bmm2_ready_phase ^ 1

            # The correction also reads stats(kv_right-1) (when kv_right-1 > kv_left); nothing above waited that token
            # (the epilogue PV's bmm2_ready wait orders it), so flip in lockstep to keep the parity across tiles.
            if kv_right > kv_left + cutlass.Int32(1):
                stat_read_phase0 = stat_read_phase0 ^ 1
                stat_read_phase1 = stat_read_phase1 ^ 1
            # Epilogue: BMM2 for last kv (always runs — n_kv >= 1).
            if nvvm.elect_sync():
                for qs in cutlass.range_constexpr(CFG.TILES_Q):
                    bars.mb_q_empty[qs].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA)

            bars.mb_v_full[kv_state.idx].wait(kv_state.phase, spin=SPIN_RING_WAITS)
            if cutlass.const_expr(SANITIZE_V_SF_TAIL):
                sanitize_mxfp8_v_sf_padding_pair(sV_SF[kv_state.idx], kv_right - cutlass.Int32(1), eff_seqlen_kv, leader_cta_id + cutlass.Int32(1), CFG.CTA_MMA)
            desc_V = sV[kv_state.idx].desc()
            desc_V_SF = sV_SF[kv_state.idx].desc()
            is_not_first_bmm2_epi = cutlass.Boolean((kv_right - kv_left) != cutlass.Int32(1))

            # Epilogue BMM2[sub0] → O_0.  SF_P0/V0 reload into S_acc_0 scratch.
            bars.mb_bmm2_ready[0 * CFG.N_BMM2_CHUNKS + 0].wait(bmm2_ready_phase, spin=SPIN_RING_WAITS)
            if cutlass.const_expr(PHANTOM_ENABLED):
                if ~skip_s0_tail:
                    if cutlass.const_expr(not CFG.PV_BF16):
                        if nvvm.elect_sync():
                            _utccp_bmm2_sf(tmem_SF_P0, tmem_SF_V0, desc_P_SF_0, desc_V_SF)
                    accum_b2 = is_not_first_bmm2_epi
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
                        )
                        accum_b2 = cutlass.Boolean(True)
            else:
                if cutlass.const_expr(not CFG.PV_BF16):
                    if nvvm.elect_sync():
                        _utccp_bmm2_sf(tmem_SF_P0, tmem_SF_V0, desc_P_SF_0, desc_V_SF)
                accum_b2 = is_not_first_bmm2_epi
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
                    )
                    accum_b2 = cutlass.Boolean(True)

            bars.mb_bmm2_ready[0 * CFG.N_BMM2_CHUNKS + 1].wait(bmm2_ready_phase, spin=SPIN_RING_WAITS)
            if cutlass.const_expr(PHANTOM_ENABLED):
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
                        )
            else:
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
                    )
            if nvvm.elect_sync():
                bars.mb_bmm2_done[0].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA)

            # Epilogue BMM2[sub1] → O_1.  SF_P1/V1 reload into S_acc_1 scratch.
            bars.mb_bmm2_ready[1 * CFG.N_BMM2_CHUNKS + 0].wait(bmm2_ready_phase, spin=SPIN_RING_WAITS)
            if cutlass.const_expr(not CFG.PV_BF16):
                if nvvm.elect_sync():
                    _utccp_bmm2_sf(tmem_SF_P1, tmem_SF_V1, desc_P_SF_0, desc_V_SF)
            accum_b2 = cutlass.Boolean(kv_right != first_pv_kv_s1) if cutlass.const_expr(PHANTOM_ENABLED) else is_not_first_bmm2_epi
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
                    tmem_sf_a=tmem_SF_P1,
                    tmem_sf_b=tmem_SF_V1,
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

    bars.mb_tmem_dealloc.wait(cutlass.Int32(0))
    tmem_dealloc(tmem_ptr_i32, LAYOUT.TOTAL_COLS, CTA_GROUP_KIND)


@cute.jit
def _softmax_kv_body(
    apply_mask: bool,
    sub_tile_id: int,
    kv_loop,
    tmem_ptr_i32,
    bars,
    mb_softmax_ldtm,
    mb_p_inplace,
    q_abs,
    eff_seqlen_kv,
    eff_seqlen_q,
    scale_log2,
    total_max,
    total_sum,
    bmm1_phase,
    stat_empty_phase,
    p_inplace_phase,
    alpha_addr,
    leader_cta_id,
):
    """Per-iter softmax body — returns (total_max, total_sum, bmm1_phase, stat_empty_phase, p_inplace_phase, alpha_addr).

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
    P_COLS_PER_CHUNK = CHUNK // (2 if CFG.PV_BF16 else 4)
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
        causal_diag = eff_seqlen_kv - eff_seqlen_q if cutlass.const_expr(CFG.BOTTOM_RIGHT) else None
        # The causal band's anchor row (q_abs, or the own-block-excluded bound -- see OWN_BLOCK).
        causal_row = _causal_row_bound(q_abs)
        reg_S_a = apply_mask_chunk(
            reg_S_a,
            causal_row,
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
            causal_row,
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

    # sync the two softmax warpgroups before the stat-store (dense specialization only, see SOFTMAX_WG_BARRIER).
    if cutlass.const_expr(SOFTMAX_WG_BARRIER and sub_tile_id == 1):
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
    alpha = cute.math.exp2(exp_input, fastmath=True)
    new_total_max = total_max

    # The tile's first alpha is never read (the correction skips the first step's rescale) and nothing orders its
    # TMEM store before BMM1(kv_first+1) overwrites this S_acc head (the stats-read gate starts at the second step):
    # alpha_addr is seeded at the tile top with this sub-tile's O slot (dead until PV(kv_first) overwrites it with
    # accumulate=False) and becomes the stats slot from the second step on -- a loop-carried value, no per-step branch.
    alpha_vec = cutlass.Vector.from_elements((alpha,), cutlass.Float32)
    nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(alpha_addr, cutlass.Float32), alpha_vec)
    alpha_addr = stats_addr
    nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
    bars.mb_stat_full[sub_tile_id].arrive()

    # P-cast bias: exp2(x + P_CAST_LOG2_SCALE) = 2^4 * P — the sum picks up
    # the same factor, so normalization cancels it (see P_CAST_LOG2_SCALE).
    base_exp_bias = new_total_max - cutlass.Float32(P_CAST_LOG2_SCALE)
    if cutlass.const_expr(DYNAMIC_SF_P):
        exp_bias, sf_p_exp_byte = mxfp8_p_dynamic_shift(current_max, new_total_max, base_exp_bias)
        alpha = alpha * mxfp8_scale_from_e8m0(sf_p_exp_byte)
    else:
        exp_bias = base_exp_bias
    reg_S_a = reg_S_a * scale_log2 - exp_bias
    reg_S_b = reg_S_b * scale_log2 - exp_bias
    # exp2 split: the _E2E_PAIRS[chunk] columns on the FMA pipe, the rest on MUFU (see _E2E_FREQ).  Gated per arch
    # at trace time (_E2E_ENABLED): off, both chunks are the plain MUFU exp2 -- the develop spelling.
    if cutlass.const_expr(_E2E_ENABLED):
        reg_P_a = exp2_mixed(reg_S_a, _E2E_PAIRS[0], CHUNK)
    else:
        reg_P_a = cute.math.exp2(reg_S_a, fastmath=True)
    sum_a_pair = row_reduction_pair_64(reg_P_a)
    p_a_fp16 = reg_P_a.to(P_STORAGE_DTYPE)
    # P[sub] lives in the OTHER sub-tile's S_acc tail: store it only once that sub-tile's softmax has loaded its S
    # (P0 waits S1 tokens; P1 waits S0 tokens one step ahead -- seeded at the tile top).
    wait(mb_p_inplace.subview(1 - sub_tile_id), p_inplace_phase)
    p_inplace_phase = p_inplace_phase ^ 1
    nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(p_addr_a, cutlass.Float32), p_a_fp16)
    if cutlass.const_expr(DYNAMIC_SF_P):
        mxfp8_store_tmem_sf_p(p_addr_a + cutlass.Int32(LAYOUT.SF_P1_OFF - LAYOUT.P1_OFF), mxfp8_e8m0_from_packed_alpha(alpha))
    nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
    bars.mb_bmm2_ready[sub_tile_id * CFG.N_BMM2_CHUNKS + 0].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)

    if cutlass.const_expr(_E2E_ENABLED):
        reg_P_b = exp2_mixed(reg_S_b, _E2E_PAIRS[1], CHUNK)
    else:
        reg_P_b = cute.math.exp2(reg_S_b, fastmath=True)
    p_b_fp16 = reg_P_b.to(P_STORAGE_DTYPE)
    nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(p_addr_b, cutlass.Float32), p_b_fp16)
    nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
    bars.mb_bmm2_ready[sub_tile_id * CFG.N_BMM2_CHUNKS + 1].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)

    if cutlass.const_expr(SOFTMAX_WG_BARRIER and sub_tile_id == 0):
        nvvm.barrier_cta_sync(barrier_id=8, thread_count=256)

    sum_b_pair = row_reduction_pair_64(reg_P_b)
    new_p_sum_pair = sum_a_pair + sum_b_pair
    if cutlass.const_expr(DYNAMIC_SF_P):
        alpha, p_scale = mxfp8_unpack_alpha_pscale(alpha)
        new_p_sum_pair = new_p_sum_pair * cutlass.Vector.from_elements((p_scale, p_scale), cutlass.Float32)
    alpha_pair = cutlass.Vector.from_elements((alpha, alpha), cutlass.Float32)
    total_sum = total_sum * alpha_pair + new_p_sum_pair

    bars.mb_stat_empty[sub_tile_id].wait(stat_empty_phase, spin=SPIN_RING_WAITS)
    stat_empty_phase = stat_empty_phase ^ 1

    return total_max, total_sum, bmm1_phase, stat_empty_phase, p_inplace_phase, alpha_addr


@cute.jit
def _softmax_phantom_step(
    sub_tile_id: int, tmem_ptr_i32, bars, mb_softmax_ldtm, mb_p_inplace, bmm1_phase, stat_empty_phase, p_inplace_phase, leader_cta_id, pv0_done_phase
):
    """A KV step with no live key for this sub-tile (band head of sub-tile 1, causal tail of sub-tile 0): its P would be
    all zeros and its row max unchanged, so instead of the LDTM / max / exp / P stores it only replays the step's
    handshakes in body order (the MMA warp skips the matching QK^T and PV but still commits their barriers) and
    publishes alpha = 1 as the step's stats.  Every per-step barrier count and cross-P token stays as for a real step."""
    stats_addr = tmem_ptr_i32.load() + cutlass.Int32(LAYOUT.STATS_OFF + sub_tile_id * LAYOUT.STATS_STRIDE)
    bars.mb_bmm1_done[sub_tile_id].wait(bmm1_phase, spin=SPIN_RING_WAITS)
    bmm1_phase = bmm1_phase ^ 1
    if cutlass.const_expr(sub_tile_id == 1):
        # Head phantom: the S1 token lets softmax[0] store P0(1) on top of the previous tile's P0(n) in S_acc_1's tail;
        # a real step's token came after QK^T[sub1](1), issued behind that tile's epilogue PV[sub0](n), so wait for
        # every earlier PV[sub0] commit here instead.
        bars.mb_bmm2_done[0].wait((pv0_done_phase + cutlass.Int32(1)) & cutlass.Int32(1), spin=SPIN_RING_WAITS)
    if nvvm.elect_sync():
        arrive_on_leader(mb_softmax_ldtm.subview(sub_tile_id), leader_cta_id, CFG.CTA_MMA)
        nvvm.mbarrier_arrive(mb_p_inplace.subview(sub_tile_id))
    # The head phantom is the tile's first step: its alpha is never read and its store would race the next BMM1's
    # S_acc write (see the body); only the tail phantom publishes alpha = 1.
    if cutlass.const_expr(sub_tile_id == 0):
        one_vec = cutlass.Vector.from_elements((cutlass.Float32(1.0),), cutlass.Float32)
        nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(stats_addr, cutlass.Float32), one_vec)
        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
    bars.mb_stat_full[sub_tile_id].arrive()
    wait(mb_p_inplace.subview(1 - sub_tile_id), p_inplace_phase)
    p_inplace_phase = p_inplace_phase ^ 1
    bars.mb_bmm2_ready[sub_tile_id * CFG.N_BMM2_CHUNKS + 0].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)
    bars.mb_bmm2_ready[sub_tile_id * CFG.N_BMM2_CHUNKS + 1].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)
    bars.mb_stat_empty[sub_tile_id].wait(stat_empty_phase, spin=SPIN_RING_WAITS)
    stat_empty_phase = stat_empty_phase ^ 1
    return bmm1_phase, stat_empty_phase, p_inplace_phase


@cute.jit
def _softmax_warp_group(
    sub_tile_id: int,
    seqlen_q,
    seqlen_kv,
    qh_per_kh,
    scale_log2: cutlass.Float32,
    tmem_ptr_i32,
    sQ,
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

    tmem_S_off = LAYOUT.S0_OFF if sub_tile_id == 0 else LAYOUT.S1_OFF
    tmem_P_off = LAYOUT.P0_OFF if sub_tile_id == 0 else LAYOUT.P1_OFF

    NEG_INF = cutlass.Float32(-3.4028235e38)

    CHUNK = 64
    P_COLS_PER_CHUNK = CHUNK // 4
    stats_off = LAYOUT.STATS_OFF + sub_tile_id * LAYOUT.STATS_STRIDE

    bmm1_phase = cutlass.Int32(0)
    p_inplace_phase = cutlass.Int32(0)
    pv1_done_phase = cutlass.Int32(0)  # parity of the bmm2_done[1] commits seen so far (n per tile, 1 per empty tile)
    if cutlass.const_expr(PHANTOM_ENABLED):
        pv0_done_phase = cutlass.Int32(0)  # same for bmm2_done[0] (the head phantom waits all earlier PV[sub0] commits)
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

    while is_valid_tile > cutlass.Int32(0):
        # The CLC credit goes out at the loop top on every specialization (as in the f16 / per-tensor fp8 kernels
        # and cuDNN).  The causal build used to arrive it only after the unmasked KV segment, so the scheduler warp
        # could not issue the next try_cancel until this tile was nearly done: the loader then learned the next tile
        # ~1 us before the MMA needed its Q, and the first QK^T / PV of every tile waited for Q, SF_Q and the
        # scheduler instead of overlapping the current tile (B300 S=2k causal: first PV 2.85 us after the previous
        # tile's last PV issue).
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE, predicated=PREDICATED_CREDIT_ARRIVE)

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
        q_row_coord = q_super_idx * cutlass.Int32(CFG.TILES_Q * TOKENS_PER_TILE)
        q_abs = q_row_coord + cutlass.Int32(sub_tile_id * TOKENS_PER_TILE) + (tid_in_wg // cutlass.Int32(HEADS_PER_TILE))
        # Bootstrap stat_empty wait lifts the wait out of per-iter critical path.
        bars.mb_stat_empty[sub_tile_id].wait(stat_empty_phase, spin=SPIN_RING_WAITS)
        stat_empty_phase = stat_empty_phase ^ 1
        # Seed P1 one S0 token behind (P1 is stored into S_acc_0's tail only after softmax[0] has loaded the NEXT
        # step's S_acc_0, which the MMA writes before the PV that consumes P1).  Empty tiles produce no tokens.
        if bounds.right > bounds.left:
            if cutlass.const_expr(sub_tile_id == 1):
                wait(mb_p_inplace.subview(0), p_inplace_phase)
                p_inplace_phase = p_inplace_phase ^ 1
        # Phantom step of this sub-tile (mirror of the MMA warp's skip test, pair base = q_super_idx - cta_in_pair so
        # both CTAs of a pair and the leader's MMA agree): -1 when every step has a live key.
        if cutlass.const_expr(PHANTOM_ENABLED):
            kv_last = bounds.right - cutlass.Int32(1)
            phantom_kv = cutlass.Int32(-1)
            tail_phantom = cutlass.Boolean(False)
            _n_steps = bounds.right - bounds.left
            _pair_base = q_super_idx - cta_in_pair
            _diag = (eff_seqlen_kv - eff_seqlen_q) if cutlass.const_expr(CFG.BOTTOM_RIGHT) else cutlass.Int32(0)
            if cutlass.const_expr(sub_tile_id == 0 and (CFG.MASK_FLAGS & MASK_CAUSAL) != 0):
                _s0_last_q = (_pair_base + cutlass.Int32(CFG.CTA_MMA - 1)) * cutlass.Int32(CFG.TILES_Q * TOKENS_PER_TILE) + cutlass.Int32(TOKENS_PER_TILE - 1)
                if (_n_steps > cutlass.Int32(1)) & (
                    (bounds.right - cutlass.Int32(1)) * cutlass.Int32(CFG.TILE_N) > _s0_last_q + _diag + cutlass.Int32(CFG.WINDOW_RIGHT)
                ):
                    phantom_kv = bounds.right - cutlass.Int32(1)
            if cutlass.const_expr(sub_tile_id == 1 and (CFG.MASK_FLAGS & MASK_SWA) != 0):
                _s1_first_q = _pair_base * cutlass.Int32(CFG.TILES_Q * TOKENS_PER_TILE) + cutlass.Int32(TOKENS_PER_TILE)
                if (_n_steps > cutlass.Int32(1)) & (
                    (bounds.left + cutlass.Int32(1)) * cutlass.Int32(CFG.TILE_N) - cutlass.Int32(1) < _s1_first_q + _diag - cutlass.Int32(CFG.WINDOW_LEFT)
                ):
                    phantom_kv = bounds.left
            # An empty tile ([0, 0): every row of a bottom-right rectangle above the first key) has kv_last == -1 == the
            # sentinel, and its MMA warp never arrives on mb_bmm1_done: only a real step index selects the tail phantom.
            tail_phantom = (phantom_kv >= cutlass.Int32(0)) & (phantom_kv == kv_last)
        alpha_addr = tmem_ptr_i32.load() + cutlass.Int32((LAYOUT.O0_OFF if sub_tile_id == 0 else LAYOUT.O1_OFF) + CFG.TILE_O - 1)
        # 3-segment kv loop: LEFT-masked / unmasked (fast HW max) / RIGHT-masked.
        # MASK_NONE: bounds collapse so masked sub-loops fold out at trace time.
        if cutlass.const_expr(CFG.MASK_FLAGS == MASK_NONE):
            for kv_loop in cutlass.range(bounds.left, bounds.right, 1, unroll=1):
                total_max, total_sum, bmm1_phase, stat_empty_phase, p_inplace_phase, alpha_addr = _softmax_kv_body(
                    False,
                    sub_tile_id,
                    kv_loop,
                    tmem_ptr_i32,
                    bars,
                    mb_softmax_ldtm,
                    mb_p_inplace,
                    q_abs,
                    eff_seqlen_kv,
                    eff_seqlen_q,
                    scale_log2,
                    total_max,
                    total_sum,
                    bmm1_phase,
                    stat_empty_phase,
                    p_inplace_phase,
                    alpha_addr,
                    leader_cta_id,
                )
        else:
            # A fully masked tile always lies in a masked segment: peel it off the first / last one.
            seg_lo = bounds.left
            seg_hi = bounds.right
            if cutlass.const_expr(PHANTOM_ENABLED):
                if phantom_kv == bounds.left:
                    seg_lo = seg_lo + cutlass.Int32(1)
                    bmm1_phase, stat_empty_phase, p_inplace_phase = _softmax_phantom_step(
                        sub_tile_id,
                        tmem_ptr_i32,
                        bars,
                        mb_softmax_ldtm,
                        mb_p_inplace,
                        bmm1_phase,
                        stat_empty_phase,
                        p_inplace_phase,
                        leader_cta_id,
                        pv0_done_phase,
                    )
                if tail_phantom:
                    seg_hi = seg_hi - cutlass.Int32(1)
            # Clamp the unmasked band into the peeled range, else a narrow band revisits the phantom step (#1604).
            unmasked_lo = cute.math.min(cute.math.max(bounds.unmasked_lo, seg_lo), seg_hi)
            unmasked_hi = cute.math.min(cute.math.max(bounds.unmasked_hi, unmasked_lo), seg_hi)
            for kv_loop in cutlass.range(seg_lo, unmasked_lo, 1, unroll=1):
                total_max, total_sum, bmm1_phase, stat_empty_phase, p_inplace_phase, alpha_addr = _softmax_kv_body(
                    True,
                    sub_tile_id,
                    kv_loop,
                    tmem_ptr_i32,
                    bars,
                    mb_softmax_ldtm,
                    mb_p_inplace,
                    q_abs,
                    eff_seqlen_kv,
                    eff_seqlen_q,
                    scale_log2,
                    total_max,
                    total_sum,
                    bmm1_phase,
                    stat_empty_phase,
                    p_inplace_phase,
                    alpha_addr,
                    leader_cta_id,
                )
            for kv_loop in cutlass.range(unmasked_lo, unmasked_hi, 1, unroll=1):
                total_max, total_sum, bmm1_phase, stat_empty_phase, p_inplace_phase, alpha_addr = _softmax_kv_body(
                    False,
                    sub_tile_id,
                    kv_loop,
                    tmem_ptr_i32,
                    bars,
                    mb_softmax_ldtm,
                    mb_p_inplace,
                    q_abs,
                    eff_seqlen_kv,
                    eff_seqlen_q,
                    scale_log2,
                    total_max,
                    total_sum,
                    bmm1_phase,
                    stat_empty_phase,
                    p_inplace_phase,
                    alpha_addr,
                    leader_cta_id,
                )
            for kv_loop in cutlass.range(unmasked_hi, seg_hi, 1, unroll=1):
                total_max, total_sum, bmm1_phase, stat_empty_phase, p_inplace_phase, alpha_addr = _softmax_kv_body(
                    True,
                    sub_tile_id,
                    kv_loop,
                    tmem_ptr_i32,
                    bars,
                    mb_softmax_ldtm,
                    mb_p_inplace,
                    q_abs,
                    eff_seqlen_kv,
                    eff_seqlen_q,
                    scale_log2,
                    total_max,
                    total_sum,
                    bmm1_phase,
                    stat_empty_phase,
                    p_inplace_phase,
                    alpha_addr,
                    leader_cta_id,
                )

        if cutlass.const_expr(PHANTOM_ENABLED):
            if tail_phantom:
                bmm1_phase, stat_empty_phase, p_inplace_phase = _softmax_phantom_step(
                    sub_tile_id, tmem_ptr_i32, bars, mb_softmax_ldtm, mb_p_inplace, bmm1_phase, stat_empty_phase, p_inplace_phase, leader_cta_id, pv0_done_phase
                )

        # Per-tile balance: softmax 1 bootstrap + n_kv end-of-body waits = n_kv+1 = corr fires.
        total_sum_scalar = total_sum[0] + total_sum[1]

        stats_addr_epi = tmem_ptr_i32.load() + cutlass.Int32(stats_off)
        stats_vec_epi = cutlass.Vector.from_elements((total_max, total_sum_scalar), cutlass.Float32)
        nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(stats_addr_epi, cutlass.Float32), stats_vec_epi)
        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
        # The last P1 store waited for an S0 token past the tile's last step: softmax[0] publishes it here.  P1(n) lands
        # on P1(n-1) in S_acc_0's tail, so the token must also prove PV[sub1](n-1) has read it -- only its commit does
        # (softmax[0]'s own progress orders nothing about PV[sub1]); the (n-1)-th commit of this tile is waited first.
        n_kv_tile = bounds.right - bounds.left
        if bounds.right > bounds.left:
            if cutlass.const_expr(sub_tile_id == 0):
                if n_kv_tile > cutlass.Int32(1):
                    bars.mb_bmm2_done[1].wait((pv1_done_phase + n_kv_tile) & cutlass.Int32(1), spin=SPIN_RING_WAITS)
                if nvvm.elect_sync():
                    nvvm.mbarrier_arrive(mb_p_inplace.subview(0))
            pv1_done_phase = (pv1_done_phase + n_kv_tile) & cutlass.Int32(1)
            if cutlass.const_expr(PHANTOM_ENABLED):
                pv0_done_phase = (pv0_done_phase + n_kv_tile) & cutlass.Int32(1)
        else:
            pv1_done_phase = pv1_done_phase ^ cutlass.Int32(1)
            if cutlass.const_expr(PHANTOM_ENABLED):
                pv0_done_phase = pv0_done_phase ^ cutlass.Int32(1)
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
    qh_per_kh,
    sO,
    tmem_ptr_i32,
    tidx,
    bars,
    mb_stat_read,
    sched,
    lse_tensor: Optional[cute.Tensor],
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
    o_partial_f32=None,
    o_scale_fused=None,
    sf_o_tensor=None,
    sfo_plane_stride=0,
    sfo_row_off_b=0,
    sfo_col_off_h=0,
    sfo_cols=0,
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
    # 32-column TMEM reads halve the serialized tcgen05.ld round trips of the O drain (cuDNN reads 32-column blocks)
    # -- on cc 10.0 only: MEASURED B200 llama causal 2k/4k/8k -1.3/-0.4/-0.2 %, dense 2k -1.2 %; B300 (cc 10.3,
    # FUSED_LDTM_STAT) causal +4.4/+5.6/+6.1 % (grows with S: a per-step cost on that part), so it keeps 16.  The
    # block-scaled O epilogue addresses its 16-wide scale blocks per chunk and keeps 16; so does the d64 leg (TILE_O=64:
    # two 32-column chunks measured +1.5..2.4 % on gpt_oss, B200).
    O_CHUNK = 16 if (CFG.O_BLOCK_SCALE > 0 or CFG.TILE_O < 128 or FUSED_LDTM_STAT) else 32
    N_CHUNKS_O = CFG.TILE_O // O_CHUNK
    # D_BLOCK_SIZE must use O_SWZ_B not V_SWZ_B — fp8 V drops to Swz64B while half O stays Swz128B.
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
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE, predicated=PREDICATED_CREDIT_ARRIVE)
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

                stats_addr = tmem_base_iter + cutlass.Int32(stats_off)
                stats_vec = nvvm.tcgen05_ld(
                    "32x32b",
                    nvvm.make_tmem_ptr(stats_addr, cutlass.Float32),
                    num=2,
                )
                nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
                alpha = stats_vec[0]
                # stats(kv) read: release S_acc[qs]'s head to the MMA's next BMM1[qs] (leader-waited, one lane per warp).
                if nvvm.elect_sync():
                    arrive_on_leader(mb_stat_read.subview(qs), leader_cta_id, CFG.CTA_MMA)

                # all_alpha_one ballot skips α-rescale once softmax stops bumping total_max.
                alpha_is_one = alpha == cutlass.Float32(1.0)
                all_alpha_one = vote_sync(0xFFFFFFFF, alpha_is_one, VoteSync.ALL)

                bars.mb_stat_empty[qs].arrive()

                bars.mb_bmm2_done[qs].wait(bmm2_done_phase, spin=SPIN_RING_WAITS)

                # vec_scale_pair emits mul_packed_f32x2; without it the DSL lowers to scalar FMUL inside this runtime-if.
                if ~all_alpha_one:
                    for chunk_idx in cutlass.range_constexpr(N_CHUNKS_O):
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

            stats_addr = tmem_base_epi + cutlass.Int32(stats_off)
            stats_vec = nvvm.tcgen05_ld(
                "32x32b",
                nvvm.make_tmem_ptr(stats_addr, cutlass.Float32),
                num=2,
            )
            nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
            total_max_scaled = stats_vec[0]
            total_sum = stats_vec[1]

            bars.mb_stat_empty[qs].arrive()

            # Pre-declare inv_sum/lse_val — without it MLIR cf.if NameErrors the tracer post-branch.
            inv_sum = cutlass.Float32(0.0)
            lse_val = cutlass.Float32(0.0)
            LN2 = cutlass.Float32(0.6931471805599453)
            total_max_nat = total_max_scaled * LN2
            # Dead row (no valid KV column at all): O := 0 in BOTH branches
            # (with a sink the denominator is finite but the O numerator is an
            # empty sum).  total_sum >= 2^P_CAST_LOG2_SCALE for any alive row
            # so this never fires spuriously.
            q_row_global = (
                q_super_idx * cutlass.Int32(CFG.TILES_Q * TOKENS_PER_TILE) + cutlass.Int32(qs * TOKENS_PER_TILE) + (tid_in_wg // cutlass.Int32(HEADS_PER_TILE))
            )
            row_head_idx = head_idx * cutlass.Int32(HEADS_PER_TILE) + (tid_in_wg % cutlass.Int32(HEADS_PER_TILE))
            row_dead = total_sum <= cutlass.Float32(0.0)
            # A row with no live key inside a live tile -- bottom-right rows above the diagonal, a left band past
            # the last key, a zero KV length -- read off the mask geometry: with the finite mask sentinel a keyless
            # row's softmax sum is N (or NaN once the scaled sentinel overflows), so total_sum cannot tell it apart.
            if cutlass.const_expr(CFG.MASK_FLAGS != 0):
                _diag = (eff_seqlen_kv - eff_seqlen_q) if cutlass.const_expr(CFG.BOTTOM_RIGHT) else cutlass.Int32(0)
                _last_k = eff_seqlen_kv - cutlass.Int32(1)
                if cutlass.const_expr(CFG.MASK_FLAGS & MASK_CAUSAL):
                    _last_k = cute.math.min(_last_k, _causal_row_bound(q_row_global) + _diag + cutlass.Int32(CFG.WINDOW_RIGHT))
                _first_k = cutlass.Int32(0)
                if cutlass.const_expr(CFG.MASK_FLAGS & MASK_SWA):
                    _first_k = cute.math.max(_first_k, q_row_global + _diag - cutlass.Int32(CFG.WINDOW_LEFT))
                row_dead = row_dead | (_first_k > _last_k)
            if cutlass.const_expr(CFG.HAS_SINK):
                sinks_arr = cutlass.make_array_view(sinks_tensor)
                sink_logit = sinks_arr[row_head_idx]
                new_max = cute.math.max(total_max_nat, sink_logit)
                scale = cute.math.exp(total_max_nat - new_max, fastmath=True)
                # total_sum is in 2^P_CAST_LOG2_SCALE units — lift the sink term
                # into the same units, then take the constant back out of the LSE.
                new_sum = total_sum * scale + cute.math.exp(sink_logit - new_max, fastmath=True) * cutlass.Float32(2.0**P_CAST_LOG2_SCALE)
                lse_val = new_max + cute.math.log(new_sum, fastmath=True) - cutlass.Float32(P_CAST_LOG2_SCALE) * LN2
                # a keyless row with a sink holds the sink's mass alone; selected, since the fold above may be NaN
                lse_val = cutlass.Float32(arith.select(row_dead.ir_value(), cutlass.Float32(sink_logit).ir_value(), lse_val.ir_value()))
                inv_sum = (scale * o_scale_fused) / new_sum
            else:
                # total_sum carries 2^P_CAST_LOG2_SCALE — subtract the constant.
                lse_val = total_max_nat + cute.math.log(total_sum, fastmath=True) - cutlass.Float32(P_CAST_LOG2_SCALE) * LN2
                # Safe inverse: avoid div by 0 (rows fully masked).
                inv_sum = o_scale_fused / cute.math.max(total_sum, cutlass.Float32(1e-30))
                # Dead row without a sink: LSE := -inf on top of O := 0.
                neg_inf_lse = cutlass.Float32(float("-inf"))
                lse_val = cutlass.Float32(arith.select(row_dead.ir_value(), neg_inf_lse.ir_value(), lse_val.ir_value()))
                inv_sum = cutlass.Float32(arith.select(row_dead.ir_value(), cutlass.Float32(0.0).ir_value(), inv_sum.ir_value()))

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
            # atomicMax below is independent of it, gated only on _row_valid.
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
                if cutlass.const_expr(lse_tensor is not None):
                    if _row_valid:
                        stats_base = _cu_q_b
                        if cutlass.const_expr(thd_origins is not None):
                            stats_base = thd_port_origin(thd_origins, 4, batch_idx, _cu_q_b)
                        lse_arr = cutlass.make_array_view(lse_tensor)
                        if cutlass.const_expr(len(lse_tensor.shape) == 2):
                            lse_arr[stats_base + q_row_global, head_idx] = lse_val
                        else:
                            if cutlass.const_expr(len(lse_tensor.shape) == 4):
                                # rank-4 = per-batch padded Stats (B, QH, s_max, 1) in the declared strides, no ragged offsets
                                lse_arr[batch_idx, row_head_idx, q_row_global, 0] = lse_val
                            else:
                                lse_arr[cutlass.Int32(0), row_head_idx, stats_base + q_row_global] = lse_val
            else:
                _row_valid = q_row_global < seqlen_q
                if cutlass.const_expr(lse_tensor is not None):
                    if _row_valid:
                        lse_arr = cutlass.make_array_view(lse_tensor)
                        # This chunk's LSE goes to its own split-major slot, matching where
                        # TMA-STG put the chunk's O.  The pair (O_s, lse_s) is everything
                        # the combine needs.  Folds to batch_idx at SPLIT_KV == 1.
                        lse_batch = _partial_batch(batch_idx, split_idx, n_batch)
                        lse_arr[lse_batch, row_head_idx, q_row_global] = lse_val

            sO_sub_base = sO[qs].base

            if cutlass.const_expr(_FP32_PARTIALS):
                # fp32 partials: the accumulator goes straight to the workspace,
                # bypassing the SMEM O tile and its TMA store.  The O tile is
                # therefore idle here and lends each correction warp a
                # 32 x O_CHUNK fp32 transpose scratch so the store writes whole
                # lines (store_fp32_partial_tile_coalesced); the slab's 16-byte
                # alignment is warp-uniform, the element path keeps the rest.
                _o_part_base = cutlass.Int32(llvm.ptrtoint(cutlass.Int32.mlir_type, sO[qs].base.ir_value()))
                _o_part_scratch = _o_part_base + (tid_in_wg // cutlass.Int32(32)) * cutlass.Int32(32 * O_CHUNK * 4)
                _o_part_vec_ok = (o_partial_f32.iterator.toint() & cutlass.Int64(15)) == cutlass.Int64(0)
                if cutlass.const_expr(o_partial_f32.shape[3] % 4 == 0 and O_CHUNK % 4 == 0 and o_partial_f32.stride[3] == 1):
                    if _o_part_vec_ok:
                        _store_fp32_partial_tile_coalesced(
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
                            _o_part_scratch,
                            tid_in_wg % cutlass.Int32(32),
                        )
                    else:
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
                else:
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
                if cutlass.const_expr(CFG.EMIT_AMAX_O and amax_o_tensor is not None):
                    _amax_o_ptr = Pointer(amax_o_tensor.iterator.raw_ptr(), dtype=cutlass.Int32)
                    _amax_o_local = opaque_f32_zero()  # not a constant: it feeds fmax_f32's inline_ptx (frost-tile-dsl s7)

                if cutlass.const_expr(CFG.O_BLOCK_SCALE > 0):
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
                        return [cutlass.Float32(arith.select(row_dead.ir_value(), _zero_f.ir_value(), o_scaled[i].ir_value())) for i in range(O_CHUNK)]

                    for g in cutlass.range_constexpr(_N_GROUPS):
                        # Trace-time list build (no loop-carried Python list: the tracer
                        # rejects a list whose length changes across a join).
                        if cutlass.const_expr(_CHUNKS_PER_GROUP == 1):
                            o_elems = _load_o_chunk_scaled(g)
                        else:
                            o_elems = _load_o_chunk_scaled(2 * g) + _load_o_chunk_scaled(2 * g + 1)

                        # Per-group amax with the same FMNMX3 spelling as the classic arm below (see the
                        # Amax_O paragraph of the _E2E_FREQ block): fmax_f32 == maxnumf on the finite,
                        # row_dead-sanitized values here, and |x| rides the operand modifier.  The
                        # accumulator is opaque because it feeds fmax_f32's inline_ptx (frost-tile-dsl s7).
                        g_amax = opaque_f32_zero()
                        for _i in cutlass.range_constexpr(_GROUP):
                            _e = o_elems[_i]
                            g_amax = fmax_f32(g_amax, cute.math.abs(_e))
                        if cutlass.const_expr(CFG.EMIT_AMAX_O and amax_o_tensor is not None):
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
                        if _row_valid:
                            _sf_ptr.store(cutlass.Int8(sf_byte))
                        else:
                            # Pad rows exist only inside the plane's 128-row-padded
                            # extent; a fully OOB cluster tile (r >= that) owns no bytes.
                            if sfo_row_off_b == cutlass.Int32(0):
                                if _sfo_r < _sfo_rows_pad:
                                    _sf_ptr.store(cutlass.Int8(_zero_i))
                else:
                    _zero_f = cutlass.Float32(0.0)
                    _zero_out = cutlass.Vector.from_elements(tuple(cutlass.Float32(0.0) for _ in range(O_CHUNK)), cutlass.Float32).to(OUT_STORAGE_DTYPE)
                    for chunk_idx in cutlass.range_constexpr(N_CHUNKS_O):
                        o_addr = tmem_base_epi + cutlass.Int32(tmem_O_off + chunk_idx * O_CHUNK)
                        o_chunk = nvvm.tcgen05_ld(
                            "32x32b",
                            nvvm.make_tmem_ptr(o_addr, cutlass.Float32),
                            num=O_CHUNK,
                        )
                        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
                        col_offset_const = (chunk_idx * O_CHUNK) % D_BLOCK_SIZE
                        block_idx_const = (chunk_idx * O_CHUNK) // D_BLOCK_SIZE
                        block_offset_const = block_idx_const * TMA_O_GRANU_ELEMS
                        smem_offset = cutlass.Int32(block_offset_const + col_offset_const) + tid_in_wg * cutlass.Int32(D_BLOCK_SIZE)
                        smem_ptr = sO_sub_base.subview(smem_offset).data_ptr()
                        # Gate FIRST SMEM store (not earlier TMEM-load loop) -- keeps load/FFMA/cast overlapped with prior TMA-STG drain.
                        if chunk_idx == 0:
                            bars.mb_o_empty[qs].wait(o_empty_phase, spin=SPIN_RING_WAITS)
                        if cutlass.const_expr(FUSED_LDTM_STAT or (CFG.EMIT_AMAX_O and amax_o_tensor is not None)):
                            o_scaled = o_chunk * inv_sum
                            # Dead-row sanitize: an empty mainloop never writes O TMEM, so o_chunk is garbage (possibly
                            # NaN) and `* inv_sum(=0)` cannot zero it -- select 0 explicitly (keeps amax_o clean).
                            o_scaled = cutlass.Vector.from_elements(
                                tuple(cutlass.Float32(arith.select(row_dead.ir_value(), _zero_f.ir_value(), o_scaled[i].ir_value())) for i in range(O_CHUNK)),
                                cutlass.Float32,
                            )
                            if cutlass.const_expr(CFG.EMIT_AMAX_O and amax_o_tensor is not None):
                                for _i in cutlass.range_constexpr(O_CHUNK):
                                    _e = o_scaled[_i]
                                    _amax_o_local = fmax_f32(_amax_o_local, cute.math.abs(_e))  # FMNMX3, not compare+select (see _E2E_FREQ block)
                            o_out = o_scaled.to(OUT_STORAGE_DTYPE)
                            smem_ptr.store_swizzled(o_out, alignment=64, swizzle=_O_SMEM_SWIZZLE)
                        else:
                            # cc 10.0: the softmax warps are issue-bound and share the schedulers with these warps,
                            # so the per-element dead-row select becomes a zero-store branch (uniform for every warp
                            # without a dead row).  cc 10.3 keeps the select path: its drain is bound by the TMEM
                            # reads, and a per-lane branch around the swizzled store faulted there.
                            if row_dead:
                                smem_ptr.store_swizzled(_zero_out, alignment=64, swizzle=_O_SMEM_SWIZZLE)
                            else:
                                o_scaled = o_chunk * inv_sum
                                o_out = o_scaled.to(OUT_STORAGE_DTYPE)
                                smem_ptr.store_swizzled(o_out, alignment=64, swizzle=_O_SMEM_SWIZZLE)
                        if cutlass.const_expr(O_STORE_PARTS > 1 and ((chunk_idx + 1) * O_CHUNK) % D_BLOCK_SIZE == 0):
                            # This column block is complete in SMEM: publish it to the async proxy and let the
                            # TMA-STG warp store it while the next block is still being converted.
                            nvvm.fence_proxy("async.shared", space="cta")
                            bars.mb_o_full[qs * O_STORE_PARTS + block_idx_const].arrive()

                # One atomic per valid row (invalid/OOB rows must not poison the global amax).
                #
                # Under KV split this epilogue sees only its OWN partial, and the
                # recombined O is a convex combination of the partials -- so a max
                # over partials over-reports the output amax.  split_combine_sm100
                # computes it over the recombined O instead; this write has to stay
                # out of the way, since atomicMax only grows.
                if cutlass.const_expr(SPLIT_KV == 1 and CFG.EMIT_AMAX_O and amax_o_tensor is not None):
                    if _row_valid:
                        nvvm.atomicrmw(nvvm.AtomicOp.MAX, _amax_o_ptr, _amax_o_local.bitcast(cutlass.Int32))

                # fence_proxy needed before TMA reads SMEM written by tcgen05_st.
                nvvm.fence_proxy("async.shared", space="cta")

            # The next tile's prologue also parks SF_Q/K in O_0's head, so release it only after O is read.
            bars.mb_stats_read[qs].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)
            if cutlass.const_expr(O_STORE_PARTS == 1):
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
    sf_v_tensor: Optional[cute.Tensor],
    lse_tensor: Optional[cute.Tensor],
    amax_o_tensor: Optional[cute.Tensor],
    sinks_tensor: cute.Tensor,
    seq_kv_lens_tensor: cute.Tensor,
    o_desc_words: cute.Tensor,
    problem_size: Tuple[int, int, int, int, int, int],
    scale_softmax_log2: cutlass.Float32,
    n_thd_units: cutlass.Int32,
    # Dense padded-Q trim: separate (B,)-int32 lengths. None folds the
    # parameter and all consumers out when the specialization is disabled.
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
    block_table_tensor: Optional[cute.Tensor] = None,
    block_table_v_tensor: Optional[cute.Tensor] = None,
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
    stream: _cuda_driver.CUstream = None,
    prepared: cutlass.Constexpr[bool] = False,
    prepared_sfo_geometry: cutlass.Constexpr = None,
    thd_origin_ptrs=None,
    thd_origin_specs: cutlass.Constexpr = None,
) -> None:
    """MXFP8 host launcher — builds TMA descriptors for Q/K/V/O + SF tensors.

    THD/varlen: q/k/v/o/lse + SF tensors are PACKED with batch dim 1 and
    DYNAMIC token / SF-tile extents; the SF descriptors use B=1 + the bound
    SF views' packed tile extents (per-sequence-TILE-padded layout); O uses a
    per-batch descriptor array built by the setup kernel."""
    B, QH, KH, SQ, SKV, _ = problem_size
    if cutlass.const_expr(CFG.THD_VARLEN):
        # Packed token totals are runtime values (dynamic extents); the
        # problem_size slots are 0 by contract.
        SQ = q_tensor.shape[1]
        SKV = k_tensor.shape[1]
    if cutlass.const_expr(PAGED_KV):
        # The masks clamp against what the block table can address, not the declared skv.
        SKV = block_table_tensor.shape[1] * cutlass.Int32(PAGE_SIZE)

    _O_GRANU_ELEMS = CFG.O_SWZ_BYTES // CFG.BPE_O  # O box sized in BPE_O (BF16/FP16 O)
    # Head-extent check for a packed build; only when the extents are Python constants (the prepared
    # path stages them, and its binder validates the group against the specialization).
    if cutlass.const_expr(CFG.PACK_GQA and isinstance(q_tensor.shape[2], int) and isinstance(k_tensor.shape[2], int)):
        if cutlass.const_expr(q_tensor.shape[2] != k_tensor.shape[2] * CFG.QH_PER_KH):
            raise ValueError(f"CFG.QH_PER_KH ({CFG.QH_PER_KH}) does not match tensor head extents H_q={q_tensor.shape[2]}, H_kv={k_tensor.shape[2]}")
    qk_box_q = (1, CFG.TILE_M // HEADS_PER_TILE, HEADS_PER_TILE, TMA_QK_GRANU_ELEMS)
    qk_box_k = (1, CFG.TILE_N // CFG.CTA_MMA, 1, TMA_QK_GRANU_ELEMS)
    vo_box_v = (1, CFG.TILE_N, 1, TMA_VO_GRANU_ELEMS)
    vo_box_o = (1, CFG.TILE_M // HEADS_PER_TILE, HEADS_PER_TILE, _O_GRANU_ELEMS)
    stride_order = (3, 2, 1, 0)

    # SF TMA: 5-D, box=(128, num_rows, 1, 1, 1); cga2 K_SF/V_SF narrows to (128, num_rows//CTA_MMA, ...).
    # 5-D layout assumes SF SMEM flat-contiguous (single block-K); d>128 (SF_NUM_BLOCKS_V=2) would need split TMA or 6-D.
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
    # SF TMA strides in 16-B units (TMA convention); reinterpret 4-D runner SF
    # tensor as 5-D split-byte view.  Dense: per-batch tile counts (SQ/TILE_M,
    # SKV/TILE_N), B-extent = B.  THD: the SF tensor is PACKED (batch dim 1)
    # and per-sequence-TILE-padded, so the descriptor uses the bound view's
    # packed tile extent (Σ_b ceil(S/TILE), a DYNAMIC value carried by the SF
    # tensor's shape) and B = 1.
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
    q_clusters = (SQ * HEADS_PER_TILE + rows_per_cluster - 1) // rows_per_cluster  # PackGQA: SQ*G packed rows per packed head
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
        # The FP8-family setup variant also clamps runtime K/V descriptors to
        # the packed KV total (slots n_batch+1/+2 of o_desc_words) so
        # tile-tail loads past it zero-fill instead of reading the buffer's
        # capacity tail — a NaN tail would poison BMM2's P·V (0 · NaN == NaN).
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
        cutlass.Int32(QH // HEADS_PER_TILE),
        cutlass.Int32(B),
        cutlass.Int32(QH // KH),
        scale_softmax_log2,
        seq_q_lens_addr,
        o_partial_f32,
        block_table_tensor,
        block_table_v_tensor,
        scale_o_t,
        sf_o_tensor,
        sfo_plane_stride,
        sfo_row_off_b,
        sfo_col_off_h,
        sfo_cols,
        sf_q_base=cutlass.Int64(sf_q_tensor.iterator.toint()),
        sf_q_tiles=cutlass.Int32(_q_sf_num_tiles),
        prepared_sfo_geometry=prepared_sfo_geometry,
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
    sfo_geometry: Optional[tuple[int, int, int, int]] = None,
    has_scale_o: bool = False,
    thd_origin_specs: Optional[tuple] = None,
) -> Callable:
    """Compile the pointer host for existing native scalar-output MXFP8 shapes."""
    cache_key = _template_key(globals(), locals(), "compile_prepared")
    from cudnn.sdpa.fwd.kernels._mxfp8_host import LSE_KINDS, compile_host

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
    if thd_origin_specs is not None and (not CFG.THD_VARLEN or PAGED_KV or SPLIT_KV != 1 or len(thd_origin_specs) != 5):
        raise ValueError("physical origins require nonpaged unsplit THD and five port specifications")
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
        sfo_geometry=sfo_geometry,
        optional_amax=True,
        has_scale_o=has_scale_o,
        partial_slot=True,
        thd_origin_specs=thd_origin_specs,
    )
