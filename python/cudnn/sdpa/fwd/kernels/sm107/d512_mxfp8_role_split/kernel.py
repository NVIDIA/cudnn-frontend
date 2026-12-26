# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Rubin SM107 DSv4 SDPA prefill — d_qk = d_v = 512, MXFP8 (block-scale FP8).

Python port (from the pre-upstream DSL) of the C++ Rubin baseline
``kernels/c++/sm107/sdpa/prefill/prefill_sdpa_d512_mxfp8.cu`` — same kernel,
different language.  Pipeline shape, TMEM/SMEM layout, barrier inventory,
scheduler, warp dispatch, and register split mirror the C++ source 1:1.

Pipeline shape (cluster (4, 1, 1) = two cga2 sub-groups):
  sg0 (CTAs 0, 1):  TMA-LDG Q/K + SF_Q/SF_K; BMM1 = Q*K^T → S_acc with E8M0
                    block scaling; streaming softmax; ship alpha + P + stats
                    to sg1 via DSMEM.
  sg1 (CTAs 2, 3):  TMA-LDG V_ring + SF_V; recv alpha + P + stats via DSMEM;
                    correction (apply alpha to O TMEM); BMM2 = P*V^T → O with
                    E8M0 block scaling (SF_P constant 1.0); epilogue normalize
                    + fp32→fp8/half cast + TMA-STG O + LSE.

MXFP8 deltas vs d512_fp8 (additive — same FP8 deltas + SF plumbing):
  - MMA_KIND = MXF8F6F4; idesc built via Tcgen05MxInstrDesc (block-scale).
    is_block_scale=True + sf_blocks_per_step on both BMM1 / BMM2 MmaDesc.
  - SF Q (sg0): per-CTA along M (each peer holds 2 KiB), DSMEM-arrives on
    sg0 leader's mb_tma_q_full.
  - SF K (sg0): multicast-full to both sg0 peers (sg0 leader bulk_copy with
    sf_mcast_mask=0x3 within sg0 pair).
  - SF V (sg1): multicast-full to both sg1 peers (sg1 leader bulk_copy with
    sf_mcast_mask=0xC within sg1 pair).
  - SF P (sg1): constant 0x7F (= E8M0 1.0) — initialised once at kernel entry
    by sg1 CTAs' compute warps.
  - BMM2 N-block split: TILE_O=512 → 2 BMM2 calls of N=256 collective.  Per
    call: shifted tmem_O view + shifted tmem_SF_V_nblk view (SF_V_TMEM_COLS_PER_CALL
    = SF_TMEM_COLS_V / BMM2_LOOP_N_BLOCKS = 8 cols).  SF V SMEM→TMEM copy
    uses per-N-block tcgen05_cp loop (multicast=WARPX4).
  - TMEM SF layout (sg0 / sg1 carves) at cols [512, ...) past the S_acc / O
    region — see KernelTmemLayout.

FP8 deltas (inherited from d512_fp8):
  - STAGES_KV = 3, XFER_STAGES = 4 (BPE=1 fits more stages in 327 KiB).
  - TILE_K_HW_BMM1/2 ∈ {32, 64}.
  - P stays FP8-typed (P_STORAGE_DTYPE).
  - BMM2_V_NBLOCK_ADVANCE = TILE_N * V_SWZ_BYTES.
  - DTYPE_O independent of DTYPE_QKV.
  - 2-bit sub-tile permutation [0,2,1,3] for the epilogue cast loop.

SM107 deltas vs SM100:
  - No Q∪K_ring alias — SMEM cap is 327 KiB, Q stays resident.
  - No UTCCP(Q→TMEM) — Q feeds BMM1 directly from SMEM.
  - No B1 / B2 / B3 alias-seam mbars (those are SM100-only).
  - TMEM cap is 576 cols (is_exclusive=True on tcgen05_alloc).

P12 / P13 patterns (cf. mbarrier-patterns.md, also project memory):
  - mb_p_xfer_full (P12): sg1 leader's collective BMM2 reads BOTH peers' P
    SMEM via crossbar.  Each sg1 CTA's mbar gets bytes from its own cross-sg
    sg0 partner; non-leader sg1 forwards its `arrive` to the leader via
    DSMEM so leader's wait flips only after the full pair has landed.
    Leader init = CTA_MMA (own + DSMEM-forwarded); non-leader init = 1.
  - mb_p_xfer_empty (P13): sg1 leader MMA fires a single
    tcgen05.commit.cta_group::2.multicast with sg0_mcast_mask (= 0x3) so
    BOTH sg0 CTAs see one arrive — pre-armed via PipelineState(0, 1).

DSL-only adjustments applied (per the C++-to-DSL porting notes):
  - is_exclusive=True on tmem_alloc (SM107 >512-col TMEM).
  - tile_id_smem stride 8 Int32/stage.
  - cga_arrive/wait wrapped with relaxed=True (per project memory:
    dsv3 cga2 47%→92% SOL with this fix).
  - DSMEM SMEM→peer-SMEM via cp_async_bulk_shared_cluster_shared_cta
    (per project memory: bare nvvm op silently fires sender's local mbar).
  - RegTile(Float8E4M3FN) is illegal at JIT — FP8 P_cast skips the RegTile
    wrap; pass raw vec to store_swizzled / slice via vec_slice on Float32.

THD / varlen (CFG.THD_VARLEN=1) supported (E4M3/E5M2) at cga4x1 via the shared
thd helpers: Q/K/V data ride the packed [1,T,H,D] + cu_seqlens coord path; the
MXFP8 SF tensors use B=1 + total_*_sf_tiles descriptors with a per-sequence
SF-tile prefix base (cu_sf_q/k from _thd_sf_tile_bases) added to the SF tile
coord (batch coord -> 0).  The cga4x1 within-tile peer SF byte offsets + the
SF_NUM_BLOCKS_V=4 / BMM2_LOOP_N_BLOCKS=2 V-SF N-block split are orthogonal to the
sequence-tile axis and unchanged.  Per-batch O TMA descriptor array + packed
[1,QH,T] LSE (the shared pre-upstream THD helper).  Dense path (THD_VARLEN=0)
folds to identity (cu_sf=0, tma_batch=batch_idx) — byte-identical.  Public-API
MXFP8 THD glue is a follow-up (THD-aware quantizer); drive via the kernel module directly.
"""

from cudnn.frost.compiled_cache import template_key as _template_key
import os
import sys
from typing import Callable, Optional, Tuple
from dataclasses import dataclass
from typing import NamedTuple


from cutlass.experimental import primitives as nvvm
from cutlass.experimental.primitives import vote_sync, VoteSync
from cutlass._mlir.dialects import arith

import cutlass
from cutlass.experimental import primitives as prims
import cutlass.cute as cute
from cutlass.base_dsl.typing import Pointer
from cutlass.experimental.cuda import tensor_map as tmap
from cudnn.frost.tile_dsl.tma import cp_async_bulk_shared_cluster_shared_cta
import cuda.bindings.driver as _cuda_driver  # noqa: F401  (cute.compile pulls cuda)

# DSv4 has only one config flavor (dsv4); no env-var flavor switch needed.
# Config comes from the FROST template loader, NOT an env var: the pre-upstream
# kernels picked a flavor with an env var + a sdpa_config_<flavor> module, which the
# FROST engine contract forbids ("no environment variables for configuration" --
# parameters travel as typed dataclasses). The loader injects
# FROST_TEMPLATE_PARAMS before this body runs; the default keeps a plain
# `import` usable as a standalone driver.
from cudnn.sdpa.fwd.config_common import E4M3_P_CAST_LOG2_SCALE
from cudnn.sdpa.fwd.config_sm107 import TemplateParams, make_cfg_d512_mxfp8
from cudnn.sdpa.fwd.kernels.sm107.d512_mxfp8_role_split import contract as _implementation_contract

TEMPLATE_NAME = _implementation_contract.TEMPLATE_NAME

PARAMS: TemplateParams = globals().get("FROST_TEMPLATE_PARAMS", TemplateParams())
if PARAMS.paged_kv:
    raise ValueError(
        "prefill_d512_mxfp8_sm107: paged_kv is not wired on this kernel (the cc 10.7 PAGED_KV specialization lives in sm107/d128_mxfp8_multi_q and sm107/d256_mxfp8_single_q)"
    )
CFG, _TMA = make_cfg_d512_mxfp8(PARAMS)

# tcgen05 SMEM-descriptor version for EVERY SmemTile in this module -- ONE
# decision point, wired into every construction below rather than repeated as a
# per-tile literal.  A version-0 descriptor's ``start_address`` is 14 bits = a
# 256 KiB window; Rubin raises the per-CTA SMEM cap to 327 KiB, and THIS flavor
# crosses the line (the d512 slabs put the P transfer ring at exactly 262144),
# so a version-0 descriptor would wrap to offset 0 and the MMA would multiply
# whatever sits at the bottom of SMEM -- the accumulator comes out EXACTLY
# zero, or the SF columns come back as data bytes (LSE = +inf, O = NaN).  No
# crash either way.  Matches what C++ SmemTile::make_desc always emitted.
#
# Do NOT re-literal this at a call site: this kernel's MXFP8 sibling shipped
# NaN on 100% of cells because its scale-factor tiles were declared UNDER a
# comment claiming "every operand tile here carries desc_version=1" -- without
# the kwarg.  A single constant makes that class of drift impossible, and
# test_sm107_descriptor_version_matches_the_smem_budget asserts it.
DESC_VERSION: int = 1
# Retry form of the per-KV-iteration RING waits (k/v/q _full/_empty, bmm1_done / bmm2_ready / bmm2_done, stat_* / xfer_*,
# s_acc / o_empty, empty_mainloop): every such site is spelled ``.wait(..., spin=SPIN_RING_WAITS)``; the waits a warp
# parks in for a whole tile (scheduler payload, tmem_dealloc, the TMA-STG's O-ready wait) and the end-of-kernel drains
# keep the default sleeping form.  ``spin=True`` is the hint-less uniform spin (tile_dsl.barrier.wait); the decision is
# a MEASURED per-kernel fact (Rubin node locked at 2376 MHz, A/B/A x3, control pair, TFLOPS ratios vs the sleeping
# form), so it lives here once, like DESC_VERSION, and never as a literal at a call site
# (test_sm107_ring_waits_take_the_module_spin_constant).  Flipping this constant IS the whole experiment.
# Measured: spinning the ring waits is -2.2 % @ S=32K dense H64 on this kernel (-4.3 % with every wait spun; spinning
# only its 14 idle waits is another -1.3 %), while the same form gains +3.5 % on the fp8 sibling of identical layout.
# Stays on the sleeping form until the mechanism is understood; a finding there flips this constant in one line.
SPIN_RING_WAITS: bool = False
# O TMA-store ISSUE form -- ONE module constant per sm107 d512 kernel, like SPIN_RING_WAITS (never a literal at a call site).
# True = STREAM the store: the sg1 TMA-STG warp issues the TMA-O subtile(s) of chunk c (``tile_dsl.tma.tma_store_subtile``)
# right after ``mb_tma_o_full[c]`` completes, so the 128 KiB per-CTA O store is spread over the epilogue -- the TMA engine is
# idle then and the V ring is full -- instead of being queued as ONE N_O_CHUNKS-subtile burst after the LAST chunk, where it
# sits ahead of the next work item's V ring loads in the SM's in-order TMA engine and starves BMM2.  The per-work-item cost is
# the store's ENGINE occupancy, not its HBM bytes (MEASURED 2026-09-23, 204-SM Rubin, B=1 H_Q=64 H_KV=1 S_Q=16K bf16-O dense:
# deleting the store alone is +11.2 % of time @ S_KV=8192, redirecting the SAME store to one L2-resident tile is -0.1 %).
# MEASURED with O_EPI_PIPELINE (A/B/A x3, 100 iters, controls <= 0.03 %, 212-SM Rubin at 2376 MHz, that shape): +16.32 /
# +16.52 / +5.89 / +0.50 % of time at S_KV = 512 / 1024 / 2048 / 8192 (0.392 -> 0.337 ms @512); the 204-SM part reads +16.94 /
# +17.00 / +6.42 / +0.44 %.  Stream alone (O_EPI_PIPELINE=False): +15.98 / +14.78 / +1.63 % @ 512 / 1024 / 8192 (212 SMs).
# False = the whole-tile form (wait all N_O_CHUNKS, then one ``tma_store_tile``), kept verbatim so the base is one flip away
# (SASS-identical to the develop build).  Both forms issue ONE bulk group per tile (one commit + one wait_group.read 0 + one
# ``mb_tma_o_empty`` arrive); every mbarrier op, its order and its count are identical.  Both arms trace: the constant is the
# A/B lever, pinned by test_sm107_d512_o_store_levers_are_module_constants / test_sm107_d512_o_store_path_sass_pins.
O_STORE_STREAM: bool = True
# sg1 O epilogue form -- the second lever, same discipline.  True = software-pipelined TMEM readout + dead-row fast path.
# ``tcgen05.wait::ld`` lowers to NO SASS instruction (LDTM destinations are scoreboarded), but the classic PTX order per O
# block -- ld -> wait -> ALU -> STS -> [fence.proxy.async -> mbarrier.arrive per 128-B chunk] -> ld -- pins the next chunk's
# LDTM behind the previous chunk's fence + arrive (ptxas hoists a tcgen05.ld over ALU, never over the fence / arrive), so
# every one of the N_O_CHUNKS chunks per tile starts with a fully exposed TMEM load latency (sm_107a listing: `LDTM.x32 R20`
# then `FMUL2 R20, ...` 3 instructions later).  The pipelined form issues the tcgen05.ld batch of chunk c+1 right after the
# wait that completes chunk c, BEFORE chunk c's ALU / STS / fence / arrive, so the next wait finds it landed.  A batch is
# sized by REGISTERS, 64 fp32 per lane (2 batches live = 128): one 128-B chunk (2 blocks of 32) at a half-precision O, HALF
# a chunk (1 block of 64) at an FP8 O -- a 2-block batch there is 256 live registers and spills (MEASURED sm_107a, E4M3 O
# on the fp8 sibling: REG 255, STACK 512, 192 STL / 332 LDL).  The dead-row fast path
# is one warp-uniform ``vote.any(_row_empty)`` per tile: when no lane of the warp holds a dead row (every lane on a dense
# tile) the per-element ``select(_row_empty, 0, x)`` are ``x`` and are skipped; the slow arm keeps the selects verbatim (never
# ``* 0``, sdpa-invariants.md s2).  The branch encloses ALU + STS only -- never a tcgen05.ld (.sync.aligned) -- and it is
# what PINS the early issue: without it ptxas sinks the load batch back to its consumers, so the fast path and the
# pipelining are ONE lever, not two.  Numerics are bit-identical by construction (same multiply, same select, same fmax
# fold -- order-independent -- same pack, same store offsets, same chunk arrive order); no barrier count or order changes;
# REG 220 -> 224, no spills.  MEASURED on top of O_STORE_STREAM (212-SM Rubin, the shape above): +1.7 pt of time @ S_KV=1024
# (0.467 -> 0.460 ms), one LSB @512, -1.1 pt @8192 (+0.50 % vs +1.63 % stream alone); alone vs develop (204 SMs): +1.42 /
# +1.09 / -0.67 % @ 512 / 2048 / 8192.  False = the classic per-block body (ld -> wait -> convert -> store -> chunk arrive),
# verbatim.  Dropped from the experiment (dead code, no GPU A/B): the ``abs_max_tree`` amax fold (REG 199, never measured)
# and the wider un-pipelined batch (ptxas re-serializes it -- "8 waits, base schedule", not an attribution arm).
O_EPI_PIPELINE: bool = True
if not (isinstance(O_STORE_STREAM, bool) and isinstance(O_EPI_PIPELINE, bool)):
    raise TypeError(f"{__name__}: O_STORE_STREAM / O_EPI_PIPELINE are bool module constants; got {O_STORE_STREAM!r} / {O_EPI_PIPELINE!r}")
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

# O TMA box / store params follow O's swizzle (independent of V under cga2).
TMA_O_GRANU_ELEMS_HOST = CFG.O_SWZ_BYTES // CFG.BPE_O
TMA_O_ITERS_HOST = (CFG.TILE_O * CFG.BPE_O) // CFG.O_SWZ_BYTES


# Generic tile primitives — never hand-roll equivalents.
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
    read_tile_id_arrive,
    read_clc_payload,
    SCHED_NATURAL,
    SCHED_LPT,
    SCHED_LPT_L2,
)
from cudnn.frost.tile_dsl.pointwise import (
    opaque_f32_zero,
    tmem_load_max_reduction_tile,
    row_reduction_pair,
    row_max_reduction,
    vec_scale_pair,
    fp32_to_fp8_pack,
)
from cudnn.frost.tile_dsl.regtile import RegTile, vec_concat
from cudnn.frost.tile_dsl import softmax_f16 as _softmax_f16
from cudnn.frost.tile_dsl.mma import mma_ss, mma_ts_step
from cudnn.frost.tile_dsl.tma import (
    tma_load_tile,
    tma_store_tile,
    tma_store_subtile,
    tma_store_commit,
    tma_store_wait,
)
from cudnn.frost.tile_dsl.handles import MmaDesc, SmemTile, GmemTileTma, tma_slice_runtime_desc
from cudnn.frost.tile_dsl.tmem import tmem_alloc, tmem_dealloc
from cudnn.sdpa.fwd.kernels._common_blackwell import o_epilogue_convert_store
from cudnn.frost.tile_dsl.mask import (
    apply_mask_chunk,
    MASK_NONE,
    MASK_PADDED,
    MASK_CAUSAL,
    MASK_SWA,
)

# Reuse sm107 SDPA pipeline-shared helpers (KvLoopBounds + closures factory).
# Note: dsv4 forks Bars in this file (NOT imported from _sdpa_common) per the
# per-pipeline fork pattern in the C++-to-DSL porting notes.
from cudnn.sdpa.fwd.kernels._common_blackwell import (
    KvLoopBounds,
    compute_kv_loop_bounds,
    lpt_tile_coords,
    make_sdpa_helpers,
    running_max_step_finite_sentinel,
)

# ----------------------------------------------------------------------------
# Storage dtype dispatch — folded at trace time on CFG.DTYPE_QKV.
# MXFP8 (E4M3 / E5M2 block-scale) only — BF16/FP16 ships in d512_f16.py,
# per-tensor FP8 in d512_fp8.py.
# ----------------------------------------------------------------------------
if CFG.DTYPE_QKV == 0:
    STORAGE_DTYPE = cutlass.Float8E4M3FN
    P_STORAGE_DTYPE = cutlass.Float8E4M3FN
elif CFG.DTYPE_QKV == 1:
    STORAGE_DTYPE = cutlass.Float8E5M2
    P_STORAGE_DTYPE = cutlass.Float8E5M2
else:
    raise ValueError(
        f"prefill_sdpa_d512_mxfp8 (SM107): DTYPE_QKV={CFG.DTYPE_QKV} not supported " f"(expected 0=E4M3 or 1=E5M2; BF16/FP16 ship in prefill_sdpa_d512_f16.py)"
    )

# E4M3 P is cast as P * 2**P_CAST_LOG2_SCALE (config_common.E4M3_P_CAST_LOG2_SCALE) so a long row's
# small probabilities stay above the subnormal floor. The bias rides the exp offset and total_sum
# carries the same factor, so O_acc / total_sum cancels it; the published max is lowered to match,
# which keeps the LSE and the sink fold unchanged.
P_CAST_LOG2_SCALE = E4M3_P_CAST_LOG2_SCALE if CFG.DTYPE_QKV == 0 else 0.0


def _p_cast_offset(row_max):
    return row_max - cutlass.Float32(P_CAST_LOG2_SCALE) if P_CAST_LOG2_SCALE else row_max


# Block-scale MXFP8 MMA kind + scale-vec size (32-element blocks share one
# E8M0 SF byte; mirrors d256_mxfp8.py).
MMA_KIND = nvvm.MMABlockScaleKind.MXF8F6F4
SCALE_VEC_SIZE = nvvm.Tcgen05MMAScaleVecSize.BLOCK32

# Softmax levers (TemplateParams.softmax_f16 / softmax_scale_prefolded), honored in the sg0 softmax body
# (`_sg0_softmax_kv_iter`).  The arms themselves live in cudnn.frost.tile_dsl.softmax_f16, shared with the d128 /
# d192x128 / d256 quantized siblings; this body only picks the unit (16 scores = one 16-B P vector) and the row-sum.
# softmax_f16 (softmax_precision=HALF): the exponent runs as MUFU EX2.F16x2 on packed pairs and P casts straight
# from f16x2 to the FP8 pair format (half the MUFU issues of the f32 chain).  This kernel normalizes O with a
# REGISTER row-sum (no ones-MMA), so the stats-less HALF arm sums the f16x2 P words it stores (the HADD2 pair tree
# of softmax_f16.f16_pairs_sum_pair -- self-consistent with the P the BMM2 consumes, below the FP8 cast noise) and
# the Stats specialization keeps the exact f32 sum (a second, f32 exp2 of the shifted scores) for O and the LSE:
# HALF + Stats is honored, not faster.
SOFTMAX_F16 = int(PARAMS.softmax_f16)
# softmax_scale_prefolded: the caller multiplied Q by attn_scale * log2(e), so the raw QK^T already sits in the
# log2 domain -- the running max is the RAW tile max and the per-score shift is S - m (no multiply).  scale_log2
# stays in every signature as a dead runtime argument (the adapter pins it to 1.0).  The published Stats, the
# sink fold and the empty-row selects of the sg1 epilogue consume the log2-domain max exactly as before.
SCALE_PREFOLDED = int(PARAMS.softmax_scale_prefolded)
# With BOTH set and no Stats, the shift and the f32 -> f16x2 convert fuse into ONE instruction per pair (FHADD2
# .FTZ.RZ on the RAW scores; softmax_f16.FUSED_SHIFT_CVT_AVAILABLE probes the DSL op, a DSL without it falls back
# to the unfused HALF arm).  The Stats specialization never takes the fused arm: it needs the shifted f32 scores
# for the exact denominator.  Keep the constant's name -- the tests read it off the loaded module.
_FUSED_SHIFT_CVT = bool(SOFTMAX_F16 and SCALE_PREFOLDED and _softmax_f16.FUSED_SHIFT_CVT_AVAILABLE)
_FP8_TAG_P = _softmax_f16.fp8_pair_tag(CFG.DTYPE_QKV)


# DTYPE_O is independent of DTYPE_QKV (C++ Cfg::DTYPE_O — defaults to DTYPE_QKV
# but can be promoted to BF16/FP16 to skip downstream dequant).  Dispatch on
# Cfg::DTYPE_O.  BPE_O ∈ {1, 2}; epilogue cast loop generic over the result.
if CFG.DTYPE_O == 0:
    OUT_STORAGE_DTYPE = cutlass.Float8E4M3FN
elif CFG.DTYPE_O == 1:
    OUT_STORAGE_DTYPE = cutlass.Float8E5M2
elif CFG.DTYPE_O == 2:
    OUT_STORAGE_DTYPE = cutlass.BFloat16
elif CFG.DTYPE_O == 3:
    OUT_STORAGE_DTYPE = cutlass.Float16
else:
    raise ValueError(f"prefill_sdpa_d512_mxfp8 (SM107): DTYPE_O={CFG.DTYPE_O} not supported " f"(expected 0=E4M3/1=E5M2/2=BF16/3=FP16)")


# ----------------------------------------------------------------------------
# MXFP8 SF constants (trace-time folded).  Mirrors d256_mxfp8.py + C++
# prefill_sdpa_d512_mxfp8.cu:104-144.
# ----------------------------------------------------------------------------
BITS_PER_SF_ELEMENT = 8  # E8M0
BLOCK_SCALE_BLOCK_SIZE = 32  # 32 elems share one SF byte
SF_BLOCK_DIM_NON_K = 128
SF_BLOCK_DIM_K = 4
SF_SWIZZLED_BLOCK_DIM_K = 16
SF_BYTES_PER_BLOCK = SF_BLOCK_DIM_NON_K * SF_BLOCK_DIM_K * BITS_PER_SF_ELEMENT // 8  # 512


def _round_up(a: int, b: int) -> int:
    return (a + b - 1) // b * b


# BMM1 SF block counts (TILE_M=128, TILE_N=128, TILE_K=512).
SF_NUM_BLOCKS_M = CFG.TILE_M // SF_BLOCK_DIM_NON_K  # 1
SF_NUM_BLOCKS_N = CFG.TILE_N // SF_BLOCK_DIM_NON_K  # 1
SF_NUM_BLOCKS_K = _round_up(CFG.TILE_K, 128) // BLOCK_SCALE_BLOCK_SIZE // SF_BLOCK_DIM_K  # 4

SF_REGISTERS_PER_BLOCK = SF_SWIZZLED_BLOCK_DIM_K * BITS_PER_SF_ELEMENT // 32  # 4
SF_TMEM_COLS_Q = SF_NUM_BLOCKS_M * SF_NUM_BLOCKS_K * SF_REGISTERS_PER_BLOCK  # 16
SF_TMEM_COLS_K = SF_NUM_BLOCKS_N * SF_NUM_BLOCKS_K * SF_REGISTERS_PER_BLOCK  # 16

# Per-CTA SF Q SMEM (per-CTA along M; each sg0 peer holds 2 KiB).
SF_SMEM_SIZE_Q = CFG.TILE_M * _round_up(CFG.TILE_K, 128) // BLOCK_SCALE_BLOCK_SIZE  # 2048 B
SF_SMEM_SIZE_K = CFG.TILE_N * _round_up(CFG.TILE_K, 128) // BLOCK_SCALE_BLOCK_SIZE  # 2048 B

# BMM2 SF block counts (K dim of BMM2 = TILE_N=128 → 1 SF K block per call;
# N dim of BMM2 = TILE_O=512 → 4 SF V N-blocks total).
SF_NUM_BLOCKS_P = CFG.TILE_M // SF_BLOCK_DIM_NON_K  # 1
SF_NUM_BLOCKS_V = _round_up(CFG.TILE_O, 128) // SF_BLOCK_DIM_NON_K  # 4
SF_NUM_BLOCKS_K_BMM2 = CFG.TILE_N // BLOCK_SCALE_BLOCK_SIZE // SF_BLOCK_DIM_K  # 1
SF_TMEM_COLS_P = SF_NUM_BLOCKS_P * SF_NUM_BLOCKS_K_BMM2 * SF_REGISTERS_PER_BLOCK  # 4
SF_TMEM_COLS_V = SF_NUM_BLOCKS_V * SF_NUM_BLOCKS_K_BMM2 * SF_REGISTERS_PER_BLOCK  # 16
SF_SMEM_SIZE_P = _round_up(CFG.TILE_M, 128) * CFG.TILE_N // BLOCK_SCALE_BLOCK_SIZE  # 512 B
SF_SMEM_SIZE_V = _round_up(CFG.TILE_O, 128) * CFG.TILE_N // BLOCK_SCALE_BLOCK_SIZE  # 2048 B

# SF V N-block split for BMM2 (mirrors C++ d512_mxfp8.cu:144).  Per-call covers
# SF_NUM_BLOCKS_V / BMM2_LOOP_N_BLOCKS = 2 SF N-blocks.
SF_V_TMEM_COLS_PER_CALL = SF_TMEM_COLS_V // CFG.BMM2_LOOP_N_BLOCKS  # 8

# Per-N-block stride within tmem_SF_V (cols / N-block).
SF_V_COLS_PER_NBLOCK = SF_NUM_BLOCKS_K_BMM2 * SF_REGISTERS_PER_BLOCK  # 4

# E8M0 = 1.0 (= 2^0) — fills SF P SMEM at kernel entry.
SF_CONST_VALUE = 0x7F

# SF expect_tx bytes per TMA call.
Q_SF_EXPECT_BYTES = SF_SMEM_SIZE_Q * CFG.CTA_MMA
K_SF_EXPECT_BYTES = SF_SMEM_SIZE_K * CFG.CTA_MMA
V_SF_EXPECT_BYTES = SF_SMEM_SIZE_V * CFG.CTA_MMA


# ----------------------------------------------------------------------------
# Derived constants — mirror prefill_sdpa_d512_mxfp8.cu:120-140.
# ----------------------------------------------------------------------------
CGA_SIZE = CFG.CGA_M * CFG.CGA_N
CTA_GROUP_KIND = nvvm.CTAGroup.CTA_2 if CFG.CTA_MMA == 2 else nvvm.CTAGroup.CTA_1

# Per-CTA buffer element counts + collective TMA transaction byte counts.
qBufferElems = CFG.TILE_M * CFG.TILE_K  # 65536  → 128 KiB @ BPE=2
kBufferElems = CFG.TILE_N * CFG.TILE_K // CFG.CTA_MMA  # 32768  →  64 KiB
vBufferElems = CFG.TILE_O * CFG.TILE_N // CFG.CTA_MMA  # 32768  →  64 KiB
oBufferElems = CFG.TILE_M * CFG.TILE_O  # 65536  → 128 KiB @ BPE_O=2
pXferElems = CFG.TILE_M * CFG.TILE_N  # 16384  →  32 KiB / xfer stage

# Per-stage xfer SMEM sizes (DSMEM peer-to-peer payloads).
pXferBytes = pXferElems * CFG.BPE  # 32 KiB / stage
alphaXferBytes = CFG.TILE_M * 4  # 512 B  / stage (FP32)
statsXferBytes = 2 * CFG.TILE_M * 4  # 1 KiB total (ell + max)

# Collective TMA transaction bytes (leader expect_tx under cga2).
qTmaTransactionBytes = qBufferElems * CFG.BPE * CFG.CTA_MMA
kTmaTransactionBytes = kBufferElems * CFG.BPE * CFG.CTA_MMA
vTmaTransactionBytes = vBufferElems * CFG.BPE * CFG.CTA_MMA

# Per-call BMM2 V SMEM advance (between the BMM2_LOOP_N_BLOCKS=2 BMM2 calls).
# C++ prefill_sdpa_d512_mxfp8.cu:87 — at FP8 (BPE=1) the per-CTA V inner =
# (TILE_O/CTA_MMA)*BPE = 256 B = 2 swizzle lines, so the slab stride works
# out to TILE_N * V_SWZ_BYTES bytes per N-block (NO extra BPE factor).
BMM2_V_NBLOCK_ADVANCE = CFG.TILE_N * CFG.V_SWZ_BYTES

# O store chunks (TMA-STG arrive granularity — 128 B per chunk).
N_O_CHUNKS = (CFG.TILE_O * CFG.BPE_O + 127) // 128  # FP8 out: 4; half out: 8
# Streamed O store (O_STORE_STREAM): chunk c = output columns [c * 128 // BPE_O, (c + 1) * 128 // BPE_O) of all TILE_M rows,
# published by the compute group's ``mb_tma_o_full[c]`` arrive (fence_proxy + arrive after its LAST epilogue block of that
# column range).  The TMA-O descriptor walks ``TMA_O_ITERS_HOST`` subtiles of ``TMA_O_GRANU_ELEMS_HOST`` = O_SWZ_BYTES // BPE_O
# columns each (SMEM stride TILE_M * granu = the epilogue's O_TMA_GRANU_ELEMS block stride), so chunk c covers subtiles
# [c * _O_SUBTILES_PER_CHUNK, (c + 1) * _O_SUBTILES_PER_CHUNK) with _O_SUBTILES_PER_CHUNK = 128 // O_SWZ_BYTES: exactly ONE
# at O_SWZ_BYTES=128 (both O dtypes of this d512 kernel: 1024 B and 512 B inner extents), two at a 64 B swizzle.
_O_SUBTILES_PER_CHUNK = TMA_O_ITERS_HOST // N_O_CHUNKS
if (CFG.TILE_O * CFG.BPE_O) % 128 != 0 or _O_SUBTILES_PER_CHUNK * N_O_CHUNKS != TMA_O_ITERS_HOST or _O_SUBTILES_PER_CHUNK != 128 // CFG.O_SWZ_BYTES:
    raise ValueError(
        f"{__name__}: streamed O store needs whole 128 B chunks that tile the TMA-O subtiles; "
        f"got TILE_O={CFG.TILE_O} BPE_O={CFG.BPE_O} O_SWZ_BYTES={CFG.O_SWZ_BYTES} (N_O_CHUNKS={N_O_CHUNKS}, TMA_O_ITERS_HOST={TMA_O_ITERS_HOST})"
    )

# sg1 O epilogue readout (O_EPI_PIPELINE): the TMEM O accumulator is read out in blocks of O_EPI_BLOCK_SIZE output columns (64 B
# of output per row per block: 32 at a half-precision O, 64 at an FP8 O), and the pipelined form batches those blocks by
# REGISTERS -- O_EPI_LD_BATCH_FP32 fp32 per lane per tcgen05.ld, 2 batches live under the 1-ahead pipeline (128): 2 blocks (one
# 128-B chunk) at a half-precision O, 1 (half a chunk) at an FP8 O.  The pipelined loop walks N_O_EPI_GROUPS WHOLE batches, so
# the block count must tile into batches: a block past the last whole batch would never be read out, and the chunk arrive it
# completes would never fire (the TMA-STG warp hangs on mb_tma_o_full).  Pinned at import, like the chunk geometry above.
O_EPI_BLOCK_SIZE = 64 // CFG.BPE_O  # 32 fp16, 64 fp8
O_EPI_LD_BATCH_FP32 = 64  # fp32 registers per lane per tcgen05.ld batch (2 batches live under the 1-ahead pipeline = 128)
N_O_EPI_BLOCKS = CFG.TILE_O // O_EPI_BLOCK_SIZE  # 16 blocks of 32 fp32 columns at a half-precision O, 8 of 64 at FP8 O
O_EPI_BLOCKS_PER_BATCH = max(1, O_EPI_LD_BATCH_FP32 // O_EPI_BLOCK_SIZE)  # 2 (one 128-B chunk) at a half-precision O, 1 at FP8 O
if CFG.TILE_O % O_EPI_BLOCK_SIZE != 0 or N_O_EPI_BLOCKS % O_EPI_BLOCKS_PER_BATCH != 0:
    raise ValueError(
        f"{__name__}: the pipelined O epilogue needs TILE_O to tile into whole tcgen05.ld batches; "
        f"got TILE_O={CFG.TILE_O} BPE_O={CFG.BPE_O} (O_EPI_BLOCK_SIZE={O_EPI_BLOCK_SIZE}, N_O_EPI_BLOCKS={N_O_EPI_BLOCKS}, "
        f"O_EPI_BLOCKS_PER_BATCH={O_EPI_BLOCKS_PER_BATCH})"
    )
N_O_EPI_GROUPS = N_O_EPI_BLOCKS // O_EPI_BLOCKS_PER_BATCH  # whole batches per tile: 8 at either O dtype at d=512

CGA_TILE_M = CFG.TILES_Q * CFG.TILE_M * CFG.CTA_MMA

# ----------------------------------------------------------------------------
# Softmax-body constants — module-level so the top-level @cute.jit helper
# `_sg0_softmax_kv_iter` can read them without a closure capture (pre-upstream DSL
# forbids closures inside @cute.jit traced under dynamic control flow).
# ----------------------------------------------------------------------------
# P SMEM layout helpers (TILE_M=128 rows × TILE_N=128 cols, Swz128B).
# 1 row of TILE_N elements = (TILE_N*BPE/SWZ_BYTES) swizzle chunks of P_D_BLOCK each.
P_TMA_ITERS = (CFG.TILE_N * CFG.BPE) // CFG.Q_SWZ_BYTES  # 2
P_D_BLOCK = CFG.TILE_N // P_TMA_ITERS  # 64 elements / chunk
P_BLOCK_BYTES = CFG.TILE_M * P_D_BLOCK  # 8192 elements / TMA chunk
# Mask-path load chunk width (mirrors canonical _softmax_kv_body CHUNK=64).
SOFTMAX_CHUNK = 64
SOFTMAX_N_CHUNKS_LOAD = CFG.TILE_N // SOFTMAX_CHUNK  # 2 for TILE_N=128
# Swizzle for P SMEM stores (Swz128B at d=512 — same as Q/O).
P_SMEM_SWIZZLE = cutlass.Swizzle(3, 4, 3)
# Per-work-item hoists in the kv-iteration bodies (all loop-invariant across the kv iterations; the C++ reference computes
# each of them once per tile), ported from the fp8 sibling (d512_fp8_role_split/kernel.py) whose P geometry this kernel shares
# (BPE=1, e4m3 / e5m2 P, 128-B lane rows, P_TMA_ITERS=1; the P scale factor is the constant 0x7F, not derived from P).
# Referenced by tag in the comments below:
#   K1  P-row swizzle XOR: the Swizzle(3,4,3) term of each lane's eight 16-B P vectors is computed once per work item and
#       the per-iteration P store becomes plain 16-B vector stores at pre-swizzled per-lane offsets.
#   K2  fp32 -> fp8 pack through `pointwise.fp32_to_fp8_pack` (4 x cvt.rn.satfinite.e4m3x2.f32 per 16 values) + bitcast,
#       instead of `Vector.to(fp8)` on the RegTile slice (whose lowering re-packed the last word through 7 PRMT + LOP3).
#   K3  `is_lead_warp & elect_sync()` / `elect_sync()` once per work item in every warp role (the C++ `lead_warp_elect`).
#   K4  the per-lane alpha slot row base once per work item (address-only; no SASS change, ptxas re-materialises the LEA).
# Measured on this kernel (B=1 H=128 S=8192 dense, LSE on, Rubin node locked at 2376 MHz, A/B/A x3 with 50 iterations
# per slot, CUPTI kernel time, control pair 0.04 %): 3.301 -> 3.070 ms, +7.52 % (rounds +7.52 / +7.52 / +7.47), SOL
# 67.1 -> 72.2 %; sm_107a SASS INSTR 4648 -> 4632, ELECT 20 -> 15, SHF 119 -> 111, PRMT 20 -> 13, 0 spills; masks / gqa /
# output-dtype suites unchanged.
# K1 / K2 geometry (the guards below pin it):
P_VEC_BYTES = 16
P_ELEMS_PER_VEC = P_VEC_BYTES // CFG.BPE  # 16 fp8 per 16-B vector (fp32_to_fp8_pack packs exactly 16)
P_ROW_BYTES = P_D_BLOCK * CFG.BPE  # 128 B per lane row per chunk at TILE_N=128 / BPE=1 (P_TMA_ITERS=1)
P_VECS_PER_CHUNK = P_ROW_BYTES // P_VEC_BYTES  # 8 vectors per lane per chunk
if P_ELEMS_PER_VEC != 16:
    raise NotImplementedError(f"P store (K2): fp32_to_fp8_pack packs 16 values; BPE={CFG.BPE} gives {P_ELEMS_PER_VEC} per 16-B vector")
if P_ROW_BYTES % 8 or P_BLOCK_BYTES % 1024 or (pXferElems * CFG.BPE) % 1024:
    raise NotImplementedError("P store (K1): the hoisted Swizzle(3,4,3) XOR needs 1024-B-aligned slot/chunk strides and an 8-B-multiple row")
# Streaming-softmax constants.
NEG_INF_F32 = cutlass.Float32(-3.4028235e38)
RESCALE_THRESHOLD_F32 = cutlass.Float32(CFG.RESCALE_THRESHOLD)


# ----------------------------------------------------------------------------
# Named arrival-count constants — mirror C++ prefill_sdpa_d512_mxfp8.cu:1500-1520.
# Per mbarrier-patterns.md P3, ALL init(...) counts must reference named
# constants — never inline literals.
# ----------------------------------------------------------------------------
COMPUTE_LANES = CFG.SOFTMAX_WG_WARPS * 32  # 4 warps * 32 lanes = 128
SM_LANES_TOTAL = 2 * COMPUTE_LANES  # 256 — both sg0 CTAs * 128 sm threads
TWO_LANES_TOTAL = 2  # both sg1 CTAs * 1 elect-one to leader
KV_EMPTY_ARRIVERS = CFG.CGA_N  # = 1 — cga2 commit multicast counts as 1

# READ_TILE_ARRIVERS already derived in CFG (= 25 for dsv4 cga4x1).  Re-export
# for inline visibility next to the init block.
READ_TILE_ARRIVERS = CFG.READ_TILE_ARRIVERS


# ----------------------------------------------------------------------------
# Compile-time budget checks — Rubin SM107 caps (NOT 227/512 SM100 caps).
# ----------------------------------------------------------------------------
# Per-CTA SMEM budget under Rubin SM107 327 KiB oversized cap.  Each physical
# CTA runs ONE role (sg0 or sg1), so the SharedStorage union covers
# max(sg0_bytes, sg1_bytes), NOT the sum.  sg0 holds Q + K_ring + xfer
# staging; sg1 holds V_ring + O + xfer staging + LSE.  Mirrors the C++
# `union { sg0; sg1; }` in SharedStorage.
_SG0_SMEM_DATA_KIB = (
    qBufferElems * CFG.BPE  # Q (sg0)
    + CFG.STAGES_KV * kBufferElems * CFG.BPE  # K_ring (sg0)
    + CFG.XFER_STAGES * pXferBytes  # P xfer (source side staging)
    + CFG.XFER_STAGES * alphaXferBytes  # alpha xfer (source side staging)
    + statsXferBytes  # stats xfer
) / 1024
_SG1_SMEM_DATA_KIB = (
    CFG.STAGES_KV * vBufferElems * CFG.BPE  # V_ring (sg1)
    + oBufferElems * CFG.BPE_O  # O (sg1)
    + CFG.XFER_STAGES * pXferBytes  # P xfer (sink side staging)
    + CFG.XFER_STAGES * alphaXferBytes  # alpha xfer (sink side staging)
    + statsXferBytes  # stats xfer
    + CFG.TILE_M * 4  # LSE staging (sg1)
) / 1024
# RESOURCE-NOTE: SM107 oversized cap is 327 KiB; allow ~4 KiB scaffolding +
# mbar headroom.  Per-sg data budgets must each fit under 323 KiB.
assert _SG0_SMEM_DATA_KIB <= 323, f"sg0 SMEM data {_SG0_SMEM_DATA_KIB:.1f} KiB exceeds 323 KiB headroom under 327 KiB cap"
assert _SG1_SMEM_DATA_KIB <= 323, f"sg1 SMEM data {_SG1_SMEM_DATA_KIB:.1f} KiB exceeds 323 KiB headroom under 327 KiB cap"

# TMEM 576-col cap — Rubin SM107 (NOT SM100's 512).  is_exclusive=True required.
_TMEM_SG0_COLS = CFG.XFER_STAGES * CFG.TILE_N  # FP8: 4 * 128 = 512 cols for S_acc parities
_TMEM_SG1_COLS = CFG.TILE_O  # 512 cols for O
assert _TMEM_SG0_COLS <= 576, f"sg0 S_acc TMEM overflow: {_TMEM_SG0_COLS} > 576"
assert _TMEM_SG1_COLS <= 576, f"sg1 O TMEM overflow: {_TMEM_SG1_COLS} > 576"


# ----------------------------------------------------------------------------
# Bars — DSv4 role-split inventory, forked in this kernel file per the
# per-pipeline fork pattern.  Mirrors C++ prefill_sdpa_d512_mxfp8.cu:320-373.
# ----------------------------------------------------------------------------
# Barrier table (cga4x1 / CTA_MMA=2 — DSv4 role-split, SM107 baseline)
# ============================================================================
# | Name                     | Stages           | Init                       | Producer / arrive site                          | Consumer / wait site                  | Scope / bootstrap                                   |
# |--------------------------|------------------|----------------------------|-------------------------------------------------|---------------------------------------|-----------------------------------------------------|
# | mb_tma_q_full            | 1                | ONE_LANE                   | sg0 TMA-LDG : arrive_expect_tx (Q bytes)        | sg0 MMA (BMM1)                        | cga2 leader-only                                    |
# | mb_tma_q_empty           | 1                | ONE_LANE                   | sg0 MMA : arrive_mma after last-iter BMM1 commit| sg0 TMA-LDG (next-tile Q load)        | leader-multicast; pre-arm via q_empty_state=1       |
# | mb_tma_k_full[s]         | STAGES_KV (=2)   | ONE_LANE                   | sg0 TMA-LDG : arrive_expect_tx (K bytes)        | sg0 MMA (BMM1)                        | cga2 leader-only                                    |
# | mb_tma_k_empty[s]        | STAGES_KV        | KV_EMPTY_ARRIVERS (=1)     | sg0 MMA : arrive_mma after BMM1 commit          | sg0 TMA-LDG (K_ring back-pressure)    | leader-multicast; pre-arm via PipelineState(0,1)    |
# | mb_tma_v_full[s]         | STAGES_KV        | ONE_LANE                   | sg1 TMA-LDG : arrive_expect_tx (V bytes)        | sg1 MMA (BMM2)                        | cga2 leader-only                                    |
# | mb_tma_v_empty[s]        | STAGES_KV        | KV_EMPTY_ARRIVERS (=1)     | sg1 MMA : arrive_mma after BMM2 commit          | sg1 TMA-LDG (V_ring back-pressure)    | leader-multicast; pre-arm via PipelineState(0,1)    |
# | mb_bmm1_done[p]          | XFER_STAGES (=2) | ONE_LANE                   | sg0 MMA : arrive_mma after BMM1 commit          | sg0 softmax                           | local; not bootstrapped                             |
# | mb_bmm2_done[p]          | XFER_STAGES      | ONE_LANE                   | sg1 MMA : arrive_mma after BMM2 commit          | sg1 corr (epilogue gate)              | local; not bootstrapped                             |
# | mb_bmm2_ready[p*2+c]     | XFER_STAGES*2(=4)| SM_LANES_TOTAL (=256)      | sg1 corr (all-thread) : arrive_on_peer→leader   | sg1 MMA leader (per-half-N-block)     | cga2 leader-waited                                  |
# | mb_s_acc_empty[p]        | XFER_STAGES      | SM_LANES_TOTAL (=256)      | sg0 softmax (all-thread) : arrive_on_peer→leader| sg0 MMA leader (S_acc TMEM free)      | cga2 leader-waited; pre-arm via PipelineState(0,1)  |
# | mb_p_xfer_full[p]        | XFER_STAGES      | leader: CTA_MMA(=2)        | sg0 softmax bulk_copy→peer; sg1 peer→leader DSMEM| sg1 MMA leader (BMM2 P operand)       | P12; leader=2 / non-leader=1                        |
# |                          |                  | non-leader: ONE_LANE(=1)   |                                                  |                                       |                                                     |
# | mb_p_xfer_empty[p]       | XFER_STAGES      | ONE_LANE                   | sg1 MMA leader : arrive_mma multicast→sg0       | sg0 softmax (next P slot reuse)       | P13 MMA-commit multicast; pre-arm via PipelineState(0,1) |
# | mb_alpha_xfer_full[p]    | XFER_STAGES      | ONE_LANE                   | sg1 corr (local) : arrive_expect_tx (alpha)     | sg1 corr (apply alpha)                | local; not bootstrapped                             |
# | mb_alpha_xfer_empty[p]   | XFER_STAGES      | COMPUTE_LANES (=128)       | sg1 corr (all-thread) : arrive_on_peer→sg0      | sg0 softmax (next alpha slot reuse)   | local; pre-arm via PipelineState(0,1)               |
# | mb_stats_xfer_full       | 1                | ONE_LANE                   | sg1 corr (local) : arrive_expect_tx (ell+max)   | sg1 corr (final stats consume)        | local; not bootstrapped                             |
# | mb_stats_xfer_empty      | 1                | ONE_LANE                   | sg1 corr (elect) : arrive_on_peer→sg0           | sg0 softmax (next tile stats slot)    | local; pre-arm via stats_xfer_empty_phase=1         |
# | mb_tma_o_full[c]         | N_O_CHUNKS (=8)  | COMPUTE_LANES (=128)       | sg1 corr (all-thread) : arrive per chunk        | sg1 TMA-STG (per-chunk TMA)           | local; not bootstrapped                             |
# | mb_tma_o_empty           | 1                | ONE_WARP (=32)             | sg1 TMA-STG warp : arrive after STG drain       | sg1 corr (next-tile O staging reuse)  | local; pre-arm via PipelineState(0,1)               |
# | mb_empty_mainloop        | 1                | TWO_LANES_TOTAL (=2)       | sg1 corr (both CTAs, elect) : arrive_on_peer→leader| sg1 MMA leader (empty-kv branch)   | cga2 leader-waited                                  |
# | mb_tmem_dealloc          | 1                | 2*ONE_LANE (=2)            | both sgs compute (elect, after the 128-thread reader join): arrive + arrive_on_peer→partner | both sgs MMA (alloc/dealloc fence)   | local; not bootstrapped                             |
# ============================================================================
class Bars(NamedTuple):
    """DSv4 role-split mbarrier inventory (Rubin SM107 baseline)."""

    # ---- TMA Q/K/V handshakes (sg0: Q + K; sg1: V) ----------------------
    mb_tma_q_full: object  # [1]            sg0  TMA-LDG → MMA
    mb_tma_q_empty: object  # [1]            sg0  MMA → TMA-LDG (next-tile Q)
    mb_tma_k_full: object  # [STAGES_KV]    sg0  TMA-LDG → MMA
    mb_tma_k_empty: object  # [STAGES_KV]    sg0  MMA → TMA-LDG (back-pressure)
    mb_tma_v_full: object  # [STAGES_KV]    sg1  TMA-LDG → MMA
    mb_tma_v_empty: object  # [STAGES_KV]    sg1  MMA → TMA-LDG

    # ---- MMA → softmax / corr handshakes -------------------------------
    mb_bmm1_done: object  # [XFER_STAGES]      sg0 MMA → softmax
    mb_bmm2_done: object  # [XFER_STAGES]      sg1 MMA → corr (epilogue gate)
    mb_bmm2_ready: object  # [XFER_STAGES * 2]  sg1 corr → MMA (per half-N-block)
    mb_s_acc_empty: object  # [XFER_STAGES]      sg0 softmax → MMA (S_acc TMEM free)

    # ---- DSMEM xfer rings (sg0 → sg1) ----------------------------------
    mb_p_xfer_full: object  # [XFER_STAGES]   sg0 → sg1 (P12 leader=2 / non-leader=1)
    mb_p_xfer_empty: object  # [XFER_STAGES]   sg1 leader MMA → sg0 (P13 multicast)
    mb_alpha_xfer_full: object  # [XFER_STAGES]   sg0 softmax (local expect_tx) → sg1 corr
    mb_alpha_xfer_empty: object  # [XFER_STAGES]   sg1 corr (all-thread DSMEM) → sg0
    mb_stats_xfer_full: object  # [1]             sg1 corr (local expect_tx) one-shot per tile
    mb_stats_xfer_empty: object  # [1]             sg0 softmax (elect DSMEM) → sg1

    # ---- sg1 TMA-STG handshakes -----------------------------------------
    mb_tma_o_full: object  # [N_O_CHUNKS]   sg1 corr → TMA-STG (per-128B chunk)
    mb_tma_o_empty: object  # [1]            sg1 TMA-STG warp → corr

    # ---- End-of-kernel teardown -----------------------------------------
    mb_empty_mainloop: object  # [1]            sg1 corr → sg1 MMA leader (empty-kv branch)
    mb_tmem_dealloc: object  # [1]            both sgs compute → cga2 partner MMA


# ----------------------------------------------------------------------------
# KernelTmemLayout — sg-conditional carves total ≤ 576 cols on SM107.
# Mirrors C++ prefill_sdpa_d512_mxfp8.cu KernelTmemLayout (XFER_STAGES=4).
#
#   sg0: 4 × S_acc parities (4 * 128 = 512) + SF_Q (16) + SF_K (16) = 544 cols.
#   sg1: O (512) + SF_P (4) + SF_V (16)                              = 532 cols.
# Both fit under 576-col Rubin cap.
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class KernelTmemLayout:
    """SM107 TMEM carves: sg0 = S_acc parities + SF_Q + SF_K; sg1 = O + SF_P + SF_V.

    sg0 uses TMEM cols [0, XFER_STAGES * 128) for S_acc parity slots, then
        SF_Q at [512, 528), SF_K at [528, 544).
    sg1 uses TMEM cols [0, 512) for O accumulator, then SF_P at [512, 516),
        SF_V at [516, 532).
    """

    # Rubin SM107 cap; requires is_exclusive=True on tcgen05_alloc.
    TOTAL_COLS: int = 576

    # sg0 layout — per-parity S_acc slot at offset parity * S_ACC_COLS.
    S_ACC_COLS: int = 128  # = CFG.TILE_N — one parity slot
    # Per-parity offsets (formula = parity * S_ACC_COLS).
    S_ACC_PARITY0_OFF: int = 0
    S_ACC_PARITY1_OFF: int = 128

    # sg1 layout — single fixed-offset O accumulator @ cols [0, TILE_O).
    O_OFF: int = 0
    O_COLS: int = 512  # = CFG.TILE_O

    # sg0 SF tiles — placed AFTER all XFER_STAGES S_acc slots.
    SF_Q_OFF: int = 512  # XFER_STAGES * 128 = 512 at XFER_STAGES=4
    SF_K_OFF: int = 512 + 16  # SF_Q_OFF + SF_TMEM_COLS_Q (=16)
    # sg1 SF tiles — placed AFTER O accumulator.
    SF_P_OFF: int = 512  # = O_COLS
    SF_V_OFF: int = 512 + 4  # SF_P_OFF + SF_TMEM_COLS_P (=4)


LAYOUT = KernelTmemLayout()
assert CFG.XFER_STAGES * LAYOUT.S_ACC_COLS <= LAYOUT.TOTAL_COLS, f"sg0 TMEM overflow: {CFG.XFER_STAGES * LAYOUT.S_ACC_COLS} > {LAYOUT.TOTAL_COLS}"
assert LAYOUT.O_OFF + LAYOUT.O_COLS <= LAYOUT.TOTAL_COLS, f"sg1 TMEM overflow: {LAYOUT.O_OFF + LAYOUT.O_COLS} > {LAYOUT.TOTAL_COLS}"
# SF region bounds (mirror C++ d512_mxfp8.cu:327-330 static_asserts).
assert LAYOUT.SF_K_OFF + SF_TMEM_COLS_K <= LAYOUT.TOTAL_COLS, f"sg0 SF TMEM overflow: {LAYOUT.SF_K_OFF + SF_TMEM_COLS_K} > {LAYOUT.TOTAL_COLS}"
assert LAYOUT.SF_V_OFF + SF_TMEM_COLS_V <= LAYOUT.TOTAL_COLS, f"sg1 SF TMEM overflow: {LAYOUT.SF_V_OFF + SF_TMEM_COLS_V} > {LAYOUT.TOTAL_COLS}"


# ----------------------------------------------------------------------------
# Bars factory — dsv4 role-split mbarrier inventory typed with MBarrier
# wrapper.  Producer / scope tags + init counts derived from the barrier
# table comment above + the explicit init logic below.  Note: mb_p_xfer_full
# uses a RUNTIME-conditional init count (leader = CTA_MMA, non-leader = 1),
# so the static init_count here is a placeholder — the kernel passes an
# explicit override_count to .init() per CTA.
# ----------------------------------------------------------------------------
def _make_dsv4_bars(CFG, N_O_CHUNKS: int):
    def _alloc(n):
        return cutlass.Array(cutlass.Int64, n, alignment=16, space=cutlass.AddressSpace.smem)

    return Bars(
        # TMA Q/K/V
        mb_tma_q_full=MBarrier(_alloc(1), stages=1, init_count=CFG.ONE_LANE, producer=Producer.TMA_LOAD),
        mb_tma_q_empty=MBarrier(_alloc(1), stages=1, init_count=CFG.ONE_LANE, producer=Producer.MMA_COMMIT),
        mb_tma_k_full=MBarrier(_alloc(CFG.STAGES_KV), stages=CFG.STAGES_KV, init_count=CFG.ONE_LANE, producer=Producer.TMA_LOAD),
        mb_tma_k_empty=MBarrier(_alloc(CFG.STAGES_KV), stages=CFG.STAGES_KV, init_count=KV_EMPTY_ARRIVERS, producer=Producer.MMA_COMMIT),
        mb_tma_v_full=MBarrier(_alloc(CFG.STAGES_KV), stages=CFG.STAGES_KV, init_count=CFG.ONE_LANE, producer=Producer.TMA_LOAD),
        mb_tma_v_empty=MBarrier(_alloc(CFG.STAGES_KV), stages=CFG.STAGES_KV, init_count=KV_EMPTY_ARRIVERS, producer=Producer.MMA_COMMIT),
        # MMA → softmax / corr
        mb_bmm1_done=MBarrier(_alloc(CFG.XFER_STAGES), stages=CFG.XFER_STAGES, init_count=CFG.ONE_LANE, producer=Producer.MMA_COMMIT),
        mb_bmm2_done=MBarrier(_alloc(CFG.XFER_STAGES), stages=CFG.XFER_STAGES, init_count=CFG.ONE_LANE, producer=Producer.MMA_COMMIT),
        mb_bmm2_ready=MBarrier(
            _alloc(CFG.XFER_STAGES * CFG.N_BMM2_CHUNKS),
            stages=CFG.XFER_STAGES * CFG.N_BMM2_CHUNKS,
            init_count=SM_LANES_TOTAL,
            producer=Producer.LEADER,
            scope=Scope.LEADER,
        ),
        mb_s_acc_empty=MBarrier(_alloc(CFG.XFER_STAGES), stages=CFG.XFER_STAGES, init_count=SM_LANES_TOTAL, producer=Producer.LEADER, scope=Scope.LEADER),
        # DSMEM xfer rings — mb_p_xfer_full has RUNTIME init count (P12):
        # leader = CTA_MMA arrives (own + DSMEM forwarder); non-leader = 1.
        # Static init_count here is CFG.CTA_MMA (the leader value); the
        # kernel's init loop passes override_count=p_full_init for each stage.
        mb_p_xfer_full=MBarrier(_alloc(CFG.XFER_STAGES), stages=CFG.XFER_STAGES, init_count=CFG.CTA_MMA, producer=Producer.TMA_LOAD),
        mb_p_xfer_empty=MBarrier(_alloc(CFG.XFER_STAGES), stages=CFG.XFER_STAGES, init_count=CFG.ONE_LANE, producer=Producer.MMA_COMMIT),
        mb_alpha_xfer_full=MBarrier(_alloc(CFG.XFER_STAGES), stages=CFG.XFER_STAGES, init_count=CFG.ONE_LANE, producer=Producer.TMA_LOAD),
        mb_alpha_xfer_empty=MBarrier(_alloc(CFG.XFER_STAGES), stages=CFG.XFER_STAGES, init_count=COMPUTE_LANES, producer=Producer.THREAD),
        mb_stats_xfer_full=MBarrier(_alloc(1), stages=1, init_count=CFG.ONE_LANE, producer=Producer.TMA_LOAD),
        mb_stats_xfer_empty=MBarrier(_alloc(1), stages=1, init_count=CFG.ONE_LANE, producer=Producer.THREAD),
        # sg1 TMA-STG
        mb_tma_o_full=MBarrier(_alloc(N_O_CHUNKS), stages=N_O_CHUNKS, init_count=COMPUTE_LANES, producer=Producer.THREAD),
        mb_tma_o_empty=MBarrier(_alloc(1), stages=1, init_count=CFG.ONE_WARP, producer=Producer.THREAD),
        # Teardown
        mb_empty_mainloop=MBarrier(_alloc(1), stages=1, init_count=TWO_LANES_TOTAL, producer=Producer.LEADER, scope=Scope.LEADER),
        # Rule S16: one local and one peer credit, each posted by an elected lane after its CTA's 128-thread reader join
        # (see the end of _compute_warp_group).
        mb_tmem_dealloc=MBarrier(_alloc(1), stages=1, init_count=2 * CFG.ONE_LANE, producer=Producer.THREAD),
    )


# ----------------------------------------------------------------------------
# SMEM swizzle / layout enums.
# ----------------------------------------------------------------------------
_SWZ_ENUM = {128: 2, 64: 4, 32: 6}
SMEM_LAYOUT_Q = _SWZ_ENUM[CFG.Q_SWZ_BYTES]
SMEM_LAYOUT_K = _SWZ_ENUM[CFG.K_SWZ_BYTES]
SMEM_LAYOUT_V = _SWZ_ENUM[CFG.V_SWZ_BYTES]
SMEM_LAYOUT_O = _SWZ_ENUM[CFG.O_SWZ_BYTES]
SMEM_LAYOUT_QKO = SMEM_LAYOUT_Q
# P xfer SMEM layout matches Q swizzle (cf. C++ prefill_sdpa_d512_mxfp8.cu:75).
SMEM_LAYOUT_P = SMEM_LAYOUT_Q

# SF SmemDesc — no swizzle, leading=16, stride=128 (utccp_32x128b_warpx4).
SMEM_LAYOUT_SF = 0
SF_LEADING_BYTE_OFFSET = 16
SF_STRIDE_BYTE_OFFSET = 128

_O_SWZ_B = {128: 3, 64: 2, 32: 1}[CFG.O_SWZ_BYTES]
_O_SMEM_SWIZZLE = cutlass.Swizzle(_O_SWZ_B, 4, 3)

LEADING_BYTE_OFFSET_QK = 0
STRIDE_BYTE_OFFSET_QK = 8 * CFG.Q_SWZ_BYTES

_CORE_MATRIX_ROWS = 8
_V_PC_COLS = CFG.TILE_O // CFG.CTA_MMA
LEADING_BYTE_OFFSET_PV = 0 if (_V_PC_COLS // _CORE_MATRIX_ROWS) <= 8 else CFG.TILE_N * CFG.V_SWZ_BYTES
STRIDE_BYTE_OFFSET_PV = 8 * CFG.V_SWZ_BYTES

# BMM2 manual k-step iters.
NUM_KPHASES_PV = CFG.TILE_N // CFG.TILE_K_HW_BMM2


# ----------------------------------------------------------------------------
# Helpers bound to CFG (scheduler topology + mask plumbing — unchanged from
# the sm107 classic kernels; role-split doesn't change tile decoding).
# ----------------------------------------------------------------------------
_sdpa_h = make_sdpa_helpers(CFG)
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
# Supported at cga4x1 (the per-batch O descriptor's seq extent OOB-clips the
# 256-row store box).  seq_kv_lens overloaded as the THD metadata buffer (int32
# len 3B+2): [0..B-1]=seq_kv_lens [B..2B]=cu_q(B+1) [2B+1..3B+1]=cu_k(B+1).
# MXFP8-only: _thd_sf_tile_bases returns the per-sequence SF-tile prefix bases
# (cu_sf_q_base / cu_sf_k_base) for the packed scale-factor layout.
from cudnn.sdpa.fwd.kernels.thd_helpers import build_thd_meta_o_descs_kernel as _build_thd_meta_o_descs_kernel, TENSOR_MAP_QWORDS

_TENSOR_MAP_QWORDS = TENSOR_MAP_QWORDS
_dispatch_decode_initial = _sdpa_h.dispatch_decode_initial
_dispatch_decode_payload = _sdpa_h.dispatch_decode_payload
_thd_tma_offsets = _sdpa_h.thd_tma_offsets
_thd_sf_tile_bases = _sdpa_h.thd_sf_tile_bases


# ============================================================================
# Kernel entry.
# ============================================================================
@cute.kernel
def _kernel(
    tma_q_desc: cutlass.GridConstant[tmap.TensorMap],
    tma_k_desc: cutlass.GridConstant[tmap.TensorMap],
    tma_v_desc: cutlass.GridConstant[tmap.TensorMap],
    tma_o_desc: cutlass.GridConstant[tmap.TensorMap],
    tma_q_sf_desc: cutlass.GridConstant[tmap.TensorMap],
    tma_k_sf_desc: cutlass.GridConstant[tmap.TensorMap],
    tma_v_sf_desc: cutlass.GridConstant[tmap.TensorMap],
    lse_tensor: Optional[cute.Tensor],
    # FROST's MXFP8 ABI puts amax_o RIGHT AFTER lse (position 9); _host and the
    # compute warp group already spoke it, only this signature was missed.
    amax_o_tensor: cute.Tensor,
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
    seq_q_lens_addr: cutlass.Int64 = 0,
) -> None:

    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    tidx, _, _ = cute.arch.thread_idx()

    bidx = cute.arch.block_idx()[0]
    bidy = cute.arch.block_idx()[1]
    bidz = cute.arch.block_idx()[2]

    # ------------------------------------------------------------------
    # SMEM allocations — natural Q / K / V / O order, NO Q∪K_ring or
    # O∪V_ring alias (Rubin SM107 cap fits everything; aliases are
    # SM100-only).  Mirror C++ SharedStorage at prefill_sdpa_d512_mxfp8.cu:148.
    # ------------------------------------------------------------------
    # RESOURCE-NOTE: each physical CTA runs ONE role (sg0 OR sg1), so the
    # Q (sg0) ∪ O (sg1) and K_ring (sg0) ∪ V_ring (sg1) regions alias at
    # the same SMEM offset.  Mirrors C++ `union QOAlias`/`union KVAlias` at
    # prefill_sdpa_d512_mxfp8.cu:149-161 — without these unions the per-CTA
    # SMEM budget doubles (~580 KiB) and busts the 327 KiB Rubin cap.
    # Q∪O alias byte-sized to max(Q@BPE, O@BPE_O) — STORAGE_DTYPE is FP8 (1 B)
    # so element count == byte count; BF16/FP16 O (BPE_O=2, DTYPE_O override)
    # needs 2× the bytes and would otherwise overflow a qBufferElems-only
    # allocation (the dense-fp8-out path happened to fit, hiding the bug).
    # Mirrors d256_mxfp8.py:355-362.
    _QO_ELEMS = max(qBufferElems * CFG.BPE, oBufferElems * CFG.BPE_O)
    _KV_ELEMS = CFG.STAGES_KV * kBufferElems if kBufferElems >= vBufferElems else CFG.STAGES_KV * vBufferElems
    sQO_raw = cutlass.Array(STORAGE_DTYPE, _QO_ELEMS, alignment=1024, space=cutlass.AddressSpace.smem)
    sKV_raw = cutlass.Array(STORAGE_DTYPE, _KV_ELEMS, alignment=1024, space=cutlass.AddressSpace.smem)
    # sQ / sK / sV alias into sQO_raw / sKV_raw respectively.
    sQ_raw = sQO_raw  # sg0 view (FP8, STORAGE_DTYPE)
    sK_raw = sKV_raw  # sg0 view
    sV_raw = sKV_raw  # sg1 view
    # sO: OUT_STORAGE_DTYPE (FP8/BF16/FP16) view of the Q∪O backing so the
    # epilogue store offsets advance in BPE_O units (no-op recast for FP8 out).
    sO_raw = cutlass.Array(sQO_raw.data_ptr(), shape=oBufferElems, dtype=OUT_STORAGE_DTYPE)

    # P xfer (sg0 → sg1) SMEM — XFER_STAGES rings, kept resident.
    sP_xfer_raw = cutlass.Array(P_STORAGE_DTYPE, CFG.XFER_STAGES * pXferElems, alignment=128, space=cutlass.AddressSpace.smem)
    # alpha xfer (sg0 → sg1) SMEM.
    sAlpha_xfer_raw = cutlass.Array(cutlass.Float32, CFG.XFER_STAGES * CFG.TILE_M, alignment=128, space=cutlass.AddressSpace.smem)
    # stats xfer (sg0 → sg1) SMEM — 1-shot per tile, holds ell + max (2 * TILE_M floats).
    sStats_xfer_raw = cutlass.Array(cutlass.Float32, 2 * CFG.TILE_M, alignment=128, space=cutlass.AddressSpace.smem)
    # LSE staging on sg1 (sub-tile write-back from corr; cf. C++ line 198).
    sLSE_raw = cutlass.Array(cutlass.Float32, CFG.TILE_M, alignment=128, space=cutlass.AddressSpace.smem)

    # ---- MXFP8 SF SMEM buffers (Int8, alignment=1024) ----
    # Both sub-groups declare both sets to keep SharedStorage uniform across
    # CTAs (per-CTA unused slots are dead SMEM, ~6 KiB extra) — mirrors C++
    # d512_mxfp8.cu:222-229 comment.  Aliasing SF Q/K with SF V/P would save
    # the bytes but add a sg-conditional union and break TMA byte routing.
    sQ_SF_raw = cutlass.Array(cutlass.Int8, SF_SMEM_SIZE_Q, alignment=1024, space=cutlass.AddressSpace.smem)
    sK_SF_raw = cutlass.Array(cutlass.Int8, CFG.STAGES_KV * SF_SMEM_SIZE_K, alignment=1024, space=cutlass.AddressSpace.smem)
    sP_SF_raw = cutlass.Array(cutlass.Int8, SF_SMEM_SIZE_P, alignment=1024, space=cutlass.AddressSpace.smem)
    sV_SF_raw = cutlass.Array(cutlass.Int8, CFG.STAGES_KV * SF_SMEM_SIZE_V, alignment=1024, space=cutlass.AddressSpace.smem)

    # Typed SmemTile handles.  EVERY tile takes the module-level DESC_VERSION
    # (= 1 here) -- see its declaration for why that is one constant and not a
    # per-tile literal.  The short version: Rubin raises the per-CTA SMEM cap
    # to 327 KiB, so a buffer can land past the 256 KiB a version-0 tcgen05
    # descriptor can address (14-bit start_address), and the tiles that cross
    # the line are not the ones you would guess.
    sQ = SmemTile(
        base=sQ_raw,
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

    # ---- SF SmemTile handles (no swizzle; utccp_32x128b_warpx4 stride) ----
    # Matches d256_mxfp8.py:348-367.  leading=16, stride=128, layout=0.
    #
    # desc_version=1 is MANDATORY here, not decoration.  These four are the LAST
    # buffers allocated, so at d512 they start ABOVE 256 KiB (measured: sQ_SF at
    # ~292 KiB behind Q u O 128 + K/V ring 96 + P xfer 64 + stats), past what a
    # version-0 tcgen05 SMEM descriptor's 14-bit start_address can address.  A
    # version-0 SF descriptor wraps to the bottom of SMEM, so the UTCCP copies Q
    # DATA bytes into the SF TMEM columns and the block-scale BMM1 multiplies by
    # garbage E8M0 exponents -- S_acc comes back +/-inf, LSE=+inf, O=NaN, at
    # every shape.  The comment above only covered the MMA-operand tiles; these
    # were added below it and missed.  See rules/mma-tma-matrix.md S6.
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

    # ------------------------------------------------------------------
    # Bars allocation — per the barrier table above.
    # ------------------------------------------------------------------
    bars = _make_dsv4_bars(CFG, N_O_CHUNKS)

    tmem_ptr_i32 = cutlass.Array(cutlass.Int32, 1, alignment=16, space=cutlass.AddressSpace.smem)

    # tile_id_smem stride 8 Int32/stage (32 B per stage; 16 B payload + 16 B padding).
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

    # ------------------------------------------------------------------
    # cga2 / role-split identity — hoisted ABOVE init because mb_p_xfer_full
    # init count is leader-vs-non-leader runtime-conditional (P12 — leader
    # sees CTA_MMA arrives, non-leader sees 1).
    # ------------------------------------------------------------------
    cta_id_x = cute.arch.block_idx_in_cluster() if cutlass.const_expr(CFG.CTA_MMA == 2) else cutlass.Int32(0)
    cta_in_pair = (cta_id_x & cutlass.Int32(1)) if cutlass.const_expr(CFG.CTA_MMA == 2) else cutlass.Int32(0)
    leader_cta_id = (cta_id_x & cutlass.Int32(~1 & 0xFFFFFFFF)) if cutlass.const_expr(CFG.CTA_MMA == 2) else cutlass.Int32(0)
    mcast_mask = (cutlass.Int32(3) << leader_cta_id) if cutlass.const_expr(CFG.CTA_MMA == 2) else cutlass.Int32(0)
    # sg0_mcast_mask = 0x3 — both sg0 CTAs (used by sg1 leader's P13 multicast on mb_p_xfer_empty).
    sg0_mcast_mask = cutlass.Int32(0x3)
    # TMA-load self-bit mask: per cga2-mma.md and a reference fp16 GEMM sample, each
    # peer's `cta_group::2` TMA targets ITS OWN cluster bit (= cta_id_x);
    # cga2 routing strips bit-24 so bytes land on the cga2 pair leader's
    # mbar.  Use cluster-rank (cta_id_x), NOT pair-rank (cta_in_pair) — for
    # cga2 (CGA_M=CTA_MMA=2) these coincide, but for cga4×1 (dsv4) the sg1
    # pair has cta_in_pair ∈ {0,1} while cta_id_x ∈ {2,3}, and using
    # cta_in_pair would target CTAs 0,1 (sg0) instead of CTAs 2,3 (sg1).
    tma_mcast_mask = (cutlass.Int16(1) << cta_id_x.to(cutlass.Int16)) if cutlass.const_expr(CFG.CTA_MMA == 2) else cutlass.Int16(0)
    # SF K/V multicast mask — full within the issuing CTA's sg pair so both
    # peers accumulate the complete (split-loaded) SF tile.  `3 << leader_cta_id`
    # = 0x3 for sg0 (CTAs 0,1) and 0xC for sg1 (CTAs 2,3) — the data-loading sg.
    sf_mcast_mask = (cutlass.Int16(3) << leader_cta_id.to(cutlass.Int16)) if cutlass.const_expr(CFG.CTA_MMA == 2) else cutlass.Int16(0)
    is_leader = cta_in_pair == cutlass.Int32(0)

    # Sub-group identity (sg0 = CTAs 0, 1; sg1 = CTAs 2, 3).
    sg_id = cta_id_x // cutlass.Int32(CFG.CTA_MMA)
    is_sg0 = sg_id == cutlass.Int32(0)
    is_sg1 = sg_id == cutlass.Int32(1)
    # Cross-sg peer = this CTA XOR CTA_MMA (CTAs 0↔2, 1↔3).
    cross_sg_peer = cta_id_x ^ cutlass.Int32(CFG.CTA_MMA)

    is_cga_first_cta = cta_id_x == cutlass.Int32(0)

    # ------------------------------------------------------------------
    # Mbar init — Phase 1 of cluster init (P4).  No Phase-2 bootstrap arrives:
    # every consumer that would need one is pre-armed via PipelineState(0, 1)
    # or per-warp `phase = 1` initial values.  MmaProducer<> typing forbids
    # plain arrive() anyway.
    #
    # Per-CTA leader / non-leader split for mb_p_xfer_full follows P12:
    # leader = CTA_MMA arrives (own + (CTA_MMA-1) DSMEM forwarder); non-leader = 1.
    # ------------------------------------------------------------------
    if warp_idx == 0:
        if nvvm.elect_sync():
            # ---- TMA Q/K/V handshakes ----
            bars.mb_tma_q_full.init()
            bars.mb_tma_q_empty.init()
            for ks in cutlass.range_constexpr(CFG.STAGES_KV):
                bars.mb_tma_k_full[ks].init()
                bars.mb_tma_k_empty[ks].init()
                bars.mb_tma_v_full[ks].init()
                bars.mb_tma_v_empty[ks].init()

            # ---- MMA → softmax / corr handshakes ----
            for p in cutlass.range_constexpr(CFG.XFER_STAGES):
                bars.mb_bmm1_done[p].init()
                bars.mb_bmm2_done[p].init()
                bars.mb_s_acc_empty[p].init()
                for c in cutlass.range_constexpr(CFG.N_BMM2_CHUNKS):
                    bars.mb_bmm2_ready[p * CFG.N_BMM2_CHUNKS + c].init()

                # ---- DSMEM xfer rings (sg0 → sg1) ----
                # P12: leader = CTA_MMA arrives; non-leader = 1.  Runtime-
                # conditional init count passed via override_count=.
                p_full_init = cutlass.Int32(
                    arith.select(
                        is_leader.ir_value(),
                        cutlass.Int32(CFG.CTA_MMA).ir_value(),
                        cutlass.Int32(CFG.ONE_LANE).ir_value(),
                    )
                )
                bars.mb_p_xfer_full[p].init(override_count=p_full_init)
                bars.mb_p_xfer_empty[p].init()
                bars.mb_alpha_xfer_full[p].init()
                bars.mb_alpha_xfer_empty[p].init()

            # ---- one-shot stats ring ----
            bars.mb_stats_xfer_full.init()
            bars.mb_stats_xfer_empty.init()

            # ---- sg1 TMA-STG handshakes ----
            for c in cutlass.range_constexpr(N_O_CHUNKS):
                bars.mb_tma_o_full[c].init()
            bars.mb_tma_o_empty.init()

            # ---- end-of-kernel teardown ----
            bars.mb_empty_mainloop.init()
            bars.mb_tmem_dealloc.init()

            # ---- scheduler ring (NOT in Bars; still raw nvvm.mbarrier_init) ----
            for s in range(CFG.SCHEDULER_STAGES):
                nvvm.mbarrier_init(sched.mb_scheduler.subview(s), CFG.ONE_LANE)
                nvvm.mbarrier_init(sched.mb_read_tile_id.subview(s), READ_TILE_ARRIVERS)

    # ---- SF_P SMEM fill with 0x7F (E8M0 1.0) — MUST precede cga_arrive/cga_wait
    # so both cga2 peers see filled SMEM before any cta_group::2 MMA.  All
    # threads (both sg0 + sg1 CTAs) participate — sg0's SF_P SMEM is unused but
    # filling it is harmless and keeps the SharedStorage layout uniform.
    _SF_P_ITERS = (SF_SMEM_SIZE_P + CFG.THREADS_PER_CTA - 1) // CFG.THREADS_PER_CTA
    for _i in cutlass.range_constexpr(_SF_P_ITERS):
        _off = tidx + cutlass.Int32(_i * CFG.THREADS_PER_CTA)
        if _off < cutlass.Int32(SF_SMEM_SIZE_P):
            sP_SF_raw.subview(_off).store(cutlass.Int8(SF_CONST_VALUE))

    # The fill above is a generic-proxy SMEM store that tcgen05.cp (async proxy)
    # reads; fence_mbarrier_init orders mbarrier init and barrier_cta_sync is a
    # CTA barrier -- neither publishes the stores to the async proxy
    # (frost-tile-dsl.md S1).  Without it a first launch can copy a
    # partially-visible scale-factor tile and pass on the second.
    nvvm.fence_proxy("async.shared", space="cta")
    nvvm.fence_mbarrier_init()
    nvvm.barrier_cta_sync()

    # P4 cluster fence (cga2-aware) — required because Phase 2 of the kernel
    # body issues cross-CTA arrive_on_peer BEFORE the receiving CTA has
    # necessarily flushed its mbar init through the cluster.  relaxed=True
    # (per project memory: dsv3 cga2 47%→92% SOL).
    if cutlass.const_expr(CFG.CTA_MMA == 2):
        cga_arrive()
        cga_wait()

    # ------------------------------------------------------------------
    # Per-warp role dispatch.  Role-split topology:
    #   compute wg (warps 0..3): sg-conditional softmax (sg0) OR corr (sg1).
    #   MMA       (warp 4): sg-conditional BMM1 (sg0) OR BMM2 (sg1);
    #                       non-leader CTAs run quiet (sg0) or forwarder (sg1).
    #   TMA-LDG   (warp 5): sg-conditional Q+K (sg0) OR V (sg1).
    #   TMA-STG   (warp 6): sg1 only — O + LSE.  sg0 does not enter the scheduler loop.
    #   Scheduler (warp 7): try_cancel; both sgs.
    # ------------------------------------------------------------------
    # Service roles form one warpgroup and must release at one common
    # instruction before branching into MMA, load, store and scheduler.
    if warp_idx >= CFG.MMA_WARP_ID:
        nvvm.setmaxregister(CFG.OTHER_REGS, nvvm.SetMaxRegisterAction.DECREASE)

    if warp_idx >= cutlass.Int32(CFG.SOFTMAX_WG0_BASE) and warp_idx < cutlass.Int32(CFG.SOFTMAX_WG0_BASE + CFG.SOFTMAX_WG_WARPS):
        nvvm.setmaxregister(CFG.SOFTMAX_REGS, nvvm.SetMaxRegisterAction.INCREASE)
        _compute_warp_group(
            is_sg0=is_sg0,
            is_sg1=is_sg1,
            seqlen_q=seqlen_q,
            seqlen_kv=seqlen_kv,
            scale_log2=scale_softmax_log2,
            tmem_ptr_i32=tmem_ptr_i32,
            sQ=sQ,
            sO=sO,
            sP_xfer_raw=sP_xfer_raw,
            sAlpha_xfer_raw=sAlpha_xfer_raw,
            sStats_xfer_raw=sStats_xfer_raw,
            sLSE_raw=sLSE_raw,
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
            cross_sg_peer=cross_sg_peer,
        )

    elif warp_idx == cutlass.Int32(CFG.MMA_WARP_ID):
        # cga2 non-leader paths fork — sg0 non-leader is quiet, sg1 non-leader
        # forwards mb_p_xfer_full to leader (P12) in a persistent loop.
        if is_leader:
            _mma_warp_group(
                is_sg0=is_sg0,
                is_sg1=is_sg1,
                seqlen_q=seqlen_q,
                seqlen_kv=seqlen_kv,
                sQ=sQ,
                sK=sK,
                sV=sV,
                sQ_SF=sQ_SF,
                sK_SF=sK_SF,
                sP_SF=sP_SF,
                sV_SF=sV_SF,
                sP_xfer_raw=sP_xfer_raw,
                tmem_ptr_i32=tmem_ptr_i32,
                bars=bars,
                sched=sched,
                seq_kv_lens_tensor=seq_kv_lens_tensor,
                seq_q_lens_addr=seq_q_lens_addr,
                n_q_supers=n_q_supers,
                n_qh=n_qh,
                n_batch=n_batch,
                mcast_mask=mcast_mask,
                sg0_mcast_mask=sg0_mcast_mask,
                cta_in_pair=cta_in_pair,
            )
        else:
            _mma_warp_non_leader(
                is_sg0=is_sg0,
                is_sg1=is_sg1,
                seqlen_q=seqlen_q,
                seqlen_kv=seqlen_kv,
                tmem_ptr_i32=tmem_ptr_i32,
                bars=bars,
                sched=sched,
                seq_kv_lens_tensor=seq_kv_lens_tensor,
                seq_q_lens_addr=seq_q_lens_addr,
                n_q_supers=n_q_supers,
                n_qh=n_qh,
                n_batch=n_batch,
                cta_in_pair=cta_in_pair,
                leader_cta_id=leader_cta_id,
            )

    elif warp_idx == cutlass.Int32(CFG.TMALDG_WARP_ID):
        nvvm.prefetch_tensormap(tma_q_desc.get_ptr())
        nvvm.prefetch_tensormap(tma_k_desc.get_ptr())
        nvvm.prefetch_tensormap(tma_v_desc.get_ptr())
        nvvm.prefetch_tensormap(tma_q_sf_desc.get_ptr())
        nvvm.prefetch_tensormap(tma_k_sf_desc.get_ptr())
        nvvm.prefetch_tensormap(tma_v_sf_desc.get_ptr())
        _tmaldg_warp_group(
            is_sg0=is_sg0,
            is_sg1=is_sg1,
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
        )

    elif warp_idx == cutlass.Int32(CFG.TMASTG_WARP_ID):
        _tmastg_warp_group(
            is_sg1=is_sg1,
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
        scheduler_warp_loop(sched, CFG.SCHEDULER_STAGES, is_cga_first_cta, CGA_SIZE)


_kernel.set_name_prefix("cudnn")
_kernel.set_name_prefix(f"cudnn_{_implementation_contract.NAME}")


# ============================================================================
# sg0 softmax-iter helper — per-iter body for the 3-segment kv loop
# (LEFT-masked / unmasked center / RIGHT-masked).  Mirrors canonical
# `_softmax_kv_body` (prefill_sdpa_f16.py:923) and C++
# `softmax_kv_body<ApplyMask>` (prefill_sdpa_d512_mxfp8.cu:432).
#
# apply_mask=False uses fused HW row-max (tcgen05.ld.red.f32.max);
# apply_mask=True uses tcgen05.ld + apply_mask_chunk + software row-max
# (HW max can't observe -inf written by the mask after the load).
#
# Top-level @cute.jit so the dynamic call-graph contains no closure-capture
# violations (the pre-upstream DSL forbids closures under dynamic control flow).  All
# kernel-local vars are passed as explicit args; constants come from
# module-level (NEG_INF_F32, RESCALE_THRESHOLD_F32, P_*, SOFTMAX_*, etc.).
# ============================================================================
# This kernel uses common CLC for both dense and THD work.
from cudnn.frost.tile_dsl.scheduler import read_tile_id_arrive_on_leader as read_tile_id_arrive

# The causal-window specialization uses the leader-only lane branch.
PREDICATED_CREDIT_ARRIVE: bool = CFG.MASK_FLAGS != (MASK_CAUSAL | MASK_SWA)


@cute.jit
def _sg0_softmax_kv_iter(
    apply_mask: cutlass.Constexpr[bool],
    has_lse: cutlass.Constexpr[bool],
    kv_loop,
    # State (threaded, returned updated):
    sg0_xfer_state,
    bmm1_done_state,
    total_max,
    total_sum_vec,
    # TMEM / SMEM bases:
    tmem_base_addr,
    bars,
    sP_xfer_raw,
    sAlpha_xfer_raw,
    # Per-tile / per-lane:
    q_abs,
    eff_seqlen_kv,
    seqlen_q,
    scale_log2,
    tid_in_wg,
    is_lead_warp,
    leader_cta_id,
    cross_sg_peer,
    # Per-work-item hoists (K1 / K3 / K4 of the module-level note), computed ONCE per work item by the caller:
    ship_pred,  # K3: is_lead_warp & elect_sync()
    alpha_row_base,  # K4: sAlpha_xfer_raw.subview(tid_in_wg)
    p_row_offs,  # K1: tuple of P_VECS_PER_CHUNK swizzled byte offsets of this lane's 16-B vectors inside a P chunk
):
    cur_parity_S = sg0_xfer_state.idx
    cur_phase_S = sg0_xfer_state.phase
    bars.mb_alpha_xfer_empty[cur_parity_S].wait(cur_phase_S, spin=SPIN_RING_WAITS)
    bars.mb_p_xfer_empty[cur_parity_S].wait(cur_phase_S, spin=SPIN_RING_WAITS)
    bars.mb_bmm1_done[bmm1_done_state.idx].wait(bmm1_done_state.phase, spin=SPIN_RING_WAITS)
    sg0_xfer_state = advance(sg0_xfer_state, CFG.XFER_STAGES)
    bmm1_done_state = advance(bmm1_done_state, CFG.XFER_STAGES)

    s_addr_base = tmem_base_addr + cur_parity_S * cutlass.Int32(LAYOUT.S_ACC_COLS)

    if cutlass.const_expr(apply_mask):
        kv_col_base = kv_loop * cutlass.Int32(CFG.TILE_N)
        raw_chunks = [
            nvvm.tcgen05_ld(
                "32x32b",
                nvvm.make_tmem_ptr(s_addr_base + cutlass.Int32(c * SOFTMAX_CHUNK), cutlass.Float32),
                num=SOFTMAX_CHUNK,
            )
            for c in range(SOFTMAX_N_CHUNKS_LOAD)
        ]
        # Pin the loads AHEAD of this iteration's `mb_s_acc_empty` arrive.  `tcgen05.ld` is asynchronous and
        # the arrive (below) has no data dependency on the loaded registers, so without this wait ptxas is free to
        # schedule the arrive between the two chunk loads -- and it did, once the mask code got shorter (the bit-word
        # mask form): the parked MMA then overwrites the S parity slot under the still-pending second read, which shows
        # as a two-launch delta on O.  The dense arm is ordered by its fused inline-asm `tcgen05.ld.red`; the
        # d128 / d192 / d256 kernels by their P `tcgen05.st` + `wait(STORE)` data dependency.  One instruction.
        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
        # Bottom-right causal: runtime SKV-SQ diagonal offset (folds out when
        # CFG.BOTTOM_RIGHT is 0 — top-left masking is unchanged).
        causal_diag = eff_seqlen_kv - seqlen_q if cutlass.const_expr(CFG.BOTTOM_RIGHT) else None
        chunks_S = [
            apply_mask_chunk(
                raw_chunks[c],
                q_abs,
                kv_col_base + cutlass.Int32(c * SOFTMAX_CHUNK),
                eff_seqlen_kv,
                CFG.WINDOW_LEFT,
                CFG.MASK_FLAGS,
                N=SOFTMAX_CHUNK,
                bottom_right=CFG.BOTTOM_RIGHT,
                causal_diag=causal_diag,
                window_right=CFG.WINDOW_RIGHT,
            )
            for c in range(SOFTMAX_N_CHUNKS_LOAD)
        ]
        chunks_max = [row_max_reduction(chunks_S[c]) for c in range(SOFTMAX_N_CHUNKS_LOAD)]
        reg_S_vec = vec_concat(chunks_S)
        current_max_raw = chunks_max[0]
        for m in chunks_max[1:]:
            current_max_raw = cute.math.max(current_max_raw, m)
        reg_S_tile = RegTile(reg_S_vec, size=CFG.TILE_N)
    else:
        reg_S_tile, current_max_raw = tmem_load_max_reduction_tile(
            s_addr_base,
            num_elems=CFG.TILE_N,
        )
    # current_max_raw is the tile's RAW row max -- exactly NEG_INF_F32 (the finite mask sentinel) iff every column of this
    # tile is masked; running_max_step_finite_sentinel keys its dead-tile select on it.
    if cutlass.const_expr(SCALE_PREFOLDED):
        # Raw-domain max (Q carries attn_scale * log2(e)).
        current_max = current_max_raw
    else:
        # The scaled max of a fully-masked tile is clamped to the finite sentinel (== NEG_INF_F32): at |attn_scale * log2 e| >= 1
        # the product overflows to -inf.  The dead-tile select below keys on current_max_raw, not on this value; the clamp
        # predates it and is kept as is, so the dense (MASK_NONE) cubin stays byte-identical.
        current_max = cute.math.max(current_max_raw * scale_log2, NEG_INF_F32)

    # Online softmax with the RESCALE_THRESHOLD skip: the running max, alpha and the exp2 shift of this tile.  A tile that
    # is fully masked AHEAD of the row's first live key is selected out of the state (total_max stays NEG_INF_F32, alpha = 1,
    # shift 0 -> P = 0 on every column): the finite mask sentinel never becomes the running max (scaled by scale_log2 > 1
    # it overflowed to -inf and the shift read -inf - (-inf) = NaN into P; below that and under the pre-folded scale every masked
    # column published P = 1, mass that only alpha = 0 at the next live tile wiped -- a multiply by zero).  Folded out
    # of the MASK_NONE build; a row with no live key at all still ends its loop at (NEG_INF_F32, 0) and is published by the
    # epilogue's _row_empty select.
    total_max, alpha, new_total_max = running_max_step_finite_sentinel(
        current_max_raw, current_max, total_max, NEG_INF_F32, RESCALE_THRESHOLD_F32, masked=CFG.MASK_FLAGS != MASK_NONE
    )
    new_total_max = _p_cast_offset(new_total_max)

    # ---- Write P[tid, :] to SMEM xfer ring slot[parity] (K1 swizzle hoist + K2 fp8 pack) ----
    # K1: the Swizzle(3,4,3) XOR term of every 16-B vector of this lane's P row is LOOP-INVARIANT: the swizzle XORs bits
    # [7,10) of the byte address into bits [4,7), and for address = sP_xfer + slot*pXferBytes + chunk*P_BLOCK_BYTES +
    # tid*P_ROW_BYTES + k*16 the bits [7,10) are ((tid*P_ROW_BYTES) >> 7) & 7 (= tid & 7 at 128 B rows) for every slot /
    # chunk / iteration (the base and both strides are multiples of 1024).  So the per-lane swizzled row offsets p_row_offs[k]
    # are computed once per work item by the caller and the per-chunk address is a plain add (chunk*P_BLOCK_BYTES has no
    # bits below 10).  Replaces the SHF.R.U32.HI / LOP3.LUT pair `store_swizzled` recomputed per vector store (the C++
    # hoists the same constants: `R133 = (tid<<4)&0x70`, prefill_sdpa_d512_fp8.cu softmax prologue).  The layout written is
    # byte-identical to `store_swizzled(..., P_SMEM_SWIZZLE)` (identity checked exhaustively over every 1024-aligned base / slot /
    # tid / k when the hoist was written), so the BMM2 SW128 descriptor and the DSMEM ship read the same bytes.
    # K2: `pointwise.fp32_to_fp8_pack` (4 x cvt.rn.satfinite.e4m3x2.f32 -> 4 Int32 words in memory byte order) instead of
    # `Vector.to(Float8E4M3FN)` on the RegTile slice, whose lowering re-packed the last word of the slice through 7 PRMT +
    # LOP3.  The words are BITCAST to the storage dtype (a value cast would convert the integers) and stored as 16-B vectors.
    # The exponent arm is a trace-time choice (SOFTMAX_F16 / SCALE_PREFOLDED / has_lse); every arm feeds the SAME
    # bitcast + 16-B vector store at p_row_offs[k] below, so the slot layout, the DSMEM ship and the BMM2
    # descriptor never see the difference.
    p_xfer_slot = sP_xfer_raw.subview(cur_parity_S * cutlass.Int32(pXferElems))
    if cutlass.const_expr(SOFTMAX_F16):
        # HALF arms.  P is packed per 16-B vector, so the unit is 16 scores: softmax_f16.f16_exp_values returns
        # the vector's 4 FP8 words (fp32_to_fp8_pack byte order) plus its 8 f16x2 P words, gathered over the
        # kv-step for the stats-less register row-sum.
        if cutlass.const_expr(_FUSED_SHIFT_CVT and not has_lse):
            # Fused arm (stats-less): the RAW scores go straight into FHADD2 -- (S - m) and the f32 -> f16x2
            # convert in one instruction per pair.  No shifted f32 copy exists.
            src_tile = reg_S_tile
        else:
            if cutlass.const_expr(SCALE_PREFOLDED):
                reg_S_shifted = reg_S_tile.vec - new_total_max
            else:
                reg_S_shifted = reg_S_tile.vec * scale_log2 - new_total_max
            src_tile = RegTile(reg_S_shifted, size=CFG.TILE_N)
        p_pairs = []
        for chunk in cutlass.range_constexpr(P_TMA_ITERS):
            chunk_vals = src_tile[chunk * P_D_BLOCK : (chunk + 1) * P_D_BLOCK].vec
            for k in cutlass.range_constexpr(P_VECS_PER_CHUNK):
                vals = []
                for i in cutlass.range_constexpr(P_ELEMS_PER_VEC):
                    vals.append(chunk_vals[k * P_ELEMS_PER_VEC + i])
                if cutlass.const_expr(_FUSED_SHIFT_CVT and not has_lse):
                    words, pairs = _softmax_f16.f16_exp_values(vals, _FP8_TAG_P, P_ELEMS_PER_VEC, fused_m=new_total_max)
                else:
                    words, pairs = _softmax_f16.f16_exp_values(vals, _FP8_TAG_P, P_ELEMS_PER_VEC)
                p_pairs.extend(pairs)
                vec_fp8 = cutlass.Vector.from_elements(tuple(words), cutlass.Int32).bitcast(P_STORAGE_DTYPE)
                dst = p_xfer_slot.subview(cutlass.Int32(chunk * P_BLOCK_BYTES) + p_row_offs[k]).data_ptr()
                dst.store(vec_fp8, alignment=P_VEC_BYTES)
        if cutlass.const_expr(has_lse):
            # Stats: the EXACT f32 row-sum -- the published LSE's denominator and, on this register-sum kernel,
            # O's too -- from a second, f32 exp2 of the shifted scores; the f16 P words above feed the BMM2 only.
            iter_sum_pair = row_reduction_pair(cute.math.exp2(reg_S_shifted, fastmath=True))
        else:
            # Stats-less: the HADD2 pair tree over the 64 P words this lane just stored (self-consistent with
            # the P the BMM2 consumes).
            iter_sum_pair = _softmax_f16.f16_pairs_sum_pair(p_pairs)
    else:
        # f32 chain: reg_S = reg_S * scale_log2 - new_total_max (S - new_total_max under the fold; 0 on a dead leading
        # tile, whose columns then land at exp2(sentinel) = +0); then exp2.  Keep the
        # FP32 RegTile (slice via .vec slicing) and cast each 16-elem unit to FP8 -- RegTile(Float8E4M3FN) is
        # illegal at JIT, but slicing the FP32 RegTile then casting the slice is fine (per d256_fp8 pattern).
        if cutlass.const_expr(SCALE_PREFOLDED):
            reg_S_scaled = reg_S_tile.vec - new_total_max
        else:
            reg_S_scaled = reg_S_tile.vec * scale_log2 - new_total_max
        reg_P_fp32 = cute.math.exp2(reg_S_scaled, fastmath=True)
        reg_P_tile = RegTile(reg_P_fp32, size=CFG.TILE_N)
        for chunk in cutlass.range_constexpr(P_TMA_ITERS):
            chunk_P_fp32 = reg_P_tile[chunk * P_D_BLOCK : (chunk + 1) * P_D_BLOCK].vec
            for k in cutlass.range_constexpr(P_VECS_PER_CHUNK):
                vals = []
                for i in cutlass.range_constexpr(P_ELEMS_PER_VEC):
                    vals.append(chunk_P_fp32[k * P_ELEMS_PER_VEC + i])
                vec_fp8 = fp32_to_fp8_pack(vals, dtype=P_STORAGE_DTYPE).bitcast(P_STORAGE_DTYPE)
                dst = p_xfer_slot.subview(cutlass.Int32(chunk * P_BLOCK_BYTES) + p_row_offs[k]).data_ptr()
                dst.store(vec_fp8, alignment=P_VEC_BYTES)
        iter_sum_pair = row_reduction_pair(reg_P_fp32)

    # ---- Write alpha[tid] (FP32) to alpha xfer slot[parity] (K4: per-lane row base hoisted per work item) ----
    alpha_slot = alpha_row_base.subview(cur_parity_S * cutlass.Int32(CFG.TILE_M))
    alpha_slot.store(alpha)

    # Update total_sum = total_sum * alpha + row_reduction(P) (the arm's pair, see above).
    alpha_pair = cutlass.Vector.from_elements((alpha, alpha), cutlass.Float32)
    total_sum_vec = total_sum_vec * alpha_pair + iter_sum_pair

    # Fence SMEM→async; sync the 4 compute warps so all 128 rows of
    # alpha + P are written before bulk_copy issues.
    nvvm.fence_proxy("async.shared", space="cta")
    nvvm.barrier_cta_sync(barrier_id=8, thread_count=128)

    # DSMEM bulk_copy alpha + P → cross-sg sg1 peer's SMEM, firing peer's
    # mb_alpha_xfer_full + mb_p_xfer_full.  PREDICATED form: emit `@p
    # cp.async.bulk` (matches the C++ reference's uniform predicated form) instead of an
    # `if is_lead_warp: if elect_sync():` branch — that branch lowers to a
    # warp-divergent BSSY/BSYNC + reconverge in the hot softmax iter.  All 128
    # lanes compute the (cheap) mapa addresses up-front; only the lead warp's
    # elected lane issues the two bulk copies under ship_pred.  nvvm.elect_sync()
    # is warp-convergent — every compute warp's lanes call it (each warp elects
    # its own lowest lane); `is_lead_warp &` masks the predicate to (lead warp,
    # elected lane) == the single C++ issuing thread.
    # K3: `ship_pred` (is_lead_warp & elect_sync()) is computed once per work item by the caller, as the C++ `lead_warp_elect`.
    local_alpha_src = sAlpha_xfer_raw.subview(cur_parity_S * cutlass.Int32(CFG.TILE_M))
    peer_alpha_dst = nvvm.mapa(local_alpha_src, cross_sg_peer, addrspace=7)
    peer_alpha_full_mbar = nvvm.mapa(bars.mb_alpha_xfer_full[cur_parity_S].smem_ptr, cross_sg_peer, addrspace=7)
    local_p_src = sP_xfer_raw.subview(cur_parity_S * cutlass.Int32(pXferElems))
    peer_p_dst = nvvm.mapa(local_p_src, cross_sg_peer, addrspace=7)
    peer_p_full_mbar = nvvm.mapa(bars.mb_p_xfer_full[cur_parity_S].smem_ptr, cross_sg_peer, addrspace=7)
    cp_async_bulk_shared_cluster_shared_cta(
        peer_alpha_dst,
        local_alpha_src,
        peer_alpha_full_mbar,
        alphaXferBytes,
        pred=ship_pred,
    )
    cp_async_bulk_shared_cluster_shared_cta(
        peer_p_dst,
        local_p_src,
        peer_p_full_mbar,
        pXferBytes,
        pred=ship_pred,
    )

    # All-thread DSMEM arrive on sg0 leader's mb_s_acc_empty — fired at the
    # END of the iter (after the P/alpha DSMEM ship), matching the C++
    # baseline's perf-tuned placement (softmax_kv_body tail:
    # `mb_s_acc_empty[parity].arrive_on_peer(0u,1u)`).  The barrier_id=8 sync
    # above already guarantees all 128 lanes finished reading S_acc from TMEM,
    # so freeing the slot here is safe; firing it early (right after the TMEM
    # read) measurably regressed perf — the MMA reclaims the S_acc slot too
    # eagerly and contends with the in-flight softmax.
    bars.mb_s_acc_empty[cur_parity_S].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)

    return (sg0_xfer_state, bmm1_done_state, total_max, total_sum_vec)


# ============================================================================
# Compute warp group — sg-conditional softmax (sg0) or correction (sg1).
# 4 warps × 32 lanes = 128 threads.  Port of C++ compute_warp_group
# (prefill_sdpa_d512_mxfp8.cu:529-1013).
# ============================================================================
@cute.jit
def _compute_warp_group(
    is_sg0,
    is_sg1,
    seqlen_q,
    seqlen_kv,
    scale_log2,
    tmem_ptr_i32,
    sQ,
    sO,
    sP_xfer_raw,
    sAlpha_xfer_raw,
    sStats_xfer_raw,
    sLSE_raw,
    bars,
    sched,
    lse_tensor,
    amax_o_tensor,
    sinks_tensor,
    seq_kv_lens_tensor,
    seq_q_lens_addr,
    n_q_supers,
    n_qh,
    n_batch,
    leader_cta_id,
    cta_in_pair,
    cta_id_x,
    cross_sg_peer,
):
    """sg-conditional compute body (4 warps × 32 lanes = 128 threads).

    sg0 path (port of C++ lines 599-749):
        Streaming softmax — per kv iter wait BMM1 done, tmem_load S_acc + HW
        row-max, online softmax (exp2 + alpha + new total_max / total_sum),
        publish alpha (DSMEM bulk_copy to sg1), publish P (DSMEM bulk_copy
        to sg1), all-thread arrive on mb_s_acc_empty.  End-of-tile ship
        (max, ell) stats over DSMEM (1-shot).  Per-tile pre-armed empty
        phases via PipelineState(0, 1).

    sg1 path (port of C++ lines 750-1024):
        Correction + epilogue — per kv iter wait alpha (local mbar), apply
        alpha to O TMEM in two halves (gates BMM2 sub-tile 0 / 1 via
        mb_bmm2_ready), DSMEM-arrive empty alpha on sg0.  Epilogue: wait
        final BMM2, wait stats, normalize O by 1/ell + cast to half, store
        to sO with per-chunk mb_tma_o_full arrive, write LSE to GMEM,
        DSMEM-arrive empty stats on sg0.

    Wait pattern: MMA warp publishes TMEM base via named barrier 1 (count =
    32 * (SOFTMAX_WG_WARPS + 1) = 160) BEFORE any tmem_ptr_i32.load().
    """
    # Wait MMA's TMEM-alloc publish (C++ line 592 ``named_barrier_wait(TMEM_ALLOC_SOFTMAX_BARRIER, 160)``).
    nvvm.barrier_cta_sync(barrier_id=1, thread_count=32 * (CFG.SOFTMAX_WG_WARPS + 1))
    tmem_base_addr = tmem_ptr_i32.load()
    tmem_raw = nvvm.make_tmem_ptr(tmem_base_addr, cutlass.Int8)

    # Per-thread / per-warp identifiers — compute warps occupy CTA tid_x in
    # [0, 128); tid_in_wg == tid_x, wid_in_wg = tid_x // 32 ∈ {0..3}.
    tid_in_wg = cute.arch.thread_idx()[0]
    wid_in_wg = tid_in_wg // cutlass.Int32(32)
    is_lead_warp = wid_in_wg == cutlass.Int32(0)

    # Common state — persistent-tile scheduler decode.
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

    # kv_loop bounds — at MASK_NONE collapse to [0, seqlen_kv / TILE_N).
    # When MASK_FLAGS != 0 the kv loop splits into 3 segments
    # (LEFT-masked / fully-unmasked / RIGHT-masked) on unmasked_lo / unmasked_hi.
    if cutlass.const_expr(CFG.MASK_FLAGS == 0):
        kv_left = cutlass.Int32(0)
        kv_unmasked_lo = cutlass.Int32(0)
        kv_unmasked_hi = seqlen_kv // cutlass.Int32(CFG.TILE_N)
        kv_right = seqlen_kv // cutlass.Int32(CFG.TILE_N)
        eff_seqlen_kv = seqlen_kv
        eff_seqlen_q = seqlen_q  # no mask: the padded S_q is the diagonal's anchor; the helpers still take the value
    else:
        eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
        eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
        bounds_init = _bounds_for_tile(q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx)
        kv_left = bounds_init.left
        kv_unmasked_lo = bounds_init.unmasked_lo
        kv_unmasked_hi = bounds_init.unmasked_hi
        kv_right = bounds_init.right

    # ---- Per-tensor swizzle for SMEM stores (same Swz128B as Q/O at d=512) ----
    # P SMEM swizzle hoisted to module-level (P_SMEM_SWIZZLE) — see top of file.
    _O_EPI_SWIZZLE = cutlass.Swizzle(3, 4, 3)

    # Epilogue tile params (O SMEM stride).  TILE_O=512, BPE_O=2 → 8 chunks.
    # O_EPI_BLOCK_SIZE (32 fp16 / 64 fp8) is a module constant, pinned with the readout-batch geometry next to N_O_CHUNKS.
    O_TMA_ITERS = (CFG.TILE_O * CFG.BPE_O) // CFG.O_SWZ_BYTES  # 8 chunks
    O_D_BLOCK = CFG.TILE_O // O_TMA_ITERS  # 64 elements / chunk
    O_TMA_GRANU_ELEMS = CFG.TILE_M * O_D_BLOCK  # 8192 elements / TMA chunk
    O_BLOCKS_PER_SUB = 128 // O_EPI_BLOCK_SIZE  # 4 (f16) / 2 (fp8)
    O_CHUNK_ELEMS = 128 // CFG.BPE_O  # 64 (f16) / 128 (fp8)

    # ---- sg0 state — streaming softmax + DSMEM ship ----
    bmm1_done_state = PipelineState.start(phase=0)
    # PipelineState(0, 1) → both mb_p_xfer_empty and mb_alpha_xfer_empty are
    # pre-armed; iter-0/1 wait passes immediately on fresh barriers.
    sg0_xfer_state = PipelineState.start(phase=1)
    stats_xfer_empty_phase = cutlass.Int32(1)

    # ---- sg1 state — recv alpha + correction + epilogue ----
    alpha_full_state = PipelineState.start(phase=0)
    sg1_bmm2_done_state = PipelineState.start(phase=0)
    stats_xfer_full_phase = cutlass.Int32(0)
    epilogue_state = cutlass.Int32(0)

    # ---- streaming-softmax accumulators (sg0) — Vector[Float32,2] for
    #      packed FMUL2/FADD2 lowering, per the canonical f16 port pattern.
    total_max = NEG_INF_F32
    total_sum_vec = cutlass.Vector.from_elements(
        (cutlass.Float32(0.0), cutlass.Float32(0.0)),
        cutlass.Float32,
    )

    # sg0 = streaming softmax + DSMEM-ship (alpha / P / stats); sg1 =
    # correction (apply alpha) + BMM2 N-block gating + epilogue.  Port of C++
    # prefill_sdpa_d512_mxfp8.cu lines 432-1024.
    while is_valid_tile > cutlass.Int32(0):
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE, predicated=PREDICATED_CREDIT_ARRIVE)

        if is_sg0:
            # ============================================================
            # sg0 — streaming softmax + ship alpha + P + stats.
            # Port of C++ prefill_sdpa_d512_mxfp8.cu lines 432-522 + 585-735.
            # ============================================================
            total_max = NEG_INF_F32
            total_sum_vec = cutlass.Vector.from_elements(
                (cutlass.Float32(0.0), cutlass.Float32(0.0)),
                cutlass.Float32,
            )

            # Per-lane absolute Q row (used by apply_mask_chunk in
            # LEFT/RIGHT segments).  Same anchor C++ uses at
            # prefill_sdpa_d512_mxfp8.cu:473 (`tc.q_row_coord + tid`).
            q_abs = q_super_idx * cutlass.Int32(CFG.TILES_Q * CFG.TILE_M) + tid_in_wg

            # Per-work-item hoists K1 / K3 / K4 (all loop-invariant across the kv iterations):
            #   K3 ship_pred: the lead-warp elected lane (the C++ reference's `lead_warp_elect`); all 128 lanes stay converged
            #      through the kv loop (the mbarrier waits reconverge), so the elected lane is the same one every iteration.
            #   K4 alpha_row_base: this lane's alpha slot row; per iteration only the parity*TILE_M advance remains.
            #   K1 p_row_offs[k]: this lane's Swizzle(3,4,3)-swizzled 16-B vector offsets inside a P chunk:
            #      (tid*P_ROW_BYTES + k*16) ^ ((((tid*P_ROW_BYTES) >> 7) & 7) << 4) = (tid*P_ROW_BYTES + k*16) ^ ((tid*(P_ROW_BYTES/8)) & 0x70).
            ship_pred = is_lead_warp & nvvm.elect_sync()
            alpha_row_base = sAlpha_xfer_raw.subview(tid_in_wg)
            p_lane_lin = tid_in_wg * cutlass.Int32(P_ROW_BYTES)
            p_xor = (tid_in_wg * cutlass.Int32(P_ROW_BYTES // 8)) & cutlass.Int32(0x70)
            p_row_offs = tuple([(p_lane_lin + cutlass.Int32(k * P_VEC_BYTES)) ^ p_xor for k in range(P_VECS_PER_CHUNK)])

            if cutlass.const_expr(CFG.MASK_FLAGS != 0) and (kv_right <= kv_left):
                pass
            else:
                # 3-segment kv loop: LEFT-masked / unmasked center / RIGHT-masked.
                # MASK_NONE collapses the two masked sub-loops to empty range
                # (kv_left == kv_unmasked_lo and kv_unmasked_hi == kv_right),
                # so the LEFT/RIGHT branches fold out at trace time.
                if cutlass.const_expr(CFG.MASK_FLAGS == 0):
                    for _kv in cutlass.range(kv_left, kv_right, 1, unroll=1):
                        sg0_xfer_state, bmm1_done_state, total_max, total_sum_vec = _sg0_softmax_kv_iter(
                            False,
                            lse_tensor is not None,
                            _kv,
                            sg0_xfer_state,
                            bmm1_done_state,
                            total_max,
                            total_sum_vec,
                            tmem_base_addr,
                            bars,
                            sP_xfer_raw,
                            sAlpha_xfer_raw,
                            q_abs,
                            eff_seqlen_kv,
                            eff_seqlen_q,
                            scale_log2,
                            tid_in_wg,
                            is_lead_warp,
                            leader_cta_id,
                            cross_sg_peer,
                            ship_pred,
                            alpha_row_base,
                            p_row_offs,
                        )
                else:
                    for _kv in cutlass.range(kv_left, kv_unmasked_lo, 1, unroll=1):
                        sg0_xfer_state, bmm1_done_state, total_max, total_sum_vec = _sg0_softmax_kv_iter(
                            True,
                            lse_tensor is not None,
                            _kv,
                            sg0_xfer_state,
                            bmm1_done_state,
                            total_max,
                            total_sum_vec,
                            tmem_base_addr,
                            bars,
                            sP_xfer_raw,
                            sAlpha_xfer_raw,
                            q_abs,
                            eff_seqlen_kv,
                            eff_seqlen_q,
                            scale_log2,
                            tid_in_wg,
                            is_lead_warp,
                            leader_cta_id,
                            cross_sg_peer,
                            ship_pred,
                            alpha_row_base,
                            p_row_offs,
                        )
                    for _kv in cutlass.range(kv_unmasked_lo, kv_unmasked_hi, 1, unroll=1):
                        sg0_xfer_state, bmm1_done_state, total_max, total_sum_vec = _sg0_softmax_kv_iter(
                            False,
                            lse_tensor is not None,
                            _kv,
                            sg0_xfer_state,
                            bmm1_done_state,
                            total_max,
                            total_sum_vec,
                            tmem_base_addr,
                            bars,
                            sP_xfer_raw,
                            sAlpha_xfer_raw,
                            q_abs,
                            eff_seqlen_kv,
                            eff_seqlen_q,
                            scale_log2,
                            tid_in_wg,
                            is_lead_warp,
                            leader_cta_id,
                            cross_sg_peer,
                            ship_pred,
                            alpha_row_base,
                            p_row_offs,
                        )
                    for _kv in cutlass.range(kv_unmasked_hi, kv_right, 1, unroll=1):
                        sg0_xfer_state, bmm1_done_state, total_max, total_sum_vec = _sg0_softmax_kv_iter(
                            True,
                            lse_tensor is not None,
                            _kv,
                            sg0_xfer_state,
                            bmm1_done_state,
                            total_max,
                            total_sum_vec,
                            tmem_base_addr,
                            bars,
                            sP_xfer_raw,
                            sAlpha_xfer_raw,
                            q_abs,
                            eff_seqlen_kv,
                            eff_seqlen_q,
                            scale_log2,
                            tid_in_wg,
                            is_lead_warp,
                            leader_cta_id,
                            cross_sg_peer,
                            ship_pred,
                            alpha_row_base,
                            p_row_offs,
                        )

            # ---- End-of-tile: ship final stats (max, ell) ----
            bars.mb_stats_xfer_empty.wait(stats_xfer_empty_phase, spin=SPIN_RING_WAITS)
            stats_xfer_empty_phase = stats_xfer_empty_phase ^ cutlass.Int32(1)

            final_sum = total_sum_vec[0] + total_sum_vec[1]
            # Stats layout in SMEM: ell[TILE_M] then max[TILE_M].
            stats_sum_slot = sStats_xfer_raw.subview(tid_in_wg)
            stats_max_slot = sStats_xfer_raw.subview(cutlass.Int32(CFG.TILE_M) + tid_in_wg)
            stats_sum_slot.store(final_sum)
            stats_max_slot.store(_p_cast_offset(total_max))

            nvvm.fence_proxy("async.shared", space="cta")
            nvvm.barrier_cta_sync(barrier_id=8, thread_count=128)

            # K3: reuses the per-work-item `ship_pred` (same converged lanes, same elected lane).

            peer_stats_dst = nvvm.mapa(sStats_xfer_raw, cross_sg_peer, addrspace=7)
            peer_stats_full_mbar = nvvm.mapa(bars.mb_stats_xfer_full.smem_ptr, cross_sg_peer, addrspace=7)
            cp_async_bulk_shared_cluster_shared_cta(
                peer_stats_dst,
                sStats_xfer_raw,
                peer_stats_full_mbar,
                statsXferBytes,
                pred=ship_pred,
            )
        else:
            # ============================================================
            # sg1 — correction (apply alpha) + epilogue (normalize, cast,
            # store O, LSE).  Port of C++ lines 750-1024.
            # ============================================================
            tmem_O_base = tmem_base_addr + cutlass.Int32(LAYOUT.O_OFF)
            # Per-work-item hoists: K3 lead_elect (the C++ reference's `lead_warp_elect`) replaces the
            # per-iteration `is_lead_warp & elect_sync()` (ELECT + ISETP.OR + VOTEU.ALL per iteration); K4 alpha_row_base
            # replaces the per-iteration `LEA base + tid*4` of the alpha load.
            lead_elect = is_lead_warp & nvvm.elect_sync()
            alpha_row_base = sAlpha_xfer_raw.subview(tid_in_wg)

            if cutlass.const_expr(CFG.MASK_FLAGS != 0) and (kv_right <= kv_left):
                # Empty-kv branch: signal MMA's empty-mainloop wait
                # (each sg1 CTA's elect lane DSMEM-arrives sg1 leader).
                bars.mb_empty_mainloop.arrive_on_peer(leader_cta_id, pred=lead_elect)
            else:
                # --- iter 0: BMM2(0) doesn't depend on alpha; fire both
                #     bmm2_ready half slots immediately (C++ 798-805).
                cur_parity_0 = alpha_full_state.idx
                bars.mb_bmm2_ready[cur_parity_0 * cutlass.Int32(CFG.N_BMM2_CHUNKS)].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)
                bars.mb_bmm2_ready[cur_parity_0 * cutlass.Int32(CFG.N_BMM2_CHUNKS) + cutlass.Int32(1)].arrive(
                    leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA
                )

                # Arm + wait alpha_xfer_full[parity_0].  Wrapper @p-gates
                # on elect; wait spins on phase parity (atomically observable).
                bars.mb_alpha_xfer_full[cur_parity_0].arrive(n_bytes=alphaXferBytes, pred=lead_elect)
                bars.mb_alpha_xfer_full[cur_parity_0].wait(alpha_full_state.phase, spin=SPIN_RING_WAITS)
                alpha_full_state = advance(alpha_full_state, CFG.XFER_STAGES)

                # Notify sg0 (cross-sg peer) alpha slot is empty.
                bars.mb_alpha_xfer_empty[cur_parity_0].arrive_on_peer(cross_sg_peer)

                # --- iter 1..n_kv-1: apply alpha to O before BMM2(kv) ---
                CORR_BLOCK_SIZE = 16
                CORR_BLOCKS_TOTAL = CFG.TILE_O // CORR_BLOCK_SIZE  # 32
                CORR_BLOCKS_PER_HALF = CORR_BLOCKS_TOTAL // 2  # 16

                for _kv in cutlass.range(kv_left + cutlass.Int32(1), kv_right, 1, unroll=1):
                    cur_parity = alpha_full_state.idx

                    bars.mb_alpha_xfer_full[cur_parity].arrive(n_bytes=alphaXferBytes, pred=lead_elect)
                    bars.mb_alpha_xfer_full[cur_parity].wait(alpha_full_state.phase, spin=SPIN_RING_WAITS)
                    alpha_full_state = advance(alpha_full_state, CFG.XFER_STAGES)

                    # Wait prior BMM2 done so O is committed.
                    bars.mb_bmm2_done[sg1_bmm2_done_state.idx].wait(sg1_bmm2_done_state.phase, spin=SPIN_RING_WAITS)
                    sg1_bmm2_done_state = advance(sg1_bmm2_done_state, CFG.XFER_STAGES)

                    # Read alpha[tid] from xfer_in[cur_parity].
                    alpha_addr = alpha_row_base.subview(cur_parity * cutlass.Int32(CFG.TILE_M))  # K4
                    alpha_corr = alpha_addr.load()

                    # all_alpha_one ballot: skip rescale entirely if every
                    # lane's alpha == 1.0.
                    alpha_is_one = alpha_corr == cutlass.Float32(1.0)
                    all_alpha_one = vote_sync(0xFFFFFFFF, alpha_is_one, VoteSync.ALL)

                    # ---- Half-1: cols [0..TILE_O/2) ----
                    if ~all_alpha_one:
                        for block in cutlass.range_constexpr(CORR_BLOCKS_PER_HALF):
                            o_off = tmem_O_base + cutlass.Int32(block * CORR_BLOCK_SIZE)
                            o_chunk = nvvm.tcgen05_ld(
                                "32x32b",
                                nvvm.make_tmem_ptr(o_off, cutlass.Float32),
                                num=CORR_BLOCK_SIZE,
                            )
                            o_scaled = vec_scale_pair(o_chunk, alpha_corr, CORR_BLOCK_SIZE)
                            nvvm.tcgen05_st(
                                "32x32b",
                                nvvm.make_tmem_ptr(o_off, cutlass.Float32),
                                o_scaled,
                            )
                        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)

                    # Notify sg0 alpha slot empty.
                    bars.mb_alpha_xfer_empty[cur_parity].arrive_on_peer(cross_sg_peer)
                    # Half-1 ready — sg1 leader BMM2 sub-tile 0 unblocked.
                    bars.mb_bmm2_ready[cur_parity * cutlass.Int32(CFG.N_BMM2_CHUNKS)].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)

                    # ---- Half-2: cols [TILE_O/2..TILE_O) ----
                    if ~all_alpha_one:
                        for block in cutlass.range_constexpr(CORR_BLOCKS_PER_HALF):
                            block_idx = CORR_BLOCKS_PER_HALF + block
                            o_off = tmem_O_base + cutlass.Int32(block_idx * CORR_BLOCK_SIZE)
                            o_chunk = nvvm.tcgen05_ld(
                                "32x32b",
                                nvvm.make_tmem_ptr(o_off, cutlass.Float32),
                                num=CORR_BLOCK_SIZE,
                            )
                            o_scaled = vec_scale_pair(o_chunk, alpha_corr, CORR_BLOCK_SIZE)
                            nvvm.tcgen05_st(
                                "32x32b",
                                nvvm.make_tmem_ptr(o_off, cutlass.Float32),
                                o_scaled,
                            )
                        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)

                    # Half-2 ready — sg1 leader BMM2 sub-tile 1 unblocked.
                    bars.mb_bmm2_ready[cur_parity * cutlass.Int32(CFG.N_BMM2_CHUNKS) + cutlass.Int32(1)].arrive(
                        leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA
                    )

            # ---- Final BMM2-done wait (always runs — empty path covered) ----
            bars.mb_bmm2_done[sg1_bmm2_done_state.idx].wait(sg1_bmm2_done_state.phase, spin=SPIN_RING_WAITS)
            sg1_bmm2_done_state = advance(sg1_bmm2_done_state, CFG.XFER_STAGES)

            # ---- Epilogue ----
            epilogue_state = epilogue_state ^ cutlass.Int32(1)
            bars.mb_tma_o_empty.wait(epilogue_state, spin=SPIN_RING_WAITS)

            # Arm stats_xfer_full (sg0 delivers via DSMEM bulk_copy).
            bars.mb_stats_xfer_full.arrive(n_bytes=statsXferBytes, pred=lead_elect)
            bars.mb_stats_xfer_full.wait(stats_xfer_full_phase, spin=SPIN_RING_WAITS)
            stats_xfer_full_phase = stats_xfer_full_phase ^ cutlass.Int32(1)

            # Per-thread lds_32 of final_ell / final_max.
            ell_addr = sStats_xfer_raw.subview(tid_in_wg)
            max_addr = sStats_xfer_raw.subview(cutlass.Int32(CFG.TILE_M) + tid_in_wg)
            final_ell = ell_addr.load()
            final_max = max_addr.load()

            # Stats consumed → notify sg0 stats_xfer.out free to overwrite.
            bars.mb_stats_xfer_empty.arrive_on_peer(cross_sg_peer, pred=lead_elect)

            # Compute beta, lse — HAS_SINK fold (dsv4 today: HAS_SINK=0,
            # collapses to plain 1/total_sum normalization).
            LN2 = cutlass.Float32(0.6931471805599453)
            if cutlass.const_expr(CFG.HAS_SINK):
                sinks_arr = cutlass.make_array_view(sinks_tensor)
                sink_logit = sinks_arr[head_idx]
                final_max_nat = final_max * LN2
                new_max_nat = cute.math.max(final_max_nat, sink_logit)
                scale_sink = cute.math.exp(final_max_nat - new_max_nat, fastmath=True)
                new_sum = final_ell * scale_sink + cute.math.exp(sink_logit - new_max_nat, fastmath=True)
                beta = scale_sink / new_sum
                lse = new_max_nat + cute.math.log(new_sum, fastmath=True)
            else:
                final_ell_safe = cute.math.max(final_ell, cutlass.Float32(1e-30))
                beta = cutlass.Float32(1.0) / final_ell_safe
                lse = final_max * LN2 + cute.math.log(final_ell_safe, fastmath=True)

            # Row with no contributing column (empty KV range, or fully masked):
            # final_ell is exactly 0, so the 1e-30 floor would leak -- lse
            # becomes the -FLT_MAX sentinel scaled (~-2.36e38 rather than -inf)
            # and beta 1e30, making O = residue * 1e30.  Substitute with a
            # SELECT; `* 0` is wrong because the residue can be NaN.
            _row_empty = final_ell == cutlass.Float32(0.0)
            # A row with no live key inside a live tile -- bottom-right rows above the diagonal, a left band
            # past the last key -- read off the mask geometry: the finite mask sentinel leaves final_ell at N
            # (or NaN once the scaled sentinel overflows), so the local test above cannot see it.
            if cutlass.const_expr(CFG.MASK_FLAGS != 0):
                _q_row_geo = q_super_idx * cutlass.Int32(CFG.TILES_Q * CFG.TILE_M) + tid_in_wg
                _diag = (eff_seqlen_kv - eff_seqlen_q) if cutlass.const_expr(CFG.BOTTOM_RIGHT) else cutlass.Int32(0)
                _last_k = eff_seqlen_kv - cutlass.Int32(1)
                if cutlass.const_expr(CFG.MASK_FLAGS & MASK_CAUSAL):
                    _last_k = cute.math.min(_last_k, _q_row_geo + _diag + cutlass.Int32(CFG.WINDOW_RIGHT))
                _first_k = cutlass.Int32(0)
                if cutlass.const_expr(CFG.MASK_FLAGS & MASK_SWA):
                    _first_k = cute.math.max(_first_k, _q_row_geo + _diag - cutlass.Int32(CFG.WINDOW_LEFT))
                _row_empty = _row_empty | (_first_k > _last_k)
            if cutlass.const_expr(CFG.HAS_SINK):
                # A keyless row with a sink holds the sink's mass alone: LSE = sink_logit, selected rather than
                # computed (the overflowed sentinel NaNs the fold); O is zeroed by the _row_empty select below.
                lse = cutlass.Float32(arith.select(_row_empty.ir_value(), cutlass.Float32(sink_logit).ir_value(), lse.ir_value()))
            if cutlass.const_expr(CFG.SEQ_Q_LENS_PRESENT):
                # Dense padded-Q trim: rows >= seq_len_q[b] are dead -- O := 0 through the
                # _row_empty select below, LSE := -inf (even with a sink), beta := 0. The
                # row index is the one the LSE write derives further down.
                _sq_arr = cute.make_tensor(cute.make_ptr(cutlass.Int32, seq_q_lens_addr, cute.AddressSpace.gmem, assumed_align=4), cute.make_layout(1 << 24))
                _q_row_trim = q_super_idx * cutlass.Int32(CFG.TILES_Q * CFG.TILE_M) + tid_in_wg
                row_trim = _q_row_trim >= cutlass.Int32(_sq_arr[cutlass.Int32(batch_idx)])
                _row_empty = _row_empty | row_trim
                beta = cutlass.Float32(arith.select(row_trim.ir_value(), cutlass.Float32(0.0).ir_value(), beta.ir_value()))
                lse = cutlass.Float32(arith.select(row_trim.ir_value(), cutlass.Float32(float("-inf")).ir_value(), lse.ir_value()))
            if cutlass.const_expr(not CFG.HAS_SINK):
                lse = cutlass.Float32(arith.select(_row_empty.ir_value(), cutlass.Float32(float("-inf")).ir_value(), lse.ir_value()))
            _amax_o_ptr = Pointer(amax_o_tensor.iterator.raw_ptr(), dtype=cutlass.Int32)
            _amax_o_local = opaque_f32_zero()  # not a constant: it feeds fmax_f32's inline_ptx

            # Cast O fp32 → fp8/bf16/fp16 (CFG.DTYPE_O) with bit-permuted TMEM block index.
            # TMEM layout is scrambled by cga2 N-split + 2-call N-block:
            #   TMEM[ 0:128] = d_v[  0:128]   (call 0, leader half)
            #   TMEM[128:256] = d_v[256:384]   (call 0, peer half)
            #   TMEM[256:384] = d_v[128:256]   (call 1, leader half)
            #   TMEM[384:512] = d_v[384:512]   (call 1, peer half)
            # Iterate in OUTPUT order; bit-swap b_sub ∈ {0..3} → {0,2,1,3}.
            sO_base = sO[0].base

            # Two epilogue forms, folded on O_EPI_PIPELINE (the module constant next to CFG): the same per-block body --
            # ``o_fp32 * beta`` here, then o_epilogue_convert_store (select the dead-row zero -> fold |O| into Amax_O ->
            # pack -> swizzled store) -- in two ISSUE orders.  Blocks in OUTPUT order; the TMEM block index is bit-permuted
            # (b_sub {0..3} -> {0,2,1,3}, see the layout above).  `o_fp32 * beta` lowers to mul.rn.f32x2 (FMUL2) and
            # `.to(BF16)` to cvt.rn.bf16x2.f32 (F2FP.PACK_AB) in both forms.
            # N_O_EPI_BLOCKS / O_EPI_BLOCKS_PER_BATCH / N_O_EPI_GROUPS are module constants (next to N_O_CHUNKS), where the block
            # count is pinned to tile into whole tcgen05.ld batches.
            if cutlass.const_expr(O_EPI_PIPELINE):
                # Software-pipelined readout.  Iteration _g issues the tcgen05.ld batch of chunk _g and processes chunk
                # _p = _g - 1; the wait that completes chunk _p is placed BEFORE chunk _g's loads are issued, so it never
                # waits on the batch in flight.  A chunk is one batch (half-precision O) or two (FP8 O): the chunk arrive
                # fires after the block that completes it, as in the classic form.
                # Warp-uniform: does ANY lane of this warp hold a dead row?  When False, `select(_row_empty, 0, x)` is `x`
                # for every lane of the warp, so the fast arm below is bit-identical to the select arm.
                _o_epi_any_empty = vote_sync(0xFFFFFFFF, _row_empty, VoteSync.ANY)
                _o_epi_loads = []  # trace-time bookkeeping only: _o_epi_loads[group] = the Vectors its tcgen05.ld batch returned
                for _g in cutlass.range_constexpr(N_O_EPI_GROUPS + 1):
                    _p = _g - 1
                    if cutlass.const_expr(_p >= 0):
                        # Completes group _p -- the ONLY batch outstanding (group _g is issued below, after this wait).
                        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
                    if cutlass.const_expr(_g < N_O_EPI_GROUPS):
                        # Issue group _g: the collective (.sync.aligned) TMEM loads stay unconditional, outside any branch.
                        _o_epi_loads.append([])
                        for _j in cutlass.range_constexpr(O_EPI_BLOCKS_PER_BATCH):
                            _b = _g * O_EPI_BLOCKS_PER_BATCH + _j
                            _b_intra = _b & (O_BLOCKS_PER_SUB - 1)
                            _b_sub = _b // O_BLOCKS_PER_SUB
                            _tmem_sub = ((_b_sub & 1) << 1) | ((_b_sub & 2) >> 1)
                            _tmem_block = _tmem_sub * O_BLOCKS_PER_SUB + _b_intra
                            o_addr = tmem_O_base + cutlass.Int32(_tmem_block * O_EPI_BLOCK_SIZE)
                            _o_epi_loads[_g].append(
                                nvvm.tcgen05_ld(
                                    "32x32b",
                                    nvvm.make_tmem_ptr(o_addr, cutlass.Float32),
                                    num=O_EPI_BLOCK_SIZE,
                                )
                            )
                    if cutlass.const_expr(_p >= 0):
                        # SMEM store targets of group _p -- TMA-O grain layout (O_D_BLOCK elements / chunk); address-only.
                        _o_epi_smem = []
                        for _j in cutlass.range_constexpr(O_EPI_BLOCKS_PER_BATCH):
                            _b = _p * O_EPI_BLOCKS_PER_BATCH + _j
                            col_offset_const = (_b * O_EPI_BLOCK_SIZE) % O_D_BLOCK
                            block_idx_const = (_b * O_EPI_BLOCK_SIZE) // O_D_BLOCK
                            block_offset_const = block_idx_const * O_TMA_GRANU_ELEMS
                            smem_offset = cutlass.Int32(block_offset_const + col_offset_const) + tid_in_wg * cutlass.Int32(O_D_BLOCK)
                            _o_epi_smem.append(sO_base.subview(smem_offset).data_ptr())
                        # SELECT the zero (never `* 0`) and fold amax over the SUBSTITUTED values in the select arm, so a dead
                        # row cannot poison Amax_O; the fast arm skips the per-element select only.  The arms hold ALU + STS
                        # only; the fence + arrive below sit outside them, unconditional.
                        if _o_epi_any_empty:
                            for _j in cutlass.range_constexpr(O_EPI_BLOCKS_PER_BATCH):
                                _amax_o_local = o_epilogue_convert_store(
                                    _o_epi_loads[_p][_j] * beta,
                                    _row_empty,
                                    _amax_o_local,
                                    _o_epi_smem[_j],
                                    n=O_EPI_BLOCK_SIZE,
                                    apply_select=True,
                                    out_dtype=OUT_STORAGE_DTYPE,
                                    swizzle=_O_EPI_SWIZZLE,
                                )
                        else:
                            for _j in cutlass.range_constexpr(O_EPI_BLOCKS_PER_BATCH):
                                _amax_o_local = o_epilogue_convert_store(
                                    _o_epi_loads[_p][_j] * beta,
                                    _row_empty,
                                    _amax_o_local,
                                    _o_epi_smem[_j],
                                    n=O_EPI_BLOCK_SIZE,
                                    apply_select=False,
                                    out_dtype=OUT_STORAGE_DTYPE,
                                    swizzle=_O_EPI_SWIZZLE,
                                )
                        # Per-128B-chunk arrive on TMA-STG -- after the block that completes the chunk, in chunk order, one
                        # fence + one arrive per chunk per thread, exactly as the classic form below.
                        for _j in cutlass.range_constexpr(O_EPI_BLOCKS_PER_BATCH):
                            _b = _p * O_EPI_BLOCKS_PER_BATCH + _j
                            if cutlass.const_expr(((_b + 1) * O_EPI_BLOCK_SIZE) % O_CHUNK_ELEMS == 0):
                                chunk = (_b * O_EPI_BLOCK_SIZE) // O_CHUNK_ELEMS
                                nvvm.fence_proxy("async.shared", space="cta")
                                bars.mb_tma_o_full[chunk].arrive()
            else:
                for b in cutlass.range_constexpr(N_O_EPI_BLOCKS):
                    b_intra = b & (O_BLOCKS_PER_SUB - 1)
                    b_sub = b // O_BLOCKS_PER_SUB
                    tmem_sub = ((b_sub & 1) << 1) | ((b_sub & 2) >> 1)
                    tmem_block = tmem_sub * O_BLOCKS_PER_SUB + b_intra

                    o_addr = tmem_O_base + cutlass.Int32(tmem_block * O_EPI_BLOCK_SIZE)
                    o_fp32 = nvvm.tcgen05_ld(
                        "32x32b",
                        nvvm.make_tmem_ptr(o_addr, cutlass.Float32),
                        num=O_EPI_BLOCK_SIZE,
                    )
                    nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)

                    # SMEM store target -- TMA-O grain layout (O_D_BLOCK elements / chunk).
                    col_offset_const = (b * O_EPI_BLOCK_SIZE) % O_D_BLOCK
                    block_idx_const = (b * O_EPI_BLOCK_SIZE) // O_D_BLOCK
                    block_offset_const = block_idx_const * O_TMA_GRANU_ELEMS
                    smem_offset = cutlass.Int32(block_offset_const + col_offset_const) + tid_in_wg * cutlass.Int32(O_D_BLOCK)
                    smem_ptr = sO_base.subview(smem_offset).data_ptr()
                    # SELECT the zero (never `* 0`) and fold amax over the SUBSTITUTED values, so a dead row cannot poison Amax_O.
                    _amax_o_local = o_epilogue_convert_store(
                        o_fp32 * beta,
                        _row_empty,
                        _amax_o_local,
                        smem_ptr,
                        n=O_EPI_BLOCK_SIZE,
                        apply_select=True,
                        out_dtype=OUT_STORAGE_DTYPE,
                        swizzle=_O_EPI_SWIZZLE,
                    )

                    # Per-128B-chunk arrive on TMA-STG.
                    if ((b + 1) * O_EPI_BLOCK_SIZE) % O_CHUNK_ELEMS == 0:
                        chunk = (b * O_EPI_BLOCK_SIZE) // O_CHUNK_ELEMS
                        nvvm.fence_proxy("async.shared", space="cta")
                        bars.mb_tma_o_full[chunk].arrive()

            # Convert only the final Stats; normalization remains in natural units.
            if cutlass.const_expr(CFG.STATS_LOG2):
                lse = lse * cutlass.Float32(1.4426950408889634)

            # Write LSE — under cga2 each sg1 peer writes its half of O+LSE
            # rows (leader = [0:128], peer = [128:256]).  Per-thread row.
            q_row_global = q_super_idx * cutlass.Int32(CFG.TILES_Q * CFG.TILE_M) + tid_in_wg
            # ONE row bound for BOTH the LSE write and the amax atomic below.
            # They must stay tied: amax is an atomicMax, which only GROWS, so a
            # single padded row folded in permanently inflates the graph's
            # Amax_O for the whole tensor and no per-row check ever shows it.
            # The atomic also sits OUTSIDE the dense/THD branch: it used to live
            # in the dense arm only, so a THD graph never folded amax at all.
            q_row_limit = seqlen_q
            if cutlass.const_expr(CFG.THD_VARLEN):
                # THD: q_row_global is sequence-local; LSE is packed [1,QH,T] →
                # index [0, head, cu_q[b] + local], bound by per-sequence Q len S_q_b.
                _cu = cutlass.make_array_view(seq_kv_lens_tensor)
                _cu_q_b = cutlass.Int32(_cu[n_batch + batch_idx])
                _s_q_b = cutlass.Int32(_cu[n_batch + batch_idx + cutlass.Int32(1)]) - _cu_q_b
                q_row_limit = _s_q_b
            if q_row_global < q_row_limit:
                nvvm.atomicrmw(nvvm.AtomicOp.MAX, _amax_o_ptr, _amax_o_local.bitcast(cutlass.Int32))
            if cutlass.const_expr(CFG.THD_VARLEN):
                if cutlass.const_expr(lse_tensor is not None):
                    if q_row_global < q_row_limit:
                        lse_arr = cutlass.make_array_view(lse_tensor)
                        lse_arr[cutlass.Int32(0), head_idx, _cu_q_b + q_row_global] = lse
            else:
                if cutlass.const_expr(lse_tensor is not None):
                    if q_row_global < q_row_limit:
                        lse_arr = cutlass.make_array_view(lse_tensor)
                        lse_arr[batch_idx, head_idx, q_row_global] = lse

        # End-of-tile: advance scheduler.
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
        if cutlass.const_expr(CFG.MASK_FLAGS != 0):
            eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
            eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
            bounds_next = _bounds_for_tile(q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx)
            kv_left = bounds_next.left
            kv_unmasked_lo = bounds_next.unmasked_lo
            kv_unmasked_hi = bounds_next.unmasked_hi
            kv_right = bounds_next.right

    # End-of-kernel: trailing-arrive drain (sg0 only — sg1's late
    # arrive_on_peer lands on a still-live mbar via this drain).  Per
    # C++ lines 722-744: drain XFER_STAGES empty arrives + stats_xfer_empty
    # before sg0 sm exits.
    if cutlass.const_expr(CFG.CTA_MMA == 2):
        if is_sg0:
            if is_lead_warp:
                if nvvm.elect_sync():
                    for _p in cutlass.range_constexpr(CFG.XFER_STAGES):
                        bars.mb_p_xfer_empty[sg0_xfer_state.idx].wait(sg0_xfer_state.phase)
                        bars.mb_alpha_xfer_empty[sg0_xfer_state.idx].wait(sg0_xfer_state.phase)
                        sg0_xfer_state = advance(sg0_xfer_state, CFG.XFER_STAGES)
                    bars.mb_stats_xfer_empty.wait(stats_xfer_empty_phase)
            nvvm.bar_warp_sync(cute.arch.FULL_MASK)

        # The elected credits release TMEM for all four local compute warps.
        # Join every reader after its final tcgen05.wait::ld; a faster lead
        # warp must not let the MMA pair deallocate a lagging warp's O tail.
        nvvm.barrier_cta_sync(barrier_id=8, thread_count=128)
        # Each MMA warp waits for BOTH reader groups (Rule S16). A peer-only
        # credit leaves its own CTA's readers unguarded when the other CTA
        # finishes first; tcgen05.dealloc is not a reader join for the issuing CTA.
        peer_cta = cta_id_x ^ cutlass.Int32(1)
        if is_lead_warp:
            if nvvm.elect_sync():
                bars.mb_tmem_dealloc.arrive_on_peer(peer_cta)
                bars.mb_tmem_dealloc.arrive()


# ============================================================================
# MMA warp group — sg-conditional BMM1 (sg0 leader) / BMM2 (sg1 leader).
# Port of C++ mma_warp_group (prefill_sdpa_d512_mxfp8.cu:1021-1233).
# ============================================================================
@cute.jit
def _mma_warp_group(
    is_sg0,
    is_sg1,
    seqlen_q,
    seqlen_kv,
    sQ,
    sK,
    sV,
    sQ_SF,
    sK_SF,
    sP_SF,
    sV_SF,
    sP_xfer_raw,
    tmem_ptr_i32,
    bars,
    sched,
    seq_kv_lens_tensor,
    seq_q_lens_addr,
    n_q_supers,
    n_qh,
    n_batch,
    mcast_mask,
    sg0_mcast_mask,
    cta_in_pair,
):
    """MMA warp leader — sg-conditional BMM1 (sg0 leader) or BMM2 (sg1 leader).

    sg0 leader (port of C++ lines 1101-1163):
        For each tile: wait Q full, then for each kv iter: wait S_acc[parity]
        empty (pre-armed at iter 0/1 via PipelineState(0, 1)), wait K[stage]
        full, mma_ss(Q, K) → S_acc[parity] (collective N = TILE_M*CTA_MMA),
        commit_mma on bmm1_done[parity] AND k_empty[stage] (P13 multicast,
        sg0_mcast_mask).  After last BMM1: commit_mma on q_empty (multicast).

    sg1 leader (port of C++ lines 1165-1246):
        For each tile: if n_kv > 0: for each kv iter: arrive own
        mb_p_xfer_full (own + DSMEM-forwarded from non-leader), wait
        mb_p_xfer_full, wait V[stage] full, for each of BMM2_LOOP_N_BLOCKS=2
        N-block calls: wait mb_bmm2_ready[parity*2+nblock], mma_ss(P, V) →
        O_block (per-call N=256, advance V desc by BMM2_V_NBLOCK_ADVANCE),
        commit bmm2_done[parity], v_empty[stage], p_xfer_empty[parity]
        (P13 multicast with sg0_mcast_mask).
        Empty-kv branch: wait mb_empty_mainloop, commit bmm2_done[parity].

    Both leaders share the TMEM alloc + named-barrier publish:
        tmem_alloc(576 cols, is_exclusive=True) → barrier_arrive(barrier_id=1,
        count = 32 * (SOFTMAX_WG_WARPS + 1) = 160).  No barrier_id=2 here
        (DSv4 has no separate correction-warp publish; correction is fused
        into the compute warp group's sg1 branch).
    """
    # SM107 cap = 576 cols; is_exclusive=True enforced inside tmem_alloc wrapper.
    tmem_alloc(tmem_ptr_i32, LAYOUT.TOTAL_COLS, CTA_GROUP_KIND, is_exclusive=True)
    # Publish to compute warpgroup (waits on barrier_id=1 with count 160).
    nvvm.barrier_cta_arrive(1, 32 * (CFG.SOFTMAX_WG_WARPS + 1))

    # Do column arithmetic on raw Int8 ptr; retype at use site.  (Per
    # C++-to-DSL porting notes: make_tmem_ptr(addr, Float16) + N strides FP16 elems
    # not columns — silent-wrong-result bug.)
    tmem_raw = nvvm.make_tmem_ptr(tmem_ptr_i32.load(), cutlass.Int8)

    # Block-scale idesc — mirror d256_mxfp8.py:817-827.  MXF8F6F4 needs
    # Tcgen05MxInstrDesc (NOT Tcgen05InstrDesc) + k_dim=1.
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
        n_dim=CFG.BMM2_N_PER_CALL,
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
        N=CFG.BMM2_N_PER_CALL,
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

    # ---- SF TMEM bases.  Each per-iter SF tile is copied SMEM→TMEM via a
    # per-block `tcgen05_cp` (SHAPE_32X128B, WARPX4) loop just before its MMA:
    # SF_NUM_BLOCKS_K blocks for BMM1 (SF Q once per tile + SF K per kv), and
    # SF_NUM_BLOCKS_V blocks for BMM2 SF V per kv.  Both BMM1 and BMM2 use the
    # block-scale `mma_ss` form (`tmem_sf_a` / `tmem_sf_b`) — `mma_ss` walks K
    # internally and advances the SF column per k-step, so no manual k-walk is
    # needed; BMM2's two N-block calls select their SF V slab via
    # `tmem_SF_V + nblk * SF_V_TMEM_COLS_PER_CALL`.
    tmem_SF_Q = tmem_raw.subview(LAYOUT.SF_Q_OFF)
    tmem_SF_K = tmem_raw.subview(LAYOUT.SF_K_OFF)
    tmem_SF_P = tmem_raw.subview(LAYOUT.SF_P_OFF)
    tmem_SF_V = tmem_raw.subview(LAYOUT.SF_V_OFF)

    # SF P SmemDesc + one-shot tcgen05_cp SMEM(P_SF) → TMEM(SF_P) — P_SF is
    # constant 1.0 (filled at kernel entry).  Mirrors d256_mxfp8.py:861-867.
    desc_P_SF = sP_SF[0].desc()
    if nvvm.elect_sync():
        nvvm.tcgen05_cp(
            nvvm.Tcgen05CpShape.SHAPE_32X128B,
            tmem_SF_P,
            desc_P_SF,
            group=CTA_GROUP_KIND,
            multicast=nvvm.Tcgen05CpMulticast.WARPX4,
        )

    # Persistent-tile scheduler state.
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

    if cutlass.const_expr(CFG.MASK_FLAGS == 0):
        kv_left = cutlass.Int32(0)
        kv_right = seqlen_kv // cutlass.Int32(CFG.TILE_N)
    else:
        eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
        eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
        bounds_init = _bounds_for_tile(q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx)
        kv_left = bounds_init.left
        kv_right = bounds_init.right

    # sg0 leader state (BMM1).
    q_full_phase = cutlass.Int32(0)
    kv_state_K = PipelineState.start(phase=0)
    # pre-armed: PipelineState(0, 1) so iter-0/1 wait passes on fresh barriers.
    s_acc_empty_state = PipelineState.start(phase=1)

    # sg1 leader state (BMM2).
    kv_state_V = PipelineState.start(phase=0)
    sg1_mma_state = PipelineState.start(phase=0)
    # bmm2_ready_state walks XFER_STAGES * N_BMM2_CHUNKS slots linearly
    # (parity*2 + nblock); phase flips every XFER_STAGES*N_BMM2_CHUNKS arrives.
    bmm2_ready_state = PipelineState.start(phase=0)
    bmm2_done_prod_state = PipelineState.start(phase=0)
    empty_mainloop_phase = cutlass.Int32(0)

    # Pre-build a SmemTile wrapper for the P xfer ring (sg1 leader only — sg0
    # builds its descriptor on its own SMEM, but for parity_cur lookup we use
    # the same swizzle/layout that sg0 used when writing).  P xfer SMEM is
    # TILE_M × TILE_N (cf. C++ P_Layout); matches Q swizzle (Swz128B at d=512).
    sP_xfer = SmemTile(
        base=sP_xfer_raw,
        elems_per_stage=pXferElems,
        stages=CFG.XFER_STAGES,
        leading_byte_offset=LEADING_BYTE_OFFSET_QK,
        stride_byte_offset=STRIDE_BYTE_OFFSET_QK,
        layout=SMEM_LAYOUT_P,
        desc_version=DESC_VERSION,
    )

    # BMM1 leader: desc_Q is tile-static (Q stays resident under d=512 / no Q∪K alias).
    desc_Q = sQ[0].desc()
    desc_Q_SF = sQ_SF[0].desc()  # SF Q SmemDesc — tile-static (TILES_Q=1).
    # BMM2 leader: V N-block advance in ELEMENTS (BMM2_V_NBLOCK_ADVANCE is bytes).
    V_NBLOCK_ADVANCE_ELEMS = BMM2_V_NBLOCK_ADVANCE // CFG.BPE

    while is_valid_tile > cutlass.Int32(0):
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE, predicated=PREDICATED_CREDIT_ARRIVE)
        elect_p = nvvm.elect_sync()  # K3: once per work item (the warp stays converged through the kv loops)

        if is_sg0:
            # ============================================================
            # sg0 leader — BMM1: Q × K^T → S_acc[parity]
            # ============================================================
            if cutlass.const_expr(CFG.MASK_FLAGS != 0) and (kv_right <= kv_left):
                pass
            else:
                bars.mb_tma_q_full.wait(q_full_phase, spin=SPIN_RING_WAITS)
                q_full_phase = q_full_phase ^ cutlass.Int32(1)

                # SF Q → TMEM once per tile (Q single-buffered; TILES_Q=1).  SF
                # Q TMEM tile stays valid for every kv iter below.  copy_sf_cg<
                # SF_NUM_BLOCKS_K, SF_NUM_BLOCKS_M=1>; mirror C++
                # prefill_sdpa_d512_mxfp8.cu:1259-1260 / d256_mxfp8.py:932-939.
                if nvvm.elect_sync():
                    for _sf_k in cutlass.range_constexpr(SF_NUM_BLOCKS_K):
                        nvvm.tcgen05_cp(
                            nvvm.Tcgen05CpShape.SHAPE_32X128B,
                            tmem_SF_Q.subview(_sf_k * SF_REGISTERS_PER_BLOCK),
                            desc_Q_SF + _sf_k * (SF_BYTES_PER_BLOCK // 16),
                            group=CTA_GROUP_KIND,
                            multicast=nvvm.Tcgen05CpMulticast.WARPX4,
                        )

                for _kv in cutlass.range(kv_left, kv_right, 1, unroll=1):
                    cur_parity_K = s_acc_empty_state.idx
                    bars.mb_s_acc_empty[cur_parity_K].wait(s_acc_empty_state.phase, spin=SPIN_RING_WAITS)
                    s_acc_empty_state = advance(s_acc_empty_state, CFG.XFER_STAGES)

                    bars.mb_tma_k_full[kv_state_K.idx].wait(kv_state_K.phase, spin=SPIN_RING_WAITS)
                    desc_K = sK[kv_state_K.idx].desc()
                    desc_K_SF = sK_SF[kv_state_K.idx].desc()
                    # SF K → TMEM for this stage.  copy_sf_cg<SF_NUM_BLOCKS_K,
                    # SF_NUM_BLOCKS_N=1>; mirror C++ :1271-1272.
                    if nvvm.elect_sync():
                        for _sf_k in cutlass.range_constexpr(SF_NUM_BLOCKS_K):
                            nvvm.tcgen05_cp(
                                nvvm.Tcgen05CpShape.SHAPE_32X128B,
                                tmem_SF_K.subview(_sf_k * SF_REGISTERS_PER_BLOCK),
                                desc_K_SF + _sf_k * (SF_BYTES_PER_BLOCK // 16),
                                group=CTA_GROUP_KIND,
                                multicast=nvvm.Tcgen05CpMulticast.WARPX4,
                            )
                    # S_acc TMEM offset = parity * S_ACC_COLS (TmemTile layout).
                    s_acc_off = cur_parity_K * cutlass.Int32(LAYOUT.S_ACC_COLS)
                    mma_ss(bmm1_desc, desc_Q, desc_K, tmem_raw.subview(s_acc_off), tmem_sf_a=tmem_SF_Q, tmem_sf_b=tmem_SF_K, accumulate=False)
                    bars.mb_bmm1_done[cur_parity_K].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
                    bars.mb_tma_k_empty[kv_state_K.idx].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
                    kv_state_K = advance(kv_state_K, CFG.STAGES_KV)

                # After last BMM1: multicast Q-empty so both peers' TMA warps
                # advance.  tcgen05.commit fires AFTER MMA drain (P13) so TMA
                # can't overwrite Q SMEM mid-read.
                bars.mb_tma_q_empty.arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
        else:
            # ============================================================
            # sg1 leader — BMM2: P × V → O via mma_ss, 2 N-block calls
            # ============================================================
            if cutlass.const_expr(CFG.MASK_FLAGS != 0) and (kv_right <= kv_left):
                # Empty-kv branch — keep bmm2_done producer/consumer states
                # in lockstep across mixed empty/normal sequences.
                bars.mb_empty_mainloop.wait(empty_mainloop_phase, spin=SPIN_RING_WAITS)
                empty_mainloop_phase = empty_mainloop_phase ^ cutlass.Int32(1)
                bars.mb_bmm2_done[bmm2_done_prod_state.idx].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
                bmm2_done_prod_state = advance(bmm2_done_prod_state, CFG.XFER_STAGES)
            else:
                for kv_loop in cutlass.range(kv_left, kv_right, 1, unroll=1):
                    cur_parity = sg1_mma_state.idx

                    # Leader's own arrive on mb_p_xfer_full[parity] (own
                    # P-bytes were just delivered by cross-sg sg0 partner
                    # via DSMEM bulk_copy).  Init = CTA_MMA arrives — this
                    # contributes 1, the non-leader forwarder contributes
                    # the other 1 (P12).
                    bars.mb_p_xfer_full[cur_parity].arrive(n_bytes=pXferBytes, pred=elect_p)
                    bars.mb_p_xfer_full[cur_parity].wait(sg1_mma_state.phase, spin=SPIN_RING_WAITS)
                    sg1_mma_state = advance(sg1_mma_state, CFG.XFER_STAGES)

                    bars.mb_tma_v_full[kv_state_V.idx].wait(kv_state_V.phase, spin=SPIN_RING_WAITS)

                    accum_b2 = kv_loop > kv_left

                    # Rebuild SmemDescs for this iter's P parity and V stage.
                    desc_P = sP_xfer[cur_parity].desc()
                    desc_V_n0 = sV[kv_state_V.idx].desc()
                    desc_V_n1 = sV[kv_state_V.idx].shifted(V_NBLOCK_ADVANCE_ELEMS).desc()
                    desc_V_SF = sV_SF[kv_state_V.idx].desc()

                    # SF V → TMEM (covers FULL d_v=512; SF_NUM_BLOCKS_V=4 blocks).
                    # Copied in NATURAL block order — the [N0,N2,N1,N3] interleave
                    # needed by the cga2 per-peer V-data split is baked into the
                    # SMEM SF V LOAD layout (tmaldg), so this copy + the per-N-
                    # block tmem_SF_V_n shift below + the cga2 MMA SF auto-shift
                    # line up.  copy_sf_cg<SF_NUM_BLOCKS_K_BMM2, SF_NUM_BLOCKS_V>;
                    # mirror C++ prefill_sdpa_d512_mxfp8.cu:1362-1363.
                    if nvvm.elect_sync():
                        for _sf_n in cutlass.range_constexpr(SF_NUM_BLOCKS_V):
                            nvvm.tcgen05_cp(
                                nvvm.Tcgen05CpShape.SHAPE_32X128B,
                                tmem_SF_V.subview(_sf_n * SF_REGISTERS_PER_BLOCK),
                                desc_V_SF + _sf_n * (SF_BYTES_PER_BLOCK // 16),
                                group=CTA_GROUP_KIND,
                                multicast=nvvm.Tcgen05CpMulticast.WARPX4,
                            )

                    # N-block 0: writes O TMEM cols [0..BMM2_N_PER_CALL).  SF V
                    # base = tmem_SF_V (cols [0..SF_V_TMEM_COLS_PER_CALL)).
                    bars.mb_bmm2_ready[bmm2_ready_state.idx].wait(bmm2_ready_state.phase, spin=SPIN_RING_WAITS)
                    bmm2_ready_state = advance(bmm2_ready_state, CFG.XFER_STAGES * CFG.N_BMM2_CHUNKS)
                    mma_ss(
                        bmm2_desc,
                        desc_P,
                        desc_V_n0,
                        tmem_raw.subview(cutlass.Int32(LAYOUT.O_OFF)),
                        tmem_sf_a=tmem_SF_P,
                        tmem_sf_b=tmem_SF_V,
                        accumulate=accum_b2,
                    )

                    # N-block 1: writes O TMEM cols [BMM2_N_PER_CALL..TILE_O).
                    # SF V base = tmem_SF_V + SF_V_TMEM_COLS_PER_CALL.
                    bars.mb_bmm2_ready[bmm2_ready_state.idx].wait(bmm2_ready_state.phase, spin=SPIN_RING_WAITS)
                    bmm2_ready_state = advance(bmm2_ready_state, CFG.XFER_STAGES * CFG.N_BMM2_CHUNKS)
                    mma_ss(
                        bmm2_desc,
                        desc_P,
                        desc_V_n1,
                        tmem_raw.subview(cutlass.Int32(LAYOUT.O_OFF + CFG.BMM2_N_PER_CALL)),
                        tmem_sf_a=tmem_SF_P,
                        tmem_sf_b=tmem_SF_V.subview(cutlass.Int32(SF_V_TMEM_COLS_PER_CALL)),
                        accumulate=accum_b2,
                    )

                    bars.mb_bmm2_done[bmm2_done_prod_state.idx].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
                    bars.mb_tma_v_empty[kv_state_V.idx].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
                    # P13 multicast on mb_p_xfer_empty — sg0_mcast_mask
                    # (= 0x3) targets BOTH sg0 CTAs so sg0 sm's next P
                    # slot reuse is unblocked.
                    bars.mb_p_xfer_empty[cur_parity].arrive(mcast_mask=sg0_mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
                    kv_state_V = advance(kv_state_V, CFG.STAGES_KV)
                    bmm2_done_prod_state = advance(bmm2_done_prod_state, CFG.XFER_STAGES)

        nvvm.bar_warp_sync(cute.arch.FULL_MASK)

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
        if cutlass.const_expr(CFG.MASK_FLAGS != 0):
            eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
            eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
            bounds_next = _bounds_for_tile(q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx)
            kv_left = bounds_next.left
            kv_right = bounds_next.right

    # End-of-warp tmem_dealloc — wait fan-in from both compute warps then free.
    bars.mb_tmem_dealloc.wait(cutlass.Int32(0))
    tmem_dealloc(tmem_ptr_i32, LAYOUT.TOTAL_COLS, CTA_GROUP_KIND)


# ============================================================================
# MMA warp non-leader paths — sg0 minimal quiet vs sg1 P12 forwarder.
# Port of C++ mma_warp_group non-leader paths (prefill_sdpa_d512_mxfp8.cu:1036-1082).
# ============================================================================
@cute.jit
def _mma_warp_non_leader(
    is_sg0,
    is_sg1,
    seqlen_q,
    seqlen_kv,
    tmem_ptr_i32,
    bars,
    sched,
    seq_kv_lens_tensor,
    seq_q_lens_addr,
    n_q_supers,
    n_qh,
    n_batch,
    cta_in_pair,
    leader_cta_id,
):
    """sg0 non-leader: minimal quiet (alloc + wait dealloc + free).
    sg1 non-leader: persistent loop forwarding mb_p_xfer_full to leader (P12).

    sg0 quiet (port of C++ lines 1049-1054):
        Just participates in TMEM alloc + named-barrier publish (sm warps
        read the published base ptr from peer's TMEM under cga2 collective
        MMA), then waits on mb_tmem_dealloc and frees.

    sg1 forwarder (port of C++ lines 1055-1093):
        Persistent tile loop — at iter scope, per kv_local:
          - arrive(mb_p_xfer_full[parity], P_XFER_TILE_BYTES, elect) — local mbar
          - wait(mb_p_xfer_full[parity], nlmma_state.phase) — local mbar
          - arrive_on_peer(mb_p_xfer_full[parity], leader_cta_id) — DSMEM forward
        Required because BMM2's collective mma_ss reads BOTH peers' P SMEM via
        crossbar; leader's local mbar only sees its own cross-sg sg0 partner's
        bytes, so non-leader must DSMEM-arrive on leader after observing own bytes.
    """
    # All-lanes warp-collective tmem_alloc (no elect_sync gating).
    tmem_alloc(tmem_ptr_i32, LAYOUT.TOTAL_COLS, CTA_GROUP_KIND, is_exclusive=True)
    # Match leader's named-barrier arrive count (lead is +1 on barrier_id=1).
    nvvm.barrier_cta_arrive(1, 32 * (CFG.SOFTMAX_WG_WARPS + 1))

    # sg0 non-leader is quiet (just wait dealloc); sg1 non-leader runs the
    # persistent P12 forwarder loop.  `return` is forbidden inside @cute.jit
    # (DSL gotcha), so we gate the forwarder on `is_sg1` and let both arms
    # fall through to the shared dealloc wait + free at the bottom.
    if is_sg1:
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

        if cutlass.const_expr(CFG.MASK_FLAGS == 0):
            kv_left = cutlass.Int32(0)
            kv_right = seqlen_kv // cutlass.Int32(CFG.TILE_N)
        else:
            eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
            eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
            bounds_init = _bounds_for_tile(q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx)
            kv_left = bounds_init.left
            kv_right = bounds_init.right

        nlmma_state = PipelineState.start(phase=0)

        while is_valid_tile > cutlass.Int32(0):
            read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE, predicated=PREDICATED_CREDIT_ARRIVE)
            elect_p = nvvm.elect_sync()  # K3: once per work item (the warp stays converged through the kv loop)

            if cutlass.const_expr(CFG.MASK_FLAGS != 0) and (kv_right <= kv_left):
                pass
            else:
                for _kv in cutlass.range(kv_left, kv_right, 1, unroll=1):
                    # Arm own expect_tx for P-bytes delivered by cross-sg sg0
                    # partner (via DSMEM bulk_copy).  Wait local mbar
                    # (init = ONE_LANE — own arrive only).
                    bars.mb_p_xfer_full[nlmma_state.idx].arrive(n_bytes=pXferBytes, pred=elect_p)
                    bars.mb_p_xfer_full[nlmma_state.idx].wait(nlmma_state.phase, spin=SPIN_RING_WAITS)
                    cur_parity = nlmma_state.idx
                    nlmma_state = advance(nlmma_state, CFG.XFER_STAGES)
                    # DSMEM-arrive on leader's mb_p_xfer_full[parity] — leader's
                    # init = CTA_MMA (own + this forwarded arrive), so wait
                    # flips only when both peers' bytes have landed (P12).
                    bars.mb_p_xfer_full[cur_parity].arrive_on_peer(leader_cta_id, pred=elect_p)

            nvvm.bar_warp_sync(cute.arch.FULL_MASK)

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
            if cutlass.const_expr(CFG.MASK_FLAGS != 0):
                eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
                eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
                bounds_next = _bounds_for_tile(q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx)
                kv_left = bounds_next.left
                kv_right = bounds_next.right

    bars.mb_tmem_dealloc.wait(cutlass.Int32(0))
    tmem_dealloc(tmem_ptr_i32, LAYOUT.TOTAL_COLS, CTA_GROUP_KIND)


# ============================================================================
# TMA-LDG warp group — sg-conditional Q+K (sg0) or V (sg1).
# Port of C++ tmaldg_warp_group (prefill_sdpa_d512_mxfp8.cu:1241-1385).
# ============================================================================
@cute.jit
def _tmaldg_warp_group(
    is_sg0,
    is_sg1,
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
):
    """sg0: Q + K TMA-LDG (+ SF Q + SF K).  sg1: V TMA-LDG (+ SF V).

    Both sgs decode the persistent-tile scheduler payload.  Leader of each
    pair issues expect_tx for the collective TMA byte count; both peers
    issue the cta_group::2 multicast TMA (mcast_mask bits = bit_per_peer).

    sg0 (port of C++ d512_mxfp8.cu sg0 tmaldg lines):
        Per tile, if n_kv > 0:
            wait(q_empty, q_empty_phase); leader arrive_expect_tx(q_full,
                qBytes + Q_SF_EXPECT_BYTES);
            tma_load_tile(sQ[0],    q_gmem,    q_full, multicast).
            tma_load_tile(sQ_SF[0], q_sf_gmem, q_full, tma_mcast_mask).
            For each kv:
              wait(k_empty[stage]); leader arrive_expect_tx(k_full[stage],
                  kBytes + K_SF_EXPECT_BYTES);
              tma_load_tile(sK[stage], ...).
              tma_load_tile(sK_SF[stage].shifted(k_sf_peer_off), ..., mcast=sf_mcast_mask).
        q_empty pre-armed via q_empty_state=1.

    sg1 (port of C++ d512_mxfp8.cu sg1 tmaldg lines):
        Per tile, if n_kv > 0, per kv:
          wait(v_empty[stage]); leader arrive_expect_tx(v_full[stage],
              vBytes + V_SF_EXPECT_BYTES);
          tma_load_tile(sV[stage], ...).
          for j in SF_NUM_BLOCKS_V//CTA_MMA: per-N-block SF V load at the
              INTERLEAVED SMEM offset (smem_blk = cta_in_pair + j*CTA_MMA),
              reading GMEM N-block (cta_in_pair*blocks_per_peer + j),
              mcast=sf_mcast_mask.  Produces SMEM SF V layout [N0,N2,N1,N3]
              so the cga2 BMM2 per-peer +1-block SF auto-shift lines up.
        Note: SF K / SF V are multicast-full within the sg pair (sf_mcast_mask
        = 0x3 for sg0 pair, 0xC for sg1 pair).  SF Q is per-CTA along M (each
        sg0 peer holds 2 KiB; collective cta_group::2 splits M).

    Both sgs drain trailing K/V/Q empty arrives at end-of-kernel under cga2.
    """
    q_empty_phase = cutlass.Int32(1)  # pre-armed (iter-0 wait passes)
    kv_state = PipelineState.start(phase=1)

    tma_q = GmemTileTma(tma_q_desc)
    tma_k = GmemTileTma(tma_k_desc)
    tma_v = GmemTileTma(tma_v_desc)
    tma_q_sf = GmemTileTma(tma_q_sf_desc)
    tma_k_sf = GmemTileTma(tma_k_sf_desc)
    tma_v_sf = GmemTileTma(tma_v_sf_desc)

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

    is_valid_tile = cutlass.Int32(1)
    sched_state = PipelineState.start()

    # Per-peer K row offset (sg0 only — sg1's V offset is along d_v).
    K_ROW_OFFSET_PEER = cta_in_pair * cutlass.Int32(CFG.TILE_N // CFG.CTA_MMA)
    # Per-peer V d_v offset (sg1 only — sg0's K offset is along seq).
    V_COL_OFFSET_PEER = cta_in_pair * cutlass.Int32(CFG.TILE_O // CFG.CTA_MMA)

    # ---- SF per-peer split (cga2: each pair-peer loads HALF, multicasts to
    # both via sf_mcast_mask so each peer's SMEM accumulates the full SF tile).
    # SF SMEM dst offset (bytes) + SF GMEM row coordinate, both keyed on
    # cta_in_pair.  Mirrors d256_mxfp8.py:588-595.  SF Q is per-CTA along M
    # (collective TMA splits M), so no peer offset.
    SF_TMA_ROW_BYTES_K = 128
    K_SF_BYTES_PER_PEER = SF_SMEM_SIZE_K // CFG.CTA_MMA
    K_SF_ROWS_PER_PEER = K_SF_BYTES_PER_PEER // SF_TMA_ROW_BYTES_K
    k_sf_peer_off = cta_in_pair * cutlass.Int32(K_SF_BYTES_PER_PEER)
    k_sf_peer_row = cta_in_pair * cutlass.Int32(K_SF_ROWS_PER_PEER)
    # SF V is loaded per-D-plane (interleaved into SMEM); the plane is TMA dim2
    # of the D-plane-major V SF descriptor built in _host.
    n_kh = n_qh // qh_per_kh

    while is_valid_tile > cutlass.Int32(0):
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE, predicated=PREDICATED_CREDIT_ARRIVE)
        lead_elect = is_leader & nvvm.elect_sync()  # K3: once per work item (tma_load_tile keeps its own internal elect)

        # n_kv > 0 gate at MASK_NONE collapses to "always" since kv_right > 0.
        if cutlass.const_expr(CFG.MASK_FLAGS != 0) and (kv_right <= kv_left):
            pass
        else:
            if is_sg0:
                # ---- sg0: Q (one-shot per tile) + K_ring ----------------
                bars.mb_tma_q_empty.wait(q_empty_phase, spin=SPIN_RING_WAITS)
                q_empty_phase = q_empty_phase ^ cutlass.Int32(1)
                # Leader expect_tx = collective Q TMA bytes + collective SF Q
                # bytes (both route to leader's mbar under cga2 tensor TMA, P9).
                bars.mb_tma_q_full.arrive(n_bytes=qTmaTransactionBytes + Q_SF_EXPECT_BYTES, pred=lead_elect)
                tma_load_tile(
                    sQ[0],
                    tma_q(cutlass.Int32(0), head_idx, q_row_base + q_seq_off, tma_batch),
                    bars.mb_tma_q_full.smem_ptr,
                    cta_group=CFG.CTA_MMA,
                    mcast_mask=None,
                )
                # SF Q — collective along M (cta_group::2 splits M between sg0
                # peers); rides mb_tma_q_full.  q_sf_tile_base = q_super_idx
                # (TILES_Q=1 ⇒ q_row_base // TILE_M == q_super_idx).
                q_sf_tile_base = q_row_base // cutlass.Int32(CFG.TILE_M)
                tma_load_tile(
                    sQ_SF[0],
                    tma_q_sf(cutlass.Int32(0), cu_sf_q_base + q_sf_tile_base, head_idx, tma_batch, coord_0=cutlass.Int32(0)),
                    bars.mb_tma_q_full.smem_ptr,
                    cta_group=CFG.CTA_MMA,
                    mcast_mask=None,
                )

                for kv_loop in cutlass.range(kv_left, kv_right, 1, unroll=1):
                    kv_row_base = kv_loop * cutlass.Int32(CFG.TILE_N)
                    bars.mb_tma_k_empty[kv_state.idx].wait(kv_state.phase, spin=SPIN_RING_WAITS)
                    bars.mb_tma_k_full[kv_state.idx].arrive(n_bytes=kTmaTransactionBytes + K_SF_EXPECT_BYTES, pred=lead_elect)
                    tma_load_tile(
                        sK[kv_state.idx],
                        tma_k(cutlass.Int32(0), kv_head_idx, kv_row_base + K_ROW_OFFSET_PEER + kv_seq_off, tma_batch),
                        bars.mb_tma_k_full[kv_state.idx].smem_ptr,
                        cta_group=CFG.CTA_MMA,
                        mcast_mask=None,
                    )
                    # SF K — per-peer half (contract-dim, not interleaved);
                    # sf_mcast_mask (=0x3, sg0 pair) gives each peer the full
                    # SF K.  Rides mb_tma_k_full.  Mirror d256_mxfp8.py:669-674.
                    tma_load_tile(
                        sK_SF[kv_state.idx].shifted(k_sf_peer_off),
                        tma_k_sf(k_sf_peer_row, cu_sf_k_base + kv_loop, kv_head_idx, tma_batch, coord_0=cutlass.Int32(0)),
                        bars.mb_tma_k_full[kv_state.idx].smem_ptr,
                        cta_group=CFG.CTA_MMA,
                        mcast_mask=sf_mcast_mask,
                    )
                    kv_state = advance(kv_state, CFG.STAGES_KV)
            else:
                # ---- sg1: V_ring only -----------------------------------
                # V split along d_v: per-CTA inner = TILE_O / CTA_MMA.  the pre-upstream DSL
                # TMA descriptors are element-typed so the per-peer offset
                # is in elements (NOT bytes — C++ uses bytes because its
                # TMA descriptors are UINT8-typed).
                for kv_loop in cutlass.range(kv_left, kv_right, 1, unroll=1):
                    kv_row_base = kv_loop * cutlass.Int32(CFG.TILE_N)
                    bars.mb_tma_v_empty[kv_state.idx].wait(kv_state.phase, spin=SPIN_RING_WAITS)
                    bars.mb_tma_v_full[kv_state.idx].arrive(n_bytes=vTmaTransactionBytes + V_SF_EXPECT_BYTES, pred=lead_elect)
                    tma_load_tile(
                        sV[kv_state.idx],
                        tma_v(V_COL_OFFSET_PEER, kv_head_idx, kv_row_base + kv_seq_off, tma_batch),
                        bars.mb_tma_v_full[kv_state.idx].smem_ptr,
                        cta_group=CFG.CTA_MMA,
                        mcast_mask=None,
                    )
                    # SF V — INTERLEAVED per-N-block loads.  cga2 BMM2 reads the
                    # 4 SF V N-blocks as [N0,N2,N1,N3] in SMEM: BMM2 call c reads
                    # leader's N-block c and (via the cga2 +1-block SF auto-shift)
                    # the peer's N-block c, which must be d_v block c+2.  So each
                    # sg1 peer p loads its 2 GMEM N-blocks {2p, 2p+1} into SMEM
                    # blocks {p, p+CTA_MMA}.  Multicast (sf_mcast_mask=0xC) so both
                    # sg1 peers' SMEM accumulate all 4 blocks.  C++ :1574-1616.
                    for _j in cutlass.range_constexpr(SF_NUM_BLOCKS_V // CFG.CTA_MMA):
                        gmem_blk = cta_in_pair * cutlass.Int32(SF_NUM_BLOCKS_V // CFG.CTA_MMA) + cutlass.Int32(_j)
                        smem_blk = cta_in_pair + cutlass.Int32(_j * CFG.CTA_MMA)
                        tma_load_tile(
                            sV_SF[kv_state.idx].shifted(smem_blk * cutlass.Int32(SF_BYTES_PER_BLOCK)),
                            tma_v_sf(cutlass.Int32(0), gmem_blk, cu_sf_k_base + kv_loop, tma_batch * n_kh + kv_head_idx, coord_0=cutlass.Int32(0)),
                            bars.mb_tma_v_full[kv_state.idx].smem_ptr,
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
        cu_sf_q_base, cu_sf_k_base = _thd_sf_tile_bases(seq_kv_lens_tensor, batch_idx, n_batch)
        is_valid_tile = nxt_v & cutlass.Int32(1)
        sched_state = advance(sched_state, CFG.SCHEDULER_STAGES)
        if cutlass.const_expr(CFG.MASK_FLAGS != 0):
            eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
            eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
            bounds_next = _bounds_for_tile(q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx)
            kv_left = bounds_next.left
            kv_right = bounds_next.right

    # cga2: drain trailing K/V/Q empty arrives so SMEM isn't torn down while
    # leader's multicast commits are still in-flight.
    if cutlass.const_expr(CFG.CTA_MMA == 2):
        if is_sg0:
            for _ks in cutlass.range_constexpr(CFG.STAGES_KV):
                bars.mb_tma_k_empty[kv_state.idx].wait(kv_state.phase)
                kv_state = advance(kv_state, CFG.STAGES_KV)
            bars.mb_tma_q_empty.wait(q_empty_phase)
        else:
            for _ks in cutlass.range_constexpr(CFG.STAGES_KV):
                bars.mb_tma_v_empty[kv_state.idx].wait(kv_state.phase)
                kv_state = advance(kv_state, CFG.STAGES_KV)
        nvvm.bar_warp_sync(cute.arch.FULL_MASK)


# ============================================================================
# TMA-STG warp — sg1 only: O TMA store + LSE write back.
# Port of C++ tmastg_warp_group (prefill_sdpa_d512_mxfp8.cu:1392-1453).
# ============================================================================
@cute.jit
def _tmastg_warp_group(
    is_sg1,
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
    """sg1: persistent O-store + per-chunk mb_tma_o_empty drain.

    sg0 has no store work and does not enter the scheduler loop. It is not
    counted in READ_TILE_ARRIVERS, so it must not consume scheduler responses.

    sg1 TMASTG (port of C++ lines 1430-1467):
        Per tile:
          - read_tile_id_arrive on the scheduler's read_tile_id mbar.
          - O_STORE_STREAM=True: for each chunk c in [0, N_O_CHUNKS):
              wait(mb_tma_o_full[c], epilogue_state), then IMMEDIATELY issue the
              _O_SUBTILES_PER_CHUNK TMA-O subtile store(s) of chunk c
              (tile_dsl.tma.tma_store_subtile) -- the store streams behind the epilogue.
            O_STORE_STREAM=False: wait every chunk, then
              tma_store_tile(sO[0], o_gmem(0, q_row_coord, head_idx, batch_idx)).
          - tma_store_commit; tma_store_wait(0)  (ONE bulk group per tile either way).
          - arrive(mb_tma_o_empty).
          - Flip epilogue_state.
    """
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
    # sg0 does not store O or contribute scheduler read credits. It must not
    # observe the ring: the credited roles could reuse its slot twice before
    # this idle warp consumes a response, losing the terminal phase.
    is_valid_tile = cutlass.Int32(is_sg1)
    sched_state = PipelineState.start()

    while is_valid_tile > cutlass.Int32(0):
        # Only sg1 consumes scheduler responses and returns their read credit.
        if is_sg1:
            read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE, predicated=PREDICATED_CREDIT_ARRIVE)

            # Both sg1 peers issue the O TMA store with their own q_row_coord —
            # cga2 splits C along M, so leader writes rows [0:128] and peer
            # writes [128:256].
            if cutlass.const_expr(O_STORE_STREAM):
                # Streamed store: the GMEM slice is built ONCE per tile, BEFORE the chunk loop (a Python ternary:
                # only the chosen arm is evaluated at trace time).  THD: this batch's pre-built descriptor (base at the
                # sequence's packed row, seq extent = S_q_b → box past S_q_b OOB-clipped); q_row_coord sequence-local;
                # batch coord → 0.  Building the slice is pointer arithmetic only (tma_slice_runtime_desc constructs a
                # record and touches no memory), so it is safe on a DEAD unit too -- the acquire + the stores are what
                # the dead-unit guard inside the chunk loop skips.
                q_row_coord = q_super_idx * cutlass.Int32(CFG.TILES_Q * CFG.TILE_M)
                o_slice = (
                    tma_slice_runtime_desc(
                        (o_desc_words.iterator.raw_ptr() + batch_idx * cutlass.Int32(_TENSOR_MAP_QWORDS)).tospace(cutlass.AddressSpace.generic),
                        cutlass.Int32(0),
                        head_idx,
                        q_row_coord,
                        cutlass.Int32(0),
                    )
                    if cutlass.const_expr(CFG.THD_VARLEN)
                    else tma_o(cutlass.Int32(0), head_idx, q_row_coord, batch_idx)
                )
            # Wait every chunk of O ready -- and, under O_STORE_STREAM, issue chunk c's subtile store(s) right behind
            # its wait: the compute group's fence_proxy + all-thread arrive on mb_tma_o_full[c] published that 128 B
            # column range of every row to the async proxy, so the store of subtile c streams behind the epilogue while
            # the later chunks are still being written.  The THD descriptor acquire fires on the FIRST subtile of the
            # tile only, exactly as the library's whole-tile store fences once before its subtile loop.
            for chunk in cutlass.range_constexpr(N_O_CHUNKS):
                bars.mb_tma_o_full[chunk].wait(o_full_phase)
                if cutlass.const_expr(O_STORE_STREAM):
                    if cutlass.const_expr(CFG.THD_VARLEN):
                        # THD DEAD unit (batch_idx == n_batch, the over-launched persistent grid's sentinel): no O rows
                        # exist and descriptor slot n_batch is never built, so skip only the store (its acquire included)
                        # -- the chunk waits and the commit / drain / mb_tma_o_empty protocol below still run, exactly
                        # as the whole-tile form's guard around its whole-tile store.
                        if batch_idx < n_batch:
                            for j in cutlass.range_constexpr(_O_SUBTILES_PER_CHUNK):
                                tma_store_subtile(sO[0], o_slice, chunk * _O_SUBTILES_PER_CHUNK + j, acquire=(chunk == 0 and j == 0))
                    else:
                        for j in cutlass.range_constexpr(_O_SUBTILES_PER_CHUNK):
                            tma_store_subtile(sO[0], o_slice, chunk * _O_SUBTILES_PER_CHUNK + j, acquire=(chunk == 0 and j == 0))
            if cutlass.const_expr(not O_STORE_STREAM):
                # Whole-tile form (VERBATIM, incl. statement order): after every chunk is ready, ONE whole-tile store.
                q_row_coord = q_super_idx * cutlass.Int32(CFG.TILES_Q * CFG.TILE_M)
                if cutlass.const_expr(CFG.THD_VARLEN):
                    # THD: store through this batch's pre-built descriptor (base at
                    # the sequence's packed row, seq extent = S_q_b → box past S_q_b
                    # OOB-clipped).  q_row_coord sequence-local; batch coord → 0.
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
            # ONE bulk group per tile: cp.async.bulk.commit_group batches every prior uncommitted bulk op of this thread
            # (the N_O_CHUNKS streamed subtile stores, or the whole-tile store); wait_group.read 0 drains its SMEM reads
            # BEFORE mb_tma_o_empty releases sO to the next tile's epilogue.
            tma_store_commit()
            tma_store_wait(0)

            bars.mb_tma_o_empty.arrive()
            nvvm.bar_warp_sync(cute.arch.FULL_MASK)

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


# ============================================================================
# Host launcher.
# ============================================================================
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
    # FROST's MXFP8 ABI puts amax_o RIGHT AFTER lse (position 9).
    amax_o_tensor: cute.Tensor,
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
    # this kernel declines.  They MUST sit after seq_q_lens_addr: the adapter
    # passes seq_q_lens positionally for the d256 quantized ABI, so an SF total
    # in that slot would swallow it.
    total_q_sf_tiles: cutlass.Int32 = 0,
    total_kv_sf_tiles: cutlass.Int32 = 0,
    # FROST plans must run on the caller's stream (engine contract; there is a
    # dedicated stream-respect test).  Threaded exactly as the shipped
    # sm107/d128_fp8_multi_q/kernel.py sibling does.
    stream: _cuda_driver.CUstream = None,
) -> None:
    """MXFP8 host launcher — builds TMA descriptors for Q/K/V/O + SF tensors.

    THD/varlen: q/k/v/o/lse/SF are PACKED with batch dim 1; the SF descriptors use
    B=1 + total_*_sf_tiles (per-sequence-TILE-padded SF layout); O uses a per-batch
    descriptor array (build_thd_meta_o_descs_kernel)."""
    B, QH, KH, SQ, SKV, _ = problem_size

    # Tensors are [B, S, H, D] with stride_order=(3, 2, 1, 0); D is fastest.
    # Under cga2 K is split along seq (per-CTA box rows are TILE_N / CTA_MMA),
    # V is split along d_v (per-CTA inner is TILE_O / CTA_MMA).  O's TMA box
    # inner follows O's swizzle, NOT V's (V may drop to narrower under cga2).
    _O_GRANU_ELEMS = CFG.O_SWZ_BYTES // CFG.BPE_O
    qk_box_q = (1, CFG.TILE_M, 1, TMA_QK_GRANU_ELEMS)
    qk_box_k = (1, CFG.TILE_N // CFG.CTA_MMA, 1, TMA_QK_GRANU_ELEMS)
    vo_box_v = (1, CFG.TILE_N, 1, TMA_VO_GRANU_ELEMS)
    vo_box_o = (1, CFG.TILE_M, 1, _O_GRANU_ELEMS)
    stride_order = (3, 2, 1, 0)

    # SF TMA box layout — 5-D explicit (mirrors d256_mxfp8.py:1731-1759).
    SF_TMA_ROW_BYTES = 128
    SF_NUM_ROWS_Q = SF_SMEM_SIZE_Q // SF_TMA_ROW_BYTES
    SF_NUM_ROWS_K = SF_SMEM_SIZE_K // SF_TMA_ROW_BYTES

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

    # SF TMA descriptors — 5-D explicit layout.  Per-tile bytes packed
    # contiguously per (batch, head, tile).  Mirrors d256_mxfp8.py:1737-1765.
    sq_sf_tiles = (SQ + CFG.TILE_M - 1) // CFG.TILE_M
    skv_sf_tiles = (SKV + CFG.TILE_N - 1) // CFG.TILE_N
    # Dense: per-batch tile counts (SQ/TILE_M, SKV/TILE_N), B-extent = B.  THD:
    # the SF tensor is PACKED (batch dim 1) and per-sequence-TILE-padded, so the
    # descriptor uses num_tiles = total_*_sf_tiles (Σ_b ceil(S/TILE)) and B = 1.
    # _B_SF folds to the const 1 under THD so the descriptor's batch extent is correct.
    _B_SF = 1 if cutlass.const_expr(CFG.THD_VARLEN) else B
    _q_sf_num_tiles = total_q_sf_tiles if cutlass.const_expr(CFG.THD_VARLEN) else sq_sf_tiles
    _kv_sf_num_tiles = total_kv_sf_tiles if cutlass.const_expr(CFG.THD_VARLEN) else skv_sf_tiles

    def _build_sf_desc(sf_tensor, num_tiles, sf_smem_size, num_rows_box, num_heads):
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
                _B_SF,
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

    tma_q_sf_desc = _build_sf_desc(sf_q_tensor, _q_sf_num_tiles, SF_SMEM_SIZE_Q, SF_NUM_ROWS_Q, QH)
    # SF K is per-CTA along the contract dim — each sg0 peer gets half (cga2),
    # box has SF_NUM_ROWS_K / CTA_MMA rows; kernel offsets by cta_in_pair.
    tma_k_sf_desc = _build_sf_desc(sf_k_tensor, _kv_sf_num_tiles, SF_SMEM_SIZE_K, SF_NUM_ROWS_K // CFG.CTA_MMA, KH)
    # SF V is the COLUMNWISE (transposed-operand) quantization, and its GMEM
    # layout is NOT the per-tile-contiguous one Q/K use.  The F8_128x4 atom rule
    # is applied to the transposed scale matrix [D, S/32], so the atom grid is
    # (D/128) x (b*KH*S/128) laid out ROW-MAJOR -- the D-block index is the
    # OUTER one, and the SF_NUM_BLOCKS_V D-planes are separated by a whole plane
    # of `v_sf_groups` atoms, a stride that GROWS WITH S.  Q/K are rowwise:
    # their atom grid is (b*QH*S/128) x (D/128), so THEIR D-blocks are per-tile
    # contiguous and _build_sf_desc is right for them.
    #
    # At d=128 there is exactly ONE D-plane, so the two layouts coincide -- which
    # is why the d128 MXFP8 sibling passes with the per-tile form.  d256 was
    # correct at S=128 (one KV tile => one group) and wrong from S=256 on until
    # this was fixed; the same defect lives here at 4 planes.  Mirrors
    # sm100/d256_mxfp8_single_q/kernel.py's dense/THD stride split.
    #
    # Box = ONE D-plane: each sg1 peer issues SF_NUM_BLOCKS_V/CTA_MMA per-plane
    # loads at INTERLEAVED SMEM offsets (see the loop in _tmaldg_warp_group), so
    # the plane is a COORD here, not part of the box.
    _v_sf_groups = cutlass.Int64(_B_SF) * cutlass.Int64(KH) * _kv_sf_num_tiles
    if cutlass.const_expr(CFG.THD_VARLEN):
        # THD packs all D-planes of a (head, sequence tile) contiguously.
        _v_plane_stride_16 = SF_BYTES_PER_BLOCK // 16
        _v_tile_stride_16 = SF_SMEM_SIZE_V // 16
    else:
        _v_plane_stride_16 = (_v_sf_groups * SF_BYTES_PER_BLOCK) // 16
        _v_tile_stride_16 = SF_BYTES_PER_BLOCK // 16
    tma_v_sf_desc = tmap.create_tensor_map_tiled(
        global_address=cutlass.Int64(sf_v_tensor.iterator.toint()),
        dtype=cutlass.Uint8,
        global_dims=[
            SF_TMA_ROW_BYTES,
            SF_BYTES_PER_BLOCK // SF_TMA_ROW_BYTES,
            SF_NUM_BLOCKS_V,
            _kv_sf_num_tiles,
            KH * _B_SF,
        ],
        global_strides=[
            SF_TMA_ROW_BYTES // 16,
            _v_plane_stride_16,
            _v_tile_stride_16,
            cutlass.Int64(_kv_sf_num_tiles) * _v_tile_stride_16,
        ],
        box_dims=[SF_TMA_ROW_BYTES, SF_BYTES_PER_BLOCK // SF_TMA_ROW_BYTES, 1, 1, 1],
        swizzle=tmap.TensorMapSwizzle.none,
        l2_promotion=tmap.TensorMapL2Promotion.l2_128b,
    )

    # Each cluster (CGA_M = 4 CTAs; CTA_MMA = 2 sg pairs collectively share Q)
    # covers CGA_TILE_M = TILES_Q * TILE_M * CTA_MMA = 256 Q rows.  grid_x
    # must scale by CGA_M (cluster x-dim) so the cluster shape divides the
    # grid — for non-dsv4 flavors CGA_M == CTA_MMA and this collapses to the
    # historical formula.  Mirrors C++ runner
    # (the pre-upstream host runner).
    rows_per_cluster = CGA_TILE_M
    q_clusters = (SQ + rows_per_cluster - 1) // rows_per_cluster
    grid_q_supers = q_clusters * CFG.CGA_M
    # n_q_supers passed to kernel is the LOGICAL q-tile count (not the grid x
    # span).  For SCHED_LPT it's `q_clusters * CTA_MMA` (each cluster owns
    # CTA_MMA rows of distinct q_super_idx values); for NATURAL the kernel
    # reads bidx directly so this value is unused.
    q_supers = q_clusters * CFG.CTA_MMA
    if cutlass.const_expr(CFG.THD_VARLEN):
        # THD: build the per-batch O descriptor array (reuse tma_o_desc over the
        # packed [1,T,QH,D_v] O as base), then launch the exact flat
        # batch-outermost grid (n_thd_units host-computed); grid_x = units*CGA_M.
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
        grid_shape = (grid_q_supers, QH, B) if cutlass.const_expr(CFG.SCHEDULER_POLICY == SCHED_NATURAL) else (grid_q_supers * QH * B, 1, 1)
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
    ).launch(
        # cluster = (CGA_M, CGA_N, 1) = (4, 1, 1) under dsv4.
        grid=grid_shape,
        block=[CFG.THREADS_PER_CTA, 1, 1],
        cluster=(CFG.CGA_M, CFG.CGA_N, 1),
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
) -> Callable:
    """Compile the pointer host for existing native scalar-output MXFP8 shapes."""
    cache_key = _template_key(globals(), locals(), "compile_prepared")
    from cudnn.sdpa.fwd.kernels._mxfp8_host import LSE_KINDS, compile_host

    if CFG.THD_VARLEN or CFG.SPLIT_KV > 1 or CFG.PACK_GQA:
        raise NotImplementedError("prepared SM107 MXFP8 serves existing dense unsplit, unpacked plans")
    if getattr(CFG, "O_BLOCK_SCALE", 0) or getattr(CFG, "PV_BF16", False) or getattr(CFG, "EPILOGUE_GATE", 0):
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
        static_lse_strides=static_lse_strides,
        partial_slot=False,
        thd_slots=False,
        has_amax=has_amax,
        optional_amax=False,
    )
