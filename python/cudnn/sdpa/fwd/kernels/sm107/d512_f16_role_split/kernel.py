# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Rubin SM107 DSv4 SDPA prefill — d_qk = d_v = 512, FP16/BF16.

THD / varlen (``CFG.THD_VARLEN=1``, the pre-upstream packed-varlen entry point) is supported (f16/bf16): packed ``[1,T,H,D]``
Q/K/V + per-sequence ``cu_seqlens`` coord offset, per-batch O TMA-descriptor
array (the shared pre-upstream THD helper), flat batch-outermost grid,
packed ``[1,QH,T]`` LSE.  The dense ``[B,S,H,D]`` path is byte-identical.

Python port (from the pre-upstream DSL) of the C++ Rubin baseline
``kernels/c++/sm107/sdpa/prefill/prefill_sdpa_d512_f16.cu`` — same kernel,
different language.  Pipeline shape, TMEM/SMEM layout, barrier inventory,
scheduler, warp dispatch, and register split mirror the C++ source 1:1 --
with one deliberate departure: under ``CORR_READY_BEFORE_DONE`` the sg1
correction releases O to BMM2(i) BEFORE BMM2(i-1) completes on every iteration
where no lane of the warp rescales (the C++ :839-848 waits first).

Pipeline shape (cluster (4, 1, 1) = two cga2 sub-groups):
  sg0 (CTAs 0, 1):  TMA-LDG Q + K_ring; BMM1 = Q*K^T → S_acc; streaming
                    softmax; ship alpha + P + stats to sg1 via DSMEM.
  sg1 (CTAs 2, 3):  TMA-LDG V_ring; recv alpha + P + stats via DSMEM;
                    correction (apply alpha to O TMEM); BMM2 = P*V^T → O;
                    epilogue normalize + fp32→half cast + TMA-STG O + LSE.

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
"""

from cudnn.frost.compiled_cache import compile_cached as _compile_cached, template_key as _template_key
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
from cudnn.sdpa.fwd.config_common import TemplateParams
from cudnn.sdpa.fwd.kernels.sm107.d512_f16_role_split.config import make_cfg_d512

TEMPLATE_NAME = "prefill_d512_f16"

PARAMS: TemplateParams = globals().get("FROST_TEMPLATE_PARAMS", TemplateParams())
CFG, _TMA = make_cfg_d512(PARAMS)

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
# Measured (with the predicated credit arrive): +1.1 / +1.6 % @ S=8K dense / causal (H128), +0.2 % @32K H64 (noise);
# the weakest case of the opt-in set: either setting is acceptable if a re-measure reads inside control.
SPIN_RING_WAITS: bool = True
# O TMA-store ISSUE form -- ONE module constant per sm107 d512 kernel, like SPIN_RING_WAITS (never a literal at a call site).
# True = STREAM the store: the sg1 TMA-STG warp issues the TMA-O subtile(s) of chunk c (``tile_dsl.tma.tma_store_subtile``)
# right after ``mb_tma_o_full[c]`` completes, so the per-CTA O store (TILE_M x TILE_O x BPE_O) is spread over the epilogue --
# the TMA engine is idle then and the V ring is full -- instead of being queued as ONE N_O_CHUNKS-subtile burst after the
# LAST chunk, where it sits ahead of the next work item's V ring loads in the SM's in-order TMA engine and starves BMM2.  The
# per-work-item cost is the store's ENGINE occupancy, not its HBM bytes (MEASURED on the d512 MXFP8 sibling, whose
# ``_tmastg_warp_group`` is this same cga4x1 role-split, 2026-09-23, 204-SM Rubin, B=1 H_Q=64 H_KV=1 S_Q=16K bf16-O dense:
# deleting the store alone is +11.2 % of time @ S_KV=8192, redirecting the SAME store to one L2-resident tile is -0.1 %).
# MEASURED there with O_EPI_PIPELINE (A/B/A x3, 100 iters, controls <= 0.03 %, 212-SM Rubin at 2376 MHz): +16.32 / +16.52 /
# +5.89 / +0.50 % of time at S_KV = 512 / 1024 / 2048 / 8192; stream alone +15.98 / +14.78 / +1.63 % @ 512 / 1024 / 8192.
# THIS kernel's own A/B is owed -- the port is bitwise-gated (O / LSE) but unmeasured here.
# False = the whole-tile form (wait all N_O_CHUNKS, then one ``tma_store_tile``), kept verbatim so the base is one flip away.
# Both forms issue ONE bulk group per tile (one commit + one wait_group.read 0 + one ``mb_tma_o_empty`` arrive); every
# mbarrier op, its order and its count are identical.  Both arms trace: the constant is the A/B lever, pinned by
# test_sm107_d512_o_store_levers_are_module_constants / test_sm107_d512_o_store_path_sass_pins.
O_STORE_STREAM: bool = True
# sg1 O epilogue form -- the second lever, same discipline.  True = software-pipelined TMEM readout + dead-row fast path.
# ``tcgen05.wait::ld`` lowers to NO SASS instruction (LDTM destinations are scoreboarded), but the classic PTX order per O
# block -- ld -> wait -> ALU -> STS -> [fence.proxy.async -> mbarrier.arrive per 128-B chunk] -> ld -- pins the next chunk's
# LDTM behind the previous chunk's fence + arrive (ptxas hoists a tcgen05.ld over ALU, never over the fence / arrive), so
# every one of the N_O_CHUNKS chunks per tile starts with a fully exposed TMEM load latency.  The pipelined form issues the
# tcgen05.ld batch of chunk c+1 right after the wait that completes chunk c, BEFORE chunk c's ALU / STS / fence / arrive, so
# the next wait finds it landed.  A batch is sized by REGISTERS, 64 fp32 per lane (2 batches live = 128): one 128-B chunk
# (2 blocks of 32) at a half-precision O, HALF a chunk (1 block of 64) at an FP8 O -- a 2-block batch there is 256 live
# registers and spills (MEASURED sm_107a, E4M3 O: REG 255, STACK 512, 192 STL / 332 LDL); live fp32 load registers = 2 x 64.  The dead-row fast path is one warp-uniform ``vote.any(_row_empty)`` per tile: when no lane of
# the warp holds a dead row (every lane on a dense tile) the per-element ``select(_row_empty, 0, x)`` are ``x`` and are
# skipped; the slow arm keeps the selects verbatim (never ``* 0``, sdpa-invariants.md s2).  The branch encloses ALU + STS
# only -- never a tcgen05.ld (.sync.aligned) -- and it is what PINS the early issue: without it ptxas sinks the load batch
# back to its consumers, so the fast path and the pipelining are ONE lever, not two.  Numerics are bit-identical by
# construction (same multiply, same select, same pack, same store offsets, same chunk arrive
# order); no barrier count or order changes.  MEASURED on the MXFP8 sibling on top of O_STORE_STREAM (212-SM Rubin): +1.7 pt
# of time @ S_KV=1024, one LSB @512, -1.1 pt @8192 (+0.50 % vs +1.63 % stream alone); this kernel's A/B is owed with the
# one above.  False = the classic per-block body (ld -> wait -> convert -> store -> chunk arrive), verbatim.
O_EPI_PIPELINE: bool = True
# sg1 correction hand-off -- the third lever, same discipline.  True = BALLOT-FIRST release: on a KV iteration where the
# correction's ``vote.all(alpha == 1)`` says no lane of this warp rescales, the warp arrives BOTH ``mb_bmm2_ready`` half slots
# BEFORE it waits ``mb_bmm2_done[i-1]``; the wait itself stays unconditional and single-site (one ring wait per iteration
# either way), it only moves behind the fast-arm arrives.  Why that is legal: on such an iteration the correction writes
# NOTHING to O, so BMM2(i) has no data reason to wait for BMM2(i-1) -- consecutive ``tcgen05.mma`` from one thread into the
# same TMEM accumulator are ordered by the tensor pipe (the k-steps inside one ``mma_ss`` rely on exactly this), and its two
# N-halves target disjoint columns.  The wait exists only to order a RESCALE's ``tcgen05.st`` against BMM2(i-1), and the
# rescale arm keeps it: a warp that does rescale waits ``bmm2_done[i-1]`` first and arrives each half slot after that half's
# ``tcgen05_wait(STORE)``, verbatim.  The two arms are exclusive per warp on the warp-uniform ballot bit, so every lane
# arrives every slot exactly once per iteration: SUM(issuing lanes) = 4 warps x 32 lanes x 2 CTAs = 256 == init, unchanged;
# ``mb_alpha_xfer_empty`` (128) moves right behind the ballot in both arms (alpha is in a register the vote consumed).  What it
# removes is the per-iteration round trip commit(i-1) -> mbarrier -> 8-warp wake -> 256-lane cluster arrive -> leader wake
# before BMM2(i) can issue: MEASURED 0.24 us of sg1 tensor-pipe idle per KV iteration (1.103 vs the 0.862 us MMA floor,
# NCU_BF16.md s8), 15 % of a 4-tile item.  With bf16's RESCALE_THRESHOLD of 8 (log2 units) the fast arm runs on ~every
# in-loop iteration of ordinary data, so the standard bitwise gate does NOT exercise the slow arm -- the rescale-storm cells
# (K tile t scaled by 32**t; per-warp divergent arms) are the gate for it.  This DEPARTS from the C++ mirror
# (prefill_sdpa_d512_f16.cu:839-848 waits bmm2_done before the ballot).  MEASURED (fractal-ts2-128, 204 SMs, GPU 1, SM clock locked
# 2376 MHz, A/B/A x3, controls <= 0.05 %, 2026-09-29, vs the branch head, B=1 H_Q=64 H_KV=1 S_Q=16K d=512 bf16 dense): **+2.89 / +1.97 /
# +0.52 / +0.13 % of time at S_KV = 512 / 1024 / 2048 / 8192** (0.606 -> 0.589, 1.037 -> 1.017, 1.933 -> 1.923, 7.349 -> 7.340 ms),
# +0.72 % on the S_Q = S_KV = 8192 top_left + window-128 MQA shape (0.278 -> 0.276 ms, 2 LSB of the print).  The gain is a per-ITEM
# 0.1-0.2 us, not the per-iteration 0.24 us: at 8192 it is neutral, so the steady-state pacer is the softmax -> P-ring -> BMM2 chain,
# not this hand-off (frost_dev/results/d512_bf16_fixed_cost_2026-09-29/LEVERS_BF16.md "Results").  Bitwise vs the branch head on the
# 9-case gate + 12 owed / rescale-storm cells (K tile t x 32**t forces the slow arm on every iteration; per-warp divergent arms);
# 12 fresh-process launches, 0 hangs.  SASS: +2 USYNCS.ARRIVE, REG 205, 0 spills, no new wait instantiation.
# False = today's order (wait bmm2_done -> ballot -> [rescale half 1] -> alpha_empty -> ready[0] -> [rescale half 2] -> ready[1]),
# kept verbatim so the base is one flip away (cubin-md5-identical).
CORR_READY_BEFORE_DONE: bool = True
if not (isinstance(O_STORE_STREAM, bool) and isinstance(O_EPI_PIPELINE, bool) and isinstance(CORR_READY_BEFORE_DONE, bool)):
    raise TypeError(
        f"{__name__}: O_STORE_STREAM / O_EPI_PIPELINE / CORR_READY_BEFORE_DONE are bool module constants; "
        f"got {O_STORE_STREAM!r} / {O_EPI_PIPELINE!r} / {CORR_READY_BEFORE_DONE!r}"
    )
Cfg = type(CFG)
TMA_QK_ITERS = _TMA.QK_ITERS
TMA_VO_ITERS = _TMA.VO_ITERS
TMA_QK_GRANU_ELEMS = _TMA.QK_GRANU_ELEMS
TMA_VO_GRANU_ELEMS = _TMA.VO_GRANU_ELEMS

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
    scheduler_warp_loop_persistent,
    read_tile_id_arrive,
    read_clc_payload,
    SCHED_NATURAL,
    SCHED_LPT,
    SCHED_LPT_L2,
)
from cudnn.frost.tile_dsl.pointwise import (
    tmem_load_max_reduction_tile,
    row_reduction_pair,
    row_max_reduction,
    vec_scale_pair,
)
from cudnn.frost.tile_dsl.regtile import RegTile, vec_concat
from cudnn.frost.tile_dsl.mma import mma_ss, mma_ts_step
from cudnn.frost.tile_dsl.tma import (
    tma_load_tile,
    tma_store_tile,
    tma_store_subtile,
    tma_store_commit,
    tma_store_wait,
    tma_tensormap_acquire,
)
from cudnn.frost.tile_dsl.handles import MmaDesc, SmemTile, GmemTileTma, tma_slice_runtime_desc
from cudnn.frost.tile_dsl.tmem import tmem_alloc, tmem_dealloc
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
    sdpa_operand_tensors,
    KvLoopBounds,
    compute_kv_loop_bounds,
    lpt_tile_coords,
    make_sdpa_helpers,
    o_epilogue_convert_store,
    running_max_step_finite_sentinel,
)

# ----------------------------------------------------------------------------
# Storage dtype dispatch — folded at trace time on CFG.DTYPE_QKV.
# ----------------------------------------------------------------------------
if CFG.DTYPE_QKV == 2:
    STORAGE_DTYPE = cutlass.BFloat16
    P_STORAGE_DTYPE = cutlass.BFloat16
    MMA_KIND = nvvm.Tcgen05MMAKind.F16
    IS_TF32 = False
elif CFG.DTYPE_QKV == 3:
    STORAGE_DTYPE = cutlass.Float16
    P_STORAGE_DTYPE = cutlass.Float16
    MMA_KIND = nvvm.Tcgen05MMAKind.F16
    IS_TF32 = False
elif CFG.DTYPE_QKV == 4:
    # TF32 — see prefill_sdpa_f16.py for the deltas (V SWIZZLE_128B_ATOM_32B
    # SmemDesc+TMA, 1:1 P packing, BPE=4).  dsv4-specific: TILE_N=32 +
    # STAGES_KV=1 to fit the d=512 Q∪O union under the cap (config).
    STORAGE_DTYPE = cutlass.Float32
    P_STORAGE_DTYPE = cutlass.Float32
    MMA_KIND = nvvm.Tcgen05MMAKind.TF32
    IS_TF32 = True
else:
    raise ValueError(
        f"prefill_sdpa_d512_f16 (SM107): DTYPE_QKV={CFG.DTYPE_QKV} not supported " f"(expected 2=BF16, 3=FP16, or 4=TF32; FP8/MXFP8 ship in a separate kernel)"
    )
OUT_STORAGE_DTYPE = STORAGE_DTYPE

# softmax_scale_prefolded (graph.sdpa attn_scale_prefolded=True -> TemplateParams.softmax_scale_prefolded): the caller
# multiplied Q by attn_scale * log2(e), so the raw QK^T already sits in the log2 domain and the softmax traces no
# per-score scale -- the running max is the RAW tile max and the shift is `reg_S - m` (an FADD2 for the FFMA2 of the
# scaled chain; numerically neutral, the adapter pins scale_softmax_log2 to exactly 1.0 and the kernel ignores the
# argument).  Everything downstream of the shift -- alpha, the register row-sum, the (ell, max) ship to sg1, the sink
# fold, the LSE and STATS_LOG2 -- consumes the log2-domain max and is unchanged.  A fully-masked tile leaves the raw
# max exactly at the finite mask sentinel (== NEG_INF_F32); a tile that is dead AHEAD of the row's first live key is
# selected out of the running state by running_max_step_finite_sentinel on both chains (total_max kept at the
# sentinel, alpha = 1, shift 0 -> P = 0 on every column), the first live tile then starts the online softmax, and a
# row with no live key at all is overridden by the epilogue's _row_empty geometry select.  The sentinel is never
# multiplied under the fold, so the scaled-sentinel overflow the select also guards the other chain against
# (-FLT_MAX * scale_log2 -> -inf, P = NaN) cannot occur here.
SCALE_PREFOLDED = int(PARAMS.softmax_scale_prefolded)
if SCALE_PREFOLDED and IS_TF32:
    raise ValueError(
        "prefill_sdpa_d512_f16 (cc 10.7): softmax_scale_prefolded is wired for the BF16 / FP16 variants only (the TF32 variant applies the scale in-kernel)"
    )
# softmax_f16 (softmax_precision=HALF) is a quantized-kernel specialization: this body stores P in the input half
# format straight off the f32 exponent, so it carries no f16x2 exponent arm and the fused shift + convert never traces.
# The config backstop declines the knob for half inputs; the import-time check keeps a stale record from tracing the
# default chain under the request (a silent no-op).
if PARAMS.softmax_f16:
    raise ValueError("prefill_sdpa_d512_f16 (cc 10.7): softmax_f16 is a quantized-kernel (FP8 / MXFP8) specialization (half inputs run the f32 exponent)")
_FUSED_SHIFT_CVT = False


# ----------------------------------------------------------------------------
# Derived constants — mirror prefill_sdpa_d512_f16.cu:130-152.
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
# C++ prefill_sdpa_d512_f16.cu:97-98 — BPE factor is REQUIRED at f16 (per-CTA
# inner = 2 swizzle lines wide at d_v=512, not 1).
BMM2_V_NBLOCK_ADVANCE = CFG.TILE_N * (CFG.BMM2_N_PER_CALL // CFG.CTA_MMA) * CFG.BPE

# O store chunks (TMA-STG arrive granularity — 128 B per chunk).
N_O_CHUNKS = (CFG.TILE_O * CFG.BPE_O + 127) // 128  # 8 chunks @ d=512 f16
# Streamed O store (O_STORE_STREAM): chunk c = output columns [c * 128 // BPE_O, (c + 1) * 128 // BPE_O) of all TILE_M rows,
# published by the compute group's ``mb_tma_o_full[c]`` arrive (fence_proxy + arrive after its LAST epilogue block of that
# column range).  The TMA-O descriptor walks ``TMA_O_ITERS_HOST`` subtiles of ``TMA_O_GRANU_ELEMS_HOST`` = O_SWZ_BYTES // BPE_O
# columns each (SMEM stride TILE_M * granu = the epilogue's O_TMA_GRANU_ELEMS block stride), so chunk c covers subtiles
# [c * _O_SUBTILES_PER_CHUNK, (c + 1) * _O_SUBTILES_PER_CHUNK) with _O_SUBTILES_PER_CHUNK = 128 // O_SWZ_BYTES: exactly ONE
# at O_SWZ_BYTES=128 (the 1024 B inner extent of this kernel's half-precision O), two at a 64 B swizzle.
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
# Mask-path S load chunk = min(64, TILE_N) so TILE_N<64 (TF32 → 32) does a
# single full-width load instead of zero 64-wide chunks.
SOFTMAX_CHUNK = 64 if CFG.TILE_N >= 64 else CFG.TILE_N
SOFTMAX_N_CHUNKS_LOAD = CFG.TILE_N // SOFTMAX_CHUNK  # 2 @ TILE_N=128, 1 @ 32
# Swizzle for P SMEM stores (Swz128B at d=512 f16 — same as Q/O).
P_SMEM_SWIZZLE = cutlass.Swizzle(3, 4, 3)
# Streaming-softmax constants.
NEG_INF_F32 = cutlass.Float32(-3.4028235e38)
RESCALE_THRESHOLD_F32 = cutlass.Float32(CFG.RESCALE_THRESHOLD)


# ----------------------------------------------------------------------------
# Named arrival-count constants — mirror C++ prefill_sdpa_d512_f16.cu:1540-1564.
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
_TMEM_SG0_COLS = CFG.XFER_STAGES * CFG.TILE_N  # 2 * 128 = 256 cols for S_acc parities
_TMEM_SG1_COLS = CFG.TILE_O  # 512 cols for O
assert _TMEM_SG0_COLS <= 576, f"sg0 S_acc TMEM overflow: {_TMEM_SG0_COLS} > 576"
assert _TMEM_SG1_COLS <= 576, f"sg1 O TMEM overflow: {_TMEM_SG1_COLS} > 576"


# ----------------------------------------------------------------------------
# Bars — DSv4 role-split inventory, forked in this kernel file per the
# per-pipeline fork pattern.  Mirrors C++ prefill_sdpa_d512_f16.cu:333-386.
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
# | mb_bmm2_done[p]          | XFER_STAGES      | ONE_LANE                   | sg1 MMA : arrive_mma after BMM2 commit          | sg1 corr (rescale gate; ONE wait per  | local; not bootstrapped.  CORR_READY_BEFORE_DONE:   |
# |                          |                  |                            |                                                 | iter + the final epilogue wait)       | the in-loop wait sits AFTER the fast-arm ready      |
# |                          |                  |                            |                                                 |                                       | arrives; count / stage / phase unchanged            |
# | mb_bmm2_ready[p*2+c]     | XFER_STAGES*2(=4)| SM_LANES_TOTAL (=256)      | sg1 corr (all-thread) : arrive_on_peer→leader   | sg1 MMA leader (per-half-N-block)     | cga2 leader-waited.  Per (iter, slot) every lane    |
# |                          |                  |                            | FAST arm (vote.all alpha==1): both slots BEFORE |                                       | arrives from exactly ONE of the two warp-uniform    |
# |                          |                  |                            | the bmm2_done wait; SLOW arm: after each half's |                                       | arms: SUM = 4 warps x 32 x 2 CTAs = 256 == init     |
# |                          |                  |                            | tcgen05_wait(STORE)  (iter 0: both, unchanged)  |                                       |                                                     |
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
# Mirrors C++ prefill_sdpa_d512_f16.cu:252-267.
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class KernelTmemLayout:
    """SM107 TMEM carves: sg0 = S_acc(XFER_STAGES parities); sg1 = O.

    sg0 uses TMEM cols [0, 256) for the two S_acc parity slots (128 cols each).
    sg1 uses TMEM cols [0, 512) for the O accumulator (full d_v = 512 FP32 cols).
    Both fit comfortably under the Rubin 576-col cap (sg0 = 256; sg1 = 512).

    Use S_acc_at(parity) to pick the runtime parity slot (do NOT introduce
    per-slot constexpr names; the formula scales beyond XFER_STAGES = 2 if
    the SMEM budget ever allows it).
    """

    # Rubin SM107 cap; requires is_exclusive=True on tcgen05_alloc.
    TOTAL_COLS: int = 576

    # sg0 layout — per-parity S_acc slot at offset parity * S_ACC_COLS.
    S_ACC_COLS: int = 128  # = CFG.TILE_N — one parity slot
    # Per-parity offsets (only XFER_STAGES = 2 used today; formula = parity * S_ACC_COLS).
    S_ACC_PARITY0_OFF: int = 0
    S_ACC_PARITY1_OFF: int = 128

    # sg1 layout — single fixed-offset O accumulator @ cols [0, TILE_O).
    O_OFF: int = 0
    O_COLS: int = 512  # = CFG.TILE_O


LAYOUT = KernelTmemLayout()
assert CFG.XFER_STAGES * LAYOUT.S_ACC_COLS <= LAYOUT.TOTAL_COLS, f"sg0 TMEM overflow: {CFG.XFER_STAGES * LAYOUT.S_ACC_COLS} > {LAYOUT.TOTAL_COLS}"
assert LAYOUT.O_OFF + LAYOUT.O_COLS <= LAYOUT.TOTAL_COLS, f"sg1 TMEM overflow: {LAYOUT.O_OFF + LAYOUT.O_COLS} > {LAYOUT.TOTAL_COLS}"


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
_SWZ_ATOM_32B = 1  # SWIZZLE_128B_ATOM_32B — TF32 transposed BMM2 operand (V)
SMEM_LAYOUT_Q = _SWZ_ENUM[CFG.Q_SWZ_BYTES]
SMEM_LAYOUT_K = _SWZ_ENUM[CFG.K_SWZ_BYTES]
# V is the B-transposed BMM2 operand → TF32 needs SWIZZLE_128B_ATOM_32B.
SMEM_LAYOUT_V = _SWZ_ATOM_32B if IS_TF32 else _SWZ_ENUM[CFG.V_SWZ_BYTES]
SMEM_LAYOUT_O = _SWZ_ENUM[CFG.O_SWZ_BYTES]
SMEM_LAYOUT_QKO = SMEM_LAYOUT_Q
# P xfer SMEM layout matches Q swizzle (cf. C++ prefill_sdpa_d512_f16.cu:68).
SMEM_LAYOUT_P = SMEM_LAYOUT_Q

_O_SWZ_B = {128: 3, 64: 2, 32: 1}[CFG.O_SWZ_BYTES]
_O_SMEM_SWIZZLE = cutlass.Swizzle(_O_SWZ_B, 4, 3)

LEADING_BYTE_OFFSET_QK = 0
STRIDE_BYTE_OFFSET_QK = 8 * CFG.Q_SWZ_BYTES

_CORE_MATRIX_ROWS = 8
_V_PC_COLS = CFG.TILE_O // CFG.CTA_MMA
# TF32 ATOM32 override (see prefill_sdpa_f16.py): leading = TILE_N*128, stride = 512.
_LEADING_PV_STD = 0 if (_V_PC_COLS // _CORE_MATRIX_ROWS) <= 8 else CFG.TILE_N * CFG.V_SWZ_BYTES
LEADING_BYTE_OFFSET_PV = (CFG.TILE_N * 128) if IS_TF32 else _LEADING_PV_STD
STRIDE_BYTE_OFFSET_PV = 512 if IS_TF32 else (8 * CFG.V_SWZ_BYTES)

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
_resolve_seqlen_kv = _sdpa_h.resolve_seqlen_kv
# Q-side per-sequence length.  Under THD `seqlen_q` is the PACKED TOTAL, so
# every BOTTOM_RIGHT diagonal needs the sequence's own S_q_b instead.
_resolve_seqlen_q = _sdpa_h.resolve_seqlen_q

# THD / varlen — flat-grid decode + tma-offset closures (CFG-bound) from the
# factory; O-descriptor builder + TENSOR_MAP_QWORDS from the shared
# the shared pre-upstream THD helper.  Gated by CFG.THD_VARLEN (folds out otherwise).
# seq_kv_lens overloaded as the THD metadata buffer (int32 len 3B+2):
#   [0..B-1]=seq_kv_lens  [B..2B]=cu_q(B+1)  [2B+1..3B+1]=cu_k(B+1)
from cudnn.sdpa.fwd.kernels.thd_origins import build_thd_origins, origin_map_ptr, origin_tensors, origin_tma_slice
from cudnn.frost.tile_dsl.thd import exit_if_dead_thd_cluster, thd_port_origin
from cudnn.sdpa.fwd.kernels.thd_helpers import build_thd_meta_o_descs_kernel as _build_thd_meta_o_descs_kernel, TENSOR_MAP_QWORDS, THD_SETUP_THREADS

_TENSOR_MAP_QWORDS = TENSOR_MAP_QWORDS
_dispatch_decode_initial = _sdpa_h.dispatch_decode_initial
_dispatch_decode_payload = _sdpa_h.dispatch_decode_payload
_thd_tma_offsets = _sdpa_h.thd_tma_offsets


# ============================================================================
# Kernel entry.
# ============================================================================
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
    seq_q_lens_addr: cutlass.Int64 = 0,
    thd_origins: Optional[cute.Tensor] = None,
) -> None:

    if cutlass.const_expr(thd_origins is not None):
        exit_if_dead_thd_cluster(seq_kv_lens_tensor, n_batch, CFG.CGA_M)
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    tidx, _, _ = cute.arch.thread_idx()

    bidx = cute.arch.block_idx()[0]
    bidy = cute.arch.block_idx()[1]
    bidz = cute.arch.block_idx()[2]

    # ------------------------------------------------------------------
    # SMEM allocations — natural Q / K / V / O order, NO Q∪K_ring or
    # O∪V_ring alias (Rubin SM107 cap fits everything; aliases are
    # SM100-only).  Mirror C++ SharedStorage at prefill_sdpa_d512_f16.cu:161.
    # ------------------------------------------------------------------
    # RESOURCE-NOTE: each physical CTA runs ONE role (sg0 OR sg1), so the
    # Q (sg0) ∪ O (sg1) and K_ring (sg0) ∪ V_ring (sg1) regions alias at
    # the same SMEM offset.  Mirrors C++ `union QOAlias`/`union KVAlias` at
    # prefill_sdpa_d512_f16.cu:162-174 — without these unions the per-CTA
    # SMEM budget doubles (~580 KiB) and busts the 327 KiB Rubin cap.
    _QO_ELEMS = qBufferElems if qBufferElems >= oBufferElems else oBufferElems
    _KV_ELEMS = CFG.STAGES_KV * kBufferElems if kBufferElems >= vBufferElems else CFG.STAGES_KV * vBufferElems
    sQO_raw = cutlass.Array(STORAGE_DTYPE, _QO_ELEMS, alignment=1024, space=cutlass.AddressSpace.smem)
    sKV_raw = cutlass.Array(STORAGE_DTYPE, _KV_ELEMS, alignment=1024, space=cutlass.AddressSpace.smem)
    # sQ / sO / sK / sV alias into sQO_raw / sKV_raw respectively.
    sQ_raw = sQO_raw  # sg0 view
    sO_raw = sQO_raw  # sg1 view
    sK_raw = sKV_raw  # sg0 view
    sV_raw = sKV_raw  # sg1 view

    # P xfer (sg0 → sg1) SMEM — XFER_STAGES rings, kept resident.
    sP_xfer_raw = cutlass.Array(P_STORAGE_DTYPE, CFG.XFER_STAGES * pXferElems, alignment=128, space=cutlass.AddressSpace.smem)
    # alpha xfer (sg0 → sg1) SMEM.
    sAlpha_xfer_raw = cutlass.Array(cutlass.Float32, CFG.XFER_STAGES * CFG.TILE_M, alignment=128, space=cutlass.AddressSpace.smem)
    # stats xfer (sg0 → sg1) SMEM — 1-shot per tile, holds ell + max (2 * TILE_M floats).
    sStats_xfer_raw = cutlass.Array(cutlass.Float32, 2 * CFG.TILE_M, alignment=128, space=cutlass.AddressSpace.smem)
    # LSE staging on sg1 (sub-tile write-back from corr; cf. C++ line 198).
    sLSE_raw = cutlass.Array(cutlass.Float32, CFG.TILE_M, alignment=128, space=cutlass.AddressSpace.smem)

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
            thd_origins=thd_origins,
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
        _tmaldg_warp_group(
            thd_origins=thd_origins,
            is_sg0=is_sg0,
            is_sg1=is_sg1,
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


# ============================================================================
# sg0 softmax-iter helper — per-iter body for the 3-segment kv loop
# (LEFT-masked / unmasked center / RIGHT-masked).  Mirrors canonical
# `_softmax_kv_body` (prefill_sdpa_f16.py:923) and C++
# `softmax_kv_body<ApplyMask>` (prefill_sdpa_d512_f16.cu:445).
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
# Only the common dense CLC path has a single scheduler publisher.
# THD/predecode retains local schedulers and broadcast credits.
if not CFG.THD_VARLEN:
    from cudnn.frost.tile_dsl.scheduler import read_tile_id_arrive_on_leader as read_tile_id_arrive


@cute.jit
def _sg0_softmax_kv_iter(
    apply_mask: cutlass.Constexpr[bool],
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
    eff_seqlen_q,
    scale_log2,
    tid_in_wg,
    is_lead_warp,
    leader_cta_id,
    cross_sg_peer,
):
    cur_parity_S = sg0_xfer_state.idx
    cur_phase_S = sg0_xfer_state.phase
    bars.mb_alpha_xfer_empty[cur_parity_S].wait(cur_phase_S, spin=SPIN_RING_WAITS)
    bars.mb_p_xfer_empty[cur_parity_S].wait(cur_phase_S, spin=SPIN_RING_WAITS)
    bars.mb_bmm1_done[bmm1_done_state.idx].wait(bmm1_done_state.phase, spin=SPIN_RING_WAITS)
    sg0_xfer_state = advance(sg0_xfer_state, CFG.XFER_STAGES)
    bmm1_done_state = advance(bmm1_done_state, CFG.XFER_STAGES)

    s_addr_base = tmem_base_addr + cur_parity_S * cutlass.Int32(LAYOUT.S_ACC_COLS)

    # The chunk path (tcgen05_ld + apply_mask_chunk + software row-max) also
    # serves TILE_N < 64 (TF32 → 32): the HW-fused-max fast path below needs
    # num_elems % 64 == 0, so 32-wide tiles route here.  apply_mask_chunk is
    # an identity no-op when MASK_FLAGS == MASK_NONE, so this is correct for
    # the unmasked case too (just without the HW max fusion).
    if cutlass.const_expr(apply_mask or CFG.TILE_N < 64):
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
        causal_diag = eff_seqlen_kv - eff_seqlen_q if cutlass.const_expr(CFG.BOTTOM_RIGHT) else None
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
        # Raw-domain max: Q carries attn_scale * log2(e) (SCALE_PREFOLDED, module header).
        current_max = current_max_raw
    else:
        current_max = current_max_raw * scale_log2

    # All-thread DSMEM arrive on sg0 leader's mb_s_acc_empty (P11) —
    # doubles as the tmem_load_fence cross-warp sync.
    bars.mb_s_acc_empty[cur_parity_S].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)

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

    # reg_S = reg_S * scale_log2 - new_total_max (pre-folded scale: reg_S - new_total_max); then exp2.  new_total_max is the
    # running max, or 0 on a dead leading tile (every column of it then lands at exp2(sentinel) = +0).
    if cutlass.const_expr(SCALE_PREFOLDED):
        reg_S_scaled = reg_S_tile.vec - new_total_max
    else:
        reg_S_scaled = reg_S_tile.vec * scale_log2 - new_total_max
    reg_P_fp32 = cute.math.exp2(reg_S_scaled, fastmath=True)
    reg_P_half_vec = reg_P_fp32.to(P_STORAGE_DTYPE)
    reg_P_half = RegTile(reg_P_half_vec, size=CFG.TILE_N)

    # ---- Write P[tid, :] to SMEM xfer ring slot[parity] ----
    p_xfer_slot = sP_xfer_raw.subview(cur_parity_S * cutlass.Int32(pXferElems))
    for chunk in cutlass.range_constexpr(P_TMA_ITERS):
        smem_off = cutlass.Int32(chunk * P_BLOCK_BYTES) + tid_in_wg * cutlass.Int32(P_D_BLOCK)
        smem_ptr = p_xfer_slot.subview(smem_off).data_ptr()
        chunk_P = reg_P_half[chunk * P_D_BLOCK : (chunk + 1) * P_D_BLOCK].vec
        smem_ptr.store_swizzled(
            chunk_P,
            alignment=64,
            swizzle=P_SMEM_SWIZZLE,
        )

    # ---- Write alpha[tid] (FP32) to alpha xfer slot[parity] ----
    alpha_slot = sAlpha_xfer_raw.subview(cur_parity_S * cutlass.Int32(CFG.TILE_M) + tid_in_wg)
    alpha_slot.store(alpha)

    # Update total_sum = total_sum * alpha + row_reduction(reg_P).
    alpha_pair = cutlass.Vector.from_elements((alpha, alpha), cutlass.Float32)
    iter_sum_pair = row_reduction_pair(reg_P_fp32)
    total_sum_vec = total_sum_vec * alpha_pair + iter_sum_pair

    # Fence SMEM→async; sync the 4 compute warps so all 128 rows of
    # alpha + P are written before bulk_copy issues.
    nvvm.fence_proxy("async.shared", space="cta")
    nvvm.barrier_cta_sync(barrier_id=8, thread_count=128)

    # DSMEM bulk_copy alpha + P → cross-sg sg1 peer's SMEM, firing peer's
    # mb_alpha_xfer_full + mb_p_xfer_full.  PREDICATED form: emit `@p
    # cp.async.bulk` (matches the C++ reference's uniform predicated form) instead of an
    # `if is_lead_warp: if elect_sync():` branch — that branch lowers to a
    # warp-divergent BSSY/BSYNC + reconverge that also poisons ptxas's uniform
    # analysis of nearby mbar waits (measured: removing the ship branches flips
    # ~5 SYNCS.PHASECHK → USYNCS and is worth ~+12% on dsv4 d512).  All 128
    # lanes compute the cheap mapa addresses up-front; only the lead warp's
    # elected lane issues the bulk copies under ship_pred.
    ship_pred = is_lead_warp & nvvm.elect_sync()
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

    return (sg0_xfer_state, bmm1_done_state, total_max, total_sum_vec)


# ============================================================================
# Compute warp group — sg-conditional softmax (sg0) or correction (sg1).
# 4 warps × 32 lanes = 128 threads.  Port of C++ compute_warp_group
# (prefill_sdpa_d512_f16.cu:543-1025).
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
    thd_origins: Optional[cute.Tensor] = None,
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
        Correction + epilogue — per kv iter wait alpha (local mbar), ballot
        vote.all(alpha == 1); CORR_READY_BEFORE_DONE and no lane rescales:
        arrive both mb_bmm2_ready slots, THEN wait bmm2_done[i-1]; otherwise
        wait bmm2_done[i-1] and apply alpha to O TMEM in two halves (gates
        BMM2 sub-tile 0 / 1 via mb_bmm2_ready after each half's store wait),
        DSMEM-arrive empty alpha on sg0 right behind the ballot.  Epilogue: wait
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
        # Bind the Q side on this arm too.  The unmasked sg0 loop below passes
        # eff_seqlen_q to _sg0_softmax_kv_iter, and the only other binding is in
        # the masked `else`.  It happens to trace today, but relying on that is
        # relying on how the DSL preprocessor treats a const_expr branch's
        # locals; at MASK_FLAGS == 0 the per-sequence length IS the scalar, so
        # say so explicitly.
        eff_seqlen_q = seqlen_q
    else:
        eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
        eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
        bounds_init = _bounds_for_tile(q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx)
        kv_left = bounds_init.left
        kv_unmasked_lo = bounds_init.unmasked_lo
        kv_unmasked_hi = bounds_init.unmasked_hi
        kv_right = bounds_init.right

    # ---- Per-tensor swizzle for SMEM stores (same Swz128B as Q/O at d=512 f16) ----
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

    # ==================================================================
    # TODO(main agent): port sg0 streaming-softmax + DSMEM-ship body from
    # C++ prefill_sdpa_d512_f16.cu lines 445-536 (softmax_kv_body) and
    # 599-749 (per-tile loop), and sg1 correction + epilogue body from
    # C++ lines 750-1024.
    #
    # Must preserve:
    #   - sg0 mb_p_xfer_empty / mb_alpha_xfer_empty pre-armed at phase=1
    #     (PipelineState(0, 1)) — matches C++ ``Sg0KvState s.sg0_state(0, 1)``.
    #   - sg0 mb_bmm1_done_state NOT pre-armed (phase=0) — BMM1 commit must
    #     land before sg0 sm reads S_acc[0].
    #   - sg0 mb_s_acc_empty.arrive_on_peer(0u, 1u) — all-thread DSMEM-arrive
    #     to sg0 leader (256 lanes total).  Cross-warp sync between
    #     tmem_load_fence and the arrive is BUILT INTO the all-thread arrive
    #     (P8 + P11) — no extra named_barrier_wait needed.
    #   - sg0 DSMEM bulk_copy to peer SMEM uses
    #     ``cp_async_bulk_shared_cluster_shared_cta`` (per project memory:
    #     bare nvvm op silently fires sender's local mbar instead of receiver).
    #   - sg1 mb_alpha_xfer_full[parity_cur].arrive(ALPHA_XFER_TILE_BYTES, lead_warp_elect)
    #     — wrapper @p-gates on elect, the wait below spins on phase parity.
    #   - sg1 iter-0 BOTH mb_bmm2_ready half slots fired immediately (BMM2(0)
    #     doesn't depend on alpha — C++ lines 798-805).
    #   - sg1 correction split into 2 halves of CORR_BLOCKS_PER_HALF blocks
    #     each (TILE_O / correction_block_size / 2 blocks per half), with
    #     mb_bmm2_ready[parity*2+0] fired after half-1, [parity*2+1] after
    #     half-2.  Lets BMM2 sub-tile 0 start while corr works on half-2.
    #   - sg1 epilogue: TMEM layout SCRAMBLED by cga2 N-split + 2-call N-block
    #     split (cf. C++ lines 964-983).  Iterate in OUTPUT order with bit-
    #     swap [0,2,1,3] permutation.
    #   - sg1 mb_tma_o_full arrives per-128B chunk in output order.
    #   - sg1 mb_tmem_dealloc.arrive_on_peer(cta_id_x ^ 1u) — DSMEM fan-out
    #     between cga2 partners (cf. C++ lines 1023, 748).
    # ==================================================================
    while is_valid_tile > cutlass.Int32(0):
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE)

        if is_sg0:
            # ============================================================
            # sg0 — streaming softmax + ship alpha + P + stats.
            # Port of C++ prefill_sdpa_d512_f16.cu lines 445-536 + 599-749.
            # ============================================================
            total_max = NEG_INF_F32
            total_sum_vec = cutlass.Vector.from_elements(
                (cutlass.Float32(0.0), cutlass.Float32(0.0)),
                cutlass.Float32,
            )

            # Per-lane absolute Q row (used by apply_mask_chunk in
            # LEFT/RIGHT segments).  Same anchor C++ uses at
            # prefill_sdpa_d512_f16.cu:486 (`tc.q_row_coord + tid`).
            q_abs = q_super_idx * cutlass.Int32(CFG.TILES_Q * CFG.TILE_M) + tid_in_wg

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
                        )
                else:
                    for _kv in cutlass.range(kv_left, kv_unmasked_lo, 1, unroll=1):
                        sg0_xfer_state, bmm1_done_state, total_max, total_sum_vec = _sg0_softmax_kv_iter(
                            True,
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
                        )
                    for _kv in cutlass.range(kv_unmasked_lo, kv_unmasked_hi, 1, unroll=1):
                        sg0_xfer_state, bmm1_done_state, total_max, total_sum_vec = _sg0_softmax_kv_iter(
                            False,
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
                        )
                    for _kv in cutlass.range(kv_unmasked_hi, kv_right, 1, unroll=1):
                        sg0_xfer_state, bmm1_done_state, total_max, total_sum_vec = _sg0_softmax_kv_iter(
                            True,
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
                        )

            # ---- End-of-tile: ship final stats (max, ell) ----
            bars.mb_stats_xfer_empty.wait(stats_xfer_empty_phase, spin=SPIN_RING_WAITS)
            stats_xfer_empty_phase = stats_xfer_empty_phase ^ cutlass.Int32(1)

            final_sum = total_sum_vec[0] + total_sum_vec[1]
            # Stats layout in SMEM: ell[TILE_M] then max[TILE_M].
            stats_sum_slot = sStats_xfer_raw.subview(tid_in_wg)
            stats_max_slot = sStats_xfer_raw.subview(cutlass.Int32(CFG.TILE_M) + tid_in_wg)
            stats_sum_slot.store(final_sum)
            stats_max_slot.store(total_max)

            nvvm.fence_proxy("async.shared", space="cta")
            nvvm.barrier_cta_sync(barrier_id=8, thread_count=128)

            # Predicated stats ship — same rationale as the per-iter alpha/P
            # ship above (predicated, no warp-divergent branch).
            ship_pred = is_lead_warp & nvvm.elect_sync()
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

            if cutlass.const_expr(CFG.MASK_FLAGS != 0) and (kv_right <= kv_left):
                # Empty-kv branch: signal MMA's empty-mainloop wait
                # (each sg1 CTA's elect lane DSMEM-arrives sg1 leader).
                bars.mb_empty_mainloop.arrive_on_peer(leader_cta_id, pred=is_lead_warp & nvvm.elect_sync())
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
                bars.mb_alpha_xfer_full[cur_parity_0].arrive(n_bytes=alphaXferBytes, pred=is_lead_warp & nvvm.elect_sync())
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

                    bars.mb_alpha_xfer_full[cur_parity].arrive(n_bytes=alphaXferBytes, pred=is_lead_warp & nvvm.elect_sync())
                    bars.mb_alpha_xfer_full[cur_parity].wait(alpha_full_state.phase, spin=SPIN_RING_WAITS)
                    alpha_full_state = advance(alpha_full_state, CFG.XFER_STAGES)

                    if cutlass.const_expr(not CORR_READY_BEFORE_DONE):
                        # Classic order: wait prior BMM2 done so O is committed, BEFORE the ballot (C++ :839).
                        bars.mb_bmm2_done[sg1_bmm2_done_state.idx].wait(sg1_bmm2_done_state.phase, spin=SPIN_RING_WAITS)
                        sg1_bmm2_done_state = advance(sg1_bmm2_done_state, CFG.XFER_STAGES)

                    # Read alpha[tid] from xfer_in[cur_parity].
                    alpha_addr = sAlpha_xfer_raw.subview(cur_parity * cutlass.Int32(CFG.TILE_M) + tid_in_wg)
                    alpha_corr = alpha_addr.load()

                    # all_alpha_one ballot: skip rescale entirely if every
                    # lane's alpha == 1.0.
                    alpha_is_one = alpha_corr == cutlass.Float32(1.0)
                    all_alpha_one = vote_sync(0xFFFFFFFF, alpha_is_one, VoteSync.ALL)

                    if cutlass.const_expr(CORR_READY_BEFORE_DONE):
                        # alpha(i) is in a register and the vote above consumed it: the slot goes back to sg0 now
                        # (ONE site per iteration in this arm, 128 lanes == init).
                        bars.mb_alpha_xfer_empty[cur_parity].arrive_on_peer(cross_sg_peer)
                        # FAST arm.  No lane of this warp writes O this iteration, so BMM2(i) may queue behind BMM2(i-1) in
                        # the tensor pipe: same-thread tcgen05.mma issue order carries the accumulator dependency, exactly as
                        # the k-steps inside one mma_ss do, and the two N-halves write disjoint columns.  Release both halves
                        # BEFORE waiting for BMM2(i-1) -- the commit -> 8-warp wake -> 256-lane cluster arrive -> leader wake
                        # round trip (MEASURED 0.24 us per KV iteration) leaves the sg1 tensor pipe.  Warp-uniform branch on
                        # the vote; LEADER arrives have no pred= path (P16), so a branch is the required form.  The slow arm
                        # below arrives the same two slots after its rescales instead: exactly one arrive per lane per slot.
                        if all_alpha_one:
                            bars.mb_bmm2_ready[cur_parity * cutlass.Int32(CFG.N_BMM2_CHUNKS)].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)
                            bars.mb_bmm2_ready[cur_parity * cutlass.Int32(CFG.N_BMM2_CHUNKS) + cutlass.Int32(1)].arrive(
                                leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA
                            )
                        # BMM2(i-1) complete -- the ONE in-loop wait site (ring-wait pin), unconditional, now behind the
                        # fast-arm arrives.  P14: one wait per iteration either way; done(i+1) cannot land on this stage
                        # before this wait because ready(i+1) is arrived after it in program order.  In the slow arm this is
                        # the gate that orders the rescale's tcgen05.st behind BMM2(i-1)'s accumulate.
                        bars.mb_bmm2_done[sg1_bmm2_done_state.idx].wait(sg1_bmm2_done_state.phase, spin=SPIN_RING_WAITS)
                        sg1_bmm2_done_state = advance(sg1_bmm2_done_state, CFG.XFER_STAGES)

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
                        if cutlass.const_expr(CORR_READY_BEFORE_DONE):
                            # SLOW arm, half-1 ready -- after this half's stores drained (the fast arm arrived this slot above).
                            bars.mb_bmm2_ready[cur_parity * cutlass.Int32(CFG.N_BMM2_CHUNKS)].arrive(leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA)

                    if cutlass.const_expr(not CORR_READY_BEFORE_DONE):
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
                        if cutlass.const_expr(CORR_READY_BEFORE_DONE):
                            # SLOW arm, half-2 ready.
                            bars.mb_bmm2_ready[cur_parity * cutlass.Int32(CFG.N_BMM2_CHUNKS) + cutlass.Int32(1)].arrive(
                                leader_cta_id=leader_cta_id, cta_group=CFG.CTA_MMA
                            )

                    if cutlass.const_expr(not CORR_READY_BEFORE_DONE):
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
            bars.mb_stats_xfer_full.arrive(n_bytes=statsXferBytes, pred=is_lead_warp & nvvm.elect_sync())
            bars.mb_stats_xfer_full.wait(stats_xfer_full_phase, spin=SPIN_RING_WAITS)
            stats_xfer_full_phase = stats_xfer_full_phase ^ cutlass.Int32(1)

            # Per-thread lds_32 of final_ell / final_max.
            ell_addr = sStats_xfer_raw.subview(tid_in_wg)
            max_addr = sStats_xfer_raw.subview(cutlass.Int32(CFG.TILE_M) + tid_in_wg)
            final_ell = ell_addr.load()
            final_max = max_addr.load()

            # Stats consumed → notify sg0 stats_xfer.out free to overwrite.
            bars.mb_stats_xfer_empty.arrive_on_peer(cross_sg_peer, pred=is_lead_warp & nvvm.elect_sync())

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

            # --- row with no contributing column (empty KV range, or every
            # column masked).  final_ell is then exactly 0 -- any row with one
            # valid column sums to >= 1, because the max element contributes
            # exp(0) after the max subtraction -- so this is a LOCAL emptiness
            # test that needs no loop bounds in scope (the role split does not
            # carry them into the epilogue).
            #
            # Without it the 1e-30 floor leaks: lse becomes
            # final_max*LN2 + log(1e-30), i.e. the -FLT_MAX sentinel scaled
            # (measured -2.359e+38 instead of -inf), and beta becomes 1e30 so
            # O is (TMEM residue) * 1e30.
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
                # A sink leaves real mass, and the sink branch already yields
                # lse = sink_logit when final_ell == 0.
                lse = cutlass.Float32(arith.select(_row_empty.ir_value(), cutlass.Float32(float("-inf")).ir_value(), lse.ir_value()))

            # Cast O fp32 → bf16/fp16 with bit-permuted TMEM block index.
            # TMEM layout is scrambled by cga2 N-split + 2-call N-block:
            #   TMEM[ 0:128] = d_v[  0:128]   (call 0, leader half)
            #   TMEM[128:256] = d_v[256:384]   (call 0, peer half)
            #   TMEM[256:384] = d_v[128:256]   (call 1, leader half)
            #   TMEM[384:512] = d_v[384:512]   (call 1, peer half)
            # Iterate in OUTPUT order; bit-swap b_sub ∈ {0..3} → {0,2,1,3}.
            sO_base = sO[0].base

            # Two epilogue forms, folded on O_EPI_PIPELINE (the module constant next to CFG): the same per-block body --
            # ``o_fp32 * beta`` here, then o_epilogue_convert_store (select the dead-row zero ->
            # pack -> swizzled store) -- in two ISSUE orders.  Blocks in OUTPUT order; the TMEM block index is bit-permuted
            # (b_sub {0..3} -> {0,2,1,3}, see the layout above).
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
                        # SELECT the zero (never `* 0`: the residue can be a NaN bit pattern, and NaN * 0 is NaN) in the select
                        # arm; the fast arm skips the per-element select only.  The arms hold ALU + STS
                        # only; the fence + arrive below sit outside them, unconditional.
                        if _o_epi_any_empty:
                            for _j in cutlass.range_constexpr(O_EPI_BLOCKS_PER_BATCH):
                                o_epilogue_convert_store(
                                    _o_epi_loads[_p][_j] * beta,
                                    _row_empty,
                                    None,
                                    _o_epi_smem[_j],
                                    n=O_EPI_BLOCK_SIZE,
                                    apply_select=True,
                                    out_dtype=OUT_STORAGE_DTYPE,
                                    swizzle=_O_EPI_SWIZZLE,
                                )
                        else:
                            for _j in cutlass.range_constexpr(O_EPI_BLOCKS_PER_BATCH):
                                o_epilogue_convert_store(
                                    _o_epi_loads[_p][_j] * beta,
                                    _row_empty,
                                    None,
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
                    # SELECT the zero (never `* 0`): the residue can be a NaN bit pattern, and NaN * 0 is NaN.
                    o_epilogue_convert_store(
                        o_fp32 * beta,
                        _row_empty,
                        None,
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
            if cutlass.const_expr(CFG.THD_VARLEN):
                # THD: q_row_global is sequence-local; LSE is packed [1,QH,T] so
                # index [0, head, cu_q[b] + local], bound by the per-sequence Q
                # length S_q_b (NOT the total T) to skip straddle/padding rows.
                _cu = cutlass.make_array_view(seq_kv_lens_tensor)
                _cu_q_b = cutlass.Int32(_cu[n_batch + batch_idx])
                _s_q_b = cutlass.Int32(_cu[n_batch + batch_idx + cutlass.Int32(1)]) - _cu_q_b
                if cutlass.const_expr(lse_tensor is not None):
                    if q_row_global < _s_q_b:
                        _stats_base = thd_port_origin(thd_origins, 4, batch_idx, _cu_q_b) if cutlass.const_expr(thd_origins is not None) else _cu_q_b
                        lse_arr = cutlass.make_array_view(lse_tensor)
                        # Written in the CALLER's layout, picked by the STATIC rank compile()
                        # baked in: token-major rank-2 [T, QH] (the DEFAULT) or head-major
                        # rank-3 [1, QH, head_stride].  Serving only the rank-3 arm
                        # transposes every LSE on the common path.
                        if cutlass.const_expr(len(lse_tensor.shape) == 2):
                            lse_arr[_stats_base + q_row_global, head_idx] = lse
                        else:
                            if cutlass.const_expr(len(lse_tensor.shape) == 4):
                                # rank-4 = per-batch padded Stats (B, QH, s_max, 1) in the declared strides, no ragged offsets
                                lse_arr[batch_idx, head_idx, q_row_global, 0] = lse
                            else:
                                lse_arr[cutlass.Int32(0), head_idx, _stats_base + q_row_global] = lse
            else:
                if cutlass.const_expr(lse_tensor is not None):
                    if q_row_global < seqlen_q:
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
# Port of C++ mma_warp_group (prefill_sdpa_d512_f16.cu:1033-1247).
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

    # idesc M is COLLECTIVE (per-CTA M * CTA_MMA) under cga2.
    idesc_qk = prims.Tcgen05InstrDesc.build(
        c_dtype=cutlass.Float32,
        a_dtype=STORAGE_DTYPE,
        b_dtype=STORAGE_DTYPE,
        n_dim=CFG.TILE_N,
        m_dim=CFG.TILE_M * CFG.CTA_MMA,
        a_negate=int(PARAMS.negate_scores),
    )
    # BMM2 idesc — N per call = 256 (NOT TILE_O); 2 calls per BMM2.
    idesc_pv = prims.Tcgen05InstrDesc.build(
        c_dtype=cutlass.Float32,
        a_dtype=STORAGE_DTYPE,
        b_dtype=STORAGE_DTYPE,
        n_dim=CFG.BMM2_N_PER_CALL,
        m_dim=CFG.TILE_M * CFG.CTA_MMA,
        b_major=1,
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
    # BMM2 with N per call = 256, B-transpose, manual k-step driven by kernel.
    bmm2_desc = MmaDesc(
        M=CFG.TILE_M * CFG.CTA_MMA,
        N=CFG.BMM2_N_PER_CALL,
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
    # TILE_M × TILE_N (cf. C++ P_Layout); matches Q swizzle (Swz128B for f16
    # d=512).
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
    # BMM2 leader: V N-block advance in ELEMENTS (BMM2_V_NBLOCK_ADVANCE is bytes).
    V_NBLOCK_ADVANCE_ELEMS = BMM2_V_NBLOCK_ADVANCE // CFG.BPE

    while is_valid_tile > cutlass.Int32(0):
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE)

        if is_sg0:
            # ============================================================
            # sg0 leader — BMM1: Q × K^T → S_acc[parity]
            # ============================================================
            if cutlass.const_expr(CFG.MASK_FLAGS != 0) and (kv_right <= kv_left):
                pass
            else:
                bars.mb_tma_q_full.wait(q_full_phase, spin=SPIN_RING_WAITS)
                q_full_phase = q_full_phase ^ cutlass.Int32(1)

                for _kv in cutlass.range(kv_left, kv_right, 1, unroll=1):
                    cur_parity_K = s_acc_empty_state.idx
                    bars.mb_s_acc_empty[cur_parity_K].wait(s_acc_empty_state.phase, spin=SPIN_RING_WAITS)
                    s_acc_empty_state = advance(s_acc_empty_state, CFG.XFER_STAGES)

                    bars.mb_tma_k_full[kv_state_K.idx].wait(kv_state_K.phase, spin=SPIN_RING_WAITS)
                    desc_K = sK[kv_state_K.idx].desc()
                    # S_acc TMEM offset = parity * S_ACC_COLS (TmemTile layout).
                    s_acc_off = cur_parity_K * cutlass.Int32(LAYOUT.S_ACC_COLS)
                    mma_ss(bmm1_desc, desc_Q, desc_K, tmem_raw.subview(s_acc_off), accumulate=False)
                    elect_p = nvvm.elect_sync()
                    bars.mb_bmm1_done[cur_parity_K].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
                    bars.mb_tma_k_empty[kv_state_K.idx].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=elect_p)
                    kv_state_K = advance(kv_state_K, CFG.STAGES_KV)

                # After last BMM1: multicast Q-empty so both peers' TMA warps
                # advance.  tcgen05.commit fires AFTER MMA drain (P13) so TMA
                # can't overwrite Q SMEM mid-read.
                bars.mb_tma_q_empty.arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=nvvm.elect_sync())
        else:
            # ============================================================
            # sg1 leader — BMM2: P × V → O via mma_ss, 2 N-block calls
            # ============================================================
            if cutlass.const_expr(CFG.MASK_FLAGS != 0) and (kv_right <= kv_left):
                # Empty-kv branch — keep bmm2_done producer/consumer states
                # in lockstep across mixed empty/normal sequences.
                bars.mb_empty_mainloop.wait(empty_mainloop_phase, spin=SPIN_RING_WAITS)
                empty_mainloop_phase = empty_mainloop_phase ^ cutlass.Int32(1)
                bars.mb_bmm2_done[bmm2_done_prod_state.idx].arrive(mcast_mask=mcast_mask, cta_group=CFG.CTA_MMA, pred=nvvm.elect_sync())
                bmm2_done_prod_state = advance(bmm2_done_prod_state, CFG.XFER_STAGES)
            else:
                for kv_loop in cutlass.range(kv_left, kv_right, 1, unroll=1):
                    cur_parity = sg1_mma_state.idx

                    # Leader's own arrive on mb_p_xfer_full[parity] (own
                    # P-bytes were just delivered by cross-sg sg0 partner
                    # via DSMEM bulk_copy).  Init = CTA_MMA arrives — this
                    # contributes 1, the non-leader forwarder contributes
                    # the other 1 (P12).
                    bars.mb_p_xfer_full[cur_parity].arrive(n_bytes=pXferBytes, pred=nvvm.elect_sync())
                    bars.mb_p_xfer_full[cur_parity].wait(sg1_mma_state.phase, spin=SPIN_RING_WAITS)
                    sg1_mma_state = advance(sg1_mma_state, CFG.XFER_STAGES)

                    bars.mb_tma_v_full[kv_state_V.idx].wait(kv_state_V.phase, spin=SPIN_RING_WAITS)

                    accum_b2 = kv_loop > kv_left

                    # Rebuild SmemDescs for this iter's P parity and V stage.
                    desc_P = sP_xfer[cur_parity].desc()
                    desc_V_n0 = sV[kv_state_V.idx].desc()
                    desc_V_n1 = sV[kv_state_V.idx].shifted(V_NBLOCK_ADVANCE_ELEMS).desc()

                    # N-block 0: writes O TMEM cols [0..BMM2_N_PER_CALL).
                    bars.mb_bmm2_ready[bmm2_ready_state.idx].wait(bmm2_ready_state.phase, spin=SPIN_RING_WAITS)
                    bmm2_ready_state = advance(bmm2_ready_state, CFG.XFER_STAGES * CFG.N_BMM2_CHUNKS)
                    mma_ss(bmm2_desc, desc_P, desc_V_n0, tmem_raw.subview(cutlass.Int32(LAYOUT.O_OFF)), accumulate=accum_b2)

                    # N-block 1: writes O TMEM cols [BMM2_N_PER_CALL..TILE_O).
                    bars.mb_bmm2_ready[bmm2_ready_state.idx].wait(bmm2_ready_state.phase, spin=SPIN_RING_WAITS)
                    bmm2_ready_state = advance(bmm2_ready_state, CFG.XFER_STAGES * CFG.N_BMM2_CHUNKS)
                    mma_ss(bmm2_desc, desc_P, desc_V_n1, tmem_raw.subview(cutlass.Int32(LAYOUT.O_OFF + CFG.BMM2_N_PER_CALL)), accumulate=accum_b2)

                    elect_p = nvvm.elect_sync()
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
# Port of C++ mma_warp_group non-leader paths (prefill_sdpa_d512_f16.cu:1048-1093).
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
            read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE)

            if cutlass.const_expr(CFG.MASK_FLAGS != 0) and (kv_right <= kv_left):
                pass
            else:
                for _kv in cutlass.range(kv_left, kv_right, 1, unroll=1):
                    # Arm own expect_tx for P-bytes delivered by cross-sg sg0
                    # partner (via DSMEM bulk_copy).  Wait local mbar
                    # (init = ONE_LANE — own arrive only).
                    bars.mb_p_xfer_full[nlmma_state.idx].arrive(n_bytes=pXferBytes, pred=nvvm.elect_sync())
                    bars.mb_p_xfer_full[nlmma_state.idx].wait(nlmma_state.phase, spin=SPIN_RING_WAITS)
                    cur_parity = nlmma_state.idx
                    nlmma_state = advance(nlmma_state, CFG.XFER_STAGES)
                    # DSMEM-arrive on leader's mb_p_xfer_full[parity] — leader's
                    # init = CTA_MMA (own + this forwarded arrive), so wait
                    # flips only when both peers' bytes have landed (P12).
                    bars.mb_p_xfer_full[cur_parity].arrive_on_peer(leader_cta_id, pred=nvvm.elect_sync())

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
# Port of C++ tmaldg_warp_group (prefill_sdpa_d512_f16.cu:1254-1399).
# ============================================================================
@cute.jit
def _tmaldg_warp_group(
    is_sg0,
    is_sg1,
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
    thd_origins: Optional[cute.Tensor] = None,
):
    """sg0: Q + K TMA-LDG.  sg1: V TMA-LDG.

    Both sgs decode the persistent-tile scheduler payload.  Leader of each
    pair issues expect_tx for the collective TMA byte count; both peers
    issue the cta_group::2 multicast TMA (mcast_mask bits = bit_per_peer).

    sg0 (port of C++ lines 1265-1338):
        Per tile, if n_kv > 0:
            wait(q_empty, q_empty_phase); leader arrive_expect_tx(q_full, qBytes);
            tma_load_tile(sQ[0], q_gmem, q_full, multicast).
            For each kv:
              wait(k_empty[stage]); leader arrive_expect_tx(k_full[stage], kBytes);
              tma_load_tile(sK[stage], k_gmem(kv * TILE_N + k_row_off), k_full, multicast).
        q_empty pre-armed via q_empty_state=1 (iter-0 wait passes on phase 0 != 1).

    sg1 (port of C++ lines 1339-1397):
        Per tile, if n_kv > 0, per kv:
          wait(v_empty[stage]); leader arrive_expect_tx(v_full[stage], vBytes);
          tma_load_tile(sV[stage], v_gmem(v_col_off + cta_in_pair * (TILE_O/CTA_MMA) * BPE,
                                        kv * TILE_N), v_full, multicast).
        Note: C++ uses BYTE coord for V because UINT8 TMA descriptors; the DSL's
        typed descriptor uses ELEMENT coord — so multiply only when descriptor
        is UINT8.  Current DSL descriptors are element-typed, so plain cta_in_pair *
        (TILE_O/CTA_MMA) suffices.

    Both sgs drain trailing K/V/Q empty arrives at end-of-kernel under cga2.
    """
    q_empty_phase = cutlass.Int32(1)  # pre-armed (iter-0 wait passes)
    kv_state = PipelineState.start(phase=1)

    if cutlass.const_expr(thd_origins is not None):
        tma_q = lambda d, h, r, b: origin_tma_slice(o_desc_words, 1, n_batch, b, d, h, r)  # noqa: E731
    else:
        tma_q = GmemTileTma(tma_q_desc)
    if cutlass.const_expr(thd_origins is not None):
        tma_k = lambda d, h, r, b: origin_tma_slice(o_desc_words, 2, n_batch, b, d, h, r)  # noqa: E731
        tma_v = lambda d, h, r, b: origin_tma_slice(o_desc_words, 3, n_batch, b, d, h, r)  # noqa: E731
    elif cutlass.const_expr(CFG.THD_VARLEN):
        # THD: K/V ride the setup kernel's packed-total-CLAMPED runtime
        # descriptors (o_desc_words slots n_batch+1 / n_batch+2).  The
        # plan-time descriptors describe the buffer's CAPACITY, so the last
        # sequence's tile-tail would read caller-owned bytes past cu_k[B]; a
        # NaN there wipes the whole tile through BMM2 (0 * NaN == NaN).  Through
        # the clamped descriptors those rows are TMA-OOB and land as EXACT
        # ZEROS.  Same closure shape as GmemTileTma, so load sites stay
        # branch-free.
        _k_rt_ptr = (o_desc_words.iterator.raw_ptr() + (n_batch + cutlass.Int32(1)) * cutlass.Int32(_TENSOR_MAP_QWORDS)).tospace(cutlass.AddressSpace.generic)
        _v_rt_ptr = (o_desc_words.iterator.raw_ptr() + (n_batch + cutlass.Int32(2)) * cutlass.Int32(_TENSOR_MAP_QWORDS)).tospace(cutlass.AddressSpace.generic)
        # Setup publishes immutable packed-total maps for this launch.
        # Each loader warp acquires both maps before consuming any tile.
        tma_tensormap_acquire(_k_rt_ptr)
        tma_tensormap_acquire(_v_rt_ptr)
        tma_k = lambda *coords: tma_slice_runtime_desc(_k_rt_ptr, *coords)  # noqa: E731
        tma_v = lambda *coords: tma_slice_runtime_desc(_v_rt_ptr, *coords)  # noqa: E731
    else:
        tma_k = GmemTileTma(tma_k_desc)
        tma_v = GmemTileTma(tma_v_desc)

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
    q_seq_off, kv_seq_off, tma_batch = _thd_tma_offsets(seq_kv_lens_tensor, batch_idx, n_batch)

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

    while is_valid_tile > cutlass.Int32(0):
        if cutlass.const_expr(thd_origins is not None):
            # Acquire the current sequence's maps in each consuming loader.
            if is_sg0:
                tma_tensormap_acquire(origin_map_ptr(o_desc_words, 1, n_batch, batch_idx))
                tma_tensormap_acquire(origin_map_ptr(o_desc_words, 2, n_batch, batch_idx))
            else:
                tma_tensormap_acquire(origin_map_ptr(o_desc_words, 3, n_batch, batch_idx))
            q_seq_off, kv_seq_off, tma_batch = cutlass.Int32(0), cutlass.Int32(0), batch_idx
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE)

        # n_kv > 0 gate at MASK_NONE collapses to "always" since kv_right > 0.
        if cutlass.const_expr(CFG.MASK_FLAGS != 0) and (kv_right <= kv_left):
            pass
        else:
            if is_sg0:
                # ---- sg0: Q (one-shot per tile) + K_ring ----------------
                bars.mb_tma_q_empty.wait(q_empty_phase, spin=SPIN_RING_WAITS)
                q_empty_phase = q_empty_phase ^ cutlass.Int32(1)
                bars.mb_tma_q_full.arrive(n_bytes=qTmaTransactionBytes, pred=is_leader & nvvm.elect_sync())
                tma_load_tile(
                    sQ[0],
                    tma_q(cutlass.Int32(0), head_idx, q_row_base + q_seq_off, tma_batch),
                    bars.mb_tma_q_full.smem_ptr,
                    cta_group=CFG.CTA_MMA,
                    mcast_mask=None,
                    acquire=thd_origins is None,
                )

                for kv_loop in cutlass.range(kv_left, kv_right, 1, unroll=1):
                    kv_row_base = kv_loop * cutlass.Int32(CFG.TILE_N)
                    bars.mb_tma_k_empty[kv_state.idx].wait(kv_state.phase, spin=SPIN_RING_WAITS)
                    bars.mb_tma_k_full[kv_state.idx].arrive(n_bytes=kTmaTransactionBytes, pred=is_leader & nvvm.elect_sync())
                    tma_load_tile(
                        sK[kv_state.idx],
                        tma_k(cutlass.Int32(0), kv_head_idx, kv_row_base + K_ROW_OFFSET_PEER + kv_seq_off, tma_batch),
                        bars.mb_tma_k_full[kv_state.idx].smem_ptr,
                        cta_group=CFG.CTA_MMA,
                        mcast_mask=None,
                        acquire=not CFG.THD_VARLEN,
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
                    bars.mb_tma_v_full[kv_state.idx].arrive(n_bytes=vTmaTransactionBytes, pred=is_leader & nvvm.elect_sync())
                    tma_load_tile(
                        sV[kv_state.idx],
                        tma_v(V_COL_OFFSET_PEER, kv_head_idx, kv_row_base + kv_seq_off, tma_batch),
                        bars.mb_tma_v_full[kv_state.idx].smem_ptr,
                        cta_group=CFG.CTA_MMA,
                        mcast_mask=None,
                        acquire=not CFG.THD_VARLEN,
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
# Port of C++ tmastg_warp_group (prefill_sdpa_d512_f16.cu:1406-1467).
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
            read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE)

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
                    # THD: store through this batch's pre-built descriptor (base
                    # already at the sequence's packed row, seq extent = S_q_b so a
                    # box past S_q_b is OOB-clipped → free last-tile predication).
                    # q_row_coord is sequence-local; batch coord collapses to 0.
                    # DEAD unit (batch_idx == n_batch, the over-launched persistent
                    # grid's sentinel): no O rows exist and descriptor slot n_batch is
                    # never built, so skip only the store -- the barrier protocol below
                    # still runs.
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
    thd_origin_ptrs=None,
    thd_origin_specs: cutlass.Constexpr = None,
    stream: _cuda_driver.CUstream = None,
) -> None:
    """Host entry: device pointers, runtime extents and strides in, TMA encodes and launches out.

    Operands are ``[B, S, H, D]`` with the head dim innermost (element stride 1);
    ``*_strides`` carry the (seq, head) element strides, K/V additionally the
    outer stride, which is the page stride of a paged pool and unused otherwise.
    Every stride leaf is Int64 (the ``compile()`` fakes fix the width): a 16-bit
    operand with S * H * D >= 2^27 elements would wrap the Int32 TMA-unit scaling.
    ``problem_size`` = (B, QH, KH, SQ, SKV, 0); under THD SQ/SKV are the packed
    token totals, under paged KV SKV is ``max_pages * PAGE_SIZE``. The batch
    stride of a dense operand is ``S * seq_stride``; a packed THD operand
    has batch extent 1 and binds the seq stride there (never stepped).

    ``lse_kind``: "dense" (B, QH, SQ) in ``lse_strides``; "token" (SQ, QH)
    packed; "head" (1, QH, lse_ext) with lse_ext the head-row stride; "padded"
    (B, QH, lse_ext, 1) in ``lse_strides``. ``lse_ptr`` None compiles the store out.
    Unused slots (no THD, no paged KV, no split) are passed as None / zeros."""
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
        thd=CFG.THD_VARLEN,
        split_kv=1,  # the SM107 f16 hosts carry no split
        tensor_map_qwords=_TENSOR_MAP_QWORDS,
    )
    stride_order = (3, 2, 1, 0)
    kv_stride_order = stride_order
    _O_GRANU_ELEMS = CFG.O_SWZ_BYTES // CFG.BPE_O
    qk_box_q = (1, CFG.TILE_M, 1, TMA_QK_GRANU_ELEMS)
    qk_box_k = (1, CFG.TILE_N // CFG.CTA_MMA, 1, TMA_QK_GRANU_ELEMS)
    vo_box_v = (1, CFG.TILE_N, 1, TMA_VO_GRANU_ELEMS)
    vo_box_o = (1, CFG.TILE_M, 1, _O_GRANU_ELEMS)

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
    # V TMA: TF32 transposed BMM2 operand needs SWIZZLE_128B_ATOM_32B (same box).
    _v_tma_swz = tmap.TensorMapSwizzle.s128b_atom_32b if IS_TF32 else _tma_swz(CFG.V_SWZ_BYTES)
    tma_v_desc = tmap.create_tensor_map_tiled_from_view(
        v_tensor,
        box_dims=vo_box_v,
        stride_order=stride_order,
        swizzle=_v_tma_swz,
        l2_promotion=tmap.TensorMapL2Promotion.l2_128b,
    )
    tma_o_desc = tmap.create_tensor_map_tiled_from_view(
        o_tensor,
        box_dims=vo_box_o,
        stride_order=stride_order,
        swizzle=_tma_swz(CFG.O_SWZ_BYTES),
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
        # THD: (1) build the per-batch O descriptor array in a separate device
        # call (reuses tma_o_desc — built over the packed [1,T,QH,D_v] O — as the
        # base), then (2) launch with the EXACT flat batch-outermost grid.  The
        # cluster-head unit count (Σ_b ceil(S_q_b/CGA_TILE_M) * QH) depends on
        # cu_seqlens, so it is host-computed and passed as n_thd_units;
        # grid_x = n_thd_units * CGA_M (CGA_M CTAs per cluster).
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
        cutlass.Int32(QH),
        cutlass.Int32(B),
        cutlass.Int32(QH // KH),
        scale_softmax_log2,
        seq_q_lens_addr,
        thd_origins=origins if cutlass.const_expr(thd_origin_ptrs is not None) else None,
    ).launch(
        # cluster = (CGA_M, CGA_N, 1) = (4, 1, 1) under dsv4.
        grid=grid_shape,
        block=[CFG.THREADS_PER_CTA, 1, 1],
        cluster=(CFG.CGA_M, CFG.CGA_N, 1),
        stream=stream,
    )


EXPLICIT_ABI = True  # pointer/int host entry; the adapter builds the argument list itself
LSE_KINDS = ("dense", "token", "head", "padded")


# No argument-only lru_cache here: compiled_cache keys reuse by device and records the entry each graph build serializes.
def compile(  # noqa: A001
    d_qk: int = CFG.TILE_K,
    d_v: int = CFG.TILE_O,
    has_lse: bool = True,
    lse_kind: str = "dense",
    paged_hnd: bool = False,
    thd_origin_specs=None,
) -> Callable:
    """Compile the host entry for one layout kind.

    Every extent and stride is a runtime argument of the artifact (see ``_host``),
    so the key is only what specializes the traced code: the head-dim ENVELOPE
    (``d_qk`` / ``d_v``: the TMA descriptors carry the real extents while the
    tile box stays the compile-time TILE geometry — box columns past d_qk / d_v
    zero-fill on load, O columns past d_v clip on store), whether the LSE store
    exists, the Stats layout kind, and for paged pools whether the in-page
    layout is HND (row stride below head stride).

    Constraint: every non-innermost TMA global stride must be a 16-byte
    multiple; the compact BSHD H-stride is d * BPE, so d must be a multiple of
    8 at 2 bytes/elem — checked here for the envelope, by the adapter for
    declared strides."""
    if thd_origin_specs is not None:
        if not CFG.THD_VARLEN:
            raise ValueError("physical origins require native unsplit nonpaged THD")
        if len(thd_origin_specs) != 5:
            raise ValueError("physical THD origins require five port declarations")
    _cache_key = _template_key(globals(), locals(), "compile")
    if not (0 < d_qk <= CFG.TILE_K and 0 < d_v <= CFG.TILE_O):
        raise ValueError(f"d512 envelope: need 0 < d_qk <= {CFG.TILE_K} and 0 < d_v <= {CFG.TILE_O}; got ({d_qk}, {d_v})")
    if (d_qk * CFG.BPE) % 16 != 0 or (d_v * CFG.BPE_O) % 16 != 0:
        raise ValueError(f"d512 envelope: d_qk*BPE and d_v*BPE must be 16-byte multiples (TMA global-stride rule); got ({d_qk}, {d_v}) at BPE={CFG.BPE}")
    if lse_kind not in LSE_KINDS:
        raise ValueError(f"lse_kind must be one of {LSE_KINDS}; got {lse_kind!r}")
    if has_lse and (lse_kind == "dense") == bool(CFG.THD_VARLEN):
        raise ValueError("lse_kind 'dense' is the dense form; 'token' / 'head' / 'padded' are the THD forms")
    if paged_hnd:
        raise ValueError("paged_hnd is a paged-KV specialization")
    gmem = cute.AddressSpace.gmem

    def P(dtype, align=16):
        return cute.runtime.make_ptr(dtype, 16, gmem, assumed_align=align)  # fake: type only

    i32 = cutlass.Int32(0)
    i64_3 = (cutlass.Int64(0),) * 3  # stride slots: Int64 leaves, see _host
    thd = bool(CFG.THD_VARLEN)
    return _compile_cached(
        _host,
        P(STORAGE_DTYPE),
        P(STORAGE_DTYPE),
        P(STORAGE_DTYPE),
        P(OUT_STORAGE_DTYPE),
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
        P(cutlass.Int32, 4) if thd else None,
        P(cutlass.Int32, 4) if thd else None,
        i32 if thd else None,
        None,
        None,
        None,
        (cutlass.Int64(0), cutlass.Int64(0)),
        i32,
        d_qk,
        d_v,
        lse_kind,
        paged_hnd,
        thd_origin_ptrs=(
            tuple(P(cutlass.Int64 if spec[3] == 64 else cutlass.Int32, spec[3] // 8) if spec is not None else None for spec in thd_origin_specs)
            if thd_origin_specs is not None
            else None
        ),
        thd_origin_specs=thd_origin_specs,
        stream=cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False),
        options="--enable-tvm-ffi",
        cache_key=_cache_key,
        portable=True,
        symbol="frost_sdpa_fwd",
    )
