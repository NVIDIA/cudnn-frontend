# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""SM100 (Blackwell) SDPA prefill — d_qk = d_v = 512, per-tensor FP8 (E4M3/E5M2).

FP8 fork of ``sm100/d512_f16_role_split/kernel.py``: same cga4x1 role-split pipeline, same
Q u K_ring SMEM alias, same UTCCP(Q SMEM -> TMEM) + ``mma_ts`` BMM1, same THD /
split-KV / pack-GQA legs.  Only the dtype-driven deltas differ, and every one of
them is derived from ``CFG`` rather than spelled as a literal:

  - ``STAGES_KV = 3`` — BPE=1 halves the K/V ring (32 KiB/stage), so a third
    stage fits under the 227 KiB SM100 cap.
  - ``XFER_STAGES = 3`` — FP8 packs 4 elements per 4-byte TMEM column, so the
    TMEM-resident Q costs ``TILE_K / 4 = 128`` cols instead of 256, and a third
    S_acc parity fits: ``3*128 (S_acc) + 128 (Q) = 512``, exactly at the
    Blackwell cap.
  - ``MMA_KIND = F8F6F4``; ``TILE_K_HW_BMM1 = TILE_K_HW_BMM2 = 32`` with idesc
    ``k_dim=0`` (the Blackwell K=32 QMMA step).  The Rubin K=64 2-chunk fast
    path (``k_dim=1``) is silently WRONG here — see
    ``.claude/rules/mma-tma-matrix.md`` § 1.
  - ``P_XFER_HALVES`` collapses to 1.  The sg0 -> sg1 P ship is split on the
    BMM2 contraction dim at the P SMEM **swizzle-atom** boundary, which is
    ``(TILE_N * BPE) // Q_SWZ_BYTES`` atoms per P row: 2 at f16, 1 at FP8.  At
    FP8 the whole 128-column P row is a single 128-byte atom, so the KV-split
    degenerates to one chunk (P shipped whole); splitting into 64-column halves
    would straddle an atom.
  - ``BMM2_V_NBLOCK_ADVANCE = TILE_N * V_SWZ_BYTES`` — at BPE=1 the per-CTA V
    inner extent is ``(TILE_O / CTA_MMA) * BPE = 256`` B = 2 swizzle lines, so
    the per-N-block slab stride carries no extra BPE factor.
  - ``DTYPE_O`` is independent of ``DTYPE_QKV`` (E4M3 / E5M2 / BF16 / FP16).
    The sg1 O view REINTERPRETS the FP8-typed alias backing as
    ``OUT_STORAGE_DTYPE`` and the alias is sized in BYTES, so a BPE_O=2 output
    cannot overflow it.
  - Per-tensor descales are LOADED FROM DEVICE (Rule 3 — no host readback):
    ``descale_q * descale_k`` folds into ``scale_softmax_log2`` and
    ``descale_v * scale_o`` into ``o_scale_fused``, which the epilogue folds
    into ``beta``.  ``Amax_O`` is produced in-kernel by atomicMax over the
    fp32 pre-cast output and divided by ``scale_o`` on device in the adapter.
    ``scale_s * descale_s`` scales O as well; P keeps the kernel's own cast bias.

MXFP8 (block-scale) uses its separate D512 implementation.
"""

from cudnn.frost.compiled_cache import template_key as _template_key
from typing import Callable, Optional, Tuple
from dataclasses import dataclass
from typing import NamedTuple

from cutlass.experimental import primitives as nvvm
from cutlass.experimental.primitives import print_runtime
from cutlass.experimental.primitives import vote_sync, VoteSync
from cutlass.experimental.cuda import tensor_map as tmap
from cutlass._mlir.dialects import arith

import cutlass
from cutlass.experimental import primitives as prims
import cutlass.cute as cute
from cudnn.frost.tile_dsl.mask import _div_up
from cudnn.sdpa.fwd.config_common import E4M3_P_CAST_LOG2_SCALE
from cudnn.sdpa.fwd.kernels._quantized import _descale_qk_negate_bit, _initialize_split_amax, _scale_or_one, _s_gain
from cutlass.base_dsl.typing import Pointer
import cuda.bindings.driver as _cuda_driver

from cudnn.sdpa.fwd.kernels.sm100.d512_fp8_role_split.config import TemplateParams, make_cfg_d512
from cudnn.sdpa.fwd.kernels.sm100.d512_fp8_role_split import contract as _implementation_contract

TEMPLATE_NAME = _implementation_contract.TEMPLATE_NAME

# The per-graph params are injected as a module global by the loader
# (api._load_kernel_module) before this body executes.  A plain import would get
# the all-defaults config, which is FP16 — not a dtype this file serves — so the
# standalone default pins E4M3 in / E4M3 out.  The loader always overrides it.
PARAMS: TemplateParams = globals().get("FROST_TEMPLATE_PARAMS", TemplateParams(dtype_qkv=0, dtype_o=0))
if PARAMS.paged_kv and PARAMS.thd_varlen:
    raise ValueError("prefill_d512_fp8_sm100: paged KV requires dense Q")
CFG, _TMA = make_cfg_d512(PARAMS)
Cfg = type(CFG)
TMA_QK_ITERS = _TMA.QK_ITERS
TMA_VO_ITERS = _TMA.VO_ITERS
TMA_QK_GRANU_ELEMS = _TMA.QK_GRANU_ELEMS
TMA_VO_GRANU_ELEMS = _TMA.VO_GRANU_ELEMS


def _abs_max_tree(vec, n: int):
    """``max(|vec[i]|)`` over ``n`` elements, reduced with a TERNARY tree.

    Undecorated on purpose: the DSL rewrites ``for``/``while`` inside a traced
    function into staged control flow, so the tree has to be built here, in
    plain Python at trace time.  Same shape and rationale as
    ``tile_dsl.pointwise.row_max_reduction`` (frost-tile-dsl.md § 9): a 3-ary
    group builds ``max(max(a,b),c)``, the DEPENDENT pair that FMNMX3 fuses,
    and the tree is ~log3(n) deep instead of the n-deep chain a running
    ``acc = max(acc, |e|)`` accumulator would produce on the epilogue's
    critical path.
    """
    elems = [cute.math.max(vec[i], -vec[i], ftz=True) for i in range(n)]
    while len(elems) > 1:
        nxt = []
        for i in range(0, len(elems), 3):
            grp = elems[i : i + 3]
            acc = grp[0]
            for g in grp[1:]:
                acc = cute.math.max(acc, g, ftz=True)
            nxt.append(acc)
        elems = nxt
    return elems[0]


def _require(cond, msg):
    """Geometry sanity check; raises instead of assert (asserts vanish under -O)."""
    if not cond:
        raise ValueError(f"prefill_sdpa_d512_fp8_sm100: {msg}")


TMA_O_GRANU_ELEMS_HOST = CFG.O_SWZ_BYTES // CFG.BPE_O
TMA_O_ITERS_HOST = (CFG.TILE_O * CFG.BPE_O) // CFG.O_SWZ_BYTES


from cudnn.frost.tile_dsl.barrier import (
    PipelineState,
    advance,
    wait,
    arrive,
    arrive_expect_tx,
    cga_arrive,
    cga_wait,
    mbar_arrive_on_peer,
    commit_mma,
    arrive_on_leader,
    MBarrier,
    Producer,
    Scope,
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
    tmem_load_tile,
    row_reduction_pair,
    row_max_reduction,
    vec_scale_pair,
)
from cudnn.frost.tile_dsl.regtile import RegTile, vec_concat
from cudnn.frost.tile_dsl.mma import mma_ss, mma_ts, mma_ts_step
from cudnn.frost.tile_dsl.tma import (
    cp_async_bulk_shared_cluster_shared_cta,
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

from cudnn.sdpa.fwd.kernels._common_blackwell import (
    make_split_helpers,
    KvLoopBounds,
    compute_kv_loop_bounds,
    row_max_for_exp2,
    make_sdpa_helpers,
)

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
        f"prefill_sdpa_d512_fp8 (SM100): DTYPE_QKV={CFG.DTYPE_QKV} not supported (expected 0=E4M3 or 1=E5M2; BF16/FP16 ship in sm100/d512_f16_role_split/kernel.py)"
    )

# E4M3 P is cast as P * 2**P_CAST_LOG2_SCALE (config_common.E4M3_P_CAST_LOG2_SCALE) so a long row's
# small probabilities stay above the subnormal floor. The bias lowers the safe max (the exp offset),
# so total_sum carries the same factor and O_acc / total_sum cancels it; the published (safe max,
# sum) pair, and with it the LSE and the sink fold, is unchanged.
P_CAST_LOG2_SCALE = E4M3_P_CAST_LOG2_SCALE if CFG.DTYPE_QKV == 0 else 0.0


def _p_cast_offset(row_max):
    return row_max - cutlass.Float32(P_CAST_LOG2_SCALE) if P_CAST_LOG2_SCALE else row_max


# DTYPE_O is independent of DTYPE_QKV: an FP8 graph may ask for a half-precision
# O to skip a downstream dequant.  BPE_O in {1, 2}; the epilogue cast loop is
# generic over the result dtype (the d128 fp8 kernel's hand-rolled 16:4 pack is a
# store-shape optimization, not a correctness requirement).
if CFG.DTYPE_O == 0:
    OUT_STORAGE_DTYPE = cutlass.Float8E4M3FN
elif CFG.DTYPE_O == 1:
    OUT_STORAGE_DTYPE = cutlass.Float8E5M2
elif CFG.DTYPE_O == 2:
    OUT_STORAGE_DTYPE = cutlass.BFloat16
elif CFG.DTYPE_O == 3:
    OUT_STORAGE_DTYPE = cutlass.Float16
else:
    raise ValueError(f"prefill_sdpa_d512_fp8 (SM100): DTYPE_O={CFG.DTYPE_O} not supported (expected 0=E4M3 / 1=E5M2 / 2=BF16 / 3=FP16)")


CGA_SIZE = CFG.CGA_M * CFG.CGA_N
CTA_GROUP_KIND = nvvm.CTAGroup.CTA_2 if CFG.CTA_MMA == 2 else nvvm.CTAGroup.CTA_1

qBufferElems = CFG.TILE_M * CFG.TILE_K
kBufferElems = CFG.TILE_N * CFG.TILE_K // CFG.CTA_MMA
vBufferElems = CFG.TILE_O * CFG.TILE_N // CFG.CTA_MMA
oBufferElems = CFG.TILE_M * CFG.TILE_O
pXferElems = CFG.TILE_M * CFG.TILE_N

pXferBytes = pXferElems * CFG.BPE
alphaXferBytes = CFG.TILE_M * 4
statsXferBytes = 2 * CFG.TILE_M * 4

# The sg0 -> sg1 P ship is split on the BMM2 contraction dim at the P SMEM
# swizzle-atom boundary, so a half is one contiguously-swizzled SMEM region.
# That makes P_XFER_HALVES identically P_TMA_ITERS = the number of 128-byte
# swizzle atoms per P row: 2 at f16, 1 at FP8 (a 128-column FP8 P row IS one
# atom, so the KV-split degenerates to a single whole-P chunk).
P_XFER_HALVES = (CFG.TILE_N * CFG.BPE) // CFG.Q_SWZ_BYTES
pHalfXferElems = pXferElems // P_XFER_HALVES
pHalfXferBytes = pXferBytes // P_XFER_HALVES

qTmaTransactionBytes = qBufferElems * CFG.BPE * CFG.CTA_MMA
kTmaTransactionBytes = kBufferElems * CFG.BPE * CFG.CTA_MMA
vTmaTransactionBytes = vBufferElems * CFG.BPE * CFG.CTA_MMA

# Per-call BMM2 V SMEM advance between the BMM2_LOOP_N_BLOCKS calls.  At BPE=1
# the per-CTA V inner extent is (TILE_O / CTA_MMA) * BPE = 256 B = 2 swizzle
# lines, so the per-N-block slab stride is TILE_N * V_SWZ_BYTES with NO extra
# BPE factor (the f16 sibling's `* BPE` form is the 4-swizzle-line case).
BMM2_V_NBLOCK_ADVANCE = CFG.TILE_N * CFG.V_SWZ_BYTES

N_O_CHUNKS = (CFG.TILE_O * CFG.BPE_O + 127) // 128

CGA_TILE_M = CFG.TILES_Q * CFG.TILE_M * CFG.CTA_MMA
# THD uses a persistent grid + device-bounded claim counter (not the CLC
# envelope). The adapter caps the launch at min(envelope, SMs / CGA_SIZE)
# and the setup kernel publishes the live unit total it stops at.
THD_PERSISTENT = True

P_TMA_ITERS = (CFG.TILE_N * CFG.BPE) // CFG.Q_SWZ_BYTES
P_D_BLOCK = CFG.TILE_N // P_TMA_ITERS
P_BLOCK_BYTES = CFG.TILE_M * P_D_BLOCK
SOFTMAX_CHUNK = 64
SOFTMAX_N_CHUNKS_LOAD = CFG.TILE_N // SOFTMAX_CHUNK
P_SMEM_SWIZZLE = cutlass.Swizzle(3, 4, 3)
NEG_INF_F32 = cutlass.Float32(float("-inf"))
RESCALE_THRESHOLD_F32 = cutlass.Float32(CFG.RESCALE_THRESHOLD)


COMPUTE_LANES = CFG.SOFTMAX_WG_WARPS * 32
SM_LANES_TOTAL = 2 * COMPUTE_LANES
TWO_LANES_TOTAL = 2
KV_EMPTY_ARRIVERS = CFG.CGA_N

READ_TILE_ARRIVERS = CFG.READ_TILE_ARRIVERS


_ALIAS_SMEM_KIB = (
    max(
        qBufferElems * CFG.BPE,
        oBufferElems * CFG.BPE_O,
        CFG.STAGES_KV * kBufferElems * CFG.BPE,
        CFG.STAGES_KV * vBufferElems * CFG.BPE,
    )
    / 1024
)
_SG0_SMEM_DATA_KIB = (_ALIAS_SMEM_KIB * 1024 + CFG.XFER_STAGES * pXferBytes + CFG.XFER_STAGES * alphaXferBytes + statsXferBytes) / 1024
_SG1_SMEM_DATA_KIB = (_ALIAS_SMEM_KIB * 1024 + CFG.XFER_STAGES * pXferBytes + CFG.XFER_STAGES * alphaXferBytes + statsXferBytes + CFG.TILE_M * 4) / 1024
_require(_SG0_SMEM_DATA_KIB <= 223, f"sg0 SMEM data {_SG0_SMEM_DATA_KIB:.1f} KiB exceeds 223 KiB headroom under 227 KiB SM100 cap")
_require(_SG1_SMEM_DATA_KIB <= 223, f"sg1 SMEM data {_SG1_SMEM_DATA_KIB:.1f} KiB exceeds 223 KiB headroom under 227 KiB SM100 cap")

# FP8 packs 4 elements per 4-byte TMEM column, so the UTCCP'd Q costs
# TILE_K / 4 = 128 cols (vs 256 at f16) and a third S_acc parity fits.
_Q_TMEM_COLS = CFG.TILE_K // (4 // CFG.BPE)
_TMEM_SG0_COLS = CFG.XFER_STAGES * CFG.TILE_N + _Q_TMEM_COLS
_TMEM_SG1_COLS = CFG.TILE_O
_require(_TMEM_SG0_COLS <= 512, f"sg0 (S_acc + Q) TMEM overflow: {_TMEM_SG0_COLS} > 512")
_require(_TMEM_SG1_COLS <= 512, f"sg1 O TMEM overflow: {_TMEM_SG1_COLS} > 512")


class Bars(NamedTuple):
    mb_tma_q_full: object
    mb_tma_q_empty: object
    mb_tma_k_full: object
    mb_tma_k_empty: object
    mb_tma_v_full: object
    mb_tma_v_empty: object
    mb_q_utccp_done: object

    mb_bmm1_done: object
    mb_bmm2_done: object
    mb_bmm2_ready: object
    mb_s_acc_empty: object

    mb_p_xfer_full: object
    mb_p_xfer_empty: object
    mb_alpha_xfer_full: object
    mb_alpha_xfer_empty: object
    mb_stats_xfer_full: object
    mb_stats_xfer_empty: object

    mb_tma_o_full: object
    mb_tma_o_empty: object

    mb_empty_mainloop: object
    mb_tmem_dealloc: object


def _make_d512_sm100_bars(CFG, N_O_CHUNKS: int) -> Bars:
    def _alloc(n):
        return cutlass.Array(cutlass.Int64, n, alignment=16, space=cutlass.AddressSpace.smem)

    return Bars(
        mb_tma_q_full=MBarrier(_alloc(1), stages=1, init_count=CFG.ONE_LANE, producer=Producer.TMA_LOAD),
        mb_tma_q_empty=MBarrier(_alloc(1), stages=1, init_count=CFG.ONE_LANE, producer=Producer.MMA_COMMIT),
        mb_tma_k_full=MBarrier(_alloc(CFG.STAGES_KV), stages=CFG.STAGES_KV, init_count=CFG.ONE_LANE, producer=Producer.TMA_LOAD),
        mb_tma_k_empty=MBarrier(_alloc(CFG.STAGES_KV), stages=CFG.STAGES_KV, init_count=KV_EMPTY_ARRIVERS, producer=Producer.MMA_COMMIT),
        mb_tma_v_full=MBarrier(_alloc(CFG.STAGES_KV), stages=CFG.STAGES_KV, init_count=CFG.ONE_LANE, producer=Producer.TMA_LOAD),
        mb_tma_v_empty=MBarrier(_alloc(CFG.STAGES_KV), stages=CFG.STAGES_KV, init_count=KV_EMPTY_ARRIVERS, producer=Producer.MMA_COMMIT),
        mb_q_utccp_done=MBarrier(_alloc(1), stages=1, init_count=CFG.ONE_LANE, producer=Producer.MMA_COMMIT),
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
        mb_p_xfer_full=MBarrier(
            _alloc(CFG.XFER_STAGES * P_XFER_HALVES), stages=CFG.XFER_STAGES * P_XFER_HALVES, init_count=CFG.CTA_MMA, producer=Producer.TMA_LOAD
        ),
        mb_p_xfer_empty=MBarrier(
            _alloc(CFG.XFER_STAGES * P_XFER_HALVES), stages=CFG.XFER_STAGES * P_XFER_HALVES, init_count=CFG.ONE_LANE, producer=Producer.MMA_COMMIT
        ),
        mb_alpha_xfer_full=MBarrier(_alloc(CFG.XFER_STAGES), stages=CFG.XFER_STAGES, init_count=CFG.ONE_LANE, producer=Producer.TMA_LOAD),
        mb_alpha_xfer_empty=MBarrier(_alloc(CFG.XFER_STAGES), stages=CFG.XFER_STAGES, init_count=COMPUTE_LANES, producer=Producer.THREAD),
        mb_stats_xfer_full=MBarrier(_alloc(1), stages=1, init_count=CFG.ONE_LANE, producer=Producer.TMA_LOAD),
        mb_stats_xfer_empty=MBarrier(_alloc(1), stages=1, init_count=CFG.ONE_LANE, producer=Producer.THREAD),
        mb_tma_o_full=MBarrier(_alloc(N_O_CHUNKS), stages=N_O_CHUNKS, init_count=COMPUTE_LANES, producer=Producer.THREAD),
        mb_tma_o_empty=MBarrier(_alloc(1), stages=1, init_count=CFG.ONE_WARP, producer=Producer.THREAD),
        mb_empty_mainloop=MBarrier(_alloc(1), stages=1, init_count=TWO_LANES_TOTAL, producer=Producer.LEADER, scope=Scope.LEADER),
        mb_tmem_dealloc=MBarrier(_alloc(1), stages=1, init_count=2 * CFG.ONE_LANE, producer=Producer.THREAD),
    )


@dataclass(frozen=True)
class KernelTmemLayout:
    """SM100 TMEM carves (512-col cap), sg-conditional.

    sg0 (FP8, XFER_STAGES=3):  S_acc parity p at [p*S_ACC_COLS, +S_ACC_COLS)
                               for p in [0, XFER_STAGES) -> cols [0, 384);
                               Q (UTCCP'd from sQ SMEM, consumed by mma_ts
                               BMM1) at [384, 512).
    sg1:                       O at [0, TILE_O) -> the full 512 fp32 cols.

    The S_acc parity slot is `parity * S_ACC_COLS` — do NOT introduce per-slot
    constexpr names; the formula scales over XFER_STAGES generically.
    """

    TOTAL_COLS: int = 512

    S_ACC_COLS: int = 128
    # Q abuts the LAST S_acc parity slot; both offsets are CFG-derived so the
    # f16 (2 parities + 256-col Q) and FP8 (3 parities + 128-col Q) carves come
    # out of the same expression.
    Q_TMEM_OFF: int = CFG.XFER_STAGES * 128
    Q_TMEM_COLS: int = _Q_TMEM_COLS

    O_OFF: int = 0
    O_COLS: int = 512


LAYOUT = KernelTmemLayout()
_require(
    CFG.XFER_STAGES * LAYOUT.S_ACC_COLS == LAYOUT.Q_TMEM_OFF,
    f"sg0: S_acc parities ({CFG.XFER_STAGES * LAYOUT.S_ACC_COLS}) must abut Q at col {LAYOUT.Q_TMEM_OFF}",
)
_require(LAYOUT.Q_TMEM_OFF + LAYOUT.Q_TMEM_COLS <= LAYOUT.TOTAL_COLS, f"sg0 TMEM overflow: {LAYOUT.Q_TMEM_OFF + LAYOUT.Q_TMEM_COLS} > {LAYOUT.TOTAL_COLS}")
_require(LAYOUT.O_OFF + LAYOUT.O_COLS <= LAYOUT.TOTAL_COLS, f"sg1 TMEM overflow: {LAYOUT.O_OFF + LAYOUT.O_COLS} > {LAYOUT.TOTAL_COLS}")
_require(LAYOUT.Q_TMEM_COLS == CFG.TILE_K // 4, f"Q TMEM cols {LAYOUT.Q_TMEM_COLS} != TILE_K/4 ({CFG.TILE_K // 4}) at FP8 (4 elems per 4-byte column)")


_SWZ_ENUM = {128: 2, 64: 4, 32: 6}
SMEM_LAYOUT_Q = _SWZ_ENUM[CFG.Q_SWZ_BYTES]
SMEM_LAYOUT_K = _SWZ_ENUM[CFG.K_SWZ_BYTES]
SMEM_LAYOUT_V = _SWZ_ENUM[CFG.V_SWZ_BYTES]
SMEM_LAYOUT_O = _SWZ_ENUM[CFG.O_SWZ_BYTES]
SMEM_LAYOUT_QKO = SMEM_LAYOUT_Q
SMEM_LAYOUT_P = SMEM_LAYOUT_Q

_O_SWZ_B = {128: 3, 64: 2, 32: 1}[CFG.O_SWZ_BYTES]
_O_SMEM_SWIZZLE = cutlass.Swizzle(_O_SWZ_B, 4, 3)

LEADING_BYTE_OFFSET_QK = 0
STRIDE_BYTE_OFFSET_QK = 8 * CFG.Q_SWZ_BYTES

_CORE_MATRIX_ROWS = 8
_V_PC_COLS = CFG.TILE_O // CFG.CTA_MMA
LEADING_BYTE_OFFSET_PV = 0 if (_V_PC_COLS // _CORE_MATRIX_ROWS) <= 8 else CFG.TILE_N * CFG.V_SWZ_BYTES
STRIDE_BYTE_OFFSET_PV = 8 * CFG.V_SWZ_BYTES

NUM_KPHASES_PV = CFG.TILE_N // CFG.TILE_K_HW_BMM2

NUM_KPHASES_PV_HALF = NUM_KPHASES_PV // P_XFER_HALVES
_require(P_TMA_ITERS == P_XFER_HALVES, f"P-xfer split assumes P_TMA_ITERS ({P_TMA_ITERS}) == P_XFER_HALVES ({P_XFER_HALVES})")
_require(NUM_KPHASES_PV % P_XFER_HALVES == 0, f"NUM_KPHASES_PV ({NUM_KPHASES_PV}) not divisible by P_XFER_HALVES ({P_XFER_HALVES})")
_require(
    NUM_KPHASES_PV_HALF * CFG.TILE_K_HW_BMM2 == P_D_BLOCK,
    f"K-split boundary ({NUM_KPHASES_PV_HALF * CFG.TILE_K_HW_BMM2}) must equal P SMEM half width P_D_BLOCK ({P_D_BLOCK})",
)
_require(pHalfXferElems == P_BLOCK_BYTES, f"P half ({pHalfXferElems} elems) must equal one TMA chunk P_BLOCK_BYTES ({P_BLOCK_BYTES})")


_sdpa_h = make_sdpa_helpers(CFG, lpt_q_tiles_in_cga_units=True)
# qtrim variant: collapses the KV loop for CGA tiles entirely past the
# per-batch actual Q length (SEQ_Q_LENS_PRESENT; folds to plain bounds otherwise).
_bounds_for_tile = _sdpa_h.bounds_for_tile_qtrim
_resolve_seqlen_kv = _sdpa_h.resolve_seqlen_kv
_resolve_seqlen_q = _sdpa_h.resolve_seqlen_q


_decode_initial = _sdpa_h.decode_initial
_decode_payload = _sdpa_h.decode_payload


from cudnn.sdpa.fwd.kernels.thd_origins import build_thd_origins, origin_map_ptr, origin_tensors, origin_tma_slice
from cudnn.frost.tile_dsl.thd import exit_if_dead_thd_cluster, thd_port_origin
from cudnn.sdpa.fwd.kernels.thd_helpers import build_thd_meta_o_kv_descs_kernel as _build_thd_meta_o_kv_descs_kernel, TENSOR_MAP_QWORDS, THD_SETUP_THREADS

_TENSOR_MAP_QWORDS = TENSOR_MAP_QWORDS
# The setup kernel builds the THD metadata buffer DEVICE-side from the
# caller's length tensors and publishes the live unit total the persistent
# scheduler stops at (issue #552) — no length ever reaches the host.
_dispatch_decode_initial = _sdpa_h.dispatch_decode_initial
_dispatch_decode_payload = _sdpa_h.dispatch_decode_payload
_thd_tma_offsets = _sdpa_h.thd_tma_offsets

# === PackGQA ===
HEADS_PER_TILE = CFG.QH_PER_KH if CFG.PACK_GQA else 1
TOKENS_PER_TILE = CFG.TILE_M // HEADS_PER_TILE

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
MAY_BE_EMPTY = _split_h.MAY_BE_EMPTY
_decode_initial_split = _split_h.decode_initial_split
_decode_payload_split = _split_h.decode_payload_split
_bounds_for_tile_split = _split_h.bounds_for_tile_split
_nomask_range_split = _split_h.nomask_range_split
_partial_batch = _split_h.partial_batch


# === Paged KV (see prefill_d128_f16_sm100.py for the design notes) ===
#
# A K tile is TILE_N/CTA_MMA rows per CTA, a V tile the full TILE_N rows; each
# is loaded as a stack of page-sized row boxes (or one box inside a taller
# page), so no box ever straddles a page. On this role-split flavor the K
# boxes are issued by the sub-group 0 CTAs and the V boxes by the sub-group 1
# CTAs (each pair walks its own block table); the box geometry is the d256
# flavor's (cga2 pair per sub-group: K 64 rows/CTA, V 128 rows x TILE_O/2 cols).
PAGED_KV = bool(CFG.PAGED_KV)
PAGE_SIZE = CFG.PAGE_SIZE if PAGED_KV else 0
_K_TILE_ROWS = CFG.TILE_N // CFG.CTA_MMA
K_BOX_ROWS = min(PAGE_SIZE, _K_TILE_ROWS) if PAGED_KV else _K_TILE_ROWS
V_BOX_ROWS = min(PAGE_SIZE, CFG.TILE_N) if PAGED_KV else CFG.TILE_N
K_BOXES = _K_TILE_ROWS // K_BOX_ROWS
V_BOXES = CFG.TILE_N // V_BOX_ROWS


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
    # 1-element fp32 DEVICE scales (Rule 3: no host readback anywhere).  The
    # kernel folds descale_q*descale_k into scale_softmax_log2 and
    # descale_v*scale_o into o_scale_fused; the scalar args carry only the
    # bases (attn*log2(e) and 1.0).  descale_s_t / scale_s_t (keyword
    # arguments) scale O by their product.
    descale_q_t: cute.Tensor,
    descale_k_t: cute.Tensor,
    descale_v_t: cute.Tensor,
    scale_o_t: Optional[cute.Tensor],
    amax_o_tensor: cute.Tensor,
    # Dense padded-Q trim: separate (B,)-int32 per-batch Q lengths (mirrors
    # cuDNN's SEQLEN_Q pointer / FA's seqused_q). None unless
    # CFG.SEQ_Q_LENS_PRESENT — the DSL specializes on None, so the flag-off
    # ABI is unchanged.
    seq_q_lens_addr: cutlass.Int64 = 0,
    o_partial_f32: Optional[cute.Tensor] = None,
    block_table_tensor: Optional[cute.Tensor] = None,
    block_table_v_tensor: Optional[cute.Tensor] = None,
    paged_hnd: cutlass.Constexpr[bool] = False,
    thd_origins: Optional[cute.Tensor] = None,
    descale_s_t: Optional[cute.Tensor] = None,
    scale_s_t: Optional[cute.Tensor] = None,
) -> None:
    if cutlass.const_expr(CFG.SPLIT_KV > 1):
        _initialize_split_amax(amax_o_tensor)
    if cutlass.const_expr(thd_origins is not None):
        # Every role exits before a dead initial unit can acquire a sentinel map.
        exit_if_dead_thd_cluster(seq_kv_lens_tensor, n_batch, CFG.CGA_M)
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    tidx, _, _ = cute.arch.thread_idx()

    bidx = cute.arch.block_idx()[0]
    bidy = cute.arch.block_idx()[1]
    bidz = cute.arch.block_idx()[2]

    # Each physical CTA runs ONE role (sg0 OR sg1), so the alias collapses to
    # max(Q, K_ring, V_ring, O).  Sized in BYTES, not elements: the O view uses
    # the OUTPUT dtype, which is WIDER than the FP8 input on the FP8 -> BF16 /
    # FP16 path (oBufferElems * BPE_O = 128 KiB at BPE_O=2 vs 64 KiB at FP8-out).
    # The array is allocated as STORAGE_DTYPE (1 byte at FP8), so element count
    # == byte count.  Using raw element counts here under-allocates at BPE_O=2 —
    # the half O store then overflows into sP_xfer and returns garbage / NaN.
    _ALIAS_ELEMS = max(
        qBufferElems * CFG.BPE,
        oBufferElems * CFG.BPE_O,
        CFG.STAGES_KV * kBufferElems * CFG.BPE,
        CFG.STAGES_KV * vBufferElems * CFG.BPE,
    )
    sAliased_raw = cutlass.Array(STORAGE_DTYPE, _ALIAS_ELEMS, alignment=1024, space=cutlass.AddressSpace.smem)
    sQ_raw = sAliased_raw
    sK_raw = sAliased_raw
    sV_raw = sAliased_raw
    # sg1 epilogue O staging (after BMM2 drains V).  REINTERPRET the FP8-typed
    # alias backing as OUT_STORAGE_DTYPE so the epilogue SMEM-store offsets and
    # the TMA subtile stride advance in BPE_O units, not the alloc dtype's
    # 1-byte units (frost-tile-dsl.md § 5: TMA subtile stride is in ALLOC-dtype
    # elements).  A no-op recast for FP8 output; required for half output.
    sO_raw = cutlass.Array(sAliased_raw.data_ptr(), shape=oBufferElems, dtype=OUT_STORAGE_DTYPE, alignment=1024)

    sP_xfer_raw = cutlass.Array(P_STORAGE_DTYPE, CFG.XFER_STAGES * pXferElems, alignment=128, space=cutlass.AddressSpace.smem)
    sAlpha_xfer_raw = cutlass.Array(cutlass.Float32, CFG.XFER_STAGES * CFG.TILE_M, alignment=128, space=cutlass.AddressSpace.smem)
    sStats_xfer_raw = cutlass.Array(cutlass.Float32, 2 * CFG.TILE_M, alignment=128, space=cutlass.AddressSpace.smem)
    sLSE_raw = cutlass.Array(cutlass.Float32, CFG.TILE_M, alignment=128, space=cutlass.AddressSpace.smem)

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
        stages=1,
        leading_byte_offset=0,
        stride_byte_offset=0,
        layout=SMEM_LAYOUT_O,
        tma_loads_per_tile=TMA_O_ITERS_HOST,
        tma_granu_elems=TMA_O_GRANU_ELEMS_HOST,
        tma_subtile_stride_elems=CFG.TILE_M * TMA_O_GRANU_ELEMS_HOST,
    )

    bars = _make_d512_sm100_bars(CFG, N_O_CHUNKS)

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

    cta_id_x = cute.arch.block_idx_in_cluster() if cutlass.const_expr(CFG.CTA_MMA == 2) else cutlass.Int32(0)
    cta_in_pair = (cta_id_x & cutlass.Int32(1)) if cutlass.const_expr(CFG.CTA_MMA == 2) else cutlass.Int32(0)
    leader_cta_id = (cta_id_x & cutlass.Int32(~1 & 0xFFFFFFFF)) if cutlass.const_expr(CFG.CTA_MMA == 2) else cutlass.Int32(0)
    mcast_mask = (cutlass.Int32(3) << leader_cta_id) if cutlass.const_expr(CFG.CTA_MMA == 2) else cutlass.Int32(0)
    sg0_mcast_mask = cutlass.Int32(0x3)
    tma_mcast_mask = (cutlass.Int16(1) << cta_id_x.to(cutlass.Int16)) if cutlass.const_expr(CFG.CTA_MMA == 2) else cutlass.Int16(0)
    is_leader = cta_in_pair == cutlass.Int32(0)

    # Device-scale fold: every thread loads the four 1-element fp32 scales
    # (same addresses -> L2 broadcast, negligible) and folds them into the
    # softmax scale and the output scale.
    _dsc_q = cutlass.Float32(cutlass.make_array_view(descale_q_t)[0])
    _dsc_k = cutlass.Float32(cutlass.make_array_view(descale_k_t)[0])
    _dsc_v = cutlass.Float32(cutlass.make_array_view(descale_v_t)[0]) * _s_gain(scale_s_t, descale_s_t)
    _scl_o = _scale_or_one(scale_o_t)
    scale_softmax_log2 = cute.math.abs(scale_softmax_log2 * _dsc_q * _dsc_k)
    o_scale_fused = o_scale_fused * _dsc_v * _scl_o

    sg_id = cta_id_x // cutlass.Int32(CFG.CTA_MMA)
    is_sg0 = sg_id == cutlass.Int32(0)
    is_sg1 = sg_id == cutlass.Int32(1)
    cross_sg_peer = cta_id_x ^ cutlass.Int32(CFG.CTA_MMA)

    is_cga_first_cta = cta_id_x == cutlass.Int32(0)

    if warp_idx == 0:
        if nvvm.elect_sync():
            bars.mb_tma_q_full.init()
            bars.mb_tma_q_empty.init()
            for ks in cutlass.range_constexpr(CFG.STAGES_KV):
                bars.mb_tma_k_full[ks].init()
                bars.mb_tma_k_empty[ks].init()
                bars.mb_tma_v_full[ks].init()
                bars.mb_tma_v_empty[ks].init()

            for p in cutlass.range_constexpr(CFG.XFER_STAGES):
                bars.mb_bmm1_done[p].init()
                bars.mb_bmm2_done[p].init()
                bars.mb_s_acc_empty[p].init()
                for c in cutlass.range_constexpr(CFG.N_BMM2_CHUNKS):
                    bars.mb_bmm2_ready[p * CFG.N_BMM2_CHUNKS + c].init()

                p_full_init = cutlass.Int32(
                    arith.select(
                        is_leader.ir_value(),
                        cutlass.Int32(CFG.CTA_MMA).ir_value(),
                        cutlass.Int32(CFG.ONE_LANE).ir_value(),
                    )
                )
                for h in cutlass.range_constexpr(P_XFER_HALVES):
                    bars.mb_p_xfer_full[p * P_XFER_HALVES + h].init(override_count=p_full_init)
                    bars.mb_p_xfer_empty[p * P_XFER_HALVES + h].init()
                bars.mb_alpha_xfer_full[p].init()
                bars.mb_alpha_xfer_empty[p].init()

            bars.mb_stats_xfer_full.init()
            bars.mb_stats_xfer_empty.init()

            for c in cutlass.range_constexpr(N_O_CHUNKS):
                bars.mb_tma_o_full[c].init()
            bars.mb_tma_o_empty.init()

            bars.mb_empty_mainloop.init()
            bars.mb_tmem_dealloc.init()

            bars.mb_q_utccp_done.init()

            for s in range(CFG.SCHEDULER_STAGES):
                nvvm.mbarrier_init(sched.mb_scheduler.subview(s), CFG.ONE_LANE)
                nvvm.mbarrier_init(sched.mb_read_tile_id.subview(s), READ_TILE_ARRIVERS)

    nvvm.fence_mbarrier_init()
    nvvm.barrier_cta_sync()

    if cutlass.const_expr(CFG.CTA_MMA == 2):
        cga_arrive()
        cga_wait()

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
            o_scale_fused=o_scale_fused,
            amax_o_tensor=amax_o_tensor,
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
            qh_per_kh=qh_per_kh,
            o_partial_f32=o_partial_f32,
            thd_origins=thd_origins,
        )

    elif warp_idx == cutlass.Int32(CFG.MMA_WARP_ID):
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
                leader_cta_id=leader_cta_id,
                qh_per_kh=qh_per_kh,
                descale_q_t=descale_q_t,
                descale_k_t=descale_k_t,
            )
        else:
            _mma_warp_non_leader(
                is_sg0=is_sg0,
                is_sg1=is_sg1,
                seqlen_q=seqlen_q,
                seqlen_kv=seqlen_kv,
                sQ=sQ,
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
                leader_cta_id=leader_cta_id,
                qh_per_kh=qh_per_kh,
            )

    elif warp_idx == cutlass.Int32(CFG.TMALDG_WARP_ID):
        nvvm.prefetch_tensormap(tma_q_desc.get_ptr())
        nvvm.prefetch_tensormap(tma_k_desc.get_ptr())
        nvvm.prefetch_tensormap(tma_v_desc.get_ptr())
        _tmaldg_warp_group(
            is_sg0=is_sg0,
            is_sg1=is_sg1,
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
            is_leader=is_leader,
            cta_in_pair=cta_in_pair,
            tma_mcast_mask=tma_mcast_mask,
            o_desc_words=o_desc_words,
            block_table_tensor=block_table_tensor,
            block_table_v_tensor=block_table_v_tensor,
            paged_hnd=paged_hnd,
            thd_origins=thd_origins,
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
            o_desc_words=o_desc_words,
            qh_per_kh=qh_per_kh,
            seqlen_kv=seqlen_kv,
        )

    else:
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


# Only the common dense CLC path has a single scheduler publisher.
# THD/predecode retains local schedulers and broadcast credits.
if not CFG.THD_VARLEN:
    from cudnn.frost.tile_dsl.scheduler import read_tile_id_arrive_on_leader as read_tile_id_arrive


@cute.jit
def _sg0_softmax_kv_iter(
    apply_mask: bool,
    kv_loop,
    sg0_xfer_state,
    bmm1_done_state,
    total_max,
    total_max_safe,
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
):
    cur_parity_S = sg0_xfer_state.idx
    cur_phase_S = sg0_xfer_state.phase
    bars.mb_bmm1_done[bmm1_done_state.idx].wait(bmm1_done_state.phase)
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
        # schedule the arrive between the two chunk loads -- and on the sm107 twin it did, once the mask code got
        # shorter (the bit-word mask form): the parked MMA then overwrites the S parity slot under the still-pending
        # second read, which shows as a two-launch delta on O.  The dense arm is ordered by its own wait(LOAD)
        # right after tmem_load_tile; the d128 / d192 / d256 kernels by their P `tcgen05.st` + `wait(STORE)`
        # data dependency.  One instruction per masked KV tile.
        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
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
                mask_value=float("-inf"),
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
        reg_S_tile = tmem_load_tile(s_addr_base, num_elems=CFG.TILE_N)
        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
        current_max_raw = row_max_reduction(reg_S_tile.vec)
    current_max = current_max_raw * scale_log2  # -inf when the whole iteration is masked

    bars.mb_s_acc_empty[cur_parity_S].arrive(cta_group=CFG.CTA_MMA, leader_cta_id=leader_cta_id)

    # total_max starts at -inf: a live iteration always clears the threshold
    # (real - (-inf) = +inf), a fully-masked one never does (-inf - x = -inf
    # or NaN; ordered > is false for both), so dead iterations never move it.
    update_cond = (current_max - total_max) > RESCALE_THRESHOLD_F32
    total_max = cutlass.Float32(
        arith.select(
            update_cond.ir_value(),
            current_max.ir_value(),
            total_max.ir_value(),
        )
    )
    # Canonical 0-substitution at point of use, on BOTH alpha operands;
    # min(., 0) guards the dead->alive drop of the safe max (total_sum is
    # still 0 there).  total_max_safe starts at -inf: iter-0 alpha = 0.
    new_total_max_safe = _p_cast_offset(row_max_for_exp2(total_max))
    alpha = cute.math.exp2(
        cute.math.min(total_max_safe - new_total_max_safe, cutlass.Float32(0.0)),
        fastmath=True,
    )
    total_max_safe = new_total_max_safe

    alpha_pair = cutlass.Vector.from_elements((alpha, alpha), cutlass.Float32)
    total_sum_vec = total_sum_vec * alpha_pair
    p_slot_base = cur_parity_S * cutlass.Int32(pXferElems)
    for chunk in cutlass.range_constexpr(P_XFER_HALVES):
        chunk_slot = cur_parity_S * cutlass.Int32(P_XFER_HALVES) + cutlass.Int32(chunk)
        bars.mb_p_xfer_empty[chunk_slot].wait(cur_phase_S)

        reg_S_chunk = reg_S_tile[chunk * P_D_BLOCK : (chunk + 1) * P_D_BLOCK].vec
        reg_P_fp32_chunk = cute.math.exp2(reg_S_chunk * scale_log2 - total_max_safe, fastmath=True)
        reg_P_half_chunk = reg_P_fp32_chunk.to(P_STORAGE_DTYPE)
        total_sum_vec = total_sum_vec + row_reduction_pair(reg_P_fp32_chunk)

        smem_off = cutlass.Int32(chunk * P_BLOCK_BYTES) + tid_in_wg * cutlass.Int32(P_D_BLOCK)
        smem_ptr = sP_xfer_raw.subview(p_slot_base + smem_off).data_ptr()
        smem_ptr.store_swizzled(reg_P_half_chunk, alignment=64, swizzle=P_SMEM_SWIZZLE)

        if cutlass.const_expr(chunk == 0):
            alpha_slot = sAlpha_xfer_raw.subview(cur_parity_S * cutlass.Int32(CFG.TILE_M) + tid_in_wg)
            alpha_slot.store(alpha)

        nvvm.fence_proxy("async.shared", space="cta")
        nvvm.barrier_cta_sync(barrier_id=8, thread_count=128)

        ship_pred = is_lead_warp & nvvm.elect_sync()

        if cutlass.const_expr(chunk == 0):
            local_alpha_src = sAlpha_xfer_raw.subview(cur_parity_S * cutlass.Int32(CFG.TILE_M))
            peer_alpha_dst = nvvm.mapa(local_alpha_src, cross_sg_peer, addrspace=7)
            peer_alpha_full_mbar = nvvm.mapa(bars.mb_alpha_xfer_full[cur_parity_S].smem_ptr, cross_sg_peer, addrspace=7)
            cp_async_bulk_shared_cluster_shared_cta(
                peer_alpha_dst,
                local_alpha_src,
                peer_alpha_full_mbar,
                alphaXferBytes,
                pred=ship_pred,
            )
        local_p_src = sP_xfer_raw.subview(p_slot_base + cutlass.Int32(chunk * pHalfXferElems))
        peer_p_dst = nvvm.mapa(local_p_src, cross_sg_peer, addrspace=7)
        peer_p_full_mbar = nvvm.mapa(bars.mb_p_xfer_full[chunk_slot].smem_ptr, cross_sg_peer, addrspace=7)
        cp_async_bulk_shared_cluster_shared_cta(
            peer_p_dst,
            local_p_src,
            peer_p_full_mbar,
            pHalfXferBytes,
            pred=ship_pred,
        )

    return (sg0_xfer_state, bmm1_done_state, total_max, total_max_safe, total_sum_vec)


@cute.jit
def _compute_warp_group(
    is_sg0,
    is_sg1,
    seqlen_q,
    seqlen_kv,
    scale_log2,
    o_scale_fused,
    amax_o_tensor,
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
    qh_per_kh,
    o_partial_f32=None,
    thd_origins: Optional[cute.Tensor] = None,
):
    nvvm.barrier_cta_sync(barrier_id=1, thread_count=32 * (CFG.SOFTMAX_WG_WARPS + 1))
    tmem_base_addr = tmem_ptr_i32.load()
    tmem_raw = nvvm.make_tmem_ptr(tmem_base_addr, cutlass.Int8)

    tid_in_wg = cute.arch.thread_idx()[0]
    wid_in_wg = tid_in_wg // cutlass.Int32(32)
    is_lead_warp = wid_in_wg == cutlass.Int32(0)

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

    if cutlass.const_expr(CFG.MASK_FLAGS == 0 and SPLIT_KV == 1):
        kv_left = cutlass.Int32(0)
        kv_unmasked_lo = cutlass.Int32(0)
        kv_unmasked_hi = seqlen_kv // cutlass.Int32(CFG.TILE_N)
        kv_right = seqlen_kv // cutlass.Int32(CFG.TILE_N)
        eff_seqlen_kv = seqlen_kv
    elif cutlass.const_expr(CFG.MASK_FLAGS == 0):
        # Unmasked, so this split's whole slice is the unmasked band.
        kv_left, kv_right = _nomask_range_split(seqlen_kv, split_idx)
        kv_unmasked_lo = kv_left
        kv_unmasked_hi = kv_right
        eff_seqlen_kv = seqlen_kv
    else:
        eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
        eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
        bounds_init = _bounds_for_tile_split(q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx, split_idx, CFG.QH_PER_KH)
        kv_left = bounds_init.left
        kv_unmasked_lo = bounds_init.unmasked_lo
        kv_unmasked_hi = bounds_init.unmasked_hi
        kv_right = bounds_init.right

    _O_EPI_SWIZZLE = cutlass.Swizzle(3, 4, 3)

    O_EPI_BLOCK_SIZE = 64 // CFG.BPE_O
    O_TMA_ITERS = (CFG.TILE_O * CFG.BPE_O) // CFG.O_SWZ_BYTES
    O_D_BLOCK = CFG.TILE_O // O_TMA_ITERS
    O_TMA_GRANU_ELEMS = CFG.TILE_M * O_D_BLOCK
    O_BLOCKS_PER_SUB = 128 // O_EPI_BLOCK_SIZE
    O_CHUNK_ELEMS = 128 // CFG.BPE_O

    bmm1_done_state = PipelineState.start(phase=0)
    sg0_xfer_state = PipelineState.start(phase=1)
    stats_xfer_empty_state = PipelineState.start(phase=1)

    alpha_full_state = PipelineState.start(phase=0)
    sg1_bmm2_done_state = PipelineState.start(phase=0)
    stats_xfer_full_state = PipelineState.start(phase=0)
    epilogue_state = PipelineState.start(phase=1)

    total_max = NEG_INF_F32
    total_max_safe = NEG_INF_F32
    total_sum_vec = cutlass.Vector.from_elements(
        (cutlass.Float32(0.0), cutlass.Float32(0.0)),
        cutlass.Float32,
    )

    while is_valid_tile > cutlass.Int32(0):
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE)

        if is_sg0:
            total_max = NEG_INF_F32
            total_max_safe = NEG_INF_F32
            total_sum_vec = cutlass.Vector.from_elements(
                (cutlass.Float32(0.0), cutlass.Float32(0.0)),
                cutlass.Float32,
            )

            # PackGQA: q_abs is the row's TOKEN index (row // G): every mask
            # predicate downstream is a token-space compare, and all G rows of one
            # token share it.
            q_abs = q_super_idx * cutlass.Int32(CFG.TILES_Q * TOKENS_PER_TILE) + (tid_in_wg // cutlass.Int32(HEADS_PER_TILE))

            if cutlass.const_expr(MAY_BE_EMPTY) and (kv_right <= kv_left):
                pass
            else:
                if cutlass.const_expr(CFG.MASK_FLAGS == 0):
                    for _kv in cutlass.range(kv_left, kv_right, 1, unroll=1):
                        sg0_xfer_state, bmm1_done_state, total_max, total_max_safe, total_sum_vec = _sg0_softmax_kv_iter(
                            False,
                            _kv,
                            sg0_xfer_state,
                            bmm1_done_state,
                            total_max,
                            total_max_safe,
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
                        sg0_xfer_state, bmm1_done_state, total_max, total_max_safe, total_sum_vec = _sg0_softmax_kv_iter(
                            True,
                            _kv,
                            sg0_xfer_state,
                            bmm1_done_state,
                            total_max,
                            total_max_safe,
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
                        sg0_xfer_state, bmm1_done_state, total_max, total_max_safe, total_sum_vec = _sg0_softmax_kv_iter(
                            False,
                            _kv,
                            sg0_xfer_state,
                            bmm1_done_state,
                            total_max,
                            total_max_safe,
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
                        sg0_xfer_state, bmm1_done_state, total_max, total_max_safe, total_sum_vec = _sg0_softmax_kv_iter(
                            True,
                            _kv,
                            sg0_xfer_state,
                            bmm1_done_state,
                            total_max,
                            total_max_safe,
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

            bars.mb_stats_xfer_empty.wait(stats_xfer_empty_state.phase)
            stats_xfer_empty_state = advance(stats_xfer_empty_state, 1)

            final_sum = total_sum_vec[0] + total_sum_vec[1]
            stats_sum_slot = sStats_xfer_raw.subview(tid_in_wg)
            stats_max_slot = sStats_xfer_raw.subview(cutlass.Int32(CFG.TILE_M) + tid_in_wg)
            stats_sum_slot.store(final_sum)
            stats_max_slot.store(total_max_safe)

            nvvm.fence_proxy("async.shared", space="cta")
            nvvm.barrier_cta_sync(barrier_id=8, thread_count=128)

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
            tmem_O_base = tmem_base_addr + cutlass.Int32(LAYOUT.O_OFF)

            if cutlass.const_expr(MAY_BE_EMPTY) and (kv_right <= kv_left):
                bars.mb_empty_mainloop.arrive_on_peer(leader_cta_id, pred=is_lead_warp & nvvm.elect_sync())
            else:
                cur_parity_0 = alpha_full_state.idx
                bars.mb_bmm2_ready[cur_parity_0 * cutlass.Int32(CFG.N_BMM2_CHUNKS)].arrive(cta_group=CFG.CTA_MMA, leader_cta_id=leader_cta_id)
                bars.mb_bmm2_ready[cur_parity_0 * cutlass.Int32(CFG.N_BMM2_CHUNKS) + cutlass.Int32(1)].arrive(
                    cta_group=CFG.CTA_MMA, leader_cta_id=leader_cta_id
                )

                bars.mb_alpha_xfer_full[cur_parity_0].arrive(n_bytes=alphaXferBytes, pred=is_lead_warp & nvvm.elect_sync())
                bars.mb_alpha_xfer_full[cur_parity_0].wait(alpha_full_state.phase)
                alpha_full_state = advance(alpha_full_state, CFG.XFER_STAGES)

                bars.mb_alpha_xfer_empty[cur_parity_0].arrive_on_peer(cross_sg_peer)

                CORR_BLOCK_SIZE = 16
                CORR_BLOCKS_TOTAL = CFG.TILE_O // CORR_BLOCK_SIZE
                CORR_BLOCKS_PER_HALF = CORR_BLOCKS_TOTAL // 2

                for _kv in cutlass.range(kv_left + cutlass.Int32(1), kv_right, 1, unroll=1):
                    cur_parity = alpha_full_state.idx

                    bars.mb_alpha_xfer_full[cur_parity].arrive(n_bytes=alphaXferBytes, pred=is_lead_warp & nvvm.elect_sync())
                    bars.mb_alpha_xfer_full[cur_parity].wait(alpha_full_state.phase)
                    alpha_full_state = advance(alpha_full_state, CFG.XFER_STAGES)

                    bars.mb_bmm2_done[sg1_bmm2_done_state.idx].wait(sg1_bmm2_done_state.phase)
                    sg1_bmm2_done_state = advance(sg1_bmm2_done_state, CFG.XFER_STAGES)

                    alpha_addr = sAlpha_xfer_raw.subview(cur_parity * cutlass.Int32(CFG.TILE_M) + tid_in_wg)
                    alpha_corr = alpha_addr.load()

                    alpha_is_one = alpha_corr == cutlass.Float32(1.0)
                    all_alpha_one = vote_sync(0xFFFFFFFF, alpha_is_one, VoteSync.ALL)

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

                    bars.mb_alpha_xfer_empty[cur_parity].arrive_on_peer(cross_sg_peer)
                    bars.mb_bmm2_ready[cur_parity * cutlass.Int32(CFG.N_BMM2_CHUNKS)].arrive(cta_group=CFG.CTA_MMA, leader_cta_id=leader_cta_id)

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

                    bars.mb_bmm2_ready[cur_parity * cutlass.Int32(CFG.N_BMM2_CHUNKS) + cutlass.Int32(1)].arrive(
                        cta_group=CFG.CTA_MMA, leader_cta_id=leader_cta_id
                    )

            bars.mb_bmm2_done[sg1_bmm2_done_state.idx].wait(sg1_bmm2_done_state.phase)
            sg1_bmm2_done_state = advance(sg1_bmm2_done_state, CFG.XFER_STAGES)

            bars.mb_tma_o_empty.wait(epilogue_state.phase)
            epilogue_state = advance(epilogue_state, 1)

            bars.mb_stats_xfer_full.arrive(n_bytes=statsXferBytes, pred=is_lead_warp & nvvm.elect_sync())
            bars.mb_stats_xfer_full.wait(stats_xfer_full_state.phase)
            stats_xfer_full_state = advance(stats_xfer_full_state, 1)

            ell_addr = sStats_xfer_raw.subview(tid_in_wg)
            max_addr = sStats_xfer_raw.subview(cutlass.Int32(CFG.TILE_M) + tid_in_wg)
            final_ell = ell_addr.load()
            final_max = max_addr.load()

            # One lane returns the Stats slot for the whole compute group.
            # Every warp must finish both loads before that credit lets sg0
            # refill the slot through its asynchronous cross-CTA bulk copy.
            # The post-load proxy fence orders those reads against the refill;
            # the group barrier joins all readers before the elected release.
            nvvm.fence_proxy("async.shared", space="cta")
            nvvm.barrier_cta_sync(barrier_id=8, thread_count=32 * CFG.SOFTMAX_WG_WARPS)
            bars.mb_stats_xfer_empty.arrive_on_peer(cross_sg_peer, pred=is_lead_warp & nvvm.elect_sync())

            q_row_global = q_super_idx * cutlass.Int32(CFG.TILES_Q * TOKENS_PER_TILE) + (tid_in_wg // cutlass.Int32(HEADS_PER_TILE))
            row_head_idx = head_idx * cutlass.Int32(HEADS_PER_TILE) + (tid_in_wg % cutlass.Int32(HEADS_PER_TILE))
            LN2 = cutlass.Float32(0.6931471805599453)
            if cutlass.const_expr(CFG.HAS_SINK):
                sinks_arr = cutlass.make_array_view(sinks_tensor)
                sink_logit = sinks_arr[row_head_idx]
                final_max_nat = final_max * LN2
                new_max_nat = cute.math.max(final_max_nat, sink_logit)
                scale_sink = cute.math.exp(final_max_nat - new_max_nat, fastmath=True)
                new_sum = final_ell * scale_sink + cute.math.exp(sink_logit - new_max_nat, fastmath=True)
                # FP8: fold the dequant scale (descale_v * scale_o) into beta so
                # the O cast lands in the output scale.  o_scale_fused is 1.0
                # times the two device scales (see _kernel's fold).
                beta = (scale_sink * o_scale_fused) / new_sum
                lse = new_max_nat + cute.math.log(new_sum, fastmath=True)
            else:
                final_ell_safe = cute.math.max(final_ell, cutlass.Float32(1e-30))
                beta = o_scale_fused / final_ell_safe
                lse = final_max * LN2 + cute.math.log(final_ell_safe, fastmath=True)
                # Dead row (no valid KV column at all): O := 0, LSE := -inf.
                # final_ell >= 1 for any alive row so this never fires spuriously.
                row_dead = final_ell <= cutlass.Float32(0.0)
                neg_inf_lse = cutlass.Float32(float("-inf"))
                beta = cutlass.Float32(arith.select(row_dead.ir_value(), cutlass.Float32(0.0).ir_value(), beta.ir_value()))
                lse = cutlass.Float32(arith.select(row_dead.ir_value(), neg_inf_lse.ir_value(), lse.ir_value()))

            if cutlass.const_expr(CFG.SEQ_Q_LENS_PRESENT):
                # Dense padded-Q trim (cuDNN >= 9.14): q rows >= seq_len_q[b]
                # write O := 0 / LSE := -inf.  Applied AFTER the sink branch on
                # purpose — a trimmed row is dead even with a sink.  Per-batch
                # q lens come in via the dedicated seq_q_lens_addr parameter.
                # (q_row_global — the row's token index — is computed above,
                # before the sink fold, which needs the row's head; beta feeds
                # the O normalization in the store loop below.)
                _sq_arr = cute.make_tensor(cute.make_ptr(cutlass.Int32, seq_q_lens_addr, cute.AddressSpace.gmem, assumed_align=4), cute.make_layout(1 << 24))
                _q_len_b = cutlass.Int32(_sq_arr[batch_idx])
                row_trim = q_row_global >= _q_len_b
                neg_inf_trim = cutlass.Float32(float("-inf"))
                beta = cutlass.Float32(arith.select(row_trim.ir_value(), cutlass.Float32(0.0).ir_value(), beta.ir_value()))
                lse = cutlass.Float32(arith.select(row_trim.ir_value(), neg_inf_trim.ir_value(), lse.ir_value()))

            # Base-2 Stats (stats_use_log2): natural LSE * log2(e); -inf stays -inf.
            if cutlass.const_expr(CFG.STATS_LOG2):
                lse = lse * cutlass.Float32(1.4426950408889634)

            # amax_o = max over VALID rows of |o_scaled| (the fp32 pre-cast
            # output).  The adapter divides by scale_o on device afterwards to
            # give the pre-quant output amax (cuDNN's FP8 reference semantics).
            _amax_o_ptr = Pointer(amax_o_tensor.iterator.raw_ptr(), dtype=cutlass.Int32)
            _amax_o_local = cutlass.Float32(0.0)
            # beta == 0 is exactly "this row's output must be zero": the no-sink
            # dead-row select, the padded-Q trim select, and a degenerate
            # scale_o all land here.  The sink branch keeps beta > 0 (new_sum is
            # strictly positive), so no alive row is caught.  Needed because an
            # empty mainloop never writes O TMEM — `garbage * 0` cannot zero a
            # NaN, and a single NaN would poison the global amax through
            # atomicMax.
            _row_zero = beta == cutlass.Float32(0.0)
            _zero_f = cutlass.Float32(0.0)

            sO_base = sO[0].base

            if cutlass.const_expr(_FP32_PARTIALS):
                # fp32 partials: same TMEM walk as the staged path -- including its
                # sub-block permutation -- but the accumulator goes straight to the
                # workspace instead of being cast into sO and TMA-stored.  The
                # per-chunk publishes still happen: the store warp waits on them.
                _op32 = cutlass.make_array_view(o_partial_f32)
                # d512 is an ENVELOPE flavor too: a graph with d_v < CFG.TILE_O
                # gets a slab that narrow, so the store bounds itself on the
                # tensor extent rather than the tile width (the staged TMA path
                # clipped it).  See _common_sm100.store_fp32_partial_tile.
                _d_v32 = cutlass.const_expr(o_partial_f32.shape[3])
                _o_b32 = _partial_batch(batch_idx, split_idx, n_batch)
                _valid32 = q_row_global < seqlen_q
                for b in cutlass.range_constexpr(CFG.TILE_O // O_EPI_BLOCK_SIZE):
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
                    o_scaled = o_fp32 * beta
                    if _valid32:
                        _row_out = _op32[_o_b32, q_row_global, row_head_idx, :]
                        for _j in cutlass.range_constexpr(O_EPI_BLOCK_SIZE):
                            # NaN * 0.0 is NaN: an empty mainloop never wrote O TMEM, so the
                            # beta-zeroed scale does not sanitize a dead row on its own.
                            if cutlass.const_expr(b * O_EPI_BLOCK_SIZE + _j < _d_v32):
                                _row_out[cutlass.Int32(b * O_EPI_BLOCK_SIZE + _j)] = cutlass.Float32(
                                    arith.select(row_dead.ir_value(), cutlass.Float32(0.0).ir_value(), o_scaled[_j].ir_value())
                                )
                    if ((b + 1) * O_EPI_BLOCK_SIZE) % O_CHUNK_ELEMS == 0:
                        chunk = (b * O_EPI_BLOCK_SIZE) // O_CHUNK_ELEMS
                        nvvm.fence_proxy("async.shared", space="cta")
                        bars.mb_tma_o_full[chunk].arrive()
            else:
                for b in cutlass.range_constexpr(CFG.TILE_O // O_EPI_BLOCK_SIZE):
                    b_intra = b & (O_BLOCKS_PER_SUB - 1)
                    b_sub = b // O_BLOCKS_PER_SUB
                    tmem_sub = ((b_sub & 1) << 1) | ((b_sub & 2) >> 1)
                    tmem_block = tmem_sub * O_BLOCKS_PER_SUB + b_intra

                    o_half = cutlass.Vector.from_elements(
                        tuple(OUT_STORAGE_DTYPE(0.0) for _ in range(O_EPI_BLOCK_SIZE)),
                        OUT_STORAGE_DTYPE,
                    )
                    if cutlass.const_expr(not MAY_BE_EMPTY) or (kv_right > kv_left):
                        o_addr = tmem_O_base + cutlass.Int32(tmem_block * O_EPI_BLOCK_SIZE)
                        o_fp32 = nvvm.tcgen05_ld(
                            "32x32b",
                            nvvm.make_tmem_ptr(o_addr, cutlass.Float32),
                            num=O_EPI_BLOCK_SIZE,
                        )
                        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
                        o_scaled = o_fp32 * beta
                        # amax over |o_scaled| via a ternary tree (see
                        # _abs_max_tree): a running `acc = max(acc, |e|)` would
                        # build a TILE_O-deep dependency chain through the
                        # epilogue's critical path.  No per-element dead-row select
                        # is needed -- a fully-masked row still has its O TMEM
                        # written by the MMA (P is zero, so O accumulates zero), and
                        # the only path leaving O TMEM unwritten is the empty
                        # mainloop, which the MAY_BE_EMPTY guard above skips.  One
                        # select on the row's scalar result covers it.
                        _amax_o_local = cute.math.max(_amax_o_local, _abs_max_tree(o_scaled, O_EPI_BLOCK_SIZE), ftz=True)
                        o_half = o_scaled.to(OUT_STORAGE_DTYPE)

                    col_offset_const = (b * O_EPI_BLOCK_SIZE) % O_D_BLOCK
                    block_idx_const = (b * O_EPI_BLOCK_SIZE) // O_D_BLOCK
                    block_offset_const = block_idx_const * O_TMA_GRANU_ELEMS
                    smem_offset = cutlass.Int32(block_offset_const + col_offset_const) + tid_in_wg * cutlass.Int32(O_D_BLOCK)
                    smem_ptr = sO_base.subview(smem_offset).data_ptr()
                    smem_ptr.store_swizzled(
                        o_half,
                        alignment=64,
                        swizzle=_O_EPI_SWIZZLE,
                    )

                    if ((b + 1) * O_EPI_BLOCK_SIZE) % O_CHUNK_ELEMS == 0:
                        chunk = (b * O_EPI_BLOCK_SIZE) // O_CHUNK_ELEMS
                        nvvm.fence_proxy("async.shared", space="cta")
                        bars.mb_tma_o_full[chunk].arrive()

            # Row validity — the same predicate that gates the LSE store below,
            # hoisted so the amax reduction can share it.  THD: sequence-local
            # rows past this sequence's own Q length are straddle/padding rows.
            if cutlass.const_expr(CFG.THD_VARLEN):
                _cu = cutlass.make_array_view(seq_kv_lens_tensor)
                _cu_q_b = cutlass.Int32(_cu[n_batch + batch_idx])
                _s_q_b = cutlass.Int32(_cu[n_batch + batch_idx + cutlass.Int32(1)]) - _cu_q_b
                _row_valid = q_row_global < _s_q_b
            else:
                _row_valid = q_row_global < seqlen_q

            if cutlass.const_expr(lse_tensor is None):
                pass  # has_lse=False: the Stats store is compiled out
            elif cutlass.const_expr(CFG.THD_VARLEN):
                if _row_valid:
                    _stats_base = _cu_q_b
                    if cutlass.const_expr(thd_origins is not None):
                        _stats_base = thd_port_origin(thd_origins, 4, batch_idx, _cu_q_b)
                    lse_arr = cutlass.make_array_view(lse_tensor)
                    if cutlass.const_expr(len(lse_tensor.shape) == 2):
                        # token-major packed (T, H)
                        lse_arr[_stats_base + q_row_global, head_idx] = lse
                    else:
                        # head-major packed (1, QH, head_stride)
                        if cutlass.const_expr(len(lse_tensor.shape) == 4):
                            # rank-4 = per-batch padded Stats (B, QH, s_max, 1) in the declared strides, no ragged offsets
                            lse_arr[batch_idx, head_idx, q_row_global, 0] = lse
                        else:
                            lse_arr[cutlass.Int32(0), head_idx, _stats_base + q_row_global] = lse
            else:
                if _row_valid:
                    lse_arr = cutlass.make_array_view(lse_tensor)
                    lse_batch = _partial_batch(batch_idx, split_idx, n_batch)
                    lse_arr[lse_batch, row_head_idx, q_row_global] = lse

            # Under a KV split this epilogue sees only its OWN partial, and the
            # recombined O is a convex combination of the partials — so a max
            # over partials OVER-reports the output amax.  split_combine_sm100
            # computes it over the recombined O instead; this write has to stay
            # out of the way, since atomicMax only grows.
            if cutlass.const_expr(SPLIT_KV == 1):
                _amax_o_local = cutlass.Float32(arith.select(_row_zero.ir_value(), _zero_f.ir_value(), _amax_o_local.ir_value()))
                if _row_valid:
                    nvvm.atomicrmw(nvvm.AtomicOp.MAX, _amax_o_ptr, _amax_o_local.bitcast(cutlass.Int32))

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
        if cutlass.const_expr(CFG.MASK_FLAGS == 0 and SPLIT_KV > 1):
            kv_left, kv_right = _nomask_range_split(seqlen_kv, split_idx)
        elif cutlass.const_expr(CFG.MASK_FLAGS != 0):
            eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
            eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
            bounds_next = _bounds_for_tile_split(q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx, split_idx, CFG.QH_PER_KH)
            kv_left = bounds_next.left
            kv_unmasked_lo = bounds_next.unmasked_lo
            kv_unmasked_hi = bounds_next.unmasked_hi
            kv_right = bounds_next.right

    if cutlass.const_expr(CFG.CTA_MMA == 2):
        if is_sg0:
            if is_lead_warp:
                if nvvm.elect_sync():
                    for _p in cutlass.range_constexpr(CFG.XFER_STAGES):
                        for _c in cutlass.range_constexpr(P_XFER_HALVES):
                            bars.mb_p_xfer_empty[sg0_xfer_state.idx * cutlass.Int32(P_XFER_HALVES) + cutlass.Int32(_c)].wait(sg0_xfer_state.phase)
                        bars.mb_alpha_xfer_empty[sg0_xfer_state.idx].wait(sg0_xfer_state.phase)
                        sg0_xfer_state = advance(sg0_xfer_state, CFG.XFER_STAGES)
                    bars.mb_stats_xfer_empty.wait(stats_xfer_empty_state.phase)
            nvvm.bar_warp_sync(cute.arch.FULL_MASK)

        # The elected credits release TMEM for all four local compute warps.
        # Join every reader after its final tcgen05.wait::ld; a faster lead
        # warp must not let the MMA pair deallocate a lagging warp's O tail.
        nvvm.barrier_cta_sync(barrier_id=8, thread_count=32 * CFG.SOFTMAX_WG_WARPS)
        # Each MMA warp waits for BOTH reader groups. A peer-only credit
        # leaves its own CTA's readers unguarded when the other CTA finishes
        # first; tcgen05.dealloc is not a reader join for the issuing CTA.
        peer_cta = cta_id_x ^ cutlass.Int32(1)
        if is_lead_warp:
            if nvvm.elect_sync():
                bars.mb_tmem_dealloc.arrive_on_peer(peer_cta)
                bars.mb_tmem_dealloc.arrive()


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
    leader_cta_id,
    qh_per_kh,
    descale_q_t,
    descale_k_t,
):
    tmem_alloc(tmem_ptr_i32, LAYOUT.TOTAL_COLS, CTA_GROUP_KIND)
    nvvm.barrier_cta_arrive(1, 32 * (CFG.SOFTMAX_WG_WARPS + 1))

    tmem_raw = nvvm.make_tmem_ptr(tmem_ptr_i32.load(), cutlass.Int8)

    # k_dim selects the FP8 MMA K-step family: 0 = K=32 QMMA (Blackwell),
    # 1 = K=64 dense 2xFP8 (Rubin).  SM100 must use K=32 for BOTH BMM1
    # (mma_ts, Q from TMEM) and BMM2 (mma_ss, P/V from SMEM) — k_dim=1 is
    # silently WRONG here (per-row scrambled accumulator, no crash).  Derived
    # from CFG.TILE_K_HW_* so the two can never drift apart; see
    # `.claude/rules/mma-tma-matrix.md` § 1.
    _BMM1_K_DIM = 1 if CFG.TILE_K_HW_BMM1 == 64 else 0
    _BMM2_K_DIM = 1 if CFG.TILE_K_HW_BMM2 == 64 else 0
    idesc_qk = prims.Tcgen05InstrDesc.build(
        c_dtype=cutlass.Float32,
        a_dtype=STORAGE_DTYPE,
        b_dtype=STORAGE_DTYPE,
        n_dim=CFG.TILE_N,
        m_dim=CFG.TILE_M * CFG.CTA_MMA,
        k_dim=_BMM1_K_DIM,
        a_negate=int(PARAMS.negate_scores),
    )
    idesc_qk = idesc_qk ^ _descale_qk_negate_bit(descale_q_t, descale_k_t)
    idesc_pv = prims.Tcgen05InstrDesc.build(
        c_dtype=cutlass.Float32,
        a_dtype=STORAGE_DTYPE,
        b_dtype=STORAGE_DTYPE,
        n_dim=CFG.BMM2_N_PER_CALL,
        m_dim=CFG.TILE_M * CFG.CTA_MMA,
        b_major=1,
        k_dim=_BMM2_K_DIM,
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

    q_full_state = PipelineState.start(phase=0)
    kv_state_K = PipelineState.start(phase=0)
    s_acc_empty_state = PipelineState.start(phase=1)

    kv_state_V = PipelineState.start(phase=0)
    sg1_mma_state = PipelineState.start(phase=0)
    p_full_state = PipelineState.start(phase=0)
    bmm2_ready_state = PipelineState.start(phase=0)
    bmm2_done_prod_state = PipelineState.start(phase=0)
    empty_mainloop_state = PipelineState.start(phase=0)

    sP_xfer = SmemTile(
        base=sP_xfer_raw,
        elems_per_stage=pXferElems,
        stages=CFG.XFER_STAGES,
        leading_byte_offset=LEADING_BYTE_OFFSET_QK,
        stride_byte_offset=STRIDE_BYTE_OFFSET_QK,
        layout=SMEM_LAYOUT_P,
    )

    desc_Q = sQ[0].desc()
    tmem_Q = tmem_raw.subview(cutlass.Int32(LAYOUT.Q_TMEM_OFF))
    _UTCCP_BYTES_PER_CALL = 16
    _UTCCP_TMEM_COLS_PER_CALL = _UTCCP_BYTES_PER_CALL // 4
    _UTCCP_PER_SUBTILE = CFG.Q_SWZ_BYTES // _UTCCP_BYTES_PER_CALL
    _UTCCP_SUBTILE_DESC_STRIDE = (CFG.TILE_M * CFG.Q_SWZ_BYTES) // _UTCCP_BYTES_PER_CALL
    _UTCCP_N_CALLS = LAYOUT.Q_TMEM_COLS // _UTCCP_TMEM_COLS_PER_CALL
    V_NBLOCK_ADVANCE_ELEMS = BMM2_V_NBLOCK_ADVANCE // CFG.BPE

    while is_valid_tile > cutlass.Int32(0):
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE)

        if is_sg0:
            if cutlass.const_expr(MAY_BE_EMPTY) and (kv_right <= kv_left):
                pass
            else:
                bars.mb_tma_q_full.wait(q_full_state.phase)
                q_full_state = advance(q_full_state, 1)

                if nvvm.elect_sync():
                    for _qk in cutlass.range_constexpr(_UTCCP_N_CALLS):
                        _s = _qk // _UTCCP_PER_SUBTILE
                        _kk = _qk % _UTCCP_PER_SUBTILE
                        _desc_off = _s * _UTCCP_SUBTILE_DESC_STRIDE + _kk
                        nvvm.tcgen05_cp(
                            nvvm.Tcgen05CpShape.SHAPE_128X128B,
                            tmem_Q.subview(_qk * _UTCCP_TMEM_COLS_PER_CALL),
                            desc_Q + _desc_off,
                            group=CTA_GROUP_KIND,
                        )
                    bars.mb_q_utccp_done.arrive(cta_group=CFG.CTA_MMA, mcast_mask=mcast_mask)

                for _kv in cutlass.range(kv_left, kv_right, 1, unroll=1):
                    cur_parity_K = s_acc_empty_state.idx
                    bars.mb_s_acc_empty[cur_parity_K].wait(s_acc_empty_state.phase)
                    s_acc_empty_state = advance(s_acc_empty_state, CFG.XFER_STAGES)

                    bars.mb_tma_k_full[kv_state_K.idx].wait(kv_state_K.phase)
                    desc_K = sK[kv_state_K.idx].desc()
                    s_acc_off = cur_parity_K * cutlass.Int32(LAYOUT.S_ACC_COLS)
                    mma_ts(bmm1_desc, tmem_Q, desc_K, tmem_raw.subview(s_acc_off), accumulate=False)
                    elect_p = nvvm.elect_sync()
                    bars.mb_bmm1_done[cur_parity_K].arrive(cta_group=CFG.CTA_MMA, mcast_mask=mcast_mask, pred=elect_p)
                    bars.mb_tma_k_empty[kv_state_K.idx].arrive(cta_group=CFG.CTA_MMA, mcast_mask=mcast_mask, pred=elect_p)
                    kv_state_K = advance(kv_state_K, CFG.STAGES_KV)

                bars.mb_tma_q_empty.arrive(cta_group=CFG.CTA_MMA, mcast_mask=mcast_mask, pred=nvvm.elect_sync())
        else:
            if cutlass.const_expr(MAY_BE_EMPTY) and (kv_right <= kv_left):
                bars.mb_empty_mainloop.wait(empty_mainloop_state.phase)
                empty_mainloop_state = advance(empty_mainloop_state, 1)
                bars.mb_bmm2_done[bmm2_done_prod_state.idx].arrive(cta_group=CFG.CTA_MMA, mcast_mask=mcast_mask, pred=nvvm.elect_sync())
                bmm2_done_prod_state = advance(bmm2_done_prod_state, CFG.XFER_STAGES)
            else:
                for kv_loop in cutlass.range(kv_left, kv_right, 1, unroll=1):
                    cur_parity = sg1_mma_state.idx

                    # Leader's own expect_tx arrive, ONE per P half (the half's
                    # bytes are delivered by the cross-sg sg0 partner's DSMEM
                    # bulk_copy).  P12: leader init = CTA_MMA, this contributes
                    # 1/half and the non-leader forwarder the other.  At
                    # top-of-iter p_full_state.idx is the (parity, half-0) slot
                    # and idx+h is (parity, half-h) — the ring advances
                    # P_XFER_HALVES times per iter below, so the arrive slots
                    # can never desync from the wait slots.
                    elect_p = nvvm.elect_sync()
                    for _h in cutlass.range_constexpr(P_XFER_HALVES):
                        bars.mb_p_xfer_full[p_full_state.idx + cutlass.Int32(_h)].arrive(n_bytes=pHalfXferBytes, pred=elect_p)

                    bars.mb_tma_v_full[kv_state_V.idx].wait(kv_state_V.phase)

                    accum_b2 = kv_loop > kv_left

                    # The same bases drive every K-half: mma_ss derives the
                    # per-k-step operand offset from the ABSOLUTE k index, so
                    # half h's k-steps [h*HALF, (h+1)*HALF) read that half's
                    # P/V SMEM region (the half boundary is the P SMEM
                    # swizzle-atom boundary; asserted above).  At FP8
                    # (P_XFER_HALVES == 1) there is a single half covering all
                    # NUM_KPHASES_PV k-steps.
                    desc_P = sP_xfer[cur_parity].desc()
                    desc_V_n0 = sV[kv_state_V.idx].desc()
                    desc_V_n1 = sV[kv_state_V.idx].shifted(V_NBLOCK_ADVANCE_ELEMS).desc()

                    tmem_O_n0 = tmem_raw.subview(cutlass.Int32(LAYOUT.O_OFF))
                    tmem_O_n1 = tmem_raw.subview(cutlass.Int32(LAYOUT.O_OFF + CFG.BMM2_N_PER_CALL))

                    # Half 0 launches as soon as P half-0 lands (alpha + first
                    # chunk are shipped first) while later halves are still in
                    # flight.  Half 0 establishes the partial O (accumulate =
                    # accum_b2 across kv_loops); later halves accumulate onto
                    # it.  bmm2_ready (correction -> MMA, per N-block) is
                    # consumed once per N-block, in half 0 only.
                    for half in cutlass.range_constexpr(P_XFER_HALVES):
                        k_start = half * NUM_KPHASES_PV_HALF
                        acc = accum_b2 if half == 0 else True

                        bars.mb_p_xfer_full[p_full_state.idx].wait(p_full_state.phase)
                        p_full_state = advance(p_full_state, CFG.XFER_STAGES * P_XFER_HALVES)

                        if cutlass.const_expr(half == 0):
                            bars.mb_bmm2_ready[bmm2_ready_state.idx].wait(bmm2_ready_state.phase)
                            bmm2_ready_state = advance(bmm2_ready_state, CFG.XFER_STAGES * CFG.N_BMM2_CHUNKS)
                        mma_ss(bmm2_desc, desc_P, desc_V_n0, tmem_O_n0, accumulate=acc, k_start=k_start, k_count=NUM_KPHASES_PV_HALF)
                        if cutlass.const_expr(half == 0):
                            bars.mb_bmm2_ready[bmm2_ready_state.idx].wait(bmm2_ready_state.phase)
                            bmm2_ready_state = advance(bmm2_ready_state, CFG.XFER_STAGES * CFG.N_BMM2_CHUNKS)
                        mma_ss(bmm2_desc, desc_P, desc_V_n1, tmem_O_n1, accumulate=acc, k_start=k_start, k_count=NUM_KPHASES_PV_HALF)

                        # This half is done -> free its P SMEM chunk on sg0.
                        # commit_mma fires AFTER the half's MMAs drain (P13), so
                        # sg0 may reuse the chunk while later halves read theirs.
                        bars.mb_p_xfer_empty[cur_parity * cutlass.Int32(P_XFER_HALVES) + cutlass.Int32(half)].arrive(
                            cta_group=CFG.CTA_MMA, mcast_mask=sg0_mcast_mask, pred=nvvm.elect_sync()
                        )

                    sg1_mma_state = advance(sg1_mma_state, CFG.XFER_STAGES)

                    elect_p = nvvm.elect_sync()
                    bars.mb_bmm2_done[bmm2_done_prod_state.idx].arrive(cta_group=CFG.CTA_MMA, mcast_mask=mcast_mask, pred=elect_p)
                    bars.mb_tma_v_empty[kv_state_V.idx].arrive(cta_group=CFG.CTA_MMA, mcast_mask=mcast_mask, pred=elect_p)
                    kv_state_V = advance(kv_state_V, CFG.STAGES_KV)
                    bmm2_done_prod_state = advance(bmm2_done_prod_state, CFG.XFER_STAGES)

        nvvm.bar_warp_sync(cute.arch.FULL_MASK)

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
        if cutlass.const_expr(CFG.MASK_FLAGS == 0 and SPLIT_KV > 1):
            kv_left, kv_right = _nomask_range_split(seqlen_kv, split_idx)
        elif cutlass.const_expr(CFG.MASK_FLAGS != 0):
            eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
            eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
            bounds_next = _bounds_for_tile_split(q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx, split_idx, CFG.QH_PER_KH)
            kv_left = bounds_next.left
            kv_right = bounds_next.right

    bars.mb_tmem_dealloc.wait(cutlass.Int32(0))
    tmem_dealloc(tmem_ptr_i32, LAYOUT.TOTAL_COLS, CTA_GROUP_KIND)


@cute.jit
def _mma_warp_non_leader(
    is_sg0,
    is_sg1,
    seqlen_q,
    seqlen_kv,
    sQ,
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
    leader_cta_id,
    qh_per_kh,
):
    tmem_alloc(tmem_ptr_i32, LAYOUT.TOTAL_COLS, CTA_GROUP_KIND)
    nvvm.barrier_cta_arrive(1, 32 * (CFG.SOFTMAX_WG_WARPS + 1))

    tmem_raw_nl = nvvm.make_tmem_ptr(tmem_ptr_i32.load(), cutlass.Int8)
    tmem_Q_nl = tmem_raw_nl.subview(cutlass.Int32(LAYOUT.Q_TMEM_OFF))
    _UTCCP_BYTES_PER_CALL = 16
    _UTCCP_TMEM_COLS_PER_CALL = _UTCCP_BYTES_PER_CALL // 4
    _UTCCP_PER_SUBTILE = CFG.Q_SWZ_BYTES // _UTCCP_BYTES_PER_CALL
    _UTCCP_SUBTILE_DESC_STRIDE = (CFG.TILE_M * CFG.Q_SWZ_BYTES) // _UTCCP_BYTES_PER_CALL
    _UTCCP_N_CALLS = LAYOUT.Q_TMEM_COLS // _UTCCP_TMEM_COLS_PER_CALL

    if is_sg1:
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

        nlmma_state = PipelineState.start(phase=0)

        while is_valid_tile > cutlass.Int32(0):
            read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE)

            if cutlass.const_expr(MAY_BE_EMPTY) and (kv_right <= kv_left):
                pass
            else:
                for _kv in cutlass.range(kv_left, kv_right, 1, unroll=1):
                    for _h in cutlass.range_constexpr(P_XFER_HALVES):
                        cur_slot = nlmma_state.idx
                        bars.mb_p_xfer_full[cur_slot].arrive(n_bytes=pHalfXferBytes, pred=nvvm.elect_sync())
                        bars.mb_p_xfer_full[cur_slot].wait(nlmma_state.phase)
                        nlmma_state = advance(nlmma_state, CFG.XFER_STAGES * P_XFER_HALVES)
                        bars.mb_p_xfer_full[cur_slot].arrive_on_peer(leader_cta_id, pred=nvvm.elect_sync())

            nvvm.bar_warp_sync(cute.arch.FULL_MASK)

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
            if cutlass.const_expr(CFG.MASK_FLAGS == 0 and SPLIT_KV > 1):
                kv_left, kv_right = _nomask_range_split(seqlen_kv, split_idx)
            elif cutlass.const_expr(CFG.MASK_FLAGS != 0):
                eff_seqlen_kv = _resolve_seqlen_kv(seq_kv_lens_tensor, batch_idx, seqlen_kv)
                eff_seqlen_q = _resolve_seqlen_q(seq_kv_lens_tensor, batch_idx, seqlen_q, n_batch, seq_q_lens_addr)
                bounds_next = _bounds_for_tile_split(
                    q_super_idx, eff_seqlen_q, eff_seqlen_kv, cta_in_pair, seq_q_lens_addr, batch_idx, split_idx, CFG.QH_PER_KH
                )
                kv_left = bounds_next.left
                kv_right = bounds_next.right
    bars.mb_tmem_dealloc.wait(cutlass.Int32(0))
    tmem_dealloc(tmem_ptr_i32, LAYOUT.TOTAL_COLS, CTA_GROUP_KIND)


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
    """One paged K or V tile as ``n_boxes`` row boxes through the block table
    (same contract as prefill_d128_f16_sm100._paged_load_tile: boxes past the
    batch's live pages take page -1 = TMA-OOB zeros, bytes still credited).
    Duplicated per flavor on purpose (python/cudnn/AGENTS.md, CuTeDSL kernel
    bodies): a @cute.jit helper is fine, a shared plain-Python one is not."""
    bt = cutlass.make_array_view(block_table_tensor)
    last_live = cute.math.max(n_pages_b - cutlass.Int32(1), cutlass.Int32(0))
    for j in cutlass.range_constexpr(n_boxes):
        g = kv_tile * cutlass.Int32(CFG.TILE_N) + row_off + cutlass.Int32(j * box_rows)
        slot = g // cutlass.Int32(PAGE_SIZE)
        row_in_page = g % cutlass.Int32(PAGE_SIZE)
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
    is_sg0,
    is_sg1,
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
    is_leader,
    cta_in_pair,
    tma_mcast_mask,
    o_desc_words,
    block_table_tensor=None,
    block_table_v_tensor=None,
    paged_hnd: cutlass.Constexpr[bool] = False,
    thd_origins: Optional[cute.Tensor] = None,
):
    q_empty_state = PipelineState.start(phase=1)
    kv_state = PipelineState.start(phase=1)
    q_utccp_done_state = PipelineState.start(phase=0)
    o_empty_for_v_state = PipelineState.start(phase=1)

    if cutlass.const_expr(thd_origins is not None):
        tma_q = lambda d, h, r, b: origin_tma_slice(o_desc_words, 1, n_batch, b, d, h, r)  # noqa: E731
    else:
        tma_q = GmemTileTma(tma_q_desc)
    if cutlass.const_expr(thd_origins is not None and not PAGED_KV):
        tma_k = lambda d, h, r, b: origin_tma_slice(o_desc_words, 2, n_batch, b, d, h, r)  # noqa: E731
        tma_v = lambda d, h, r, b: origin_tma_slice(o_desc_words, 3, n_batch, b, d, h, r)  # noqa: E731
    elif cutlass.const_expr(CFG.THD_VARLEN and not PAGED_KV):
        # THD: K/V ride the setup kernel's RUNTIME descriptors (o_desc_words
        # slots n_batch+1 / n_batch+2), whose seq extent is clamped to the
        # packed KV total cu_k[B].  The last sequence's tile steps past that
        # total into the buffer's capacity tail; through the clamped
        # descriptors those rows are TMA-OOB and land as EXACT ZEROS.  A NaN
        # tail (which test_mhas_v2 poisons deliberately) would otherwise wipe
        # the whole tile through BMM2's P·V — 0 · NaN == NaN — since masking
        # zeroes P, not V.  Same closure shape as the dense GmemTileTma, so
        # every load site below stays branch-free.
        _k_rt_ptr = (o_desc_words.iterator.raw_ptr() + (n_batch + cutlass.Int32(1)) * cutlass.Int32(_TENSOR_MAP_QWORDS)).tospace(cutlass.AddressSpace.generic)
        _v_rt_ptr = (o_desc_words.iterator.raw_ptr() + (n_batch + cutlass.Int32(2)) * cutlass.Int32(_TENSOR_MAP_QWORDS)).tospace(cutlass.AddressSpace.generic)
        # Setup publishes these packed-total maps once before attention.
        # Every consuming loader warp acquires them before its tile loop.
        tma_tensormap_acquire(_k_rt_ptr)
        tma_tensormap_acquire(_v_rt_ptr)
        tma_k = lambda *coords: tma_slice_runtime_desc(_k_rt_ptr, *coords)  # noqa: E731
        tma_v = lambda *coords: tma_slice_runtime_desc(_v_rt_ptr, *coords)  # noqa: E731
    elif cutlass.const_expr(PAGED_KV and paged_hnd):
        # HND page pools: descriptor dims are (D, row, H_kv, page); every load
        # site keeps the (d, head, row, page) vocabulary, the swap lives here.
        _tk, _tv = GmemTileTma(tma_k_desc), GmemTileTma(tma_v_desc)
        tma_k = lambda d, h, r, p: _tk(d, r, h, p)  # noqa: E731
        tma_v = lambda d, h, r, p: _tv(d, r, h, p)  # noqa: E731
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

    # Paged KV: this batch's live page count bounds the block-table walk
    # (MASK_PADDED is mandatory under PAGED_KV, so eff_seqlen_kv is defined).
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
            # Each role acquires the maps it consumes for this persistent item.
            if is_sg0:
                tma_tensormap_acquire(origin_map_ptr(o_desc_words, 1, n_batch, batch_idx))
                if cutlass.const_expr(not PAGED_KV):
                    tma_tensormap_acquire(origin_map_ptr(o_desc_words, 2, n_batch, batch_idx))
            elif cutlass.const_expr(not PAGED_KV):
                tma_tensormap_acquire(origin_map_ptr(o_desc_words, 3, n_batch, batch_idx))
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE)

        if cutlass.const_expr(MAY_BE_EMPTY) and (kv_right <= kv_left):
            # Empty KV loop (SWA window past the padded KV tail, or a dead-Q-tile
            # collapse): no loads — but the O∪V SMEM alias gate must stay in
            # phase.  The sg1 compute epilogue stores (trimmed) O and TMA-STG
            # drains it — flipping mb_tma_o_empty — on EVERY tile, empty ones
            # included, while the V-side wait below only runs on full tiles.
            # Without this bookkeeping advance a single empty tile leaves
            # o_empty_for_v_state one phase behind for the rest of the
            # persistent loop, so later V loads no longer wait for the O drain
            # sharing their SMEM slab (live-tile corruption).  Advance-only is
            # sufficient: this tile issues no V loads, so no actual wait is
            # needed (harmlessly tracked on sg0 CTAs, which never consume it).
            o_empty_for_v_state = advance(o_empty_for_v_state, 1)
        else:
            if is_sg0:
                bars.mb_tma_q_empty.wait(q_empty_state.phase)
                q_empty_state = advance(q_empty_state, 1)
                bars.mb_tma_q_full.arrive(n_bytes=qTmaTransactionBytes, pred=is_leader & nvvm.elect_sync())
                tma_load_tile(
                    sQ[0],
                    tma_q(cutlass.Int32(0), q_head_idx, q_row_base + q_seq_off, tma_batch),
                    bars.mb_tma_q_full.smem_ptr,
                    cta_group=CFG.CTA_MMA,
                    mcast_mask=tma_mcast_mask,
                    acquire=False,  # Current Q origin map was acquired at the work-item boundary.
                )

                bars.mb_q_utccp_done.wait(q_utccp_done_state.phase)
                q_utccp_done_state = advance(q_utccp_done_state, 1)

                for kv_loop in cutlass.range(kv_left, kv_right, 1, unroll=1):
                    kv_row_base = kv_loop * cutlass.Int32(CFG.TILE_N)
                    bars.mb_tma_k_empty[kv_state.idx].wait(kv_state.phase)
                    bars.mb_tma_k_full[kv_state.idx].arrive(n_bytes=kTmaTransactionBytes, pred=is_leader & nvvm.elect_sync())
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
                            bars.mb_tma_k_full[kv_state.idx].smem_ptr,
                            tma_mcast_mask,
                            K_BOX_ROWS,
                            K_BOXES,
                            TMA_QK_GRANU_ELEMS,
                        )
                    else:
                        tma_load_tile(
                            sK[kv_state.idx],
                            tma_k(cutlass.Int32(0), kv_head_idx, kv_row_base + K_ROW_OFFSET_PEER + kv_seq_off, tma_batch),
                            bars.mb_tma_k_full[kv_state.idx].smem_ptr,
                            cta_group=CFG.CTA_MMA,
                            mcast_mask=tma_mcast_mask,
                            acquire=not (CFG.THD_VARLEN and not PAGED_KV),
                        )
                    kv_state = advance(kv_state, CFG.STAGES_KV)
            else:
                bars.mb_tma_o_empty.wait(o_empty_for_v_state.phase)
                o_empty_for_v_state = advance(o_empty_for_v_state, 1)

                for kv_loop in cutlass.range(kv_left, kv_right, 1, unroll=1):
                    kv_row_base = kv_loop * cutlass.Int32(CFG.TILE_N)
                    bars.mb_tma_v_empty[kv_state.idx].wait(kv_state.phase)
                    bars.mb_tma_v_full[kv_state.idx].arrive(n_bytes=vTmaTransactionBytes, pred=is_leader & nvvm.elect_sync())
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
                            bars.mb_tma_v_full[kv_state.idx].smem_ptr,
                            tma_mcast_mask,
                            V_BOX_ROWS,
                            V_BOXES,
                            TMA_VO_GRANU_ELEMS,
                        )
                    else:
                        tma_load_tile(
                            sV[kv_state.idx],
                            tma_v(V_COL_OFFSET_PEER, kv_head_idx, kv_row_base + kv_seq_off, tma_batch),
                            bars.mb_tma_v_full[kv_state.idx].smem_ptr,
                            cta_group=CFG.CTA_MMA,
                            mcast_mask=tma_mcast_mask,
                            acquire=not (CFG.THD_VARLEN and not PAGED_KV),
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
            q_seq_off, kv_seq_off, tma_batch = cutlass.Int32(0), cutlass.Int32(0), batch_idx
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

    if cutlass.const_expr(CFG.CTA_MMA == 2):
        if is_sg0:
            for _ks in cutlass.range_constexpr(CFG.STAGES_KV):
                bars.mb_tma_k_empty[kv_state.idx].wait(kv_state.phase)
                kv_state = advance(kv_state, CFG.STAGES_KV)
            bars.mb_tma_q_empty.wait(q_empty_state.phase)
        else:
            for _ks in cutlass.range_constexpr(CFG.STAGES_KV):
                bars.mb_tma_v_empty[kv_state.idx].wait(kv_state.phase)
                kv_state = advance(kv_state, CFG.STAGES_KV)
        nvvm.bar_warp_sync(cute.arch.FULL_MASK)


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
    o_desc_words,
    seqlen_kv,
    qh_per_kh,
):
    o_full_state = PipelineState.start(phase=0)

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
    # sg0 does not store O or contribute scheduler read credits. It must not
    # observe the ring: the credited roles could reuse its slot twice before
    # this idle warp consumes a response, losing the terminal phase.
    is_valid_tile = cutlass.Int32(is_sg1)
    sched_state = PipelineState.start()

    # Each per-sequence O map is immutable for this launch.
    last_o_batch = cutlass.Int32(-1)

    while is_valid_tile > cutlass.Int32(0):
        if is_sg1:
            read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE)

            for chunk in cutlass.range_constexpr(N_O_CHUNKS):
                bars.mb_tma_o_full[chunk].wait(o_full_state.phase)

            # fp32 partials wrote the workspace directly; only the TMA copy is dead.
            if cutlass.const_expr(not _FP32_PARTIALS):
                q_row_coord = q_super_idx * cutlass.Int32(CFG.TILES_Q * TOKENS_PER_TILE)
                q_head_idx = head_idx * cutlass.Int32(HEADS_PER_TILE)
                # KV split: partials stack split-major on the workspace BATCH axis.
                o_batch = _partial_batch(batch_idx, split_idx, n_batch)
                if cutlass.const_expr(CFG.THD_VARLEN):
                    # DEAD unit (batch == n_batch, over-launched grid — issue #552):
                    # the persistent scheduler never hands out a unit past the live
                    # total, but a cluster whose INITIAL blockIdx unit is already
                    # past it still runs once. No O rows exist and descriptor slot
                    # n_batch is never built, so skip the store; the barrier
                    # protocol below still runs.
                    if batch_idx < n_batch:
                        o_desc_ptr = (o_desc_words.iterator.raw_ptr() + batch_idx * cutlass.Int32(_TENSOR_MAP_QWORDS)).tospace(cutlass.AddressSpace.generic)
                        if batch_idx != last_o_batch:
                            tma_tensormap_acquire(o_desc_ptr)
                            last_o_batch = batch_idx
                        o_slice = tma_slice_runtime_desc(o_desc_ptr, cutlass.Int32(0), q_head_idx, q_row_coord, cutlass.Int32(0))
                        tma_store_tile(sO[0], o_slice, acquire=False)
                else:
                    tma_store_tile(
                        sO[0],
                        tma_o(cutlass.Int32(0), q_head_idx, q_row_coord, o_batch),
                    )
                tma_store_commit()
                tma_store_wait(0)

            bars.mb_tma_o_empty.arrive()
            nvvm.bar_warp_sync(cute.arch.FULL_MASK)

            o_full_state = advance(o_full_state, 1)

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
    amax_o_tensor: cute.Tensor,
    # Dense padded-Q trim: separate (B,)-int32 per-batch Q lengths; None (and
    # absent from the compiled ABI) unless CFG.SEQ_Q_LENS_PRESENT. Directly
    # after amax_o, then the THD slots: the quantized adapter paths pass both
    # positionally in that order through the shared prepared host.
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
    descale_s_t: Optional[cute.Tensor] = None,
    scale_s_t: Optional[cute.Tensor] = None,
    stream: _cuda_driver.CUstream = None,
    prepared: cutlass.Constexpr[bool] = False,
    block_table_tensor: Optional[cute.Tensor] = None,
    block_table_v_tensor: Optional[cute.Tensor] = None,
    paged_hnd_prepared: cutlass.Constexpr[bool] = False,
    thd_origin_ptrs=None,
    thd_origin_specs: cutlass.Constexpr = None,
) -> None:
    B, QH, KH, SQ, SKV, _ = problem_size
    if cutlass.const_expr(CFG.THD_VARLEN):
        # Packed token totals are runtime values (dynamic extents); the
        # problem_size slots are 0 by contract.
        SQ = q_tensor.shape[1]
        SKV = k_tensor.shape[1]

    _O_GRANU_ELEMS = CFG.O_SWZ_BYTES // CFG.BPE_O
    if cutlass.const_expr(CFG.PACK_GQA and not prepared):
        # nested: `and` is staged by the DSL, and under dynamic_bhk the head extents
        # are runtime values -- PackGQA is dense-only, so this branch never sees them
        if cutlass.const_expr(q_tensor.shape[2] != k_tensor.shape[2] * CFG.QH_PER_KH):
            raise ValueError(f"CFG.QH_PER_KH ({CFG.QH_PER_KH}) does not match tensor head extents H_q={q_tensor.shape[2]}, H_kv={k_tensor.shape[2]}")
    qk_box_q = (1, CFG.TILE_M // HEADS_PER_TILE, HEADS_PER_TILE, TMA_QK_GRANU_ELEMS)
    qk_box_k = (1, K_BOX_ROWS, 1, TMA_QK_GRANU_ELEMS)
    vo_box_v = (1, V_BOX_ROWS, 1, TMA_VO_GRANU_ELEMS)
    vo_box_o = (1, CFG.TILE_M // HEADS_PER_TILE, HEADS_PER_TILE, _O_GRANU_ELEMS)
    stride_order = (3, 2, 1, 0)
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

    # PackGQA: SQ*G packed rows per packed head, and QH/G packed heads.
    rows_per_cluster = CGA_TILE_M
    q_clusters = (SQ * HEADS_PER_TILE + rows_per_cluster - 1) // rows_per_cluster
    grid_q_supers = q_clusters * CFG.CGA_M
    q_supers = q_clusters * CFG.CTA_MMA
    if cutlass.const_expr(CFG.THD_VARLEN):
        # ENVELOPE: the packed-O row stride is QH * ACTUAL d_v (o_tensor's
        # static inner extent), not QH * TILE_O — the per-batch descriptor
        # bases must step in real rows or every batch >= 1 lands OOB.
        # The FP8 setup variant additionally clamps runtime K/V descriptors to
        # the packed KV total (o_desc_words slots n_batch+1 / n_batch+2) so a
        # tile tail past that total zero-fills instead of reading the buffer's
        # capacity tail — a NaN tail would poison BMM2's P·V. The shared setup
        # also seeds the persistent scheduler: n_thd_units is the resident
        # cluster count the adapter capped the launch at AND the claim
        # counter's start, and the setup kernel writes the live unit total the
        # scheduler stops at.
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
                cutlass.Int32(CGA_TILE_M // HEADS_PER_TILE),
                n_thd_units,
                paged=PAGED_KV,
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
        # KV split rides the BATCH axis: z = batch + split*B.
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
        block_table_tensor,
        block_table_v_tensor,
        paged_hnd_prepared,
        thd_origins=origins if cutlass.const_expr(thd_origin_ptrs is not None) else None,
        descale_s_t=descale_s_t,
        scale_s_t=scale_s_t,
    ).launch(
        grid=grid_shape,
        block=[CFG.THREADS_PER_CTA, 1, 1],
        cluster=(CFG.CGA_M, CFG.CGA_N, 1),
        stream=stream,
        # Keep the paged producer/consumer register split live in ptxas.
        min_blocks_per_mp=1 if PAGED_KV else 0,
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
    from cudnn.sdpa.fwd.kernels._fp8_host import LSE_KINDS, compile_host

    if getattr(CFG, "O_BLOCK_SCALE", 0):
        raise NotImplementedError("prepared D512 FP8 serves scalar-scaled outputs")
    if not (0 < d_qk <= CFG.TILE_K and 0 < d_v <= CFG.TILE_O):
        raise ValueError("prepared FP8 head dimensions exceed the kernel envelope")
    if d_qk * CFG.BPE % 16 or d_v * CFG.BPE % 16 or d_v * CFG.BPE_O % 16:
        raise ValueError("prepared FP8 head dimensions require 16-byte global strides")
    if lse_kind not in LSE_KINDS:
        raise ValueError(f"lse_kind must be one of {LSE_KINDS}; got {lse_kind!r}")
    if has_lse and (lse_kind == "dense") == bool(CFG.THD_VARLEN):
        raise ValueError("lse_kind 'dense' is the dense form; 'token' / 'head' / 'padded' are the THD forms")
    if paged_hnd and not PARAMS.paged_kv:
        raise ValueError("paged_hnd requires a paged-KV specialization")
    if thd_origin_specs is not None and (not CFG.THD_VARLEN or SPLIT_KV != 1 or len(thd_origin_specs) != 5):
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
        thd_origin_specs=thd_origin_specs,
    )
