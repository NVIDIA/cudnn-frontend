# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""SDPA backward stage 2, d_qk = d_v = 512, bf16/fp16, SM100 (Blackwell).

Produces the ``S`` and ``dS`` workspaces that stage 3's three GEMMs reduce into
dV / dK / dQ.  Computes no gradient itself::

    S  = exp2(attn_scale_log2e * S_acc  - lse * log2e)      then masked to 0.0
    dS = (attn_scale_for_dS * dS_acc - do_dot * attn_scale_in) * S

**cga4x1 role split** (CGA_M=4, CTA_MMA=2 -> two sub-groups of two CTAs):

    sg0 = {CTA 0,1}   BMM1  mma_ts(Q from TMEM, K from SMEM) -> S_acc
                      softmax -> S ; bf16 S -> workspace ; fp32 S -> sg1
    sg1 = {CTA 2,3}   BMM2  mma_ts(dO from TMEM, V from SMEM) -> dS_acc
                      dS epilogue ; bf16 dS -> workspace

The split is what makes this fit: each sub-group gets its own 227 KiB of SMEM
and its own 512 TMEM columns, so the operand is TMEM-resident on BOTH sides
(Q on sg0, dO on sg1) and both accumulators are double-buffered.  The Rubin
SM107 sibling holds Q and dO on one CTA and pays 320 KiB for it, which does not
fit here.

**There is no online softmax.**  LSE arrives as a kernel input, so there is no
running max, no rescale, no alpha/stats ship, no correction warp.

**The mask is applied to S AFTER exp2, with 0.0 (not -inf before).**  dS is a
product with S, so zeroing S zeroes dS for free -- one mask application covers
both workspaces, and it survives the role split unchanged.  Do not move it.

**Every mbarrier init count is a named ``CFG`` constant, and the comment beside
it names the ARRIVE SITES it counts and the guard each one fires under.**  Keep
that pairing when changing either side: the counts and the elect/predicate
guards are one decision, and a mismatch here is undefined behaviour rather than
a crash -- it surfaces as an intermittent hang whose output is correct on every
launch that completes.
"""

from typing import NamedTuple, Optional, Tuple

import cuda.bindings.driver as _cuda_driver
import cutlass
import cutlass.cute as cute
from cutlass.experimental import primitives as nvvm
from cutlass.experimental import primitives as prims
from cutlass._mlir.dialects import arith
from cutlass.experimental.cuda import tensor_map as tmap

from cudnn.frost.tile_dsl.barrier import (
    MBarrier,
    wait,
    PipelineState,
    Producer,
    Scope,
    advance,
    cga_arrive,
    cga_wait,
)
from cudnn.frost.tile_dsl.handles import GmemTileTma, MmaDesc, SmemTile, tma_slice_runtime_desc
from cudnn.frost.tile_dsl.mask import MASK_CAUSAL, MASK_NONE, MASK_PADDED, apply_mask_chunk, compute_kv_loop_bounds
from cudnn.frost.tile_dsl.mma import mma_ts
from cudnn.frost.tile_dsl.scheduler import Sched, read_tile_id_arrive, scheduler_warp_loop, scheduler_warp_loop_persistent, read_clc_payload
from cudnn.frost.tile_dsl.tma import (
    cp_async_bulk_shared_cluster_shared_cta,
    tma_load_tile,
    tma_store_commit,
    tma_store_tile,
    tma_store_wait,
    tma_tensormap_acquire,
)
from cudnn.frost.tile_dsl.pointwise import tmem_load_tile
from cudnn.frost.tile_dsl.tmem import tmem_alloc, tmem_dealloc
from cudnn.sdpa.bwd.kernels.sm100._common import make_bwd_decode
from cudnn.frost.tile_dsl.thd import emit_clamped_desc, emit_seq_descs, thd_port_origin
from cudnn.sdpa.bwd.config_sm100 import (
    TemplateParams,
    cast_bytes,
    make_cfg_d512,
    operand_bytes,
    s_tma_iters,
    smem_bytes,
    tmem_cols,
    xfer_bytes,
)

# Injected by the loader before this body executes; a plain import gets the
# all-defaults config (dense bf16), which keeps `python sm100/d512_f16_role_split/kernel.py`
# usable as a standalone benchmark.
PARAMS: TemplateParams = globals().get("FROST_TEMPLATE_PARAMS", TemplateParams())
CFG = make_cfg_d512(PARAMS)
_decode_initial, _decode_payload = make_bwd_decode(CFG)
# THD / varlen: Q/K/V/dO and the gradients are PACKED [1, T, H, D], the
# per-sequence lengths come from a device metadata buffer, and the S/dS
# workspace is BLOCKED over packed q tokens.  Every use folds out of the dense
# build at trace time.
_THD = bool(CFG.THD_VARLEN)
_TENSOR_MAP_QWORDS = 128 // 8
# Stage 2's OWN descriptor-scratch slot map.  The clamped copies are patched
# from this module's `_host`, which is the only place that knows their box dims,
# swizzle and dim order -- for a [1, T, H, D] view addressed (d, head, seq,
# batch) the sequence axis is ord=2, which is NOT what stage 3's (n, m, h, b)
# operands use.  A shared builder would have to be told, and being told the
# wrong number is a silent mis-clamp.
Q_SLOT, DO_SLOT, K_SLOT, V_SLOT = 0, 1, 2, 3
THD_STAGE2_DESC_SLOTS = 4
_THD_SEQ_ORD = 2

# Does any tile in this specialization need the per-cell mask at all?  Folds the
# whole mask apparatus out of the dense build.
_MASKED = CFG.MASK_FLAGS != MASK_NONE
# Padding covers two things at once: a per-batch seq_len, and a sequence
# length that is not a multiple of the tile (the engine rounds the COMPILE
# shape up and passes the real length, so the tail tile is computed then
# masked). Both reduce to "mask everything past seqlen".
_PADDED = bool(CFG.MASK_FLAGS & MASK_PADDED)


# Only the common dense CLC path has a single scheduler publisher.
# THD/predecode retains local schedulers and broadcast credits.
if not _THD:
    from cudnn.frost.tile_dsl.scheduler import read_tile_id_arrive_on_leader as read_tile_id_arrive


@cute.jit
def _seq_slot(port: cutlass.Constexpr, n_batch, seq_slot, physical_origins: cutlass.Constexpr):
    """Descriptor slot of ``port``: the port's packed-total map on the compact contract, the sequence's own map
    (``port * B + batch``) under independent physical origins."""
    slot = cutlass.Int32(port)
    if cutlass.const_expr(physical_origins):
        slot = cutlass.Int32(port) * n_batch + seq_slot
    return slot


@cute.jit
def _rt_desc(desc_words, slot):
    """Pointer to one 128-byte runtime TMA descriptor in the setup array.

    THD binds Q/K/V/dO through descriptors the setup launch clamped to the
    PACKED TOTAL (issue #624): a caller binds those buffers at CAPACITY, so the
    last sequence's tile tail steps into bytes that may never have been written.
    Clamping makes those rows TMA-OOB -- exact zeros -- instead of whatever was
    in the allocator's slack.
    """
    return (desc_words.iterator.raw_ptr() + slot * cutlass.Int32(_TENSOR_MAP_QWORDS)).tospace(cutlass.AddressSpace.generic)


@cute.jit
def _kv_tile_bounds(q_block, cta_in_pair, seqlen_q, seqlen_kv, n_kv):
    """The kv TILE range this cluster visits, plus where the mask starts biting.

    Two things make this different from the forward's use of the same helper:

    * **Keyed on the CLUSTER's q span, not the CTA's.**  ``cta_in_pair`` 0 and 1
      hold adjacent q row-blocks, so a per-CTA causal bound would give them
      different iteration counts -- and every barrier here is a cross-CTA
      protocol whose count must match on all four CTAs.  Taking the bound over
      the whole ``CTA_MMA * TILE_M`` span makes all four agree.  The CTA holding
      the earlier rows then computes a few fully-masked tiles; the per-cell mask
      zeroes them, so it costs work, not correctness.
    * **Dense folds to the whole range** at trace time, so the dense build is
      byte-identical to before masks existed.

    Returns ``(left, unmasked_lo, unmasked_hi, right)``.  Only
    ``[unmasked_lo, unmasked_hi)`` is guaranteed free of masked cells; the tiles
    on EITHER side of it are band edges and must run ``apply_mask_chunk``.
    """
    if cutlass.const_expr(not _MASKED):
        return cutlass.Int32(0), cutlass.Int32(0), n_kv, n_kv
    cluster_q_row = (q_block - cta_in_pair) * cutlass.Int32(CFG.TILE_M)
    b = compute_kv_loop_bounds(
        cluster_q_row,
        seqlen_q,
        seqlen_kv,
        CFG.WINDOW_LEFT,
        CFG.MASK_FLAGS,
        CFG.TILE_N,
        CFG.TILE_M * CFG.CTA_MMA,
        bottom_right=CFG.BOTTOM_RIGHT,
        window_right=CFG.WINDOW_RIGHT,
    )
    return b.left, b.unmasked_lo, b.unmasked_hi, b.right


def _residual_depth(n_iters, stages: int):
    """Unconsumed producer arrives on a pre-armed ring at end of tile.

    A consumer started with ``PipelineState.start(phase=1)`` gets its first
    ``stages`` waits for free, so over ``n_iters`` iterations it consumes only
    ``max(0, n_iters - stages)`` of the ``n_iters`` arrives the producer made.
    The residual is therefore ``min(n_iters, stages)`` -- NOT ``stages``.

    Draining a fixed ``stages`` deep hangs whenever ``n_iters < stages``: the
    extra waits sit on ring slots that were never armed for this tile.
    """
    return cutlass.Int32(arith.select((n_iters < cutlass.Int32(stages)).ir_value(), n_iters.ir_value(), cutlass.Int32(stages).ir_value()))


def _require(cond, msg):
    """Geometry sanity check; raises instead of assert (asserts vanish under -O)."""
    if not cond:
        raise ValueError(f"bprop_d512_f16_sm100: {msg}")


# ---------------------------------------------------------------------------
# dtype
# ---------------------------------------------------------------------------

if CFG.DTYPE_QKV == 2:
    STORAGE_DTYPE = cutlass.BFloat16
elif CFG.DTYPE_QKV == 3:
    STORAGE_DTYPE = cutlass.Float16
else:  # pragma: no cover - make_cfg_d512 rejects everything else
    raise ValueError(f"bprop_d512_f16_sm100: DTYPE_QKV={CFG.DTYPE_QKV} not supported (expected 2=BF16 or 3=FP16)")
# The workspace dtype IS the io dtype: stage 3 reads S/dS at input precision.
# An earlier Rubin revision tied it to an independent output dtype and produced
# a silent mismatch against the stage-3 GEMMs.
WORKSPACE_DTYPE = STORAGE_DTYPE
MMA_KIND = nvvm.Tcgen05MMAKind.F16

CGA_SIZE = CFG.CGA_M * CFG.CGA_N
CTA_GROUP_KIND = nvvm.CTAGroup.CTA_2 if CFG.CTA_MMA == 2 else nvvm.CTAGroup.CTA_1
LOG2E = 1.4426950408889634

# ---------------------------------------------------------------------------
# ATTRIBUTION lever (``TemplateParamsDbg.debug_clk`` / ``debug_dump_addr``; default
# OFF = zero traced code -- the shipped rendering is unchanged).  Armed: every mbarrier wait keeps
# its production form but is bracketed by two %clock64 reads, and the elected
# lane accumulates the delta per barrier id in this warp's SMEM slice, together
# with the clock of its issue segments; ``_dbg_exit`` writes the slice to the
# dump buffer as 32 x Int64 at (linear block * TOTAL_WARPS + warp) * DBG_CLK_WORDS.
# The record index is NOT bounds-checked: the 16 MiB dump holds 8192 CTAs per
# launch (DBG_CLK_MAX_WORDS / (TOTAL_WARPS * DBG_CLK_WORDS)); a larger stage-2
# grid (B4 S2K H128 = 16384 CTAs in one chunk, a THD N_THD_UNITS grid above it)
# must be chunked by the host -- the GPU accounting test asserts the bound.
# Same record shape as the 2x2 twin's lever (its decoder reads both); the 4x1
# has four more barrier ids (the alias seam, the two ship barriers, named
# barrier 8), so the segment / count slots sit higher.
# ---------------------------------------------------------------------------
_DBG_DUMP_ADDR: int = int(getattr(CFG, "DEBUG_DUMP_ADDR", 0))
_DBG_CLK: bool = bool(getattr(CFG, "DEBUG_CLK", 0)) and _DBG_DUMP_ADDR != 0
DBG_CLK_WORDS = 32
DBG_CLK_MAX_WORDS = 1 << 21  # Int64 (16 MiB)
DBG_CLK_TOTAL = 0  # body clk: clock64 at _dbg_exit - clock64 at entry (slot 0 holds the entry stamp until exit)
DBG_CLK_WAIT_BASE = 0  # + DBG_BAR id (1..14): clk spent inside that barrier's waits
DBG_BAR_OP_FULL, DBG_BAR_OP_EMPTY, DBG_BAR_RING_FULL, DBG_BAR_RING_EMPTY = 1, 2, 3, 4
DBG_BAR_BMM_DONE, DBG_BAR_ACC_EMPTY, DBG_BAR_SMEM_FULL, DBG_BAR_SMEM_EMPTY = 5, 6, 7, 8
DBG_BAR_TMEM_DEALLOC, DBG_BAR_SCHED = 9, 10
DBG_BAR_UTCCP_DONE, DBG_BAR_XFER_FULL, DBG_BAR_XFER_EMPTY, DBG_BAR_NAMED8 = 11, 12, 13, 14
DBG_CLK_SEG_STG_STORE = 15  # TMA-STG: tma_store issue -> tma_store_wait(0) returned, per kv tile
DBG_CLK_SEG_CMP_MATH = 16  # compute: chunk start (TMEM load) -> the chunk's first ship wait (sg0 xfer_empty / sg1 xfer_full)
DBG_CLK_SEG_CMP_CAST = 17  # compute: smem_empty passed -> smem_full arrived (cast + swizzled store + fence)
DBG_CLK_SEG_MMA_ISSUE = 18  # MMA leader: acc_empty passed -> both commits issued, per kv tile (32 MMAs)
DBG_CLK_SEG_LDG_ISSUE = 19  # TMA-LDG: ring_empty passed -> the K / V tile issued, per kv tile
DBG_CLK_TILES, DBG_CLK_KV_TOTAL = 20, 21  # q tiles this warp ran; role kv total (LDG / MMA / STG: kv tiles; compute 0)
DBG_CLK_BLOCKED_BASE = 18  # + DBG_BAR id (4..12) -> slots 22..30: waits on that barrier longer than DBG_CLK_BLOCKED_THRESH
DBG_CLK_BLOCKED_LO, DBG_CLK_BLOCKED_HI = 4, 12  # bars 1-3 (once per q tile), 13 (xfer_empty) and 14 (named barrier) carry no blocked count
DBG_CLK_BODY_NS = 31  # %globaltimer ns over the same body span as slot 0 -> the SM clock the body actually ran at (clk / ns)
DBG_CLK_BLOCKED_THRESH = 128  # a wait that passes on its first test costs ~30-60 clk of issue; above this it really waited


class Dbg(NamedTuple):
    """Attribution context: the Int64 dump view + this warp's record offset, the SMEM accumulators + this warp's slice.
    The accumulators are read-modify-written by the ``elect_sync()`` lane with no warp sync between the RMWs (the lane may
    differ between waits): this leans on the warp's single in-order instruction stream over its own private slice --
    test-only; a fixed ``lane_idx == 0`` or a ``bar.warp.sync`` before each read is the formally ordered form."""

    arr: object
    slot: object
    clk: object
    cslot: object


@cute.jit
def _clk_add(dbg, word: int, dt):
    """Attribution lever: the elected lane adds ``dt`` clk to this warp's SMEM slot ``word`` (its own slice: no atomics)."""
    if cutlass.const_expr(_DBG_CLK):
        if nvvm.elect_sync():
            i = dbg.cslot + cutlass.Int32(word)
            dbg.clk[i] = dbg.clk[i] + dt


@cute.jit
def _clk_acc_wait(dbg, bar_id: int, dt):
    if nvvm.elect_sync():
        i = dbg.cslot + cutlass.Int32(DBG_CLK_WAIT_BASE + bar_id)
        dbg.clk[i] = dbg.clk[i] + dt
        if cutlass.const_expr(DBG_CLK_BLOCKED_LO <= bar_id <= DBG_CLK_BLOCKED_HI):
            if dt > cutlass.Int64(DBG_CLK_BLOCKED_THRESH):
                j = dbg.cslot + cutlass.Int32(DBG_CLK_BLOCKED_BASE + bar_id)
                dbg.clk[j] = dbg.clk[j] + cutlass.Int64(1)


@cute.jit
def _wait_c(mb, phase, dbg, bar_id: int):
    """``mb.wait(phase)`` on an MBarrier (stage view), bracketed by the attribution clock when the lever is armed."""
    if cutlass.const_expr(not _DBG_CLK):
        mb.wait(phase)
    else:
        t0 = cute.arch.clock64()
        mb.wait(phase)
        _clk_acc_wait(dbg, bar_id, cute.arch.clock64() - t0)


@cute.jit
def _wait_cp(ptr, phase, dbg, bar_id: int):
    """tile_dsl ``wait(ptr, phase)`` on a raw mbarrier pointer (the scheduler ring), bracketed likewise."""
    if cutlass.const_expr(not _DBG_CLK):
        wait(ptr, phase)
    else:
        t0 = cute.arch.clock64()
        wait(ptr, phase)
        _clk_acc_wait(dbg, bar_id, cute.arch.clock64() - t0)


@cute.jit
def _bar8_c(dbg):
    """The compute WG's named barrier 8, bracketed likewise (bar id DBG_BAR_NAMED8)."""
    if cutlass.const_expr(not _DBG_CLK):
        nvvm.barrier_cta_sync(barrier_id=8, thread_count=CFG.COMPUTE_LANES)
    else:
        t0 = cute.arch.clock64()
        nvvm.barrier_cta_sync(barrier_id=8, thread_count=CFG.COMPUTE_LANES)
        _clk_acc_wait(dbg, DBG_BAR_NAMED8, cute.arch.clock64() - t0)


@cute.jit
def _dbg_exit(dbg, tile_no, kv_total):
    """Attribution lever: close the body clock, record the tile counts and write the warp's 32 x Int64 slice out."""
    if cutlass.const_expr(_DBG_CLK):
        if nvvm.elect_sync():
            i0 = dbg.cslot
            dbg.clk[i0] = cute.arch.clock64() - dbg.clk[i0]
            dbg.clk[i0 + cutlass.Int32(DBG_CLK_BODY_NS)] = cute.arch.globaltimer() - dbg.clk[i0 + cutlass.Int32(DBG_CLK_BODY_NS)]
            dbg.clk[i0 + cutlass.Int32(DBG_CLK_TILES)] = cutlass.Int64(tile_no)
            dbg.clk[i0 + cutlass.Int32(DBG_CLK_KV_TOTAL)] = cutlass.Int64(kv_total)
            for _w in cutlass.range_constexpr(DBG_CLK_WORDS):
                dbg.arr[dbg.slot + cutlass.Int32(_w)] = dbg.clk[i0 + cutlass.Int32(_w)]


# ---------------------------------------------------------------------------
# Buffer geometry -- all of it derived from the config's own functions so the
# validator and the kernel can never disagree.
# ---------------------------------------------------------------------------

qBytes, doBytes, kBytesPerStage, vBytesPerStage = operand_bytes(CFG)
qBufferElems = qBytes // CFG.BPE
doBufferElems = doBytes // CFG.BPE
kBufferElems = kBytesPerStage // CFG.BPE
vBufferElems = vBytesPerStage // CFG.BPE

# One max-union alias slab per sub-group: the Q (resp. dO) staging buffer is
# dead once the UTCCP has moved it to TMEM, so the K (resp. V) ring reuses those
# exact bytes behind the alias-seam barrier.  Sized in ELEMENTS of a single
# dtype -- legal only because every tenant here is STORAGE_DTYPE.  If a future
# tenant has a different BPE, size this in BYTES and view it as the wider dtype
# (frost-tile-dsl.md §6; the fp8 forward sibling had exactly that bug).
_ALIAS_ELEMS = max(qBufferElems, doBufferElems, CFG.STAGES_KV * kBufferElems, CFG.STAGES_KV * vBufferElems)

# fp32 S ship, sg0 -> sg1.  fp32 and not the io dtype on purpose: the Rubin
# reference never transfers S at all (it multiplies the fp32 register copy
# straight into dS), so shipping a rounded S across the role split would be an
# accuracy regression the reference does not have.
S_TMA_ITERS = s_tma_iters(CFG)
S_D_BLOCK = CFG.TILE_N // S_TMA_ITERS
S_SUBTILE_SLAB = CFG.TILE_M * S_D_BLOCK
sXferHalfElems = CFG.TILE_M * S_D_BLOCK
sXferHalfBytes = sXferHalfElems * 4
sXferElems = CFG.XFER_HALVES * sXferHalfElems
castElems = CFG.TILE_M * CFG.TILE_N

_require(S_TMA_ITERS == CFG.XFER_HALVES, f"one shipped fp32 half must be exactly one stored subtile ({S_TMA_ITERS} vs {CFG.XFER_HALVES})")
_require(sXferElems * 4 == xfer_bytes(CFG), "xfer element count disagrees with config xfer_bytes()")
_require(castElems * CFG.BPE == cast_bytes(CFG), "cast element count disagrees with config cast_bytes()")

# cga2: a cta_group::2 tensor TMA routes ALL bytes to the leader's mbar, so the
# transaction size counts BOTH peers' buffers.
qTmaTransactionBytes = qBufferElems * CFG.BPE * CFG.CTA_MMA
doTmaTransactionBytes = doBufferElems * CFG.BPE * CFG.CTA_MMA
kTmaTransactionBytes = kBufferElems * CFG.BPE * CFG.CTA_MMA
vTmaTransactionBytes = vBufferElems * CFG.BPE * CFG.CTA_MMA

# TMA subtiling of the d=512 operands: inner byte extent / swizzle atom.
TMA_QK_ITERS = (CFG.TILE_K * CFG.BPE) // CFG.Q_SWZ_BYTES
TMA_QK_GRANU_ELEMS = CFG.TILE_K // TMA_QK_ITERS
TMA_VO_ITERS = (CFG.TILE_O * CFG.BPE) // CFG.V_SWZ_BYTES
TMA_VO_GRANU_ELEMS = CFG.TILE_O // TMA_VO_ITERS

_SWZ_ENUM = {128: 2, 64: 4, 32: 6}
_SWZ_B = {128: 3, 64: 2, 32: 1}
SMEM_LAYOUT_QK = _SWZ_ENUM[CFG.Q_SWZ_BYTES]
SMEM_LAYOUT_V = _SWZ_ENUM[CFG.V_SWZ_BYTES]
SMEM_LAYOUT_S = _SWZ_ENUM[CFG.S_SWZ_BYTES]
S_SMEM_SWIZZLE = cutlass.Swizzle(_SWZ_B[CFG.S_SWZ_BYTES], 4, 3)

# fp32 ship staging is one 256 B row per lane, so a linear map is a 32-way
# bank conflict, and no descriptor reads it, so nothing but this XOR spreads
# its banks.  mbase + sshift == log2(row bytes); the (b, 4, 3) presets are 128 B.
S_XFER_SWIZZLE = cutlass.Swizzle(3, 4, 4)

_CORE_MATRIX_ROWS = 8
LEADING_BYTE_OFFSET_QK = 0
STRIDE_BYTE_OFFSET_QK = _CORE_MATRIX_ROWS * CFG.Q_SWZ_BYTES
LEADING_BYTE_OFFSET_V = 0
STRIDE_BYTE_OFFSET_V = _CORE_MATRIX_ROWS * CFG.V_SWZ_BYTES

# Softmax register budget: each compute warp lane owns one q-row, walked in
# chunks of S_D_BLOCK columns.  One chunk == one shipped half == one stored
# subtile == one swizzle atom per row.
SOFTMAX_N_CHUNKS = CFG.TILE_N // S_D_BLOCK
_require(SOFTMAX_N_CHUNKS == S_TMA_ITERS, "softmax chunk count must equal the store subtile count")

# ---------------------------------------------------------------------------
# TMEM
# ---------------------------------------------------------------------------


class KernelTmemLayout(NamedTuple):
    """Per-sub-group TMEM carve.  Both sub-groups use the SAME shape with
    different tenants: sg0 = [S_acc p0 | S_acc p1 | Q], sg1 = [dS_acc p0 |
    dS_acc p1 | dO].  An accumulator is fp32 and TILE_N wide -> TILE_N columns;
    a 16-bit operand packs 2 elements per 32-bit column -> d * BPE / 4 = 256."""

    TOTAL_COLS: int = 512
    ACC_COLS: int = CFG.TILE_N
    ACC_PARITY0_OFF: int = 0
    ACC_PARITY1_OFF: int = CFG.TILE_N
    OPERAND_OFF: int = CFG.STAGES_ACC * CFG.TILE_N
    OPERAND_COLS: int = (CFG.TILE_K * CFG.BPE) // 4


LAYOUT = KernelTmemLayout()

_sg0_tmem, _sg1_tmem = tmem_cols(CFG)
_require(LAYOUT.OPERAND_OFF == CFG.STAGES_ACC * LAYOUT.ACC_COLS, "accumulator parities must abut the operand")
_require(LAYOUT.OPERAND_OFF + LAYOUT.OPERAND_COLS == LAYOUT.TOTAL_COLS, f"TMEM carve must be exactly {LAYOUT.TOTAL_COLS} columns")
_require(_sg0_tmem == LAYOUT.TOTAL_COLS and _sg1_tmem == LAYOUT.TOTAL_COLS, "kernel TMEM carve disagrees with config tmem_cols()")
_require(CFG.TILE_K == CFG.TILE_O, "d_qk must equal d_v for the symmetric sg0/sg1 operand carve")

# UTCCP: whole operand SMEM -> TMEM, turning both BMMs into mma_ts.  SHAPE_128X128B
# moves 128 rows x 128 bits = 16 B/row = 4 fp32 TMEM columns per call.  Descriptor
# arithmetic is in 16-BYTE units and SUBTILE-MAJOR, matching the TMA-laid SMEM.
_UTCCP_BYTES_PER_CALL = 16
_UTCCP_TMEM_COLS_PER_CALL = _UTCCP_BYTES_PER_CALL // 4
_UTCCP_PER_SUBTILE = CFG.Q_SWZ_BYTES // _UTCCP_BYTES_PER_CALL
_UTCCP_SUBTILE_DESC_STRIDE = (CFG.TILE_M * CFG.Q_SWZ_BYTES) // _UTCCP_BYTES_PER_CALL
_UTCCP_N_CALLS = LAYOUT.OPERAND_COLS // _UTCCP_TMEM_COLS_PER_CALL
_require(_UTCCP_N_CALLS == TMA_QK_ITERS * _UTCCP_PER_SUBTILE, f"UTCCP call count {_UTCCP_N_CALLS} != subtiles x per-subtile")

# ---------------------------------------------------------------------------
# SMEM budget -- assert the COMPUTED total, never a inherited constant.
# ---------------------------------------------------------------------------

_SG0_SMEM_BYTES, _SG1_SMEM_BYTES = smem_bytes(CFG)
_require(_ALIAS_ELEMS * CFG.BPE + xfer_bytes(CFG) + cast_bytes(CFG) == _SG0_SMEM_BYTES, "kernel alias sizing disagrees with config smem_bytes()")
_require(_SG0_SMEM_BYTES == _SG1_SMEM_BYTES, "the role split is symmetric; sg0 and sg1 must budget identically")

# ---------------------------------------------------------------------------
# Barriers.  Each init_count is a named CFG constant; the comment beside it
# names the arrive sites it counts and the guard each fires under.
# ---------------------------------------------------------------------------


class Bars(NamedTuple):
    # Operand staging + the alias seam (Q on sg0, dO on sg1).
    mb_tma_op_full: object
    mb_tma_op_empty: object
    mb_op_utccp_done: object
    # The streamed ring (K on sg0, V on sg1).
    mb_tma_ring_full: object
    mb_tma_ring_empty: object
    # MMA -> compute, and the accumulator release back to the MMA leader.
    mb_bmm_done: object
    mb_acc_empty: object
    # compute -> TMA-STG for the workspace store (S on sg0, dS on sg1).
    mb_smem_full: object
    mb_smem_empty: object
    # The cross-sub-group fp32 S ship.
    mb_s_xfer_full: object
    mb_s_xfer_empty: object
    mb_tmem_dealloc: object


def _make_bwd_d512_sm100_bars(CFG) -> Bars:
    def _alloc(n):
        return cutlass.Array(cutlass.Int64, n, alignment=16, space=cutlass.AddressSpace.smem)

    return Bars(
        mb_tma_op_full=MBarrier(_alloc(1), stages=1, init_count=CFG.ONE_LANE, producer=Producer.TMA_LOAD),
        mb_tma_op_empty=MBarrier(_alloc(1), stages=1, init_count=CFG.ONE_LANE, producer=Producer.MMA_COMMIT),
        mb_op_utccp_done=MBarrier(_alloc(1), stages=1, init_count=CFG.ONE_LANE, producer=Producer.MMA_COMMIT),
        mb_tma_ring_full=MBarrier(_alloc(CFG.STAGES_KV), stages=CFG.STAGES_KV, init_count=CFG.ONE_LANE, producer=Producer.TMA_LOAD),
        mb_tma_ring_empty=MBarrier(_alloc(CFG.STAGES_KV), stages=CFG.STAGES_KV, init_count=CFG.ONE_LANE, producer=Producer.MMA_COMMIT),
        mb_bmm_done=MBarrier(_alloc(CFG.STAGES_ACC), stages=CFG.STAGES_ACC, init_count=CFG.ONE_LANE, producer=Producer.MMA_COMMIT),
        # Every lane of the compute WG on BOTH CTAs of the pair arrives on the
        # pair leader, after its tcgen05_wait(LOAD).
        mb_acc_empty=MBarrier(_alloc(CFG.STAGES_ACC), stages=CFG.STAGES_ACC, init_count=CFG.ACC_EMPTY_ARRIVERS, producer=Producer.LEADER, scope=Scope.LEADER),
        # THREAD arrive from all four compute warps -> COMPUTE_LANES.
        mb_smem_full=MBarrier(_alloc(S_TMA_ITERS), stages=S_TMA_ITERS, init_count=CFG.COMPUTE_LANES, producer=Producer.THREAD),
        # THREAD arrive from the single TMA-STG warp, NOT elect-gated -> all 32
        # lanes fire.  ONE_LANE here would under-count by 31 and hang.
        mb_smem_empty=MBarrier(_alloc(S_TMA_ITERS), stages=S_TMA_ITERS, init_count=CFG.ONE_WARP, producer=Producer.THREAD),
        # DSMEM bulk-copy bytes stay LOCAL to the receiving CTA, and S is a
        # pointwise multiplier rather than a leader-only MMA operand, so there is
        # no cross-CTA forwarding and no runtime per-CTA init: each sg1 CTA arms
        # its own expect_tx from its own lead warp's single lane.
        mb_s_xfer_full=MBarrier(_alloc(CFG.XFER_HALVES), stages=CFG.XFER_HALVES, init_count=CFG.ONE_LANE, producer=Producer.TMA_LOAD),
        # One lane arrives on the cross-sg peer, behind the named barrier that
        # proves all four compute warps have read S into registers.
        mb_s_xfer_empty=MBarrier(_alloc(CFG.XFER_HALVES), stages=CFG.XFER_HALVES, init_count=CFG.ONE_LANE, producer=Producer.THREAD),
        mb_tmem_dealloc=MBarrier(_alloc(1), stages=1, init_count=CFG.ONE_LANE, producer=Producer.THREAD),
    )


# ---------------------------------------------------------------------------
# Warp bodies.  Both sub-groups run the SAME shape with different tensors --
# sg0 drives (Q, K) -> S_acc -> S, sg1 drives (dO, V) -> dS_acc -> dS -- so each
# body is one `if is_sg0:` selecting descriptors/buffers over shared logic.
#
# K and V have IDENTICAL TMA geometry here ([TILE_N/CTA_MMA, 512] at
# kv_row_base + cta_in_pair*(TILE_N/CTA_MMA)), and so do Q and dO.  That is a
# consequence of both BMMs being A[q,d] x B[kv,d]^T; the forward's V splits on
# the O column axis instead because its BMM2 is P.V.  Do not copy that offset.
# ---------------------------------------------------------------------------


@cute.jit
def _tmaldg_warp_group(
    bars,
    sched,
    sOperand,
    sRing,
    tma_q,
    tma_k,
    tma_v,
    tma_do,
    meta_t,
    desc_words,
    n_batch,
    n_qh,
    cta_in_pair,
    is_leader,
    is_sg0,
    tma_mcast_mask,
    n_kv,
    seqlen_q,
    seqlen_kv,
    gqa_ratio,
    head_base,
    batch_base,
    dbg,
    physical_origins: cutlass.Constexpr = False,
):
    q_block, head_idx, batch_idx, q_tok, kv_tok, ws_row, seqlen_q, seqlen_kv = _decode_initial(
        sched.bidx_init, sched.bidy_init, sched.bidz_init, cta_in_pair, meta_t, n_batch, n_qh, seqlen_q, seqlen_kv
    )
    if cutlass.const_expr(_THD and not physical_origins):
        # ONE acquire per descriptor per CTA, not one per tile: the setup launch
        # writes these once and never rewrites them, so the per-call fences
        # `tma_load_tile` would otherwise emit are pure hot-path cost.
        tma_tensormap_acquire(_rt_desc(desc_words, cutlass.Int32(Q_SLOT)))
        tma_tensormap_acquire(_rt_desc(desc_words, cutlass.Int32(DO_SLOT)))
        tma_tensormap_acquire(_rt_desc(desc_words, cutlass.Int32(K_SLOT)))
        tma_tensormap_acquire(_rt_desc(desc_words, cutlass.Int32(V_SLOT)))
    is_valid_tile = cutlass.Int32(1)
    sched_state = PipelineState.start()
    # Pre-armed: nothing has consumed the operand or the ring yet, so the first
    # wait must fall through with no producer arrive.
    op_empty_state = PipelineState.start(phase=1)
    op_utccp_state = PipelineState.start()
    ring_state = PipelineState.start(phase=1)
    # Seeded from the initial tile so the end-of-kernel drain can read them:
    # a value FIRST assigned inside the persistent loop does not survive it.
    kv_left, kv_unmasked_lo, kv_unmasked_hi, kv_right = _kv_tile_bounds(q_block, cta_in_pair, seqlen_q, seqlen_kv, n_kv)
    if cutlass.const_expr(_DBG_CLK):
        tile_no = cutlass.Int32(0)
        kv_total = cutlass.Int32(0)

    # Per-CTA slice of the streamed operand along the collective MMA-N axis.
    RING_ROW_OFFSET_PEER = cta_in_pair * cutlass.Int32(CFG.TILE_N // CFG.CTA_MMA)

    while is_valid_tile > cutlass.Int32(0):
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE)

        q_row_base = cute.arch.make_warp_uniform(q_block * cutlass.Int32(CFG.TILE_M))
        head_g = head_idx + head_base
        batch_g = batch_idx + batch_base
        # GQA / MQA: Q and dO are per Q-head; K and V live at the shared KV head.
        # gqa_ratio is 1 for MHA, so this folds to head_g and the dense path is
        # unchanged.  It is a runtime divide, but once per TILE, not per row.
        kv_head_g = head_g // gqa_ratio

        # --- the resident operand: Q on sg0, dO on sg1 --------------------
        _wait_c(bars.mb_tma_op_empty, op_empty_state.phase, dbg, DBG_BAR_OP_EMPTY)
        op_empty_state = advance(op_empty_state, 1)
        bars.mb_tma_op_full.arrive(n_bytes=qTmaTransactionBytes, pred=is_leader & nvvm.elect_sync())
        # THD packs the batch away: ONE descriptor over [1, T, H, D], the
        # sequence reached by adding cu_q[b] to the SEQUENCE coord with the
        # batch coord pinned to 0.
        op_row_thd = q_tok + q_row_base
        seq_slot = cutlass.Int32(0)
        if cutlass.const_expr(_THD and physical_origins):
            # Independent physical origins: every sequence owns one map per port, based at that port's own token origin
            # and clipped to the sequence, so the coordinate is sequence-local and a tile tail reads exact zeros instead
            # of a storage gap.  Slot = port * B + batch (`_seq_thd_input_descs`).  The maps change with the unit, so
            # they are acquired per unit.  A dead unit decodes batch == B: clamp it onto a valid map.
            seq_slot = cute.math.min(batch_idx, n_batch - cutlass.Int32(1))
            op_row_thd = q_row_base
            if is_sg0:
                tma_tensormap_acquire(_rt_desc(desc_words, _seq_slot(Q_SLOT, n_batch, seq_slot, True)))
                tma_tensormap_acquire(_rt_desc(desc_words, _seq_slot(K_SLOT, n_batch, seq_slot, True)))
            else:
                tma_tensormap_acquire(_rt_desc(desc_words, _seq_slot(DO_SLOT, n_batch, seq_slot, True)))
                tma_tensormap_acquire(_rt_desc(desc_words, _seq_slot(V_SLOT, n_batch, seq_slot, True)))
        if is_sg0:
            tma_load_tile(
                sOperand[0],
                (
                    tma_slice_runtime_desc(
                        _rt_desc(desc_words, _seq_slot(Q_SLOT, n_batch, seq_slot, physical_origins)), cutlass.Int32(0), head_g, op_row_thd, cutlass.Int32(0)
                    )
                    if cutlass.const_expr(_THD)
                    else tma_q(cutlass.Int32(0), head_g, q_row_base, batch_g)
                ),
                bars.mb_tma_op_full.smem_ptr,
                cta_group=CFG.CTA_MMA,
                mcast_mask=tma_mcast_mask,
                acquire=False,
            )
        else:
            tma_load_tile(
                sOperand[0],
                (
                    tma_slice_runtime_desc(
                        _rt_desc(desc_words, _seq_slot(DO_SLOT, n_batch, seq_slot, physical_origins)), cutlass.Int32(0), head_g, op_row_thd, cutlass.Int32(0)
                    )
                    if cutlass.const_expr(_THD)
                    else tma_do(cutlass.Int32(0), head_g, q_row_base, batch_g)
                ),
                bars.mb_tma_op_full.smem_ptr,
                cta_group=CFG.CTA_MMA,
                mcast_mask=tma_mcast_mask,
                acquire=False,
            )

        # --- THE ALIAS SEAM ----------------------------------------------
        # The ring shares the operand's bytes.  Loading it before the UTCCP has
        # drained clobbers the operand mid-copy.  This wait is not an
        # optimization and must not be hoisted or removed.
        _wait_c(bars.mb_op_utccp_done, op_utccp_state.phase, dbg, DBG_BAR_UTCCP_DONE)
        op_utccp_state = advance(op_utccp_state, 1)

        # --- the streamed ring: K on sg0, V on sg1 ------------------------
        # Same bounds on all four CTAs (see _kv_tile_bounds): the tiles skipped
        # here are never loaded, never MMA'd and never stored.
        kv_left, kv_unmasked_lo, kv_unmasked_hi, kv_right = _kv_tile_bounds(q_block, cta_in_pair, seqlen_q, seqlen_kv, n_kv)
        for kv_loop in cutlass.range(kv_left, kv_right, 1, unroll=1):
            kv_row_base = kv_loop * cutlass.Int32(CFG.TILE_N)
            _wait_c(bars.mb_tma_ring_empty[ring_state.idx], ring_state.phase, dbg, DBG_BAR_RING_EMPTY)
            if cutlass.const_expr(_DBG_CLK):
                t_issue = cute.arch.clock64()
            bars.mb_tma_ring_full[ring_state.idx].arrive(n_bytes=kTmaTransactionBytes, pred=is_leader & nvvm.elect_sync())
            ring_row = kv_row_base + RING_ROW_OFFSET_PEER
            ring_row_thd = ring_row if cutlass.const_expr(physical_origins) else kv_tok + ring_row
            if is_sg0:
                tma_load_tile(
                    sRing[ring_state.idx],
                    (
                        tma_slice_runtime_desc(
                            _rt_desc(desc_words, _seq_slot(K_SLOT, n_batch, seq_slot, physical_origins)),
                            cutlass.Int32(0),
                            kv_head_g,
                            ring_row_thd,
                            cutlass.Int32(0),
                        )
                        if cutlass.const_expr(_THD)
                        else tma_k(cutlass.Int32(0), kv_head_g, ring_row, batch_g)
                    ),
                    bars.mb_tma_ring_full[ring_state.idx].smem_ptr,
                    cta_group=CFG.CTA_MMA,
                    mcast_mask=tma_mcast_mask,
                    acquire=False,
                )
            else:
                tma_load_tile(
                    sRing[ring_state.idx],
                    (
                        tma_slice_runtime_desc(
                            _rt_desc(desc_words, _seq_slot(V_SLOT, n_batch, seq_slot, physical_origins)),
                            cutlass.Int32(0),
                            kv_head_g,
                            ring_row_thd,
                            cutlass.Int32(0),
                        )
                        if cutlass.const_expr(_THD)
                        else tma_v(cutlass.Int32(0), kv_head_g, ring_row, batch_g)
                    ),
                    bars.mb_tma_ring_full[ring_state.idx].smem_ptr,
                    cta_group=CFG.CTA_MMA,
                    mcast_mask=tma_mcast_mask,
                    acquire=False,
                )
            if cutlass.const_expr(_DBG_CLK):
                _clk_add(dbg, DBG_CLK_SEG_LDG_ISSUE, cute.arch.clock64() - t_issue)
            ring_state = advance(ring_state, CFG.STAGES_KV)
        if cutlass.const_expr(_DBG_CLK):
            kv_total = kv_total + (kv_right - kv_left)

        # --- next tile ----------------------------------------------------
        _wait_cp(sched.mb_scheduler.subview(sched_state.idx), sched_state.phase, dbg, DBG_BAR_SCHED)
        nxt_q, nxt_hb, nxt_v = read_clc_payload(sched, sched_state.idx * cutlass.Int32(8))
        nxt_q = cute.arch.make_warp_uniform(nxt_q)
        nxt_hb = cute.arch.make_warp_uniform(nxt_hb)
        nxt_v = cute.arch.make_warp_uniform(nxt_v)
        q_block, head_idx, batch_idx, q_tok, kv_tok, ws_row, seqlen_q, seqlen_kv = _decode_payload(
            nxt_q, nxt_hb, cta_in_pair, meta_t, n_batch, n_qh, seqlen_q, seqlen_kv
        )
        is_valid_tile = nxt_v & cutlass.Int32(1)
        sched_state = advance(sched_state, CFG.SCHEDULER_STAGES)
        if cutlass.const_expr(_DBG_CLK):
            tile_no = tile_no + cutlass.Int32(1)
        nvvm.bar_warp_sync(cute.arch.FULL_MASK)

    # --- cross-CTA drains, OUTSIDE the persistent loop --------------------
    # Both rings are fired by a cross-CTA MMA_COMMIT, so the last iteration's
    # commit is still in flight when this warp exits.  Staying resident until it
    # lands is what stops the teardown fault.
    if cutlass.const_expr(CFG.CTA_MMA > 1):
        _ring_residual = _residual_depth(kv_right - kv_left, CFG.STAGES_KV)
        for _ in cutlass.range(cutlass.Int32(0), _ring_residual, 1, unroll=1):
            _wait_c(bars.mb_tma_ring_empty[ring_state.idx], ring_state.phase, dbg, DBG_BAR_RING_EMPTY)
            ring_state = advance(ring_state, CFG.STAGES_KV)
        # One operand load per tile, so exactly one residual arrive.
        _wait_c(bars.mb_tma_op_empty, op_empty_state.phase, dbg, DBG_BAR_OP_EMPTY)
        op_empty_state = advance(op_empty_state, 1)
    if cutlass.const_expr(_DBG_CLK):
        _dbg_exit(dbg, tile_no, kv_total)


@cute.jit
def _mma_warp_leader(bars, sched, sOperand, sRing, tmem_ptr_i32, meta_t, n_batch, n_qh, cta_in_pair, is_sg0, mcast_mask, n_kv, seqlen_q, seqlen_kv, dbg):
    tmem_alloc(tmem_ptr_i32, LAYOUT.TOTAL_COLS, CTA_GROUP_KIND)
    # Publish the TMEM base to this CTA's compute WG.  Without it their base
    # load races the alloc on a cold cache -> garbage base, misaligned address.
    nvvm.barrier_cta_arrive(1, 32 * (CFG.SOFTMAX_WG_WARPS + 1))
    tmem_raw = nvvm.make_tmem_ptr(tmem_ptr_i32.load(), cutlass.Int8)
    tmem_operand = tmem_raw.subview(cutlass.Int32(LAYOUT.OPERAND_OFF))

    # Both BMMs are the same MMA: A[TILE_M, d] from TMEM x B[TILE_N/CTA_MMA, d]^T
    # from SMEM, K = d.  No k_dim at bf16/fp16 (default 0, TILE_K_HW = 16).
    idesc = prims.Tcgen05InstrDesc.build(
        c_dtype=cutlass.Float32,
        a_dtype=STORAGE_DTYPE,
        b_dtype=STORAGE_DTYPE,
        n_dim=CFG.TILE_N,
        m_dim=CFG.TILE_M * CFG.CTA_MMA,
    )
    bmm_desc = MmaDesc(
        M=CFG.TILE_M * CFG.CTA_MMA,
        N=CFG.TILE_N,
        K=CFG.TILE_K,
        bpe_a=CFG.BPE,
        bpe_b=CFG.BPE,
        tile_k_hw=CFG.TILE_K_HW_BMM1,
        btranspose=False,
        cta_group=CFG.CTA_MMA,
        idesc=idesc,
        kind=MMA_KIND,
    )

    q_block, _head, _batch, _q_tok, _kv_tok, _ws_row, seqlen_q, seqlen_kv = _decode_initial(
        sched.bidx_init, sched.bidy_init, sched.bidz_init, cta_in_pair, meta_t, n_batch, n_qh, seqlen_q, seqlen_kv
    )
    is_valid_tile = cutlass.Int32(1)
    sched_state = PipelineState.start()
    op_full_state = PipelineState.start()
    ring_state = PipelineState.start()
    acc_state = PipelineState.start(phase=1)
    # Seeded from the initial tile so the end-of-kernel drain can read them:
    # a value FIRST assigned inside the persistent loop does not survive it.
    kv_left, kv_unmasked_lo, kv_unmasked_hi, kv_right = _kv_tile_bounds(q_block, cta_in_pair, seqlen_q, seqlen_kv, n_kv)
    if cutlass.const_expr(_DBG_CLK):
        tile_no = cutlass.Int32(0)
        kv_total = cutlass.Int32(0)

    while is_valid_tile > cutlass.Int32(0):
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE)

        _wait_c(bars.mb_tma_op_full, op_full_state.phase, dbg, DBG_BAR_OP_FULL)
        op_full_state = advance(op_full_state, 1)

        # --- UTCCP: whole operand SMEM -> TMEM, turning the BMM into mma_ts.
        # Leader-only: tcgen05.cp.cta_group::2 is a SELF-FILL broadcast, so one
        # issue makes each SM copy its OWN SMEM into its own TMEM.  A
        # "defensive" non-leader copy would re-copy the same data.
        # Loop AND commit share one elect block (frost-tile-dsl.md §8).
        desc_operand = sOperand[0].desc()
        if nvvm.elect_sync():
            for _qk in cutlass.range(0, _UTCCP_N_CALLS, 1, unroll_full=True):
                _s = _qk // _UTCCP_PER_SUBTILE
                _kk = _qk % _UTCCP_PER_SUBTILE
                _desc_off = _s * _UTCCP_SUBTILE_DESC_STRIDE + _kk
                nvvm.tcgen05_cp(
                    nvvm.Tcgen05CpShape.SHAPE_128X128B,
                    tmem_operand.subview(_qk * _UTCCP_TMEM_COLS_PER_CALL),
                    desc_operand + _desc_off,
                    group=CTA_GROUP_KIND,
                )
            # The alias seam.  MMA_COMMIT, never arrive_on_peer: the commit
            # fires after the tcgen05 pipeline drains, so TMA-LDG cannot
            # overwrite the operand while the UTCCP still reads it.
            bars.mb_op_utccp_done.arrive(cta_group=CFG.CTA_MMA, mcast_mask=mcast_mask)

        kv_left, kv_unmasked_lo, kv_unmasked_hi, kv_right = _kv_tile_bounds(q_block, cta_in_pair, seqlen_q, seqlen_kv, n_kv)
        for _kv_loop in cutlass.range(kv_left, kv_right, 1, unroll=1):
            _wait_c(bars.mb_tma_ring_full[ring_state.idx], ring_state.phase, dbg, DBG_BAR_RING_FULL)
            _wait_c(bars.mb_acc_empty[acc_state.idx], acc_state.phase, dbg, DBG_BAR_ACC_EMPTY)
            if cutlass.const_expr(_DBG_CLK):
                t_issue = cute.arch.clock64()
            desc_ring = sRing[ring_state.idx].desc()
            # accumulate=False is correct: K = TILE_K reduces entirely INSIDE
            # this one call (num_k_steps = TILE_K // TILE_K_HW), so there is no
            # outer k-loop to accumulate across.
            mma_ts(
                bmm_desc,
                tmem_operand,
                desc_ring,
                tmem_raw.subview(cutlass.Int32(LAYOUT.ACC_PARITY0_OFF) + acc_state.idx * cutlass.Int32(LAYOUT.ACC_COLS)),
                accumulate=False,
            )
            # ONE lane commits.  commit_mma() does NOT elect internally
            # (barrier.py:112 -> nvvm.tcgen05_commit), so an un-predicated
            # arrive issues 32 commits against init_count=1: the phase flips 32
            # times and a consumer polling try_wait.parity either catches an odd
            # flip and runs on, or misses the window and spins forever.  That is
            # the intermittent hang, not a style nit.  Every MMA_COMMIT arrive in
            # the shipped forward is pred= or elect-wrapped.
            elect_p = nvvm.elect_sync()
            bars.mb_bmm_done[acc_state.idx].arrive(cta_group=CFG.CTA_MMA, mcast_mask=mcast_mask, pred=elect_p)
            bars.mb_tma_ring_empty[ring_state.idx].arrive(cta_group=CFG.CTA_MMA, mcast_mask=mcast_mask, pred=elect_p)
            if cutlass.const_expr(_DBG_CLK):
                _clk_add(dbg, DBG_CLK_SEG_MMA_ISSUE, cute.arch.clock64() - t_issue)
            ring_state = advance(ring_state, CFG.STAGES_KV)
            acc_state = advance(acc_state, CFG.STAGES_ACC)
        if cutlass.const_expr(_DBG_CLK):
            kv_total = kv_total + (kv_right - kv_left)

        bars.mb_tma_op_empty.arrive(cta_group=CFG.CTA_MMA, mcast_mask=mcast_mask, pred=nvvm.elect_sync())

        _wait_cp(sched.mb_scheduler.subview(sched_state.idx), sched_state.phase, dbg, DBG_BAR_SCHED)
        # The q block is read on this arm too: the causal kv bound depends on it.
        nxt_q, nxt_hb, nxt_v = read_clc_payload(sched, sched_state.idx * cutlass.Int32(8))
        q_block, _head, _batch, _q_tok, _kv_tok, _ws_row, seqlen_q, seqlen_kv = _decode_payload(
            nxt_q, nxt_hb, cta_in_pair, meta_t, n_batch, n_qh, seqlen_q, seqlen_kv
        )
        is_valid_tile = nxt_v & cutlass.Int32(1)
        sched_state = advance(sched_state, CFG.SCHEDULER_STAGES)
        if cutlass.const_expr(_DBG_CLK):
            tile_no = tile_no + cutlass.Int32(1)
        nvvm.bar_warp_sync(cute.arch.FULL_MASK)

    if cutlass.const_expr(CFG.CTA_MMA > 1):
        _acc_residual = _residual_depth(kv_right - kv_left, CFG.STAGES_ACC)
        for _ in cutlass.range(cutlass.Int32(0), _acc_residual, 1, unroll=1):
            _wait_c(bars.mb_acc_empty[acc_state.idx], acc_state.phase, dbg, DBG_BAR_ACC_EMPTY)
            acc_state = advance(acc_state, CFG.STAGES_ACC)

    _wait_c(bars.mb_tmem_dealloc, cutlass.Int32(0), dbg, DBG_BAR_TMEM_DEALLOC)
    tmem_dealloc(tmem_ptr_i32, LAYOUT.TOTAL_COLS, CTA_GROUP_KIND)
    if cutlass.const_expr(_DBG_CLK):
        _dbg_exit(dbg, tile_no, kv_total)


@cute.jit
def _mma_warp_non_leader(bars, sched, tmem_ptr_i32, meta_t, n_batch, n_qh, cta_in_pair, seqlen_q, seqlen_kv, dbg):
    """Quiet -- but NOT an empty body.

    It still owns this CTA's TMEM allocation and the base publish that releases
    its own compute warp group; deleting either hangs that group and leaks TMEM.
    It issues no MMA and no UTCCP (the leader's cta_group::2 UTCCP is a
    self-fill broadcast that already filled this CTA's TMEM).
    """
    tmem_alloc(tmem_ptr_i32, LAYOUT.TOTAL_COLS, CTA_GROUP_KIND)
    nvvm.barrier_cta_arrive(1, 32 * (CFG.SOFTMAX_WG_WARPS + 1))

    _q_block, _head, _batch, _q_tok, _kv_tok, _ws_row, _s_q, _s_kv = _decode_initial(
        sched.bidx_init, sched.bidy_init, sched.bidz_init, cta_in_pair, meta_t, n_batch, n_qh, seqlen_q, seqlen_kv
    )
    is_valid_tile = cutlass.Int32(1)
    sched_state = PipelineState.start()
    if cutlass.const_expr(_DBG_CLK):
        tile_no = cutlass.Int32(0)

    while is_valid_tile > cutlass.Int32(0):
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE)
        _wait_cp(sched.mb_scheduler.subview(sched_state.idx), sched_state.phase, dbg, DBG_BAR_SCHED)
        _nq, _nh, nxt_v = read_clc_payload(sched, sched_state.idx * cutlass.Int32(8))
        is_valid_tile = nxt_v & cutlass.Int32(1)
        sched_state = advance(sched_state, CFG.SCHEDULER_STAGES)
        if cutlass.const_expr(_DBG_CLK):
            tile_no = tile_no + cutlass.Int32(1)
        nvvm.bar_warp_sync(cute.arch.FULL_MASK)

    _wait_c(bars.mb_tmem_dealloc, cutlass.Int32(0), dbg, DBG_BAR_TMEM_DEALLOC)
    tmem_dealloc(tmem_ptr_i32, LAYOUT.TOTAL_COLS, CTA_GROUP_KIND)
    if cutlass.const_expr(_DBG_CLK):
        _dbg_exit(dbg, tile_no, cutlass.Int32(0))


@cute.jit
def _tmastg_warp_group(bars, sched, sCast, tma_s, tma_ds, meta_t, n_batch, n_qh, cta_in_pair, is_sg0, n_kv, seqlen_q, seqlen_kv, head_base, batch_base, dbg):
    q_block, head_idx, batch_idx, q_tok, kv_tok, ws_row, seqlen_q, seqlen_kv = _decode_initial(
        sched.bidx_init, sched.bidy_init, sched.bidz_init, cta_in_pair, meta_t, n_batch, n_qh, seqlen_q, seqlen_kv
    )
    is_valid_tile = cutlass.Int32(1)
    sched_state = PipelineState.start()
    smem_state = PipelineState.start()
    if cutlass.const_expr(_DBG_CLK):
        tile_no = cutlass.Int32(0)
        kv_total = cutlass.Int32(0)

    while is_valid_tile > cutlass.Int32(0):
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE)

        q_row_base = q_block * cutlass.Int32(CFG.TILE_M)
        # The workspace is CHUNK-LOCAL: head_base / batch_base offset every
        # full-tensor access but NOT this store.
        head_ws = head_idx
        # THD collapses the workspace's batch axis: [1, H_chunk, R, N], with the
        # sequence reached by the ROW offset below.  Passing the sequence index
        # here instead makes every store past sequence 0 out of bounds for the
        # descriptor -- and a TMA store that is OOB is DROPPED, silently, which
        # is the same clipping the output descriptors rely on working in their
        # favour.  Symptom: sequence 0 exact, every other sequence's gradients
        # untouched at their initial value.
        batch_ws = cutlass.Int32(0) if cutlass.const_expr(_THD) else batch_idx
        # THD: the workspace is BLOCKED over packed q tokens, so this CTA's
        # rows live at row_off[b] + q_row_base and the batch coord is 0.
        ws_row_base = ws_row + q_row_base
        # ... and this CTA's 128-row box may lie past the block entirely, which
        # is precisely why the block granularity is TILE_M: at TILE_M every box
        # is wholly inside its block or wholly outside, so an out-of-range box
        # is this boolean rather than a per-sequence clipped descriptor and an
        # acquire fence on every store.  Skipping only the STORE keeps the
        # barrier protocol intact -- the smem_full waits and smem_empty arrives
        # below still run, because the compute warps produced into sCast either
        # way.
        ws_in_block = (
            q_row_base < ((seqlen_q + cutlass.Int32(CFG.WS_BLOCK_ROWS - 1)) // cutlass.Int32(CFG.WS_BLOCK_ROWS)) * cutlass.Int32(CFG.WS_BLOCK_ROWS)
            if cutlass.const_expr(_THD)
            # A PYTHON bool, not a Boolean: the guard below is then a plain
            # Python `if` that folds at trace time, so the dense build emits no
            # branch at all and stays byte-identical.
            else True
        )

        kv_left, kv_unmasked_lo, kv_unmasked_hi, kv_right = _kv_tile_bounds(q_block, cta_in_pair, seqlen_q, seqlen_kv, n_kv)
        for kv_loop in cutlass.range(kv_left, kv_right, 1, unroll=1):
            # kv is the ABSOLUTE tile index, so this is the right workspace
            # column even once masks make kv_left > 0.  In ELEMENTS: the fp8
            # "byte == elem" coincidence does not hold at BPE = 2.
            kv_col = kv_loop * cutlass.Int32(CFG.TILE_N)
            # ONE store per kv tile, NOT one per chunk.  tma_store_tile walks
            # all S_TMA_ITERS subtiles itself (num_iters = tma_loads_per_tile,
            # coord advancing by i*granu_elems), so a per-chunk call stores the
            # whole tile twice: the second call re-lays subtile 0 over columns
            # [S_D_BLOCK, TILE_N) and pushes subtile 1 past the tile.
            for chunk in cutlass.range_constexpr(S_TMA_ITERS):
                _wait_c(bars.mb_smem_full[chunk], smem_state.phase, dbg, DBG_BAR_SMEM_FULL)
            if ws_in_block:
                if cutlass.const_expr(_DBG_CLK):
                    t_store = cute.arch.clock64()
                if is_sg0:
                    tma_store_tile(sCast[0], tma_s(kv_col, ws_row_base, head_ws, batch_ws))
                else:
                    tma_store_tile(sCast[0], tma_ds(kv_col, ws_row_base, head_ws, batch_ws))
                tma_store_commit()
                tma_store_wait(0)
                if cutlass.const_expr(_DBG_CLK):
                    _clk_add(dbg, DBG_CLK_SEG_STG_STORE, cute.arch.clock64() - t_store)
            # Plain THREAD arrives: all 32 lanes fire, which is what
            # init_count = ONE_WARP counts.
            for chunk in cutlass.range_constexpr(S_TMA_ITERS):
                bars.mb_smem_empty[chunk].arrive()
            smem_state = advance(smem_state, 1)
        if cutlass.const_expr(_DBG_CLK):
            kv_total = kv_total + (kv_right - kv_left)

        _wait_cp(sched.mb_scheduler.subview(sched_state.idx), sched_state.phase, dbg, DBG_BAR_SCHED)
        nxt_q, nxt_hb, nxt_v = read_clc_payload(sched, sched_state.idx * cutlass.Int32(8))
        q_block, head_idx, batch_idx, q_tok, kv_tok, ws_row, seqlen_q, seqlen_kv = _decode_payload(
            nxt_q, nxt_hb, cta_in_pair, meta_t, n_batch, n_qh, seqlen_q, seqlen_kv
        )
        is_valid_tile = nxt_v & cutlass.Int32(1)
        sched_state = advance(sched_state, CFG.SCHEDULER_STAGES)
        if cutlass.const_expr(_DBG_CLK):
            tile_no = tile_no + cutlass.Int32(1)
        nvvm.bar_warp_sync(cute.arch.FULL_MASK)
    if cutlass.const_expr(_DBG_CLK):
        _dbg_exit(dbg, tile_no, kv_total)


@cute.jit
def _compute_kv_iter(
    bars,
    sXfer_raw,
    sCast_raw,
    tmem_base_addr,
    tid_in_wg,
    q_row,
    is_lead_warp,
    is_sg0,
    leader_cta_id,
    cross_sg_peer,
    lse_q_log2e,
    scaled_do_dot_q,
    attn_scale_log2e,
    attn_scale_for_dS,
    seqlen_q,
    seqlen_kv,
    row_scale,
    kv_loop,
    acc_state,
    smem_state,
    xfer_empty_state,
    xfer_full_state,
    dbg,
    apply_mask: cutlass.Constexpr[bool],
):
    """One kv tile of the compute warp group: TMEM -> S (sg0) / dS (sg1) -> SMEM.

    ``apply_mask`` is a PYTHON constant, so this traces twice -- once without any
    mask code for the tiles strictly below the diagonal band, once with it for
    the diagonal tiles.  That is why it is a module-level function taking every
    value explicitly rather than a closure: the DSL rejects closure capture
    inside a staged loop (SCOPE_CLOSURE_CAPTURE), and a runtime ``if`` would not
    fold the mask away.

    Pipeline states go in and come back out; the caller rebinds them.
    """
    _wait_c(bars.mb_bmm_done[acc_state.idx], acc_state.phase, dbg, DBG_BAR_BMM_DONE)
    acc_col_base = cutlass.Int32(LAYOUT.ACC_PARITY0_OFF) + acc_state.idx * cutlass.Int32(LAYOUT.ACC_COLS)

    for chunk in cutlass.range_constexpr(S_TMA_ITERS):
        if cutlass.const_expr(_DBG_CLK):
            t_math = cute.arch.clock64()
        reg_acc = tmem_load_tile(tmem_base_addr + acc_col_base + cutlass.Int32(chunk * S_D_BLOCK), num_elems=S_D_BLOCK)
        # Commit the TMEM read BEFORE releasing the accumulator, or the
        # leader's next MMA overwrites it mid-flight.  Needed on BOTH
        # sub-group arms, masked or not.
        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
        if cutlass.const_expr(chunk == S_TMA_ITERS - 1):
            bars.mb_acc_empty[acc_state.idx].arrive(cta_group=CFG.CTA_MMA, leader_cta_id=leader_cta_id)

        # Subtile-major SMEM offsets: the whole of subtile 0 (all
        # TILE_M rows) precedes any of subtile 1, which is what TMA
        # walks with tma_subtile_stride_elems.
        cast_off = cutlass.Int32(chunk * S_SUBTILE_SLAB) + tid_in_wg * cutlass.Int32(S_D_BLOCK)
        xfer_off = cutlass.Int32(chunk * sXferHalfElems) + tid_in_wg * cutlass.Int32(S_D_BLOCK)

        if is_sg0:
            # S = exp2(attn_scale_log2e * S_acc - lse * log2e), fp32.
            s_post = cute.math.exp2(reg_acc.vec * attn_scale_log2e - lse_q_log2e, fastmath=True)

            # Mask AFTER exp2, to 0.0 -- not to -inf before it.  With
            # LSE supplied there is no running max to protect, and dS is
            # a PRODUCT with S, so zeroing S zeroes dS for free: one
            # application covers both workspaces and survives the role
            # split (sg1 receives the already-masked S).  `q_row` is this
            # CTA's own row; only the tile bound is cluster-wide.
            if cutlass.const_expr(apply_mask):
                s_post = apply_mask_chunk(
                    s_post,
                    q_row,
                    kv_loop * cutlass.Int32(CFG.TILE_N) + cutlass.Int32(chunk * S_D_BLOCK),
                    seqlen_kv,
                    CFG.WINDOW_LEFT,
                    CFG.MASK_FLAGS,
                    N=S_D_BLOCK,
                    bottom_right=1 if CFG.BOTTOM_RIGHT else 0,
                    causal_diag=(seqlen_kv - seqlen_q) if CFG.BOTTOM_RIGHT else None,
                    mask_value=0.0,
                    window_right=CFG.WINDOW_RIGHT,
                )
            # Rows past the real S_q: zero the whole row. Their LSE came from a
            # CLAMPED index and is meaningless, so the value must be discarded
            # rather than trusted. This is OUTSIDE the apply_mask branch on
            # purpose -- a padded q row is invalid on EVERY kv tile, including
            # the interior ones that carry no mask code.
            if cutlass.const_expr(_PADDED):
                s_post = s_post * row_scale

            # The fp32 ship, sg0 -> sg1.  sg1 reads it back through the same swizzle
            # at the same offset; the bulk ship below copies bytes and does not care.
            if cutlass.const_expr(_DBG_CLK):
                _clk_add(dbg, DBG_CLK_SEG_CMP_MATH, cute.arch.clock64() - t_math)
            _wait_c(bars.mb_s_xfer_empty[chunk], xfer_empty_state.phase, dbg, DBG_BAR_XFER_EMPTY)
            sXfer_raw.subview(xfer_off).data_ptr().store_swizzled(s_post, alignment=128, swizzle=S_XFER_SWIZZLE)

            # The workspace store staging.  Deferred wait: the exp2 above
            # overlaps the previous TMA-STG drain.
            _wait_c(bars.mb_smem_empty[chunk], smem_state.phase, dbg, DBG_BAR_SMEM_EMPTY)
            if cutlass.const_expr(_DBG_CLK):
                t_cast = cute.arch.clock64()
            sCast_raw.subview(cast_off).data_ptr().store_swizzled(s_post.to(WORKSPACE_DTYPE), alignment=64, swizzle=S_SMEM_SWIZZLE)
            nvvm.fence_proxy("async.shared", space="cta")
            bars.mb_smem_full[chunk].arrive()
            if cutlass.const_expr(_DBG_CLK):
                _clk_add(dbg, DBG_CLK_SEG_CMP_CAST, cute.arch.clock64() - t_cast)

            # The named barrier is KEPT -- the ship's operand is all
            # four warps' stores.  mapa BOTH the pointer and the mbar.
            _bar8_c(dbg)
            ship_pred = is_lead_warp & nvvm.elect_sync()
            local_src = sXfer_raw.subview(cutlass.Int32(chunk * sXferHalfElems))
            peer_dst = nvvm.mapa(local_src, cross_sg_peer, addrspace=7)
            peer_mbar = nvvm.mapa(bars.mb_s_xfer_full[chunk].smem_ptr, cross_sg_peer, addrspace=7)
            cp_async_bulk_shared_cluster_shared_cta(peer_dst, local_src, peer_mbar, sXferHalfBytes, pred=ship_pred)
        else:
            # Arm expect_tx from ONE lane of the LEAD warp: this is a
            # 4-warp group, so a bare elect_sync() would give one arrive
            # per warp -- 4 against init=1.
            bars.mb_s_xfer_full[chunk].arrive(n_bytes=sXferHalfBytes, pred=is_lead_warp & nvvm.elect_sync())
            if cutlass.const_expr(_DBG_CLK):
                _clk_add(dbg, DBG_CLK_SEG_CMP_MATH, cute.arch.clock64() - t_math)
            _wait_c(bars.mb_s_xfer_full[chunk], xfer_full_state.phase, dbg, DBG_BAR_XFER_FULL)

            # dS = (attn_scale_for_dS * dS_acc - do_dot*attn_scale) * S.
            # S is read at fp32 -- rounding it to the io dtype here is
            # exactly the accuracy the Rubin reference does not lose.
            # One 256 B swizzled read, the mirror of sg0's store.
            s_ship = sXfer_raw.subview(xfer_off).data_ptr().load_swizzled(S_XFER_SWIZZLE, alignment=128, count=S_D_BLOCK)
            ds_elems = tuple((reg_acc[_i] * attn_scale_for_dS - scaled_do_dot_q) * s_ship[_i] for _i in range(S_D_BLOCK))
            ds_post = cutlass.Vector.from_elements(ds_elems, cutlass.Float32)

            _wait_c(bars.mb_smem_empty[chunk], smem_state.phase, dbg, DBG_BAR_SMEM_EMPTY)
            if cutlass.const_expr(_DBG_CLK):
                t_cast = cute.arch.clock64()
            sCast_raw.subview(cast_off).data_ptr().store_swizzled(ds_post.to(WORKSPACE_DTYPE), alignment=64, swizzle=S_SMEM_SWIZZLE)
            nvvm.fence_proxy("async.shared", space="cta")
            bars.mb_smem_full[chunk].arrive()
            if cutlass.const_expr(_DBG_CLK):
                _clk_add(dbg, DBG_CLK_SEG_CMP_CAST, cute.arch.clock64() - t_cast)

            # Release the ship slot only once all four warps have read
            # S out of it, then one lane arrives on the peer.
            _bar8_c(dbg)
            if is_lead_warp:
                if nvvm.elect_sync():
                    bars.mb_s_xfer_empty[chunk].arrive_on_peer(cross_sg_peer)

    smem_state = advance(smem_state, 1)
    xfer_empty_state = advance(xfer_empty_state, 1)
    xfer_full_state = advance(xfer_full_state, 1)
    acc_state = advance(acc_state, CFG.STAGES_ACC)
    return acc_state, smem_state, xfer_empty_state, xfer_full_state


@cute.jit
def _compute_warp_group(
    bars,
    sched,
    sXfer_raw,
    sCast_raw,
    tmem_ptr_i32,
    lse_tensor,
    do_dot_tensor,
    meta_t,
    n_batch,
    n_qh,
    cta_in_pair,
    is_sg0,
    leader_cta_id,
    cross_sg_peer,
    cta_id_x,
    n_kv,
    seqlen_q,
    seqlen_kv,
    attn_scale_in,
    attn_scale_log2e,
    attn_scale_for_dS,
    head_base,
    batch_base,
    dbg,
    thd_origins=None,
    stats_origin_row: cutlass.Constexpr = -1,
):
    """sg0: S = exp2(scale*S_acc - lse), store bf16 S, ship fp32 S to sg1.
    sg1: dS = (scale*dS_acc - do_dot) * S_recv, store bf16 dS.

    One lane == one q-row (tid_in_wg 0..127 is both the row and the TMEM lane).
    The TILE_N columns are walked in S_TMA_ITERS chunks of S_D_BLOCK, and that
    chunk is simultaneously one shipped fp32 half, one stored TMA subtile and
    one 128 B swizzle atom per row -- the alignment the config asserts.
    """
    # Must precede the TMEM base read: pairs with the MMA warp's
    # barrier_cta_arrive right after tmem_alloc.  Without it the base load
    # races the alloc on a cold cache.
    nvvm.barrier_cta_sync(barrier_id=1, thread_count=32 * (CFG.SOFTMAX_WG_WARPS + 1))
    tmem_base_addr = tmem_ptr_i32.load()

    tid_in_wg = cute.arch.thread_idx()[0]
    is_lead_warp = (tid_in_wg // cutlass.Int32(32)) == cutlass.Int32(0)

    q_block, head_idx, batch_idx, q_tok, kv_tok, ws_row, seqlen_q, seqlen_kv = _decode_initial(
        sched.bidx_init, sched.bidy_init, sched.bidz_init, cta_in_pair, meta_t, n_batch, n_qh, seqlen_q, seqlen_kv
    )
    is_valid_tile = cutlass.Int32(1)
    sched_state = PipelineState.start()
    acc_state = PipelineState.start()
    smem_state = PipelineState.start(phase=1)
    # Two states, not one: sg0 consumes mb_s_xfer_EMPTY (pre-armed, nothing has
    # freed a slot yet) while sg1 consumes mb_s_xfer_FULL (a real producer
    # arrive).  Sharing one state makes sg1's first wait fall through before the
    # data lands -- silent garbage, not a hang.
    xfer_empty_state = PipelineState.start(phase=1)
    xfer_full_state = PipelineState.start()
    if cutlass.const_expr(_DBG_CLK):
        tile_no = cutlass.Int32(0)

    while is_valid_tile > cutlass.Int32(0):
        read_tile_id_arrive(sched.mb_read_tile_id.subview(sched_state.idx), CGA_SIZE)

        q_row = q_block * cutlass.Int32(CFG.TILE_M) + tid_in_wg
        head_g = head_idx + head_base
        batch_g = batch_idx + batch_base

        # Padding, q side. Two separate problems:
        #  * lse / do_dot are [B, H, S_q] at the REAL length, so a lane whose row
        #    sits past it would read OUT OF BOUNDS -- clamp the INDEX;
        #  * that lane's S must come out 0, so carry a 0/1 factor rather than
        #    trusting the clamped row's value. sg1 needs nothing: its dS is a
        #    product with the S it receives, so the zero propagates.
        if cutlass.const_expr(_PADDED):
            # Clamped from BELOW as well as above.  A THD dead unit -- one the
            # occupancy-sized grid hands out past the live total -- decodes
            # batch == n_batch and therefore a NEGATIVE length, so clamping only
            # from above gives a negative row and an illegal LSE/delta read.
            # row_scale zeroes the lane's contribution either way; this just
            # keeps the address legal.
            q_row_safe = cute.math.max(cutlass.Int32(0), cute.math.min(q_row, seqlen_q - cutlass.Int32(1)))
            row_scale = cutlass.Float32(arith.select((q_row < seqlen_q).ir_value(), cutlass.Float32(1.0).ir_value(), cutlass.Float32(0.0).ir_value()))
        else:
            # Dense rows past S_q are never consumed, but the tail tile still loads their scalars: lse is the caller's
            # [B, H, S_q] tensor, so keep the address inside it.
            q_row_safe = cute.math.max(cutlass.Int32(0), cute.math.min(q_row, seqlen_q - cutlass.Int32(1)))
            row_scale = cutlass.Float32(1.0)

        # Per-q-row scalars, hoisted once per tile.  Both arrive RAW: the host
        # folds no log2e into the LSE and no attn_scale into the dot.
        #
        # THD reads them PACKED at cu_q[b] + row.  Stats is the caller's, so
        # both packings the forward can emit are served, selected on the fake
        # tensor's STATIC RANK -- token-major (T, H) or head-major (1, QH, T).
        # do_dot is ours and stays head-major.
        if cutlass.const_expr(_THD):
            _row_pk = q_tok + q_row_safe
            # Stats is the caller's: under independent origins its rows start at the Stats port's own token origin.
            # do_dot is the chain's compact scratch and stays at the packed prefix.
            if cutlass.const_expr(thd_origins is not None):
                # Dead initial units have no scalar row. Clamping their batch to the last sequence is unsafe:
                # an empty final sequence may place its Stats origin exactly at the allocation's end.
                # Predicate the reads, keeping every role in the existing barrier protocol.
                lse_q_log2e = cutlass.Float32(0.0)
                scaled_do_dot_q = cutlass.Float32(0.0)
                if batch_idx < n_batch and seqlen_q > cutlass.Int32(0):
                    _row_lse = cutlass.Int32(thd_port_origin(thd_origins, stats_origin_row, batch_idx, q_tok)) + q_row_safe
                    if cutlass.const_expr(len(lse_tensor.shape) == 2):
                        lse_q_log2e = lse_tensor[_row_lse, head_g] * cutlass.Float32(LOG2E)
                    else:
                        lse_q_log2e = lse_tensor[cutlass.Int32(0), head_g, _row_lse] * cutlass.Float32(LOG2E)
                    scaled_do_dot_q = do_dot_tensor[cutlass.Int32(0), head_g, _row_pk] * attn_scale_in
            else:
                if cutlass.const_expr(len(lse_tensor.shape) == 2):
                    lse_q_log2e = lse_tensor[_row_pk, head_g] * cutlass.Float32(LOG2E)
                else:
                    lse_q_log2e = lse_tensor[cutlass.Int32(0), head_g, _row_pk] * cutlass.Float32(LOG2E)
                scaled_do_dot_q = do_dot_tensor[cutlass.Int32(0), head_g, _row_pk] * attn_scale_in
        else:
            lse_q_log2e = lse_tensor[batch_g, head_g, q_row_safe] * cutlass.Float32(LOG2E)
            scaled_do_dot_q = do_dot_tensor[batch_g, head_g, q_row_safe] * attn_scale_in
        if cutlass.const_expr(_PADDED):
            # A padded lane reads the clamped row's LSE, so exp2(score - LSE) can overflow to inf and inf * row_scale(0) is NaN,
            # which reaches dK/dV through the gradient GEMMs. An infinite LSE gives the lane exactly S = 0.
            lse_q_log2e = cutlass.Float32(arith.select((q_row < seqlen_q).ir_value(), lse_q_log2e.ir_value(), cutlass.Float32(float("inf")).ir_value()))

        kv_left, kv_unmasked_lo, kv_unmasked_hi, kv_right = _kv_tile_bounds(q_block, cta_in_pair, seqlen_q, seqlen_kv, n_kv)

        def _run(lo, hi, apply_mask, acc_state, smem_state, xfer_empty_state, xfer_full_state):
            for _kv_loop in cutlass.range(lo, hi, 1, unroll=1):
                acc_state, smem_state, xfer_empty_state, xfer_full_state = _compute_kv_iter(
                    bars,
                    sXfer_raw,
                    sCast_raw,
                    tmem_base_addr,
                    tid_in_wg,
                    q_row,
                    is_lead_warp,
                    is_sg0,
                    leader_cta_id,
                    cross_sg_peer,
                    lse_q_log2e,
                    scaled_do_dot_q,
                    attn_scale_log2e,
                    attn_scale_for_dS,
                    seqlen_q,
                    seqlen_kv,
                    row_scale,
                    _kv_loop,
                    acc_state,
                    smem_state,
                    xfer_empty_state,
                    xfer_full_state,
                    dbg,
                    apply_mask=apply_mask,
                )
            return acc_state, smem_state, xfer_empty_state, xfer_full_state

        # THREE ranges, in kv order: the band's LOW edge, the interior, the HIGH
        # edge.  Only the interior is provably free of masked cells.  Dropping
        # the low edge is a real bug under SWA -- there `unmasked_lo > left` and
        # those tiles carry the band's left boundary.  Under causal-only
        # `unmasked_lo == left`, so the low range is empty and a two-range split
        # looked correct until SWA was switched on.
        #
        # `apply_mask` is a Python constant, so each range traces separately and
        # the interior contains no mask code at all.
        if cutlass.const_expr(_MASKED):
            acc_state, smem_state, xfer_empty_state, xfer_full_state = _run(
                kv_left, kv_unmasked_lo, True, acc_state, smem_state, xfer_empty_state, xfer_full_state
            )
        acc_state, smem_state, xfer_empty_state, xfer_full_state = _run(
            kv_unmasked_lo, kv_unmasked_hi, False, acc_state, smem_state, xfer_empty_state, xfer_full_state
        )
        if cutlass.const_expr(_MASKED):
            acc_state, smem_state, xfer_empty_state, xfer_full_state = _run(
                kv_unmasked_hi, kv_right, True, acc_state, smem_state, xfer_empty_state, xfer_full_state
            )

        _wait_cp(sched.mb_scheduler.subview(sched_state.idx), sched_state.phase, dbg, DBG_BAR_SCHED)
        nxt_q, nxt_hb, nxt_v = read_clc_payload(sched, sched_state.idx * cutlass.Int32(8))
        nxt_q = cute.arch.make_warp_uniform(nxt_q)
        nxt_hb = cute.arch.make_warp_uniform(nxt_hb)
        nxt_v = cute.arch.make_warp_uniform(nxt_v)
        q_block, head_idx, batch_idx, q_tok, kv_tok, ws_row, seqlen_q, seqlen_kv = _decode_payload(
            nxt_q, nxt_hb, cta_in_pair, meta_t, n_batch, n_qh, seqlen_q, seqlen_kv
        )
        is_valid_tile = nxt_v & cutlass.Int32(1)
        sched_state = advance(sched_state, CFG.SCHEDULER_STAGES)
        if cutlass.const_expr(_DBG_CLK):
            tile_no = tile_no + cutlass.Int32(1)
        nvvm.bar_warp_sync(cute.arch.FULL_MASK)

    # --- sg0 owns the cross-sub-group drain ------------------------------
    # mb_s_xfer_empty is an ASYNC cross-CTA arrive from sg1.  If sg0 exits
    # before sg1's last arrive lands, that write hits a dead peer ->
    # CUDA_EXCEPTION_17: an intermittent launch failure that PASSES validation
    # whenever it does not crash, because it is a teardown race and not a math
    # bug.  The cross-sub-group ring is the one most easily missed.
    if cutlass.const_expr(CFG.CTA_MMA > 1):
        if is_sg0:
            for _chunk in cutlass.range_constexpr(CFG.XFER_HALVES):
                _wait_c(bars.mb_s_xfer_empty[_chunk], xfer_empty_state.phase, dbg, DBG_BAR_XFER_EMPTY)
            xfer_empty_state = advance(xfer_empty_state, 1)

    # Releases this CTA's MMA warp to dealloc TMEM.  ^1 is the PAIR partner,
    # not cross_sg_peer.
    if is_lead_warp:
        if nvvm.elect_sync():
            bars.mb_tmem_dealloc.arrive_on_peer(cta_id_x ^ cutlass.Int32(1))
    if cutlass.const_expr(_DBG_CLK):
        _dbg_exit(dbg, tile_no, cutlass.Int32(0))


# ---------------------------------------------------------------------------
# Kernel entry: cluster identity, allocation, barrier init, warp dispatch.
# ---------------------------------------------------------------------------


@cute.kernel
def _kernel(
    tma_q_desc: cutlass.GridConstant[tmap.TensorMap],
    tma_k_desc: cutlass.GridConstant[tmap.TensorMap],
    tma_v_desc: cutlass.GridConstant[tmap.TensorMap],
    tma_do_desc: cutlass.GridConstant[tmap.TensorMap],
    tma_s_desc: cutlass.GridConstant[tmap.TensorMap],
    tma_ds_desc: cutlass.GridConstant[tmap.TensorMap],
    # Plain per-lane GMEM reads, one q-row per lane -- NOT TMA, and therefore
    # carrying no barriers at all.  sg0 reads lse, sg1 reads do_dot.  Both
    # arrive RAW: this kernel applies * log2e and * attn_scale_in itself.
    lse_tensor: cute.Tensor,
    do_dot_tensor: cute.Tensor,
    # Dense: unused (a 1-element dummy).  THD: the metadata buffer the setup
    # launch wrote -- [seq_kv_lens | cu_q | cu_k | remap | live | ctr | row_off]
    # -- reusing this ABI slot rather than threading a new tensor through every
    # warp group, exactly as the forward overloads it.
    seq_kv_lens_tensor: cute.Tensor,
    # Dense: a 1-element dummy.  THD: the setup launch's descriptor array, from
    # which stage 2 uses the four packed-total-clamped input descriptors.
    desc_words: cute.Tensor,
    seqlen_q: cutlass.Int32,
    seqlen_kv: cutlass.Int32,
    gqa_ratio: cutlass.Int32,
    n_kv: cutlass.Int32,
    n_qh: cutlass.Int32,
    n_batch: cutlass.Int32,
    attn_scale_in: cutlass.Float32,
    attn_scale_log2e: cutlass.Float32,
    attn_scale_for_dS: cutlass.Float32,
    # Host-loop coordinates.  These offset every FULL-TENSOR access (Q/K/V/dO/
    # lse/do_dot); the chunk-local S/dS workspace stays at origin.
    head_base: cutlass.Int32,
    batch_base: cutlass.Int32,
    # THD independent physical origins (None = the compact packed contract, whose body is unchanged): the Int64 [9, B]
    # token origins the chain's setup launch materialized, and the Stats port's row in it (-1 = Stats is compact).
    thd_origins,
    stats_origin_row: cutlass.Constexpr,
) -> None:
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    tidx, _, _ = cute.arch.thread_idx()

    bidx = cute.arch.block_idx()[0]
    bidy = cute.arch.block_idx()[1]
    bidz = cute.arch.block_idx()[2]

    # --- cluster identity ------------------------------------------------
    # Five const_expr ternaries, not if/else blocks: a local assigned in only
    # one arm is not reliably visible afterwards (frost-gotchas.md).
    cta_id_x = cute.arch.block_idx_in_cluster() if cutlass.const_expr(CFG.CTA_MMA == 2) else cutlass.Int32(0)
    cta_in_pair = cta_id_x & 1
    leader_cta_id = cta_id_x & ~1
    mcast_mask = cutlass.Int32(3) << leader_cta_id  # 0x3 on sg0, 0xC on sg1
    tma_mcast_mask = cutlass.Int16(1) << cta_id_x  # SELF-ONLY; bytes still route to the leader
    is_leader = cta_in_pair == 0
    sg_id = cta_id_x // CFG.CTA_MMA
    is_sg0 = sg_id == 0
    cross_sg_peer = cta_id_x ^ CFG.CTA_MMA  # 0<->2, 1<->3, mirrored lane-to-lane
    is_cga_first_cta = cta_id_x == 0

    # --- SMEM ------------------------------------------------------------
    # One max-union alias slab: Q|K-ring on sg0, dO|V-ring on sg1.  Both
    # sub-groups allocate the SAME shape -- the role split is symmetric, so
    # there is one allocation block, not two.
    sAliased_raw = cutlass.Array(STORAGE_DTYPE, _ALIAS_ELEMS, alignment=1024, space=cutlass.AddressSpace.smem)
    sOperand_raw = sAliased_raw  # Q on sg0, dO on sg1 (dead after the UTCCP)
    sRing_raw = sAliased_raw  # K on sg0, V on sg1
    # fp32 S ship staging.  Separate from the cast buffer so this slot is
    # released on cast completion rather than on tma_store_wait.
    sXfer_raw = cutlass.Array(cutlass.Float32, sXferElems, alignment=128, space=cutlass.AddressSpace.smem)
    # io-dtype staging for the workspace store: S on sg0, dS on sg1.
    sCast_raw = cutlass.Array(WORKSPACE_DTYPE, castElems, alignment=128, space=cutlass.AddressSpace.smem)

    # --- attribution context (folds to a Python 0 when the lever is off); declared AFTER the slabs so no tcgen05
    # descriptor root moves under a debug build (2 KiB of SMEM accumulators, 32 x Int64 per warp) ----
    if cutlass.const_expr(_DBG_CLK):
        _nx, _ny, _nz = cute.arch.grid_dim()
        _lin_block = bidx + _nx * (bidy + _ny * bidz)
        _dbg_ptr = cute.make_ptr(cutlass.Int64, _DBG_DUMP_ADDR, cute.AddressSpace.gmem, assumed_align=64)
        _dbg_t = cute.make_tensor(_dbg_ptr, cute.make_layout((DBG_CLK_MAX_WORDS,), stride=(1,)))
        sClk = cutlass.Array(cutlass.Int64, CFG.TOTAL_WARPS * DBG_CLK_WORDS, alignment=8, space=cutlass.AddressSpace.smem)
        dbg = Dbg(
            arr=cutlass.make_array_view(_dbg_t),
            slot=(_lin_block * cutlass.Int32(CFG.TOTAL_WARPS) + warp_idx) * cutlass.Int32(DBG_CLK_WORDS),
            clk=sClk,
            cslot=warp_idx * cutlass.Int32(DBG_CLK_WORDS),
        )
        # Each warp zeroes ITS slice (no cross-warp sync needed) and stamps the body start into slot 0.
        if nvvm.elect_sync():
            for _w in cutlass.range_constexpr(DBG_CLK_WORDS):
                sClk[dbg.cslot + cutlass.Int32(_w)] = cutlass.Int64(0)
            sClk[dbg.cslot] = cute.arch.clock64()
            sClk[dbg.cslot + cutlass.Int32(DBG_CLK_BODY_NS)] = cute.arch.globaltimer()
    else:
        dbg = 0

    sOperand = SmemTile(
        base=sOperand_raw,
        elems_per_stage=qBufferElems,
        stages=1,
        leading_byte_offset=LEADING_BYTE_OFFSET_QK,
        stride_byte_offset=STRIDE_BYTE_OFFSET_QK,
        layout=SMEM_LAYOUT_QK,
        tma_loads_per_tile=TMA_QK_ITERS,
        tma_granu_elems=TMA_QK_GRANU_ELEMS,
        tma_subtile_stride_elems=CFG.TILE_M * TMA_QK_GRANU_ELEMS,
    )
    sRing = SmemTile(
        base=sRing_raw,
        elems_per_stage=kBufferElems,
        stages=CFG.STAGES_KV,
        leading_byte_offset=LEADING_BYTE_OFFSET_QK,
        stride_byte_offset=STRIDE_BYTE_OFFSET_QK,
        layout=SMEM_LAYOUT_QK,
        tma_loads_per_tile=TMA_QK_ITERS,
        tma_granu_elems=TMA_QK_GRANU_ELEMS,
        tma_subtile_stride_elems=(CFG.TILE_N // CFG.CTA_MMA) * TMA_QK_GRANU_ELEMS,
    )
    sCast = SmemTile(
        base=sCast_raw,
        elems_per_stage=castElems,
        stages=1,
        leading_byte_offset=0,
        stride_byte_offset=_CORE_MATRIX_ROWS * CFG.S_SWZ_BYTES,
        layout=SMEM_LAYOUT_S,
        tma_loads_per_tile=S_TMA_ITERS,
        tma_granu_elems=S_D_BLOCK,
        tma_subtile_stride_elems=S_SUBTILE_SLAB,
    )

    tma_q = GmemTileTma(tma_q_desc)
    tma_k = GmemTileTma(tma_k_desc)
    tma_v = GmemTileTma(tma_v_desc)
    tma_do = GmemTileTma(tma_do_desc)
    tma_s = GmemTileTma(tma_s_desc)
    tma_ds = GmemTileTma(tma_ds_desc)

    tmem_ptr_i32 = cutlass.Array(cutlass.Int32, 1, alignment=16, space=cutlass.AddressSpace.smem)
    sched = Sched(
        mb_scheduler=cutlass.Array(cutlass.Int64, CFG.SCHEDULER_STAGES, alignment=16, space=cutlass.AddressSpace.smem),
        mb_read_tile_id=cutlass.Array(cutlass.Int64, CFG.SCHEDULER_STAGES, alignment=16, space=cutlass.AddressSpace.smem),
        tile_id_smem=cutlass.Array(cutlass.Int32, CFG.SCHEDULER_STAGES * 8, alignment=16, space=cutlass.AddressSpace.smem),
        bidx_init=bidx,
        bidy_init=bidy,
        bidz_init=bidz,
    )
    bars = _make_bwd_d512_sm100_bars(CFG)

    # --- barrier init: init -> fence -> CTA sync -> cga sync -> arrives
    if warp_idx == 0:
        # ONE lane initialises.  `mbarrier.init` from all 32 lanes of the warp
        # is 32 concurrent inits of the same mbarrier object -- PTX leaves that
        # undefined, and the shipped forward (prefill_d512_f16_sm100.py:475)
        # elect-gates the whole block for exactly this reason.
        #
        # MBarrier.init() initialises exactly ONE stage (base_ptr at
        # stage_idx=0) -- it is not a whole-ring init.  Every stage of every
        # multi-stage ring must be initialised explicitly, or stages 1.. sit on
        # uninitialised SMEM and the first wait on them faults the launch.
        if nvvm.elect_sync():
            for _f in bars:
                for _i in cutlass.range_constexpr(_f.stages):
                    _f[_i].init()
            for _i in cutlass.range_constexpr(CFG.SCHEDULER_STAGES):
                nvvm.mbarrier_init(sched.mb_scheduler.subview(_i), CFG.ONE_LANE)
                nvvm.mbarrier_init(sched.mb_read_tile_id.subview(_i), CFG.READ_TILE_ARRIVERS)
    nvvm.fence_mbarrier_init()
    nvvm.barrier_cta_sync()
    # Required before ANY cross-CTA arrive: skipping it lets one land on
    # uninitialized SMEM under in-flight pressure.
    if cutlass.const_expr(CGA_SIZE > 1):
        cga_arrive()
        cga_wait()

    # --- warp dispatch ---------------------------------------------------
    if warp_idx < CFG.SOFTMAX_WG_WARPS:
        nvvm.setmaxregister(CFG.SOFTMAX_REGS, nvvm.SetMaxRegisterAction.INCREASE)
        _compute_warp_group(
            bars,
            sched,
            sXfer_raw,
            sCast_raw,
            tmem_ptr_i32,
            lse_tensor,
            do_dot_tensor,
            seq_kv_lens_tensor,
            n_batch,
            n_qh,
            cta_in_pair,
            is_sg0,
            leader_cta_id,
            cross_sg_peer,
            cta_id_x,
            n_kv,
            seqlen_q,
            seqlen_kv,
            attn_scale_in,
            attn_scale_log2e,
            attn_scale_for_dS,
            head_base,
            batch_base,
            dbg,
            thd_origins,
            stats_origin_row,
        )
    elif warp_idx == CFG.MMA_WARP_ID:
        nvvm.setmaxregister(CFG.OTHER_REGS, nvvm.SetMaxRegisterAction.DECREASE)
        if is_leader:
            _mma_warp_leader(
                bars, sched, sOperand, sRing, tmem_ptr_i32, seq_kv_lens_tensor, n_batch, n_qh, cta_in_pair, is_sg0, mcast_mask, n_kv, seqlen_q, seqlen_kv, dbg
            )
        else:
            _mma_warp_non_leader(bars, sched, tmem_ptr_i32, seq_kv_lens_tensor, n_batch, n_qh, cta_in_pair, seqlen_q, seqlen_kv, dbg)
    elif warp_idx == CFG.TMALDG_WARP_ID:
        nvvm.setmaxregister(CFG.OTHER_REGS, nvvm.SetMaxRegisterAction.DECREASE)
        _tmaldg_warp_group(
            bars,
            sched,
            sOperand,
            sRing,
            tma_q,
            tma_k,
            tma_v,
            tma_do,
            seq_kv_lens_tensor,
            desc_words,
            n_batch,
            n_qh,
            cta_in_pair,
            is_leader,
            is_sg0,
            tma_mcast_mask,
            n_kv,
            seqlen_q,
            seqlen_kv,
            gqa_ratio,
            head_base,
            batch_base,
            dbg,
            thd_origins is not None,
        )
    elif warp_idx == CFG.TMASTG_WARP_ID:
        nvvm.setmaxregister(CFG.OTHER_REGS, nvvm.SetMaxRegisterAction.DECREASE)
        _tmastg_warp_group(
            bars, sched, sCast, tma_s, tma_ds, seq_kv_lens_tensor, n_batch, n_qh, cta_in_pair, is_sg0, n_kv, seqlen_q, seqlen_kv, head_base, batch_base, dbg
        )
    else:
        nvvm.setmaxregister(CFG.OTHER_REGS, nvvm.SetMaxRegisterAction.DECREASE)
        if cutlass.const_expr(_THD):
            # THD claims units against a DEVICE-computed live bound instead of
            # letting CLC hand out the grid: the grid is occupancy-sized, so a
            # CLC work list would have to BE the plan-time envelope and every
            # dead cluster in it would still run a tile.  The mbarrier protocol
            # is identical to the CLC arm's -- same mb_read_tile_id wait, same
            # 16-byte expect_tx on mb_scheduler, same payload words -- so
            # READ_TILE_ARRIVERS is unchanged by the swap.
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


# ---------------------------------------------------------------------------
# Host wrapper + per-shape compile cache
# ---------------------------------------------------------------------------


def _tma_swz(byte_w: int):
    return tmap.TensorMapSwizzle.s128b if byte_w == 128 else tmap.TensorMapSwizzle.s64b if byte_w == 64 else tmap.TensorMapSwizzle.s32b


@cute.kernel
def _clamp_thd_input_descs_kernel(
    base_q_desc: cutlass.GridConstant[tmap.TensorMap],
    base_do_desc: cutlass.GridConstant[tmap.TensorMap],
    base_k_desc: cutlass.GridConstant[tmap.TensorMap],
    base_v_desc: cutlass.GridConstant[tmap.TensorMap],
    desc_words: cute.Tensor,
    meta_t: cute.Tensor,
    n_batch: cutlass.Int32,
    n_clusters: cutlass.Int32,
) -> None:
    """Copy this kernel's four input descriptors, clamped to the PACKED TOTALS,
    and re-seed the persistent scheduler's claim counter for THIS launch.

    A THD caller binds Q/K/V/dO at buffer CAPACITY -- under continuous batching
    the buffers are sized for the maximum and the current packing fills part of
    them -- so the last sequence's tile tail steps into bytes that may never
    have been written.  Masked score columns are NaN-safe here (the mask is a
    select), but the MMA is not, and a declared ``max_total_seq_len`` does not
    help: it is a MAXIMUM, while the row that must become zero is the CURRENT
    packed total ``cu_q[B]`` -- a device value.  Hence the clamp, on device,
    from the metadata the setup launch published.

    The claim counter (``meta[4B+3]``, ``tile_dsl.thd.THD_CTR_OFF``) is seeded
    once per execute by the setup launch, but the chain launches this kernel
    once per HEAD CHUNK over the same metadata, and a launch leaves the counter
    at ``live + n_clusters``: the next launch would find every claim past the
    live bound and compute only the units its clusters were pre-assigned by
    blockIdx -- stage 3 then reads the previous chunk's S/dS for the rest.
    Re-seeding here, on the stream right before the main launch, costs no extra
    launch (Rule 2) and is published by the same kernel boundary.

    One elected thread; the release fence publishes all four descriptors to the
    TMA proxy, and the kernel boundary orders them (and the counter) before the
    main launch reads them.
    """
    tidx, _, _ = cute.arch.thread_idx()
    # Nested rather than `elect_sync() and tidx < 32`: Python's `and` forces a
    # bool conversion of a staged value, which the DSL rejects.
    if tidx < cutlass.Int32(32):
        if nvvm.elect_sync():
            _clamp_thd_input_descs(base_q_desc, base_do_desc, base_k_desc, base_v_desc, desc_words, meta_t, n_batch, n_clusters)


_clamp_thd_input_descs_kernel.set_name_prefix("cudnn", remove_cutlass_symbol=True)


@cute.jit
def _clamp_thd_input_descs(base_q_desc, base_do_desc, base_k_desc, base_v_desc, desc_words, meta_t, n_batch, n_clusters):
    """Body of the clamp; the caller elects."""
    meta = cutlass.make_array_view(meta_t)
    t_q = cutlass.Int32(meta[cutlass.Int32(2) * n_batch])  # cu_q[B]
    t_kv = cutlass.Int32(meta[cutlass.Int32(3) * n_batch + cutlass.Int32(1)])  # cu_k[B]
    emit_clamped_desc(base_q_desc, desc_words, cutlass.Int32(Q_SLOT), t_q, seq_ord=_THD_SEQ_ORD)
    emit_clamped_desc(base_do_desc, desc_words, cutlass.Int32(DO_SLOT), t_q, seq_ord=_THD_SEQ_ORD)
    emit_clamped_desc(base_k_desc, desc_words, cutlass.Int32(K_SLOT), t_kv, seq_ord=_THD_SEQ_ORD)
    emit_clamped_desc(base_v_desc, desc_words, cutlass.Int32(V_SLOT), t_kv, seq_ord=_THD_SEQ_ORD)
    # Claim counter := n_clusters (THD_CTR_OFF = 4B+3): cluster c takes unit c
    # from its blockIdx, then claims from here -- the seed write_thd_live_and_ctr
    # makes once, redone for every launch of the head-chunk loop.
    meta[cutlass.Int32(4) * n_batch + cutlass.Int32(3)] = n_clusters
    nvvm.fence_proxy_release(
        nvvm.MemScope.GPU,
        from_proxy=nvvm.Proxy.GENERIC,
        to_proxy=nvvm.Proxy.TENSORMAP,
    )


@cute.kernel
def _seq_thd_input_descs_kernel(
    base_q_desc: cutlass.GridConstant[tmap.TensorMap],
    base_do_desc: cutlass.GridConstant[tmap.TensorMap],
    base_k_desc: cutlass.GridConstant[tmap.TensorMap],
    base_v_desc: cutlass.GridConstant[tmap.TensorMap],
    desc_words: cute.Tensor,
    meta_t: cute.Tensor,
    n_batch: cutlass.Int32,
    n_clusters: cutlass.Int32,
    q_tensor: cute.Tensor,
    do_tensor: cute.Tensor,
    k_tensor: cute.Tensor,
    v_tensor: cute.Tensor,
    thd_origins: cute.Tensor,
    thd_origin_rows: cutlass.Constexpr,
) -> None:
    """The independent-origins sibling of :func:`_clamp_thd_input_descs_kernel`: ``4 * B`` sequence-local input maps
    (slot ``port * B + batch``, ports in ``Q_SLOT .. V_SLOT`` order) instead of four maps clamped to the packed totals.

    Each map is based at its port's own token origin for that sequence (``thd_origin_rows`` in the shared port order
    q, k, v, o, do, ...; a port bound without offsets keeps its compact prefix) and its sequence extent is the sequence's
    length, so a tile tail is TMA-clipped to exact zeros and never reads a storage gap or the next sequence.  The
    claim counter is re-seeded here for the same reason as in the compact kernel.  One elected thread per warp writes a
    disjoint batch range; the release fence and the kernel boundary publish the maps to the main launch.
    """
    tidx, _, _ = cute.arch.thread_idx()
    nthreads, _, _ = cute.arch.block_dim()
    warp = cutlass.Int32(tidx) // cutlass.Int32(32)
    step = cutlass.Int32(nthreads) // cutlass.Int32(32)
    if nvvm.elect_sync():
        meta = cutlass.make_array_view(meta_t)
        cu_q0 = n_batch
        cu_k0 = cutlass.Int32(2) * n_batch + cutlass.Int32(1)
        emit_seq_descs(
            base_q_desc, desc_words, meta, cu_q0, q_tensor, n_batch, cutlass.Int64(q_tensor.stride[1]), seq_ord=_THD_SEQ_ORD,
            slot_base=cutlass.Int32(Q_SLOT) * n_batch, first_batch=warp, batch_step=step, origins=thd_origins, origin_row=thd_origin_rows[0],
        )  # fmt: skip
        emit_seq_descs(
            base_do_desc, desc_words, meta, cu_q0, do_tensor, n_batch, cutlass.Int64(do_tensor.stride[1]), seq_ord=_THD_SEQ_ORD,
            slot_base=cutlass.Int32(DO_SLOT) * n_batch, first_batch=warp, batch_step=step, origins=thd_origins, origin_row=thd_origin_rows[4],
        )  # fmt: skip
        emit_seq_descs(
            base_k_desc, desc_words, meta, cu_k0, k_tensor, n_batch, cutlass.Int64(k_tensor.stride[1]), seq_ord=_THD_SEQ_ORD,
            slot_base=cutlass.Int32(K_SLOT) * n_batch, first_batch=warp, batch_step=step, origins=thd_origins, origin_row=thd_origin_rows[1],
        )  # fmt: skip
        emit_seq_descs(
            base_v_desc, desc_words, meta, cu_k0, v_tensor, n_batch, cutlass.Int64(v_tensor.stride[1]), seq_ord=_THD_SEQ_ORD,
            slot_base=cutlass.Int32(V_SLOT) * n_batch, first_batch=warp, batch_step=step, origins=thd_origins, origin_row=thd_origin_rows[2],
        )  # fmt: skip
        if warp == cutlass.Int32(0):
            meta[cutlass.Int32(4) * n_batch + cutlass.Int32(3)] = n_clusters
        nvvm.fence_proxy_release(
            nvvm.MemScope.GPU,
            from_proxy=nvvm.Proxy.GENERIC,
            to_proxy=nvvm.Proxy.TENSORMAP,
        )


_seq_thd_input_descs_kernel.set_name_prefix("cudnn", remove_cutlass_symbol=True)


@cute.jit
def _host(
    q_tensor: cute.Tensor,
    k_tensor: cute.Tensor,
    v_tensor: cute.Tensor,
    do_tensor: cute.Tensor,
    s_tensor: cute.Tensor,
    ds_tensor: cute.Tensor,
    lse_tensor: cute.Tensor,
    do_dot_tensor: cute.Tensor,
    seq_kv_lens_tensor: cute.Tensor,
    desc_words: cute.Tensor,
    # (B, QH, S_q_pad, S_kv_pad, QH_chunk, QH_kv, S_q, S_kv, N_THD_UNITS).
    # The last is the persistent grid's cluster count and is 0 on the dense
    # path, whose grid is the work list itself.
    problem_size: Tuple[int, int, int, int, int, int, int, int, int],
    attn_scale_in: cutlass.Float32,
    attn_scale_log2e: cutlass.Float32,
    attn_scale_for_dS: cutlass.Float32,
    head_base: cutlass.Int32,
    batch_base: cutlass.Int32,
    stream: _cuda_driver.CUstream = None,
) -> None:
    """Preserve the compact exported runtime frame."""
    _host_chain(
        q_tensor, k_tensor, v_tensor, do_tensor, s_tensor, ds_tensor, lse_tensor, do_dot_tensor, seq_kv_lens_tensor, desc_words,
        problem_size, attn_scale_in, attn_scale_log2e, attn_scale_for_dS, head_base, batch_base, stream,
    )  # fmt: skip


@cute.jit
def _host_chain(
    q_tensor: cute.Tensor,
    k_tensor: cute.Tensor,
    v_tensor: cute.Tensor,
    do_tensor: cute.Tensor,
    s_tensor: cute.Tensor,
    ds_tensor: cute.Tensor,
    lse_tensor: cute.Tensor,
    do_dot_tensor: cute.Tensor,
    seq_kv_lens_tensor: cute.Tensor,
    desc_words: cute.Tensor,
    problem_size: Tuple[int, int, int, int, int, int, int, int, int],
    attn_scale_in: cutlass.Float32,
    attn_scale_log2e: cutlass.Float32,
    attn_scale_for_dS: cutlass.Float32,
    head_base: cutlass.Int32,
    batch_base: cutlass.Int32,
    stream: _cuda_driver.CUstream = None,
    # THD independent physical origins (trailing, defaulted: the compact call shape is unchanged): the Int64 [9, B] token
    # origins and each port's row in them, in the shared port order (q, k, v, o, do, dq, dk, dv, stats; -1 = compact).
    thd_origins=None,
    thd_origin_rows: cutlass.Constexpr = (-1,) * 9,
) -> None:
    # SQ / SKV are the TILE-ROUNDED extents the grid and the workspace use;
    # SQ_REAL / SKV_REAL are the lengths the masks compare against. They differ
    # only when the caller's sequence length is not a multiple of the tile.
    B, QH, SQ, SKV, QH_CHUNK, QH_KV, SQ_REAL, SKV_REAL, N_THD_UNITS = problem_size

    # Q/K/V/dO are BSHD [B, S, H, D]; the workspaces are [B, H_chunk, S_q, S_kv].
    # stride_order is innermost-first, so the coords the kernel passes are
    # (d, head, seq, batch) for the operands and (kv, q, head, batch) for the
    # workspaces.
    stride_order = (3, 2, 1, 0)
    op_box = (1, CFG.TILE_M, 1, TMA_QK_GRANU_ELEMS)  # Q and dO: whole q-block
    ring_box = (1, CFG.TILE_N // CFG.CTA_MMA, 1, TMA_QK_GRANU_ELEMS)  # K and V: per-CTA N slice
    # One workspace subtile.  S_D_BLOCK * BPE == the swizzle atom exactly; a
    # full TILE_N row would be 256 B and exceed it, which is the
    # cuTensorMapEncodeTiled INVALID_VALUE / CUDA_EXCEPTION_27 trap.
    ws_box = (1, 1, CFG.TILE_M, S_D_BLOCK)

    tma_q_desc = tmap.create_tensor_map_tiled_from_view(
        q_tensor, box_dims=op_box, stride_order=stride_order, swizzle=_tma_swz(CFG.Q_SWZ_BYTES), l2_promotion=tmap.TensorMapL2Promotion.l2_128b
    )
    tma_k_desc = tmap.create_tensor_map_tiled_from_view(
        k_tensor, box_dims=ring_box, stride_order=stride_order, swizzle=_tma_swz(CFG.K_SWZ_BYTES), l2_promotion=tmap.TensorMapL2Promotion.l2_128b
    )
    tma_v_desc = tmap.create_tensor_map_tiled_from_view(
        v_tensor, box_dims=ring_box, stride_order=stride_order, swizzle=_tma_swz(CFG.V_SWZ_BYTES), l2_promotion=tmap.TensorMapL2Promotion.l2_128b
    )
    tma_do_desc = tmap.create_tensor_map_tiled_from_view(
        do_tensor, box_dims=op_box, stride_order=stride_order, swizzle=_tma_swz(CFG.DO_SWZ_BYTES), l2_promotion=tmap.TensorMapL2Promotion.l2_128b
    )
    tma_s_desc = tmap.create_tensor_map_tiled_from_view(
        s_tensor, box_dims=ws_box, stride_order=stride_order, swizzle=_tma_swz(CFG.S_SWZ_BYTES), l2_promotion=tmap.TensorMapL2Promotion.l2_128b
    )
    tma_ds_desc = tmap.create_tensor_map_tiled_from_view(
        ds_tensor, box_dims=ws_box, stride_order=stride_order, swizzle=_tma_swz(CFG.S_SWZ_BYTES), l2_promotion=tmap.TensorMapL2Promotion.l2_128b
    )

    # One cluster covers CTA_MMA * TILE_M q-rows; CGA_M CTAs per cluster.
    #
    # Dense: the grid IS the work list, one cluster per (q-block, head, batch).
    # THD: the work list is a device value (the live-unit total the setup launch
    # published), so the grid is instead OCCUPANCY-sized and the persistent
    # scheduler hands out units from the claim counter until the bound is hit.
    rows_per_cluster = CFG.TILE_M * CFG.CTA_MMA
    q_clusters = (SQ + rows_per_cluster - 1) // rows_per_cluster
    if cutlass.const_expr(_THD):
        grid_shape = (N_THD_UNITS * CFG.CGA_M, 1, 1)
        # Ahead of the main launch, on the same stream: kernel-boundary
        # ordering is what makes the patched descriptors (and the re-seeded
        # claim counter) visible below.
        if cutlass.const_expr(thd_origins is not None):
            _seq_thd_input_descs_kernel(
                tma_q_desc,
                tma_do_desc,
                tma_k_desc,
                tma_v_desc,
                desc_words,
                seq_kv_lens_tensor,
                cutlass.Int32(B),
                cutlass.Int32(N_THD_UNITS),
                q_tensor,
                do_tensor,
                k_tensor,
                v_tensor,
                thd_origins,
                thd_origin_rows,
            ).launch(grid=(1, 1, 1), block=(128, 1, 1), stream=stream)
        else:
            _clamp_thd_input_descs_kernel(
                tma_q_desc,
                tma_do_desc,
                tma_k_desc,
                tma_v_desc,
                desc_words,
                seq_kv_lens_tensor,
                cutlass.Int32(B),
                cutlass.Int32(N_THD_UNITS),
            ).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)
    else:
        grid_shape = (q_clusters * CFG.CGA_M, QH_CHUNK, B)

    _kernel(
        tma_q_desc,
        tma_k_desc,
        tma_v_desc,
        tma_do_desc,
        tma_s_desc,
        tma_ds_desc,
        lse_tensor,
        do_dot_tensor,
        seq_kv_lens_tensor,
        desc_words,
        cutlass.Int32(SQ_REAL),
        cutlass.Int32(SKV_REAL),
        # GQA ratio, 1 for MHA. Q-head // this = the shared KV head.
        cutlass.Int32(QH // QH_KV),
        cutlass.Int32(SKV // CFG.TILE_N),
        cutlass.Int32(QH_CHUNK),
        cutlass.Int32(B),
        attn_scale_in,
        attn_scale_log2e,
        attn_scale_for_dS,
        head_base,
        batch_base,
        thd_origins,
        thd_origin_rows[8],
    ).launch(
        grid=grid_shape,
        block=[CFG.THREADS_PER_CTA, 1, 1],
        cluster=(CFG.CGA_M, CFG.CGA_N, 1),
        stream=stream,
    )


__all__ = ["CFG", "PARAMS", "Bars", "LAYOUT", "STORAGE_DTYPE", "WORKSPACE_DTYPE", "_kernel", "_host", "_host_chain"]
