# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Hopper dense d64 / d128 / d192x128 / d256 backward: one key-owner kernel with an ordered dQ relay.

Each CTA keeps one 128-row key tile resident and streams 64-row Q / dO tiles with their Stats through a
three-stage TMA ring (two stages at D_QK 192, D_V 128). Two WGMMA consumer warpgroups own 64 key rows each: they recompute S^T and dP^T, keep
P^T and dS^T in registers as the A operands of dV += P^T dO and dK += dS^T Q, and stage dS^T in shared memory.
The step's fp32 dQ partial contracts both warpgroups' dS^T against the whole resident key tile; each warpgroup
owns whole 64-column slabs of it, so nothing is folded. A relay warp adds every
partial into the fp32 dQ accumulator with a TMA reduction once the query tile's turn counter reaches the
key tile index, so every query tile accumulates its key tiles in index order. When key tile 0 reaches every query tile
(no mask, or a causal diagonal at or right of the top-left corner) it stores its partial instead and the accumulator is
never cleared; the other key tiles add only after that store has landed. A CTA claims its key tile
from a per-head ticket when it starts, so the tiles it waits for always belong to CTAs that are already
running; causal CTAs walk the query tiles from the sequence end down to their diagonal, unmasked CTAs walk
them upward. Consecutive CTAs take consecutive key tiles of one head, so co-resident CTAs stream the same Q / dO rows
and add into the same dQ rows while those lines are still in L2. An unsplit causal launch with few CTAs, or an ordered relay over at
most 64 key tiles, instead hands out each head's tiles in four rounds of consecutive tiles, so the long low-index tiles of
every head start in the first round rather than at the end of the launch.

Sequence lengths need not be tile multiples: tail loads zero-fill, tail stores clip, tail query columns
and key rows are masked before the exponent. Grouped heads walk the group's query heads inside every query step.
``splits`` > 1 divides each group across that many CTAs per key tile; they store fp32 dK / dV partial planes, folded in
plane order by a later launch.

D_QK 192 with D_V 128 keeps the same chain inside the register and shared-memory budget: each 64-row query step
is recomputed in two 32-column halves (S^T / dP^T are m64n32), and one dS^T buffer is reused once both warpgroups
have contracted it.

D 256 splits every key tile into two work items, one per 128-column head-dim half: each recomputes S^T / dP^T over the
whole head and owns its half's columns of dK, dV and dQ, so the accumulators match D 128. The halves add into disjoint dQ
columns and keep separate turn counters and tickets. One ring stage fits; warpgroup 0 stages its dQ slab over the dS^T
tile, so a step writes dS^T only after the relay has read the previous step's partial.
"""

from typing import NamedTuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import arith
from cutlass.base_dsl.typing import Pointer
from cutlass.experimental import primitives as prims
from cutlass.experimental.cuda import tensor_map as tmap

from cudnn.frost.tile_dsl.barrier import MBarrier, PipelineState, Producer, advance
from cudnn.frost.tile_dsl.handles import GmemTileTma, SmemTile
from cudnn.frost.tile_dsl.pointwise import opaque_f32_zero
from cudnn.frost.tile_dsl.tma import tma_load_tile, tma_reduce_add_subtile, tma_store_commit, tma_store_subtile, tma_store_tile, tma_store_wait
from cudnn.frost.tile_dsl.wgmma import wgmma_m64nNk16_f32, wgmma_smem_desc
from cudnn.sdpa.fwd.kernels.sm90._common_hopper import store_fragment

_PARAMS = globals().get("FROST_TEMPLATE_PARAMS", 128)
# (D, ratio) for a square head, (D_QK, D_V, ratio) for the 192 x 128 pair.
_PARAMS = (int(_PARAMS), 1) if isinstance(_PARAMS, int) else tuple(int(p) for p in _PARAMS)
if len(_PARAMS) == 3:
    DQK, DV, RATIO = _PARAMS
else:
    DQK = DV = _PARAMS[0]
    RATIO = _PARAMS[1] if len(_PARAMS) > 1 else 1
if (DQK, DV) not in ((64, 64), (128, 128), (192, 128), (256, 256)):
    raise ValueError("the Hopper backward kernel serves head dimensions 64, 128, 192 x 128 and 256")
if RATIO < 1:
    raise ValueError("the query head ratio must be positive")

WIDE = DQK != DV  # the 192 x 128 pair: split query steps, chunked dQ, one dS^T buffer, two ring stages
# D 256: a CTA owns one 128-column half of dK / dV / dQ and recomputes S^T / dP^T over the whole head
HALVES = 2 if DQK == 256 else 1
OWN_QK = DQK // HALVES
OWN_V = DV // HALVES
BPE = 2
OWNED_ROWS = 128  # rows of the CTA's resident tile (two warpgroups x 64)
STEP_ROWS = 64  # rows of one streamed tile
SPLIT = 2 if WIDE else 1  # S^T / dP^T column halves per query step
HALF_ROWS = STEP_ROWS // SPLIT
STAGES = 1 if HALVES > 1 else 2 if WIDE else 3
DS_BUFS = 1 if WIDE or HALVES > 1 else 2
THREADS = 384
CAUSAL_ROUNDS = 4  # causal launches hand out every head's key tiles in this many rounds of consecutive tiles
# Rounds pay where the last long tile's tail is a large share of the launch: small grids, or an ordered relay over a short
# chain of key tiles. Elsewhere head-major L2 reuse wins.
ROUNDS_MAX_CTAS = 2048
ROUNDS_MAX_ORDERED_TILES = 64
# at 232 consumer registers ptxas spills the D 192 x 128 and D 256 step loops to the stack
PRODUCER_REGS = 24 if WIDE or HALVES > 1 else 32
CONSUMER_REGS = 240 if WIDE or HALVES > 1 else 232
LOG2E = 1.4426950408889634
RESIDENT_K_BYTES = OWNED_ROWS * DQK * BPE
RESIDENT_V_BYTES = OWNED_ROWS * DV * BPE
STEP_Q_BYTES = STEP_ROWS * DQK * BPE
STEP_DO_BYTES = STEP_ROWS * DV * BPE
STAGE_BYTES = STEP_Q_BYTES + STEP_DO_BYTES
HALF_DS_BYTES = 64 * STEP_ROWS * BPE  # one warpgroup's 64 key rows of the dS^T tile
DS_BYTES = 2 * HALF_DS_BYTES  # the dS^T tile: 128 key rows x 64 query columns
DQ_SLICES = OWN_QK // 32  # 32-column fp32 SW128 slices of the dQ partial
SLICE_BYTES = STEP_ROWS * 128
DQS_BYTES = DQ_SLICES * SLICE_BYTES
SLAB_UNITS = OWNED_ROWS * 128 // 16  # descriptor distance between 64-column slabs of a resident MN-major tile
STEP_SLAB_UNITS = STEP_ROWS * 128 // 16  # the same for a streamed tile
RING = RESIDENT_K_BYTES + RESIDENT_V_BYTES  # the streamed ring follows the two resident tiles
DS = RING + STAGES * STAGE_BYTES  # the dS^T buffers follow the ring
# the fp32 dQ partial follows them; at D 256 its first slab is staged over the dS^T tile once both warpgroups contracted it
DQS = DS if HALVES > 1 else DS + DS_BUFS * DS_BYTES
STATS = DQS + DQS_BYTES  # per stage: the step's 64 LSE values (log2 units), then its 64 delta values
STATS_BYTES = 2 * STEP_ROWS * 4
BARS = STATS + STAGES * STATS_BYTES
# one 64-row block of a slab (64 rows x 128 B) and the 16-byte descriptor units of one k16 step along rows
ROWS64_BYTES = 64 * 128
K16_ROW_UNITS = 16 * 128 // 16
_BAR_SLOTS = (
    ("a_full", 1, 1, "tma"),  # the resident K tile
    ("b_full", 1, 1, "tma"),  # the resident V tile
    ("x_full", STAGES, 1, "tma"),  # streamed Q
    ("y_full", STAGES, 1, "tma"),  # streamed dO
    ("s_full", STAGES, 32, "thread"),  # every lane of the stats loader warp
    ("x_empty", STAGES, 2 * cute.arch.THREADS_PER_WARPGROUP, "thread"),  # every consumer thread, once per step
    ("y_empty", STAGES, 2 * cute.arch.THREADS_PER_WARPGROUP, "thread"),
    ("dq_full", 1, 2 * 128, "thread"),  # every consumer thread once its dQ slabs are staged, once per step
    ("dq_empty", 1, 32, "thread"),  # every lane of the relay warp, once per step
)
BAR_BYTES = 8 * sum(slots for _, slots, _, _ in _BAR_SLOTS)
TICKET = BARS + BAR_BYTES  # the claimed key tile index
SMEM_BYTES = (TICKET + 16 + 1023) // 1024 * 1024
if SMEM_BYTES > 227 * 1024:
    raise ValueError("the Hopper backward kernel exceeds the shared memory carveout")
# a split group stages each warpgroup's fp32 dV / dK partial behind the resident tiles, clear of the dQ partial the relay may
# still be reading
if RING + 2 * STEP_ROWS * max(OWN_V, OWN_QK) * 4 > DQS:
    raise ValueError("the Hopper backward kernel's fp32 partial staging overlaps the dQ staging")


class Bars(NamedTuple):
    a_full: MBarrier
    b_full: MBarrier
    x_full: MBarrier
    y_full: MBarrier
    s_full: MBarrier
    x_empty: MBarrier
    y_empty: MBarrier
    dq_full: MBarrier
    dq_empty: MBarrier


def _view(slab, offset, dtype, count, alignment=16):
    ptr = Pointer(slab.data_ptr() + offset, dtype=dtype)
    return cutlass.Array(ptr.ir_value(), shape=count, dtype=dtype, alignment=alignment)


def _bars(slab):
    kinds = {"tma": Producer.TMA_LOAD, "thread": Producer.THREAD}
    bars, off = [], BARS
    for _, slots, count, kind in _BAR_SLOTS:
        bars.append(MBarrier(_view(slab, off, cutlass.Int64, slots), stages=slots, init_count=count, producer=kinds[kind], try_wait=True))
        off += 8 * slots
    return Bars(*bars)


def _tile(slab, offset, dtype, rows, width):
    return SmemTile(
        base=_view(slab, offset, dtype, rows * width, alignment=1024),
        elems_per_stage=rows * width,
        leading_byte_offset=16,
        stride_byte_offset=1024,
        layout=2,
        tma_loads_per_tile=width // 64,
        tma_granu_elems=64,
        tma_subtile_stride_elems=rows * 64,
    )


def _dq_tile(slab):
    return SmemTile(
        base=_view(slab, DQS, cutlass.Float32, STEP_ROWS * OWN_QK, alignment=1024),
        elems_per_stage=STEP_ROWS * OWN_QK,
        leading_byte_offset=16,
        stride_byte_offset=1024,
        layout=2,
        tma_loads_per_tile=DQ_SLICES,
        tma_granu_elems=32,
        tma_subtile_stride_elems=STEP_ROWS * 32,
    )


def _tensor_map(tensor, rows):
    return tmap.create_tensor_map_tiled_from_view(tensor, box_dims=(1, rows, 1, 64), stride_order=(3, 1, 2, 0), swizzle=tmap.TensorMapSwizzle.s128b)


def _tensor_map_f32(tensor):
    return tmap.create_tensor_map_tiled_from_view(tensor, box_dims=(1, STEP_ROWS, 1, 32), stride_order=(3, 1, 2, 0), swizzle=tmap.TensorMapSwizzle.s128b)


@cute.jit
def _desc(region, rows: cutlass.Constexpr[int], mn_major: cutlass.Constexpr[bool] = False):
    """K-major: 16-byte core matrices at a 1024-byte row-group stride; MN-major: the next 64-column slab is ``rows`` rows away."""
    leading = rows * 128 if cutlass.const_expr(mn_major) else 16
    return wgmma_smem_desc(region, leading_byte_offset=leading, stride_byte_offset=1024)


@cute.jit
def _wait(bar, phase):
    bar.wait(phase)
    prims.bar_warp_sync(cute.arch.FULL_MASK)


@cute.jit
def _select(keep, value):
    return cutlass.Float32(arith.select(keep.ir_value(), value.ir_value(), cutlass.Float32(0.0).ir_value()))


@cute.jit
def _select_i32(keep, a, b):
    return cutlass.Int32(arith.select(keep.ir_value(), a.ir_value(), b.ir_value()))


@cute.jit
def _zeros(n: cutlass.Constexpr[int]):
    return cutlass.Vector.from_elements(tuple(cutlass.Float32(0.0) for _ in range(n)), cutlass.Float32)


def _kmajor_offset(k, rows):
    """Descriptor offset (16-byte units) of k16 step ``k`` of a ``rows``-row K-major operand: slab ``k // 4``, 32 bytes per step inside it."""
    return (k // 4) * (rows * 128 // 16) + (k % 4) * 2


@cute.jit
def _walk(kv_tile, sq, diagonal_offset: cutlass.Constexpr):
    """The CTA's query steps: ``count`` 64-row tiles from ``start``; causal CTAs walk down from the sequence end to their
    diagonal, unmasked CTAs walk up from the first tile."""
    tiles = (sq + STEP_ROWS - 1) // STEP_ROWS
    if cutlass.const_expr(diagonal_offset is not None):
        # The first query that sees any key in this tile satisfies q >= first_key - diagonal_offset.
        # For each query tile the participating key tiles still form a prefix, as the ordered relay requires.
        if cutlass.const_expr(diagonal_offset == 0):
            first_tile = kv_tile * (OWNED_ROWS // STEP_ROWS)
        else:
            first_q = cute.math.max(cutlass.Int32(0), kv_tile * OWNED_ROWS - diagonal_offset)
            first_tile = first_q // STEP_ROWS
        start = tiles - 1
        count = _select_i32(first_tile < tiles, tiles - first_tile, cutlass.Int32(0))
    else:
        start = cutlass.Int32(0)
        count = tiles
    return start, count, tiles


@cute.jit
def _q_tile(start, i, diagonal_offset: cutlass.Constexpr):
    if cutlass.const_expr(diagonal_offset is not None):
        return start - i
    return start + i


@cute.jit
def _mma_ss(cs, a_desc, b_desc, a_rows: cutlass.Constexpr[int], b_rows: cutlass.Constexpr[int], depth: cutlass.Constexpr[int], dtype: cutlass.Constexpr):
    """One m64 contraction over ``depth`` head columns; returns the C vector (the caller commits)."""
    prims.wgmma_fence_aligned()
    for k in cutlass.range_constexpr(depth // 16):
        cs = wgmma_m64nNk16_f32(cs, a_desc + _kmajor_offset(k, a_rows), b_desc + _kmajor_offset(k, b_rows), dtype, accumulate=k != 0)
    prims.wgmma_commit_group_sync_aligned()
    return cs


@cute.jit
def _mma_rs(acc, words, b_desc_mn, k0: cutlass.Constexpr[int], dtype: cutlass.Constexpr):
    """Accumulate a register A operand (one k16 step per four words, over streamed rows from k16 step ``k0``) against an
    MN-major B operand."""
    prims.wgmma_fence_aligned()
    for k in cutlass.range_constexpr(words.shape[0] // 4):
        acc = wgmma_m64nNk16_f32(acc, words[4 * k : 4 * k + 4], b_desc_mn + K16_ROW_UNITS * (k0 + k), dtype, transpose_b=True, accumulate=True)
    prims.wgmma_commit_group_sync_aligned()
    return acc


@cute.jit
def _mma_dq(ds_desc_mn, k_desc_mn, dtype: cutlass.Constexpr, rows: cutlass.Constexpr[int] = OWNED_ROWS):
    """One 64-column slab of the step's fp32 dQ: dS of the first ``rows`` key rows against the same rows of the resident
    key tile, both MN-major."""
    acc = _zeros(32)
    prims.wgmma_fence_aligned()
    for k in cutlass.range_constexpr(rows // 16):
        acc = wgmma_m64nNk16_f32(
            acc, ds_desc_mn + K16_ROW_UNITS * k, k_desc_mn + K16_ROW_UNITS * k, dtype, transpose_a=True, transpose_b=True, accumulate=k != 0
        )
    prims.wgmma_commit_group_sync_aligned()
    return acc


@cute.jit
def _stage_dq(acc, slab, tid, col0: cutlass.Constexpr[int], base=DQS):
    """Store a warpgroup's 64-row fp32 fragment into the SW128 32-column staging slices at ``base`` from column ``col0``."""
    row_base = 16 * (tid // cute.arch.WARP_SIZE) + (tid % cute.arch.WARP_SIZE) // 4
    upper = (tid % 4) >= 2
    for i in cutlass.range_constexpr(acc.shape[0] // 2):
        # lanes 2 and 3 of a quad store the pair 16 columns away so a half-warp covers eight distinct 16-byte chunks
        j = i ^ 4
        row = row_base + 8 * (i % 2)
        col = col0 + 2 * (tid % 4) + _select_i32(upper, cutlass.Int32(8 * (j // 2)), cutlass.Int32(8 * (i // 2)))
        c = col % 32
        offset = base + (col // 32) * SLICE_BYTES + row * 128 + (((c // 4) ^ (row % 8)) * 16) + (c % 4) * 4
        lo = cutlass.Float32(arith.select(upper.ir_value(), acc[2 * j].ir_value(), acc[2 * i].ir_value()))
        hi = cutlass.Float32(arith.select(upper.ir_value(), acc[2 * j + 1].ir_value(), acc[2 * i + 1].ir_value()))
        Pointer(slab.data_ptr() + offset, dtype=cutlass.Float32).store(cutlass.Vector.from_elements((lo, hi), cutlass.Float32), alignment=8)


@cute.jit
def _epilogue(acc, slab, region_offset, tid, bar_id: cutlass.Constexpr[int], dtype: cutlass.Constexpr, desc, col0, row0, head, batch):
    """Stage the warpgroup's 64-row accumulator through SW128 shared memory and TMA-store it from column ``col0`` (rows past
    the sequence clip)."""
    width = acc.shape[0] * 2
    region = _view(slab, region_offset, dtype, STEP_ROWS * width, alignment=1024)
    words = acc.to(dtype).bitcast(cutlass.Uint32)
    store_fragment(words, region, tid)
    prims.fence_proxy(prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta)
    prims.barrier_cta_sync(bar_id, thread_count=cute.arch.THREADS_PER_WARPGROUP)
    if tid < cute.arch.WARP_SIZE:
        if prims.elect_sync():
            tma_store_tile(_tile(slab, region_offset, dtype, STEP_ROWS, width), GmemTileTma(desc)(col0, row0, head, batch))
            tma_store_commit()
            tma_store_wait(0)


@cute.jit
def _epilogue_f32(acc, slab, region_offset, tid, bar_id: cutlass.Constexpr[int], desc, col0, row0, head, plane):
    """Stage the warpgroup's 64-row fp32 accumulator in 32-column SW128 slices and TMA-store it into partial plane ``plane``."""
    width = acc.shape[0] * 2
    _stage_dq(acc, slab, tid, 0, region_offset)
    prims.fence_proxy(prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta)
    prims.barrier_cta_sync(bar_id, thread_count=cute.arch.THREADS_PER_WARPGROUP)
    if tid < cute.arch.WARP_SIZE:
        if prims.elect_sync():
            tile = SmemTile(
                base=_view(slab, region_offset, cutlass.Float32, STEP_ROWS * width, alignment=1024),
                elems_per_stage=STEP_ROWS * width,
                leading_byte_offset=16,
                stride_byte_offset=1024,
                layout=2,
                tma_loads_per_tile=width // 32,
                tma_granu_elems=32,
                tma_subtile_stride_elems=STEP_ROWS * 32,
            )
            tma_store_tile(tile, GmemTileTma(desc)(col0, row0, head, plane))
            tma_store_commit()
            tma_store_wait(0)
    # the staging region is rewritten by the next call
    prims.barrier_cta_sync(bar_id, thread_count=cute.arch.THREADS_PER_WARPGROUP)


# ----------------------------------------------------------------------------------------------------------------------
# the producer warp
# ----------------------------------------------------------------------------------------------------------------------


@cute.jit
def _producer(
    slab,
    bars,
    k_desc,
    v_desc,
    q_desc,
    do_desc,
    kv_tile,
    kv_head,
    head0,
    batch,
    sq,
    dtype: cutlass.Constexpr,
    diagonal_offset: cutlass.Constexpr,
    group: cutlass.Constexpr,
):
    bars.a_full.arrive(n_bytes=RESIDENT_K_BYTES, pred=prims.elect_sync())
    tma_load_tile(_tile(slab, 0, dtype, OWNED_ROWS, DQK), GmemTileTma(k_desc)(0, kv_tile * OWNED_ROWS, kv_head, batch), bars.a_full.smem_ptr)
    bars.b_full.arrive(n_bytes=RESIDENT_V_BYTES, pred=prims.elect_sync())
    tma_load_tile(_tile(slab, RESIDENT_K_BYTES, dtype, OWNED_ROWS, DV), GmemTileTma(v_desc)(0, kv_tile * OWNED_ROWS, kv_head, batch), bars.b_full.smem_ptr)
    start, count, tiles = _walk(kv_tile, sq, diagonal_offset)
    state = PipelineState.start(phase=1)
    for outer in cutlass.range(0, count * group, 1, unroll=1):
        i = outer // group
        g = outer % group
        q_tile = _q_tile(start, i, diagonal_offset)
        head = head0 + g
        _wait(bars.x_empty[state.idx], state.phase)
        bars.x_full[state.idx].arrive(n_bytes=STEP_Q_BYTES, pred=prims.elect_sync())
        tma_load_tile(
            _tile(slab, RING + state.idx * STAGE_BYTES, dtype, STEP_ROWS, DQK),
            GmemTileTma(q_desc)(0, q_tile * STEP_ROWS, head, batch),
            bars.x_full[state.idx].smem_ptr,
        )
        _wait(bars.y_empty[state.idx], state.phase)
        bars.y_full[state.idx].arrive(n_bytes=STEP_DO_BYTES, pred=prims.elect_sync())
        tma_load_tile(
            _tile(slab, RING + state.idx * STAGE_BYTES + STEP_Q_BYTES, dtype, STEP_ROWS, DV),
            GmemTileTma(do_desc)(0, q_tile * STEP_ROWS, head, batch),
            bars.y_full[state.idx].smem_ptr,
        )
        state = advance(state, STAGES)


@cute.jit
def _stats_loader(slab, bars, lse, delta, kv_tile, head0, batch, sq, lane, diagonal_offset: cutlass.Constexpr, group: cutlass.Constexpr):
    """Stage each step's LSE (log2 units) and delta rows in the stage's stats slot; rows past the sequence read the last row."""
    start, count, tiles = _walk(kv_tile, sq, diagonal_offset)
    state = PipelineState.start(phase=1)
    for outer in cutlass.range(0, count * group, 1, unroll=1):
        i = outer // group
        g = outer % group
        q0 = _q_tile(start, i, diagonal_offset) * STEP_ROWS
        head = head0 + g
        _wait(bars.x_empty[state.idx], state.phase)
        slot = STATS + state.idx * STATS_BYTES
        for c in cutlass.range_constexpr(STEP_ROWS // cute.arch.WARP_SIZE):
            column = c * cute.arch.WARP_SIZE + lane
            qc = cute.math.min(q0 + column, sq - 1)
            Pointer(slab.data_ptr() + slot + column * 4, dtype=cutlass.Float32).store(cutlass.Float32(lse[batch, head, qc]) * cutlass.Float32(LOG2E))
            Pointer(slab.data_ptr() + slot + STEP_ROWS * 4 + column * 4, dtype=cutlass.Float32).store(cutlass.Float32(delta[batch, head, qc]))
        bars.s_full[state.idx].arrive()
        state = advance(state, STAGES)


# ----------------------------------------------------------------------------------------------------------------------
# the relay warp: the fp32 dQ partials in turn order
# ----------------------------------------------------------------------------------------------------------------------


@cute.jit
def _spin(slot, target):
    """Acquire-poll the turn counter until it reads ``target``."""
    seen = prims.load_ext(slot, order=prims.MemOrder.ACQUIRE, scope=prims.MemScope.GPU)
    loop = cutlass.while_generate([seen], lambda value: value != target)
    with loop as [value]:
        value = prims.load_ext(slot, order=prims.MemOrder.ACQUIRE, scope=prims.MemScope.GPU)
        cutlass.yield_out([value])


@cute.jit
def _relay(
    slab,
    bars,
    dq_desc,
    turns,
    kv_tile,
    head0,
    half,
    batch,
    sq,
    lane,
    diagonal_offset: cutlass.Constexpr,
    ordered: cutlass.Constexpr,
    group: cutlass.Constexpr,
    store_first: cutlass.Constexpr,
):
    """Add every step's dQ partial into the accumulator; ``ordered``, once the query tile's turn counter reaches the key tile
    index (a fixed summation order), otherwise as soon as it is staged. ``store_first``: key tile 0 stores its partials
    into the uncleared accumulator and releases each query tile's counter; the other key tiles add once it reads 1."""
    start, count, tiles = _walk(kv_tile, sq, diagonal_offset)
    phase = cutlass.Int32(0)
    tile = _dq_tile(slab)
    counters = turns.iterator.raw_ptr()
    # each head-dim half keeps its own turn counters: the halves add into disjoint dQ columns
    first_slot = half * (turns.shape[2] // HALVES)
    for outer in cutlass.range(0, count * group, 1, unroll=1):
        i = outer // group
        g = outer % group
        q_tile = _q_tile(start, i, diagonal_offset)
        head = head0 + g
        slot = counters + (
            cutlass.Int64(batch) * cutlass.Int64(turns.stride[0])
            + cutlass.Int64(head) * cutlass.Int64(turns.stride[1])
            + cutlass.Int64(first_slot + q_tile) * cutlass.Int64(turns.stride[2])
        )
        _wait(bars.dq_full, phase)
        if cutlass.const_expr(ordered):
            if lane == 0:
                _spin(slot, kv_tile)
            prims.bar_warp_sync(cute.arch.FULL_MASK)
        elif cutlass.const_expr(store_first):
            if lane == 0 and kv_tile > 0:
                _spin(slot, cutlass.Int32(1))
            prims.bar_warp_sync(cute.arch.FULL_MASK)
        target = GmemTileTma(dq_desc)(half * OWN_QK, q_tile * STEP_ROWS, head, batch)
        if cutlass.const_expr(store_first):
            if kv_tile == 0:
                if prims.elect_sync():
                    for s in cutlass.range_constexpr(DQ_SLICES):
                        tma_store_subtile(tile, target, s)
            else:
                for s in cutlass.range_constexpr(DQ_SLICES):
                    tma_reduce_add_subtile(tile, target, s)
        else:
            for s in cutlass.range_constexpr(DQ_SLICES):
                tma_reduce_add_subtile(tile, target, s)
        tma_store_commit()
        prims.cp_async_bulk_wait_group(0, read=True)
        bars.dq_empty.arrive()
        if cutlass.const_expr(ordered or store_first):
            # the release follows the global add itself, not only the read of the staging tile
            prims.cp_async_bulk_wait_group(0)
            prims.bar_warp_sync(cute.arch.FULL_MASK)
            if lane == 0:
                if cutlass.const_expr(ordered):
                    prims.store_ext((kv_tile + cutlass.Int32(1)).ir_value(), slot, order=prims.MemOrder.RELEASE, scope=prims.MemScope.GPU)
                elif kv_tile == 0:
                    prims.store_ext(cutlass.Int32(1).ir_value(), slot, order=prims.MemOrder.RELEASE, scope=prims.MemScope.GPU)
        phase = phase ^ 1


# ----------------------------------------------------------------------------------------------------------------------
# the consumer warpgroups
# ----------------------------------------------------------------------------------------------------------------------


@cute.jit
def _step(
    slab,
    bars,
    state,
    buf,
    dq_phase,
    tid,
    w,
    half,
    kd,
    vd,
    kdq,
    lse,
    delta,
    batch,
    head,
    kv_row0,
    q0,
    sq,
    skv,
    scale,
    dv,
    dk,
    dtype: cutlass.Constexpr,
    diagonal_offset: cutlass.Constexpr,
):
    _wait(bars.x_full[state.idx], state.phase)
    _wait(bars.y_full[state.idx], state.phase)
    _wait(bars.s_full[state.idx], state.phase)
    # Warpgroup 1's key rows can all lie past S_kv or right of the step's last query; warpgroup 0 always sees a key. Its
    # P and dS are then zero: it skips its products and the dQ contraction stops at warpgroup 0's 64 rows.
    upper_row0 = kv_row0 + (1 - w) * 64
    upper_live = upper_row0 < skv
    if cutlass.const_expr(diagonal_offset is not None):
        upper_live = upper_live and upper_row0 <= q0 + (STEP_ROWS - 1) + diagonal_offset
    live = upper_live or w == 0
    q_region = _view(slab, RING + state.idx * STAGE_BYTES, dtype, STEP_ROWS * DQK, alignment=1024)
    do_region = _view(slab, RING + state.idx * STAGE_BYTES + STEP_Q_BYTES, dtype, STEP_ROWS * DV, alignment=1024)
    qd = _desc(q_region, STEP_ROWS)
    dod = _desc(do_region, STEP_ROWS)
    # dK / dV take only the CTA's own head-dim columns of Q / dO
    qdt = _desc(q_region, STEP_ROWS, mn_major=True) + half * (OWN_QK // 64) * STEP_SLAB_UNITS
    dodt = _desc(do_region, STEP_ROWS, mn_major=True) + half * (OWN_V // 64) * STEP_SLAB_UNITS
    scale_log2 = scale * cutlass.Float32(LOG2E)
    row_base = kv_row0 + 16 * (tid // cute.arch.WARP_SIZE) + (tid % cute.arch.WARP_SIZE) // 4
    lse_slot = _view(slab, STATS + state.idx * STATS_BYTES, cutlass.Float32, STEP_ROWS)
    delta_slot = _view(slab, STATS + state.idx * STATS_BYTES + STEP_ROWS * 4, cutlass.Float32, STEP_ROWS)
    # this warpgroup's 64 key rows of the dS^T tile, the A operand of its own dQ partial
    ds_region = _view(slab, DS + buf * DS_BYTES + w * HALF_DS_BYTES, dtype, 64 * STEP_ROWS, alignment=1024)
    if live:
        for h in cutlass.range_constexpr(SPLIT):
            # S^T and dP^T of the step's query columns [h * HALF_ROWS, (h + 1) * HALF_ROWS); a 32-row offset keeps the SW128 phase
            b_offset = h * HALF_ROWS * 128 // 16
            cs = _mma_ss(_zeros(HALF_ROWS // 2), kd, qd + b_offset, OWNED_ROWS, STEP_ROWS, DQK, dtype)
            if cutlass.const_expr(h == 0):
                # the resident V tile lands behind K: the CTA's first S^T product overlaps it
                _wait(bars.b_full, cutlass.Int32(0))
            cdp = _mma_ss(_zeros(HALF_ROWS // 2), vd, dod + b_offset, OWNED_ROWS, STEP_ROWS, DV, dtype)
            col_base = q0 + h * HALF_ROWS + 2 * (tid % 4)
            # the thread's Stats and deltas of this half's columns from the stage's stats slot
            stats, deltas = [], []
            for c in cutlass.range_constexpr(HALF_ROWS // 4):
                column = h * HALF_ROWS + 2 * (tid % 4) + (c % 2) + 8 * (c // 2)
                stats.append(lse_slot[column])
                deltas.append(delta_slot[column])
            prims.wgmma_wait_group_sync_aligned(0)
            p, ds = [], []
            for i in cutlass.range_constexpr(HALF_ROWS // 2):
                q = col_base + (i % 2) + 8 * (i // 4)
                kv = row_base + 8 * ((i // 2) % 2)
                c = (i % 2) + 2 * (i // 4)
                value = cute.math.exp2(cs[i] * scale_log2 - stats[c], fastmath=True)
                value = _select(q < sq, value)
                value = _select(kv < skv, value)
                if cutlass.const_expr(diagonal_offset is not None):
                    value = _select(q + diagonal_offset >= kv, value)
                p.append(value)
                ds.append(value * (cdp[i] - deltas[c]) * scale)
            p_words = cutlass.Vector.from_elements(tuple(p), cutlass.Float32).to(dtype).bitcast(cutlass.Uint32)
            ds_words = cutlass.Vector.from_elements(tuple(ds), cutlass.Float32).to(dtype).bitcast(cutlass.Uint32)
            dv = _mma_rs(dv, p_words, dodt, h * HALF_ROWS // 16, dtype)
            if cutlass.const_expr(HALVES > 1):
                # the previous step's first dQ slab sits over the dS^T tile until the relay has read it
                _wait(bars.dq_empty, dq_phase)
            store_fragment(ds_words, ds_region, tid, column0=h * HALF_ROWS)
            prims.fence_proxy(prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta)
            dk = _mma_rs(dk, ds_words, qdt, h * HALF_ROWS // 16, dtype)
            prims.wgmma_wait_group_sync_aligned(0)
    bars.x_empty[state.idx].arrive()
    bars.y_empty[state.idx].arrive()
    # both warpgroups' dS rows are in shared memory before either contracts them
    prims.barrier_cta_sync(4, thread_count=2 * cute.arch.THREADS_PER_WARPGROUP)
    # each warpgroup owns whole 64-column slabs of the step's dQ (slab s goes to warpgroup s % 2): no partial to fold
    ds_all = _desc(_view(slab, DS + buf * DS_BYTES, dtype, OWNED_ROWS * STEP_ROWS, alignment=1024), 64, mn_major=True)
    if cutlass.const_expr(HALVES > 1):
        # the half's two slabs, one per warpgroup; warpgroup 0 stages its slab over the dS^T tile
        dq = _zeros(32)
        if upper_live:
            dq = _mma_dq(ds_all, kdq + (half * (OWN_QK // 64) + w) * SLAB_UNITS, dtype)
        else:
            dq = _mma_dq(ds_all, kdq + (half * (OWN_QK // 64) + w) * SLAB_UNITS, dtype, 64)
        prims.wgmma_wait_group_sync_aligned(0)
        prims.barrier_cta_sync(5, thread_count=2 * cute.arch.THREADS_PER_WARPGROUP)
        _stage_dq(dq, slab, tid, w * 64)
    else:
        for chunk in cutlass.range_constexpr(DQK // 64):
            if w == chunk % 2:
                dq = _zeros(32)
                if upper_live:
                    dq = _mma_dq(ds_all, kdq + chunk * SLAB_UNITS, dtype)
                else:
                    dq = _mma_dq(ds_all, kdq + chunk * SLAB_UNITS, dtype, 64)
                prims.wgmma_wait_group_sync_aligned(0)
                if cutlass.const_expr(chunk < 2):  # the warpgroup's first slab: the relay has read the previous step's
                    _wait(bars.dq_empty, dq_phase)
                _stage_dq(dq, slab, tid, chunk * 64)
    if cutlass.const_expr(DS_BUFS == 1 and HALVES == 1):
        # the single dS buffer is overwritten by the next step: both warpgroups finished reading it
        prims.barrier_cta_sync(5, thread_count=2 * cute.arch.THREADS_PER_WARPGROUP)
    prims.fence_proxy(prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta)
    bars.dq_full.arrive()
    return dv, dk


@cute.jit
def _consumer(
    slab,
    bars,
    w,
    tid,
    lse,
    delta,
    dk_desc,
    dv_desc,
    kv_tile,
    kv_head,
    head0,
    plane,
    half,
    batch,
    sq,
    skv,
    scale,
    dtype: cutlass.Constexpr,
    diagonal_offset: cutlass.Constexpr,
    group: cutlass.Constexpr,
    splits: cutlass.Constexpr,
):
    start, count, tiles = _walk(kv_tile, sq, diagonal_offset)
    dv_acc = cutlass.Array(cutlass.Float32, OWN_V // 2, alignment=16)
    dk_acc = cutlass.Array(cutlass.Float32, OWN_QK // 2, alignment=16)
    # With a literal 0.0, cutlass-dsl 4.9 materializes these zeros in the kernel prologue, ahead of the warp-role branch and
    # setmaxnreg; ptxas then spills them and the accumulators live on the stack for the whole loop.
    zero = opaque_f32_zero()
    dv_acc.store(cutlass.Vector.from_elements(tuple(zero for _ in range(OWN_V // 2)), cutlass.Float32))
    dk_acc.store(cutlass.Vector.from_elements(tuple(zero for _ in range(OWN_QK // 2)), cutlass.Float32))
    kv_row0 = kv_tile * OWNED_ROWS + w * 64
    if count > 0:
        _wait(bars.a_full, cutlass.Int32(0))
        kd = _desc(_view(slab, w * ROWS64_BYTES, dtype, OWNED_ROWS * DQK, alignment=1024), OWNED_ROWS)
        vd = _desc(_view(slab, RESIDENT_K_BYTES + w * ROWS64_BYTES, dtype, OWNED_ROWS * DV, alignment=1024), OWNED_ROWS)
        # the whole resident key tile as the dQ contraction's MN-major B operand (a 64-column slab is OWNED_ROWS rows away)
        kdq = _desc(_view(slab, 0, dtype, OWNED_ROWS * DQK, alignment=1024), OWNED_ROWS, mn_major=True)
        state = PipelineState.start()
        dq_phase = cutlass.Int32(1)
        step = cutlass.Int32(0)
        for outer in cutlass.range(0, count * group, 1, unroll=1):
            i = outer // group
            g = outer % group
            q_tile = _q_tile(start, i, diagonal_offset)
            head = head0 + g
            buf = step % DS_BUFS
            dv, dk = _step(
                slab,
                bars,
                state,
                buf,
                dq_phase,
                tid,
                w,
                half,
                kd,
                vd,
                kdq,
                lse,
                delta,
                batch,
                head,
                kv_row0,
                q_tile * STEP_ROWS,
                sq,
                skv,
                scale,
                dv_acc.load(0, OWN_V // 2),
                dk_acc.load(0, OWN_QK // 2),
                dtype,
                diagonal_offset,
            )
            dv_acc.store(dv)
            dk_acc.store(dk)
            dq_phase = dq_phase ^ 1
            step = step + 1
            state = advance(state, STAGES)
    # both consumer warpgroups have finished reading the ring before it is reused as the output staging
    prims.barrier_cta_sync(1, thread_count=2 * cute.arch.THREADS_PER_WARPGROUP)
    # each warpgroup stages its dV then dK columns in its own part of the ring
    dv_bytes = STEP_ROWS * OWN_V * BPE
    own_bytes = dv_bytes + STEP_ROWS * OWN_QK * BPE
    if cutlass.const_expr(splits > 1):
        # the group is split across CTAs: each stores its fp32 partials in its own plane, folded in plane order afterwards.
        # A warpgroup stages dV then dK through one region of the ring and the dS^T tiles behind it.
        region = STEP_ROWS * max(OWN_V, OWN_QK) * 4
        if w == 0:
            _epilogue_f32(dv_acc.load(0, OWN_V // 2), slab, RING, tid, 2, dv_desc, half * OWN_V, kv_row0, kv_head, plane)
            _epilogue_f32(dk_acc.load(0, OWN_QK // 2), slab, RING, tid, 2, dk_desc, half * OWN_QK, kv_row0, kv_head, plane)
        else:
            _epilogue_f32(dv_acc.load(0, OWN_V // 2), slab, RING + region, tid, 3, dv_desc, half * OWN_V, kv_row0, kv_head, plane)
            _epilogue_f32(dk_acc.load(0, OWN_QK // 2), slab, RING + region, tid, 3, dk_desc, half * OWN_QK, kv_row0, kv_head, plane)
    elif w == 0:
        _epilogue(dv_acc.load(0, OWN_V // 2), slab, RING, tid, 2, dtype, dv_desc, half * OWN_V, kv_row0, kv_head, batch)
        _epilogue(dk_acc.load(0, OWN_QK // 2), slab, RING + dv_bytes, tid, 2, dtype, dk_desc, half * OWN_QK, kv_row0, kv_head, batch)
    else:
        _epilogue(dv_acc.load(0, OWN_V // 2), slab, RING + own_bytes, tid, 3, dtype, dv_desc, half * OWN_V, kv_row0, kv_head, batch)
        _epilogue(dk_acc.load(0, OWN_QK // 2), slab, RING + own_bytes + dv_bytes, tid, 3, dtype, dk_desc, half * OWN_QK, kv_row0, kv_head, batch)


@cute.kernel
def bprop_sm90_kernel(
    q_desc: cutlass.GridConstant[tmap.TensorMap],
    k_desc: cutlass.GridConstant[tmap.TensorMap],
    v_desc: cutlass.GridConstant[tmap.TensorMap],
    do_desc: cutlass.GridConstant[tmap.TensorMap],
    dk_desc: cutlass.GridConstant[tmap.TensorMap],
    dv_desc: cutlass.GridConstant[tmap.TensorMap],
    dq_desc: cutlass.GridConstant[tmap.TensorMap],
    lse: cute.Tensor,
    delta: cute.Tensor,
    turns: cute.Tensor,
    sq: cutlass.Int32,
    skv: cutlass.Int32,
    scale: cutlass.Float32,
    dtype: cutlass.Constexpr,
    diagonal_offset: cutlass.Constexpr,
    ordered: cutlass.Constexpr,
    splits: cutlass.Constexpr,
    store_first: cutlass.Constexpr,
):
    block, _, batch = cute.arch.block_idx()
    nk = (skv + OWNED_ROWS - 1) // OWNED_ROWS
    # consecutive CTAs take consecutive key tiles (and both head-dim halves of each) of one head, so co-resident CTAs share
    # its K / V / Q / dO / dQ lines in L2
    # a head's CTAs: its key tiles times the CTAs sharing each one
    tiles = nk * splits
    unit = block // HALVES
    half = block % HALVES
    kv_head = unit // tiles
    # a split group already starts every head's heaviest causal tiles first; rounds on top of it measured slower
    if cutlass.const_expr(diagonal_offset is not None and splits == 1):
        # causal key tiles shrink with their index: hand out a chunk of every head's tiles before the next chunk of any, so
        # the long tiles of the last heads do not start at the end of the launch
        grid = cute.arch.grid_dim()
        use_rounds = grid[0] * grid[2] <= ROUNDS_MAX_CTAS
        if cutlass.const_expr(ordered):
            use_rounds = use_rounds | (tiles <= ROUNDS_MAX_ORDERED_TILES)
        # branch, not select: the divisions below slow the head-major launches measurably
        if use_rounds:
            heads = grid[0] // (tiles * HALVES)
            chunk = (tiles + CAUSAL_ROUNDS - 1) // CAUSAL_ROUNDS
            full = tiles // chunk
            kv_head = _select_i32(
                unit < full * chunk * heads,
                (unit % (chunk * heads)) // chunk,
                (unit - full * chunk * heads) // cute.math.max(tiles - full * chunk, cutlass.Int32(1)),
            )
    slab = cutlass.Array(cutlass.Uint8, SMEM_BYTES, alignment=1024, space=cutlass.AddressSpace.smem)
    bars = _bars(slab)
    ticket = _view(slab, TICKET, cutlass.Int32, 4)
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    if warp == 0:
        if prims.elect_sync():
            for i in cutlass.range_constexpr(len(bars)):
                for stage in cutlass.range_constexpr(bars[i].stages):
                    bars[i][stage].init()
            # the head's ticket (one per half) hands out key tiles in start order: a CTA only waits for tiles of CTAs already
            # running
            per_half = turns.shape[2] // HALVES
            counter = turns.iterator.raw_ptr() + (
                cutlass.Int64(batch) * cutlass.Int64(turns.stride[0])
                + cutlass.Int64(kv_head) * cutlass.Int64(RATIO) * cutlass.Int64(turns.stride[1])
                + cutlass.Int64(half * per_half + per_half - 1) * cutlass.Int64(turns.stride[2])
            )
            claimed = prims.atomicrmw(prims.AtomicOp.ADD, counter, cutlass.Int32(1))
            ticket[0] = cutlass.Int32(claimed)
    prims.fence_mbarrier_init()
    prims.barrier_cta_sync()
    # ``splits`` CTAs share a key tile, each walking ``group`` of its query heads. Claims run key-tile-major, so a query
    # head's key tiles are still claimed in index order and the ordered relay waits only on CTAs already running.
    group = RATIO // splits
    claim = ticket[0]
    kv_tile = claim // splits
    split = claim % splits
    head0 = kv_head * RATIO + split * group
    plane = batch * splits + split
    wg = warp // cute.arch.WARPS_PER_WARPGROUP
    tid = cute.arch.thread_idx()[0] % cute.arch.THREADS_PER_WARPGROUP
    if wg == 0:
        prims.setmaxregister(PRODUCER_REGS, prims.SetMaxRegisterAction.DECREASE)
        if warp == 0:
            _producer(slab, bars, k_desc, v_desc, q_desc, do_desc, kv_tile, kv_head, head0, batch, sq, dtype, diagonal_offset, group)
        if warp == 1:
            _relay(slab, bars, dq_desc, turns, kv_tile, head0, half, batch, sq, tid % cute.arch.WARP_SIZE, diagonal_offset, ordered, group, store_first)
        if warp == 2:
            _stats_loader(slab, bars, lse, delta, kv_tile, head0, batch, sq, tid % cute.arch.WARP_SIZE, diagonal_offset, group)
    else:
        prims.setmaxregister(CONSUMER_REGS, prims.SetMaxRegisterAction.INCREASE)
        _consumer(
            slab,
            bars,
            wg - 1,
            tid,
            lse,
            delta,
            dk_desc,
            dv_desc,
            kv_tile,
            kv_head,
            head0,
            plane,
            half,
            batch,
            sq,
            skv,
            scale,
            dtype,
            diagonal_offset,
            group,
            splits,
        )


bprop_sm90_kernel.set_name_prefix("cudnn", remove_cutlass_symbol=True)


@cute.jit
def bprop_host(
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    do: cute.Tensor,
    lse: cute.Tensor,
    delta: cute.Tensor,
    dq_accum: cute.Tensor,
    turns: cute.Tensor,
    dk: cute.Tensor,
    dv: cute.Tensor,
    scale: cutlass.Float32,
    diagonal_offset: cutlass.Constexpr,
    ordered: cutlass.Constexpr,
    stream: cuda.CUstream,
    splits: cutlass.Constexpr = 1,
    dk_part: cute.Tensor = None,
    dv_part: cute.Tensor = None,
    store_first: cutlass.Constexpr = False,
):
    """``splits`` > 1 divides every key-value head's query-head group across that many CTAs; they store fp32 dK / dV partial
    planes ``(batch * splits, S_kv, H_kv, D)`` for a fold, in place of ``dk`` / ``dv``."""
    if cutlass.const_expr(q.element_type not in (cutlass.BFloat16, cutlass.Float16)):
        raise ValueError("the Hopper backward kernel requires BF16 / FP16")
    if cutlass.const_expr(q.shape[3] != DQK or k.shape[3] != DQK or v.shape[3] != DV or do.shape[3] != DV or q.shape[2] != k.shape[2] * RATIO):
        raise ValueError("the Hopper backward kernel requires its configured head dimension and head ratio")
    if cutlass.const_expr(RATIO % splits != 0):
        raise ValueError("the query-head group split must divide the head ratio")
    nk = (k.shape[1] + OWNED_ROWS - 1) // OWNED_ROWS
    if cutlass.const_expr(splits > 1):
        dk_map, dv_map = _tensor_map_f32(dk_part), _tensor_map_f32(dv_part)
    else:
        dk_map, dv_map = _tensor_map(dk, STEP_ROWS), _tensor_map(dv, STEP_ROWS)
    bprop_sm90_kernel(
        _tensor_map(q, STEP_ROWS),
        _tensor_map(k, OWNED_ROWS),
        _tensor_map(v, OWNED_ROWS),
        _tensor_map(do, STEP_ROWS),
        dk_map,
        dv_map,
        _tensor_map_f32(dq_accum),
        lse,
        delta,
        turns,
        q.shape[1],
        k.shape[1],
        scale,
        q.element_type,
        diagonal_offset,
        ordered,
        splits,
        store_first,
    ).launch(grid=(nk * HALVES * splits * k.shape[2], 1, q.shape[0]), block=(THREADS, 1, 1), stream=stream, min_blocks_per_mp=1)
