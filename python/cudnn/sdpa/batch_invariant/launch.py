# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# The capacities, the body choice and the launch sequence are adapted from FlashInfer's
# flashinfer/attention/batch_invariant/engine.py (2464c35d8): ``FixedLaunch``, ``default_config``, ``hw_row_max_enabled``,
# ``SWAPS_MAX_ROWS``, ``GATHER_PAGE_MAX`` and ``_run_attention_validated``; the kernel names from
# flashinfer/attention/batch_invariant/blocks/compile.py and swaps/compile.py.

"""The fixed launch of the batch-invariant attention class behind a graph.

A graph is built once for its declared extents and executed for any batch within them, with the batch's lengths,
offsets and page tables on the device. :class:`FixedGraphLaunch` therefore fixes, at build, everything a launch bakes in
-- the kernels, the launch grid (one CTA per SM), the capacities of the plan's tables and the workspace that holds them
-- and every execute runs three kernels on the caller's stream:

1. the planner (``device_plan.DevicePlan``), which writes the batch's plan and every request's origins into the tables
   and the null rows into the outputs;
2. the attention kernel, which walks the planned units and reads its unit count from the counts table: the swap-AB
   body (``swaps``) when every unit has at most ``SWAPS_MAX_ROWS`` live rows -- in its gather placement over a pool of
   small pages --, else the row body (``blocks``); a placement chosen at build (:func:`body_of`);
3. the split-KV fixup (``fixup``), which folds the split groups the attention kernel left to it.

Each launches as a programmatic dependent of the kernel before it on the stream -- the planner of the caller's
preceding kernel, as FlashInfer launches its attention kernel -- so its launch overlaps that kernel's tail; each waits
for that grid before it reads what the grid writes.

No host memory is read, no device memory is allocated and nothing is synchronized: the workspace is the caller's
(:attr:`FixedGraphLaunch.workspace_bytes`) and every launch takes raw device addresses. The tables are placements, so
the bits of every row are those of FlashInfer's batch-invariant wrappers on the same inputs.

Ports. Q, K and V are token axes the kernels' TMA descriptors read (``(D, heads, tokens)`` and ``(D, tokens, heads,
pages)``); O and Stats are rows ``(token, head)`` the kernels store to, row ``t * Hq + h`` of a port at
``t * tok_stride + h * head_stride`` (each O row ``D`` contiguous elements). A request's first token on each port is
its origin (``device_plan``).
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Dict, Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, Uint8

from . import _jit as jit
from .plan import COUNT_FIELDS, DESC_FIELDS, GROUP_FIELDS, INKERNEL_MAX_ROWS, MASK_SUFFIX, WIDE_SPLIT_SM_FRACTION, om_in_tmem, ws_row
from .spec import MASK_CAUSAL, MASK_NON_CAUSAL, TILE_KEYS, check_mask_mode, chunk_len

#: Ring depth of the row body per head dim (FlashInfer's ``DEFAULT_RING``).
DEFAULT_RING = {64: 4, 128: 4, 256: 2}
#: The unit capacity of a fixed launch is at least this many units per SM: room for the split kind of the batches that
#: leave the machine underfilled.
GRAPH_UNIT_WAVES = 32
#: The fixup launch of a prefill-shaped launch: about this many blocks per SM.
FIXUP_BLOCKS_PER_SM = 8
#: Upper bound of the unit table's share of the workspace (the unit capacity beyond ``GRAPH_UNIT_WAVES`` per SM).
DESC_BYTES_MAX = 64 << 20
#: Upper bound of the split partials' share of the workspace. A batch whose split plan needs more runs every tile fused
#: (a placement: the same bits).
PARTIALS_BYTES_MAX = 256 << 20
#: Head dims at which the parts that have it take a tile's row maximum from the TMEM load (FlashInfer's
#: ``HW_ROW_MAX_MAX_D``): a placement, carried by the kernel's name.
HW_ROW_MAX_MAX_D = 128
#: CTAs of the planner launch that write null rows (beside the planning CTA).
NULL_ROW_CTAS_MAX = 64
#: Units of at most this many live rows run the swap-AB body (FlashInfer's ``SWAPS_MAX_ROWS``: keys on the MMA M axis, the
#: rows on an 8-wide N); wider units keep the row body. A placement: every body stores the same bits.
SWAPS_MAX_ROWS = 8
#: Head dims the swap-AB body implements.
SWAPS_DIMS = (64, 128, 256)
#: Per head dim: a paged pool of at most this many keys per page runs the swap-AB body's gather placement (FlashInfer's
#: ``GATHER_PAGE_MAX``: gather warps copy V and part of K through the page table beside the K boxes).
GATHER_PAGE_MAX = {64: 2, 128: 4, 256: 4}
#: The attention kernel of a launch: the row body, the swap-AB body, or the swap-AB body's gather placement.
BODY_ROW, BODY_SWAPS, BODY_GATHER = "row", "swaps", "gather"
_ALIGN = 256


def hw_row_max_enabled(cc, D: int) -> bool:
    """Whether the row body takes a tile's row maximum from the TMEM load (``tcgen05.ld.red``): the parts that have the
    instruction (cc 10.3 / 10.7) at ``D <= HW_ROW_MAX_MAX_D``. The maximum is exact either way, so this is a placement."""
    return D <= HW_ROW_MAX_MAX_D and cc[0] == 10 and cc[1] >= 3


def _align(n: int) -> int:
    return -(-n // _ALIGN) * _ALIGN


def rows_per_unit(shape: "LaunchShape") -> int:
    """The live rows of a launch's widest unit: one Q tile's tokens (at most the query tokens of one request) times the group."""
    per_request = max(0, min(shape.max_q_per_request, shape.max_rows))
    return max(1, min(shape.tpt, per_request) * shape.g)


def body_of(shape: "LaunchShape") -> str:
    """The attention kernel of a launch, fixed at build like FlashInfer's ``FixedLaunch``: the swap-AB body when every unit of
    every batch has at most ``SWAPS_MAX_ROWS`` live rows (a decode-shaped graph), in its gather placement over a paged pool of
    small pages, else the row body."""
    if shape.D not in SWAPS_DIMS or rows_per_unit(shape) > SWAPS_MAX_ROWS:
        return BODY_ROW
    if not shape.ragged_kv and shape.page <= GATHER_PAGE_MAX[shape.D]:
        return BODY_GATHER
    return BODY_SWAPS


@dataclass(frozen=True)
class LaunchShape:
    """What a fixed launch is built for: the class (head dim, heads, mask mode, sinks), the KV layout and the extents
    every batch of the graph stays within.

    ``batch`` request slots; ``max_rows`` packed query tokens at most; ``max_q_per_request`` the query tokens of one
    request at most; ``decode_q_len`` the query tokens of every request when the graph fixes them (a dense query without
    per-request lengths), else None; ``page`` the KV page size (``TILE_KEYS`` for a packed token axis); ``max_kv`` the
    keys of one request at most."""

    D: int
    Hq: int
    Hkv: int
    batch: int
    max_rows: int
    max_q_per_request: int
    decode_q_len: Optional[int]
    page: int
    ragged_kv: bool
    max_kv: int
    mask_mode: str
    sinks: bool
    sm_count: int
    cc: tuple

    @property
    def g(self) -> int:
        return self.Hq // self.Hkv

    @property
    def tpt(self) -> int:
        return 128 // self.g


class Capacities:
    """The tables and grids of a fixed launch, from :class:`LaunchShape` alone: FlashInfer's ``FixedLaunch`` sizing,
    with the unit table and the split partials sized for the largest split plan of the declared extents (a batch whose
    split plan does not fit runs every tile fused: the same bits), and the planner's sort range."""

    def __init__(self, shape: LaunchShape):
        from .blocks.operands import om_scratch_blocks
        from .device_plan import SORT_BUCKETS
        from .fixup import MAX_GRID_Y, THREADS, wide_vec

        sm, tpt, g = shape.sm_count, shape.tpt, shape.g
        per_request = max(0, min(shape.max_q_per_request, shape.max_rows))
        # the Q tiles of any split of max_rows tokens over the request slots: every request rounds up at most once and holds
        # per_request tokens at most
        tiles = -(-shape.max_rows // tpt) + shape.batch - 1 if shape.max_rows else 0
        tiles = min(tiles, shape.batch * -(-per_request // tpt))
        fused_units = shape.Hkv * tiles
        self.rows_max = rows_per_unit(shape)
        self.body = body_of(shape)
        swaps = self.body != BODY_ROW
        # the largest split plan of the declared extents (device_plan.DevicePlan.split): every split tile has one unit per
        # chunk and one partial row per row and chunk; narrow tiles (at most INKERNEL_MAX_ROWS rows) split while the batch
        # has fewer than 2 x SM tiles (every narrow tile when O_m is off TMEM), wide ones below SM / WIDE_SPLIT_SM_FRACTION
        chunks = max(1, -(-shape.max_kv // chunk_len(shape.D)) if shape.max_kv else 1)
        narrow_tiles = min(fused_units, 2 * sm - 1) if om_in_tmem(shape.D) or swaps else fused_units
        wide_tiles = min(fused_units, (sm - 1) // WIDE_SPLIT_SM_FRACTION) if self.rows_max > INKERNEL_MAX_ROWS else 0
        split_units = max(narrow_tiles, wide_tiles) * chunks
        split_rows = max(narrow_tiles * min(INKERNEL_MAX_ROWS, self.rows_max), wide_tiles * self.rows_max) * chunks
        self.unit_cap = max(1, fused_units, GRAPH_UNIT_WAVES * sm, min(split_units, DESC_BYTES_MAX // (4 * DESC_FIELDS)))
        self.group_cap = max(1, fused_units)
        self.fixup_cap = min(fused_units, self.unit_cap // 2)
        self.grid = max(1, min(sm, self.unit_cap))
        rows_per_block = THREADS // (shape.D // wide_vec(shape.D))
        if shape.decode_q_len is not None:
            self.fixup_grid_y = max(1, min(self.fixup_cap, MAX_GRID_Y))
        else:
            row_blocks = max(1, -(-self.rows_max // rows_per_block))
            self.fixup_grid_y = max(1, min(self.fixup_cap, max(1, FIXUP_BLOCKS_PER_SM * sm // row_blocks)))
        # the split partials, bounded by PARTIALS_BYTES_MAX
        self.row_budget = max(1, min(split_rows, PARTIALS_BYTES_MAX // (4 * ws_row(shape.D))))
        # whether a batch's split plan can overflow a capacity (the unit table or the partials held below the largest split
        # plan): only then does the planner total the split plan before it writes the tables (every group fits group_cap,
        # and the fixup groups of a plan within unit_cap fit fixup_cap: a split tile has two units or more)
        self.capped = split_units > self.unit_cap or split_rows > self.row_budget
        # O_m off TMEM (the row body at D = 256): a per-CTA scratch; the swap-AB body keeps O_m in TMEM
        self.scratch_floats = self.grid * om_scratch_blocks(shape.D) * 128 * shape.D if om_scratch_blocks(shape.D) and not swaps else 1
        self.null_ctas = max(1, min(shape.batch, NULL_ROW_CTAS_MAX))
        # the planner's unit sort: a unit's KV tile count (at most max_kv's), shifted to fit SORT_BUCKETS buckets
        max_key = -(-max(0, shape.max_kv) // TILE_KEYS)
        self.key_shift = 0
        while max_key >> self.key_shift >= SORT_BUCKETS:
            self.key_shift += 1
        self.n_buckets = (max_key >> self.key_shift) + 1


class WorkspaceLayout:
    """Byte offsets of a fixed launch's sections inside the caller's workspace, each 256-byte aligned."""

    def __init__(self, shape: LaunchShape, caps: Capacities):
        from .device_plan import SCRATCH_WORDS_PER_REQUEST

        sizes = (
            ("counts", 4 * COUNT_FIELDS),
            ("desc", 4 * caps.unit_cap * DESC_FIELDS),
            ("groups", 4 * caps.group_cap * GROUP_FIELDS),
            ("fixups", 4 * max(1, caps.fixup_cap) * GROUP_FIELDS),
            ("counters", 4 * caps.group_cap),
            ("kv_indptr", 4 * (shape.batch + 1)),
            ("kv_indptr_v", 4 * (shape.batch + 1)),
            ("obase", 4 * max(1, shape.batch)),
            ("lbase", 4 * max(1, shape.batch)),
            ("plan_scratch", 4 * (SCRATCH_WORDS_PER_REQUEST * shape.batch + 1)),
            ("unused", 16),
            ("om_scratch", 4 * caps.scratch_floats),
            ("partials", 4 * caps.row_budget * ws_row(shape.D)),
        )
        self.offsets: Dict[str, int] = {}
        self.sizes: Dict[str, int] = {}
        at = 0
        for name, nbytes in sizes:
            self.offsets[name] = at
            self.sizes[name] = nbytes
            at += _align(nbytes)
        self.total = at


# ---------------------------------------------------------------------------------------------- pointer entries


@cute.jit
def row_tensor(dtype, addr: Int64, align: cutlass.Constexpr, heads: Int32, hs: Int64, ts: Int64, tokens: Int32, D):
    """A port's rows as the kernels index them: row ``t * heads + h`` is head ``h`` of token ``t``, at
    ``t * ts + h * hs``; with ``D`` (O) each row has ``D`` contiguous elements, without it (Stats) one."""
    ptr = cute.make_ptr(dtype, addr, cute.AddressSpace.gmem, assumed_align=align)
    if cutlass.const_expr(D is None):
        return cute.make_tensor(ptr, cute.make_layout(((heads, tokens),), stride=((hs, ts),)))
    return cute.make_tensor(
        ptr,
        cute.make_layout(((heads, tokens), D), stride=((cute.assume(hs, divby=8), cute.assume(ts, divby=8)), 1)),
    )


def _vec(dtype, addr, n, align):
    return cute.make_tensor(cute.make_ptr(dtype, addr, cute.AddressSpace.gmem, assumed_align=align), cute.make_layout((n,), stride=(1,)))


class BodyEntry:
    """The attention kernel (the row body, or with ``swaps`` the swap-AB body) behind raw device addresses: the tensors of
    its operands, built in the trace with the shapes, strides, divisibilities and alignments the body's TMA and stores
    assume, then the body's own ``__call__``. Both bodies read the same tables; the swap-AB body keeps O_m in TMEM (no
    scratch) and takes K's page-table rows from the descriptors (no K ``kv_indptr``)."""

    def __init__(self, body, D: int, page: int, ragged: bool, swaps: bool = False):
        self.body, self.D, self.page, self.ragged, self.swaps = body, D, page, ragged, swaps

    @cute.jit
    def __call__(
        self,
        q_addr: Int64,
        q_head_stride: Int64,
        q_tok_stride: Int64,
        Hq: Int32,
        total_q: Int32,
        k_addr: Int64,
        v_addr: Int64,
        kv_tok_stride: Int64,
        kv_head_stride: Int64,
        kv_page_stride: Int64,
        k_tok: Int32,
        v_tok: Int32,
        Hkv: Int32,
        num_pages: Int32,
        o_addr: Int64,
        o_hs: Int64,
        o_ts: Int64,
        o_tokens: Int32,
        lse_addr: Int64,
        l_hs: Int64,
        l_ts: Int64,
        l_tokens: Int32,
        sink_addr: Int64,
        sink_n: Int32,
        ws_addr: Int64,
        ws_n: Int64,
        scratch_addr: Int64,
        scratch_n: Int32,
        groups_addr: Int64,
        groups_n: Int32,
        counters_addr: Int64,
        counters_n: Int32,
        desc_addr: Int64,
        desc_n: Int32,
        indptr_addr: Int64,
        indptr_v_addr: Int64,
        indptr_n: Int32,
        k_indices_addr: Int64,
        v_indices_addr: Int64,
        indices_n: Int32,
        obase_addr: Int64,
        lbase_addr: Int64,
        batch: Int32,
        unused_addr: Int64,
        c: Float32,
        nc: Float32,
        window_left: Int32,
        counts_addr: Int64,
        grid: Int32,
        lse_mode: Int32,
        stream: cuda.CUstream,
    ):
        D = self.D
        mQ = cute.make_tensor(
            cute.make_ptr(BFloat16, q_addr, cute.AddressSpace.gmem, assumed_align=16),
            cute.make_layout((D, Hq, total_q), stride=(1, cute.assume(q_head_stride, divby=8), cute.assume(q_tok_stride, divby=8))),
        )
        # a ragged K / V axis is one page of every token of its buffer: K's and V's own extents
        k_page, v_page = k_tok, v_tok
        if cutlass.const_expr(not self.ragged):
            k_page, v_page = self.page, self.page
        strides = (1, cute.assume(kv_tok_stride, divby=8), cute.assume(kv_head_stride, divby=8), cute.assume(kv_page_stride, divby=8))
        mK = cute.make_tensor(
            cute.make_ptr(BFloat16, k_addr, cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((D, k_page, Hkv, num_pages), stride=strides)
        )
        mV = cute.make_tensor(
            cute.make_ptr(BFloat16, v_addr, cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((D, v_page, Hkv, num_pages), stride=strides)
        )
        mO = row_tensor(BFloat16, o_addr, 16, Hq, o_hs, o_ts, o_tokens, D)
        mLse = row_tensor(Float32, lse_addr, 4, Hq, l_hs, l_ts, l_tokens, None)
        mSink = _vec(Float32, sink_addr, sink_n, 4)
        mWs = _vec(Float32, ws_addr, ws_n, 16)
        mGroups = cute.make_tensor(
            cute.make_ptr(Int32, groups_addr, cute.AddressSpace.gmem, assumed_align=4),
            cute.make_layout((groups_n, GROUP_FIELDS), stride=(GROUP_FIELDS, 1)),
        )
        mCounters = _vec(Int32, counters_addr, counters_n, 4)
        mDesc = cute.make_tensor(
            cute.make_ptr(Int32, desc_addr, cute.AddressSpace.gmem, assumed_align=16),
            cute.make_layout((desc_n, DESC_FIELDS), stride=(DESC_FIELDS, 1)),
        )
        mKvIndptrV = _vec(Int32, indptr_v_addr, indptr_n, 4)
        mKIndices = _vec(Int32, k_indices_addr, indices_n, 4)
        mVIndices = _vec(Int32, v_indices_addr, indices_n, 4)
        mObase = _vec(Int32, obase_addr, batch, 4)
        mLbase = _vec(Int32, lbase_addr, batch, 4)
        mCounts = _vec(Int32, counts_addr, Int32(COUNT_FIELDS), 4)
        if cutlass.const_expr(self.swaps):
            self.body(
                mQ,
                mK,
                mV,
                mO,
                mLse,
                mSink,
                mWs,
                mGroups,
                mCounters,
                mDesc,
                mKIndices,
                mKvIndptrV,
                mVIndices,
                mObase,
                mLbase,
                c,
                nc,
                window_left,
                Int32(0),
                mCounts,
                grid,
                lse_mode,
                stream,
            )
        else:
            self.body(
                mQ,
                mK,
                mV,
                _vec(Uint8, unused_addr, Int32(1), 1),
                _vec(Uint8, unused_addr, Int32(1), 1),
                mO,
                mLse,
                mSink,
                mWs,
                _vec(Float32, scratch_addr, scratch_n, 16),
                mGroups,
                mCounters,
                mDesc,
                _vec(Int32, indptr_addr, indptr_n, 4),
                mKvIndptrV,
                mKIndices,
                mVIndices,
                mObase,
                mLbase,
                c,
                nc,
                Float32(1.0),
                window_left,
                Int32(0),
                mCounts,
                grid,
                lse_mode,
                stream,
            )


class FixupEntry:
    """The split-KV fixup behind raw device addresses."""

    def __init__(self, fixup, D: int):
        self.fixup, self.D = fixup, D

    @cute.jit
    def __call__(
        self,
        ws_addr: Int64,
        ws_n: Int64,
        o_addr: Int64,
        o_hs: Int64,
        o_ts: Int64,
        o_tokens: Int32,
        lse_addr: Int64,
        l_hs: Int64,
        l_ts: Int64,
        l_tokens: Int32,
        sink_addr: Int64,
        sink_n: Int32,
        fixups_addr: Int64,
        fixups_n: Int32,
        obase_addr: Int64,
        lbase_addr: Int64,
        batch: Int32,
        c: Float32,
        nc: Float32,
        window_left: Int32,
        Hq: Int32,
        counts_addr: Int64,
        grid_y: Int32,
        max_rows: Int32,
        lse_mode: Int32,
        stream: cuda.CUstream,
    ):
        self.fixup(
            _vec(Float32, ws_addr, ws_n, 16),
            row_tensor(BFloat16, o_addr, 16, Hq, o_hs, o_ts, o_tokens, self.D),
            row_tensor(Float32, lse_addr, 4, Hq, l_hs, l_ts, l_tokens, None),
            _vec(Float32, sink_addr, sink_n, 4),
            cute.make_tensor(
                cute.make_ptr(Int32, fixups_addr, cute.AddressSpace.gmem, assumed_align=4),
                cute.make_layout((fixups_n, GROUP_FIELDS), stride=(GROUP_FIELDS, 1)),
            ),
            _vec(Int32, obase_addr, batch, 4),
            _vec(Int32, lbase_addr, batch, 4),
            c,
            nc,
            Float32(1.0),
            window_left,
            Hq,
            Int32(0),
            _vec(Int32, counts_addr, Int32(COUNT_FIELDS), 4),
            grid_y,
            max_rows,
            lse_mode,
            stream,
        )


def row_body_name(D: int, g: int, page: int, kv_slots: int, ragged: bool, hw_rowmax: bool, cap: int, mask_mode: str, sinks: bool) -> str:
    """The row body's kernel name: its static identity (the ring, the page path, the row-maximum placement, the
    shared-memory capacity, the mask mode, the sink member), with ``_cg`` for the fixed launch's counts table and
    ``_pdl`` for its launch as the planner's programmatic dependent."""
    from .blocks.operands import run_pages, split_pages

    return jit.sanitize_symbol_name(
        f"attn_d{D}_g{g}_p{page}_s{kv_slots}_w1"
        + ("_rg" if ragged else "")
        + ("_sp" if split_pages(page, ragged) else "")
        + ("r" if run_pages(page, ragged) else "")
        + ("_hwm" if hw_rowmax else "")
        + (f"_c{cap >> 10}" if cap else "")
        + MASK_SUFFIX[check_mask_mode(mask_mode)]
        + ("_sink" if sinks else "")
        + "_cg_pdl"
    )


def _compile_body(entry: BodyEntry, name: str, device: int):
    def compile_fn():
        i32, i64, f32 = Int32(0), Int64(0), Float32(0.0)
        args = (
            (i64, i64, i64, i32, i32)  # Q
            + (i64, i64, i64, i64, i64, i32, i32, i32, i32)  # K, V
            + (i64, i64, i64, i32) * 2  # O, LSE
            + (i64, i32)  # sinks
            + (i64, i64, i64, i32, i64, i32, i64, i32, i64, i32, i64, i64, i32)  # ws, scratch, groups, counters, desc, K / V kv_indptr
            + (i64, i64, i32, i64, i64, i32)  # K / V page tables, O / Stats origins
            + (i64, f32, f32, i32, i64, i32, i32)
        )
        return jit.compile_kernel(entry, *args, cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False), name=name, device=device)

    return jit.build_and_load(name, compile_fn, device)


@functools.cache
def compiled_row_body(D: int, g: int, page: int, ragged: bool, hw_rowmax: bool, cap: int, mask_mode: str, sinks: bool, device: int):
    """The row body of a fixed launch for CUDA ordinal ``device`` (FlashInfer's default ring, one softmax warpgroup),
    behind :class:`BodyEntry`."""
    from .blocks.kernel import AttentionKernel

    slots = DEFAULT_RING[D]
    body = AttentionKernel(D, g, page, slots, 1, False, ragged, hw_rowmax, cap, mask_mode=mask_mode, sinks=sinks, fixed=True, tables_pdl=True)
    return _compile_body(BodyEntry(body, D, page, ragged), row_body_name(D, g, page, slots, ragged, hw_rowmax, cap, mask_mode, sinks), device)


def swaps_body_name(D: int, g: int, page: int, n_pad: int, ragged: bool, cap: int, mask_mode: str, sinks: bool, gather: bool) -> str:
    """The swap-AB body's kernel name (FlashInfer's ``swaps.compile.kernel_name`` of a fixed launch's body), with ``_pdl`` for
    its launch as the planner's programmatic dependent."""
    from .blocks.operands import run_pages, split_pages
    from .swaps.operands import check_swaps_mask_mode

    return jit.sanitize_symbol_name(
        f"attn_swaps_d{D}_g{g}_p{page}_n{n_pad}"
        + ("_rg" if ragged else "")
        + ("_ga" if gather else "")
        + ("_sp" if split_pages(page, ragged) and not gather else "")
        + ("r" if run_pages(page, ragged) and not gather else "")
        + (f"_c{cap >> 10}" if cap else "")
        + MASK_SUFFIX[check_swaps_mask_mode(mask_mode)]
        + ("_sink" if sinks else "")
        + "_cg_pdl"
    )


@functools.cache
def compiled_swaps_body(D: int, g: int, page: int, n_pad: int, ragged: bool, cap: int, mask_mode: str, sinks: bool, gather: bool, device: int):
    """The swap-AB body (``gather``: its gather placement) of a fixed launch for CUDA ordinal ``device``, behind
    :class:`BodyEntry`."""
    from .swaps.kernel import SwapsKernel

    body = SwapsKernel(D, g, page, n_pad, ragged, cap, mask_mode=mask_mode, sinks=sinks, fixed=True, gather=gather, tables_pdl=True)
    name = swaps_body_name(D, g, page, n_pad, ragged, cap, mask_mode, sinks, gather)
    return _compile_body(BodyEntry(body, D, page, ragged, swaps=True), name, device)


@functools.cache
def compiled_fixup(D: int, g: int, mask_mode: str, sinks: bool, device: int):
    """The fixup of a fixed launch for CUDA ordinal ``device``, behind :class:`FixupEntry`."""
    from .fixup import SplitKVFixup, kernel_name

    name = kernel_name(D, g, mask_mode=mask_mode, sinks=sinks, fixed=True)
    entry = FixupEntry(SplitKVFixup(D, g, mask_mode=mask_mode, sinks=sinks, fixed=True), D)

    def compile_fn():
        i32, i64, f32 = Int32(0), Int64(0), Float32(0.0)
        args = (i64, i64) + (i64, i64, i64, i32) * 2 + (i64, i32, i64, i32, i64, i64, i32, f32, f32, i32, i32, i64, i32, i32, i32)
        return jit.compile_kernel(entry, *args, cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False), name=name, device=device)

    return jit.build_and_load(name, compile_fn, device)


@functools.cache
def compiled_planner(
    D: int,
    g: int,
    causal: bool,
    kv_kind: str,
    has_seq_q: bool,
    has_seq_kv: bool,
    sinks: bool,
    off64: tuple,
    smem_scratch: bool,
    threads: int,
    swaps: bool,
    capped: bool,
    device: int,
):
    """The planner kernel (``device_plan.DevicePlan``) for CUDA ordinal ``device``."""
    from .device_plan import DevicePlan

    name = jit.sanitize_symbol_name(
        f"attn_plan_d{D}_g{g}_{'c' if causal else 'nc'}_{kv_kind}_sq{int(has_seq_q)}_skv{int(has_seq_kv)}"
        + ("_sink" if sinks else "")
        + "_o"
        + "".join("8" if wide else "4" for wide in off64)
        + ("_smem" if smem_scratch else "_gmem")
        + f"_t{threads}"
        + ("_swaps" if swaps else "")
        + ("_capped" if capped else "")
    )
    planner = DevicePlan(D, g, causal, kv_kind, has_seq_q, has_seq_kv, sinks, off64, smem_scratch, threads, swaps, capped)

    def compile_fn():
        i32, i64 = Int32(0), Int64(0)
        origin = (i64, i32, i32, i32)
        args = (i32, i32, i32) + (i64, i32, i64, i32, i32, i32) + origin * 5
        args += (i32, i32, i32, i32, i32, i32, i64, i32, i32, i32) + (i64,) * 10 + (i64, i64, i64) * 2 + (i64, i32, i32)
        return jit.compile_kernel(planner, *args, cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False), name=name, device=device)

    return jit.build_and_load(name, compile_fn, device)


@dataclass(frozen=True)
class Origin:
    """A port's per-request first token: ``offsets[b] * scale // div`` when ``div > 0`` (ragged), else ``b * batch_tokens``."""

    offsets: int = 0
    scale: int = 1
    div: int = 0
    batch_tokens: int = 0

    def args(self) -> tuple:
        return (self.offsets, self.scale, self.div, self.batch_tokens)


@dataclass(frozen=True)
class Rows:
    """A port's rows: ``tokens`` tokens of ``Hq`` heads at ``t * tok_stride + h * head_stride``."""

    head_stride: int
    tok_stride: int
    tokens: int


@dataclass
class Operands:
    """The device addresses and extents of one execute (the graph's bound tensors and the caller's workspace)."""

    q: int
    q_head_stride: int
    q_tok_stride: int
    total_q: int
    k: int
    v: int
    kv_tok_stride: int
    kv_head_stride: int
    kv_page_stride: int
    k_tok: int
    v_tok: int
    num_pages: int
    k_table: int
    v_table: int
    table_n: int
    o: int
    o_rows: Rows
    lse: int
    lse_rows: Optional[Rows]
    sink: int
    seq_q: int
    seq_q_stride: int
    seq_kv: int
    seq_kv_stride: int
    S_q: int
    S_kv: int
    q_origin: Origin
    o_origin: Origin
    lse_origin: Origin
    kv_origin: Origin
    v_origin: Origin
    workspace: int


class FixedGraphLaunch:
    """The kernels, capacities and workspace layout of one graph's launch (see the module docstring)."""

    def __init__(
        self,
        shape: LaunchShape,
        device: int,
        *,
        has_seq_q: bool,
        has_seq_kv: bool,
        off64: tuple,
        c: float,
        window_left: int,
        lse_mode: int,
    ):
        from .blocks.operands import arch_smem_cap
        from .device_plan import KV_PAGED, KV_TOKENS, SMEM_REQUESTS, THREADS, THREADS_SMALL

        assert shape.mask_mode in (MASK_CAUSAL, MASK_NON_CAUSAL), shape.mask_mode
        self.shape, self.device = shape, device
        self.caps = Capacities(shape)
        self.layout = WorkspaceLayout(shape, self.caps)
        self.c, self.window_left, self.lse_mode = c, window_left, lse_mode
        cap = arch_smem_cap(device)
        if self.caps.body == BODY_ROW:
            hwm = hw_row_max_enabled(shape.cc, shape.D)
            self.attention = compiled_row_body(shape.D, shape.g, shape.page, shape.ragged_kv, hwm, cap, shape.mask_mode, shape.sinks, device)
        else:
            from .swaps.operands import n_pad_for

            n_pad = n_pad_for(self.caps.rows_max)
            gather = self.caps.body == BODY_GATHER
            self.attention = compiled_swaps_body(shape.D, shape.g, shape.page, n_pad, shape.ragged_kv, cap, shape.mask_mode, shape.sinks, gather, device)
        self.fixup = compiled_fixup(shape.D, shape.g, shape.mask_mode, shape.sinks, device) if self.caps.fixup_cap else None
        kv_kind = KV_TOKENS if shape.ragged_kv else KV_PAGED
        self.planner = compiled_planner(
            shape.D,
            shape.g,
            shape.mask_mode == MASK_CAUSAL,
            kv_kind,
            has_seq_q,
            has_seq_kv,
            shape.sinks,
            tuple(off64),
            shape.batch <= SMEM_REQUESTS,
            THREADS_SMALL if self.caps.group_cap // shape.Hkv <= THREADS_SMALL else THREADS,  # every Q tile row in one batch
            self.caps.body != BODY_ROW,
            self.caps.capped,
            device,
        )

    @property
    def workspace_bytes(self) -> int:
        return self.layout.total

    def execute(self, ops: Operands, stream: int) -> None:
        shape, caps, lay = self.shape, self.caps, self.layout
        at = {name: ops.workspace + off for name, off in lay.offsets.items()}
        s = cuda.CUstream(stream)
        unused = at["unused"]
        lse = ops.lse if self.lse_mode else unused
        lse_rows = ops.lse_rows if self.lse_mode and ops.lse_rows is not None else Rows(1, 1, 1)
        sink = ops.sink if shape.sinks else unused
        o_rows = ops.o_rows
        Hq, Hkv, B = shape.Hq, shape.Hkv, shape.batch
        self.planner(
            B,
            Hq,
            Hkv,
            ops.seq_q,
            ops.seq_q_stride,
            ops.seq_kv,
            ops.seq_kv_stride,
            ops.S_q,
            ops.S_kv,
            *ops.q_origin.args(),
            *ops.o_origin.args(),
            *ops.lse_origin.args(),
            *ops.kv_origin.args(),
            *ops.v_origin.args(),
            shape.page,
            self.window_left,
            shape.sm_count,
            caps.unit_cap,
            caps.group_cap,
            caps.fixup_cap,
            caps.row_budget,
            caps.grid,
            caps.key_shift,
            caps.n_buckets,
            at["plan_scratch"],
            at["counts"],
            at["desc"],
            at["groups"],
            at["fixups"],
            at["counters"],
            at["kv_indptr"],
            at["kv_indptr_v"],
            at["obase"],
            at["lbase"],
            ops.o,
            o_rows.head_stride,
            o_rows.tok_stride,
            lse,
            lse_rows.head_stride,
            lse_rows.tok_stride,
            sink,
            self.lse_mode,
            caps.null_ctas,
            s,
        )
        if ops.total_q == 0:
            return
        ws_floats = max(1, lay.sizes["partials"] // 4)
        self.attention(
            ops.q,
            ops.q_head_stride,
            ops.q_tok_stride,
            Hq,
            ops.total_q,
            ops.k,
            ops.v,
            ops.kv_tok_stride,
            ops.kv_head_stride,
            ops.kv_page_stride,
            ops.k_tok,
            ops.v_tok,
            Hkv,
            ops.num_pages,
            ops.o,
            o_rows.head_stride,
            o_rows.tok_stride,
            max(1, o_rows.tokens),
            lse,
            lse_rows.head_stride,
            lse_rows.tok_stride,
            max(1, lse_rows.tokens),
            sink,
            Hq if shape.sinks else 1,
            at["partials"],
            ws_floats,
            at["om_scratch"],
            caps.scratch_floats,
            at["groups"],
            caps.group_cap,
            at["counters"],
            caps.group_cap,
            at["desc"],
            caps.unit_cap,
            at["kv_indptr"],
            at["kv_indptr_v"],
            B + 1,
            ops.k_table or unused,
            ops.v_table or unused,
            max(1, ops.table_n),
            at["obase"],
            at["lbase"],
            max(1, B),
            unused,
            self.c,
            -self.c,
            self.window_left,
            at["counts"],
            caps.grid,
            self.lse_mode,
            s,
        )
        if self.fixup is not None:
            self.fixup(
                at["partials"],
                ws_floats,
                ops.o,
                o_rows.head_stride,
                o_rows.tok_stride,
                max(1, o_rows.tokens),
                lse,
                lse_rows.head_stride,
                lse_rows.tok_stride,
                max(1, lse_rows.tokens),
                sink,
                Hq if shape.sinks else 1,
                at["fixups"],
                max(1, caps.fixup_cap),
                at["obase"],
                at["lbase"],
                max(1, B),
                self.c,
                -self.c,
                self.window_left,
                Hq,
                at["counts"],
                caps.fixup_grid_y,
                caps.rows_max,
                self.lse_mode,
                s,
            )
