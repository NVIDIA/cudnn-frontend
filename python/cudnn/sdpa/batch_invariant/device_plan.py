# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The plan of a fixed launch, built on the device from the batch's device-resident metadata.

A graph's sequence lengths, ragged offsets and page tables live on the device, and an execute never reads them back
(python/cudnn/AGENTS.md Rules 3 and 8). This kernel writes the tables the class's kernels read under a fixed launch --
the counts, the unit descriptors, the split groups, the fixup groups, the zeroed in-kernel fold counters, the request
offsets ``kv_indptr`` and every request's output and Stats origins -- into the caller's workspace, ahead of the attention
kernel on the same stream. It launches as a programmatic dependent of the stream's preceding kernel and waits for that
grid before it reads or writes global memory: the preceding kernel may write the lengths, or (the previous execute's
kernels) still read the tables.

The tables are placements: every unit decomposition, kind, order and capacity computes the same bits (R3), so this
planner is free to differ from the host planner's choices. It computes ``plan.build_array_plan``'s unit-kind rule over
the Q tiles of the batch (request, first token, KV head) and holds the plan to the launch's capacities by fusing every
tile when a split plan would not fit. The split groups and fixup groups are numbered in tile order. The units take
``build_array_plan``'s order -- longest first (by KV tiles), then waves of the walk in alternating direction -- from a
counting sort over the units' KV tile counts (``SORT_BUCKETS`` buckets; units of one bucket in arrival order). A plan of
at most one unit per walking CTA keeps tile order: no CTA has a second unit to order. The fields that reach the
arithmetic (a unit's request, rows, positions, chunk and tile range) are pure functions of the request's lengths, as in
every plan.

The planning CTA keeps the per-request arrays in shared memory when the batch has at most ``SMEM_REQUESTS`` request
slots (else in the workspace's ``plan_scratch``), and works in batches of one Q tile row per thread: a row is a
request's Q tile, whose ``Hkv`` tiles (one per KV head) share its geometry and kind. One thread per row computes them,
block scans number the row's units, groups and partial rows (``Hkv`` times one tile's), and the block then writes the
batch's units one per thread.

Origins. Every port has its own per-request first token, its *origin*: ``offsets[b] * scale // div`` for a ragged
port (int32 or int64 offsets), ``b * batch_tokens`` for a dense one. Q's origin goes into the descriptors
(``F_QBASE``), O's and Stats' into the tables the kernels store through (``mObase``, ``mLbase``).

Request ``b`` has ``q_len`` query tokens over ``kv_len`` keys. Under the causal class (bottom-right aligned) token ``i``
sits at ``p = kv_len - q_len + i``, so when ``kv_len < q_len`` the first ``q_len - kv_len`` tokens see no key: the
planner gives the request's units its remaining ``kv_len`` tokens (the same positions, so the same bits) and moves every
origin past the leading rows, which are null rows. A request without keys has only null rows. A null row holds the graph
API's empty-row values: O ``+0`` and Stats ``-inf``, or with sinks the head's sink logit (natural log; ``mul(sink, LOG2E)``
under ``stats_use_log2``). CTA 0 builds the tables; the other CTAs write the null rows.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, Uint32

from cudnn.sdpa.batch_invariant.fp_interface.cute import CuteF32

from .plan import (
    COUNT_FIELDS,
    DESC_FIELDS,
    F_CHUNK_HI,
    F_CHUNK_LO,
    F_GROUP,
    F_KVHEAD,
    F_KVLEN,
    F_KVPTR0,
    F_MODE,
    F_NPAGES,
    F_QBASE,
    F_QLEN,
    F_QTOK0,
    F_REQ,
    F_ROWS,
    F_SLOT,
    F_TILE_HI,
    F_TILE_LO,
    FUSE2_MIN_ROWS,
    G_CHUNK_LO,
    G_KVHEAD,
    G_KVLEN,
    G_NCHUNKS,
    G_QBASE,
    G_QLEN,
    G_QTOK0,
    G_REQ,
    G_ROWS,
    G_SLOT,
    GRID_LONG_TILES,
    GROUP_FIELDS,
    INKERNEL_MAX_CHUNKS,
    INKERNEL_MAX_CHUNKS_OF,
    INKERNEL_MAX_ROWS,
    N_FIXUP_GROUPS,
    N_GROUPS,
    N_UNITS,
    N_WALK,
    STREAM_SAT_FRACTION,
    WIDE_SPLIT_SM_FRACTION,
    om_in_tmem,
)
from .spec import LOG2E, TILE_KEYS, chunk_len

#: Threads of the planning CTA (and of every null-row CTA): ``THREADS_SMALL`` when the launch holds at most that many Q
#: tile rows (one batch of rows, fewer warps through every barrier), else ``THREADS``.
THREADS = 1024
THREADS_SMALL = 256
#: Per-request int32 words of the planner's scratch: the first Q tile, the planned query tokens, Q's origin, the KV
#: length, the request's ``kv_indptr`` entry (plus one word: the end of the first Q tiles).
SCRATCH_WORDS_PER_REQUEST = 5
#: Request slots up to which the planning CTA holds the per-request scratch in shared memory.
SMEM_REQUESTS = 2048
#: Buckets of the unit sort: a unit's KV tile count, shifted right by the launch's ``key_shift`` to fit.
SORT_BUCKETS = 4096
#: Per-row words the planning CTA stages for the unit writes of a batch of Q tile rows: the row's first unit within the
#: batch, its geometry and kind, the first split group, fixup group and partial row of its KV head 0 tile, the sorted
#: positions of that tile's first, middle and last units (KV head ``h``'s follow at ``h``, ``h * (chunks - 2)`` and
#: ``h``), and its request's planned query tokens, Q origin, KV length, ``kv_indptr`` entry and KV pages.
(
    _ST_UB,
    _ST_B,
    _ST_TOK0,
    _ST_ROWS,
    _ST_CLO,
    _ST_CHI,
    _ST_TLO,
    _ST_THI,
    _ST_KIND,
    _ST_GI,
    _ST_FI,
    _ST_SLOT,
    _ST_P_FIRST,
    _ST_P_MID,
    _ST_P_LAST,
    _ST_QLEN,
    _ST_QBASE,
    _ST_KVLEN,
    _ST_KVPTR,
    _ST_NPAGES,
) = range(20)
_STAGE_FIELDS = 20
#: A staged tile's kind: one unit over every chunk, a split group folded by the fixup kernel, or folded in-kernel.
_FUSED, _SPLIT_FIXUP, _SPLIT_INKERNEL = 0, 1, 2
#: KV layouts of the plan's ``kv_indptr``: a page table with one row per request, or a packed token axis.
KV_PAGED, KV_TOKENS = "paged", "tokens"
#: The ports with an origin, in the order of :class:`DevicePlan`'s ``off64`` flags.
PORTS = ("q", "o", "lse", "kv", "v")
_GROUP_ORDER = (G_SLOT, G_ROWS, G_CHUNK_LO, G_NCHUNKS, G_QTOK0, G_KVHEAD, G_KVLEN, G_QLEN, G_QBASE, G_REQ)


@cute.jit
def _block_exclusive_scan(v: Int32, s_warp: cute.Tensor, s_total: cute.Tensor, tidx: Int32, warps: cutlass.Constexpr):
    """``(exclusive prefix of v over the block's threads, the block's total)``. Every thread of the block calls it."""
    lane = tidx % 32
    warp = tidx // 32
    x = v
    for k in cutlass.range_constexpr(5):
        o = 1 << k
        y = cute.arch.shuffle_sync_up(x, o)
        if lane >= o:
            x = x + y
    if lane == 31:
        s_warp[warp] = x
    cute.arch.sync_threads()
    if warp == 0:
        w = Int32(0)
        if lane < warps:
            w = s_warp[lane]
        for k in cutlass.range_constexpr((warps - 1).bit_length()):
            o = 1 << k
            y = cute.arch.shuffle_sync_up(w, o)
            if lane >= o:
                w = w + y
        if lane < warps:
            s_warp[lane] = w
        if lane == warps - 1:
            s_total[0] = w
    cute.arch.sync_threads()
    before = Int32(0)
    if warp > 0:
        before = s_warp[warp - 1]
    total = s_total[0]
    cute.arch.sync_threads()
    return before + x - v, total


@cute.jit
def _block_exclusive_scan4(v0: Int32, v1: Int32, v2: Int32, v3: Int32, s_warp4: cute.Tensor, s_total: cute.Tensor, tidx: Int32, warps: cutlass.Constexpr):
    """:func:`_block_exclusive_scan` of four counters at once (one set of barriers): ``(b0, b1, b2, b3, t0, t1, t2, t3)``,
    the exclusive prefixes and the block's totals. ``s_warp4`` is ``(4, 32)``. Every thread of the block calls it."""
    lane = tidx % 32
    warp = tidx // 32
    x0, x1, x2, x3 = v0, v1, v2, v3
    for k in cutlass.range_constexpr(5):
        o = 1 << k
        y0 = cute.arch.shuffle_sync_up(x0, o)
        y1 = cute.arch.shuffle_sync_up(x1, o)
        y2 = cute.arch.shuffle_sync_up(x2, o)
        y3 = cute.arch.shuffle_sync_up(x3, o)
        if lane >= o:
            x0 = x0 + y0
            x1 = x1 + y1
            x2 = x2 + y2
            x3 = x3 + y3
    if lane == 31:
        s_warp4[0, warp] = x0
        s_warp4[1, warp] = x1
        s_warp4[2, warp] = x2
        s_warp4[3, warp] = x3
    cute.arch.sync_threads()
    if warp < 4:
        # warp i scans counter i's warp totals
        w = Int32(0)
        if lane < warps:
            w = s_warp4[warp, lane]
        for k in cutlass.range_constexpr((warps - 1).bit_length()):
            o = 1 << k
            y = cute.arch.shuffle_sync_up(w, o)
            if lane >= o:
                w = w + y
        if lane < warps:
            s_warp4[warp, lane] = w
        if lane == warps - 1:
            s_total[warp] = w
    cute.arch.sync_threads()
    b0 = Int32(0)
    b1 = Int32(0)
    b2 = Int32(0)
    b3 = Int32(0)
    if warp > 0:
        b0 = s_warp4[0, warp - 1]
        b1 = s_warp4[1, warp - 1]
        b2 = s_warp4[2, warp - 1]
        b3 = s_warp4[3, warp - 1]
    t0, t1, t2, t3 = s_total[0], s_total[1], s_total[2], s_total[3]
    cute.arch.sync_threads()
    return b0 + x0 - v0, b1 + x1 - v1, b2 + x2 - v2, b3 + x3 - v3, t0, t1, t2, t3


@cute.jit
def _bucket_add(s_hist: cute.Tensor, bucket: Int32, live: Int32, amount: Int32) -> Int32:
    """Add ``amount`` (warp-uniform) to ``s_hist[bucket]`` for every live lane of the warp, one shared-memory atomic per
    distinct bucket of the warp, and return the lane's first slot: the bucket's count before the warp plus ``amount``
    times the lane's rank among its live peers of the same bucket. Every lane of the warp calls it."""
    key = bucket
    if live == 0:
        key = Int32(-1)  # never a bucket: the dead lanes match only each other
    peers = cute.arch.match_sync(0xFFFFFFFF, key)
    below = peers & cute.arch.lanemask_lt()
    old = Int32(0)
    if live == 1:
        if below == Uint32(0):
            old = cute.arch.atomic_add(s_hist.iterator + bucket, Int32(cute.arch.popc(peers)) * amount, scope="cta")
    leader = Int32(cute.arch.clz(cute.arch.brev(peers)))
    return cute.arch.shuffle_sync(old, leader) + Int32(cute.arch.popc(below)) * amount


@cute.jit
def _warp_add(s_hist: cute.Tensor, bucket: Int32, amount: Int32, lane: Int32) -> Int32:
    """Add every lane's ``amount`` to ``s_hist[bucket]`` (one bucket for the whole warp), one shared-memory atomic per
    warp, and return the lane's first slot: the bucket's count before the warp plus the lower lanes' amounts. Every lane
    of the warp calls it."""
    x = amount
    for k in cutlass.range_constexpr(5):
        o = 1 << k
        y = cute.arch.shuffle_sync_up(x, o)
        if lane >= o:
            x = x + y
    total = cute.arch.shuffle_sync(x, 31)
    old = Int32(0)
    if lane == 0:
        if total > 0:
            old = cute.arch.atomic_add(s_hist.iterator + bucket, total, scope="cta")
    return cute.arch.shuffle_sync(old, 0) + x - amount


@cute.jit
def _divmod_small(a: Int32, b: Int32, inv_b: Float32):
    """``(a // b, a % b)`` for ``0 <= a < 2**31`` and ``1 <= b < 2**23``, from ``inv_b`` = ``1 / b`` in FP32. The first FP32
    quotient is within a few hundred of ``a // b``; the second, of the remainder ``|r| < 2**24`` (exact in FP32, and exact
    in wrapping int32 arithmetic), is off by at most one, which the correction step removes."""
    q = Int32(Float32(a) * inv_b)
    r = a - q * b
    q2 = Int32(Float32(r) * inv_b)
    q = q + q2
    r = r - q2 * b
    if r < 0:
        q = q - 1
        r = r + b
    if r >= b:
        q = q + 1
        r = r - b
    return q, r


def _vec(dtype, addr, align):
    return cute.make_tensor(cute.make_ptr(dtype, addr, cute.AddressSpace.gmem, assumed_align=align), cute.make_layout((Int32(0x7FFFFFFF),)))


class DevicePlan:
    """The planner kernel of one fixed launch: head dim ``D``, group size ``g``, the mask mode (causal or not), the KV
    layout (``kv_kind``), whether the batch carries per-request lengths, whether the null rows get the sink member's
    values, per port of :data:`PORTS` whether its ragged offsets are int64, whether the per-request scratch lives in
    shared memory (``smem_scratch``: the batch has at most :data:`SMEM_REQUESTS` request slots), the CTA's
    ``threads``, whether the launch runs the swap-AB body (``swaps``), and whether a split plan can overflow the launch's
    capacities (``capped``)."""

    def __init__(
        self,
        D: int,
        g: int,
        causal: bool,
        kv_kind: str,
        has_seq_q: bool,
        has_seq_kv: bool,
        sinks: bool,
        off64: tuple,
        smem_scratch: bool,
        threads: int = THREADS,
        swaps: bool = False,
        capped: bool = True,
    ):
        assert kv_kind in (KV_PAGED, KV_TOKENS) and len(off64) == len(PORTS) and threads in (THREADS, THREADS_SMALL)
        self.D, self.g, self.causal, self.kv_kind = D, g, causal, kv_kind
        self.has_seq_q, self.has_seq_kv, self.sinks = has_seq_q, has_seq_kv, sinks
        self.smem_scratch = smem_scratch
        self.threads, self.warps = threads, threads // 32
        # the swap-AB body's plans (every unit at most SWAPS_MAX_ROWS rows): O_m in TMEM at every head dim, and the swap-AB
        # unit-kind rule (``split``) and walk (``walk``)
        self.swaps = swaps
        # whether a split plan can overflow the launch's capacities (``launch.Capacities.capped``): only then are its totals
        # checked before the tables are written
        self.capped = capped
        self.sat_permille = round(1000 * STREAM_SAT_FRACTION[D]) if swaps else 0
        self.off64 = dict(zip(PORTS, off64))
        self.T = TILE_KEYS
        self.C = chunk_len(D)
        self.tpc = self.C // self.T
        self.tpt = 128 // g
        self.om_tmem = om_in_tmem(D) or swaps
        self.inkernel_max_chunks = INKERNEL_MAX_CHUNKS if self.om_tmem else INKERNEL_MAX_CHUNKS_OF[D]

    @cute.jit
    def __call__(
        self,
        B: Int32,
        Hq: Int32,
        Hkv: Int32,
        seq_q_addr: Int64,
        seq_q_stride: Int32,
        seq_kv_addr: Int64,
        seq_kv_stride: Int32,
        S_q: Int32,
        S_kv: Int32,
        q_off: Int64,
        q_scale: Int32,
        q_div: Int32,
        q_bt: Int32,
        o_off: Int64,
        o_scale: Int32,
        o_div: Int32,
        o_bt: Int32,
        l_off: Int64,
        l_scale: Int32,
        l_div: Int32,
        l_bt: Int32,
        kv_off: Int64,
        kv_scale: Int32,
        kv_div: Int32,
        kv_bt: Int32,
        v_off: Int64,
        v_scale: Int32,
        v_div: Int32,
        v_bt: Int32,
        page: Int32,
        window_left: Int32,
        sm_count: Int32,
        unit_cap: Int32,
        group_cap: Int32,
        fixup_cap: Int32,
        row_budget: Int64,
        grid: Int32,
        key_shift: Int32,
        n_buckets: Int32,
        scratch_addr: Int64,
        counts_addr: Int64,
        desc_addr: Int64,
        groups_addr: Int64,
        fixup_addr: Int64,
        counters_addr: Int64,
        kv_indptr_addr: Int64,
        kv_indptr_v_addr: Int64,
        obase_addr: Int64,
        lbase_addr: Int64,
        o_addr: Int64,
        o_hs: Int64,
        o_ts: Int64,
        lse_addr: Int64,
        l_hs: Int64,
        l_ts: Int64,
        sink_addr: Int64,
        lse_mode: Int32,
        null_ctas: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            B,
            Hq,
            Hkv,
            seq_q_addr,
            seq_q_stride,
            seq_kv_addr,
            seq_kv_stride,
            S_q,
            S_kv,
            q_off,
            q_scale,
            q_div,
            q_bt,
            o_off,
            o_scale,
            o_div,
            o_bt,
            l_off,
            l_scale,
            l_div,
            l_bt,
            kv_off,
            kv_scale,
            kv_div,
            kv_bt,
            v_off,
            v_scale,
            v_div,
            v_bt,
            page,
            window_left,
            sm_count,
            unit_cap,
            group_cap,
            fixup_cap,
            row_budget,
            grid,
            key_shift,
            n_buckets,
            scratch_addr,
            counts_addr,
            desc_addr,
            groups_addr,
            fixup_addr,
            counters_addr,
            kv_indptr_addr,
            kv_indptr_v_addr,
            obase_addr,
            lbase_addr,
            o_addr,
            o_hs,
            o_ts,
            lse_addr,
            l_hs,
            l_ts,
            sink_addr,
            lse_mode,
        ).launch(grid=[1 + null_ctas, 1, 1], block=[self.threads, 1, 1], stream=stream, use_pdl=True)

    # ------------------------------------------------------------------ per-request lengths and origins
    @cute.jit
    def origin(self, port: cutlass.Constexpr, b: Int32, off: Int64, scale: Int32, div: Int32, bt: Int32) -> Int32:
        """Request ``b``'s first token on ``port``'s token axis: ``off[b] * scale // div`` (ragged, ``div > 0``) or
        ``b * bt`` (dense)."""
        base = b * bt
        if div > 0:
            if cutlass.const_expr(self.off64[port]):
                base = Int32((_vec(Int64, off, 8)[b] * Int64(scale)) // Int64(div))
            else:
                base = (_vec(Int32, off, 4)[b] * scale) // div
        return base

    @cute.jit
    def lengths(self, b: Int32, seq_q_addr: Int64, seq_q_stride: Int32, seq_kv_addr: Int64, seq_kv_stride: Int32, S_q: Int32, S_kv: Int32):
        """``(q_len, kv_len, null_rows)`` of request ``b``: its lengths and the number of its leading rows without a key."""
        q_len = S_q
        if cutlass.const_expr(self.has_seq_q):
            q_len = _vec(Int32, seq_q_addr, 4)[b * seq_q_stride]
        kv_len = S_kv
        if cutlass.const_expr(self.has_seq_kv):
            kv_len = _vec(Int32, seq_kv_addr, 4)[b * seq_kv_stride]
        q_len = cutlass.max(q_len, Int32(0))
        kv_len = cutlass.max(kv_len, Int32(0))
        null_rows = q_len
        if kv_len > 0:
            null_rows = Int32(0)
            if cutlass.const_expr(self.causal):
                null_rows = cutlass.max(q_len - kv_len, Int32(0))
        return q_len, kv_len, null_rows

    # ------------------------------------------------------------------ a Q tile row's geometry and kind
    @cute.jit
    def tile(self, r: Int32, B: Int32, s_tile0: cute.Tensor, s_qlen: cute.Tensor, s_kvlen: cute.Tensor, window_left: Int32):
        """The geometry of Q tile row ``r`` of the batch (every KV head's tile of it): ``(b, tok0, rows, clo, chi, tlo,
        thi, q_len, kv_len)``."""
        # the request whose Q tiles hold r: the last b with tile0[b] <= r (tile0 is non-decreasing, tile0[0] = 0)
        lo = Int32(0)
        hi = B
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if s_tile0[mid] <= r:
                lo = mid
            else:
                hi = mid
        b = lo
        q_len = s_qlen[b]
        kv_len = s_kvlen[b]
        tok0 = (r - s_tile0[b]) * self.tpt
        ntok = cutlass.min(Int32(self.tpt), q_len - tok0)
        l_max = kv_len
        lo_min = Int32(0)
        if cutlass.const_expr(self.causal):
            p_first = kv_len - q_len + tok0
            l_max = p_first + ntok
            if window_left >= 0:
                lo_min = cutlass.max(Int32(0), p_first - window_left)
        clo = lo_min // self.C
        chi = (l_max + self.C - 1) // self.C
        tlo = lo_min // self.T
        thi = (l_max + self.T - 1) // self.T
        return b, tok0, ntok * self.g, clo, chi, tlo, thi, q_len, kv_len

    @cute.jit
    def split(self, rows: Int32, n: Int32, n_tiles: Int32, sm_count: Int32) -> Int32:
        """``build_array_plan``'s unit kind of a Q tile with ``rows`` live rows over ``n`` chunks (``merge="auto"``): 1 for
        one unit per chunk and a split group, 0 for one unit over every chunk. A swap-AB batch splits every multi-chunk
        tile while its fused units would not reach the HBM rate (fewer tiles than ``STREAM_SAT_FRACTION`` of the SMs): a
        threshold in place of ``swaps_decide``'s cost model, which makes the same choice on decode batches of equal
        lengths on the parts it was not grid-fitted on."""
        if cutlass.const_expr(self.swaps):
            out = Int32(0)
            if n > 1:
                if n_tiles * 1000 < self.sat_permille * sm_count:
                    out = Int32(1)
            return out
        narrow = Int32(0)
        if rows <= INKERNEL_MAX_ROWS:
            narrow = Int32(1)
        do_split = Int32(0)
        if narrow == 1:
            if n_tiles < 2 * sm_count:
                do_split = Int32(1)
        else:
            if WIDE_SPLIT_SM_FRACTION * n_tiles < sm_count:
                do_split = Int32(1)
        keep_split = do_split
        two_chunk_fused = Int32(0)
        if cutlass.const_expr(not self.om_tmem):
            # O_m off TMEM (D = 256): narrow multi-chunk tiles split, except two-chunk tiles of enough rows on a full machine
            keep_split = keep_split | narrow
            if 2 * n_tiles > sm_count:
                if n == 2:
                    if rows >= FUSE2_MIN_ROWS:
                        two_chunk_fused = narrow
        out = Int32(0)
        if n > 1:
            if two_chunk_fused == 0:
                out = keep_split
        return out

    @cute.jit
    def inkernel(self, rows: Int32, n: Int32) -> Int32:
        """1 when a split group's chunk fold runs in-kernel (its last arriving unit), 0 for the fixup kernel."""
        out = Int32(0)
        if rows <= INKERNEL_MAX_ROWS:
            if n <= self.inkernel_max_chunks:
                out = Int32(1)
        return out

    @cute.jit
    def walk(self, units: Int32, groups: Int32, max_tiles: Int32, grid: Int32) -> Int32:
        """The CTAs that walk the plan's units. The row body walks the whole launch grid. A fused swap-AB plan takes the
        grid that spreads its units over the full grid's wave count (``swaps_decide``'s even-waves grid) when its units are
        long (``GRID_LONG_TILES`` tiles) or the full grid's last wave is under a third full."""
        full = cutlass.max(Int32(1), cutlass.min(units, grid))
        out = full
        if cutlass.const_expr(self.swaps):
            if groups == 0:
                if units > grid:
                    waves = (units + grid - 1) // grid
                    even = (units + waves - 1) // waves
                    thin_tail = Int32(0)
                    if 3 * (units - (waves - 1) * grid) < grid:
                        thin_tail = Int32(1)
                    if max_tiles >= GRID_LONG_TILES:
                        out = even
                    if thin_tail == 1:
                        out = even
        return out

    @cute.jit
    def over(self, units: Int64, groups: Int64, fixups: Int64, rows: Int64, unit_cap: Int32, group_cap: Int32, fixup_cap: Int32, row_budget: Int64) -> Int32:
        """1 when a split plan of these totals overflows one of the launch's capacities (every tile then runs fused)."""
        out = Int32(0)
        if units > Int64(unit_cap):
            out = Int32(1)
        if groups > Int64(group_cap):
            out = Int32(1)
        if fixups > Int64(fixup_cap):
            out = Int32(1)
        if rows > row_budget:
            out = Int32(1)
        return out

    # ------------------------------------------------------------------ a batch of Q tile rows and its units
    @cute.jit
    def row_counts(self, r: Int32, n_rows: Int32, n_tiles: Int32, B: Int32, all_fused: Int32, sm_count: Int32, window_left: Int32, s_tile0, s_qlen, s_kvlen):
        """Row ``r``'s geometry (:meth:`tile`), kind and per-tile counts (one KV head's units, split groups, fixup groups and
        partial rows): ``(*geometry, kind, u, g, f, w)``, zeros past ``n_rows``."""
        u = Int32(0)
        g = Int32(0)
        f = Int32(0)
        w = Int32(0)
        kind = Int32(_FUSED)
        b = Int32(0)
        tok0 = Int32(0)
        rows = Int32(0)
        clo = Int32(0)
        chi = Int32(0)
        tlo = Int32(0)
        thi = Int32(0)
        q_len = Int32(0)
        kv_len = Int32(0)
        if r < n_rows:
            b, tok0, rows, clo, chi, tlo, thi, q_len, kv_len = self.tile(r, B, s_tile0, s_qlen, s_kvlen, window_left)
            n = chi - clo
            u = Int32(1)
            if all_fused == 0:
                if self.split(rows, n, n_tiles, sm_count) == 1:
                    u = n
                    g = Int32(1)
                    w = n * rows
                    inkernel = self.inkernel(rows, n)
                    f = Int32(1) - inkernel
                    kind = Int32(_SPLIT_FIXUP) + inkernel
        return b, tok0, rows, clo, chi, tlo, thi, q_len, kv_len, kind, u, g, f, w

    @cute.jit
    def stage(
        self,
        base: Int32,
        n_rows: Int32,
        n_tiles: Int32,
        Hkv: Int32,
        B: Int32,
        all_fused: Int32,
        sm_count: Int32,
        window_left: Int32,
        page: Int32,
        carry: tuple,
        s_tile0: cute.Tensor,
        s_qlen: cute.Tensor,
        s_qbase: cute.Tensor,
        s_kvlen: cute.Tensor,
        s_kvptr: cute.Tensor,
        s_stage: cute.Tensor,
        s_warp4: cute.Tensor,
        s_total: cute.Tensor,
        s_carry: cute.Tensor,
        tidx: Int32,
    ):
        """Stage the Q tile rows ``base + [0, threads)`` (thread ``tidx`` row ``base + tidx``): their geometry, kind,
        request fields, first unit within the batch (``_ST_UB``), and their KV head 0 tiles' split group, fixup group and
        first partial row, numbered after the earlier batches' (``carry``: one KV head's units, groups, fixup groups and
        partial rows before the batch). Returns the batch's per-tile totals ``(u, g, f, w)`` (the batch's are ``Hkv``
        times those). A thread reads only its own staged row before the caller's next barrier. Every thread of the block
        calls it."""
        r = base + tidx
        b, tok0, rows, clo, chi, tlo, thi, q_len, kv_len, kind, u_t, g_t, f_t, w_t = self.row_counts(
            r, n_rows, n_tiles, B, all_fused, sm_count, window_left, s_tile0, s_qlen, s_kvlen
        )
        u_before, g_before, f_before, w_before, u_total, g_total, f_total, w_total = _block_exclusive_scan4(
            u_t, g_t, f_t, w_t, s_warp4, s_total, tidx, self.warps
        )
        qbase = Int32(0)
        kvptr = Int32(0)
        if r < n_rows:
            qbase = s_qbase[b]
            kvptr = s_kvptr[b]
            if cutlass.const_expr(self.swaps):
                cute.arch.atomic_max(s_carry.iterator, thi - tlo, scope="cta")
        npages = kv_len
        if cutlass.const_expr(self.kv_kind == KV_PAGED):
            npages = (kv_len + page - 1) // page
        s_stage[tidx, _ST_UB] = u_before * Hkv
        s_stage[tidx, _ST_B] = b
        s_stage[tidx, _ST_TOK0] = tok0
        s_stage[tidx, _ST_ROWS] = rows
        s_stage[tidx, _ST_CLO] = clo
        s_stage[tidx, _ST_CHI] = chi
        s_stage[tidx, _ST_TLO] = tlo
        s_stage[tidx, _ST_THI] = thi
        s_stage[tidx, _ST_KIND] = kind
        s_stage[tidx, _ST_GI] = (carry[1] + g_before) * Hkv
        s_stage[tidx, _ST_FI] = (carry[2] + f_before) * Hkv
        s_stage[tidx, _ST_SLOT] = (carry[3] + w_before) * Hkv
        s_stage[tidx, _ST_QLEN] = q_len
        s_stage[tidx, _ST_QBASE] = qbase
        s_stage[tidx, _ST_KVLEN] = kv_len
        s_stage[tidx, _ST_KVPTR] = kvptr
        s_stage[tidx, _ST_NPAGES] = npages
        return u_total, g_total, f_total, w_total

    @cute.jit
    def bucket(self, tiles: Int32, key_shift: Int32, n_buckets: Int32) -> Int32:
        """The sort bucket of a unit over ``tiles`` KV tiles: longest first."""
        return n_buckets - 1 - cutlass.min(tiles >> key_shift, n_buckets - 1)

    @cute.jit
    def reserve(
        self,
        n_rows: Int32,
        base: Int32,
        split_round: Int32,
        Hkv: Int32,
        s_stage: cute.Tensor,
        s_hist: cute.Tensor,
        key_shift: Int32,
        n_buckets: Int32,
        tidx: Int32,
    ):
        """Add the staged row's units (``Hkv`` per tile unit) to their sort buckets: ``(first, middle, last)``, the slots
        of its KV head 0 tile's first unit (its only unit when fused), middle units (consecutive, ``tpc`` KV tiles each) and
        last unit. A split tile's middle chunks are whole (``tpc`` tiles), so a row meets at most three buckets;
        ``split_round`` 0 (no row of the batch splits) skips the last and middle units. Every thread of the block calls
        it."""
        live = Int32(0)
        if base + tidx < n_rows:
            live = Int32(1)
        kind = s_stage[tidx, _ST_KIND]
        clo = s_stage[tidx, _ST_CLO]
        chi = s_stage[tidx, _ST_CHI]
        tlo = s_stage[tidx, _ST_TLO]
        thi = s_stage[tidx, _ST_THI]
        split = Int32(0)
        if live == 1:
            if kind != _FUSED:
                split = Int32(1)
        hi0 = thi
        if split == 1:
            hi0 = cutlass.min(thi, (clo + 1) * self.tpc)
        first = _bucket_add(s_hist, self.bucket(hi0 - tlo, key_shift, n_buckets), live, Hkv)
        middle = Int32(0)
        last = Int32(0)
        if split_round != 0:
            # (block-uniform) the batch has a split row: its last and middle units
            last = _bucket_add(s_hist, self.bucket(thi - cutlass.max(tlo, (chi - 1) * self.tpc), key_shift, n_buckets), split, Hkv)
            middle = _warp_add(s_hist, self.bucket(Int32(self.tpc), key_shift, n_buckets), split * (chi - clo - 2) * Hkv, tidx % 32)
        return first, middle, last

    @cute.jit
    def find(self, v: Int32, s_stage: cute.Tensor) -> Int32:
        """The staged row holding unit ``v`` of the batch: the last ``j`` with ``ub[j] <= v`` (``ub[0] = 0``, ``ub``
        non-decreasing, every staged row of the batch one unit or more)."""
        j = Int32(0)
        for e in cutlass.range_constexpr(self.threads.bit_length() - 2, -1, -1):
            if s_stage[j + (1 << e), _ST_UB] <= v:
                j = j + (1 << e)
        return j

    @cute.jit
    def row_fields(self, s_stage: cute.Tensor, j: Int32):
        """Staged row ``j``'s fields the unit writes read: ``(kind, b, tok0, rows, clo, chi, tlo, thi, gi, slot, p_first,
        p_mid, p_last, q_len, q_base, kv_len, kv_ptr, npages)``."""
        return (
            s_stage[j, _ST_KIND],
            s_stage[j, _ST_B],
            s_stage[j, _ST_TOK0],
            s_stage[j, _ST_ROWS],
            s_stage[j, _ST_CLO],
            s_stage[j, _ST_CHI],
            s_stage[j, _ST_TLO],
            s_stage[j, _ST_THI],
            s_stage[j, _ST_GI],
            s_stage[j, _ST_SLOT],
            s_stage[j, _ST_P_FIRST],
            s_stage[j, _ST_P_MID],
            s_stage[j, _ST_P_LAST],
            s_stage[j, _ST_QLEN],
            s_stage[j, _ST_QBASE],
            s_stage[j, _ST_KVLEN],
            s_stage[j, _ST_KVPTR],
            s_stage[j, _ST_NPAGES],
        )

    # ------------------------------------------------------------------ the kernel
    @cute.kernel
    def kernel(
        self,
        B: Int32,
        Hq: Int32,
        Hkv: Int32,
        seq_q_addr: Int64,
        seq_q_stride: Int32,
        seq_kv_addr: Int64,
        seq_kv_stride: Int32,
        S_q: Int32,
        S_kv: Int32,
        q_off: Int64,
        q_scale: Int32,
        q_div: Int32,
        q_bt: Int32,
        o_off: Int64,
        o_scale: Int32,
        o_div: Int32,
        o_bt: Int32,
        l_off: Int64,
        l_scale: Int32,
        l_div: Int32,
        l_bt: Int32,
        kv_off: Int64,
        kv_scale: Int32,
        kv_div: Int32,
        kv_bt: Int32,
        v_off: Int64,
        v_scale: Int32,
        v_div: Int32,
        v_bt: Int32,
        page: Int32,
        window_left: Int32,
        sm_count: Int32,
        unit_cap: Int32,
        group_cap: Int32,
        fixup_cap: Int32,
        row_budget: Int64,
        grid: Int32,
        key_shift: Int32,
        n_buckets: Int32,
        scratch_addr: Int64,
        counts_addr: Int64,
        desc_addr: Int64,
        groups_addr: Int64,
        fixup_addr: Int64,
        counters_addr: Int64,
        kv_indptr_addr: Int64,
        kv_indptr_v_addr: Int64,
        obase_addr: Int64,
        lbase_addr: Int64,
        o_addr: Int64,
        o_hs: Int64,
        o_ts: Int64,
        lse_addr: Int64,
        l_hs: Int64,
        l_ts: Int64,
        sink_addr: Int64,
        lse_mode: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        nblocks, _, _ = cute.arch.grid_dim()
        lens = (seq_q_addr, seq_q_stride, seq_kv_addr, seq_kv_stride, S_q, S_kv)
        # every global access of this grid follows the stream's preceding grid, and so does the attention kernel's launch
        # (its CTAs would hold the SMs the preceding grid's last CTAs need)
        cute.arch.griddepcontrol_wait()
        # the attention kernel (a programmatic dependent) may be scheduled now: its prologue overlaps this grid, and it
        # waits for the whole grid before it reads a table
        cute.arch.griddepcontrol_launch_dependents()

        if bidx > 0:
            # ---- the null rows: request b's leading rows without a key (all of a request without keys)
            o = _vec(BFloat16, o_addr, 16)
            lse = _vec(Float32, lse_addr, 4)
            sink = _vec(Float32, sink_addr, 4)
            D = self.D
            for b in cutlass.range(bidx - 1, B, nblocks - 1):
                q_len, kv_len, null_rows = self.lengths(b, *lens)
                o0 = self.origin("o", b, o_off, o_scale, o_div, o_bt)
                cells = null_rows * Hq
                for e in cutlass.range(tidx, cells * D, self.threads):
                    cell = e // D
                    head = cell % Hq
                    tok = o0 + cell // Hq
                    o[Int64(tok) * o_ts + Int64(head) * o_hs + Int64(e % D)] = BFloat16(0.0)
                if lse_mode > 0:
                    l0 = self.origin("lse", b, l_off, l_scale, l_div, l_bt)
                    for cell in cutlass.range(tidx, cells, self.threads):
                        head = cell % Hq
                        tok = l0 + cell // Hq
                        value = Float32(float("-inf"))
                        if cutlass.const_expr(self.sinks):
                            value = sink[head]
                            if lse_mode == 1:
                                value = CuteF32.mul(value, Float32(LOG2E))
                        lse[Int64(tok) * l_ts + Int64(head) * l_hs] = value
        else:
            # ---- the plan
            smem = cutlass.memory.SmemAllocator()
            s_warp = smem.allocate_tensor(Int32, cute.make_layout((32,)), byte_alignment=16)
            s_warp4 = smem.allocate_tensor(Int32, cute.make_layout((4, 32), stride=(32, 1)), byte_alignment=16)
            s_total = smem.allocate_tensor(Int32, cute.make_layout((8,)), byte_alignment=16)
            s_carry = smem.allocate_tensor(Int32, cute.make_layout((8,)), byte_alignment=16)
            s_hist = smem.allocate_tensor(Int32, cute.make_layout((SORT_BUCKETS,)), byte_alignment=16)
            s_stage = smem.allocate_tensor(Int32, cute.make_layout((self.threads, _STAGE_FIELDS), stride=(1, self.threads)), byte_alignment=16)
            # the descriptors of a step of the unit writes, one 64-byte row per thread in four 16-byte parts
            s_out = smem.allocate_tensor(Int32, cute.make_layout((4, DESC_FIELDS // 4, self.threads), stride=(1, 4, DESC_FIELDS)), byte_alignment=16)
            req = _vec(Int32, scratch_addr, 16).iterator
            if cutlass.const_expr(self.smem_scratch):
                req = smem.allocate_tensor(Int32, cute.make_layout((SCRATCH_WORDS_PER_REQUEST * SMEM_REQUESTS + 1,)), byte_alignment=16).iterator
            s_tile0 = cute.make_tensor(req, cute.make_layout((B + 1,)))
            s_qlen = cute.make_tensor(req + (B + 1), cute.make_layout((B,)))
            s_qbase = cute.make_tensor(req + (2 * B + 1), cute.make_layout((B,)))
            s_kvlen = cute.make_tensor(req + (3 * B + 1), cute.make_layout((B,)))
            s_kvptr = cute.make_tensor(req + (4 * B + 1), cute.make_layout((B,)))
            counts = _vec(Int32, counts_addr, 16)
            groups = _vec(Int32, groups_addr, 4)
            fixups = _vec(Int32, fixup_addr, 4)
            counters = _vec(Int32, counters_addr, 4)
            kv_indptr = _vec(Int32, kv_indptr_addr, 4)
            kv_indptr_v = _vec(Int32, kv_indptr_v_addr, 4)
            obase = _vec(Int32, obase_addr, 4)
            lbase = _vec(Int32, lbase_addr, 4)
            if tidx == 0:
                s_carry[0] = Int32(0)  # the longest tile (KV tiles) of the swap-AB walk

            # phase 1: per request -- the planned tokens, the origins past the null rows, the Q tile rows (exclusive scan)
            # and kv_indptr (a page table's row b, or request b's first token on a packed token axis; entry B is the CSR
            # end: the row body bounds request b's pages (or tokens) by kv_indptr[b + 1] - kv_indptr[b], which for a page
            # table is its row's capacity -- the slots past the request's last key hold masked keys, whose V rows the body
            # zeroes (blocks.mma.zero_v_outside), so their pages never reach a row's bits). Every load of a request comes
            # before its stores, so the loads are in flight together, and with the sort buckets' zeroing.
            n_rows = Int32(0)
            for base in cutlass.range(0, B + 1, self.threads):
                b = base + tidx
                q_len = Int32(0)
                kv_len = Int32(0)
                null_rows = Int32(0)
                q0 = Int32(0)
                o0 = Int32(0)
                l0 = Int32(0)
                kv0 = Int32(0)
                v0 = Int32(0)
                if b < B:
                    q_len, kv_len, null_rows = self.lengths(b, *lens)
                    q0 = self.origin("q", b, q_off, q_scale, q_div, q_bt)
                    o0 = self.origin("o", b, o_off, o_scale, o_div, o_bt)
                    l0 = self.origin("lse", b, l_off, l_scale, l_div, l_bt)
                if b <= B:
                    kv0 = self.origin("kv", b, kv_off, kv_scale, kv_div, kv_bt)
                    v0 = self.origin("v", b, v_off, v_scale, v_div, v_bt)
                if base == 0:
                    for i in cutlass.range(tidx, n_buckets, self.threads):
                        s_hist[i] = Int32(0)
                if b <= B:
                    kv_indptr[b] = kv0
                    kv_indptr_v[b] = v0
                planned = q_len - null_rows
                if b < B:
                    s_qlen[b] = planned
                    s_qbase[b] = q0 + null_rows
                    s_kvlen[b] = kv_len
                    s_kvptr[b] = kv0
                    obase[b] = o0 + null_rows
                    lbase[b] = l0 + null_rows
                before, total = _block_exclusive_scan((planned + self.tpt - 1) // self.tpt, s_warp, s_total, tidx, self.warps)
                if b <= B:
                    s_tile0[b] = n_rows + before
                n_rows = n_rows + total
            n_tiles = n_rows * Hkv
            # the per-request arrays before any thread reads another request's
            cute.arch.sync_threads()

            # phase 2: the totals of the split plan, to hold the plan to the launch's capacities (a single batch of rows
            # takes them from its staging in phase 3 instead)
            all_fused = Int32(0)
            if cutlass.const_expr(self.capped):
                if n_rows > self.threads:
                    units = Int32(0)
                    n_groups = Int32(0)
                    n_fixup = Int32(0)
                    ws_rows = Int64(0)
                    for base in cutlass.range(0, n_rows, self.threads):
                        cnt = self.row_counts(base + tidx, n_rows, n_tiles, B, all_fused, sm_count, window_left, s_tile0, s_qlen, s_kvlen)
                        _, _, _, _, u_sum, g_sum, f_sum, w_sum = _block_exclusive_scan4(cnt[10], cnt[11], cnt[12], cnt[13], s_warp4, s_total, tidx, self.warps)
                        units = units + u_sum
                        n_groups = n_groups + g_sum
                        n_fixup = n_fixup + f_sum
                        ws_rows = ws_rows + Int64(w_sum)
                    h64 = Int64(Hkv)
                    all_fused = self.over(
                        h64 * Int64(units), h64 * Int64(n_groups), h64 * Int64(n_fixup), h64 * ws_rows, unit_cap, group_cap, fixup_cap, row_budget
                    )
            stage_tables = (s_tile0, s_qlen, s_qbase, s_kvlen, s_kvptr, s_stage, s_warp4, s_total, s_carry, tidx)

            # phase 3: per batch of rows, the plan's totals and the units' counts per sort bucket. The carries are one KV
            # head's units, groups, fixup groups and partial rows before the batch. A plan of at most one unit per walking
            # CTA (a single batch of at most `grid` units) is not sorted.
            cu = Int32(0)
            cg = Int32(0)
            cf = Int32(0)
            cw = Int32(0)
            sort = Int32(1)
            for base in cutlass.range(0, n_rows, self.threads):
                u_b, g_b, f_b, w_b = self.stage(base, n_rows, n_tiles, Hkv, B, all_fused, sm_count, window_left, page, (cu, cg, cf, cw), *stage_tables)
                if n_rows <= self.threads:
                    if cutlass.const_expr(self.capped):
                        # one batch: the split plan's totals are its staging's; past a capacity, stage every row fused
                        h64 = Int64(Hkv)
                        if self.over(h64 * Int64(u_b), h64 * Int64(g_b), h64 * Int64(f_b), h64 * Int64(w_b), unit_cap, group_cap, fixup_cap, row_budget) == 1:
                            all_fused = Int32(1)
                            u_b, g_b, f_b, w_b = self.stage(
                                base, n_rows, n_tiles, Hkv, B, all_fused, sm_count, window_left, page, (cu, cg, cf, cw), *stage_tables
                            )
                    if u_b * Hkv <= grid:
                        sort = Int32(0)
                if sort == 1:
                    self.reserve(n_rows, base, g_b, Hkv, s_stage, s_hist, key_shift, n_buckets, tidx)
                cu = cu + u_b
                cg = cg + g_b
                cf = cf + f_b
                cw = cw + w_b
            total_units = cu * Hkv
            n_groups = cg * Hkv
            n_fixup = cf * Hkv
            # the buckets' counts and the longest tile before they are read
            cute.arch.sync_threads()

            # the buckets' first sorted positions (exclusive scan, longest bucket first)
            if sort == 1:
                if n_buckets <= self.threads:
                    c = Int32(0)
                    if tidx < n_buckets:
                        c = s_hist[tidx]
                    before, _ = _block_exclusive_scan(c, s_warp, s_total, tidx, self.warps)
                    if tidx < n_buckets:
                        s_hist[tidx] = before
                else:
                    # thread tidx scans buckets [tidx * span, (tidx + 1) * span) in order, after the lower threads' buckets
                    span = (n_buckets + self.threads - 1) // self.threads
                    lo = cutlass.min(tidx * span, n_buckets)
                    hi = cutlass.min(lo + span, n_buckets)
                    mine = Int32(0)
                    for i in cutlass.range(lo, hi):
                        mine = mine + s_hist[i]
                    at, _ = _block_exclusive_scan(mine, s_warp, s_total, tidx, self.warps)
                    for i in cutlass.range(lo, hi):
                        c = s_hist[i]
                        s_hist[i] = at
                        at = at + c
                cute.arch.sync_threads()

            # phase 4: per batch, every row's sorted slots, the split groups and fixup groups (in tile order), then the
            # unit descriptors at their slots snaked over the walk's waves (consecutive waves of `waves` units alternate
            # direction: build_array_plan's order); a single batch of rows is still staged from phase 3
            waves = self.walk(total_units, n_groups, s_carry[0], grid)
            inv_waves = Float32(1.0) / Float32(waves)
            lane = tidx % 32
            cu = Int32(0)
            cg = Int32(0)
            cf = Int32(0)
            cw = Int32(0)
            for base in cutlass.range(0, n_rows, self.threads):
                batch_units = total_units
                round_groups = n_groups
                if n_rows > self.threads:
                    u_b, g_b, f_b, w_b = self.stage(base, n_rows, n_tiles, Hkv, B, all_fused, sm_count, window_left, page, (cu, cg, cf, cw), *stage_tables)
                    batch_units = u_b * Hkv
                    round_groups = g_b
                    cu = cu + u_b
                    cg = cg + g_b
                    cf = cf + f_b
                    cw = cw + w_b
                if sort == 1:
                    first, middle, last = self.reserve(n_rows, base, round_groups, Hkv, s_stage, s_hist, key_shift, n_buckets, tidx)
                    s_stage[tidx, _ST_P_FIRST] = first
                    s_stage[tidx, _ST_P_MID] = middle
                    s_stage[tidx, _ST_P_LAST] = last
                # the batch's staged rows before any thread reads another's
                cute.arch.sync_threads()
                if round_groups != 0:
                    # the batch's split groups and fixup groups, one (row, KV head) tile per thread
                    for tau in cutlass.range(tidx, cutlass.min(Int32(self.threads), n_rows - base) * Hkv, self.threads):
                        j = tau // Hkv
                        h = tau - j * Hkv
                        kind = s_stage[j, _ST_KIND]
                        if kind != _FUSED:
                            rows = s_stage[j, _ST_ROWS]
                            clo = s_stage[j, _ST_CLO]
                            n_ch = s_stage[j, _ST_CHI] - clo
                            gi = s_stage[j, _ST_GI] + h
                            entry = (
                                s_stage[j, _ST_SLOT] + h * n_ch * rows,
                                rows,
                                clo,
                                n_ch,
                                s_stage[j, _ST_TOK0],
                                h,
                                s_stage[j, _ST_KVLEN],
                                s_stage[j, _ST_QLEN],
                                s_stage[j, _ST_QBASE],
                                s_stage[j, _ST_B],
                            )
                            gr = cute.make_tensor(groups.iterator + Int64(gi) * GROUP_FIELDS, cute.make_layout((GROUP_FIELDS,)))
                            for f in cutlass.range_constexpr(GROUP_FIELDS):
                                gr[_GROUP_ORDER[f]] = entry[f]
                            counters[gi] = Int32(0)
                            if kind == _SPLIT_FIXUP:
                                fi = s_stage[j, _ST_FI] + h
                                fx = cute.make_tensor(fixups.iterator + Int64(fi) * GROUP_FIELDS, cute.make_layout((GROUP_FIELDS,)))
                                for f in cutlass.range_constexpr(GROUP_FIELDS):
                                    fx[_GROUP_ORDER[f]] = entry[f]
                # the batch's units in contiguous runs, one per thread: a run finds its first unit's row j, KV head h and
                # chunk k (of a split row's chunks) once, then steps through the units in order. Each step's descriptors
                # go out through the warp's rows of s_out, eight whole descriptors per store
                per = (batch_units + self.threads - 1) // self.threads
                run0 = tidx * per
                run1 = cutlass.min(run0 + per, batch_units)
                j = Int32(0)
                h = Int32(0)
                k = Int32(0)
                if run0 < run1:
                    if round_groups == 0:
                        # (block-uniform) no row of the batch splits: one unit per KV head, rows in order
                        j = run0 // Hkv
                    else:
                        j = self.find(run0, s_stage)
                    h = run0 - s_stage[j, _ST_UB]
                    if s_stage[j, _ST_KIND] != _FUSED:
                        # a split row has n_ch units per KV head
                        n_ch = s_stage[j, _ST_CHI] - s_stage[j, _ST_CLO]
                        q = h // n_ch
                        k = h - q * n_ch
                        h = q
                kind, b, tok0, rows, clo, chi, tlo, thi, gi, slot, p_first, p_mid, p_last, q_len, q_base, kv_len, kv_ptr, npages = self.row_fields(s_stage, j)
                for step in cutlass.range(per):
                    v = run0 + step
                    live = Int32(0)
                    if v < run1:
                        live = Int32(1)
                    n_ch = chi - clo
                    d = cute.make_rmem_tensor(cute.make_layout((4, DESC_FIELDS // 4)), Int32)  # field f at (f % 4, f // 4)
                    d[F_REQ % 4, F_REQ // 4] = b
                    d[F_QTOK0 % 4, F_QTOK0 // 4] = tok0
                    d[F_ROWS % 4, F_ROWS // 4] = rows
                    d[F_KVHEAD % 4, F_KVHEAD // 4] = h
                    d[F_KVLEN % 4, F_KVLEN // 4] = kv_len
                    d[F_QLEN % 4, F_QLEN // 4] = q_len
                    d[F_QBASE % 4, F_QBASE // 4] = q_base
                    d[F_KVPTR0 % 4, F_KVPTR0 // 4] = kv_ptr
                    d[F_NPAGES % 4, F_NPAGES // 4] = npages
                    d[F_GROUP % 4, F_GROUP // 4] = Int32(-1)
                    pos = v
                    if sort == 1:
                        pos = p_first + h
                    if kind == _FUSED:
                        d[F_CHUNK_LO % 4, F_CHUNK_LO // 4] = clo
                        d[F_CHUNK_HI % 4, F_CHUNK_HI // 4] = chi
                        d[F_MODE % 4, F_MODE // 4] = Int32(0)
                        d[F_SLOT % 4, F_SLOT // 4] = Int32(0)
                        d[F_TILE_LO % 4, F_TILE_LO // 4] = tlo
                        d[F_TILE_HI % 4, F_TILE_HI // 4] = thi
                    else:
                        chunk = clo + k
                        if sort == 1:
                            if k == n_ch - 1:
                                pos = p_last + h
                            else:
                                if k > 0:
                                    pos = p_mid + h * (n_ch - 2) + k - 1
                        d[F_CHUNK_LO % 4, F_CHUNK_LO // 4] = chunk
                        d[F_CHUNK_HI % 4, F_CHUNK_HI // 4] = chunk + 1
                        d[F_MODE % 4, F_MODE // 4] = Int32(1)
                        d[F_SLOT % 4, F_SLOT // 4] = slot + (h * n_ch + k) * rows
                        d[F_TILE_LO % 4, F_TILE_LO // 4] = cutlass.max(tlo, chunk * self.tpc)
                        d[F_TILE_HI % 4, F_TILE_HI // 4] = cutlass.min(thi, (chunk + 1) * self.tpc)
                        if kind == _SPLIT_INKERNEL:
                            d[F_GROUP % 4, F_GROUP // 4] = gi + h
                    wave, in_wave = _divmod_small(pos, waves, inv_waves)
                    if wave % 2 == 1:
                        pos = wave * waves + cutlass.min(waves, total_units - wave * waves) - 1 - in_wave
                    # the warp's descriptors through shared memory: lane l's 16-byte part c at part c ^ ((l >> 1) & 3) of
                    # its row (no bank conflict on either side), then lane l stores part l % 4 of descriptor
                    # 8 * i + l // 4 of the warp
                    for c in cutlass.range_constexpr(DESC_FIELDS // 4):
                        cute.autovec_copy(d[None, c], s_out[None, c ^ ((lane >> 1) & 3), tidx])
                    cute.arch.sync_warp()
                    for i in cutlass.range_constexpr(4):
                        src = 8 * i + (lane >> 2)
                        part = lane & 3
                        dst = cute.arch.shuffle_sync(pos, src)
                        if cute.arch.shuffle_sync(live, src) == 1:
                            chunk16 = cute.make_rmem_tensor(cute.make_layout((4,)), Int32)
                            cute.autovec_copy(s_out[None, part ^ ((src >> 1) & 3), tidx - lane + src], chunk16)
                            out = cute.make_tensor(
                                cute.make_ptr(Int32, desc_addr + Int64(dst) * (4 * DESC_FIELDS) + 16 * part, cute.AddressSpace.gmem, assumed_align=16),
                                cute.make_layout((4,)),
                            )
                            cute.autovec_copy(chunk16, out)
                    cute.arch.sync_warp()
                    # the run's next unit: the next chunk, KV head or row
                    if v + 1 < run1:
                        if kind == _FUSED:
                            h = h + 1
                        else:
                            k = k + 1
                            if k == n_ch:
                                k = Int32(0)
                                h = h + 1
                        if h == Hkv:
                            h = Int32(0)
                            j = j + 1
                            kind, b, tok0, rows, clo, chi, tlo, thi, gi, slot, p_first, p_mid, p_last, q_len, q_base, kv_len, kv_ptr, npages = self.row_fields(
                                s_stage, j
                            )
                # before the next batch restages
                cute.arch.sync_threads()
            if tidx == 0:
                counts[N_UNITS] = total_units
                counts[N_GROUPS] = n_groups
                counts[N_FIXUP_GROUPS] = n_fixup
                counts[N_WALK] = waves
                for f in cutlass.range_constexpr(4, COUNT_FIELDS):
                    counts[f] = Int32(0)

    kernel.set_name_prefix("cudnn", remove_cutlass_symbol=True)
