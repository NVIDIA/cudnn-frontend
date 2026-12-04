# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The plan of a fixed launch, built on the device from the batch's device-resident metadata.

A graph's sequence lengths, ragged offsets and page tables live on the device, and an execute never reads them back
(python/cudnn/AGENTS.md Rules 3 and 8). This kernel writes the tables the class's kernels read under a fixed launch --
the counts, the unit descriptors, the split groups, the fixup groups, the zeroed in-kernel fold counters, the request
offsets ``kv_indptr`` and every request's output and Stats origins -- into the caller's workspace, ahead of the attention
kernel on the same stream.

The tables are placements: every unit decomposition, kind, order and capacity computes the same bits (R3), so this
planner is free to differ from the host planner's choices. It computes ``plan.build_array_plan``'s unit-kind rule over
the Q tiles of the batch (request, first token, KV head) and holds the plan to the launch's capacities by fusing every
tile when a split plan would not fit. The split groups and fixup groups are numbered in tile order. The units take
``build_array_plan``'s order -- longest first (by KV tiles), then waves of the launch grid in alternating direction --
from a counting sort over the units' KV tile counts (``SORT_BUCKETS`` buckets; units of one bucket in arrival order).
The fields that reach the arithmetic (a unit's request, rows, positions, chunk and tile range) are pure functions of the
request's lengths, as in every plan.

The planning CTA keeps the per-request arrays in shared memory when the batch has at most ``SMEM_REQUESTS`` request
slots (else in the workspace's ``plan_scratch``), and works in batches of one Q tile per thread: one thread per tile
computes its kind, block scans number its units, groups and partial rows, and the block then writes the batch's units
one per thread.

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
#: tiles (one batch of tiles, fewer warps through every barrier), else ``THREADS``.
THREADS = 1024
THREADS_SMALL = 256
#: Per-request int32 words of the planner's scratch: the first Q tile, the planned query tokens, Q's origin, the KV
#: length, the request's ``kv_indptr`` entry (plus one word: the end of the first Q tiles).
SCRATCH_WORDS_PER_REQUEST = 5
#: Request slots up to which the planning CTA holds the per-request scratch in shared memory.
SMEM_REQUESTS = 2048
#: Buckets of the unit sort: a unit's KV tile count, shifted right by the launch's ``key_shift`` to fit.
SORT_BUCKETS = 4096
#: Per-tile words the planning CTA stages for the unit writes of a batch of Q tiles: the tile's first unit within the
#: batch, its geometry, kind, split group, fixup group and first partial row, and the sorted positions of its first,
#: middle and last units.
(
    _ST_UB,
    _ST_B,
    _ST_H,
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
) = range(16)
_STAGE_FIELDS = 16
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
        for k in cutlass.range_constexpr(5):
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
        for k in cutlass.range_constexpr(5):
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
def _bucket_add(s_hist: cute.Tensor, bucket: Int32, live: Int32) -> Int32:
    """Add one to ``s_hist[bucket]`` for every live lane of the warp, one shared-memory atomic per distinct bucket of the
    warp, and return the lane's slot: the bucket's count before the warp plus the lane's rank among its live peers of the
    same bucket. Every lane of the warp calls it."""
    key = bucket
    if live == 0:
        key = Int32(-1)  # never a bucket: the dead lanes match only each other
    peers = cute.arch.match_sync(0xFFFFFFFF, key)
    below = peers & cute.arch.lanemask_lt()
    old = Int32(0)
    if live == 1:
        if below == Uint32(0):
            old = cute.arch.atomic_add(s_hist.iterator + bucket, Int32(cute.arch.popc(peers)), scope="cta")
    leader = Int32(cute.arch.clz(cute.arch.brev(peers)))
    return cute.arch.shuffle_sync(old, leader) + Int32(cute.arch.popc(below))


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


def _vec(dtype, addr, align):
    return cute.make_tensor(cute.make_ptr(dtype, addr, cute.AddressSpace.gmem, assumed_align=align), cute.make_layout((Int32(0x7FFFFFFF),)))


class DevicePlan:
    """The planner kernel of one fixed launch: head dim ``D``, group size ``g``, the mask mode (causal or not), the KV
    layout (``kv_kind``), whether the batch carries per-request lengths, whether the null rows get the sink member's
    values, per port of :data:`PORTS` whether its ragged offsets are int64, whether the per-request scratch lives in
    shared memory (``smem_scratch``: the batch has at most :data:`SMEM_REQUESTS` request slots), the CTA's
    ``threads``, and whether the launch runs the swap-AB body (``swaps``)."""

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
    ):
        assert kv_kind in (KV_PAGED, KV_TOKENS) and len(off64) == len(PORTS) and threads in (THREADS, THREADS_SMALL)
        self.D, self.g, self.causal, self.kv_kind = D, g, causal, kv_kind
        self.has_seq_q, self.has_seq_kv, self.sinks = has_seq_q, has_seq_kv, sinks
        self.smem_scratch = smem_scratch
        self.threads, self.warps = threads, threads // 32
        # the swap-AB body's plans (every unit at most SWAPS_MAX_ROWS rows): O_m in TMEM at every head dim, and the swap-AB
        # unit-kind rule (``split``) and walk (``walk``)
        self.swaps = swaps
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
        ).launch(grid=[1 + null_ctas, 1, 1], block=[self.threads, 1, 1], stream=stream)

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

    # ------------------------------------------------------------------ a Q tile's geometry and kind
    @cute.jit
    def tile(self, t: Int32, Hkv: Int32, B: Int32, s_tile0: cute.Tensor, s_qlen: cute.Tensor, s_kvlen: cute.Tensor, window_left: Int32):
        """The geometry of (Q tile, KV head) ``t`` of the batch: ``(b, h, tok0, rows, clo, chi, tlo, thi)``."""
        r = t // Hkv
        h = t - r * Hkv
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
        return b, h, tok0, ntok * self.g, clo, chi, tlo, thi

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
    def over(self, units: Int32, groups: Int32, fixups: Int32, rows: Int64, unit_cap: Int32, group_cap: Int32, fixup_cap: Int32, row_budget: Int64) -> Int32:
        """1 when a split plan of these totals overflows one of the launch's capacities (every tile then runs fused)."""
        out = Int32(0)
        if units > unit_cap:
            out = Int32(1)
        if groups > group_cap:
            out = Int32(1)
        if fixups > fixup_cap:
            out = Int32(1)
        if rows > row_budget:
            out = Int32(1)
        return out

    # ------------------------------------------------------------------ a batch of Q tiles and its units
    @cute.jit
    def stage(
        self,
        base: Int32,
        n_tiles: Int32,
        Hkv: Int32,
        B: Int32,
        all_fused: Int32,
        sm_count: Int32,
        window_left: Int32,
        s_tile0: cute.Tensor,
        s_qlen: cute.Tensor,
        s_kvlen: cute.Tensor,
        s_stage: cute.Tensor,
        s_warp4: cute.Tensor,
        s_total: cute.Tensor,
        s_carry: cute.Tensor,
        tidx: Int32,
    ) -> Int32:
        """Stage the Q tiles ``base + [0, threads)`` (thread ``tidx`` tile ``base + tidx``): their geometry, kind, first
        unit within the batch (``_ST_UB``), split group, fixup group and first partial row, numbered after the earlier
        batches' (``s_carry``: units, groups, fixup groups, partial rows, advanced past this batch). Returns the batch's
        unit count. Every thread of the block calls it."""
        t = base + tidx
        u_t = Int32(0)
        g_t = Int32(0)
        f_t = Int32(0)
        w_t = Int32(0)
        kind = Int32(_FUSED)
        b = Int32(0)
        h = Int32(0)
        tok0 = Int32(0)
        rows = Int32(0)
        clo = Int32(0)
        chi = Int32(0)
        tlo = Int32(0)
        thi = Int32(0)
        if t < n_tiles:
            b, h, tok0, rows, clo, chi, tlo, thi = self.tile(t, Hkv, B, s_tile0, s_qlen, s_kvlen, window_left)
            n = chi - clo
            u_t = Int32(1)
            if all_fused == 0:
                if self.split(rows, n, n_tiles, sm_count) == 1:
                    u_t = n
                    g_t = Int32(1)
                    w_t = n * rows
                    inkernel = self.inkernel(rows, n)
                    f_t = Int32(1) - inkernel
                    kind = Int32(_SPLIT_FIXUP) + inkernel
        u_before, g_before, f_before, w_before, u_total, g_total, f_total, w_total = _block_exclusive_scan4(
            u_t, g_t, f_t, w_t, s_warp4, s_total, tidx, self.warps
        )
        s_stage[tidx, _ST_UB] = u_before
        s_stage[tidx, _ST_B] = b
        s_stage[tidx, _ST_H] = h
        s_stage[tidx, _ST_TOK0] = tok0
        s_stage[tidx, _ST_ROWS] = rows
        s_stage[tidx, _ST_CLO] = clo
        s_stage[tidx, _ST_CHI] = chi
        s_stage[tidx, _ST_TLO] = tlo
        s_stage[tidx, _ST_THI] = thi
        s_stage[tidx, _ST_KIND] = kind
        s_stage[tidx, _ST_GI] = s_carry[1] + g_before
        s_stage[tidx, _ST_FI] = s_carry[2] + f_before
        s_stage[tidx, _ST_SLOT] = s_carry[3] + w_before
        if cutlass.const_expr(self.swaps):
            if t < n_tiles:
                cute.arch.atomic_max(s_carry.iterator + 5, thi - tlo, scope="cta")
        cute.arch.sync_threads()
        if tidx == 0:
            s_carry[0] = s_carry[0] + u_total
            s_carry[1] = s_carry[1] + g_total
            s_carry[2] = s_carry[2] + f_total
            s_carry[3] = s_carry[3] + w_total
        cute.arch.sync_threads()
        return u_total

    @cute.jit
    def bucket(self, tiles: Int32, key_shift: Int32, n_buckets: Int32) -> Int32:
        """The sort bucket of a unit over ``tiles`` KV tiles: longest first."""
        return n_buckets - 1 - cutlass.min(tiles >> key_shift, n_buckets - 1)

    @cute.jit
    def reserve(self, n_tiles: Int32, base: Int32, s_stage: cute.Tensor, s_hist: cute.Tensor, key_shift: Int32, n_buckets: Int32, tidx: Int32):
        """Add the staged tile's units to their sort buckets: ``(first, middle, last)``, the slots of its first unit (its
        only unit when fused), its middle units (consecutive, ``tpc`` KV tiles each) and its last unit. A split tile's
        middle chunks are whole (``tpc`` tiles), so a tile meets at most three buckets. Every thread of the block calls
        it."""
        live = Int32(0)
        if base + tidx < n_tiles:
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
        first = _bucket_add(s_hist, self.bucket(hi0 - tlo, key_shift, n_buckets), live)
        last = _bucket_add(s_hist, self.bucket(thi - cutlass.max(tlo, (chi - 1) * self.tpc), key_shift, n_buckets), split)
        middle = _warp_add(s_hist, self.bucket(Int32(self.tpc), key_shift, n_buckets), split * (chi - clo - 2), tidx % 32)
        return first, middle, last

    @cute.jit
    def find(self, v: Int32, s_stage: cute.Tensor) -> Int32:
        """The staged tile holding unit ``v`` of the batch: the last ``j`` with ``ub[j] <= v`` (``ub[0] = 0``, ``ub``
        non-decreasing, every staged tile of the batch one unit or more)."""
        j = Int32(0)
        for e in cutlass.range_constexpr(self.threads.bit_length() - 2, -1, -1):
            if s_stage[j + (1 << e), _ST_UB] <= v:
                j = j + (1 << e)
        return j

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
                s_carry[0] = Int32(0)
            for i in cutlass.range(tidx, n_buckets, self.threads):
                s_hist[i] = Int32(0)
            cute.arch.sync_threads()

            # phase 1: per request -- the planned tokens, the origins past the null rows, the Q tiles (exclusive scan)
            # and kv_indptr (a page table's row b, or request b's first token on a packed token axis; entry B is the CSR
            # end: the row body bounds request b's pages (or tokens) by kv_indptr[b + 1] - kv_indptr[b], which for a page
            # table is its row's capacity -- the slots past the request's last key hold masked keys, whose V rows the body
            # zeroes (blocks.mma.zero_v_outside), so their pages never reach a row's bits). Every load of a request comes
            # before its stores, so the loads are in flight together.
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
                    s_tile0[b] = s_carry[0] + before
                cute.arch.sync_threads()
                if tidx == 0:
                    s_carry[0] = s_carry[0] + total
                cute.arch.sync_threads()
            n_tiles = s_carry[0] * Hkv
            # every thread has read the tile count before phase 3 resets the carries
            cute.arch.sync_threads()

            # phase 2: the totals of the split plan, to hold the plan to the launch's capacities (a single batch of tiles
            # takes them from its staging in phase 3 instead)
            all_fused = Int32(0)
            if n_tiles > self.threads:
                units = Int32(0)
                n_groups = Int32(0)
                n_fixup = Int32(0)
                ws_rows = Int64(0)
                for base in cutlass.range(0, n_tiles, self.threads):
                    t = base + tidx
                    u_t = Int32(0)
                    g_t = Int32(0)
                    f_t = Int32(0)
                    w_t = Int32(0)
                    if t < n_tiles:
                        b, h, tok0, rows, clo, chi, tlo, thi = self.tile(t, Hkv, B, s_tile0, s_qlen, s_kvlen, window_left)
                        n = chi - clo
                        u_t = Int32(1)
                        if self.split(rows, n, n_tiles, sm_count) == 1:
                            u_t = n
                            g_t = Int32(1)
                            w_t = n * rows
                            f_t = Int32(1) - self.inkernel(rows, n)
                    _, _, _, _, u_sum, g_sum, f_sum, w_sum = _block_exclusive_scan4(u_t, g_t, f_t, w_t, s_warp4, s_total, tidx, self.warps)
                    units = units + u_sum
                    n_groups = n_groups + g_sum
                    n_fixup = n_fixup + f_sum
                    ws_rows = ws_rows + Int64(w_sum)
                all_fused = self.over(units, n_groups, n_fixup, ws_rows, unit_cap, group_cap, fixup_cap, row_budget)
            stage_args = (n_tiles, Hkv, B, all_fused, sm_count, window_left, s_tile0, s_qlen, s_kvlen, s_stage, s_warp4, s_total, s_carry, tidx)

            # phase 3: per batch of Q tiles, the split groups and fixup groups (in tile order) and the units' counts per
            # sort bucket
            if tidx == 0:
                for f in cutlass.range_constexpr(4):
                    s_carry[f] = Int32(0)  # units, groups, fixup groups, partial rows before the batch
                s_carry[5] = Int32(0)  # the longest tile (KV tiles) of the swap-AB walk
            cute.arch.sync_threads()
            for base in cutlass.range(0, n_tiles, self.threads):
                self.stage(base, *stage_args)
                if n_tiles <= self.threads:
                    # one batch: the split plan's totals are its staging's; past a capacity, stage every tile fused
                    refit = self.over(s_carry[0], s_carry[1], s_carry[2], Int64(s_carry[3]), unit_cap, group_cap, fixup_cap, row_budget)
                    # every thread has read the totals before the carries are reset
                    cute.arch.sync_threads()
                    if refit == 1:
                        all_fused = Int32(1)
                        if tidx == 0:
                            for f in cutlass.range_constexpr(4):
                                s_carry[f] = Int32(0)
                        cute.arch.sync_threads()
                        self.stage(base, n_tiles, Hkv, B, all_fused, sm_count, window_left, s_tile0, s_qlen, s_kvlen, s_stage, s_warp4, s_total, s_carry, tidx)
                kind = s_stage[tidx, _ST_KIND]
                if base + tidx < n_tiles:
                    if kind != _FUSED:
                        b = s_stage[tidx, _ST_B]
                        gi = s_stage[tidx, _ST_GI]
                        clo = s_stage[tidx, _ST_CLO]
                        entry = (
                            s_stage[tidx, _ST_SLOT],
                            s_stage[tidx, _ST_ROWS],
                            clo,
                            s_stage[tidx, _ST_CHI] - clo,
                            s_stage[tidx, _ST_TOK0],
                            s_stage[tidx, _ST_H],
                            s_kvlen[b],
                            s_qlen[b],
                            s_qbase[b],
                            b,
                        )
                        gr = cute.make_tensor(groups.iterator + Int64(gi) * GROUP_FIELDS, cute.make_layout((GROUP_FIELDS,)))
                        for f in cutlass.range_constexpr(GROUP_FIELDS):
                            gr[_GROUP_ORDER[f]] = entry[f]
                        counters[gi] = Int32(0)
                        if kind == _SPLIT_FIXUP:
                            fi = s_stage[tidx, _ST_FI]
                            fx = cute.make_tensor(fixups.iterator + Int64(fi) * GROUP_FIELDS, cute.make_layout((GROUP_FIELDS,)))
                            for f in cutlass.range_constexpr(GROUP_FIELDS):
                                fx[_GROUP_ORDER[f]] = entry[f]
                self.reserve(n_tiles, base, s_stage, s_hist, key_shift, n_buckets, tidx)
                cute.arch.sync_threads()
            total_units = s_carry[0]
            n_groups = s_carry[1]
            n_fixup = s_carry[2]
            cute.arch.sync_threads()

            # the buckets' first sorted positions (exclusive scan, longest bucket first)
            if tidx == 0:
                s_carry[4] = Int32(0)
            cute.arch.sync_threads()
            for base in cutlass.range(0, n_buckets, self.threads):
                i = base + tidx
                c = Int32(0)
                if i < n_buckets:
                    c = s_hist[i]
                before, total = _block_exclusive_scan(c, s_warp, s_total, tidx, self.warps)
                if i < n_buckets:
                    s_hist[i] = s_carry[4] + before
                cute.arch.sync_threads()
                if tidx == 0:
                    s_carry[4] = s_carry[4] + total
                cute.arch.sync_threads()

            # phase 4: per batch, every tile's sorted slots, then the unit descriptors one per thread at their slot snaked
            # over the launch's waves (consecutive waves of `waves` units alternate direction: build_array_plan's order);
            # a single batch of tiles is still staged from phase 3
            waves = self.walk(total_units, n_groups, s_carry[5], grid)
            if tidx == 0:
                for f in cutlass.range_constexpr(4):
                    s_carry[f] = Int32(0)
            cute.arch.sync_threads()
            for base in cutlass.range(0, n_tiles, self.threads):
                batch_units = total_units
                if n_tiles > self.threads:
                    batch_units = self.stage(base, *stage_args)
                first, middle, last = self.reserve(n_tiles, base, s_stage, s_hist, key_shift, n_buckets, tidx)
                s_stage[tidx, _ST_P_FIRST] = first
                s_stage[tidx, _ST_P_MID] = middle
                s_stage[tidx, _ST_P_LAST] = last
                cute.arch.sync_threads()
                for v in cutlass.range(tidx, batch_units, self.threads):
                    j = self.find(v, s_stage)
                    k = v - s_stage[j, _ST_UB]
                    b = s_stage[j, _ST_B]
                    kind = s_stage[j, _ST_KIND]
                    rows = s_stage[j, _ST_ROWS]
                    clo = s_stage[j, _ST_CLO]
                    chi = s_stage[j, _ST_CHI]
                    tlo = s_stage[j, _ST_TLO]
                    thi = s_stage[j, _ST_THI]
                    kv_len = s_kvlen[b]
                    npages = kv_len
                    if cutlass.const_expr(self.kv_kind == KV_PAGED):
                        npages = (kv_len + page - 1) // page
                    d = cute.make_rmem_tensor(cute.make_layout((DESC_FIELDS,)), Int32)
                    d[F_REQ] = b
                    d[F_QTOK0] = s_stage[j, _ST_TOK0]
                    d[F_ROWS] = rows
                    d[F_KVHEAD] = s_stage[j, _ST_H]
                    d[F_KVLEN] = kv_len
                    d[F_QLEN] = s_qlen[b]
                    d[F_QBASE] = s_qbase[b]
                    d[F_KVPTR0] = s_kvptr[b]
                    d[F_NPAGES] = npages
                    d[F_GROUP] = Int32(-1)
                    pos = s_stage[j, _ST_P_FIRST]
                    if kind == _FUSED:
                        d[F_CHUNK_LO] = clo
                        d[F_CHUNK_HI] = chi
                        d[F_MODE] = Int32(0)
                        d[F_SLOT] = Int32(0)
                        d[F_TILE_LO] = tlo
                        d[F_TILE_HI] = thi
                    else:
                        chunk = clo + k
                        if k == chi - clo - 1:
                            pos = s_stage[j, _ST_P_LAST]
                        else:
                            if k > 0:
                                pos = s_stage[j, _ST_P_MID] + k - 1
                        d[F_CHUNK_LO] = chunk
                        d[F_CHUNK_HI] = chunk + 1
                        d[F_MODE] = Int32(1)
                        d[F_SLOT] = s_stage[j, _ST_SLOT] + k * rows
                        d[F_TILE_LO] = cutlass.max(tlo, chunk * self.tpc)
                        d[F_TILE_HI] = cutlass.min(thi, (chunk + 1) * self.tpc)
                        if kind == _SPLIT_INKERNEL:
                            d[F_GROUP] = s_stage[j, _ST_GI]
                    wave = pos // waves
                    if wave % 2 == 1:
                        first_of_wave = wave * waves
                        pos = first_of_wave + cutlass.min(waves, total_units - first_of_wave) - 1 - (pos - first_of_wave)
                    out = cute.make_tensor(
                        cute.make_ptr(Int32, desc_addr + Int64(pos) * (4 * DESC_FIELDS), cute.AddressSpace.gmem, assumed_align=16),
                        cute.make_layout((DESC_FIELDS,)),
                    )
                    cute.autovec_copy(d, out)
                cute.arch.sync_threads()
            if tidx == 0:
                counts[N_UNITS] = total_units
                counts[N_GROUPS] = n_groups
                counts[N_FIXUP_GROUPS] = n_fixup
                counts[N_WALK] = waves
                for f in cutlass.range_constexpr(4, COUNT_FIELDS):
                    counts[f] = Int32(0)

    kernel.set_name_prefix("cudnn", remove_cutlass_symbol=True)
