# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL kernel computing the batch-invariant RMSNorm class under one placement.

Thread ``t`` of a row holds the lanes ``o + t + i * T`` (``i < K``) of the class and
loads their granules ``o + t + i * T + j * L`` (``j < granules per lane``), where
``o`` is 0, or ``c * L / C`` in CTA ``c`` of a cluster of ``C`` CTAs that holds the
row: for a fixed ``(i, j)`` the threads of a row read consecutive granules, one
access of ``V`` elements each. Each slot folds its granules with ``fma.rn`` in
ascending ``j`` and element order, reduces its butterfly group with warp
shuffles, and the group sums are folded in the class order through shared
memory. In a cluster, each CTA first pushes its group sums into every CTA of the
cluster with ``st.async``, completing transaction bytes on the receiver's
mbarrier, so every CTA folds all of them. Every arithmetic step uses an explicit
``.rn`` operation without flush-to-zero, so the compiler cannot contract or
reassociate it.

The CTA (or cluster) walks row groups of ``rows_per_cta`` rows persistently. Every
thread runs the same number of iterations and takes part in every shuffle and
barrier; rows past the end load a clamped row and store nothing. A staged placement
copies each thread's granules of the current and the next ``stages - 1`` row
groups into shared memory with ``cp.async`` and reads back only what it copied
itself, so the copies need no barrier.

With a residual add the row is the sum of two input rows: each granule of both
is loaded (or staged, into twin buffers), summed and rounded to the input dtype
as the class defines, and written out as the sum while the reduction folds it,
so that the store of the sum overlaps the reduction; the store pass writes Y. A
staged row the store pass reads back gets the sum written over its staged X
granule, so the store pass reads one buffer and does not add again; a row read
straight from global memory is loaded whole before the first granule of the
sum is stored, since a load after a store that may alias it waits for it. Every
thread reads a granule of an input row before it writes the same granule of an
output row, a store pass that reads the row back reads the staged copy, and
only the thread that owns a granule touches it, so an output may overwrite an
input of the same layout in place. A row past the end reads the last row,
whose values it discards; in place, that row may be rewritten meanwhile.

Every row of X, the residual, the sum and Y starts on a granule boundary, and
the scale is aligned to its granules (the engine checks both), so each granule
is one aligned access.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.experimental.primitives as nvvm
from cutlass import Float32, Int32, Int64
from cutlass.cute.math import RoundingMode
from cutlass.memory import SmemAllocator

from cudnn.frost.compiled_cache import compile_cached
from cudnn.frost.device import device_context

from ._knobs import Knobs
from ._schedule import select_schedule
from ._spec import ELEMENT_BYTES, GROUPS_PER_BLOCK, VECTOR_BYTES, RmsNormClass

RN = RoundingMode.NEAREST_EVEN
_ELEMENT = {"bf16": cutlass.BFloat16, "fp16": cutlass.Float16, "fp32": cutlass.Float32}
_WORD = {2: cutlass.Int16, 4: cutlass.Int32}
_FULL = 0xFFFFFFFF


@dataclass(frozen=True)
class KernelConfig:
    """Compile-time parameters: the class, the placement and the operand dtypes."""

    hidden: int
    vector: int
    lanes: int
    group: int
    groups: int
    granules: int
    granules_per_lane: int
    threads_per_row: int
    lanes_per_thread: int
    rows_per_cta: int
    in_dtype: str
    w_dtype: str
    out_dtype: str
    with_rstd: bool
    stages: int
    x_regs: bool
    cluster: int
    #: Rows per token: row ``r`` lies at ``(r // heads) * token stride + (r % heads) * head stride``.
    heads: int = 1
    #: Each row is the rounded sum of a row of X and a row of the residual, written out next to Y.
    residual: bool = False

    @property
    def cta_threads(self) -> int:
        return self.threads_per_row * self.rows_per_cta

    @property
    def cta_lanes(self) -> int:
        """Lanes of one CTA: the CTAs of a cluster hold consecutive blocks of the class's lanes."""
        return self.lanes // self.cluster

    @property
    def blocks(self) -> int:
        """Blocks of ``GROUPS_PER_BLOCK`` group sums in the fold."""
        return -(-self.groups // GROUPS_PER_BLOCK)

    @property
    def staged_elements(self) -> int:
        """Elements of one row a CTA stages, granule ``t + i * T + j * cta_lanes`` of the CTA's lanes at that index."""
        return self.hidden if self.cluster == 1 else self.granules_per_lane * self.cta_lanes * self.vector

    @property
    def ragged(self) -> bool:
        """Some lanes fold one granule fewer than others."""
        return self.granules % self.lanes != 0

    @property
    def x_align(self) -> int:
        """Bytes of one granule of X: the alignment of every X row and the size of each load."""
        return self.vector * ELEMENT_BYTES[self.in_dtype]

    @property
    def y_align(self) -> int:
        """Bytes of one Y store: a granule of Y, up to 16 bytes."""
        return min(VECTOR_BYTES, self.vector * ELEMENT_BYTES[self.out_dtype])

    @property
    def w_align(self) -> int:
        """Bytes of one scale load: a granule of the scale, up to 16 bytes."""
        return min(VECTOR_BYTES, self.vector * ELEMENT_BYTES[self.w_dtype])

    @property
    def w_word(self) -> int:
        """Bytes of the words a thread keeps its scale granules in: 32-bit unless a granule is smaller."""
        return min(4, self.vector * ELEMENT_BYTES[self.w_dtype])


def make_config(cls: RmsNormClass, knobs: Knobs, w_dtype: str, out_dtype: str, with_rstd: bool, heads: int = 1) -> KernelConfig:
    return KernelConfig(
        hidden=cls.hidden,
        vector=cls.vector,
        lanes=cls.lanes,
        group=cls.group,
        groups=cls.groups,
        granules=cls.granules,
        granules_per_lane=cls.granules_per_lane,
        threads_per_row=knobs.threads_per_row,
        lanes_per_thread=knobs.lanes_per_thread(cls),
        rows_per_cta=knobs.rows_per_cta,
        in_dtype=cls.in_dtype,
        w_dtype=w_dtype,
        out_dtype=out_dtype,
        with_rstd=with_rstd,
        stages=knobs.stages,
        x_regs=knobs.x_regs,
        cluster=knobs.cluster,
        heads=heads,
        residual=cls.residual,
    )


@cute.jit
def _row_offset(cfg: cutlass.Constexpr, row, token_stride, head_stride):
    """Element offset of row ``row``: ``row * token_stride``, or with ``heads`` rows per token
    ``(row // heads) * token_stride + (row % heads) * head_stride``."""
    offset = Int64(row) * token_stride
    if cutlass.const_expr(cfg.heads > 1):
        # Rows are never negative, and unsigned division by the constant head count skips the sign corrections of
        # signed division; the kernel issues near its instruction limit on short rows.
        r = cutlass.Uint32(row)
        offset = Int64(r // cfg.heads) * token_stride + Int64(r % cfg.heads) * head_stride
    return offset


@cute.jit
def _load_floats(ptr, offset, count: cutlass.Constexpr, dtype: cutlass.Constexpr, out, out_base: cutlass.Constexpr):
    """Widen ``count`` consecutive ``dtype`` elements at ``ptr + offset`` (a word pointer) into ``out[out_base:]``,
    up to 16 bytes per load."""
    nbytes: cutlass.Constexpr = ELEMENT_BYTES[dtype]
    chunk: cutlass.Constexpr = min(count, VECTOR_BYTES // nbytes)
    for c in cutlass.range_constexpr(count // chunk):
        if cutlass.const_expr(chunk == 1):
            one = cute.make_tensor(cute.recast_ptr(ptr + (offset + c), dtype=_ELEMENT[dtype]), cute.make_layout(1))
            out[out_base + c] = one[0].to(Float32)
        else:
            values = nvvm.load_ext(ptr + (offset + c * chunk), dtype=_WORD[nbytes], count=chunk).bitcast(_ELEMENT[dtype])
            for e in cutlass.range_constexpr(chunk):
                out[out_base + c * chunk + e] = values[e].to(Float32)


@cute.jit
def _load_words(ptr, offset, count: cutlass.Constexpr, out, out_base: cutlass.Constexpr):
    """Copy ``count`` words at ``ptr + offset`` (a pointer to the words of ``out``) into ``out[out_base:]``, up to
    16 bytes per load."""
    word: cutlass.Constexpr = out.element_type
    chunk: cutlass.Constexpr = min(count, VECTOR_BYTES * 8 // word.width)
    for c in cutlass.range_constexpr(count // chunk):
        if cutlass.const_expr(chunk == 1):
            one = cute.make_tensor(ptr + (offset + c), cute.make_layout(1))
            out[out_base + c] = one[0]
        else:
            words = nvvm.load_ext(ptr + (offset + c * chunk), dtype=word, count=chunk)
            for e in cutlass.range_constexpr(chunk):
                out[out_base + c * chunk + e] = words[e]


@cute.jit
def _copy_granule(cfg: cutlass.Constexpr, xbuf, resbuf, s_off, x_ptr, x_off, res, r_off, modifier: cutlass.Constexpr):
    """Copy a granule of X at ``x_ptr + x_off`` into ``xbuf`` at ``s_off``, and with a residual add the same granule of the
    residual at ``res[0] + r_off`` into ``resbuf`` at ``s_off``."""
    nvvm.cp_async_shared_global(xbuf.iterator + s_off, x_ptr + x_off, cfg.x_align, modifier)
    if cutlass.const_expr(cfg.residual):
        nvvm.cp_async_shared_global(resbuf.iterator + s_off, res[0] + r_off, cfg.x_align, modifier)


@cute.jit
def _stage_rows(cfg: cutlass.Constexpr, xbuf, resbuf, buf, x_ptr, x_stride, x_head_stride, res, gi, rows, r_in, t, lo):
    """Start copying the granules this thread owns of row group ``gi`` into buffer ``buf``, as one commit group; with a
    residual add, the residual's granules into ``resbuf`` at the same offsets (``res`` holds its pointer, token stride
    and head stride).

    Every thread commits a group, possibly empty, so ``cp.async.wait_group`` counts alike in all threads.
    Each thread later reads only the shared-memory granules it copied itself.
    """
    R: cutlass.Constexpr = cfg.rows_per_cta
    T: cutlass.Constexpr = cfg.threads_per_row
    CL: cutlass.Constexpr = cfg.cta_lanes
    V: cutlass.Constexpr = cfg.vector
    # cp.async.cg copies 16 bytes only; smaller granules go through L1.
    modifier: cutlass.Constexpr = "cg" if cfg.x_align == VECTOR_BYTES else "ca"
    if gi * R < rows:
        clamped = cutlass.min(gi * R + r_in, rows - 1)
        x_base = _row_offset(cfg, clamped, x_stride, x_head_stride)
        r_base = x_base
        if cutlass.const_expr(cfg.residual):
            r_base = _row_offset(cfg, clamped, res[1], res[2])
        s_base = (buf * R + r_in) * cfg.staged_elements
        for i in cutlass.range_constexpr(cfg.lanes_per_thread):
            for j in cutlass.range_constexpr(cfg.granules_per_lane):
                lg = t + (i * T + j * CL)
                g = lg
                if cutlass.const_expr(cfg.cluster > 1):
                    g = lo + t + (i * T + j * cfg.lanes)
                if cutlass.const_expr(cfg.ragged and j == cfg.granules_per_lane - 1):
                    # A lane without this granule copies nothing: a thread writes only the granules it reads, so a
                    # single buffer can be refilled while other threads still read their part of it.
                    if g < cfg.granules:
                        _copy_granule(cfg, xbuf, resbuf, s_base + lg * V, x_ptr, x_base + Int64(g * V), res, r_base + Int64(g * V), modifier)
                else:
                    _copy_granule(cfg, xbuf, resbuf, s_base + lg * V, x_ptr, x_base + Int64(g * V), res, r_base + Int64(g * V), modifier)
    cute.arch.cp_async_commit_group()


@cute.jit
def _load_granule(cfg: cutlass.Constexpr, x_src, x_base, r_src, r_base, g, xs, slot: cutlass.Constexpr):
    """Widen granule ``g`` of the row at ``x_src + x_base`` into ``xs[slot:]``; with a residual add, the sum of it and
    granule ``g`` of the residual row at ``r_src + r_base``, rounded to the input dtype."""
    V: cutlass.Constexpr = cfg.vector
    _load_floats(x_src, x_base + g * V, V, cfg.in_dtype, xs, slot)
    if cutlass.const_expr(cfg.residual):
        rs = cute.make_rmem_tensor((V,), Float32)
        _load_floats(r_src, r_base + g * V, V, cfg.in_dtype, rs, 0)
        _add_granule(cfg, xs, slot, rs, 0)


@cute.jit
def _add_granule(cfg: cutlass.Constexpr, xs, slot: cutlass.Constexpr, rs, rslot: cutlass.Constexpr):
    """Replace ``xs[slot:]`` by its sum with ``rs[rslot:]``, rounded to the input dtype."""
    for e in cutlass.range_constexpr(cfg.vector):
        total = cute.math.add(xs[slot + e], rs[rslot + e], rounding=RN)
        if cutlass.const_expr(cfg.in_dtype != "fp32"):
            total = total.to(_ELEMENT[cfg.in_dtype]).to(Float32)
        xs[slot + e] = total


@cute.jit
def _store_granule(cfg: cutlass.Constexpr, xs, slot: cutlass.Constexpr, ptr, base, g):
    """Store ``xs[slot:]``, values of the input dtype, as granule ``g`` of the row at ``ptr + base``."""
    V: cutlass.Constexpr = cfg.vector
    et: cutlass.Constexpr = _ELEMENT[cfg.in_dtype]
    if cutlass.const_expr(V == 1):
        one = cute.make_tensor(cute.recast_ptr(ptr + (base + Int64(g)), dtype=et), cute.make_layout(1))
        one[0] = xs[slot].to(et)
    else:
        values = []
        for e in cutlass.range_constexpr(V):
            values.append(xs[slot + e].to(et))
        words = cutlass.Vector.from_elements(tuple(values), et).bitcast(_WORD[ELEMENT_BYTES[cfg.in_dtype]])
        nvvm.store_ext(words, ptr + (base + Int64(g * V)))


@cute.jit
def _fold_granule(
    cfg: cutlass.Constexpr, x_src, x_base, r_src, r_base, gx, xs, slot: cutlass.Constexpr, acc, i: cutlass.Constexpr, h_out, h_base, g, store, rs
):
    """Load granule ``gx`` into ``xs[slot:]`` (see :func:`_load_granule`) and fold the squares of its elements into
    ``acc[i]``. With a residual add and ``store``, the sum is also written as granule ``g`` of the row at
    ``h_out[0] + h_base``, so that the store overlaps the reduction. With ``rs`` both granules are already in
    ``xs[slot:]`` and ``rs[slot:]`` (see :func:`_load_rows`)."""
    if cutlass.const_expr(rs is None):
        _load_granule(cfg, x_src, x_base, r_src, r_base, gx, xs, slot)
    else:
        _add_granule(cfg, xs, slot, rs, slot)
    if cutlass.const_expr(cfg.residual):
        if store:
            _store_granule(cfg, xs, slot, h_out[0], h_base, g)
        if cutlass.const_expr(not cfg.x_regs):
            # The store pass reads the sum back from X's staged granule, which only this thread reads and refills.
            _store_granule(cfg, xs, slot, x_src, x_base, gx)
    for e in cutlass.range_constexpr(cfg.vector):
        acc[i] = cute.math.fma(xs[slot + e], xs[slot + e], acc[i], rounding=RN)


@cute.jit
def _group_slot(cfg: cutlass.Constexpr, group):
    """Where the fold reads the sum of ``group``: block by block, or interleaved by block (``group % 32`` major) so that
    lane ``b`` folds block ``b`` from consecutive words."""
    slot = group
    if cutlass.const_expr(cfg.blocks > 1):
        slot = (group % GROUPS_PER_BLOCK) * cfg.blocks + group // GROUPS_PER_BLOCK
    return slot


@cute.jit
def _fold_groups(cfg: cutlass.Constexpr, red, base, lane):
    """The class fold of the group sums at ``red[base:]`` (laid out by :func:`_group_slot`); every lane gets the total."""
    total = red[base]
    if cutlass.const_expr(cfg.blocks == 1):
        for k in cutlass.range_constexpr(1, cfg.groups):
            total = cute.math.add(total, red[base + k], rounding=RN)
    else:
        # Lane b (mod blocks) folds block b; the block sums are then gathered and folded in block order in every lane.
        b = lane % cfg.blocks
        block = red[base + b]
        for k in cutlass.range_constexpr(1, GROUPS_PER_BLOCK):
            block = cute.math.add(block, red[base + k * cfg.blocks + b], rounding=RN)
        total = nvvm.shfl_sync(_FULL, block, 0, 0x1F, nvvm.Shfl.IDX)
        for k in cutlass.range_constexpr(1, cfg.blocks):
            total = cute.math.add(total, nvvm.shfl_sync(_FULL, block, k, 0x1F, nvvm.Shfl.IDX), rounding=RN)
    return total


@cute.jit
def _wait_cluster(mbar, phase):
    """Wait for ``phase`` of ``mbar``, which the cluster's ``st.async`` complete, with an acquire at cluster scope."""
    while not nvvm.mbarrier_try_wait_parity(mbar, phase, scope=nvvm.MBarrierScope.CLUSTER, order=nvvm.MemOrder.RELAXED):
        pass
    nvvm.fence_sync_restrict(nvvm.MemOrder.ACQUIRE)


@cute.jit
def _load_rows(cfg: cutlass.Constexpr, x_src, x_base, r_src, r_base, xs, t, lo):
    """Load every granule this thread owns of the row at ``x_src + x_base`` into ``xs`` and of the residual row at
    ``r_src + r_base`` into the returned registers, at the slots the fold reads them from.

    A placement that loads rows straight from global memory loads both rows before it stores the first granule of the
    sum: the sum may alias either row, so a load after a store would wait for it."""
    T: cutlass.Constexpr = cfg.threads_per_row
    J: cutlass.Constexpr = cfg.granules_per_lane
    V: cutlass.Constexpr = cfg.vector
    rs = cute.make_rmem_tensor((cfg.lanes_per_thread * J * V,), Float32)
    for i in cutlass.range_constexpr(cfg.lanes_per_thread):
        for j in cutlass.range_constexpr(J):
            g = t + (i * T + j * cfg.lanes)
            if cutlass.const_expr(cfg.cluster > 1):
                g = lo + g
            slot: cutlass.Constexpr = (i * J + j) * V
            if cutlass.const_expr(cfg.ragged and j == J - 1):
                if g < cfg.granules:
                    _load_floats(x_src, x_base + g * V, V, cfg.in_dtype, xs, slot)
                    _load_floats(r_src, r_base + g * V, V, cfg.in_dtype, rs, slot)
            else:
                _load_floats(x_src, x_base + g * V, V, cfg.in_dtype, xs, slot)
                _load_floats(r_src, r_base + g * V, V, cfg.in_dtype, rs, slot)
    return rs


@cute.jit
def _row_group(
    cfg: cutlass.Constexpr,
    x_src,
    x_base,
    r_src,
    r_base,
    row,
    rows,
    rbuf,
    t,
    lane,
    r_in,
    xs,
    acc,
    ww,
    red,
    y_ptr,
    y_stride,
    y_head_stride,
    h_out,
    rstd_out,
    eps,
    lo,
    mb,
    phase,
):
    """Reduce and store the row group whose rows this thread's row is read from ``x_src + x_base`` (and with a residual
    add from ``r_src + r_base``); ``rbuf`` picks the group-sum buffer, whose mbarrier completes ``phase`` in a cluster.
    ``h_out`` holds the pointer, token stride and head stride the sum is written at."""
    T: cutlass.Constexpr = cfg.threads_per_row
    K: cutlass.Constexpr = cfg.lanes_per_thread
    J: cutlass.Constexpr = cfg.granules_per_lane
    V: cutlass.Constexpr = cfg.vector
    CL: cutlass.Constexpr = cfg.cta_lanes
    R: cutlass.Constexpr = cfg.rows_per_cta
    XR: cutlass.Constexpr = cfg.x_regs
    WPG: cutlass.Constexpr = V * ELEMENT_BYTES[cfg.w_dtype] // cfg.w_word
    hidden = Float32(cfg.hidden)
    g = Int32(0)
    h_base = Int64(0)
    if cutlass.const_expr(cfg.residual):
        h_base = _row_offset(cfg, cutlass.min(row, rows - 1), h_out[1], h_out[2])
    rs = None
    if cutlass.const_expr(cfg.residual and cfg.stages == 0):
        rs = _load_rows(cfg, x_src, x_base, r_src, r_base, xs, t, lo)
    # Lane folds: granules in ascending order, elements in ascending order, fma.rn from +0. A staged row is read at the
    # CTA's local granule index, a row in global memory at the class granule index.
    for i in cutlass.range_constexpr(K):
        acc[i] = Float32(0.0)
        for j in cutlass.range_constexpr(J):
            lg = t + (i * T + j * CL)
            g = lg
            if cutlass.const_expr(cfg.cluster > 1):
                g = lo + t + (i * T + j * cfg.lanes)
            gx = lg if cutlass.const_expr(cfg.stages > 0) else g
            slot: cutlass.Constexpr = (i * J + j) * V if XR else 0
            if cutlass.const_expr(cfg.ragged and j == J - 1):
                if g < cfg.granules:
                    _fold_granule(cfg, x_src, x_base, r_src, r_base, gx, xs, slot, acc, i, h_out, h_base, g, row < rows, rs)
            else:
                _fold_granule(cfg, x_src, x_base, r_src, r_base, gx, xs, slot, acc, i, h_out, h_base, g, row < rows, rs)

    # Butterfly inside each group, offsets ascending. Every lane ends with the group sum.
    for i in cutlass.range_constexpr(K):
        v = acc[i]
        offset = 1
        for _ in cutlass.range_constexpr(cfg.group.bit_length() - 1):
            v = cute.math.add(v, nvvm.shfl_sync(_FULL, v, offset, 0x1F, nvvm.Shfl.BFLY), rounding=RN)
            offset = offset * 2
        acc[i] = v

    total = acc[0]
    if cutlass.const_expr(cfg.groups > 1 and cfg.cluster == 1):
        # Slot i of the row's warp w holds group w + i * (T // 32).
        base = (rbuf * R + r_in) * cfg.groups
        if lane == 0:
            for i in cutlass.range_constexpr(K):
                red[base + t // 32 + i * (T // 32)] = acc[i]
        cute.arch.sync_threads()
        total = red[base]
        for k in cutlass.range_constexpr(1, cfg.groups):
            total = cute.math.add(total, red[base + k], rounding=RN)
    if cutlass.const_expr(cfg.cluster > 1):
        base = rbuf * cfg.groups
        mbar = mb.iterator + rbuf
        # Every thread stored its part of the previous row group, made from its reads of the group sums, before this
        # barrier; a peer refills this buffer only after this CTA's next push, so it finds those reads done.
        cute.arch.sync_threads()
        if t == 0:
            cute.arch.mbarrier_arrive_and_expect_tx(mbar, cfg.groups * 4)
        # Lane d of each warp pushes the warp's group sums into CTA d's buffer; slot i of warp w holds group
        # lo / 32 + w + i * (T // 32).
        if lane < cfg.cluster:
            for i in cutlass.range_constexpr(K):
                group = lo // 32 + t // 32 + i * (T // 32)
                word = cutlass.Vector.from_elements((acc[i],), Float32).bitcast(Int32)[0]
                cute.arch.store_async_dsmem(red.iterator + (base + _group_slot(cfg, group)), word, mbar, lane)
        _wait_cluster(mbar, phase)
        total = _fold_groups(cfg, red, base, lane)

    mean = cute.math.div(total, hidden, rounding=RN)
    rstd = cute.math.div(Float32(1.0), cute.math.sqrt(cute.math.add(mean, eps, rounding=RN), rounding=RN), rounding=RN)

    if row < rows:
        if cutlass.const_expr(cfg.with_rstd):
            if t == 0:
                if cutlass.const_expr(cfg.cluster > 1):
                    if lo == 0:
                        rstd_out[row] = rstd
                else:
                    rstd_out[row] = rstd
        y_base = _row_offset(cfg, row, y_stride, y_head_stride)
        for i in cutlass.range_constexpr(K):
            for j in cutlass.range_constexpr(J):
                lg = t + (i * T + j * CL)
                g = lg
                if cutlass.const_expr(cfg.cluster > 1):
                    g = lo + t + (i * T + j * cfg.lanes)
                gx = lg if cutlass.const_expr(cfg.stages > 0) else g
                slot: cutlass.Constexpr = (i * J + j) * V if XR else 0
                wslot: cutlass.Constexpr = (i * J + j) * WPG
                if cutlass.const_expr(cfg.ragged and j == J - 1):
                    if g < cfg.granules:
                        _store_granules(cfg, x_src, x_base, gx, xs, ww, slot, wslot, y_ptr, y_base, g, rstd)
                else:
                    _store_granules(cfg, x_src, x_base, gx, xs, ww, slot, wslot, y_ptr, y_base, g, rstd)


@cute.jit
def _store_granules(cfg: cutlass.Constexpr, x_src, x_base, gx, xs, ww, slot: cutlass.Constexpr, wslot: cutlass.Constexpr, y_ptr, y_base, g, rstd):
    """Store granule ``g`` of Y from ``xs[slot:]``, or from granule ``gx`` of the staged row (with a residual add, the
    sum the fold pass wrote over it) when the row is not held in registers."""
    if cutlass.const_expr(not cfg.x_regs):
        _load_floats(x_src, x_base + gx * cfg.vector, cfg.vector, cfg.in_dtype, xs, 0)
    _store_row_granule(cfg, xs, ww, slot, wslot, y_ptr, y_base, g, rstd)


@cute.kernel
def _rmsnorm_kernel(
    cfg: cutlass.Constexpr,
    x_addr: Int64,
    w_addr: Int64,
    y_addr: Int64,
    rstd_addr: Int64,
    rows: Int32,
    x_ld: Int64,
    y_ld: Int64,
    eps: Float32,
    grid: Int32,
    x_hs: Int64,
    y_hs: Int64,
    r_addr: Int64,
    h_addr: Int64,
    r_ld: Int64,
    h_ld: Int64,
    r_hs: Int64,
    h_hs: Int64,
):
    T: cutlass.Constexpr = cfg.threads_per_row
    K: cutlass.Constexpr = cfg.lanes_per_thread
    J: cutlass.Constexpr = cfg.granules_per_lane
    V: cutlass.Constexpr = cfg.vector
    L: cutlass.Constexpr = cfg.lanes
    R: cutlass.Constexpr = cfg.rows_per_cta
    C: cutlass.Constexpr = cfg.cluster
    S: cutlass.Constexpr = K * J * V

    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    r_in = tid // T
    t = tid % T
    lane = tid % 32

    in_word: cutlass.Constexpr = _WORD[ELEMENT_BYTES[cfg.in_dtype]]
    out_word: cutlass.Constexpr = _WORD[ELEMENT_BYTES[cfg.out_dtype]]
    x_ptr = cute.make_ptr(in_word, x_addr, cute.AddressSpace.gmem, assumed_align=cfg.x_align)
    y_ptr = cute.make_ptr(out_word, y_addr, cute.AddressSpace.gmem, assumed_align=cfg.y_align)
    # The residual and the sum are rows of the input dtype, aligned like X.
    r_ptr = cute.make_ptr(in_word, r_addr, cute.AddressSpace.gmem, assumed_align=cfg.x_align)
    h_ptr = cute.make_ptr(in_word, h_addr, cute.AddressSpace.gmem, assumed_align=cfg.x_align)
    rstd_out = None
    if cutlass.const_expr(cfg.with_rstd):
        rstd_out = cute.make_tensor(cute.make_ptr(Float32, rstd_addr, cute.AddressSpace.gmem, assumed_align=4), cute.make_layout((rows,)))

    smem = SmemAllocator()
    red = None
    if cutlass.const_expr(cfg.groups > 1):
        # Two buffers, alternating by row group, so a group's reads finish before the next group's writes without a barrier.
        red = smem.allocate_tensor(Float32, cute.make_layout(2 * R * cfg.groups), byte_alignment=16)
    STG: cutlass.Constexpr = cfg.stages
    xbuf = None
    if cutlass.const_expr(STG > 0):
        # STG row-group buffers: the next STG - 1 row groups stream in while this one is reduced and stored.
        xbuf = smem.allocate_tensor(in_word, cute.make_layout(STG * R * cfg.staged_elements), byte_alignment=16)
    resbuf = None
    if cutlass.const_expr(STG > 0 and cfg.residual):
        resbuf = smem.allocate_tensor(in_word, cute.make_layout(STG * R * cfg.staged_elements), byte_alignment=16)

    # A cluster of C CTAs holds one row: CTA c takes the class lanes from lo = c * L / C and walks the row groups of its
    # cluster. Both group-sum buffers get an mbarrier that the peers' pushes complete; every peer's mbarriers are
    # initialised before any CTA of the cluster pushes.
    lo = 0
    gi = bid
    mb = None
    if cutlass.const_expr(C > 1):
        lo = nvvm.cluster_ctarank() * cfg.cta_lanes
        gi = bid // C
        mb = smem.allocate_tensor(Int64, cute.make_layout(2), byte_alignment=8)
        if tid == 0:
            cute.arch.mbarrier_init(mb.iterator, 1)
            cute.arch.mbarrier_init(mb.iterator + 1, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        cute.arch.cluster_arrive_relaxed(aligned=True)
        cute.arch.cluster_wait()

    # With x_regs the row's widened values stay in registers between the two passes; otherwise the store pass
    # reads each granule back from the staged buffer, which keeps the row out of the register file.
    xs = cute.make_rmem_tensor((S if cfg.x_regs else V,), Float32)
    acc = cute.make_rmem_tensor((K,), Float32)

    # The scale of every granule this thread owns, as raw words, loaded once for all row groups.
    w_word: cutlass.Constexpr = _WORD[cfg.w_word]
    WPG: cutlass.Constexpr = V * ELEMENT_BYTES[cfg.w_dtype] // cfg.w_word
    w_words = cute.make_ptr(w_word, w_addr, cute.AddressSpace.gmem, assumed_align=cfg.w_align)
    ww = cute.make_rmem_tensor((K * J * WPG,), w_word)
    for i in cutlass.range_constexpr(K):
        for j in cutlass.range_constexpr(J):
            g = t + (i * T + j * L)
            if cutlass.const_expr(C > 1):
                g = lo + g
            if cutlass.const_expr(cfg.ragged and j == J - 1):
                g = cutlass.min(g, cfg.granules - 1)  # a lane without this granule stores nothing for it
            _load_words(w_words, Int64(g * WPG), WPG, ww, (i * J + j) * WPG)
    x_stride = cute.assume(x_ld, divby=V)
    y_stride = cute.assume(y_ld, divby=V)
    x_head_stride = x_hs
    y_head_stride = y_hs
    if cutlass.const_expr(cfg.heads > 1):
        x_head_stride = cute.assume(x_hs, divby=V)
        y_head_stride = cute.assume(y_hs, divby=V)
    res = None
    h_out = None
    if cutlass.const_expr(cfg.residual):
        r_head_stride = r_hs
        h_head_stride = h_hs
        if cutlass.const_expr(cfg.heads > 1):
            r_head_stride = cute.assume(r_hs, divby=V)
            h_head_stride = cute.assume(h_hs, divby=V)
        res = (r_ptr, cute.assume(r_ld, divby=V), r_head_stride)
        h_out = (h_ptr, cute.assume(h_ld, divby=V), h_head_stride)

    _walk_row_groups(
        cfg,
        x_ptr,
        x_stride,
        x_head_stride,
        res,
        xbuf,
        resbuf,
        gi,
        grid,
        rows,
        t,
        lane,
        r_in,
        xs,
        acc,
        ww,
        red,
        y_ptr,
        y_stride,
        y_head_stride,
        h_out,
        rstd_out,
        eps,
        lo,
        mb,
    )
    if cutlass.const_expr(C > 1):
        # No CTA exits while a peer's push into it may still be in flight.
        cute.arch.cluster_arrive_relaxed(aligned=True)
        cute.arch.cluster_wait()


_rmsnorm_kernel.set_name_prefix("cudnn", remove_cutlass_symbol=True)


@cute.jit
def _walk_row_groups(
    cfg: cutlass.Constexpr,
    x_ptr,
    x_stride,
    x_head_stride,
    res,
    xbuf,
    resbuf,
    gi,
    grid,
    rows,
    t,
    lane,
    r_in,
    xs,
    acc,
    ww,
    red,
    y_ptr,
    y_stride,
    y_head_stride,
    h_out,
    rstd_out,
    eps,
    lo,
    mb,
):
    """The CTA's (or cluster's) row groups ``gi, gi + grid, ...``, each staged ``stages - 1`` groups ahead. ``res`` and
    ``h_out`` hold the pointer, token stride and head stride of the residual and the sum of a residual add."""
    R: cutlass.Constexpr = cfg.rows_per_cta
    STG: cutlass.Constexpr = cfg.stages
    it = Int32(0)  # row groups this CTA has finished
    if cutlass.const_expr(STG > 0):
        for s in cutlass.range_constexpr(STG - 1):
            _stage_rows(cfg, xbuf, resbuf, Int32(s), x_ptr, x_stride, x_head_stride, res, gi + s * grid, rows, r_in, t, lo)
    while gi * R < rows:
        row = gi * R + r_in
        x_base = _row_offset(cfg, cutlass.min(row, rows - 1), x_stride, x_head_stride)
        x_src = x_ptr
        r_src = x_ptr
        r_base = x_base
        if cutlass.const_expr(cfg.residual):
            r_src = res[0]
            r_base = _row_offset(cfg, cutlass.min(row, rows - 1), res[1], res[2])
        if cutlass.const_expr(STG > 0):
            # The buffer refilled here was read by this thread one iteration ago.
            _stage_rows(cfg, xbuf, resbuf, (it + (STG - 1)) % STG, x_ptr, x_stride, x_head_stride, res, gi + (STG - 1) * grid, rows, r_in, t, lo)
            cute.arch.cp_async_wait_group(STG - 1)  # this thread's copies of the current row group have landed
            x_src = xbuf.iterator
            x_base = ((it % STG) * R + r_in) * cfg.staged_elements
            if cutlass.const_expr(cfg.residual):
                r_src = resbuf.iterator
                r_base = x_base
        phase = 0
        if cutlass.const_expr(cfg.cluster > 1):
            phase = (it // 2) % 2  # each buffer's mbarrier completes every second row group
        _row_group(
            cfg,
            x_src,
            x_base,
            r_src,
            r_base,
            row,
            rows,
            it % 2,
            t,
            lane,
            r_in,
            xs,
            acc,
            ww,
            red,
            y_ptr,
            y_stride,
            y_head_stride,
            h_out,
            rstd_out,
            eps,
            lo,
            mb,
            phase,
        )
        gi = gi + grid
        it = it + 1


@cute.jit
def _store_row_granule(cfg: cutlass.Constexpr, xs, ww, slot: cutlass.Constexpr, wslot: cutlass.Constexpr, y_ptr, y_base, g, rstd):
    """``y = out(mul.rn(mul.rn(x, rstd), w))`` for the granule ``g`` held at ``xs[slot:]`` with its scale words at ``ww[wslot:]``."""
    V: cutlass.Constexpr = cfg.vector
    out_et: cutlass.Constexpr = _ELEMENT[cfg.out_dtype]
    out_word: cutlass.Constexpr = _WORD[ELEMENT_BYTES[cfg.out_dtype]]
    WPG: cutlass.Constexpr = V * ELEMENT_BYTES[cfg.w_dtype] // cfg.w_word
    ws = cutlass.Vector.from_elements(tuple(ww[wslot + q] for q in range(WPG)), _WORD[cfg.w_word]).bitcast(_ELEMENT[cfg.w_dtype])
    chunk: cutlass.Constexpr = cfg.y_align // ELEMENT_BYTES[cfg.out_dtype]
    for c in cutlass.range_constexpr(V // chunk):
        ys = []
        # Element pairs share one mul.rn.f32x2, which rounds each half as mul.rn does; a one-element granule uses mul.rn.
        for e in cutlass.range_constexpr(0, chunk - 1, 2):
            k: cutlass.Constexpr = c * chunk + e
            scaled = cute.arch.mul_packed_f32x2((xs[slot + k], xs[slot + k + 1]), (rstd, rstd), rnd="rn", ftz=False)
            y = cute.arch.mul_packed_f32x2(scaled, (ws[k].to(Float32), ws[k + 1].to(Float32)), rnd="rn", ftz=False)
            ys.append(y[0].to(out_et))
            ys.append(y[1].to(out_et))
        if cutlass.const_expr(chunk == 1):
            k: cutlass.Constexpr = c
            ys.append(cute.math.mul(cute.math.mul(xs[slot + k], rstd, rounding=RN), ws[k].to(Float32), rounding=RN).to(out_et))
            one = cute.make_tensor(cute.recast_ptr(y_ptr + (y_base + Int64(g * V + c)), dtype=out_et), cute.make_layout(1))
            one[0] = ys[0]
        else:
            words = cutlass.Vector.from_elements(tuple(ys), out_et).bitcast(out_word)
            nvvm.store_ext(words, y_ptr + (y_base + Int64(g * V + c * chunk)))


@cute.jit
def _launch(
    cfg: cutlass.Constexpr,
    x_addr: Int64,
    w_addr: Int64,
    y_addr: Int64,
    rstd_addr: Int64,
    rows: Int32,
    x_ld: Int64,
    y_ld: Int64,
    eps: Float32,
    grid: Int32,
    x_hs: Int64,
    y_hs: Int64,
    r_addr: Int64,
    h_addr: Int64,
    r_ld: Int64,
    h_ld: Int64,
    r_hs: Int64,
    h_hs: Int64,
    stream: cuda.CUstream,
):
    kernel = _rmsnorm_kernel(cfg, x_addr, w_addr, y_addr, rstd_addr, rows, x_ld, y_ld, eps, grid, x_hs, y_hs, r_addr, h_addr, r_ld, h_ld, r_hs, h_hs)
    if cutlass.const_expr(cfg.cluster > 1):
        # ``grid`` counts clusters.
        kernel.launch(grid=(grid * cfg.cluster, 1, 1), block=(cfg.cta_threads, 1, 1), cluster=(cfg.cluster, 1, 1), stream=stream)
    else:
        kernel.launch(grid=(grid, 1, 1), block=(cfg.cta_threads, 1, 1), stream=stream)


@dataclass(frozen=True)
class Compiled:
    """A compiled launch of one class, placement and dtype combination; rows, strides and grid are runtime.

    ``x_ld`` and ``y_ld`` are the token strides and ``x_hs`` and ``y_hs`` the head strides of a config with several rows
    per token; with one row per token the head strides are unused. A config with a residual add also reads the residual
    ``residual`` and writes the sum ``h``, at token strides ``r_ld`` / ``h_ld`` and head strides ``r_hs`` / ``h_hs``.
    """

    launch: object
    config: KernelConfig

    def execute(
        self,
        x: int,
        w: int,
        y: int,
        rstd: int,
        rows: int,
        x_ld: int,
        y_ld: int,
        eps: float,
        grid: int,
        stream,
        x_hs: Optional[int] = None,
        y_hs: Optional[int] = None,
        residual: int = 0,
        h: int = 0,
        r_ld: Optional[int] = None,
        h_ld: Optional[int] = None,
        r_hs: Optional[int] = None,
        h_hs: Optional[int] = None,
    ) -> None:
        """Launch on ``rows`` rows at token strides ``x_ld`` / ``y_ld``; a kernel compiled for several heads per token
        also takes their head strides ``x_hs`` / ``y_hs``, and one compiled with a residual add the residual and sum
        pointers and strides."""
        cfg = self.config
        if cfg.heads > 1 and (x_hs is None or y_hs is None):
            raise ValueError(f"batch_invariant_rmsnorm: a kernel compiled for {cfg.heads} heads per token needs the head strides of X and Y")
        if cfg.residual:
            if not residual or not h or r_ld is None or h_ld is None or (cfg.heads > 1 and (r_hs is None or h_hs is None)):
                raise ValueError("batch_invariant_rmsnorm: a kernel compiled with a residual add needs the residual and sum pointers and strides")
        elif residual or h:
            raise ValueError("batch_invariant_rmsnorm: a kernel compiled without a residual add takes no residual or sum")
        self.launch(
            x,
            w,
            y,
            rstd or 0,
            rows,
            x_ld,
            y_ld,
            eps,
            grid,
            x_hs or 0,
            y_hs or 0,
            residual,
            h,
            r_ld or 0,
            h_ld or 0,
            r_hs or 0,
            h_hs or 0,
            cuda.CUstream(stream),
        )


def compile_config(cfg: KernelConfig, device: int) -> Compiled:
    with device_context(device):
        launch = compile_cached(
            _launch,
            cfg,
            *([Int64(0)] * 4),
            Int32(1),
            Int64(cfg.hidden),
            Int64(cfg.hidden),
            Float32(0.0),
            Int32(1),
            Int64(cfg.hidden),
            Int64(cfg.hidden),
            *([Int64(0)] * 2),
            *([Int64(cfg.hidden)] * 4),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False),
            cache_key=f"batch_invariant_rmsnorm_v2_{cfg}",
            symbol="batch_invariant_rmsnorm",
            options="--enable-tvm-ffi",
        )
    return Compiled(launch, cfg)


def build(
    rows: int,
    hidden: int,
    in_dtype: str,
    w_dtype: str,
    out_dtype: str,
    with_rstd: bool,
    device: int,
    knobs: Knobs | None = None,
    heads: int = 1,
    residual: bool = False,
):
    """The schedule and compiled launch for ``rows`` rows of ``hidden`` elements, ``heads`` rows per token, each the sum of
    a row of X and a row of the residual with ``residual``."""
    schedule = select_schedule(rows, hidden, in_dtype, device, knobs, residual)
    cfg = make_config(schedule.cls, schedule.knobs, w_dtype, out_dtype, with_rstd, heads)
    return schedule, compile_config(cfg, device)
