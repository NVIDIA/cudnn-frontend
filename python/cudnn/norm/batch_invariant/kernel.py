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
granule, so the store pass reads one buffer and does not add again (a class
that keeps the FP32 sum adds the two staged granules again instead); a row read
straight from global memory is loaded whole before the first granule of the
sum is stored, since a load after a store that may alias it waits for it. Every
thread reads a granule of an input row before it writes the same granule of an
output row, a store pass that reads the row back reads the staged copy, and
only the thread that owns a granule touches it, so an output may overwrite an
input of the same layout in place. A row past the end reads the last row,
whose values it discards; in place, that row may be rewritten meanwhile.

With a quantized output the store pass also encodes each granule of Y as the
class defines (``_spec.QuantEpilogue``) and writes the codes to Q; Y itself is
then written only when the graph outputs it or a copy of it, in its declared
dtype or converted from it. The FP8 (or NVFP4 global) scale is
read from device memory once per thread. Under a block-scaled recipe the lanes
holding a block share its amax by xor shuffles, so every thread runs the store
pass of every row group and only the stores are predicated; the first lane of a
block writes its scale byte (in each of the two layouts when the kernel writes
both), and after the walk the grid zeroes the padding rows
of the 128x4 scale layout. A block's encode scale is a function of its scale
byte (and of the NVFP4 global scale), so each CTA's first row group fills a
shared-memory table of the recipe's encode scale for every byte value, and the
blocks look theirs up instead of dividing. The 1x128 FP8 recipe stores an FP32
scale per block instead, by row or by column, with no table: every lane of the
block forms the encode scale from the amax with a ``div.rn``, and the block's
first lane the FP32 scale with another as it stores it. In the column layout
each column is padded to ``SCALE_COLUMN_ALIGN`` rows, and the first lanes of the
launch's last row also zero the padding entries below it.

Every row of X, the residual, the sum, Y and Q starts on a granule boundary, and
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
from cudnn.quantize.batch_invariant import mx_spec, nvfp4_spec
from cudnn.quantize.batch_invariant.blocks import cvt_f32_to_ue8m0, pack_block_codes
from cudnn.quantize.batch_invariant.cute_ext import CuteF32
from cudnn.quantize.batch_invariant.cvt_fp8 import cvt_f32_to_e4m3, cvt_f32x2_to_fp8x2, cvt_f32x8_to_e2m1x8
from cudnn.quantize.batch_invariant.layout import SF_COL_TILE, SF_ROW_TILE, padded_sf_cols

from ._knobs import Knobs
from ._schedule import select_schedule
from ._spec import (
    ELEMENT_BYTES,
    FP8_1X128,
    GROUPS_PER_BLOCK,
    SCALE_COLUMN_ALIGN,
    SCALE_TABLE_ENTRIES,
    VECTOR_BYTES,
    QuantEpilogue,
    RmsNormClass,
    fp8_1x128_floor,
    fp8_1x128_inv,
    fp8_1x128_quant_pre,
    fp8_1x128_scale,
)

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
    #: The encoding of the quantized output Q, if the kernel writes one; ``out_dtype`` is then the dtype Y is rounded to
    #: before it is encoded.
    quant: Optional[QuantEpilogue] = None
    #: Y is written; without it the kernel writes only Q (and the sum and inverse RMS).
    store_y: bool = True
    #: Layout of the scales of a block-scaled Q: ``"linear"`` (rows of ``hidden / block`` scales) or, for scale bytes,
    #: ``"128x4"``; for FP32 scales, ``"column"``: block ``b`` of row ``r`` at ``b * round_up(rows, SCALE_COLUMN_ALIGN) + r``.
    sf_layout: str = ""
    #: Programmatic dependent launch: the kernel waits for the preceding grid before its first global access and
    #: releases the next grid once its row groups are written.
    pdl: bool = False
    #: The residual add's row is the FP32 sum, written out rounded to the input dtype (``_spec``).
    fp32_sum: bool = False
    #: The dtype of the identity copy of a quantized Y the kernel stores in place of Y (``store_y``): Y converted from
    #: ``out_dtype`` with ``cvt.rn``. A block-scaled kernel stores a copy as it encodes each granule, Y itself after.
    copy_dtype: str = ""
    #: The scale bytes of a 128x4 ``sf_layout`` are also written in the linear layout, at a second address.
    sf_linear: bool = False

    @property
    def block(self) -> int:
        """Elements per scale byte of Q; 0 without a block-scaled quantization."""
        return self.quant.block if self.quant is not None else 0

    @property
    def y_dtype(self) -> str:
        """The dtype the kernel stores Y in."""
        return self.copy_dtype or self.out_dtype

    @property
    def scale_table(self) -> bool:
        """The kernel keeps a table of the encode scale of every scale byte: a recipe with byte scales."""
        return self.block > 0 and self.quant.byte_scales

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
        return min(VECTOR_BYTES, self.vector * ELEMENT_BYTES[self.y_dtype])

    @property
    def q_align(self) -> int:
        """Bytes of one Q store: a granule of codes."""
        return self.vector * self.quant.element_bits // 8 if self.quant is not None else 1

    @property
    def sf_align(self) -> int:
        """Bytes the scales start at a multiple of: 16 for the 128x4 layout, whose padding rows take 16-byte stores; 4
        for FP32 scales, and for linear rows of scale bytes the kernel writes a word (four blocks) at a time; else 1."""
        if self.sf_layout == "128x4":
            return 16
        if self.block and self.quant.float_scales:
            return 4
        return self.sf_linear_align if self.sf_layout else 1

    @property
    def sf_linear_align(self) -> int:
        """Bytes the linear scale bytes start at a multiple of: 4 for rows the kernel writes a word (four blocks) at a
        time, else 1."""
        return 4 if (self.hidden // self.quant.block) % SF_COL_TILE == 0 else 1

    @property
    def w_align(self) -> int:
        """Bytes of one scale load: a granule of the scale, up to 16 bytes."""
        return min(VECTOR_BYTES, self.vector * ELEMENT_BYTES[self.w_dtype])

    @property
    def w_word(self) -> int:
        """Bytes of the words a thread keeps its scale granules in: 32-bit unless a granule is smaller."""
        return min(4, self.vector * ELEMENT_BYTES[self.w_dtype])


def make_config(
    cls: RmsNormClass,
    knobs: Knobs,
    w_dtype: str,
    out_dtype: str,
    with_rstd: bool,
    heads: int = 1,
    store_y: bool = True,
    sf_layout: str = "",
    pdl: bool = False,
    copy_dtype: str = "",
    sf_linear: bool = False,
) -> KernelConfig:
    quant = cls.quant
    if quant is None and not store_y:
        raise ValueError("batch_invariant_rmsnorm: a kernel writes Y, a quantized Y, or both")
    if quant is not None and quant.leaf_dtype != out_dtype:
        raise ValueError(f"batch_invariant_rmsnorm: Y is declared {out_dtype}, but its quantization reads {quant.leaf_dtype}")
    if copy_dtype and (quant is None or not store_y or copy_dtype not in ELEMENT_BYTES):
        raise ValueError(f"batch_invariant_rmsnorm: a {copy_dtype} copy of Y is stored beside a quantization of a {out_dtype} Y only")
    block = quant.block if quant is not None else 0
    layouts = ("linear", "column") if block and quant.float_scales else ("linear", "128x4")
    if (sf_layout in layouts) != (block > 0) or (block and cls.hidden % block) or (sf_linear and sf_layout != "128x4"):
        raise ValueError(f"batch_invariant_rmsnorm: {quant} with scale layout {sf_layout!r} does not fit rows of {cls.hidden}")
    if block and block // cls.vector > 32:
        # A block's maximum is a shuffle among the lanes that hold it, which must lie in one warp.
        raise ValueError(f"batch_invariant_rmsnorm: blocks of {block} elements span more than a warp of {cls.vector}-element granules")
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
        quant=quant,
        store_y=store_y,
        sf_layout=sf_layout,
        pdl=pdl,
        fp32_sum=cls.fp32_sum,
        copy_dtype=copy_dtype,
        sf_linear=sf_linear,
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
    """Replace ``xs[slot:]`` by its sum with ``rs[rslot:]``, rounded to the input dtype unless the class keeps the FP32
    sum."""
    for e in cutlass.range_constexpr(cfg.vector):
        total = cute.math.add(xs[slot + e], rs[rslot + e], rounding=RN)
        if cutlass.const_expr(cfg.in_dtype != "fp32" and not cfg.fp32_sum):
            total = total.to(_ELEMENT[cfg.in_dtype]).to(Float32)
        xs[slot + e] = total


@cute.jit
def _store_granule(cfg: cutlass.Constexpr, xs, slot: cutlass.Constexpr, ptr, base, g):
    """Store ``xs[slot:]``, rounded to the input dtype (values of it, or an FP32 sum), as granule ``g`` of the row at
    ``ptr + base``."""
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
        if cutlass.const_expr(not cfg.x_regs and not cfg.fp32_sum):
            # The store pass reads the sum back from X's staged granule, which only this thread reads and refills. An
            # FP32 sum does not fit the staged granule; the store pass adds the two staged granules again instead.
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
    q_out,
    rstd_out,
    eps,
    lo,
    mb,
    phase,
    first,
):
    """Reduce and store the row group whose rows this thread's row is read from ``x_src + x_base`` (and with a residual
    add from ``r_src + r_base``); ``rbuf`` picks the group-sum buffer, whose mbarrier completes ``phase`` in a cluster.
    ``h_out`` holds the pointer, token stride and head stride the sum is written at, and ``q_out`` those of Q, the
    FP8 scale, the scale bytes and the encode-scale table; ``first`` is set for the CTA's first row group, which fills
    the table."""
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

    if cutlass.const_expr(cfg.scale_table):
        # After the fold, so that the global scale the table depends on has landed. The reduction's barrier below orders
        # the fill before the first lookup; a row group that reduces within its warp has none and takes one here.
        if first:
            _fill_scale_table(cfg, q_out[5], q_out[3], r_in * T + t)
            if cutlass.const_expr(cfg.groups == 1 and cfg.cluster == 1):
                cute.arch.sync_threads()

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
    if cutlass.const_expr(cfg.quant is not None):
        # The terms take slot 6; the linear scale bytes of a kernel that writes both layouts move to slot 7.
        q_out = (*q_out[:6], _quant_terms(cfg, q_out[3]), *q_out[6:])

    if cutlass.const_expr(cfg.block == 0):
        if row < rows:
            _store_rstd(cfg, rstd_out, row, t, lo, rstd)
            y_base = _row_offset(cfg, row, y_stride, y_head_stride)
            q_base = y_base
            if cutlass.const_expr(cfg.quant is not None):
                q_base = _row_offset(cfg, row, q_out[1], q_out[2])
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
                            _store_granules(cfg, (x_src, r_src, x_base), gx, xs, ww, slot, wslot, y_ptr, y_base, q_out, q_base, g, rstd)
                    else:
                        _store_granules(cfg, (x_src, r_src, x_base), gx, xs, ww, slot, wslot, y_ptr, y_base, q_out, q_base, g, rstd)
    else:
        # A block's amax is a shuffle across the lanes that hold the block, so every thread encodes every granule of its
        # row group: a row past the end encodes the clamped row it read, and a lane past the row's granules encodes
        # values it never stores. The stores follow the encoding of the whole row group under one test of the row, so
        # that the granules' encoding chains (amax, shuffles, scale, codes) overlap.
        kept = cutlass.min(row, rows - 1)
        y_base = _row_offset(cfg, kept, y_stride, y_head_stride)
        # Byte offsets of the row in Q (codes of half a byte pack two to a byte; rows start on whole granules) and of
        # its scale bytes, formed once per row group.
        q_at = _row_offset(cfg, kept, q_out[1], q_out[2])
        if cutlass.const_expr(cfg.quant.element_bits == 4):
            q_at = q_at >> 1
        sf_row = _sf_row(cfg, row, cfg.sf_layout) if cutlass.const_expr(cfg.scale_table) else _scale_row(cfg, row, rows)
        at = ((x_src, r_src, x_base), y_ptr, y_base, q_at, sf_row)
        _block_row_group(cfg, at, row, rows, t, lo, xs, ww, q_out, rstd_out, rstd)


@cute.jit
def _block_row_group(cfg: cutlass.Constexpr, at, row, rows, t, lo, xs, ww, q_out, rstd_out, rstd):
    """Encode every granule of a thread's row (see :func:`_encode_block_granule`), then, for a row of the launch, store
    them and the inverse RMS. ``at`` holds the row's staged sources (see :func:`_read_back`), Y pointer and offset, Q
    byte offset and scale byte offset. A copy of Y is stored as each granule is encoded, so that no granule's values
    stay live until the stores after the row group's encoding."""
    T: cutlass.Constexpr = cfg.threads_per_row
    K: cutlass.Constexpr = cfg.lanes_per_thread
    J: cutlass.Constexpr = cfg.granules_per_lane
    V: cutlass.Constexpr = cfg.vector
    CL: cutlass.Constexpr = cfg.cta_lanes
    XR: cutlass.Constexpr = cfg.x_regs
    WPG: cutlass.Constexpr = V * ELEMENT_BYTES[cfg.w_dtype] // cfg.w_word
    staged, y_ptr, y_base, q_at, sf_row = at
    # The 1x128 FP8 encoding divides once per granule (twice in a block's first lane), and a division's slow path is a
    # call: encodings held across the calls until the row's stores spill on wide rows, so each granule is stored as soon
    # as it is encoded.
    at_once: cutlass.Constexpr = not cfg.scale_table
    encoded = []
    for i in cutlass.range_constexpr(K):
        for j in cutlass.range_constexpr(J):
            lg = t + (i * T + j * CL)
            g = lg
            if cutlass.const_expr(cfg.cluster > 1):
                g = lo + t + (i * T + j * cfg.lanes)
            gx = lg if cutlass.const_expr(cfg.stages > 0) else g
            slot: cutlass.Constexpr = (i * J + j) * V if XR else 0
            wslot: cutlass.Constexpr = (i * J + j) * WPG
            ragged: cutlass.Constexpr = cfg.ragged and j == J - 1
            granule = _encode_block_granule(cfg, staged, gx, xs, ww, slot, wslot, q_out, g, rstd, ragged)
            if cutlass.const_expr(cfg.copy_dtype != ""):
                if row < rows:
                    if cutlass.const_expr(ragged):
                        if g < cfg.granules:
                            _store_y(cfg, granule[0], y_ptr, y_base, g)
                    else:
                        _store_y(cfg, granule[0], y_ptr, y_base, g)
            if cutlass.const_expr(at_once):
                if row < rows:
                    if cutlass.const_expr(ragged):
                        if g < cfg.granules:
                            _store_block_granule(cfg, granule, y_ptr, y_base, q_out, q_at, sf_row, g, row)
                    else:
                        _store_block_granule(cfg, granule, y_ptr, y_base, q_out, q_at, sf_row, g, row)
            else:
                encoded.append((g, ragged, granule))
    if row < rows:
        _store_rstd(cfg, rstd_out, row, t, lo, rstd)
        for k in cutlass.range_constexpr(len(encoded)):
            g, ragged, granule = encoded[k]
            if cutlass.const_expr(ragged):
                if g < cfg.granules:
                    _store_block_granule(cfg, granule, y_ptr, y_base, q_out, q_at, sf_row, g, row)
            else:
                _store_block_granule(cfg, granule, y_ptr, y_base, q_out, q_at, sf_row, g, row)


@cute.jit
def _store_rstd(cfg: cutlass.Constexpr, rstd_out, row, t, lo, rstd):
    """Store the inverse RMS of row ``row`` from the row's first thread (of the cluster's first CTA)."""
    if cutlass.const_expr(cfg.with_rstd):
        if t == 0:
            if cutlass.const_expr(cfg.cluster > 1):
                if lo == 0:
                    rstd_out[row] = rstd
            else:
                rstd_out[row] = rstd


@cute.jit
def _read_back(cfg: cutlass.Constexpr, staged, gx, xs):
    """Read granule ``gx`` of a staged row into ``xs[0:]`` for the store pass: ``staged`` holds the staged X and
    residual and the row's offset in both. With a residual add it is the sum the fold pass wrote over X's granule; an
    FP32 sum is added again from both staged granules, as the fold pass added it."""
    x_src, r_src, base = staged
    V: cutlass.Constexpr = cfg.vector
    _load_floats(x_src, base + gx * V, V, cfg.in_dtype, xs, 0)
    if cutlass.const_expr(cfg.fp32_sum):
        rs = cute.make_rmem_tensor((V,), Float32)
        _load_floats(r_src, base + gx * V, V, cfg.in_dtype, rs, 0)
        _add_granule(cfg, xs, 0, rs, 0)


@cute.jit
def _store_granules(cfg: cutlass.Constexpr, staged, gx, xs, ww, slot: cutlass.Constexpr, wslot: cutlass.Constexpr, y_ptr, y_base, q_out, q_base, g, rstd):
    """Store granule ``g`` of Y (and of Q) from ``xs[slot:]``, or from granule ``gx`` of the staged row (see
    :func:`_read_back`) when the row is not held in registers."""
    if cutlass.const_expr(not cfg.x_regs):
        _read_back(cfg, staged, gx, xs)
    _store_row_granule(cfg, xs, ww, slot, wslot, y_ptr, y_base, q_out, q_base, g, rstd)


@cute.jit
def _encode_block_granule(
    cfg: cutlass.Constexpr,
    staged,
    gx,
    xs,
    ww,
    slot: cutlass.Constexpr,
    wslot: cutlass.Constexpr,
    q_out,
    g,
    rstd,
    ragged: cutlass.Constexpr,
):
    """Y and its block-scaled encoding (see :func:`_encode_block`) for granule ``g`` of the row held at ``xs[slot:]``, or
    read back from granule ``gx`` of the staged row (see :func:`_read_back`) when the row is not held in registers.
    Every lane encodes; a lane reads its granule back only when the row has it (``ragged`` marks the slot where it may
    not). Returns ``(leaves, codes, scale byte, scale word)``."""
    if cutlass.const_expr(not cfg.x_regs):
        if cutlass.const_expr(ragged):
            if g < cfg.granules:
                _read_back(cfg, staged, gx, xs)
        else:
            _read_back(cfg, staged, gx, xs)
    leaves = _y_values(cfg, xs, ww, slot, wslot, rstd)
    return (leaves, *_encode_block(cfg, leaves, q_out, g, ragged))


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
    q_addr: Int64,
    q_ld: Int64,
    q_hs: Int64,
    s_addr: Int64,
    sf_addr: Int64,
    sf_linear_addr,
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
    y_word: cutlass.Constexpr = _WORD[ELEMENT_BYTES[cfg.y_dtype]]
    x_ptr = cute.make_ptr(in_word, x_addr, cute.AddressSpace.gmem, assumed_align=cfg.x_align)
    y_ptr = cute.make_ptr(y_word, y_addr, cute.AddressSpace.gmem, assumed_align=cfg.y_align)
    # The residual and the sum are rows of the input dtype, aligned like X.
    r_ptr = cute.make_ptr(in_word, r_addr, cute.AddressSpace.gmem, assumed_align=cfg.x_align)
    h_ptr = cute.make_ptr(in_word, h_addr, cute.AddressSpace.gmem, assumed_align=cfg.x_align)
    # Q is addressed in bytes (codes of one byte, or packed pairs of half a byte); a granule of codes is one store.
    q_ptr = cute.make_ptr(cutlass.Uint8, q_addr, cute.AddressSpace.gmem, assumed_align=cfg.q_align)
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
    table = None
    if cutlass.const_expr(cfg.scale_table):
        # The encode scale of every scale byte, filled by the CTA's first row group (_fill_scale_table).
        table = smem.allocate_tensor(Float32, cute.make_layout(SCALE_TABLE_ENTRIES), byte_alignment=16)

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

    if cutlass.const_expr(cfg.pdl):
        # Everything above touches no global memory; the operands may be the preceding grid's outputs.
        cute.arch.griddepcontrol_wait()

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
    q_out = None
    if cutlass.const_expr(cfg.quant is not None):
        q_head_stride = q_hs
        if cutlass.const_expr(cfg.heads > 1):
            q_head_stride = cute.assume(q_hs, divby=V)
        # The FP8 scale (or the NVFP4 global scale), loaded once per thread for all row groups. The terms of the encoding
        # formed from it (_quant_terms, _fill_scale_table) wait for the load, so they are formed after a row group's
        # fold, by when the load has landed, rather than holding up the first row's loads.
        factor = Float32(1.0)
        if cutlass.const_expr(cfg.quant.factor_op != ""):
            factor = cute.make_tensor(cute.make_ptr(Float32, s_addr, cute.AddressSpace.gmem, assumed_align=4), cute.make_layout(1))[0]
        # Scale bytes of a block-scaled Q: one byte per block, and 16-byte zero chunks in the padding rows; with both
        # layouts, the linear bytes too; or one FP32 scale per block.
        sf_type: cutlass.Constexpr = Float32 if cfg.block and cfg.quant.float_scales else cutlass.Uint8
        sf_ptr = cute.make_ptr(sf_type, sf_addr, cute.AddressSpace.gmem, assumed_align=cfg.sf_align)
        q_out = (q_ptr, cute.assume(q_ld, divby=V), q_head_stride, factor, sf_ptr, table)
        if cutlass.const_expr(cfg.sf_linear):
            q_out = (*q_out, cute.make_ptr(cutlass.Uint8, sf_linear_addr, cute.AddressSpace.gmem, assumed_align=cfg.sf_linear_align))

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
        q_out,
        rstd_out,
        eps,
        lo,
        mb,
    )
    if cutlass.const_expr(cfg.pdl):
        # The next grid may start; its griddepcontrol.wait still waits for every write of this one.
        cute.arch.griddepcontrol_launch_dependents()
    if cutlass.const_expr(cfg.sf_layout == "128x4"):
        _zero_sf_padding(cfg, q_out[4], rows, bid, tid, grid * C)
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
    q_out,
    rstd_out,
    eps,
    lo,
    mb,
):
    """The CTA's (or cluster's) row groups ``gi, gi + grid, ...``, each staged ``stages - 1`` groups ahead. ``res`` and
    ``h_out`` hold the pointer, token stride and head stride of the residual and the sum of a residual add, ``q_out``
    those of Q, the FP8 scale, the scale bytes and the encode-scale table."""
    R: cutlass.Constexpr = cfg.rows_per_cta
    STG: cutlass.Constexpr = cfg.stages
    it = Int32(0)  # row groups this CTA has finished
    if cutlass.const_expr(STG > 0):
        for s in cutlass.range_constexpr(STG - 1):
            _stage_rows(cfg, xbuf, resbuf, Int32(s), x_ptr, x_stride, x_head_stride, res, gi + s * grid, rows, r_in, t, lo)
    # 64-bit: after a one-group CTA's iteration ``gi * R`` reaches about twice the row count, past 2^31 from 2^30 rows.
    while Int64(gi) * R < rows:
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
            q_out,
            rstd_out,
            eps,
            lo,
            mb,
            phase,
            it == 0,
        )
        gi = gi + grid
        it = it + 1


@cute.jit
def _y_values(cfg: cutlass.Constexpr, xs, ww, slot: cutlass.Constexpr, wslot: cutlass.Constexpr, rstd):
    """``y = out(mul.rn(mul.rn(x, rstd), w))`` for the granule held at ``xs[slot:]`` with its scale words at
    ``ww[wslot:]``: the granule's values of Y, in Y's dtype."""
    V: cutlass.Constexpr = cfg.vector
    out_et: cutlass.Constexpr = _ELEMENT[cfg.out_dtype]
    WPG: cutlass.Constexpr = V * ELEMENT_BYTES[cfg.w_dtype] // cfg.w_word
    ws = cutlass.Vector.from_elements(tuple(ww[wslot + q] for q in range(WPG)), _WORD[cfg.w_word]).bitcast(_ELEMENT[cfg.w_dtype])
    ys = []
    if cutlass.const_expr(V == 1):
        ys.append(cute.math.mul(cute.math.mul(xs[slot], rstd, rounding=RN), ws[0].to(Float32), rounding=RN).to(out_et))
    else:
        # Element pairs share one mul.rn.f32x2, which rounds each half as mul.rn does.
        for e in cutlass.range_constexpr(0, V, 2):
            scaled = cute.arch.mul_packed_f32x2((xs[slot + e], xs[slot + e + 1]), (rstd, rstd), rnd="rn", ftz=False)
            y = cute.arch.mul_packed_f32x2(scaled, (ws[e].to(Float32), ws[e + 1].to(Float32)), rnd="rn", ftz=False)
            ys.append(y[0].to(out_et))
            ys.append(y[1].to(out_et))
    return ys


@cute.jit
def _store_y(cfg: cutlass.Constexpr, leaves, y_ptr, y_base, g):
    """Store granule ``g`` of Y, its values ``leaves`` in Y's dtype, in accesses of up to ``y_align`` bytes; a copy in
    another dtype converts each value, widened exactly, with ``cvt.rn``."""
    V: cutlass.Constexpr = cfg.vector
    out_et: cutlass.Constexpr = _ELEMENT[cfg.y_dtype]
    chunk: cutlass.Constexpr = cfg.y_align // ELEMENT_BYTES[cfg.y_dtype]
    if cutlass.const_expr(cfg.y_dtype != cfg.out_dtype):
        leaves = [leaf.to(Float32).to(out_et) for leaf in leaves]
    for c in cutlass.range_constexpr(V // chunk):
        if cutlass.const_expr(chunk == 1):
            one = cute.make_tensor(cute.recast_ptr(y_ptr + (y_base + Int64(g * V + c)), dtype=out_et), cute.make_layout(1))
            one[0] = leaves[c]
        else:
            words = cutlass.Vector.from_elements(tuple(leaves[c * chunk : (c + 1) * chunk]), out_et).bitcast(_WORD[ELEMENT_BYTES[cfg.y_dtype]])
            nvvm.store_ext(words, y_ptr + (y_base + Int64(g * V + c * chunk)))


@cute.jit
def _store_row_granule(cfg: cutlass.Constexpr, xs, ww, slot: cutlass.Constexpr, wslot: cutlass.Constexpr, y_ptr, y_base, q_out, q_base, g, rstd):
    """Granule ``g`` of Y held at ``xs[slot:]`` with its scale words at ``ww[wslot:]`` (see :func:`_y_values`): stored to Y
    unless the kernel writes only Q, and under the per-tensor recipe encoded into Q."""
    leaves = _y_values(cfg, xs, ww, slot, wslot, rstd)
    if cutlass.const_expr(cfg.store_y):
        _store_y(cfg, leaves, y_ptr, y_base, g)
    if cutlass.const_expr(cfg.quant is not None):
        _store_codes(cfg, leaves, q_out, q_base, g)


@cute.jit
def _encode_block(cfg: cutlass.Constexpr, leaves, q_out, g, ragged: cutlass.Constexpr):
    """Encode granule ``g`` of a row, its ``V`` values ``leaves`` in Y's declared dtype, by the block-scaled recipe of
    ``_spec``: ``(codes, scale byte, scale word)``, the codes as the words :func:`_store_block_granule` stores.

    The block amax folds the granule's ``fabs`` values, then the lanes that share the block (consecutive, aligned
    lanes) by xor shuffles; every lane of the warp takes part. The scale and element chains are the quantizer classes'
    own functions (``nvfp4_spec``, ``mx_spec``) on ``CuteF32``, so the bytes are those the standalone quantizers write;
    the encode scale is the spec's of the block's scale byte, looked up in the CTA's table (:func:`_fill_scale_table`).
    Where the scale bytes go out a column tile (four blocks) per word, the tile's first lane gathers the word. Under the
    1x128 FP8 recipe every lane forms the block's floored maximum ``a`` and encode scale from the amax
    (``_spec.fp8_1x128_floor``, ``fp8_1x128_inv``), and ``a`` takes the place of the scale byte: the block's first lane
    forms the FP32 scale from it as it stores it (:func:`_store_f32_scale`).
    """
    V: cutlass.Constexpr = cfg.vector
    quant: cutlass.Constexpr = cfg.quant
    LPB: cutlass.Constexpr = quant.block // V
    vals = [leaf.to(Float32) for leaf in leaves]
    amax = CuteF32.fabs(vals[0])
    for e in cutlass.range_constexpr(1, V):
        amax = CuteF32.fmaxc(amax, CuteF32.fabs(vals[e]))
    offset = 1
    for _ in cutlass.range_constexpr(LPB.bit_length() - 1):
        amax = CuteF32.fmaxc(amax, nvvm.shfl_sync(_FULL, amax, offset, 0x1F, nvvm.Shfl.BFLY))
        offset = offset * 2
    table = q_out[5]
    if cutlass.const_expr(quant.nvfp4_chain):
        # The spec's chain, with its terms of the global scale formed once per row group (_quant_terms).
        sf_byte, _ = cvt_f32_to_e4m3(nvfp4_spec.sf_value(CuteF32, amax, None, q_out[6]))
        inv = table[sf_byte.to(Int32)]
        ys = [nvfp4_spec.quant_pre(CuteF32, v, inv) for v in vals]
    elif cutlass.const_expr(quant.recipe == FP8_1X128):
        sf_byte = fp8_1x128_floor(CuteF32, amax)
        inv = fp8_1x128_inv(CuteF32, sf_byte)
        ys = [fp8_1x128_quant_pre(CuteF32, v, inv) for v in vals]
    else:
        fmt: cutlass.Constexpr = mx_spec.FORMATS["mxfp8" if quant.fmt == "e4m3" else "mxfp4"]
        rule: cutlass.Constexpr = mx_spec.DEFAULT_RULE
        sf_byte, _ = cvt_f32_to_ue8m0(mx_spec.scale_norm(CuteF32, amax, fmt, rule), rule.round)
        inv = table[sf_byte.to(Int32)]
        ys = [mx_spec.saturate(CuteF32, mx_spec.quant_pre(CuteF32, v, inv, rule), fmt, rule) for v in vals]
    if cutlass.const_expr(quant.fmt == "e2m1"):
        # Two codes per byte, element 2k in the low nibble: a granule of 8 codes is one word, of 4 a half word.
        if cutlass.const_expr(V == 8):
            codes = cvt_f32x8_to_e2m1x8(*ys)
        else:
            zero = Float32(0.0)
            codes = cvt_f32x8_to_e2m1x8(*ys, zero, zero, zero, zero).to(cutlass.Uint16)
    else:
        codes = pack_block_codes(CuteF32, ys, "e4m3")
    # Where a row's lanes cover whole column tiles (four blocks, ``TILE`` lanes) and the tile's four bytes form one word
    # of the layout, the tile's first lane gathers them (two shuffles down). A lane past the row's last block gives a
    # zero byte: the 128x4 layout's padding columns. Linear bytes form whole words only where the 128x4 ones do.
    sf_word = Int32(0)
    if cutlass.const_expr(_gathers_scales(cfg, cfg.sf_layout)):
        byte = sf_byte.to(Int32)
        if cutlass.const_expr(ragged):
            if g >= cfg.granules:
                byte = Int32(0)
        pair = byte | (nvvm.shfl_sync(_FULL, byte, LPB, 0x1F, nvvm.Shfl.DOWN) << 8)
        sf_word = pair | (nvvm.shfl_sync(_FULL, pair, 2 * LPB, 0x1F, nvvm.Shfl.DOWN) << 16)
    return codes, sf_byte, sf_word


def _gathers_scales(cfg: KernelConfig, layout: str) -> bool:
    """Whether a column tile's first lane stores the tile's four scale bytes as one word of ``layout``: the row's lanes
    cover whole tiles and the tile's bytes are one word of the layout (scale bytes only)."""
    TILE = SF_COL_TILE * (cfg.quant.block // cfg.vector)
    if not cfg.scale_table:
        return False
    return cfg.threads_per_row >= TILE and (layout == "128x4" or (cfg.hidden // cfg.quant.block) % SF_COL_TILE == 0)


@cute.jit
def _store_block_granule(cfg: cutlass.Constexpr, granule, y_ptr, y_base, q_out, q_at, sf_row, g, row):
    """Store granule ``g`` of row ``row``, ``(leaves, codes, scale byte, scale word)`` from
    :func:`_encode_block_granule`: Y when the kernel writes it (a copy went out with the encoding), the codes at byte
    ``q_at`` of Q, and the block's scale byte among the row's at ``sf_row`` (see :func:`_store_scale`), and with
    ``sf_linear`` also in the linear layout; an FP32 scale from the block's first lane at the place :func:`_scale_row`
    gives. Granule and column indices are non-negative and their divisors powers of two, so they take shifts and
    masks."""
    V: cutlass.Constexpr = cfg.vector
    quant: cutlass.Constexpr = cfg.quant
    LPB: cutlass.Constexpr = quant.block // V
    SHIFT: cutlass.Constexpr = LPB.bit_length() - 1
    leaves, codes, sf_byte, sf_word = granule
    if cutlass.const_expr(cfg.store_y and cfg.copy_dtype == ""):
        _store_y(cfg, leaves, y_ptr, y_base, g)
    q_ptr = q_out[0]
    if cutlass.const_expr(quant.fmt == "e2m1"):
        addr = q_ptr + (q_at + Int64(g * (V // 2)))
        word_t: cutlass.Constexpr = cutlass.Uint32 if V == 8 else cutlass.Uint16
        nvvm.store_ext(codes, cute.recast_ptr(addr, dtype=word_t))
    else:
        addr = cute.recast_ptr(q_ptr + (q_at + Int64(g * V)), dtype=cutlass.Uint32)
        if cutlass.const_expr(len(codes) == 1):
            nvvm.store_ext(codes[0], addr)
        else:
            nvvm.store_ext(cutlass.Vector.from_elements(tuple(codes), cutlass.Uint32), addr)
    col = g >> SHIFT
    if cutlass.const_expr(not cfg.scale_table):
        if (g & (LPB - 1)) == 0:
            _store_f32_scale(cfg, q_out[4], sf_row, col, sf_byte)
    else:
        _store_scale(cfg, cfg.sf_layout, q_out[4], sf_row, col, g, sf_byte, sf_word)
        if cutlass.const_expr(cfg.sf_linear):
            # The linear row's address is formed at each store from the row, not held across the row group's encoding
            # beside the 128x4 offset: placements that hold a row in registers have no register to spare for it.
            _store_scale(cfg, "linear", q_out[7] + _sf_row(cfg, row, "linear"), Int64(0), col, g, sf_byte, sf_word)


@cute.jit
def _store_scale(cfg: cutlass.Constexpr, layout: cutlass.Constexpr, sf, sf_row, col, g, sf_byte, sf_word):
    """Store the scale byte of block ``col`` of a row, from granule ``g``, among the row's bytes at ``sf + sf_row`` in
    ``layout``: a column tile per word where the lanes gather it (:func:`_gathers_scales`), else a byte per block from
    its first lane; in the 128x4 layout the first lane of the row's last block also zeroes the row's padding columns."""
    V: cutlass.Constexpr = cfg.vector
    quant: cutlass.Constexpr = cfg.quant
    LPB: cutlass.Constexpr = quant.block // V
    NB: cutlass.Constexpr = cfg.hidden // quant.block
    TILE: cutlass.Constexpr = SF_COL_TILE * LPB
    PC: cutlass.Constexpr = padded_sf_cols(cfg.hidden, quant.block, layout)
    if cutlass.const_expr(_gathers_scales(cfg, layout)):
        if (g & (TILE - 1)) == 0:
            tile = cute.make_tensor(cute.recast_ptr(sf + (sf_row + _sf_col(layout, col)), dtype=cutlass.Uint32), cute.make_layout(1))
            tile[0] = sf_word.to(cutlass.Uint32)
    elif (g & (LPB - 1)) == 0:
        _store_byte(sf, sf_row + _sf_col(layout, col), sf_byte.to(cutlass.Uint8))
        if cutlass.const_expr(PC > NB):
            if col == NB - 1:
                for c in cutlass.range_constexpr(NB, PC):
                    _store_byte(sf, sf_row + _sf_col(layout, c), cutlass.Uint8(0))


@cute.jit
def _scale_row(cfg: cutlass.Constexpr, row, rows):
    """Where the FP32 scales of row ``row`` (non-negative) go, as ``(element of block 0, elements per block, padding)``:
    ``(row * blocks, 1, 0)`` in the linear layout; in the column layout ``(row, pitch, pad)`` with ``pitch =
    round_up(rows, SCALE_COLUMN_ALIGN)``, the stride the engine checks, and ``pad`` the padding entries below the row
    that its scales' stores zero: ``pitch - rows`` for the launch's last row, else 0."""
    NB: cutlass.Constexpr = cfg.hidden // cfg.quant.block
    A: cutlass.Constexpr = SCALE_COLUMN_ALIGN
    at = (Int64(row) * NB, 1, 0)
    if cutlass.const_expr(cfg.sf_layout == "column"):
        pitch = (rows + (A - 1)) & ~(A - 1)
        pad = Int32(0)
        if row == rows - 1:
            pad = pitch - rows
        at = (Int64(row), Int64(pitch), pad)
    return at


@cute.jit
def _store_f32_scale(cfg: cutlass.Constexpr, sf, sf_row, col, a):
    """Store the FP32 scale of block ``col``, of floored maximum ``a``, of the row whose scales go at ``sf_row`` (see
    :func:`_scale_row`), and in the column layout zero the padding entries below it that ``sf_row`` names. The block's
    first lane alone stores, so it alone divides for the scale."""
    at, step, pad = sf_row
    where = sf + (at + Int64(col) * step)
    one = cute.make_tensor(where, cute.make_layout(1))
    one[0] = fp8_1x128_scale(CuteF32, a)
    if cutlass.const_expr(cfg.sf_layout == "column"):
        for k in cutlass.range_constexpr(1, SCALE_COLUMN_ALIGN):
            if k <= pad:
                below = cute.make_tensor(where + k, cute.make_layout(1))
                below[0] = Float32(0.0)


@cute.jit
def _sf_row(cfg: cutlass.Constexpr, row, layout: cutlass.Constexpr):
    """Byte offset of the scale of block 0 of row ``row`` (non-negative) in ``layout``: ``row * blocks`` in the linear
    layout; in the 128x4 layout ``layout.sf_offset_128x4(row, 0, padded columns)``, the row's tile and its place in each
    column tile."""
    PC: cutlass.Constexpr = padded_sf_cols(cfg.hidden, cfg.quant.block, layout)
    at = Int64(row) * PC
    if cutlass.const_expr(layout == "128x4"):
        at = Int64(row >> 7) * (SF_ROW_TILE * PC) + Int64(((row & 31) << 4) + (((row >> 5) & 3) << 2))
    return at


@cute.jit
def _sf_col(layout: cutlass.Constexpr, col):
    """What block ``col`` (non-negative) adds to :func:`_sf_row` in ``layout``: ``col`` in the linear layout; in the
    128x4 layout its place in its column tile and the tile's 512 bytes."""
    at = Int64(col)
    if cutlass.const_expr(layout == "128x4"):
        at = Int64(((col >> 2) << 9) + (col & 3))
    return at


@cute.jit
def _store_byte(ptr, offset, value):
    """Store one byte at ``ptr + offset`` (a byte pointer)."""
    one = cute.make_tensor(ptr + offset, cute.make_layout(1))
    one[0] = value


#: 16-byte chunks of a 128x4 column tile: chunk ``c`` holds the four columns of rows ``c``, ``c + 32``, ``c + 64`` and
#: ``c + 96`` of the row tile, a word each.
SF_TILE_CHUNKS = 32


def sf_padding_items(cfg: KernelConfig, rows: int) -> int:
    """Chunks of the last 128x4 row tile that :func:`_zero_sf_padding` visits for ``rows`` rows (none without padding)."""
    if cfg.sf_layout != "128x4" or rows % SF_ROW_TILE == 0:
        return 0
    return padded_sf_cols(cfg.hidden, cfg.quant.block, "128x4") // SF_COL_TILE * SF_TILE_CHUNKS


def launch_grid(cfg: KernelConfig, rows: int, grid: int) -> int:
    """The grid to launch for ``rows`` rows under a placement scheduled at ``grid`` CTAs (or clusters): with 128x4 scale
    bytes, at least one thread per chunk of the padding rows, so that a few rows do not leave the padding to few CTAs.
    The added CTAs walk no row group."""
    ctas = -(-sf_padding_items(cfg, rows) // cfg.cta_threads)
    return max(grid, -(-ctas // cfg.cluster))


@cute.jit
def _zero_sf_padding(cfg: cutlass.Constexpr, sf, rows, cta, tid, ctas):
    """Zero the 128x4 scale bytes of the padding rows ``rows ... round_up(rows, 128) - 1``, all in the last row tile:
    each item is a (column tile, chunk) pair, a 16-byte store when its four rows are all padding, else a word per
    padding row. The items are spread over every thread of the grid's ``ctas`` CTAs; the real rows' bytes, written by
    the store pass, share no word with them."""
    PC: cutlass.Constexpr = padded_sf_cols(cfg.hidden, cfg.quant.block, "128x4")
    TILES: cutlass.Constexpr = PC // SF_COL_TILE
    first = rows % SF_ROW_TILE  # the first padding row in the last row tile; 0: no padding
    tile = Int64(rows // SF_ROW_TILE) * (SF_ROW_TILE * PC)
    items = Int64(0)
    if first != 0:
        items = Int64(TILES * SF_TILE_CHUNKS)
    # 64-bit: the grid may hold 2^31 threads or more.
    item = Int64(cta) * cfg.cta_threads + Int64(tid)
    zero = cutlass.Vector.from_elements((cutlass.Uint32(0),) * 4, cutlass.Uint32)
    while item < items:
        chunk = item % SF_TILE_CHUNKS
        base = sf + (tile + Int64(item // SF_TILE_CHUNKS) * (SF_ROW_TILE * SF_COL_TILE) + Int64(chunk * 16))
        if chunk >= first:
            nvvm.store_ext(zero, cute.recast_ptr(base, dtype=cutlass.Uint32))
        else:
            for k in cutlass.range_constexpr(1, 4):
                if chunk + 32 * k >= first:
                    word = cute.make_tensor(cute.recast_ptr(base + 4 * k, dtype=cutlass.Uint32), cute.make_layout(1))
                    word[0] = cutlass.Uint32(0)
        item = item + Int64(ctas) * cfg.cta_threads


@cute.jit
def _store_codes(cfg: cutlass.Constexpr, leaves, q_out, q_base, g):
    """Encode granule ``g`` of Y, its ``V`` values ``leaves`` in Y's declared dtype, by the per-tensor FP8 recipe of
    ``_spec``: widen each, apply the scale ``q_out[3]`` with ``mul.rn`` or ``div.rn`` (or its reciprocal with ``mul.rn``), convert pairs with
    ``cvt.rn.satfinite``, and store the ``V`` code bytes as one access at byte ``q_base + g * V`` of Q."""
    V: cutlass.Constexpr = cfg.vector
    quant: cutlass.Constexpr = cfg.quant
    vals = []
    for e in cutlass.range_constexpr(V):
        v = leaves[e].to(Float32)
        if cutlass.const_expr(quant.factor_op == "mul"):
            v = cute.math.mul(v, q_out[3], rounding=RN)
        elif cutlass.const_expr(quant.factor_op == "mul_rcp"):
            v = cute.math.mul(v, q_out[6], rounding=RN)
        vals.append(v)
    if cutlass.const_expr(quant.factor_op == "div"):
        vals = _divided(cfg, vals, q_out[3], q_out[6])
    addr = q_out[0] + (q_base + Int64(g * V))
    if cutlass.const_expr(V == 1):
        # The pair's low byte is the code of its first value.
        one = cute.make_tensor(addr, cute.make_layout(1))
        one[0] = cvt_f32x2_to_fp8x2(vals[0], vals[0], quant.fmt).to(cutlass.Uint8)
    else:
        pairs = [cvt_f32x2_to_fp8x2(vals[e], vals[e + 1], quant.fmt) for e in range(0, V, 2)]
        if cutlass.const_expr(V == 2):
            nvvm.store_ext(pairs[0], cute.recast_ptr(addr, dtype=cutlass.Uint16))
        else:
            words = cutlass.Vector.from_elements(tuple(pairs), cutlass.Uint16).bitcast(cutlass.Uint32)
            if cutlass.const_expr(V == 4):
                nvvm.store_ext(words[0], cute.recast_ptr(addr, dtype=cutlass.Uint32))
            else:
                nvvm.store_ext(words, cute.recast_ptr(addr, dtype=cutlass.Uint32))


#: A division's scale is taken by the reciprocal path only within these magnitudes: its reciprocal is then a normal
#: number, correctly rounded.
_DIV_SCALE_MIN = 2.0**-126
_DIV_SCALE_MAX = 2.0**126
#: Bit steps around the reciprocal's quotient that cover two ulps of its spacing.
_DIV_STEPS = 4
#: The 19 low fraction bits: zero at every FP8 code boundary and every power of two.
_DIV_LOW_MASK = (1 << 19) - 1
#: The exponent field of an FP32 value: zero for zeros and subnormals.
_F32_EXPONENT = 0x7F800000


@cute.jit
def _fill_scale_table(cfg: cutlass.Constexpr, table, factor, tid):
    """Fill the CTA's encode-scale table: ``table[b]`` is the recipe's encode scale of a block whose scale byte is
    ``b``, the spec's ``inv_scale`` of the byte's value (for NVFP4 under the global scale ``factor``), so a lookup gives
    the bits the block's chain computes: the byte's value is its exact widening, as the chain's conversion returns it.
    Thread ``tid`` of the CTA fills the entries ``tid, tid + cta_threads, ...``. Every byte has an entry, those the
    chains never produce included."""
    N: cutlass.Constexpr = cfg.cta_threads
    quant: cutlass.Constexpr = cfg.quant
    terms = None
    if cutlass.const_expr(quant.nvfp4_chain):
        terms = nvfp4_spec.tensor_terms(CuteF32, factor)
    for k in cutlass.range_constexpr(-(-SCALE_TABLE_ENTRIES // N)):
        b = tid + k * N
        if b < SCALE_TABLE_ENTRIES:
            byte = cutlass.Vector.from_elements((cutlass.Uint8(b),), cutlass.Uint8)
            if cutlass.const_expr(quant.nvfp4_chain):
                sf_d = byte.bitcast(cutlass.Float8E4M3FN)[0].to(Float32)
                table[b] = nvfp4_spec.inv_scale(CuteF32, sf_d, None, terms)
            else:
                sf_d = byte.bitcast(cutlass.Float8E8M0FNU)[0].to(Float32)
                table[b] = mx_spec.inv_scale(CuteF32, sf_d, mx_spec.DEFAULT_RULE)


@cute.jit
def _quant_terms(cfg: cutlass.Constexpr, factor):
    """The per-tensor terms of the encoding, formed from the scale ``factor``: the NVFP4 chain's ``mul(gs, 1/6)`` and
    ``div(1, gs)`` (``nvfp4_spec.tensor_terms``), the reciprocal ``div.rn(1, s)`` a ``mul_rcp`` applies, or for a division
    the reciprocal and whether the scale lies where :func:`_divided` may use it; otherwise None."""
    terms = None
    if cutlass.const_expr(cfg.quant.nvfp4_chain):
        terms = nvfp4_spec.tensor_terms(CuteF32, factor)
    elif cutlass.const_expr(cfg.quant.factor_op == "mul_rcp"):
        terms = CuteF32.div(Float32(1.0), factor)
    elif cutlass.const_expr(cfg.quant.factor_op == "div"):
        slow = Int32(1)
        if CuteF32.fabs(factor) >= Float32(_DIV_SCALE_MIN):
            if CuteF32.fabs(factor) <= Float32(_DIV_SCALE_MAX):
                slow = Int32(0)
        terms = (CuteF32.div(Float32(1.0), factor), slow)
    return terms


@cute.jit
def _divided(cfg: cutlass.Constexpr, vals, s, terms):
    """Values whose ``cvt.rn.satfinite`` codes are those of ``div.rn(v, s)``, for the granule's values ``vals``.

    ``terms`` holds ``r = div.rn(1, s)`` and a flag set when ``s`` is outside ``[2^-126, 2^126]``. With ``s`` inside,
    ``r`` is normal and within half an ulp of ``1 / s``, so where ``q = mul.rn(v, r)`` is a normal number it is within
    1.5 ulps of ``v / s``, and so within two ulps of ``div.rn(v, s)``: the correctly rounded quotient lies among the
    ``_DIV_STEPS`` bit steps on either side of ``q``. Every point where the FP8 conversion changes code (a midpoint
    between adjacent E4M3 or E5M2 values, of at most four significant bits) and every power of two has its 19 low
    fraction bits zero, so where no bit pattern within those steps of ``q`` has them zero, ``q`` and the quotient lie
    between the same two such points and convert to one code: ``q`` serves in the quotient's place. A ``q`` below the
    normal range converts to zero of the quotient's sign either way, as the quotient does. Otherwise (such a pattern in
    reach, or a scale outside the range) the granule takes ``div.rn`` itself.
    """
    V: cutlass.Constexpr = cfg.vector
    r, slow = terms
    out = cute.make_rmem_tensor((V,), Float32)
    nearest = Int32(_DIV_LOW_MASK)
    for e in cutlass.range_constexpr(V):
        q = CuteF32.mul(vals[e], r)
        out[e] = q
        bits = cutlass.Vector.from_elements((q,), Float32).bitcast(Int32)[0]
        # A zero or subnormal q (exponent field zero) takes no exact path: (e - 1) >> 31 is all ones exactly then.
        below_normal = ((bits & _F32_EXPONENT) - 1) >> 31
        nearest = cutlass.min(nearest, ((bits + _DIV_STEPS) & _DIV_LOW_MASK) | (below_normal & _DIV_LOW_MASK))
    exact = slow
    if nearest < 2 * _DIV_STEPS:
        exact = Int32(1)
    if exact != 0:
        for e in cutlass.range_constexpr(V):
            out[e] = CuteF32.div(vals[e], s)
    return [out[e] for e in range(V)]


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
    q_addr: Int64,
    q_ld: Int64,
    q_hs: Int64,
    s_addr: Int64,
    sf_addr: Int64,
    sf_linear_addr: Optional[Int64],
    stream: cuda.CUstream,
):
    # ``sf_linear_addr`` is None unless the kernel writes both scale layouts, which compiles the parameter out.
    kernel = _rmsnorm_kernel(
        cfg,
        x_addr,
        w_addr,
        y_addr,
        rstd_addr,
        rows,
        x_ld,
        y_ld,
        eps,
        grid,
        x_hs,
        y_hs,
        r_addr,
        h_addr,
        r_ld,
        h_ld,
        r_hs,
        h_hs,
        q_addr,
        q_ld,
        q_hs,
        s_addr,
        sf_addr,
        sf_linear_addr,
    )
    if cutlass.const_expr(cfg.cluster > 1):
        # ``grid`` counts clusters.
        kernel.launch(grid=(grid * cfg.cluster, 1, 1), block=(cfg.cta_threads, 1, 1), cluster=(cfg.cluster, 1, 1), stream=stream, use_pdl=cfg.pdl)
    else:
        kernel.launch(grid=(grid, 1, 1), block=(cfg.cta_threads, 1, 1), stream=stream, use_pdl=cfg.pdl)


@dataclass(frozen=True)
class Compiled:
    """A compiled launch of one class, placement and dtype combination; rows, strides and grid are runtime.

    ``x_ld`` and ``y_ld`` are the token strides and ``x_hs`` and ``y_hs`` the head strides of a config with several rows
    per token; with one row per token the head strides are unused. A config with a residual add also reads the residual
    ``residual`` and writes the sum ``h``, at token strides ``r_ld`` / ``h_ld`` and head strides ``r_hs`` / ``h_hs``. A
    config with a quantized output writes Q at ``q``, token stride ``q_ld`` and head stride ``q_hs`` (in elements), and
    reads its FP8 scale (or NVFP4 global scale) at ``scale``; one that writes only Q takes no Y. A block-scaled Q writes
    its scale bytes at ``sf``, in the config's scale layout, and with ``sf_linear`` also linear at ``sf_linear``.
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
        q: int = 0,
        q_ld: Optional[int] = None,
        q_hs: Optional[int] = None,
        scale: int = 0,
        sf: int = 0,
        sf_linear: int = 0,
    ) -> None:
        """Launch on ``rows`` rows at token strides ``x_ld`` / ``y_ld``; a kernel compiled for several heads per token
        also takes their head strides ``x_hs`` / ``y_hs``, one compiled with a residual add the residual and sum
        pointers and strides, and one compiled with a quantized output the Q pointer and strides and the scale."""
        cfg = self.config
        if cfg.heads > 1 and (x_hs is None or y_hs is None):
            raise ValueError(f"batch_invariant_rmsnorm: a kernel compiled for {cfg.heads} heads per token needs the head strides of X and Y")
        if cfg.residual:
            if not residual or not h or r_ld is None or h_ld is None or (cfg.heads > 1 and (r_hs is None or h_hs is None)):
                raise ValueError("batch_invariant_rmsnorm: a kernel compiled with a residual add needs the residual and sum pointers and strides")
        elif residual or h:
            raise ValueError("batch_invariant_rmsnorm: a kernel compiled without a residual add takes no residual or sum")
        quant = cfg.quant
        if quant is not None and (not q or q_ld is None or (cfg.heads > 1 and q_hs is None) or bool(scale) != bool(quant.factor_op)):
            raise ValueError(
                "batch_invariant_rmsnorm: a kernel compiled with a quantized output needs the Q pointer and strides, "
                "and its scale exactly when the encoding applies one"
            )
        if quant is None and (q or scale):
            raise ValueError("batch_invariant_rmsnorm: a kernel compiled without a quantized output takes no Q or scale")
        if bool(y) != cfg.store_y:
            raise ValueError("batch_invariant_rmsnorm: Y is passed exactly when the kernel writes it")
        if bool(sf) != (cfg.block > 0):
            raise ValueError("batch_invariant_rmsnorm: the scale bytes are passed exactly when the kernel writes a block-scaled Q")
        if bool(sf_linear) != cfg.sf_linear:
            raise ValueError("batch_invariant_rmsnorm: the linear scale bytes are passed exactly when the kernel writes both scale layouts")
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
            q,
            q_ld or 0,
            q_hs or 0,
            scale,
            sf,
            sf_linear if cfg.sf_linear else None,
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
            Int64(0),
            *([Int64(cfg.hidden)] * 2),
            *([Int64(0)] * 2),
            Int64(0) if cfg.sf_linear else None,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False),
            cache_key=f"batch_invariant_rmsnorm_v3_{cfg}",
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
    quant: Optional[QuantEpilogue] = None,
    store_y: bool = True,
    sf_layout: str = "",
    fp32_sum: bool = False,
    copy_dtype: str = "",
    sf_linear: bool = False,
):
    """The schedule and compiled launch for ``rows`` rows of ``hidden`` elements, ``heads`` rows per token, each the sum of
    a row of X and a row of the residual with ``residual`` (kept in FP32 with ``fp32_sum``), and with ``quant`` a quantized
    output (Y too with ``store_y``, in ``copy_dtype`` when set; the scale bytes of a block-scaled one in ``sf_layout``,
    and with ``sf_linear`` also linear)."""
    schedule = select_schedule(rows, hidden, in_dtype, device, knobs, residual, quant, fp32_sum)
    cfg = make_config(schedule.cls, schedule.knobs, w_dtype, out_dtype, with_rstd, heads, store_y, sf_layout, copy_dtype=copy_dtype, sf_linear=sf_linear)
    return schedule, compile_config(cfg, device)
