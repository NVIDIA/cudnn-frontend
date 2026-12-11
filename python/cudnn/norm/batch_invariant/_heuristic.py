# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Placement choice for the batch-invariant RMSNorm, from occupancy and per-regime rules.

The kernel streams each row once. Its speed depends on how many row groups each
resident CTA walks ("waves"): with about one wave the launch is bound by one
row's load latency, and with many waves by how many load bytes each SM keeps in
flight. Below about one wave a CTA takes one row; a short launch stages it
through shared memory and a wide one loads it directly. With a few waves
persistent CTAs prefetch the next row groups with ``cp.async``. With many waves
each CTA stages one row group and the hardware scheduler keeps the SMs full,
which keeps more rows in flight than a persistent CTA's prefetch does, except
for the widest rows, which keep persistent CTAs: in registers without the add or a
quantization, else read back from shared memory. Short rows of one granule per lane
load directly beyond about a wave too, and a short launch of rows of many granules
per lane places one row per CTA. Under programmatic dependent launch, short rows
that load directly pack into larger CTAs. A launch whose row groups the device holds at
once marks its placement ``one_wave``: the grid is the same, and its kernel prepares
for one row group per CTA.

A row one CTA cannot hold spreads over a cluster of as many CTAs as the device
clusters. A wide row does too while each SM takes few row groups, over more CTAs
the fewer they are, so that a short launch reads each row from several SMs; with
many row groups per SM, each CTA of a cluster takes a fixed slice of the row.

A class with a residual add reads two rows per normalized row, so staging costs
it twice the shared memory, and reading the row back costs a shared-memory store. A
short launch keeps the summed row in registers between the two passes when each
thread holds few elements; a launch of about one wave stages its rows even when
it is wide; from ``RESIDUAL_SPREAD_WAVES`` unquantized short rows spread their row
groups; a persistent prefetch takes one row group fewer below ``DEEP_WAVES``; with
``RESIDUAL_DIRECT_WAVES`` or more rows load directly, one per CTA where every lane
folds as many granules; and a wide
row of a short launch spreads over a cluster from half the row bytes (see
:func:`_residual`).

A quantized class writes codes instead of Y, so its store pass computes more per
element and writes fewer bytes; a persistent CTA's prefetch overlaps it with the
next row group's loads, and a row held in registers shortens it. A launch of about
one wave therefore loads wide rows (and both addends) directly. Without the add, a
block-scaled quantization stages narrow rows below many waves, and a launch of
many waves keeps persistent CTAs. With the add, a short launch keeps a narrow
summed row in registers, in one buffer from ``RESIDUAL_HELD_WAVES``. Beyond about
one wave, a per-tensor quantization takes one row group per CTA in one buffer and
reads the row back. A block-scaled one (block maxima and scales) keeps the row in
registers in persistent CTAs up to ``RESIDUAL_DIRECT_WAVES``, and takes one row
group per CTA from there (see :func:`_quantized`). A block-scaled quantization
with FP32 scales halves a CTA of ``MAX_CTA_THREADS`` threads where the halved
placement is well formed (see :func:`_float_scaled`).

The rules in :func:`choose` rank placements only; every placement computes the
same bits.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, Optional

from ._knobs import CLUSTERS, MAX_CTA_THREADS, ROWS_PER_CTA, Knobs, knob_space, stageable, staged_bytes, well_formed
from ._spec import CTA_LANES, ELEMENT_BYTES, SCALE_TABLE_ENTRIES, RmsNormClass


@dataclass(frozen=True)
class Part:
    """Per-SM limits of a part, its nominal SM count and the largest cluster it launches."""

    family: str
    sm_count: int
    max_threads_per_sm: int = 2048
    max_ctas_per_sm: int = 32
    registers_per_sm: int = 65536
    shared_bytes_per_sm: int = 228 * 1024
    max_cluster: int = 16


PART_TABLE: Dict[str, Part] = {
    "sm_100": Part("sm_100", 148),
    "sm_103": Part("sm_103", 148),
    "sm_107": Part("sm_107", 204),
}

#: Registers per thread outside the row's elements, and per element held across the reduction with its weight.
BASE_REGISTERS = 16
REGISTERS_PER_ELEMENT = 2
#: Registers per element when the row is read back from shared memory: its packed weight only.
WEIGHT_REGISTERS_PER_ELEMENT = 0.75
#: Shared memory the runtime reserves per CTA.
CTA_SHARED_RESERVE = 1024
#: Threads per row of a staged placement: four warps, the fewest that keep the per-row reduction short.
ROW_THREADS = 128
#: Rows narrower than this many elements load directly unless the launch has many waves, and then a CTA's
#: row group packs enough of them to carry at least this many elements.
NARROW_HIDDEN = 4096
#: Waves up to which a CTA takes one row; below ``DEEP_WAVES`` a persistent CTA prefetches two row groups, from it three;
#: from ``MANY_WAVES`` each CTA takes one row group instead of walking them persistently.
ONE_ROW_WAVES = 1.5
DEEP_WAVES = 4
MANY_WAVES = 8
#: Row count from which a launch of about one wave loads its rows directly.
WIDE_LAUNCH_ROWS = 1024
#: Threads of a CTA that packs several rows of a class of at most 32 lanes.
PACKED_CTA_THREADS = 128
#: Under programmatic dependent launch, packed rows that load directly go in CTAs of at least this many row bytes: a
#: CTA holding fewer leaves the next grid's early CTAs competing with a grid of many small ones.
PDL_PACKED_CTA_BYTES = 4096
#: Waves of packed CTAs (see :func:`packed_waves`) between which short rows load directly; fewer stage their rows,
#: more prefetch three row groups (rows of one granule per lane keep loading directly).
SHORT_DIRECT_WAVES = (0.4, 2.0)
#: Bytes of a row above which it takes the fewest threads that hold it and a prefetch as deep as shared memory allows.
WIDE_ROW_BYTES = 16384
#: Bytes of a row up to which many waves take one CTA per row group; wider rows keep persistent CTAs.
PER_GROUP_ROW_BYTES = 28672
#: Elements per thread up to which a row stays in registers between the two passes: in a persistent CTA of a wide
#: row without the add or a quantization at many waves, in the direct loads of a row narrower than ``NARROW_HIDDEN``,
#: and in a residual class's short launch.
HELD_ELEMENTS = 40
#: Bytes such a persistent CTA prefetches ahead of the row group it reduces, at most, but at least one row.
PREFETCH_BYTES = 65536
#: Bytes of a granule below which rows stage only a small launch's row group (one buffer for a CTA that takes one row
#: group at many waves) and load directly where wider granules prefetch row groups ahead.
PREFETCH_GRANULE_BYTES = 8
#: Bytes of a row from which a launch of few row groups spreads each row over a cluster of CTAs.
CLUSTER_ROW_BYTES = 32768
#: A wide row of a launch with few row groups per SM spreads over a cluster. Up to ``CLUSTER_ROWS_PER_SM[0]`` row groups
#: per SM: as many CTAs as keep a warp each; up to ``[1]``: as many as keep ``FEW_ROW_THREADS`` threads each; up to
#: ``[2]``: 4 CTAs; up to ``[3]``: 8 CTAs for rows of ``2 * CLUSTER_ROW_BYTES`` or more, else 4. Beyond ``[3]``, each CTA
#: takes ``MANY_ROWS_SLICE_BYTES`` of the row. Clusters are capped at 16 CTAs and at what the device launches.
CLUSTER_ROWS_PER_SM = (1 / 64, 1 / 8, 1 / 2, 2)
FEW_ROW_THREADS = 64
#: Bytes of a row each CTA of a cluster takes beyond ``CLUSTER_ROWS_PER_SM[-1]`` row groups per SM.
MANY_ROWS_SLICE_BYTES = 65536
#: Waves of a residual class up to which a launch keeps the summed row in registers between the two passes.
RESIDUAL_HELD_WAVES = 0.25
#: Bytes of a residual row from which a launch of at most ``RESIDUAL_CLUSTER_ROWS_PER_SM`` row groups per SM spreads
#: each row over a cluster of CTAs of ``FEW_ROW_THREADS`` threads, holding the row in registers.
RESIDUAL_CLUSTER_ROW_BYTES = 16384
RESIDUAL_CLUSTER_ROWS_PER_SM = 1 / 2
#: Waves of a residual class from which rows load directly: one row per CTA over a grid of every row for a class of at
#: least 64 lanes that each fold as many granules, persistent CTAs of two rows walking them otherwise.
RESIDUAL_DIRECT_WAVES = 16
#: Waves from which an unquantized residual class of at most 32 lanes spreads its row groups: persistent CTAs of
#: ``SPREAD_ROWS`` rows where each lane folds at most ``SPREAD_GRANULES`` granules, otherwise from ``MANY_WAVES`` one row
#: per CTA over a grid of every row group.
RESIDUAL_SPREAD_WAVES = 5
SPREAD_ROWS = 16
#: Granules per lane above which a short launch of a class of at most 32 lanes places one row per CTA, spread over the
#: SMs, where it would pack rows (see :func:`choose`), and a residual class spreads its rows (``RESIDUAL_SPREAD_WAVES``).
SPREAD_GRANULES = 2


def shared_bytes(knobs: Knobs, cls: RmsNormClass) -> int:
    """Shared memory of one CTA: the staged row-group buffers, the double-buffered group sums and, under a block-scaled
    quantization with scale bytes, the table of encode scales."""
    groups = 2 * knobs.rows_per_cta * cls.groups * 4 if cls.groups > 1 else 0
    table = SCALE_TABLE_ENTRIES * 4 if cls.quant is not None and cls.quant.byte_scales else 0
    return staged_bytes(knobs, cls) + groups + table


def resident_ctas(knobs: Knobs, cls: RmsNormClass, part: Part) -> int:
    """CTAs one SM holds at once under the thread, CTA, register and shared-memory limits."""
    per_element = REGISTERS_PER_ELEMENT if knobs.x_regs else WEIGHT_REGISTERS_PER_ELEMENT
    regs = min(255, -(-int(BASE_REGISTERS + per_element * knobs.elements_per_thread(cls)) // 8) * 8)
    by_threads = part.max_threads_per_sm // knobs.cta_threads
    by_regs = part.registers_per_sm // (regs * knobs.cta_threads)
    by_shared = part.shared_bytes_per_sm // (shared_bytes(knobs, cls) + CTA_SHARED_RESERVE)
    return max(1, min(by_threads, by_regs, by_shared, part.max_ctas_per_sm))


def resident_grid(knobs: Knobs, cls: RmsNormClass, part: Part, sm_count: int) -> int:
    """CTAs (clusters, for a clustered placement) of ``knobs`` the device holds at once: the cap of a persistent grid."""
    return resident_ctas(knobs, cls, part) * sm_count // knobs.cluster


def base(cls: RmsNormClass) -> Knobs:
    """One row per CTA, or per cluster of the fewest CTAs of at most ``CTA_LANES`` threads, at one lane per thread."""
    cluster = max(1, cls.lanes // CTA_LANES)
    return Knobs(cls.lanes // cluster, 1, 0, cluster=cluster)


def waves(cls: RmsNormClass, rows: int, part: Part, sm_count: int) -> float:
    """Row groups each resident CTA or cluster of :func:`base` walks."""
    knobs = base(cls)
    return rows * knobs.cluster / (resident_ctas(knobs, cls, part) * sm_count)


def packed(cls: RmsNormClass) -> Knobs:
    """Direct loads of a class of at most 32 lanes, rows packed until a CTA has ``PACKED_CTA_THREADS`` threads."""
    least = max(1, 32 // cls.lanes)
    return Knobs(cls.lanes, max(least, min(ROWS_PER_CTA[-1], PACKED_CTA_THREADS // cls.lanes)), 0)


def _pdl_packed(cls: RmsNormClass, knobs: Knobs) -> Knobs:
    """``knobs`` of :func:`packed` with its rows doubled until a CTA holds ``PDL_PACKED_CTA_BYTES`` row bytes, up to
    ``ROWS_PER_CTA[-1]`` rows, among well-formed placements."""
    row_bytes = cls.hidden * ELEMENT_BYTES[cls.in_dtype]
    while knobs.rows_per_cta * row_bytes < PDL_PACKED_CTA_BYTES and knobs.rows_per_cta < ROWS_PER_CTA[-1]:
        wider = replace(knobs, rows_per_cta=knobs.rows_per_cta * 2)
        if not well_formed(wider, cls):
            break
        knobs = wider
    return knobs


def packed_waves(cls: RmsNormClass, rows: int, part: Part, sm_count: int) -> float:
    """Row groups each resident CTA of :func:`packed` walks."""
    knobs = packed(cls)
    return rows / (resident_ctas(knobs, cls, part) * knobs.rows_per_cta * sm_count)


def _placed(cls: RmsNormClass, knobs: Knobs) -> Knobs:
    """``knobs`` as ``cls`` takes it: a class whose granules ``cp.async`` cannot copy loads directly instead of staging,
    with the row in registers, at the same threads, rows and grid."""
    return knobs if stageable(cls) else replace(knobs, stages=0, x_regs=True)


def _row_threads(cls: RmsNormClass, rows_per_cta: int, stages: int, persistent: bool) -> int:
    """``ROW_THREADS`` threads per row when the class has that many lanes and they hold the row, else more."""
    t = min(cls.lanes, ROW_THREADS)
    while t < cls.lanes and not well_formed(_placed(cls, Knobs(t, rows_per_cta, stages, False, persistent)), cls):
        t *= 2
    return t


def _held_threads(cls: RmsNormClass, stages: int) -> Optional[int]:
    """The fewest threads per row, from ``ROW_THREADS``, that keep at most ``HELD_ELEMENTS`` elements each, or None."""
    t = min(cls.lanes, ROW_THREADS)
    while t <= cls.lanes:
        knobs = Knobs(t, 1, stages)
        if well_formed(knobs, cls) and knobs.elements_per_thread(cls) <= HELD_ELEMENTS:
            return t
        t *= 2
    return None


def _narrow(cls: RmsNormClass) -> bool:
    """Whether the granules of ``cls`` are below ``PREFETCH_GRANULE_BYTES``."""
    return cls.vector * ELEMENT_BYTES[cls.in_dtype] < PREFETCH_GRANULE_BYTES


def _prefetching(cls: RmsNormClass, knobs: Knobs) -> Optional[Knobs]:
    """:func:`_staged` for a placement that prefetches row groups ahead; rows of narrow granules load directly."""
    if _narrow(cls):
        knobs = replace(knobs, stages=0, x_regs=True)
        return knobs if well_formed(knobs, cls) else None
    return _staged(cls, knobs)


def _staged(cls: RmsNormClass, knobs: Knobs) -> Optional[Knobs]:
    """``knobs`` with the deepest staging up to its own that the class admits (see :func:`_placed`), or None."""
    if not stageable(cls):
        knobs = _placed(cls, knobs)
        return knobs if well_formed(knobs, cls) else None
    for stages in range(knobs.stages, 0, -1):
        candidate = replace(knobs, stages=stages)
        if well_formed(candidate, cls):
            return candidate
    return None


def _residual(cls: RmsNormClass, rows: int, part: Part, sm_count: int, knobs: Optional[Knobs]) -> Optional[Knobs]:
    """The placement of a residual class where it differs from the class without the add, given the placement
    ``knobs`` the rules for one input row pick (see the module docstring).

    - A row of at least ``RESIDUAL_CLUSTER_ROW_BYTES`` in a launch of at most ``RESIDUAL_CLUSTER_ROWS_PER_SM`` row groups
      per SM spreads over a cluster of ``FEW_ROW_THREADS``-thread CTAs that hold it in registers.
    - Up to ``RESIDUAL_HELD_WAVES`` a staged row stays in registers between the two passes, if each thread holds at
      most ``HELD_ELEMENTS`` elements.
    - A row of at least ``NARROW_HIDDEN`` elements in a launch of about one wave stages two row groups instead of
      loading directly.
    - From ``RESIDUAL_SPREAD_WAVES``, an unquantized class of at most 32 lanes stages two row groups: in persistent CTAs
      of ``SPREAD_ROWS`` rows where each lane folds at most ``SPREAD_GRANULES`` granules, else from ``MANY_WAVES`` one row
      per CTA in a grid of every row group.
    - A persistent prefetch of three row groups takes two.
    - From ``RESIDUAL_DIRECT_WAVES``, rows load directly and stay in registers: for a class of at least 64 lanes that
      each fold as many granules, one row per CTA over a grid of every row; otherwise in persistent CTAs of two rows (or
      of a warp's rows).
    """
    if knobs is None or knobs.cluster > 1:
        return knobs
    w = waves(cls, rows, part, sm_count)
    row_bytes = cls.hidden * ELEMENT_BYTES[cls.in_dtype]
    if row_bytes >= RESIDUAL_CLUSTER_ROW_BYTES and rows <= sm_count * RESIDUAL_CLUSTER_ROWS_PER_SM and cls.lanes % (2 * FEW_ROW_THREADS) == 0:
        cluster = min(cls.lanes // FEW_ROW_THREADS, part.max_cluster)
        clustered = _staged(cls, Knobs(cls.lanes // cluster, 1, 2, cluster=cluster))
        if clustered is not None:
            return clustered
    if knobs.stages and not knobs.x_regs and w <= RESIDUAL_HELD_WAVES and knobs.elements_per_thread(cls) <= HELD_ELEMENTS:
        held = replace(knobs, x_regs=True)
        if well_formed(held, cls):
            return held
    if not knobs.stages and w <= ONE_ROW_WAVES and cls.hidden >= NARROW_HIDDEN:
        staged = _staged(cls, Knobs(cls.lanes, max(1, 32 // cls.lanes), 2, x_regs=False))
        if staged is not None:
            return staged
    if cls.lanes <= 32 and cls.quant is None and w >= RESIDUAL_SPREAD_WAVES:
        spread = None
        if cls.granules_per_lane <= SPREAD_GRANULES:
            spread = _staged(cls, Knobs(cls.lanes, SPREAD_ROWS, 2))
        elif w >= MANY_WAVES:
            spread = _staged(cls, Knobs(cls.lanes, max(1, 32 // cls.lanes), 2, persistent=False))
        if spread is not None:
            return spread
    if knobs.persistent and knobs.stages == 3:
        shallower = _staged(cls, replace(knobs, stages=2))
        if shallower is not None:
            return shallower
    if w >= RESIDUAL_DIRECT_WAVES:
        if cls.lanes >= 64 and cls.granules % cls.lanes == 0:
            direct = Knobs(cls.lanes, 1, 0, persistent=False)
        else:
            direct = Knobs(cls.lanes, 2 * max(1, 32 // cls.lanes), 0)
        if well_formed(direct, cls):
            return direct
    return knobs


def _quantized(cls: RmsNormClass, rows: int, part: Part, sm_count: int, knobs: Optional[Knobs]) -> Optional[Knobs]:
    """The placement of a quantized class of more than 32 lanes where it differs from the class that writes Y, given
    the placement ``knobs`` the rules for that class pick (see the module docstring).

    A launch of up to ``ONE_ROW_WAVES`` loads rows of at least ``NARROW_HIDDEN`` elements (with the add, both addends)
    directly into registers. Clusters keep their placement, except that a block-scaled quantization with the add loads
    a row below ``CLUSTER_ROW_BYTES`` into one CTA where the class that writes Y spreads it over a cluster (see
    :func:`_residual`).

    With a residual add, narrower rows keep the placement of ``knobs`` with the summed row in registers up to
    ``RESIDUAL_HELD_WAVES``. Beyond, CTAs of at least ``PACKED_CTA_THREADS`` threads (rows packed, at the threads per
    row of ``knobs`` or one lane per thread):

    - up to ``ONE_ROW_WAVES``, one buffer and the summed row in registers;
    - beyond, for a per-tensor quantization, and from ``RESIDUAL_DIRECT_WAVES`` for a block-scaled one, one row group
      per CTA in one buffer at one lane per thread, read back from shared memory;
    - in between, for a block-scaled quantization, persistent CTAs that prefetch one row group and keep the row in
      registers.

    Without the add, below ``MANY_WAVES`` a block-scaled quantization stages the rows the class that writes Y loads
    directly, packed as above, in persistent CTAs that prefetch one row group and keep them in registers; and a launch
    of ``MANY_WAVES`` or more keeps persistent CTAs where the class that writes Y takes one row group per CTA.
    """
    if knobs is None or cls.lanes <= 32:
        return knobs
    w = waves(cls, rows, part, sm_count)
    if knobs.cluster > 1:
        if cls.residual and cls.quant.block and w <= ONE_ROW_WAVES and cls.hidden * ELEMENT_BYTES[cls.in_dtype] < CLUSTER_ROW_BYTES:
            placed = Knobs(cls.lanes, 1, 0)
            return placed if well_formed(placed, cls) else knobs
        return knobs
    if w <= ONE_ROW_WAVES and cls.hidden >= NARROW_HIDDEN:
        placed = replace(knobs, stages=0, x_regs=True)
    elif cls.residual:
        if w <= RESIDUAL_HELD_WAVES:
            placed = replace(knobs, x_regs=True)
        else:
            if (cls.quant.block == 0 and w > ONE_ROW_WAVES) or w >= RESIDUAL_DIRECT_WAVES:
                t, r, stages, x_regs, persistent = cls.lanes, 1, 1, False, False
            elif w <= ONE_ROW_WAVES:
                t, r, stages, x_regs, persistent = knobs.threads_per_row, knobs.rows_per_cta, 1, True, knobs.persistent
            else:
                t, r, stages, x_regs, persistent = knobs.threads_per_row, knobs.rows_per_cta, 2, True, True
            placed = _staged(cls, Knobs(t, max(r, PACKED_CTA_THREADS // t), stages, x_regs, persistent))
    elif w <= ONE_ROW_WAVES:
        placed = knobs
    elif cls.quant.block and not knobs.stages and w < MANY_WAVES:
        t = knobs.threads_per_row
        placed = _staged(cls, Knobs(t, max(knobs.rows_per_cta, PACKED_CTA_THREADS // t), 2, True, True))
    elif w >= MANY_WAVES and not knobs.persistent:
        placed = replace(knobs, persistent=True)
    else:
        placed = knobs
    return placed if placed is not None and well_formed(placed, cls) else knobs


def _float_scaled(cls: RmsNormClass, knobs: Optional[Knobs]) -> Optional[Knobs]:
    """The placement of a class with FP32 block scales where it differs from ``knobs``, the one the rules for its
    quantized class pick: a CTA of ``MAX_CTA_THREADS`` threads leaves each thread 64 registers, too few for the row's
    weights, a granule's encoding and the divisions of its scales, so it takes half the threads per row (two lanes per
    thread), the row read back from shared memory where it is staged."""
    if knobs is None or knobs.cta_threads < MAX_CTA_THREADS:
        return knobs
    halved = replace(knobs, threads_per_row=knobs.threads_per_row // 2, x_regs=knobs.x_regs and not knobs.stages)
    return halved if well_formed(halved, cls) else knobs


def choose(cls: RmsNormClass, rows: int, part: Part, sm_count: int, pdl: bool = False) -> Knobs:
    """The placement for ``rows`` rows of ``cls``: rows per CTA, staging depth and grid by the class width and by
    waves; a residual class then adjusts it (:func:`_residual`), a quantized class after that (:func:`_quantized`), and
    one with FP32 block scales last (:func:`_float_scaled`). ``pdl`` (the launch uses programmatic dependent launch)
    packs the short rows that load directly into larger CTAs (``PDL_PACKED_CTA_BYTES``)."""
    w = waves(cls, rows, part, sm_count)
    row_bytes = cls.hidden * ELEMENT_BYTES[cls.in_dtype]
    least = max(1, 32 // cls.lanes)  # rows that fill a warp
    direct = Knobs(cls.lanes, least, 0)
    knobs = None
    cluster = _cluster(cls, rows, part, sm_count)
    if cluster > 1:
        knobs = _clustered(cls, rows, cluster, part, sm_count)
        direct = base(cls)
    elif cls.lanes <= 32:
        # Short rows, packed: about a wave of CTAs loads directly; a smaller launch stages its rows, and CTAs that
        # walk more row groups prefetch row groups ahead, unless each lane holds one granule: such a row is one load per
        # thread, which persistent CTAs keep in flight across row groups without staging them.
        direct = packed(cls)
        p = packed_waves(cls, rows, part, sm_count)
        if p >= SHORT_DIRECT_WAVES[0] and (p <= SHORT_DIRECT_WAVES[1] or cls.granules_per_lane == 1):
            knobs = _pdl_packed(cls, direct) if pdl else direct
        elif p < SHORT_DIRECT_WAVES[0]:
            # A row of many granules per lane is long work for its few threads: a short launch spreads one row per CTA.
            spread = replace(direct, rows_per_cta=max(1, 32 // cls.lanes)) if cls.granules_per_lane > SPREAD_GRANULES else direct
            knobs = _staged(cls, replace(spread, stages=2))
        else:
            knobs = _prefetching(cls, replace(direct, stages=3))
    elif row_bytes > WIDE_ROW_BYTES and (w < MANY_WAVES or row_bytes > PER_GROUP_ROW_BYTES):
        # Wide rows: the fewest threads that hold a row, the row read back from shared memory for the store pass, so
        # that the registers stay free for more CTAs; at many waves a prefetch of at most PREFETCH_BYTES, and a row
        # without the add or a quantization kept in registers by as few threads as keep at most HELD_ELEMENTS each.
        held = None
        if w < MANY_WAVES:
            stages = 2 if w <= ONE_ROW_WAVES else 3
        else:
            stages = 1 + max(1, PREFETCH_BYTES // row_bytes)
            if not cls.residual and cls.quant is None:
                held = _held_threads(cls, stages)
        staged = _staged if w <= ONE_ROW_WAVES else _prefetching
        if held is not None:
            knobs = staged(cls, Knobs(held, 1, stages))
        else:
            knobs = staged(cls, Knobs(_row_threads(cls, 1, stages, True), 1, stages, x_regs=False))
    elif w <= ONE_ROW_WAVES:
        # About one row per CTA: staging shortens a small launch's load path, but costs a wide one.
        knobs = direct if rows >= WIDE_LAUNCH_ROWS else _staged(cls, Knobs(cls.lanes, least, 2, x_regs=False))
    elif w < MANY_WAVES and cls.hidden < NARROW_HIDDEN:
        # Narrow rows load directly while a thread holds at most HELD_ELEMENTS of a row; with more, rows packed until a
        # CTA has PACKED_CTA_THREADS threads prefetch two row groups and read the row back from shared memory.
        if direct.elements_per_thread(cls) <= HELD_ELEMENTS:
            knobs = direct
        else:
            r = max(least, min(ROWS_PER_CTA[-1], PACKED_CTA_THREADS // cls.lanes))
            knobs = _prefetching(cls, Knobs(cls.lanes, r, 3, x_regs=False))
    elif w < MANY_WAVES:
        stages = 3 if w < DEEP_WAVES else 4
        knobs = _prefetching(cls, Knobs(_row_threads(cls, least, stages, True), least, stages, x_regs=False))
    else:
        r = least
        while r * cls.hidden < NARROW_HIDDEN and r < ROWS_PER_CTA[-1]:
            r *= 2
        stages = 1 if _narrow(cls) else 2
        knobs = _staged(cls, Knobs(_row_threads(cls, r, stages, False), r, stages, x_regs=False, persistent=False))
    if cls.residual:
        knobs = _residual(cls, rows, part, sm_count, knobs)
    if cls.quant is not None:
        knobs = _quantized(cls, rows, part, sm_count, knobs)
        if cls.quant.float_scales:
            knobs = _float_scaled(cls, knobs)
    # A rule may not fit a class it was not measured on (shared memory of a long row); fall back to direct loads.
    return mark_one_wave(cls, rows, part, sm_count, knobs if knobs is not None else direct)


def mark_one_wave(cls: RmsNormClass, rows: int, part: Part, sm_count: int, knobs: Knobs) -> Knobs:
    """``knobs`` with ``one_wave`` set exactly where the device holds every row group of the launch at once (the grid is
    the same either way), so that its kernel prepares for one row group per CTA (see ``kernel``)."""
    return replace(knobs, one_wave=-(-rows // knobs.rows_per_cta) <= resident_grid(knobs, cls, part, sm_count))


def may_cluster(cls: RmsNormClass) -> bool:
    """Whether :func:`choose` spreads the rows of ``cls`` over a cluster for some row count: rows one CTA cannot hold,
    rows of at least ``CLUSTER_ROW_BYTES``, and residual rows of at least ``RESIDUAL_CLUSTER_ROW_BYTES``."""
    row_bytes = cls.hidden * ELEMENT_BYTES[cls.in_dtype]
    return cls.lanes > CTA_LANES or row_bytes >= CLUSTER_ROW_BYTES or (cls.residual and row_bytes >= RESIDUAL_CLUSTER_ROW_BYTES)


def _cluster(cls: RmsNormClass, rows: int, part: Part, sm_count: int) -> int:
    """CTAs of the cluster that holds one row: every CTA the device clusters for a row one CTA cannot hold; for a wide
    row, more of them the fewer row groups each SM takes."""
    row_bytes = cls.hidden * ELEMENT_BYTES[cls.in_dtype]
    if cls.lanes > CTA_LANES:
        return part.max_cluster
    if row_bytes < CLUSTER_ROW_BYTES:
        return 1
    per_sm = rows / sm_count
    if per_sm <= CLUSTER_ROWS_PER_SM[0]:
        c = cls.lanes // 32
    elif per_sm <= CLUSTER_ROWS_PER_SM[1]:
        c = cls.lanes // FEW_ROW_THREADS
    elif per_sm <= CLUSTER_ROWS_PER_SM[2]:
        c = 4
    elif per_sm <= CLUSTER_ROWS_PER_SM[3]:
        c = 8 if row_bytes >= 2 * CLUSTER_ROW_BYTES else 4
    else:
        c = -(-row_bytes // MANY_ROWS_SLICE_BYTES)
    return max(k for k in CLUSTERS if k <= min(c, part.max_cluster))


def _clustered(cls: RmsNormClass, rows: int, cluster: int, part: Part, sm_count: int) -> Optional[Knobs]:
    """One lane per thread of a cluster of ``cluster`` CTAs. A few row groups per SM keep the row in registers; more read
    it back from shared memory, and persistent clusters that walk more than one row group prefetch the next one."""
    t = cls.lanes // cluster
    if rows <= sm_count * CLUSTER_ROWS_PER_SM[1] and cls.lanes <= CTA_LANES:
        return _staged(cls, Knobs(t, 1, 2, cluster=cluster))
    knobs = _staged(cls, Knobs(t, 1, 2, x_regs=False, cluster=cluster))
    if knobs is not None and (knobs.stages < 2 or rows <= resident_grid(knobs, cls, part, sm_count)):
        # Nothing to prefetch: one row group per cluster, and the hardware scheduler keeps the SMs full.
        knobs = _staged(cls, replace(knobs, stages=1, persistent=False))
    return knobs


def reachable(cls: RmsNormClass, part: Part, sm_count: int, pdl: bool = False) -> frozenset:
    """Every placement :func:`choose` returns for some row count of ``cls``.

    ``choose`` depends on the row count only through the waves thresholds (of :func:`waves`, and of
    :func:`packed_waves` for short rows), ``WIDE_LAUNCH_ROWS``, the row groups per SM of ``CLUSTER_ROWS_PER_SM`` and
    ``RESIDUAL_CLUSTER_ROWS_PER_SM``, the clusters of each size the device holds at once and the row count each
    placement's persistent grid holds at once (:func:`mark_one_wave`), so its answer is constant between consecutive
    breakpoints; evaluating it on both sides of each breakpoint covers every answer.
    """
    capacity = resident_grid(base(cls), cls, part, sm_count)
    waves_at = (ONE_ROW_WAVES, DEEP_WAVES, MANY_WAVES, RESIDUAL_HELD_WAVES, RESIDUAL_SPREAD_WAVES, RESIDUAL_DIRECT_WAVES)
    bounds = [(w, capacity) for w in waves_at]
    bounds += [(w, sm_count) for w in (*CLUSTER_ROWS_PER_SM, RESIDUAL_CLUSTER_ROWS_PER_SM)]
    for c in CLUSTERS:
        knobs = _staged(cls, Knobs(cls.lanes // c, 1, 2, x_regs=False, cluster=c)) if cls.lanes % (32 * c) == 0 else None
        if knobs is not None:
            bounds.append((1, resident_grid(knobs, cls, part, sm_count)))
    if cls.lanes <= 32:
        knobs = packed(cls)
        bounds += [(w, resident_ctas(knobs, cls, part) * knobs.rows_per_cta * sm_count) for w in SHORT_DIRECT_WAVES]
    # Where a placement's persistent grid stops holding every row group (see mark_one_wave).
    for knobs in knob_space(cls):
        bounds.append((knobs.rows_per_cta, resident_grid(knobs, cls, part, sm_count)))
    edges = {1, WIDE_LAUNCH_ROWS, 2**31 - 1}
    for w, rows_per_wave in bounds:
        edge = int(w * rows_per_wave)
        edges.update((edge, edge + 1))
    return frozenset(choose(cls, rows, part, sm_count, pdl) for rows in edges if 1 <= rows < 2**31)
