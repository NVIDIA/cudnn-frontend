# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Legal placements of a batch-invariant RMSNorm class.

A placement decides which thread holds which lane of the class, never the lanes
or their order (``_spec``). It factors the ``L`` lanes as

    L = C * T * K

over ``C = cluster`` CTAs per row, ``T = threads_per_row`` threads per row in
each CTA and ``K = lanes_per_thread`` lanes per thread, one accumulator each:
slot ``i`` of thread ``t`` in CTA ``c`` holds lane ``c * L / C + t + i * T``. CTA
``c`` thus holds the ``L / C`` consecutive lanes from ``c * L / C``, and the
lanes of one thread lie ``T`` apart. With at most ``MAX_ELEMENTS_PER_THREAD``
elements per thread and ``MAX_CTA_THREADS`` threads per CTA, a class of more
than 1024 lanes takes ``K = 1`` and a cluster.

The other knobs place rows and their loads, not lanes. ``rows_per_cta`` packs
rows into one CTA of a single-CTA placement. With ``stages > 0`` row groups are
copied into ``stages`` shared-memory buffers with ``cp.async``, and the next
``stages - 1`` row groups stream in while the current one is reduced and stored
(one stage copies only the current row group); such a placement may keep the
widened row in registers between its two passes (``x_regs``) or read it back
from shared memory. A class with a residual add stages both addends and, when
it reads the row back, reads the sum written over the staged X. A ``persistent`` placement launches the CTAs the device holds
at once and walks the row groups; otherwise each CTA takes one row group and the
hardware scheduler fills the SMs. The compiled kernel is the same either way; a
launch whose grid holds every row group at once compiles its placement apart
(``one_wave``): each CTA takes one step, loads its words of the scale with its rows
and may form encode scales without the table. That changes the code, not the bits,
and serves only a grid of every row group.

``L / C`` and ``T`` are multiples of 32 unless the row is one group of fewer
lanes, so the partner of lane ``c * L / C + t + i * T`` at an offset ``< 32`` is
held by the partner thread of the same warp in the same slot ``i``, and a warp
shuffle on slot ``i`` performs the class butterfly of one group. The group
sums are then folded in the class order through shared memory; the CTAs of a
cluster push their group sums into every CTA of the cluster first, so each CTA
folds all of them. Every placement therefore computes the same bits.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Tuple

from ._spec import ELEMENT_BYTES, MAX_ELEMENTS_PER_THREAD, RmsNormClass

MAX_CTA_THREADS = 1024
#: Shared memory one CTA may take for its staged row-group buffers.
MAX_STAGED_BYTES = 192 * 1024
#: Row-group buffers of a staged placement; 0 loads every row group straight from global memory.
STAGES = (0, 1, 2, 3, 4)
#: Bytes of the smallest granule ``cp.async`` copies, and so the smallest a staged placement takes.
MIN_STAGED_GRANULE_BYTES = 4

#: Lanes per thread a placement may fold into registers.
LANES_PER_THREAD = (1, 2, 4, 8)
ROWS_PER_CTA = (1, 2, 4, 8, 16, 32)
#: CTAs of the cluster that holds one row.
CLUSTERS = (1, 2, 4, 8, 16)


@dataclass(frozen=True)
class Knobs:
    """``threads_per_row`` threads of each of ``cluster`` CTAs reduce one row; a CTA holds ``rows_per_cta`` rows.

    ``stages`` row-group buffers in shared memory carry a ``cp.async`` prefetch ``stages - 1`` row groups deep.
    ``x_regs`` keeps the widened row in registers between the reduction and the store pass; without it a staged
    placement reads the row back from shared memory for the store pass. ``persistent`` sizes the grid to the
    resident CTAs; otherwise the grid has one CTA per row group. ``one_wave`` marks a launch whose grid holds every row
    group at once, so that each CTA takes at most one; its kernel serves no other grid (see ``kernel`` and
    ``_heuristic.mark_one_wave``).
    """

    threads_per_row: int
    rows_per_cta: int = 1
    stages: int = 0
    x_regs: bool = True
    persistent: bool = True
    cluster: int = 1
    one_wave: bool = False

    @property
    def cta_threads(self) -> int:
        return self.threads_per_row * self.rows_per_cta

    def lanes_per_thread(self, cls: RmsNormClass) -> int:
        """``K = L / (cluster * threads_per_row)``: the lanes one thread holds, one accumulator each."""
        return cls.lanes // (self.cluster * self.threads_per_row)

    def staged_elements(self, cls: RmsNormClass) -> int:
        """Elements of one input row a CTA stages: the row, or the granules of the CTA's lanes in a cluster."""
        if self.cluster == 1:
            return cls.hidden
        return cls.granules_per_lane * (cls.lanes // self.cluster) * cls.vector

    def elements_per_thread(self, cls: RmsNormClass) -> int:
        return self.lanes_per_thread(cls) * cls.granules_per_lane * cls.vector


def staged_bytes(knobs: Knobs, cls: RmsNormClass) -> int:
    """Shared memory of the staged row-group buffers of one CTA: every input row of each row group, per stage."""
    return knobs.stages * knobs.rows_per_cta * cls.input_rows * knobs.staged_elements(cls) * ELEMENT_BYTES[cls.in_dtype]


def stageable(cls: RmsNormClass) -> bool:
    """Whether ``cp.async`` copies the granules of ``cls``, so that its placements may stage rows."""
    return cls.vector * ELEMENT_BYTES[cls.in_dtype] >= MIN_STAGED_GRANULE_BYTES


def well_formed(knobs: Knobs, cls: RmsNormClass) -> bool:
    """Whether ``knobs`` places ``cls`` exactly.

    The CTAs of a cluster and the threads of a CTA divide the lanes; a row spans
    whole warps unless the class has fewer than 32 lanes, in which case each row
    is one butterfly group and a CTA consists of whole warps of such groups. A
    cluster holds one row and gives each CTA whole butterfly groups. A staged
    placement needs granules ``cp.async`` can copy.
    """
    t, r, c = knobs.threads_per_row, knobs.rows_per_cta, knobs.cluster
    if c not in CLUSTERS or t <= 0 or r not in ROWS_PER_CTA or cls.lanes % (c * t) or knobs.lanes_per_thread(cls) not in LANES_PER_THREAD:
        return False
    if c > 1 and (r != 1 or (cls.lanes // c) % 32):
        return False
    if cls.lanes >= 32:
        if t % 32:
            return False
    elif t != cls.lanes:
        return False
    if knobs.cta_threads > MAX_CTA_THREADS or knobs.cta_threads % 32:
        return False
    if knobs.stages not in STAGES or staged_bytes(knobs, cls) > MAX_STAGED_BYTES:
        return False
    if knobs.stages and not stageable(cls):
        return False
    if not knobs.x_regs and not knobs.stages:
        return False  # only a staged row has a copy to read back
    return knobs.elements_per_thread(cls) <= MAX_ELEMENTS_PER_THREAD


@lru_cache(maxsize=None)
def knob_space(cls: RmsNormClass) -> Tuple[Knobs, ...]:
    """Every well-formed placement of ``cls``: by cluster, prefetch depth, then widest rows first."""
    out = []
    for cluster in CLUSTERS:
        for persistent in (True, False):
            for stages in STAGES:
                for x_regs in (True, False):
                    for k in LANES_PER_THREAD:
                        if cls.lanes % (cluster * k):
                            continue
                        for r in ROWS_PER_CTA:
                            knobs = Knobs(cls.lanes // (cluster * k), r, stages, x_regs, persistent, cluster)
                            if well_formed(knobs, cls):
                                out.append(knobs)
    return tuple(out)
