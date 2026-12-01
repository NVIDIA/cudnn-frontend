# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Select the class from the row shape and the placement from the device and the row count."""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Optional

from cudnn._device import device_info, execution_context

from ._heuristic import PART_TABLE, Part, choose, may_cluster, resident_ctas
from ._knobs import CLUSTERS, Knobs, well_formed
from ._spec import RmsNormClass, class_for

logger = logging.getLogger(__name__)

ARCH_FAMILIES = {(10, 0): "sm_100", (10, 3): "sm_103", (10, 7): "sm_107"}


@dataclass(frozen=True)
class Schedule:
    """The class, its placement and the persistent grid of one launch shape."""

    cls: RmsNormClass
    knobs: Knobs
    grid: int


@lru_cache(maxsize=None)
def _active_clusters(device: int, size: int) -> int:
    """Clusters of ``size`` CTAs the device co-schedules; 0 if it launches none. Successful queries are cached; a
    transient driver or context error is retried on the next plan."""
    from cutlass.utils import HardwareInfo

    with execution_context(None, device):
        return int(HardwareInfo(device_id=device).get_max_active_clusters(size))


def max_cluster(device: int, ceiling: int) -> int:
    """The largest cluster of at most ``ceiling`` CTAs that ``device`` co-schedules; ``ceiling`` if the driver cannot
    answer. Querying loads a module, which waits for work queued on the device, as a plan's first launch does."""
    for size in sorted((c for c in CLUSTERS if c <= ceiling), reverse=True):
        try:
            if _active_clusters(device, size) > 0:
                return size
        except (RuntimeError, ValueError) as exc:
            logger.warning(
                "batch_invariant_rmsnorm could not query occupancy for clusters of %d CTAs on device %d, assuming %d: %s", size, device, ceiling, exc
            )
            return ceiling
    return 1


def part_for(device: int, cls: RmsNormClass) -> tuple[Part, int]:
    """The part of ``device`` and its SM count. When ``cls`` may spread a row over a cluster, the largest cluster is
    the one the device co-schedules, at most the part's; other classes never query the device."""
    info = device_info(device)
    family = ARCH_FAMILIES.get(info.compute_capability)
    if family is None:
        raise NotImplementedError(f"batch_invariant_rmsnorm requires SM100, SM103 or SM107, got {info.compute_capability}")
    part = PART_TABLE[family]
    if may_cluster(cls):
        part = replace(part, max_cluster=max_cluster(device, part.max_cluster))
    return part, info.sm_count


def grid_for(knobs: Knobs, cls: RmsNormClass, rows: int, part: Part, sm_count: int) -> int:
    """Clusters of the launch (CTAs, for one-CTA placements): one per row group; a persistent placement caps them at
    the CTAs the device holds at once."""
    groups = -(-rows // knobs.rows_per_cta)
    if not knobs.persistent:
        return groups
    return max(1, min(groups, resident_ctas(knobs, cls, part) * sm_count // knobs.cluster))


def select_schedule(
    rows: int,
    hidden: int,
    in_dtype: str,
    device: int,
    knobs: Optional[Knobs] = None,
) -> Schedule:
    """The schedule of one launch shape.

    ``knobs`` pins a placement; any well-formed one gives the same bits.
    """
    if rows <= 0 or rows >= 2**31:
        raise NotImplementedError("batch_invariant_rmsnorm requires a positive int32 row count")
    cls = class_for(hidden, in_dtype)
    part, sm_count = part_for(device, cls)
    if knobs is None:
        knobs = _pick(cls, rows, part, sm_count)
    elif not well_formed(knobs, cls) or (knobs.cluster > 1 and knobs.cluster > max_cluster(device, part.max_cluster)):
        raise NotImplementedError(f"batch_invariant_rmsnorm: {knobs} is not a placement of {cls.name} on this device")
    return Schedule(cls, knobs, grid_for(knobs, cls, rows, part, sm_count))


@lru_cache(maxsize=4096)
def _pick(cls: RmsNormClass, rows: int, part: Part, sm_count: int) -> Knobs:
    knobs = choose(cls, rows, part, sm_count)
    if not well_formed(knobs, cls):
        raise NotImplementedError(f"batch_invariant_rmsnorm has no placement of {cls.name} for {rows} rows")
    if knobs.cluster > part.max_cluster:
        raise NotImplementedError(
            f"batch_invariant_rmsnorm needs a cluster of {knobs.cluster} CTAs for {cls.name}; this device runs at most {part.max_cluster}"
        )
    return knobs
