# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Select the class from the row shape and the placement from the device and the row count."""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Optional

from cudnn._device import device_info, execution_context

from ._heuristic import PART_TABLE, Part, choose, mark_one_wave, may_cluster, resident_grid
from ._knobs import CLUSTERS, Knobs, well_formed
from ._spec import QuantEpilogue, RmsNormClass, class_for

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
    """Clusters of ``size`` CTAs the device co-schedules; 0 if it launches none, whether the driver answers 0 or rejects
    the size. Answers are cached; any other driver or context error is raised, and retried on the next plan."""
    from cutlass.utils import HardwareInfo

    with execution_context(None, device):
        try:
            return int(HardwareInfo(device_id=device).get_max_active_clusters(size))
        except RuntimeError as exc:
            # The DSL raises the driver's status by name.
            if "CUDA_ERROR_INVALID_CLUSTER_SIZE" in str(exc):
                return 0
            raise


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


def part_for(device: int, cls: RmsNormClass, knobs: Optional[Knobs] = None) -> tuple[Part, int]:
    """The part of ``device`` and its SM count. When the placement may take a cluster (the pinned ``knobs``, else any
    placement of ``cls``), the largest cluster is the one the device co-schedules, at most the part's; otherwise the
    device is not queried."""
    info = device_info(device)
    family = ARCH_FAMILIES.get(info.compute_capability)
    if family is None:
        raise NotImplementedError(f"batch_invariant_rmsnorm requires SM100, SM103 or SM107, got {info.compute_capability}")
    part = PART_TABLE[family]
    clustered = knobs.cluster > 1 if knobs is not None else may_cluster(cls)
    if clustered:
        part = replace(part, max_cluster=max_cluster(device, part.max_cluster))
    return part, info.sm_count


def grid_for(knobs: Knobs, cls: RmsNormClass, rows: int, part: Part, sm_count: int) -> int:
    """Clusters of the launch (CTAs, for one-CTA placements): one per row group; a persistent placement caps them at
    the CTAs the device holds at once."""
    groups = -(-rows // knobs.rows_per_cta)
    if not knobs.persistent:
        return groups
    return max(1, min(groups, resident_grid(knobs, cls, part, sm_count)))


def schedule_for(cls: RmsNormClass, rows: int, part: Part, sm_count: int, knobs: Optional[Knobs] = None, pdl: bool = False) -> Schedule:
    """The schedule of ``rows`` rows of ``cls`` on the ``part`` and SM count :func:`part_for` gives, for a launch with
    programmatic dependent launch when ``pdl``.

    ``knobs`` pins a placement; any well-formed one gives the same bits, one marked ``one_wave`` where the device holds
    every row group of the launch at once (its kernel takes one row group per CTA).
    """
    if rows <= 0 or rows >= 2**31:
        raise NotImplementedError("batch_invariant_rmsnorm requires a positive int32 row count")
    if knobs is None:
        knobs = _pick(cls, rows, part, sm_count, pdl)
    elif not well_formed(knobs, cls) or knobs.cluster > part.max_cluster:
        raise NotImplementedError(f"batch_invariant_rmsnorm: {knobs} is not a placement of {cls.name} on this device")
    elif knobs.one_wave and not mark_one_wave(cls, rows, part, sm_count, knobs).one_wave:
        raise NotImplementedError(f"batch_invariant_rmsnorm: {knobs} takes one row group per CTA, more than the device holds for {rows} rows")
    return Schedule(cls, knobs, grid_for(knobs, cls, rows, part, sm_count))


def select_schedule(
    rows: int,
    hidden: int,
    in_dtype: str,
    device: int,
    knobs: Optional[Knobs] = None,
    residual: bool = False,
    quant: Optional[QuantEpilogue] = None,
    fp32_sum: bool = False,
    pdl: bool = False,
) -> Schedule:
    """The schedule of one launch shape on ``device``; ``residual`` normalizes the sum of two rows (unrounded with
    ``fp32_sum``), ``quant`` encodes Y, and ``pdl`` launches with programmatic dependent launch.

    ``knobs`` pins a placement; any well-formed one gives the same bits.
    """
    if rows <= 0 or rows >= 2**31:
        raise NotImplementedError("batch_invariant_rmsnorm requires a positive int32 row count")
    cls = class_for(hidden, in_dtype, residual, quant, fp32_sum)
    return schedule_for(cls, rows, *part_for(device, cls, knobs), knobs, pdl)


@lru_cache(maxsize=4096)
def _pick(cls: RmsNormClass, rows: int, part: Part, sm_count: int, pdl: bool = False) -> Knobs:
    knobs = choose(cls, rows, part, sm_count, pdl)
    if not well_formed(knobs, cls):
        raise NotImplementedError(f"batch_invariant_rmsnorm has no placement of {cls.name} for {rows} rows")
    if knobs.cluster > part.max_cluster:
        raise NotImplementedError(
            f"batch_invariant_rmsnorm needs a cluster of {knobs.cluster} CTAs for {cls.name}; this device runs at most {part.max_cluster}"
        )
    return knobs
