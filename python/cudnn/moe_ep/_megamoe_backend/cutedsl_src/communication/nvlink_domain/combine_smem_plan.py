# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""SMEM plan of the push and the reduce inside the wgrad role's SMEM arena (host side).

``mbarrier_free_span`` finds the largest span of the arena that holds no wgrad mbarrier; the push plans its header
and ring there (``combine_push.plan``), and ``plan_reduce_ring`` puts the reduce ring after the push header:

    [ push header | push ring (chains x stages x row_bytes) ]
                  [ reduce header | reduce ring (stages x topk x row_bytes) ]   (after the push, same bytes)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from .combine_push.plan import PushRingPlan
from ...helpers.utils import round_up


def mbarrier_free_span(*workspaces) -> Tuple[int, int]:
    """Largest ``[lo, hi)`` byte span of a finalized ``SmemWorkspace`` that no mbarrier region overlaps (``lo`` aligned
    to ``PushRingPlan.SPAN_ALIGN``)."""
    align = PushRingPlan.SPAN_ALIGN
    total = max(int(workspace.total_bytes) for workspace in workspaces)
    blocked = sorted(
        (workspace.offset(region.name), workspace.offset(region.name) + region.nbytes)
        for workspace in workspaces
        for region in workspace.regions()
        if region.kind == "mbarrier"
    )
    best, cursor = (0, 0), 0
    for lo, hi in blocked + [(total, total)]:
        start = round_up(cursor, align)
        if lo - start > best[1] - best[0]:
            best = (start, lo)
        cursor = max(cursor, hi)
    return best


@dataclass(frozen=True)
class ReduceRingPlan:
    """Byte layout of the reduce token ring (offsets from its 128 B aligned start)."""

    stages: int
    full_off: int      # stages mbarriers: the token's rows landed
    tok_off: int       # stages Int32: the token staged in the slot (or past-the-end)
    empty_off: int     # stages mbarriers: every reducing warp is done with the slot
    stage_off: int
    stage_stride: int
    total: int


def reduce_ring_layout(*, stages: int, token_bytes: int) -> ReduceRingPlan:
    empty_off = round_up(12 * stages, 8)
    stage_off = round_up(empty_off + 8 * stages, PushRingPlan.SPAN_ALIGN)
    stride = round_up(token_bytes, PushRingPlan.SPAN_ALIGN)
    return ReduceRingPlan(stages=stages, full_off=0, tok_off=8 * stages, empty_off=empty_off, stage_off=stage_off,
                          stage_stride=stride, total=stage_off + stages * stride)


def plan_reduce_ring(*, token_bytes: int, span_bytes: int) -> ReduceRingPlan:
    """The deepest ring of whole-token stages (``topk x row_bytes``, one TMA copy each) that fits ``span_bytes``."""
    n = span_bytes // round_up(token_bytes, PushRingPlan.SPAN_ALIGN)
    while n >= 1 and reduce_ring_layout(stages=n, token_bytes=token_bytes).total > span_bytes:
        n -= 1
    if n < 1:
        raise ValueError(f"reduce ring: a {token_bytes} B token (+ header) does not fit {span_bytes} B")
    return reduce_ring_layout(stages=n, token_bytes=token_bytes)


__all__ = ["ReduceRingPlan", "mbarrier_free_span", "plan_reduce_ring", "reduce_ring_layout"]
