# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU critical-path estimates for packed, adjacent-rank SM100 schedules."""

from functools import lru_cache
from heapq import heappop, heappush


def _wave(lengths):
    # Long SM100 kernels in the calibration trace scheduled 148 head CTAs.
    # Coalesce lanes with equal availability so short fragments can use the
    # spare lanes alongside two 64-head documents.
    lanes = [(0, 148)]
    last = 0
    for length in sorted(lengths, reverse=True):
        chunks = (length + 15) // 16
        remaining = 64
        while remaining:
            start, free = heappop(lanes)
            count = min(free, remaining)
            if free > count:
                heappush(lanes, (start, free - count))
            heappush(lanes, (start + chunks, count))
            last = max(last, start + chunks)
            remaining -= count
    return last * 16


def _neighbor_cost(groups):
    # Time in forward token equivalents. Long backward kernels cost ~2.7
    # forward scans in the SM100 traces. Keep producer readiness distinct
    # from work that can overlap communication, in both directions.
    completed = [0.0] * len(groups)
    for direction, producer, consumer, rate in ((1, "start", "end", 1.0), (-1, "end", "start", 2.7)):
        ready = [start + rate * group.get(producer, 0) for start, group in zip(completed, groups)]
        finish = []
        for i, group in enumerate(groups):
            arrive = ready[i]
            if consumer in group:
                arrive = max(arrive, ready[i - direction])
            if producer in group:
                # A rank with both neighbors posts its receive with its send.
                peer = i + direction
                if producer in groups[peer]:
                    arrive = max(arrive, ready[peer])
            finish.append(max(ready[i] + rate * group.get("local", 0), arrive) + rate * group.get(consumer, 0))
        completed = finish
    return max(completed)


def packed_schedule(bounds, size, fraction):
    """Return an alternative for Hout=64 and optional global artificial cuts."""
    from ._kimi_cp_boundary import document_runs
    from .kimi_cp import Layout

    slab = bounds[-1] // size
    if size < 2 or fraction is None or slab < 8192:
        return None, ()
    # For this model the outgoing work must be a short independent end.
    # Interior shards and compute-dominated edges use the existing planner.
    crossing = [(a, b) for a, b in zip(bounds, bounds[1:]) if a // slab != (b - 1) // slab]
    if not crossing or any((b - 1) // slab != a // slab + 1 or 4 * max(slab - a % slab, (b - 1) % slab + 1) > slab for a, b in crossing):
        return None, ()
    wave = lru_cache(maxsize=None)(_wave)
    grouped, isolated, cuts = [], [], []
    longest_wave = max_rows = 0
    for r in range(size):
        lo = r * slab
        layout = Layout._from_validated(bounds, slab, r)
        offsets = layout.offsets
        # Honor the existing temporary-state limit; fragmented local batches
        # have a different launch cost and checkpoint layout.
        if len(offsets) - 1 > min(256, slab // 1024):
            return None, ()
        for groups, split in ((grouped, fraction), (isolated, None)):
            work = {}
            for role, run in document_runs(layout, split):
                work[role] = wave(tuple(b - a for a, b in zip(run, run[1:]))) + 256
            groups.append(work)
        lengths = [b - a for a, b in zip(offsets, offsets[1:])]
        index = max(range(len(lengths)), key=lengths.__getitem__)
        length = lengths[index]
        half = length // 32 * 16
        if half:
            cuts.append(lo + offsets[index] + half)
            lengths[index : index + 1] = (half, length - half)
        longest_wave = max(longest_wave, wave(tuple(lengths)))
        max_rows = max(max_rows, len(lengths))

    group_cost, isolated_cost = _neighbor_cost(grouped), _neighbor_cost(isolated)
    # Two summaries plus two applications, and four padded matrix gathers.
    # The wire term scales with the slowest rank's row count and CP peers.
    gather_cost = 6.6 * longest_wave + 320 * max_rows * (size - 1)
    if size * max_rows * 256 <= slab and gather_cost < 0.97 * min(group_cost, isolated_cost):
        return "pieces", tuple(cuts)
    # Near a tie, early sends help in both directions only to the extent
    # that both ends have work to overlap. Scale the 1% tie margin by the
    # least balanced crossed edge, since the step waits for its slowest rank.
    ends = ((slab - a % slab, (b - 1) % slab + 1) for a, b in crossing)
    balance = min(min(left, right) / max(left, right) for left, right in ends)
    if isolated_cost <= (1 + 0.01 * balance) * group_cost:
        return "isolated", ()
    return None, ()
