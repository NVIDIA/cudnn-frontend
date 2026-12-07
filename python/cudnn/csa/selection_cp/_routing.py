# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Forward and inverse row permutations. Adapted from cuLA #140."""

from dataclasses import dataclass

import torch

from ._metadata import _range_indices
from ._planner import THDRankLayout


@dataclass(frozen=True)
class THDRedistributionPlan:
    rank: int
    world_size: int
    source_rows: int
    target_rows: int
    send_counts: tuple[int, ...]
    receive_counts: tuple[int, ...]
    send_ranges: tuple[tuple[int, int], ...]
    receive_ranges: tuple[tuple[int, int], ...]
    identity: bool

    @classmethod
    def build(cls, ranks: tuple[THDRankLayout, ...], source_offsets: tuple[int, ...], rank: int):
        world = len(ranks)
        if world < 1 or len(source_offsets) != world + 1 or source_offsets[0] != 0:
            raise ValueError("source_offsets must describe one contiguous shard per rank starting at zero")
        if any(isinstance(x, bool) or not isinstance(x, int) for x in source_offsets):
            raise TypeError("source offsets must be integers")
        if any(a > b for a, b in zip(source_offsets, source_offsets[1:])):
            raise ValueError("source offsets must be nondecreasing")
        if isinstance(rank, bool) or not isinstance(rank, int) or not 0 <= rank < world:
            raise ValueError("invalid rank")
        intervals = []
        for owner, layout in enumerate(ranks):
            if isinstance(layout.rank, bool) or not isinstance(layout.rank, int):
                raise TypeError("layout ranks must be integers")
            if layout.rank != owner:
                raise ValueError("rank layouts must be in group-rank order")
            for span in layout.spans:
                if any(
                    isinstance(value, bool) or not isinstance(value, int)
                    for value in (span.owner, span.token_start, span.token_end, span.sequence_start, span.sequence_end)
                ):
                    raise TypeError("span owners and interval bounds must be integers")
                if span.owner != owner:
                    raise ValueError("span owner does not match its rank layout")
                if not (span.sequence_start <= span.token_start < span.token_end <= span.sequence_end):
                    raise ValueError("span must be a nonempty interval within its sequence")
                intervals.append((span.token_start, span.token_end))
        cursor = 0
        for start, end in sorted(intervals):
            if start != cursor:
                raise ValueError("target layout must cover every source row exactly once, without gaps or overlap")
            cursor = end
        if cursor != source_offsets[-1]:
            raise ValueError("target layout does not cover the source extent")

        send_ranges, receive_ranges = [], []
        send_counts, receive_counts = [0] * world, [0] * world
        identity = True
        left, right = source_offsets[rank : rank + 2]
        for destination, layout in enumerate(ranks):
            target_offset = 0
            for span in layout.spans:
                # Global identity is required: one locally unchanged rank must
                # still join the collective if any peer changes ownership.
                identity &= span.token_start == source_offsets[destination] + target_offset
                a, z = max(left, span.token_start), min(right, span.token_end)
                if a < z:
                    send_counts[destination] += z - a
                    send_ranges.append((a - left, z - left))
                target_offset += span.tokens
            identity &= target_offset == source_offsets[destination + 1] - source_offsets[destination]

        # Receive buffer groups rows by source, then by destination span order.
        for source, (left, right) in enumerate(zip(source_offsets, source_offsets[1:])):
            target_offset = 0
            for span in ranks[rank].spans:
                a, z = max(left, span.token_start), min(right, span.token_end)
                if a < z:
                    receive_counts[source] += z - a
                    receive_ranges.append((target_offset + a - span.token_start, target_offset + z - span.token_start))
                target_offset += span.tokens
        return cls(
            rank,
            world,
            source_offsets[rank + 1] - source_offsets[rank],
            ranks[rank].local_tokens,
            tuple(send_counts),
            tuple(receive_counts),
            tuple(send_ranges),
            tuple(receive_ranges),
            bool(identity),
        )

    @property
    def remote_rows(self):
        return sum(self.send_counts) - self.send_counts[self.rank]


def _permutations(ranges, rows, device):
    # Avoid allocating or applying an index tensor for a naturally ordered side.
    cursor, ordered = 0, True
    for start, end in ranges:
        ordered &= start == cursor
        cursor = end
    if ordered and cursor == rows:
        return None, None
    order = _range_indices(ranges, device)
    if order.numel() != rows:
        raise ValueError("incomplete permutation")
    inverse = torch.empty_like(order)
    inverse[order] = torch.arange(rows, device=device)
    return order, inverse
