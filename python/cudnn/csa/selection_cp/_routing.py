# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Forward and inverse row permutations. Adapted from cuLA #140."""

from dataclasses import dataclass

import torch

from ._metadata import _range_indices
from ._planner import THDRankLayout, _source_intersections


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


@dataclass(frozen=True)
class _SparseRoute:
    """Coalesced local copies and off-rank payload in collective peer order."""

    kept: tuple[tuple[int, int, int, int], ...]
    sends: tuple[tuple[int, int], ...]
    receives: tuple[tuple[int, int], ...]
    send_counts: tuple[int, ...]
    receive_counts: tuple[int, ...]


def _coalesce(ranges):
    result = []
    for start, end in ranges:
        if result and result[-1][1] == start:
            result[-1] = (result[-1][0], end)
        else:
            result.append((start, end))
    return tuple(result)


def _off_rank(ranges, counts, rank):
    offset = 0
    left = sum(counts[:rank])
    right = left + counts[rank]
    kept, moved = [], []
    for a, b in ranges:
        (kept if left <= offset < right else moved).append((a, b))
        offset += b - a
    return kept, _coalesce(moved)


def _sparse_route(exchange):
    rank = exchange.rank
    kept = exchange.send_counts[rank]
    if exchange.identity or 2 * kept < max(exchange.source_rows, exchange.target_rows) or not kept:
        return None
    source, sends = _off_rank(exchange.send_ranges, exchange.send_counts, rank)
    target, receives = _off_rank(exchange.receive_ranges, exchange.receive_counts, rank)
    # A self-transfer has the same span order on both sides. Merge adjacent
    # copies only when both views are contiguous.
    copies = []
    for (a, b), (c, d) in zip(source, target):
        if copies and copies[-1][1] == a and copies[-1][3] == c:
            copies[-1] = (copies[-1][0], b, copies[-1][2], d)
        else:
            copies.append((a, b, c, d))
    # Bound eager copy launches; fragmented permutations use the indexed path.
    if len(copies) + len(sends) + len(receives) > 24:
        return None
    # This is a rank-local choice. Only the diagonal split changes, so
    # a peer using the full permutation still agrees on every wire count.
    sc, rc = list(exchange.send_counts), list(exchange.receive_counts)
    sc[rank] = rc[rank] = 0
    return _SparseRoute(tuple(copies), sends, receives, tuple(sc), tuple(rc))


@dataclass(frozen=True)
class _PeerRoute:
    """Bounded contiguous copies and peer slices, in matching wire order on both endpoints."""

    kept: tuple[tuple[int, int, int], ...]
    sends: tuple[tuple[int, int, int], ...]
    receives: tuple[tuple[int, int, int], ...]


def _peer_route(layout, global_peer):
    """Choose point-to-point for the whole group or leave every rank on all-to-all."""
    offsets, rank = layout.source_offsets, layout.exchange.rank
    if layout.exchange.identity:
        return None
    # Bound the number of launches for the two tensors sent on each leg.
    limit = 8
    degree = [0] * len(layout.ranks)
    paths = {}
    kept_rows = 0
    for target in layout.ranks:
        dst = target.rank
        cursor = 0
        for span in target.spans:
            for src, count in _source_intersections(span, offsets):
                start = max(span.token_start, offsets[src])
                a, b = start - offsets[src], cursor + start - span.token_start
                edges = paths.setdefault((src, dst), [])
                if edges and edges[-1][0] + edges[-1][2] == a and edges[-1][1] + edges[-1][2] == b:
                    left, right, length = edges[-1]
                    edges[-1] = (left, right, length + count)
                else:
                    edges.append((a, b, count))
                    if src != dst:
                        degree[src] += 1
                        degree[dst] += 1
                        if max(degree[src], degree[dst]) > limit:
                            return None
                    elif len(edges) > limit:
                        return None
                if src == dst:
                    kept_rows += count
            cursor += span.tokens
    # For the first batch_isend_irecv on a process group NCCL requires every
    # rank to participate. Never make this decision from rank-local edges.
    if not all(degree) or 2 * kept_rows < offsets[-1]:
        return None
    sends, receives = [], []
    for (src, dst), edges in sorted(paths.items()):
        if src == rank and dst != rank:
            peer = global_peer(dst)
            sends.extend((peer, a, n) for a, _, n in edges)
        if dst == rank and src != rank:
            peer = global_peer(src)
            receives.extend((peer, b, n) for _, b, n in edges)
    return _PeerRoute(tuple(paths.get((rank, rank), ())), tuple(sends), tuple(receives))
