# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Packed THD layouts and host-side geometry for selection. Adapted from cuLA #140."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class THDSpan:
    """One contiguous interval of a global packed sequence."""

    sequence: int
    token_start: int
    token_end: int
    sequence_start: int
    sequence_end: int
    owner: int

    @property
    def tokens(self) -> int:
        return self.token_end - self.token_start

    @property
    def causal_offset(self) -> int:
        return self.token_start - self.sequence_start


@dataclass(frozen=True, slots=True)
class THDRankLayout:
    rank: int
    spans: tuple[THDSpan, ...]

    @property
    def local_tokens(self) -> int:
        return sum(span.tokens for span in self.spans)

    @property
    def local_cu_seqlens(self) -> tuple[int, ...]:
        result = [0]
        for span in self.spans:
            result.append(result[-1] + span.tokens)
        return tuple(result)

    @property
    def causal_offsets(self) -> tuple[int, ...]:
        return tuple(span.causal_offset for span in self.spans)


@dataclass(frozen=True, slots=True)
class THDLayoutPlan:
    """Complete global span assignment selected by a THD planner."""

    policy: str
    ranks: tuple[THDRankLayout, ...]
    candidate_costs: tuple[tuple[str, float], ...]


@dataclass(frozen=True, slots=True)
class THDPlannerConfig:
    """Block size, long-document splitting threshold and minimum new fragment size."""

    block_size: int = 4
    min_split_tokens: int = 16 << 10
    min_chunk_tokens: int = 0


def _candidate_prefix(position: int, block_size: int) -> int:
    quotient, remainder = divmod(position, block_size)
    return block_size * quotient * (quotient - 1) // 2 + quotient * (remainder + 1)


def _candidate_work(start: int, tokens: int, block_size: int) -> int:
    return _candidate_prefix(start + tokens, block_size) - _candidate_prefix(start, block_size)


def _source_intersections(span: THDSpan, offsets: tuple[int, ...]):
    for source in range(bisect_right(offsets, span.token_start) - 1, bisect_left(offsets, span.token_end)):
        yield source, min(offsets[source + 1], span.token_end) - max(offsets[source], span.token_start)


def zigzag_thd_layout(boundaries: tuple[int, ...], *, world_size: int, block_size: int = 4) -> tuple[THDRankLayout, ...]:
    """Conventional per-document early/late pairing, including short documents.

    Rank r owns pieces r and 2*CP-1-r. Empty pieces are omitted; adjacent
    pieces remain distinct, matching the selection backend's execution spans.
    This layout can have unequal or empty ranks and does not impose a row cap.
    """
    ranks = [[] for _ in range(world_size)]
    for sequence, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
        _append_zigzag(ranks, sequence, start, end, block_size)
    return tuple(THDRankLayout(r, tuple(spans)) for r, spans in enumerate(ranks))


def _append_zigzag(ranks, sequence, start, end, block_size):
    pieces = 2 * len(ranks)
    base, remainder = divmod((end - start) // block_size, pieces)
    cuts = [start + (i * base + min(i, remainder)) * block_size for i in range(pieces + 1)]
    for rank, spans in enumerate(ranks):
        for piece in (rank, pieces - 1 - rank):
            a, z = cuts[piece : piece + 2]
            if a < z:
                spans.append(THDSpan(sequence, a, z, start, end, rank))
