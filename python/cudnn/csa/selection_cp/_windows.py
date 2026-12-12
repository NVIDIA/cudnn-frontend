# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Bounded compact-logit windows for packed indexer queries. Adapted from cuLA #140."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from operator import index

import torch

from ._metadata import as_boundaries

# The SM90 indexer uses one grid.z coordinate per packed sequence.
_MAX_SEQUENCES_PER_WINDOW = 65_535


def _as_nonnegative(values: torch.Tensor | Sequence[int], *, entries: int, name: str) -> tuple[int, ...]:
    if isinstance(values, torch.Tensor):
        if values.device.type != "cpu":
            raise ValueError(f"{name} must be a CPU tensor; copying CUDA metadata would synchronize the device")
        if values.ndim != 1:
            raise ValueError(f"{name} must be one-dimensional")
        if values.dtype not in (torch.int32, torch.int64):
            raise TypeError(f"{name} must have int32 or int64 dtype")
        result = tuple(int(value) for value in values.tolist())
    else:
        try:
            result = tuple(index(value) for value in values)
        except (TypeError, ValueError) as error:
            raise TypeError(f"{name} must be an integer sequence") from error
    if len(result) != entries:
        raise ValueError(f"{name} must contain {entries} entries")
    if any(value < 0 for value in result):
        raise ValueError(f"{name} entries must be non-negative")
    if any(value >= 2**31 for value in result):
        raise ValueError(f"{name} entries must fit int32")
    return result


def _as_block_prefix(values: torch.Tensor | Sequence[int]) -> tuple[int, ...]:
    """Read a host block prefix, permitting zero-block packed sequences."""

    if isinstance(values, torch.Tensor):
        if values.device.type != "cpu":
            raise ValueError("cu_seqlens_k must be a CPU tensor; copying CUDA metadata would synchronize the device")
        if values.ndim != 1:
            raise ValueError("cu_seqlens_k must be one-dimensional")
        if values.dtype not in (torch.int32, torch.int64):
            raise TypeError("cu_seqlens_k must have int32 or int64 dtype")
        result = tuple(int(value) for value in values.tolist())
    else:
        try:
            result = tuple(index(value) for value in values)
        except (TypeError, ValueError) as error:
            raise TypeError("cu_seqlens_k must be an integer sequence") from error
    if len(result) < 2 or result[0] != 0:
        raise ValueError("cu_seqlens_k must contain at least two entries and start at zero")
    if any(left > right for left, right in zip(result, result[1:])):
        raise ValueError("cu_seqlens_k must be non-decreasing")
    if result[-1] == 0:
        raise ValueError("the packed input contains no complete key block")
    return result


def _candidate_prefix(position: int, block_size: int) -> int:
    """Sum ``floor(i / block_size)`` for ``i`` in ``[0, position]``."""

    quotient, remainder = divmod(position, block_size)
    return block_size * quotient * (quotient - 1) // 2 + quotient * (remainder + 1)


def _candidate_floats(position: int, rows: int, block_size: int) -> int:
    return _candidate_prefix(position + rows, block_size) - _candidate_prefix(position, block_size)


@dataclass(frozen=True, slots=True)
class DsaSelectionWindow:
    """One cuDNN THD launch over contiguous packed query and block rows."""

    query_start: int
    query_end: int
    key_start: int
    key_end: int
    cu_seqlens_q: tuple[int, ...]
    cu_seqlens_k: tuple[int, ...]
    q_causal_offsets: tuple[int, ...]
    candidate_offsets: tuple[int, ...]
    max_seqlen_q: int
    max_seqlen_k: int

    @property
    def candidate_floats(self) -> int:
        return self.candidate_offsets[-1]


@dataclass(frozen=True, slots=True)
class DsaSelectionPlan:
    """Static, memory-bounded selection plan for packed indexer queries.

    ``cu_seqlens_k`` describes already-compressed block rows.  The plan keeps
    block ids local to each packed sequence, which is the native contract of
    cuDNN QSA and avoids expanding 512 block ids into 2048 token ids.

    Long sequences are split into exact causal row windows whose compact-logit
    scratch fits ``candidate_budget_bytes``.  Windowing changes neither input
    precision nor the selected set. Whole adjacent sequences are coalesced into
    one launch when they fit the same budget.
    """

    block_size: int
    top_k: int
    cu_seqlens_q: tuple[int, ...]
    cu_seqlens_k: tuple[int, ...]
    q_causal_offsets: tuple[int, ...]
    candidate_budget_bytes: int
    windows: tuple[DsaSelectionWindow, ...]

    @property
    def total_queries(self) -> int:
        return self.cu_seqlens_q[-1]

    @property
    def total_blocks(self) -> int:
        return self.cu_seqlens_k[-1]

    @property
    def num_sequences(self) -> int:
        return len(self.cu_seqlens_q) - 1

    @property
    def candidate_workspace_floats(self) -> int:
        return max(window.candidate_floats for window in self.windows)

    @classmethod
    def from_cu_seqlens(
        cls,
        cu_seqlens_q: torch.Tensor | Sequence[int],
        cu_seqlens_k: torch.Tensor | Sequence[int],
        *,
        top_k: int,
        block_size: int = 4,
        q_causal_offsets: torch.Tensor | Sequence[int] | None = None,
        candidate_budget_bytes: int = 512 << 20,
    ) -> DsaSelectionPlan:
        """Build exact causal windows from host prefixes within a fixed FP32 scratch budget."""
        cu_q = as_boundaries(cu_seqlens_q, name="cu_seqlens_q")
        cu_k = _as_block_prefix(cu_seqlens_k)
        if len(cu_q) != len(cu_k):
            raise ValueError("cu_seqlens_q and cu_seqlens_k must describe the same number of sequences")
        if not isinstance(block_size, int) or isinstance(block_size, bool) or block_size < 1:
            raise ValueError("block_size must be a positive integer")
        if not isinstance(top_k, int) or isinstance(top_k, bool) or not 1 <= top_k <= 2048:
            raise ValueError("top_k must be an integer in [1, 2048]")
        if not isinstance(candidate_budget_bytes, int) or isinstance(candidate_budget_bytes, bool) or candidate_budget_bytes < torch.float32.itemsize:
            raise ValueError("candidate_budget_bytes must hold at least one FP32 element")

        batch = len(cu_q) - 1
        if cu_q[-1] >= 2**31 or cu_k[-1] >= 2**31:
            raise ValueError("packed query and block prefixes must fit int32")
        offsets = (0,) * batch if q_causal_offsets is None else _as_nonnegative(q_causal_offsets, entries=batch, name="q_causal_offsets")
        budget_floats = candidate_budget_bytes // torch.float32.itemsize
        atoms: list[tuple[int, int, int, int, int, int, int]] = []
        for sequence in range(batch):
            query_length = cu_q[sequence + 1] - cu_q[sequence]
            key_length = cu_k[sequence + 1] - cu_k[sequence]
            position = offsets[sequence]
            if position + query_length >= 2**31:
                raise ValueError(f"sequence {sequence} causal positions must fit int32")
            required_blocks = (position + query_length) // block_size
            if key_length < required_blocks:
                raise ValueError(f"sequence {sequence} has {key_length} compressed blocks but its query geometry requires " f"at least {required_blocks}")
            max_row_candidates = (position + query_length) // block_size
            if max_row_candidates > budget_floats:
                raise ValueError(
                    f"candidate_budget_bytes is too small for one row of sequence {sequence}: "
                    f"need at least {max_row_candidates * torch.float32.itemsize} bytes"
                )

            row = 0
            while row < query_length:
                # Most short documents fit whole. Check the exact remaining
                # work once before searching a split; retain the same maximal
                # prefix when a long document exceeds the scratch budget.
                row_end = query_length
                candidates = _candidate_floats(position + row, row_end - row, block_size)
                if candidates > budget_floats:
                    low, high = row + 1, query_length - 1
                    while low < high:
                        middle = (low + high + 1) // 2
                        needed = _candidate_floats(position + row, middle - row, block_size)
                        if needed <= budget_floats:
                            low = middle
                        else:
                            high = middle - 1
                    row_end = low
                    candidates = _candidate_floats(position + row, row_end - row, block_size)
                atoms.append((sequence, row, row_end, key_length, position + row, candidates, query_length))
                row = row_end

        windows: list[DsaSelectionWindow] = []
        atom = 0
        while atom < len(atoms):
            sequence, row_start, row_end, key_length, position, candidates, query_length = atoms[atom]
            whole = row_start == 0 and row_end == query_length
            group = [atoms[atom]]
            group_candidates = candidates
            atom += 1
            while whole and atom < len(atoms) and len(group) < _MAX_SEQUENCES_PER_WINDOW:
                next_atom = atoms[atom]
                next_sequence, next_start, next_end, _, _, next_candidates, next_length = next_atom
                if next_sequence != group[-1][0] + 1 or next_start != 0 or next_end != next_length or group_candidates + next_candidates > budget_floats:
                    break
                group.append(next_atom)
                group_candidates += next_candidates
                atom += 1

            first_sequence = group[0][0]
            last_sequence = group[-1][0]
            query_start = cu_q[first_sequence] + group[0][1]
            query_end = cu_q[last_sequence] + group[-1][2]
            key_start = cu_k[first_sequence]
            key_end = cu_k[last_sequence + 1]
            window_cu_q = [0]
            window_cu_k = [0]
            window_offsets = []
            candidate_offsets = [0]
            max_seqlen_q = max_seqlen_k = 0
            for _, start, end, seq_key_length, seq_position, seq_candidates, _ in group:
                max_seqlen_q = max(max_seqlen_q, end - start)
                max_seqlen_k = max(max_seqlen_k, seq_key_length)
                window_cu_q.append(window_cu_q[-1] + end - start)
                window_cu_k.append(window_cu_k[-1] + seq_key_length)
                window_offsets.append(seq_position)
                candidate_offsets.append(candidate_offsets[-1] + seq_candidates)
            windows.append(
                DsaSelectionWindow(
                    query_start=query_start,
                    query_end=query_end,
                    key_start=key_start,
                    key_end=key_end,
                    cu_seqlens_q=tuple(window_cu_q),
                    cu_seqlens_k=tuple(window_cu_k),
                    q_causal_offsets=tuple(window_offsets),
                    candidate_offsets=tuple(candidate_offsets),
                    max_seqlen_q=max_seqlen_q,
                    max_seqlen_k=max_seqlen_k,
                )
            )

        return cls(
            block_size=block_size,
            top_k=top_k,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            q_causal_offsets=offsets,
            candidate_budget_bytes=candidate_budget_bytes,
            windows=tuple(windows),
        )
