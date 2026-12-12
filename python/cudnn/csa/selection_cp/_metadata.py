# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Packed document boundaries and device-side row maps. Adapted from cuLA #140."""

from __future__ import annotations

from collections.abc import Sequence
from operator import index

import torch


def as_boundaries(values: torch.Tensor | Sequence[int], *, name: str) -> tuple[int, ...]:
    """Validate a strictly increasing, zero-based packed prefix on the host."""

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
    if len(result) < 2:
        raise ValueError(f"{name} must contain at least a start and an end")
    if result[0] != 0:
        raise ValueError(f"{name} must start at zero")
    if any(left >= right for left, right in zip(result, result[1:])):
        raise ValueError(f"{name} must be strictly increasing")
    return result


def balanced_shards(total_tokens: int, world_size: int) -> tuple[int, ...]:
    if total_tokens < world_size:
        raise ValueError("packed context parallelism requires at least one token on every rank")
    return tuple(shard * total_tokens // world_size for shard in range(world_size + 1))


def _range_indices(ranges: Sequence[tuple[int, int]], device: torch.device) -> torch.Tensor:
    """Materialize validated half-open ranges without a large CPU index array.

    CUDA receives only O(ranges) host metadata. The known output size avoids
    repeat_interleave's device-to-host size synchronization. This helper does
    not synchronize streams; callers retain normal PyTorch stream ordering.
    """
    sizes, shifts, total = [], [], 0
    for start, end in ranges:
        sizes.append(end - start)
        shifts.append(start - total)
        total += end - start
    if not total:
        return torch.empty(0, dtype=torch.int64, device=device)
    metadata = torch.tensor((sizes, shifts), dtype=torch.int64, device=device)
    result = torch.arange(total, dtype=torch.int64, device=device)
    result += torch.repeat_interleave(metadata[1], metadata[0], output_size=total)
    return result
