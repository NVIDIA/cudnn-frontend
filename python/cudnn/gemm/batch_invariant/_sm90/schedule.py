# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tile placement for the SM90 class. The arithmetic (the chunk count) is the shared rule; the tile only moves the work."""

from dataclasses import dataclass

from cudnn._device import device_info

from .._formats import chunk_unit
from .._schedule import chunks_for
from .launch import Tile


@dataclass(frozen=True)
class Sm90Schedule:
    chunks: int
    tile: Tile
    max_active_clusters: int


def sm90_schedule(m: int, n: int, k: int, device) -> Sm90Schedule:
    if min(m, n, k) <= 0 or max(m, n, k) >= 2**31:
        raise NotImplementedError("batch_invariant_gemm requires positive int32 dimensions")
    chunks = chunks_for(n, k, "bf16")
    if chunks > 1 and (k % (chunk_unit("bf16") * chunks) or (k // chunks) % 8):
        raise NotImplementedError(f"batch_invariant_gemm: K={k} does not divide into {chunks} chunks")
    tokens = 64 if m <= 64 else 128 if m <= 128 else 256
    rows = 128 if n >= 128 else 64
    return Sm90Schedule(chunks, Tile(rows, tokens), device_info(device).sm_count)
