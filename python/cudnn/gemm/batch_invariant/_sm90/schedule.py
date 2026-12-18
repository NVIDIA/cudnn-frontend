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


def sm90_schedule(m: int, n: int, k: int, device, in_fmt: str = "bf16") -> Sm90Schedule:
    if min(m, n, k) <= 0 or max(m, n, k) >= 2**31:
        raise NotImplementedError("batch_invariant_gemm requires positive int32 dimensions")
    chunks = chunks_for(n, k, in_fmt)
    if chunks > 1 and (k % (chunk_unit(in_fmt) * chunks) or (k // chunks) % 16):
        raise NotImplementedError(f"batch_invariant_gemm: K={k} does not divide into {chunks} chunks")
    sms = device_info(device).sm_count
    # the promoted FP8 tile keeps a second accumulator in registers: at most 128 tokens
    return Sm90Schedule(chunks, pick_tile(m, n, chunks, sms, 256 if in_fmt == "bf16" else 128), sms)


def pick_tile(m: int, n: int, chunks: int, sms: int, max_tokens: int = 256) -> Tile:
    """Cover the batch with one token tile up to ``max_tokens``, halve it while the grid underfills the GPU, then widen the
    weight rows once 64-row tiles alone fill it. Any tile gives the same bits."""
    tokens = 16
    while tokens < min(m, max_tokens):
        tokens *= 2
    floor = 32 if n <= 256 else 128

    def ctas(rows, tok):
        return -(-n // rows) * -(-m // tok) * chunks

    while tokens > floor and ctas(64, tokens) < sms:
        tokens //= 2
    return Tile(128 if n > 64 and ctas(64, tokens) >= sms else 64, tokens)
