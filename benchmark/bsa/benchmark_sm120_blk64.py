# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measure SM120 BF16 blk64 forward for matched KV budgets and different query-row lengths."""

from __future__ import annotations

import argparse
import statistics
from collections.abc import Sequence

import torch

from benchmark_sm120_blk128 import _coprime_step, _rounded_topk, _time_cuda, _validate_samples
from cudnn import ops

BLOCK = 64
DIM = 128
PATTERNS = ("uniform", "prefix", "variable", "long-tail")


def _row_counts(n: int, topk: int, pattern: str, prefix: int) -> list[int]:
    """Distribute exactly n * topk blocks per head, reserving the prefix keys in every row."""
    if pattern == "uniform":
        return [topk] * n
    dense = prefix if pattern in ("prefix", "long-tail") else 0
    minimum = prefix + 1
    budget = n * topk - dense * n
    if budget < (n - dense) * minimum:
        raise ValueError(f"{pattern}: increase density or reduce --prefix-blocks to leave at least one video key per video row")

    # Spread a few additional full-length rows across the video, using at most half its spare budget.
    if pattern == "long-tail" and n > minimum:
        extra = min((n - dense) // 32, (budget - (n - dense) * minimum) // (2 * (n - minimum)))
    else:
        extra = 0
    rows = n - dense - extra
    base, remainder = divmod(budget - extra * n, rows)
    counts = [base + int(i < remainder) for i in range(rows)]
    if pattern in ("variable", "long-tail"):
        for i in range(0, rows - 1, 2):
            delta = min(counts[i] // 2, counts[i] - minimum, n - counts[i + 1])
            counts[i] -= delta
            counts[i + 1] += delta
    for i in range(extra):
        counts.insert((i + 1) * (n - dense) // (extra + 1), n)
    return [n] * dense + counts


def _indices(heads: int, n: int, prefix: int, device: torch.device) -> torch.Tensor:
    """Use one shared [1, H, N, N] table for all densities and patterns."""
    ids = torch.arange(n, device=device, dtype=torch.int32)
    indices = ids.expand(1, heads, n, n).clone()
    video = n - prefix
    h = torch.arange(heads, device=device, dtype=torch.int32)[:, None, None]
    start = ids[:, None] * 131 + h * 577
    indices[0, :, :, prefix:] = prefix + (start + ids[:video] * _coprime_step(video)) % video
    return indices


@torch.no_grad()
def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", type=int, default=8192)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--densities", nargs="+", type=float, default=(0.05, 0.10, 0.20, 0.50, 1.0))
    parser.add_argument("--patterns", nargs="+", choices=PATTERNS, default=PATTERNS)
    parser.add_argument("--prefix-blocks", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=21)
    args = parser.parse_args(argv)
    if args.sequence < BLOCK or args.sequence % BLOCK:
        parser.error("sequence must be a positive multiple of 64")
    if args.heads < 1 or args.warmup < 0 or args.repeats < 1:
        parser.error("heads/repeats must be positive and warmup must be nonnegative")
    n = args.sequence // BLOCK
    prefix = args.prefix_blocks
    if not 0 <= prefix < n:
        parser.error("prefix-blocks must be nonnegative and smaller than the number of query blocks")
    if any(not 0 < d <= 1 or _rounded_topk(n, d) <= prefix for d in args.densities):
        parser.error("densities must be in (0, 1] and select more blocks than the prefix")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("this benchmark requires an SM120 GPU")

    torch.manual_seed(0)
    device = torch.device("cuda")
    shape = (1, args.heads, args.sequence, DIM)
    q, k, v = (torch.randn(shape, device=device, dtype=torch.bfloat16) for _ in range(3))
    indices = _indices(args.heads, n, prefix, device)
    print(f"gpu={torch.cuda.get_device_name()} shape={shape} prefix_blocks={prefix} warmup={args.warmup} repeats={args.repeats}", flush=True)
    for density in args.densities:
        topk = _rounded_topk(n, density)
        for pattern in args.patterns:
            counts = _row_counts(n, topk, pattern, prefix)
            nums = torch.tensor(counts, device=device, dtype=torch.int32).expand(1, args.heads, n).contiguous()

            def forward():
                return ops.block_sparse_attention_forward(q, k, v, indices, q2k_block_nums=nums, sparse_block_size=BLOCK)

            result = forward()
            # Sample both boundaries, the first video row, and the shortest and longest video rows.
            video = counts[prefix:]
            blocks = {0, prefix, prefix + video.index(min(video)), prefix + video.index(max(video))}
            pairs = [(0, i * BLOCK) for i in sorted(blocks)] + [(args.heads - 1, args.sequence - 1)]
            err_o, err_lse = _validate_samples(q, k, v, result["o_tensor"], result["lse_tensor"], indices, BLOCK, counts=counts, sample_pairs=pairs)
            times, wall = _time_cuda(forward, args.warmup, args.repeats)
            ms = statistics.median(times)
            mad = statistics.median(abs(t - ms) for t in times)
            flops = 4 * DIM * BLOCK**2 * args.heads * sum(counts)
            print(
                f"pattern={pattern} requested_density={density:.6g} actual_density={sum(counts) / n**2:.9f} "
                f"min_blocks={min(counts)} max_blocks={max(counts)} median_ms={ms:.5f} mad_ms={mad:.5f} "
                f"wall_ms={wall:.5f} effective_tflops={flops / (ms * 1e9):.3f} max_out_error={err_o:.6g} max_lse_error={err_lse:.6g}",
                flush=True,
            )


if __name__ == "__main__":
    main()
