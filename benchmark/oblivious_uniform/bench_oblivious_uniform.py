#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Benchmark ``cudnn.utils.oblivious_uniform`` against ``torch.Tensor.uniform_()``.

Measures both GPU kernel time (via CUDA events) and effective write bandwidth (GB/s)
across small, medium, large, and non-power-of-two shapes for FP32, BF16, FP16, and FP64.
"""

from __future__ import annotations

import argparse
import torch
import cudnn

DEFAULT_SHAPES: tuple[tuple[int, ...], ...] = (
    (64,),
    (1024,),
    (4096,),
    (128, 128),
    (512, 512),
    (1024, 1024),
    (4096, 4096),
    (4096, 14336),
    (8192, 8192),
    (128256, 4096),
    (128256, 8192),
    (1000003,),
)

DTYPE_MAP = {
    "fp32": torch.float32,
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp64": torch.float64,
}


def _bench_us(fn, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000.0 / iters


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark oblivious_uniform vs torch.Tensor.uniform_()")
    parser.add_argument("--dtypes", nargs="+", default=["fp32", "bf16", "fp16", "fp64"], choices=list(DTYPE_MAP))
    parser.add_argument("--warmup", type=int, default=20)
    args = parser.parse_args()

    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    print(f"GPU: {props.name} (SM{props.major}{props.minor}, SMs={props.multi_processor_count})")
    print(f"{'dtype':6s} {'shape':16s} {'MB':>8s} | {'torch us':>10s} {'torch GB/s':>10s} | {'obliv us':>10s} {'obliv GB/s':>10s} | {'ratio':>7s}")
    print("-" * 92)

    for tag in args.dtypes:
        dtype = DTYPE_MAP[tag]
        for shape in DEFAULT_SHAPES:
            t = torch.empty(shape, dtype=dtype, device="cuda")
            nbytes = t.numel() * t.element_size()
            iters = 200 if nbytes < 64 * 1024 * 1024 else 50

            torch_us = _bench_us(lambda: t.uniform_(-1.0, 1.0), args.warmup, iters)
            obliv_us = _bench_us(
                lambda: cudnn.utils.oblivious_uniform(t, -1.0, 1.0, seed=42, param_id="bench.weight"),
                args.warmup,
                iters,
            )

            torch_bw = nbytes / (torch_us * 1e-6) / 1e9
            obliv_bw = nbytes / (obliv_us * 1e-6) / 1e9
            ratio = torch_us / obliv_us  # >= 1.0 means oblivious_uniform is at least as fast as torch
            print(
                f"{tag:6s} {str(shape):16s} {nbytes / 1e6:8.2f} | "
                f"{torch_us:10.2f} {torch_bw:10.1f} | "
                f"{obliv_us:10.2f} {obliv_bw:10.1f} | "
                f"{ratio:6.2f}x"
            )
        print("-" * 92)


if __name__ == "__main__":
    main()
