# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measure KDA launcher replay at a fixed packed BF16 forward/backward shape.

Run in separate baseline and candidate environments with identical arguments:
  python benchmark/linear_attention/benchmark_kda_launcher.py --tokens 32768 --heads 32 --json timing.json

Timing excludes compilation and validation. The recording count distinguishes
the Python fallback from successful replay; it is not inferred from elapsed time.
"""

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import torch
import cudnn
from cudnn.linear_attention.ops import kda


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=32768)
    parser.add_argument("--heads", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--iterations", type=int, default=40)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    if args.tokens <= 0 or args.heads <= 0 or args.seq_len <= 0 or args.tokens % args.seq_len or args.iterations <= 0:
        parser.error("positive dimensions, tokens divisible by seq-len, and positive iterations are required")
    shape = (args.tokens, args.heads, 128)
    gen = torch.Generator(device="cuda").manual_seed(42)

    def draw(dtype):
        return torch.randn(shape, device="cuda", dtype=dtype, generator=gen)

    fwd_args = dict(
        q=draw(torch.bfloat16),
        k=draw(torch.bfloat16),
        v=draw(torch.bfloat16),
        g=draw(torch.float32),
        beta=torch.randn(shape[:2], device="cuda", generator=gen),
        cu_seqlens=torch.arange(0, args.tokens + 1, args.seq_len, device="cuda", dtype=torch.int32),
        scale=128**-0.5,
        use_qk_l2norm_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        safe_gate=True,
        gate_lower_bound=-5.0,
        a_log=torch.zeros(args.heads, device="cuda", dtype=torch.bfloat16),
        dt_bias=torch.full((args.heads, 128), -3.0, device="cuda", dtype=torch.bfloat16),
        checkpoint_every_n_tokens=0,
        plan_name="kda_frost",
    )
    bwd_args = dict(fwd_args, dO=draw(torch.bfloat16))
    forward = lambda: kda.kda_fwd(**fwd_args)
    backward = lambda: kda.kda_bwd(**bwd_args)

    def step():
        return forward(), backward()

    for _ in range(24):
        step()
    reference = kda.run_kda_fwd.__wrapped__(**fwd_args), kda.run_kda_bwd.__wrapped__(**bwd_args)
    actual = step()
    for ref, got in zip(reference, actual, strict=True):
        for a, b in zip(ref, got, strict=True):
            torch.testing.assert_close(a.view(torch.uint8), b.view(torch.uint8), rtol=0, atol=0)
    del reference, actual

    def measure(fn):
        samples = []
        for _ in range(5):
            torch.cuda.synchronize()
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
            start = time.perf_counter_ns()
            for _ in range(args.iterations):
                fn()
            end.record()
            end.synchronize()
            samples.append((time.perf_counter_ns() - start) / args.iterations / 1000)
        value = statistics.median(samples)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid measured latency: {value}")
        return {"wall_us": value, "samples_us": samples}

    result = dict(
        source=cudnn.__file__,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),
        tokens=args.tokens,
        heads=args.heads,
        seq_len=args.seq_len,
        timings={name: measure(fn) for name, fn in [("forward", forward), ("backward", backward), ("combined", step)]},
        recordings={name: [type(v).__name__ for v in fn.recordings.values()] for name, fn in [("forward", kda.run_kda_fwd), ("backward", kda.run_kda_bwd)]},
    )
    args.json.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
