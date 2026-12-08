# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Time selection alone and mark one warm synchronized forward per layout for Nsight Systems."""

import argparse
from itertools import accumulate
import json
import os
from pathlib import Path
import statistics
import time

import torch
import torch.distributed as dist

from cudnn.ops import dsa


def benchmark(lengths, args, profile, device, group):
    cu = tuple(accumulate(lengths, initial=0))
    rank = dist.get_rank(group)
    plans = {}
    prep = {}
    options = {"contiguous": {}, "zigzag": {}, "heuristic": {"rank_domain_ids": args.rank_domain_ids}}
    if profile is not None:
        options["calibrated"] = {"cost_model": profile}
    for name, kwargs in options.items():
        dist.barrier(group=group)
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        try:
            plans[name] = dsa.prepare_selection_cp(
                cu, group=group, policy=name if name in ("contiguous", "zigzag") else "auto", min_chunk_tokens=args.min_chunk_tokens, **kwargs
            )
        except ValueError as error:
            # Every rank validates the same global layout before exchanging rows.
            if name != "zigzag" or str(error) != "selected layout exceeds max_tokens_per_rank":
                raise
            if rank == 0:
                print(json.dumps(dict(lengths=lengths, mode=name, skipped=str(error))), flush=True)
            continue
        torch.cuda.synchronize(device)
        prep[name] = 1000 * (time.perf_counter() - start)

    torch.manual_seed(42 + rank)
    lo, hi = plans["contiguous"].source_offsets[rank : rank + 2]
    q = torch.randn((hi - lo, 64, 128), device=device, dtype=torch.bfloat16)
    weights = torch.randn((hi - lo, 64), device=device, dtype=torch.bfloat16)
    keys = torch.randn((cu[-1] // 4, 1, 128), device=device, dtype=torch.bfloat16)
    dist.broadcast(keys, src=0, group=group)
    ids = torch.empty((hi - lo, 512), device=device, dtype=torch.int32)
    scores = torch.empty_like(ids, dtype=torch.float32)
    scratch = torch.empty(max(plan.workspace_bytes for plan in plans.values()), device=device, dtype=torch.uint8)

    def run(name):
        dsa.selection_cp_forward(q, keys, weights, plan=plans[name], workspace=scratch, out_block_ids=ids, out_scores=scores)

    names = list(plans)
    for name in names:
        for _ in range(3):
            run(name)
    samples = {name: [] for name in names}
    for i in range(args.repeats):
        for j in range(len(names)):
            name = names[(i + j) % len(names)]
            dist.barrier(group=group)
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            run(name)
            torch.cuda.synchronize(device)
            samples[name].append(1000 * (time.perf_counter() - start))

    for name in names:
        measurements = torch.tensor([prep[name], *samples[name]], device=device, dtype=torch.float64)
        dist.all_reduce(measurements, op=dist.ReduceOp.MAX, group=group)
        prep_ms, *critical_ms = measurements.tolist()
        if rank == 0:
            print(
                json.dumps(
                    dict(
                        lengths=lengths,
                        mode=name,
                        policy=plans[name].policy,
                        costs=plans[name].candidate_costs,
                        prepare_ms=prep_ms,
                        median_ms=statistics.median(critical_ms),
                        samples_ms=critical_ms,
                    )
                ),
                flush=True,
            )
        if args.nvtx:
            dist.barrier(group=group)
            torch.cuda.synchronize(device)
            with torch.cuda.nvtx.range(f"CSA/{','.join(map(str, lengths))}/{name}/r{rank}"):
                run(name)
                torch.cuda.synchronize(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", nargs="+", type=int, action="append", required=True, help="One packed case. Repeat for additional cases.")
    parser.add_argument("--rank-domain-ids", nargs="+", type=int)
    parser.add_argument("--min-chunk-tokens", type=int, default=0, help="Minimum new adaptive fragment size in tokens (multiple of four)")
    parser.add_argument("--profile", type=Path, help="Include calibrated auto as a comparison")
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--nvtx", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    profile = None
    if args.profile:
        data = json.loads(args.profile.read_text())
        profile = data.get("model", data)
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        for lengths in args.lengths:
            benchmark(lengths, args, profile, device, dist.group.WORLD)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
