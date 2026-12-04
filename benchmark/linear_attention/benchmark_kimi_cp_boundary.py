# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Four-rank SM100 document-boundary CP benchmark. Document lengths are deterministic."""

import argparse
from itertools import accumulate
import json
import os
from pathlib import Path
from random import Random

import torch
import torch.distributed as dist

from cudnn.linear_attention.kimi_cp import kda_cp_backward, kda_cp_forward, prepare_kda_cp

CASES = ("five", "long_major8", "equal16", "head32", "mid48", "tail64", "mixed96", "three128", "short256", "short500")
CONTROL = "single"


def divide(length, count):
    return [length * (i + 1) // count - length * i // count for i in range(count)]


def offsets(case, n):
    """n is the local slab length. Scale every case for small correctness runs."""
    if case == CONTROL:
        return [0, 4 * n]
    if case == "five":
        return [0, min(53, n // 8), n // 2 + 7, n + min(73, n // 8), 3 * n + min(17, n // 8), 4 * n]
    if case == "long_major8":
        return list(accumulate([0, *divide(4 * n - 2 * (n // 64), 6), n // 64, n // 64]))
    if case == "three128":
        # A single document from the end of rank 0 to the start of rank 2.
        return list(accumulate([0, *divide(3 * n // 4, 32), 3 * n // 2, *divide(4 * n - 3 * n // 4 - 3 * n // 2, 95)]))
    count = int("".join(x for x in case if x.isdigit()))
    if case in ("mixed96", "short256"):
        # Fixed permutation interleaves the long minority among short documents.
        weights = [(48 if i % 12 == 0 else 1 + i % 3) if case == "mixed96" else (16 if i % 32 == 0 else 1 + i % 2) for i in range(count)]
        Random(2026 + count).shuffle(weights)
        total = sum(weights)
        return [0, *[4 * n * x // total for x in accumulate(weights)]]
    bounds = [0, *accumulate(divide(4 * n, count))]
    if case in ("head32", "mid48", "tail64"):
        width = 4 * n // count
        shift = {"head32": max(1, width // 16), "mid48": width // 2, "tail64": width - max(1, width // 16)}[case]
        bounds[1:-1] = [b - shift for b in bounds[1:-1]]
    elif case == "short500":
        # 125 local documents per rank, alternating short lengths within each slab.
        lengths = [1 + (i % 3) for i in range(125)]
        bounds = [0, *[r * n + n * s // sum(lengths) for r in range(4) for s in accumulate(lengths)]]
    return bounds


def make_inputs(n, heads, rank, stress=False):
    torch.manual_seed(918 + rank)

    def rand(normalize=False):
        out = torch.empty(n, heads, 128, device="cuda", dtype=torch.bfloat16)
        for block in out.split(1024):
            x = torch.randn(block.shape, device="cuda")
            block.copy_(torch.nn.functional.normalize(x, dim=-1) if normalize else x.mul_(0.25))
        return out

    q, k, v = rand(True), rand(True), rand()
    g = torch.empty_like(q, dtype=torch.float32).uniform_(0.98, 1).log_()
    beta = torch.rand(n, heads, device="cuda")
    if stress:
        g[:, 0].mul_(0.001)
        beta[:, 0].mul_(0.001)
    return (q, k, v, g, beta), rand()


def make_plan(bounds, mode):
    options = {"pieces": {"pieces_per_rank": 2}, "boundary": {"strategy": "doc_boundary"}, "auto": {"strategy": "auto"}}[mode]
    return prepare_kda_cp(torch.tensor(bounds, dtype=torch.int32), dist.group.WORLD, **options)


def step(xs, dy, plan):
    _, s = kda_cp_forward(*xs, plan=plan)
    kda_cp_backward(dy, s)
    if plan.compact_pieces is not None:
        return sum(m.nbytes for _, _, m in s.frames.values() if m is not None)
    return 0 if s.piece_transitions is None else s.piece_transitions.nbytes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", choices=(*CASES, CONTROL), required=True)
    p.add_argument("--tokens", type=int, default=1048576)
    p.add_argument("--heads", type=int, default=64)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--auto", action="store_true", help="Compare the automatic plan with the fixed two-piece plan")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--local-control", action="store_true", help="Time ordinary local packed KDA on a boundary-aligned layout")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.auto and a.local_control:
        p.error("--auto and --local-control are mutually exclusive")
    if min(a.steps, a.repeats, a.heads, a.tokens) < 1 or a.tokens % 4:
        p.error("steps, repeats, heads and tokens must be positive, with tokens divisible by four")
    if int(os.environ.get("WORLD_SIZE", "0")) != 4:
        p.error("launch with four ranks using torchrun")
    n = a.tokens // 4
    bounds = offsets(a.case, n)
    if any(hi <= lo for lo, hi in zip(bounds, bounds[1:])) or bounds[-1] != a.tokens:
        p.error("token count is too small or incompatible with this case's document layout")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    candidate = "auto" if a.auto else "boundary"
    plans = {mode: make_plan(bounds, mode) for mode in ("pieces", candidate)}
    xs, dy = make_inputs(n, a.heads, rank)
    rows = []
    if a.local_control:
        from cudnn.linear_attention import ops

        if any(t not in bounds for t in (n, 2 * n, 3 * n)):
            raise ValueError("local control requires aligned rank boundaries")
        cu = plans["boundary"].cu

        def local_step():
            out, _, checkpoints = ops.kimi_delta_attention(*xs, cu, checkpoint_every_n_tokens=16)
            torch.ops.cudnn.kimi_delta_attention_bwd(dy, *xs, cu, 128**-0.5, state_checkpoints=checkpoints, checkpoint_every_n_tokens=16)

    for rep in range(a.repeats):
        modes = ("local", "boundary") if a.local_control else ("pieces", candidate)
        for key in (reversed(modes) if rep % 2 else modes):
            if a.profile and key != candidate:
                continue
            plan = plans["boundary" if key == "local" else key]
            for _ in range(3):
                if key == "local":
                    local_step()
                else:
                    step(xs, dy, plan)
            torch.cuda.synchronize()
            dist.barrier()
            torch.cuda.reset_peak_memory_stats()
            times = []
            sent, recv = plan.sent_bytes, plan.received_bytes
            edge = plan.doc_boundary or plan.compact_pieces
            f = edge.forward_summary_tokens if edge else 0
            b = edge.backward_summary_tokens if edge else 0
            for i in range(a.steps):
                dist.barrier()
                if a.profile:
                    torch.cuda.cudart().cudaProfilerStart()
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                with torch.cuda.nvtx.range(key):
                    if key == "local":
                        local_step()
                        m = 0
                    else:
                        m = step(xs, dy, plan)
                end.record()
                end.synchronize()
                if a.profile:
                    torch.cuda.cudart().cudaProfilerStop()
                times.append(start.elapsed_time(end))
            rows.append(
                dict(
                    mode=key,
                    strategy=plan.strategy,
                    repeat=rep,
                    ms=times,
                    peak_GiB=torch.cuda.max_memory_allocated() / 2**30,
                    sent=(plan.sent_bytes - sent) // a.steps,
                    received=(plan.received_bytes - recv) // a.steps,
                    transition=m,
                    forward_summary_tokens=(edge.forward_summary_tokens - f) // a.steps if edge else n,
                    backward_summary_tokens=(edge.backward_summary_tokens - b) // a.steps if edge else n,
                )
            )
    records = [None] * 4
    dist.all_gather_object(records, rows)
    if not rank:
        a.output.write_text(json.dumps(dict(case=a.case, offsets=bounds, ranks=records)) + "\n")
    for plan in plans.values():
        plan.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    with torch.inference_mode():
        main()
