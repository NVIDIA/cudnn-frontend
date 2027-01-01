# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check every output and gradient, document boundaries and per-forward state ownership."""

import argparse
import json
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist

from benchmark_kimi_cp_boundary import CASES, CONTROL, develop_reference, make_inputs, make_plan, offsets
from cudnn.linear_attention.kimi_cp import _prepare_kda_cp
from cudnn.ops import kda_cp_backward, kda_cp_forward
from kimi_cp_fp64_reference import packed_oracle, sampled_oracle


def apply(xs, dy, plan, safe_gate=False):
    if plan.strategy == "develop":
        return develop_reference(xs, dy, plan, safe_gate=safe_gate)
    o, s = kda_cp_forward(*xs, plan=plan, safe_gate=safe_gate)
    return (o, *kda_cp_backward(dy, s))


def full_errors(a, b):
    sums = torch.zeros((6, 2), device="cuda", dtype=torch.float64)
    for i, (x, y) in enumerate(zip(a, b, strict=True)):
        for left, right in zip(x.split(512), y.split(512), strict=True):
            ref = left.float()
            sums[i, 0] += (ref - right.float()).square().sum(dtype=torch.float64)
            sums[i, 1] += ref.square().sum(dtype=torch.float64)
    dist.all_reduce(sums)
    return (sums[:, 0] / sums[:, 1].clamp_min(1e-100)).sqrt().tolist()


def same_bytes(expected, actual):
    equal = torch.ones((), dtype=torch.int32, device="cuda")
    for x, y in zip(expected, actual, strict=True):
        for left, right in zip(x.split(512), y.split(512), strict=True):
            equal &= (left.contiguous().view(torch.uint8) == right.contiguous().view(torch.uint8)).all()
    dist.all_reduce(equal, op=dist.ReduceOp.MIN)
    return bool(equal.item())


def check_frames(xs, dy, plan, a, safe_gate=False):
    xs2 = (*xs[:2], -xs[2], 0.5 * xs[3], xs[4])
    dy2 = -dy
    a = tuple(x.clone() for x in a)
    b = tuple(x.clone() for x in apply(xs2, dy2, plan, safe_gate))
    o1, s1 = kda_cp_forward(*xs, plan=plan, safe_gate=safe_gate)
    o2, s2 = kda_cp_forward(*xs2, plan=plan, safe_gate=safe_gate)
    consumer = torch.cuda.Stream()
    consumer.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(consumer):
        g2 = kda_cp_backward(dy2, s2)
        g1 = kda_cp_backward(dy, s1)
    torch.cuda.current_stream().wait_stream(consumer)
    return same_bytes(a, (o1, *g1)) and same_bytes(b, (o2, *g2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    layout = p.add_mutually_exclusive_group(required=True)
    layout.add_argument("--case", choices=(*CASES, CONTROL))
    layout.add_argument("--recipe", type=Path, help="Check the selected options and exact layout in a --tune timing report against auto and FP64")
    layout.add_argument("--report", type=Path, help="Check auto against distributed example 22 and FP64 using a benchmark report's layout, heads and gate")
    comparison = p.add_mutually_exclusive_group()
    comparison.add_argument("--compare-p2p", action="store_true", help="Require byte equality between separate and batched P2P on the automatic route")
    comparison.add_argument("--middle", action="store_true", help="Check locally split interior shards against uncut neighbor exchange")
    comparison.add_argument("--auto", action="store_true", help="Check public auto against fixed pieces and FP64, and byte-replay its selected schedule")
    p.add_argument("--small", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    size = int(os.environ.get("WORLD_SIZE", "0"))
    if size not in (4, 8):
        p.error("launch with four or eight ranks using torchrun")
    report_path = a.recipe or a.report
    gate = "log"
    if report_path is not None:
        if a.compare_p2p or a.auto or a.middle or a.small:
            p.error("report and recipe checks use their own shape and route")
        report = json.loads(report_path.read_text())
        if report.get("use_qk_l2norm"):
            p.error("the reference checker expects pre-normalized Q/K")
        gate = report.get("gate", "log")
        if gate not in ("log", "matched-log", "safe"):
            p.error("use the grouped-KV FP64 tests to check learned gate parameter gradients")
        if report["cp_size"] != size:
            p.error("recipe requires the original CP size")
        cu, heads = report["offsets"], report["heads"]
        total, a.case = cu[-1], report["case"]
        a.small = total <= 4096
    else:
        total, heads = (4096, 4) if a.small else (1048576, 64)
        cu = offsets(a.case, total // 4)
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))
    rank = dist.get_rank()
    n = total // size
    replay = None
    if a.report is not None:
        base, candidate = make_plan(cu, "develop"), make_plan(cu, "auto")
    elif a.recipe is not None:
        base = make_plan(cu, "auto")
        options = dict(report["tuning"]["options"])
        if options.get("strategy") == "doc_boundary":
            options.setdefault("pieces_per_rank", 1)  # Older calibrated recipes used uncut interiors.
        candidate = _prepare_kda_cp(torch.tensor(cu, dtype=torch.int64), dist.group.WORLD, **options)
    elif a.middle:
        base = make_plan(cu, "boundary")
        opt = {"pieces_per_rank": 2} if a.small else {}
        candidate = _prepare_kda_cp(torch.tensor(cu), dist.group.WORLD, strategy="doc_boundary", **opt)
        interior = candidate.doc_boundary.middle_run(heads)
        pieces = torch.tensor(0 if interior is None else interior.cu.numel() - 1, dtype=torch.int32, device=candidate.cu.device)
        dist.all_reduce(pieces, op=dist.ReduceOp.MAX, group=candidate.group)
        if pieces.item() < 2:
            candidate.close()
            base.close()
            dist.destroy_process_group()
            p.error("--middle requires at least one interior rank with two or more pieces for this layout and head count")
    else:
        base = make_plan(cu, "separate" if a.compare_p2p else "pieces", heads)
        candidate = make_plan(cu, "auto" if a.auto or a.compare_p2p else "boundary", heads)
        if a.auto:
            if candidate.strategy == "baseline":
                replay = make_plan(cu, "baseline", heads)
            elif candidate.strategy == "pieces" and candidate.compact_pieces is None:
                replay = base
            else:
                # Head-specific cuts and rank-local grouping belong to the plan.
                # Recreate them from the global offsets on every participant.
                replay = make_plan(cu, "auto", heads)
    safe_gate = gate == "safe"
    xs, dy = make_inputs(n, heads, rank, stress=report_path is None, gate_logits=gate != "log")
    if gate == "matched-log":
        xs[3].sigmoid_().mul_(-5.0)
    old, new = apply(xs, dy, base, safe_gate), apply(xs, dy, candidate, safe_gate)
    rms = full_errors(old, new)
    repeat = check_frames(xs, dy, candidate, new, safe_gate) if a.small else None
    oracle = {}
    for h in range(heads if a.small else min(heads, 2)):
        oracle[h] = (
            packed_oracle(xs, dy, (old, new), h, cu, safe_gate=safe_gate)
            if a.small
            else sampled_oracle(xs, dy, (old, new), h, [0, 16, n // 2 - 16, n // 2, n - 32, n - 16], cu, safe_gate=safe_gate)
        )
    identical = same_bytes(old, new) if a.compare_p2p else None
    if replay is base:
        identical = same_bytes(old, new)
    elif replay is not None:
        del old
        identical = same_bytes(new, apply(xs, dy, replay, safe_gate))
        replay.close()
    errors = [rms, *[row for pair in oracle.values() for row in pair]]
    passed = (
        all(math.isfinite(v) and v < lim for vec in errors for v, lim in zip(vec, [0.02] + [0.05] * 5, strict=True))
        and repeat is not False
        and identical is not False
    )
    if not rank:
        a.output.write_text(json.dumps(dict(case=a.case, gate=gate, passed=passed, rms=rms, fp64=oracle, frames_equal=repeat, auto_equal=identical)) + "\n")
    candidate.close()
    base.close()
    dist.destroy_process_group()
    if not passed:
        raise ValueError("accuracy or saved-frame regression")


if __name__ == "__main__":
    main()
