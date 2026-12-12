# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Packed KDA forward and backward with one contiguous THD slab per NCCL rank.

Run from this directory on SM100 GPUs:
    export CUDNN_FRONTEND_ENABLE_FROST_ENGINES=1
    torchrun --standalone --nproc-per-node=2 31_kda_packed_cp.py
    torchrun --standalone --nproc-per-node=2 31_kda_packed_cp.py --layout aligned
    torchrun --standalone --nproc-per-node=4 31_kda_packed_cp.py --layout multi_rank
"""

import argparse
import os
from itertools import accumulate

import torch
import torch.distributed as dist

from cudnn.linear_attention.frost.engine import check_frost_la_runtime
from cudnn.linear_attention.ops import kimi_delta_attention
from cudnn.ops import kda_cp_backward, kda_cp_forward, prepare_kda_cp

# Each rank owns 64 tokens. Only the global document lengths change.
LAYOUTS = {"aligned": (16, 48, 32, 32), "crossing": (48, 64, 16), "multi_rank": (48, 112, 32, 64)}


def run(layout, device):
    group = dist.group.WORLD
    rank, size = dist.get_rank(group), dist.get_world_size(group)
    lengths = LAYOUTS[layout]
    tokens = sum(lengths)
    if size != tokens // 64:
        raise ValueError(f"{layout} requires {tokens // 64} ranks, got {size}")
    # The sample runner skips unsupported hosts. All ranks must take the same
    # branch before any participant enters collective plan preparation.
    reason = None
    try:
        check_frost_la_runtime("KDA CP")
    except NotImplementedError as exc:
        reason = str(exc)
    reasons = [None] * size
    dist.all_gather_object(reasons, reason, group=group)
    if any(reasons):
        if rank == 0:
            print(f"[31] SKIP  {next(message for message in reasons if message)}")
        return
    global_offsets = torch.tensor(list(accumulate(lengths, initial=0)), dtype=torch.int32, device="cpu")
    slab = slice(64 * rank, 64 * (rank + 1))

    # Replicate this tiny fixture solely to check every rank against unsplit KDA.
    # A training data loader supplies the local slab directly.
    generator = torch.Generator(device="cpu").manual_seed(17)
    shape = (tokens, 2, 128)
    q, k = (torch.nn.functional.normalize(torch.randn(shape, generator=generator, device="cpu"), dim=-1).bfloat16() for _ in range(2))
    v, dout = (torch.randn(shape, generator=generator, device="cpu").bfloat16() for _ in range(2))
    gate_logits = torch.randn(shape, generator=generator, device="cpu") - 4.0
    beta = torch.rand(shape[:2], generator=generator, device="cpu")
    inputs = [x.to(device) for x in (q, k, v, gate_logits, beta)]
    dout = dout.to(device)

    plan = prepare_kda_cp(global_offsets, group)
    try:
        output, saved = kda_cp_forward(*(x[slab] for x in inputs), plan=plan)
        gradients = kda_cp_backward(dout[slab], saved)
    finally:
        plan.close()

    for x in inputs:
        x.requires_grad_()
    reference = kimi_delta_attention(*inputs, global_offsets.to(device), scale=128**-0.5, safe_gate=True, plan_name="kda_frost")[0]
    reference_grads = torch.autograd.grad(reference, inputs, dout)
    errors = []
    for actual, whole in zip((output, *gradients), (reference, *reference_grads), strict=True):
        expected = whole[slab].float()
        errors.append((actual.float() - expected).norm() / expected.norm().clamp_min(1e-12))
    errors = torch.stack(errors)
    dist.all_reduce(errors, op=dist.ReduceOp.MAX, group=group)
    if not (errors < errors.new_tensor([0.02] + [0.05] * 5)).all().item():
        raise AssertionError(f"relative RMS errors for O, dQ, dK, dV, dg, dbeta: {errors.tolist()}")
    if rank == 0:
        print(f"[31] PASS  {layout}, CP{size}, document lengths {lengths}, max relative RMS {errors.max().item():.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", choices=LAYOUTS, default="crossing")
    args = parser.parse_args()
    if not torch.cuda.is_available() or not dist.is_nccl_available() or "LOCAL_RANK" not in os.environ:
        print("[31] SKIP  launch with torchrun on SM100 GPUs")
    else:
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
        dist.init_process_group("nccl", device_id=device)
        try:
            run(args.layout, device)
        finally:
            dist.destroy_process_group()
