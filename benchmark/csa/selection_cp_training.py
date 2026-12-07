# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Packed CSA training example. Launch with torchrun --standalone --nproc-per-node=8."""

import argparse
from itertools import accumulate
import json
import math
import os
import time
from typing import NamedTuple
from unittest.mock import patch

import torch
import torch.distributed as dist
from cudnn.ops import dsa
from cudnn.deepseek_sparse_attention import sparse_attn_score_recompute_wrapper


class Layer(NamedTuple):
    qi: torch.Tensor
    weights: torch.Tensor
    index_k: torch.Tensor
    gate: torch.Tensor
    ape: torch.Tensor
    q: torch.Tensor
    kv: torch.Tensor
    dout: torch.Tensor
    sink: torch.Tensor


def gather_rows(value, counts, group):
    """NCCL all-gather with unequal source counts."""
    padded = value.new_zeros((max(counts), *value.shape[1:]))
    padded[: len(value)].copy_(value)
    received = value.new_empty((len(counts) * max(counts), *value.shape[1:]))
    dist.all_gather_into_tensor(received, padded, group=group)
    return torch.cat([chunk[:n] for chunk, n in zip(received.split(max(counts)), counts)])


def sum_owned_rows(value, counts, group):
    """Pack equal-sized collective slots and return the unpadded owner slice."""
    rows = max(counts)
    slots = value.new_zeros((len(counts), rows, *value.shape[1:]), dtype=torch.float32)
    for slot, chunk in zip(slots, value.split(counts)):
        slot[: len(chunk)].copy_(chunk)
    out = torch.empty_like(slots[0])
    dist.reduce_scatter_tensor(out, slots.flatten(0, 1), group=group)
    return out[: counts[dist.get_rank(group)]]


def source_geometry(cu, plan, group, device):
    offsets = plan.source_offsets
    rank = dist.get_rank(group)
    left, right = offsets[rank : rank + 2]
    rows = torch.arange(left, right, device=device, dtype=torch.int32)
    starts = torch.tensor(cu, device=device, dtype=torch.int32)
    doc_start = starts[torch.bucketize(rows, starts[1:], right=True)]
    local = torch.tensor([0] + [p - left for p in cu if left < p < right] + [right - left], device=device, dtype=torch.int32)
    return tuple(b - a for a, b in zip(offsets, offsets[1:])), local, doc_start, rows - doc_start + 1


def expand_selection(selected, doc_start, visible):
    """Canonicalize paired slots and append the incomplete causal block."""
    ids, scores = selected
    valid = ids >= 0
    order = ids.masked_fill(~valid, torch.iinfo(torch.int32).max).argsort(dim=-1, stable=True)
    ids, scores = ids.gather(1, order), scores.gather(1, order)
    valid = ids >= 0
    members = (doc_start[:, None, None] + 4 * ids[:, :, None] + torch.arange(4, device=ids.device)).masked_fill(~valid[:, :, None], -1).int().flatten(1)
    n = valid.sum(1, dtype=torch.int32) * 4
    width = math.ceil((members.shape[1] + 3) / 128) * 128
    tokens = ids.new_full((len(ids), width), -1)
    tokens[:, : members.size(1)] = members
    j = torch.arange(3, device=ids.device)
    tail = doc_start[:, None] + (visible // 4 * 4)[:, None] + j
    tokens.scatter_(1, n[:, None].long() + j, tail.masked_fill(j >= (visible % 4)[:, None], -1).int())
    global_ids = (ids + doc_start[:, None] // 4).masked_fill(~valid, -1)
    return global_ids, scores, members, tokens, n + visible % 4


@torch.no_grad()
def forward(layer, geometry, plan, workspace, group):
    counts, local, starts, visible = geometry
    pooled = dsa.compressor_forward(layer.index_k, layer.gate, layer.ape, local, local // 4, ratio=4, coff=1, total_comp=counts[dist.get_rank(group)] // 4)[
        "out"
    ]
    keys = gather_rows(pooled, [n // 4 for n in counts], group)
    selected = dsa.selection_cp_forward(layer.qi, keys[:, None], layer.weights, plan=plan, workspace=workspace, deterministic=True)
    ids, scores, members, tokens, length = expand_selection(selected, starts, visible)
    kv = gather_rows(layer.kv, counts, group)
    scale = 576**-0.5
    attn = dsa.sparse_attention_forward(layer.q, kv, tokens, attn_sink=layer.sink, topk_length=length, softmax_scale=scale)
    teacher = sparse_attn_score_recompute_wrapper(
        layer.q[None], kv[None], attn["lse"][None], members[None], softmax_scale=scale, qhead_per_kv_head=64, topk_indices_global=True
    )["target"][0]
    target = teacher.reshape(len(ids), ids.size(1), 4).amax(-1)
    target = target / target.sum(-1, keepdim=True).clamp_min(1e-10)
    valid = ids >= 0
    logp = torch.where(valid.any(-1, keepdim=True), scores.masked_fill(~valid, -torch.inf), 0.0).log_softmax(-1).masked_fill(~valid, 0.0)
    loss = (target * (target.clamp_min(1e-10).log() - logp)).sum() / sum(counts)
    saved = (keys, kv, ids, target, logp.exp().masked_fill(~valid, 0.0), tokens, length, attn)
    return attn["out"], loss, saved


@torch.no_grad()
def backward(layer, geometry, saved, group):
    counts, local, _, _ = geometry
    keys, kv, ids, target, predict, tokens, length, attn = saved
    bw = dsa.sparse_attention_backward(layer.q, kv, attn["out"], layer.dout, attn["lse"], layer.sink, tokens, softmax_scale=576**-0.5, topk_length=length)
    dkv = sum_owned_rows(bw["dkv"], counts, group)
    idx = dsa.indexer_backward(
        layer.qi[None],
        layer.weights[None],
        keys[None],
        target[None],
        predict[None],
        ids[None],
        torch.ones((), device=kv.device),
        loss_coeff=len(ids) / sum(counts),
        topk_indices_global=True,
        d_index_k=torch.empty_like(keys[None], dtype=torch.float32),
    )
    # Preserve each loss rank's BF16 rounding at the compressor backward boundary.
    blocks = [n // 4 for n in counts]
    local_blocks = blocks[dist.get_rank(group)]
    chunks = keys.new_empty((len(counts) * local_blocks, keys.size(1)))
    dist.all_to_all_single(chunks, idx["d_index_k"][0].bfloat16().contiguous(), [local_blocks] * len(counts), blocks, group=group)
    dik = torch.zeros_like(layer.index_k, dtype=torch.float32)
    dg = torch.zeros_like(dik)
    da = torch.zeros_like(layer.ape)
    for chunk in chunks.split(local_blocks):
        pool = dsa.compressor_backward(layer.index_k, layer.gate, layer.ape, local, local // 4, chunk, ratio=4, coff=1)
        dik.add_(pool["grad_kv"])
        dg.add_(pool["grad_score"])
        da.add_(pool["grad_ape"])
    dist.all_reduce(da, group=group)
    return bw["dq"], dkv, idx["d_index_q"][0], idx["d_weights"][0], dik.bfloat16(), dg.bfloat16(), da


def make_layer(n, seed, group, device):
    generator = torch.Generator(device=device).manual_seed(seed + dist.get_rank(group))

    def rand(*shape):
        return torch.randn(shape, device=device, dtype=torch.bfloat16, generator=generator)

    ape = rand(4, 128).float()
    dist.broadcast(ape, src=dist.get_global_rank(group, 0), group=group)
    return Layer(
        rand(n, 64, 128),
        rand(n, 64) / (64 * math.sqrt(128)),
        rand(n, 128),
        rand(n, 128),
        ape,
        rand(n, 64, 576) * 0.5,
        rand(n, 576) * 0.5,
        rand(n, 64, 512),
        torch.full((64,), -torch.inf, device=device),
    )


def iteration(layers, geometry, plan, workspace, group):
    results = [forward(layer, geometry, plan, workspace, group) for layer in layers]
    gradients = [backward(layer, geometry, res[2], group) for layer, res in reversed(list(zip(layers, results)))]
    return [(out, loss, *grad) for (out, loss, _), grad in zip(results, reversed(gradients))]


def measure_stages(layer, geometry, plan, workspace, group):
    """Instrument a separate warm forward, keeping event recording out of end-to-end timing."""
    import cudnn.csa.selection_cp as cp
    import cudnn.deepseek_sparse_attention as kernels

    events = {"route": [], "restore": [], "indexer": []}

    def timed(call, kind):
        def run(*args, **kwargs):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            result = call(*args, **kwargs)
            end.record()
            events["restore" if kwargs.get("reverse") else kind].append((start, end))
            return result

        return run

    with (
        patch.object(cp, "_exchange", timed(cp._exchange, "route")),
        patch.object(kernels, "indexer_forward_top_k_wrapper", timed(kernels.indexer_forward_top_k_wrapper, "indexer")),
    ):
        forward(layer, geometry, plan, workspace, group)
    torch.cuda.synchronize()
    return [sum(start.elapsed_time(end) for start, end in spans) for spans in events.values()]


def measure_prepare(cu, options, device):
    from cudnn.csa.selection_cp._layout import CsaCPSelectionPlan

    build = CsaCPSelectionPlan.from_cu_seqlens
    host_ms = 0.0

    def build_host(*args, **kwargs):
        nonlocal host_ms
        start = time.perf_counter()
        layout = build(*args, **kwargs)
        host_ms = (time.perf_counter() - start) * 1000
        return layout

    torch.cuda.synchronize()
    with patch.object(CsaCPSelectionPlan, "from_cu_seqlens", build_host):
        start = time.perf_counter()
        plan = dsa.prepare_selection_cp(cu, **options)
        workspace = torch.empty(plan.workspace_bytes, dtype=torch.uint8, device=device)
        torch.cuda.synchronize()
        total_ms = (time.perf_counter() - start) * 1000
    return plan, workspace, total_ms, host_ms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", type=int, nargs="+", default=[516, 512])
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=512)
    planner_args = parser.add_mutually_exclusive_group()
    planner_args.add_argument("--profile", help="JSON model coefficients, or a cuLA calibration JSON with a model field")
    planner_args.add_argument("--rank-domain-ids", nargs="+", type=int, help="Fast interconnect domain of each CP rank for profile-free auto")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    device = torch.device("cuda", torch.cuda.current_device())
    dist.init_process_group("nccl", device_id=device)
    group = dist.group.WORLD
    cu = tuple(accumulate(args.lengths, initial=0))
    model = None
    if args.profile:
        with open(args.profile) as f:
            model = json.load(f)
        model = model.get("model", model)
    policies = ["contiguous", "zigzag", "auto"]
    reference = None
    for policy in policies:
        dist.barrier()
        options = dict(group=group, policy=policy, top_k_blocks=args.top_k, max_tokens_per_rank=cu[-1], cost_model=model if policy == "auto" else None)
        if policy == "auto":
            options["rank_domain_ids"] = args.rank_domain_ids
        plan, workspace, prep_ms, host_ms = measure_prepare(cu, options, device)
        geometry = source_geometry(cu, plan, group, device)
        layers = [make_layer(geometry[0][dist.get_rank()], 37 + 100 * i, group, device) for i in range(args.layers)]
        outputs = iteration(layers, geometry, plan, workspace, group)
        if reference is None:
            reference = [[v.cpu() for v in layer] for layer in outputs]
        else:
            for layer, expected in zip(outputs, reference):
                for value, ref in zip(layer, expected):
                    delta = (value.cpu().float() - ref.float()).norm()
                    if not (delta <= 0.005 * ref.float().norm() + 1e-6):
                        raise AssertionError(f"{policy} training output/gradient differs from contiguous")
        del outputs
        timings = []
        for _ in range(args.repeats):
            dist.barrier()
            torch.cuda.synchronize()
            start = time.perf_counter()
            iteration(layers, geometry, plan, workspace, group)
            torch.cuda.synchronize()
            timings.append((time.perf_counter() - start) * 1000)
        stages = measure_stages(layers[0], geometry, plan, workspace, group)
        # Warm the kernels first, then time a fresh plan and a single complete use jointly.
        dist.barrier()
        torch.cuda.synchronize()
        start = time.perf_counter()
        fresh = dsa.prepare_selection_cp(cu, **options)
        single_ws = torch.empty(fresh.workspace_bytes, dtype=torch.uint8, device=device)
        iteration(layers[:1], geometry, fresh, single_ws, group)
        torch.cuda.synchronize()
        one_use_ms = (time.perf_counter() - start) * 1000
        del fresh, single_ws
        values = torch.tensor([prep_ms, host_ms, prep_ms - host_ms, plan.workspace_bytes, one_use_ms, *stages, *timings], dtype=torch.float64, device=device)
        dist.all_reduce(values, op=dist.ReduceOp.MAX, group=group)
        if dist.get_rank() == 0:
            print(
                json.dumps(
                    dict(
                        policy=policy,
                        selected=plan.policy,
                        cost_source=plan.cost_source,
                        layers=args.layers,
                        lengths=args.lengths,
                        prepare_ms=values[0].item(),
                        host_layout_ms=values[1].item(),
                        device_prepare_and_setup_ms=values[2].item(),
                        max_workspace_bytes=int(values[3]),
                        prepare_plus_one_use_ms=values[4].item(),
                        route_ms=values[5].item(),
                        restore_ms=values[6].item(),
                        native_selection_ms=values[7].item(),
                        forward_backward_ms=values[8:].tolist(),
                    )
                ),
                flush=True,
            )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
