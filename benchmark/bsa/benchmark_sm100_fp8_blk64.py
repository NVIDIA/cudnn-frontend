# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare the Sage FP8 blk64 split policy with fixed split counts on SM100 and SM103."""

import argparse
import json
import statistics
from pathlib import Path
from unittest.mock import patch

import torch

from cudnn import ops
from cudnn.block_sparse_attention import _interface
from cudnn.block_sparse_attention._fp8_quant import _quantize_sage_bhsd


def _capture(fn, warmup):
    for _ in range(warmup):
        fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        output = fn()
    graph.replay()
    return graph, output


def _measure(graphs, repeats):
    events = {key: [] for key in graphs}
    for i in range(repeats):
        for key in (graphs if i % 2 == 0 else reversed(graphs)):
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
            graphs[key].replay()
            end.record()
            events[key].append((begin, end))
    torch.cuda.synchronize()
    return {key: [a.elapsed_time(b) for a, b in pairs] for key, pairs in events.items()}


def _sample(q, k, v, indices):
    batch, heads, sq, _ = q.shape
    coords = [(0, 0, 0), (0, heads - 1, sq // 2), (batch - 1, 0, 63), (batch - 1, heads - 1, sq - 1)]
    refs = []
    for b, h, row in coords:
        tokens = (64 * indices[b, h, row // 64].long()[:, None] + torch.arange(64, device=q.device)).flatten()
        scores = k[b, h, tokens].float() @ q[b, h, row].float() * 128**-0.5
        refs.append(scores.softmax(0) @ v[b, h, tokens].float())
    return coords, torch.stack(refs)


def _case(args):
    torch.manual_seed(args.seed)
    q, k, v = (torch.randn(args.batch, args.heads, s, 128, dtype=torch.bfloat16, device="cuda") * 0.5 for s in (args.sq, args.sk, args.sk))
    shape = (args.batch, args.heads, args.sq // 64, args.sk // 64)
    indices = torch.rand(shape, device="cuda").topk(args.topk, sorted=False).indices.int().contiguous()
    coords, ref = _sample(q, k, v, indices)
    flops = 4 * 128 * args.batch * args.heads * args.sq * args.topk * 64

    def quantize():
        return _quantize_sage_bhsd(q, k, v)

    quant_graph, quantized = _capture(quantize, args.warmup)
    quant_ms = _measure({"quant": quant_graph}, args.repeats)["quant"]
    result = {"quantization_ms": statistics.median(quant_ms), "quantization_samples_ms": quant_ms, "q_tiles": args.batch * args.heads * (args.sq // 64)}

    def run(split, with_quantization):
        if split == "auto":
            if with_quantization:
                return ops.block_sparse_attention_fp8_forward(q, k, v, indices, sparse_block_size=64)["o_tensor"]
            return _interface._bsa_fp8_blk64_fwd_quantized(*quantized, indices, args.topk)
        # The public FP8 blk64 entry selects splits internally. Use its underlying launcher for the fixed-count controls.
        q8, k8, v8, qs, ks, vs = quantize() if with_quantization else quantized
        return _interface.bsa_attn_fwd_blk64_cutedsl(
            q8, k8, v8, indices, None, block_sparse_num=args.topk, use_clc=False, kv_splits=split, q_scale=qs, k_scale=ks, v_scale=vs
        )[0]

    for mode in ("attention_only", "with_quantization"):
        graphs, outputs, records = {}, {}, {}
        try:
            for split in ["auto", *args.splits]:
                # Observe the count after the allocator's workspace fallback, only while constructing the graph.
                counts = []
                resolve = _interface._resolve_blk64_split_workspace

                def observe(*a, **kw):
                    count = resolve(*a, **kw)
                    counts.append(count)
                    return count

                with patch.object(_interface, "_resolve_blk64_split_workspace", observe):
                    graphs[split], outputs[split] = _capture(lambda: run(split, mode == "with_quantization"), args.warmup)
                out = outputs[split]
                sample = torch.stack([out[b, h, r].float() for b, h, r in coords])
                rel = ((sample - ref).norm() / ref.norm().clamp_min(1e-8)).item()
                if not torch.isfinite(out).all() or not rel < 0.1:
                    raise AssertionError(f"{mode} split={split} failed FP32 spot check: relative L2 {rel}")
                records[str(split)] = {"actual_splits": counts[-1], "sample_relative_l2": rel}
            for split, samples in _measure(graphs, args.repeats).items():
                ms = statistics.median(samples)
                records[str(split)].update(median_ms=ms, effective_tflops=flops / (ms * 1e9), samples_ms=samples)
            result[mode] = records
        finally:
            for graph in graphs.values():
                graph.reset()
    return result


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--sq", type=int, default=1024)
    parser.add_argument("--sk", type=int, default=16384)
    parser.add_argument("--topk", type=int, default=128, help="Number of selected 64-token KV blocks per Q block")
    parser.add_argument("--splits", type=int, nargs="*", default=[1, 4, 16], help="Fixed split counts to compare with auto")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=31)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.batch, args.heads, args.sq, args.sk, args.topk, args.warmup, args.repeats) <= 0:
        parser.error("shapes, topk and iteration counts must be positive")
    if args.sq % 64 or args.sk % 64 or args.topk > args.sk // 64:
        parser.error("sq and sk must be multiples of 64 and topk must not exceed sk / 64")
    if len(set(args.splits)) != len(args.splits) or any(not 1 <= s <= 256 for s in args.splits):
        parser.error("splits must be distinct integers in [1, 256]")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        raise RuntimeError("This benchmark requires SM100 or SM103")
    report = dict(
        gpu=torch.cuda.get_device_name(), cc=torch.cuda.get_device_capability(), torch=str(torch.__version__), cutlass=str(_interface.cutlass.__version__)
    )
    report["parameters"] = {k: v for k, v in vars(args).items() if k != "output"}
    with torch.cuda.stream(torch.cuda.Stream()):
        report.update(_case(args))
    print(json.dumps(report), flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
