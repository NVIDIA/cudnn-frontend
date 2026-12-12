# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Benchmark the persistent H32/D128 MXFP8 scorer against cuDNN FE and DeepGEMM.

Input quantization and scale packing happen before timing.  All three scorers
consume the same E4M3 Q/K values and per-head weight values.  The cuDNN FE path
uses its native packed E8M0 scale layout and BF16 weight ABI; the persistent and
DeepGEMM paths consume raw packed-int32 E8M0 scales and the exact FP32 expansion
of those BF16 weights.

DeepGEMM is an optional comparison dependency and is not required by cuDNN FE.
"""

from __future__ import annotations

import argparse
import statistics

import cuda.bindings.driver as cuda
import torch

from cudnn import deepseek_sparse_attention as dsa
from cudnn.deepseek_sparse_attention.score_recompute._interface_sm100 import _dense_indexer_score_persistent_mxfp8
from cudnn.deepseek_sparse_attention.utils.sm100.mxfp8_scale_utils import pack_k_scale_bshd, pack_q_scale_bshd


def _time_ms(fn, *, warmup: int, repeats: int) -> tuple[float, list[float]]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    samples = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return statistics.median(samples), samples


def _make_scale(shape: tuple[int, ...], generator: torch.Generator) -> torch.Tensor:
    exponents = torch.randint(-2, 3, shape, device="cuda", dtype=torch.int32, generator=generator)
    return torch.ldexp(torch.ones(shape, device="cuda", dtype=torch.float32), exponents).to(torch.float8_e8m0fnu)


def _quantize_mxfp8(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    expanded = scale.float().repeat_interleave(32, dim=-1)[..., : x.shape[-1]]
    return (x.float() / expanded).to(torch.float8_e4m3fn)


def _raw_packed_scale(scale: torch.Tensor, *shape: int) -> torch.Tensor:
    return scale.contiguous().view(torch.uint8).view(torch.int32).reshape(*shape)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=1024)
    parser.add_argument("--blocks", type=int, default=10240)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--profile-backend", choices=("persistent", "cudnn", "deepgemm"))
    parser.add_argument("--reverse-order", action="store_true", help="time the three backends in reverse order")
    parser.add_argument("--skip-cudnn", action="store_true", help="omit the current cuDNN FE scorer comparison")
    args = parser.parse_args()

    if args.rows % 4:
        raise ValueError("rows must be divisible by 4")
    if args.blocks % 256:
        raise ValueError("blocks must be divisible by 256")
    if torch.cuda.get_device_capability() != (10, 0):
        raise RuntimeError("the persistent scorer currently targets SM100")

    try:
        import deep_gemm
    except ImportError as exc:
        raise RuntimeError("this three-way comparison requires an optional DeepGEMM installation") from exc

    torch.manual_seed(29)
    generator = torch.Generator(device="cuda")
    generator.manual_seed(29)
    heads = 32
    dim = 128
    sf_groups = dim // 32
    ratio = 4

    q_ref = torch.randn((args.rows, heads, dim), device="cuda", dtype=torch.float32) * 0.25
    k_ref = torch.randn((args.blocks, dim), device="cuda", dtype=torch.float32) * 0.25
    q_scale_logical = _make_scale((args.rows, heads, sf_groups), generator)
    k_scale_logical = _make_scale((args.blocks, sf_groups), generator)
    q = _quantize_mxfp8(q_ref, q_scale_logical)
    k = _quantize_mxfp8(k_ref, k_scale_logical)
    q_scale_raw = _raw_packed_scale(q_scale_logical, args.rows, heads)
    k_scale_raw = _raw_packed_scale(k_scale_logical, args.blocks)

    weights_bf16 = torch.randn((args.rows, heads), device="cuda", dtype=torch.bfloat16)
    weights_fp32 = weights_bf16.float()
    persistent_out = torch.empty((args.rows, args.blocks), device="cuda", dtype=torch.float32)
    cudnn_out = None if args.skip_cudnn else torch.empty((1, args.rows, args.blocks), device="cuda", dtype=torch.float32)
    starts = torch.zeros((args.rows,), device="cuda", dtype=torch.int32)
    ends = torch.full((args.rows,), args.blocks, device="cuda", dtype=torch.int32)
    q_causal_offsets = torch.tensor([args.blocks * ratio - 1], device="cuda", dtype=torch.int32)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    q_bshd = q.unsqueeze(0)
    k_bshd = k.view(1, args.blocks, 1, dim)
    weights_bshd = weights_bf16.unsqueeze(0)
    if not args.skip_cudnn:
        q_scale_cudnn = pack_q_scale_bshd(q_scale_logical.unsqueeze(0), qhead_per_kv_head=heads, stream=stream)
        k_scale_cudnn = pack_k_scale_bshd(k_scale_logical.view(1, args.blocks, 1, sf_groups), stream=stream)

    def run_persistent():
        return _dense_indexer_score_persistent_mxfp8(
            q,
            k,
            weights_fp32,
            q_scale_raw,
            k_scale_raw,
            out=persistent_out,
            current_stream=stream,
        )

    def run_cudnn():
        if args.skip_cudnn:
            raise RuntimeError("cuDNN FE comparison was disabled with --skip-cudnn")
        return dsa.indexer_forward_wrapper(
            q_bshd,
            k_bshd,
            weights_bshd,
            ratio=ratio,
            qhead_per_kv_head=heads,
            out=cudnn_out,
            stream=stream,
            q_causal_offsets=q_causal_offsets,
            precision="mxfp8",
            q_scale=q_scale_cudnn,
            k_scale=k_scale_cudnn,
            sf_vec_size=32,
        )["scores"]

    def run_deepgemm():
        return deep_gemm.fp8_fp4_mqa_logits(
            (q, q_scale_raw),
            (k, k_scale_raw),
            weights_fp32,
            starts,
            ends,
            clean_logits=False,
            logits_dtype=torch.float32,
        )

    actual = run_persistent().clone()
    cudnn_scores = None if args.skip_cudnn else run_cudnn().view(args.rows, args.blocks).clone()
    expected = run_deepgemm()
    torch.cuda.synchronize()
    print(f"capability={torch.cuda.get_device_capability(q.device)} sms={torch.cuda.get_device_properties(q.device).multi_processor_count}")
    print(f"shape=rows:{args.rows} heads:{heads} dim:{dim} blocks:{args.blocks}")
    print(f"persistent_vs_deepgemm_bitwise_equal={torch.equal(actual, expected)}")
    print(f"persistent_vs_deepgemm_max_abs_error={(actual - expected).abs().max().item():.9g}")
    if cudnn_scores is not None:
        print(f"persistent_vs_cudnn_max_abs_error={(actual - cudnn_scores).abs().max().item():.9g}")

    functions = {
        "persistent": run_persistent,
        "deepgemm": run_deepgemm,
    }
    if not args.skip_cudnn:
        functions["cudnn"] = run_cudnn
    if args.profile_backend not in functions and args.profile_backend is not None:
        raise ValueError(f"profile backend {args.profile_backend!r} is disabled")
    if args.profile_backend is not None:
        profile_fn = functions[args.profile_backend]
        for _ in range(args.warmup):
            profile_fn()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        profile_fn()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        return

    names = list(functions)
    if args.reverse_order:
        names.reverse()
    timings = {}
    for name in names:
        median, samples = _time_ms(functions[name], warmup=args.warmup, repeats=args.repeats)
        timings[name] = median
        print(f"{name}_ms={median:.6f} min={min(samples):.6f} max={max(samples):.6f}")
    if "cudnn" in timings:
        print(f"persistent_over_cudnn={timings['persistent'] / timings['cudnn']:.4f}x")
    print(f"persistent_over_deepgemm={timings['persistent'] / timings['deepgemm']:.4f}x")


if __name__ == "__main__":
    main()
