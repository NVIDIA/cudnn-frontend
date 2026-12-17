# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

r"""Benchmark the FROST weight-gradient kernel against native cuDNN with nsys.

The shape is ``N,C,D,H,W,K,T,R,S``: the image ``X`` and the output gradient
``dY`` are the operands, ``dW`` is the ``K,C,T,R,S`` filter gradient. Inputs and
``dY`` use compact channels-last storage while retaining cuDNN's logical
NCDHW/KCTRS shapes, and the reduction is ``L = N*Z*P*Q`` over the output pixels.

Requires an SM100 or SM103 GPU and Nsight Systems on ``PATH``. Nothing else about
the machine is assumed: shape, padding, stride, dilation and dtype all come from
the command line, and no peak rate or clock frequency is built in.

Methodology:

* ``--warmup`` warmup iterations (default 10), then ``--iters`` measured
  iterations (default 100) with automatic tensor-buffer rotation, so every
  measured launch reads a buffer that is cold in L2.
* Nsight Systems measures GPU kernel time over a ``cudaProfilerStart`` range:
  graph construction, JIT compilation, allocation and warmup are excluded, and
  the reported figure is the summed kernel time divided by the iterations.
* The cuDNN baseline is the first supported native plan from heuristic mode A.
* Speedup is cuDNN time divided by FROST time.
* FLOPs are ``2 * (N * Z * P * Q) * K * (C * T * R * S)``; achieved TFLOPS is
  FLOPs over the measured kernel time, so no peak rate is assumed.

``--shape`` is required and may be repeated to measure several shapes under the
same padding, stride and dilation. The weight-gradient template serves FP16 and
BF16 operands only: there is no NVFP4/block-scaled weight gradient.

FROST is measured through the public engine selection (``create_execution_plan``
with the weight-gradient engine id and ``TILE_M``/``TILE_N``/``TILEK``/
``CTA_GROUP``/``STAGES`` knobs), not through the heuristic ranking: the
weight-gradient heuristics deliberately place the FROST plan behind the backend
plan, so a fixed-configuration comparison has to pin it. Both engines are
prepared and launched through the same graph contract, exactly as a caller would.

The result is a table on stdout: one section per tile configuration with the
split-K slice count, FROST and cuDNN kernel time, achieved TFLOPS, speedup and
the SM clock sampled while that measurement ran (from nvidia-smi, reported as
``-`` when that is unavailable). No JSON, CSV or Markdown artifact is written
and no run directory is created; nsys reports are temporary unless ``-o PREFIX``
retains them.

Examples:

    # one shape, one fixed tile, BF16
    python benchmark/conv/frost/benchmark_conv_wgrad.py \
        --shape 1,1024,1,44,80,1024,3,3,3 --pre-padding 2,1,1 --post-padding 0,1,1

    # the same shape, correctness-checked before timing
    python benchmark/conv/frost/benchmark_conv_wgrad.py \
        --shape 1,1024,1,44,80,1024,3,3,3 --pre-padding 2,1,1 --post-padding 0,1,1 \
        --check-correctness

    # a small tile sweep over two shapes
    python benchmark/conv/frost/benchmark_conv_wgrad.py \
        --shape 1,1024,2,88,160,1024,3,3,3 --shape 1,1024,1,88,160,1024,3,3,3 \
        --pre-padding 2,1,1 --post-padding 0,1,1 \
        --configs CONFIG_sm100_128x256x256_128x256x32_cluster2x1_2ctamma,CONFIG_sm100_128x128x128_128x128x32_cluster1x1_1ctamma
"""

from __future__ import annotations

import os
import sys
import time

# FROST convolution is opt-in while it is experimental. Respect an explicit
# user choice, but make the benchmark work without a separate environment knob.
os.environ.setdefault("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")

import cudnn
import torch

from cudnn.conv.frost.tile_config import ConvTileConfig, by_name
from cudnn.engines.engine_ids import FROST_CONV_WGRAD_ID_BASE

from benchmark_utils import (
    ClockSampler,
    GRAD_DTYPES,
    GradCase,
    build_cudnn_plan,
    build_grad_cases,
    channels_last_stride,
    clock_status,
    frost_conv_unsupported_reason,
    frost_output_dtype,
    make_grad_parser,
    parse_tile_configs,
    print_grad_banner,
    print_grad_table,
    print_kernel_breakdown,
    profile,
    resolve_nbuf,
    run_grad_worker,
    tflops,
    validate_args,
)

_DEFAULT_CONFIG = "CONFIG_sm100_128x256x256_128x256x32_cluster2x1_2ctamma"


def _wgrad_flops(shape, spatial) -> int:
    return 2 * shape.n * shape.k * spatial[0] * spatial[1] * spatial[2] * shape.c * shape.t * shape.r * shape.s


def _make_data(case: GradCase, torch_dtype) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    shape, (z, p, q) = case.shape, case.spatial
    image = torch.empty((shape.n, shape.c, shape.d, shape.h, shape.w), dtype=torch_dtype, device="cuda", memory_format=torch.channels_last_3d)
    loss = torch.empty((shape.n, shape.k, z, p, q), dtype=torch_dtype, device="cuda", memory_format=torch.channels_last_3d)
    weight = torch.empty((shape.k, shape.c, shape.t, shape.r, shape.s), dtype=torch_dtype, device="cuda", memory_format=torch.channels_last_3d)
    return image, loss, weight


def _declaration(case: GradCase, fe_dtype, args):
    """Declare X + dY -> dW on the graph API: the one contract both engines serve."""
    shape = case.shape
    xshape = (shape.n, shape.c, shape.d, shape.h, shape.w)
    yshape = (shape.n, shape.k, *case.spatial)
    wshape = (shape.k, shape.c, shape.t, shape.r, shape.s)
    graph = cudnn.pygraph(
        io_data_type=fe_dtype,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
    )
    x = graph.tensor(dim=xshape, stride=channels_last_stride(xshape), data_type=fe_dtype)
    dy = graph.tensor(dim=yshape, stride=channels_last_stride(yshape), data_type=fe_dtype)
    dw = graph.conv_wgrad(
        x,
        dy,
        pre_padding=args.pre_padding,
        post_padding=args.post_padding,
        stride=args.stride,
        dilation=args.dilation,
    )
    dw.set_output(True).set_data_type(fe_dtype).set_dim(wshape).set_stride(channels_last_stride(wshape))
    return graph, (x, dy, dw)


def _knobs(config: ConvTileConfig, split_k: int) -> dict:
    k = cudnn.knob_type
    return {
        k.TILE_M: config.cta_tile_m,
        k.TILE_N: config.cta_tile_n,
        k.TILEK: config.cta_tile_k_bytes,
        k.CTA_GROUP: config.cta_group,
        k.STAGES: 6,
        k.SPLIT_K_SLC: split_k,
    }


def _resolve_split_k(config: ConvTileConfig, case: GradCase, fe_dtype, args) -> int:
    if args.split_k is not None:
        return args.split_k
    from cudnn.conv.frost.wgrad_heuristics import _min_split_k

    length = case.shape.n * case.spatial[0] * case.spatial[1] * case.spatial[2]
    tile_k = config.cta_tile_k(frost_output_dtype(args.dtype).width)
    return _min_split_k(length, fe_dtype, tile_k)


def _build_frost(config_name: str, case: GradCase, fe_dtype, args):
    """Pin the weight-gradient engine to one tile configuration of the catalog."""
    graph, (x, dy, dw) = _declaration(case, fe_dtype, args)
    graph.validate()
    graph.build_operation_graph()
    config = by_name(config_name)
    split_k = _resolve_split_k(config, case, fe_dtype, args)
    graph.create_execution_plan(FROST_CONV_WGRAD_ID_BASE, _knobs(config, split_k))
    graph.select_plan(len(graph.plans) - 1)
    graph.check_support()
    graph.build_plans()
    workspace = torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")

    def execute(data):
        image, loss, weight = data
        graph.execute({x: image, dy: loss, dw: weight}, workspace)

    return graph.get_plan_name_at_index(len(graph.plans) - 1), execute


def _build_cudnn(case: GradCase, fe_dtype, args):
    """The baseline: first supported native plan from heuristic mode A."""
    graph, (x, dy, dw) = _declaration(case, fe_dtype, args)
    workspace, name = build_cudnn_plan(graph)

    def execute(data):
        image, loss, weight = data
        graph.execute({x: image, dy: loss, dw: weight}, workspace)

    return name, execute


def _check_correctness(args, case: GradCase, data, torch_dtype, fe_dtype) -> None:
    """Compare FROST against the native cuDNN backend outside the capture range."""
    image, loss, weight = data
    generator = torch.Generator(device="cuda").manual_seed(0)
    image.normal_(generator=generator)
    # Keep the filter-gradient scale near one as the reduction grows.
    reduction = case.shape.c * case.shape.t * case.shape.r * case.shape.s
    loss.normal_(std=reduction**-0.5, generator=generator)
    reference = torch.full_like(weight, float("nan"))
    _, cudnn_execute = _build_cudnn(case, fe_dtype, args)
    cudnn_execute((image, loss, reference))
    # Detect missing stores as well as incorrect values.
    weight.fill_(float("nan"))
    _, frost_execute = _build_frost(args._tile_config, case, fe_dtype, args)
    frost_execute((image, loss, weight))
    torch.cuda.synchronize()
    split_k = _resolve_split_k(by_name(args._tile_config), case, fe_dtype, args)
    tolerance = 2 * torch.finfo(torch_dtype).eps
    try:
        torch.testing.assert_close(weight, reference, rtol=tolerance, atol=tolerance)
    except AssertionError as exc:
        print(str(exc), file=sys.stderr, flush=True)
        raise RuntimeError(f"correctness FAILED: {args._tile_config} (split_k={split_k}) vs cuDNN backend (rtol=atol={tolerance})") from exc
    print(f"[correctness] {args._tile_config} (split_k={split_k}): PASS vs cuDNN backend (rtol=atol={tolerance})", flush=True)


def _parser():
    parser = make_grad_parser(__doc__, _DEFAULT_CONFIG)
    parser.add_argument(
        "--split-k",
        type=int,
        default=None,
        help="SPLIT_K_SLC knob value (default: 1, or minimum needed when L >= 131072 for bf16 / 65536 for fp16)",
    )
    return parser


def main() -> int:
    args = _parser().parse_args()
    if not torch.cuda.is_available():
        print("No CUDA device is available.", file=sys.stderr)
        return 1
    reason = frost_conv_unsupported_reason()
    if reason is not None:
        print(reason, file=sys.stderr)
        return 1
    try:
        cases = build_grad_cases(args, flops_fn=_wgrad_flops)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    validate_args(args)
    if args.require_clock and args.expect_clock_mhz is None:
        raise SystemExit("--require-clock needs --expect-clock-mhz")

    if args._nsys_worker:
        case = cases[0]
        nbuf = resolve_nbuf(args.rotate_buffers, case.per_set_bytes)
        return run_grad_worker(
            args,
            case,
            nbuf,
            make_data=_make_data,
            build_frost=_build_frost,
            build_cudnn=_build_cudnn,
            check_correctness=_check_correctness,
        )

    configs = parse_tile_configs(args.configs)
    from cudnn.conv.frost.templates.sm100_conv_wgrad import check_config

    out_dtype = frost_output_dtype(args.dtype)
    for name in configs:
        try:
            check_config(by_name(name), out_dtype)
        except ValueError as exc:
            raise SystemExit(f"{name}: {exc}") from exc

    clocks = clock_status(args)
    sampler = ClockSampler()
    if not print_grad_banner("conv wgrad NCDHW -> KCTRS", clocks, sampler, args, cases, configs):
        return 1

    cudnn_results: dict = {}
    per_config: dict = {name: {} for name in configs}
    nsys_base = None if args.output is None else os.path.abspath(os.path.expanduser(args.output))
    status = 0
    sampler.start()

    try:
        for case in cases:
            shape = case.shape
            nbuf = resolve_nbuf(args.rotate_buffers, case.per_set_bytes)
            print(
                f"\n--- {case.name}: NCDHW={shape.n}x{shape.c}x{shape.d}x{shape.h}x{shape.w} "
                f"KCTRS={shape.k}x{shape.c}x{shape.t}x{shape.r}x{shape.s} "
                f"-> ZPQ={case.spatial[0]}x{case.spatial[1]}x{case.spatial[2]} "
                f"L={case.shape.n * case.spatial[0] * case.spatial[1] * case.spatial[2]} "
                f"[{case.flops / 1e9:.1f} GFLOP, {nbuf} buffer set(s)]",
                flush=True,
            )
            args.output = None if nsys_base is None else os.path.join(nsys_base, case.name)
            started = time.monotonic()
            try:
                stats = profile(__file__, "cudnn", args, shape, nbuf, extra_inner=["--dtype", args.dtype])
                kernel_ms = sum(item.total_ms for item in stats) / args.iters
                cudnn_results[case.name] = {
                    "plan": next((item.name for item in stats if item.instances), None),
                    "kernel_ms": kernel_ms,
                    "tflops": tflops(case.flops, kernel_ms),
                    "clock": sampler.window(started, time.monotonic()),
                }
                if args.verbose:
                    print_kernel_breakdown("cuDNN", stats, args.iters)
            except RuntimeError as exc:
                if args.verbose:
                    print(str(exc), file=sys.stderr, flush=True)
                print(f"  [native cuDNN baseline unavailable: {str(exc).splitlines()[-1][:160]}]")

            _, fe_dtype = GRAD_DTYPES[args.dtype]
            for index, config_name in enumerate(configs, start=1):
                split_k = _resolve_split_k(by_name(config_name), case, fe_dtype, args)
                print(f"  [{index:02d}/{len(configs):02d}] profiling {config_name} (split_k={split_k})", flush=True)
                started = time.monotonic()
                try:
                    extra_inner = ["--dtype", args.dtype]
                    if args.split_k is not None:
                        extra_inner.extend(["--split-k", str(args.split_k)])
                    stats = profile(__file__, "frost", args, shape, nbuf, tile_config=config_name, extra_inner=extra_inner)
                    kernel_ms = sum(item.total_ms for item in stats) / args.iters
                    per_config[config_name][case.name] = {
                        "split_k": split_k,
                        "kernel_ms": kernel_ms,
                        "tflops": tflops(case.flops, kernel_ms),
                        "clock": sampler.window(started, time.monotonic()),
                    }
                    if args.verbose:
                        print_kernel_breakdown(config_name, stats, args.iters)
                except RuntimeError as exc:
                    if args.verbose:
                        print(str(exc), file=sys.stderr, flush=True)
                    print(f"  [failed: {str(exc).splitlines()[-1][:160]}]", flush=True)
                    status = 1

            if case is cases[0] and case.name not in cudnn_results and not any(case.name in per_config[name] for name in configs):
                print(
                    "  [aborting after the first shape: every engine failed, so the environment (Nsight Systems, the GPU, or the "
                    "requested clock lock) is the problem rather than the kernel; see the messages above]",
                    file=sys.stderr,
                )
                return 1
    finally:
        sampler.stop()

    print_grad_table(cases, configs, cudnn_results, per_config, extra_column=("split_k", "split_k"))
    return status


if __name__ == "__main__":
    sys.exit(main())
