# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

r"""Benchmark the FROST unit-stride data-gradient kernel against native cuDNN with nsys.

The shape is ``N,C,D,H,W,K,T,R,S``: the output gradient ``dY`` and the filter
``W`` are the operands, ``dX`` is the ``N,C,D,H,W`` data gradient. Operands and
``dX`` use compact channels-last storage while retaining cuDNN's logical
NCDHW/KCTRS shapes, and the reduction is ``K * T * R * S`` over the filter and
output channels.

Requires an SM100 or SM103 GPU and Nsight Systems on ``PATH``. Nothing else about
the machine is assumed: shape, padding, stride, dilation and dtype all come from
the command line, and no peak rate or clock frequency is built in.

Examples:

    # one shape, one fixed tile, BF16
    python benchmark/conv/frost/benchmark_conv_dgrad.py \
        --shape 1,1024,1,44,80,1024,3,3,3 --pre-padding 2,1,1 --post-padding 0,1,1

    # the same shape, correctness-checked before timing
    python benchmark/conv/frost/benchmark_conv_dgrad.py \
        --shape 1,1024,1,44,80,1024,3,3,3 --pre-padding 2,1,1 --post-padding 0,1,1 \
        --check-correctness

    # a small tile sweep over two shapes
    python benchmark/conv/frost/benchmark_conv_dgrad.py \
        --shape 1,1024,2,88,160,1024,3,3,3 --shape 1,1024,1,88,160,1024,3,3,3 \
        --pre-padding 2,1,1 --post-padding 0,1,1 \
        --configs CONFIG_sm100_128x256x128_128x256x32_cluster2x1_2ctamma,CONFIG_sm100_128x128x128_128x128x32_cluster1x1_1ctamma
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
from cudnn.engines.engine_ids import FROST_CONV_DGRAD_ID_BASE

from benchmark_utils import (
    ClockSampler,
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

_DEFAULT_CONFIG = "CONFIG_sm100_128x256x128_128x256x32_cluster2x1_2ctamma"


def _dgrad_flops(shape, _spatial) -> int:
    return 2 * shape.n * shape.c * shape.d * shape.h * shape.w * shape.k * shape.t * shape.r * shape.s


def _make_data(case: GradCase, torch_dtype) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    shape, (z, p, q) = case.shape, case.spatial
    loss = torch.empty((shape.n, shape.k, z, p, q), dtype=torch_dtype, device="cuda", memory_format=torch.channels_last_3d)
    weight = torch.empty((shape.k, shape.c, shape.t, shape.r, shape.s), dtype=torch_dtype, device="cuda", memory_format=torch.channels_last_3d)
    dx = torch.empty((shape.n, shape.c, shape.d, shape.h, shape.w), dtype=torch_dtype, device="cuda", memory_format=torch.channels_last_3d)
    return loss, weight, dx


def _declaration(case: GradCase, fe_dtype, args):
    """Declare dY + W -> dX on the graph API: the one contract both engines serve."""
    shape = case.shape
    xshape = (shape.n, shape.c, shape.d, shape.h, shape.w)
    yshape = (shape.n, shape.k, *case.spatial)
    wshape = (shape.k, shape.c, shape.t, shape.r, shape.s)
    graph = cudnn.pygraph(
        io_data_type=fe_dtype,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
    )
    dy = graph.tensor(dim=yshape, stride=channels_last_stride(yshape), data_type=fe_dtype)
    w = graph.tensor(dim=wshape, stride=channels_last_stride(wshape), data_type=fe_dtype)
    dx = graph.conv_dgrad(
        dy,
        w,
        pre_padding=args.pre_padding,
        post_padding=args.post_padding,
        stride=args.stride,
        dilation=args.dilation,
    )
    dx.set_output(True).set_data_type(fe_dtype).set_dim(xshape).set_stride(channels_last_stride(xshape))
    return graph, (dy, w, dx)


def _knobs(config: ConvTileConfig) -> dict:
    k = cudnn.knob_type
    return {
        k.TILE_M: config.cta_tile_m,
        k.TILE_N: config.cta_tile_n,
        k.TILEK: config.cta_tile_k_bytes,
        k.CTA_GROUP: config.cta_group,
        k.STAGES: 6,
    }


def _build_frost(config_name: str, case: GradCase, fe_dtype, args):
    """Pin the data-gradient engine to one tile configuration of the catalog."""
    graph, (dy, w, dx) = _declaration(case, fe_dtype, args)
    graph.validate()
    graph.build_operation_graph()
    graph.create_execution_plan(FROST_CONV_DGRAD_ID_BASE, _knobs(by_name(config_name)))
    graph.select_plan(len(graph.plans) - 1)
    graph.check_support()
    graph.build_plans()
    workspace = torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")

    def execute(data):
        loss, weight, grad_input = data
        graph.execute({dy: loss, w: weight, dx: grad_input}, workspace)

    return graph.get_plan_name_at_index(len(graph.plans) - 1), execute


def _build_cudnn(case: GradCase, fe_dtype, args):
    """The baseline: first supported native plan from heuristic mode A."""
    graph, (dy, w, dx) = _declaration(case, fe_dtype, args)
    workspace, name = build_cudnn_plan(graph)

    def execute(data):
        loss, weight, grad_input = data
        graph.execute({dy: loss, w: weight, dx: grad_input}, workspace)

    return name, execute


def _check_correctness(args, case: GradCase, data, torch_dtype, fe_dtype) -> None:
    """Compare FROST against the native cuDNN backend outside the capture range."""
    loss, weight, dx = data
    generator = torch.Generator(device="cuda").manual_seed(0)
    weight.normal_(generator=generator)
    reduction = case.shape.k * case.shape.t * case.shape.r * case.shape.s
    loss.normal_(std=reduction**-0.5, generator=generator)
    reference = torch.full_like(dx, float("nan"))
    _, cudnn_execute = _build_cudnn(case, fe_dtype, args)
    cudnn_execute((loss, weight, reference))
    dx.fill_(float("nan"))
    _, frost_execute = _build_frost(args._tile_config, case, fe_dtype, args)
    frost_execute((loss, weight, dx))
    torch.cuda.synchronize()
    tolerance = 2 * torch.finfo(torch_dtype).eps
    try:
        torch.testing.assert_close(dx, reference, rtol=tolerance, atol=tolerance)
    except AssertionError as exc:
        print(str(exc), file=sys.stderr, flush=True)
        raise RuntimeError(f"correctness FAILED: {args._tile_config} vs cuDNN backend (rtol=atol={tolerance})") from exc
    print(f"[correctness] {args._tile_config}: PASS vs cuDNN backend (rtol=atol={tolerance})", flush=True)


def main() -> int:
    args = make_grad_parser(__doc__, _DEFAULT_CONFIG).parse_args()
    if not torch.cuda.is_available():
        print("No CUDA device is available.", file=sys.stderr)
        return 1
    reason = frost_conv_unsupported_reason()
    if reason is not None:
        print(reason, file=sys.stderr)
        return 1
    try:
        cases = build_grad_cases(args, flops_fn=_dgrad_flops)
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
    from cudnn.conv.frost.templates.sm100_conv_dgrad import check_config

    out_dtype = frost_output_dtype(args.dtype)
    for name in configs:
        try:
            check_config(by_name(name), out_dtype)
        except ValueError as exc:
            raise SystemExit(f"{name}: {exc}") from exc

    clocks = clock_status(args)
    sampler = ClockSampler()
    if not print_grad_banner("conv dgrad NKZPQ + KCTRS -> NCDHW", clocks, sampler, args, cases, configs):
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
                f"<- ZPQ={case.spatial[0]}x{case.spatial[1]}x{case.spatial[2]} "
                f"M={shape.n * shape.d * shape.h * shape.w} "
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

            for index, config_name in enumerate(configs, start=1):
                print(f"  [{index:02d}/{len(configs):02d}] profiling {config_name}", flush=True)
                started = time.monotonic()
                try:
                    stats = profile(__file__, "frost", args, shape, nbuf, tile_config=config_name, extra_inner=["--dtype", args.dtype])
                    kernel_ms = sum(item.total_ms for item in stats) / args.iters
                    per_config[config_name][case.name] = {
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

    print_grad_table(cases, configs, cudnn_results, per_config)
    return status


if __name__ == "__main__":
    sys.exit(main())
