# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sweep FROST convolution tile configs against native cuDNN with nsys.

The shape is ``N,C,D,H,W,K,T,R,S``. Inputs, filters, and outputs use compact
channels-last storage while retaining cuDNN's logical NCDHW/KCTRS shapes.
Only kernel execution is captured: graph construction, JIT compilation,
workspace allocation, correctness checks, and warmup happen before
``cudaProfilerStart``. Pass ``--check-correctness`` to check each FROST config
against the native cuDNN backend on seeded random inputs with BF16
rtol=atol=0.015625; a mismatch marks that config as failed and excludes it
from the timing results. Correctness checks are disabled by default.
By default every dense-compatible entry in ``cudnn.conv.frost.CATALOG`` is
measured. Use ``--configs default`` for only the heuristic choice for this
shape, or pass comma-separated config names/globs to select a subset. Pass
``-o PREFIX`` to retain the cuDNN and per-config FROST reports; otherwise
reports are temporary.
The dense convolution template uses dynamic geometry.

Example:

    python benchmark/conv/frost/benchmark_conv.py \
        --shape 1,64,6,10,10,256,3,3,3

    python benchmark/conv/frost/benchmark_conv.py \
        --shape 1,64,6,10,10,256,3,3,3 \
        --configs 'CONFIG_sm100_128x*'
"""

from __future__ import annotations

import os
import sys

# FROST convolution is opt-in while it is experimental. Respect an explicit
# user choice, but make the benchmark work without a separate environment knob.
os.environ.setdefault("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")

import cudnn
import cudnn.conv.frost  # noqa: F401 -- make the optional implementation available
import torch

from cudnn.conv.frost.tile_config import CATALOG, _get_config, by_name

from benchmark_utils import (
    frost_conv_unsupported_reason,
    ConvShape,
    build_cudnn_plan,
    make_parser,
    output_spatial as _output_spatial,
    resolve_nbuf as _resolve_nbuf,
    run_sweep,
    select_tile_configs as _select_tile_configs,
    validate_args,
)


def _make_data(shape: ConvShape, output_spatial: tuple[int, int, int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    z, p, q = output_spatial
    image = torch.empty(
        (shape.n, shape.c, shape.d, shape.h, shape.w),
        dtype=torch.bfloat16,
        device="cuda",
        memory_format=torch.channels_last_3d,
    )
    weight = torch.empty(
        (shape.k, shape.c, shape.t, shape.r, shape.s),
        dtype=torch.bfloat16,
        device="cuda",
        memory_format=torch.channels_last_3d,
    )
    output = torch.empty(
        (shape.n, shape.k, z, p, q),
        dtype=torch.bfloat16,
        device="cuda",
        memory_format=torch.channels_last_3d,
    )
    return image, weight, output


def _per_set_bytes(shape: ConvShape, output_spatial: tuple[int, int, int]) -> int:
    z, p, q = output_spatial
    elements = shape.n * shape.c * shape.d * shape.h * shape.w + shape.k * shape.c * shape.t * shape.r * shape.s + shape.n * shape.k * z * p * q
    return 2 * elements  # BF16


def _build_cudnn_graph(
    data: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    pre_padding: tuple[int, int, int],
    post_padding: tuple[int, int, int],
    stride: tuple[int, int, int],
    dilation: tuple[int, int, int],
):
    image_gpu, weight_gpu, _output_gpu = data
    graph = cudnn.pygraph(io_data_type=cudnn.data_type.BFLOAT16, compute_data_type=cudnn.data_type.FLOAT)
    image = graph.tensor_like(image_gpu)
    weight = graph.tensor_like(weight_gpu)
    output = graph.conv_fprop(
        image,
        weight,
        name="conv",
        pre_padding=pre_padding,
        post_padding=post_padding,
        stride=stride,
        dilation=dilation,
    )
    output.set_output(True)
    workspace, name = build_cudnn_plan(graph)
    return graph, (image, weight, output), workspace, name


def _build_frost_kernel(
    tile_config_name: str,
    shape: ConvShape,
    pre_padding: tuple[int, int, int],
    post_padding: tuple[int, int, int],
    stride: tuple[int, int, int],
    dilation: tuple[int, int, int],
):
    """Compile one explicitly selected convolution tile configuration."""
    from cudnn.conv.frost.templates.sm100_conv_fprop import compile

    compiled = compile(
        ncdhw=(shape.n, shape.c, shape.d, shape.h, shape.w),
        ktrs=(shape.k, shape.t, shape.r, shape.s),
        upper_padding_dhw=post_padding,
        lower_padding_dhw=pre_padding,
        stride_dhw=stride,
        dilation_dhw=dilation,
        tile_config=by_name(tile_config_name),
    )
    import cutlass

    conv_params = tuple(tuple(cutlass.Int32(value) for value in values) for values in (post_padding, pre_padding, stride, dilation))
    workspace_bytes = int(getattr(compiled, "workspace_bytes", 0))
    flags = torch.empty((workspace_bytes // 4,), dtype=torch.int32, device="cuda") if workspace_bytes else None

    def run(a, b, c, stream):
        if flags is not None:
            return compiled(a, b, c, stream, *conv_params, flags)
        return compiled(a, b, c, stream, *conv_params)

    return run


def _execute(graph, tensors, workspace, data) -> None:
    image, weight, output = tensors
    image_gpu, weight_gpu, output_gpu = data
    graph.execute({image: image_gpu, weight: weight_gpu, output: output_gpu}, workspace)


def _execute_frost(compiled, data) -> None:
    from cuda.bindings import driver as cuda

    image_gpu, weight_gpu, output_gpu = data
    compiled(
        image_gpu.permute(0, 2, 3, 4, 1),
        weight_gpu.permute(0, 2, 3, 4, 1),
        output_gpu.permute(0, 2, 3, 4, 1),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )


def _check_correctness(compiled, data, args, shape: ConvShape) -> None:
    """Compare one FROST tile with native cuDNN, outside the capture range."""
    image, weight, output = data
    generator = torch.Generator(device=image.device).manual_seed(0)
    image.normal_(generator=generator)
    # Keep the output scale near one as the convolution reduction grows.
    reduction = shape.c * shape.t * shape.r * shape.s
    weight.normal_(std=reduction**-0.5, generator=generator)
    reference = torch.full_like(output, float("nan"))
    reference_data = (image, weight, reference)
    graph, tensors, workspace, plan_name = _build_cudnn_graph(reference_data, args.pre_padding, args.post_padding, args.stride, args.dilation)
    _execute(graph, tensors, workspace, reference_data)
    # Detect missing stores as well as incorrect values.
    output.fill_(float("nan"))
    _execute_frost(compiled, data)
    torch.cuda.synchronize()
    tolerance = 2 * torch.finfo(torch.bfloat16).eps
    try:
        torch.testing.assert_close(output, reference, rtol=tolerance, atol=tolerance)
    except AssertionError as exc:
        print(str(exc), file=sys.stderr, flush=True)
        raise RuntimeError(f"correctness FAILED: {args._tile_config} vs cuDNN backend (rtol=atol={tolerance})") from exc
    print(f"[correctness] {args._tile_config}: PASS vs cuDNN backend {plan_name!r} (rtol=atol={tolerance})", flush=True)


def _worker(args, shape: ConvShape, output_spatial: tuple[int, int, int], nbuf: int) -> int:
    warmup_data = _make_data(shape, output_spatial)

    if args._implementation == "frost":
        compiled = _build_frost_kernel(
            args._tile_config,
            shape,
            args.pre_padding,
            args.post_padding,
            args.stride,
            args.dilation,
        )
        execute = lambda data: _execute_frost(compiled, data)
        plan_name = args._tile_config
        if args.check_correctness:
            _check_correctness(compiled, warmup_data, args, shape)
    else:
        graph, tensors, workspace, plan_name = _build_cudnn_graph(
            warmup_data,
            args.pre_padding,
            args.post_padding,
            args.stride,
            args.dilation,
        )
        execute = lambda data: _execute(graph, tensors, workspace, data)

    pool = [_make_data(shape, output_spatial) for _ in range(nbuf)]
    for _ in range(args.warmup):
        execute(warmup_data)
    torch.cuda.synchronize()
    print(f"[worker] {args._implementation}: selected {plan_name!r}; capturing {args.iters} iterations", flush=True)

    cudart = torch.cuda.cudart()
    cudart.cudaProfilerStart()
    try:
        for iteration in range(args.iters):
            execute(pool[iteration % nbuf])
        torch.cuda.synchronize()
    finally:
        cudart.cudaProfilerStop()
    return 0


def _parser():
    parser = make_parser(
        __doc__,
        "1,128,128,128,128,128,3,3,3",
        "comma-separated tile config names or globs; 'all' sweeps dense-compatible catalog entries "
        "and 'default' selects the heuristic choice (default: all)",
    )

    parser.add_argument(
        "--check-correctness",
        action="store_true",
        help="check each FROST config against cuDNN backend before timing (default: disabled)",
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
    validate_args(args)

    shape = args.shape
    try:
        spatial = _output_spatial(shape, args.pre_padding, args.post_padding, args.stride, args.dilation)
        nbuf = _resolve_nbuf(args.rotate_buffers, _per_set_bytes(shape, spatial))
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    if args._nsys_worker:
        return _worker(args, shape, spatial, nbuf)

    from cudnn.conv.frost.templates.sm100_conv_fprop import _dense_config_violation, _is_dense_selection_candidate

    z, p, q = spatial
    implicit_m = shape.n * z * p * q
    implicit_k = shape.t * shape.r * shape.s * shape.c
    channel_bytes = shape.c * 2
    allow_c96 = shape.c == 96 and shape.k in (96, 192)
    heuristic_config = _get_config(
        implicit_m,
        shape.k,
        implicit_k,
        predicate=lambda config: _is_dense_selection_candidate(config, implicit_m, shape.k, channel_bytes, allow_c96=allow_c96),
    ).name
    dense_configs = tuple(config for config in CATALOG if _dense_config_violation(config, channel_bytes, allow_c96=allow_c96) is None)
    try:
        config_names = _select_tile_configs(args.configs, heuristic_config, dense_configs)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    flops = 2 * shape.n * shape.k * z * p * q * shape.c * shape.t * shape.r * shape.s
    per_set = _per_set_bytes(shape, spatial)
    print(
        f"\n=== conv fprop NCDHW={shape.n}x{shape.c}x{shape.d}x{shape.h}x{shape.w} "
        f"KCTRS={shape.k}x{shape.c}x{shape.t}x{shape.r}x{shape.s} "
        f"-> {shape.n}x{shape.k}x{z}x{p}x{q} — BF16 ==="
    )
    print("  [timing: nsys CUDA capture range; graph-build/JIT/warmup excluded]")
    print(f"  [rotate-buffers: {nbuf} tensor sets, {nbuf * per_set / 1024 / 1024:.0f} MB]")
    if args.check_correctness:
        print("  [correctness: each FROST config checked against cuDNN backend before capture; rtol=atol=0.015625]")
    print(f"  [tile sweep: {len(config_names)} configuration(s)]")
    return run_sweep(__file__, args, shape, nbuf, config_names, flops)


if __name__ == "__main__":
    sys.exit(main())
