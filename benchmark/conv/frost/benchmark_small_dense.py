# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measure public small-dense convolution graphs with opt-in off, on and pinned arms.

Run from this installed checkout on one GPU. Automatic on/off ratios, including
losses and fallback, determine qualification; explicit configs are diagnostics.
Preparation, reference checks, warmup and 512 MiB eviction are outside timing.
External event nodes bound GPU execution in CUDA graph replay. Samples rotate
arm order. Optional config sweeps are restricted to the training grid.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import warnings


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def summary(values):
    if not values or any(not math.isfinite(value) or value <= 0 for value in values):
        raise ValueError("timings and speedups must be finite and positive")
    return {"median": statistics.median(values), "min": min(values), "geomean": math.exp(statistics.mean(math.log(value) for value in values))}


def write_json(path, value):
    encoded = json.dumps(value, indent=2, allow_nan=False) + "\n"
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(encoded)
    temporary.replace(path)


def provenance(cudnn, torch):
    root = Path(__file__).resolve().parents[3]
    if Path(cudnn.__file__).resolve() != root / "python/cudnn/__init__.py":
        raise RuntimeError("benchmark must use the cudnn package installed from this source checkout")
    distributions = {}
    for distribution in importlib.metadata.distributions():
        name = distribution.metadata.get("Name", "")
        if name.lower().startswith("nvidia-cutlass-dsl"):
            distributions[name] = distribution.version
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    import cutlass

    return {
        "host": platform.node(),
        "gpu": props.name,
        "compute_capability": [props.major, props.minor],
        "sm_count": props.multi_processor_count,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": cudnn.backend_version(),
        "cudnn_module": str(Path(cudnn.__file__).resolve()),
        "dsl_distributions": distributions,
        "cutlass_module": str(Path(cutlass.__file__).resolve()),
        "dsl_cuda_version": str(cutlass.CUDA_VERSION),
        "nvcc_version": subprocess.check_output(["nvcc", "--version"], text=True).strip(),
        "loaded_cuda_libraries": sorted(
            {
                line.split()[-1]
                for line in Path("/proc/self/maps").read_text().splitlines()
                if "/" in line and any(name in line for name in ("libcudnn", "libcuda", "libcudart"))
            }
        ),
        "source_revision": subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip(),
        "source_diff_sha256": hashlib.sha256(subprocess.check_output(["git", "-C", str(root), "diff", "HEAD", "--", "python/cudnn"])).hexdigest(),
        "python_source_sha256": hashlib.sha256(
            b"".join(str(p.relative_to(root)).encode() + b"\0" + p.read_bytes() for p in sorted((root / "python/cudnn").rglob("*.py")))
        ).hexdigest(),
        "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "native_extensions": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (root / "python/cudnn").glob("*.so")},
        "gpu_driver_and_clocks": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid,name,driver_version,clocks.sm,clocks.mem,power.limit,power.draw", "--format=csv,noheader"], text=True
        ).strip(),
    }


def reference_output(x, weight, bias, residual, case, torch):
    """Independent FP32 cross-correlation followed by the declared epilogue."""
    n, co, h, w = case["n"], case["co"], case["h"], case["w"]
    r, stride, pad = case["r"], case["s"], case["pad"]
    oh, ow = (h + 2 * pad - r) // stride + 1, (w + 2 * pad - r) // stride + 1
    padded = torch.nn.functional.pad(x.float(), (pad, pad, pad, pad))
    expected = torch.zeros((n, co, oh, ow), device=x.device, dtype=torch.float32)
    for kh in range(r):
        for kw in range(r):
            patch = padded[:, :, kh : kh + oh * stride : stride, kw : kw + ow * stride : stride]
            expected.add_(torch.einsum("nchw,kc->nkhw", patch, weight[:, :, kh, kw].float()))
    if bias is not None:
        expected.add_(bias.float())
    if residual is not None:
        expected.add_(residual.float())
    if case.get("relu", False):
        expected.relu_()
    return expected.to(x.dtype)


def measure_captured(arms, execute, handle, x, reference, args, cudnn, torch):
    """External-event replay, with eviction outside the measured interval."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    old_stream = cudnn.get_stream(handle)
    captures = {}
    eviction = torch.empty(512 * 1024 * 1024, device="cuda", dtype=torch.uint8)
    try:
        cudnn.set_stream(handle, stream.cuda_stream)
        for label in arms:
            os.environ["CUDNN_FRONTEND_ENABLE_FROST_ENGINES"] = "0" if label == "off" else "1"
            with torch.cuda.stream(stream):
                for _ in range(args.warmup):
                    execute(label)
            stream.synchronize()
            begin = torch.cuda.Event(enable_timing=True, external=True)
            end = torch.cuda.Event(enable_timing=True, external=True)
            graph = torch.cuda.CUDAGraph()
            with warnings.catch_warnings():
                warnings.filterwarnings("error", message="The CUDA Graph is empty.*")
                with torch.cuda.graph(graph, stream=stream):
                    begin.record()
                    execute(label)
                    end.record()
            captures[label] = (graph, begin, end)
        # Event-only captures are not necessarily reported as empty. Recompute
        # the nonlinear reference from changed inputs and poison each output.
        with torch.cuda.stream(stream):
            for _ in range(2):
                x.neg_()
                expected = reference()
                for label, (graph, _, _) in captures.items():
                    arms[label]["output"].fill_(float("nan"))
                    graph.replay()
                    stream.synchronize()
                    check_output(arms[label]["output"], expected, label, torch)
            records = {}
            for cache in ("warm", "flushed"):
                samples = {label: [] for label in arms}
                for sample in range(args.samples):
                    labels = list(arms)
                    offset = sample % len(labels)
                    order = labels[offset:] + labels[:offset]
                    if sample % 2:
                        order.reverse()
                    for label in order:
                        graph, begin, end = captures[label]
                        graph.replay()
                        stream.synchronize()
                        values = []
                        for _ in range(args.iterations):
                            if cache == "flushed":
                                eviction.zero_()
                            graph.replay()
                            end.synchronize()
                            values.append(begin.elapsed_time(end) * 1000)
                        samples[label].append(statistics.median(values))
                records[cache] = {label: {"event_samples_us": values, "event_us": summary(values)} for label, values in samples.items()}
                for label in arms:
                    if label != "off":
                        records[cache][label + "_speedup"] = records[cache]["off"]["event_us"]["median"] / records[cache][label]["event_us"]["median"]
        records["control"] = "NaN overwrite and independently recomputed changed-input reference for every captured arm; input restored"
        records["flush_bytes"] = eviction.numel() * eviction.element_size()
        return records
    finally:
        stream.synchronize()
        for graph, _, _ in captures.values():
            graph.reset()
        cudnn.set_stream(handle, old_stream)


def check_output(actual, expected, label, torch):
    if not bool(torch.isfinite(actual).all()):
        raise RuntimeError(f"{label}: nonfinite or unwritten output")
    torch.testing.assert_close(actual, expected)


def measure_case(case, args, cudnn, torch):
    from cudnn.engines.engine_ids import FROST_CONV_FPROP_ID_BASE, is_python_engine

    engine = FROST_CONV_FPROP_ID_BASE + 2
    dtype = torch.float16 if case["dtype"] == "f16" else torch.bfloat16
    fe_dtype = cudnn.data_type.HALF if dtype == torch.float16 else cudnn.data_type.BFLOAT16
    n, ci, co, h, w, r, stride, pad = (case[key] for key in ("n", "ci", "co", "h", "w", "r", "s", "pad"))
    shape = (n, co, (h + 2 * pad - r) // stride + 1, (w + 2 * pad - r) // stride + 1)
    generator = torch.Generator(device="cpu").manual_seed(2088002)

    def values(dim):
        # CPU generation gives identical operands across GPUs with different SM
        # counts. Dyadic values keep independent FP32 reductions exact.
        source = torch.randint(-4, 5, dim, generator=generator).float().mul_(1 / 16)
        result = torch.empty(dim, device="cuda", dtype=dtype, memory_format=torch.channels_last)
        return result.copy_(source)

    x, weight = values((n, ci, h, w)), values((co, ci, r, r))
    bias = values((1, co, 1, 1)) if case.get("bias", False) else None
    residual = values(shape) if case.get("residual", False) else None
    reference = lambda: reference_output(x, weight, bias, residual, case, torch)
    original_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    handle = cudnn.create_handle()
    arms, diagnostics = {}, {}
    original_optin = os.environ.get("CUDNN_FRONTEND_ENABLE_FROST_ENGINES")
    try:
        expected = reference()
        cudnn.set_stream(handle, torch.cuda.current_stream().cuda_stream)
        labels = ["off", "on", "small_dense"]
        if args.sweep_configs:
            from cudnn.conv.frost.small_dense_configs import ADMITTED_CONFIGS

            labels.extend(f"config_{index}" for index in range(len(ADMITTED_CONFIGS)))
        for label in labels:
            os.environ["CUDNN_FRONTEND_ENABLE_FROST_ENGINES"] = "0" if label == "off" else "1"
            y = torch.empty(shape, device="cuda", dtype=dtype, memory_format=torch.channels_last)
            graph = cudnn.pygraph(handle=handle, io_data_type=fe_dtype, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
            image, filt = graph.tensor_like(x), graph.tensor_like(weight)
            output = graph.conv_fprop(image, filt, padding=(pad, pad), stride=(stride, stride), dilation=(1, 1))
            output.set_dim(shape).set_stride(y.stride())
            pack = {image: x, filt: weight}
            for auxiliary in (bias, residual):
                if auxiliary is not None:
                    descriptor = graph.tensor_like(auxiliary)
                    pack[descriptor] = auxiliary
                    output = graph.add(output, descriptor)
                    output.set_dim(shape).set_stride(y.stride())
            if case.get("relu", False):
                output = graph.relu(output)
                output.set_dim(shape).set_stride(y.stride())
            output.set_output(True).set_data_type(fe_dtype)
            pack[output] = y
            try:
                graph.validate()
                graph.build_operation_graph()
                if label.startswith("config_"):
                    variant = int(label.removeprefix("config_"))
                    from cudnn.conv.frost.small_dense_configs import ADMITTED_CONFIGS, SCHEMA

                    graph.create_execution_plan(engine, SCHEMA.to_knobs(ADMITTED_CONFIGS[variant]))
                    graph.select_plan(len(graph.plans) - 1)
                else:
                    graph.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
                    candidates = [i for i, plan in enumerate(graph.plans) if plan.engine_id == engine]
                    if label == "small_dense":
                        if not candidates:
                            raise NotImplementedError("no small-dense candidate offered by the automatic selector")
                        graph.select_plan(candidates[0])
                graph.check_support()
                graph.build_plans()
            except (NotImplementedError, cudnn.cudnnGraphNotSupportedError) as exc:
                if label in ("off", "on"):
                    raise
                diagnostics[label] = {"status": "unsupported", "reason": str(exc), "exception": type(exc).__name__}
                continue
            index = graph._plan_index
            engine_id, knobs = graph.get_engine_and_knobs_at_index(index)
            if label == "off" and is_python_engine(engine_id):
                raise RuntimeError("opt-in-off arm selected a Python engine")
            if label not in ("off", "on") and engine_id != engine:
                raise RuntimeError("explicit small-dense arm selected a different engine")
            workspace = torch.empty(graph.get_workspace_size(), dtype=torch.uint8, device="cuda")
            arms[label] = dict(
                graph=graph,
                pack=pack,
                workspace=workspace,
                output=y,
                index=index,
                plan=dict(
                    engine_id=int(engine_id),
                    knobs={str(int(key)): int(value) for key, value in knobs.items()},
                    kernel_cfg=int(knobs[cudnn.knob_type.KERNEL_CFG]) if cudnn.knob_type.KERNEL_CFG in knobs else None,
                    name=graph.get_plan_name_at_index(index),
                    workspace_bytes=workspace.numel(),
                ),
            )
            if label == "on":
                if int(engine_id) == engine:
                    routing = "small-dense selected"
                elif not candidates:
                    routing = "automatic selector offered no small-dense candidate"
                elif index < min(candidates):
                    routing = "placement ranked the selected engine before small-dense"
                else:
                    routing = "earlier small-dense candidates declined; see the explicit-arm diagnostic"
                diagnostics["automatic"] = {
                    "small_dense_candidates": len(candidates),
                    "small_dense_candidate_indices": candidates,
                    "selected_index": index,
                    "selected_small_dense": int(engine_id) == engine,
                    "routing": routing,
                }

        def execute(label):
            arm = arms[label]
            arm["graph"].execute(arm["pack"], arm["workspace"], handle=handle)

        def validate(label):
            os.environ["CUDNN_FRONTEND_ENABLE_FROST_ENGINES"] = "0" if label == "off" else "1"
            arm = arms[label]
            arm["output"].fill_(float("nan"))
            execute(label)
            torch.cuda.synchronize()
            check_output(arm["output"], expected, label, torch)
            if arm["graph"]._plan_index != arm["index"]:
                raise RuntimeError("selected plan changed during measurement")

        for label in arms:
            validate(label)
        captured = measure_captured(arms, execute, handle, x, reference, args, cudnn, torch)
        for label in arms:
            validate(label)
        return {
            "case": case,
            "arms": {label: {"plan": arm["plan"]} for label, arm in arms.items()},
            "captured": captured,
            "diagnostics": diagnostics,
            "numerics": "passed before and after timing and with changed-input captured replay",
        }
    finally:
        arms.clear()
        cudnn.destroy_handle(handle)
        torch.backends.cuda.matmul.allow_tf32 = original_tf32
        if original_optin is None:
            os.environ.pop("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", None)
        else:
            os.environ["CUDNN_FRONTEND_ENABLE_FROST_ENGINES"] = original_optin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=positive, default=11)
    parser.add_argument("--iterations", type=positive, default=50)
    parser.add_argument("--warmup", type=positive, default=10)
    parser.add_argument("--case", help="single case id for a smoke run")
    parser.add_argument("--start", type=int, default=0, help="zero-based case offset for bounded jobs")
    parser.add_argument("--limit", type=positive, help="maximum cases for a bounded job")
    parser.add_argument("--grid", type=Path, default=Path(__file__).with_name("small_dense_holdout.json"))
    parser.add_argument("--mode", choices=("captured",), default="captured")
    parser.add_argument("--sweep-configs", action="store_true", help="measure all legal explicit variants; training grid only")
    args = parser.parse_args()
    if args.start < 0:
        parser.error("--start must be nonnegative")
    cases = json.loads(args.grid.read_text())
    if not cases or len({case["id"] for case in cases}) != len(cases):
        parser.error("expected nonempty public grid with unique case ids")
    if args.sweep_configs and any(case.get("split") != "training" for case in cases):
        parser.error("config sweeps are restricted to the training grid")
    full_count = len(cases)
    if args.case:
        cases = [case for case in cases if case["id"] == args.case]
    cases = cases[args.start : None if args.limit is None else args.start + args.limit]
    if not cases:
        parser.error("no selected cases")
    import torch
    import cudnn

    before = provenance(cudnn, torch)
    result = dict(
        complete=False,
        full_grid=len(cases) == full_count,
        grid_cases=full_count,
        provenance=before,
        grid_sha256=hashlib.sha256(args.grid.read_bytes()).hexdigest(),
        settings=dict(
            samples=args.samples,
            iterations=args.iterations,
            warmup=args.warmup,
            mode=args.mode,
            sweep_configs=args.sweep_configs,
            start=args.start,
            limit=args.limit,
            case=args.case,
        ),
        cases=[],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    for case in cases:
        print("START", case["id"], flush=True)
        result["cases"].append(measure_case(case, args, cudnn, torch))
        write_json(args.output, result)
        print(case["id"], {cache: result["cases"][-1]["captured"][cache]["on_speedup"] for cache in ("warm", "flushed")}, flush=True)
    after = provenance(cudnn, torch)
    for key in ("source_revision", "source_diff_sha256", "python_source_sha256", "benchmark_sha256", "cudnn_module", "dsl_distributions", "native_extensions"):
        if before[key] != after[key]:
            raise RuntimeError(f"provenance changed during measurement: {key}")
    if hashlib.sha256(args.grid.read_bytes()).hexdigest() != result["grid_sha256"]:
        raise RuntimeError("grid changed during measurement")
    result["captured_summary"] = {}
    result["automatic_losses"] = {}
    for cache in ("warm", "flushed"):
        ratios = [case["captured"][cache]["on_speedup"] for case in result["cases"]]
        result["captured_summary"][cache] = {"on_speedup": summary(ratios), "count": len(ratios)}
        result["automatic_losses"][cache] = [case["case"]["id"] for case in result["cases"] if case["captured"][cache]["on_speedup"] < 1]
        explicit = [case["captured"][cache]["small_dense_speedup"] for case in result["cases"] if "small_dense_speedup" in case["captured"][cache]]
        result["captured_summary"][cache]["explicit_diagnostic"] = {"count": len(explicit), "speedup": summary(explicit) if explicit else None}
    result["complete"] = True
    write_json(args.output, result)
    print(json.dumps(result["captured_summary"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
