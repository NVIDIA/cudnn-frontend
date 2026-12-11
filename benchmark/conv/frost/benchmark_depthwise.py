# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measure full FE depthwise graph execution on a public shape grid.

Run from an installed source checkout on one GPU:
    python benchmark/conv/frost/benchmark_depthwise.py --output results.json

The automatic opt-in-off and opt-in-on arms use identical graphs and inputs.
A third arm explicitly selects the first offered depthwise candidate, allowing
its performance to be measured while the shipping placement policy trails
cuDNN. This third arm is reported separately from automatic routing.

Graph preparation, JIT, workspace allocation and reference checks are outside
timing. Eager wall time includes each Python graph.execute call and completion
of its GPU work. Eager CUDA-event time can include host enqueue gaps. Captured
mode measures only GPU execution between external event nodes in a replayed
graph, with warm caches and with 512 MiB eviction before each replay. Flush,
host enqueue and synchronization are outside that interval. Samples rotate
arm order in the same process and allocation. Placement and GO use captured
GPU time; eager measurements describe the separate Python-call cost.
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
import time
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
        "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "native_extensions": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (root / "python/cudnn").glob("*.so")},
        "gpu_driver_and_clocks": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid,name,driver_version,clocks.sm,clocks.mem,power.limit,power.draw", "--format=csv,noheader"], text=True
        ).strip(),
    }


def measure_captured(arms, execute, handle, x, reference, args, cudnn, torch):
    """Time graph nodes, following rope_tail's external-event replay convention.

    The optional 512 MiB eviction follows causal_conv1d_se/timing.py. It runs
    on the replay stream before the graph, outside its event interval.
    """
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
            begin, end = torch.cuda.Event(enable_timing=True, external=True), torch.cuda.Event(enable_timing=True, external=True)
            graph = torch.cuda.CUDAGraph()
            with warnings.catch_warnings():
                warnings.filterwarnings("error", message="The CUDA Graph is empty.*")
                with torch.cuda.graph(graph, stream=stream):
                    begin.record()
                    execute(label)
                    end.record()
            captures[label] = (graph, begin, end)
        # A captured event-only graph also passes the empty-graph warning;
        # independent changed-input/NaN checks prove actual execution.
        for sign in (-1, 1):
            x.neg_()
            expected = -reference if sign == -1 else reference
            for label, (graph, _, _) in captures.items():
                arms[label]["output"].fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize()
                if not bool(torch.isfinite(arms[label]["output"]).all()):
                    raise RuntimeError("captured replay did not overwrite all output")
                torch.testing.assert_close(arms[label]["output"], expected)
        records = {}
        for cache in ("warm", "flushed"):
            samples = {label: [] for label in arms}
            for sample in range(args.samples):
                labels = list(arms)
                order = labels[sample % len(labels) :] + labels[: sample % len(labels)]
                if sample % 2:
                    order.reverse()
                for label in order:
                    graph, begin, end = captures[label]
                    graph.replay()
                    torch.cuda.synchronize()
                    values = []
                    for _ in range(args.iterations):
                        if cache == "flushed":
                            eviction.zero_()
                        graph.replay()
                        end.synchronize()
                        values.append(begin.elapsed_time(end) * 1000)
                    samples[label].append(statistics.median(values))
            records[cache] = {label: {"event_samples_us": values, "event_us": summary(values)} for label, values in samples.items()}
            for label in ("on", "depthwise"):
                records[cache][label + "_speedup"] = records[cache]["off"]["event_us"]["median"] / records[cache][label]["event_us"]["median"]
        records["control"] = "all arms: NaN overwrite and independent negated-input reference; input restored"
        records["flush_bytes"] = eviction.numel() * eviction.element_size()
        return records
    finally:
        cudnn.set_stream(handle, old_stream)


def measure_case(case, args, cudnn, torch):
    from cudnn.engines.engine_ids import FROST_CONV_ID_BASE, is_python_engine

    dtype = torch.float16 if case["dtype"] == "f16" else torch.bfloat16
    fe_dtype = cudnn.data_type.HALF if dtype == torch.float16 else cudnn.data_type.BFLOAT16
    n, c, h, w, r, stride, pad = (case[key] for key in ("n", "ci", "h", "w", "r", "s", "pad"))
    shape = (n, c, (h + 2 * pad - r) // stride + 1, (w + 2 * pad - r) // stride + 1)
    generator = torch.Generator(device="cuda").manual_seed(2087902)
    x = torch.empty((n, c, h, w), device="cuda", dtype=dtype, memory_format=torch.channels_last).normal_(std=0.2, generator=generator)
    weight = torch.empty((c, 1, r, r), device="cuda", dtype=dtype, memory_format=torch.channels_last).normal_(std=0.2, generator=generator)
    padded = torch.nn.functional.pad(x.float(), (pad, pad, pad, pad))
    reference = torch.zeros(shape, device="cuda", dtype=torch.float32)
    for kh in range(r):
        for kw in range(r):
            reference.add_(
                padded[:, :, kh : kh + shape[2] * stride : stride, kw : kw + shape[3] * stride : stride] * weight[:, 0, kh, kw].float()[None, :, None, None]
            )
    del padded
    reference = reference.to(dtype)
    handle = cudnn.create_handle()
    arms = {}
    original_optin = os.environ.get("CUDNN_FRONTEND_ENABLE_FROST_ENGINES")
    try:
        cudnn.set_stream(handle, torch.cuda.current_stream().cuda_stream)
        for label in ("off", "on", "depthwise"):
            os.environ["CUDNN_FRONTEND_ENABLE_FROST_ENGINES"] = "0" if label == "off" else "1"
            y = torch.empty(shape, device="cuda", dtype=dtype, memory_format=torch.channels_last)
            graph = cudnn.pygraph(handle=handle, io_data_type=fe_dtype, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
            image, filt = graph.tensor_like(x), graph.tensor_like(weight)
            output = graph.conv_fprop(image, filt, padding=(pad, pad), stride=(stride, stride), dilation=(1, 1))
            output.set_output(True).set_data_type(fe_dtype).set_dim(shape).set_stride(y.stride())
            graph.validate()
            graph.build_operation_graph()
            graph.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
            if label == "depthwise":
                candidates = [index for index, plan in enumerate(graph.plans) if plan.engine_id == FROST_CONV_ID_BASE + 1]
                if not candidates:
                    raise RuntimeError(f"{case['id']}: no depthwise plan offered")
                graph.select_plan(candidates[0])
            graph.check_support()
            graph.build_plans()
            index = graph._plan_index
            engine_id, knobs = graph.get_engine_and_knobs_at_index(index)
            if label == "off" and is_python_engine(engine_id):
                raise RuntimeError("opt-in-off arm selected a Python engine")
            if label == "depthwise" and engine_id != FROST_CONV_ID_BASE + 1:
                raise RuntimeError("explicit depthwise arm fell back to a different engine")
            workspace = torch.empty(graph.get_workspace_size(), dtype=torch.uint8, device="cuda")
            pack = {image: x, filt: weight, output: y}
            arms[label] = dict(
                graph=graph,
                pack=pack,
                workspace=workspace,
                output=y,
                index=index,
                samples=[],
                event_samples=[],
                plan=dict(
                    engine_id=int(engine_id), knobs={str(int(key)): int(value) for key, value in knobs.items()}, name=graph.get_plan_name_at_index(index)
                ),
            )

        def execute(label):
            arm = arms[label]
            arm["graph"].execute(arm["pack"], arm["workspace"], handle=handle)

        def validate(label):
            os.environ["CUDNN_FRONTEND_ENABLE_FROST_ENGINES"] = "0" if label == "off" else "1"
            arm = arms[label]
            arm["output"].fill_(float("nan"))
            execute(label)
            torch.cuda.synchronize()
            if not bool(torch.isfinite(arm["output"]).all()):
                raise RuntimeError(f"{case['id']} {label}: nonfinite or unwritten output")
            torch.testing.assert_close(arm["output"], reference)
            if arm["graph"]._plan_index != arm["index"]:
                raise RuntimeError("selected plan changed during measurement")

        for label in arms:
            validate(label)
            for _ in range(args.warmup):
                execute(label)
        torch.cuda.synchronize()
        for sample in range(args.samples if args.mode in ("eager", "both") else 0):
            order = list(arms) if sample % 2 == 0 else list(reversed(arms))
            for label in order:
                os.environ["CUDNN_FRONTEND_ENABLE_FROST_ENGINES"] = "0" if label == "off" else "1"
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                torch.cuda.synchronize()
                wall_start = time.perf_counter_ns()
                start.record()
                for _ in range(args.iterations):
                    execute(label)
                end.record()
                end.synchronize()
                arms[label]["samples"].append((time.perf_counter_ns() - wall_start) / (1000 * args.iterations))
                arms[label]["event_samples"].append(start.elapsed_time(end) * 1000 / args.iterations)
        captured = measure_captured(arms, execute, handle, x, reference, args, cudnn, torch) if args.mode in ("captured", "both") else None
        records = {}
        for label, arm in arms.items():
            validate(label)
            records[label] = {
                "plan": arm["plan"],
                "wall_samples_us": arm["samples"],
                "wall_us": summary(arm["samples"]) if arm["samples"] else None,
                "event_samples_us": arm["event_samples"],
                "event_us": summary(arm["event_samples"]) if arm["event_samples"] else None,
            }
        baseline = records["off"]["wall_us"]["median"] if records["off"]["wall_us"] else None
        return {
            "case": case,
            "arms": records,
            "automatic_speedup": baseline / records["on"]["wall_us"]["median"] if baseline else None,
            "depthwise_speedup": baseline / records["depthwise"]["wall_us"]["median"] if baseline else None,
            "captured": captured,
            "numerics": "passed before and after timing",
        }
    finally:
        arms.clear()
        cudnn.destroy_handle(handle)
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
    parser.add_argument("--case", help="single hold-out id for a smoke run")
    parser.add_argument("--grid", type=Path, default=Path(__file__).with_name("depthwise_holdout.json"), help="public shape grid JSON")
    parser.add_argument("--mode", choices=("eager", "captured", "both"), default="both")
    args = parser.parse_args()
    import torch
    import cudnn

    grid = args.grid
    cases = json.loads(grid.read_text())
    if not cases or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("expected nonempty public grid with unique case ids")
    if args.case:
        cases = [case for case in cases if case["id"] == args.case]
        if not cases:
            parser.error("unknown case")
    before = provenance(cudnn, torch)
    result = dict(
        complete=False,
        provenance=before,
        grid_sha256=hashlib.sha256(grid.read_bytes()).hexdigest(),
        settings=dict(samples=args.samples, iterations=args.iterations, warmup=args.warmup, mode=args.mode),
        cases=[],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for case in cases:
        result["cases"].append(measure_case(case, args, cudnn, torch))
        write_json(args.output, result)
        print(case["id"], result["cases"][-1]["automatic_speedup"], result["cases"][-1]["depthwise_speedup"], flush=True)
    after = provenance(cudnn, torch)
    for key in ("source_revision", "source_diff_sha256", "benchmark_sha256", "cudnn_module", "dsl_distributions", "native_extensions"):
        if before[key] != after[key]:
            raise RuntimeError(f"provenance changed during measurement: {key}")
    result["summary"] = {
        key: summary([case[key] for case in result["cases"]]) for key in ("automatic_speedup", "depthwise_speedup") if result["cases"][0][key] is not None
    }
    if args.mode in ("captured", "both"):
        result["captured_summary"] = {
            cache: {key: summary([case["captured"][cache][key] for case in result["cases"]]) for key in ("on_speedup", "depthwise_speedup")}
            for cache in ("warm", "flushed")
        }
    result["cudnn_wins"] = [case["case"]["id"] for case in result["cases"] if case["depthwise_speedup"] is not None and case["depthwise_speedup"] < 1]
    result["complete"] = True
    write_json(args.output, result)
    print(json.dumps(result["summary"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
