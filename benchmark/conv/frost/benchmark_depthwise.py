# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measure full FE depthwise graph execution on 45 public hold-out shapes.

Run from an installed source checkout on one GPU:
    python benchmark/conv/frost/benchmark_depthwise.py --output results.json

The automatic opt-in-off and opt-in-on arms use identical graphs and inputs.
A third arm explicitly selects the first offered depthwise candidate, allowing
its performance to be measured while the shipping placement policy trails
cuDNN. This third arm is reported separately from automatic routing.

Graph preparation, JIT, workspace allocation and reference checks are outside
timing. Wall time includes each full Python graph.execute call and completion
of its GPU work. CUDA-event time is also recorded; neither metric is a direct
kernel-launch benchmark. Samples alternate arm order in the same process and
allocation. No CUDA graph replaces graph.execute in the timed loop.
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
        "source_revision": subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip(),
        "source_diff_sha256": hashlib.sha256(subprocess.check_output(["git", "-C", str(root), "diff", "HEAD", "--", "python/cudnn"])).hexdigest(),
        "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "gpu_driver_and_clocks": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid,name,driver_version,clocks.sm,clocks.mem", "--format=csv,noheader"], text=True
        ).strip(),
    }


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
        for sample in range(args.samples):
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
        records = {}
        for label, arm in arms.items():
            validate(label)
            records[label] = {
                "plan": arm["plan"],
                "wall_samples_us": arm["samples"],
                "wall_us": summary(arm["samples"]),
                "event_samples_us": arm["event_samples"],
                "event_us": summary(arm["event_samples"]),
            }
        baseline = records["off"]["wall_us"]["median"]
        return {
            "case": case,
            "arms": records,
            "automatic_speedup": baseline / records["on"]["wall_us"]["median"],
            "depthwise_speedup": baseline / records["depthwise"]["wall_us"]["median"],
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
    args = parser.parse_args()
    import torch
    import cudnn

    grid = Path(__file__).with_name("depthwise_holdout.json")
    cases = json.loads(grid.read_text())
    if len(cases) != 45 or len({case["id"] for case in cases}) != 45:
        raise ValueError("expected exactly 45 unique public hold-out cases")
    if args.case:
        cases = [case for case in cases if case["id"] == args.case]
        if not cases:
            parser.error("unknown case")
    before = provenance(cudnn, torch)
    result = dict(
        complete=False,
        provenance=before,
        grid_sha256=hashlib.sha256(grid.read_bytes()).hexdigest(),
        settings=dict(samples=args.samples, iterations=args.iterations, warmup=args.warmup),
        cases=[],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for case in cases:
        result["cases"].append(measure_case(case, args, cudnn, torch))
        write_json(args.output, result)
        print(case["id"], result["cases"][-1]["automatic_speedup"], result["cases"][-1]["depthwise_speedup"], flush=True)
    after = provenance(cudnn, torch)
    for key in ("source_revision", "source_diff_sha256", "benchmark_sha256", "cudnn_module", "dsl_distributions"):
        if before[key] != after[key]:
            raise RuntimeError(f"provenance changed during measurement: {key}")
    result["summary"] = {key: summary([case[key] for case in result["cases"]]) for key in ("automatic_speedup", "depthwise_speedup")}
    result["cudnn_wins"] = [case["case"]["id"] for case in result["cases"] if case["depthwise_speedup"] < 1]
    result["complete"] = True
    write_json(args.output, result)
    print(json.dumps(result["summary"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
