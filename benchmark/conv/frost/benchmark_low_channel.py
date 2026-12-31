# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measure low-channel FE graph routing on public synthetic shapes.

Run from an installed checkout on one GPU:
    python benchmark/conv/frost/benchmark_low_channel.py --output results.json

The off/on arms execute the actual automatic plans. The low_channel arm pins
the first offered family candidate; --all-configs also measures every legal
catalog entry for offline training. A bounded backend search enumerates modes
A, B and FALLBACK, retaining up to --backend-limit distinct configurations
within --workspace-limit-mib. Its fastest measured plan is reported separately
for each cache regime; it is not an exhaustive backend search. Optional search
candidates that fail the numerical oracle are recorded and excluded. Automatic
off/on and all low-channel arms must pass without changing the tolerances.

Following benchmark_depthwise, timing uses external CUDA events in captured
graphs, 11 interleaved samples of 50 replays, 10 warmups, and warm or 512 MiB
flushed caches. Eviction, compilation, reference checks and host calls are
outside the event interval. Every arm must overwrite poisoned outputs and
match an independent FP64 reference before and after input mutation/timing.
Only automatic on/off ratios count toward routing GO.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import warnings

from benchmark_utils import positive, provenance, summary, write_json


def source_identity():
    root = Path(__file__).resolve().parents[3]
    paths = sorted((root / "python/cudnn/conv/frost").rglob("*.py"))
    paths += [root / "python/cudnn/engines/manifest.py", Path(__file__), Path(__file__).with_name("benchmark_utils.py")]
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def make_graph(case, handle, x, weight, bias, output, cudnn):
    dtype = cudnn.data_type.HALF if case["dtype"] == "f16" else cudnn.data_type.BFLOAT16
    graph = cudnn.pygraph(handle=handle, io_data_type=dtype, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    image, filt = graph.tensor_like(x), graph.tensor_like(weight)
    pack = {image: x, filt: weight}
    current = graph.conv_fprop(image, filt, padding=(case["pad"],) * 2, stride=(case["s"],) * 2, dilation=(1, 1))
    current.set_dim(output.shape).set_stride(output.stride())
    if bias is not None:
        bias_decl = graph.tensor_like(bias)
        pack[bias_decl] = bias
        current = graph.add(current, bias_decl)
        current.set_dim(output.shape).set_stride(output.stride())
    if case["epilogue"] in ("relu", "bias_relu"):
        current = graph.relu(current)
        current.set_dim(output.shape).set_stride(output.stride())
    current.set_output(True).set_data_type(dtype)
    pack[current] = output
    graph.validate()
    graph.build_operation_graph()
    return graph, pack


def reference_convolution(x, weight, shape, pad, stride, torch):
    # Bound temporary FP64 memory by processing one image at a time. Neither
    # cuDNN convolution nor a low-precision contraction supplies the oracle.
    filt = weight.double()
    expected = torch.empty(shape, device=x.device, dtype=torch.float64)
    for batch in range(shape[0]):
        padded = torch.nn.functional.pad(x[batch : batch + 1].double(), (pad,) * 4)
        value = torch.zeros((1, *shape[1:]), device=x.device, dtype=torch.float64)
        for kh in range(weight.shape[2]):
            for kw in range(weight.shape[3]):
                patch = padded[:, :, kh : kh + shape[2] * stride : stride, kw : kw + shape[3] * stride : stride]
                value += torch.einsum("nchw,oc->nohw", patch, filt[:, :, kh, kw])
        expected[batch : batch + 1].copy_(value)
    return expected


def summarize_samples(samples):
    measured = {label: dict(samples_us=values, us=summary(values)) for label, values in samples.items()}
    medians = {label: arm["us"]["median"] for label, arm in measured.items()}
    # Only pinned search arms passed the workspace and candidate limits.
    eligible = [label for label in medians if label.startswith("backend_")]
    best = min(eligible, key=medians.get, default=None)
    return dict(
        arms=measured,
        on_speedup=medians["off"] / medians["on"],
        low_channel_speedup=medians["off"] / medians["low_channel"],
        best_backend=best,
        eligible_backends=len(eligible),
        on_vs_best_backend=medians[best] / medians["on"] if best is not None else None,
        low_channel_vs_best_backend=medians[best] / medians["low_channel"] if best is not None else None,
    )


def summarize_cases(cases, cache):
    timings = [case["captured"][cache] for case in cases]
    result = dict(cases=len(timings), cases_with_backend=sum(t["best_backend"] is not None for t in timings))
    for metric in ("on_speedup", "low_channel_speedup", "on_vs_best_backend", "low_channel_vs_best_backend"):
        values = [t[metric] for t in timings if t[metric] is not None]
        result[metric] = summary(values) if values else None
    return result


def measure_case(case, args, cudnn, torch):
    from cudnn.conv.frost.fprop_heuristics import analyze_facts
    from cudnn.conv.frost.low_channel_configs import CATALOG, SCHEMA, legal
    from cudnn.engines.engine_ids import FROST_CONV_FPROP_ID_BASE, is_python_engine

    family_id = FROST_CONV_FPROP_ID_BASE + 3
    dtype = torch.float16 if case["dtype"] == "f16" else torch.bfloat16
    n, ci, co, h, w, r, stride, pad = (case[key] for key in ("n", "ci", "co", "h", "w", "r", "s", "pad"))
    shape = (n, co, (h + 2 * pad - r) // stride + 1, (w + 2 * pad - r) // stride + 1)
    generator = torch.Generator(device="cuda").manual_seed(208811)
    x = torch.empty((n, ci, h, w), device="cuda", dtype=dtype, memory_format=torch.channels_last).normal_(std=0.2, generator=generator)
    weight = torch.empty((co, ci, r, r), device="cuda", dtype=dtype, memory_format=torch.channels_last).normal_(std=0.2, generator=generator)
    bias = None
    if case["epilogue"] in ("bias", "bias_relu"):
        bias = torch.empty((1, co, 1, 1), device="cuda", dtype=dtype).normal_(std=0.2, generator=generator)
    convolution = reference_convolution(x, weight, shape, pad, stride, torch)

    def reference(sign=1):
        value = convolution * sign
        if bias is not None:
            value = value.float() + bias.float()
        if case["epilogue"] in ("relu", "bias_relu"):
            value = value.clamp_min(0)
        return value.to(dtype)

    handle = cudnn.create_handle()
    original_optin = os.environ.get("CUDNN_FRONTEND_ENABLE_FROST_ENGINES")
    arms, captures, declines = {}, {}, []

    def build(label, pin=None, backend_search=False):
        if label == "off" or backend_search:
            os.environ.pop("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", None)
        else:
            os.environ["CUDNN_FRONTEND_ENABLE_FROST_ENGINES"] = "1"
        output = torch.empty(shape, device="cuda", dtype=dtype, memory_format=torch.channels_last)
        graph, pack = make_graph(case, handle, x, weight, bias, output, cudnn)
        if pin is not None:
            graph.create_execution_plan(*pin)
            graph.select_plan(0)
        else:
            graph.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
            if label == "low_channel":
                candidates = [index for index, plan in enumerate(graph.plans) if plan.engine_id == family_id]
                if not candidates:
                    raise RuntimeError(f"{case['id']}: no low-channel candidate offered")
                graph.select_plan(candidates[0])
        graph.check_support()
        graph.build_plans()
        index = graph._plan_index
        engine_id, knobs = graph.get_engine_and_knobs_at_index(index)
        if (label == "off" or backend_search) and is_python_engine(engine_id):
            raise RuntimeError("backend arm selected a Python engine")
        if label == "low_channel" and engine_id != family_id:
            raise RuntimeError("explicit family arm changed engine")
        if pin is not None and (engine_id != pin[0] or knobs != pin[1]):
            raise RuntimeError("explicit replay changed engine or knobs")
        workspace_size = graph.get_workspace_size()
        if backend_search and workspace_size > args.workspace_limit_mib * 1024**2:
            declines.append(dict(label=label, reason="workspace bound", bytes=workspace_size))
            return None
        workspace = torch.empty(workspace_size, dtype=torch.uint8, device="cuda")
        arm = dict(graph=graph, pack=pack, output=output, workspace=workspace, index=index)
        arm["plan"] = dict(
            engine_id=int(engine_id), knobs={str(int(key)): int(value) for key, value in knobs.items()}, name=graph.get_plan_name_at_index(index)
        )
        arms[label] = arm
        return graph

    def execute(label):
        arm = arms[label]
        arm["graph"].execute(arm["pack"], arm["workspace"], handle=handle)
        if arm["graph"]._plan_index != arm["index"]:
            raise RuntimeError("selected plan changed during execution")

    def check(label, expected):
        output = arms[label]["output"]
        if not bool(torch.isfinite(output).all()):
            raise RuntimeError(f"{case['id']} {label}: nonfinite or unwritten output")
        torch.testing.assert_close(output, expected, msg=lambda message: f"{case['id']} {label}: {message}")

    try:
        cudnn.set_stream(handle, torch.cuda.current_stream().cuda_stream)
        build("off")
        build("on")
        family = build("low_channel")
        if args.all_configs:
            facts = analyze_facts(family).require_2d()
            for index, config in enumerate(CATALOG):
                if legal(facts, config):
                    build(f"config_{index:02d}", (family_id, SCHEMA.to_knobs(config)))
        # Enumerate the exact public backend engine/knob records before builds
        # prune unsupported entries. Preserve the entire bounded search log.
        os.environ.pop("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", None)
        probe, _ = make_graph(case, handle, x, weight, bias, arms["off"]["output"], cudnn)
        probe.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.B, cudnn.heur_mode.FALLBACK])
        backend_records, seen = [], set()
        for index, plan in enumerate(probe.plans):
            if is_python_engine(plan.engine_id):
                continue
            engine_id, knobs = probe.get_engine_and_knobs_at_index(index)
            identity = (int(engine_id), tuple(sorted((int(key), int(value)) for key, value in knobs.items())))
            if identity not in seen:
                seen.add(identity)
                backend_records.append((engine_id, knobs))
        for index, pin in enumerate(backend_records[: args.backend_limit]):
            label = f"backend_{index:02d}"
            try:
                build(label, pin, backend_search=True)
            except cudnn.cudnnGraphNotSupportedError as exc:
                declines.append(dict(label=label, engine_id=int(pin[0]), reason=str(exc)))
        expected = reference()
        for label, arm in tuple(arms.items()):
            arm["output"].fill_(float("nan"))
            execute(label)
            torch.cuda.synchronize()
            try:
                check(label, expected)
            except AssertionError as exc:
                # The optional backend search is an autotuning comparison:
                # only numerically valid candidates may compete for its best.
                # Automatic and family arms remain qualification requirements.
                if not label.startswith("backend_"):
                    raise
                declines.append(dict(label=label, plan=arm["plan"], reason="numerical oracle", detail=str(exc)))
                del arms[label]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        cudnn.set_stream(handle, stream.cuda_stream)
        eviction = torch.empty(512 * 1024 * 1024, device="cuda", dtype=torch.uint8)
        with torch.cuda.stream(stream):
            for label in arms:
                for _ in range(args.warmup):
                    execute(label)
                stream.synchronize()
                begin, end = torch.cuda.Event(enable_timing=True, external=True), torch.cuda.Event(enable_timing=True, external=True)
                capture = torch.cuda.CUDAGraph()
                with warnings.catch_warnings():
                    warnings.filterwarnings("error", message="The CUDA Graph is empty.*")
                    with torch.cuda.graph(capture, stream=stream):
                        begin.record()
                        execute(label)
                        end.record()
                captures[label] = (capture, begin, end)
            # Epilogues are nonlinear: recompute their reference after negating
            # the convolution input instead of negating the final output.
            for sign in (-1, 1):
                x.neg_()
                expected = reference(sign)
                for label, (capture, _, _) in captures.items():
                    arms[label]["output"].fill_(float("nan"))
                    capture.replay()
                    stream.synchronize()
                    check(label, expected)
            timings = {}
            for cache in ("warm", "flushed"):
                samples = {label: [] for label in arms}
                for sample in range(args.samples):
                    labels = list(arms)
                    order = labels[sample % len(labels) :] + labels[: sample % len(labels)]
                    if sample % 2:
                        order.reverse()
                    for label in order:
                        capture, begin, end = captures[label]
                        capture.replay()
                        stream.synchronize()
                        values = []
                        for _ in range(args.iterations):
                            if cache == "flushed":
                                eviction.zero_()
                            capture.replay()
                            end.synchronize()
                            values.append(begin.elapsed_time(end) * 1000)
                        samples[label].append(statistics.median(values))
                timings[cache] = summarize_samples(samples)
            for label, (capture, _, _) in captures.items():
                arms[label]["output"].fill_(float("nan"))
                capture.replay()
                stream.synchronize()
                check(label, expected)
        return dict(
            case=case,
            plans={label: arm["plan"] for label, arm in arms.items()},
            captured=timings,
            backend_search=dict(offered=len(backend_records), attempted=min(args.backend_limit, len(backend_records)), declines=declines),
            numerics="FP64 oracle; NaN overwrite, changed-input replay, restored-input post-timing check passed",
        )
    finally:
        for capture, _, _ in captures.values():
            capture.reset()
        captures.clear()
        arms.clear()
        cudnn.destroy_handle(handle)
        if original_optin is None:
            os.environ.pop("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", None)
        else:
            os.environ["CUDNN_FRONTEND_ENABLE_FROST_ENGINES"] = original_optin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--grid", type=Path, default=Path(__file__).with_name("low_channel_validation.json"))
    parser.add_argument("--case", help="single public case id for a smoke run")
    parser.add_argument("--samples", type=positive, default=11)
    parser.add_argument("--iterations", type=positive, default=50)
    parser.add_argument("--warmup", type=positive, default=10)
    parser.add_argument("--all-configs", action="store_true", help="offline training only: time every legal configuration")
    parser.add_argument("--backend-limit", type=positive, default=32)
    parser.add_argument("--workspace-limit-mib", type=positive, default=1024)
    parser.add_argument("--shards", type=positive, default=1)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("shard must be in [0, shards)")
    grid = json.loads(args.grid.read_text())
    cases = grid["cases"]
    if not cases or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("expected nonempty public grid with unique case ids")
    if args.all_configs and grid["split"] != "training":
        parser.error("configuration fitting is restricted to the training grid")
    if args.case:
        cases = [case for case in cases if case["id"] == args.case]
        if not cases:
            parser.error("unknown case")
    cases = cases[args.shard :: args.shards]
    if not cases:
        parser.error("empty shard")
    import torch
    import cudnn

    before = provenance(cudnn, torch, benchmark_path=__file__)
    if tuple(before["compute_capability"]) not in ((10, 0), (10, 3), (10, 7)):
        raise RuntimeError("low-channel benchmark requires SM100, SM103 or SM107")
    sources = source_identity()
    result = dict(
        complete=False,
        provenance=before,
        source_sha256=sources,
        grid_sha256=hashlib.sha256(args.grid.read_bytes()).hexdigest(),
        split=grid["split"],
        settings={key: value for key, value in vars(args).items() if key not in ("output", "grid")},
        cases=[],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    for case in cases:
        result["cases"].append(measure_case(case, args, cudnn, torch))
        write_json(args.output, result)
        print(case["id"], {cache: result["cases"][-1]["captured"][cache]["on_speedup"] for cache in ("warm", "flushed")}, flush=True)
    after = provenance(cudnn, torch, benchmark_path=__file__)
    for key in ("source_revision", "source_diff_sha256", "cudnn_module", "dsl_distributions", "native_extensions"):
        if before[key] != after[key]:
            raise RuntimeError(f"provenance changed during measurement: {key}")
    if sources != source_identity():
        raise RuntimeError("source contents changed during measurement")
    result["summary"] = {cache: summarize_cases(result["cases"], cache) for cache in ("warm", "flushed")}
    result["complete"] = True
    write_json(args.output, result)
    print(json.dumps(result["summary"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
