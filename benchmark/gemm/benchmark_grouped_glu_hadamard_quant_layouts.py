# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Paired NVFP4 grouped GEMM + SwiGLU + Hadamard + quantization timings.

Compare interleave32/default, gate_then_up/default, and gate_then_up/explicit
1CTA using identical quantized inputs. Both output normalization constants are
one: second-level scaling is disabled for these forward activation outputs.
There is no backward or Transformer Engine measurement in this benchmark.

Run from an environment with the checkout's cuDNN FE and test dependencies:
    python benchmark/gemm/benchmark_grouped_glu_hadamard_quant_layouts.py --json results.json
Add ``--m 1024 256`` for a smaller per-expert token count as well. Timing covers
fixed-output class execution, including required GPU descriptor/setup work and
the fused quantization. Each CUDA Graph contains ``--replays`` executions;
one replay is timed per sample and divided by that execution count. This keeps
CPU replay dispatch between executions outside the measurement. Allocation,
JIT, input conversion, reference checks, routing, and FC2 are also excluded.
"""

import argparse
import gc
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys

PATHS = {
    "interleaved_32_default_2cta": ("interleaved_32", None, 2),
    "gate_then_up_default_2cta": ("gate_then_up", None, 2),
    "gate_then_up_explicit_1cta": ("gate_then_up", 128, 1),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def distribution(samples):
    assert samples and all(math.isfinite(value) and value > 0 for value in samples)
    ordered = sorted(samples)

    def percentile(q):
        position = (len(ordered) - 1) * q
        left = int(position)
        right = min(left + 1, len(ordered) - 1)
        return ordered[left] + (position - left) * (ordered[right] - ordered[left])

    return dict(median=statistics.median(samples), p10=percentile(0.1), p90=percentile(0.9), samples=samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--storage", choices=("both", "packed", "discrete"), default="both")
    parser.add_argument("--groups", type=int, default=32)
    parser.add_argument("--m", type=int, nargs="+", default=[1024], help="Token counts per expert; multiples of 256")
    parser.add_argument("--n", type=int, default=4096, help="FC1 output width before SwiGLU")
    parser.add_argument("--k", type=int, default=7168)
    parser.add_argument("--rounds", type=int, default=21)
    parser.add_argument("--replays", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=12)
    parser.add_argument("--order-seed", type=int, default=401)
    parser.add_argument("--collect-only", action="store_true")
    options = parser.parse_args()
    if min(options.groups, options.n, options.k, options.rounds, options.replays, options.warmup, *options.m) < 1:
        parser.error("Dimensions and timing counts must be positive")
    if options.n % 256 or options.k % 64 or any(m % 256 for m in options.m):
        parser.error("N and M must be divisible by 256, and K by 64")
    storages = ("packed", "discrete") if options.storage == "both" else (options.storage,)
    matrix = [dict(G=options.groups, M=m, N=options.n, K=options.k, storage=storage) for m in options.m for storage in storages]
    if options.collect_only:
        print(json.dumps(dict(matrix=matrix, paths=PATHS, gpu_execution=False), indent=2))
        return

    source = Path(__file__).resolve().parents[2]
    options.json = options.json.resolve()
    if options.json.exists():
        parser.error("Use a new JSON output path")
    options.json.parent.mkdir(parents=True, exist_ok=True)
    ptx_dir = options.json.parent / (options.json.stem + "-ptx")
    ptx_dir.mkdir(exist_ok=True)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ["CUTE_DSL_KEEP_PTX"] = "1"
    # Editable finders take precedence over sys.path; select this checkout before
    # the first import rather than silently measuring another editable install.
    for finder in sys.meta_path:
        mapping = getattr(sys.modules.get(getattr(finder, "__module__", "")), "MAPPING", {})
        if "cudnn" in mapping:
            mapping["cudnn"] = str(source / "python/cudnn")
    sys.path.insert(0, str(source / "python"))
    sys.path.insert(0, str(source / "test/python"))

    import torch
    import cudnn
    import cutlass.cute as cute
    from determinism_utils import assert_bitwise, runtime
    from gemm.cutedsl.test_grouped_gemm_glu_branch_layout import canonicalize_c, make_problem, unpack_fp4
    from gemm.cutedsl.test_grouped_gemm_glu_hadamard_quant_gate_then_up import kwargs_for
    from gemm.cutedsl.test_grouped_gemm_glu_hadamard_quant import _check_colwise_rht, _check_nvfp4_output, _rht_ref

    assert Path(cudnn.__file__).resolve() == source / "python/cudnn/__init__.py", cudnn.__file__
    assert torch.cuda.is_available() and torch.cuda.get_device_capability() in ((10, 0), (10, 3)), "Requires SM100/103"
    files = sorted((source / "python/cudnn/gemm/cutedsl").rglob("*.py"))
    files += [source / "python/cudnn/api_base.py", Path(__file__).resolve()]
    files += sorted((source / "test/python/gemm/cutedsl").glob("test_grouped_gemm_glu*.py"))
    files += [source / "test/python/determinism_utils.py", source / "test/python/test_utils.py"]

    def source_hashes():
        return {str(path.relative_to(source)): digest(path) for path in files}

    hashes = source_hashes()
    report = dict(
        status="running",
        metadata=dict(
            source=str(source),
            head=subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip(),
            git_status=subprocess.check_output(["git", "--no-optional-locks", "-C", str(source), "status", "--short"], text=True).strip(),
            cudnn=cudnn.__file__,
            binding=cudnn._pybind_module.__file__,
            binding_sha256=digest(Path(cudnn._pybind_module.__file__)),
            runtime=runtime(),
            job=os.environ.get("SLURM_JOB_ID"),
            hostname=os.uname().nodename,
            matrix=matrix,
            rounds=options.rounds,
            replays=options.replays,
            executions_per_graph=options.replays,
            warmup=options.warmup,
            graph_warmup_replays=math.ceil(options.warmup / options.replays),
            order_seed=options.order_seed,
            input_seed=401,
            timing="CUDA events around one repeated-node graph replay per sample, divided by executions_per_graph; all three paths adjacent in random order each round",
            scope="fixed-output API GPU work including descriptor setup and fused quantization; excludes allocation/JIT/conversion/routing/FC2",
            mode="D FP4 + columnwise RHT FP4; norm_const=rht_norm_const=1; no bias; forward only",
            flop_count="2*G*M*N*K; GEMM-equivalent throughput, measured time includes fused epilogue and API GPU work",
            main_shape="DeepSeek-V3 EP8/TP1, 4K tokens/rank, top8 balanced: G32/M1024/N4096/K7168",
        ),
        source_sha256=hashes,
        compiles=[],
        qualification=[],
        measurements=[],
    )

    def save():
        options.json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    label = "initialization"
    original_compile = cute.compile

    def compile_observed(*args, **kwargs):
        compiled = original_compile(*args, **kwargs)
        ptx = getattr(compiled, "__ptx__", None) or ""
        path = ptx_dir / f"kernel-{len(report['compiles']):03d}.ptx"
        path.write_text(ptx)
        attributes = {}
        for name in ("glu_layout", "use_2cta_instrs", "mma_tiler", "cluster_shape_mn", "num_ab_stage", "threads_per_cta"):
            if hasattr(args[0], name):
                value = getattr(args[0], name)
                try:
                    json.dumps(value)
                except TypeError:
                    value = str(value)
                attributes[name] = value
        report["compiles"].append(
            dict(
                label=label,
                ptx=str(path),
                sha256=digest(path),
                kernel=type(args[0]).__name__,
                attributes=attributes,
                mma_cta_groups=sorted({int(group) for group in re.findall(r"tcgen05\.mma(?:\.[\w]+)*\.cta_group::([12])", ptx)}),
            )
        )
        return compiled

    def prepare(problem, storage, name):
        layout, explicit_tile, expected_cta = PATHS[name]
        kwargs, owners = kwargs_for(problem, "col_fp4", discrete=storage == "discrete", layout=layout)
        kwargs.update(bias_tensor=None, norm_const=1.0, rht_norm_const=1.0)
        kwargs.pop("mma_tiler_mn", None)
        kwargs.pop("cluster_shape_mn", None)
        if explicit_tile is not None:
            kwargs.update(mma_tiler_mn=(explicit_tile, 256), cluster_shape_mn=(1, 1))
        start = len(report["compiles"])
        outputs = cudnn.grouped_gemm_glu_hadamard_quant_wrapper_sm100(**kwargs)
        operands = {**kwargs, **{key: value for key, value in outputs.items() if value is not None}}
        samples = {"sample_" + key.removesuffix("_tensor"): value for key, value in operands.items()}
        cls = cudnn.GroupedGemmGluHadamardQuantSm100
        parameters = inspect.signature(cls).parameters
        init = {key: kwargs[key] for key in parameters if key in kwargs}
        for key, parameter in parameters.items():
            if key.startswith("sample_"):
                if key in samples:
                    init[key] = samples[key]
                elif parameter.default is inspect.Parameter.empty:
                    init[key] = None
        if storage == "discrete":
            init.update(num_experts=len(problem[-1]), b_shape=(problem[1].shape[1], 2 * problem[1].shape[2]), b_dtype=problem[1].dtype)
        api = cls(**init)
        assert api.check_support(), name
        api.compile()
        arguments = {key: operands[key] for key in inspect.signature(api.execute).parameters if key in operands}

        def run():
            api.execute(**arguments)

        run()
        torch.cuda.synchronize()
        ids = list(range(start, len(report["compiles"])))
        cta_groups = sorted({group for index in ids for group in report["compiles"][index]["mma_cta_groups"]})
        assert cta_groups == [expected_cta], (name, cta_groups, "Actual PTX CTA group must match the measured path")
        launch = dict(
            explicit_launch_kwargs={key: kwargs[key] for key in ("mma_tiler_mn", "cluster_shape_mn") if key in kwargs},
            resolved_tile=list(api.mma_tiler_mn),
            resolved_cluster=list(api.cluster_shape_mn),
            actual_mma_cta_groups=cta_groups,
            actual_2cta=cta_groups == [2],
            compile_ids=ids,
        )
        return dict(run=run, outputs=outputs, owners=owners, api=api, arguments=arguments, layout=layout, launch=launch)

    def snapshot(item):
        result = {}
        for name, value in item["outputs"].items():
            if value is None:
                continue
            if name == "c_tensor" and item["layout"] == "interleaved_32":
                value = canonicalize_c(value[:, :, 0]).unsqueeze(-1)
            # Every E2M1 bit pattern is finite; retain packed bytes for comparison.
            if value.dtype == torch.float4_e2m1fn_x2:
                value = value.view(torch.uint8)
            else:
                assert torch.isfinite(value.float()).all(), name
            result[name] = value.detach().clone()
        return result

    def small_reference(problem, item):
        inputs, b, sb, sa, counts = problem
        a_float = unpack_fp4(inputs["a_tensor"]) * sa[0].float().repeat_interleave(16, dim=1)
        b_float = unpack_fp4(b) * sb.float().repeat_interleave(16, dim=2)
        c = snapshot(item)["c_tensor"][:, :, 0]
        f, start = b.shape[1] // 2, 0
        d_ref = torch.empty((a_float.shape[0], f), device=b.device)
        for expert, count in enumerate(counts):
            end = start + count
            if count:
                pre = (a_float[start:end].double() @ b_float[expert].double().t()) * inputs["alpha_tensor"][expert].double()
                torch.testing.assert_close(c[start:end].float(), pre.float(), atol=0.005, rtol=0.01)
                d_ref[start:end] = (torch.nn.functional.silu(pre[:, :f]) * pre[:, f:] * inputs["prob_tensor"][start:end, None]).float()
            start = end
        out = item["outputs"]
        _check_nvfp4_output(unpack_fp4(out["d_tensor"][:, :, 0]), out["sfd_tensor"], d_ref, 1.0, "D")
        rht = _rht_ref(d_ref.unsqueeze(-1), rowwise=False)
        _check_colwise_rht({"aligned_group_m_list": counts}, out, rht.cpu(), 1.0, None)

    cute.compile = compile_observed
    graphs = {}
    save()
    try:
        for storage in storages:
            problem = make_problem(f=128, k=512, counts=(256, 0, 512), precision="nvfp4")
            for name in PATHS:
                label = f"reference/{storage}/{name}"
                item = prepare(problem, storage, name)
                small_reference(problem, item)
                report["qualification"].append(dict(storage=storage, path=name, independent_reference_passed=True, launch=item["launch"]))
                del item
            del problem
            save()

        rng = random.Random(options.order_seed)
        for shape in matrix:
            storage, m = shape["storage"], shape["M"]
            problem = make_problem(f=options.n // 2, k=options.k, counts=(m,) * options.groups, precision="nvfp4")
            prepared = {}
            for name in PATHS:
                label = f"benchmark/{storage}/M{m}/{name}"
                prepared[name] = prepare(problem, storage, name)
            expected = snapshot(prepared["interleaved_32_default_2cta"])
            for name, item in prepared.items():
                assert_bitwise(snapshot(item), expected, f"{label}/{name}/before")
                for _ in range(options.warmup):
                    item["run"]()
            torch.cuda.synchronize()
            graphs = {}
            for name, item in prepared.items():
                graph = torch.cuda.CUDAGraph()
                graphs[name] = graph
                with torch.cuda.graph(graph):
                    for _ in range(options.replays):
                        item["run"]()
            for graph in graphs.values():
                for _ in range(math.ceil(options.warmup / options.replays)):
                    graph.replay()
            torch.cuda.synchronize()
            samples, orders = {name: [] for name in PATHS}, []
            for _ in range(options.rounds):
                order = list(PATHS)
                rng.shuffle(order)
                orders.append(order)
                for name in order:
                    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    begin.record()
                    graphs[name].replay()
                    end.record()
                    end.synchronize()
                    samples[name].append(begin.elapsed_time(end) * 1000 / options.replays)
            for name, item in prepared.items():
                assert_bitwise(snapshot(item), expected, f"{label}/{name}/after")
            flops = 2 * options.groups * m * options.n * options.k
            baseline = samples["interleaved_32_default_2cta"]
            report["measurements"].append(
                dict(
                    shape=shape,
                    gemm_flops=flops,
                    output_comparison="Canonicalized C and all live outputs byte-identical across paths before and after timing",
                    launch={name: item["launch"] for name, item in prepared.items()},
                    round_orders=orders,
                    graph_device_us={name: distribution(values) for name, values in samples.items()},
                    gemm_equivalent_tflops={name: distribution([flops / (value * 1e6) for value in values]) for name, values in samples.items()},
                    paired_latency_ratio_to_interleaved_32={name: distribution([a / b for a, b in zip(values, baseline)]) for name, values in samples.items()},
                )
            )
            save()
            for graph in graphs.values():
                graph.reset()
            graphs.clear()
            del graph, prepared, item, expected, problem
            gc.collect()
            torch.cuda.empty_cache()
        report["status"] = "complete"
    except BaseException as error:
        report.update(status="failed", failure=dict(type=type(error).__name__, message=str(error)))
        raise
    finally:
        cute.compile = original_compile
        report["source_unchanged"] = source_hashes() == hashes
        if not report["source_unchanged"]:
            report["status"] = "failed"
        save()
        for graph in graphs.values():
            graph.reset()
    assert report["source_unchanged"], "Source changed during measurement"


if __name__ == "__main__":
    main()
