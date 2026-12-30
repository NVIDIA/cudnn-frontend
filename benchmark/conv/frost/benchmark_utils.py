# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared infrastructure for the Frost convolution sweep benchmarks."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import fnmatch
import getpass
import os
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import cudnn
import torch

from cudnn.conv.frost.tile_config import ConvTileConfig, by_name
from cudnn.engines.engine_ids import is_backend_engine

_L2_BYTES_FALLBACK = 126 * 1024 * 1024  # only when the device cannot report its own L2 size
_AUTO_POOL_BUDGET_BYTES = 4 * 1024 * 1024 * 1024
_AUTO_NBUF_CAP = 1024


def _l2_bytes() -> int:
    """L2 size of the benchmark device, so the rotation pool stays larger than that cache."""
    try:
        return int(torch.cuda.get_device_properties(torch.cuda.current_device()).L2_cache_size)
    except (AttributeError, RuntimeError):
        return _L2_BYTES_FALLBACK


@dataclass(frozen=True)
class ConvShape:
    n: int
    c: int
    d: int
    h: int
    w: int
    k: int
    t: int
    r: int
    s: int

    @classmethod
    def parse(cls, text: str) -> "ConvShape":
        try:
            values = tuple(int(value.strip()) for value in text.split(","))
        except ValueError as exc:
            raise argparse.ArgumentTypeError("--shape must contain integers") from exc
        if len(values) != 9:
            raise argparse.ArgumentTypeError("--shape must be N,C,D,H,W,K,T,R,S (nine values)")
        if any(value <= 0 for value in values):
            raise argparse.ArgumentTypeError("all --shape extents must be positive")
        return cls(*values)

    def __str__(self) -> str:
        return ",".join(str(value) for value in (self.n, self.c, self.d, self.h, self.w, self.k, self.t, self.r, self.s))


@dataclass(frozen=True)
class KernelStats:
    name: str
    total_ms: float
    instances: int


@dataclass(frozen=True)
class BenchmarkResult:
    name: str
    elapsed_ms: float
    stats: tuple[KernelStats, ...] = ()
    error: str = ""


def frost_conv_unsupported_reason() -> Optional[str]:
    """Why the FROST conv engines cannot serve the current GPU, or ``None``: they
    compile for SM100 and SM103 only."""
    major, minor = torch.cuda.get_device_capability()
    if (major, minor) not in ((10, 0), (10, 3)):
        return f"FROST conv needs an SM100 or SM103 GPU; found SM{major}{minor}, skipping."
    return None


def select_tile_configs(spec: Optional[str], heuristic_config: str, configs: Sequence[ConvTileConfig]) -> list[str]:
    """Resolve ``--configs`` into compatible catalog names in catalog order."""
    config_by_name = {config.name: config for config in configs}
    if spec is None or spec.strip().lower() == "all":
        return list(config_by_name)
    if spec.strip().lower() == "default":
        return [heuristic_config]

    selected = []
    for token in (value.strip() for value in spec.split(",")):
        if not token:
            continue
        if token.lower() == "default":
            selected.append(heuristic_config)
            continue
        if any(char in token for char in "*?["):
            matches = [name for name in config_by_name if fnmatch.fnmatchcase(name, token)]
            if not matches:
                raise ValueError(f"--configs pattern {token!r} matched no convolution tile config")
            selected.extend(matches)
            continue
        try:
            config = by_name(token)
        except (KeyError, ValueError) as exc:
            raise ValueError(f"unknown convolution tile config {token!r}") from exc
        if config.name not in config_by_name:
            raise ValueError(f"convolution tile config {token!r} is not sweepable for this shape")
        selected.append(config.name)
    if not selected:
        raise ValueError("--configs selected no convolution tile configs")
    return list(dict.fromkeys(selected))


def triplet(text: str) -> tuple[int, int, int]:
    try:
        values = tuple(int(value.strip()) for value in text.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected three comma-separated integers") from exc
    if len(values) != 3:
        raise argparse.ArgumentTypeError("expected three comma-separated integers")
    return values


def output_spatial(
    shape: ConvShape,
    pre_padding: tuple[int, int, int],
    post_padding: tuple[int, int, int],
    stride: tuple[int, int, int],
    dilation: tuple[int, int, int],
) -> tuple[int, int, int]:
    out = tuple(
        (image + lower + upper - dil * (filt - 1) - 1) // step + 1
        for image, filt, lower, upper, step, dil in zip(
            (shape.d, shape.h, shape.w),
            (shape.t, shape.r, shape.s),
            pre_padding,
            post_padding,
            stride,
            dilation,
        )
    )
    if any(value <= 0 for value in out):
        raise ValueError(f"convolution parameters produce an invalid output shape {out}")
    return out


def channels_last_stride(shape: Sequence[int]) -> tuple[int, ...]:
    """Return a compact NDHWC physical stride for a logical NCDHW shape."""
    _n, c, d, h, w = shape
    return (c * d * h * w, 1, h * w * c, w * c, c)


def resolve_nbuf(spec: str, per_set_bytes: int) -> int:
    if spec.strip().lower() != "auto":
        try:
            return max(1, int(spec))
        except ValueError as exc:
            raise ValueError("--rotate-buffers must be 'auto' or a positive integer") from exc

    nbuf = max(2, -(-int(1.5 * _l2_bytes()) // per_set_bytes))
    budget = _AUTO_POOL_BUDGET_BYTES
    if torch.cuda.is_available():
        free, _total = torch.cuda.mem_get_info()
        budget = min(budget, free // 2)
    return max(1, min(nbuf, max(1, budget // per_set_bytes), _AUTO_NBUF_CAP))


def build_cudnn_plan(graph):
    """Build the first usable native cuDNN plan, excluding OSS delegates."""
    graph.validate()
    graph.build_operation_graph()
    graph.create_execution_plans([cudnn.heur_mode.A])

    candidates = [i for i, plan in enumerate(graph.plans) if is_backend_engine(plan.engine_id) and plan.cpp_index is not None]
    if not candidates:
        names = [graph.get_plan_name_at_index(i) for i in range(len(graph.plans))]
        raise RuntimeError(f"no cudnn plan is available; graph plans: {names}")

    print("available plans:", [graph.get_plan_name_at_index(i) for i in candidates])
    failures = []
    for index in candidates:
        name = graph.get_plan_name_at_index(index)
        try:
            graph.select_plan(index)
            graph.check_support()
            graph.build_plans()
            workspace = torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
            return workspace, name
        except (NotImplementedError, cudnn.cudnnGraphNotSupportedError) as exc:
            failures.append(f"{name}: {exc}")
    raise RuntimeError(f"no cudnn plan could be built: {'; '.join(failures)}")


def parse_nsys_stats(text: str) -> list[KernelStats]:
    lines = text.splitlines()
    header_index = None
    columns = None
    for index, line in enumerate(lines):
        row = next(csv.reader([line]), [])
        if "Name" in row and "Instances" in row and any(re.fullmatch(r"Total Time \(\w+\)", column) for column in row):
            header_index, columns = index, row
            break
    if header_index is None or columns is None:
        raise RuntimeError("could not find the cuda_gpu_kern_sum CSV header in nsys output")

    total_index = next(i for i, column in enumerate(columns) if re.fullmatch(r"Total Time \(\w+\)", column))
    instances_index = columns.index("Instances")
    name_index = columns.index("Name")
    unit = re.fullmatch(r"Total Time \((\w+)\)", columns[total_index]).group(1)
    per_ms = {"ns": 1e6, "us": 1e3, "ms": 1.0, "s": 1e-3}.get(unit)
    if per_ms is None:
        raise RuntimeError(f"unsupported nsys time unit {unit!r}")

    stats = []
    for row in csv.reader(lines[header_index + 1 :]):
        if len(row) <= max(total_index, instances_index, name_index):
            continue
        try:
            total_ms = float(row[total_index].replace(",", "")) / per_ms
            instances = int(row[instances_index].replace(",", ""))
        except ValueError:
            continue
        stats.append(KernelStats(row[name_index], total_ms, instances))
    if not stats:
        raise RuntimeError("nsys captured no CUDA kernels")
    return stats


def _report_tag(implementation: str, tile_config: Optional[str]) -> str:
    if tile_config is None:
        return implementation
    return f"{implementation}_{re.sub(r'[^A-Za-z0-9_.-]', '_', tile_config)}"


@contextmanager
def _report_prefix(script: str, output: Optional[str], implementation: str, tile_config: Optional[str] = None):
    tag = _report_tag(implementation, tile_config)
    stem = os.path.splitext(os.path.basename(script))[0]
    with tempfile.TemporaryDirectory(prefix=f"{stem}_{tag}_") as workdir:
        if output is None:
            yield os.path.join(workdir, "report"), workdir
            return

        base = os.path.abspath(os.path.expanduser(output))
        if base.endswith(".nsys-rep"):
            base = base[: -len(".nsys-rep")]
        report_prefix = f"{base}_{tag}"
        os.makedirs(os.path.dirname(report_prefix), exist_ok=True)
        yield report_prefix, workdir


def profile(
    script: str,
    implementation: str,
    args,
    shape: ConvShape,
    nbuf: int,
    tile_config: Optional[str] = None,
    extra_inner: Sequence[str] = (),
) -> list[KernelStats]:
    nsys = "/usr/local/bin/nsys" if os.path.exists("/usr/local/bin/nsys") else shutil.which("nsys")
    if nsys is None:
        raise RuntimeError("nsys not found; install Nsight Systems to run this benchmark")

    inner = [
        sys.executable,
        "-u",
        os.path.abspath(script),
        "--_nsys-worker",
        "--_implementation",
        implementation,
        "--shape",
        str(shape),
        "--pre-padding",
        ",".join(map(str, args.pre_padding)),
        "--post-padding",
        ",".join(map(str, args.post_padding)),
        "--stride",
        ",".join(map(str, args.stride)),
        "--dilation",
        ",".join(map(str, args.dilation)),
        "--warmup",
        str(args.warmup),
        "--iters",
        str(args.iters),
        "--rotate-buffers",
        str(nbuf),
    ]
    if getattr(args, "check_correctness", False):
        inner += ["--check-correctness"]
    if tile_config is not None:
        inner += ["--_tile-config", tile_config]
    if extra_inner:
        inner += list(extra_inner)

    with _report_prefix(script, args.output, implementation, tile_config) as (report_prefix, workdir):
        profile_command = [
            nsys,
            "profile",
            "-o",
            report_prefix,
            "--force-overwrite=true",
            "--capture-range=cudaProfilerApi",
            "--capture-range-end=stop",
            "--cuda-um-cpu-page-faults=false",
            "--cuda-um-gpu-page-faults=false",
            "--trace=cuda",
            *inner,
        ]
        print(f"  + {shlex.join(profile_command)}", flush=True)
        env = os.environ.copy()
        base_tmp = env.get("TMPDIR") or tempfile.gettempdir()
        user = env.get("USER") or env.get("USERNAME") or getpass.getuser()
        env.setdefault("CUTE_DSL_CACHE_DIR", os.path.join(base_tmp, user, "cutlass_python_cache"))
        # Give each nsys invocation its own TMPDIR so its SessionManager teardown
        # ($TMPDIR/nvidia/nsight_systems) cannot delete another concurrent session's
        # quadd_session_* directory on a shared filesystem.
        env["TMPDIR"] = env["TMP"] = env["TEMP"] = workdir

        if args.verbose:
            result = subprocess.run(profile_command, stdout=None, stderr=subprocess.PIPE, text=True, env=env)
        else:
            result = subprocess.run(profile_command, capture_output=True, text=True, env=env)
        if result.returncode != 0:
            label = tile_config or implementation
            raise RuntimeError(
                f"nsys profile for {label} exited {result.returncode}\n" f"stdout:\n{'See above' if args.verbose else result.stdout}\nstderr:\n{result.stderr}"
            )

        stats_command = [
            nsys,
            "stats",
            "--report",
            "cuda_gpu_kern_sum",
            "--format",
            "csv",
            "--force-export=true",
            report_prefix + ".nsys-rep",
        ]
        result = subprocess.run(stats_command, capture_output=True, text=True, env=env)
        if result.returncode != 0:
            raise RuntimeError(f"nsys stats for {implementation} exited {result.returncode}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}")
        if args.output is not None:
            print(f"  [saved nsys report: {report_prefix}.nsys-rep]")
        return parse_nsys_stats(result.stdout)


def print_kernel_breakdown(implementation: str, stats: Sequence[KernelStats], iters: int) -> None:
    print(f"\n  {implementation} captured kernels:")
    for item in sorted(stats, key=lambda value: value.total_ms, reverse=True):
        name = item.name if len(item.name) <= 96 else item.name[:93] + "..."
        print(f"    {item.total_ms / iters:8.4f} ms/iteration  {item.instances:4d} launches  {name}")


def make_parser(description: str, default_shape: str, configs_help: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--shape", type=ConvShape.parse, default=ConvShape.parse(default_shape), help="N,C,D,H,W,K,T,R,S")
    parser.add_argument("--pre-padding", type=triplet, default=(0, 0, 0), help="lower D,H,W padding (default: 0,0,0)")
    parser.add_argument("--post-padding", type=triplet, default=(0, 0, 0), help="upper D,H,W padding (default: 0,0,0)")
    parser.add_argument("--stride", type=triplet, default=(1, 1, 1), help="D,H,W stride (default: 1,1,1)")
    parser.add_argument("--dilation", type=triplet, default=(1, 1, 1), help="D,H,W dilation (default: 1,1,1)")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--configs", default="all", metavar="CONFIGS", help=configs_help)
    parser.add_argument(
        "--rotate-buffers",
        default="auto",
        metavar="N",
        help="number of independent tensor sets to rotate; 'auto' makes the pool larger than L2 (default: auto)",
    )
    parser.add_argument(
        "-o",
        "--output",
        metavar="PREFIX",
        help="keep PREFIX_cudnn.nsys-rep and one PREFIX_frost_CONFIG_*.nsys-rep per tile (default: temporary reports)",
    )
    parser.add_argument("--_nsys-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--_implementation", choices=("frost", "cudnn"), help=argparse.SUPPRESS)
    parser.add_argument("--_tile-config", help=argparse.SUPPRESS)
    parser.add_argument("-v", "--verbose", action="store_true", help="Print worker output, kernel timings, and full failure diagnostics")
    return parser


def validate_args(args) -> None:
    if args.warmup < 0:
        raise SystemExit("--warmup must be non-negative")
    if args.iters <= 0:
        raise SystemExit("--iters must be positive")
    if any(value < 0 for value in (*args.pre_padding, *args.post_padding)):
        raise SystemExit("padding values must be non-negative")
    if any(value <= 0 for value in (*args.stride, *args.dilation)):
        raise SystemExit("stride and dilation values must be positive")
    if args._nsys_worker and args._implementation is None:
        raise SystemExit("internal worker mode requires --_implementation")
    if args._nsys_worker and args._implementation == "frost" and args._tile_config is None:
        raise SystemExit("internal Frost worker mode requires --_tile-config")


def run_sweep(
    script: str,
    args,
    shape: ConvShape,
    nbuf: int,
    config_names: Sequence[str],
    flops: int,
    *,
    allow_missing_cudnn: bool = False,
) -> int:
    """Profile the native baseline and every selected Frost tile, then report."""
    cudnn_ms = None
    try:
        cudnn_stats = profile(script, "cudnn", args, shape, nbuf)
        cudnn_ms = sum(item.total_ms for item in cudnn_stats) / args.iters
        print_kernel_breakdown("cuDNN", cudnn_stats, args.iters)
    except RuntimeError as exc:
        if not allow_missing_cudnn:
            raise
        if args.verbose:
            print(str(exc), file=sys.stderr, flush=True)
        lines = [line.strip() for line in str(exc).splitlines() if line.strip()]
        message = lines[-1] if lines else type(exc).__name__
        print(f"  [native cuDNN baseline unavailable: {message[:160]}]", flush=True)

    frost_results: list[BenchmarkResult] = []
    for index, config_name in enumerate(config_names, start=1):
        print(f"\n  [{index:02d}/{len(config_names):02d}] profiling {config_name}", flush=True)
        try:
            stats = profile(script, "frost", args, shape, nbuf, tile_config=config_name)
            elapsed_ms = sum(item.total_ms for item in stats) / args.iters
            result = BenchmarkResult(config_name, elapsed_ms, tuple(stats))
            if args.verbose:
                print_kernel_breakdown(config_name, stats, args.iters)
        except RuntimeError as exc:
            if args.verbose:
                print(str(exc), file=sys.stderr, flush=True)
            lines = [line.strip() for line in str(exc).splitlines() if line.strip()]
            message = lines[-1] if lines else type(exc).__name__
            result = BenchmarkResult(config_name, float("inf"), error=message[:160])
            print(f"  [failed: {result.error}]", flush=True)
        frost_results.append(result)

    successful = sorted((result for result in frost_results if not result.error), key=lambda result: result.elapsed_ms)
    failed = [result for result in frost_results if result.error]
    ordered = successful + failed
    width = max(18, min(96, max(len(result.name) for result in frost_results)))
    rule = "=" * (width + (43 if cudnn_ms is not None else 26))
    print("\n" + rule)
    if cudnn_ms is not None:
        print(f"  {'configuration':{width}s} {'TFLOPS':>10s} {'kernel ms':>11s} {'vs cuDNN':>10s}")
    else:
        print(f"  {'configuration':{width}s} {'TFLOPS':>10s} {'kernel ms':>11s}")
    print(rule)
    if cudnn_ms is not None:
        cudnn_tflops = flops / (cudnn_ms * 1e-3) / 1e12
        print(f"  {'cuDNN backend':{width}s} {cudnn_tflops:10.2f} {cudnn_ms:11.4f} {1.0:9.2f}x")
    for result in ordered:
        if result.error:
            suffix = f"  ERR {result.error}" if cudnn_ms is not None else f" ERR {result.error}"
            print(f"  {result.name:{width}s} {'':>10s} {'':>11s}{suffix}")
            continue
        tflops = flops / (result.elapsed_ms * 1e-3) / 1e12
        if cudnn_ms is not None:
            ratio = cudnn_ms / result.elapsed_ms
            print(f"  {result.name:{width}s} {tflops:10.2f} {result.elapsed_ms:11.4f} {ratio:9.2f}x")
        else:
            print(f"  {result.name:{width}s} {tflops:10.2f} {result.elapsed_ms:11.4f}")
    print(rule)

    if successful:
        best = successful[0]
        comparison = f", {cudnn_ms / best.elapsed_ms:.2f}x vs cuDNN" if cudnn_ms is not None else ""
        print(f"  best: {best.name} ({best.elapsed_ms:.4f} ms{comparison})")
        if failed:
            print(f"  failed configs: {len(failed)}/{len(frost_results)}")
        return 0
    print("  no Frost tile configuration completed successfully", file=sys.stderr)
    return 1


GRAD_DTYPES = {
    "bf16": (torch.bfloat16, cudnn.data_type.BFLOAT16),
    "fp16": (torch.float16, cudnn.data_type.HALF),
}


def frost_output_dtype(dtype_name: str):
    """Map CLI dtype name to its CuTeDSL output type lazily."""
    import cutlass

    return {"bf16": cutlass.BFloat16, "fp16": cutlass.Float16}[dtype_name]


@dataclass(frozen=True)
class GradCase:
    """One measured convolution-gradient shape with derived geometry."""

    name: str
    shape: ConvShape
    spatial: tuple[int, int, int]
    flops: int
    per_set_bytes: int


def build_grad_cases(args, *, flops_fn: Callable[[ConvShape, tuple[int, int, int]], int]) -> list[GradCase]:
    """Derive measured geometry, FLOPs, and buffer footprint for every requested shape."""
    item_size = GRAD_DTYPES[args.dtype][0].itemsize
    cases = []
    for index, shape in enumerate(args.shape, start=1):
        try:
            spatial = output_spatial(shape, args.pre_padding, args.post_padding, args.stride, args.dilation)
        except ValueError as exc:
            raise ValueError(f"--shape {shape}: {exc}") from exc
        flops = flops_fn(shape, spatial)
        x_elements = shape.n * shape.c * shape.d * shape.h * shape.w
        dy_elements = shape.n * shape.k * spatial[0] * spatial[1] * spatial[2]
        w_elements = shape.k * shape.c * shape.t * shape.r * shape.s
        per_set = item_size * (x_elements + dy_elements + w_elements)
        cases.append(GradCase(f"S{index}", shape, spatial, flops, per_set))
    return cases


def parse_tile_configs(spec: str) -> list[str]:
    """Parse and deduplicate comma-separated catalog tile config names."""
    names = []
    for name in (value.strip() for value in spec.split(",")):
        if not name:
            continue
        by_name(name)  # unknown names fail here, before any GPU work
        names.append(name)
    if not names:
        raise SystemExit("--configs selected no tile configuration")
    return list(dict.fromkeys(names))


def _shell(command: Sequence[str]) -> str:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception:  # noqa: BLE001 - context only, never fatal
        return ""


def _mhz(text: Optional[str]) -> Optional[int]:
    digits = "".join(character for character in (text or "") if character.isdigit())
    return int(digits) if digits else None


def _device_uuid(index: Optional[int] = None) -> str:
    """UUID of a visible device, as nvidia-smi prints it without its ``GPU-`` prefix."""
    index = torch.cuda.current_device() if index is None else index
    return str(getattr(torch.cuda.get_device_properties(index), "uuid", "") or "")


def _nvidia_smi_rows(fields: str) -> dict[str, list[str]]:
    """Query nvidia-smi fields per GPU, keyed by UUID; empty when nvidia-smi is unusable."""
    text = _shell(["nvidia-smi", f"--query-gpu=uuid,{fields}", "--format=csv,noheader,nounits"])
    rows = {}
    for line in text.splitlines():
        parts = [value.strip() for value in line.split(",")]
        if len(parts) > 1:
            rows[parts[0].removeprefix("GPU-")] = parts[1:]
    return rows


def _mhz_text(value: Optional[int]) -> str:
    return f"{value} MHz" if value is not None else "unknown"


def clock_status(args) -> dict:
    """SM clock of the benchmark device, and whether it matches the reference clock."""
    index = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(index)
    sm_clock, max_sm_clock, mem_clock = _nvidia_smi_rows("clocks.sm,clocks.max.sm,clocks.mem").get(_device_uuid(index), (None, None, None))
    device = {
        "index": index,
        "name": properties.name,
        "sm_clock_mhz": _mhz(sm_clock),
        "max_sm_clock_mhz": _mhz(max_sm_clock),
        "mem_clock_mhz": _mhz(mem_clock),
    }
    expected = args.expect_clock_mhz
    locked = None if not expected else device["max_sm_clock_mhz"] == expected
    return {"expected_sm_clock_mhz": expected, "locked": locked, "device": device}


def print_clock_status(clocks: dict) -> None:
    device = clocks["device"]
    print(
        f"  [clock: gpu{device['index']} {device['name']} sm={_mhz_text(device['sm_clock_mhz'])} "
        f"max_sm={_mhz_text(device['max_sm_clock_mhz'])} mem={_mhz_text(device['mem_clock_mhz'])}]"
    )
    if clocks["locked"] is False:
        expected = clocks["expected_sm_clock_mhz"]
        print(f"  [WARNING: max SM clock is not the {expected} MHz reference; lock the clock (nvidia-smi -lgc {expected},{expected}) for comparable runs]")
    elif clocks["locked"]:
        print(f"  [clock: max SM clock matches the {clocks['expected_sm_clock_mhz']} MHz reference]")


class ClockSampler:
    """Sample the benchmark device's SM clock and power while the benchmark runs.

    Nsight measures GPU kernel time, which says nothing about the clock the
    kernel ran at. On an unlocked GPU two measurements taken seconds apart can
    sit at different boost states, so every measurement records the clock it
    actually ran at. The window spans the whole nsys invocation (process start,
    JIT, the measured loop), so the peak sample is the clock the loop ran at.
    """

    def __init__(self, interval: float = 0.2) -> None:
        self.interval = interval
        self.uuid = _device_uuid()
        self.samples: list[tuple[float, Optional[int], Optional[float]]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="clock-sampler", daemon=True)

    def _sample(self) -> tuple[Optional[int], Optional[float]]:
        rows = _nvidia_smi_rows("clocks.sm,power.draw")
        # Report the device this process runs on, not whichever GPU nvidia-smi lists first.
        fields = rows.get(self.uuid, []) if self.uuid else next(iter(rows.values()), [])
        power = None
        if len(fields) > 1:
            try:
                power = float(fields[1])
            except ValueError:
                power = None
        return (_mhz(fields[0]) if fields else None), power

    def _run(self) -> None:
        while not self._stop.is_set():
            clock, power = self._sample()
            self.samples.append((time.monotonic(), clock, power))
            self._stop.wait(self.interval)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def window(self, start: float, end: float) -> dict:
        """Clock/power statistics over one measurement window."""
        window = [sample for sample in self.samples if start <= sample[0] <= end]
        if not window:
            return {}
        clocks = [clock for _, clock, _ in window if clock]
        powers = [power for _, _, power in window if power is not None]
        return {
            "samples": len(window),
            "sm_clock_mhz_mean": round(statistics.fmean(clocks)) if clocks else None,
            "sm_clock_mhz_min": min(clocks) if clocks else None,
            "sm_clock_mhz_max": max(clocks) if clocks else None,
            "power_w_mean": round(statistics.fmean(powers), 1) if powers else None,
        }


def tflops(flops: int, ms: float) -> float:
    return flops / (ms * 1e-3) / 1e12


def clock_text(record: Optional[dict]) -> str:
    value = ((record or {}).get("clock") or {}).get("sm_clock_mhz_max")
    return f"{value:6d}" if value else "     -"


def make_grad_parser(description: str, default_config: str) -> argparse.ArgumentParser:
    """Build the shared CLI parser for multi-shape FROST convolution-gradient benchmarks."""
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--shape",
        type=ConvShape.parse,
        action="append",
        required=True,
        metavar="N,C,D,H,W,K,T,R,S",
        help="shape to benchmark; repeat the flag to measure several shapes under the same padding, stride and dilation",
    )
    parser.add_argument("--pre-padding", type=triplet, default=(0, 0, 0), help="lower D,H,W padding (default: 0,0,0)")
    parser.add_argument("--post-padding", type=triplet, default=(0, 0, 0), help="upper D,H,W padding (default: 0,0,0)")
    parser.add_argument("--stride", type=triplet, default=(1, 1, 1), help="D,H,W stride (default: 1,1,1)")
    parser.add_argument("--dilation", type=triplet, default=(1, 1, 1), help="D,H,W dilation (default: 1,1,1)")
    parser.add_argument("--dtype", default="bf16", choices=tuple(GRAD_DTYPES), help="operand dtype (default: bf16)")
    parser.add_argument(
        "--configs",
        default=default_config,
        help=f"comma-separated tile config names (default: {default_config})",
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument(
        "--rotate-buffers",
        default="auto",
        metavar="N",
        help="number of independent tensor sets to rotate; 'auto' makes the pool larger than L2 (default: auto)",
    )
    parser.add_argument(
        "--expect-clock-mhz",
        type=int,
        default=None,
        help="max SM clock that --require-clock demands and reports when it is wrong (default: no reference clock)",
    )
    parser.add_argument("--require-clock", action="store_true", help="refuse to run unless the max SM clock equals --expect-clock-mhz")
    parser.add_argument(
        "-o",
        "--output",
        metavar="PREFIX",
        help="keep the nsys reports under PREFIX, one per shape and tile configuration (default: temporary reports)",
    )
    parser.add_argument("--check-correctness", action="store_true", help="check each FROST config against the cuDNN backend before timing")
    parser.add_argument("--_nsys-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--_implementation", choices=("frost", "cudnn"), help=argparse.SUPPRESS)
    parser.add_argument("--_tile-config", help=argparse.SUPPRESS)
    parser.add_argument("-v", "--verbose", action="store_true", help="print worker output, kernel breakdowns and full failures")
    return parser


def run_grad_worker(
    args,
    case: GradCase,
    nbuf: int,
    *,
    make_data: Callable,
    build_frost: Callable,
    build_cudnn: Callable,
    check_correctness: Callable,
) -> int:
    """Execute one nsys worker process: optional correctness check, warmup, and profiled loop."""
    torch_dtype, fe_dtype = GRAD_DTYPES[args.dtype]
    warmup_data = make_data(case, torch_dtype)

    if args._implementation == "frost":
        plan_name, execute = build_frost(args._tile_config, case, fe_dtype, args)
        if args.check_correctness:
            check_correctness(args, case, warmup_data, torch_dtype, fe_dtype)
    else:
        plan_name, execute = build_cudnn(case, fe_dtype, args)

    pool = [make_data(case, torch_dtype) for _ in range(nbuf)]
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


def print_grad_banner(title: str, clocks: dict, sampler: ClockSampler, args, cases: Sequence[GradCase], configs: Sequence[str]) -> bool:
    """Print benchmark header and return False if --require-clock refuses to proceed."""
    gpu_name = torch.cuda.get_device_name()
    cc = torch.cuda.get_device_capability()
    print(f"\n=== {title}, {args.dtype.upper()} ===")
    print(f"  [gpu: {gpu_name}, sm{cc[0]}{cc[1]}, {torch.cuda.device_count()} visible]")
    print_clock_status(clocks)
    print("  [timer: nsys cudaProfilerApi capture range, cuda_gpu_kern_sum; graph build/JIT/allocation/warmup excluded]")
    print(f"  [clock: sampled every {sampler.interval:.1f} s; the SM MHz column is the highest SM clock sampled during that measurement]")
    print(f"  [warmup: {args.warmup}; measured iterations: {args.iters}]")
    print("  [speedup: cuDNN kernel time / FROST kernel time]")
    print(f"  [{len(cases)} shape(s), {len(configs)} tile configuration(s)]")
    if args.check_correctness:
        print("  [correctness: each FROST config checked against the cuDNN backend before the capture range; a mismatch fails that config]")
    if args.require_clock and clocks["locked"] is not True:
        print(
            f"  [refusing to run: the max SM clock is not the {args.expect_clock_mhz} MHz reference. "
            f"Lock it with `nvidia-smi -lgc {args.expect_clock_mhz},{args.expect_clock_mhz}`, or drop --require-clock "
            f"to measure at the current clock]",
            file=sys.stderr,
        )
        return False
    return True


def print_grad_table(
    cases: Sequence[GradCase],
    configs: Sequence[str],
    cudnn_results: dict,
    per_config: dict,
    *,
    extra_column: Optional[tuple[str, str]] = None,
) -> None:
    """Print one FROST-versus-cuDNN table per tile configuration."""
    extra_hdr = f" {extra_column[0]:>7s}" if extra_column else ""
    header = f"  {'shape':6s}{extra_hdr} {'FROST µs':>10s} {'TFLOPS':>10s} {'cuDNN µs':>10s} {'TFLOPS':>10s} {'speedup':>8s} {'SM MHz':>7s}"
    rule = "=" * len(header)
    print("\n" + rule)
    for index, config_name in enumerate(configs):
        measured = per_config[config_name]
        if index:
            print()
        print(f"  {config_name}")
        print(header)
        for case in cases:
            frost = measured.get(case.name)
            if frost is None:
                blank_extra = f" {'':>7s}" if extra_column else ""
                print(f"  {case.name:6s}{blank_extra} {'FAILED':>10s}")
                continue
            extra_val = f" {frost[extra_column[1]]:7d}" if extra_column else ""
            frost_us = frost["kernel_ms"] * 1e3
            baseline = cudnn_results.get(case.name)
            if baseline is None:
                print(f"  {case.name:6s}{extra_val} {frost_us:10.1f} {frost['tflops']:10.2f} {'':>10s} {'':>10s} {'':>8s} {clock_text(frost)}")
            else:
                base_us = baseline["kernel_ms"] * 1e3
                print(
                    f"  {case.name:6s}{extra_val} {frost_us:10.1f} {frost['tflops']:10.2f} "
                    f"{base_us:10.1f} {baseline['tflops']:10.2f} {baseline['kernel_ms'] / frost['kernel_ms']:7.2f}x {clock_text(frost)}"
                )
        ratios = [
            cudnn_results[case.name]["kernel_ms"] / measured[case.name]["kernel_ms"] for case in cases if case.name in measured and case.name in cudnn_results
        ]
        if ratios:
            print(f"  geomean speedup vs cuDNN: {(torch.tensor(ratios).log().mean().exp().item()):.2f}x over {len(ratios)} shape(s)")
    print(rule)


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


def provenance(cudnn, torch, *, benchmark_path):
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
        "benchmark_sha256": hashlib.sha256(Path(benchmark_path).read_bytes()).hexdigest(),
        "native_extensions": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (root / "python/cudnn").glob("*.so")},
        "gpu_driver_and_clocks": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid,name,driver_version,clocks.sm,clocks.mem,power.limit,power.draw", "--format=csv,noheader"], text=True
        ).strip(),
    }
