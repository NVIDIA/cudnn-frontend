# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Scaled Dot Product Attention (SDPA) benchmark

This script benchmarks a single SDPA compute instance.
The SDPA backend can be chosen. Performance is measured using torch profiler.

Can be used as CLI or imported as a module:

    # CLI usage
    python benchmark_single_sdpa.py --batch_size 1 --q_seqlen 8192 ...

    # Module usage
    from benchmark_single_sdpa import run_benchmark
    result = run_benchmark(batch_size=1, q_seqlen=8192, ...)
"""

import argparse
import json
import sys
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
import os
import numpy as np
import functools
import math
import threading
import time
from typing import Optional, Dict, Any

from torch.profiler import profile, record_function, ProfilerActivity

# Host-side measurements of the cuDNN legs, printed as a META,{json} line ahead of the result line.
HOST = {}


def time_host_execute_us(fn, num_calls=50):
    """Median wall time of one ``fn()`` issued on an idle GPU: the host cost of an execute, not the kernel."""
    times = []
    for _ in range(num_calls):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1e6)
    torch.cuda.synchronize()
    return float(np.median(times))


if __package__:
    from .flops import count_causal_nonmasked_elems
else:
    from flops import count_causal_nonmasked_elems

# torch.profiler measures through CUPTI. If CUPTI cannot attach -- for any
# reason: a device it does not recognise, a driver mismatch, missing profiling
# permissions, or simply not being present -- it records no events at all, and
# refusing to measure would leave the harness unusable on that machine. Fall
# back to CUDA-event timing of the same region instead.
#
# These are NOT the same measurement. CUPTI reports the summed DEVICE time of
# the matched kernels; events report WALL time of the region (kernel + launch
# overhead + any gap). They agree closely when one kernel dominates, but do not
# mix the two in a single comparison table -- every fallback run is tagged
# [cuda-events] on the result line.
_EVENT_TIMING = False


def _time_region_ms(fn):
    """Wall-clock milliseconds for one call of fn(), via CUDA events."""
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end)


_replay_handle = None


def _time_graph_replay_ms(fn, n):
    """Device milliseconds per call of fn(): n calls captured into one CUDA graph, its replay timed with CUDA events."""
    global _replay_handle
    if _replay_handle is None:
        _replay_handle = cudnn.create_handle()
    cudnn.set_stream(handle=_replay_handle, stream=torch.cuda.current_stream().cuda_stream)
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        cudnn.set_stream(handle=_replay_handle, stream=torch.cuda.current_stream().cuda_stream)
        for _ in range(n):
            fn()
    cudnn.set_stream(handle=_replay_handle, stream=torch.cuda.current_stream().cuda_stream)
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    g.replay()
    end.record()
    torch.cuda.synchronize()
    ms = start.elapsed_time(end) / n
    g.reset()
    return ms


def _run_forward_once():
    """One forward execution, used by both the profiled and the event-timed path.

    Assigns the module-level ``output`` so the non-cuDNN backends do not have to
    be run a second time just to retrieve it for the backward pass.
    """
    global output
    if is_cudnn_fe:
        if _replay_handle is not None:
            graph_fwd.execute(variant_pack_fwd, workspace, handle=_replay_handle)
        else:
            graph_fwd.execute(variant_pack_fwd, workspace)
    else:
        output = sdpa_function(query, key, value)


# Exit code the benchmark subprocess uses to signal "this backend cannot serve
# this configuration" (vs. a real failure). The `cudnn_oss` backend emits it for
# shapes/passes no FROST OSS engine covers, so runners can skip those cases.
UNSUPPORTED_CONFIG_RETURN_CODE = 42


class UnsupportedConfigError(RuntimeError):
    """The requested (backend, shape, pass) combination is not supported."""


# Dense MMA throughput (FLOPs / clock / SM), per compute-capability major.
# Blackwell datacenter (sm100 line): BF16/FP16 dense = 8192, FP8/MXFP8 = 16384
# (MXFP8 uses the FP8 datapath with block scaling). GeForce/workstation
# Blackwell (sm12x, GB202) tensor cores run dense MMA at an eighth of the
# datacenter per-SM rate: the RTX Blackwell PRO architecture whitepaper lists
# RTX PRO 6000 at 503.8 dense BF16 TFLOPS with FP32 accumulate (1007.6 is the
# sparsity figure), which at 188 SMs x 2.62 GHz is 1024 BF16 FLOPs/clk/SM.
# Keys match the strings accepted by the --data_type CLI flag.
_FLOPS_PER_CLOCK_PER_SM = {
    # Hopper (sm90): H100 SXM lists 989.5 dense BF16 TFLOPS (FP32 accumulate;
    # 1979 is the sparsity figure) = 132 SMs x 1.83 GHz x 4096 FLOPs/clk/SM;
    # FP8 dense is 2x. (No mxfp8 entry: Hopper has no MXFP8 datapath.)
    # Ampere (sm80): A100 lists 312 dense BF16/FP16 TFLOPS (FP32 accumulate;
    # 624 is the sparsity figure) = 108 SMs x 1.41 GHz x 2048 FLOPs/clk/SM.
    # (No fp8/mxfp8 entries: Ampere has neither datapath.)
    8: {"bfloat16": 2048, "float16": 2048},
    9: {"bfloat16": 4096, "float16": 4096, "fp8": 8192},
    # fp8_nvfp4 / fp8_mxfp8 / mxfp8_nvfp4 / mxfp8_mxfp8: fp8 or mxfp8 inputs with a
    # block-scaled O epilogue -- the MMAs are the fp8 ones, so the peak is the fp8 peak.
    10: {
        "bfloat16": 8192,
        "float16": 8192,
        "fp8": 16384,
        "mxfp8": 16384,
        "fp8_nvfp4": 16384,
        "fp8_mxfp8": 16384,
        "mxfp8_nvfp4": 16384,
        "mxfp8_mxfp8": 16384,
    },
    12: {"bfloat16": 1024, "float16": 1024, "fp8": 2048, "mxfp8": 2048, "fp8_nvfp4": 2048, "fp8_mxfp8": 2048, "mxfp8_nvfp4": 2048, "mxfp8_mxfp8": 2048},
}


def _peak_flops_per_clock_per_sm(dtype_str):
    """Return per-SM per-clock dense FLOPs for the current GPU + dtype.
    Returns None on arches without an entry in the table above."""
    if not torch.cuda.is_available():
        return None
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return _FLOPS_PER_CLOCK_PER_SM.get(props.major, {}).get(dtype_str)


def _nvml_handle_for_torch_device(pynvml, cuda_index):
    """NVML handle for the PHYSICAL device backing torch device ``cuda_index``.

    NVML enumerates physical GPUs and ignores CUDA_VISIBLE_DEVICES, while torch
    indexes only the visible subset: under ``CUDA_VISIBLE_DEVICES=3`` the
    benchmark runs on physical GPU 3 but ``torch.cuda.current_device()`` is 0,
    so indexing NVML with the torch index samples GPU 0's clock. When several
    single-GPU shards run side by side on a multi-GPU node (each pinned via
    CUDA_VISIBLE_DEVICES), a shard whose neighbor GPU 0 has gone idle then
    records the IDLE clock as its "peak", collapsing the SOL ceiling by the
    idle-vs-boost ratio (>10x on aggressively-downclocking parts).
    """
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd:
        entries = [e.strip() for e in cvd.split(",") if e.strip()]
        if cuda_index < len(entries):
            entry = entries[cuda_index]
            if entry.isdigit():
                return pynvml.nvmlDeviceGetHandleByIndex(int(entry))
            # UUID ("GPU-...") or MIG ("MIG-...") form.
            return pynvml.nvmlDeviceGetHandleByUUID(entry.encode())
    return pynvml.nvmlDeviceGetHandleByIndex(cuda_index)


class _SmClockSampler:
    """Background thread that polls SM clock via NVML at ~1 kHz.

    Used to capture the actual boost clock during the benchmark window.
    `nvmlDeviceGetMaxClockInfo` is unreliable on some Blackwell datacenter
    SKUs: it can report a value below the boost the kernel actually runs
    at, producing nonsensical (>100%) SOL numbers downstream.
    """

    def __init__(self):
        self._samples = []
        self._stop = threading.Event()
        self._thread = None
        self._handle = None
        self._pynvml = None

    def start(self):
        try:
            import pynvml

            pynvml.nvmlInit()
            self._pynvml = pynvml
            self._handle = _nvml_handle_for_torch_device(pynvml, torch.cuda.current_device())
        except Exception:
            self._pynvml = None
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        pynvml = self._pynvml
        while not self._stop.is_set():
            try:
                self._samples.append(pynvml.nvmlDeviceGetClockInfo(self._handle, pynvml.NVML_CLOCK_SM))
            except Exception:
                pass
            # Sample at ~1 kHz; kernels run much longer than this in aggregate
            # across warmup + measurement iterations.
            time.sleep(0.001)

    def stop(self):
        if self._thread is None:
            return
        self._stop.set()
        self._thread.join()
        try:
            if self._pynvml is not None:
                self._pynvml.nvmlShutdown()
        except Exception:
            pass

    def peak_mhz(self):
        """Return max sampled SM clock (MHz), or None if no samples."""
        return max(self._samples) if self._samples else None


try:
    import cutlass.cute as cute
    import cutlass
    from cutlass.cute.runtime import from_dlpack

    @cute.jit
    def cvt_sf_MKL_to_M32x4xrm_K4xrk_L(sf_ref_tensor, sf_mma_tensor):
        sf_mma_tensor = cute.group_modes(sf_mma_tensor, 0, 3)
        sf_mma_tensor = cute.group_modes(sf_mma_tensor, 1, 3)
        for i in cutlass.range(cute.size(sf_ref_tensor)):
            mkl_coord = sf_ref_tensor.layout.get_hier_coord(i)
            sf_mma_tensor[mkl_coord] = sf_ref_tensor[mkl_coord]

    HAS_CUTLASS = True
except Exception:
    HAS_CUTLASS = False


def _reuse_workspace(workspace, size):
    """The warm rebuild keeps the cold build's workspace: a second allocation would hold two copies at once."""
    if workspace is not None and workspace.numel() >= size:
        return workspace
    return torch.empty(size, device="cuda", dtype=torch.uint8)


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def create_scale_factor_tensor_mxfp8(l, mn, k, sf_vec_size):
    """Create MXFP8 scale factor tensor in F8_128x4 layout for cuDNN.
    Returns cute tensor (F8_128x4 layout) on GPU.
    l: batch dimension (b * h), mn: non-contracting dim, k: contracting dim.
    """
    sf_k = ceil_div(k, sf_vec_size)
    atom_m = (32, 4)
    atom_k = 4
    mma_shape = (l, ceil_div(mn, atom_m[0] * atom_m[1]), ceil_div(sf_k, atom_k), atom_m[0], atom_m[1], atom_k)
    mma_permute_order = (3, 4, 1, 5, 2, 0)
    cute_f32_cpu = torch.zeros(mma_shape, dtype=torch.float32).permute(mma_permute_order)

    ref_shape = (l, mn, sf_k)
    ref_permute = (1, 2, 0)
    ref_f32_cpu = torch.empty(ref_shape).uniform_(0.5, 2.0).permute(ref_permute).to(torch.int8).to(torch.float32)

    cvt_sf_MKL_to_M32x4xrm_K4xrk_L(from_dlpack(ref_f32_cpu), from_dlpack(cute_f32_cpu))
    return cute_f32_cpu.to(torch.float8_e8m0fnu).cuda()


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--batch_size", default=1, type=int, help="Batch size to input to the layer")
    parser.add_argument("--q_seqlen", default=8192, type=int, help="Sequence length to input to the layer")
    parser.add_argument("--kv_seqlen", default=8192, type=int, help="Sequence length to input to the layer")
    parser.add_argument(
        "--num_q_heads",
        default=16,
        type=int,
        help="Number of query heads to input to the layer",
    )
    parser.add_argument(
        "--num_kv_heads",
        default=8,
        type=int,
        help="Number of key/value heads to input to the layer",
    )
    parser.add_argument("--head_dim", default=128, type=int, help="Head dimension to input to the layer")
    parser.add_argument(
        "--head_dim_qk",
        default=None,
        type=int,
        help="Optional: head dimension for Q/K. If set, must also set --head_dim_vo",
    )
    parser.add_argument(
        "--head_dim_vo",
        default=None,
        type=int,
        help="Optional: head dimension for V/O. If set, must also set --head_dim_qk",
    )
    parser.add_argument(
        "--data_type",
        default="bfloat16",
        choices=["bfloat16", "float16", "float", "fp8", "mxfp8", "fp8_nvfp4", "fp8_mxfp8", "mxfp8_nvfp4", "mxfp8_mxfp8"],
        help=(
            "Data type: bfloat16, float16, float, fp8, mxfp8, or the block-scaled-output modes over fp8 / mxfp8 inputs: "
            "fp8_nvfp4 / mxfp8_nvfp4 (FP4 O + E4M3 scale per 16 d) and fp8_mxfp8 / mxfp8_mxfp8 (E4M3 O + UE8M0 scale per 32 d); "
            "those four are forward-only and served by the cudnn_oss backend"
        ),
    )
    parser.add_argument(
        "--num_iterations",
        default=20,
        type=int,
        help="Number of iterations to run the layer for performance measurement",
    )
    parser.add_argument(
        "--num_warmup_iterations",
        default=0,
        type=int,
        help="Number of warmup iterations to run before measuring performance",
    )
    parser.add_argument(
        "--graph_replay",
        default=0,
        type=int,
        help="Opt-in: time N executes captured in one CUDA graph by replaying it; rows are tagged [graph-replay xN]. cuDNN legs only.",
    )
    parser.add_argument("--verbose", action="store_true", help="Verbose output")
    parser.add_argument(
        "--fa4_num_splits",
        default=0,
        type=int,
        help="FlashAttention-4 only: num_splits (KV split count) passed to flash_attn_func. "
        "Default 0 enables FA4's split-KV heuristic; FA4's own default of 1 never splits. "
        "On SM120 (which only supports num_splits=1) 0 resolves to 1.",
    )
    parser.add_argument(
        "--fwd_bwd",
        action="store_true",
        help="Run both forward and backward pass (fwd only by default)",
    )
    parser.add_argument(
        "--profile_pass",
        default=None,
        type=str,
        choices=["fwd", "bwd", "both"],
        help="Which pass to profile (default: fwd unless --fwd_bwd is set).",
    )
    parser.add_argument(
        "--deterministic_bwd",
        action="store_true",
        help="Use deterministic algorithm for backward pass where supported (cudnn FP16/BF16/FP8, flash_attention, flash_attention_3, flash_attention_4)",
    )
    parser.add_argument(
        "--attn_mask",
        default="no_mask",
        type=str,
        help="Attn mask to use. Can be 'top_left' (causal) or 'no_mask' (bidirectional).",
        choices=["top_left", "bottom_right", "no_mask"],
    )
    parser.add_argument(
        "--sdpa_backend",
        default="pyt_cudnn",
        type=str,
        help="SDPA backend to use",
        choices=[
            "pyt_math",
            "pyt_cudnn",
            "pyt_efficient_attention",
            "pyt_flash_attention",
            "flash_attention",
            "flash_attention_3",
            "flash_attention_4",
            "cudnn",
            "cudnn_oss",
            "cudnn_auto",
        ],
    )
    parser.add_argument("--format_output", action="store_true", help="Format output to be used in benchmark")
    parser.add_argument(
        "--case_tag",
        default="",
        type=str,
        help="Tag to identify the case. Not used in calculations. Only for formatted output",
    )
    parser.add_argument(
        "--skip_ref",
        action="store_true",
        help="Skip reference SDPA implementation",
    )
    parser.add_argument(
        "--sliding_window_size",
        default=None,
        type=int,
        help="Sliding window attention size (number of tokens to look back from diagonal)",
    )
    parser.add_argument(
        "--layout",
        default="bshd",
        choices=["bshd", "thd"],
        help="thd: packed variable-length (ragged) Q/K/V/O/Stats with per-sequence lengths and a padding mask; "
        "cudnn / cudnn_oss / cudnn_auto at bfloat16 / float16 / fp8 only. --batch_size is the sequence count, "
        "--q_seqlen / --kv_seqlen the longest sequence",
    )
    parser.add_argument(
        "--thd_min_fill",
        default=1.0,
        type=float,
        help="thd only: each sequence's Q length is drawn (seeded) from [min_fill * q_seqlen, q_seqlen], its KV length "
        "scaled by kv_seqlen / q_seqlen; sequences are packed back to back. 1.0 = equal-length sequences",
    )
    parser.add_argument(
        "--causal_exclude_own_block",
        default=0,
        type=int,
        help="mxfp8 top_left forward only: the sdpa_mxfp8 op attribute of the same name, which limits query i to keys "
        "j < B * floor(i / B) (B = 32, the V scale block). 0 = plain causal. TFLOPS still count the plain causal mask, "
        "so they compare directly with a plain causal run",
    )
    return parser.parse_args()


def run_benchmark(
    batch_size: int,
    q_seqlen: int,
    kv_seqlen: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int = 128,
    head_dim_qk: Optional[int] = None,
    head_dim_vo: Optional[int] = None,
    data_type: str = "bfloat16",
    backend: str = "cudnn",
    attn_mask: str = "no_mask",
    profile_pass: str = "fwd",
    num_iterations: int = 10,
    num_warmup_iterations: int = 0,
    skip_ref: bool = True,
    deterministic_bwd: bool = False,
    sliding_window_size: Optional[int] = None,
    verbose: bool = False,
    fa4_num_splits: Optional[int] = None,
    layout: str = "bshd",
    thd_min_fill: float = 1.0,
) -> Dict[str, Any]:
    """
    Run a single SDPA benchmark.

    This function can be called directly when using the module as a library.
    Internally uses subprocess to call this script with the appropriate arguments.

    Args:
        batch_size: Batch size
        q_seqlen: Query sequence length
        kv_seqlen: Key/value sequence length
        num_q_heads: Number of query heads
        num_kv_heads: Number of key/value heads
        head_dim: Head dimension (used if head_dim_qk/vo not specified)
        head_dim_qk: Head dimension for Q/K (optional, for asymmetric)
        head_dim_vo: Head dimension for V/O (optional, for asymmetric)
        data_type: Data type ("bfloat16", "float16", "fp8")
        backend: Backend name ("cudnn", "flash_attention_4", etc.)
        attn_mask: Attention mask ("no_mask", "top_left", "bottom_right")
        profile_pass: Which pass to profile ("fwd", "bwd", "both")
        num_iterations: Number of benchmark iterations
        num_warmup_iterations: Warmup iterations before measurement
        skip_ref: Skip reference validation
        deterministic_bwd: Use deterministic backward algorithm
        sliding_window_size: Sliding window attention size (None = no sliding window)
        verbose: Print verbose output
        layout: "bshd" (dense) or "thd" (packed variable-length; cuDNN legs only)
        thd_min_fill: THD only; shortest sequence as a fraction of the longest (1.0 = equal lengths)

    Returns:
        Dict with keys:
            - time_ms: Median time of the requested pass in milliseconds
            - tflops: TFLOPS for the requested pass
            - max_diff: Maximum absolute difference across checked tensors, or NaN if validation was skipped or failed
            - gpu_name: GPU name string
            - cudnn_version: cuDNN version (if available)

    Raises:
        RuntimeError: If the benchmark subprocess fails or profile_pass=="both"
            (callers must invoke once per pass so each has independent success)
    """
    if profile_pass == "both":
        raise RuntimeError("run_benchmark no longer accepts profile_pass='both'. Call once " "per pass ('fwd' or 'bwd') so failures remain independent.")
    import subprocess
    import sys

    # Build command
    script_path = os.path.abspath(__file__)
    cmd = [
        sys.executable,
        script_path,
        "--batch_size",
        str(batch_size),
        "--q_seqlen",
        str(q_seqlen),
        "--kv_seqlen",
        str(kv_seqlen),
        "--num_q_heads",
        str(num_q_heads),
        "--num_kv_heads",
        str(num_kv_heads),
        "--data_type",
        data_type,
        "--sdpa_backend",
        backend,
        "--attn_mask",
        attn_mask,
        "--num_iterations",
        str(num_iterations),
        "--num_warmup_iterations",
        str(num_warmup_iterations),
        "--format_output",  # Get CSV-formatted output for parsing
    ]

    # Handle head dimensions
    if head_dim_qk is not None and head_dim_vo is not None:
        cmd.extend(["--head_dim_qk", str(head_dim_qk)])
        cmd.extend(["--head_dim_vo", str(head_dim_vo)])
    else:
        cmd.extend(["--head_dim", str(head_dim)])

    # Handle profile pass (single pass only)
    cmd.extend(["--profile_pass", profile_pass])

    # Handle flags
    if skip_ref:
        cmd.append("--skip_ref")
    if deterministic_bwd:
        cmd.append("--deterministic_bwd")
    if sliding_window_size is not None:
        cmd.extend(["--sliding_window_size", str(sliding_window_size)])
    if verbose:
        cmd.append("--verbose")
    if fa4_num_splits is not None:
        cmd.extend(["--fa4_num_splits", str(fa4_num_splits)])
    if layout != "bshd":
        cmd.extend(["--layout", layout, "--thd_min_fill", str(thd_min_fill)])

    # Run benchmark
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
    )

    if result.returncode == UNSUPPORTED_CONFIG_RETURN_CODE:
        reason = result.stdout.strip().split("\n")[-1] if result.stdout.strip() else "unsupported configuration"
        raise UnsupportedConfigError(reason)

    if result.returncode != 0:
        raise RuntimeError(f"Benchmark failed with return code {result.returncode}.\n" f"stderr: {result.stderr}\n" f"stdout: {result.stdout}")

    # Parse CSV output
    # Format: case_tag,backend,batch_size,q_seqlen,kv_seqlen,num_q_heads,num_kv_heads,head_dim,fwd_time,bwd_time,fwd_tflops,bwd_tflops,max_diff,num_iters
    output_line = result.stdout.strip().split("\n")[-1]
    parts = output_line.split(",")

    if len(parts) < 12:
        raise RuntimeError(f"Unexpected output format: {output_line}")

    # Get GPU name from torch
    gpu_name = torch.cuda.get_device_name(torch.cuda.current_device()) if torch.cuda.is_available() else "Unknown"

    # Try to get cudnn version
    cudnn_version = None
    cudnn_backend_version = None
    try:
        import cudnn

        cudnn_version = cudnn.__version__
        cudnn_backend_version = cudnn.backend_version()
    except ImportError:
        pass

    # Subprocess CSV layout keeps both fwd and bwd columns; pick the one
    # corresponding to the requested pass. The unused pass is 0 when not run.
    if profile_pass == "fwd":
        time_ms = float(parts[8])
        tflops = float(parts[10])
    else:  # "bwd"
        time_ms = float(parts[9])
        tflops = float(parts[11])

    # Trailing column: dense-MMA peak TFLOPS for this GPU + dtype at the boost
    # clock actually sampled during the measurement window (the SOL
    # denominator). Empty when the arch has no entry in the rate table.
    peak_mma_tflops = None
    if len(parts) > 14 and parts[14].strip():
        try:
            peak_mma_tflops = float(parts[14])
        except ValueError:
            pass

    meta = next((json.loads(line[5:]) for line in result.stdout.splitlines() if line.startswith("META,")), {})

    return {
        "host_build_ms": meta.get("host_build_ms"),
        "host_exec_us": meta.get("host_exec_us"),
        "dsl_version": meta.get("dsl_version"),
        "backend_detail": ",".join(parts[15:]) or None,
        "time_ms": time_ms,
        "tflops": tflops,
        "max_diff": float(parts[12]) if len(parts) > 12 else float("nan"),
        "gpu_name": gpu_name,
        "cudnn_version": cudnn_version,
        "cudnn_backend_version": cudnn_backend_version,
        "peak_mma_tflops": peak_mma_tflops,
    }


# ============================================================================
# Main benchmark implementation (runs when script is executed directly)
# ============================================================================

# Note: All code below this point is only executed when running as a script.
# When imported as a module, use the run_benchmark() function above.

if __name__ != "__main__":
    # Stop here when imported as module
    pass
else:
    # Parse command line arguments
    args = parse_args()

    # Both `cudnn` and `cudnn_oss` drive the same cuDNN Frontend graph API; they
    # differ only in which engines serve the graph. `cudnn_oss` opts into the
    # FROST engines (open-source CuTe-DSL kernels shipped in cudnn.sdpa /
    # cudnn.gemm, routed via cudnn.engines) and pins one so the OSS kernel is
    # guaranteed to be what gets measured. `cudnn` forces the opt-in OFF so its
    # numbers always come from the native cuDNN backend, even if the caller's
    # environment has FROST enabled globally. The env var is read live by the
    # engine manifest, so setting it here (before any graph is built) suffices.
    # `cudnn_auto` measures the frontend's default dispatch: opt-in unset, nothing deselected or pinned, so the plan
    # the heuristics rank first for a user is what runs.
    is_cudnn_fe = args.sdpa_backend in ("cudnn", "cudnn_oss", "cudnn_auto")
    if args.sdpa_backend == "cudnn_oss":
        os.environ["CUDNN_FRONTEND_ENABLE_FROST_ENGINES"] = "1"
    elif args.sdpa_backend == "cudnn_auto":
        os.environ.pop("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", None)
    elif is_cudnn_fe:
        os.environ["CUDNN_FRONTEND_ENABLE_FROST_ENGINES"] = "0"

    def _deselect_frost_sdpa(graph):
        # `cudnn` = the native backend. The SM100/SM120 f16 FROST rows are default
        # candidates now (ranked per measured shard), so the env flag alone no
        # longer withholds them: bar every FROST SDPA engine by name.
        if args.sdpa_backend == "cudnn":
            from cudnn.engines.manifest import MANIFEST

            graph.deselect_engines([name for fam in MANIFEST if fam.name in ("frost_sdpa_fwd", "frost_sdpa_bwd") for name in fam.slots])

    def exit_unsupported(reason):
        """Signal the parent runner that this config is unsupported (not failed)."""
        import sys

        print(f"UNSUPPORTED_CONFIG: {reason}")
        sys.exit(UNSUPPORTED_CONFIG_RETURN_CODE)

    # Block-scaled O modes ride the fp8 graph (fp8 Q/K/V, sdpa_fp8) or the mxfp8
    # graph (MXFP8 Q/K/V, sdpa_mxfp8) with an extra sf_o output: 16 = FP4 O + E4M3
    # scale per 16 d, 32 = E4M3 O + UE8M0 scale per 32 d. Forward-only, cudnn_oss only.
    o_block_scale = {"fp8_nvfp4": 16, "fp8_mxfp8": 32, "mxfp8_nvfp4": 16, "mxfp8_mxfp8": 32}.get(args.data_type, 0)
    if o_block_scale:
        if args.sdpa_backend != "cudnn_oss":
            exit_unsupported(f"{args.data_type} (block-scaled O) is served by the cudnn_oss backend only")
        args.data_type = "mxfp8" if args.data_type.startswith("mxfp8_") else "fp8"

    if args.data_type == "bfloat16":
        target_dtype = torch.bfloat16
    elif args.data_type == "float16":
        target_dtype = torch.float16
    elif args.data_type == "float":
        target_dtype = torch.float
    elif args.data_type == "fp8":
        target_dtype = torch.float8_e4m3fn
    elif args.data_type == "mxfp8":
        target_dtype = torch.float8_e4m3fn  # Q/K/V input type
        output_dtype = torch.float8_e4m3fn if o_block_scale else torch.bfloat16  # O output type (the E4M3 container of a block-scaled O)
    else:
        raise ValueError(f"Invalid data type: {args.data_type}")

    if args.sliding_window_size is not None and args.sliding_window_size < 1:
        raise ValueError("Sliding window size must be positive")
    if args.sliding_window_size is not None and args.attn_mask not in ("top_left", "bottom_right"):
        raise ValueError("Sliding window attention requires attn_mask='top_left' or 'bottom_right' (causal)")

    # Parse input arguments
    num_iters = args.num_iterations
    dry_run_iters = args.num_warmup_iterations
    batch_size = args.batch_size
    q_seqlen = args.q_seqlen
    kv_seqlen = args.kv_seqlen
    num_q_heads = args.num_q_heads
    num_kv_heads = args.num_kv_heads
    if args.head_dim_qk is None and args.head_dim_vo is None:
        head_dim_qk = args.head_dim
        head_dim_vo = args.head_dim
    elif args.head_dim_qk is not None and args.head_dim_vo is not None:
        head_dim_qk = args.head_dim_qk
        head_dim_vo = args.head_dim_vo
    else:
        raise ValueError("Both --head_dim_qk and --head_dim_vo must be provided together when using asymmetric head dims.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "Requires CUDA device"
    if args.profile_pass is not None:
        run_fwd = args.profile_pass in ("fwd", "both")
        run_bwd = args.profile_pass in ("bwd", "both")
    elif args.fwd_bwd:
        run_fwd = True
        run_bwd = True
    else:
        run_fwd = True
        run_bwd = False
    if o_block_scale and run_bwd:
        exit_unsupported("block-scaled O (fp8_nvfp4 / fp8_mxfp8 / mxfp8_nvfp4 / mxfp8_mxfp8) is a forward-only inference epilogue")
    if o_block_scale and (head_dim_qk != 128 or head_dim_vo != 128):
        exit_unsupported("block-scaled O is served by the d128 fp8 / mxfp8 kernel flavors only")
    enable_gqa = num_q_heads != num_kv_heads
    if args.causal_exclude_own_block:
        if args.data_type != "mxfp8" or args.attn_mask != "top_left" or args.sliding_window_size is not None:
            raise ValueError("--causal_exclude_own_block requires --data_type mxfp8 --attn_mask top_left without a sliding window")
        if run_bwd:
            exit_unsupported("--causal_exclude_own_block is a forward-only op attribute (no backward engine carries the bound)")
    if args.data_type == "mxfp8":
        if not is_cudnn_fe:
            raise ValueError("mxfp8 is only supported with the 'cudnn'/'cudnn_oss'/'cudnn_auto' backends")
        if not HAS_CUTLASS:
            raise RuntimeError("CUTLASS is required for mxfp8 but is not installed")

    # THD reuses the BSHD capacity buffers: ragged offsets pack each sequence into their front, Stats is token-major.
    thd = args.layout == "thd"
    thd_buffers = {}
    if thd:
        if not is_cudnn_fe or args.data_type not in ("bfloat16", "float16", "fp8"):
            # MXFP8 THD needs per-sequence 128-row scale-factor tiles, and the backend's THD MXFP8 forward is known to
            # return NaN or hang (see exec_sdpa_mxfp8_thd in test/python/sdpa/mxfp8.py), so it is not wired here.
            exit_unsupported("--layout thd is wired for the cudnn / cudnn_oss / cudnn_auto legs at bfloat16 / float16 / fp8 only")
        if o_block_scale:
            exit_unsupported("--layout thd does not serve a block-scaled O (fp8_nvfp4 / fp8_mxfp8); the forward engines decline it")
        args.skip_ref = True  # the reference path is dense
        _lo = max(1, math.ceil(args.thd_min_fill * q_seqlen))
        thd_q_lens = torch.randint(_lo, q_seqlen + 1, (batch_size,), generator=torch.Generator().manual_seed(0))
        thd_kv_lens = torch.clamp((thd_q_lens * kv_seqlen + q_seqlen - 1) // q_seqlen, max=kv_seqlen)

        # Tightly packed: offsets = prefix(lengths). The FROST THD rows derive sequence bases that way and do not read
        # the bound offsets yet (issue #737), so padded THD would time wrong results on them.
        def _token_offsets(lens):
            return torch.cat([torch.zeros(1, dtype=torch.int64), torch.cumsum(lens, 0)])

        _tok_q, _tok_kv = _token_offsets(thd_q_lens), _token_offsets(thd_kv_lens)
        # Packed token totals, declared on the graph as Transformer Engine does for THD.
        thd_totals = dict(max_total_seq_len_q=int(_tok_q[-1]), max_total_seq_len_kv=int(_tok_kv[-1]))
        thd_buffers = {
            "seq_len_q": thd_q_lens.to(torch.int32),
            "seq_len_kv": thd_kv_lens.to(torch.int32),
            "q": _tok_q * num_q_heads * head_dim_qk,
            "k": _tok_kv * num_kv_heads * head_dim_qk,
            "v": _tok_kv * num_kv_heads * head_dim_vo,
            "o": _tok_q * num_q_heads * head_dim_vo,
            "stats": _tok_q * num_q_heads,
        }
        thd_buffers = {name: t.view(-1, 1, 1, 1).to(device) for name, t in thd_buffers.items()}

    def _new_stats():
        if thd:
            return torch.empty(batch_size, q_seqlen, num_q_heads, 1, dtype=torch.float32, device=device).transpose(1, 2)
        return torch.empty(batch_size, num_q_heads, q_seqlen, 1, dtype=torch.float32, device=device)

    # if args.sdpa_backend in ["flash_attention", "flash_attention_3", "pyt_flash_attention"]:
    #     assert args.attn_mask != "top_left", "Flash Attention does not support top left causal mask"

    l2_flush_size_mb = 256
    l2_flush_size = l2_flush_size_mb * 1024 * 1024
    l2_flush_buffer = torch.empty(l2_flush_size, device=device, dtype=torch.int8)

    #############################################################
    ########### Set up SDPA function for each backend ###########

    ## If using cuDNN FE, set up cuDNN graph.
    if is_cudnn_fe:
        is_dropout = False  # Hard coded
        dropout_prob = dropout_p if is_dropout else 0.0  # Hard coded to 0
        is_infer = False  # Hard coded
        attn_scale = head_dim_qk ** (-0.5)

        try:
            import cudnn
        except ImportError:
            cudnn = None
        assert cudnn is not None

        if args.verbose:
            print(f"[INFO] cuDNN Backend Version: {cudnn.backend_version() = }")
            print(f"[INFO] cuDNN Frontend Version: {cudnn.__version__ = }")

        # Helper function: Convert torch type to cuDNN type
        def convert_to_cudnn_type(torch_type):
            if torch_type == torch.float16:
                return cudnn.data_type.HALF
            elif torch_type == torch.bfloat16:
                return cudnn.data_type.BFLOAT16
            elif torch_type == torch.float32:
                return cudnn.data_type.FLOAT
            elif torch_type == torch.int32:
                return cudnn.data_type.INT32
            elif torch_type == torch.int64:
                return cudnn.data_type.INT64
            elif torch_type == torch.float8_e4m3fn:
                return cudnn.data_type.FP8_E4M3
            else:
                raise ValueError("Unsupported tensor data type.")

        ## Will define tensors to set up cuDNN graph once.
        # FP8/MXFP8 needs randn in bfloat16 then convert (randn doesn't support fp8 well)
        randn_dtype = torch.bfloat16 if args.data_type in ("fp8", "mxfp8") else target_dtype
        query = torch.randn(batch_size, q_seqlen, num_q_heads, head_dim_qk, dtype=randn_dtype, device=device).to(target_dtype).transpose(1, 2)
        key = torch.randn(batch_size, kv_seqlen, num_kv_heads, head_dim_qk, dtype=randn_dtype, device=device).to(target_dtype).transpose(1, 2)
        value = torch.randn(batch_size, kv_seqlen, num_kv_heads, head_dim_vo, dtype=randn_dtype, device=device).to(target_dtype).transpose(1, 2)
        if o_block_scale == 16:
            # FP4 O: the packed byte container (two E2M1 per byte).
            output = (
                torch.empty(batch_size, q_seqlen, num_q_heads, head_dim_vo // 2, dtype=torch.uint8, device=device).view(torch.float4_e2m1fn_x2).transpose(1, 2)
            )
        elif args.data_type == "mxfp8":
            output = torch.empty(batch_size, q_seqlen, num_q_heads, head_dim_vo, dtype=output_dtype, device=device).transpose(1, 2)
        else:
            output = torch.empty(batch_size, q_seqlen, num_q_heads, head_dim_vo, dtype=target_dtype, device=device).transpose(1, 2)
        sf_o_gpu = None
        if o_block_scale:
            # Per-(b,h) planes of block scales in the F8_128x4 atom order:
            # [B, H, S rounded to 128, d/block rounded to 4]; zero-initialized
            # (the epilogue owns the rows it writes, the caller the rest).
            sf_rows = -(-q_seqlen // 128) * 128
            sf_cols = max(4, -(-(head_dim_vo // o_block_scale) // 4) * 4)
            sf_o_gpu = torch.zeros(batch_size, num_q_heads, sf_rows, sf_cols, dtype=torch.uint8, device=device)

        # FP8-specific descale/scale/amax tensors
        if args.data_type == "fp8":
            descale_q_gpu = torch.ones(1, 1, 1, 1, dtype=torch.float, device=device)
            descale_k_gpu = torch.ones(1, 1, 1, 1, dtype=torch.float, device=device)
            descale_v_gpu = torch.ones(1, 1, 1, 1, dtype=torch.float, device=device)
            descale_s_gpu = torch.ones(1, 1, 1, 1, dtype=torch.float, device=device)
            descale_o_gpu = torch.ones(1, 1, 1, 1, dtype=torch.float, device=device)
            descale_dO_gpu = torch.ones(1, 1, 1, 1, dtype=torch.float, device=device)
            descale_dP_gpu = torch.ones(1, 1, 1, 1, dtype=torch.float, device=device)
            scale_s_gpu = torch.ones(1, 1, 1, 1, dtype=torch.float, device=device)
            scale_o_gpu = torch.ones(1, 1, 1, 1, dtype=torch.float, device=device)
            scale_dQ_gpu = torch.ones(1, 1, 1, 1, dtype=torch.float, device=device)
            scale_dK_gpu = torch.ones(1, 1, 1, 1, dtype=torch.float, device=device)
            scale_dV_gpu = torch.ones(1, 1, 1, 1, dtype=torch.float, device=device)
            scale_dP_gpu = torch.ones(1, 1, 1, 1, dtype=torch.float, device=device)
            amax_o_gpu = torch.zeros(1, 1, 1, 1, dtype=torch.float, device=device)
            amax_dQ_gpu = torch.zeros(1, 1, 1, 1, dtype=torch.float, device=device)
            amax_dK_gpu = torch.zeros(1, 1, 1, 1, dtype=torch.float, device=device)
            amax_dV_gpu = torch.zeros(1, 1, 1, 1, dtype=torch.float, device=device)
            amax_dP_gpu = torch.zeros(1, 1, 1, 1, dtype=torch.float, device=device)

        if args.data_type == "mxfp8":
            block_size = 32
            s_q_padded = ceil_div(q_seqlen, 128) * 128
            s_kv_padded = ceil_div(kv_seqlen, 128) * 128
            d_qk_scale_padded = ceil_div(ceil_div(head_dim_qk, block_size), 4) * 4
            d_vo_scale_padded = ceil_div(ceil_div(head_dim_vo, block_size), 4) * 4
            d_qk_padded = ceil_div(head_dim_qk, 128) * 128
            d_vo_padded = ceil_div(head_dim_vo, 128) * 128
            s_q_scale_padded = ceil_div(ceil_div(q_seqlen, block_size), 4) * 4
            s_kv_scale_padded = ceil_div(ceil_div(kv_seqlen, block_size), 4) * 4
            amax_o_gpu = torch.zeros(1, 1, 1, 1, dtype=torch.float, device=device)
            # Forward scale factors
            sf_q_gpu = create_scale_factor_tensor_mxfp8(batch_size * num_q_heads, s_q_padded, head_dim_qk, block_size)
            sf_k_gpu = create_scale_factor_tensor_mxfp8(batch_size * num_kv_heads, s_kv_padded, head_dim_qk, block_size)
            sf_v_gpu = create_scale_factor_tensor_mxfp8(batch_size * num_kv_heads, d_vo_padded, kv_seqlen, block_size)
            scale_o_gpu = torch.ones(1, 1, 1, 1, dtype=torch.float, device=device)  # block-scaled FP4 O: the global scale (sdpa_mxfp8 scale_o)
            # Backward-specific scale factors: transposed views for Q, K, dO
            # SF_Q_T, SF_K_T: scale along sequence dimension [b, h, s_scale_padded, d_padded]
            sf_q_t_gpu = create_scale_factor_tensor_mxfp8(batch_size * num_q_heads, d_qk_padded, q_seqlen, block_size)
            sf_k_t_gpu = create_scale_factor_tensor_mxfp8(batch_size * num_kv_heads, d_qk_padded, kv_seqlen, block_size)
            # SF_V (backward): rowwise, along the hidden dimension [b, h_kv, s_kv_padded, d_vo_scale_padded] -- dP = dO V^T
            # contracts over d, so the forward's columnwise sf_v_gpu does not serve it
            sf_v_bwd_gpu = create_scale_factor_tensor_mxfp8(batch_size * num_kv_heads, s_kv_padded, head_dim_vo, block_size)
            # SF_dO: scale along hidden dimension [b, h, s_padded, d_vo_scale_padded]
            sf_dO_gpu = create_scale_factor_tensor_mxfp8(batch_size * num_q_heads, s_q_padded, head_dim_vo, block_size)
            # SF_dO_T: scale along sequence dimension [b, h, s_scale_padded, d_vo_padded]
            sf_dO_t_gpu = create_scale_factor_tensor_mxfp8(batch_size * num_q_heads, d_vo_padded, q_seqlen, block_size)
            # Amax tensors for backward gradients
            amax_dQ_gpu = torch.zeros(1, 1, 1, 1, dtype=torch.float, device=device)
            amax_dK_gpu = torch.zeros(1, 1, 1, 1, dtype=torch.float, device=device)
            amax_dV_gpu = torch.zeros(1, 1, 1, 1, dtype=torch.float, device=device)

        if args.data_type == "mxfp8":
            # MXFP8 backward outputs use the same dtype as forward output, in the
            # same BSHD-physical layout as Q/K/V (a training framework hands the
            # gradients over in the activations' layout; the FROST MXFP8 backward
            # engine serves BSHD-physical only).
            dQuery = torch.empty(batch_size, q_seqlen, num_q_heads, head_dim_qk, dtype=output_dtype, device=device).transpose(1, 2)
            dKey = torch.empty(batch_size, kv_seqlen, num_kv_heads, head_dim_qk, dtype=output_dtype, device=device).transpose(1, 2)
            dValue = torch.empty(batch_size, kv_seqlen, num_kv_heads, head_dim_vo, dtype=output_dtype, device=device).transpose(1, 2)
        else:
            dQuery = torch.empty_like(query)
            dKey = torch.empty_like(key)
            dValue = torch.empty_like(value)

        # dO in O's memory format (BSHD-physical): torch.randn(output.shape) would
        # allocate BHSD-contiguous and hand every backward a gradient laid out
        # differently from the activations.
        def new_cudnn_doutput():
            return torch.randn(batch_size, q_seqlen, num_q_heads, head_dim_vo, dtype=randn_dtype, device=device).to(target_dtype).transpose(1, 2)

        dOutput = new_cudnn_doutput()
        stats = _new_stats()
        if is_dropout:
            dropout_seed = torch.full((1, 1, 1, 1), 123456, dtype=torch.int64, device="cuda")
            dropout_offset = torch.full((1, 1, 1, 1), 789, dtype=torch.int64, device="cuda")

        # cuDNN graph forward
        # Build twice; the second build, in a warm process, is the host build time the META line reports.
        workspace = None
        for _build_pass in range(2):
            _t_build = time.perf_counter()
            graph_fwd = cudnn.pygraph(
                io_data_type=convert_to_cudnn_type(target_dtype),
                intermediate_data_type=cudnn.data_type.FLOAT,
                compute_data_type=cudnn.data_type.FLOAT,
            )

            if is_dropout:
                seed_fwd = graph_fwd.tensor_like(dropout_seed)
                offset_fwd = graph_fwd.tensor_like(dropout_offset)
                dropout_tuple = (dropout_prob, seed_fwd, offset_fwd)

            # Compute diagonal band bounds for masking (shared by FP8 and non-FP8)
            right_bound = None if args.attn_mask == "no_mask" else 0
            left_bound = args.sliding_window_size if args.sliding_window_size else None
            diagonal_align = cudnn.diagonal_alignment.BOTTOM_RIGHT if args.attn_mask == "bottom_right" else cudnn.diagonal_alignment.TOP_LEFT

            if args.data_type == "fp8":
                q_fwd = graph_fwd.tensor_like(query).set_data_type(cudnn.data_type.FP8_E4M3)
                k_fwd = graph_fwd.tensor_like(key).set_data_type(cudnn.data_type.FP8_E4M3)
                v_fwd = graph_fwd.tensor_like(value).set_data_type(cudnn.data_type.FP8_E4M3)
                thd_kwargs = {}
                if thd:
                    thd_fwd = {name: graph_fwd.tensor_like(t) for name, t in thd_buffers.items()}
                    for t, name in ((q_fwd, "q"), (k_fwd, "k"), (v_fwd, "v")):
                        t.set_ragged_offset(thd_fwd[name])
                    thd_kwargs = dict(use_padding_mask=True, seq_len_q=thd_fwd["seq_len_q"], seq_len_kv=thd_fwd["seq_len_kv"], **thd_totals)

                descale_q_fwd = graph_fwd.tensor_like(descale_q_gpu)
                descale_k_fwd = graph_fwd.tensor_like(descale_k_gpu)
                descale_v_fwd = graph_fwd.tensor_like(descale_v_gpu)
                descale_s_fwd = graph_fwd.tensor_like(descale_s_gpu)
                scale_s_fwd = graph_fwd.tensor_like(scale_s_gpu)
                scale_o_fwd = graph_fwd.tensor_like(scale_o_gpu)

                sf_o_fwd = None
                if o_block_scale:
                    sf_o_fwd = graph_fwd.tensor_like(sf_o_gpu).set_data_type(cudnn.data_type.FP8_E4M3 if o_block_scale == 16 else cudnn.data_type.FP8_E8M0)
                # Amax_S is returned unconditionally but never requested: it only becomes a
                # real graph output if set_output(True) is called on it, and nothing here
                # consumes it. Leaving it virtual also keeps the graph servable by engines
                # that do not produce Amax_S.
                o_fwd, stats_fwd, _amax_s_unused, amax_o_fwd = graph_fwd.sdpa_fp8(
                    q=q_fwd,
                    k=k_fwd,
                    v=v_fwd,
                    descale_q=descale_q_fwd,
                    descale_k=descale_k_fwd,
                    descale_v=descale_v_fwd,
                    descale_s=descale_s_fwd,
                    scale_s=scale_s_fwd,
                    scale_o=scale_o_fwd,
                    generate_stats=not is_infer,
                    attn_scale=attn_scale,
                    diagonal_alignment=diagonal_align,
                    left_bound=left_bound,
                    right_bound=right_bound,
                    # dropout=dropout_tuple if is_dropout else None,
                    **({"sf_o": sf_o_fwd} if o_block_scale else {}),
                    **thd_kwargs,
                )
            elif args.data_type == "mxfp8":
                q_fwd = graph_fwd.tensor_like(query)
                k_fwd = graph_fwd.tensor_like(key)
                v_fwd = graph_fwd.tensor_like(value)

                sf_q_fwd = graph_fwd.tensor(
                    dim=(batch_size, num_q_heads, s_q_padded, d_qk_scale_padded),
                    stride=(num_q_heads * s_q_padded * d_qk_scale_padded, s_q_padded * d_qk_scale_padded, d_qk_scale_padded, 1),
                    data_type=cudnn.data_type.FP8_E8M0,
                    reordering_type=cudnn.tensor_reordering.F8_128x4,
                )
                sf_k_fwd = graph_fwd.tensor(
                    dim=(batch_size, num_kv_heads, s_kv_padded, d_qk_scale_padded),
                    stride=(num_kv_heads * s_kv_padded * d_qk_scale_padded, s_kv_padded * d_qk_scale_padded, d_qk_scale_padded, 1),
                    data_type=cudnn.data_type.FP8_E8M0,
                    reordering_type=cudnn.tensor_reordering.F8_128x4,
                )
                sf_v_fwd = graph_fwd.tensor(
                    dim=(batch_size, num_kv_heads, s_kv_scale_padded, d_vo_padded),
                    stride=(num_kv_heads * s_kv_scale_padded * d_vo_padded, s_kv_scale_padded * d_vo_padded, 1, s_kv_scale_padded),
                    data_type=cudnn.data_type.FP8_E8M0,
                    reordering_type=cudnn.tensor_reordering.F8_128x4,
                )

                sf_o_fwd = scale_o_fwd = None
                if o_block_scale:
                    # Block-scaled O rides sdpa_mxfp8 the way it rides sdpa_fp8: the sf_o
                    # output, plus scale_o (a python-only input) as the FP4 global scale.
                    sf_o_fwd = graph_fwd.tensor_like(sf_o_gpu).set_data_type(cudnn.data_type.FP8_E4M3 if o_block_scale == 16 else cudnn.data_type.FP8_E8M0)
                    if o_block_scale == 16:
                        scale_o_fwd = graph_fwd.tensor_like(scale_o_gpu)

                o_fwd, stats_fwd, amax_o_fwd = graph_fwd.sdpa_mxfp8(
                    q=q_fwd,
                    k=k_fwd,
                    v=v_fwd,
                    descale_q=sf_q_fwd,
                    descale_k=sf_k_fwd,
                    descale_v=sf_v_fwd,
                    attn_scale=attn_scale,
                    diagonal_alignment=diagonal_align,
                    diagonal_band_left_bound=left_bound,
                    diagonal_band_right_bound=right_bound,
                    generate_stats=True,
                    **({"sf_o": sf_o_fwd} if o_block_scale else {}),
                    **({"causal_exclude_own_block": args.causal_exclude_own_block} if args.causal_exclude_own_block else {}),
                    **({"scale_o": scale_o_fwd} if scale_o_fwd is not None else {}),
                )
            else:
                q_fwd = graph_fwd.tensor_like(query)
                k_fwd = graph_fwd.tensor_like(key)
                v_fwd = graph_fwd.tensor_like(value)
                thd_kwargs = {}
                if thd:
                    thd_fwd = {name: graph_fwd.tensor_like(t) for name, t in thd_buffers.items()}
                    for t, name in ((q_fwd, "q"), (k_fwd, "k"), (v_fwd, "v")):
                        t.set_ragged_offset(thd_fwd[name])
                    thd_kwargs = dict(use_padding_mask=True, seq_len_q=thd_fwd["seq_len_q"], seq_len_kv=thd_fwd["seq_len_kv"], **thd_totals)
                o_fwd, stats_fwd = graph_fwd.sdpa(
                    q=q_fwd,
                    k=k_fwd,
                    v=v_fwd,
                    generate_stats=not is_infer,
                    attn_scale=attn_scale,
                    diagonal_alignment=diagonal_align,
                    diagonal_band_left_bound=left_bound,
                    diagonal_band_right_bound=right_bound,
                    dropout=dropout_tuple if is_dropout else None,
                    **thd_kwargs,
                )

            if run_bwd:
                if args.data_type == "fp8":
                    o_fwd.set_output(True).set_dim(output.size()).set_stride(output.stride()).set_data_type(cudnn.data_type.FP8_E4M3)
                    (stats_fwd.set_output(True).set_dim(stats.size()).set_stride(stats.stride()).set_data_type(cudnn.data_type.FLOAT) if not is_infer else None)
                elif args.data_type == "mxfp8":
                    o_fwd.set_output(True).set_dim(output.size()).set_stride(output.stride()).set_data_type(convert_to_cudnn_type(output_dtype))
                    stats_fwd.set_output(True).set_dim(stats.size()).set_stride(stats.stride()).set_data_type(cudnn.data_type.FLOAT)
                else:
                    o_fwd.set_output(True).set_dim(output.size()).set_stride(output.stride())
                    (stats_fwd.set_output(True).set_dim(stats.size()).set_stride(stats.stride()).set_data_type(cudnn.data_type.FLOAT) if not is_infer else None)
            else:
                # The graph is built as a training forward (generate_stats=True), so
                # stats IS an output — mark it real in fwd-only mode too (mxfp8
                # already did; bf16/fp8 relied on the native backend pruning the
                # unmarked tensor, which the FROST engines' variant-pack binding
                # does not do). The stats buffer is already in every variant pack.
                if args.data_type == "fp8":
                    if o_block_scale == 16:
                        # FP4 O: logical (B, H, S, d) dims over the packed byte container.
                        o_dims = list(output.size())
                        o_dims[-1] *= 2
                        o_strides = [s * 2 if s != 1 else 1 for s in output.stride()]
                        o_fwd.set_output(True).set_dim(o_dims).set_stride(o_strides).set_data_type(cudnn.data_type.FP4_E2M1)
                    else:
                        o_fwd.set_output(True).set_dim(output.size()).set_stride(output.stride()).set_data_type(cudnn.data_type.FP8_E4M3)
                    if o_block_scale:
                        sf_o_fwd.set_output(True)
                    (stats_fwd.set_output(True).set_dim(stats.size()).set_stride(stats.stride()).set_data_type(cudnn.data_type.FLOAT) if not is_infer else None)
                elif args.data_type == "mxfp8":
                    if o_block_scale == 16:
                        # FP4 O: logical (B, H, S, d) dims over the packed byte container.
                        o_dims = list(output.size())
                        o_dims[-1] *= 2
                        o_strides = [s * 2 if s != 1 else 1 for s in output.stride()]
                        o_fwd.set_output(True).set_dim(o_dims).set_stride(o_strides).set_data_type(cudnn.data_type.FP4_E2M1)
                    else:
                        o_fwd.set_output(True).set_dim(output.size()).set_stride(output.stride()).set_data_type(convert_to_cudnn_type(output_dtype))
                    if o_block_scale:
                        sf_o_fwd.set_output(True)
                    stats_fwd.set_output(True).set_dim(stats.size()).set_stride(stats.stride()).set_data_type(cudnn.data_type.FLOAT)
                else:
                    o_fwd.set_output(True).set_dim(output.size()).set_stride(output.stride())
                    (stats_fwd.set_output(True).set_dim(stats.size()).set_stride(stats.stride()).set_data_type(cudnn.data_type.FLOAT) if not is_infer else None)

            if thd:
                o_fwd.set_ragged_offset(thd_fwd["o"])
                stats_fwd.set_ragged_offset(thd_fwd["stats"])

            if args.data_type == "fp8":
                amax_o_fwd.set_output(True).set_dim(amax_o_gpu.size()).set_stride(amax_o_gpu.stride()).set_data_type(cudnn.data_type.FLOAT)
            elif args.data_type == "mxfp8":
                amax_o_fwd.set_output(True).set_dim(amax_o_gpu.size()).set_stride(amax_o_gpu.stride()).set_data_type(cudnn.data_type.FLOAT)

            def pin_frost_engine_or_skip(graph, pass_name, required):
                """`cudnn_oss` backend: pin the first FROST OSS engine in the ranked plan list.

                After create_execution_plans() the Router has merged the python
                engines that claimed this graph into graph.plans alongside the
                backend's plans. select_plan() is strict — the OSS kernel is
                guaranteed to serve the graph, with no silent fallback to the
                native cuDNN backend. When no FROST engine claimed the graph and
                this graph is the one being measured, the case is reported as
                unsupported so the runner skips it.
                """
                from cudnn.engines.manifest import MANIFEST

                oss_names = {name for fam in MANIFEST for name in fam.slots}
                names = [graph.get_plan_name_at_index(i) for i in range(len(graph.plans))]
                # Plan display names may carry a knob suffix ("engine[Knobs(...)]");
                # match on the engine name alone.
                eligible = [n for n in names if n.split("[")[0] in oss_names]
                if not eligible:
                    if required:
                        exit_unsupported(f"no FROST OSS engine serves this {pass_name} graph (shape/pass/feature not covered)")
                    return
                # The plan list is ranked; the first OSS entry is the engine the
                # router prefers for this graph.
                graph.select_plan(names.index(eligible[0]))
                if args.verbose:
                    print(f"[INFO] cudnn_oss: pinned FROST engine '{eligible[0]}' for {pass_name}")

            graph_fwd.validate()
            graph_fwd.build_operation_graph()
            _deselect_frost_sdpa(graph_fwd)
            graph_fwd.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
            if args.sdpa_backend == "cudnn_oss" and run_fwd:
                # Only the measured pass must run on an OSS kernel. For bwd-only
                # runs the fwd graph is just input prep — leave it fully unpinned,
                # or a FROST engine whose build fails (e.g. an arch the probe
                # accepts but the lowering rejects) crashes a case whose measured
                # pass never needed it.
                pin_frost_engine_or_skip(graph_fwd, "fwd", required=True)
            graph_fwd.check_support()
            if args.sdpa_backend == "cudnn_oss" and run_fwd:
                try:
                    graph_fwd.build_plans()
                except Exception as e:
                    # A pinned FROST engine that fails to build (e.g. missing CuTe
                    # DSL deps, kernel-side rejection) means this config cannot be
                    # measured on OSS kernels — skip rather than fail.
                    exit_unsupported(f"FROST OSS fwd engine failed to build: {e}")
            else:
                graph_fwd.build_plans()

            # If backward is requested, set up backward graph.
            if run_bwd:
                graph_bwd = cudnn.pygraph(
                    io_data_type=(cudnn.data_type.FP8_E4M3 if args.data_type == "fp8" else convert_to_cudnn_type(target_dtype)),
                    intermediate_data_type=cudnn.data_type.FLOAT,
                    compute_data_type=cudnn.data_type.FLOAT,
                )

                stats_bwd = graph_bwd.tensor_like(stats)
                if is_dropout:
                    seed_bwd = graph_bwd.tensor_like(dropout_seed)
                    offset_bwd = graph_bwd.tensor_like(dropout_offset)
                    dropout_tuple = (dropout_prob, seed_bwd, offset_bwd)

                if args.data_type == "fp8":
                    q_bwd = graph_bwd.tensor_like(query).set_data_type(cudnn.data_type.FP8_E4M3)
                    k_bwd = graph_bwd.tensor_like(key).set_data_type(cudnn.data_type.FP8_E4M3)
                    v_bwd = graph_bwd.tensor_like(value).set_data_type(cudnn.data_type.FP8_E4M3)
                    o_bwd = graph_bwd.tensor_like(output).set_data_type(cudnn.data_type.FP8_E4M3)
                    dO_bwd = graph_bwd.tensor_like(dOutput).set_data_type(cudnn.data_type.FP8_E4M3)

                    descale_q_bwd = graph_bwd.tensor_like(descale_q_gpu)
                    descale_k_bwd = graph_bwd.tensor_like(descale_k_gpu)
                    descale_v_bwd = graph_bwd.tensor_like(descale_v_gpu)
                    descale_o_bwd = graph_bwd.tensor_like(descale_o_gpu)
                    descale_dO_bwd = graph_bwd.tensor_like(descale_dO_gpu)
                    descale_s_bwd = graph_bwd.tensor_like(descale_s_gpu)
                    descale_dP_bwd = graph_bwd.tensor_like(descale_dP_gpu)
                    scale_s_bwd = graph_bwd.tensor_like(scale_s_gpu)
                    scale_dQ_bwd = graph_bwd.tensor_like(scale_dQ_gpu)
                    scale_dK_bwd = graph_bwd.tensor_like(scale_dK_gpu)
                    scale_dV_bwd = graph_bwd.tensor_like(scale_dV_gpu)
                    scale_dP_bwd = graph_bwd.tensor_like(scale_dP_gpu)
                    thd_kwargs = {}
                    if thd:
                        thd_bwd = {name: graph_bwd.tensor_like(t) for name, t in thd_buffers.items()}
                        for t, name in ((q_bwd, "q"), (k_bwd, "k"), (v_bwd, "v"), (o_bwd, "o"), (dO_bwd, "o"), (stats_bwd, "stats")):
                            t.set_ragged_offset(thd_bwd[name])
                        thd_kwargs = dict(use_padding_mask=True, seq_len_q=thd_bwd["seq_len_q"], seq_len_kv=thd_bwd["seq_len_kv"], **thd_totals)

                    (
                        dQ_bwd,
                        dK_bwd,
                        dV_bwd,
                        amax_dQ_bwd,
                        amax_dK_bwd,
                        amax_dV_bwd,
                        amax_dP_bwd,
                    ) = graph_bwd.sdpa_fp8_backward(
                        q=q_bwd,
                        k=k_bwd,
                        v=v_bwd,
                        o=o_bwd,
                        dO=dO_bwd,
                        stats=stats_bwd,
                        descale_q=descale_q_bwd,
                        descale_k=descale_k_bwd,
                        descale_v=descale_v_bwd,
                        descale_o=descale_o_bwd,
                        descale_dO=descale_dO_bwd,
                        descale_s=descale_s_bwd,
                        descale_dP=descale_dP_bwd,
                        scale_s=scale_s_bwd,
                        scale_dQ=scale_dQ_bwd,
                        scale_dK=scale_dK_bwd,
                        scale_dV=scale_dV_bwd,
                        scale_dP=scale_dP_bwd,
                        attn_scale=attn_scale,
                        use_causal_mask=(args.attn_mask == "top_left"),
                        use_causal_mask_bottom_right=(args.attn_mask == "bottom_right"),
                        # The sliding-window band, as the fp8 forward and the half backward pass it.  `left_bound` ONLY: the
                        # binding folds `right_bound = 0` out of the causal flags and raises when both are given.  Without
                        # it a `--sliding_window_size` run built a PLAIN-causal fp8 backward while the FLOP model counted
                        # window pairs (the sm107 d256 fp8 SWA640 cell read 148 TFLOPS on 11.14 ms that way, 2026-09-24).
                        left_bound=left_bound,
                        dropout=dropout_tuple if is_dropout else None,
                        use_deterministic_algorithm=args.deterministic_bwd,
                        **thd_kwargs,
                    )
                elif args.data_type == "mxfp8":
                    # MXFP8 backward requires transposed tensor views and scale factors
                    # Q, K, V in FP8_E4M3
                    q_bwd = graph_bwd.tensor_like(query)
                    k_bwd = graph_bwd.tensor_like(key)
                    v_bwd = graph_bwd.tensor_like(value)

                    # Create transposed tensor views (separate storage with transposed strides)
                    q_t_bwd = graph_bwd.tensor_like(query)
                    k_t_bwd = graph_bwd.tensor_like(key)

                    # O in BFLOAT16 (forward output)
                    o_bwd = graph_bwd.tensor(
                        dim=output.size(),
                        stride=output.stride(),
                        data_type=cudnn.data_type.BFLOAT16,
                    )
                    # dO in FP8 and BFLOAT16
                    dO_bwd = graph_bwd.tensor_like(dOutput)
                    dO_t_bwd = graph_bwd.tensor_like(dOutput)
                    dO_f16_bwd = graph_bwd.tensor(
                        dim=dOutput.size(),
                        stride=dOutput.stride(),
                        data_type=cudnn.data_type.BFLOAT16,
                    )

                    # Scale factor tensors with E8M0 dtype and F8_128x4 reordering
                    # SF_Q: [b, h_q, s_q_padded, d_qk_scale_padded]
                    sf_q_bwd = graph_bwd.tensor(
                        dim=(batch_size, num_q_heads, s_q_padded, d_qk_scale_padded),
                        stride=(num_q_heads * s_q_padded * d_qk_scale_padded, s_q_padded * d_qk_scale_padded, d_qk_scale_padded, 1),
                        data_type=cudnn.data_type.FP8_E8M0,
                        reordering_type=cudnn.tensor_reordering.F8_128x4,
                    )
                    # SF_Q_T: [b, h_q, s_q_scale_padded, d_qk_padded]
                    sf_q_t_bwd = graph_bwd.tensor(
                        dim=(batch_size, num_q_heads, s_q_scale_padded, d_qk_padded),
                        stride=(num_q_heads * s_q_scale_padded * d_qk_padded, s_q_scale_padded * d_qk_padded, 1, s_q_scale_padded),
                        data_type=cudnn.data_type.FP8_E8M0,
                        reordering_type=cudnn.tensor_reordering.F8_128x4,
                    )
                    # SF_K: [b, h_kv, s_kv_padded, d_qk_scale_padded]
                    sf_k_bwd = graph_bwd.tensor(
                        dim=(batch_size, num_kv_heads, s_kv_padded, d_qk_scale_padded),
                        stride=(num_kv_heads * s_kv_padded * d_qk_scale_padded, s_kv_padded * d_qk_scale_padded, d_qk_scale_padded, 1),
                        data_type=cudnn.data_type.FP8_E8M0,
                        reordering_type=cudnn.tensor_reordering.F8_128x4,
                    )
                    # SF_K_T: [b, h_kv, s_kv_scale_padded, d_qk_padded]
                    sf_k_t_bwd = graph_bwd.tensor(
                        dim=(batch_size, num_kv_heads, s_kv_scale_padded, d_qk_padded),
                        stride=(num_kv_heads * s_kv_scale_padded * d_qk_padded, s_kv_scale_padded * d_qk_padded, 1, s_kv_scale_padded),
                        data_type=cudnn.data_type.FP8_E8M0,
                        reordering_type=cudnn.tensor_reordering.F8_128x4,
                    )
                    # SF_V: [b, h_kv, s_kv_padded, d_vo_scale_padded]
                    sf_v_bwd = graph_bwd.tensor(
                        dim=(batch_size, num_kv_heads, s_kv_padded, d_vo_scale_padded),
                        stride=(num_kv_heads * s_kv_padded * d_vo_scale_padded, s_kv_padded * d_vo_scale_padded, d_vo_scale_padded, 1),
                        data_type=cudnn.data_type.FP8_E8M0,
                        reordering_type=cudnn.tensor_reordering.F8_128x4,
                    )
                    # SF_dO: [b, h_q, s_q_padded, d_vo_scale_padded]
                    sf_dO_bwd = graph_bwd.tensor(
                        dim=(batch_size, num_q_heads, s_q_padded, d_vo_scale_padded),
                        stride=(num_q_heads * s_q_padded * d_vo_scale_padded, s_q_padded * d_vo_scale_padded, d_vo_scale_padded, 1),
                        data_type=cudnn.data_type.FP8_E8M0,
                        reordering_type=cudnn.tensor_reordering.F8_128x4,
                    )
                    # SF_dO_T: [b, h_q, s_q_scale_padded, d_vo_padded]
                    sf_dO_t_bwd = graph_bwd.tensor(
                        dim=(batch_size, num_q_heads, s_q_scale_padded, d_vo_padded),
                        stride=(num_q_heads * s_q_scale_padded * d_vo_padded, s_q_scale_padded * d_vo_padded, 1, s_q_scale_padded),
                        data_type=cudnn.data_type.FP8_E8M0,
                        reordering_type=cudnn.tensor_reordering.F8_128x4,
                    )

                    (
                        dQ_bwd,
                        dK_bwd,
                        dV_bwd,
                        amax_dQ_bwd,
                        amax_dK_bwd,
                        amax_dV_bwd,
                    ) = graph_bwd.sdpa_mxfp8_backward(
                        q=q_bwd,
                        q_T=q_t_bwd,
                        k=k_bwd,
                        k_T=k_t_bwd,
                        v=v_bwd,
                        o_f16=o_bwd,
                        dO_f16=dO_f16_bwd,
                        dO=dO_bwd,
                        dO_T=dO_t_bwd,
                        stats=stats_bwd,
                        descale_q=sf_q_bwd,
                        descale_q_T=sf_q_t_bwd,
                        descale_k=sf_k_bwd,
                        descale_k_T=sf_k_t_bwd,
                        descale_v=sf_v_bwd,
                        descale_dO=sf_dO_bwd,
                        descale_dO_T=sf_dO_t_bwd,
                        attn_scale=attn_scale,
                        use_causal_mask=(args.attn_mask == "top_left"),
                        use_causal_mask_bottom_right=(args.attn_mask == "bottom_right"),
                        left_bound=left_bound,
                        diagonal_alignment=diagonal_align,
                        use_deterministic_algorithm=args.deterministic_bwd,
                    )
                else:
                    q_bwd = graph_bwd.tensor_like(query)
                    k_bwd = graph_bwd.tensor_like(key)
                    v_bwd = graph_bwd.tensor_like(value)
                    o_bwd = graph_bwd.tensor_like(output)
                    dO_bwd = graph_bwd.tensor_like(dOutput)
                    thd_kwargs = {}
                    if thd:
                        thd_bwd = {name: graph_bwd.tensor_like(t) for name, t in thd_buffers.items()}
                        for t, name in ((q_bwd, "q"), (k_bwd, "k"), (v_bwd, "v"), (o_bwd, "o"), (dO_bwd, "o"), (stats_bwd, "stats")):
                            t.set_ragged_offset(thd_bwd[name])
                        thd_kwargs = dict(use_padding_mask=True, seq_len_q=thd_bwd["seq_len_q"], seq_len_kv=thd_bwd["seq_len_kv"], **thd_totals)

                    dQ_bwd, dK_bwd, dV_bwd = graph_bwd.sdpa_backward(
                        q=q_bwd,
                        k=k_bwd,
                        v=v_bwd,
                        o=o_bwd,
                        dO=dO_bwd,
                        stats=stats_bwd,
                        attn_scale=attn_scale,
                        diagonal_alignment=diagonal_align,
                        diagonal_band_left_bound=left_bound,
                        diagonal_band_right_bound=right_bound,
                        dropout=dropout_tuple if is_dropout else None,
                        use_deterministic_algorithm=args.deterministic_bwd,
                        **thd_kwargs,
                    )

                if args.data_type == "fp8":
                    dQ_bwd.set_output(True).set_dim(dQuery.size()).set_stride(dQuery.stride()).set_data_type(cudnn.data_type.FP8_E4M3)
                    dK_bwd.set_output(True).set_dim(dKey.size()).set_stride(dKey.stride()).set_data_type(cudnn.data_type.FP8_E4M3)
                    dV_bwd.set_output(True).set_dim(dValue.size()).set_stride(dValue.stride()).set_data_type(cudnn.data_type.FP8_E4M3)
                    amax_dQ_bwd.set_output(True).set_dim(amax_dQ_gpu.size()).set_stride(amax_dQ_gpu.stride()).set_data_type(cudnn.data_type.FLOAT)
                    amax_dK_bwd.set_output(True).set_dim(amax_dK_gpu.size()).set_stride(amax_dK_gpu.stride()).set_data_type(cudnn.data_type.FLOAT)
                    amax_dV_bwd.set_output(True).set_dim(amax_dV_gpu.size()).set_stride(amax_dV_gpu.stride()).set_data_type(cudnn.data_type.FLOAT)
                    amax_dP_bwd.set_output(True).set_dim(amax_dP_gpu.size()).set_stride(amax_dP_gpu.stride()).set_data_type(cudnn.data_type.FLOAT)
                    if thd:
                        for t, name in ((dQ_bwd, "q"), (dK_bwd, "k"), (dV_bwd, "v")):
                            t.set_ragged_offset(thd_bwd[name])
                elif args.data_type == "mxfp8":
                    # MXFP8 backward outputs in BFLOAT16
                    dQ_bwd.set_output(True).set_dim(dQuery.size()).set_stride(dQuery.stride()).set_data_type(cudnn.data_type.BFLOAT16)
                    dK_bwd.set_output(True).set_dim(dKey.size()).set_stride(dKey.stride()).set_data_type(cudnn.data_type.BFLOAT16)
                    dV_bwd.set_output(True).set_dim(dValue.size()).set_stride(dValue.stride()).set_data_type(cudnn.data_type.BFLOAT16)
                    # amax_dQ/dK/dV stay virtual on every leg, as Transformer Engine builds this graph (the gradients
                    # are half precision); validate() still needs their dims.
                    for _amax_t, _amax_gpu in ((amax_dQ_bwd, amax_dQ_gpu), (amax_dK_bwd, amax_dK_gpu), (amax_dV_bwd, amax_dV_gpu)):
                        _amax_t.set_dim(_amax_gpu.size()).set_stride(_amax_gpu.stride()).set_data_type(cudnn.data_type.FLOAT)
                else:
                    dQ_bwd.set_output(True).set_dim(dQuery.size()).set_stride(dQuery.stride())
                    dK_bwd.set_output(True).set_dim(dKey.size()).set_stride(dKey.stride())
                    dV_bwd.set_output(True).set_dim(dValue.size()).set_stride(dValue.stride())
                    if thd:
                        for t, name in ((dQ_bwd, "q"), (dK_bwd, "k"), (dV_bwd, "v")):
                            t.set_ragged_offset(thd_bwd[name])

                graph_bwd.validate()
                graph_bwd.build_operation_graph()
                _deselect_frost_sdpa(graph_bwd)
                graph_bwd.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
                if args.sdpa_backend == "cudnn_oss":
                    # FROST bwd currently ships only sdpa_bwd_sm120, so on other
                    # archs every cudnn_oss bwd case reports unsupported and is
                    # skipped; this probes rather than hard-codes that so new bwd
                    # engines light up when they land.
                    pin_frost_engine_or_skip(graph_bwd, "bwd", required=True)
                graph_bwd.check_support()
                if args.sdpa_backend == "cudnn_oss":
                    try:
                        graph_bwd.build_plans()
                    except Exception as e:
                        exit_unsupported(f"FROST OSS bwd engine failed to build: {e}")
                else:
                    graph_bwd.build_plans()

                if args.data_type == "fp8":
                    variant_pack_fwd = {
                        q_fwd: query,
                        k_fwd: key,
                        v_fwd: value,
                        o_fwd: output,
                        stats_fwd: stats,
                        descale_q_fwd: descale_q_gpu,
                        descale_k_fwd: descale_k_gpu,
                        descale_v_fwd: descale_v_gpu,
                        descale_s_fwd: descale_s_gpu,
                        scale_s_fwd: scale_s_gpu,
                        scale_o_fwd: scale_o_gpu,
                        amax_o_fwd: amax_o_gpu,
                    }

                    variant_pack_bwd = {
                        q_bwd: query,
                        k_bwd: key,
                        v_bwd: value,
                        o_bwd: output,
                        dQ_bwd: dQuery,
                        dK_bwd: dKey,
                        dV_bwd: dValue,
                        dO_bwd: dOutput,
                        stats_bwd: stats,
                        descale_q_bwd: descale_q_gpu,
                        descale_k_bwd: descale_k_gpu,
                        descale_v_bwd: descale_v_gpu,
                        descale_o_bwd: descale_o_gpu,
                        descale_s_bwd: descale_s_gpu,
                        descale_dP_bwd: descale_dP_gpu,
                        descale_dO_bwd: descale_dO_gpu,
                        scale_s_bwd: scale_s_gpu,
                        scale_dQ_bwd: scale_dQ_gpu,
                        scale_dK_bwd: scale_dK_gpu,
                        scale_dV_bwd: scale_dV_gpu,
                        scale_dP_bwd: scale_dP_gpu,
                        amax_dQ_bwd: amax_dQ_gpu,
                        amax_dK_bwd: amax_dK_gpu,
                        amax_dV_bwd: amax_dV_gpu,
                        amax_dP_bwd: amax_dP_gpu,
                    }

                    workspace = _reuse_workspace(workspace, max(graph_fwd.get_workspace_size(), graph_bwd.get_workspace_size()))
                elif args.data_type == "mxfp8":
                    # Create additional tensors needed for MXFP8 backward
                    # Output and dOutput in output_dtype format for backward
                    output_f16 = output.to(output_dtype)
                    dOutput_f16 = dOutput.float().to(output_dtype)
                    # Transposed tensors (use same data, just for passing to graph)
                    query_t = query.clone()
                    key_t = key.clone()
                    dOutput_t = dOutput.clone()

                    variant_pack_fwd = {
                        q_fwd: query,
                        k_fwd: key,
                        v_fwd: value,
                        o_fwd: output,
                        stats_fwd: stats,
                        sf_q_fwd: sf_q_gpu,
                        sf_k_fwd: sf_k_gpu,
                        sf_v_fwd: sf_v_gpu,
                        amax_o_fwd: amax_o_gpu,
                    }
                    variant_pack_bwd = {
                        q_bwd: query,
                        q_t_bwd: query_t,
                        k_bwd: key,
                        k_t_bwd: key_t,
                        v_bwd: value,
                        o_bwd: output_f16,
                        dO_bwd: dOutput,
                        dO_t_bwd: dOutput_t,
                        dO_f16_bwd: dOutput_f16,
                        stats_bwd: stats,
                        sf_q_bwd: sf_q_gpu,
                        sf_q_t_bwd: sf_q_t_gpu,
                        sf_k_bwd: sf_k_gpu,
                        sf_k_t_bwd: sf_k_t_gpu,
                        sf_v_bwd: sf_v_bwd_gpu,
                        sf_dO_bwd: sf_dO_gpu,
                        sf_dO_t_bwd: sf_dO_t_gpu,
                        dQ_bwd: dQuery,
                        dK_bwd: dKey,
                        dV_bwd: dValue,
                    }
                    workspace = _reuse_workspace(workspace, max(graph_fwd.get_workspace_size(), graph_bwd.get_workspace_size()))
                else:
                    variant_pack_fwd = {
                        q_fwd: query,
                        k_fwd: key,
                        v_fwd: value,
                        o_fwd: output,
                        stats_fwd: stats,
                    }
                    variant_pack_bwd = {
                        q_bwd: query,
                        k_bwd: key,
                        v_bwd: value,
                        o_bwd: output,
                        dO_bwd: dOutput,
                        stats_bwd: stats,
                        dQ_bwd: dQuery,
                        dK_bwd: dKey,
                        dV_bwd: dValue,
                    }
                    workspace = _reuse_workspace(workspace, max(graph_fwd.get_workspace_size(), graph_bwd.get_workspace_size()))
            else:
                if args.data_type == "fp8":
                    variant_pack_fwd = {
                        q_fwd: query,
                        k_fwd: key,
                        v_fwd: value,
                        o_fwd: output,
                        stats_fwd: stats,
                        descale_q_fwd: descale_q_gpu,
                        descale_k_fwd: descale_k_gpu,
                        descale_v_fwd: descale_v_gpu,
                        descale_s_fwd: descale_s_gpu,
                        scale_s_fwd: scale_s_gpu,
                        scale_o_fwd: scale_o_gpu,
                        amax_o_fwd: amax_o_gpu,
                    }
                    if o_block_scale:
                        variant_pack_fwd[sf_o_fwd] = sf_o_gpu
                    workspace = _reuse_workspace(workspace, graph_fwd.get_workspace_size())
                elif args.data_type == "mxfp8":
                    variant_pack_fwd = {
                        q_fwd: query,
                        k_fwd: key,
                        v_fwd: value,
                        o_fwd: output,
                        stats_fwd: stats,
                        sf_q_fwd: sf_q_gpu,
                        sf_k_fwd: sf_k_gpu,
                        sf_v_fwd: sf_v_gpu,
                        amax_o_fwd: amax_o_gpu,
                    }
                    if o_block_scale:
                        variant_pack_fwd[sf_o_fwd] = sf_o_gpu
                        if scale_o_fwd is not None:
                            variant_pack_fwd[scale_o_fwd] = scale_o_gpu
                    workspace = _reuse_workspace(workspace, graph_fwd.get_workspace_size())
                else:
                    variant_pack_fwd = {
                        q_fwd: query,
                        k_fwd: key,
                        v_fwd: value,
                        o_fwd: output,
                    }
                    if not is_infer:
                        variant_pack_fwd[stats_fwd] = stats
                    workspace = _reuse_workspace(workspace, graph_fwd.get_workspace_size())
            if thd:
                variant_pack_fwd.update({thd_fwd[name]: t for name, t in thd_buffers.items()})
                if run_bwd:
                    variant_pack_bwd.update({thd_bwd[name]: t for name, t in thd_buffers.items()})
            if is_dropout:
                variant_pack_fwd[seed_fwd] = dropout_seed
                variant_pack_fwd[offset_fwd] = dropout_offset
                if run_bwd:
                    variant_pack_bwd[seed_bwd] = dropout_seed
                    variant_pack_bwd[offset_bwd] = dropout_offset
            HOST["host_build_ms"] = (time.perf_counter() - _t_build) * 1e3
    ## Done setting up cuDNN graph.

    # For backends MATH, EFFICIENT_ATTENTION, CUDNN_ATTENTION, PYTORCH_FLASH_ATTENTION
    if args.attn_mask == "bottom_right" and args.sdpa_backend.startswith("pyt_"):
        raise ValueError("bottom_right attention mask is only supported with the 'cudnn' backend, not PyTorch backends")

    def pyt_backend_sdpa(query, key, value, backend):
        with sdpa_kernel(backends=[backend]):
            return torch.nn.functional.scaled_dot_product_attention(
                query,
                key,
                value,
                enable_gqa=enable_gqa,
                is_causal=args.attn_mask in ("top_left", "bottom_right"),
            )

    # FlashAttention centers both window radii on its bottom-right diagonal.
    flash_causal = args.attn_mask != "no_mask"
    width = args.sliding_window_size
    flash_window = (width - 1, 0) if width is not None else (None, None)
    reverse_reference = False
    if args.attn_mask == "top_left" and q_seqlen != kv_seqlen:
        shift = q_seqlen - kv_seqlen
        flash_causal = False
        # Relative to bottom-right, top-left has right radius shift and left radius W - 1 - shift.
        if shift >= 0 and (width is None or width > shift):
            flash_window = (None if width is None else width - 1 - shift, shift)
        else:
            if args.sdpa_backend.startswith("flash_attention"):
                exit_unsupported(f"{args.sdpa_backend} cannot express this rectangular top-left mask with native window radii")
            # For the untimed reference, reverse Q and KV. The top-left band
            # becomes a bottom-right band pointing toward increasing key indices.
            reverse_reference = True
            flash_window = (0, None if width is None else width - 1)
    # FA2 and FA3 require integer radii. FA4 uses None for an unbounded side.
    flash_window_int = tuple(-1 if radius is None else radius for radius in flash_window)

    if args.sdpa_backend == "flash_attention":
        import flash_attn
        from flash_attn import flash_attn_func

        # Flash Attention Native
        def flash_attention_sdpa(query, key, value):
            return flash_attn_func(
                query,
                key,
                value,
                causal=flash_causal,
                window_size=flash_window_int,
                deterministic=args.deterministic_bwd,
            )

    if args.sdpa_backend == "flash_attention_3":
        from flash_attn_interface import flash_attn_func as fa3_func

        def flash_attention_3_sdpa(query, key, value):
            return fa3_func(
                query,
                key,
                value,
                causal=flash_causal,
                window_size=flash_window_int,
                deterministic=args.deterministic_bwd,
            )

    if args.sdpa_backend == "flash_attention_4" or (not args.skip_ref):
        from flash_attn.cute.interface import flash_attn_func as fa4_func

        # flash_attn_func's own default is num_splits=1 (never split KV); 0 engages
        # FA4's split-KV heuristic. Always pass the resolved value explicitly.
        # SM120's forward kernel only supports num_splits=1 (the heuristic path
        # asserts there), so the auto default resolves to 1 on that arch.
        fa4_num_splits = args.fa4_num_splits
        if fa4_num_splits == 0 and torch.cuda.get_device_capability()[0] == 12:
            fa4_num_splits = 1

        def flash_attention_4_sdpa(query, key, value):
            if reverse_reference:
                query, key, value = (t.flip([1]) for t in (query, key, value))
            kwargs = dict(
                causal=flash_causal,
                window_size=flash_window,
                deterministic=args.deterministic_bwd,
                num_splits=fa4_num_splits,
            )
            output, _ = fa4_func(
                query,
                key,
                value,
                **kwargs,
            )
            return output.flip([1]) if reverse_reference else output

    def get_sdpa_function(backend):
        if backend == "pyt_math":
            return functools.partial(pyt_backend_sdpa, backend=SDPBackend.MATH)
        elif backend == "pyt_efficient_attention":
            return functools.partial(pyt_backend_sdpa, backend=SDPBackend.EFFICIENT_ATTENTION)
        elif backend == "pyt_flash_attention":
            return functools.partial(pyt_backend_sdpa, backend=SDPBackend.FLASH_ATTENTION)
        elif backend == "pyt_cudnn":
            return functools.partial(pyt_backend_sdpa, backend=SDPBackend.CUDNN_ATTENTION)
        elif backend == "flash_attention":
            return flash_attention_sdpa
        elif backend == "flash_attention_3":
            return flash_attention_3_sdpa
        elif backend == "flash_attention_4":
            return flash_attention_4_sdpa
        elif backend in ("cudnn", "cudnn_oss", "cudnn_auto"):
            return None  # Will be set up separately
        else:
            raise ValueError(f"Invalid backend: {backend}")

    # Util function for addressing different qkv formats for each backend
    def preprocess_qkv(query, key, value, backend):
        if backend.startswith("pyt_") or backend in ("cudnn", "cudnn_oss", "cudnn_auto"):
            return query, key, value
        elif backend.startswith("flash_attention"):
            query = torch.swapaxes(query, 1, 2)
            key = torch.swapaxes(key, 1, 2)
            value = torch.swapaxes(value, 1, 2)
            return query, key, value
        else:
            raise ValueError(f"Invalid backend: {backend}")

    # Util function addressing different qkvo formats for each backend
    def postprocess_qkvo(query, key, value, output, backend):
        if backend.startswith("pyt_") or backend in ("cudnn", "cudnn_oss", "cudnn_auto"):
            return query, key, value, output
        elif backend.startswith("flash_attention"):
            output = torch.swapaxes(output, 1, 2)
            query = torch.swapaxes(query, 1, 2)
            key = torch.swapaxes(key, 1, 2)
            value = torch.swapaxes(value, 1, 2)
            return query, key, value, output
        else:
            raise ValueError(f"Invalid backend: {backend}")

    def postprocess_dqdkdvdo(dQuery, dKey, dValue, dOutput, backend):
        if backend.startswith("pyt_") or backend in ("cudnn", "cudnn_oss", "cudnn_auto"):
            return dQuery, dKey, dValue, dOutput
        elif backend.startswith("flash_attention"):
            dQuery = torch.swapaxes(dQuery, 1, 2)
            dKey = torch.swapaxes(dKey, 1, 2)
            dValue = torch.swapaxes(dValue, 1, 2)
            dOutput = torch.swapaxes(dOutput, 1, 2)
            return dQuery, dKey, dValue, dOutput
        else:
            raise ValueError(f"Invalid backend: {backend}")

    def check_reference(query, key, value, output, gradients, d_output):
        # The measured tensors are in BHSD after postprocessing. FA4 takes and returns BSHD.
        ref_inputs = preprocess_qkv(query, key, value, "flash_attention_4")
        output_ref = flash_attention_4_sdpa(*ref_inputs).transpose(1, 2)
        comparisons = [(output, output_ref, 1e-2)]
        if gradients:
            ref_grads = torch.autograd.grad(output_ref, (query, key, value), d_output)
            comparisons.extend((actual, expected, 2e-2) for actual, expected in zip(gradients, ref_grads))

        max_diffs = []
        for actual, expected, tol in comparisons:
            torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)
            max_diffs.append((actual.detach() - expected.detach()).abs().max())
        return torch.stack(max_diffs).max().item()

    # Util functions for calculating flops and tflops/s achieved
    def flops(
        batch_size,
        q_seqlen,
        kv_seqlen,
        head_dim_qk,
        head_dim_vo,
        num_q_heads,
        attn_mask,
        mode="fwd",
        sliding_window_size=None,
    ):
        assert mode in ["fwd", "bwd", "fwd_bwd"]

        @functools.lru_cache(maxsize=None)
        def nonmasked_elems(s_q, s_kv):
            if attn_mask == "no_mask":
                return s_q * s_kv
            if attn_mask in ("top_left", "bottom_right"):
                return count_causal_nonmasked_elems(s_q, s_kv, attn_mask, sliding_window_size)
            raise ValueError(f"Unknown attn_mask: {attn_mask}")

        # THD counts each sequence at its own lengths.
        if thd:
            num_nonmasked_elems = sum(nonmasked_elems(int(s_q), int(s_kv)) for s_q, s_kv in zip(thd_q_lens, thd_kv_lens))
        else:
            num_nonmasked_elems = batch_size * nonmasked_elems(q_seqlen, kv_seqlen)
        # BMM FLOPs: 2 * M * N * K.
        # Here, M*N = num_nonmasked_elems per head, summed over the batch; add the num_q_heads multiplier.
        # Forward: 2 BMMs => (1 x head_dim_qk) + (1 x head_dim_vo)
        # Backward: 5 BMMs => (3 x head_dim_qk) + (2 x head_dim_vo)
        base = num_q_heads * num_nonmasked_elems * 2
        if mode == "fwd":
            result = base * (head_dim_qk + head_dim_vo)
        elif mode == "bwd":
            result = base * (3 * head_dim_qk + 2 * head_dim_vo)
        else:  # fwd_bwd
            result = base * (4 * head_dim_qk + 3 * head_dim_vo)
        return result

    def tflops_per_sec(
        batch_size,
        q_seqlen,
        kv_seqlen,
        head_dim_qk,
        head_dim_vo,
        num_q_heads,
        attn_mask,
        time,
        mode="fwd",
        sliding_window_size=None,
    ):
        assert mode in ["fwd", "bwd", "fwd_bwd"]
        f = flops(
            batch_size,
            q_seqlen,
            kv_seqlen,
            head_dim_qk,
            head_dim_vo,
            num_q_heads,
            attn_mask,
            mode,
            sliding_window_size,
        )
        return f / time / 1e9 if not math.isnan(time) else 0.0  # Assume time is in msec

    ###### Done setting up SDPA function for each backend #######
    #############################################################

    ###### SDPA Benchmark -- Run ######
    ## Print System Info
    if args.verbose:
        print(f"[INFO] {torch.__version__ = }")
        print(f"[INFO] {torch.version.cuda = }")
        print(f"[INFO] {torch.cuda.is_available() = }")
        print(f"[INFO] {torch.cuda.device_count() = }")
        print(f"[INFO] {torch.cuda.current_device() = }")
        print(f"[INFO] {torch.cuda.get_device_name(torch.cuda.current_device()) = }")
        if args.sdpa_backend == "pyt_cudnn":
            print(f"[INFO] {torch.backends.cudnn.version() = }")
            print(f"[INFO] {torch.backends.cudnn.enabled = }")
        elif args.sdpa_backend == "flash_attention":
            print(f"[INFO] {flash_attn.__version__ = }")

    forward_times = []
    backward_times = []
    reference_diffs = []

    total_iters = num_iters + dry_run_iters

    first_error = True  # For suppressing error message beyond first error
    sdpa_function = get_sdpa_function(args.sdpa_backend)

    # Sample SM clock throughout the benchmark window so SOL% uses the actual
    # boost clock the kernel ran at rather than nvml's (often-stale) max.
    _clock_sampler = _SmClockSampler()
    _clock_sampler.start()
    for i in range(total_iters):
        # FP8/MXFP8 needs randn in bfloat16 then convert (randn doesn't support fp8 well)
        randn_dtype = torch.bfloat16 if args.data_type in ("fp8", "mxfp8") else target_dtype
        query = (
            torch.randn(batch_size, q_seqlen, num_q_heads, head_dim_qk, dtype=randn_dtype, device=device, requires_grad=True).to(target_dtype).transpose(1, 2)
        )
        key = (
            torch.randn(batch_size, kv_seqlen, num_kv_heads, head_dim_qk, dtype=randn_dtype, device=device, requires_grad=True).to(target_dtype).transpose(1, 2)
        )
        value = (
            torch.randn(batch_size, kv_seqlen, num_kv_heads, head_dim_vo, dtype=randn_dtype, device=device, requires_grad=True).to(target_dtype).transpose(1, 2)
        )

        # cuDNN-specific FP8 descale/scale/amax tensors
        if args.data_type == "fp8" and is_cudnn_fe:
            descale_q_gpu = torch.ones(1, 1, 1, 1, dtype=torch.float, device=device)
            descale_k_gpu = torch.ones(1, 1, 1, 1, dtype=torch.float, device=device)
            descale_v_gpu = torch.ones(1, 1, 1, 1, dtype=torch.float, device=device)
            descale_s_gpu = torch.ones(1, 1, 1, 1, dtype=torch.float, device=device)
            descale_o_gpu = torch.ones(1, 1, 1, 1, dtype=torch.float, device=device)
            descale_dO_gpu = torch.ones(1, 1, 1, 1, dtype=torch.float, device=device)
            descale_dP_gpu = torch.ones(1, 1, 1, 1, dtype=torch.float, device=device)
            scale_s_gpu = torch.ones(1, 1, 1, 1, dtype=torch.float, device=device)
            scale_o_gpu = torch.ones(1, 1, 1, 1, dtype=torch.float, device=device)
            scale_dQ_gpu = torch.ones(1, 1, 1, 1, dtype=torch.float, device=device)
            scale_dK_gpu = torch.ones(1, 1, 1, 1, dtype=torch.float, device=device)
            scale_dV_gpu = torch.ones(1, 1, 1, 1, dtype=torch.float, device=device)
            scale_dP_gpu = torch.ones(1, 1, 1, 1, dtype=torch.float, device=device)
            amax_o_gpu = torch.zeros(1, 1, 1, 1, dtype=torch.float, device=device)
            amax_dQ_gpu = torch.zeros(1, 1, 1, 1, dtype=torch.float, device=device)
            amax_dK_gpu = torch.zeros(1, 1, 1, 1, dtype=torch.float, device=device)
            amax_dV_gpu = torch.zeros(1, 1, 1, 1, dtype=torch.float, device=device)
            amax_dP_gpu = torch.zeros(1, 1, 1, 1, dtype=torch.float, device=device)

        query, key, value = preprocess_qkv(query, key, value, args.sdpa_backend)
        if is_cudnn_fe:
            dOutput = new_cudnn_doutput()
            if args.data_type == "mxfp8":
                if o_block_scale == 16:
                    # FP4 O: the packed byte container (two E2M1 per byte).
                    output = (
                        torch.empty(batch_size, q_seqlen, num_q_heads, head_dim_vo // 2, dtype=torch.uint8, device=device)
                        .view(torch.float4_e2m1fn_x2)
                        .transpose(1, 2)
                    )
                else:
                    output = torch.empty(batch_size, q_seqlen, num_q_heads, head_dim_vo, dtype=output_dtype, device=device).transpose(1, 2)
                # MXFP8 backward outputs use the same dtype as forward output
                dQuery = torch.empty(batch_size, num_q_heads, q_seqlen, head_dim_qk, dtype=output_dtype, device=device)
                dKey = torch.empty(batch_size, num_kv_heads, kv_seqlen, head_dim_qk, dtype=output_dtype, device=device)
                dValue = torch.empty(batch_size, num_kv_heads, kv_seqlen, head_dim_vo, dtype=output_dtype, device=device)
            else:
                output = torch.empty(batch_size, q_seqlen, num_q_heads, head_dim_vo, dtype=target_dtype, device=device).transpose(1, 2)
                dQuery = torch.empty_like(query)
                dKey = torch.empty_like(key)
                dValue = torch.empty_like(value)
            stats = _new_stats()
            if is_dropout:
                dropout_seed = torch.full((1, 1, 1, 1), 123456, dtype=torch.int64, device="cuda")
                dropout_offset = torch.full((1, 1, 1, 1), 789, dtype=torch.int64, device="cuda")

            # Rebind the new tensors, but reuse the workspace allocated for these
            # fixed graph plans. Replacing it here temporarily keeps two full
            # workspaces alive and can OOM before an otherwise fitting launch.
            if run_bwd:
                if args.data_type == "fp8":
                    variant_pack_fwd = {
                        q_fwd: query,
                        k_fwd: key,
                        v_fwd: value,
                        o_fwd: output,
                        stats_fwd: stats,
                        descale_q_fwd: descale_q_gpu,
                        descale_k_fwd: descale_k_gpu,
                        descale_v_fwd: descale_v_gpu,
                        descale_s_fwd: descale_s_gpu,
                        scale_s_fwd: scale_s_gpu,
                        scale_o_fwd: scale_o_gpu,
                        amax_o_fwd: amax_o_gpu,
                    }
                    variant_pack_bwd = {
                        q_bwd: query,
                        k_bwd: key,
                        v_bwd: value,
                        o_bwd: output,
                        dQ_bwd: dQuery,
                        dK_bwd: dKey,
                        dV_bwd: dValue,
                        dO_bwd: dOutput,
                        stats_bwd: stats,
                        descale_q_bwd: descale_q_gpu,
                        descale_k_bwd: descale_k_gpu,
                        descale_v_bwd: descale_v_gpu,
                        descale_o_bwd: descale_o_gpu,
                        descale_s_bwd: descale_s_gpu,
                        descale_dP_bwd: descale_dP_gpu,
                        descale_dO_bwd: descale_dO_gpu,
                        scale_s_bwd: scale_s_gpu,
                        scale_dQ_bwd: scale_dQ_gpu,
                        scale_dK_bwd: scale_dK_gpu,
                        scale_dV_bwd: scale_dV_gpu,
                        scale_dP_bwd: scale_dP_gpu,
                        amax_dQ_bwd: amax_dQ_gpu,
                        amax_dK_bwd: amax_dK_gpu,
                        amax_dV_bwd: amax_dV_gpu,
                        amax_dP_bwd: amax_dP_gpu,
                    }
                elif args.data_type == "mxfp8":
                    # MXFP8 backward needs additional tensors
                    output_f16 = output.to(output_dtype)
                    dOutput_f16 = dOutput.float().to(output_dtype)
                    query_t = query.clone()
                    key_t = key.clone()
                    dOutput_t = dOutput.clone()

                    variant_pack_fwd = {
                        q_fwd: query,
                        k_fwd: key,
                        v_fwd: value,
                        o_fwd: output,
                        stats_fwd: stats,
                        sf_q_fwd: sf_q_gpu,
                        sf_k_fwd: sf_k_gpu,
                        sf_v_fwd: sf_v_gpu,
                        amax_o_fwd: amax_o_gpu,
                    }
                    variant_pack_bwd = {
                        q_bwd: query,
                        q_t_bwd: query_t,
                        k_bwd: key,
                        k_t_bwd: key_t,
                        v_bwd: value,
                        o_bwd: output_f16,
                        dO_bwd: dOutput,
                        dO_t_bwd: dOutput_t,
                        dO_f16_bwd: dOutput_f16,
                        stats_bwd: stats,
                        sf_q_bwd: sf_q_gpu,
                        sf_q_t_bwd: sf_q_t_gpu,
                        sf_k_bwd: sf_k_gpu,
                        sf_k_t_bwd: sf_k_t_gpu,
                        sf_v_bwd: sf_v_bwd_gpu,
                        sf_dO_bwd: sf_dO_gpu,
                        sf_dO_t_bwd: sf_dO_t_gpu,
                        dQ_bwd: dQuery,
                        dK_bwd: dKey,
                        dV_bwd: dValue,
                        amax_dQ_bwd: amax_dQ_gpu,
                        amax_dK_bwd: amax_dK_gpu,
                        amax_dV_bwd: amax_dV_gpu,
                    }
                else:
                    variant_pack_fwd = {
                        q_fwd: query,
                        k_fwd: key,
                        v_fwd: value,
                        o_fwd: output,
                        stats_fwd: stats,
                    }
                    variant_pack_bwd = {
                        q_bwd: query,
                        k_bwd: key,
                        v_bwd: value,
                        o_bwd: output,
                        dO_bwd: dOutput,
                        stats_bwd: stats,
                        dQ_bwd: dQuery,
                        dK_bwd: dKey,
                        dV_bwd: dValue,
                    }
            else:
                if args.data_type == "fp8":
                    variant_pack_fwd = {
                        q_fwd: query,
                        k_fwd: key,
                        v_fwd: value,
                        o_fwd: output,
                        stats_fwd: stats,
                        descale_q_fwd: descale_q_gpu,
                        descale_k_fwd: descale_k_gpu,
                        descale_v_fwd: descale_v_gpu,
                        descale_s_fwd: descale_s_gpu,
                        scale_s_fwd: scale_s_gpu,
                        scale_o_fwd: scale_o_gpu,
                        amax_o_fwd: amax_o_gpu,
                    }
                    if o_block_scale:
                        variant_pack_fwd[sf_o_fwd] = sf_o_gpu
                elif args.data_type == "mxfp8":
                    variant_pack_fwd = {
                        q_fwd: query,
                        k_fwd: key,
                        v_fwd: value,
                        o_fwd: output,
                        stats_fwd: stats,
                        sf_q_fwd: sf_q_gpu,
                        sf_k_fwd: sf_k_gpu,
                        sf_v_fwd: sf_v_gpu,
                        amax_o_fwd: amax_o_gpu,
                    }
                    if o_block_scale:
                        variant_pack_fwd[sf_o_fwd] = sf_o_gpu
                        if scale_o_fwd is not None:
                            variant_pack_fwd[scale_o_fwd] = scale_o_gpu
                else:
                    variant_pack_fwd = {
                        q_fwd: query,
                        k_fwd: key,
                        v_fwd: value,
                        o_fwd: output,
                    }
                    if not is_infer:
                        variant_pack_fwd[stats_fwd] = stats
            if thd:
                variant_pack_fwd.update({thd_fwd[name]: t for name, t in thd_buffers.items()})
                if run_bwd:
                    variant_pack_bwd.update({thd_bwd[name]: t for name, t in thd_buffers.items()})
            if is_dropout:
                variant_pack_fwd[seed_fwd] = dropout_seed
                variant_pack_fwd[offset_fwd] = dropout_offset
                if run_bwd:
                    variant_pack_bwd[seed_bwd] = dropout_seed
                    variant_pack_bwd[offset_bwd] = dropout_offset
        else:
            dOutput = torch.randn(*query.shape[:-1], head_dim_vo, dtype=randn_dtype, device=device).to(target_dtype)

        l2_flush_buffer.zero_()

        # Run kernel with profiler for forward if requested, else run unprofiled to prep for backward
        if run_fwd and args.graph_replay > 0 and is_cudnn_fe:
            fwd_time = _time_graph_replay_ms(_run_forward_once, args.graph_replay)
            if i >= dry_run_iters:
                forward_times.append(fwd_time)
        elif run_fwd and _EVENT_TIMING:
            # CUPTI already known unavailable -> ONE execution, timed with events.
            fwd_time = _time_region_ms(_run_forward_once)
            if i >= dry_run_iters:
                forward_times.append(fwd_time)
        elif run_fwd:
            with profile(activities=[ProfilerActivity.CUDA], record_shapes=True) as prof:
                with record_function("sdpa.forward"):  # Custom marker
                    if is_cudnn_fe:
                        graph_fwd.execute(variant_pack_fwd, workspace)
                    else:
                        output = sdpa_function(query, key, value)
                torch.cuda.synchronize()  # Ensure all kernels finish

            # Filter profiler results by kernel name prefix
            matched_kernels = [
                item
                for item in prof.key_averages()
                # Substring, as in the backward filter below: cuDNN's split-KV
                # reduction is `void cudnn::fusion::lean_reduction_kernel<...>`, so
                # the prefix test dropped it from the cuDNN forward time while the
                # FROST combine (`cudnn_kernel_cutlass__combine...`) was counted.
                if "cudnn" in item.key
                or item.key.startswith("kernel_cutlass")
                or "pytorch_flash::" in item.key
                or "flash::" in item.key
                or "flashinfer::" in item.key
                or "at::native::" in item.key
                or "cutlass3x" in item.key
                or "(anonymous namespace)::" in item.key
                or item.key.startswith("fmha_")
            ]
            # "No events at all" is the wrong test for a dead CUPTI: even a
            # healthy profiler reports runtime-API entries (cudaMalloc,
            # cudaLaunchKernel, ...) that carry device_time == 0 alongside the
            # real kernel activity. Distinguish on DEVICE time, so that a run
            # which recorded kernels but matched no name filter still raises
            # below instead of being silently re-timed as a wider region.
            device_events = [item for item in prof.key_averages() if item.device_time > 0]
            if len(matched_kernels) >= 1:
                # device_time_total, NOT device_time: key_averages() aggregates by
                # kernel name and device_time is the per-occurrence MEAN, so a
                # kernel launched n times per pass was being counted once.
                fwd_time = sum(item.device_time_total for item in matched_kernels) / 1000
                if i >= dry_run_iters:
                    forward_times.append(fwd_time)
            elif not device_events:
                # No device time was recorded at all -> CUPTI could not attach.
                # Switch the whole run to CUDA-event timing and say so loudly;
                # a silently-empty profiler must never ship as a 0.000 ms row.
                _EVENT_TIMING = True
                print(
                    "WARNING: CUPTI unavailable on this device - falling back to CUDA-event timing. "
                    "These are WALL times for the region, not summed kernel device times; "
                    "do not compare them against CUPTI-timed rows.",
                    file=sys.stderr,
                )
                fwd_time = _time_region_ms(_run_forward_once)
                if i >= dry_run_iters:
                    forward_times.append(fwd_time)
            else:
                raise RuntimeError(
                    "torch.profiler recorded CUDA events for the forward pass but none matched the known kernel-name filters; "
                    "add the new kernel prefix to the matched_kernels filter instead of shipping a 0.000 ms row"
                )
        else:
            if is_cudnn_fe:
                graph_fwd.execute(variant_pack_fwd, workspace)
            else:
                output = sdpa_function(query, key, value)
            torch.cuda.synchronize()

        if run_bwd:
            # Run backward pass

            l2_flush_buffer.zero_()

            with profile(activities=[ProfilerActivity.CUDA], record_shapes=True) as prof:
                with record_function("sdpa.backward"):  # Custom marker
                    if is_cudnn_fe:
                        graph_bwd.execute(variant_pack_bwd, workspace)
                    else:
                        query.retain_grad()
                        key.retain_grad()
                        value.retain_grad()
                        output.backward(dOutput)

                        dQuery = query.grad
                        dKey = key.grad
                        dValue = value.grad

                        query.grad = None
                        key.grad = None
                        value.grad = None
                torch.cuda.synchronize()

            matched_kernels = [
                item
                for item in prof.key_averages()
                if "cudnn" in item.key
                or item.key.startswith("kernel_cutlass")
                or "pytorch_flash::" in item.key
                or "flash::" in item.key
                or "flashinfer::" in item.key
                or "at::native::" in item.key
                or "cutlass3x" in item.key
                or "(anonymous namespace)::" in item.key
                or item.key.startswith("fmha_")
            ]
            if args.graph_replay > 0 and is_cudnn_fe:
                bwd_time = _time_graph_replay_ms(lambda: graph_bwd.execute(variant_pack_bwd, workspace, handle=_replay_handle), args.graph_replay)
                if i >= dry_run_iters:
                    backward_times.append(bwd_time)
            elif len(matched_kernels) >= 1:
                # device_time_total, NOT device_time: key_averages() aggregates by
                # kernel name and device_time is the per-occurrence MEAN, so a
                # kernel launched n times per pass was being counted once.
                bwd_time = sum(item.device_time_total for item in matched_kernels) / 1000
                if i >= dry_run_iters:
                    backward_times.append(bwd_time)
            elif not prof.key_averages():
                raise RuntimeError("torch.profiler recorded no CUDA events for the backward pass (CUPTI init failure?); refusing to emit unusable timings")
            else:
                raise RuntimeError(
                    "torch.profiler recorded CUDA events for the backward pass but none matched the known kernel-name filters; "
                    "add the new kernel prefix to the matched_kernels filter instead of shipping a 0.000 ms row"
                )

            dQuery, dKey, dValue, dOutput = postprocess_dqdkdvdo(dQuery, dKey, dValue, dOutput, args.sdpa_backend)

        (
            query,
            key,
            value,
            output,
        ) = postprocess_qkvo(query, key, value, output, args.sdpa_backend)
        if args.data_type not in ("fp8", "mxfp8") and not args.skip_ref:
            try:
                reference_diffs.append(check_reference(query, key, value, output, (dQuery, dKey, dValue) if run_bwd else (), dOutput))
            except Exception as e:
                if first_error:
                    print(
                        f"[WARN] Failed reference check. Target backend has been run, but output has not been validated. Failure may be due to incorrect output or reference function failure."
                    )
                    print(f"[WARN] See error message: {e}")
                    first_error = False
                reference_diffs.append(float("nan"))

        if is_cudnn_fe:
            del query, key, value, output, dQuery, dKey, dValue, dOutput, stats
        else:
            del query, key, value, output

    _clock_sampler.stop()

    ## print results
    fwd_median_time = (
        np.median(np.array(forward_times[5:])) if len(forward_times) > 5 else (np.median(np.array(forward_times)) if len(forward_times) > 0 else 0.0)
    )
    fwd_tflops = 0.0
    if run_fwd and fwd_median_time > 0:
        fwd_tflops = tflops_per_sec(
            args.batch_size,
            args.q_seqlen,
            args.kv_seqlen,
            head_dim_qk,
            head_dim_vo,
            args.num_q_heads,
            args.attn_mask,
            fwd_median_time,
            "fwd",
            args.sliding_window_size,
        )

    bwd_median_time = (
        np.median(np.array(backward_times[5:])) if len(backward_times) > 5 else (np.median(np.array(backward_times)) if len(backward_times) > 0 else 0.0)
    )
    bwd_sliding_window = args.sliding_window_size
    bwd_tflops = 0.0
    if run_bwd and bwd_median_time > 0:
        bwd_tflops = tflops_per_sec(
            args.batch_size,
            args.q_seqlen,
            args.kv_seqlen,
            head_dim_qk,
            head_dim_vo,
            args.num_q_heads,
            args.attn_mask,
            bwd_median_time,
            "bwd",
            bwd_sliding_window,
        )

    # Compute MMA SOL% using the per-arch FLOPs/clk/SM table and the actual
    # sampled boost clock observed during the benchmark window.
    _peak_mma_tflops = None
    # Why the peak is unavailable, when it is -- the two causes need different
    # advice and conflating them sends the user after the wrong one.
    _peak_unavailable = "unavailable"
    try:
        _flops_per_clk_per_sm = _peak_flops_per_clock_per_sm(args.data_type)
        _num_sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        _sampled_mhz = _clock_sampler.peak_mhz()
        if _flops_per_clk_per_sm is None:
            # No dense-MMA peak modelled for this dtype / arch (e.g. --data_type float).
            _peak_unavailable = f"no MMA peak modelled for {args.data_type} on this arch"
        elif _sampled_mhz is None:
            _peak_unavailable = "no clock sample -- pip install pynvml"
        else:
            _peak_mma_tflops = _flops_per_clk_per_sm * _num_sms * _sampled_mhz / 1e6
    except Exception as _e:
        _peak_unavailable = f"peak lookup failed ({type(_e).__name__})"

    def _sol(tflops):
        """SOL% against the dense-MMA peak, or an explicit note when we cannot
        compute it.

        The peak needs both a modelled dense-MMA rate for the dtype and a
        sampled boost clock (which needs ``pynvml``). When either is missing the
        SOL suffix used to vanish entirely and an impossible TFLOPS number
        printed unremarked -- the only cross-check this harness has on its own
        arithmetic, silently disabled. Say so instead, naming WHICH of the two
        is missing, and shout when a number exceeds the hardware: >100% SOL
        means the FLOP model or the timing is wrong, never that the kernel is
        fast.
        """
        if tflops <= 0:
            return ""
        if not _peak_mma_tflops:
            return f", SOL n/a ({_peak_unavailable})"
        pct = tflops / _peak_mma_tflops * 100
        if pct > 100.0:
            return f", {pct:.1f}% SOL -- ABOVE HARDWARE PEAK, MEASUREMENT IS WRONG"
        return f", {pct:.1f}% SOL"

    fwd_sol_str = _sol(fwd_tflops)
    bwd_sol_str = _sol(bwd_tflops)

    if args.format_output:
        # A failed check on any iteration invalidates the aggregate, including during timing warmup.
        max_diff = np.max(reference_diffs) if reference_diffs else float("nan")
        # Trailing field: the plan the measured pass ran (cuDNN legs; may itself contain commas, so it goes last).
        _plan = ""
        if is_cudnn_fe:
            _g = graph_fwd if run_fwd else graph_bwd
            try:
                _plan = _g.get_plan_name_at_index(_g._plan_index)
            except Exception:
                _plan = "unknown"
        if args.graph_replay > 0 and is_cudnn_fe:
            _plan = f"{_plan} [graph-replay x{args.graph_replay}]"
        if is_cudnn_fe:
            if run_fwd:
                HOST["host_exec_us"] = time_host_execute_us(lambda: graph_fwd.execute(variant_pack_fwd, workspace))
            else:
                HOST["host_exec_us"] = time_host_execute_us(lambda: graph_bwd.execute(variant_pack_bwd, workspace))
            from importlib.metadata import PackageNotFoundError, version

            try:
                HOST["dsl_version"] = version("nvidia-cutlass-dsl")
            except PackageNotFoundError:
                HOST["dsl_version"] = None
            print("META," + json.dumps(HOST))
        print(
            f"{args.case_tag},{args.sdpa_backend},{args.batch_size},{args.q_seqlen},{args.kv_seqlen},{args.num_q_heads},{args.num_kv_heads},{head_dim_qk},{fwd_median_time:.3f},{bwd_median_time:.3f},{fwd_tflops:.0f},{bwd_tflops:.0f},{max_diff},{num_iters},{f'{_peak_mma_tflops:.0f}' if _peak_mma_tflops else ''},{_plan}"
        )
    else:
        _tt = f" [graph-replay x{args.graph_replay}]" if (args.graph_replay > 0 and is_cudnn_fe) else (" [cuda-events]" if _EVENT_TIMING else "")
        if run_fwd and run_bwd:
            print(
                f"{args.sdpa_backend}{_tt}:: Median (fwd, bwd) Execution Times: {fwd_median_time:.3f} ms ({fwd_tflops:.0f} TFLOPS{fwd_sol_str}), {bwd_median_time:.3f} ms ({bwd_tflops:.0f} TFLOPS{bwd_sol_str})"
            )
        elif run_fwd:
            print(f"{args.sdpa_backend}{_tt}:: Median (fwd) Execution Time: {fwd_median_time:.3f} ms ({fwd_tflops:.0f} TFLOPS{fwd_sol_str})")
        elif run_bwd:
            print(f"{args.sdpa_backend}{_tt}:: Median (bwd) Execution Time: {bwd_median_time:.3f} ms ({bwd_tflops:.0f} TFLOPS{bwd_sol_str})")
