# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unfused baseline for the NVFP4 MoE FC2-dgrad col-quant fusion.

(a) grouped dSReLU kernel (FC2 dgrad, NVFP4 in, BF16 d_srelu out) at the recipe shape,
(b) TransformerEngine colwise RHT NVFP4 quant (no SR) of the BF16 d_srelu tensor,
(c) a + b.

CUDA-event timing, warmup, median of N.  Run from the repo root with the overlay on sys.path.
"""

import argparse
import json
import os
import statistics
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "test", "python"))

import cudnn  # noqa: E402
from gemm.cutedsl.test_grouped_gemm_dsrelu_utils import (  # noqa: E402
    allocate_grouped_gemm_dsrelu_tensors,
    allocate_grouped_gemm_input_tensors,
)
from cuda.bindings import driver as cuda  # noqa: E402


def time_ms(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts), min(ts), max(ts)


def print_env():
    """One line per fact Rule 7 of python/cudnn/AGENTS.md asks a perf/qualification record to carry."""
    import importlib.metadata as md
    import shutil
    import subprocess

    def ver(name):
        try:
            return md.version(name)
        except Exception:
            return None

    dists = sorted({d.metadata["Name"] for d in md.distributions() if d.metadata["Name"] and d.metadata["Name"].lower().startswith("nvidia-cutlass-dsl")})
    print("env.dsl_dists:", {d: ver(d) for d in dists})
    try:
        from cutlass.base_dsl.version_info import CUDA_VERSION

        print(f"env.dsl_compiler_cuda: {CUDA_VERSION.major}.{CUDA_VERSION.minor}")
    except Exception as e:  # noqa: BLE001
        print("env.dsl_compiler_cuda: unavailable", repr(e))
    try:
        import cutlass

        print("env.cutlass_path:", os.path.dirname(cutlass.__file__), "version", getattr(cutlass, "__version__", None))
    except Exception as e:  # noqa: BLE001
        print("env.cutlass_path: unavailable", repr(e))
    for k in ("CUTE_DSL_PTXAS_PATH", "CUTE_DSL_ARCH", "CUTE_DSL_KEEP", "CUDNNFE_CLUSTER_OVERLAP_MARGIN", "CUDA_HOME"):
        print(f"env.{k}:", os.environ.get(k))
    ptxas = os.environ.get("CUTE_DSL_PTXAS_PATH") or shutil.which("ptxas")
    if ptxas:
        try:
            print("env.ptxas:", ptxas, subprocess.run([ptxas, "--version"], capture_output=True, text=True).stdout.strip().splitlines()[-1])
        except Exception as e:  # noqa: BLE001
            print("env.ptxas:", ptxas, repr(e))
    print("env.torch:", torch.__version__, "cuda", torch.version.cuda)
    print("env.fe:", ver("nvidia-cudnn-frontend"), "backend", getattr(cudnn, "backend_version", lambda: None)())
    print("env.cudnn_file:", cudnn.__file__)
    print("env.transformer_engine:", ver("transformer_engine"), ver("transformer-engine"))
    try:
        from transformer_engine.common import _get_shared_object_file

        print("env.te_core_lib:", _get_shared_object_file("core"))
    except Exception as e:  # noqa: BLE001
        print("env.te_core_lib: unavailable", repr(e)[:120])
    try:
        uuid = current_gpu_uuid()
        smi = subprocess.run(
            ["nvidia-smi", *(["-i", uuid] if uuid else []), "--query-gpu=name,driver_version,clocks.max.sm,clocks.sm,power.limit", "--format=csv,noheader"],
            capture_output=True,
            text=True,
        ).stdout.strip()
        print("env.gpu:", smi.splitlines()[0] if smi else None, f"({uuid})" if uuid else "(first board: torch gave no UUID)")
    except Exception as e:  # noqa: BLE001
        print("env.gpu: unavailable", repr(e))


def current_gpu_uuid():
    """The UUID (``GPU-...``, as NVML and nvidia-smi spell it) of the device this process runs on, or None when torch cannot report it.

    NVML and nvidia-smi index the physical boards while torch indexes the visible ones, so under ``CUDA_VISIBLE_DEVICES`` "GPU 0" can be a
    board the benchmark never touches and its clocks and power are not the benchmark's. A UUID names the same board in all three.
    """
    try:
        return f"GPU-{torch.cuda.get_device_properties(torch.cuda.current_device()).uuid}"
    except Exception:  # noqa: BLE001
        return None


def test_baseline():
    """pytest entry (``pytest -s bench_baseline.py``); knobs come from BENCH_ARGS."""
    main(os.environ.get("BENCH_ARGS", "").split())


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument(
        "--vectors",
        default="uniform_mean,median_total,max_total,most_skewed,min_total",
        help="comma list of names from real_expert_m.json (per-expert token counts of a real MoE routing trace), or 'm0:m1:...:m7'",
    )
    p.add_argument("--n", type=int, default=10240, help="moe_act width (routed expert FFN hidden)")
    p.add_argument("--k", type=int, default=3072, help="FC2 out / reduction dim (moe latent size)")
    p.add_argument("--clamp-scale", type=float, default=16.0, help="activation_func_tanh_clamp_scale of the MoE recipe")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--skip-te", action="store_true")
    p.add_argument("--profile", action="store_true", help="one cudaProfilerStart/Stop-bracketed launch of (a) for ncu (use --profile-from-start off)")
    args = p.parse_args(argv)

    torch.manual_seed(0)
    cc = torch.cuda.get_device_capability()
    print(f"device={torch.cuda.get_device_name()} cc={cc[0]}.{cc[1]} cudnn.__file__={cudnn.__file__}")
    expect = os.environ.get("EXPECT_CC")
    if expect:
        assert f"{cc[0]}.{cc[1]}" == expect, (expect, cc)

    print_env()
    with open(os.path.join(HERE, "real_expert_m.json")) as f:
        named = json.load(f)["vectors"]
    for spec in args.vectors.split(","):
        m_list = [int(x) for x in spec.split(":")] if ":" in spec else named[spec]
        run_one(spec, m_list, args)


def run_one(name, m_list, args):
    L, N, K = len(m_list), args.n, args.k
    ab, sf_dtype = torch.float4_e2m1fn_x2, torch.float8_e4m3fn
    inputs = allocate_grouped_gemm_input_tensors(n=N, k=K, l=L, group_m_list=m_list, ab_dtype=ab, b_major="k", sf_dtype=sf_dtype, sf_vec_size=16, m_aligned=256)
    inputs, _ = allocate_grouped_gemm_dsrelu_tensors(
        tensor_m=inputs["tensor_m"],
        n=N,
        l=L,
        ab_dtype=ab,
        c_dtype=torch.bfloat16,
        d_dtype=torch.bfloat16,
        cd_major="n",
        sf_dtype=sf_dtype,
        sf_vec_size=16,
        input_tensors=inputs,
    )
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    def run_dsrelu():
        return cudnn.grouped_gemm_dsrelu_wrapper_sm100(
            a_tensor=inputs["a_tensor"],
            b_tensor=inputs["b_tensor"],
            c_tensor=inputs["c_tensor"],
            sfa_tensor=inputs["sfa_tensor"],
            sfb_tensor=inputs["sfb_tensor"],
            padded_offsets=inputs["padded_offsets_tensor"],
            alpha_tensor=inputs["alpha_tensor"],
            prob_tensor=inputs["prob_tensor"],
            norm_const_tensor=inputs.get("norm_const_tensor"),
            acc_dtype=torch.float32,
            d_dtype=torch.bfloat16,
            cd_major="n",
            mma_tiler_mn=(256, 256),
            sf_vec_size=16,
            tanh_clamp_scale=args.clamp_scale,
            current_stream=stream,
        )

    out = run_dsrelu()
    torch.cuda.synchronize()
    tot_m = inputs["tensor_m"]
    # Output fingerprint over the VALID rows only (padded rows are never written): equal across knob variants == same numbers.
    offs = [0]
    for pm in inputs["aligned_group_m_list"]:
        offs.append(offs[-1] + pm)
    for nm in ("d_row_tensor", "d_srelu_tensor"):
        t = out[nm].view(tot_m, N).view(torch.int16)
        parts = [t[offs[i] : offs[i] + m_list[i]].to(torch.int64) for i in range(L)]
        s1 = sum(int(p_.sum()) for p_ in parts)
        s2 = sum(int((p_ * p_).sum() % (1 << 31)) for p_ in parts)
        print(f"fingerprint {nm}: sum={s1} sumsq_mod={s2}")
    print(f"\n== vector {name}: M={m_list} sum={sum(m_list)} padded(256)={tot_m}")
    if args.profile:
        for _ in range(3):
            run_dsrelu()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        run_dsrelu()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        return
    t_a = time_ms(run_dsrelu, args.warmup, args.iters)
    flops = 2.0 * tot_m * N * K
    gb = tot_m * N * 2 / 1e9
    print(f"(a) dsrelu kernel : median {t_a[0]:.4f} ms (min {t_a[1]:.4f} max {t_a[2]:.4f})  {flops / t_a[0] / 1e9:.0f} TFLOPS")

    if args.skip_te:
        return
    from transformer_engine.pytorch.tensor.nvfp4_tensor import NVFP4Quantizer  # noqa: E402

    x = out["d_srelu_tensor"]
    x2d = x.view(tot_m, N)
    q = NVFP4Quantizer(
        rowwise=False,
        columnwise=True,
        with_rht=True,
        with_post_rht_amax=True,
        with_2d_quantization=False,
        stochastic_rounding=False,
    )

    def run_te():
        return q(x2d)

    t_b = time_ms(run_te, args.warmup, args.iters)
    print(f"(b) TE col quant  : median {t_b[0]:.4f} ms (min {t_b[1]:.4f} max {t_b[2]:.4f})  {2 * gb / t_b[0]:.2f} TB/s (bf16 read + write-equivalent)")
    print(f"(c) unfused total : {t_a[0] + t_b[0]:.4f} ms; bf16 d_srelu write+read = {2 * gb:.2f} GB")


if __name__ == "__main__":
    main()
