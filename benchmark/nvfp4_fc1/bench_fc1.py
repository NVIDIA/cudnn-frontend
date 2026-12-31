# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NVFP4 MoE FC1 forward on GB300 at skewed per-expert token counts.

FC1 fprop: A (M_e x K, NVFP4) x B_e (N x K, NVFP4) per expert, N = 10240, K = 3072, 8 experts per GPU.
moe_act = s^2 * tanh(relu(alpha * acc) / s)^2 * prob (tanh-clamped squared ReLU, s = 16).

Variants (class APIs only, every buffer allocated once outside the timed region):
  fused        GroupedGemmGluHadamardSm100(act_func="srelu"): C (BF16 pre-act), D (BF16 moe_act), Amax, PostRhtAmax
  fused_tmem   the same with use_tmem_post_rht_amax=True
  srelu        GroupedGemmSreluSm100: C, D (BF16), Amax -- the FC1 kernel TE runs when the fusion is off
  te_quant     TE tex.group_quantize(D) with an RHT NVFP4 quantizer (rowwise + colwise): what TE 2.21 runs after `srelu`.
               Its kernels are reported one by one (torch.profiler): the group Hadamard amax kernel is the unfused
               counterpart of the fused epilogue's two amaxes.
  te_rowq      TE tex.nvfp4_group_quantize_with_amax(D) rowwise only, with the kernel's pre-RHT Amax: the next kernel
               (FC2 fprop input quantization).
  epi_proxy    the fused kernel at K = --proxy-k (one k-tile): the epilogue-only proxy.

Timing: CUDA events around each launch, --warmup launches first, median of --iters. The launches are enqueued back to
back behind one spin kernel, so the GPU never waits for the host and the events time GPU work only.
Run: python benchmark/nvfp4_fc1/bench_fc1.py [options]. test_fc1 is the same run as a pytest entry, its options taken from
the BENCH_ARGS environment variable, for launchers that run pytest.
"""

import argparse
import hashlib
import json
import os
import statistics
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "test", "python"))

# TE, when installed, loads before cudnn, as test/python/conftest.py requires (CUDA library load order).
import importlib.util

if importlib.util.find_spec("transformer_engine") is not None:
    importlib.import_module("transformer_engine")

import cudnn  # noqa: E402
from cuda.bindings import driver as cuda  # noqa: E402
from gemm.cutedsl.test_grouped_gemm_swiglu_utils import allocate_grouped_gemm_input_tensors  # noqa: E402

# TE's columnwise (wgrad) RHT sign vector, as NVFP4Quantizer.rht_matrix_random_sign_mask_t encodes it (bit i negates row i).
TE_WGRAD_SIGN_MASK = 0xD7E8
ALL_VARIANTS = "fused,fused_tmem,srelu,te_quant,te_rowq,epi_proxy"


def print_env():
    """One line per fact Rule 7 of python/cudnn/AGENTS.md asks a perf record to carry."""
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
    for k in ("CUTE_DSL_PTXAS_PATH", "CUTE_DSL_ARCH", "CUDNNFE_CLUSTER_OVERLAP_MARGIN", "CUDA_HOME"):
        print(f"env.{k}:", os.environ.get(k))
    ptxas = os.environ.get("CUTE_DSL_PTXAS_PATH") or shutil.which("ptxas")
    if ptxas:
        try:
            print("env.ptxas:", ptxas, subprocess.run([ptxas, "--version"], capture_output=True, text=True).stdout.strip().splitlines()[-1])
        except Exception as e:  # noqa: BLE001
            print("env.ptxas:", ptxas, repr(e))
    print("env.torch:", torch.__version__, "cuda", torch.version.cuda)
    print("env.fe:", ver("nvidia-cudnn-frontend"), "cudnn.__file__", cudnn.__file__, "backend", getattr(cudnn, "backend_version", lambda: None)())
    print("env.transformer_engine:", ver("transformer_engine"), ver("transformer-engine"))
    try:
        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,clocks.max.sm,clocks.sm,power.limit,power.max_limit", "--format=csv,noheader"],
            capture_output=True,
            text=True,
        ).stdout.strip()
        print("env.gpu0:", smi.splitlines()[0] if smi else None)
    except Exception as e:  # noqa: BLE001
        print("env.gpu0: unavailable", repr(e))


def gpu_time_ms(fn, warmup, iters):
    """(median, min, max) ms per launch, launches back to back behind a spin kernel (host overhead hidden)."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda._sleep(20_000_000)  # ~10 ms: the host enqueues every timed launch before the GPU reaches the first
    evs = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        evs.append((s, e))
    torch.cuda.synchronize()
    ts = [s.elapsed_time(e) for s, e in evs]
    return statistics.median(ts), min(ts), max(ts)


def kernel_times_us(fn, iters):
    """Median device time (us) per kernel name over `iters` calls of fn, from torch.profiler (CUPTI)."""
    from torch.profiler import ProfilerActivity, profile

    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
    per_name = {}
    for evt in prof.events():
        if evt.device_type == torch.autograd.DeviceType.CUDA and evt.name and not evt.name.startswith("Memcpy") and not evt.name.startswith("Memset"):
            per_name.setdefault(evt.name, []).append(evt.time_range.elapsed_us())
    return {k: (statistics.median(v), len(v)) for k, v in per_name.items()}


def build_inputs(m_list, n, k, seed):
    """Inputs: NVFP4 A/B with E4M3 block scales; padded rows of A zero with prob 0 (as the token permute pads)."""
    torch.manual_seed(seed)
    L = len(m_list)
    inputs = allocate_grouped_gemm_input_tensors(
        n=n, k=k, l=L, group_m_list=m_list, ab_dtype=torch.float4_e2m1fn_x2, sf_dtype=torch.float8_e4m3fn, sf_vec_size=16, m_aligned=256, b_major="k"
    )
    for key in ("a_ref", "b_ref", "sfa_ref", "sfb_ref"):
        inputs.pop(key, None)
    tot_m = inputs["tensor_m"]
    a_u8 = inputs["a_tensor"].view(torch.uint8)
    prob = inputs["prob_tensor"]
    prob.uniform_(0.05, 0.5)  # router top-k probabilities
    offs = [0]
    for pm in inputs["aligned_group_m_list"]:
        offs.append(offs[-1] + pm)
    for i, m in enumerate(m_list):
        a_u8[offs[i] + m : offs[i + 1]].zero_()
        prob[offs[i] + m : offs[i + 1]].zero_()
    inputs["offs"] = offs
    inputs["alpha_tensor"].fill_(1.0)
    inputs["c"] = torch.empty_strided((tot_m, n, 1), (n, 1, tot_m * n), dtype=torch.bfloat16, device="cuda")
    inputs["d"] = torch.empty_strided((tot_m, n, 1), (n, 1, tot_m * n), dtype=torch.bfloat16, device="cuda")
    inputs["amax"] = torch.zeros((L, 1), dtype=torch.float32, device="cuda")
    inputs["post_rht_amax"] = torch.zeros((L, 1), dtype=torch.float32, device="cuda")
    return inputs


# Compiled APIs, one per variant: each compiles with a symbolic M, so one object serves every M vector.
_API_CACHE = {}


def make_fused(inputs, args, *, tmem=False, vector_f32=None):
    vector_f32 = args.vector_f32 if vector_f32 is None else vector_f32
    key = ("fused", tmem, vector_f32, inputs["a_tensor"].shape[1], len(inputs["aligned_group_m_list"]))
    api = _API_CACHE.get(key)
    if api is None:
        api = _API_CACHE[key] = _compile_fused(inputs, args, tmem, vector_f32=vector_f32)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    def run():
        api.execute(
            a_tensor=inputs["a_tensor"],
            c_tensor=inputs["c"],
            d_tensor=inputs["d"],
            sfa_tensor=inputs["sfa_tensor"],
            padded_offsets=inputs["padded_offsets_tensor"],
            alpha_tensor=inputs["alpha_tensor"],
            prob_tensor=inputs["prob_tensor"],
            b_tensor=inputs["b_tensor"],
            sfb_tensor=inputs["sfb_tensor"],
            amax_tensor=inputs["amax"],
            post_rht_amax_tensor=inputs["post_rht_amax"],
            current_stream=stream,
        )

    return run


def _compile_fused(inputs, args, tmem, vector_f32=None):
    api = cudnn.GroupedGemmGluHadamardSm100(
        sample_a=inputs["a_tensor"],
        sample_c=inputs["c"],
        sample_d=inputs["d"],
        sample_sfa=inputs["sfa_tensor"],
        sample_padded_offsets=inputs["padded_offsets_tensor"],
        sample_alpha=inputs["alpha_tensor"],
        sample_prob=inputs["prob_tensor"],
        sample_b=inputs["b_tensor"],
        sample_sfb=inputs["sfb_tensor"],
        sample_amax=inputs["amax"],
        sample_post_rht_amax=inputs["post_rht_amax"],
        acc_dtype=torch.float32,
        mma_tiler_mn=(256, 256),
        sf_vec_size=16,
        vector_f32=args.vector_f32 if vector_f32 is None else vector_f32,
        m_aligned=256,
        act_func="srelu",
        use_dynamic_sched=args.dynamic,
        use_tmem_post_rht_amax=tmem,
        tanh_clamp_scale=args.clamp_scale,
        rht_sign_mask=args.sign_mask,
    )
    assert api.check_support()
    api.compile()
    return api


def make_srelu(inputs, args):
    key = ("srelu", inputs["a_tensor"].shape[1], len(inputs["aligned_group_m_list"]))
    api = _API_CACHE.get(key)
    if api is None:
        api = _API_CACHE[key] = _compile_srelu(inputs, args)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    def run():
        api.execute(
            a_tensor=inputs["a_tensor"],
            sfa_tensor=inputs["sfa_tensor"],
            padded_offsets=inputs["padded_offsets_tensor"],
            alpha_tensor=inputs["alpha_tensor"],
            c_tensor=inputs["c"],
            d_tensor=inputs["d"],
            b_tensor=inputs["b_tensor"],
            sfb_tensor=inputs["sfb_tensor"],
            amax_tensor=inputs["amax"],
            prob_tensor=inputs["prob_tensor"],
            current_stream=stream,
        )

    return run


def _compile_srelu(inputs, args):
    api = cudnn.GroupedGemmSreluSm100(
        sample_a=inputs["a_tensor"],
        sample_b=inputs["b_tensor"],
        sample_c=inputs["c"],
        sample_d=inputs["d"],
        sample_sfa=inputs["sfa_tensor"],
        sample_sfb=inputs["sfb_tensor"],
        sample_padded_offsets=inputs["padded_offsets_tensor"],
        sample_alpha=inputs["alpha_tensor"],
        sample_amax=inputs["amax"],
        sample_prob=inputs["prob_tensor"],
        acc_dtype=torch.float32,
        mma_tiler_mn=(256, 256),
        sf_vec_size=16,
        vector_f32=args.vector_f32,
        m_aligned=256,
        use_dynamic_sched=args.dynamic,
        tanh_clamp_scale=args.clamp_scale,
    )
    assert api.check_support()
    api.compile()
    return api


def fingerprint(t, inputs, m_list):
    """(sum, sum of squares, position-weighted sum) of the int16 bit patterns over the valid rows.

    Equal fingerprints are evidence, not proof, of equal outputs: the weights repeat every 65521 elements, so swapping two
    values that far apart leaves all three sums unchanged. Byte-for-byte checks use same_bytes.
    """
    tot_m, n = t.shape[0], t.shape[1]
    v = t.view(tot_m, n).view(torch.int16)
    offs = inputs["offs"]
    s1 = s2 = s3 = 0
    rows = 4096
    for i, m in enumerate(m_list):
        for r0 in range(0, m, rows):
            p = v[offs[i] + r0 : offs[i] + min(m, r0 + rows)].to(torch.int64)
            w = (torch.arange(p.numel(), device=p.device, dtype=torch.int64).view_as(p) + (offs[i] + r0) * n) % 65521 + 1
            s1 += int(p.sum())
            s2 += int((p * p).sum())
            s3 += int((p * w).sum())
    return s1, s2 % (1 << 61), s3 % (1 << 61)


def same_bytes(a, b, inputs, m_list):
    """Exact equality of the valid rows of two outputs, chunk by chunk."""
    n = a.shape[1]
    va, vb = a.view(-1, n).view(torch.int16), b.view(-1, n).view(torch.int16)
    offs = inputs["offs"]
    return all(torch.equal(va[offs[i] : offs[i] + m], vb[offs[i] : offs[i] + m]) for i, m in enumerate(m_list))


def calibrate_alpha(inputs, m_list, run, c_std):
    """Scale alpha per expert so the pre-activation C has std c_std (alpha only scales C; the work is unchanged)."""
    inputs["alpha_tensor"].fill_(1.0)
    run()
    torch.cuda.synchronize()
    offs, n = inputs["offs"], inputs["c"].shape[1]
    c2d = inputs["c"].view(-1, n)
    alpha = []
    for i, m in enumerate(m_list):
        rows = c2d[offs[i] : offs[i] + m : 64].float()
        alpha.append(c_std / max(rows.std().item(), 1e-6))
    inputs["alpha_tensor"].copy_(torch.tensor(alpha, dtype=torch.float32, device="cuda"))
    # The amaxes only ever atomic-max: drop the alpha = 1 maxima before anything reads them.
    inputs["amax"].zero_()
    inputs["post_rht_amax"].zero_()
    return alpha


def report(label, t, bytes_moved=None, flops=None):
    extra = ""
    if bytes_moved is not None:
        extra += f"  {bytes_moved / 1e9:7.3f} GB  {bytes_moved / t[0] / 1e9:6.2f} TB/s"
    if flops is not None:
        extra += f"  {flops / t[0] / 1e9:7.0f} TFLOPS"
    print(f"RESULT {label:<34s} median {t[0]:.4f} ms (min {t[1]:.4f} max {t[2]:.4f}){extra}", flush=True)


def run_vector(name, m_list, args, variants):
    L, N, K = len(m_list), args.n, args.k
    inputs = build_inputs(m_list, N, K, args.seed)
    tot_m = inputs["tensor_m"]
    print(f"\n== vector {name}: M={m_list} sum={sum(m_list)} padded(256)={tot_m} N={N} K={K} dyn={args.dynamic}", flush=True)
    gemm_bytes = tot_m * K // 2 + tot_m * K // 16 + L * N * K // 2 + L * N * K // 16
    cd_bytes = 2 * tot_m * N * 2
    flops = 2.0 * tot_m * N * K
    d_bytes = tot_m * N * 2

    fused = make_fused(inputs, args)
    alpha = calibrate_alpha(inputs, m_list, fused, args.c_std)
    print("alpha (C std {}): {}".format(args.c_std, [f"{a:.4g}" for a in alpha]))

    if args.profile:
        target = {
            "fused": lambda: fused,
            "fused_tmem": lambda: make_fused(inputs, args, tmem=True),
            "srelu": lambda: make_srelu(inputs, args),
        }
        run = target[args.profile]()
        for _ in range(3):
            run()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        run()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        return {}

    res = {}
    # Reference outputs of the fused kernel: the srelu kernel computes the same C and D.
    inputs["amax"].zero_()
    inputs["post_rht_amax"].zero_()
    fused()
    torch.cuda.synchronize()
    fp_fused = (fingerprint(inputs["c"], inputs, m_list), fingerprint(inputs["d"], inputs, m_list))
    ref_c, ref_d = inputs["c"].clone(), inputs["d"].clone()
    amax_fused = inputs["amax"].view(-1).clone()
    post_fused = inputs["post_rht_amax"].view(-1).clone()
    print("fused amax       :", [f"{x:.6g}" for x in amax_fused.tolist()])
    print("fused post-RHT   :", [f"{x:.6g}" for x in post_fused.tolist()])
    print("fingerprint fused C/D:", fp_fused)
    if args.kernel_names:
        for k_, (us, cnt) in kernel_times_us(fused, 5).items():
            print(f"kernel fused: {us:9.1f} us x{cnt}  {k_[:160]}")

    if args.vector_f32:
        # The default rendering into independently initialized destinations, compared with the vector_f32 outputs above.
        run = make_fused(inputs, args, vector_f32=False)
        inputs["amax"].zero_()
        inputs["post_rht_amax"].zero_()
        inputs["c"].fill_(float("nan"))
        inputs["d"].fill_(float("nan"))
        run()
        torch.cuda.synchronize()
        same = {
            "C": same_bytes(inputs["c"], ref_c, inputs, m_list),
            "D": same_bytes(inputs["d"], ref_d, inputs, m_list),
            "Amax": torch.equal(inputs["amax"].view(-1).view(torch.int32), amax_fused.view(torch.int32)),
            "PostRhtAmax": torch.equal(inputs["post_rht_amax"].view(-1).view(torch.int32), post_fused.view(torch.int32)),
        }
        print(f"vector_f32: bytes identical to vector_f32=False: {all(same.values())} {same}")
        inputs["amax"].zero_()
        inputs["post_rht_amax"].zero_()
        fused()  # the vector_f32 outputs again, for the variants below
        torch.cuda.synchronize()

    if "fused" in variants:
        res["fused"] = gpu_time_ms(fused, args.warmup, args.iters)
        report("(a) fused srelu+RHT amax", res["fused"], gemm_bytes + cd_bytes, flops)

    if "fused_tmem" in variants:
        run = make_fused(inputs, args, tmem=True)
        inputs["amax"].zero_()
        inputs["post_rht_amax"].zero_()
        run()
        torch.cuda.synchronize()
        inputs["d"].fill_(float("nan"))  # independently initialized destination
        run()
        torch.cuda.synchronize()
        same = same_bytes(inputs["d"], ref_d, inputs, m_list) and torch.equal(inputs["post_rht_amax"].view(-1), post_fused)
        print(f"fused_tmem: D bytes and post-RHT amax identical to the smem path: {same}")
        res["fused_tmem"] = gpu_time_ms(run, args.warmup, args.iters)
        report("(a') fused, TMEM post-RHT amax", res["fused_tmem"], gemm_bytes + cd_bytes, flops)

    if "srelu" in variants:
        srelu_inputs = dict(inputs, amax=torch.zeros_like(inputs["amax"]))  # the unfused path's own amax
        run = make_srelu(srelu_inputs, args)
        inputs["c"].fill_(float("nan"))
        inputs["d"].fill_(float("nan"))
        run()
        torch.cuda.synchronize()
        print(
            f"srelu C/D identical to fused: C {same_bytes(inputs['c'], ref_c, inputs, m_list)} D {same_bytes(inputs['d'], ref_d, inputs, m_list)}; "
            f"amax identical: {torch.equal(srelu_inputs['amax'].view(-1), amax_fused)}"
        )
        res["srelu"] = gpu_time_ms(run, args.warmup, args.iters)
        report("(b1) srelu kernel (C+D+amax)", res["srelu"], gemm_bytes + cd_bytes, flops)
        # leave the fused kernel's outputs in place for the TE passes
        inputs["amax"].zero_()
        inputs["post_rht_amax"].zero_()
        fused()
        torch.cuda.synchronize()

    if any(v in variants for v in ("te_quant", "te_rowq")):
        try:
            from transformer_engine.pytorch.tensor.nvfp4_tensor import NVFP4Quantizer
            import transformer_engine_torch as tex
        except Exception as e:  # noqa: BLE001
            print("TE unavailable:", repr(e)[:200])
            return res
        d2d = inputs["d"].view(tot_m, N)
        first_dims = torch.tensor(inputs["aligned_group_m_list"], dtype=torch.int64, device="cuda")

        def quantizer(rowwise, columnwise):
            q = NVFP4Quantizer(
                rowwise=rowwise, columnwise=columnwise, with_rht=True, with_post_rht_amax=True, with_2d_quantization=False, stochastic_rounding=False
            )
            q.optimize_for_gemm = True
            return q

        if "te_quant" in variants:
            q = quantizer(True, True)
            print(f"TE columnwise RHT sign mask {q.rht_matrix_random_sign_mask_t:#06x} (kernel uses {args.sign_mask:#06x})")
            run = lambda: tex.group_quantize(d2d, q, L, first_dims)  # noqa: E731
            out = run()
            torch.cuda.synchronize()
            for attr in ("amax", "columnwise_amax"):
                te_amax = getattr(out, attr, None)
                if te_amax is not None:
                    ref = amax_fused if attr == "amax" else post_fused
                    print(f"TE {attr} == fused kernel's: {torch.equal(te_amax.view(-1).float(), ref)}  TE={[f'{x:.6g}' for x in te_amax.view(-1).tolist()]}")
            res["te_quant"] = gpu_time_ms(run, args.warmup, args.iters)
            report("(b) TE group_quantize row+col", res["te_quant"], d_bytes * 2 + d_bytes // 2 + d_bytes // 16)
            for k_, (us, cnt) in sorted(kernel_times_us(run, args.iters).items(), key=lambda kv: -kv[1][0]):
                print(f"kernel te_quant: {us:9.1f} us x{cnt}  {k_[:200]}")

        if "te_rowq" in variants:
            q = quantizer(True, False)
            amax_in = inputs["amax"].view(-1)
            post_in = inputs["post_rht_amax"].view(-1)
            assert torch.equal(amax_in, amax_fused) and torch.equal(post_in, post_fused), "amaxes handed to TE are not the fused kernel's"
            run = lambda: tex.nvfp4_group_quantize_with_amax(d2d, q, L, first_dims, rowwise_amax=amax_in, columnwise_amax=post_in)  # noqa: E731
            run()
            torch.cuda.synchronize()
            res["te_rowq"] = gpu_time_ms(run, args.warmup, args.iters)
            report("(d) TE rowwise NVFP4 quant of D", res["te_rowq"], d_bytes + d_bytes // 4 + d_bytes // 32)
            for k_, (us, cnt) in sorted(kernel_times_us(run, args.iters).items(), key=lambda kv: -kv[1][0]):
                print(f"kernel te_rowq: {us:9.1f} us x{cnt}  {k_[:200]}")

    if "epi_proxy" in variants:
        del inputs
        torch.cuda.empty_cache()
        proxy = build_inputs(m_list, N, args.proxy_k, args.seed)
        run = make_fused(proxy, args)
        res["epi_proxy"] = gpu_time_ms(run, args.warmup, args.iters)
        report(f"(c') epilogue proxy (K={args.proxy_k})", res["epi_proxy"], cd_bytes)
    return res


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--vectors", default="median_total,uniform_mean,max_total,most_skewed,min_total", help="names from synthetic_expert_m.json or m0:m1:...")
    p.add_argument("--variants", default=ALL_VARIANTS)
    p.add_argument("--n", type=int, default=10240, help="FC1 output width (routed expert FFN hidden; srelu is not gated)")
    p.add_argument("--k", type=int, default=3072, help="hidden size (FC1 reduction dim)")
    p.add_argument("--proxy-k", type=int, default=256)
    p.add_argument("--clamp-scale", type=float, default=16.0)
    p.add_argument("--sign-mask", type=lambda x: int(x, 0), default=TE_WGRAD_SIGN_MASK)
    p.add_argument("--static", dest="dynamic", action="store_false", help="static persistent scheduler (TE passes use_dynamic_sched=True)")
    p.add_argument("--vector-f32", action="store_true")
    p.add_argument("--c-std", type=float, default=1.0, help="std of the pre-activation C (sets alpha)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--kernel-names", action="store_true", help="list the kernels one fused execute() launches")
    p.add_argument("--profile", default="", help="fused|fused_tmem|srelu: one cudaProfilerStart/Stop-bracketed launch for ncu")
    args = p.parse_args(argv)

    cc = torch.cuda.get_device_capability()
    print(f"device={torch.cuda.get_device_name()} cc={cc[0]}.{cc[1]} cudnn.__file__={cudnn.__file__}")
    for sym in ("GroupedGemmGluHadamardSm100", "GroupedGemmSreluSm100"):
        api_file = sys.modules[getattr(cudnn, sym).__module__].__file__
        kernel_dir = os.path.dirname(api_file)
        digest = hashlib.sha256()
        for f in sorted(os.listdir(kernel_dir)):
            if f.endswith(".py"):
                with open(os.path.join(kernel_dir, f), "rb") as fh:
                    digest.update(fh.read())
        print(f"{sym}: {api_file} (sources sha256 {digest.hexdigest()[:12]})")
    expect = os.environ.get("EXPECT_CC")
    if expect:
        assert f"{cc[0]}.{cc[1]}" == expect, (expect, cc)
    print_env()
    with open(os.path.join(HERE, "synthetic_expert_m.json")) as fh:
        named = json.load(fh)["vectors"]
    variants = set(args.variants.split(","))
    for spec in args.vectors.split(","):
        m_list = [int(x) for x in spec.split(":")] if ":" in spec else named[spec]
        run_vector(spec, m_list, args, variants)
        torch.cuda.empty_cache()


def test_fc1():
    """pytest entry (run with -s); the options come from BENCH_ARGS."""
    main(os.environ.get("BENCH_ARGS", "").split())


if __name__ == "__main__":
    main()
