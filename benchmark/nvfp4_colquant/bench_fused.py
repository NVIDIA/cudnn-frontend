# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused vs unfused NVFP4 FC2-dgrad col-quant on GB300 (synthetic per-expert token counts).

unfused = dSReLU kernel (BF16 D + BF16 recomputed activation) + TE colwise RHT NVFP4 quant of the activation
fused   = the same kernel with the colwise RHT NVFP4 quantization of the activation done in its epilogue
          (sample_rht_col / sample_sfrht_col / sample_rht_norm_const), no BF16 activation written

The kernel arguments come from the class API so both variants share one tensor setup. The post-RHT global scale is
taken as 2688 / (4 * pre-RHT amax) (the "4x bound"); it does not change the work done, only the scale values. The fused
kernel takes one encode scale per expert: the whole activation's value repeated, or with --per-expert-norm each expert's
own (as TE's grouped quantization scales them). --rht-sign-mask 0xD7E8 is the random sign mask of TE's default NVFP4
quantizer, which the TE baselines here use. --rht-amax adds the exact post-RHT amax of dH1 (generate_rht_amax) next to
the plain fused kernel and TE's own pass for that number.
"""

import argparse
import itertools
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "test", "python"))

import cudnn  # noqa: E402
from bench_baseline import print_env, time_ms  # noqa: E402
from cuda.bindings import driver as cuda  # noqa: E402
from gemm.cutedsl.test_grouped_gemm_dsrelu_utils import (  # noqa: E402
    allocate_grouped_gemm_dsrelu_tensors,
    allocate_grouped_gemm_input_tensors,
)


def test_fused():
    """pytest entry (``pytest -s bench_fused.py``); knobs come from BENCH_ARGS."""
    main(os.environ.get("BENCH_ARGS", "").split())


def build(m_list, n, k, clamp_scale):
    L = len(m_list)
    ab, sf_dtype = torch.float4_e2m1fn_x2, torch.float8_e4m3fn
    inputs = allocate_grouped_gemm_input_tensors(n=n, k=k, l=L, group_m_list=m_list, ab_dtype=ab, b_major="k", sf_dtype=sf_dtype, sf_vec_size=16, m_aligned=256)
    inputs, outputs = allocate_grouped_gemm_dsrelu_tensors(
        tensor_m=inputs["tensor_m"],
        n=n,
        l=L,
        ab_dtype=ab,
        c_dtype=torch.bfloat16,
        d_dtype=torch.bfloat16,
        cd_major="n",
        sf_dtype=sf_dtype,
        sf_vec_size=16,
        input_tensors=inputs,
    )
    return inputs, outputs


def rht_buffers(tot_m, n, norm, amax_experts=0):
    """The fused outputs of a ``tot_m`` x ``n`` call: flat NVFP4 data, flat E4M3 scales, the ``(l,)`` encode scales (and the post-RHT amax)."""
    rht = dict(
        rht_col=torch.empty_strided((tot_m * n // 2,), (1,), dtype=torch.float4_e2m1fn_x2, device="cuda"),
        sfrht_col=torch.empty_strided((tot_m * n // 16,), (1,), dtype=torch.float8_e4m3fn, device="cuda"),
        norm=norm,
    )
    if amax_experts:
        rht["amax"] = torch.full((amax_experts, 1), float("-inf"), dtype=torch.float32, device="cuda")
    return rht


def encode_scales(act, padded_m, per_expert):
    """``(l,)`` float32 global encode scales ``2688 / (4 * amax)`` of the BF16 activation ``act`` (padded rows, ``padded_m`` per expert).

    ``per_expert``: each expert's own amax, as TE's grouped NVFP4 quantization scales the experts; else the whole tensor's, repeated.
    The values only change which codes are written, not the work done."""
    if act is None:
        return torch.ones(len(padded_m), dtype=torch.float32, device="cuda")
    if per_expert:
        amaxes, start = [], 0
        for pm in padded_m:
            amaxes.append(act[start : start + pm].abs().max().float().item() if pm else 0.0)
            start += pm
    else:
        amaxes = [act.abs().max().float().item()] * len(padded_m)
    return torch.tensor([2688.0 / (4.0 * a) if a > 0 else 1.0 for a in amaxes], dtype=torch.float32, device="cuda")


def make_api(inputs, outputs, clamp_scale, rht, vector_f32=False, rht_sign_mask=0, **extra):
    """Build and compile the dSReLU op; ``extra`` goes to the constructor (e.g. ``use_dynamic_sched``)."""
    kw = {}
    if rht is not None:
        kw = dict(
            sample_rht_col=rht["rht_col"],
            sample_sfrht_col=rht["sfrht_col"],
            sample_rht_norm_const=rht["norm"],
            sample_rht_amax=rht.get("amax"),
            rht_sign_mask=rht_sign_mask,
        )
    api = cudnn.GroupedGemmDsreluSm100(
        sample_a=inputs["a_tensor"],
        sample_b=inputs["b_tensor"],
        sample_c=inputs["c_tensor"],
        sample_d_row=outputs["d_row_tensor"],
        sample_d_col=outputs["d_row_tensor"],  # never written for BF16 D; aliased to avoid a third 1.7 GB buffer
        sample_d_srelu=None if rht is not None else outputs["d_srelu_tensor"],
        sample_sfa=inputs["sfa_tensor"],
        sample_sfb=inputs["sfb_tensor"],
        sample_padded_offsets=inputs["padded_offsets_tensor"],
        sample_alpha=inputs["alpha_tensor"],
        sample_prob=inputs["prob_tensor"],
        sample_dprob=outputs["dprob_tensor"],
        sample_amax=outputs.get("amax_tensor"),
        acc_dtype=torch.float32,
        mma_tiler_mn=(256, 256),
        sf_vec_size=16,
        tanh_clamp_scale=clamp_scale,
        vector_f32=vector_f32,
        **kw,
        **extra,
    )
    assert api.check_support()
    api.compile()
    return api


def run_api(api, inputs, outputs, stream, rht):
    kw = {}
    if rht is not None:
        kw = dict(rht_col_tensor=rht["rht_col"], sfrht_col_tensor=rht["sfrht_col"], rht_norm_const_tensor=rht["norm"], rht_amax_tensor=rht.get("amax"))
    api.execute(
        a_tensor=inputs["a_tensor"],
        b_tensor=inputs["b_tensor"],
        c_tensor=inputs["c_tensor"],
        d_row_tensor=outputs["d_row_tensor"],
        d_col_tensor=outputs["d_row_tensor"],
        d_srelu_tensor=None if rht is not None else outputs["d_srelu_tensor"],
        sfa_tensor=inputs["sfa_tensor"],
        sfb_tensor=inputs["sfb_tensor"],
        padded_offsets=inputs["padded_offsets_tensor"],
        alpha_tensor=inputs["alpha_tensor"],
        prob_tensor=inputs["prob_tensor"],
        dprob_tensor=outputs["dprob_tensor"],
        amax_tensor=outputs.get("amax_tensor"),
        current_stream=stream,
        **kw,
    )


def te_dh1_amax_ms(dh1, padded_m, warmup, iters):
    """TE's own pass for the numbers ``generate_rht_amax`` adds: the per-expert pre- and post-RHT amax of dH1, which TE's
    quantization of the FC1 output gradient (rowwise, and colwise with the RHT) needs. Returns (how it was measured, ms per call).

    A TE with ``tex.nvfp4_group_hadamard_amax`` runs that pass on its own (event timing like everything else here). Older TE runs it
    only inside its quantization (grouped per expert, else the flat quantizer); there the device time of the quantization's kernels whose
    name contains "amax" is read from the profiler, and every kernel of the call is printed so the attribution can be checked."""
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.tensor.nvfp4_tensor import NVFP4Quantizer

    q = NVFP4Quantizer(rowwise=True, columnwise=True, with_rht=True, with_post_rht_amax=True, with_2d_quantization=False, stochastic_rounding=False)
    first_dims = torch.tensor(padded_m, dtype=torch.int64, device="cuda")
    if hasattr(tex, "nvfp4_group_hadamard_amax"):
        n = dh1.shape[1]
        offsets = torch.tensor([0, *itertools.accumulate(m * n for m in padded_m)], dtype=torch.int64, device="cuda")
        return (
            "tex.nvfp4_group_hadamard_amax",
            time_ms(lambda: tex.nvfp4_group_hadamard_amax(dh1, q, len(padded_m), first_dims, tensor_offsets=offsets), warmup, iters)[0],
        )

    from torch.profiler import ProfilerActivity, profile

    for label, fn in (
        ("tex.group_quantize, per expert", lambda: tex.group_quantize(dh1, q, len(padded_m), first_dims)),
        ("flat quantizer, whole tensor", lambda: q(dh1)),
    ):
        try:
            fn()
            torch.cuda.synchronize()
        except Exception as e:  # noqa: BLE001
            print(f"    TE {label} of dH1 unavailable: {e!r:.200}")
            continue
        whole = time_ms(fn, warmup, iters)[0]
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(iters):
                fn()
            torch.cuda.synchronize()
        per_call = {}
        for ev in prof.key_averages():
            dev_us = getattr(ev, "device_time_total", None)
            if dev_us is None:
                dev_us = getattr(ev, "cuda_time_total", 0)
            if dev_us and ev.count:
                per_call[ev.key] = dev_us / 1000.0 / iters
        print(f"    TE quantization of dH1 ({label}; rowwise + colwise RHT): median {whole:.4f} ms per call; its kernels (profiler, ms per call):")
        for name, ms in sorted(per_call.items(), key=lambda kv: -kv[1]):
            print(f"      {ms:.4f}  {name[:150]}")
        return f"the amax kernels of the TE quantization, {label} (profiler)", sum(ms for name, ms in per_call.items() if "amax" in name.lower())
    raise RuntimeError("no TE quantization of dH1 ran")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--vectors", default="median_total,uniform_mean,max_total,most_skewed,min_total")
    p.add_argument("--n", type=int, default=10240)
    p.add_argument("--k", type=int, default=3072)
    p.add_argument("--clamp-scale", type=float, default=16.0)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--skip-te", action="store_true")
    p.add_argument("--skip-base", action="store_true")
    p.add_argument("--vector-f32", action="store_true", help="packed f32x2 epilogue math (the kernel's vector_f32 option)")
    p.add_argument(
        "--rht-amax", action="store_true", help="also time the fused kernel with the exact per-expert post-RHT amax of dH1, and TE's own pass for it"
    )
    p.add_argument("--rht-sign-mask", type=lambda x: int(x, 0), default=0, help="random sign mask of the fused RHT (0xD7E8: TE's default)")
    p.add_argument("--per-expert-norm", action="store_true", help="one encode scale per expert from its own amax (default: one value repeated)")
    p.add_argument("--profile", action="store_true", help="one cudaProfilerStart/Stop-bracketed launch of the fused kernel for ncu")
    args = p.parse_args(argv)

    torch.manual_seed(0)
    cc = torch.cuda.get_device_capability()
    print(f"device={torch.cuda.get_device_name()} cc={cc[0]}.{cc[1]}")
    print_env()
    print(f"fused config: rht_sign_mask={args.rht_sign_mask:#06x} encode scales={'per expert' if args.per_expert_norm else 'one value repeated'}")
    with open(os.path.join(HERE, "synthetic_expert_m.json")) as f:
        named = json.load(f)["vectors"]
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    for spec in args.vectors.split(","):
        m_list = [int(x) for x in spec.split(":")] if ":" in spec else named[spec]
        n, k = args.n, args.k
        inputs, outputs = build(m_list, n, k, args.clamp_scale)
        tot_m = inputs["tensor_m"]
        padded_m = list(inputs["aligned_group_m_list"])
        print(f"\n== vector {spec}: M={m_list} sum={sum(m_list)} padded(256)={tot_m}")
        res = {}
        act = d_row_ref = None

        if not args.skip_base:
            base = make_api(inputs, outputs, args.clamp_scale, None, args.vector_f32)
            run_base = lambda: run_api(base, inputs, outputs, stream, None)  # noqa: E731
            run_base()
            torch.cuda.synchronize()
            d_row_ref = outputs["d_row_tensor"].clone()
            act = outputs["d_srelu_tensor"].view(tot_m, n)
            res["base"] = time_ms(run_base, args.warmup, args.iters)
            print(f"(a) dsrelu (BF16 act out) : median {res['base'][0]:.4f} ms (min {res['base'][1]:.4f} max {res['base'][2]:.4f})")
            if not args.skip_te:
                from transformer_engine.pytorch.tensor.nvfp4_tensor import NVFP4Quantizer  # noqa: E402

                q = NVFP4Quantizer(
                    rowwise=False, columnwise=True, with_rht=True, with_post_rht_amax=True, with_2d_quantization=False, stochastic_rounding=False
                )
                print(f"    TE quantizer sign mask: {int(getattr(q, 'rht_matrix_random_sign_mask_t', -1)):#06x}")
                res["te"] = time_ms(lambda: q(act), args.warmup, args.iters)
                print(f"(b) TE colwise RHT NVFP4  : median {res['te'][0]:.4f} ms")
                print(f"(c) unfused total        : {res['base'][0] + res['te'][0]:.4f} ms")
                # A training stack quantizes per expert (grouped quantize with the padded per-expert row counts)
                try:
                    import transformer_engine_torch as tex

                    first_dims = torch.tensor(padded_m, dtype=torch.int64, device="cuda")
                    q_grp = NVFP4Quantizer(
                        rowwise=False, columnwise=True, with_rht=True, with_post_rht_amax=True, with_2d_quantization=False, stochastic_rounding=False
                    )
                    run_grp = lambda: tex.group_quantize(act, q_grp, len(first_dims), first_dims)  # noqa: E731
                    run_grp()
                    torch.cuda.synchronize()
                    res["te_grp"] = time_ms(run_grp, args.warmup, args.iters)
                    print(f"(b') TE grouped colwise RHT NVFP4 (per expert): median {res['te_grp'][0]:.4f} ms")
                    print(f"(c') unfused total (grouped quant): {res['base'][0] + res['te_grp'][0]:.4f} ms")
                except Exception as e:  # noqa: BLE001
                    print("(b') TE grouped quantize unavailable:", repr(e)[:240])

        def check_d_row(label):
            if d_row_ref is None:
                return
            offs = [0, *itertools.accumulate(padded_m)]
            same = all(
                torch.equal(outputs["d_row_tensor"].view(tot_m, n)[offs[i] : offs[i] + m_list[i]], d_row_ref.view(tot_m, n)[offs[i] : offs[i] + m_list[i]])
                for i in range(len(m_list))
            )
            print(f"d_row (dH1) of {label} bit-identical to the unfused kernel's on valid rows: {same}")

        norm = encode_scales(act, padded_m, args.per_expert_norm)
        variants = [("fused", 0)] + ([("fused_amax", len(m_list))] if args.rht_amax else [])
        rht_of = {}
        for name, amax_experts in variants:
            rht = rht_of[name] = rht_buffers(tot_m, n, norm, amax_experts)
            api = make_api(inputs, outputs, args.clamp_scale, rht, args.vector_f32, args.rht_sign_mask)
            run_fused = lambda api=api, rht=rht: run_api(api, inputs, outputs, stream, rht)  # noqa: E731
            outputs["d_row_tensor"].zero_()
            run_fused()
            torch.cuda.synchronize()
            check_d_row(name)
            if args.profile:
                for _ in range(3):
                    run_fused()
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStart()
                run_fused()
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStop()
                return
            res[name] = time_ms(run_fused, args.warmup, args.iters)
            label = "(d) fused dsrelu + colwise RHT NVFP4" if name == "fused" else "(e) fused + exact post-RHT amax of dH1"
            print(f"{label}: median {res[name][0]:.4f} ms (min {res[name][1]:.4f} max {res[name][2]:.4f})")
            if "base" in res:
                print(f"    vs dsrelu alone: {res[name][0] / res['base'][0]:.3f}x")
            for te_key, te_label in (("te", "unfused"), ("te_grp", "unfused (grouped quant)")):
                if te_key in res:
                    unf = res["base"][0] + res[te_key][0]
                    print(f"    vs {te_label}: {unf / res[name][0]:.2f}x  (saves {unf - res[name][0]:.4f} ms)")

        if args.rht_amax:
            # The free alternative to the exact amax: the pre-RHT amax_tensor times 4, made a strict bound by (1 + 2**-8) ** 2.
            exact = rht_of["fused_amax"]["amax"].view(-1).float()
            bound = 4.0 * (1.0 + 2.0**-8) ** 2 * outputs["amax_tensor"].view(-1).float()
            ratio = (bound / exact).tolist()
            print(f"    4 * (1 + 2**-8)**2 * amax_tensor / exact post-RHT amax, per expert: min {min(ratio):.2f} max {max(ratio):.2f}")
            print(f"    exact <= bound on every expert: {bool((exact <= bound).all())}")
            if not args.skip_te and d_row_ref is not None:
                try:
                    how, ms = te_dh1_amax_ms(d_row_ref.view(tot_m, n), padded_m, args.warmup, args.iters)
                    res["te_amax"] = ms
                    print(f"(f) TE per-expert pre/post-RHT amax pass of dH1 ({how}): {ms:.4f} ms")
                    print(f"    (d) + (f) = {res['fused'][0] + ms:.4f} ms against (e) = {res['fused_amax'][0]:.4f} ms")
                except Exception as e:  # noqa: BLE001
                    print("(f) TE amax pass unavailable:", repr(e)[:240])
        gb = (tot_m * n * 0.5 + tot_m * n / 16) / 1e9
        print(f"fused output traffic written for the col-quant: {gb:.2f} GB")
        del rht_of
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
