# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused vs unfused NVFP4 FC2-dgrad col-quant on GB300 (per-expert token counts of a real MoE routing trace).

unfused = dSReLU kernel (BF16 D + BF16 recomputed activation) + TE colwise RHT NVFP4 quant of the activation
fused   = the same kernel with the colwise RHT NVFP4 quantization of the activation done in its epilogue
          (sample_rht_col / sample_sfrht_col / sample_rht_norm_const), no BF16 activation written

The kernel arguments come from the class API so both variants share one tensor setup. The post-RHT global scale is
taken as 2688 / (4 * pre-RHT amax) (the "4x bound"); it does not change the work done, only the scale values.
"""

import argparse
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


def make_api(inputs, outputs, clamp_scale, rht, vector_f32=False):
    kw = {}
    if rht is not None:
        kw = dict(sample_rht_col=rht["rht_col"], sample_sfrht_col=rht["sfrht_col"], sample_rht_norm_const=rht["norm"], sample_rht_amax=rht.get("amax"))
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
    p.add_argument("--rht-amax", action="store_true", help="also compute the exact per-expert post-RHT amax of dH1 in the epilogue")
    p.add_argument("--profile", action="store_true", help="one cudaProfilerStart/Stop-bracketed launch of the fused kernel for ncu")
    args = p.parse_args(argv)

    torch.manual_seed(0)
    cc = torch.cuda.get_device_capability()
    print(f"device={torch.cuda.get_device_name()} cc={cc[0]}.{cc[1]}")
    print_env()
    with open(os.path.join(HERE, "real_expert_m.json")) as f:
        named = json.load(f)["vectors"]
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    for spec in args.vectors.split(","):
        m_list = [int(x) for x in spec.split(":")] if ":" in spec else named[spec]
        n, k = args.n, args.k
        inputs, outputs = build(m_list, n, k, args.clamp_scale)
        tot_m = inputs["tensor_m"]
        print(f"\n== vector {spec}: M={m_list} sum={sum(m_list)} padded(256)={tot_m}")
        res = {}

        if not args.skip_base:
            base = make_api(inputs, outputs, args.clamp_scale, None, args.vector_f32)
            run_base = lambda: run_api(base, inputs, outputs, stream, None)  # noqa: E731
            run_base()
            torch.cuda.synchronize()
            d_row_ref = outputs["d_row_tensor"].clone()
            act = outputs["d_srelu_tensor"].view(tot_m, n)
            amax_pre = act.float().abs().max().item()
            res["base"] = time_ms(run_base, args.warmup, args.iters)
            print(f"(a) dsrelu (BF16 act out) : median {res['base'][0]:.4f} ms (min {res['base'][1]:.4f} max {res['base'][2]:.4f})")
            if not args.skip_te:
                from transformer_engine.pytorch.tensor.nvfp4_tensor import NVFP4Quantizer  # noqa: E402

                q = NVFP4Quantizer(
                    rowwise=False, columnwise=True, with_rht=True, with_post_rht_amax=True, with_2d_quantization=False, stochastic_rounding=False
                )
                res["te"] = time_ms(lambda: q(act), args.warmup, args.iters)
                print(f"(b) TE colwise RHT NVFP4  : median {res['te'][0]:.4f} ms")
                print(f"(c) unfused total        : {res['base'][0] + res['te'][0]:.4f} ms")
                # A training stack quantizes per expert (grouped quantize with the padded per-expert row counts)
                try:
                    import transformer_engine_torch as tex

                    first_dims = torch.tensor(inputs["aligned_group_m_list"], dtype=torch.int64, device="cuda")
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
        else:
            amax_pre = 1.0
            d_row_ref = None

        rht = dict(
            rht_col=torch.empty_strided((tot_m * n // 2,), (1,), dtype=torch.float4_e2m1fn_x2, device="cuda"),
            sfrht_col=torch.empty_strided((tot_m * n // 16,), (1,), dtype=torch.float8_e4m3fn, device="cuda"),
            norm=torch.tensor([2688.0 / (4.0 * amax_pre)], dtype=torch.float32, device="cuda"),
        )
        if args.rht_amax:
            rht["amax"] = torch.full((len(m_list), 1), float("-inf"), dtype=torch.float32, device="cuda")
        fused = make_api(inputs, outputs, args.clamp_scale, rht, args.vector_f32)
        run_fused = lambda: run_api(fused, inputs, outputs, stream, rht)  # noqa: E731
        outputs["d_row_tensor"].zero_()
        run_fused()
        torch.cuda.synchronize()
        if d_row_ref is not None:
            offs = [0]
            for pm in inputs["aligned_group_m_list"]:
                offs.append(offs[-1] + pm)
            same = all(
                torch.equal(outputs["d_row_tensor"].view(tot_m, n)[offs[i] : offs[i] + m_list[i]], d_row_ref.view(tot_m, n)[offs[i] : offs[i] + m_list[i]])
                for i in range(len(m_list))
            )
            print(f"d_row (dH1) bit-identical to the unfused kernel's on valid rows: {same}")
        if args.profile:
            for _ in range(3):
                run_fused()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            run_fused()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
            return
        res["fused"] = time_ms(run_fused, args.warmup, args.iters)
        print(f"(d) fused dsrelu + colwise RHT NVFP4: median {res['fused'][0]:.4f} ms (min {res['fused'][1]:.4f} max {res['fused'][2]:.4f})")
        if "te" in res:
            unf = res["base"][0] + res["te"][0]
            print(
                f"fused vs unfused: {unf / res['fused'][0]:.2f}x  (saves {unf - res['fused'][0]:.4f} ms); fused vs dsrelu alone: {res['fused'][0] / res['base'][0]:.2f}x"
            )
        if "te_grp" in res:
            unf_g = res["base"][0] + res["te_grp"][0]
            print(f"fused vs unfused (grouped quant): {unf_g / res['fused'][0]:.2f}x  (saves {unf_g - res['fused'][0]:.4f} ms)")
        fb = res["fused"][0]
        gb = (tot_m * n * 0.5 + tot_m * n / 16) / 1e9
        print(f"fused output traffic written for the col-quant: {gb:.2f} GB")


if __name__ == "__main__":
    main()
