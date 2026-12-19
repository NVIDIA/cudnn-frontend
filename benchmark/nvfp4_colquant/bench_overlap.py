# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FC2-dgrad kernel(s) under NCCL all-to-all overlap (4 GPUs of one node, torchrun).

Per (dynamic scheduler, CUDNNFE_CLUSTER_OVERLAP_MARGIN) it reports, for the unfused path (dSReLU + TE col-quant) and the fused kernel:
kernel time alone, kernel time while a realistic all-to-all runs on the NCCL stream, and the time until BOTH finished
("combined"). The margin removes that many 2-SM clusters from the persistent kernel's grid so the communication kernels
have SMs to run on.

Run: torchrun --nproc_per_node=4 benchmark/nvfp4_colquant/bench_overlap.py --vector median_total --comm-mb 250,500
"""

import argparse
import json
import os
import statistics
import sys

import torch
import torch.distributed as dist

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "test", "python"))

import cudnn  # noqa: E402
from bench_fused import build, run_api  # noqa: E402
from cuda.bindings import driver as cuda  # noqa: E402


def make_api(inputs, outputs, clamp_scale, rht, dynamic):
    kw = {}
    if rht is not None:
        kw = dict(sample_rht_col=rht["rht_col"], sample_sfrht_col=rht["sfrht_col"], sample_rht_norm_const=rht["norm"])
    api = cudnn.GroupedGemmDsreluSm100(
        sample_a=inputs["a_tensor"],
        sample_b=inputs["b_tensor"],
        sample_c=inputs["c_tensor"],
        sample_d_row=outputs["d_row_tensor"],
        sample_d_col=outputs["d_row_tensor"],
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
        use_dynamic_sched=dynamic,
        **kw,
    )
    assert api.check_support()
    api.compile()
    return api


def med(xs):
    return statistics.median(xs)


def measure(fn, comm_fn, iters, warmup):
    """Median (kernel ms, combined ms). comm_fn is None for the kernel-alone case."""
    ks, cs = [], []
    for i in range(warmup + iters):
        torch.cuda.synchronize()
        dist.barrier()
        compute = torch.cuda.current_stream()
        start = torch.cuda.Event(enable_timing=True)
        kend = torch.cuda.Event(enable_timing=True)
        mend = torch.cuda.Event(enable_timing=True)
        work = None
        start.record(compute)
        if comm_fn is not None:
            work = comm_fn()
        fn()
        kend.record(compute)
        if work is not None:
            work.wait()
            mend.record(compute)
        torch.cuda.synchronize()
        if i >= warmup:
            ks.append(start.elapsed_time(kend))
            cs.append(start.elapsed_time(mend) if work is not None else ks[-1])
    return med(ks), med(cs)


def test_overlap():
    main(os.environ.get("BENCH_ARGS", "").split())


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--vector", default="median_total")
    p.add_argument("--margins", default="0,2,4,8,16")
    p.add_argument("--dynamic", default="0,1")
    p.add_argument("--comm-mb", default="250,500", help="all-to-all payload per rank in MB (0 = none)")
    p.add_argument("--clamp-scale", type=float, default=16.0)
    p.add_argument("--n", type=int, default=10240)
    p.add_argument("--k", type=int, default=3072)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--skip-unfused", action="store_true")
    args = p.parse_args(argv)

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(rank)
    torch.manual_seed(0)
    with open(os.path.join(HERE, "real_expert_m.json")) as f:
        named = json.load(f)["vectors"]
    m_list = [int(x) for x in args.vector.split(":")] if ":" in args.vector else named[args.vector]
    inputs, outputs = build(m_list, args.n, args.k, args.clamp_scale)
    tot_m = inputs["tensor_m"]
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    n = args.n
    rht = dict(
        rht_col=torch.empty_strided((tot_m * n // 2,), (1,), dtype=torch.float4_e2m1fn_x2, device="cuda"),
        sfrht_col=torch.empty_strided((tot_m * n // 16,), (1,), dtype=torch.float8_e4m3fn, device="cuda"),
        norm=torch.tensor([1.0], dtype=torch.float32, device="cuda"),
    )
    q = None
    if not args.skip_unfused:
        from transformer_engine.pytorch.tensor.nvfp4_tensor import NVFP4Quantizer  # noqa: E402

        q = NVFP4Quantizer(rowwise=False, columnwise=True, with_rht=True, with_post_rht_amax=True, with_2d_quantization=False, stochastic_rounding=False)

    comm_bufs = {}
    for mb in [int(x) for x in args.comm_mb.split(",")]:
        if mb:
            elems = (mb * 1024 * 1024 // 2) // world * world
            comm_bufs[mb] = (torch.randn(elems, dtype=torch.bfloat16, device="cuda"), torch.empty(elems, dtype=torch.bfloat16, device="cuda"))

    def comm(mb):
        if mb == 0:
            return None
        src, dst = comm_bufs[mb]
        return lambda: dist.all_to_all_single(dst, src, async_op=True)

    rows = []
    for dyn in [bool(int(x)) for x in args.dynamic.split(",")]:
        for margin in [int(x) for x in args.margins.split(",")]:
            os.environ["CUDNNFE_CLUSTER_OVERLAP_MARGIN"] = str(margin)
            fused = make_api(inputs, outputs, args.clamp_scale, rht, dyn)
            base = None if args.skip_unfused else make_api(inputs, outputs, args.clamp_scale, None, dyn)
            run_fused = lambda: run_api(fused, inputs, outputs, stream, rht)  # noqa: E731

            def run_unfused():
                run_api(base, inputs, outputs, stream, None)
                q(outputs["d_srelu_tensor"].view(tot_m, n))

            for mb in [int(x) for x in args.comm_mb.split(",")]:
                for name, fn in (("fused", run_fused),) + (() if base is None else (("unfused", run_unfused),)):
                    k, c = measure(fn, comm(mb), args.iters, args.warmup)
                    rows.append(dict(rank=rank, dyn=dyn, margin=margin, comm_mb=mb, variant=name, kernel_ms=k, combined_ms=c))
            del fused, base
    gathered = [None] * world
    dist.all_gather_object(gathered, rows)
    if rank == 0:
        print("\n== overlap sweep (median over ranks of the per-rank median); vector", args.vector, "M=", m_list, "padded", tot_m)
        print(f"{'dyn':>4} {'margin':>6} {'comm MB':>7} {'variant':>8} {'kernel ms':>10} {'combined ms':>12}")
        keys = sorted({(r["dyn"], r["margin"], r["comm_mb"], r["variant"]) for g in gathered for r in g})
        for key in keys:
            ks = [r["kernel_ms"] for g in gathered for r in g if (r["dyn"], r["margin"], r["comm_mb"], r["variant"]) == key]
            cs = [r["combined_ms"] for g in gathered for r in g if (r["dyn"], r["margin"], r["comm_mb"], r["variant"]) == key]
            print(f"{int(key[0]):>4} {key[1]:>6} {key[2]:>7} {key[3]:>8} {med(ks):>10.4f} {med(cs):>12.4f}")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
