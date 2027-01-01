# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NVFP4 MoE FC1 forward under a concurrent NCCL all-to-all (4 GPUs of one node, torchrun).

For each (use_dynamic_sched, CUDNNFE_CLUSTER_OVERLAP_MARGIN), all-to-all payload and all-to-all delay it reports, per
variant, the compute time ("kernel") and the time until both the compute and the all-to-all finished ("combined"):
  fused      GroupedGemmGluHadamardSm100(act_func="srelu"): C, D, Amax, PostRhtAmax
  srelu      GroupedGemmSreluSm100: C, D, Amax (the FC1 kernel without the post-RHT amax)
  fused+q    fused, then TE's NVFP4 row+col quantization of D with the kernel's two amaxes
  srelu+q    srelu, then TE's group_quantize of D: its own Hadamard amax pass, then the same quantization
  comm       no compute: the all-to-all alone
The margin removes that many 2-SM clusters from the FE kernels' persistent grids, so the communication kernels have SMs
to run on; TE's kernels do not read it. Every rank runs the same M vector (8 local experts each).

Both streams wait behind one spin kernel, so host launch overhead is not timed and the compute starts when the spin ends.
The all-to-all is issued from a side stream that starts with the compute (delay 0: both compete for SMs from the start)
or after a further spin of the given microseconds (the compute already holds its SMs, as when communication for another
micro-batch arrives during the GEMM).

Run: torchrun --nproc_per_node=4 benchmark/nvfp4_fc1/bench_overlap.py [options]. test_overlap is the same run as a pytest
entry, its options taken from the BENCH_ARGS environment variable.
"""

import argparse
import json
import os
import statistics
import sys
from types import SimpleNamespace

import torch
import torch.distributed as dist

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from bench_fc1 import TE_WGRAD_SIGN_MASK, _compile_fused, _compile_srelu, build_inputs, calibrate_alpha  # noqa: E402
from cuda.bindings import driver as cuda  # noqa: E402


def spin_cycles_per_us():
    """torch.cuda._sleep cycles per microsecond, timed once on this device."""
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda._sleep(1_000_000)
    start.record()
    torch.cuda._sleep(10_000_000)
    end.record()
    torch.cuda.synchronize()
    return 10_000_000 / (start.elapsed_time(end) * 1000.0)


def measure(fn, comm_fn, delay_us, iters, warmup, cycles_per_us):
    """Median (compute ms, combined ms) over iters; comm_fn is None for the compute-alone case."""
    ks, cs = [], []
    compute = torch.cuda.current_stream()
    side = torch.cuda.Stream()
    for i in range(warmup + iters):
        torch.cuda.synchronize()
        dist.barrier()
        start = torch.cuda.Event(enable_timing=True)
        kend = torch.cuda.Event(enable_timing=True)
        mend = torch.cuda.Event(enable_timing=True)
        torch.cuda._sleep(int(1500 * cycles_per_us))  # the host queues everything below before the GPU reaches it
        start.record(compute)
        work = None
        if comm_fn is not None:
            side.wait_event(start)
            with torch.cuda.stream(side):
                if delay_us:
                    torch.cuda._sleep(int(delay_us * cycles_per_us))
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
    return statistics.median(ks), statistics.median(cs)


def test_overlap():
    main(os.environ.get("BENCH_ARGS", "").split())


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--vector", default="median_total")
    p.add_argument("--margins", default="0,2,4,8,16")
    p.add_argument("--dynamic", default="0,1")
    p.add_argument("--comm-mb", default="0,250,500", help="all-to-all payload per rank in MB (0 = none)")
    p.add_argument("--comm-delay-us", default="0,100", help="all-to-all start after the compute's start, in microseconds")
    p.add_argument("--variants", default="comm,fused,srelu,fused+q,srelu+q")
    p.add_argument("--n", type=int, default=10240)
    p.add_argument("--k", type=int, default=3072)
    p.add_argument("--clamp-scale", type=float, default=16.0)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--warmup", type=int, default=5)
    args = p.parse_args(argv)

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(rank)
    with open(os.path.join(HERE, "synthetic_expert_m.json")) as fh:
        named = json.load(fh)["vectors"]
    m_list = [int(x) for x in args.vector.split(":")] if ":" in args.vector else named[args.vector]
    inputs = build_inputs(m_list, args.n, args.k, seed=0)
    tot_m, n, L = inputs["tensor_m"], args.n, len(m_list)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    variants = args.variants.split(",")
    cycles_per_us = spin_cycles_per_us()

    quantize = quantize_with_amax = None
    if any(v.endswith("+q") for v in variants):
        from transformer_engine.pytorch.tensor.nvfp4_tensor import NVFP4Quantizer
        import transformer_engine_torch as tex

        q = NVFP4Quantizer(rowwise=True, columnwise=True, with_rht=True, with_post_rht_amax=True, with_2d_quantization=False, stochastic_rounding=False)
        q.optimize_for_gemm = True
        d2d = inputs["d"].view(tot_m, n)
        first_dims = torch.tensor(inputs["aligned_group_m_list"], dtype=torch.int64, device="cuda")
        quantize = lambda: tex.group_quantize(d2d, q, L, first_dims)  # noqa: E731
        amax_in, post_in = inputs["amax"].view(-1), inputs["post_rht_amax"].view(-1)
        quantize_with_amax = lambda: tex.nvfp4_group_quantize_with_amax(d2d, q, L, first_dims, rowwise_amax=amax_in, columnwise_amax=post_in)  # noqa: E731

    srelu_amax = torch.zeros_like(inputs["amax"])  # the unfused arm computes a different amax: keep it apart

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
            cfg = SimpleNamespace(vector_f32=False, dynamic=dyn, clamp_scale=args.clamp_scale, sign_mask=TE_WGRAD_SIGN_MASK)
            fused_api = _compile_fused(inputs, cfg, tmem=False)
            srelu_api = _compile_srelu(inputs, cfg)

            def fused():
                fused_api.execute(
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

            def srelu():
                srelu_api.execute(
                    a_tensor=inputs["a_tensor"],
                    sfa_tensor=inputs["sfa_tensor"],
                    padded_offsets=inputs["padded_offsets_tensor"],
                    alpha_tensor=inputs["alpha_tensor"],
                    c_tensor=inputs["c"],
                    d_tensor=inputs["d"],
                    b_tensor=inputs["b_tensor"],
                    sfb_tensor=inputs["sfb_tensor"],
                    amax_tensor=srelu_amax,
                    prob_tensor=inputs["prob_tensor"],
                    current_stream=stream,
                )

            if not rows:
                calibrate_alpha(inputs, m_list, fused, 1.0)
            runs = {
                "fused": fused,
                "srelu": srelu,
                "fused+q": lambda: (fused(), quantize_with_amax()),
                "srelu+q": lambda: (srelu(), quantize()),
                "comm": lambda: None,
            }
            for mb in [int(x) for x in args.comm_mb.split(",")]:
                for delay in [int(x) for x in args.comm_delay_us.split(",")] if mb else [0]:
                    for name in variants:
                        if name == "comm" and not mb:
                            continue
                        k, c = measure(runs[name], comm(mb), delay, args.iters, args.warmup, cycles_per_us)
                        rows.append(dict(dyn=dyn, margin=margin, comm_mb=mb, delay_us=delay, variant=name, kernel_ms=k, combined_ms=c))
            del fused_api, srelu_api
    gathered = [None] * world
    dist.all_gather_object(gathered, rows)
    if rank == 0:
        print(f"\n== FC1 overlap sweep, vector {args.vector} M={m_list} padded {tot_m}, {world} ranks; median over ranks of each rank's median")
        print(f"spin clock {cycles_per_us:.0f} cycles/us on rank 0")
        print(f"{'dyn':>4} {'margin':>6} {'comm MB':>7} {'delay us':>8} {'variant':>8} {'kernel ms':>10} {'combined ms':>12}")
        fields = ("dyn", "margin", "comm_mb", "delay_us", "variant")
        keys = sorted({tuple(r[f] for f in fields) for g in gathered for r in g})
        for key in keys:
            sel = [r for g in gathered for r in g if tuple(r[f] for f in fields) == key]
            k = statistics.median(r["kernel_ms"] for r in sel)
            c = statistics.median(r["combined_ms"] for r in sel)
            print(f"{int(key[0]):>4} {key[1]:>6} {key[2]:>7} {key[3]:>8} {key[4]:>8} {k:>10.4f} {c:>12.4f}")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
