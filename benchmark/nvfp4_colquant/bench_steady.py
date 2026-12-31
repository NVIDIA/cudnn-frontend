# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Steady-state, interleaved fused-vs-unfused FC2-dgrad col-quant with NVML clock and power sampling.

bench_fused.py times a short burst (warmup 10, median of 50 events). On a power-capped part (GB300 runs these
GEMMs at its power cap) a burst starts at a boost clock and a training-like steady state settles lower, so the time of a kernel is
set by its energy per call, not only by its cycles. Here every candidate runs back to back for --seconds; rounds interleave the
candidates so drift cancels. Reported per candidate: ms per call, mean SM clock (MHz), mean board power (W), fraction of samples
under the software power cap, and Mcycles = ms * MHz / 1000 (the clock-independent work).

Candidates per expert-load vector:
  dsrelu            the dSReLU kernel with the BF16 activation output (a)
  te_flat           TE colwise RHT NVFP4 quantization of that activation, flat quantizer (b)
  unfused_flat      (a) then (b) in one loop body (c)
  te_grouped        the same through TE's grouped (per-expert) quantizer (b')
  unfused_grouped   (a) then (b') (c')
  fused             the dSReLU kernel with the quantization in its epilogue (d)
  fused_amax        (d) plus the exact per-expert post-RHT amax of dH1 (--rht-amax)

Run: python benchmark/nvfp4_colquant/bench_steady.py --vectors median_total,max_total --out steady.json
"""

import argparse
import json
import os
import sys
import threading
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "test", "python"))

import bench_fused as BF  # noqa: E402
from bench_baseline import current_gpu_uuid, print_env  # noqa: E402
from cuda.bindings import driver as cuda  # noqa: E402


class Sampler:
    """Background NVML sampler of the GPU this process runs on (SM clock, board power, clock-event reasons).

    The board is picked by its CUDA UUID, the same one the environment report of ``print_env`` names: NVML indexes the physical boards, so
    ``nvmlDeviceGetHandleByIndex(0)`` would sample another board than the one the benchmark runs on whenever ``CUDA_VISIBLE_DEVICES`` remaps it.
    """

    def __init__(self, period=0.005):
        import pynvml

        self.nv = pynvml
        pynvml.nvmlInit()
        uuid = current_gpu_uuid()
        if uuid is None:  # torch cannot name the board: the index of the current device is the best left
            self.h = pynvml.nvmlDeviceGetHandleByIndex(torch.cuda.current_device())
        else:
            self.h = pynvml.nvmlDeviceGetHandleByUUID(uuid.encode())  # bytes: older pynvml does not convert a str
        self.period = period
        self.samples = []
        self._stop = threading.Event()

    def _run(self):
        nv, h = self.nv, self.h
        get_reasons = getattr(nv, "nvmlDeviceGetCurrentClocksEventReasons", None) or nv.nvmlDeviceGetCurrentClocksThrottleReasons
        while not self._stop.is_set():
            try:
                self.samples.append((nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM), nv.nvmlDeviceGetPowerUsage(h) / 1000.0, get_reasons(h)))
            except Exception:  # noqa: BLE001
                pass
            time.sleep(self.period)

    def __enter__(self):
        self.samples = []
        self._stop.clear()
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self.t.join()

    def summary(self):
        s = self.samples[len(self.samples) // 5 :] or self.samples  # drop the ramp
        if not s:
            return {}
        n = len(s)
        return {
            "mhz": sum(x[0] for x in s) / n,
            "watt": sum(x[1] for x in s) / n,
            "pwrcap": sum(1 for x in s if x[2] & 0x4) / n,
            "thermal": sum(1 for x in s if x[2] & (0x20 | 0x40)) / n,
            "n": n,
        }


def steady(fn, seconds, sampler):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    t0 = time.time()
    n = 0
    while time.time() - t0 < 0.3:  # estimate the call time
        fn()
        n += 1
    torch.cuda.synchronize()
    per = (time.time() - t0) / max(n, 1)
    iters = max(20, int(seconds / per))
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    with sampler:
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.cuda.synchronize()
    ms = s.elapsed_time(e) / iters
    r = {"ms": ms, "iters": iters, **sampler.summary()}
    if "mhz" in r:
        r["mcycles"] = ms * r["mhz"] / 1000.0
    return r


def test_steady():
    """pytest entry; knobs come from BENCH_ARGS."""
    main(os.environ.get("BENCH_ARGS", "").split())


def candidates(spec, m_list, args, stream):
    """Build the tensors and compiled kernels of one expert-load vector; returns (name -> callable, M_padded)."""
    n, k = args.n, args.k
    inputs, outputs = BF.build(m_list, n, k, args.clamp_scale)
    tot_m = inputs["tensor_m"]
    base = BF.make_api(inputs, outputs, args.clamp_scale, None)

    def run_base():
        BF.run_api(base, inputs, outputs, stream, None)

    run_base()
    torch.cuda.synchronize()
    act = outputs["d_srelu_tensor"].view(tot_m, n)
    norm = BF.encode_scales(act, list(inputs["aligned_group_m_list"]), args.per_expert_norm)
    fns = {"dsrelu": run_base}

    if not args.skip_te:
        try:
            from transformer_engine.pytorch.tensor.nvfp4_tensor import NVFP4Quantizer

            def make_q():
                return NVFP4Quantizer(
                    rowwise=False, columnwise=True, with_rht=True, with_post_rht_amax=True, with_2d_quantization=False, stochastic_rounding=False
                )

            q = make_q()

            def te_flat():
                q(act)

            def unfused_flat():
                run_base()
                q(act)

            te_flat()
            torch.cuda.synchronize()
            fns.update(te_flat=te_flat, unfused_flat=unfused_flat)
            try:
                import transformer_engine_torch as tex

                first_dims = torch.tensor(inputs["aligned_group_m_list"], dtype=torch.int64, device="cuda")
                q_grp = make_q()

                def te_grouped():
                    tex.group_quantize(act, q_grp, len(first_dims), first_dims)

                def unfused_grouped():
                    run_base()
                    tex.group_quantize(act, q_grp, len(first_dims), first_dims)

                te_grouped()
                torch.cuda.synchronize()
                fns.update(te_grouped=te_grouped, unfused_grouped=unfused_grouped)
            except Exception as e:  # noqa: BLE001
                print("TE grouped quantize unavailable:", repr(e)[:240], flush=True)
        except Exception as e:  # noqa: BLE001
            print("TE flat quantizer unavailable:", repr(e)[:240], flush=True)

    def make_fused(with_amax):
        rht = BF.rht_buffers(tot_m, n, norm, len(m_list) if with_amax else 0)
        api = BF.make_api(inputs, outputs, args.clamp_scale, rht, rht_sign_mask=args.rht_sign_mask)

        def run():
            BF.run_api(api, inputs, outputs, stream, rht)

        run()
        torch.cuda.synchronize()
        return run

    fns["fused"] = make_fused(False)
    if args.rht_amax:
        fns["fused_amax"] = make_fused(True)
    return fns, tot_m


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--vectors", default="median_total,max_total,min_total")
    p.add_argument("--n", type=int, default=10240)
    p.add_argument("--k", type=int, default=3072)
    p.add_argument("--clamp-scale", type=float, default=16.0)
    p.add_argument("--seconds", type=float, default=2.0, help="steady-state window per candidate per round")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--skip-te", action="store_true")
    p.add_argument("--rht-amax", action="store_true", help="also time the fused kernel with the exact post-RHT amax of dH1")
    p.add_argument("--rht-sign-mask", type=lambda x: int(x, 0), default=0, help="random sign mask of the fused RHT (0xD7E8: TE's default)")
    p.add_argument("--per-expert-norm", action="store_true", help="one encode scale per expert from its own amax (default: one value repeated)")
    p.add_argument("--out", default=None, help="write all rounds as JSON")
    args = p.parse_args(argv)

    torch.manual_seed(0)
    print(f"device={torch.cuda.get_device_name()} cc={'.'.join(map(str, torch.cuda.get_device_capability()))}")
    print_env()
    print(f"fused config: rht_sign_mask={args.rht_sign_mask:#06x} encode scales={'per expert' if args.per_expert_norm else 'one value repeated'}")
    with open(os.path.join(HERE, "synthetic_expert_m.json")) as f:
        named = json.load(f)["vectors"]
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    sampler = Sampler()
    report = {}
    for spec in args.vectors.split(","):
        m_list = [int(x) for x in spec.split(":")] if ":" in spec else named[spec]
        fns, tot_m = candidates(spec, m_list, args, stream)
        print(f"\n== vector {spec}: M={m_list} sum={sum(m_list)} padded(256)={tot_m}", flush=True)
        rounds = []
        for r in range(args.rounds):
            row = {}
            for name, fn in fns.items():
                v = row[name] = steady(fn, args.seconds, sampler)
                print(
                    f"r{r} {name:16s} {v['ms']:.4f} ms  {v.get('mhz', 0):6.0f} MHz  {v.get('watt', 0):6.0f} W  pwrcap {v.get('pwrcap', 0):.2f}  "
                    f"thermal {v.get('thermal', 0):.2f}  Mcyc {v.get('mcycles', 0):.3f}",
                    flush=True,
                )
            rounds.append(row)
        mean = {name: {k: sum(row[name].get(k, 0) for row in rounds) / len(rounds) for k in ("ms", "mhz", "watt", "pwrcap", "mcycles")} for name in fns}
        print(f"-- mean over {args.rounds} rounds ({spec}, {args.seconds:.1f} s per candidate per round)")
        for name, v in mean.items():
            print(f"   {name:16s} {v['ms']:.4f} ms  {v['mhz']:6.0f} MHz  {v['watt']:6.0f} W  pwrcap {v['pwrcap']:.2f}  Mcyc {v['mcycles']:.3f}")
        for unf in ("unfused_flat", "unfused_grouped"):
            if unf in mean:
                print(f"   fused vs {unf}: {mean[unf]['ms'] / mean['fused']['ms']:.2f}x  (saves {mean[unf]['ms'] - mean['fused']['ms']:.4f} ms)")
        print(f"   fused vs dsrelu alone: {mean['fused']['ms'] / mean['dsrelu']['ms']:.3f}x")
        report[spec] = {"m": m_list, "padded_m": tot_m, "rounds": rounds, "mean": mean}
        if args.out:
            with open(args.out, "w") as f:
                json.dump(report, f, indent=1)
        del fns
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
