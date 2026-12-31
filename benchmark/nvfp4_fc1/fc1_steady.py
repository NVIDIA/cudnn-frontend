# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Steady-state FC1 timing with NVML clock and power sampling, on the inputs bench_fc1.py builds.

bench_fc1.py times a burst. On a power-capped GPU a kernel launched back to back settles at a lower clock, set by its
energy per call, so a burst gain in cycles can shrink in time. Each candidate (fused, fused with vector_f32, the sReLU
kernel alone) runs back to back for --seconds. Reported per candidate: ms per call, mean SM clock, mean board power,
the fraction of samples under the software power cap, and Mcycles = ms * MHz / 1000.

    python benchmark/nvfp4_fc1/fc1_steady.py [--vectors median_total,max_total] [--seconds 2] [--tag T] [--out rows.jsonl]
"""

import argparse
import json
import os
import sys
import threading
import time
from types import SimpleNamespace

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_fc1 as B  # noqa: E402


class Sampler:
    def __init__(self, period=0.005):
        import pynvml

        self.nv = pynvml
        pynvml.nvmlInit()
        uuid = str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid)
        try:
            self.h = pynvml.nvmlDeviceGetHandleByUUID(("GPU-" + uuid).encode())
        except pynvml.NVMLError:
            self.h = pynvml.nvmlDeviceGetHandleByIndex(int(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]))
        self.period, self.samples, self._stop = period, [], threading.Event()

    def _run(self):
        nv, h = self.nv, self.h
        reasons = getattr(nv, "nvmlDeviceGetCurrentClocksEventReasons", None) or nv.nvmlDeviceGetCurrentClocksThrottleReasons
        while not self._stop.is_set():
            try:
                self.samples.append((nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM), nv.nvmlDeviceGetPowerUsage(h) / 1000.0, reasons(h)))
            except nv.NVMLError:  # a missed sample only thins the average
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
        n = len(s)
        if not n:
            return {}
        return {"mhz": sum(x[0] for x in s) / n, "watt": sum(x[1] for x in s) / n, "pwrcap": sum(1 for x in s if x[2] & 0x4) / n}


def steady(fn, seconds, sampler):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    t0, n = time.time(), 0
    while time.time() - t0 < 0.3:
        fn()
        n += 1
    torch.cuda.synchronize()
    iters = max(20, int(seconds / ((time.time() - t0) / max(n, 1))))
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--vectors", default="median_total,max_total")
    p.add_argument("--seconds", type=float, default=2.0)
    p.add_argument("--tag", default="")
    p.add_argument("--out", default="")
    a = p.parse_args()
    args = SimpleNamespace(
        n=10240,
        k=3072,
        proxy_k=256,
        clamp_scale=16.0,
        sign_mask=B.TE_WGRAD_SIGN_MASK,
        dynamic=True,
        vector_f32=False,
        c_std=1.0,
        seed=0,
        warmup=10,
        iters=50,
        kernel_names=False,
        profile="",
    )
    with open(os.path.join(HERE, "synthetic_expert_m.json")) as fh:
        named = json.load(fh)["vectors"]
    sampler, rows = Sampler(), []
    for name in a.vectors.split(","):
        m_list = named[name]
        inputs = B.build_inputs(m_list, args.n, args.k, args.seed)
        fused = B.make_fused(inputs, args)
        B.calibrate_alpha(inputs, m_list, fused, args.c_std)
        cands = {"fused": fused, "fused_vf32": B.make_fused(inputs, args, vector_f32=True), "srelu": B.make_srelu(inputs, args)}
        for cand, fn in cands.items():
            r = steady(fn, a.seconds, sampler)
            rows.append({"tag": a.tag, "vector": name, "cand": cand, **r})
            print(
                f"STEADY {a.tag:10s} {name:13s} {cand:11s} {r['ms']:.4f} ms  {r.get('mhz', 0):6.0f} MHz  {r.get('watt', 0):6.0f} W  "
                f"pwrcap {r.get('pwrcap', 0):.2f}  Mcyc {r.get('mcycles', 0):.3f}",
                flush=True,
            )
        del inputs
        torch.cuda.empty_cache()
    if a.out:
        with open(a.out, "a") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
