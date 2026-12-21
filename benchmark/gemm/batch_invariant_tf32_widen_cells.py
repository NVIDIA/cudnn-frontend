# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record the cells behind ``test/python/gemm/batch_invariant/test_tf32_widen_near_best.py``.

    python benchmark/gemm/batch_invariant_tf32_widen_cells.py sweep --k 4096 --out b300_k4096.jsonl
    python benchmark/gemm/batch_invariant_tf32_widen_cells.py freeze b300_*.jsonl b200_*.jsonl

``sweep``: for each (N, K, M) cell of a BF16 activation against an FP32 weight (read as TF32), time the schedule's default,
the cast pass and the shared-memory widen at their own records, every tensor-memory widen record of the swept subset
(swizzle 1, tile N 64 to 256), and the FP32 activation. Every leg must give the FP32 activation's bytes; a leg that does not
fails the sweep. Each line carries the hardware profile the schedule keys on (family, SM count, L2, cluster capacities),
so the test replays the schedule's pick on a CPU host. Times are medians of interleaved CUDA graph replays.

``freeze``: merge sweep files into the gzipped fixture next to the test.
"""

import argparse
import gzip
import json
import statistics
import sys
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[2] / "test/python/gemm/batch_invariant/tf32_widen_cells.json.gz"
MS = (128, 256, 384, 512, 768, 1000, 1536, 2048, 4096, 8192, 16384)
NS = (32, 64, 128, 192, 256, 512, 1024, 2048)
TILE_NS = (64, 128, 192, 256)


def _graph(a, b):
    import torch

    import cudnn

    graph = cudnn.pygraph(io_data_type=cudnn.data_type.FLOAT, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    x, w = graph.tensor_like(a), graph.tensor_like(b)
    y = graph.matmul(A=x, B=w)
    y.set_output(True).set_data_type(cudnn.data_type.FLOAT)
    graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    graph.build()
    assert graph.selected_engine.name == "batch_invariant_gemm", graph.selected_engine
    work = torch.empty(graph.get_workspace_size(), dtype=torch.uint8, device=a.device)
    out = torch.empty((a.shape[0], b.shape[-1]), dtype=torch.float32, device=a.device)
    return lambda: graph.execute({x: a, w: b, y: out}, work), out


def _capture(fn, reps):
    import torch

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(reps):
            fn()
    return graph


def _time(graph, reps):
    import torch

    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    graph.replay()
    start.record()
    graph.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1e3 / reps


def sweep(args):
    import torch

    from cudnn.gemm.batch_invariant import _schedule as S

    # Pin a record and a widen through the schedule's own entry points; the cache keys neither, so it is cleared per leg.
    # A pinned leg also skips the router decode placement, which takes its shapes before either entry point is reached.
    forced = {}
    pick, place, decode = S._pick, S._place_widen, S._router_decode

    def _pick(m, n, k, b_major, fmt, chunks, part, sm_count, l2, capacity, widen=""):
        if "knobs" in forced and widen == forced.get("widen"):
            return forced["knobs"]
        return pick(m, n, k, b_major, fmt, chunks, part, sm_count, l2, capacity, widen)

    S._pick = _pick
    S._place_widen = lambda m, n, k, b_major, chunks, sm_count: forced.get("widen") or place(m, n, k, b_major, chunks, sm_count)
    S._router_decode = lambda *args: None if forced else decode(*args)

    def force(**kw):
        forced.clear()
        forced.update(kw)
        S._schedule_for_profile.cache_clear()

    device = torch.cuda.current_device()
    part, sm_count, l2, capacity = S._hardware(device)
    profile = dict(gpu=torch.cuda.get_device_name(), family=part.family, sm_count=sm_count, l2=l2, capacities=sorted(capacity.items()))
    with open(args.out, "a") as out:
        for n in args.n:
            torch.manual_seed(0)
            wt = (torch.randn(n, args.k, device="cuda") * args.k**-0.5).t()
            chunks = S.chunks_for(n, args.k, "tf32")
            for m in args.m:
                x = torch.randn(m, args.k, device="cuda").to(torch.bfloat16)
                xf = x.float()
                force()
                legs = {"fp32": _graph(xf, wt)}
                legs["fp32"][0]()
                ref = legs["fp32"][1].view(torch.int32).clone()
                geo = S.select_schedule(m, n, args.k, "k", device, in_fmt="tf32", widen_a=True)
                default = f"{geo.widen}:{geo.knobs}"
                plans = [(default, {})]
                for widen in ("prepass", "kernel"):
                    try:
                        force(widen=widen)
                        plans.append((f"{widen}:{S.select_schedule(m, n, args.k, 'k', device, in_fmt='tf32', widen_a=True).knobs}", dict(widen=widen)))
                    except NotImplementedError:
                        continue  # no such widen for this class
                records = S._tf32_candidates(m, n, args.k, "k", chunks, "tmem")
                plans += [(f"tmem:{r}", dict(widen="tmem", knobs=r)) for r in records if r.swizzle_size == 1 and r.tile_n in TILE_NS]
                for key, pin in plans:
                    if key in legs:
                        continue
                    force(**pin)
                    legs[key] = _graph(x, wt)
                    legs[key][0]()
                    if not torch.equal(legs[key][1].view(torch.int32), ref):
                        sys.exit(f"N={n} K={args.k} M={m} {key}: bytes differ from the FP32 activation")
                force()
                graphs = {key: _capture(fn, args.reps) for key, (fn, _) in legs.items()}
                keys = list(graphs)
                times = {key: [] for key in keys}
                for rnd in range(args.rounds):
                    for key in keys[rnd % len(keys) :] + keys[: rnd % len(keys)]:
                        times[key].append(_time(graphs[key], args.reps))
                us = {key: statistics.median(v) for key, v in times.items()}
                spread = {key: (max(v) - min(v)) / statistics.median(v) for key, v in times.items()}
                cell = dict(profile, n=n, k=args.k, m=m, chunks=chunks, default=default, us=us, spread=spread)
                out.write(json.dumps(cell) + "\n")
                out.flush()
                best = min((key for key in us if key != "fp32"), key=us.get)
                print(f"N={n} K={args.k} M={m} default {us[default]:.1f} us, best {us[best]:.1f} us ({best.split(':')[0]}), legs {len(us)}", flush=True)
                del graphs, legs
                torch.cuda.empty_cache()


def freeze(args):
    keep = ("gpu", "family", "sm_count", "l2", "capacities", "n", "k", "m", "chunks", "default", "us", "spread")
    cells = {}  # a later file's cell replaces an earlier one (a re-sweep after a schedule change)
    for path in args.files:
        with open(path) as fh:
            lines = fh.readlines()
        for line in lines:
            if line.strip():
                cell = json.loads(line)
                if not all(cell.get("bits", {}).values()):
                    sys.exit(f"{path}: a leg of N={cell['n']} K={cell['k']} M={cell['m']} differs from the FP32 activation")
                cells[(cell["gpu"], cell["n"], cell["k"], cell["m"])] = {key: cell[key] for key in keep}
    cells = list(cells.values())
    with gzip.open(FIXTURE, "wt") as fh:
        json.dump({"cells": cells}, fh, separators=(",", ":"))
    print(f"{len(cells)} cells -> {FIXTURE}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sweep")
    s.add_argument("--k", type=int, required=True)
    s.add_argument("--n", type=int, nargs="+", default=list(NS))
    s.add_argument("--m", type=int, nargs="+", default=list(MS))
    s.add_argument("--reps", type=int, default=20, help="calls per CUDA graph")
    s.add_argument("--rounds", type=int, default=5, help="interleaved timed replays per leg")
    s.add_argument("--out", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("files", nargs="+")
    args = p.parse_args()
    sweep(args) if args.cmd == "sweep" else freeze(args)


if __name__ == "__main__":
    main()
