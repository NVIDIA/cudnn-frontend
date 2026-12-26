# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measure the batch-invariant SDPA forward against FlashInfer's batch-invariant attention.

    python benchmark/attention_inference/benchmark_batch_invariant_sdpa.py
    python benchmark/attention_inference/benchmark_batch_invariant_sdpa.py --cases 'decode_*' --head-dim 64 --csv bi_sdpa.csv

Implementations:

- ``cudnn_bi``: ``pygraph.sdpa`` with the ``BATCH_INVARIANT`` numerical note, bottom-right causal, with Stats. K/V is a
  paged cache (``--kv paged``, the pool in ``--kv-layout``) or a ragged token axis (``--kv ragged``). A paged batch with one
  query length runs dense queries; mixed lengths and every ragged batch run THD queries. Every plan the note offers stores the same bytes: ``first``
  is the plan the graph runs by default, ``best`` the fastest one offered.
- ``flashinfer_bi``: FlashInfer's ``batch_invariant=True`` wrappers on the same tensors -- paged decode for one-token
  decode, paged prefill otherwise, ragged prefill over ragged K/V -- planned once before capture.

Each call is captured ``--calls`` times into one CUDA graph, which is replayed ``--replays`` times per round; rounds visit
the implementations in rotating order. The report gives the median time per call, the median of the per-round ratios
``cudnn_bi / flashinfer_bi`` (below 1: cuDNN is faster) and the coefficient of variation of each implementation across
rounds. ``--capacity N`` declares N times the batch's pages per request, as a graph built for a cache larger than the
batch it runs. A case first checks that the two implementations agree within a bf16 tolerance (they are different
classes: close, not equal), and records an implementation that declines the case instead of timing it. Lock the SM and
memory clocks before quoting results.
"""

import argparse
import csv
import fnmatch
import math
import statistics
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import torch

import cudnn

_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}
_KV_DTYPES = {"e4m3": torch.float8_e4m3fn, "e5m2": torch.float8_e5m2}
_CUDNN_DTYPE = {
    torch.bfloat16: cudnn.data_type.BFLOAT16,
    torch.float16: cudnn.data_type.HALF,
    torch.float8_e4m3fn: cudnn.data_type.FP8_E4M3,
    torch.float8_e5m2: cudnn.data_type.FP8_E5M2,
}
# outputs of the two classes agree within this (bf16 outputs of the same attention over N(0, 1) inputs)
_AGREE_ATOL = 5e-2


@dataclass(frozen=True)
class Case:
    """Requests ``(q_len, kv_len)``: each request's queries are the last ``q_len`` of its ``kv_len`` positions."""

    name: str
    q_lens: Tuple[int, ...]
    kv_lens: Tuple[int, ...]


def _uniform(name: str, batch: int, q_len: int, kv_len: int) -> Case:
    return Case(name, (q_len,) * batch, (kv_len,) * batch)


def default_cases() -> List[Case]:
    """The serving regimes: decode, multi-token decode, prefill, batched and ragged prefill, and chunked prefill."""
    cases = []
    for batch in (1, 4, 16, 64):
        for kv in (8192, 32768, 131072):
            if batch * kv <= 64 * 32768:
                cases.append(_uniform(f"decode_b{batch}_{kv // 1024}k", batch, 1, kv))
    cases += [_uniform(f"mtp4_b{b}_8k", b, 4, 8192) for b in (1, 16)]
    cases += [_uniform(f"prefill_{n // 1024}k", 1, n, n) for n in (4096, 16384)]
    cases.append(_uniform("batched_8x1k", 8, 1024, 1024))
    cases.append(Case("ragged_mixed", (300, 1000, 64, 2048, 1), (700, 2500, 3000, 2048, 5000)))
    cases.append(Case("chunked_512_mixed", (512,) * 4, (1024, 4096, 8192, 16384)))
    cases.append(_uniform("paged_prefill_4x1k_over_8k", 4, 1024, 8192))
    return cases


@dataclass
class Inputs:
    """One case's tensors, shared by both implementations: THD queries, the K/V pool or token axis, and the CSR metadata."""

    q: torch.Tensor  # (total_q, Hq, D)
    k: torch.Tensor  # paged: (pages, page, Hkv, D) NHD or (pages, Hkv, page, D) HND; ragged: (total_kv, Hkv, D)
    v: torch.Tensor
    table: Optional[torch.Tensor]  # (B, 1, pages per request (x capacity), 1) int32
    pages: List[int]
    q_lens: List[int]
    kv_lens: List[int]


def make_inputs(case: Case, args) -> Inputs:
    gen = torch.Generator(device="cuda").manual_seed(0)
    dt, kv_dt = _DTYPES[args.dtype], _KV_DTYPES.get(args.kv_dtype, _DTYPES[args.dtype])
    hq, hkv, d, page = args.hq, args.hkv, args.head_dim, args.page
    q_lens, kv_lens = list(case.q_lens), list(case.kv_lens)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", generator=gen).to(dt).to(kv_dt)

    q = torch.randn(sum(q_lens), hq, d, device="cuda", generator=gen).to(dt)
    if args.kv == "ragged":
        return Inputs(q, rand(sum(kv_lens), hkv, d), rand(sum(kv_lens), hkv, d), None, [], q_lens, kv_lens)
    pages = [-(-kv // page) for kv in kv_lens]
    total = sum(pages)
    shape = (total, page, hkv, d) if args.kv_layout == "NHD" else (total, hkv, page, d)
    order = torch.randperm(total, device="cuda", generator=gen).to(torch.int32)
    # columns past a request's pages point at a valid page: the graph is declared for --capacity times the batch's pages
    table = torch.zeros(len(pages), 1, max(pages) * args.capacity, 1, dtype=torch.int32, device="cuda")
    at = 0
    for b, n in enumerate(pages):
        table[b, 0, :n, 0] = order[at : at + n]
        at += n
    return Inputs(q, rand(*shape), rand(*shape), table, pages, q_lens, kv_lens)


def _starts(lens: Sequence[int]) -> torch.Tensor:
    return torch.tensor([0] + torch.tensor(list(lens)).cumsum(0).tolist(), dtype=torch.int32, device="cuda")


def cudnn_calls(x: Inputs, args) -> List[Tuple[str, Callable[[], None], torch.Tensor]]:
    """``(plan name, call, O)`` for every plan the note offers, in the graph's order."""
    hq, hkv, d = args.hq, args.hkv, args.head_dim
    batch, s_q, s_kv = len(x.q_lens), max(x.q_lens), max(x.kv_lens)
    io = _CUDNN_DTYPE[x.q.dtype]
    g = cudnn.pygraph(io_data_type=io, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    vp = {}
    # one query length runs dense queries over a paged cache; ragged K/V takes THD queries, as FlashInfer's ragged wrapper
    dense_q = len(set(x.q_lens)) == 1 and x.table is not None
    starts_q = _starts(x.q_lens).view(-1, 1, 1, 1)
    if dense_q:
        qd = x.q.view(batch, s_q, hq, d).permute(0, 2, 1, 3)
        qn = g.tensor(dim=list(qd.shape), stride=list(qd.stride()), data_type=io)
    else:
        qn = g.tensor(dim=[batch, hq, s_q, d], stride=[s_q * hq * d, d, hq * d, 1], data_type=io)
        off_q = g.tensor_like(starts_q)
        qn.set_ragged_offset(off_q).set_ragged_offset_multiplier(hq * d)
        vp[off_q] = starts_q
    vp[qn] = x.q
    paging = {}
    kv_io = _CUDNN_DTYPE[x.k.dtype]
    if x.table is None:
        starts_kv = _starts(x.kv_lens).view(-1, 1, 1, 1)
        kn = g.tensor(dim=[batch, hkv, s_kv, d], stride=[s_kv * hkv * d, d, hkv * d, 1], data_type=kv_io)
        vn = g.tensor(dim=[batch, hkv, s_kv, d], stride=[s_kv * hkv * d, d, hkv * d, 1], data_type=kv_io)
        off_kv = g.tensor_like(starts_kv)
        kn.set_ragged_offset(off_kv).set_ragged_offset_multiplier(hkv * d)
        vn.set_ragged_offset(off_kv).set_ragged_offset_multiplier(hkv * d)
        vp[off_kv], vp[kn], vp[vn] = starts_kv, x.k, x.v
    else:
        # the pool as (pages, Hkv, page, D) in its own strides
        kp = x.k.permute(0, 2, 1, 3) if args.kv_layout == "NHD" else x.k
        vpool = x.v.permute(0, 2, 1, 3) if args.kv_layout == "NHD" else x.v
        kn = g.tensor(dim=list(kp.shape), stride=list(kp.stride()), data_type=kv_io)
        vn = g.tensor(dim=list(vpool.shape), stride=list(vpool.stride()), data_type=kv_io)
        tn = g.tensor_like(x.table)
        vp[kn], vp[vn], vp[tn] = kp, vpool, x.table
        paging = dict(paged_attention_k_table=tn, paged_attention_v_table=tn, paged_attention_max_seq_len_kv=x.table.shape[2] * args.page)
    lq = torch.tensor(x.q_lens, dtype=torch.int32, device="cuda").view(-1, 1, 1, 1)
    lk = torch.tensor(x.kv_lens, dtype=torch.int32, device="cuda").view(-1, 1, 1, 1)
    lqn, lkn = g.tensor_like(lq), g.tensor_like(lk)
    vp[lqn], vp[lkn] = lq, lk
    o, stats = g.sdpa(
        q=qn,
        k=kn,
        v=vn,
        generate_stats=True,
        attn_scale=1.0 / math.sqrt(d),
        use_causal_mask_bottom_right=True,
        use_padding_mask=True,
        seq_len_q=lqn,
        seq_len_kv=lkn,
        **paging,
    )
    out = torch.empty_like(x.q)
    lse = torch.empty(x.q.shape[0], hq, dtype=torch.float32, device="cuda")
    o.set_output(True).set_dim([batch, hq, s_q, d]).set_stride([s_q * hq * d, d, hq * d, 1]).set_data_type(io)
    stats.set_output(True).set_dim([batch, hq, s_q, 1]).set_stride([s_q * hq, 1, hq, 1]).set_data_type(cudnn.data_type.FLOAT)
    if not dense_q:
        o.set_ragged_offset(off_q).set_ragged_offset_multiplier(hq * d)
        stats.set_ragged_offset(off_q).set_ragged_offset_multiplier(hq)
    vp[o], vp[stats] = out, lse
    g.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    g.check_support()
    calls = []
    for i in range(len(g.plans)):
        g.build_plan_at_index(i)
        ws = torch.empty(max(1, g.get_workspace_size_plan_at_index(i)), dtype=torch.uint8, device="cuda")
        calls.append((g.get_plan_name_at_index(i), lambda i=i, ws=ws: g.execute_plan_at_index(vp, ws, index=i), out))
    return calls


def flashinfer_call(x: Inputs, args) -> Tuple[str, Callable[[], None], torch.Tensor]:
    import flashinfer

    hq, hkv, d = args.hq, args.hkv, args.head_dim
    ws = torch.empty(args.flashinfer_workspace_mib << 20, dtype=torch.uint8, device="cuda")
    qo = _starts(x.q_lens)
    kv_dtype = x.k.dtype
    out = torch.empty_like(x.q)
    lse = torch.empty(x.q.shape[0], hq, dtype=torch.float32, device="cuda")
    if x.table is None:
        w = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(ws, "NHD", batch_invariant=True)
        w.plan(qo, _starts(x.kv_lens), hq, hkv, d, causal=True, q_data_type=x.q.dtype, kv_data_type=kv_dtype)
        return "flashinfer", (lambda: w.run(x.q, x.k, x.v, out=out, lse=lse, return_lse=True)), out
    indptr = _starts(x.pages)
    indices = torch.cat([x.table[b, 0, :n, 0] for b, n in enumerate(x.pages)])
    last = torch.tensor([kv - (n - 1) * args.page for kv, n in zip(x.kv_lens, x.pages)], dtype=torch.int32, device="cuda")
    if all(n == 1 for n in x.q_lens):
        w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws, args.kv_layout, batch_invariant=True)
        w.plan(indptr, indices, last, hq, hkv, d, args.page, q_data_type=x.q.dtype, kv_data_type=kv_dtype)
    else:
        w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, args.kv_layout, batch_invariant=True)
        w.plan(qo, indptr, indices, last, hq, hkv, d, args.page, causal=True, q_data_type=x.q.dtype, kv_data_type=kv_dtype)
    return "flashinfer", (lambda: w.run(x.q, (x.k, x.v), out=out, lse=lse, return_lse=True)), out


def _capture(call: Callable[[], None], calls: int) -> torch.cuda.CUDAGraph:
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        call()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for _ in range(calls):
                call()
    torch.cuda.synchronize()
    graph.replay()
    torch.cuda.synchronize()
    return graph


def _time(graph: torch.cuda.CUDAGraph, calls: int, replays: int) -> float:
    """Microseconds per call."""
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(replays):
        graph.replay()
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop) * 1e3 / (calls * replays)


# the errors an implementation raises when it does not serve a case
_DECLINED: Tuple[type, ...] = (cudnn.cudnnGraphNotSupportedError, NotImplementedError, ValueError)


def run_case(case: Case, args, writer) -> None:
    x = make_inputs(case, args)
    entries = []  # (impl, plan, call, out)
    declined = {}
    for impl in args.impls:
        try:
            if impl == "cudnn_bi":
                entries += [("cudnn_bi", plan, call, out) for plan, call, out in cudnn_calls(x, args)]
            else:
                plan, call, out = flashinfer_call(x, args)
                entries.append(("flashinfer_bi", plan, call, out))
        except _DECLINED as error:
            declined[impl] = f"{type(error).__name__}: {str(error).splitlines()[0][:160]}"
    for impl, reason in declined.items():
        print(f"{case.name:28s} {impl:14s} declined ({reason})")
        if writer:
            writer.writerow(dict(case=case.name, impl=impl, plan="", us_per_call="", cv="", ratio="", note=reason))
    if not entries:
        return
    for _, _, call, _ in entries:
        call()
    torch.cuda.synchronize()
    outs = {impl: out.float().clone() for impl, _, _, out in entries}
    agree = ""
    if len(outs) == 2:
        diff = (outs["cudnn_bi"] - outs["flashinfer_bi"]).abs().max().item()
        if not diff <= _AGREE_ATOL:
            raise RuntimeError(f"{case.name}: cudnn_bi and flashinfer_bi differ by {diff} (> {_AGREE_ATOL})")
        agree = f"max |O diff| {diff:.2e}"
    graphs = [_capture(call, args.calls) for _, _, call, _ in entries]
    times = [[] for _ in entries]
    for r in range(args.rounds):
        for i in [(r + j) % len(entries) for j in range(len(entries))]:
            times[i].append(_time(graphs[i], args.calls, args.replays))
    med = [statistics.median(t) for t in times]
    cv = [statistics.pstdev(t) / statistics.mean(t) for t in times]
    fi = [i for i, e in enumerate(entries) if e[0] == "flashinfer_bi"]
    cu = [i for i, e in enumerate(entries) if e[0] == "cudnn_bi"]
    picks = {}
    if cu:
        picks["first"] = cu[0]
        picks["best"] = min(cu, key=lambda i: med[i])
    for label, i in list(picks.items()) + [("", j) for j in fi]:
        impl, plan = entries[i][0], entries[i][1]
        ratio = ""
        if impl == "cudnn_bi" and fi:
            ratio = statistics.median(a / b for a, b in zip(times[i], times[fi[0]]))
        tag = f"{impl} {label}".strip()
        r_txt = f"{ratio:6.3f}" if ratio != "" else "      "
        print(f"{case.name:28s} {tag:20s} {med[i]:10.2f} us  cv {cv[i] * 100:4.1f}%  ratio {r_txt}  {plan}  {agree if impl == 'flashinfer_bi' else ''}")
        if writer:
            writer.writerow(dict(case=case.name, impl=tag, plan=plan, us_per_call=f"{med[i]:.3f}", cv=f"{cv[i]:.4f}", ratio=ratio, note=agree))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--cases", nargs="*", default=["*"], help="case names or globs (default: every case)")
    p.add_argument("--impls", nargs="*", default=["cudnn_bi", "flashinfer_bi"], choices=["cudnn_bi", "flashinfer_bi"])
    p.add_argument("--head-dim", type=int, default=128)
    p.add_argument("--hq", type=int, default=32)
    p.add_argument("--hkv", type=int, default=8)
    p.add_argument("--page", type=int, default=16)
    p.add_argument("--kv", choices=["paged", "ragged"], default="paged")
    p.add_argument("--kv-layout", choices=["NHD", "HND"], default="NHD")
    p.add_argument("--dtype", choices=sorted(_DTYPES), default="bf16")
    p.add_argument("--kv-dtype", choices=["same"] + sorted(_KV_DTYPES), default="same", help="K/V cache format (fp8 at unit scales)")
    p.add_argument("--capacity", type=int, default=1, help="declared pages per request, as a multiple of the batch's")
    p.add_argument("--calls", type=int, default=20)
    p.add_argument("--replays", type=int, default=10)
    p.add_argument("--rounds", type=int, default=7)
    p.add_argument("--flashinfer-workspace-mib", type=int, default=512)
    p.add_argument("--csv", help="also write the rows to this CSV file")
    args = p.parse_args(argv)
    cases = [c for c in default_cases() if any(fnmatch.fnmatch(c.name, pattern) for pattern in args.cases)]
    if not cases:
        p.error(f"no case matches {args.cases}")
    print(
        f"{torch.cuda.get_device_name()} cc {torch.cuda.get_device_capability()} | D{args.head_dim} Hq {args.hq} Hkv {args.hkv} "
        f"{args.dtype} kv {args.kv_dtype} {args.kv} {args.kv_layout} page {args.page} capacity x{args.capacity} | cuDNN FE {cudnn.__version__}"
    )
    if not args.csv:
        for case in cases:
            run_case(case, args, None)
        return
    with open(args.csv, "w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=["case", "impl", "plan", "us_per_call", "cv", "ratio", "note"])
        writer.writeheader()
        for case in cases:
            run_case(case, args, writer)


if __name__ == "__main__":
    main()
