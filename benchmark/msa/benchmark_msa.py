# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A/B timing of MiniMax Sparse Attention (MSA) forward ops in alternating fresh processes.

Each (case, implementation) run is a child process that builds the case's inputs from a fixed seed, fingerprints
them, warms up, and times warm calls with CUDA events. The parent runs ``--pairs`` baseline/candidate pairs,
alternating which side goes first, and reports per leg the median and the between-run coefficient of variation,
plus the median of the per-pair ratios. A case is reportable only when both legs have a between-run CV of at most
``--max-cv``; otherwise it is marked unmeasurable. See README.md.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OPS = ("attention", "indexer", "top_k")
IMPLEMENTATIONS = ("cudnn", "msa_v1", "nsa", "flashinfer", "vllm")


def builtin_cases():
    """The selection patterns of the MSA tests on single documents of 4K-32K tokens, a pack of 4K documents, and the
    rank layouts of MiniMax's 192K-token, 16-way context-parallel training cases."""
    if str(REPO / "test" / "python") not in sys.path:
        sys.path.insert(0, str(REPO / "test" / "python"))
    from msa.msa_reference import MINIMAX_CP16_LAYOUTS, SELECTION_PATTERNS

    cases = {f"single_{n // 1024}k": {"docs": [n], "pattern": "recent"} for n in (4096, 8192, 16384, 32768)}
    cases.update({f"single_32k_{p}": {"docs": [32768], "pattern": p} for p in SELECTION_PATTERNS if p != "recent"})
    cases["pack_8x4k"] = {"docs": [4096] * 8, "pattern": "recent"}
    cases.update({f"cp16_{name}": {"cp_docs": cp_docs, "pattern": "recent"} for name, cp_docs in MINIMAX_CP16_LAYOUTS.items()})
    return cases


# --------------------------------------------------------------------------------------------------------------------
# Child: one implementation on one case
# --------------------------------------------------------------------------------------------------------------------


def _fingerprint(tensors):
    """Order- and value-sensitive checksum of the input bytes, so both sides of a pair provably time one input."""
    import torch

    total = 0
    for t in tensors:
        words = t.contiguous().view(torch.uint8).flatten().to(torch.int64)
        weights = torch.arange(words.numel(), device=words.device, dtype=torch.int64) % 65521 + 1
        total = (total * 1000003 + int((words * weights).sum())) % (1 << 61)
    return f"{total:016x}"


def _build(op, impl, case, heads, seed):
    import torch
    from msa.msa_reference import generate_attention_inputs, generate_indexer_inputs, generate_top_k_inputs, token_positions

    layout = {k: v for k, v in case.items() if k != "pattern"}
    if op == "attention":
        inp = generate_attention_inputs(heads[0], heads[1], "cuda", seed, pattern=case.get("pattern", "recent"), **layout)
        tensors = [inp[n] for n in ("q", "k", "v", "block_ids", "cu_seqlens_q", "cu_seqlens_k", "fragment_indices")]
    elif op == "indexer":
        inp = generate_indexer_inputs(heads[2], "cuda", seed, **layout)
        tensors = [inp[n] for n in ("qi", "ki", "cu_seqlens_q", "cu_seqlens_k", "fragment_indices")]
    else:
        pattern = case.get("pattern") if case.get("pattern") in ("random", "recent") else "random"
        inp = generate_top_k_inputs(heads[2], "cuda", seed, pattern=pattern, **layout)
        tensors = [inp[n] for n in ("block_scores", "cu_seqlens_q", "cu_seqlens_k", "fragment_indices")]
    fingerprint = _fingerprint(tensors)

    if impl == "cudnn":
        from cudnn.ops import msa

        common = dict(cu_seqlens_q=inp["cu_seqlens_q"], cu_seqlens_k=inp["cu_seqlens_k"], fragment_indices=inp["fragment_indices"])
        if op == "top_k":
            return fingerprint, lambda: msa.top_k_forward(inp["block_scores"], **common, max_seqlen_k=inp["max_seqlen_k"])
        common["softmax_scale"] = inp["softmax_scale"]
        if op == "attention":
            return fingerprint, lambda: msa.sparse_attention_forward(inp["q"], inp["k"], inp["v"], inp["block_ids"], **common)
        return fingerprint, lambda: msa.indexer_forward(inp["qi"], inp["ki"], **common)

    if impl == "nsa":
        return fingerprint, _nsa_selection(op, inp)
    if impl == "flashinfer":
        return fingerprint, _flashinfer(op, inp)
    if impl == "vllm":
        return fingerprint, _vllm(op, inp)
    if op == "top_k":
        raise ValueError("msa_v1: no standalone top-k entry point")

    # msa_v1: only public entry points. Its attention expects the own block in the last valid slot, then -1; the
    # reordering is an input-format adaptation done before timing.
    cu_q, cu_k, frag = inp["cu_seqlens_q"], inp["cu_seqlens_k"], inp["fragment_indices"]
    is_frag = not torch.equal(frag, torch.arange(frag.numel(), device=frag.device, dtype=frag.dtype))
    if op == "indexer":
        from msa_v1 import indexer as v1_indexer

        return fingerprint, lambda: v1_indexer.forward(
            inp["qi"],
            inp["ki"],
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=cu_k,
            max_seqlen_q=inp["max_seqlen_q"],
            max_seqlen_kv=inp["max_seqlen_k"],
            fragment_indices=frag if is_frag else None,
        )
    from msa_v1 import attention as v1_attention

    ids = inp["block_ids"].long()
    _, _, _, pos = token_positions(cu_q, cu_k, frag)
    own = (pos // 128).view(1, -1, 1)
    key = torch.where(ids < 0, 2, torch.where(ids == own, 1, 0)) * 100000 + ids.clamp(min=0)
    ids_v1 = torch.gather(ids, 2, torch.argsort(key, dim=2)).to(torch.int32).contiguous()
    kv_lens = (cu_k[1:] - cu_k[frag.long()]).long()
    total_rows, total_k = int(((kv_lens + 127) // 128).sum()), int(cu_k[-1])

    def run():
        meta = v1_attention.prepare(
            ids_v1,
            cu_q,
            cu_k,
            total_k=total_k,
            total_rows=total_rows,
            max_seqlen_q=inp["max_seqlen_q"],
            max_seqlen_k=inp["max_seqlen_k"],
            fragment_indices=frag if is_frag else None,
            prepare_kl_schedule=False,
        )
        return v1_attention.forward(inp["q"], inp["k"], inp["v"], meta, softmax_scale=inp["softmax_scale"], return_softmax_lse=True)

    return fingerprint, run


def _nsa_selection(op, inp):
    """The NSA selection forward on MSA's configuration (block 128, causal). It takes compacted ids plus per-row counts
    as ``[T, Hkv, K]`` and needs every segment's query and key ranges to coincide; the conversion is done before timing.
    """
    import torch

    from cudnn.ops import nsa

    cu_q, cu_k, frag = inp["cu_seqlens_q"], inp["cu_seqlens_k"], inp["fragment_indices"]
    if op != "attention":
        raise ValueError("nsa: only --op attention has an NSA counterpart")
    if not torch.equal(cu_q, cu_k) or not torch.equal(frag, torch.arange(frag.numel(), device=frag.device, dtype=frag.dtype)):
        raise ValueError("nsa: the NSA selection forward needs cu_seqlens_q == cu_seqlens_k (no context-parallel fragments)")
    ids = inp["block_ids"].long()
    empty = 1 << 30
    compacted = torch.sort(torch.where(ids < 0, empty, ids), dim=2).values
    block_indices = torch.where(compacted == empty, 0, compacted).permute(1, 0, 2).to(torch.int32).contiguous()
    block_counts = (ids >= 0).sum(dim=2).t().to(torch.int32).contiguous()
    return lambda: nsa.selection_attention_forward(
        inp["q"],
        inp["k"],
        inp["v"],
        block_indices,
        block_counts,
        cu_q,
        cu_k,
        block_size=128,
        scale_softmax=inp["softmax_scale"],
        max_s_q=inp["max_seqlen_q"],
        max_s_k=inp["max_seqlen_k"],
        is_causal=True,
    )


def _own_key_ranges(inp):
    """``inp`` with every segment reading its own copy of its key range, for implementations without context-parallel
    key sharing. Block ids count from the range's start, so they stay as they are."""
    import torch

    cu_k, frag = inp["cu_seqlens_k"], inp["fragment_indices"]
    if torch.equal(frag, torch.arange(frag.numel(), device=frag.device, dtype=frag.dtype)):
        return inp
    ranges = list(zip(cu_k[frag.long()].tolist(), cu_k[1:].tolist()))
    rows = torch.cat([torch.arange(start, end, device=cu_k.device) for start, end in ranges])
    lengths = torch.tensor([end - start for start, end in ranges], device=cu_k.device)
    own_cu_k = torch.nn.functional.pad(torch.cumsum(lengths, 0), (1, 0)).to(torch.int32)
    identity = torch.arange(frag.numel(), device=frag.device, dtype=frag.dtype)
    return {**inp, "k": inp["k"][rows].contiguous(), "v": inp["v"][rows].contiguous(), "cu_seqlens_k": own_cu_k, "fragment_indices": identity}


def _uniform_short_queries(inp, limit=16):
    """The query count of every segment when all segments have the same count, at most ``limit``; else None."""
    lengths = (inp["cu_seqlens_q"][1:] - inp["cu_seqlens_q"][:-1]).unique().tolist()
    return lengths[0] if len(lengths) == 1 and 0 < lengths[0] <= limit else None


def _ascending_ids(block_ids):
    """``block_ids`` with every row ascending and ``-1`` last, the order the other implementations take."""
    import torch

    ids = block_ids.long()
    empty = 1 << 30
    ordered = torch.sort(torch.where(ids < 0, empty, ids), dim=2).values
    return torch.where(ordered == empty, -1, ordered).to(torch.int32).contiguous()


def _own_block_scores(inp):
    """The scores as ``(H, N, T)`` with each token's own block at ``+inf`` and later blocks at ``-inf``, so a plain
    top 16 is the own block and the 15 best earlier blocks."""
    import torch
    from msa.msa_reference import token_positions

    scores = inp["block_scores"]
    _, _, _, pos = token_positions(inp["cu_seqlens_q"], inp["cu_seqlens_k"], inp["fragment_indices"])
    own = (pos // 128).view(1, -1, 1)
    block = torch.arange(scores.shape[2], device=scores.device).view(1, 1, -1)
    masked = torch.where(block > own, float("-inf"), torch.where(block == own, float("inf"), scores))
    return masked.permute(0, 2, 1).contiguous()


def _flashinfer(op, inp):
    """FlashInfer's MSA ops (``flashinfer.msa_ops``, upstream main). Input conversions run before timing:

    - attention: ``msa_sparse_attention`` takes ``block_ids`` ascending with ``-1`` last. It has no context-parallel
      key sharing, so each segment gets its own copy of its key range (``_own_key_ranges``). Batches whose segments
      all have the same query count, at most 16, go to ``msa_sparse_decode_attention``, its decode entry point.
    - top_k: ``msa_topk_select`` takes scores as ``(H, N, T)`` and, on SM100/SM103, one valid-block bound for the whole
      call. Each token's own block is set to ``+inf`` and later blocks to ``-inf`` so the top 16 are the own block
      and the 15 best earlier blocks (a row with fewer than 16 candidates also picks ``-inf`` blocks).
    """
    from flashinfer import msa_ops

    if op == "indexer":
        raise ValueError("flashinfer: no BF16 indexer on SM100/SM103 (its scorer is SM120/SM121-only)")
    if op == "attention":
        inp = _own_key_ranges(inp)
        q2k = _ascending_ids(inp["block_ids"])
        decode_queries = _uniform_short_queries(inp)
        if decode_queries is not None:
            return lambda: msa_ops.msa_sparse_decode_attention(
                inp["q"],
                inp["k"],
                inp["v"],
                q2k,
                cu_seqlens_k=inp["cu_seqlens_k"],
                seqlen_q=decode_queries,
                causal=True,
                softmax_scale=inp["softmax_scale"],
                return_softmax_lse=True,
            )
        return lambda: msa_ops.msa_sparse_attention(
            inp["q"],
            inp["k"],
            inp["v"],
            q2k,
            inp["cu_seqlens_q"],
            inp["cu_seqlens_k"],
            causal=True,
            softmax_scale=inp["softmax_scale"],
            return_softmax_lse=True,
        )
    max_score = _own_block_scores(inp)
    return lambda: msa_ops.msa_topk_select(max_score, 16)


def _vllm(op, inp):
    """vLLM's MSA kernels (``fmha_sm100`` from vllm-project/MSA), called the way vLLM's MiniMax prefill calls them.
    Input conversions and host planning run before timing:

    - attention: ``build_k2q_csr`` then ``sparse_atten_func`` (BF16, no LSE), both per call as vLLM runs them per
      layer; ``block_ids`` ascending with ``-1`` last.
    - indexer: the score-only ``fmha_sm100`` pass (one key head) then ``sparse_topk_select(force_end_blocks=1)``; the
      plan, which reads the lengths on the host, is built once, as vLLM builds it once per step. Its block scores
      match ours, but it forces each request's last block where MSA forces each token's own block, and it returns no
      LSE.
    - top_k: ``sparse_topk_select`` on the scores of ``_own_block_scores``.

    It has no context-parallel key sharing: attention gives each segment its own copy of its key range
    (``_own_key_ranges``), and the indexer, whose plan takes one length per request for queries and keys alike, runs
    only on cases with ``cu_seqlens_q == cu_seqlens_k``.
    """
    import torch

    from fmha_sm100 import fmha_sm100, fmha_sm100_plan, sparse_topk_select

    if op == "top_k":
        max_score = _own_block_scores(inp)
        return lambda: sparse_topk_select(max_score, 16)
    if op == "attention":
        inp = _own_key_ranges(inp)
    elif not torch.equal(inp["cu_seqlens_q"], inp["cu_seqlens_k"]) or _own_key_ranges(inp) is not inp:
        raise ValueError("vllm: the indexer needs cu_seqlens_q == cu_seqlens_k")
    cu_q, cu_k = inp["cu_seqlens_q"], inp["cu_seqlens_k"]
    lengths = (cu_k[1:] - cu_k[:-1]).cpu()
    max_q, max_k = inp["max_seqlen_q"], inp["max_seqlen_k"]
    if op == "indexer":
        qi, ki = inp["qi"], inp["ki"]
        plan = fmha_sm100_plan(lengths, lengths, qi.shape[1], num_kv_heads=1, causal=True, output_maxscore=True)
        pages = -(-max_k // 128)

        def indexer():
            _, max_score = fmha_sm100(qi, ki, ki, plan, sm_scale=inp["softmax_scale"], output_o=False, output_maxscore=True)
            return sparse_topk_select(max_score, 16, num_valid_pages=pages, force_end_blocks=1)

        return indexer
    from fmha_sm100.sparse import build_k2q_csr, sparse_atten_func

    q, k, v = inp["q"], inp["k"], inp["v"]
    q2k = _ascending_ids(inp["block_ids"])
    rows = int((-(-lengths // 128)).sum())

    def attention():
        row_ptr, q_indices, schedule = build_k2q_csr(
            q2k,
            cu_q,
            cu_k,
            128,
            total_k=k.shape[0],
            max_seqlen_k=max_k,
            max_seqlen_q=max_q,
            total_rows=rows,
            qhead_per_kv=q.shape[1] // k.shape[1],
            return_schedule=True,
        )
        return sparse_atten_func(
            q,
            k,
            v,
            row_ptr,
            q_indices,
            topK=16,
            blk_kv=128,
            causal=True,
            softmax_scale=inp["softmax_scale"],
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=max_q,
            max_seqlen_k=max_k,
            schedule=schedule,
        )

    return attention


def _graphed(fn, calls):
    """``fn`` called ``calls`` times per replay of one CUDA graph: device time without the host's launch cost."""
    import torch

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        fn()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(calls):
            fn()
    return graph.replay


def child(args):
    import torch

    sys.path.insert(0, str(REPO / "test" / "python"))
    if args.frontend_source:
        sys.path.insert(0, str(Path(args.frontend_source) / "python"))
    case = json.loads(args.case_json)
    fingerprint, fn = _build(args.op, args.impl, case, tuple(args.heads), args.seed)
    start = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    first_call_s = time.perf_counter() - start
    calls = max(args.graph, 1)
    if args.graph:
        fn = _graphed(fn, args.graph)
    for _ in range(args.warmup):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(args.iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(args.iters)]
    for s, e in zip(starts, ends):
        s.record()
        fn()
        e.record()
    torch.cuda.synchronize()
    samples = [s.elapsed_time(e) / calls for s, e in zip(starts, ends)]
    result = {"fingerprint": fingerprint, "median_ms": statistics.median(samples), "samples_ms": samples, "first_call_s": first_call_s}
    if args.impl == "cudnn":
        import cudnn

        result["cudnn_file"] = cudnn.__file__
        # An editable install pins its checkout ahead of sys.path, so the requested one may not be the one imported.
        if args.frontend_source and not Path(cudnn.__file__).resolve().is_relative_to(Path(args.frontend_source).resolve()):
            raise SystemExit(f"--frontend-source {args.frontend_source} is not the imported cudnn ({cudnn.__file__})")
    print("@@" + json.dumps(result), flush=True)


# --------------------------------------------------------------------------------------------------------------------
# Parent: alternating pairs
# --------------------------------------------------------------------------------------------------------------------


def _environment():
    import torch

    query = "name,driver_version,clocks.sm,clocks.mem,clocks.max.sm,clocks.max.mem"
    smi = subprocess.run(
        ["nvidia-smi", "-i", str(torch.cuda.current_device()), f"--query-gpu={query}", "--format=csv,noheader"], capture_output=True, text=True
    )
    versions = {}
    from importlib.metadata import PackageNotFoundError, version

    for dist in ("torch", "nvidia-cutlass-dsl", "nvidia-cudnn-frontend", "minimax-msa"):
        try:
            versions[dist] = version(dist)
        except PackageNotFoundError:
            versions[dist] = None
    return {"nvidia_smi": smi.stdout.strip(), "versions": versions, "python": sys.executable}


def _run_child(args, op, impl, case):
    command = [args.python.get(impl, sys.executable), __file__, "--child", "--op", op, "--impl", impl, "--case-json", json.dumps(case)]
    command += ["--seed", str(args.seed), "--iters", str(args.iters), "--warmup", str(args.warmup), "--heads", *map(str, args.heads)]
    command += ["--graph", str(args.graph)]
    if args.frontend_source:
        command += ["--frontend-source", args.frontend_source]
    run = subprocess.run(command, capture_output=True, text=True, timeout=args.timeout)
    line = next((ln for ln in run.stdout.splitlines() if ln.startswith("@@")), None)
    if run.returncode != 0 or line is None:
        return {"error": (run.stderr or run.stdout).strip().splitlines()[-1:] or ["no output"]}
    return json.loads(line[2:])


def _cv(values):
    return statistics.pstdev(values) / statistics.mean(values) if len(values) > 1 else 0.0


def parent(args):
    cases = builtin_cases()
    if args.layouts:
        cases.update({entry["name"]: {k: v for k, v in entry.items() if k != "name"} for entry in json.loads(Path(args.layouts).read_text())})
    selected = args.cases.split(",") if args.cases else list(cases)
    unknown = [name for name in selected if name not in cases]
    if unknown:
        raise SystemExit(f"unknown cases: {unknown}; available: {sorted(cases)}")
    baseline, candidate = args.baseline, args.candidate
    report = {
        "op": args.op,
        "baseline": baseline,
        "candidate": candidate,
        "environment": _environment(),
        "max_cv": args.max_cv,
        "graph": args.graph,
        "cases": {},
    }
    failed = False
    for name in selected:
        # Legs are keyed by role, so a baseline can be timed against itself (an A/A run) to read the noise floor.
        roles = {"baseline": baseline, "candidate": candidate}
        legs = {role: [] for role in roles}
        errors, fingerprints = [], set()
        for pair in range(args.pairs):
            order = ("baseline", "candidate") if pair % 2 == 0 else ("candidate", "baseline")
            for role in order:
                result = _run_child(args, args.op, roles[role], cases[name])
                if "error" in result:
                    errors.append(f"{role} {roles[role]}: {result['error']}")
                    continue
                legs[role].append(result)
                fingerprints.add(result["fingerprint"])
            if errors:
                break
        entry = {"case": cases[name]}
        if errors:
            entry["error"] = errors
            failed = True
        elif len(fingerprints) != 1:
            entry["error"] = [f"input fingerprints differ: {sorted(fingerprints)}"]
            failed = True
        else:
            ms = {role: [r["median_ms"] for r in legs[role]] for role in roles}
            cvs = {role: _cv(ms[role]) for role in roles}
            entry.update(
                {
                    "median_ms": {role: statistics.median(ms[role]) for role in roles},
                    "speedup": statistics.median(b / c for b, c in zip(ms["baseline"], ms["candidate"])),
                    "between_run_cv": cvs,
                    "reportable": max(cvs.values()) <= args.max_cv,
                    "runs": legs,
                }
            )
        report["cases"][name] = entry
        print(_format(name, entry, roles), flush=True)
    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=1))
    return 1 if failed else 0


def _format(name, entry, roles):
    if "error" in entry:
        return f"{name:28s} ERROR {entry['error']}"
    ms, cv = entry["median_ms"], entry["between_run_cv"]
    verdict = f"x{entry['speedup']:.3f}" if entry["reportable"] else "unmeasurable"
    legs = "  ".join(f"{role} {roles[role]} {ms[role]:8.3f} ms (cv {cv[role]:.3f})" for role in roles)
    return f"{name:28s} {legs}  {verdict}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--op", choices=OPS, default="attention")
    parser.add_argument("--baseline", choices=IMPLEMENTATIONS, default="msa_v1")
    parser.add_argument("--candidate", choices=IMPLEMENTATIONS, default="cudnn")
    parser.add_argument("--cases", default=None, help="comma-separated case names (default: all)")
    parser.add_argument("--layouts", default=None, help='JSON list of extra cases: [{"name": ..., "docs" | "cp_docs": ..., "pattern": ...}]')
    parser.add_argument("--heads", type=int, nargs=3, default=(64, 4, 4), metavar=("HQ", "HKV", "HIDX"))
    parser.add_argument("--pairs", type=int, default=7)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--max-cv", type=float, default=0.05)
    parser.add_argument("--graph", type=int, default=0, metavar="N", help="time replays of N calls captured in one CUDA graph")
    parser.add_argument(
        "--python",
        action="append",
        default=[],
        metavar="IMPL=PATH",
        help="run IMPL's children with another interpreter, e.g. an environment with that implementation installed",
    )
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--frontend-source", default=None, help="checkout whose python/ is imported ahead of an installed cudnn")
    parser.add_argument("--output", default=None)
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--impl", choices=IMPLEMENTATIONS, help=argparse.SUPPRESS)
    parser.add_argument("--case-json", help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        args.python = dict(entry.split("=", 1) for entry in args.python)
    except ValueError:
        parser.error("--python takes IMPL=PATH")
    if args.child:
        child(args)
        return 0
    os.environ.setdefault("FMHA_SM100_ALLOW_JIT", "1")  # lets msa_v1 compile kernels missing from its AOT set
    return parent(args)


if __name__ == "__main__":
    sys.exit(main())
