# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""KDA head exchange on SM90 and SM100, plus SM100 boundary scheduling and calibration."""

import argparse
from itertools import accumulate
import json
import math
import os
from pathlib import Path
from random import Random

import torch
import torch.distributed as dist

from cudnn.linear_attention.kimi_cp import _prepare_kda_cp
from cudnn.ops import kda_cp_backward, kda_cp_forward, prepare_kda_cp

CASES = ("five", "long_major8", "equal16", "head32", "mid48", "tail64", "mixed96", "three128", "short256", "short500")
CONTROL = "single"


def divide(length, count):
    return [length * (i + 1) // count - length * i // count for i in range(count)]


def offsets(case, n):
    """Generate a four-quarter global layout independent of the CP group size."""
    if case == CONTROL:
        return [0, 4 * n]
    if case == "five":
        return [0, min(53, n // 8), n // 2 + 7, n + min(73, n // 8), 3 * n + min(17, n // 8), 4 * n]
    if case == "long_major8":
        return list(accumulate([0, *divide(4 * n - 2 * (n // 64), 6), n // 64, n // 64]))
    if case == "three128":
        # A long document from the first to the third quarter.
        return list(accumulate([0, *divide(3 * n // 4, 32), 3 * n // 2, *divide(4 * n - 3 * n // 4 - 3 * n // 2, 95)]))
    count = int("".join(x for x in case if x.isdigit()))
    if case in ("mixed96", "short256"):
        # Fixed permutation interleaves the long minority among short documents.
        weights = [(48 if i % 12 == 0 else 1 + i % 3) if case == "mixed96" else (16 if i % 32 == 0 else 1 + i % 2) for i in range(count)]
        Random(2026 + count).shuffle(weights)
        total = sum(weights)
        return [0, *[4 * n * x // total for x in accumulate(weights)]]
    bounds = [0, *accumulate(divide(4 * n, count))]
    if case in ("head32", "mid48", "tail64"):
        width = 4 * n // count
        shift = {"head32": max(1, width // 16), "mid48": width // 2, "tail64": width - max(1, width // 16)}[case]
        bounds[1:-1] = [b - shift for b in bounds[1:-1]]
    elif case == "short500":
        # 125 short documents per quarter.
        lengths = [1 + (i % 3) for i in range(125)]
        bounds = [0, *[r * n + n * s // sum(lengths) for r in range(4) for s in accumulate(lengths)]]
    return bounds


def make_inputs(n, heads, rank, stress=False, *, gate_logits=False, normalize_qk=True):
    torch.manual_seed(918 + rank)

    def rand(normalize=False):
        out = torch.empty(n, heads, 128, device="cuda", dtype=torch.bfloat16)
        for block in out.split(1024):
            x = torch.randn(block.shape, device="cuda")
            block.copy_(torch.nn.functional.normalize(x, dim=-1) if normalize else x.mul_(0.25))
        return out

    q, k, v = rand(normalize_qk), rand(normalize_qk), rand()
    g = torch.empty_like(q, dtype=torch.float32)
    if gate_logits:
        g.uniform_(-7, -5)
    else:
        g.uniform_(0.98, 1).log_()
    beta = torch.rand(n, heads, device="cuda")
    if stress:
        g[:, 0].mul_(0.001)
        beta[:, 0].mul_(0.001)
    return (q, k, v, g, beta), rand()


def make_plan(bounds, mode, heads=64):
    if mode == "separate":
        plan = make_plan(bounds, "auto")
        slab = bounds[-1] // dist.get_world_size()
        crosses = any((stop - 1) // slab != start // slab for start, stop in zip(bounds, bounds[1:]))
        boundary = plan.boundary_for_heads(heads)
        if not (boundary and boundary.batched and crosses):
            plan.close()
            raise ValueError("--compare-p2p requires an automatic batched neighbor route with a crossing edge")
        boundary.batched = False
        return plan
    cu = torch.tensor(bounds, dtype=torch.int64, device="cpu")
    if mode == "develop":
        plan = _prepare_kda_cp(cu, dist.group.WORLD, strategy="baseline")
        # Example 22 calls local KDA once per slab, even on fragmented ranks.
        plan.strategy = "develop"
        plan.rank_blocks = None
        plan.offset_tensors = (plan.cu,)
        return plan
    if mode == "head_exchange":
        plan = prepare_kda_cp(cu, dist.group.WORLD, head_exchange=True)
        if plan.strategy_for_heads(heads) != mode:
            plan.close()
            raise ValueError("--compare-head-exchange requires a compact crossing plan and at least one output head per rank")
        return plan
    if mode == "auto":
        return prepare_kda_cp(cu, dist.group.WORLD)
    options = {"baseline": {"strategy": "baseline"}, "pieces": {"pieces_per_rank": 2}, "boundary": {"strategy": "doc_boundary", "pieces_per_rank": 1}}[mode]
    return _prepare_kda_cp(cu, dist.group.WORLD, **options)


def tuning_options(bounds, size):
    """Enumerate explicit recipes. Skip cuts producing identical runs on every rank."""
    from cudnn.linear_attention._kimi_cp_boundary import document_runs
    from cudnn.linear_attention.kimi_cp import Layout

    layouts = [Layout.from_bounds(bounds, size, rank) for rank in range(size)]
    options = {f"p{n}": {"pieces_per_rank": n} for n in (1, 2, 4, 8)}
    seen = set()
    for fraction in (None, 0.5, 0.375, 0.625, 0.25, 0.75):
        runs = tuple(tuple(document_runs(layout, fraction)) for layout in layouts)
        if runs not in seen:
            seen.add(runs)
            key = "boundary" if fraction is None else f"split{fraction}"
            options[key] = {"strategy": "doc_boundary", "boundary_split": fraction, "pieces_per_rank": 1}
    # Only an interior slab with at least two 1K-token pieces can use this recipe.
    if bounds[-1] // size >= 2048 and any(layout.preceding and layout.following and len(layout.offsets) == 2 for layout in layouts):
        options["boundary_middle"] = {"strategy": "doc_boundary", "pieces_per_rank": None}
    return options


def validate_timings(records):
    for rank, rows in enumerate(records):
        for row in rows:
            for step, duration in enumerate(row["ms"]):
                if not math.isfinite(duration) or duration <= 0:
                    raise ValueError(f"rank {rank}, {row['mode']}, round {row['repeat']}, step {step}: expected finite positive duration, got {duration}")


def evaluate_routes(records, options):
    """Choose on round zero. Score against per-metric minima on disjoint rounds."""
    validate_timings(records)
    rounds = {}
    peaks = dict.fromkeys(options, 0.0)
    for rows in zip(*records, strict=True):
        key = rows[0]["mode"]
        samples = rounds.setdefault(rows[0]["repeat"], {})
        samples[key] = list(map(max, zip(*(row["ms"] for row in rows), strict=True)))
        peaks[key] = max(peaks[key], *(row["peak_GiB"] for row in rows))

    def score(times):
        points = torch.tensor([0.50, 0.95], dtype=torch.float64, device="cpu")
        latency = {k: torch.tensor(v, dtype=torch.float64, device="cpu").quantile(points).tolist() for k, v in times.items()}
        best = list(map(min, zip(*latency.values())))
        gaps = {k: [100 * (t / b - 1) for t, b in zip(v, best)] for k, v in latency.items()}
        return latency, gaps

    _, calibration = score(rounds.pop(0))
    selected = min(options, key=lambda key: max(calibration[key]))
    latency, gaps = score({key: [t for samples in rounds.values() for t in samples[key]] for key in options})
    round_gaps = [score(samples)[1][selected] for samples in rounds.values()]
    worst = list(map(max, zip(*round_gaps)))
    return dict(
        selected=selected,
        options=options[selected],
        validation_ms=latency,
        gap_pct=gaps[selected],
        worst_round_gap_pct=worst,
        within_3pct=max(worst + gaps[selected]) <= 3,
        peak_GiB=peaks,
        peak_GiB_scope="Maximum PyTorch allocation across ranks and all rounds, with all candidate plans and shared inputs resident.",
    )


def develop_reference(xs, dy, plan, **gate):
    """Distributed translation of develop sample 22, using one KDA call per slab."""
    from cudnn.linear_attention import ops
    from cudnn.linear_attention.ops.kda import _use_cp_graphs

    def gather(row, peers):
        wire = row.new_empty((len(plan.ranks), *row.shape[1:]))
        dist.all_gather_into_tensor(wire, row.contiguous(), group=plan.group)
        plan.sent_bytes += wire.nbytes - row.nbytes
        plan.received_bytes += wire.nbytes - row.nbytes
        return wire[peers.start : peers.stop]

    q, k, v, g, beta = xs
    cu = plan.cu
    scale = k.shape[-1] ** -0.5
    with torch.no_grad(), _use_cp_graphs(plan.graphs):
        h, m = ops.kimi_delta_attention_summary(k, v, g, beta, cu[-2:], **gate)
        h, m = (gather(row, plan.layout.preceding) for row in (h, m))
        output, _, checkpoints, seed = ops.kimi_delta_attention(
            *xs, cu, scale, preceding_state_update=h, preceding_transition=m, checkpoint_every_n_tokens=16, **gate
        )
        grad, trans, context = ops.kimi_delta_attention_summary_bwd(
            q, k, g, beta, dy, cu[:2], scale=scale, output_transition=True, output_context=True, checkpoint_every_n_tokens=16, **gate
        )
        grad, trans = (gather(row, plan.layout.following) for row in (grad, trans))
        gradients = torch.ops.cudnn.kimi_delta_attention_bwd(
            dy,
            *xs,
            cu,
            scale,
            composed_initial_state=seed if seed.numel() else None,
            following_state_grad=grad,
            following_transition=trans,
            state_checkpoints=checkpoints if checkpoints.numel() else None,
            checkpoint_every_n_tokens=16,
            context=context,
            **gate,
        )
    return (output, *gradients[:5])


def step(xs, dy, plan, *, safe_gate=False, a_log=None, dt_bias=None, use_qk_l2norm=False):
    if plan.strategy == "develop":
        develop_reference(xs, dy, plan, safe_gate=safe_gate, a_log=a_log, dt_bias=dt_bias)
        return 0
    _, s = kda_cp_forward(*xs, plan=plan, safe_gate=safe_gate, a_log=a_log, dt_bias=dt_bias, use_qk_l2norm=use_qk_l2norm)
    kda_cp_backward(dy, s)
    saved_bytes = 0 if s.piece_transitions is None else s.piece_transitions.nbytes
    if plan.compact_pieces is not None:
        for frame in s.frames.values():
            if len(frame) == 3 and frame[2] is not None:
                saved_bytes += frame[2].nbytes
            elif len(frame) == 1 and frame[0] is not None:
                saved_bytes += frame[0].nbytes
    return saved_bytes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    layout = p.add_mutually_exclusive_group(required=True)
    layout.add_argument("--case", choices=(*CASES, CONTROL))
    layout.add_argument("--offsets", type=Path, help="JSON array of global document offsets, ending at --tokens")
    p.add_argument("--tokens", type=int, default=1048576)
    p.add_argument("--heads", type=int, default=64)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument(
        "--gate",
        choices=("log", "matched-log", "safe", "safe-learned"),
        default="log",
        help="Historical log decay, preactivated matching logits, native safe gate, or native safe gate with replicated FP32 parameters",
    )
    p.add_argument("--use-qk-l2norm", action="store_true", help="Include Q/K normalization and its gradients in the head exchange comparison")
    comparison = p.add_mutually_exclusive_group()
    comparison.add_argument("--compare-head-exchange", action="store_true", help="Compare compact AllGather with head-sharded state exchange")
    comparison.add_argument("--compare-p2p", action="store_true", help="Compare separate and batched sends and receives with identical automatic routing")
    comparison.add_argument("--compare-middle", action="store_true", help="Compare head-aware auto and interior splitting with the original CP routes")
    comparison.add_argument("--reference", action="store_true", help="Time the develop rank-summary reference and the public automatic plan independently")
    comparison.add_argument("--auto", action="store_true", help="Compare the automatic plan with the fixed two-piece plan")
    comparison.add_argument("--tune", action="store_true", help="Select explicit prepare options on one extra round, then validate against every candidate")
    comparison.add_argument("--profile", action="store_true", help="Profile only the fixed document-boundary route")
    comparison.add_argument("--local-control", action="store_true", help="Time ordinary local packed KDA on a boundary-aligned layout")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    size = int(os.environ.get("WORLD_SIZE", "0"))
    if a.use_qk_l2norm and not a.compare_head_exchange:
        p.error("--use-qk-l2norm requires --compare-head-exchange")
    if a.compare_head_exchange:
        if size not in (4, 8, 16, 32, 64):
            p.error("launch head exchange with 4, 8, 16, 32 or 64 ranks using torchrun")
        if a.heads < size:
            p.error("--compare-head-exchange requires at least one output head per rank")
    elif size not in (4, 8):
        p.error("launch with four or eight ranks using torchrun")
    if min(a.steps, a.repeats, a.heads, a.tokens) < 1 or a.tokens % size:
        p.error("dimensions and repeat counts must be positive with global tokens divisible by the CP size")
    bounds = offsets(a.case, a.tokens // 4) if a.offsets is None else json.loads(a.offsets.read_text())
    if not isinstance(bounds, list) or len(bounds) < 2 or bounds[0] != 0 or any(type(x) is not int for x in bounds):
        p.error("expected integer offsets starting at zero")
    if any(hi <= lo for lo, hi in zip(bounds, bounds[1:])) or bounds[-1] != a.tokens:
        p.error("token count is too small or incompatible with this case's document layout")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))
    try:
        xs, dy = make_inputs(a.tokens // size, a.heads, dist.get_rank(), gate_logits=a.gate != "log", normalize_qk=not a.use_qk_l2norm)
        if a.gate == "matched-log":
            xs[3].sigmoid_().mul_(-5.0)
        benchmark(a, bounds, xs, dy)
    finally:
        dist.destroy_process_group()


def benchmark(a, bounds, xs, dy):
    gate = dict(safe_gate=a.gate in ("safe", "safe-learned"))
    if a.gate == "safe-learned":
        # Zero-valued learned parameters preserve the default decay but require
        # both rank-local gradients. The training reducer belongs to the caller.
        gate.update(a_log=xs[3].new_zeros(a.heads), dt_bias=xs[3].new_zeros(a.heads, xs[3].shape[-1]))
    size, rank = dist.get_world_size(), dist.get_rank()
    n = a.tokens // size
    baseline = "develop" if a.reference else ("separate" if a.compare_p2p else "pieces")
    candidate = "auto" if a.reference or a.auto or a.compare_p2p else "boundary"
    if a.compare_head_exchange:
        baseline, candidate = "auto", "head_exchange"
        gate["use_qk_l2norm"] = a.use_qk_l2norm
    options = {}
    if a.compare_middle or a.tune:
        slab = bounds[-1] // size
        spans_middle = any((stop - 1) // slab - start // slab > 1 for start, stop in zip(bounds, bounds[1:]))
        old_auto_gathers = spans_middle or any(
            2 * max(slab - start % slab, (stop - 1) % slab + 1) > slab for start, stop in zip(bounds, bounds[1:]) if start // slab != (stop - 1) // slab
        )
        options = (
            {
                "baseline": {"strategy": "baseline"},
                "pieces": {"pieces_per_rank": 2},
                "boundary": {"strategy": "doc_boundary", "pieces_per_rank": 1},
                "auto": {"pieces_per_rank": 2} if old_auto_gathers else {"strategy": "doc_boundary", "pieces_per_rank": 1},
                "boundary_middle": {"strategy": "doc_boundary"},
                "auto_middle": {},
            }
            if a.compare_middle
            else tuning_options(bounds, size)
        )
        cu = torch.tensor(bounds, dtype=torch.int64, device="cpu")
        plans = {k: _prepare_kda_cp(cu, dist.group.WORLD, **opt) if opt else prepare_kda_cp(cu, dist.group.WORLD) for k, opt in options.items()}
    else:
        plans = {mode: make_plan(bounds, mode, a.heads) for mode in (baseline, candidate)}
    aliases = {}
    if a.compare_middle:
        # Benchmark identical distributed schedules once per layout.
        seen = {}
        for name, plan in plans.items():
            boundary = plan.boundary_for_heads(a.heads)
            middle = boundary.middle_run(a.heads) if boundary else None
            runs = tuple((r.role, r.tokens.start, r.tokens.stop) for r in boundary.execution_runs(a.heads)) if boundary else ()
            # Adaptive pieces may cut inside a different document.
            ex = plan.piece_exchange
            cuts = tuple(ex.cu.tolist()) if boundary is None and ex is not None else ()
            compact_tag = type(plan.compact_pieces).__name__ if plan.compact_pieces is not None else ""
            local = (plan.strategy_for_heads(a.heads), compact_tag, middle.cu.numel() - 1 if middle else 0, runs, cuts)
            keys = [None] * size
            dist.all_gather_object(keys, local)
            aliases[name] = seen.setdefault(tuple(keys), name)
    rows = []
    local_step = None
    if a.local_control:
        from cudnn.linear_attention import ops

        if any(t not in bounds for t in range(n, a.tokens, n)):
            raise ValueError("local control requires aligned rank boundaries")
        cu = plans["boundary"].cu

        def local_step():
            out, _, checkpoints = ops.kimi_delta_attention(*xs, cu, checkpoint_every_n_tokens=16, **gate)
            torch.ops.cudnn.kimi_delta_attention_bwd(dy, *xs, cu, 128**-0.5, state_checkpoints=checkpoints, checkpoint_every_n_tokens=16, **gate)

    modes = tuple(dict.fromkeys(aliases.values())) if aliases else tuple(plans)
    if a.local_control:
        modes = ("local", "boundary")
    for rep in range(a.repeats + int(a.tune)):
        for key in reversed(modes) if rep % 2 else modes:
            if a.profile and key != candidate:
                continue
            plan = plans["boundary" if key == "local" else key]
            for _ in range(3):
                if key == "local":
                    if local_step is None:
                        raise RuntimeError("local_step requested without local_control")
                    local_step()
                else:
                    step(xs, dy, plan, **gate)
            torch.cuda.synchronize()
            dist.barrier()
            torch.cuda.reset_peak_memory_stats()
            times = []
            sent, recv = plan.sent_bytes, plan.received_bytes
            boundary = plan.boundary_for_heads(a.heads)
            edge = boundary or plan.compact_pieces
            f = edge.forward_summary_tokens if edge else 0
            b = edge.backward_summary_tokens if edge else 0
            for i in range(a.steps):
                dist.barrier()
                if a.profile:
                    torch.cuda.cudart().cudaProfilerStart()
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                with torch.cuda.nvtx.range(key):
                    if key == "local":
                        if local_step is None:
                            raise RuntimeError("local_step requested without local_control")
                        local_step()
                        m = 0
                    else:
                        m = step(xs, dy, plan, **gate)
                end.record()
                end.synchronize()
                if a.profile:
                    torch.cuda.cudart().cudaProfilerStop()
                times.append(start.elapsed_time(end))
            forward_tokens = backward_tokens = n
            if edge is not None:
                forward_tokens = (edge.forward_summary_tokens - f) // a.steps
                backward_tokens = (edge.backward_summary_tokens - b) // a.steps
            elif plan.strategy in ("baseline", "develop"):
                forward_tokens, backward_tokens = n - plan.layout.offsets[-2], plan.layout.offsets[1]
            rows.append(
                dict(
                    mode=key,
                    strategy=plan.strategy_for_heads(a.heads),
                    middle_pieces=(edge.middle_run(a.heads).cu.numel() - 1 if boundary and "middle" in edge.by_role else 0),
                    repeat=rep,
                    ms=times,
                    peak_GiB=torch.cuda.max_memory_allocated() / 2**30,
                    sent=(plan.sent_bytes - sent) // a.steps,
                    received=(plan.received_bytes - recv) // a.steps,
                    transition=m,
                    forward_summary_tokens=forward_tokens,
                    backward_summary_tokens=backward_tokens,
                )
            )
    records = [None] * size
    dist.all_gather_object(records, rows)
    if not rank:
        report = dict(case=a.case, gate=a.gate, use_qk_l2norm=a.use_qk_l2norm, cp_size=size, heads=a.heads, offsets=bounds, ranks=records)
        if aliases:
            report["schedules"] = aliases
        if a.tune:
            report["tuning"] = evaluate_routes(records, options)
        else:
            validate_timings(records)
        a.output.write_text(json.dumps(report, allow_nan=False) + "\n")
    for plan in plans.values():
        plan.close()


if __name__ == "__main__":
    with torch.inference_mode():
        main()
