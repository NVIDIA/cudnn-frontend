# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fit placement-table entries from a frozen study and score them on its holdout.

    python benchmark/placement_gen/gen.py <study.json> [--emit]
    python benchmark/placement_gen/gen.py <study.json> --constrained [--net] [--two-feature] [--rules-out RULES.json] [--emit]
    python benchmark/placement_gen/gen.py <study.json> --score RULES.json [--net] <holdout.jsonl ...>

A study JSON names the row, device, dtype, harness adapter, head pair and the train / holdout JSONL files written by the
study drivers (one record per (case, leg) with ``ms``, ``plan``, ``case``). Each case is turned into graph facts and
classified with ``cudnn.sdpa.placement_table.class_key`` -- the same code the runtime uses -- so a fitted class is
exactly the class a graph looks up.

Per class, every scalar in ``placement_table.FEATURES`` is fit monotonically: ``always`` (FROST never loses beyond the
margin), ``never`` (it never wins), or a threshold halfway between the last training loss and the first win past it, in
the direction that keeps more wins. The feature with the lowest training regret is kept and recorded in the entry; the
frozen holdout, run once at the frozen head, remains the independent qualification. ``--emit`` leaves out an entry that placement
without it, with the rest of the study's block installed, already answers the same way on every train cell of the study (the hand
rules, a transfer or the verify fallback), so the table holds only entries that change a verdict; on / off-tile twins are left out
together or kept together. A class whose
wins and losses interleave so that neither direction keeps a win is reported as NON-MONOTONE and gets no entry: split
the class (add a key field) rather than fitting around it.

``--constrained`` fits under the holdout criterion instead (AGENTS.md S12). It needs the measured default leg (``cudnn_auto``).
A rule's changed cells are those whose verdict differs from the default; it is feasible when they run at geomean <= 1.0 and
worst <= 1.05 against that leg. The feasible rule with the lowest training regret wins (ties: fewer changed cells, then
``cost``). With ``--two-feature``, a single-feature rule may also carry a second condition, ``ge`` on KV or query tokens
(``Entry.also``); a single-feature rule wins a tie. No feasible rule means no entry. ``--score`` scores frozen rules on a
holdout once: per class, changed cells at geomean <= 1.0 and worst <= 1.10; a twin (on / off the KV tile) passes when both
sides pass with at least one changed cell, and is printed with a second verdict that tolerates a vacuous side (no changed cell:
the side keeps its existing entry) as long as no side fails.

``--net`` replaces that bar with the net-value bar of AGENTS.md S12, for both the fit and the score. Over a rule's changed cells
(new = the engine the rule picks, old = the default leg) it passes when the geomean new / old is <= 0.97, the time saved exceeds
the time lost, and no cell is above 1.5x. The fit keeps the feasible rule that saves the most time (ties: lower training regret,
single-feature first, fewer changed cells). Both print saved, lost and net us, the worst ratio, the losing-cell count and the worst
absolute loss. Without ``--net`` the earlier bar stays, so the studies fit under it reproduce.

``--cell-bound B`` adds the near-best test's cell bound to the fit and the score: a rule is feasible (a side passes) only when every
cell's regret under it, the picked leg over the faster leg, stays within max(B, the default's regret on that cell).
"""

from __future__ import annotations

import argparse
import ast
import collections
import dataclasses
import json
import math
import sys

import cudnn
from cudnn.sdpa import placement_table as pt
from cudnn.sdpa.graph_analyzer import SdpaGraphFacts

_DTYPES = {"bf16": cudnn.data_type.BFLOAT16, "f16": cudnn.data_type.HALF}


def _bottom_right(c, causal):
    """The harness's diagonal alignment of a causal case: ``mask`` "top_left" / "bottom_right" when the row records it, else the
    harness's own rule (``attn_mask``): a context square is top-left, a chunk or a decode row bottom-right. THD split admission
    reads the alignment, so a square recorded bottom-right plans unlike the graph the harness timed."""
    if not causal:
        return False
    if c.get("mask") in ("top_left", "bottom_right"):
        return c["mask"] == "bottom_right"
    from pathlib import Path

    root = str(Path(__file__).resolve().parents[2])
    if root not in sys.path:
        sys.path.insert(0, root)
    from benchmark.attention_inference.config_types import attn_mask

    return attn_mask(c.get("phase", "context"), True, c["q"], c["kv"], c.get("window")) == "bottom_right"


def _facts_inference(c, s):
    """Inference harness: q tokens per request, dense or paged KV, head pair and mask (case fields, else the study default).
    ``mask`` "none" is a non-causal context; any other value is the harness's causal band, aligned as :func:`_bottom_right`
    says. A single-row decode carries no band unless windowed, as the harness builds it: its bottom-right band would cover the
    KV tail and admit a split the executed graph cannot take off the tile."""
    paged = c.get("layout", s.get("layout", "dense")) == "paged"
    causal = c.get("mask", "causal") != "none" and (c["q"] > 1 or c.get("window") is not None)
    return SdpaGraphFacts(
        b=c["b"],
        h_q=c["hq"],
        h_kv=c.get("hkv", 1),
        s_q=c["q"],
        s_kv=c["kv"],
        d_qk=c.get("d_qk", s.get("d_qk")),
        d_v=c.get("d_v", s.get("d_v")),
        dtype=_DTYPES[s["dtype"]],
        causal=causal,
        bottom_right=_bottom_right(c, causal),
        window_left=c.get("window"),
        has_sink=bool(c.get("sink")),
        has_paged_kv=paged,
        page_size=c.get("page", 64) if paged else 0,
        padded=paged,
        thd=bool(c.get("thd", False)),
        max_total_seq_len_q=None,
        device_cc=tuple(s["device_cc"]),
        has_bias=False,
        has_dropout=False,
        right_band_widening=False,
    )


def _facts_inference_context(c, s):
    """Inference harness, context phase over paged KV (``layout`` "paged"): THD Q / O with the harness's own per-request lengths
    and declared total (``request_lens``, ``--cudnn_total_q``), and K / V in its head-major page pool. Case fields follow the
    harness's flags (``q``, ``kv``, ``page``, ``qfill``, ``fill``, ``total_q``)."""
    from argparse import Namespace
    from pathlib import Path
    from types import SimpleNamespace

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from benchmark.attention_inference.benchmark_single_attention import request_lens

    if c.get("layout", s.get("layout")) != "paged" or c.get("phase", "context") != "context":
        raise ValueError("inference_context reads the harness's paged context phase only")
    d_qk, d_v, page = c.get("d_qk", c.get("dqk", s.get("d_qk"))), c.get("d_v", c.get("dv", s.get("d_v"))), c.get("page", 64)
    args = Namespace(batch_size=c["b"], q_tokens=c["q"], kv_len=c["kv"], phase="context", kv_min_fill=c.get("fill", 1.0), q_min_fill=c.get("qfill", 1.0))
    q_lens, _ = request_lens(args)
    causal = c.get("causal", c.get("mask", "causal") != "none")
    return SdpaGraphFacts(
        b=c["b"],
        h_q=c["hq"],
        h_kv=c["hkv"],
        s_q=c["q"],
        s_kv=c["kv"],
        d_qk=d_qk,
        d_v=d_v,
        dtype=_DTYPES[s["dtype"]],
        causal=causal,
        bottom_right=_bottom_right(c, causal),
        window_left=c.get("window"),
        has_sink=bool(c.get("sink")),
        has_paged_kv=True,
        page_size=page,
        k_t=SimpleNamespace(get_stride=lambda: (page * d_qk * c["hkv"], page * d_qk, d_qk, 1)),
        # THD O at int64 element offsets over a (B, S, H, D) buffer: the ragged origin the SM80 split combine places rows by.
        o_t=SimpleNamespace(
            get_stride=lambda: (c["q"] * c["hq"] * d_v, d_v, c["hq"] * d_v, 1),
            get_ragged_offset_multiplier=lambda: 1,
            ragged_offset=SimpleNamespace(get_data_type=lambda: cudnn.data_type.INT64),
        ),
        padded=True,
        thd=True,
        max_total_seq_len_q=int(q_lens.sum()) if c.get("total_q", "exact") == "exact" else None,
        device_cc=tuple(s["device_cc"]),
        device_sm_count=s.get("device_sm_count"),
        has_bias=False,
        has_dropout=False,
        right_band_widening=False,
    )


def _facts_inference_serving(c, s):
    """Inference harness cells of both phases in one study: a paged context cell is THD Q (:func:`_facts_inference_context`), any
    other the padded Q its phase builds (:func:`_facts_inference`). A paged class answers both Q layouts, so a study that fits it
    times both."""
    if c.get("phase") == "context" and c.get("layout", s.get("layout")) == "paged":
        return _facts_inference_context(c, s)
    return _facts_inference(c, s)


def _facts_training(c, s):
    """Training harness: s_q == s_kv == s; THD at fill < 1 declares its live total (ragged)."""
    thd = c["layout"] == "thd"
    total = c["b"] * c["s"] if c.get("fill", 1.0) >= 1.0 else int(c["b"] * c["s"] * (1 + c["fill"]) / 2)
    return SdpaGraphFacts(
        b=c["b"],
        h_q=c["hq"],
        h_kv=c["hkv"],
        s_q=c["s"],
        s_kv=c["s"],
        d_qk=c.get("d_qk", s.get("d_qk")),
        d_v=c.get("d_v", s.get("d_v")),
        dtype=_DTYPES[s["dtype"]],
        causal=c["mask"] != "no_mask",
        bottom_right=False,
        window_left=c.get("window"),
        has_sink=False,
        has_paged_kv=False,
        thd=thd,
        max_total_seq_len_q=total if thd else None,
        device_cc=tuple(s["device_cc"]),
        has_bias=False,
        has_dropout=False,
        right_band_widening=False,
        deterministic=bool(c.get("det", False)),
    )


def _facts_recorded(c, s):
    """The graph facts the study driver read from the FE graph itself (``case["facts"]``, e.g. FlashInfer's own
    declaration): nothing is reconstructed from case fields. dtype names and tuples were stored as their repr."""
    kw = {}
    for name, v in c["facts"].items():
        if isinstance(v, str) and v.startswith("data_type."):
            v = getattr(cudnn.data_type, v.split(".", 1)[1])
        elif isinstance(v, str) and v.startswith("("):
            v = ast.literal_eval(v)
        kw[name] = v
    return SdpaGraphFacts(**kw)


ADAPTERS = {
    "inference": _facts_inference,
    "inference_context": _facts_inference_context,
    "inference_serving": _facts_inference_serving,
    "training": _facts_training,
    "recorded": _facts_recorded,
}


def harness_operands(f):
    """The Q / K / V / O operands and sequence-length tensors the harnesses declare: BSHD-physical (THD token-major) Q / O,
    K / V likewise or, paged, the head-major page pool of ``paged_pool_counts`` pages (1 where no count was recorded). K / V
    carry ``kv_dtype`` when it is set (FP8-KV); O carries ``dtype_o`` except on the per-tensor FP8 backward, where O is a
    payload in Q's dtype and ``dtype_o`` names the gradients. Placement and admissibility read their geometry and dtype.
    THD Q / O carry the harnesses' ragged offsets, which the THD split plans' admission reads. Captured FP8 graphs record no
    operands, so they get these too."""
    from types import SimpleNamespace

    def tensor(dims, strides, dtype=f.dtype, ragged=False):
        t = SimpleNamespace(get_dim=lambda: dims, get_stride=lambda: strides, get_data_type=lambda: dtype)
        if ragged:  # the harnesses bind int64 offsets in elements (multiplier 1) to THD Q / O
            t.ragged_offset = SimpleNamespace(get_data_type=lambda: cudnn.data_type.INT64)
            t.get_ragged_offset_multiplier = lambda: 1
        return t

    kv_dtype = f.kv_dtype or f.dtype

    def bshd(h, s, d, dtype=f.dtype, ragged=False):
        return tensor((f.b, h, s, d), (s * h * d, d, h * d, 1), dtype, ragged)

    o_dtype = f.dtype if f.is_fp8 and f.is_backward else (f.dtype_o or f.dtype)
    kw = dict(q_t=bshd(f.h_q, f.s_q, f.d_qk, ragged=f.thd), o_t=bshd(f.h_q, f.s_q, f.d_v, o_dtype, ragged=f.thd))
    if f.has_paged_kv:
        page = f.page_size
        for name, d, pages in (("k_t", f.d_qk, f.paged_pool_counts[0]), ("v_t", f.d_v, f.paged_pool_counts[1])):
            stride = f.k_t.get_stride() if f.k_t is not None and name == "k_t" else (page * d * f.h_kv, page * d, d, 1)
            kw[name] = tensor((pages or 1, f.h_kv, page, d), tuple(stride), kv_dtype)
        kw.update(paged_k_table_t=SimpleNamespace(), paged_v_table_t=SimpleNamespace(), seq_kv_t=SimpleNamespace())
    else:
        kw.update(k_t=bshd(f.h_kv, f.s_kv, f.d_qk, kv_dtype), v_t=bshd(f.h_kv, f.s_kv, f.d_v, kv_dtype))
    if f.thd or f.padded:
        kw.update(seq_q_t=SimpleNamespace(), seq_kv_t=SimpleNamespace())
    return dataclasses.replace(f, **kw)


def study_adapter(s):
    """The study's case -> facts adapter. ``"operands": "harness"`` adds what the harness graph declares beyond the case fields: its
    operands (:func:`harness_operands`), the part's SM count and K / V in Q's dtype. Classes keyed on the row's own plan need them, since
    the plan's admission reads them."""
    adapter = ADAPTERS[s["adapter"]]
    if s.get("operands") != "harness":
        return adapter

    def to_facts(c, st):
        f = adapter(c, st)
        return harness_operands(dataclasses.replace(f, device_sm_count=st.get("device_sm_count"), kv_dtype=f.kv_dtype or f.dtype))

    return to_facts


def load(paths):
    """Cases with both the backend and the FROST leg timed. ``paths`` is one JSONL or a list; records join on (file, idx), so
    splits from separate driver runs (each counting idx from 0) never overwrite each other."""
    rows = collections.defaultdict(dict)
    for path in [paths] if isinstance(paths, str) else paths:
        with open(path) as fh:
            for line in fh:
                r = json.loads(line)
                if r.get("ms") is not None:
                    rows[(path, r["idx"])][r["leg"]] = r
    return [d for d in rows.values() if "cudnn" in d and "cudnn_oss" in d]


def fit(points, margin):
    """points: [(log2_work, frost/backend ratio)] of one class -> (direction, threshold) or ("non-monotone", None)."""
    wins = [w for w, r in points if r < 1 - margin]
    losses = [w for w, r in points if r > 1 + margin]
    if not wins:
        return "never", None
    if not losses:
        return "always", None
    top, bottom = max(losses), min(losses)
    above, below = [w for w in wins if w > top], [w for w in wins if w < bottom]
    if not above and not below:
        return "non-monotone", None
    # The threshold sits halfway (in log2 work) between the last loss and the first win past it, rounded away from the
    # loss so the emitted value never re-admits it.
    if len(above) >= len(below):
        split = "ge", math.ceil((top + min(above)) / 2 * 1000) / 1000
    else:
        split = "le", math.floor((bottom + max(below)) / 2 * 1000) / 1000

    # A threshold also gives up the wins on its far side. "always" / "never" replace it when every loss they accept is
    # marginal (within twice the neutral margin) and their worst cell, then their geomean, is lower.
    def regret(rule):
        direction, t = rule
        regs = [
            max(r, 1.0) if direction == "always" or (direction == "ge" and w >= t) or (direction == "le" and w <= t) else max(1 / r, 1.0) for w, r in points
        ]
        return max(regs), sum(map(math.log, regs))

    flat = [rule for rule in (("always", None), ("never", None)) if regret(rule)[0] <= 1 + 2 * margin]
    return min([split, *flat], key=regret)


def _ran_frost(plan):
    """FROST plan names carry the direction: sdpa_fwd* for inference / forward cells, sdpa_bwd* for backward ones."""
    return any(t in (plan or "") for t in ("sdpa_fwd", "sdpa_bwd"))


def _cells(paths, s):
    """Per class key, the cells with all three legs timed: facts, backend / FROST / measured-default ms, and whether the default
    ran FROST."""
    to_facts = study_adapter(s)
    by = collections.defaultdict(list)
    for d in load(paths):
        if "cudnn_auto" not in d:
            continue
        f = to_facts(d["cudnn"]["case"], s)
        key = pt.class_key(s["row"], f)
        if key is not None:
            x = dict(be=d["cudnn"]["ms"], fr=d["cudnn_oss"]["ms"], au=d["cudnn_auto"]["ms"], dflt=_ran_frost(d["cudnn_auto"].get("plan")), f=f)
            x.update({k: round(fn(f), 6) for k, fn in pt.FEATURES.items()})
            by[key].append(x)
    return by


def _geo(v):
    return math.exp(sum(map(math.log, v)) / len(v)) if v else 1.0


def _leads(x, rule):
    """rule: (direction, threshold, feature[, direction, threshold, feature]); the second triple must also hold."""
    if rule[0] in ("always", "never"):
        return rule[0] == "always"
    hold = lambda d, t, feat: x[feat] >= t if d == "ge" else x[feat] <= t  # noqa: E731
    return hold(*rule[:3]) and (len(rule) < 6 or hold(*rule[3:]))


def _changed(xs, rule):
    regret = _geo([(x["fr"] if _leads(x, rule) else x["be"]) / min(x["be"], x["fr"]) for x in xs])
    return regret, [(x["fr"] if _leads(x, rule) else x["be"]) / x["au"] for x in xs if _leads(x, rule) != x["dflt"]]


def _net(xs, rule):
    """The net-value report of a rule's changed cells (module docstring, ``--net``); times in us."""
    ch = [x for x in xs if _leads(x, rule) != x["dflt"]]
    delta = [((x["fr"] if _leads(x, rule) else x["be"]) - x["au"]) * 1000 for x in ch]
    ratios = [(x["fr"] if _leads(x, rule) else x["be"]) / x["au"] for x in ch]
    losses = [d for d in delta if d > 0]
    return dict(
        changed=len(ch),
        geo=_geo(ratios),
        saved=-sum(d for d in delta if d < 0),
        lost=sum(losses),
        worst=max(ratios, default=1.0),
        losing=len(losses),
        worst_abs=max(losses, default=0.0),
    )


def _net_passes(n):
    return n["changed"] > 0 and n["geo"] <= 0.97 and n["saved"] > n["lost"] and n["worst"] <= 1.5


def _net_line(n):
    return (
        f"changed {n['changed']}  geo {n['geo']:.3f}  saved {n['saved']:.1f} us  lost {n['lost']:.1f} us  net {n['saved'] - n['lost']:+.1f} us  "
        f"worst {n['worst']:.3f}  losing {n['losing']}/{n['changed']}  worst abs loss {n['worst_abs']:.1f} us"
    )


def _within_cell_bound(xs, rule, bound):
    """Every cell's regret under ``rule`` is at most max(``bound``, the default's regret): the near-best test's cell bound."""
    for x in xs:
        best = min(x["be"], x["fr"])
        regret = (x["fr"] if _leads(x, rule) else x["be"]) / best
        if regret > max(bound, (x["fr"] if x["dflt"] else x["be"]) / best) * (1 + 1e-9):
            return False
    return True


def constrained_fit(xs, two_feature=False, net=False, cell_bound=None):
    """The best feasible rule of one class under the bar ``net`` selects (module docstring), or None."""

    def cuts(feat):
        v = sorted({x[feat] for x in xs})
        return [round((a + b) / 2, 3) for a, b in zip(v, v[1:])]

    singles = [("always", None, None), ("never", None, None)]
    singles += [(d, t, feat) for feat in pt.FEATURES for t in cuts(feat) for d in ("le", "ge")]
    pairs = []
    if two_feature:
        pairs = [r + ("ge", t2, f2) for r in singles[2:] for f2 in ("kv", "q") if f2 != r[2] for t2 in cuts(f2)]
    best = None
    for i, rule in enumerate(singles + pairs):
        if cell_bound is not None and not _within_cell_bound(xs, rule, cell_bound):
            continue
        regret, ch = _changed(xs, rule)
        if net:
            n = _net(xs, rule)
            if not _net_passes(n):
                continue
            rank = (-round(n["saved"] - n["lost"], 3), round(regret, 6), i >= len(singles), len(ch))
        elif ch and (_geo(ch) > 1.0 or max(ch) > 1.05):
            continue
        else:
            rank = (round(regret, 6), i >= len(singles), len(ch), rule[2] != "cost")
        if best is None or rank < best[0]:
            best = (rank, rule)
    return None if best is None else best[1]


def _drop_restating(row, study, block, cells):
    """The keys of ``block`` (the study's {key: Entry}) to leave out. With the block installed in place of the study's entries,
    each on / off-tile twin pair is removed in turn and stays out only if every train cell (``cells``: [(facts, fitted lead)])
    keeps its verdict, so an entry another class falls back to (verify to prefill) stays."""
    from cudnn.sdpa.fwd import placement
    from cudnn.sdpa.fwd.engines import sm100_legacy_policy_spec

    if row.startswith("sdpa_bwd"):
        from cudnn.sdpa.bwd import heuristics as bwd
        from cudnn.sdpa.bwd.engines import ENGINE_SPECS

        spec = next(x for x in ENGINE_SPECS if x.name == row)
        off = lambda: sum(bool(bwd._leads(spec, f)) != lead for f, lead in cells)  # noqa: E731
    else:
        spec = sm100_legacy_policy_spec(row)
        off = lambda: sum((placement.place(spec, f) == placement.LEAD) != lead for f, lead in cells)  # noqa: E731
    saved, drop = dict(pt.TABLE), set()
    pt.TABLE.clear()
    pt.TABLE.update({k: e for k, e in saved.items() if e.study != study})
    pt.TABLE.update(block)
    try:
        for key in sorted(block, key=str):
            pair = {key, key[:-1] + (not key[-1],)}
            if pair & drop or any(k in pt.TABLE and k not in block for k in pair):
                continue
            pair &= set(block)
            for k in pair:
                del pt.TABLE[k]
            if off():
                pt.TABLE.update({k: block[k] for k in pair})
            else:
                drop |= pair
                print(*(f"  {k[3:]}  placement answers it without an entry: no entry" for k in sorted(pair, key=str)), sep="\n")
        print(f"  emitted block: {off()} of {len(cells)} train cells off their fitted verdict")
    finally:
        pt.TABLE.clear()
        pt.TABLE.update(saved)
    return drop


def _entry(key, rule, study):
    direction, t, feat = rule[:3]
    args = [repr(direction), repr(t), repr(study)]
    if feat not in (None, "cost") or len(rule) == 6:
        args.append(repr(feat or "cost"))
    if len(rule) == 6:
        args.append(repr(tuple(rule[3:])))
    return f"    {key!r}: Entry({', '.join(args)}),"


def _side_verdict(xs, rule, net=False, cell_bound=None):
    """One holdout side under a frozen rule: VACUOUS if it changes no cell, else PASS when the bar ``net`` selects holds and, with
    ``cell_bound``, every cell is within it (the same bound the fit applies)."""
    _, ch = _changed(xs, rule)
    if not ch:
        return "VACUOUS"
    passed = _net_passes(_net(xs, rule)) if net else _geo(ch) <= 1.0 and max(ch) <= 1.10
    bounded = cell_bound is None or _within_cell_bound(xs, rule, cell_bound)
    return "PASS" if passed and bounded else "FAIL"


def constrained_main(args, s):
    if args.score:
        rules = {tuple(tuple(v) if isinstance(v, list) else v for v in json.loads(k)): tuple(r) for k, r in json.load(open(args.score)).items()}
        verdicts = {}
        for key, xs in sorted(_cells(args.paths, s).items(), key=lambda kv: str(kv[0])):
            rule = rules.get(key[3:])
            if rule is None:
                continue
            _, ch = _changed(xs, rule)
            verdicts[key[3:]] = _side_verdict(xs, rule, args.net, args.cell_bound)
            if args.net:
                print(f"  {key[3:]}  n={len(xs)}  {rule}  {_net_line(_net(xs, rule))}  {verdicts[key[3:]]}")
            else:
                print(f"  {key[3:]}  n={len(xs)}  {rule}  changed {len(ch)} geo {_geo(ch):.3f} worst {max(ch, default=1.0):.3f}  {verdicts[key[3:]]}")
        twins = collections.defaultdict(list)
        for tail, v in verdicts.items():
            twins[tail[:-1]].append(v)
        for tail, v in sorted(twins.items(), key=str):
            strict = "PASS" if v == ["PASS", "PASS"] else "FAIL"
            # A vacuous side's change is untested, not refuted: it keeps its existing entry and does not block its twin.
            tolerant = "PASS" if "FAIL" not in v and "PASS" in v else "FAIL"
            print(f"  twin {tail}  {strict}  (vacuous side tolerated: {tolerant})")
        return 0
    rules = {}
    for key, xs in sorted(_cells(s["train"], s).items(), key=lambda kv: str(kv[0])):
        rule = constrained_fit(xs, args.two_feature, args.net, args.cell_bound)
        default = _geo([x["au"] / min(x["be"], x["fr"]) for x in xs])
        if rule is None:
            print(f"  {key[3:]}  n={len(xs)}  NO FEASIBLE RULE (default regret {default:.3f}): no entry")
            continue
        regret, ch = _changed(xs, rule)
        if args.net:
            print(f"  {key[3:]}  n={len(xs)}  {rule}  regret {regret:.3f} (default {default:.3f})  {_net_line(_net(xs, rule))}")
        else:
            print(
                f"  {key[3:]}  n={len(xs)}  {rule}  regret {regret:.3f} (default {default:.3f})  changed {len(ch)} geo {_geo(ch):.3f} worst {max(ch, default=1.0):.3f}"
            )
        rules[key] = rule
    if args.rules_out:
        json.dump({json.dumps(list(k[3:])): list(r) for k, r in rules.items()}, open(args.rules_out, "w"), indent=1)
    if args.emit:
        cells = _cells(s["train"], s)
        block = {k: pt.Entry(r[0], r[1], s["id"], r[2] or "cost", tuple(r[3:]) if len(r) == 6 else None) for k, r in rules.items()}
        drop = _drop_restating(s["row"], s["id"], block, [(x["f"], _leads(x, r)) for k, r in rules.items() for x in cells[k]])
        print(f"\n    # study {s['id']}")
        for key, rule in rules.items():
            if key not in drop:
                print(_entry(key, rule, s["id"]))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("study")
    ap.add_argument("paths", nargs="*", help="--score: the holdout JSONL files")
    ap.add_argument("--margin", type=float, default=0.03, help="|ratio - 1| within this is neutral")
    ap.add_argument("--emit", action="store_true", help="print the TABLE block for cudnn/sdpa/placement_table.py")
    ap.add_argument("--constrained", action="store_true", help="fit under the holdout criterion against the measured default leg")
    ap.add_argument("--two-feature", action="store_true", help="--constrained: also try a second condition on KV or query tokens")
    ap.add_argument("--net", action="store_true", help="--constrained / --score: the net-value bar (AGENTS.md S12)")
    ap.add_argument("--cell-bound", type=float, help="--constrained / --score: every cell's regret <= max(this, the default's regret)")
    ap.add_argument("--rules-out", help="--constrained: write the fitted rules (JSON) for --score")
    ap.add_argument("--score", help="score these frozen rules (JSON) on the holdout files given as paths")
    args = ap.parse_intermixed_args()  # holdout paths may follow the options
    s = json.load(open(args.study))
    if args.constrained or args.score:
        return constrained_main(args, s)
    to_facts = study_adapter(s)
    train, hold = load(s["train"]), load(s["holdout"])

    by = collections.defaultdict(list)
    for d in train:
        f = to_facts(d["cudnn"]["case"], s)
        key = pt.class_key(s["row"], f)
        if key is not None:
            by[key].append((f, d["cudnn_oss"]["ms"] / d["cudnn"]["ms"], d["cudnn"]["ms"], d["cudnn_oss"]["ms"]))

    def class_regret(pts, feat, rule):
        direction, t = rule
        out = []
        for f, _, b, fr in pts:
            lead = direction == "always" or (direction == "ge" and pt.FEATURES[feat](f) >= t) or (direction == "le" and pt.FEATURES[feat](f) <= t)
            out.append((fr if lead else b) / min(b, fr))
        return sum(map(math.log, out)) / len(out), max(out)

    # Per class, fit every feature and keep the one with the lowest training regret (geo, then max); "cost" wins ties.
    table, feature_of = {}, {}
    for k, pts in by.items():
        best = None
        for feat in pt.FEATURES:
            rule = fit([(pt.FEATURES[feat](f), r) for f, r, _, _ in pts], args.margin)
            if rule[0] == "non-monotone":
                continue
            score = class_regret(pts, feat, rule)
            if best is None or score < best[0]:
                best = (score, feat, rule)
        table[k] = best[2] if best else ("non-monotone", None)
        feature_of[k] = best[1] if best else "cost"

    def pick(case):
        """True / False for a class with an entry; None where the runtime falls back to the hand-written rules."""
        f = to_facts(case, s)
        key = pt.class_key(s["row"], f)
        direction, t = table.get(key, (None, None))
        if direction in (None, "non-monotone"):
            return None
        if direction in ("never", "always"):
            return direction == "always"
        w = pt.FEATURES[feature_of[key]](f)
        return w >= t if direction == "ge" else w <= t

    g = lambda xs: math.exp(sum(map(math.log, xs)) / len(xs))
    print(f"study {s['id']}: {len(train)} train / {len(hold)} holdout cases, {len(table)} classes")
    for k, (direction, t) in sorted(table.items(), key=lambda kv: str(kv[0])):
        n = len(by[k])
        print(f"  {k[3:]}  n={n:3d}  {direction}" + ("" if t is None else f" {t:.2f} on {feature_of[k]}"))
    # A case whose class has no entry is scored by what the runtime does there -- the hand-written fallback, i.e. the
    # measured default leg (``cudnn_auto``); without that leg it is left unscored and counted.
    for label, rows in (("train", train), ("holdout", hold)):
        for rule, chooser in (("generated", lambda d: pick(d["cudnn"]["case"])), ("measured default", None), ("backend only", lambda d: False)):
            regs, unscored = [], 0
            for d in rows:
                b, f = d["cudnn"]["ms"], d["cudnn_oss"]["ms"]
                choice = None if chooser is None else chooser(d)
                if choice is None:
                    if "cudnn_auto" not in d:
                        unscored += 1
                        continue
                    regs.append(d["cudnn_auto"]["ms"] / min(b, f))
                else:
                    regs.append((f if choice else b) / min(b, f))
            why = "no measured default leg" if chooser is None else "no entry and no measured default leg"
            extra = f"  ({unscored} unscored: {why})" if unscored else ""
            if regs:
                print(f"  {label:8s} {rule:16s} regret geo {g(regs):.3f} max {max(regs):.3f} >1.05 {sum(r > 1.05 for r in regs)}/{len(regs)}{extra}")
            elif rows:
                print(f"  {label:8s} {rule:16s} NOT SCORED: 0/{len(rows)} cases{extra}")
    bad = [k for k, (direction, _) in table.items() if direction == "non-monotone"]
    if bad:
        print("NON-MONOTONE classes (split the key; no entry emitted):", *bad, sep="\n  ")
    if args.emit:

        def rule_leads(k, f):
            direction, t = table[k]
            w = None if t is None else pt.FEATURES[feature_of[k]](f)
            return direction == "always" or (direction == "ge" and w >= t) or (direction == "le" and w <= t)

        fitted = {k: (d, t) for k, (d, t) in table.items() if d != "non-monotone"}
        block = {k: pt.Entry(d, t, s["id"], "cost" if t is None else feature_of[k]) for k, (d, t) in fitted.items()}
        drop = _drop_restating(s["row"], s["id"], block, [(f, rule_leads(k, f)) for k in fitted for f, *_ in by[k]])
        print(f"\n    # study {s['id']}")
        for k, (direction, t) in sorted(table.items(), key=lambda kv: str(kv[0])):
            if direction != "non-monotone" and k not in drop:
                feat = "" if t is None or feature_of[k] == "cost" else f", {feature_of[k]!r}"
                print(f"    {k!r}: Entry({direction!r}, {t!r}, {s['id']!r}{feat}),")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
