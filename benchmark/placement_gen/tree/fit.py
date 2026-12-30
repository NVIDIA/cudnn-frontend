# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fit, gate, score and emit verdict-only placement trees from a tree study (run.py output).

Per pool (a class key with the dtype merged: bf16 and f16 run the same kernels): label = FROST's first plan beats the
backend's first plan (t_frost < t_be0), weight = |log(t_frost / t_be0)|. Tree: sklearn DecisionTreeClassifier,
max_leaf_nodes LEAVES, min_samples_leaf 3, random_state 0, rows in canonical order, on every placement_table.FEATURES
scalar but ``kvw`` (window-only) of the declared facts. A pool that agrees everywhere gets a constant verdict.
Cells where two legs disagree on O by more than 5% of max |O| are dropped (not a timing of the same function).

Gate: a refit on identical input gives the identical tree, and a refit on shuffled rows with seed 1 agrees with it on
>= 99% of the holdout. Score (holdout, the --arm backend too): per cell, the verdict's leg time (develop's own timing
when the verdict matches develop's) over the per-cell best; pass = non-inferiority against develop: geomean within 1%,
net time >= 0, worst <= max(develop's worst on the same cells, 1.5). Changed cells are reported, not gated.
--emit prints the TABLE entries for both dtypes of every pool, and refuses unless the gate and the bar pass.
--envelope gives graphs outside THD Q at groups 3-16 no verdict (leaf None): the hand rules keep them.
--score RULES scores frozen rules (a rules.json this tool wrote) on --holdout / --arm without fitting.
Each record's class is recomputed from its cell's facts and must equal the key it was recorded under. A record whose
legs report non-finite or non-positive times, or no O comparison, is refused; so is a pool with no train or no holdout
cells, and an --arm that yields no cells or reaches a pool without a tree.
Usage: fit.py <part cc> <out dir> --train <jsonl...> --holdout <jsonl...> [--arm <jsonl...>] [--skip-phase mtp] [--envelope] [--emit STUDY]
       fit.py <part cc> <out dir> --score RULES --holdout <jsonl...> [--arm <jsonl...>] [--skip-phase mtp]
"""

import argparse
import ast
import collections
import hashlib
import json
import math
import os
import random
import sys

import numpy as np
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cells as C  # noqa: E402
from cudnn.sdpa import placement_table as pt  # noqa: E402

LEAVES = 16
ROW = "sdpa_fwd_prefill_sm100"
SMS = {(10, 0): 148, (10, 3): 152}
NAMES = sorted(k for k in pt.FEATURES if k != "kvw")


def pool_key(key):
    """The class key with the dtype merged, as the repr rules.json keys pools by."""
    return repr(tuple(key[:2]) + ("*",) + tuple(key[3:]))


def load(paths, cc):
    rows = []
    for p in paths:
        for line in open(p):
            r = json.loads(line)
            ms = r.get("ms") or {}
            if not {"frost", "be0", "auto"} <= set(ms):
                continue
            omax, odiff = r.get("omax"), r.get("odiff") or {}
            legs = {k: ms[k] for k in ("frost", "be0", "auto")}
            if not (all(math.isfinite(v) and v > 0 for v in legs.values()) and omax is not None and math.isfinite(omax) and set(legs) <= set(odiff)):
                raise SystemExit(f"{p}: record {r.get('idx')} has invalid timings or no O comparison")
            if not all(math.isfinite(odiff[k]) for k in legs):
                raise SystemExit(f"{p}: record {r.get('idx')} has a non-finite O difference on a scored leg")
            if any(odiff[k] > 0.05 * (omax or 1.0) for k in legs):
                continue  # two legs disagree on O: not a timing of the same function
            c = r["cell"]
            f = C.facts(c, cc, SMS[cc])
            key = pt.class_key(ROW, f)
            if key != ast.literal_eval(c["cls"]):
                raise SystemExit(f"{p}: record {r.get('idx')} was recorded as {c['cls']}, its facts now key {key}")
            rows.append(dict(cell=c, key=key, us={k: v * 1e3 for k, v in legs.items()}, x={n: float(pt.FEATURES[n](f)) for n in NAMES}, plan=r.get("plan", {})))
    rows.sort(key=lambda r: json.dumps(r["cell"], sort_keys=True))
    return rows


def fit(rows, seed=0, shuffle=False):
    rows = list(rows)
    if shuffle:
        random.Random(seed).shuffle(rows)
    y = np.array([r["us"]["frost"] < r["us"]["be0"] for r in rows])
    w = np.array([abs(math.log(r["us"]["frost"] / r["us"]["be0"])) + 1e-6 for r in rows])
    if y.all() or not y.any():
        return bool(y[0]) if len(y) else False
    t = DecisionTreeClassifier(max_leaf_nodes=LEAVES, min_samples_leaf=3, random_state=seed)
    t.fit(np.array([[r["x"][n] for n in NAMES] for r in rows], dtype=np.float64), y, sample_weight=w)
    tr, lead = t.tree_, list(t.classes_).index(True)

    def node(i):
        if tr.children_left[i] == -1:
            return bool(tr.value[i][0].argmax() == lead)
        return [NAMES[tr.feature[i]], round(float(tr.threshold[i]), 6), node(tr.children_left[i]), node(tr.children_right[i])]

    return simplify(node(0))


def simplify(n):
    if isinstance(n, bool):
        return n
    a, b = simplify(n[2]), simplify(n[3])
    return a if a == b and isinstance(a, bool) else [n[0], n[1], a, b]


def predict(tree, x):
    while isinstance(tree, (list, tuple)):
        tree = tree[2] if x[tree[0]] <= tree[1] else tree[3]
    return tree


def leaves(tree):
    return leaves(tree[2]) + leaves(tree[3]) if isinstance(tree, (list, tuple)) else 1


def gm(v):
    return math.exp(sum(map(math.log, v)) / len(v)) if v else float("nan")


def score(rows, trees):
    out, changed = [], []
    for r in rows:
        dev = r["us"]["auto"]
        dev_lead = "sdpa_fwd" in (r["plan"].get("auto") or "")
        lead = predict(trees[r["cls"]], r["x"])
        lead = dev_lead if lead is None else lead  # no verdict: the hand rules decide, as develop does
        t = dev if lead == dev_lead else (r["us"]["frost"] if lead else r["us"]["be0"])
        best = min(r["us"]["frost"], r["us"]["be0"], dev)
        out.append((t / best, dev / best, t, dev))
        if lead != dev_lead:
            changed.append((t / dev, t - dev))
    if not out:
        return dict(cells=0, non_inferior=True)
    reg, dreg = [o[0] for o in out], [o[1] for o in out]
    net = sum(o[3] - o[2] for o in out)
    s = dict(
        cells=len(out),
        tree_gm=gm(reg),
        tree_worst=max(reg),
        dev_gm=gm(dreg),
        dev_worst=max(dreg),
        net_us_vs_dev=net,
        changed=len(changed),
        changed_gm=gm([c[0] for c in changed]),
        changed_worst=max([c[0] for c in changed], default=float("nan")),
        changed_losers=sum(c[0] > 1 for c in changed),
    )
    s["non_inferior"] = s["tree_gm"] <= 1.01 * s["dev_gm"] and net >= 0 and s["tree_worst"] <= max(s["dev_worst"], 1.5)
    return s


def as_tuple(n):
    return (n[0], n[1], as_tuple(n[2]), as_tuple(n[3])) if isinstance(n, (list, tuple)) else n


def in_envelope(tree):
    """No verdict (the hand rules decide) outside what the study fits: padded Q (too sparse to fit) and groups outside 3-16."""
    return ["thd", 0.5, None, ["group", 2.5, None, ["group", 16.5, tree, None]]]


def emit(trees, study):
    lines = []
    for k, tree in sorted(trees.items()):
        key = ast.literal_eval(k)
        for dt in ("bf16", "f16"):
            entry = (
                f'Entry("{"always" if tree else "never"}", None, "{study}")'
                if isinstance(tree, bool)
                else f'Entry("tree", None, "{study}", tree={as_tuple(tree)!r})'
            )
            lines.append(f"    {key[:2] + (dt,) + key[3:]!r}: {entry},")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cc")
    ap.add_argument("out")
    ap.add_argument("--train", nargs="+", default=[])
    ap.add_argument("--score", metavar="RULES", help="score these frozen rules; no fit")
    ap.add_argument("--holdout", nargs="+", required=True)
    ap.add_argument("--arm", nargs="*", default=[], help="holdout cells timed on another supported backend version")
    ap.add_argument("--skip-phase", nargs="*", default=[], help="phases left to the hand rules")
    ap.add_argument("--emit", metavar="STUDY")
    ap.add_argument("--envelope", action="store_true", help="score and emit the fitted trees for THD Q at groups 3-16 only")
    a = ap.parse_args()
    cc = tuple(int(v) for v in a.cc.split("."))
    os.makedirs(a.out, exist_ok=True)

    def pooled(paths):
        rows = [r for r in load(paths, cc) if r["key"][4] not in a.skip_phase]
        for r in rows:
            r["cls"] = pool_key(r["key"])
        return rows

    train, hold, arm = pooled(a.train), pooled(a.holdout), pooled(a.arm)
    if a.arm and not arm:
        sys.exit("--arm yielded no cells")
    if a.score:
        rules = json.load(open(a.score))
        if rules["features"] != NAMES:
            sys.exit(f"{a.score}: features {rules['features']} differ from FEATURES {NAMES}")
        trees = rules["trees"]
        missing = sorted({r["cls"] for r in hold + arm} - set(trees))
        if missing:
            sys.exit(f"pools without a tree: {missing}")
        summary = dict(part=cc, rules=a.score, holdout=score(hold, trees))
        if arm:
            summary["arm"] = score(arm, trees)
        summary["pass"] = summary["holdout"]["non_inferior"] and summary.get("arm", {}).get("non_inferior", True)
        json.dump(summary, open(os.path.join(a.out, "score.json"), "w"), indent=1, default=str)
        print(json.dumps(summary, indent=1, default=str))
        return
    by = collections.defaultdict(lambda: ([], []))
    for i, rows in enumerate((train, hold)):
        for r in rows:
            by[r["cls"]][i].append(r)
    empty = sorted(k for k, (tr, ho) in by.items() if not tr or not ho)
    if empty:
        sys.exit(f"pools with no train or no holdout cells: {empty}")
    trees, trees_b, report = {}, {}, {}
    scope = in_envelope if a.envelope else (lambda t: t)
    for k in sorted(by):
        tr, ho = by[k]
        t, t2, tb = (scope(x) for x in (fit(tr), fit(tr), fit(tr, 1, shuffle=True)))
        trees[k], trees_b[k] = t, tb
        report[k] = dict(
            train=len(tr),
            holdout=len(ho),
            leaves=leaves(t),
            identical_refit=t == t2,
            shuffled_seed1_agreement=sum(predict(t, r["x"]) == predict(tb, r["x"]) for r in ho) / max(1, len(ho)),
        )
    summary = dict(
        part=cc,
        pools=report,
        gate=all(v["identical_refit"] and v["shuffled_seed1_agreement"] >= 0.99 for v in report.values()),
        train=score(train, trees),
        holdout=score(hold, trees),
        holdout_seed1=score(hold, trees_b),
    )
    if arm:
        missing = sorted({r["cls"] for r in arm} - set(trees))
        if missing:
            sys.exit(f"--arm reaches pools without a tree: {missing}")
        summary["arm"] = score(arm, trees)
    summary["pass"] = summary["gate"] and summary["holdout"]["non_inferior"] and summary.get("arm", {}).get("non_inferior", True)
    blob = json.dumps(dict(features=NAMES, trees=trees), sort_keys=True, indent=1)
    open(os.path.join(a.out, "rules.json"), "w").write(blob)
    summary["rules_sha256"] = hashlib.sha256(blob.encode()).hexdigest()[:16]
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in summary.items() if k != "pools"}, indent=1, default=str))
    for k, v in report.items():
        print(v, k)
    if a.emit:
        if not summary["pass"]:
            sys.exit("not emitted: the gate or the non-inferiority bar failed")
        print(emit(trees, a.emit))


if __name__ == "__main__":
    main()
