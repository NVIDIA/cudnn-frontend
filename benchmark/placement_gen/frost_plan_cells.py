# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build and check ``frost_plan_cells.json.gz``, the FROST-plan fixture of ``test_placement_near_best.py``.

    python benchmark/placement_gen/frost_plan_cells.py build <sources.json> --out frost_plan_cells.json.gz
    python benchmark/placement_gen/frost_plan_cells.py report [--fixture frost_plan_cells.json.gz]

``placement_cells.json.gz`` prices the default's verdict (FROST or backend) against the two recorded legs; it cannot see a FROST
default that runs a slower FROST plan than another one the dispatch offers. This fixture records, per cell, every FROST plan a study
timed on the same inputs, as ratios to the cell's fastest, so the test can price whichever of them the default runs first.

The cells come from study lattices timed with a first-K harness (each case: the first K FROST plans the heuristics propose plus pinned
candidates, CUDA-graph replay, interleaved rounds), not from the nightly. ``sources.json`` lists them:

    [{"study": str, "board": str, "backend": "9.30.0" (when records lack env.backend), "fe": "<commit the plans were timed on>",
      "cases": <path>, "records": [<glob>, ...]}, ...]

``cases`` is the harness input (``[{"id" | "cell", "facts"}]``); each record is ``{"id", "us": {signature | "backend": us},
"maxdiff": {...}}``, failed cases carry ``"err"``. A source may instead give ``"cells"``: cells already in the fixture's form (``facts``,
``plans``, ``backend``, ``fe``), e.g. pairs of FROST plans that two trees ran on the same inputs; ``build`` re-checks and re-bases them. Facts without operands get the harness's: BSHD-physical Q / O and a head-major page
pool. ``board`` names an entry of ``BOARDS``; a case whose compute capability or SM count differs from its board is skipped.

``build`` freezes against the tree it runs in: a case keeps its timed FROST plans whose output matched the backend's
(``MAX_DIFF``), needs at least two, and is dropped when the tree's first FROST plan for it was not timed. The rest record that plan's
ratio as ``base``, the regret the test ratchets from. ``report`` prints per-class regret on the tree it runs in, with the cells whose
plan is no longer priced.
"""

from __future__ import annotations

import argparse
import collections
import glob
import gzip
import json
import os
import sys

BOARDS = {
    "b200": {"gpu": "B200 (1000 W)", "cc": [10, 0], "sms": 148},
    "gb300": {"gpu": "GB300 (1400 W)", "cc": [10, 3], "sms": 152},
    "vr200": {"gpu": "VR200 (Rubin)", "cc": [10, 7], "sms": 212},
}
MAX_DIFF = 0.1  # a plan whose output differs from the backend's by more than this (absolute) is not priced
_HERE = os.path.dirname(os.path.abspath(__file__))
_TESTS = os.path.join(_HERE, "..", "..", "test", "python", "sdpa", "frost")
FIXTURE = os.path.join(_TESTS, "frost_plan_cells.json.gz")


def _near_best():
    sys.path.insert(0, _TESTS)
    import test_placement_near_best as nb

    return nb


def harness_operands(f):
    """The harness graph's operands for case facts that do not record them."""
    if "q_t" in f:
        return f
    b, hq, hkv, sq, dqk, dv, page = f["b"], f["h_q"], f["h_kv"], f["s_q"], f["d_qk"], f["d_v"], f.get("page_size") or 0
    bshd = lambda h, s, d: [[b, h, s, d], [s * h * d, d, h * d, 1]]  # noqa: E731
    out = dict(f, q_t=bshd(hq, sq, dqk), o_t=bshd(hq, sq, dv), seq_kv_t=True, seq_q_t=True)
    if f.get("has_paged_kv"):
        out.update(
            k_t=[[1, hkv, page, dqk], [hkv * page * dqk, page * dqk, dqk, 1]],
            v_t=[[1, hkv, page, dv], [hkv * page * dv, page * dv, dv, 1]],
            paged_k_table_t=True,
            paged_v_table_t=True,
        )
    else:
        out.update(k_t=bshd(hkv, f["s_kv"], dqk), v_t=bshd(hkv, f["s_kv"], dv))
    return out


def _records(patterns):
    recs = {}
    for pattern in patterns:
        for path in sorted(glob.glob(pattern)):
            with open(path) as fh:
                for line in fh:
                    r = json.loads(line)
                    if "err" not in r and r.get("us"):
                        recs[r.get("id", r.get("cell"))] = r
    return recs


def _version(v):
    """cudnn.backend_version() (e.g. 93000) as the fixture's dotted form (9.30.0)."""
    return f"{v // 10000}.{v // 100 % 100}.{v % 100}"


def build(sources_path, out):
    nb = _near_best()
    cells, counts = [], collections.Counter()
    seen = {}
    for src in json.load(open(sources_path)):
        board = BOARDS[src["board"]]
        if "cells" in src:
            for cell in json.load(open(src["cells"])):
                _, plan = nb.first_leg(nb._facts(cell["facts"]), "fwd")
                if list(cell["facts"]["device_cc"]) != board["cc"] or len(cell["plans"]) < 2 or plan not in cell["plans"]:
                    counts["prebuilt cell unpriced"] += 1
                    continue
                cells.append(dict(cell, board=src["board"], study=cell.get("study", src["study"]), base=cell["plans"][plan]))
                counts["kept"] += 1
            continue
        recs = _records(src["records"])
        for case in json.load(open(src["cases"])):
            r = recs.get(case.get("id", case.get("cell")))
            f = case["facts"]
            if r is None:
                counts["untimed"] += 1
                continue
            env = r.get("env", {})
            if list(f["device_cc"]) != board["cc"] or f.get("device_sm_count") != board["sms"] or env.get("sms", board["sms"]) != board["sms"]:
                counts["other board"] += 1
                continue
            diff = r.get("maxdiff", {})
            frost = {s: t for s, t in r["us"].items() if s != "backend" and diff.get(s, 0.0) <= MAX_DIFF and t > 0}
            if len(frost) < 2:
                counts["fewer than two plans"] += 1
                continue
            facts = harness_operands(f)
            _, plan = nb.first_leg(nb._facts(facts), "fwd")
            if plan not in frost:
                counts["first plan untimed"] += 1
                continue
            key = (src["board"], json.dumps(facts, sort_keys=True))
            if key in seen and len(seen[key]["plans"]) >= len(frost):
                counts["duplicate"] += 1
                continue
            fastest = min(frost.values())
            cell = dict(
                facts=facts,
                dir="fwd",
                board=src["board"],
                study=src["study"],
                backend=_version(env["backend"]) if "backend" in env else src["backend"],
                fe=src["fe"],
                plans={s: round(t / fastest, 4) for s, t in sorted(frost.items())},
            )
            cell["base"] = cell["plans"][plan]
            if key in seen:
                cells.remove(seen[key])
                counts["duplicate"] += 1
            seen[key] = cell
            cells.append(cell)
            counts["kept"] += 1
    data = dict(meta=dict(source="study lattices timed with the first-K harness; not nightly cells", boards=BOARDS), cells=cells)
    with gzip.open(out, "wt") as fh:
        json.dump(data, fh, separators=(",", ":"))
    print(dict(counts))


def report(path):
    nb = _near_best()
    with gzip.open(path, "rt") as fh:
        cells = json.load(fh)["cells"]
    by = collections.defaultdict(list)
    for c in cells:
        by[nb.frost_plan_class(c)].append(c)
    print(f"{'class':<44} {'cells':>6} {'geomean':>8} {'base':>8} {'worst':>7} {'unpriced':>9}")
    for key, cs in sorted(by.items()):
        geo, base, worst, _, unpriced = nb.score_frost_plans(cs)
        print(f"{str(key):<44} {len(cs):6d} {geo:8.4f} {base:8.4f} {worst:7.3f} {len(unpriced):9d}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("sources")
    b.add_argument("--out", default=FIXTURE)
    r = sub.add_parser("report")
    r.add_argument("--fixture", default=FIXTURE)
    args = ap.parse_args()
    build(args.sources, args.out) if args.cmd == "build" else report(args.fixture)


if __name__ == "__main__":
    main()
