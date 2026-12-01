# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The SDPA default dispatch picks a near-best plan on recorded cells.

``placement_cells.json.gz`` holds graph facts plus two timings per cell: the backend's own pick (``be``) and the FROST plan
the default dispatch runs (``fr``). Two sources:

- nightly cases (inference and training forward / backward, 16-bit, six boards). Every cell's verdict at its nightly's commit
  reproduced the leg that nightly's default measured, so the facts follow the real path;
- cells of the studies behind ``placement_table`` entries the nightly does not reach, up to eight per entry around its
  threshold, kept only where the fixture's head still runs the FROST plan the study timed.

For each cell the test asks the family's ``propose`` which leg runs first and prices it: regret = t(leg) / min(be, fr).

Bounds, per class (board, or study and compute capability, x direction x phase x KV layout): geomean regret <=
``CLASS_GEOMEAN_BOUND`` (``STUDY_CLASS_GEOMEAN_BOUND`` for study classes), and every cell <= max(``CELL_BOUND``, the regret of the recorded default ``dflt``: the nightly's
measured leg, or for a study cell the fixture head's verdict). The second term admits open gaps without naming a plan for
them; any choice at least that good passes, including fixing the gap.

A FROST verdict is priced with the plan recorded in ``plan``; when the default's FROST plan for a cell changes (a split or
tile refit), its price goes stale. Regenerate the fixture with ``benchmark/placement_gen/near_best_cells.py`` (extract ->
verdicts at each nightly's commit -> study -> freeze).
"""

import functools
import gzip
import json
import math
import os
from collections import defaultdict
from types import SimpleNamespace

import pytest

import cudnn
from cudnn.engines.heuristics import is_backend_block, is_last_resort
from cudnn.engines.manifest import MANIFEST
from cudnn.sdpa.graph_analyzer import SdpaGraphFacts

FIXTURE = os.path.join(os.path.dirname(__file__), "placement_cells.json.gz")
CLASS_GEOMEAN_BOUND = 1.05
STUDY_CLASS_GEOMEAN_BOUND = 1.10  # study cells cluster at their entry's threshold, where the two legs are close calls
CELL_BOUND = 1.25
L0_STRIDE = 20  # L0 runs every 20th cell of each class (at least one per class); L1 runs them all


@functools.lru_cache(maxsize=1)
def _fixture():
    with gzip.open(FIXTURE, "rt") as fh:
        return json.load(fh)


def _facts(kw) -> SdpaGraphFacts:
    dtype = getattr(cudnn.data_type, kw["dtype"][3:])
    out = {}
    for k, v in kw.items():
        if k.endswith("_t"):
            # A declared operand: its geometry when recorded, else only its presence.
            out[k] = (
                SimpleNamespace(get_dim=lambda d=tuple(v[0]): d, get_stride=lambda s=tuple(v[1]): s, get_data_type=lambda: dtype)
                if isinstance(v, list)
                else SimpleNamespace()
            )
        elif isinstance(v, str) and v.startswith("dt:"):
            out[k] = getattr(cudnn.data_type, v[3:])
        else:
            out[k] = tuple(v) if isinstance(v, list) else v
    return SdpaGraphFacts(**out)


def _family(direction):
    if direction == "fwd":
        from cudnn.sdpa.fwd import heuristics
    else:
        from cudnn.sdpa.bwd import heuristics
    family = next(f for f in MANIFEST if f.name == f"frost_sdpa_{direction}")
    return heuristics, family.offered_ids()


def first_leg(facts, direction) -> str:
    """``frost`` or ``backend``: which leg the default dispatch runs first. An empty proposal is the backend's alone."""
    heuristics, offered = _family(direction)
    plans = [p for p in heuristics.propose("A", facts, offered) if not is_last_resort(p)]
    return "frost" if plans and not is_backend_block(plans[0]) else "backend"


def cell_class(cell):
    f = cell["facts"]
    if cell["suite"].startswith("training/"):
        phase = "train"
    else:
        phase = "q1" if f["s_q"] == 1 else "mtp" if f["s_q"] <= 16 else "prefill"
    if f.get("is_mxfp8") or f.get("is_fp8") or str(f.get("kv_dtype", "")).startswith("dt:FP8"):
        phase += "_mxfp8" if f.get("is_mxfp8") else "_fp8"
    layout = "paged" if f.get("has_paged_kv") else "thd" if f.get("thd") else "dense"
    board = cell["board"] if cell["board"] != "study" else "study_cc{}{}".format(*f["device_cc"])
    return (board, cell["dir"], phase, layout)


def _geomean(xs):
    return math.exp(sum(map(math.log, xs)) / len(xs))


def _selected(level):
    by = defaultdict(list)
    for cell in _fixture()["cells"]:
        by[cell_class(cell)].append(cell)
    if level == "L0":
        by = {k: v[::L0_STRIDE] for k, v in by.items()}
    return by


def score(by_class, leg=first_leg):
    """Per class: (geomean regret, worst regret, cells over their bound) under the verdicts ``leg`` returns."""
    out = {}
    for key, cells in sorted(by_class.items()):
        regrets, over = [], []
        for cell in cells:
            best = min(cell["be"], cell["fr"])
            regret = (cell["fr"] if leg(_facts(cell["facts"]), cell["dir"]) == "frost" else cell["be"]) / best
            recorded = (cell["fr"] if cell["dflt"] == "frost" else cell["be"]) / best
            regrets.append(regret)
            if regret > max(CELL_BOUND, recorded) * (1 + 1e-9):
                over.append(
                    (round(regret, 3), round(recorded, 3), cell["suite"], {k: cell["facts"].get(k) for k in ("b", "h_q", "h_kv", "s_q", "s_kv", "d_qk")})
                )
        out[key] = (_geomean(regrets), max(regrets), over)
    return out


@pytest.fixture(autouse=True)
def _default_dispatch(monkeypatch):
    """The default dispatch: no FROST opt-in (the suite's conftest sets it), and a DSL that knows every recorded part."""
    from cudnn.frost import buffers

    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: True)


def _check(level):
    report = score(_selected(level))
    print("\n".join([f"{'class':<38} {'geomean':>8} {'worst':>7}"] + [f"{str(k):<38} {g:8.4f} {w:7.3f}" for k, (g, w, _) in report.items()]))
    bad_cells = {k: over for k, (_, _, over) in report.items() if over}
    assert not bad_cells, f"cells above max({CELL_BOUND}, recorded default regret): {bad_cells}"
    if level == "L0":  # a class's sample is too thin for its own geomean; the pooled one stands in
        n = {k: len(v) for k, v in _selected(level).items()}
        pooled = math.exp(sum(math.log(g) * n[k] for k, (g, _, _) in report.items()) / sum(n.values()))
        assert pooled <= CLASS_GEOMEAN_BOUND, f"pooled geomean regret {pooled:.4f} above {CLASS_GEOMEAN_BOUND}"
    else:
        bound = {k: STUDY_CLASS_GEOMEAN_BOUND if k[0].startswith("study") else CLASS_GEOMEAN_BOUND for k in report}
        bad_geo = {k: (round(g, 4), bound[k]) for k, (g, _, _) in report.items() if g > bound[k]}
        assert not bad_geo, f"class geomean regret above its bound: {bad_geo}"


@pytest.mark.L0
def test_default_dispatch_is_near_best_on_a_sample_of_recorded_cells():
    _check("L0")


@pytest.mark.L1
def test_default_dispatch_is_near_best_on_every_recorded_cell():
    _check("L1")


@pytest.mark.L0
def test_fixture_is_well_formed():
    data = _fixture()
    assert data["cells"]
    for cell in data["cells"]:
        assert cell["dir"] in ("fwd", "bwd") and cell["dflt"] in ("frost", "backend")
        assert cell["be"] > 0 and cell["fr"] > 0
        if cell["board"] == "study":
            assert cell["suite"].removeprefix("study/") in data["meta"]["studies"]
        else:
            assert tuple(cell["facts"]["device_cc"]) == tuple(data["meta"][cell["board"]]["cc"])
