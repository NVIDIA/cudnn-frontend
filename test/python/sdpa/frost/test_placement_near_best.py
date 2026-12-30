# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The SDPA default dispatch picks a near-best plan on recorded cells.

``placement_cells/`` holds graph facts plus two timings per cell, as ratios to the faster one: the backend's own
pick (``be``) and the FROST plan ``plan`` that the default dispatch runs (``fr``). Two sources:

- nightly cases (inference and training forward / backward, 16-bit, six boards). Every cell's verdict at its nightly's commit
  reproduced the leg that nightly's default measured, so the facts follow the real path;
- cells of the studies behind ``placement_table`` entries the nightly does not reach, up to eight per entry around its
  threshold, kept only where the fixture's head still runs the FROST plan the study timed.

Every cell records its provenance: ``backend``, the cuDNN version the backend leg ``be`` was timed on, and ``fe``, the
frontend commit whose default FROST plan ``fr`` prices. ``fe_timed`` says whether ``fe`` is the tree that timed ``fr``
or, where the timed revision is not a recorded commit, only the tree that replayed dispatch and confirmed the plan. A
cell without them is refused: a timing is only evidence for the backend it was taken on (a newer backend can make a
FROST lead stale). Facts carry ``backend_lead_engine``, the engine
of the backend leg's plan, where the source record kept it, and dispatch reads ``backend`` as the installed backend version,
so rules that read either are scored on the engine and build that were timed.

For each cell the test asks the family's ``propose`` which leg runs first and prices it: regret = t(leg) / min(be, fr).

Bounds, per class (board, or study and compute capability, x direction x phase x KV layout x backend tier, where the tier
is the oldest supported backend ``OLDEST_BACKEND`` or a newer one, so a rule must hold on each): geomean regret <=
``CLASS_GEOMEAN_BOUND`` (``STUDY_CLASS_GEOMEAN_BOUND`` for study classes), and every cell <= max(``CELL_BOUND``, the regret of the recorded default ``dflt``: the nightly's
measured leg, or for a study cell the fixture head's verdict). The second term admits open gaps without naming a plan for
them; any choice at least that good passes, including fixing the gap.

A FROST verdict is priced only while the default's first FROST plan is still ``plan``. A cell whose plan changed (an
engine, split or tile refit) is stale: it is not priced, and more than ``STALE_BOUND`` of them fails the test. A backend
verdict stays priced (its leg's timing still holds), but when the first FROST plan moved, ``fr`` no longer says whether FROST
now wins: the cell is due a re-price, and more than ``REPRICE_BOUND`` of them fails the test. Regenerate
the fixture with ``benchmark/placement_gen/near_best_cells.py`` (extract -> verdicts at each nightly's commit -> study ->
freeze -> publish). The checked-in cells cover released parts only, with no model names; ``CUDNN_FE_PLACEMENT_CELLS`` (paths
joined by ``os.pathsep``, shard directories or ``.json.gz`` files) adds the private cells of the other parts.

The fixture is one JSON-lines shard per board and per study (``read_fixture``), so placement PRs that touch different
studies or cells merge line by line. A shard's first line is its meta, every later line one cell; edit them with
``near_best_cells.py`` (``shard``), not by hand.
"""

import functools
import gzip
import json
import math
import os
import re
from collections import defaultdict
from types import SimpleNamespace

import pytest

import cudnn
from cudnn.engines.heuristics import is_backend_block, is_last_resort
from cudnn.engines.manifest import MANIFEST
from cudnn.sdpa.graph_analyzer import SdpaGraphFacts

# Host-side and arch-independent. The owner lane is the sm100 GPU lane, which every placement change runs;
# GPU lanes deselect cpu_only_test, so that marker would leave this to the separately gated CPU lane.
pytestmark = pytest.mark.host_only(100)

FIXTURE = os.path.join(os.path.dirname(__file__), "placement_cells")
REPLAY_SHARD = "study_replay.jsonl"  # one study-replay commit per line, sorted
PRIVATE_FIXTURES = "CUDNN_FE_PLACEMENT_CELLS"
CLASS_GEOMEAN_BOUND = 1.05
STUDY_CLASS_GEOMEAN_BOUND = 1.10  # study cells cluster at their entry's threshold, where the two legs are close calls
CELL_BOUND = 1.25
STALE_BOUND = 0.02  # fraction of cells whose FROST plan may have moved before the fixture must be regenerated
REPRICE_BOUND = 0.02  # fraction of cells whose backend verdict was decided against a FROST plan the default no longer runs
L0_STRIDE = 20  # L0 runs every 20th cell of each class (at least one per class); L1 runs them all
OLDEST_BACKEND = (9, 24)  # the oldest cuDNN placement serves (the vLLM / SGLang default); its cells form their own tier
_BACKEND_RE = re.compile(r"^9\.\d+(\.\d+){0,2}(\.dev\d+)?$")
_FE_RE = re.compile(r"^[0-9a-f]{7,40}$")
_SIG = (
    ("SPLIT_KV", "split_kv"),
    ("TILE_M", "tile_m"),
    ("TILE_N", "tile_n"),
    ("PACK_GQA", "pack_gqa"),
    ("TILE_CGA_M", "cga"),
    ("SCHED_POLICY", "sched_policy"),
)


def read_fixture(path):
    """``{"meta", "cells"}`` of a shard directory or a ``.json.gz`` file. A board shard's first line is
    ``{"board", "cc", "sm", "cells"}``, a study shard's ``{"study", "sm", "cells"}``; later lines are cells, in file order.
    A shard whose cell count is not its head's ``cells`` (truncated or hand-edited) is refused."""
    if not os.path.isdir(path):
        with gzip.open(path, "rt") as fh:
            data = json.load(fh)
        rows = defaultdict(int)
        for cell in data["cells"]:
            rows[cell.get("study")] += 1
        off = {k: (v.get("cells"), rows[k]) for k, v in data["meta"].get("studies", {}).items() if v.get("cells") != rows[k]}
        if off:
            raise ValueError(f"{path}: study heads that do not count their cells: {off}")
        return data
    meta, cells = {"studies": {}}, []
    for name in sorted(n for n in os.listdir(path) if n.endswith(".jsonl")):
        with open(os.path.join(path, name)) as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
        if name == REPLAY_SHARD:
            meta["study_replay"] = rows
            continue
        head, body = rows[0], rows[1:]
        if head.get("cells") != len(body):
            raise ValueError(f"{name}: its head counts {head.get('cells')} cells, the shard holds {len(body)}")
        if "study" in head:
            meta["studies"][head.pop("study")] = head
        else:
            meta[head.pop("board")] = head
        cells += body
    return {"meta": meta, "cells": cells}


@functools.lru_cache(maxsize=1)
def _fixture():
    paths = [FIXTURE] + [p for p in os.environ.get(PRIVATE_FIXTURES, "").split(os.pathsep) if p]
    data = {"meta": {"studies": {}}, "cells": []}
    for path in paths:
        part = read_fixture(path)
        data["meta"]["studies"].update(part["meta"].pop("studies", {}))
        data["meta"].update(part["meta"])
        data["cells"] += part["cells"]
    return data


def _facts(kw) -> SdpaGraphFacts:
    q_dtype = getattr(cudnn.data_type, kw["dtype"][3:])
    out = {}
    for k, v in kw.items():
        if k.endswith("_t"):
            # A declared operand: its geometry (plus its dtype where that is not Q's, and its ragged offset) when recorded,
            # else only its presence.
            if not isinstance(v, list):
                out[k] = SimpleNamespace()
                continue
            extra = v[2:]
            dtype = next((getattr(cudnn.data_type, x[3:]) for x in extra if isinstance(x, str)), q_dtype)
            t = SimpleNamespace(get_dim=lambda d=tuple(v[0]): d, get_stride=lambda s=tuple(v[1]): s, get_data_type=lambda t=dtype: t)
            ragged = next((x for x in extra if isinstance(x, dict)), None)
            if ragged is not None:
                t.ragged_offset = SimpleNamespace(get_data_type=lambda r=getattr(cudnn.data_type, ragged["ragged"][3:]): r)
                t.get_ragged_offset_multiplier = lambda m=ragged["mult"]: m
            out[k] = t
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


def first_leg(facts, direction):
    """(``frost`` or ``backend``, signature of the first FROST plan or None): which leg the default dispatch runs first,
    and which FROST plan. An empty proposal is the backend's alone."""
    heuristics, offered = _family(direction)
    name = {v: k for k, v in offered.items()}
    plans = [p for p in heuristics.propose("A", facts, offered) if not is_last_resort(p)]
    ours = next((p for p in plans if not is_backend_block(p)), None)
    sig = None
    if ours is not None:
        knobs = ";".join(f"{pub}={int(getattr(ours.knobs, attr))}" for pub, attr in _SIG if getattr(ours.knobs, attr, None) is not None)
        sig = f"{name.get(ours.engine_id, ours.engine_id)}[{knobs}]"
    return ("frost" if plans and not is_backend_block(plans[0]) else "backend"), sig


def cell_class(cell):
    f = cell["facts"]
    if cell["train"]:
        phase = "train"
    else:
        phase = "q1" if f["s_q"] == 1 else "mtp" if f["s_q"] <= 16 else "prefill"
    if f.get("is_mxfp8") or f.get("is_fp8") or str(f.get("kv_dtype", "")).startswith("dt:FP8"):
        phase += "_mxfp8" if f.get("is_mxfp8") else "_fp8"
    layout = "paged" if f.get("has_paged_kv") else "thd" if f.get("thd") else "dense"
    board = cell["board"] if cell["board"] != "study" else "study_cc{}{}".format(*f["device_cc"])
    return (board, cell["dir"], phase, layout, backend_tier(cell))


def backend_tier(cell):
    """``be<=9.24`` for a cell timed on the oldest supported backend, ``be>9.24`` for a newer one."""
    oldest = "{}.{}".format(*OLDEST_BACKEND)
    return f"be<={oldest}" if tuple(int(x) for x in cell["backend"].split(".")[:2]) <= OLDEST_BACKEND else f"be>{oldest}"


def backend_version(cell):
    """``cudnn.backend_version()`` of the build the cell's backend leg was timed on (``9.30.0.39`` -> 93000)."""
    major, minor, patch = (re.findall(r"\d+", cell["backend"]) + ["0", "0"])[:3]
    return int(major) * 10000 + int(minor) * 100 + int(patch)


def _at_backend(cell, leg):
    """``leg`` of the cell's facts with dispatch reading the backend the cell was timed on, not the installed one: a rule
    gated on a backend version is scored on the timing it was priced against."""
    installed = cudnn.backend_version
    cudnn.backend_version = lambda: backend_version(cell)
    try:
        return leg(_facts(cell["facts"]), cell["dir"])
    finally:
        cudnn.backend_version = installed


def _geomean(xs):
    return math.exp(sum(map(math.log, xs)) / len(xs))


def _selected(level):
    by = defaultdict(list)
    for cell in _fixture()["cells"]:
        by[cell_class(cell)].append(cell)
    if level == "L0":
        by = {k: v[::L0_STRIDE] for k, v in by.items()}
    return by


def _shape(cell):
    return {k: cell["facts"].get(k) for k in ("device_cc", "b", "h_q", "h_kv", "s_q", "s_kv", "d_qk")}


def score(by_class, leg=first_leg):
    """Per class: (geomean regret, worst regret, cells over their bound, stale cells) under the verdicts ``leg`` returns.
    A FROST verdict whose plan is not the recorded one is stale and unpriced."""
    out = {}
    for key, cells in sorted(by_class.items()):
        regrets, over, stale = [], [], []
        for cell in cells:
            verdict, plan = _at_backend(cell, leg)
            if verdict == "frost" and plan != cell["plan"]:
                stale.append((plan, cell["plan"], _shape(cell)))
                continue
            best = min(cell["be"], cell["fr"])
            regret = (cell["fr"] if verdict == "frost" else cell["be"]) / best
            recorded = (cell["fr"] if cell["dflt"] == "frost" else cell["be"]) / best
            regrets.append(regret)
            if regret > max(CELL_BOUND, recorded) * (1 + 1e-9):
                over.append((round(regret, 3), round(recorded, 3), _shape(cell)))
        out[key] = (_geomean(regrets) if regrets else 1.0, max(regrets, default=1.0), over, stale)
    return out


def reprice_due(by_class, leg=first_leg):
    """Backend verdicts whose first FROST plan is not the one ``fr`` timed: a new body or plan may now beat the backend."""
    due = []
    for cells in by_class.values():
        for cell in cells:
            verdict, plan = _at_backend(cell, leg)
            if verdict == "backend" and plan != cell["plan"]:
                due.append((plan, cell["plan"], _shape(cell)))
    return due


@pytest.fixture(autouse=True)
def _default_dispatch(monkeypatch):
    """The default dispatch: no FROST opt-in (the suite's conftest sets it), and a DSL that knows every recorded part."""
    from cudnn.frost import buffers

    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: True)


def _pooled(selected, report):
    """Geomean regret over every priced cell; a stale cell carries no regret and no weight."""
    n = {k: len(selected[k]) - len(stale) for k, (_, _, _, stale) in report.items()}
    return math.exp(sum(math.log(g) * n[k] for k, (g, _, _, _) in report.items()) / max(1, sum(n.values())))


def _check(level):
    selected = _selected(level)
    report = score(selected)
    rows = [f"{str(k):<52} {g:8.4f} {w:7.3f} {len(s):6d}" for k, (g, w, _, s) in report.items()]
    print("\n".join([f"{'class':<52} {'geomean':>8} {'worst':>7} {'stale':>6}"] + rows))
    tiers = defaultdict(set)
    for k in report:
        tiers[k[:-1]].add(k[-1])
    print(f"classes timed on one backend tier only: {sum(len(t) == 1 for t in tiers.values())} of {len(tiers)}")
    print(
        f"cells without the backend's lead engine: {sum('backend_lead_engine' not in c['facts'] for cs in selected.values() for c in cs)} of {sum(map(len, selected.values()))}"
    )
    print(f"cells whose fe only replayed the plan (FROST timed on an unrecorded tree): {sum(not c.get('fe_timed') for cs in selected.values() for c in cs)}")
    stale = [s for (_, _, _, ss) in report.values() for s in ss]
    n_cells = sum(map(len, selected.values()))
    assert len(stale) <= STALE_BOUND * n_cells, (
        f"{len(stale)} of {n_cells} cells run a FROST plan other than the one their timing is for; regenerate the fixture "
        f"(benchmark/placement_gen/near_best_cells.py): {stale[:20]}"
    )
    due = reprice_due(selected)
    print(f"backend verdicts due a re-price (first FROST plan moved): {len(due)} of {n_cells}")
    assert len(due) <= REPRICE_BOUND * n_cells, (
        f"{len(due)} of {n_cells} backend verdicts were timed against a FROST plan the default no longer runs; re-price them "
        f"(benchmark/placement_gen/near_best_cells.py): {due[:20]}"
    )
    bad_cells = {k: over for k, (_, _, over, _) in report.items() if over}
    assert not bad_cells, f"cells above max({CELL_BOUND}, recorded default regret): {bad_cells}"
    if level == "L0":  # a class's sample is too thin for its own geomean; the pooled one stands in
        pooled = _pooled(selected, report)
        assert pooled <= CLASS_GEOMEAN_BOUND, f"pooled geomean regret {pooled:.4f} above {CLASS_GEOMEAN_BOUND}"
    else:
        bound = {k: STUDY_CLASS_GEOMEAN_BOUND if k[0].startswith("study") else CLASS_GEOMEAN_BOUND for k in report}
        bad_geo = {k: (round(g, 4), bound[k]) for k, (g, _, _, _) in report.items() if g > bound[k]}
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
        assert min(cell["be"], cell["fr"]) == 1 and cell["plan"]
        assert _BACKEND_RE.match(cell.get("backend") or "") and _FE_RE.match(
            cell.get("fe") or ""
        ), f"cell without its provenance (backend version, frontend commit): {_shape(cell)}"
        assert isinstance(cell.get("fe_timed"), bool), f"cell without fe_timed: {_shape(cell)}"
        if cell["board"] == "study":
            assert cell["study"] in data["meta"]["studies"]
        else:
            assert tuple(cell["facts"]["device_cc"]) == tuple(data["meta"][cell["board"]]["cc"])
        assert isinstance(cell["facts"].get("backend_lead_engine", 0), int)
        pools = cell["facts"].get("paged_pool_counts")
        if pools:
            assert [cell["facts"]["k_t"][0][0], cell["facts"]["v_t"][0][0]] == pools


@pytest.mark.L0
def test_backend_tier_splits_at_the_oldest_supported_backend():
    tier = lambda v: backend_tier({"backend": v})
    assert tier("9.24.0.43") == tier("9.24") == tier("9.23.1") != tier("9.25.1.1") == tier("9.30.0.21")
    assert tier("9.9.0") == tier("9.24.1.1")  # numeric, not lexical
    assert cell_class(dict(_fixture()["cells"][0], backend="9.24.0.43")) != cell_class(dict(_fixture()["cells"][0], backend="9.29.0.40"))
    assert [backend_version({"backend": v}) for v in ("9.24.0.43", "9.29", "9.30.0.39", "9.30.0.dev1")] == [92400, 92900, 93000, 93000]


def _builder():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("near_best_cells", Path(__file__).resolve().parents[4] / "benchmark" / "placement_gen" / "near_best_cells.py")
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    return builder


@pytest.mark.L0
def test_fixture_shards_are_canonical():
    """Every checked-in shard is exactly what the builder writes for the fixture it holds (meta first, sorted keys, cells in
    the builder's order), so placement PRs that edit different cells touch different lines."""
    builder = _builder()
    data = read_fixture(FIXTURE)
    boards = {tuple(v["cc"]) for k, v in data["meta"].items() if k not in ("studies", "study_replay")}
    assert boards == builder.PUBLIC_CC, f"a public part has no board shard, or a board shard is not public: {boards ^ builder.PUBLIC_CC}"
    files = builder.shard_files(data)
    on_disk = sorted(os.listdir(FIXTURE))
    assert sorted(files) == on_disk
    for name in on_disk:
        with open(os.path.join(FIXTURE, name)) as fh:
            assert fh.read() == files[name], f"{name} is not in the builder's form; rewrite it with near_best_cells.py shard"


@pytest.mark.L0
def test_shard_edits_carry_onto_a_fixture_that_moved(tmp_path):
    """``shard --base``: a branch's edits (a re-priced cell, a new study, a replay commit) land on shards that gained other
    cells since, and a removed cell the shards no longer hold is refused."""
    builder = _builder()
    cell = lambda s_q, fr=1.0, study=None: dict(  # noqa: E731
        board="study" if study else "gb200",
        dir="fwd",
        train=False,
        facts={"s_q": s_q},
        be=1.0,
        fr=fr,
        dflt="backend",
        plan="p",
        backend="9.30",
        fe="abc1234",
        fe_timed=True,
        **({"study": study} if study else {}),
    )
    base = {"meta": {"gb200": {"cc": [10, 0], "sm": 152}, "studies": {}, "study_replay": ["r0"]}, "cells": [cell(1), cell(2)]}
    edited = {
        "meta": {"gb200": {"cc": [10, 0], "sm": 152}, "studies": {"s_new": {"sm": 152, "cells": 1}}, "study_replay": ["r0", "r1"]},
        "cells": [cell(1), cell(2, fr=1.2), cell(5, study="s_new")],
    }
    moved = dict(base, cells=base["cells"] + [cell(3)])
    builder.write_shards(moved, str(tmp_path))
    out = builder.apply_edits(base, edited, read_fixture(str(tmp_path)))
    assert sorted(map(builder._line, out["cells"])) == sorted(map(builder._line, [cell(1), cell(2, fr=1.2), cell(3), cell(5, study="s_new")]))
    assert out["meta"]["studies"] == {"s_new": {"sm": 152, "cells": 1}} and out["meta"]["study_replay"] == ["r0", "r1"]
    builder.write_shards(out, str(tmp_path))
    assert sorted(os.listdir(tmp_path)) == ["gb200.jsonl", "s_new.jsonl", "study_replay.jsonl"]
    with pytest.raises(SystemExit, match="not in the current fixture"):
        builder.apply_edits(base, edited, dict(moved, cells=[cell(1), cell(3)]))
    other = dict(moved, meta=dict(moved["meta"], studies={"s_new": {"sm": 152, "cells": 1}}), cells=moved["cells"] + [cell(6, study="s_new")])
    with pytest.raises(SystemExit, match="changed or added too"):
        builder.apply_edits(base, edited, other)


@pytest.mark.L0
def test_shard_writer_touches_only_its_own_shards(tmp_path):
    """The writer refuses, before changing anything, a directory holding files it did not write (a raw capture, a file
    under a shard's name) and an input with no cells; it removes a stale shard of its own."""
    builder = _builder()
    data = read_fixture(FIXTURE)
    small = {"meta": {"a100": data["meta"]["a100"], "studies": {}}, "cells": [c for c in data["cells"] if c["board"] == "a100"][:3]}
    builder.write_shards(
        dict(
            small,
            meta=dict(small["meta"], studies={"old_study": {"sm": 108, "cells": 1}}),
            cells=small["cells"] + [dict(small["cells"][0], board="study", study="old_study")],
        ),
        str(tmp_path),
    )
    assert (tmp_path / "old_study.jsonl").exists()
    builder.write_shards(small, str(tmp_path))
    assert sorted(os.listdir(tmp_path)) == ["a100.jsonl"], "a stale shard of the writer's own stays"
    cell_line = json.dumps(dict(small["cells"][0], board="gb200")) + "\n"
    foreign = (
        ("cap_x.jsonl", '{"key": 1, "facts": {}}\n'),
        ("holdout.json", "{}"),
        ("gb200.jsonl", '{"key": 2}\n'),
        ("gb200.jsonl", cell_line),  # a capture whose first line is a cell, not a head
        ("study_replay.jsonl", '{"key": 3}\n'),
    )
    for name, text in foreign:
        (tmp_path / name).write_text(text)
        before = {p.name: p.read_text() for p in tmp_path.iterdir()}
        with pytest.raises(SystemExit, match="not fixture shards"):
            builder.write_shards(dict(small, meta=dict(small["meta"], gb200=data["meta"]["gb200"])), str(tmp_path))
        assert {p.name: p.read_text() for p in tmp_path.iterdir()} == before, f"{name}: the refused write changed the directory"
        (tmp_path / name).unlink()
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(SystemExit, match="no fixture cells"):
        builder.shard(str(empty), str(tmp_path))
    miscounted = tmp_path / "private.json.gz"
    with gzip.open(miscounted, "wt") as fh:
        json.dump({"meta": {"studies": {"old_study": {"sm": 108, "cells": 2}}}, "cells": [dict(small["cells"][0], board="study", study="old_study")]}, fh)
    with pytest.raises(ValueError, match="do not count their cells"):
        read_fixture(str(miscounted))
    miscounted.unlink()
    assert sorted(os.listdir(tmp_path)) == ["a100.jsonl", "empty"] and (tmp_path / "a100.jsonl").read_text() == builder.shard_files(small)["a100.jsonl"]


@pytest.mark.L0
def test_fixture_operands_round_trip_their_page_pools_and_port_dtypes():
    """The builder writes each paged K / V with its recorded pool size and each port with its own dtype; the reader returns both."""
    builder = _builder()
    fp8, bf16 = cudnn.data_type.FP8_E4M3, cudnn.data_type.BFLOAT16
    facts = SdpaGraphFacts(
        device_cc=(10, 0),
        b=2,
        h_q=8,
        h_kv=1,
        s_q=4,
        s_kv=4096,
        d_qk=128,
        d_v=128,
        dtype=fp8,
        kv_dtype=fp8,
        dtype_o=bf16,
        is_mxfp8=True,
        has_paged_kv=True,
        page_size=64,
        paged_pool_counts=(300, 200),
    )
    for read in (_facts, builder.facts_from_json):
        back = read(json.loads(json.dumps(builder._facts_json(builder._tensors(facts)))))
        assert (back.k_t.get_dim()[0], back.v_t.get_dim()[0]) == (300, 200)
        assert [t.get_data_type() for t in (back.q_t, back.k_t, back.v_t, back.o_t)] == [fp8, fp8, fp8, bf16]


@pytest.mark.L0
def test_recorded_thd_facts_plan_like_the_live_graph():
    """A THD graph's recorded facts keep the ragged offsets of Q / O, which THD split admission reads: the plan the reader returns
    is the live graph's, and the harness operands carry the offsets the harnesses bind."""
    import importlib.util
    from pathlib import Path

    from cudnn.sdpa import graph_analyzer as ga

    spec = importlib.util.spec_from_file_location("near_best_cells", Path(__file__).resolve().parents[4] / "benchmark" / "placement_gen" / "near_best_cells.py")
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    b, h_q, h_kv, s_q, s_kv, d, page = 4, 8, 1, 128, 8192, 128, 16
    pages = b * s_kv // page
    bf16, i32, i64 = cudnn.data_type.BFLOAT16, cudnn.data_type.INT32, cudnn.data_type.INT64
    g = cudnn.pygraph(io_data_type=bf16, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    q = g.tensor(dim=(b, h_q, s_q, d), stride=(s_q * h_q * d, d, h_q * d, 1), data_type=bf16)
    q.set_ragged_offset(g.tensor(dim=(b + 1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=i64))
    k = g.tensor(dim=(pages, h_kv, page, d), stride=(h_kv * page * d, page * d, d, 1), data_type=bf16)
    v = g.tensor(dim=(pages, h_kv, page, d), stride=(h_kv * page * d, page * d, d, 1), data_type=bf16)
    table = (b, 1, s_kv // page, 1), (s_kv // page, s_kv // page, 1, 1)
    seq = (b, 1, 1, 1), (1, 1, 1, 1)
    o, _ = g.sdpa(
        q=q,
        k=k,
        v=v,
        generate_stats=False,
        attn_scale=d**-0.5,
        diagonal_band_right_bound=0,
        diagonal_alignment=cudnn.diagonal_alignment.BOTTOM_RIGHT,
        use_padding_mask=True,
        seq_len_q=g.tensor(dim=seq[0], stride=seq[1], data_type=i32),
        seq_len_kv=g.tensor(dim=seq[0], stride=seq[1], data_type=i32),
        paged_attention_k_table=g.tensor(dim=table[0], stride=table[1], data_type=i32),
        paged_attention_v_table=g.tensor(dim=table[0], stride=table[1], data_type=i32),
        paged_attention_max_seq_len_kv=s_kv,
    )
    o.set_output(True).set_dim((b, h_q, s_q, d)).set_stride((s_q * h_q * d, d, h_q * d, 1))
    o.set_ragged_offset(g.tensor(dim=(b + 1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=i64))
    live = ga.analyze(g)
    assert live is not None and live.thd and live.o_t.ragged_offset is not None
    recorded = json.loads(json.dumps(builder._facts_json(live)))
    for read in (_facts, builder.facts_from_json):
        back = read(recorded)
        assert back.o_t.ragged_offset.get_data_type() == i64 and back.o_t.get_ragged_offset_multiplier() == 1
        assert first_leg(back, "fwd") == first_leg(live, "fwd")
    harness = builder._tensors(back)
    assert all(t.ragged_offset.get_data_type() == i64 for t in (harness.q_t, harness.o_t))


@pytest.mark.L0
@pytest.mark.parametrize("s_q", [1024, 128], ids=["square", "chunk"])
def test_recorded_context_facts_keep_the_harness_alignment(s_q):
    """The inference harness builds a context square (s_q == s_kv) top-left and a chunk bottom-right; THD split admission reads
    the alignment, so the facts the study adapter records carry the alignment of the graph the harness timed."""
    import importlib.util
    import sys
    from pathlib import Path

    from cudnn.sdpa import graph_analyzer as ga

    root = Path(__file__).resolve().parents[4]
    sys.path.insert(0, str(root))
    from benchmark.attention_inference.config_types import attn_mask

    spec = importlib.util.spec_from_file_location("placement_gen_gen", root / "benchmark" / "placement_gen" / "gen.py")
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    b, h_q, h_kv, s_kv, d, page = 2, 16, 2, 1024, 128, 64
    pages = b * s_kv // page
    top_left = attn_mask("context", True, s_q, s_kv, None) == "top_left"
    bf16, i32, i64 = cudnn.data_type.BFLOAT16, cudnn.data_type.INT32, cudnn.data_type.INT64
    g = cudnn.pygraph(io_data_type=bf16, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    q = g.tensor(dim=(b, h_q, s_q, d), stride=(s_q * h_q * d, d, h_q * d, 1), data_type=bf16)
    q.set_ragged_offset(g.tensor(dim=(b + 1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=i64))
    k = g.tensor(dim=(pages, h_kv, page, d), stride=(h_kv * page * d, page * d, d, 1), data_type=bf16)
    v = g.tensor(dim=(pages, h_kv, page, d), stride=(h_kv * page * d, page * d, d, 1), data_type=bf16)
    table = (b, 1, s_kv // page, 1), (s_kv // page, s_kv // page, 1, 1)
    seq = (b, 1, 1, 1), (1, 1, 1, 1)
    o, _ = g.sdpa(
        q=q,
        k=k,
        v=v,
        generate_stats=False,
        attn_scale=d**-0.5,
        diagonal_band_right_bound=0,
        diagonal_alignment=cudnn.diagonal_alignment.TOP_LEFT if top_left else cudnn.diagonal_alignment.BOTTOM_RIGHT,
        use_padding_mask=True,
        seq_len_q=g.tensor(dim=seq[0], stride=seq[1], data_type=i32),
        seq_len_kv=g.tensor(dim=seq[0], stride=seq[1], data_type=i32),
        paged_attention_k_table=g.tensor(dim=table[0], stride=table[1], data_type=i32),
        paged_attention_v_table=g.tensor(dim=table[0], stride=table[1], data_type=i32),
        paged_attention_max_seq_len_kv=s_kv,
    )
    o.set_output(True).set_dim((b, h_q, s_q, d)).set_stride((s_q * h_q * d, d, h_q * d, 1))
    o.set_ragged_offset(g.tensor(dim=(b + 1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=i64))
    live = ga.analyze(g)
    assert live is not None and live.thd and live.causal
    case = dict(b=b, q=s_q, kv=s_kv, hq=h_q, hkv=h_kv, d_qk=d, d_v=d, layout="paged", page=page, phase="context")
    recorded = gen.ADAPTERS["inference_context"](case, dict(device_cc=(8, 0), dtype="bf16", device_sm_count=108))
    assert recorded.causal and bool(recorded.bottom_right) == bool(live.bottom_right) == (not top_left)


@pytest.mark.L0
def test_a_moved_frost_plan_is_stale_not_priced():
    """Same leg, another FROST plan: the recorded timing no longer prices it, whichever leg was faster."""
    by_class = {k: v[:1] for k, v in list(_selected("L0").items())[:4]}
    moved = score(by_class, leg=lambda facts, direction: ("frost", "another_engine[SPLIT_KV=3]"))
    assert all(len(stale) == 1 and not over for (_, _, over, stale) in moved.values())
    kept = {k: [dict(c, plan="another_engine[SPLIT_KV=3]") for c in v] for k, v in by_class.items()}
    assert all(not stale for (*_, stale) in score(kept, leg=lambda facts, direction: ("frost", "another_engine[SPLIT_KV=3]")).values())


@pytest.mark.L0
def test_a_frost_plan_that_moves_only_its_scheduler_is_stale():
    cell = next(c for c in _fixture()["cells"] if "SCHED_POLICY=" in (c["plan"] or ""))
    name, _, knobs = cell["plan"].partition("[")
    moved = ";".join(f"SCHED_POLICY={int(v) + 1}" if k == "SCHED_POLICY" else f"{k}={v}" for k, v in (x.split("=") for x in knobs.rstrip("]").split(";")))
    _, _, over, stale = score({"c": [cell]}, leg=lambda facts, direction: ("frost", f"{name}[{moved}]"))["c"]
    assert len(stale) == 1 and not over


@pytest.mark.L0
def test_a_backend_verdict_with_a_moved_frost_plan_is_due_a_reprice():
    by_class = {k: v[:1] for k, v in list(_selected("L0").items())[:4]}
    assert len(reprice_due(by_class, leg=lambda facts, direction: ("backend", "another_engine[SPLIT_KV=3]"))) == len(by_class)
    kept = {k: [dict(c, plan="another_engine[SPLIT_KV=3]") for c in v] for k, v in by_class.items()}
    assert not reprice_due(kept, leg=lambda facts, direction: ("backend", "another_engine[SPLIT_KV=3]"))
    assert not reprice_due(by_class, leg=lambda facts, direction: ("frost", "another_engine[SPLIT_KV=3]"))


@pytest.mark.L0
def test_stale_cells_carry_no_weight_in_the_pooled_geomean():
    selected = {"priced": [None] * 98, "stale": [None] * 2}
    report = {"priced": (1.051, 1.051, [], []), "stale": (1.0, 1.0, [], [None, None])}
    assert _pooled(selected, report) == pytest.approx(1.051)


# FROST plan vs the best FROST plan. ``frost_plan_cells.json.gz`` (built by ``benchmark/placement_gen/frost_plan_cells.py``) holds
# study-lattice cells, not nightly ones: every FROST plan a first-K study timed on the same inputs, as ratios to the cell's fastest
# (``plans``), on the board, cuDNN and frontend commit each cell names. The default's first FROST plan is priced from ``plans``
# whatever the verdict, so a FROST default that runs a slower FROST plan shows here even where placement_cells/ cannot see it.
# ``base`` is that regret at the fixture's freeze: every cell stays within max(CELL_BOUND, base), every class's geomean within
# max(CLASS_GEOMEAN_BOUND, its base geomean). A first plan the cell did not time is unpriced; past FROST_UNPRICED_BOUND, rebuild.
FROST_FIXTURE = os.path.join(os.path.dirname(__file__), "frost_plan_cells.json.gz")
FROST_UNPRICED_BOUND = 0.05  # study lattices sit at the boundaries heuristics changes move, so more plans move than on the nightly


@functools.lru_cache(maxsize=1)
def _frost_fixture():
    with gzip.open(FROST_FIXTURE, "rt") as fh:
        return json.load(fh)


def frost_plan_class(cell):
    f = cell["facts"]
    phase = "q1" if f["s_q"] == 1 else "mtp" if f["s_q"] <= 16 else "prefill"
    layout = "thd_paged" if f.get("thd") and f.get("has_paged_kv") else "paged" if f.get("has_paged_kv") else "thd" if f.get("thd") else "dense"
    precision = "fp8" if f.get("is_fp8") or f.get("is_mxfp8") else "16bit"
    return (cell["board"], phase, layout, precision)


def score_frost_plans(cells, leg=first_leg):
    """(geomean regret, base geomean on the same cells, worst regret, cells over their bound, unpriced cells)."""
    regrets, bases, over, unpriced = [], [], [], []
    for cell in cells:
        _, plan = leg(_facts(cell["facts"]), cell["dir"])
        if plan not in cell["plans"]:
            unpriced.append((plan, _shape(cell)))
            continue
        regret = cell["plans"][plan]
        regrets.append(regret)
        bases.append(cell["base"])
        if regret > max(CELL_BOUND, cell["base"]) * (1 + 1e-9):
            over.append((regret, cell["base"], plan, _shape(cell)))
    return (_geomean(regrets) if regrets else 1.0), (_geomean(bases) if bases else 1.0), max(regrets, default=1.0), over, unpriced


@pytest.mark.L0
def test_default_frost_plan_is_near_the_best_timed_frost_plan():
    by = defaultdict(list)
    for cell in _frost_fixture()["cells"]:
        by[frost_plan_class(cell)].append(cell)
    report = {k: score_frost_plans(v) for k, v in sorted(by.items())}
    print("\n".join(f"{str(k):<44} {len(by[k]):5d} {g:7.4f} {b:7.4f} {w:6.3f} {len(u):4d}" for k, (g, b, w, _, u) in report.items()))
    unpriced = [u for (*_, us) in report.values() for u in us]
    n = sum(map(len, by.values()))
    assert len(unpriced) <= FROST_UNPRICED_BOUND * n, (
        f"{len(unpriced)} of {n} cells run a first FROST plan their study did not time; rebuild the fixture "
        f"(benchmark/placement_gen/frost_plan_cells.py): {unpriced[:20]}"
    )
    over = {k: o for k, (*_, o, _) in report.items() if o}
    assert not over, f"cells whose first FROST plan is slower than max({CELL_BOUND}, its frozen regret): {over}"
    bad = {k: (round(g, 4), round(b, 4)) for k, (g, b, *_) in report.items() if g > max(CLASS_GEOMEAN_BOUND, b) * (1 + 1e-9)}
    assert not bad, f"class geomean regret above max({CLASS_GEOMEAN_BOUND}, its frozen geomean): {bad}"


@pytest.mark.L0
def test_frost_plan_fixture_is_well_formed():
    data = _frost_fixture()
    assert data["cells"] and "not nightly" in data["meta"]["source"]
    for cell in data["cells"]:
        board = data["meta"]["boards"][cell["board"]]
        assert list(cell["facts"]["device_cc"]) == board["cc"] and cell["facts"]["device_sm_count"] == board["sms"]
        assert _BACKEND_RE.match(cell["backend"]) and _FE_RE.match(cell["fe"]) and cell["study"]
        assert len(cell["plans"]) >= 2 and min(cell["plans"].values()) == 1 and cell["base"] in cell["plans"].values()


@pytest.mark.L0
def test_a_first_frost_plan_the_study_did_not_time_is_unpriced():
    cells = _frost_fixture()["cells"][:3]
    *_, over, unpriced = score_frost_plans(cells, leg=lambda facts, direction: ("frost", "another_engine[SPLIT_KV=3]"))
    assert len(unpriced) == 3 and not over
    slowest = lambda facts, direction, c=cells[0]: ("frost", max(c["plans"], key=c["plans"].get))  # noqa: E731
    _, _, worst, *_ = score_frost_plans(cells[:1], leg=slowest)
    assert worst == max(cells[0]["plans"].values())
