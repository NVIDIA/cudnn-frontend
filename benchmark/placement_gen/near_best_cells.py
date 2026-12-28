# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the recorded-cell fixture of ``test/python/sdpa/frost/test_placement_near_best.py`` from nightly runs.

    python benchmark/placement_gen/near_best_cells.py extract <board>=<run dir>,<cc>,<sm count> [...] --out cells.json
    python benchmark/placement_gen/near_best_cells.py verdicts <cells.json> --out verdicts.json   # in the tree under test
    python benchmark/placement_gen/near_best_cells.py study <study.json> [...] --out study_cells.json      # in the tree under test
    python benchmark/placement_gen/near_best_cells.py freeze <cells.json> <board>=<verdicts.json> [...] --studies study_cells.json --out fixture.json.gz
    python benchmark/placement_gen/near_best_cells.py publish fixture.json.gz --out <shard dir> --private private_cells.json.gz
    python benchmark/placement_gen/near_best_cells.py shard <fixture.json.gz or shard dir> --out <shard dir> [--base <its base>]

``extract`` reads a nightly run's 16-bit inference rows and training fwd / bwd rows that timed all three legs (``cudnn``
backend only, ``cudnn_oss`` FROST only, ``cudnn_auto`` default dispatch) and maps each case to graph facts with the
study adapters in ``gen.py``. ``verdicts`` prints, per cell, which leg the default dispatch of the importable ``cudnn``
runs first (``frost`` / ``backend``). ``freeze`` keeps the cells whose verdict at the nightly's own commit reproduces the
leg the nightly's default measured; a cell that does not is an offline fact gap, not a placement decision. Each kept
cell prices a FROST verdict at the default's own FROST time when the nightly default ran FROST, else at ``cudnn_oss``.
``publish`` writes the checked-in fixture: cells of ``PUBLIC_CC`` parts only, without suite (model) names, timings as
ratios to the cell's faster leg. Cells of other parts go to the private file, which stays off the public tree.

The checked-in fixture is ``test/python/sdpa/frost/placement_cells/``: one JSON-lines shard per board and per study, its
meta on the first line, one cell per line with sorted keys, lines in ``_cell_order`` (see ``read_fixture`` in the test).
``shard X --out DIR`` rewrites DIR as X's shards. ``shard X --base B --out DIR`` instead applies the cell and meta edits that
turn B into X onto DIR, so a branch whose edits were made on an older fixture (for example one ``.json.gz``) can carry them
onto the current shards; it refuses when DIR no longer holds a cell the edits remove or replace.

Every cell carries ``backend`` (the cuDNN version its backend leg was timed on) and ``fe`` (the frontend commit whose
default FROST plan its FROST leg prices): a nightly's from its ``gpu_info.json``, a study's from the study JSON's
``backend`` and the tree under test. A re-price that re-times a leg updates them.
"""

from __future__ import annotations

import argparse
import collections
import csv
import dataclasses
import glob
import gzip
import json
import math
import os
import re
import sys

csv.field_size_limit(1 << 30)
_HERE = os.path.dirname(os.path.abspath(__file__))
_LEGS = ("cudnn", "cudnn_oss", "cudnn_auto")
_INF_KEY = (
    "config_name",
    "model_name",
    "phase",
    "data_type",
    "kv_cache_dtype",
    "batch_size",
    "q_tokens",
    "kv_len",
    "num_q_heads",
    "num_kv_heads",
    "head_dim_qk",
    "head_dim_vo",
    "sliding_window_size",
    "page_size",
    "kv_layout",
    "kv_min_fill",
    "attn_mask",
    "has_sink",
    "q_min_fill",
    "cudnn_total_q",
)
_TRAIN_KEY = (
    "config_name",
    "data_type",
    "attn_mask",
    "batch_size",
    "q_seqlen",
    "kv_seqlen",
    "num_q_heads",
    "num_kv_heads",
    "head_dim_qk",
    "head_dim_vo",
    "sliding_window_size",
    "layout",
    "thd_min_fill",
    "profile_pass",
    "deterministic_bwd",
)
_HALF = {"bfloat16": "bf16", "float16": "f16"}
# Keys of the captured FP8 / MXFP8 / FP8-KV harness facts (``--fp8-facts``: one JSON line per row, {"key": [...], "facts": {...}}).
_CAP_INF_KEY = _INF_KEY[:-1]
_CAP_TR_KEY = ("model_name",) + _TRAIN_KEY[:10] + ("profile_pass", "deterministic_bwd", "sliding_window_size", "layout", "thd_min_fill")


def _ran_frost(detail: str) -> bool:
    return any(t in (detail or "") for t in ("sdpa_fwd", "sdpa_bwd"))


def _window(w):
    return int(float(w)) if w not in (None, "", "None", "0", "-1", "0.0", "-1.0") else None


def _legs(rows):
    """{case key: {leg: (ms, detail)}} for keys whose three legs all succeeded once."""
    seen = collections.defaultdict(lambda: collections.defaultdict(list))
    for key, r in rows:
        if r.get("backend") in _LEGS and r.get("success") in ("True", "true", "1"):
            try:
                ms = float(r["time_ms"])
            except (TypeError, ValueError):
                continue
            if ms > 0:
                seen[key][r["backend"]].append((ms, r.get("backend_detail") or ""))
    return {k: {leg: v[0] for leg, v in legs.items()} for k, legs in seen.items() if all(len(legs.get(leg, ())) == 1 for leg in _LEGS)}


def _tensor_json(t, q_dtype):
    """[dims, strides] plus the dtype where it is not Q's and, for a ragged tensor, {"ragged": offset dtype, "mult": multiplier}."""
    out = [list(t.get_dim()), list(t.get_stride())]
    dtype = t.get_data_type() if hasattr(t, "get_data_type") else q_dtype
    if dtype is not None and dtype != q_dtype:
        out.append("dt:" + dtype.name)
    off = getattr(t, "ragged_offset", None)
    if off is not None:
        out.append({"ragged": "dt:" + off.get_data_type().name, "mult": int(t.get_ragged_offset_multiplier() or 1)})
    return out


def _facts_json(f) -> dict:
    """Non-default SdpaGraphFacts fields; dtypes by name, strides as a tuple."""
    from cudnn.sdpa.graph_analyzer import SdpaGraphFacts

    out = {}
    defaults = {fl.name: fl.default for fl in dataclasses.fields(SdpaGraphFacts)}
    for name, v in ((fl.name, getattr(f, fl.name)) for fl in dataclasses.fields(f)):
        if name.endswith("_t"):
            if v is not None:  # a tensor: its dims and strides when it has them, else only its presence
                # dims and strides when it has them (plus its dtype where that is not Q's), else only its presence
                out[name] = _tensor_json(v, f.dtype) if hasattr(v, "get_stride") else True
            continue
        if v == defaults.get(name, dataclasses.MISSING):
            continue
        if hasattr(v, "name") and type(v).__module__.startswith("cudnn"):
            v = "dt:" + v.name
        elif isinstance(v, tuple):
            v = list(v)
        out[name] = v
    return out


def _captured(paths):
    out = {}
    for path in paths:
        for line in open(path):
            r = json.loads(line)
            if r.get("facts"):
                out[json.dumps(r["key"])] = r["facts"]
    return out


def _facts_from_captured(raw, cc, sm):
    """A captured graph's facts moved to the board's device."""
    raw = dict(raw, device_cc=list(cc), device_sm_count=sm)
    return facts_from_json({k: v for k, v in raw.items() if not k.endswith("_t")})


def extract(boards, out, fp8_facts=()):
    sys.path.insert(0, _HERE)
    import gen  # noqa: E402

    cells = []
    meta = {}
    for spec in boards:
        board, rest = spec.split("=", 1)
        run, cc_s, sm = rest.split(",")
        cc = [int(x) for x in cc_s.split(".")]
        sm = int(sm)
        root = os.path.join(run, "freeclock")
        try:
            info = json.load(open(os.path.join(root, "gpu_info.json")))
        except (OSError, ValueError):
            info = {}
        meta[board] = dict(run=os.path.basename(run.rstrip("/")), fe_commit=info.get("fe_commit"), cc=cc, sm=sm)
        if not info.get("cudnn_full_version") or not info.get("fe_commit"):
            raise SystemExit(f"{board}: {root}/gpu_info.json records no cudnn_full_version / fe_commit; a cell needs both")
        prov = dict(backend=info["cudnn_full_version"], fe=info["fe_commit"][:10])
        captured = _captured(fp8_facts) if fp8_facts else {}
        inf_rows, train_rows, fp8_rows = [], [], []
        for path in glob.glob(os.path.join(root, "**", "*.csv"), recursive=True):
            rel = os.path.relpath(path, root)
            if rel.startswith("linear_attention"):
                continue
            with open(path, newline="") as fh:
                for r in csv.DictReader(fh):
                    if rel.startswith("inference" + os.sep):
                        if _HALF.get(r.get("data_type")) and r.get("kv_cache_dtype") in (r.get("data_type"), "", None):
                            inf_rows.append(((rel.split(os.sep)[1],) + tuple(r.get(k) or "" for k in _INF_KEY), r))
                        elif captured and r.get("data_type") == "bfloat16" and r.get("kv_cache_dtype") == "fp8_e4m3":
                            fp8_rows.append(((rel.split(os.sep)[1], json.dumps(["inf"] + [r.get(x) for x in _CAP_INF_KEY])), r))
                    elif "profile_pass" in r and _HALF.get(r.get("data_type")) and "attn_mask" in r:
                        train_rows.append(((rel.split(os.sep)[0],) + tuple(r.get(k) or "" for k in _TRAIN_KEY), r))
                    elif captured and "profile_pass" in r and r.get("data_type") in ("fp8", "mxfp8"):
                        fp8_rows.append(((rel.split(os.sep)[0], json.dumps(["tr"] + [r.get(x) for x in _CAP_TR_KEY])), r))
        n0 = len(cells)
        for key, legs in sorted(_legs(inf_rows).items()):
            d = dict(zip(_INF_KEY, key[1:]))
            layout = d["kv_layout"] or "dense"
            context_paged = d["phase"] == "context" and layout == "paged"
            c = dict(
                b=int(d["batch_size"]),
                q=int(d["q_tokens"]),
                kv=int(d["kv_len"]),
                hq=int(d["num_q_heads"]),
                hkv=int(d["num_kv_heads"]),
                d_qk=int(d["head_dim_qk"]),
                d_v=int(d["head_dim_vo"] or d["head_dim_qk"]),
                mask={"no_mask": "none", "top_left": "top_left", "bottom_right": "bottom_right"}.get(d["attn_mask"], "causal"),
                layout=layout,
                page=int(float(d["page_size"] or 16)),
                window=_window(d["sliding_window_size"]),
                sink=d["has_sink"] in ("True", "true"),
                fill=float(d["kv_min_fill"] or 1),
                qfill=float(d["q_min_fill"] or 1),
                total_q=d["cudnn_total_q"] or "exact",
                phase="context",
            )
            s = dict(device_cc=cc, dtype=_HALF[d["data_type"]], device_sm_count=sm)
            try:
                f = gen.ADAPTERS["inference_context"](c, s) if context_paged else gen.ADAPTERS["inference"](c, s)
            except Exception as ex:  # an adapter that cannot express the case: not a fixture cell
                print("skip", board, key, type(ex).__name__, ex, file=sys.stderr)
                continue
            f = dataclasses.replace(f, device_sm_count=sm)
            cells.append(_cell(board, "fwd", "inference/" + key[0], d["phase"], f, legs, prov))
        for key, legs in sorted(_legs(train_rows).items()):
            d = dict(zip(_TRAIN_KEY, key[1:]))
            fill = float(d["thd_min_fill"] or 1.0)
            b, q, kv = int(d["batch_size"]), int(d["q_seqlen"]), int(d["kv_seqlen"])
            g = dict(
                b=b,
                s=q,
                hq=int(d["num_q_heads"]),
                hkv=int(d["num_kv_heads"]),
                d_qk=int(d["head_dim_qk"]),
                d_v=int(d["head_dim_vo"]),
                layout=d["layout"],
                mask=d["attn_mask"],
                window=_window(d["sliding_window_size"]),
                fill=fill,
                det=d["deterministic_bwd"] in ("True", "true"),
            )
            f = gen.ADAPTERS["training"](g, dict(device_cc=cc, dtype=_HALF[d["data_type"]]))
            bwd = d["profile_pass"] == "bwd"
            tk = None if not f.thd else (b * kv if fill >= 1.0 else int(b * kv * (1 + fill) / 2))
            f = dataclasses.replace(
                f,
                s_kv=kv,
                bottom_right=d["attn_mask"] == "bottom_right",
                device_sm_count=sm,
                max_total_seq_len_kv=tk,
                is_backward=bwd,
                deterministic=bwd and g["det"],
            )
            cells.append(_cell(board, "bwd" if bwd else "fwd", "training/" + key[0], "train", f, legs, prov))
        missing = 0
        for (suite, ckey), legs in sorted(_legs(fp8_rows).items()):
            raw = captured.get(ckey)
            if raw is None:
                missing += 1
                continue
            f = _facts_from_captured(raw, cc, sm)
            inference = ckey.startswith('["inf"')
            direction = "bwd" if f.is_backward else "fwd"
            cells.append(_cell(board, direction, ("inference/" if inference else "training/") + suite, "fp8", f, legs, prov))
        print(board, meta[board], len(cells) - n0, "cells;", missing, "FP8 rows without captured facts", file=sys.stderr)
    json.dump(dict(meta=meta, cells=cells), open(out, "w"))


def _tensors(f):
    """The harness's operands (``gen.harness_operands``)."""
    if _HERE not in sys.path:
        sys.path.insert(0, _HERE)
    import gen  # noqa: E402

    return gen.harness_operands(f)


def _cell(board, direction, suite, phase, f, legs, prov):
    f = _tensors(dataclasses.replace(f, backend_lead_engine=lead_engine(legs["cudnn"][1])))
    return dict(
        **prov,
        board=board,
        dir=direction,
        suite=suite,
        phase=phase,
        facts=_facts_json(f),
        be=legs["cudnn"][0],
        oss=legs["cudnn_oss"][0],
        au=legs["cudnn_auto"][0],
        dflt="frost" if _ran_frost(legs["cudnn_auto"][1]) else "backend",
        oss_plan=plan_signature(legs["cudnn_oss"][1]),
    )


def _tensor_from_json(v, q_dtype):
    """The operand :func:`_tensor_json` recorded: geometry, dtype, and the ragged offset's dtype and multiplier when present."""
    from types import SimpleNamespace

    import cudnn

    extra = v[2:]
    dtype = next((getattr(cudnn.data_type, x[3:]) for x in extra if isinstance(x, str)), q_dtype)
    t = SimpleNamespace(get_dim=lambda d=tuple(v[0]): d, get_stride=lambda s=tuple(v[1]): s, get_data_type=lambda t=dtype: t)
    ragged = next((x for x in extra if isinstance(x, dict)), None)
    if ragged is not None:
        t.ragged_offset = SimpleNamespace(get_data_type=lambda r=getattr(cudnn.data_type, ragged["ragged"][3:]): r)
        t.get_ragged_offset_multiplier = lambda m=ragged["mult"]: m
    return t


def facts_from_json(kw):
    """SdpaGraphFacts from :func:`_facts_json` output, dropping fields the importable tree does not know."""
    from types import SimpleNamespace

    import cudnn
    from cudnn.sdpa.graph_analyzer import SdpaGraphFacts

    names = {fl.name for fl in dataclasses.fields(SdpaGraphFacts)}
    q_dtype = getattr(cudnn.data_type, kw["dtype"][3:])
    out = {}
    for k, v in kw.items():
        if k.endswith("_t"):
            out[k] = _tensor_from_json(v, q_dtype) if isinstance(v, list) else SimpleNamespace()
            continue
        if k not in names:
            continue
        if isinstance(v, str) and v.startswith("dt:"):
            v = getattr(cudnn.data_type, v[3:])
        elif isinstance(v, list):
            v = tuple(v)
        out[k] = v
    return SdpaGraphFacts(**out)


_SIG = (
    ("SPLIT_KV", "split_kv"),
    ("TILE_M", "tile_m"),
    ("TILE_N", "tile_n"),
    ("PACK_GQA", "pack_gqa"),
    ("TILE_CGA_M", "cga"),
    ("SCHED_POLICY", "sched_policy"),
)


_BACKEND_ENGINE = re.compile(r"(?:^|plan=)eng(\d+)")


def lead_engine(detail):
    """Engine id of the backend leg's plan (``plan=engN_...``): the ``backend_lead_engine`` fact ``rank`` gives placement.
    None when the leg recorded no plan."""
    m = _BACKEND_ENGINE.search(detail or "")
    return int(m.group(1)) if m else None


def plan_signature(detail: str) -> str:
    """``engine[SPLIT_KV=..;TILE_M=..;...]`` of a FROST leg's recorded plan (``backend_detail``)."""
    body = (detail or "").split("plan=")[-1].split(" resolved")[0].strip()
    name, _, knobs = body.partition("[")
    kv = dict(p.strip().split("=", 1) for p in knobs.rstrip("]").replace(";", ",").split(",") if "=" in p)
    return name.strip() + "[" + ";".join(f"{k}={kv[k]}" for k, _ in _SIG if k in kv) + "]"


def first_leg(facts, direction):
    """(``frost`` / ``backend``, signature of the default's first FROST plan or None): which leg the default dispatch runs
    first for ``facts``, and which FROST plan it would run."""
    from cudnn.engines.heuristics import is_backend_block, is_last_resort
    from cudnn.engines.manifest import MANIFEST

    if direction == "fwd":
        from cudnn.sdpa.fwd import heuristics as H

        family = next(f for f in MANIFEST if f.name == "frost_sdpa_fwd")
    else:
        from cudnn.sdpa.bwd import heuristics as H

        family = next(f for f in MANIFEST if f.name == "frost_sdpa_bwd")
    offered = family.offered_ids()
    name = {v: k for k, v in offered.items()}
    plans = [p for p in H.propose("A", facts, offered) if not is_last_resort(p)]
    ours = next((p for p in plans if not is_backend_block(p)), None)
    sig = None
    if ours is not None:
        k = ours.knobs
        sig = name.get(ours.engine_id, str(ours.engine_id)) + "["
        sig += ";".join(f"{pub}={int(getattr(k, attr))}" for pub, attr in _SIG if getattr(k, attr, None) is not None) + "]"
    return ("frost" if plans and not is_backend_block(plans[0]) else "backend"), sig


def verdicts(cells_path, out):
    import cudnn
    from cudnn.frost import buffers

    os.environ.pop("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", None)
    buffers._cutedsl_has_sm107 = lambda: True
    res = []
    for c in json.load(open(cells_path))["cells"]:
        try:
            res.append(list(first_leg(facts_from_json(c["facts"]), c["dir"])))
        except Exception as ex:
            res.append(["ERR " + type(ex).__name__ + " " + str(ex)[:100], None])
    json.dump(dict(tree=os.path.dirname(os.path.dirname(cudnn.__file__)), verdicts=res), open(out, "w"))
    print(
        cudnn.__file__,
        len(res),
        "cells,",
        sum(v[0].startswith("ERR") for v in res),
        "errors",
        collections.Counter(v[0] for v in res).most_common(6),
        file=sys.stderr,
    )


_SM_BY_CC = {(8, 0): (108,), (8, 6): (72, 84), (8, 9): (142, 128), (9, 0): (132, 114, 78), (10, 0): (148, 152), (10, 3): (148, 152, 160)}
_SM_BY_CC.update({(10, 7): (224, 208, 212), (12, 0): (188, 170), (12, 1): (48,)})


def _facts_bias(c, st):
    """The SM90 additive-bias study's cases (``sm90_bias_fwd_20261123``): dense BSHD, a bias in the Q/K/V dtype shared over
    batch and heads or full, unmasked or causal on a square."""
    from types import SimpleNamespace

    import cudnn
    from cudnn.sdpa.graph_analyzer import SdpaGraphFacts

    dtype = cudnn.data_type.BFLOAT16 if c["dtype"] == "bf16" else cudnn.data_type.HALF
    batch, heads = {"shared": (1, 1), "batch": (c["b"], 1), "head": (1, c["hq"]), "full": (c["b"], c["hq"])}[c["bias"]]
    dims = (batch, heads, c["q"], c["kv"])
    strides = (dims[1] * dims[2] * dims[3], dims[2] * dims[3], dims[3], 1)
    bias = SimpleNamespace(get_dim=lambda: dims, get_stride=lambda: strides, get_data_type=lambda: dtype)
    return SdpaGraphFacts(
        b=c["b"],
        h_q=c["hq"],
        h_kv=c["hkv"],
        s_q=c["q"],
        s_kv=c["kv"],
        d_qk=c["d"],
        d_v=c["d"],
        dtype=dtype,
        causal=c["causal"],
        bottom_right=c["causal"],
        has_bias=True,
        bias_dtype=dtype,
        bias_t=bias,
        bias_dim=dims,
        bias_stride=strides,
        wants_stats=bool(c.get("stats")),
        device_cc=tuple(st["device_cc"]),
    )


def extract_studies(study_paths, out, per_entry=8):
    """Cells of the studies that produced ``placement_table`` entries: per entry the study owns, up to ``per_entry`` of its
    cells (the two nearest its threshold on each side, then spread over the feature). A study records no SM count, so the
    part's is the candidate whose plans reproduce the recorded FROST plans most often; a cell is kept only when develop's
    default runs the FROST plan the study timed (its price is current) and the timing part is pinned in its facts.

    ``fe`` is the frontend commit the study's FROST leg was timed on when the study JSON records it (``fe_timed``); a study
    without it gets the tree under test, which only confirmed the plan, and ``fe_timed`` false."""
    import random

    sys.path.insert(0, _HERE)
    import gen  # noqa: E402
    from cudnn.frost import buffers
    from cudnn.sdpa import placement_table as pt

    os.environ.pop("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", None)
    buffers._cutedsl_has_sm107 = lambda: True
    cells, report = [], {}
    replay = _tree_commit()
    for path in study_paths:
        st = json.load(open(path))
        if not st.get("backend"):
            raise SystemExit(f"{path}: a study JSON must record `backend`, the cuDNN version its legs were timed on")
        files = [f for k in ("train", "holdout") for f in ([st[k]] if isinstance(st.get(k), str) else list(st.get(k) or []))]
        files = [f for f in files if os.path.isfile(f)]
        recs = gen.load(files) if files else []
        direction = "bwd" if st["row"].startswith("sdpa_bwd") else "fwd"
        cc = tuple(st["device_cc"])

        def facts(rec, sm):
            f = (_facts_bias if st["adapter"] == "bias" else gen.study_adapter(st))(rec["cudnn"]["case"], st)
            f = dataclasses.replace(f, device_sm_count=sm, is_backward=direction == "bwd") if sm else f
            return _tensors(dataclasses.replace(f, backend_lead_engine=lead_engine(rec["cudnn"].get("plan"))))

        good = []
        for rec in recs:
            try:
                facts(rec, None)
                good.append(rec)
            except Exception:
                pass
        if not good:
            report[st["id"]] = "no cells"
            continue
        probe = random.Random(0).sample(good, min(150, len(good)))
        sms = [st["device_sm_count"]] if st.get("device_sm_count") else list(_SM_BY_CC.get(cc, (None,)))
        hits = {sm: sum(same_plan(first_leg(facts(r, sm), direction)[1], plan_signature(r["cudnn_oss"].get("plan"))) for r in probe) for sm in sms}
        sm = max(hits, key=hits.get)
        by_entry = collections.defaultdict(list)
        for rec in good:
            f = facts(rec, sm)
            e = pt.matched_entry(st["row"], f)
            if e is not None and e.study == st["id"]:
                by_entry[id(e)].append((pt.FEATURES[e.feature](f), e, rec, f))
        if not by_entry:  # a hand-rule (or superseded) study: spread over its class keys
            for rec in good:
                f = facts(rec, sm)
                # a feature no table class measures (an additive bias) has no class key: group on the coarse shape
                key = pt.class_key(st["row"], f) or ("unkeyed", f.d_qk, f.d_v, f.causal, f.has_paged_kv, f.s_q == 1, f.dtype)
                by_entry[key].append((pt.log2_work(f), None, rec, f))
            per_key = max(2, 64 // max(1, len(by_entry)))
            by_entry = {k: v for k, v in by_entry.items()}
        else:
            per_key = per_entry
        kept = 0
        for group in by_entry.values():
            group.sort(key=lambda x: x[0])
            e = group[0][1]
            pick = set()
            if e is not None and e.log2_work is not None:
                below = [i for i, x in enumerate(group) if x[0] < e.log2_work]
                above = [i for i, x in enumerate(group) if x[0] >= e.log2_work]
                pick |= set(below[-2:]) | set(above[:2])
            step = max(1, len(group) // per_key)
            pick |= set(range(0, len(group), step))
            pick |= {len(group) - 1}
            for i in sorted(pick)[: per_key + 4]:
                _, _, rec, f = group[i]
                verdict, sig = first_leg(f, direction)
                if not same_plan(sig, plan_signature(rec["cudnn_oss"].get("plan"))):
                    continue
                cells.append(
                    dict(
                        backend=st["backend"],
                        fe=st.get("fe") or replay,
                        fe_timed=bool(st.get("fe")),
                        board="study",
                        dir=direction,
                        suite="study/" + st["id"],
                        facts=_facts_json(f),
                        be=round(rec["cudnn"]["ms"], 5),
                        fr=round(rec["cudnn_oss"]["ms"], 5),
                        dflt=verdict,
                        plan=sig,
                    )
                )
                kept += 1
        report[st["id"]] = dict(sm=sm, plan_hits=hits, entries=len(by_entry), kept=kept)
        print(st["id"], report[st["id"]], file=sys.stderr)
    json.dump(dict(report=report, cells=cells, replay=replay), open(out, "w"))


def _tree_commit() -> str:
    """Short commit of the importable ``cudnn``'s checkout: the tree whose default FROST plans the study cells price."""
    import subprocess

    import cudnn

    root = os.path.dirname(os.path.abspath(cudnn.__file__))
    return subprocess.check_output(["git", "-C", root, "rev-parse", "--short=10", "HEAD"], text=True).strip()


def same_plan(a, b) -> bool:
    """Same engine, and every knob both signatures record agrees (a backward leg records no knobs)."""
    if a is None or b is None:
        return False
    (na, _, ka), (nb, _, kb) = a.partition("["), b.partition("[")
    da, db = (dict(x.split("=") for x in k.rstrip("]").split(";") if x) for k in (ka, kb))
    return _same_engine(na, nb) and all(da[k] == db[k] for k in da.keys() & db.keys())


def _same_engine(a, b) -> bool:
    """Equal names, or a row name an older study recorded (``sdpa_fwd_prefill_smXX``) against one of that row's
    implementation engines (``sdpa_fwd_smXX_*``), which develop reports instead."""
    if a == b:
        return True
    for row, engine in ((a, b), (b, a)):
        if row.startswith("sdpa_fwd_prefill_sm") and "_" not in row[len("sdpa_fwd_prefill_sm") :]:
            if engine.startswith("sdpa_fwd_sm" + row[len("sdpa_fwd_prefill_sm") :] + "_"):
                return True
    return False


def freeze(cells_path, verdict_paths, out, studies=None):
    data = json.load(open(cells_path))
    per_board = {}
    for p in verdict_paths:  # board=verdicts.json: the verdicts of the nightly's own commit for that board's cells
        board, path = p.split("=", 1)
        per_board[board] = json.load(open(path))["verdicts"]
    kept, dropped = [], collections.Counter()
    for i, c in enumerate(data["cells"]):
        v, sig = per_board[c["board"]][i]
        if v != c["dflt"]:
            dropped[(c["board"], "verdict not reproduced" if v in ("frost", "backend") else "error")] += 1
            continue
        if c["dflt"] == "frost":
            fr = c["au"]
        elif same_plan(sig, c["oss_plan"]):
            fr = c["oss"]
        else:  # cudnn_oss ran a FROST plan the default would not (an opt-in row, another split): FROST is unpriced
            dropped[(c["board"], "FROST plan unpriced")] += 1
            continue
        kept.append(
            dict(
                backend=c["backend"],
                fe=c["fe"],
                fe_timed=True,
                board=c["board"],
                dir=c["dir"],
                suite=c["suite"],
                facts=c["facts"],
                be=round(c["be"], 5),
                fr=round(fr, 5),
                dflt=c["dflt"],
                plan=sig,
            )
        )
    meta = dict(data["meta"], dropped={f"{b}: {why}": n for (b, why), n in sorted(dropped.items())})
    meta["studies"] = {}
    for path in studies or ():
        st = json.load(open(path))
        kept += st["cells"]
        meta.setdefault("study_replay", []).append(st["replay"])
        meta["studies"].update({k: dict(sm=v["sm"], cells=v["kept"]) for k, v in sorted(st["report"].items()) if isinstance(v, dict) and v["kept"]})
    with gzip.open(out, "wt") as fh:
        json.dump(dict(meta=meta, cells=kept), fh, separators=(",", ":"))
    print(len(kept), "kept;", dict(dropped), file=sys.stderr)


# Parts whose per-shape kernel timings may ship in the public tree (as ratios, without model names). Add a part only
# once it is released.
PUBLIC_CC = {(8, 0), (9, 0), (10, 0), (10, 3), (10, 7), (12, 0)}


REPLAY_SHARD = "study_replay.jsonl"


def _line(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def _cell_order(cell):
    """Lines sort by shape, then the rest of the cell: a re-priced cell keeps its place, so edits to different cells of
    one shard land on different lines."""
    return (_line(cell["facts"]), cell["dir"], cell["train"], cell["backend"], _line(cell))


def _shard_name(cell) -> str:
    return cell["study"] if cell["board"] == "study" else cell["board"]


def shard_files(data) -> dict:
    """``{file name: text}`` of the fixture ``data`` (``{"meta", "cells"}``) as shards. Each head records its shard's cell
    count (``cells``), which ``read_fixture`` checks, so a truncated shard fails to load."""
    meta = data["meta"]
    studies = meta.get("studies", {})
    boards = {k: v for k, v in meta.items() if k not in ("studies", "study_replay")}
    clash = set(studies) & (set(boards) | {REPLAY_SHARD[: -len(".jsonl")]})
    assert not clash, f"study names that are also board names: {clash}"
    by = collections.defaultdict(list)
    for c in data["cells"]:
        by[_shard_name(c)].append(c)
    unknown = set(by) - set(studies) - set(boards)
    assert not unknown, f"cells whose board or study has no meta: {unknown}"
    files = {}
    for name in sorted(set(by) | set(studies) | set(boards)):
        assert re.fullmatch(r"[A-Za-z0-9_.-]+", name), name
        head = dict(studies[name], study=name) if name in studies else dict(boards[name], board=name)
        head["cells"] = len(by[name])
        files[f"{name}.jsonl"] = "".join(_line(r) + "\n" for r in [head] + sorted(by[name], key=_cell_order))
    if meta.get("study_replay"):
        files[REPLAY_SHARD] = "".join(_line(r) + "\n" for r in sorted(set(meta["study_replay"])))
    return files


_HEAD_KEYS = {"board", "study", "cc", "sm", "cells"}


def _is_shard(path, name) -> bool:
    """Whether ``path`` is a shard this writer wrote: the replay shard holds only commit strings; any other is
    ``<name>.jsonl`` whose first line is a head (only head keys, one of ``board`` / ``study`` naming ``name``), not a cell."""
    try:
        with open(path) as fh:
            if name == REPLAY_SHARD:
                return all(isinstance(json.loads(line), str) for line in fh if line.strip())
            head = json.loads(fh.readline())
    except (OSError, ValueError):
        return False
    if not (name.endswith(".jsonl") and isinstance(head, dict) and set(head) <= _HEAD_KEYS and "cells" in head):
        return False
    return ("board" in head) != ("study" in head) and f"{head.get('board') or head.get('study')}.jsonl" == name


def write_shards(data, out_dir):
    """Rewrite ``out_dir`` as the shards of ``data``; a shard ``data`` no longer has is removed. Refuses, before touching
    anything, a fixture with no cells or a directory holding anything but shards."""
    if not data["cells"]:
        raise SystemExit("refusing to write a fixture with no cells")
    files = shard_files(data)
    present = sorted(os.listdir(out_dir)) if os.path.isdir(out_dir) else []
    foreign = [name for name in present if not _is_shard(os.path.join(out_dir, name), name)]
    if foreign:
        raise SystemExit(f"{out_dir} holds entries that are not fixture shards; move them first: {foreign[:10]}")
    os.makedirs(out_dir, exist_ok=True)
    for name in present:  # only entries checked above, never one that appeared since
        if name not in files:
            os.remove(os.path.join(out_dir, name))
    for name, text in files.items():
        with open(os.path.join(out_dir, name), "w") as fh:
            fh.write(text)
    print(out_dir, len(files), "shards,", len(data["cells"]), "cells", file=sys.stderr)


def read_fixture(path):
    """The test's reader (``test_placement_near_best.read_fixture``): one definition of the format's read side."""
    sys.path.insert(0, os.path.join(_HERE, "..", "..", "test", "python", "sdpa", "frost"))
    import test_placement_near_best as nb

    return nb.read_fixture(path)


def apply_edits(base, edited, current):
    """``current`` with the edits that turn ``base`` into ``edited``: cells (as lines, with multiplicity) removed or added,
    board and study meta replaced, added or dropped, replay commits added. Cell counts are not compared (the writer
    derives them). Raises on a removed cell ``current`` does not hold, on a board or study whose meta both sides changed,
    and on one both sides added."""
    lines = lambda d: collections.Counter(_line(c) for c in d["cells"])  # noqa: E731
    gone, new, have = lines(base) - lines(edited), lines(edited) - lines(base), lines(current)
    missing = gone - have
    if missing:
        raise SystemExit(f"{sum(missing.values())} cells the edits remove or replace are not in the current fixture (edited there too): {list(missing)[:5]}")
    cells = have - gone + new
    meta = json.loads(json.dumps(current["meta"]))
    uncounted = lambda v: None if v is None else {k: x for k, x in v.items() if k != "cells"}  # noqa: E731
    both = []
    for key in ("studies", None):
        old = base["meta"].get(key, {}) if key else {k: v for k, v in base["meta"].items() if k not in ("studies", "study_replay")}
        mine = edited["meta"].get(key, {}) if key else {k: v for k, v in edited["meta"].items() if k not in ("studies", "study_replay")}
        into = meta.setdefault("studies", {}) if key else meta
        for k in set(old) | set(mine):
            o, m, c = uncounted(old.get(k)), uncounted(mine.get(k)), uncounted(into.get(k))
            if o == m:
                continue
            if c not in (o, m) or (o is None and c is not None):
                both.append(k)  # the current fixture changed or added this board or study too (e.g. another branch's study)
            elif m is not None:
                into[k] = mine[k]
            else:
                into.pop(k, None)
    if both:
        raise SystemExit(f"boards or studies the edits change that the current fixture changed or added too: {sorted(both)}")
    replay = set(meta.get("study_replay", [])) | (set(edited["meta"].get("study_replay", [])) - set(base["meta"].get("study_replay", [])))
    if replay:
        meta["study_replay"] = sorted(replay)
    return {"meta": meta, "cells": [json.loads(line) for line in cells.elements()]}


def shard(src, out_dir, base=None):
    data = read_fixture(src)
    if not data["cells"]:
        raise SystemExit(f"{src} holds no fixture cells")
    if base is not None:
        data = apply_edits(read_fixture(base), data, read_fixture(out_dir))
    write_shards(data, out_dir)


def publish(frozen, out, private_out):
    data = json.load(gzip.open(frozen, "rt"))
    split = {True: [], False: []}
    for c in data["cells"]:
        best = min(c["be"], c["fr"])
        cell = dict(board=c["board"], dir=c["dir"], train=c["suite"].startswith("training/"), facts=c["facts"])
        if c["board"] == "study":
            cell["study"] = c["suite"].removeprefix("study/")
        cell.update(
            be=round(c["be"] / best, 4), fr=round(c["fr"] / best, 4), dflt=c["dflt"], plan=c["plan"], backend=c["backend"], fe=c["fe"], fe_timed=c["fe_timed"]
        )
        split[tuple(c["facts"]["device_cc"]) in PUBLIC_CC].append(cell)
    for public, path in ((True, out), (False, private_out)):  # public: a shard directory; private: one .json.gz
        cells = split[public]
        boards = {c["board"] for c in cells}
        studies = collections.Counter(c["study"] for c in cells if "study" in c)
        meta = {b: dict(cc=v["cc"], sm=v["sm"]) for b, v in data["meta"].items() if b in boards}
        meta["studies"] = {k: dict(sm=v["sm"], cells=studies[k]) for k, v in data["meta"].get("studies", {}).items() if studies[k]}
        if studies:
            meta["study_replay"] = data["meta"].get("study_replay", [])
        if public:
            write_shards(dict(meta=meta, cells=cells), path)
            continue
        with gzip.open(path, "wt") as fh:
            json.dump(dict(meta=meta, cells=cells), fh, separators=(",", ":"))
        print(path, len(cells), "cells", file=sys.stderr)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("boards", nargs="+")
    e.add_argument("--fp8-facts", nargs="*", default=(), help="captured FP8 / MXFP8 / FP8-KV harness facts (JSON lines)")
    e.add_argument("--out", required=True)
    v = sub.add_parser("verdicts")
    v.add_argument("cells")
    v.add_argument("--out", required=True)
    st = sub.add_parser("study")
    st.add_argument("studies", nargs="+")
    st.add_argument("--out", required=True)
    z = sub.add_parser("freeze")
    z.add_argument("cells")
    z.add_argument("verdicts", nargs="+")
    z.add_argument("--studies", nargs="*", help="study cells from the study command, appended as they are")
    z.add_argument("--out", required=True)
    pb = sub.add_parser("publish")
    pb.add_argument("frozen")
    pb.add_argument("--out", required=True)
    pb.add_argument("--private", required=True)
    sh = sub.add_parser("shard")
    sh.add_argument("src", help="a fixture: a shard directory or a .json.gz file")
    sh.add_argument("--out", required=True, help="the shard directory to write")
    sh.add_argument("--base", help="the fixture src was edited from: apply only those edits onto --out")
    a = p.parse_args()
    if a.cmd == "extract":
        extract(a.boards, a.out, a.fp8_facts)
    elif a.cmd == "study":
        extract_studies(a.studies, a.out)
    elif a.cmd == "publish":
        publish(a.frozen, a.out, a.private)
    elif a.cmd == "shard":
        shard(a.src, a.out, a.base)
    elif a.cmd == "verdicts":
        verdicts(a.cells, a.out)
    else:
        freeze(a.cells, a.verdicts, a.out, a.studies)


if __name__ == "__main__":
    main()
