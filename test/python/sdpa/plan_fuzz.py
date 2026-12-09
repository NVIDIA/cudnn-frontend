# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Random-plan axis of the MHAS random sweeps (forward).

A drawn case serves the graph with one random advertised plan instead of the heuristic walk: either an entry of the
graph's heuristic list, or a FROST forward engine with a random knob set over its heuristic knobs. The draw comes from
its own stream (``draw_axes``), never from the sweep's geometry or data RNG, so a case that does not draw the axis runs
exactly as before.

A drawn plan that declines the graph (``engines.base.decline_types()``) is outside its envelope: draw again, and after
``ATTEMPTS`` declines fall back to the heuristic walk. Any other build error propagates and fails the case. The served
choice is written to ``cfg.plan_pin``, so the repro line printed after it replays that plan.
"""

import os
import random

import cudnn

ATTEMPTS = 10
# A tuple of ints only: str hashes are salted per process, int tuples are not.
_SALT_PLAN = 0x6D686173

# Values a knob draw picks from. A value outside an engine's domain is a typed decline, so one grid serves every row.
KNOB_GRID = {
    "SCHED_POLICY": (0, 1, 2),
    "TILE_M": (64, 128, 256),
    "TILE_N": (64, 128, 256),
    "TILE_CGA_M": (1, 2),
    "PACK_GQA": (0, 1),
    "SPLIT_KV": (1, 2, 3, 4, 8),
    "SWAP_AB": (0, 1),
    "CLUSTER_K_REDUCE": (0, 1),
    "KV_CHUNK_SPLIT": (0, 1),
    "SPLIT_KV_RUNTIME": (0, 1),
}


def plan_probability():
    return float(os.environ.get("MHAS_FUZZ_PLAN_P", "0.25"))


def draw_axes(cfg, test_no):
    """Draw this case's fuzz axes from a stream keyed on ``test_no`` alone. Forward (inference) cases without an
    explicit pin only."""
    rng = random.Random(hash((tuple(test_no), _SALT_PLAN)))
    if cfg.is_infer and not cfg.plan_pin and rng.random() < plan_probability():
        cfg.fuzz_plan_seed = rng.randint(1, 2**31 - 1)


def _knob_overrides(rng):
    members = rng.sample(sorted(KNOB_GRID), rng.randint(1, 3))
    return {m: rng.choice(KNOB_GRID[m]) for m in members}


def _heuristic_knobs(graph, n_heur):
    """{engine_id: {knob member name: int}} of the first heuristic entry of each engine (index < n_heur only: plans
    appended by earlier draws are not a base)."""
    out = {}
    for index in range(n_heur):
        try:
            engine_id, knobs = graph.get_engine_and_knobs_at_index(index)
        except NotImplementedError:
            continue
        out.setdefault(engine_id, {cudnn.knob_type(int(k)).name: int(v) for k, v in knobs.items()})
    return out


def _candidate(rng, graph, n_heur, offered, owners, base):
    """One pin: ``{"index", "name"}`` for a heuristic entry, or ``{"engine", "knobs", "exact"}`` for a FROST knob draw
    over that engine's heuristic knobs (the full set, so a replay does not depend on the list it lands in)."""
    engines = sorted(offered if owners is None else set(owners) & set(offered))
    if owners is None and (not engines or rng.random() < 0.5):
        index = rng.randrange(n_heur)
        # The heuristic list depends on the FROST opt-in; the pin records it so test_repro can restore it.
        frost = os.environ.get("CUDNN_FRONTEND_ENABLE_FROST_ENGINES") == "1"
        return {"index": index, "name": graph.get_plan_name_at_index(index), "frost": frost}
    if not engines:
        return None
    engine = rng.choice(engines)
    return {"engine": engine, "knobs": {**base.get(offered[engine], {}), **_knob_overrides(rng)}, "exact": True}


def fuzz_plan(graph, cfg, apply_pin):
    """Select and build one random plan on a planned graph; ``apply_pin(graph, cfg)`` applies ``cfg.plan_pin``.
    Returns with the plan built, or raises the walk's own decline when no plan serves the graph."""
    from cudnn.engines.base import decline_types
    from cudnn.engines.manifest import MANIFEST

    rng = random.Random(cfg.fuzz_plan_seed)
    n_heur = graph.get_execution_plan_count()
    family = next(f for f in MANIFEST if f.name == "frost_sdpa_fwd")
    offered = family.offered_ids(graph)
    owners = getattr(cfg, "fuzz_plan_owners", None)
    base = _heuristic_knobs(graph, n_heur)
    for _ in range(ATTEMPTS):
        pin = _candidate(rng, graph, n_heur, offered, owners, base)
        if pin is None:
            break
        cfg.plan_pin = pin
        try:
            apply_pin(graph, cfg)
            graph.check_support()
            graph.build_plans()
        except decline_types() as e:
            print(f"@@@@ fuzz plan declined: {pin}: {str(e)[:160]}")
            cfg.plan_pin = None
            continue
        print(f"@@@@ fuzz plan: {graph.get_plan_name_at_index(graph._plan_index)} (plan_pin={pin})")
        # test_repro replays the pin, not the draw (the draw depends on the calling sweep's owner restriction).
        seed, cfg.fuzz_plan_seed = cfg.fuzz_plan_seed, None
        print("@@@@ repro of the served plan:")
        print(cfg.to_repro_cmd(os.path.join(os.path.dirname(__file__), "graph", "test_mhas_v2.py")))
        cfg.fuzz_plan_seed = seed
        return
    # Nothing drawn served the graph: walk the heuristic list as an unfuzzed case would.
    print("@@@@ fuzz plan: fallback to the heuristic walk")
    cfg.plan_pin = None
    last = None
    for index in range(n_heur):
        graph.select_plan(index)
        try:
            graph.check_support()
            graph.build_plans()
            return
        except decline_types() as e:
            last = e
    raise cudnn.cudnnGraphNotSupportedError(f"no plan in the heuristic list serves the graph: {last}")
