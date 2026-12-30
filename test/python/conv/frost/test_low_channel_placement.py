# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Low-channel candidate transport and conservative placement properties."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from low_channel_test_utils import facts_for, graph_for
from cudnn.conv.frost.low_channel_configs import PREFETCH, WINDOW, TCGEN_FLAT, TCGEN_ROW, SELECTOR


@pytest.mark.L0
def test_mocked_choices_preserve_order_and_backend_separator(monkeypatch):
    from cudnn.conv.frost import fprop_heuristics, placement
    from cudnn.engines import manifest
    from cudnn.engines.base import PlanConfig
    from cudnn.engines.heuristics import BACKEND, is_backend_block

    choices = [WINDOW, PREFETCH, TCGEN_ROW]
    seen = []
    engine = SimpleNamespace(name="conv_low_channel", engine_id=20803, selector=SimpleNamespace(candidates=lambda f: seen.append(f) or choices))
    monkeypatch.setattr(manifest, "engine_for_id", lambda identity: engine if identity == engine.engine_id else None)
    monkeypatch.setattr(placement, "position", lambda name, facts, config: placement.LEAD if config == choices[0] else placement.TRAIL)
    facts = fprop_heuristics.analyze_facts(graph_for())
    facts = replace(facts, conv2d=replace(facts.require_2d(), device_cc=(10, 0)))
    result = fprop_heuristics.propose("A", facts, {engine.name: engine.engine_id})
    assert result == [PlanConfig(20803, choices[0]), BACKEND, *(PlanConfig(20803, c) for c in choices[1:])]
    assert seen == [facts.require_2d()]
    assert sum(is_backend_block(plan) for plan in result) == 1


@pytest.mark.L0
@pytest.mark.parametrize("cc", [(10, 0), (10, 3), (10, 7)])
@pytest.mark.parametrize("ci,co", [(3, 6), (4, 16), (8, 32), (16, 64), (32, 32)])
@pytest.mark.parametrize("n,h,w,r,stride", [(1, 48, 65, 3, 1), (2, 96, 128, 7, 2), (8, 272, 256, 7, 1)])
def test_only_first_legal_candidate_can_lead(cc, ci, co, n, h, w, r, stride):
    from cudnn.conv.frost import placement

    facts = replace(facts_for(ci=ci, co=co, n=n, h=h, w=w, r=r, stride=stride), device_cc=cc)
    choices = SELECTOR.candidates(facts)
    assert 2 <= len(choices) <= 4 and len(choices) == len(set(choices))
    for config in choices:
        SELECTOR.validate(facts, config)
    verdicts = [placement.position("conv_low_channel", facts, config) for config in choices]
    assert all(verdict == placement.TRAIL for verdict in verdicts[1:])
    assert verdicts[0] in (placement.LEAD, placement.TRAIL)


@pytest.mark.L0
@pytest.mark.parametrize("geometry", [{"ci": 32}, {"h": 32}, {"w": 289}, {"ci": 3}, {"co": 8}])
def test_unmeasured_or_upper_channel_regions_trail(geometry):
    from cudnn.conv.frost import placement

    facts = facts_for(**(dict(n=2, ci=8, co=32, h=96, w=96) | geometry))
    for config in SELECTOR.candidates(facts):
        assert placement.position("conv_low_channel", facts, config) == placement.TRAIL


@pytest.mark.L0
@pytest.mark.parametrize("cc", [(10, 0), (10, 7)])
@pytest.mark.parametrize(
    "config,geometry",
    [
        (WINDOW, dict(r=3)),
        (PREFETCH, dict(r=7)),
        (TCGEN_FLAT, dict(r=7, ci=16, n=8, h=192, w=192)),
        (TCGEN_ROW, dict(r=7, ci=16, co=64, n=8, h=192, w=192)),
    ],
    ids=["window", "prefetch", "tcgen-flat", "tcgen-row"],
)
def test_fitted_pick_can_lead(monkeypatch, cc, config, geometry):
    from cudnn.conv.frost import placement

    facts = replace(facts_for(**(dict(n=2, ci=8, co=32, h=96, w=96) | geometry)), device_cc=cc)
    SELECTOR.validate(facts, config)
    # Pin the chooser's result, not a workload's measured winning kernel.
    monkeypatch.setattr(placement, "choose_low_channel", lambda facts: [config])
    assert placement.position("conv_low_channel", facts, config) == placement.LEAD


@pytest.mark.L0
@pytest.mark.parametrize("cc", [(10, 0), (10, 7)])
@pytest.mark.parametrize("axis,inside,outside", [("ci", 16, 20), ("h", 48, 47), ("co", 16, 8)])
def test_placement_boundaries(cc, axis, inside, outside):
    from cudnn.conv.frost import placement

    for value, expected in ((inside, placement.LEAD), (outside, placement.TRAIL)):
        facts = replace(facts_for(**(dict(n=2, ci=8, co=32, h=96, w=96) | {axis: value})), device_cc=cc)
        choices = SELECTOR.candidates(facts)
        assert placement.position("conv_low_channel", facts, choices[0]) == expected


@pytest.mark.L0
@pytest.mark.parametrize("r,ci,co,n,h", [(3, 8, 32, 2, 96), (7, 8, 32, 2, 96), (7, 16, 32, 8, 192), (7, 16, 64, 8, 192)])
def test_sm103_keeps_candidates_but_trails(r, ci, co, n, h):
    from cudnn.conv.frost import placement

    sm100 = replace(facts_for(r=r, ci=ci, co=co, n=n, h=h, w=h), device_cc=(10, 0))
    sm103 = replace(sm100, device_cc=(10, 3))
    assert SELECTOR.candidates(sm103) == SELECTOR.candidates(sm100)
    assert placement.position("conv_low_channel", sm100, SELECTOR.candidates(sm100)[0]) == placement.LEAD
    for config in SELECTOR.candidates(sm103):
        assert placement.position("conv_low_channel", sm103, config) == placement.TRAIL


@pytest.mark.L0
@pytest.mark.parametrize("cc", [(10, 0), (10, 3), (10, 7)])
@pytest.mark.parametrize(
    "geometry",
    [dict(r=3, ci=8), dict(r=7), dict(r=7, h=192, w=192), dict(r=7, co=64), dict(r=7, ci=20)],
    ids=["window", "short-per-sample", "large-per-sample", "row-local", "upper-channel"],
)
def test_batch_size_preserves_candidate_order_and_placement(cc, geometry):
    from cudnn.conv.frost import placement

    records = []
    for n in (1, 2, 8, 9, 32):
        facts = replace(facts_for(**(dict(n=n, ci=16, co=32, h=96, w=96) | geometry)), device_cc=cc)
        choices = SELECTOR.candidates(facts)
        records.append((choices, [placement.position("conv_low_channel", facts, config) for config in choices]))
    assert all(record == records[0] for record in records[1:])
