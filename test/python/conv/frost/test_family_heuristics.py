# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Transport mocked choices and preserve the historical dense placement."""

from types import SimpleNamespace

import cudnn
import pytest

from cudnn.engines.base import PlanConfig
from cudnn.engines.engine_ids import FROST_CONV_ID_BASE
from cudnn.engines.heuristics import BACKEND, is_backend_block
from shared_engine_utils import make_graph

pytestmark = pytest.mark.L0


def test_legacy_default_stays_ahead_of_cudnn_even_when_2d_declines():
    from cudnn.conv.frost.heuristics import propose

    facts = SimpleNamespace(image=SimpleNamespace(dim=(1, 64, 2, 7, 9)), output=None)
    for kind in ("A", "FALLBACK"):
        assert propose(kind, facts, {"frost_conv": FROST_CONV_ID_BASE}) == [PlanConfig(FROST_CONV_ID_BASE)]
    assert propose("A", facts, {}) == []


def test_mocked_candidates_are_transported_and_placed_with_one_marker(monkeypatch):
    from cudnn.conv.frost import heuristics, placement
    from cudnn.conv.frost.configs import Config
    from cudnn.conv.frost.heuristics import analyze_facts as analyze
    from cudnn.conv.frost.selector import SELECTORS

    f = analyze(make_graph())
    candidates = [Config(7), Config(2)]
    seen = []
    selector = SimpleNamespace(candidates=lambda facts: seen.append(facts) or candidates)
    monkeypatch.setitem(SELECTORS, "fixture_family", selector)
    offered = {"fixture_family": FROST_CONV_ID_BASE + 99}
    expected = [PlanConfig(offered["fixture_family"], c) for c in candidates]
    assert heuristics.propose("A", f, offered) == [BACKEND, *expected]
    assert seen == [f.conv2d]
    monkeypatch.setattr(placement, "position", lambda *args: placement.LEAD)
    result = heuristics.propose("A", f, offered)
    assert result == [*expected, BACKEND]
    assert sum(is_backend_block(p) for p in result) == 1


def test_unrecognized_graph_keeps_backend_fallback():
    from cudnn.conv.frost.heuristics import propose

    assert propose("A", None, {}) == []


def test_manifest_keeps_slot_zero_and_the_live_optin_gate(monkeypatch):
    from cudnn.engines import manifest
    from cudnn.conv.frost.heuristics import analyze_facts as analyze
    from cudnn.conv.frost.heuristics import propose

    family = next(f for f in manifest.MANIFEST if f.name == "frost_conv")
    assert list(family.slots) == ["frost_conv"] and family.slots["frost_conv"].slot == 0
    assert family.slots["frost_conv"].opt_in
    assert manifest.resolve_analyzer(family) is analyze
    assert manifest.resolve_heuristics(family) is propose
    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "0")
    assert family.offered_ids() == {}
    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    assert family.offered_ids() == {"frost_conv": FROST_CONV_ID_BASE}


def test_mode_assembly_and_dedup_remain_with_fe(monkeypatch):
    from cudnn.engines.heuristics import rank

    # A supported legacy engine default is historically before every native
    # mode. Pin that compatibility contract, without asserting a tuned winner.
    engine = SimpleNamespace(name="frost_conv", engine_id=FROST_CONV_ID_BASE, check_support=lambda g: None)
    graph = make_graph(image=(1, 64, 2, 7, 9), weight=(64, 64, 1, 3, 3), padding=(0, 1, 1), stride=(1, 1, 1), dilation=(1, 1, 1))
    native = PlanConfig(0, {}, mode=cudnn.heur_mode.A)
    result = rank(graph, [engine], [native], [cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    assert result == [PlanConfig(engine.engine_id), PlanConfig(0, {})]
