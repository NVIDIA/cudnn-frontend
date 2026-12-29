# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Transport mocked choices and preserve the historical dense placement."""

from types import SimpleNamespace

import cudnn
import pytest

from cudnn.engines.base import PlanConfig
from cudnn.engines.engine_ids import FROST_CONV_FPROP_ID_BASE
from cudnn.engines.heuristics import BACKEND, is_backend_block
from shared_engine_utils import make_graph

pytestmark = pytest.mark.L0


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("sm", [100, 103])
def test_legacy_default_stays_ahead_of_cudnn_even_when_2d_declines(monkeypatch, sm):
    from cudnn.conv.frost.fprop_heuristics import propose
    from cudnn.frost import device

    monkeypatch.setattr(device, "ambient_device", lambda: 0)
    monkeypatch.setattr(device, "compute_capability", lambda ordinal: divmod(sm, 10))
    # Dense placement depends on whether C fills whole mainloop tiles, which
    # depends on the input dtype; BF16 C64 is one whole tile.
    facts = SimpleNamespace(image=SimpleNamespace(dim=(1, 64, 2, 7, 9), data_type=cudnn.data_type.BFLOAT16), output=None)
    for kind in ("A", "FALLBACK"):
        assert propose(kind, facts, {"frost_conv_fprop": FROST_CONV_FPROP_ID_BASE}) == [PlanConfig(FROST_CONV_FPROP_ID_BASE)]
    assert propose("A", facts, {}) == []


def test_mocked_candidates_are_transported_and_placed_with_one_marker(monkeypatch):
    from cudnn.conv.frost import fprop_heuristics as heuristics, placement
    from cudnn.conv.frost.configs import Config
    from cudnn.conv.frost.fprop_heuristics import analyze_facts as analyze
    from cudnn.engines import manifest

    f = analyze(make_graph())
    candidates = [Config(7), Config(2)]
    seen = []
    selector = SimpleNamespace(candidates=lambda facts: seen.append(facts) or candidates)
    offered = {"fixture_family": FROST_CONV_FPROP_ID_BASE + 99}
    engine = SimpleNamespace(name="fixture_family", engine_id=offered["fixture_family"], selector=selector)
    monkeypatch.setattr(manifest, "engine_for_id", lambda engine_id: engine if engine_id == engine.engine_id else None)
    expected = [PlanConfig(offered["fixture_family"], c) for c in candidates]
    monkeypatch.setattr(placement, "RULES", ())
    assert heuristics.propose("A", f, offered) == [BACKEND, *expected]
    assert seen == [f.conv2d]
    monkeypatch.setattr(placement, "position", lambda *args: placement.LEAD)
    result = heuristics.propose("A", f, offered)
    assert result == [*expected, BACKEND]
    assert sum(is_backend_block(p) for p in result) == 1


def test_selector_rejection_keeps_backend_and_other_family_candidates(monkeypatch):
    from cudnn.conv.frost import fprop_heuristics as heuristics
    from cudnn.conv.frost.configs import Config
    from cudnn.conv.frost.fprop_heuristics import analyze_facts as analyze
    from cudnn.engines import manifest

    def refuse(facts):
        raise ValueError("no legal configurations for this declaration")

    engines = {
        FROST_CONV_FPROP_ID_BASE + 98: SimpleNamespace(name="refusing", selector=SimpleNamespace(candidates=refuse)),
        FROST_CONV_FPROP_ID_BASE + 99: SimpleNamespace(name="accepting", selector=SimpleNamespace(candidates=lambda facts: [Config(0), Config(1)])),
    }
    monkeypatch.setattr(manifest, "engine_for_id", engines.get)
    offered = {engine.name: engine_id for engine_id, engine in engines.items()}
    assert heuristics.propose("A", analyze(make_graph()), offered) == [
        BACKEND,
        PlanConfig(FROST_CONV_FPROP_ID_BASE + 99, Config(0)),
        PlanConfig(FROST_CONV_FPROP_ID_BASE + 99, Config(1)),
    ]


def test_support_ranking_and_build_select_for_the_same_graph_target(monkeypatch):
    from cudnn.conv.frost import engine_base, fprop_heuristics as heuristics
    from cudnn.conv.frost.configs import Config
    from cudnn.conv.frost.fprop_heuristics import analyze_facts as analyze
    from cudnn.conv.frost.selector import FamilySelector
    from cudnn.engines import manifest
    from cudnn.frost import device
    from shared_engine_utils import fixture_engine

    graph = make_graph()
    engine = fixture_engine()
    monkeypatch.setattr(engine_base, "compute_capability", lambda ordinal: (10, 0))
    monkeypatch.setattr(device, "compute_capability", lambda ordinal: (10, 0))
    monkeypatch.setattr(engine_base, "_require_runtime", lambda *args: None)
    monkeypatch.setattr(manifest, "engine_for_id", lambda engine_id: engine if engine_id == engine.engine_id else None)
    schema = engine.selector.schema
    configs = [Config(0, (("block_size", block_size),)) for block_size in (64, 128)]
    targets = []
    engine.selector = FamilySelector(schema, lambda facts: targets.append(facts.device_cc) or configs, lambda facts, config: True)
    compiled = []
    engine.compile = lambda facts, config, layout: compiled.append((facts.device_cc, config)) or (lambda *args: None)

    engine.check_support(graph)
    offered = {engine.name: engine.engine_id}
    assert heuristics.propose("A", analyze(graph), offered) == [BACKEND, *(PlanConfig(engine.engine_id, config) for config in configs)]
    plan = engine.build_plan(graph, PlanConfig(engine.engine_id))
    assert targets == [plan.facts.device_cc] * 3
    assert compiled == [(plan.facts.device_cc, configs[0])]


def test_optin_off_planning_does_no_family_reader_or_assembly_work(monkeypatch):
    from cudnn.conv.frost import family_analyzer, fprop_heuristics as conv_heuristics
    from cudnn.engines import heuristics, manifest

    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "0")

    def forbidden(*args, **kwargs):
        pytest.fail("opt-in-off planning performed convolution family work")

    monkeypatch.setattr(conv_heuristics, "analyze_fprop", forbidden)
    monkeypatch.setattr(family_analyzer, "_analyze_2d", forbidden)
    monkeypatch.setattr(heuristics, "_assemble", forbidden)
    graph = make_graph()
    graph.validate()
    graph.build_operation_graph()
    graph.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    assert graph.get_execution_plan_count() > 0
    assert conv_heuristics.analyze_facts not in graph._facts
    family = manifest.family_for(graph)
    analyzer = manifest.resolve_analyzer(family)
    assert callable(analyzer), "declared analyzers remain callable even when disabled"
    assert analyzer(object()) is None, "disabled analysis must not inspect graph declarations"
    assert manifest.resolve_heuristics(family) is None


@pytest.mark.cpu_only_test
def test_unrecognized_graph_keeps_backend_fallback():
    from cudnn.conv.frost.fprop_heuristics import propose

    assert propose("A", None, {}) == []


@pytest.mark.cpu_only_test
def test_manifest_keeps_slot_zero_and_the_live_optin_gate(monkeypatch):
    from cudnn.engines import manifest
    from cudnn.conv.frost.fprop_heuristics import analyze_facts as analyze
    from cudnn.conv.frost.fprop_heuristics import propose

    family = next(f for f in manifest.MANIFEST if f.name == "frost_conv_fprop")
    assert family.slots["frost_conv_fprop"].slot == 0
    assert family.slots["conv_depthwise"].slot == 1
    assert family.slots["conv_depthwise"].opt_in
    assert family.slots["frost_conv_fprop"].opt_in
    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    assert manifest.resolve_analyzer(family) is analyze
    assert manifest.resolve_heuristics(family) is propose
    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "0")
    assert family.offered_ids() == {}
    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    assert family.offered_ids()["frost_conv_fprop"] == FROST_CONV_FPROP_ID_BASE
    assert family.offered_ids()["conv_depthwise"] == FROST_CONV_FPROP_ID_BASE + 1


def test_depthwise_offered_configs_are_transported_without_a_winner_pin(monkeypatch):
    from cudnn.conv.frost import fprop_heuristics as heuristics, placement
    from cudnn.conv.frost.fprop_heuristics import analyze_facts as analyze
    from cudnn.engines import manifest
    from depthwise_test_utils import graph_for

    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    monkeypatch.setattr(placement, "RULES", ())
    facts = analyze(graph_for())
    engine = manifest.engine_for_id(FROST_CONV_FPROP_ID_BASE + 1)
    candidates = engine.selector.candidates(facts.conv2d)
    assert heuristics.propose("A", facts, {engine.name: engine.engine_id}) == [BACKEND, *(PlanConfig(engine.engine_id, c) for c in candidates)]


@pytest.fixture
def mock_planning_device(monkeypatch):
    # The simulated GPUs have no CUDA stream or execution partition.
    monkeypatch.setattr("cudnn.frost.device.ambient_device", lambda: 0)
    monkeypatch.setattr("cudnn._pygraph._current_stream", lambda ordinal: 0)
    monkeypatch.setattr("cudnn._device.execution_partition", lambda stream, ordinal: None)


@pytest.mark.cpu_only_test
def test_mode_assembly_and_dedup_remain_with_fe(monkeypatch, mock_planning_device):
    from cudnn.engines.heuristics import rank
    from cudnn.frost import device

    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    monkeypatch.setattr(device, "compute_capability", lambda ordinal: (10, 0))

    # A supported legacy engine default is historically before every native
    # mode. Pin that compatibility contract, without asserting a tuned winner.
    engine = SimpleNamespace(name="frost_conv_fprop", engine_id=FROST_CONV_FPROP_ID_BASE, check_support=lambda g: None)
    graph = make_graph(image=(1, 64, 2, 7, 9), weight=(64, 64, 1, 3, 3), padding=(0, 1, 1), stride=(1, 1, 1), dilation=(1, 1, 1))
    native = PlanConfig(0, {}, mode=cudnn.heur_mode.A)
    result = rank(graph, [engine], [native], [cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    assert result == [PlanConfig(engine.engine_id), PlanConfig(0, {})]


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("case", ["c96", "dense", "dense_sm107", "depthwise"])
@pytest.mark.parametrize("kind", ["A", "FALLBACK", "OPENSOURCE"])
@pytest.mark.parametrize("enabled", [False, True])
def test_upstream_and_depthwise_ordering(monkeypatch, mock_planning_device, case, kind, enabled):
    from cudnn.conv.frost import placement
    from cudnn.conv.frost.configs import Config
    from cudnn.engines import manifest
    from cudnn.engines.heuristics import rank
    from cudnn.frost import buffers, device

    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", str(int(enabled)))
    sm = 107 if case == "dense_sm107" else 100
    ambient = 100 if sm == 107 else 107
    monkeypatch.setattr(buffers, "current_sm", lambda: ambient)
    monkeypatch.setattr(device, "compute_capability", lambda ordinal: divmod(sm if ordinal == 1 else ambient, 10))
    if case == "depthwise":
        graph = make_graph(image=(1, 32, 7, 9), weight=(32, 1, 3, 3))
        name, engine_id = "conv_depthwise", FROST_CONV_FPROP_ID_BASE + 1
        knobs = Config(987)  # Opaque to ranking; selector admission is tested separately.
    else:
        channels = 96 if case == "c96" else 64
        graph = make_graph(
            image=(1, channels, 2, 7, 9),
            weight=(channels, channels, 3, 3, 3),
            dtype=cudnn.data_type.BFLOAT16,
            padding=(1, 1, 1),
            stride=(1, 1, 1),
            dilation=(1, 1, 1),
        )
        name, engine_id, knobs = "frost_conv_fprop", FROST_CONV_FPROP_ID_BASE, None
    # Isolate ordering from hardware admission and fitted configuration choice.
    engine = SimpleNamespace(name=name, engine_id=engine_id, check_support=lambda g: None, selector=SimpleNamespace(candidates=lambda facts: [knobs]))
    monkeypatch.setattr(manifest, "engine_for_id", lambda identity: engine if identity == engine_id else None)
    monkeypatch.setattr(placement, "position", lambda *args: placement.LEAD)
    mode = getattr(cudnn.heur_mode, kind)
    backend = [] if kind == "OPENSOURCE" else [PlanConfig(0, {}, mode=mode)]
    native = [] if kind == "OPENSOURCE" else [PlanConfig(0, {})]
    ours = [PlanConfig(engine_id, knobs)] if enabled else []
    expected = native + ours if case in ("c96", "dense_sm107") else ours + native
    with device.build_device(1):
        assert rank(graph, [engine] if enabled else [], backend, [mode]) == expected


@pytest.mark.parametrize("case", ["c96", "dense", "depthwise"])
@pytest.mark.parametrize("enabled", [False, True])
def test_explicit_plan_availability_is_independent_of_automatic_order(monkeypatch, case, enabled):
    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", str(int(enabled)))
    if case == "depthwise":
        graph = make_graph(image=(1, 32, 7, 9), weight=(32, 1, 3, 3))
        engine_id = FROST_CONV_FPROP_ID_BASE + 1
    else:
        channels = 96 if case == "c96" else 64
        graph = make_graph(
            image=(1, channels, 2, 7, 9),
            weight=(channels, channels, 3, 3, 3),
            dtype=cudnn.data_type.BFLOAT16,
            padding=(1, 1, 1),
            stride=(1, 1, 1),
            dilation=(1, 1, 1),
        )
        engine_id = FROST_CONV_FPROP_ID_BASE
    # Explicit replay preserves upstream's slot availability gate.
    if not enabled:
        with pytest.raises(ValueError, match=f"no python engine on this graph owns engine_id {engine_id}"):
            graph.create_execution_plan(engine_id, {})
        assert graph.get_execution_plan_count() == 0
        return
    graph.create_execution_plan(engine_id, {})
    assert graph.get_execution_plan_count() == 1
    assert graph.get_engine_and_knobs_at_index(0) == (engine_id, {})
