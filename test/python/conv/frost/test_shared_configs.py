# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public knob replay and legal transport of a mocked size-based chooser."""

import cudnn
import pytest

from shared_engine_utils import make_graph

pytestmark = pytest.mark.L0


def schema():
    from cudnn.conv.frost.configs import ConfigSchema, KnobAxis, Variant

    return ConfigSchema(
        (
            Variant(0, (KnobAxis("tile_m", cudnn.knob_type.TILE_M, (32, 64), 32), KnobAxis("split_k", cudnn.knob_type.SPLIT_K_SLC, (1, 2), 1))),
            Variant(1, (KnobAxis("stages", cudnn.knob_type.STAGES, (1, 2, 3), 2),)),
        )
    )


@pytest.mark.cpu_only_test
def test_complete_configuration_round_trip():
    from cudnn.conv.frost.configs import Config

    s = schema()
    for variant in s.variants:
        from itertools import product

        for values in product(*(axis.values for axis in variant.axes)):
            config = Config(variant.id, tuple(sorted(zip((axis.name for axis in variant.axes), values))))
            public = s.to_knobs(config)
            assert public[cudnn.knob_type.KERNEL_CFG] == variant.id
            assert all(isinstance(key, cudnn.knob_type) and type(value) is int for key, value in public.items())
            assert s.from_knobs(public) == config
            # Persisted integer knob ids are accepted, too.
            assert s.from_knobs({int(key): value for key, value in public.items()}) == config
    assert s.from_knobs({}) == s.default


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "knobs",
    [
        {cudnn.knob_type.KERNEL_CFG: 99},
        {cudnn.knob_type.TILE_M: 32},
        {cudnn.knob_type.KERNEL_CFG: 0, cudnn.knob_type.TILE_M: 32},
        {cudnn.knob_type.KERNEL_CFG: 1, cudnn.knob_type.STAGES: 0},
        {cudnn.knob_type.KERNEL_CFG: 1, cudnn.knob_type.STAGES: 2, cudnn.knob_type.TILE_M: 32},
        {cudnn.knob_type.KERNEL_CFG: 1, cudnn.knob_type.STAGES: True},
        {cudnn.knob_type.KERNEL_CFG: 1, cudnn.knob_type.STAGES: 2.0},
        {999999: 1},
        {"KERNEL_CFG": 0},
        {False: 1},
    ],
)
def test_invalid_or_incomplete_public_assignment_is_declined(knobs):
    with pytest.raises(ValueError):
        schema().from_knobs(knobs)


@pytest.mark.cpu_only_test
def test_invalid_native_assignment_is_not_silently_repaired():
    from cudnn.conv.frost.configs import Config

    for values in ((("tile_m", 32),), (("tile_m", 32), ("tile_m", 64), ("split_k", 1)), (("tile_m", 33), ("split_k", 1))):
        with pytest.raises(ValueError):
            schema().to_knobs(Config(0, values))


@pytest.mark.cpu_only_test
def test_schema_rejects_duplicate_names_ids_and_knob_meanings():
    from cudnn.conv.frost.configs import ConfigSchema, KnobAxis, Variant

    s = schema()
    with pytest.raises(ValueError):
        ConfigSchema((s.variants[0], s.variants[0]))
    for axes in (
        (s.variants[0].axes[0],) * 2,
        (KnobAxis("variant", cudnn.knob_type.KERNEL_CFG, (0,), 0),),
        (KnobAxis("bad", cudnn.knob_type.TILE_M, (1, 2), 3),),
    ):
        with pytest.raises(ValueError):
            ConfigSchema((Variant(0, axes),))


def test_selector_preserves_mocked_rank_deduplicates_and_checks_legality():
    from cudnn.conv.frost.fprop_heuristics import analyze_facts as analyze
    from cudnn.conv.frost.selector import FamilySelector

    s = schema()
    first = s.from_knobs({cudnn.knob_type.KERNEL_CFG: 1, cudnn.knob_type.STAGES: 3})
    second = s.default
    seen = []

    def choose(facts):
        seen.append(facts)
        return [first, second, first]

    selector = FamilySelector(s, choose, lambda f, c: True)
    f = analyze(make_graph()).require_2d()
    assert selector.candidates(f) == [first, second]
    assert seen == [f]
    assert selector.default(f) == first
    refusing = FamilySelector(s, choose, lambda f, c: c != first)
    with pytest.raises(ValueError, match="illegal"):
        refusing.candidates(f)


@pytest.mark.cpu_only_test
def test_selector_rejects_empty_or_overlong_results():
    from cudnn.conv.frost.selector import FamilySelector

    s = schema()
    for candidates in ([], [s.default], [s.default, s.default], [s.default] * 5):
        with pytest.raises(ValueError, match="2.*4"):
            FamilySelector(s, lambda f: candidates, lambda f, c: True).candidates(None)


@pytest.mark.cpu_only_test
def test_default_accepts_one_legal_choice_without_changing_automatic_ranking():
    from cudnn.conv.frost.selector import FamilySelector

    s = schema()
    selector = FamilySelector(s, lambda facts: [s.default], lambda facts, config: True)
    assert selector.default(None) == s.default
    with pytest.raises(ValueError, match="2.*4"):
        selector.candidates(None)


@pytest.mark.cpu_only_test
def test_default_selects_first_schema_valid_legal_choice():
    from cudnn.conv.frost.configs import Config
    from cudnn.conv.frost.selector import FamilySelector

    s = schema()
    first = s.from_knobs({cudnn.knob_type.KERNEL_CFG: 1, cudnn.knob_type.STAGES: 3})
    second = s.from_knobs({cudnn.knob_type.KERNEL_CFG: 1, cudnn.knob_type.STAGES: 2})
    choices = [Config(99, ()), s.default, first, second]
    selector = FamilySelector(s, lambda facts: choices, lambda facts, config: config != s.default)
    assert selector.default(None) == first


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("choices", ["empty", "malformed", "illegal"])
def test_default_declines_when_no_schema_valid_legal_choice_exists(choices):
    from cudnn.conv.frost.configs import Config
    from cudnn.conv.frost.selector import FamilySelector

    s = schema()
    candidates = {"empty": [], "malformed": [Config(99, ())], "illegal": [s.default]}[choices]
    selector = FamilySelector(s, lambda facts: candidates, lambda facts, config: False)
    with pytest.raises(ValueError, match="no legal default configuration"):
        selector.default(None)


@pytest.mark.cpu_only_test
def test_configuration_records_detach_mutable_construction_inputs():
    from cudnn.conv.frost.configs import Config, ConfigSchema, KnobAxis, Variant

    values = [32, 64]
    axes = [KnobAxis("tile_m", cudnn.knob_type.TILE_M, values, 32)]
    variants = [Variant(0, axes)]
    s = ConfigSchema(variants)
    pairs = [["tile_m", 32]]
    c = Config(0, pairs)
    values.append(128)
    axes.clear()
    variants.clear()
    pairs[0][1] = 64
    assert s.to_knobs(c) == {cudnn.knob_type.KERNEL_CFG: 0, cudnn.knob_type.TILE_M: 32}
    assert s.variants[0].axes[0].values == (32, 64)


def test_target_illegal_pin_is_a_decline_before_compilation(monkeypatch):
    from dataclasses import replace
    from types import SimpleNamespace

    from cudnn.conv.frost import engine_base
    from cudnn.conv.frost.configs import Config, ConfigSchema, KnobAxis, Variant
    from cudnn.conv.frost.fprop_heuristics import analyze_facts as analyze
    from cudnn.conv.frost.selector import FamilySelector
    from cudnn.engines.base import PlanConfig

    facts = analyze(make_graph())
    facts = replace(facts, conv2d=replace(facts.require_2d(), device_cc=(10, 0)))
    graph = SimpleNamespace(
        _cpp_graph_kwargs={},
        _cpp_bog_done=True,
        _facts={analyze: facts},
        _facts_for=lambda reader: facts,
        build_operation_graph=lambda: None,
    )
    monkeypatch.setattr(engine_base, "_require_runtime", lambda *args: None)
    monkeypatch.setattr(engine_base, "compute_capability", lambda device: (10, 0) if device == 0 else (10, 7))
    # The graph establishes the current device before invoking the engine.
    monkeypatch.setattr(engine_base, "current_device", lambda: 0)
    engine = engine_base.ConvFamilyEngine()
    engine.engine_id, engine.supported_sms = 999, (100, 107)
    schema = ConfigSchema((Variant(0, (KnobAxis("stages", cudnn.knob_type.STAGES, (1, 2, 3), 1),)),))
    configs = [Config(0, (("stages", stages),)) for stages in (1, 2, 3)]
    engine.selector = FamilySelector(schema, lambda facts: configs[:2], lambda facts, config: facts.device_cc == (10, 0) or config != configs[2])
    compiled = []
    engine.compile = lambda facts, config, layout: compiled.append((facts.device_cc, config)) or (lambda *args: None)
    engine.check_support(graph)
    plan = PlanConfig(engine.engine_id, configs[2])
    assert engine.build_plan(graph, plan).config == configs[2]
    assert compiled == [((10, 0), configs[2])]
    compiled.clear()
    monkeypatch.setattr(engine_base, "current_device", lambda: 1)
    with pytest.raises(NotImplementedError, match="configuration.*illegal"):
        engine.build_plan(graph, plan)
    assert compiled == [], "a target-illegal configuration reached compilation"
    with pytest.raises(ValueError, match="stages=99.*outside"):
        engine.build_plan(graph, PlanConfig(engine.engine_id, Config(0, (("stages", 99),))))
    assert compiled == [], "a schema-invalid configuration reached compilation"
