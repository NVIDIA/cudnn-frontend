# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from itertools import product
import pytest
from cudnn.conv.frost.small_dense_configs import ADMITTED_CONFIGS
import cudnn
from small_dense_test_utils import facts_for, knobs_for
from conv_family_test_utils import assert_config_roundtrip
from small_dense_test_utils import config_id

pytestmark = pytest.mark.L0


def test_public_tuning_axes_replay_admitted_schedule():
    from cudnn.conv.frost.small_dense_configs import SELECTOR

    k = cudnn.knob_type
    public = {k.KERNEL_CFG: 0, k.TILE_ROWS: 8, k.BLOCK_SIZE: 32, k.LOAD_SIZE: 8, k.ARRAY_SIZE_PER_THREAD: 4}
    config = SELECTOR.schema.from_knobs(public)
    assert SELECTOR.schema.to_knobs(config) == public
    SELECTOR.validate(replace(facts_for(), device_cc=(10, 0)), config)


def test_axis_cross_products_only_admit_qualified_combinations():
    from cudnn.conv.frost.configs import Config
    from cudnn.conv.frost.small_dense_configs import ADMITTED_CONFIGS, SELECTOR, kernel_spec, legal

    facts = replace(facts_for(), device_cc=(10, 0))
    admitted = set()
    rejected = []
    for variant in SELECTOR.schema.variants:
        for values in product(*(axis.values for axis in variant.axes)):
            config = Config(variant.id, tuple((axis.name, value) for axis, value in zip(variant.axes, values)))
            public = SELECTOR.schema.to_knobs(config)
            assert SELECTOR.schema.from_knobs(public) == config
            if legal(facts, config):
                admitted.add(config)
            else:
                rejected.append(config)
                with pytest.raises(ValueError, match="illegal"):
                    SELECTOR.validate(facts, config)
                with pytest.raises(ValueError, match="combination"):
                    kernel_spec(config)
    assert admitted == set(ADMITTED_CONFIGS)
    assert rejected


def test_same_module_alternate_knobs_trail():
    from cudnn.conv.frost import placement
    from cudnn.conv.frost.small_dense_configs import ADMITTED_CONFIGS, SELECTOR, preferred_config

    facts = replace(facts_for(), device_cc=(10, 0))
    preferred = preferred_config(facts)
    alternates = [config for config in ADMITTED_CONFIGS if config.variant == preferred.variant and config != preferred]
    assert alternates
    for config in alternates:
        SELECTOR.validate(facts, config)
        assert placement.position("conv_small_dense", facts, config) == placement.TRAIL


@pytest.mark.parametrize("cc", [(10, 0), (10, 3), (10, 7)])
@pytest.mark.parametrize("geometry", [dict(ci=68), dict(r=3, pad=(0, 1))], ids=["unaligned-channels", "unequal-padding"])
def test_unmeasured_geometry_keeps_supported_plans_trailing(cc, geometry):
    from cudnn.conv.frost import placement
    from cudnn.conv.frost.small_dense_configs import SELECTOR

    facts = replace(facts_for(**geometry), device_cc=cc)
    candidates = SELECTOR.candidates(facts)
    assert candidates
    for config in candidates:
        assert SELECTOR.validate(facts, config) == config
        assert placement.position("conv_small_dense", facts, config) == placement.TRAIL


@pytest.mark.parametrize("config", ADMITTED_CONFIGS, ids=config_id)
def test_explicit_config_roundtrip(config):
    from cudnn.conv.frost.small_dense_configs import SELECTOR

    knobs = knobs_for(config)
    assert assert_config_roundtrip(SELECTOR.schema, knobs) == config
    SELECTOR.validate(replace(facts_for(), device_cc=(10, 0)), config)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "knobs",
    [
        {cudnn.knob_type.KERNEL_CFG: True},
        {cudnn.knob_type.KERNEL_CFG: -1},
        {cudnn.knob_type.KERNEL_CFG: 11},
        {cudnn.knob_type.KERNEL_CFG: 0, cudnn.knob_type.TILE_ROWS: 16},
    ],
)
def test_malformed_replay_rejected(knobs):
    from cudnn.conv.frost.small_dense_configs import SELECTOR

    with pytest.raises(ValueError):
        SELECTOR.schema.from_knobs(knobs)


@pytest.mark.parametrize("cc", [(9, 0), (10, 0), (10, 3), (10, 7)])
@pytest.mark.parametrize("geometry", [{}, dict(n=3, co=127), dict(n=4, co=128), dict(n=5, co=129), dict(ci=65), dict(r=3, pad=1), dict(stride=2)])
def test_automatic_proposals_are_distinct_legal_and_bounded(cc, geometry):
    from cudnn.conv.frost.small_dense_configs import SELECTOR

    facts = replace(facts_for(**geometry), device_cc=cc)
    if cc == (9, 0) and (facts.output.dim[1] % 2 or facts.image.dim[1] == 65):
        with pytest.raises(ValueError):
            SELECTOR.candidates(facts)
        return
    candidates = SELECTOR.candidates(facts)
    assert 2 <= len(candidates) <= 4
    assert len(set(candidates)) == len(candidates)
    for config in candidates:
        SELECTOR.validate(facts, config)


def test_hopper_only_admits_split_k_configs():
    from cudnn.conv.frost.small_dense_configs import kernel_spec, legal

    facts = replace(facts_for(), device_cc=(9, 0))
    admitted = {config for config in ADMITTED_CONFIGS if legal(facts, config)}
    assert admitted == {config for config in ADMITTED_CONFIGS if kernel_spec(config)[0] == "implicit_gemm_split_k"}


@pytest.mark.parametrize("cc", [(9, 0), (10, 0), (10, 3), (10, 7)])
def test_alternates_trail_without_changing_explicit_availability(cc):
    from cudnn.conv.frost import placement
    from cudnn.conv.frost.small_dense_configs import SELECTOR

    facts = replace(facts_for(), device_cc=cc)
    candidates = SELECTOR.candidates(facts)
    for config in candidates[1:]:
        assert placement.position("conv_small_dense", facts, config) == placement.TRAIL
        assert SELECTOR.validate(facts, config) == config


def test_unmeasured_scalar_fallback_trails():
    from cudnn.conv.frost import placement
    from cudnn.conv.frost.small_dense_configs import SELECTOR

    facts = replace(facts_for(ci=65), device_cc=(10, 0))
    for config in SELECTOR.candidates(facts):
        assert placement.position("conv_small_dense", facts, config) == placement.TRAIL


@pytest.mark.parametrize("kind", ["A", "FALLBACK", "OPENSOURCE"])
@pytest.mark.parametrize("cc", [(9, 0), (10, 3)], ids=["sm90", "sm103"])
@pytest.mark.parametrize("geometry", [dict(r=3, pad=1), dict(stride=2), dict(n=4, co=128)])
def test_unqualified_arch_keeps_all_candidates_after_backend(monkeypatch, kind, cc, geometry):
    from cudnn.conv.frost.fprop_heuristics import analyze_facts, propose
    from cudnn.engines import manifest
    from cudnn.engines.base import PlanConfig
    from cudnn.engines.engine_ids import FROST_CONV_FPROP_ID_BASE
    from cudnn.engines.heuristics import BACKEND
    from small_dense_test_utils import graph_for

    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    analysis = analyze_facts(graph_for(**geometry))
    analysis = replace(analysis, conv2d=replace(analysis.require_2d(), device_cc=cc))
    engine = manifest.engine_for_id(FROST_CONV_FPROP_ID_BASE + 2)
    candidates = engine.selector.candidates(analysis.conv2d)
    assert candidates
    expected = [PlanConfig(engine.engine_id, config) for config in candidates]
    assert propose(kind, analysis, {engine.name: engine.engine_id}) == [BACKEND, *expected]


@pytest.mark.parametrize("cc", [(9, 0), (10, 0), (10, 3), (10, 7)])
@pytest.mark.parametrize("geometry", [dict(co=64, h=8, w=8), dict(co=24, r=3, pad=1), dict(co=128)])
def test_automatic_selection_and_placement_do_not_depend_on_batch(cc, geometry):
    from cudnn.conv.frost import placement
    from cudnn.conv.frost.small_dense_configs import SELECTOR, measured_placement, preferred_config

    results = []
    for n in (1, 2, 4, 8):
        facts = replace(facts_for(n=n, **geometry), device_cc=cc)
        candidates = SELECTOR.candidates(facts)
        results.append(
            (
                preferred_config(facts),
                candidates,
                [(measured_placement(facts, config), placement.position("conv_small_dense", facts, config)) for config in candidates],
            )
        )
    assert all(result == results[0] for result in results[1:])


@pytest.mark.parametrize("cc", [(10, 0), (10, 7)])
def test_each_preferred_schedule_has_reachable_leading_geometry(cc):
    from cudnn.conv.frost import placement
    from cudnn.conv.frost.small_dense_configs import SELECTOR, preferred_config

    preferred, leading = set(), set()
    for co, side, r in product((8, 24, 64, 128), (4, 8, 16), (1, 3)):
        facts = replace(facts_for(n=1, co=co, h=side, w=side, r=r, pad=r // 2), device_cc=cc)
        config = preferred_config(facts)
        assert SELECTOR.validate(facts, config) == config
        preferred.add(config)
        if placement.position("conv_small_dense", facts, config) == placement.LEAD:
            leading.add(config)
    assert preferred and preferred == leading
