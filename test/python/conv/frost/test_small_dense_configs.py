# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from itertools import product
import pytest
import cudnn
from small_dense_test_utils import facts_for, knobs_for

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
def test_unmeasured_channel_alignment_keeps_supported_plans_trailing(cc):
    from cudnn.conv.frost import placement
    from cudnn.conv.frost.small_dense_configs import SELECTOR

    facts = replace(facts_for(ci=68), device_cc=cc)
    candidates = SELECTOR.candidates(facts)
    assert candidates
    for config in candidates:
        assert SELECTOR.validate(facts, config) == config
        assert placement.position("conv_small_dense", facts, config) == placement.TRAIL


@pytest.mark.parametrize("variant", range(11))
def test_explicit_config_roundtrip(variant):
    from cudnn.conv.frost.small_dense_configs import SELECTOR

    knobs = knobs_for(variant)
    config = SELECTOR.schema.from_knobs(knobs)
    assert SELECTOR.schema.to_knobs(config) == knobs
    assert SELECTOR.schema.from_knobs({int(k): v for k, v in knobs.items()}) == config
    SELECTOR.validate(replace(facts_for(), device_cc=(10, 0)), config)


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


def test_hopper_only_admits_mma_configs():
    from cudnn.conv.frost.small_dense_configs import SELECTOR, legal

    facts = replace(facts_for(), device_cc=(9, 0))
    admitted = [i for i in range(11) if legal(facts, SELECTOR.schema.from_knobs(knobs_for(i)))]
    assert admitted == [7, 8]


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
@pytest.mark.parametrize("geometry", [dict(r=3, pad=1), dict(stride=2), dict(n=4, co=128)])
def test_hopper_keeps_all_candidates_after_backend(monkeypatch, kind, geometry):
    from cudnn.conv.frost.fprop_heuristics import analyze_facts, propose
    from cudnn.engines import manifest
    from cudnn.engines.base import PlanConfig
    from cudnn.engines.engine_ids import FROST_CONV_FPROP_ID_BASE
    from cudnn.engines.heuristics import BACKEND
    from small_dense_test_utils import graph_for

    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    analysis = analyze_facts(graph_for(**geometry))
    analysis = replace(analysis, conv2d=replace(analysis.require_2d(), device_cc=(9, 0)))
    engine = manifest.engine_for_id(FROST_CONV_FPROP_ID_BASE + 2)
    candidates = engine.selector.candidates(analysis.conv2d)
    assert candidates
    expected = [PlanConfig(engine.engine_id, config) for config in candidates]
    assert propose(kind, analysis, {engine.name: engine.engine_id}) == [BACKEND, *expected]
