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


def test_invalid_native_assignment_is_not_silently_repaired():
    from cudnn.conv.frost.configs import Config

    for values in ((("tile_m", 32),), (("tile_m", 32), ("tile_m", 64), ("split_k", 1)), (("tile_m", 33), ("split_k", 1))):
        with pytest.raises(ValueError):
            schema().to_knobs(Config(0, values))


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
    from cudnn.conv.frost.heuristics import analyze_facts as analyze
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


def test_selector_rejects_empty_or_overlong_results():
    from cudnn.conv.frost.selector import FamilySelector

    s = schema()
    for candidates in ([], [s.default], [s.default, s.default], [s.default] * 5):
        with pytest.raises(ValueError, match="2.*4"):
            FamilySelector(s, lambda f: candidates, lambda f, c: True).candidates(None)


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
