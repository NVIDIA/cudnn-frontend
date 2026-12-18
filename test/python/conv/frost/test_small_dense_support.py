# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import pytest
from cudnn.conv.frost.small_dense_configs import ADMITTED_CONFIGS
import cudnn
from small_dense_test_utils import (
    FAMILY,
    facts_for,
    graph_for,
    TREE_ROWS16_LOAD4,
    TREE_ROWS16_LOAD8,
    TREE_ROWS8_LOAD8,
    DIRECT_ROWS16_BLOCK64,
    DIRECT_ROWS32_BLOCK128,
    DIRECT_ROWS32_BLOCK32,
    VECTORIZED_ROWS32_LOAD8,
)
from conv_family_test_utils import assert_channels_last_required
from small_dense_test_utils import config_id, SPLIT16_LOAD1, SPLIT8_LOAD2, POINTWISE_ROWS16_LOAD4, POINTWISE_ROWS4_LOAD8

pytestmark = pytest.mark.L0


@pytest.mark.parametrize("change", [{"ci": 63}, {"ci": 513}, {"co": 3}, {"co": 161}, {"n": 9}, {"h": 3}, {"w": 17}, {"r": 5}, {"pad": 2}])
def test_outside_qualified_geometry_declines(change):
    from cudnn.conv.frost.small_dense_configs import require_supported

    with pytest.raises(ValueError):
        require_supported(facts_for(**change))


@pytest.mark.parametrize(
    "change",
    [
        {"groups": 2},
        {"dilation": (2, 2)},
        {"stride": (1, 2)},
        {"post_padding": (1, 0)},
        {"convolution_mode": cudnn._pybind_module.convolution_mode.CONVOLUTION},
    ],
)
def test_semantic_refusals(change):
    from cudnn.conv.frost.small_dense_configs import require_supported

    with pytest.raises(ValueError):
        require_supported(replace(facts_for(), **change))


@pytest.mark.parametrize("config", [POINTWISE_ROWS16_LOAD4, POINTWISE_ROWS4_LOAD8], ids=config_id)
@pytest.mark.parametrize("geometry", [dict(r=3, pad=1), dict(stride=2), dict(pad=1)])
def test_pointwise_prefetch_pin_declines_non_pointwise_geometry(config, geometry):
    from cudnn.conv.frost.small_dense_configs import SELECTOR

    with pytest.raises(ValueError):
        SELECTOR.validate(replace(facts_for(**geometry), device_cc=(10, 0)), config)


@pytest.mark.parametrize("config", [SPLIT16_LOAD1, SPLIT8_LOAD2], ids=config_id)
def test_split_k_declines_odd_output_channels(config):
    from cudnn.conv.frost.small_dense_configs import SELECTOR

    with pytest.raises(ValueError):
        SELECTOR.validate(facts_for(co=25), config)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("name", ["image", "weight", "output"])
def test_noncompact_layout_declines(name):
    assert_channels_last_required(FAMILY, name)


@pytest.mark.parametrize("suffix", [("bias",), ("residual",), ("relu",), ("bias", "residual", "relu")])
def test_ordered_suffix_is_admitted(suffix):
    from cudnn.conv.frost.small_dense_configs import require_supported

    require_supported(replace(facts_for(suffix=suffix), device_cc=(10, 0)))


def test_half_intermediate_declines():
    from cudnn.conv.frost.fprop_heuristics import analyze_facts
    from cudnn.conv.frost.small_dense_configs import require_supported

    graph = graph_for(suffix=("bias",))
    graph.nodes[0].outputs["Y"].set_data_type(cudnn.data_type.HALF)
    with pytest.raises(ValueError, match="intermediate"):
        require_supported(analyze_facts(graph).require_2d())


@pytest.mark.parametrize("ci", [64, 65, 68, 72, 256])
def test_vector_divisibility_and_split_count(ci):
    from cudnn.conv.frost.small_dense_configs import legal

    facts = replace(facts_for(ci=ci), device_cc=(10, 0))
    # Scalar reductions cover channel tails. Vector paths and split-K have
    # independent constraints; a legal scalar path cannot admit an unsafe pin.
    expected = {
        TREE_ROWS16_LOAD4: ci % 4 == 0,
        TREE_ROWS16_LOAD8: ci % 8 == 0,
        TREE_ROWS8_LOAD8: ci % 8 == 0,
        DIRECT_ROWS16_BLOCK64: True,
        DIRECT_ROWS32_BLOCK128: True,
        DIRECT_ROWS32_BLOCK32: True,
        VECTORIZED_ROWS32_LOAD8: ci % 8 == 0,
        SPLIT16_LOAD1: (ci + 15) // 16 >= 16,
        SPLIT8_LOAD2: (ci + 15) // 16 >= 8,
        POINTWISE_ROWS16_LOAD4: ci % 4 == 0,
        POINTWISE_ROWS4_LOAD8: ci % 8 == 0,
    }
    for config, admitted in expected.items():
        assert legal(facts, config) == admitted


def test_single_legal_hopper_config_can_be_pinned():
    from cudnn.conv.frost.small_dense_configs import SELECTOR

    facts = replace(facts_for(ci=128), device_cc=(9, 0))
    only = SPLIT8_LOAD2
    assert SELECTOR.validate(facts, only) == only
    assert SELECTOR.default(facts) == only
    with pytest.raises(ValueError):
        SELECTOR.candidates(facts)


@pytest.mark.parametrize("field", ["image", "weight", "output"])
def test_signed_index_overflow_declines_without_allocations(field):
    from cudnn.conv.frost.small_dense_configs import indices_safe

    facts = facts_for()
    tensor = replace(getattr(facts, field), dim=(2**30, *getattr(facts, field).dim[1:]))
    huge = replace(facts, **{field: tensor})
    for config in ADMITTED_CONFIGS:
        assert not indices_safe(huge, config)
