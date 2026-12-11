# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import pytest
import cudnn
from small_dense_test_utils import facts_for, graph_for, knobs_for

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


@pytest.mark.parametrize("variant", [9, 10])
@pytest.mark.parametrize("geometry", [dict(r=3, pad=1), dict(stride=2), dict(pad=1)])
def test_tiny_pin_declines_non_pointwise_geometry(variant, geometry):
    from cudnn.conv.frost.small_dense_configs import SELECTOR

    with pytest.raises(ValueError):
        SELECTOR.validate(replace(facts_for(**geometry), device_cc=(10, 0)), SELECTOR.schema.from_knobs(knobs_for(variant)))


@pytest.mark.parametrize("variant", [7, 8])
def test_mma_declines_odd_output_channels(variant):
    from cudnn.conv.frost.small_dense_configs import SELECTOR

    with pytest.raises(ValueError):
        SELECTOR.validate(facts_for(co=25), SELECTOR.schema.from_knobs(knobs_for(variant)))


@pytest.mark.parametrize("name", ["image", "weight", "output"])
def test_noncompact_layout_declines(name):
    from cudnn.conv.frost.fprop_heuristics import analyze_facts

    graph = graph_for()
    desc = graph.nodes[0].outputs["Y"] if name == "output" else graph.nodes[0].inputs[name]
    n, c, h, w = desc.dim
    desc.set_stride((c * h * w + 1, h * w, w, 1))
    with pytest.raises(NotImplementedError, match="channels-last"):
        analyze_facts(graph).require_2d()


@pytest.mark.parametrize("suffix", [("bias",), ("residual",), ("relu",), ("bias", "residual", "relu")])
def test_ordered_suffix_is_admitted(suffix):
    from cudnn.conv.frost.small_dense_configs import require_supported

    require_supported(facts_for(suffix=suffix))


def test_half_intermediate_declines():
    from cudnn.conv.frost.fprop_heuristics import analyze_facts
    from cudnn.conv.frost.small_dense_configs import require_supported

    graph = graph_for(suffix=("bias",))
    graph.nodes[0].outputs["Y"].set_data_type(cudnn.data_type.HALF)
    with pytest.raises(ValueError, match="intermediate"):
        require_supported(analyze_facts(graph).require_2d())


@pytest.mark.parametrize("ci", [64, 65, 68, 72, 256])
def test_vector_divisibility_and_split_count(ci):
    from cudnn.conv.frost.small_dense_configs import SELECTOR, legal

    facts = replace(facts_for(ci=ci), device_cc=(10, 0))
    # Scalar reductions cover channel tails. Vector paths and split-K have
    # independent constraints; a legal scalar path cannot admit an unsafe pin.
    expected = {
        0: ci % 4 == 0,
        1: ci % 8 == 0,
        2: ci % 8 == 0,
        3: True,
        4: True,
        5: True,
        6: ci % 8 == 0,
        7: (ci + 15) // 16 >= 16,
        8: (ci + 15) // 16 >= 8,
        9: ci % 4 == 0,
        10: ci % 8 == 0,
    }
    for variant, admitted in expected.items():
        assert legal(facts, SELECTOR.schema.from_knobs(knobs_for(variant))) == admitted


def test_single_legal_hopper_config_can_be_pinned():
    from cudnn.conv.frost.small_dense_configs import SELECTOR

    facts = replace(facts_for(ci=128), device_cc=(9, 0))
    only = SELECTOR.schema.from_knobs(knobs_for(8))
    assert SELECTOR.validate(facts, only) == only
    assert SELECTOR.default(facts) == only
    with pytest.raises(ValueError):
        SELECTOR.candidates(facts)


@pytest.mark.parametrize("field", ["image", "weight", "output"])
def test_signed_index_overflow_declines_without_allocations(field):
    from cudnn.conv.frost.small_dense_configs import SELECTOR, indices_safe

    facts = facts_for()
    tensor = replace(getattr(facts, field), dim=(2**30, *getattr(facts, field).dim[1:]))
    huge = replace(facts, **{field: tensor})
    for variant in range(11):
        assert not indices_safe(huge, SELECTOR.schema.from_knobs(knobs_for(variant)))
