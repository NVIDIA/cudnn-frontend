# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import pytest
import cudnn
from depthwise_test_utils import facts_for, assignments

pytestmark = pytest.mark.L0


@pytest.mark.parametrize("suffix", [("bias",), ("residual",), ("relu",)])
def test_plain_convolution_only(monkeypatch, suffix):
    from cudnn.conv.frost import engine_base
    from cudnn.conv.frost.depthwise_engine import ConvDepthwiseEngine
    from cudnn.frost import device
    from depthwise_test_utils import graph_for

    monkeypatch.setattr(engine_base, "compute_capability", lambda ordinal: (10, 0))
    monkeypatch.setattr(device, "compute_capability", lambda ordinal: (10, 0))
    with pytest.raises(NotImplementedError, match="plain convolution"):
        ConvDepthwiseEngine().check_support(graph_for(suffix=suffix))


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"channel_multiplier": 2}, "multiplier"),
        ({"depthwise": False}, "depthwise"),
        ({"dilation": (2, 2)}, "dilation"),
        ({"stride": (1, 2)}, "stride"),
        ({"pre_padding": (0, 1)}, "padding"),
        ({"convolution_mode": cudnn._pybind_module.convolution_mode.CONVOLUTION}, "cross-correlation"),
    ],
)
def test_semantic_refusals(change, reason):
    from cudnn.conv.frost.depthwise_configs import require_supported

    with pytest.raises(ValueError, match=reason):
        require_supported(replace(facts_for(), **change))


def test_vector_channel_divisibility():
    from cudnn.conv.frost.depthwise_configs import SELECTOR

    facts = facts_for(c=34)
    for knobs in assignments():
        config = SELECTOR.schema.from_knobs(knobs)
        if knobs.get(cudnn.knob_type.LOAD_SIZE) == 4:
            with pytest.raises(ValueError):
                SELECTOR.validate(facts, config)
        else:
            SELECTOR.validate(facts, config)


def test_index_bounds_include_rounded_launch_and_halo():
    from cudnn.conv.frost.depthwise_configs import indices_safe, SELECTOR

    facts = facts_for()
    config = SELECTOR.schema.from_knobs(next(assignments()))
    assert indices_safe(facts, config)
    # The image tensor itself fits int32; evaluating a masked halo address does not.
    image = replace(facts.image, dim=(1, 32, 1, (2**31 - 1) // 32))
    output = replace(facts.output, dim=image.dim)
    huge = replace(facts, image=image, output=output)
    assert not indices_safe(huge, config)


@pytest.mark.parametrize(
    "change,reason", [({"c": 31}, "size envelope"), ({"c": 1153}, "size envelope"), ({"n": 33}, "size envelope"), ({"pad": 3}, "padding"), ({"r": 7}, "filter")]
)
def test_unqualified_declarations_decline_with_a_reason(change, reason):
    from cudnn.conv.frost.depthwise_configs import require_supported

    with pytest.raises(ValueError, match=reason):
        require_supported(facts_for(**change))


@pytest.mark.parametrize("tensor", ["image", "weight", "output"])
def test_non_channels_last_declines_before_family_compilation(tensor):
    from cudnn.conv.frost.fprop_heuristics import analyze_facts as analyze
    from depthwise_test_utils import graph_for

    graph = graph_for()
    desc = graph.nodes[0].outputs["Y"] if tensor == "output" else graph.nodes[0].inputs[tensor]
    n, c, h, w = desc.dim
    desc.set_stride((c * h * w + 1, h * w, w, 1))
    with pytest.raises(NotImplementedError, match="channels-last"):
        analyze(graph).require_2d()


@pytest.mark.parametrize("field", ["image", "output"])
@pytest.mark.parametrize("elements", [2**31 - 32, 2**31, 2**31 + 32])
def test_unsafe_address_domain_is_refused_without_allocation(field, elements):
    from cudnn.conv.frost.depthwise_configs import indices_safe, SELECTOR

    facts = facts_for()
    tensor = replace(getattr(facts, field), dim=(1, 32, 1, elements // 32))
    huge = replace(facts, **{field: tensor})
    for knobs in assignments():
        assert not indices_safe(huge, SELECTOR.schema.from_knobs(knobs))


def test_single_legal_configuration_near_index_limit_supports_public_pin(monkeypatch):
    from cudnn.conv.frost import engine_base
    from cudnn.conv.frost.depthwise_configs import SELECTOR
    from cudnn.conv.frost.depthwise_engine import ConvDepthwiseEngine
    from cudnn.conv.frost.fprop_heuristics import analyze_facts as analyze
    from cudnn.frost import device
    from depthwise_test_utils import graph_for

    monkeypatch.setattr(engine_base, "compute_capability", lambda ordinal: (10, 0))
    monkeypatch.setattr(device, "compute_capability", lambda ordinal: (10, 0))
    graph = graph_for(n=12, c=1149, h=344, w=452)
    facts = analyze(graph).require_2d()
    legal, illegal = [SELECTOR.schema.from_knobs(knobs) for knobs in list(assignments())[-2:]]
    assert SELECTOR.validate(facts, legal) == legal
    with pytest.raises(ValueError, match="illegal"):
        SELECTOR.validate(facts, illegal)
    assert SELECTOR.default(facts) == legal
    ConvDepthwiseEngine().check_support(graph)
