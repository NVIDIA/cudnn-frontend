# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest
import cudnn

from cudnn.conv.frost.low_channel_configs import CATALOG, SELECTOR, indices_safe, require_supported
from low_channel_test_utils import FAMILY, facts_for, graph_for
from conv_family_test_utils import assert_channels_last_required


@pytest.mark.L0
@pytest.mark.parametrize(
    "change,reason",
    [
        ({"groups": 2}, "groups"),
        ({"dilation": (2, 2)}, "dilation"),
        ({"stride": (1, 2)}, "stride"),
        ({"pre_padding": (0, 1)}, "padding"),
        ({"convolution_mode": cudnn._pybind_module.convolution_mode.CONVOLUTION}, "cross-correlation"),
    ],
)
def test_semantic_refusals(change, reason):
    with pytest.raises(ValueError, match=reason):
        require_supported(replace(facts_for(), **change))


@pytest.mark.L0
@pytest.mark.parametrize(
    "change,reason",
    [
        ({"ci": 33}, "size envelope"),
        ({"co": 3}, "size envelope"),
        ({"co": 66}, "size envelope"),
        ({"n": 513}, "size envelope"),
        ({"h": 31}, "size envelope"),
        ({"w": 1025}, "size envelope"),
        ({"pad": 2}, "padding"),
        ({"r": 1}, "filter"),
    ],
)
def test_unqualified_declarations_decline(change, reason):
    with pytest.raises(ValueError, match=reason):
        require_supported(facts_for(**change))


@pytest.mark.L0
@pytest.mark.cpu_only_test
@pytest.mark.parametrize("tensor", ["image", "weight", "output"])
def test_non_channels_last_declines(tensor):
    assert_channels_last_required(FAMILY, tensor)


@pytest.mark.L0
def test_vector_divisibility_and_row_launch_limit():
    for config in CATALOG:
        if config.variant not in (0, 2):
            with pytest.raises(ValueError, match="illegal"):
                SELECTOR.validate(facts_for(co=6), config)
        if config.variant == 8:
            with pytest.raises(ValueError, match="illegal"):
                SELECTOR.validate(facts_for(ci=3), config)
    row = next(c for c in CATALOG if c.variant == 8 and c.get("row"))
    facts = facts_for(n=512, h=128)
    assert not indices_safe(facts, row)  # grid.y == 65536, despite small tensors
    assert indices_safe(facts_for(n=511, h=128), row)


@pytest.mark.L0
def test_index_bounds_include_masked_halo():
    facts = facts_for()
    image = replace(facts.image, dim=(1, 4, 1, (2**31 - 1) // 4))
    huge = replace(facts, image=image, output=replace(facts.output, dim=image.dim))
    for config in CATALOG:
        assert indices_safe(facts, config)
        assert not indices_safe(huge, config)


@pytest.mark.L0
@pytest.mark.parametrize("suffix", [("residual",), ("bias", "residual", "relu")])
def test_residual_declines(monkeypatch, suffix):
    pin_supported_target(monkeypatch)
    from cudnn.conv.frost.low_channel_engine import ConvLowChannelEngine

    with pytest.raises(NotImplementedError, match="residual"):
        ConvLowChannelEngine().check_support(graph_for(suffix=suffix))


@pytest.mark.L0
@pytest.mark.parametrize("suffix", [("bias",), ("relu",), ("bias", "relu")])
def test_supported_epilogue(suffix):
    require_supported(facts_for(suffix=suffix))


@pytest.mark.L0
@pytest.mark.parametrize("dtype", [cudnn.data_type.HALF, cudnn.data_type.BFLOAT16])
def test_intermediate_rounding_declines(monkeypatch, dtype):
    pin_supported_target(monkeypatch)
    from cudnn.conv.frost.low_channel_engine import ConvLowChannelEngine

    graph = graph_for(dtype=dtype, suffix=("bias", "relu"))
    graph.nodes[0].outputs["Y"].set_data_type(dtype)
    with pytest.raises(NotImplementedError, match="intermediate rounding"):
        ConvLowChannelEngine().check_support(graph)


@pytest.mark.L0
def test_mixed_bias_dtype_declines():
    facts = facts_for(suffix=("bias",))
    with pytest.raises(ValueError, match="bias"):
        require_supported(replace(facts, bias=replace(facts.bias, data_type=cudnn.data_type.FLOAT)))


def pin_supported_target(monkeypatch):
    from cudnn.conv.frost import engine_base, low_channel_engine
    from cudnn.frost import buffers, device

    monkeypatch.setattr(engine_base, "compute_capability", lambda ordinal: (10, 0))
    monkeypatch.setattr(device, "compute_capability", lambda ordinal: (10, 0))
    monkeypatch.setattr(buffers, "_DSL_STATE", (True, ("nvidia-cutlass-dsl", "4.8.0")))
    monkeypatch.setattr(low_channel_engine, "dsl_compiler_version", lambda: (13, 0))
