# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import cudnn

from cudnn.conv.frost.low_channel_configs import CATALOG, SCHEMA, TCGEN_FLAT
from low_channel_test_utils import FAMILY, MODULE_CONFIGS, REGISTER_MMA, bindings, build_low_channel, config_id, reference, require_lane
from conv_family_test_utils import assert_numerical_patterns


@pytest.fixture(autouse=True)
def low_channel_lane():
    require_lane()


def run_case(monkeypatch, cudnn_handle, config, dtype, geometry, patterns=("random",), **shape):
    r, stride, pad = geometry
    assert_numerical_patterns(
        FAMILY,
        monkeypatch,
        cudnn_handle,
        build_kwargs=dict(knobs=SCHEMA.to_knobs(config), dtype=dtype, r=r, stride=stride, pad=pad, **shape),
        patterns=[(208811 + i, 0.2, pattern) for i, pattern in enumerate(patterns)],
    )


@pytest.mark.L0
@pytest.mark.parametrize("dtype", [cudnn.data_type.HALF, cudnn.data_type.BFLOAT16])
def test_low_channel_native_smoke(monkeypatch, cudnn_handle, dtype):
    # One register-MMA and one tcgen05 check establish both native paths.
    for config in (REGISTER_MMA, TCGEN_FLAT):
        run_case(monkeypatch, cudnn_handle, config, dtype, (3, 1, 1))
        run_case(monkeypatch, cudnn_handle, config, dtype, (3, 1, 1), suffix=("bias", "relu"))


@pytest.mark.L1
@pytest.mark.parametrize("config", CATALOG, ids=config_id)
@pytest.mark.parametrize("dtype", [cudnn.data_type.HALF, cudnn.data_type.BFLOAT16])
@pytest.mark.parametrize("geometry", [(3, 1, 1), (3, 2, 0), (7, 1, 0), (7, 2, 1)])
def test_every_selectable_config(monkeypatch, cudnn_handle, config, dtype, geometry):
    run_case(monkeypatch, cudnn_handle, config, dtype, geometry, ("random", "border", "zeros", "constant", "unbalanced"))


@pytest.mark.L1
@pytest.mark.parametrize("ci,co", [(1, 4), (3, 6), (7, 24), (32, 64)])
@pytest.mark.parametrize("dtype", [cudnn.data_type.HALF, cudnn.data_type.BFLOAT16])
def test_channel_tails(monkeypatch, cudnn_handle, ci, co, dtype):
    from cudnn.conv.frost.low_channel_configs import legal
    from low_channel_test_utils import facts_for

    facts = facts_for(ci=ci, co=co, r=7, stride=2, pad=1)
    for config in CATALOG:
        if legal(facts, config):
            run_case(monkeypatch, cudnn_handle, config, dtype, (7, 2, 1), ci=ci, co=co)


@pytest.mark.L1
@pytest.mark.parametrize("config", CATALOG, ids=config_id)
@pytest.mark.parametrize("dtype", [cudnn.data_type.HALF, cudnn.data_type.BFLOAT16])
@pytest.mark.parametrize("suffix", [("bias",), ("relu",), ("bias", "relu")])
def test_epilogue_numerics(monkeypatch, cudnn_handle, config, dtype, suffix):
    run_case(monkeypatch, cudnn_handle, config, dtype, (7, 2, 1), ("random", "constant", "border"), suffix=suffix)


@pytest.mark.L0
@pytest.mark.parametrize("config", MODULE_CONFIGS, ids=config_id)
@pytest.mark.parametrize("dtype", [cudnn.data_type.HALF, cudnn.data_type.BFLOAT16])
@pytest.mark.parametrize("relu", [False, True], ids=["linear", "relu"])
def test_bias_nonfinite(monkeypatch, cudnn_handle, config, dtype, relu):
    suffix = ("bias", "relu") if relu else ("bias",)
    graph = build_low_channel(monkeypatch, knobs=SCHEMA.to_knobs(config), dtype=dtype, suffix=suffix)
    pack, _ = bindings(graph, pattern="zeros")
    x, weight, bias, actual = pack.values()
    x.fill_(0.125)
    weight.fill_(0.25)
    bias.zero_()
    bias[:, :5] = bias.new_tensor([float("nan"), float("inf"), -float("inf"), -16, 2]).reshape(1, 5, 1, 1)
    expected = reference(x, weight, actual.shape, (1, 1), (1, 1)).float() + bias.float()
    if relu:
        expected = expected.clamp_min(0)
    # A finite sentinel detects a lost store in the NaN channel too.
    actual.fill_(-123)
    previous = cudnn.get_stream(cudnn_handle)
    try:
        cudnn.set_stream(cudnn_handle, torch.cuda.current_stream().cuda_stream)
        graph.execute(pack, None, handle=cudnn_handle)
        torch.testing.assert_close(actual, expected.to(actual.dtype), atol=0, rtol=0, equal_nan=True)
    finally:
        cudnn.set_stream(cudnn_handle, previous)


@pytest.mark.L0
@pytest.mark.parametrize("config", MODULE_CONFIGS, ids=config_id)
@pytest.mark.parametrize("dtype", [cudnn.data_type.HALF, cudnn.data_type.BFLOAT16])
def test_padded_nonfinite_weights(monkeypatch, cudnn_handle, config, dtype):
    graph = build_low_channel(monkeypatch, knobs=SCHEMA.to_knobs(config), dtype=dtype)
    pack, _ = bindings(graph, pattern="zeros")
    x, weight, actual = pack.values()
    x.fill_(0.125)
    weight.fill_(0.25)
    # Top-left filter taps multiply zero padding at the top/left output edges.
    weight[:3, 0, 0, 0] = weight.new_tensor([float("nan"), float("inf"), -float("inf")])
    expected = reference(x, weight, actual.shape, (1, 1), (1, 1)).to(actual.dtype)
    assert torch.isnan(expected[:, :3, 0, 0]).all()
    assert torch.isposinf(expected[:, 1, 1:, 1:]).all()
    assert torch.isneginf(expected[:, 2, 1:, 1:]).all()
    actual.fill_(-123)
    previous = cudnn.get_stream(cudnn_handle)
    try:
        cudnn.set_stream(cudnn_handle, torch.cuda.current_stream().cuda_stream)
        graph.execute(pack, None, handle=cudnn_handle)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0, equal_nan=True)
    finally:
        cudnn.set_stream(cudnn_handle, previous)


@pytest.mark.L0
@pytest.mark.parametrize("config", MODULE_CONFIGS, ids=config_id)
@pytest.mark.parametrize("dtype", [cudnn.data_type.HALF, cudnn.data_type.BFLOAT16])
def test_reduction_tail_per_module(monkeypatch, cudnn_handle, config, dtype):
    from cudnn.conv.frost.low_channel_configs import SELECTOR
    from low_channel_test_utils import facts_for

    # 3*3*4=36 is partial for 16-wide MMA, 48-wide windows and 32-wide
    # tcgen05; row-padded loads have 3*4=12 live elements in each 16-wide row.
    SELECTOR.validate(facts_for(ci=4, co=16), config)
    run_case(monkeypatch, cudnn_handle, config, dtype, (3, 1, 1), ("random", "border"), ci=4, co=16)


@pytest.mark.L0
@pytest.mark.parametrize("config", [c for c in MODULE_CONFIGS if c.variant != TCGEN_FLAT.variant], ids=config_id)
@pytest.mark.parametrize("dtype", [cudnn.data_type.HALF, cudnn.data_type.BFLOAT16])
def test_odd_input_channels_per_register_module(monkeypatch, cudnn_handle, config, dtype):
    from cudnn.conv.frost.low_channel_configs import SELECTOR
    from low_channel_test_utils import facts_for

    # Odd Ci takes the separate half-load path, including the final lone half.
    # tcgen05 admits only Ci divisible by four and has no odd-Ci branch.
    SELECTOR.validate(facts_for(ci=3, co=16), config)
    run_case(monkeypatch, cudnn_handle, config, dtype, (3, 1, 1), ("random", "border"), ci=3, co=16)
