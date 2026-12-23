# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
from cudnn.conv.frost.small_dense_configs import ADMITTED_CONFIGS
import torch
from conv_family_test_utils import assert_numerical_patterns
from small_dense_test_utils import FAMILY, knobs_for, DTYPES, bindings, build_small_dense, reference, require_config, small_dense_runtime, workspace
from small_dense_test_utils import (
    MODULE_CONFIGS,
    config_id,
    TREE_ROWS16_LOAD4,
    DIRECT_ROWS16_BLOCK64,
    DIRECT_ROWS32_BLOCK128,
    DIRECT_ROWS32_BLOCK32,
    VECTORIZED_ROWS32_LOAD8,
    SPLIT16_LOAD1,
    SPLIT8_LOAD2,
    POINTWISE_ROWS16_LOAD4,
    POINTWISE_ROWS4_LOAD8,
)


def run_case(monkeypatch, handle, config, dtype, **geometry):
    require_config(config)
    assert_numerical_patterns(
        FAMILY,
        monkeypatch,
        handle,
        build_kwargs=dict(knobs=knobs_for(config), dtype=dtype, **geometry),
        patterns=[(2088003, 0.2, pattern) for pattern in ("random", "border", "zeros")],
    )


@pytest.mark.L0
@pytest.mark.parametrize("config", MODULE_CONFIGS, ids=config_id)
@pytest.mark.parametrize("dtype", DTYPES)
def test_each_native_module(monkeypatch, cudnn_handle, small_dense_runtime, config, dtype):
    run_case(monkeypatch, cudnn_handle, config, dtype, suffix=("bias", "residual", "relu"))


@pytest.mark.L1
@pytest.mark.parametrize("config", ADMITTED_CONFIGS, ids=config_id)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "suffix", [(), ("bias",), ("residual",), ("relu",), ("bias", "residual"), ("bias", "relu"), ("residual", "relu"), ("bias", "residual", "relu")]
)
def test_every_config_and_suffix(monkeypatch, cudnn_handle, small_dense_runtime, config, dtype, suffix):
    run_case(monkeypatch, cudnn_handle, config, dtype, suffix=suffix)


@pytest.mark.L1
@pytest.mark.parametrize("config", [TREE_ROWS16_LOAD4, DIRECT_ROWS16_BLOCK64, VECTORIZED_ROWS32_LOAD8, SPLIT16_LOAD1, SPLIT8_LOAD2], ids=config_id)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("geometry", [dict(r=3, stride=1, pad=1, h=4, w=16), dict(r=3, stride=2, pad=0, ci=128, co=32)])
def test_spatial_filter_and_stride(monkeypatch, cudnn_handle, small_dense_runtime, config, dtype, geometry):
    run_case(monkeypatch, cudnn_handle, config, dtype, **geometry)


@pytest.mark.L1
@pytest.mark.parametrize("config", [DIRECT_ROWS16_BLOCK64, DIRECT_ROWS32_BLOCK128, DIRECT_ROWS32_BLOCK32], ids=config_id)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("geometry", [dict(ci=65, co=25), dict(ci=511, co=159, r=3, stride=2, pad=1, n=1)])
def test_scalar_channel_tails(monkeypatch, cudnn_handle, small_dense_runtime, config, dtype, geometry):
    run_case(monkeypatch, cudnn_handle, config, dtype, **geometry)


@pytest.mark.parametrize("config", [pytest.param(SPLIT16_LOAD1, marks=pytest.mark.L0), pytest.param(SPLIT8_LOAD2, marks=pytest.mark.L1)], ids=config_id)
@pytest.mark.parametrize("dtype", DTYPES)
def test_split_k_odd_channels(monkeypatch, cudnn_handle, small_dense_runtime, config, dtype):
    # Odd Ci selects scalar loads for both image and weight tiles.
    run_case(monkeypatch, cudnn_handle, config, dtype, n=2, h=7, w=9, ci=65, co=24, r=3, pad=1)


@pytest.mark.L0
@pytest.mark.parametrize("config,r,pad", [(TREE_ROWS16_LOAD4, 3, 1), (POINTWISE_ROWS16_LOAD4, 1, 0)], ids=["tree_3x3", "pointwise_1x1"])
@pytest.mark.parametrize("dtype", DTYPES)
def test_reduction_tail_masks(monkeypatch, cudnn_handle, small_dense_runtime, config, dtype, r, pad):
    # Ci is vector-aligned, but the reduction ends inside the final load tile.
    run_case(monkeypatch, cudnn_handle, config, dtype, n=2, h=7, w=9, ci=72, co=24, r=r, pad=pad)


@pytest.mark.L0
@pytest.mark.parametrize("config", MODULE_CONFIGS, ids=config_id)
@pytest.mark.parametrize("dtype", DTYPES)
def test_bias_precedes_residual_cancellation(monkeypatch, cudnn_handle, small_dense_runtime, config, dtype):
    require_config(config)
    graph = build_small_dense(monkeypatch, handle=cudnn_handle, config=config, dtype=dtype, suffix=("bias", "residual", "relu"))
    pack, _ = bindings(graph)
    for tensor, value in pack.items():
        if tensor.name == "image":
            value.zero_()
            value[:, 0].fill_(1)
        elif tensor.name == "weight":
            value.zero_()
            value[:, 0].fill_(32768)
        elif tensor.name == "bias":
            value.fill_(-32768)
        elif tensor.name == "residual":
            value.fill_(2**-10)
    expected = reference(graph, pack)
    # Control: adding residual before bias loses it in FP32. This is an exact
    # order detector, independent of the looser ordinary numerical tolerance.
    wrong_order = (torch.tensor(32768.0) + torch.tensor(2**-10)) - 32768.0
    assert wrong_order.item() == 0 and torch.all(expected == 2**-10)
    graph.execute(pack, workspace(graph), handle=cudnn_handle)
    actual = list(pack.values())[-1]
    torch.testing.assert_close(actual.cpu().float(), expected, atol=0, rtol=0)


@pytest.mark.L0
@pytest.mark.parametrize("config", MODULE_CONFIGS, ids=config_id)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("auxiliary", [("bias",), ("residual",), ("bias", "residual")], ids=["bias", "residual", "bias_residual"])
@pytest.mark.parametrize("relu", [False, True], ids=["linear", "relu"])
def test_auxiliary_nonfinite(monkeypatch, cudnn_handle, small_dense_runtime, config, dtype, auxiliary, relu):
    require_config(config)
    suffix = auxiliary + (("relu",) if relu else ())
    graph = build_small_dense(monkeypatch, handle=cudnn_handle, config=config, dtype=dtype, suffix=suffix)
    pack, _ = bindings(graph, pattern="zeros")
    by_name = {tensor.name: value for tensor, value in pack.items()}
    by_name["image"].fill_(0.125)
    by_name["weight"].fill_(0.25)
    # Disjoint channels distinguish each auxiliary input, with finite controls
    # alongside NaN and both infinity signs. The convolution is exactly eight.
    for index, name in enumerate(auxiliary):
        value = by_name[name]
        specials = value.new_tensor([float("nan"), float("inf"), -float("inf"), -16, 2])
        value[:, index * 5 : (index + 1) * 5] = specials.reshape(1, 5, 1, 1)
    expected = reference(graph, pack)
    actual = list(pack.values())[-1]
    # A finite sentinel cannot masquerade as an expected NaN if a store is lost.
    actual.fill_(-123)
    graph.execute(pack, workspace(graph), handle=cudnn_handle)
    torch.testing.assert_close(actual.cpu().float(), expected, atol=0, rtol=0, equal_nan=True)


@pytest.mark.L1
@pytest.mark.parametrize("config", [DIRECT_ROWS16_BLOCK64, SPLIT16_LOAD1], ids=config_id)
def test_unequal_spatial_padding(monkeypatch, cudnn_handle, small_dense_runtime, config):
    run_case(monkeypatch, cudnn_handle, config, DTYPES[0], r=3, pad=(0, 1))


@pytest.mark.parametrize(
    "config,ci",
    [
        pytest.param(
            config,
            ci,
            marks=(pytest.mark.L0 if (config in MODULE_CONFIGS and ci == 64) or (config, ci) == (DIRECT_ROWS16_BLOCK64, 65) else pytest.mark.L1),
        )
        for config in ADMITTED_CONFIGS
        for ci in ((64, 65) if config in (DIRECT_ROWS16_BLOCK64, DIRECT_ROWS32_BLOCK128, DIRECT_ROWS32_BLOCK32) else (64,))
    ],
    ids=lambda value: config_id(value) if not isinstance(value, int) else str(value),
)
@pytest.mark.parametrize("dtype", DTYPES)
def test_padded_nonfinite_weights(monkeypatch, cudnn_handle, small_dense_runtime, config, ci, dtype):
    require_config(config)
    # Pointwise supports only 1x1 without padding; it is a nonfinite control.
    pointwise = config in (POINTWISE_ROWS16_LOAD4, POINTWISE_ROWS4_LOAD8)
    direct = config in (DIRECT_ROWS16_BLOCK64, DIRECT_ROWS32_BLOCK128, DIRECT_ROWS32_BLOCK32, VECTORIZED_ROWS32_LOAD8)
    graph = build_small_dense(
        monkeypatch, handle=cudnn_handle, config=config, dtype=dtype, n=1, ci=ci, co=24, h=7, w=7, r=1 if pointwise else 3, pad=0 if pointwise else 1
    )
    pack, _ = bindings(graph, pattern="zeros")
    weight = next(value for tensor, value in pack.items() if tensor.name == "weight")
    actual = list(pack.values())[-1]
    scratch = workspace(graph)
    # Odd channels exercise both scalar halves of a packed reduction step.
    for channel in ((0, 1) if ci % 2 else (0,)):
        for special in (1.0, float("nan"), float("inf"), -float("inf")):
            weight.zero_()
            weight[0, channel, 0, 0] = special
            expected = reference(graph, pack)
            # Zero times a nonfinite weight is NaN even at a padded input tap.
            assert torch.isnan(expected).sum().item() == (0 if special == 1.0 else 49)
            documented = expected.clone()
            if direct:
                # Only the top row and left column skip this top-left weight.
                documented[0, 0, 0, :] = 0
                documented[0, 0, :, 0] = 0
            actual.fill_(-123)
            graph.execute(pack, scratch, handle=cudnn_handle)
            torch.testing.assert_close(actual.cpu().float(), documented, atol=0, rtol=0, equal_nan=True)
