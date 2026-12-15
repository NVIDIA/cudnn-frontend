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


@pytest.mark.L1
@pytest.mark.parametrize("config", [DIRECT_ROWS16_BLOCK64, SPLIT16_LOAD1], ids=config_id)
def test_unequal_spatial_padding(monkeypatch, cudnn_handle, small_dense_runtime, config):
    run_case(monkeypatch, cudnn_handle, config, DTYPES[0], r=3, pad=(0, 1))
