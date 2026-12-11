# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from small_dense_test_utils import DTYPES, MODULE_VARIANTS, bindings, build_small_dense, check, reference, require_variant, small_dense_runtime, workspace


def run_case(monkeypatch, handle, variant, dtype, **geometry):
    require_variant(variant)
    graph = build_small_dense(monkeypatch, handle=handle, variant=variant, dtype=dtype, **geometry)
    scratch = workspace(graph)
    for pattern in ("random", "border", "zeros"):
        pack, expected = bindings(graph, pattern=pattern)
        graph.execute(pack, scratch, handle=handle)
        check(list(pack.values())[-1], expected)


@pytest.mark.L0
@pytest.mark.parametrize("variant", MODULE_VARIANTS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_each_native_module(monkeypatch, cudnn_handle, small_dense_runtime, variant, dtype):
    run_case(monkeypatch, cudnn_handle, variant, dtype, suffix=("bias", "residual", "relu"))


@pytest.mark.L1
@pytest.mark.parametrize("variant", range(11))
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "suffix", [(), ("bias",), ("residual",), ("relu",), ("bias", "residual"), ("bias", "relu"), ("residual", "relu"), ("bias", "residual", "relu")]
)
def test_every_config_and_suffix(monkeypatch, cudnn_handle, small_dense_runtime, variant, dtype, suffix):
    run_case(monkeypatch, cudnn_handle, variant, dtype, suffix=suffix)


@pytest.mark.L1
@pytest.mark.parametrize("variant", [0, 3, 6, 7, 8])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("geometry", [dict(r=3, stride=1, pad=1, h=4, w=16), dict(r=3, stride=2, pad=0, ci=128, co=32)])
def test_spatial_filter_and_stride(monkeypatch, cudnn_handle, small_dense_runtime, variant, dtype, geometry):
    run_case(monkeypatch, cudnn_handle, variant, dtype, **geometry)


@pytest.mark.L1
@pytest.mark.parametrize("variant", [3, 4, 5])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("geometry", [dict(ci=65, co=25), dict(ci=511, co=159, r=3, stride=2, pad=1, n=1)])
def test_scalar_channel_tails(monkeypatch, cudnn_handle, small_dense_runtime, variant, dtype, geometry):
    run_case(monkeypatch, cudnn_handle, variant, dtype, **geometry)


@pytest.mark.L0
@pytest.mark.parametrize("variant", MODULE_VARIANTS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_bias_precedes_residual_cancellation(monkeypatch, cudnn_handle, small_dense_runtime, variant, dtype):
    require_variant(variant)
    graph = build_small_dense(monkeypatch, handle=cudnn_handle, variant=variant, dtype=dtype, suffix=("bias", "residual", "relu"))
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
@pytest.mark.parametrize("variant", [3, 7], ids=["direct", "split"])
def test_unequal_spatial_padding(monkeypatch, cudnn_handle, small_dense_runtime, variant):
    run_case(monkeypatch, cudnn_handle, variant, DTYPES[0], r=3, pad=(0, 1))
