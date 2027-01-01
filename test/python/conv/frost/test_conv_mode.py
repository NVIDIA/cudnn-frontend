# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Convolution mode support for dense and block-scaled Frost graphs."""

from contextlib import nullcontext

import cudnn
import pytest

from cudnn.conv.frost.fprop_engine import FrostConvFpropEngine
from utils import requires_block_scale_cutedsl, requires_dense_cutedsl, requires_dense_frost_conv_sm, requires_frost_conv_sm

pytestmark = pytest.mark.L0


def _graph(block_scaled, mode, sfb_reordering=cudnn.tensor_reordering.F8_128x4):
    graph = cudnn.pygraph(intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)

    def tensor(name, shape, dtype, **kwargs):
        n, c, d, h, w = shape
        return graph.tensor(name=name, dim=shape, stride=(c * d * h * w, 1, h * w * c, w * c, c), data_type=dtype, **kwargs)

    input_dtype = cudnn.data_type.FP4_E2M1 if block_scaled else cudnn.data_type.BFLOAT16
    image = tensor("image", (1, 128, 4, 8, 8), input_dtype)
    weight = tensor("weight", (128, 128, 3, 3, 3), input_dtype)
    if block_scaled:
        sfa = tensor("SFA", (1, 8, 4, 8, 8), cudnn.data_type.FP8_E4M3)
        sfb = tensor("SFB", (128, 8, 3, 3, 3), cudnn.data_type.FP8_E4M3, reordering_type=sfb_reordering)
        image = graph.block_scale_dequantize(input=image, descale=sfa, block_size=(1, 16, 1, 1, 1))
        weight = graph.block_scale_dequantize(input=weight, descale=sfb, block_size=(1, 16, 1, 1, 1))

    mode_kwargs = {} if mode is None else {"convolution_mode": getattr(cudnn._pybind_module.convolution_mode, mode)}
    output = graph.conv_fprop(
        image,
        weight,
        pre_padding=(1, 1, 1),
        post_padding=(1, 1, 1),
        stride=(1, 1, 1),
        dilation=(1, 1, 1),
        **mode_kwargs,
    )
    output.set_output(True).set_data_type(cudnn.data_type.BFLOAT16).set_dim((1, 128, 4, 8, 8)).set_stride((32768, 1, 8192, 1024, 128))
    graph.validate()
    return graph


@pytest.mark.parametrize(
    "block_scaled",
    (
        pytest.param(False, marks=(requires_dense_cutedsl, requires_dense_frost_conv_sm), id="dense"),
        pytest.param(True, marks=(requires_block_scale_cutedsl, requires_frost_conv_sm), id="block-scaled"),
    ),
)
@pytest.mark.parametrize("mode", (None, "CROSS_CORRELATION", "CONVOLUTION"), ids=("default", "cross-correlation", "convolution"))
def test_frost_conv_convolution_mode(block_scaled, mode) -> None:
    graph = _graph(block_scaled, mode)
    expectation = (
        pytest.raises(NotImplementedError, match=r"frost_conv: expect convolution mode to be .*CROSS_CORRELATION but got .*CONVOLUTION")
        if mode == "CONVOLUTION"
        else nullcontext()
    )
    with expectation:
        FrostConvFpropEngine().check_support(graph)


@requires_block_scale_cutedsl
@requires_frost_conv_sm
@pytest.mark.parametrize(
    "mode,reordering,error",
    [
        ("CONVOLUTION", cudnn.tensor_reordering.F8_128x4, "expect convolution mode"),
        ("CROSS_CORRELATION", cudnn.tensor_reordering.NONE, "SFB must declare F8_128x4"),
    ],
    ids=["convolution", "unswizzled-sfb"],
)
def test_block_scale_explicit_plan_checks_support(monkeypatch, mode, reordering, error):
    from cudnn.engines.engine_ids import FROST_CONV_FPROP_ID_BASE

    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    graph = _graph(True, mode, reordering)
    graph.build_operation_graph()
    graph.create_execution_plan(FROST_CONV_FPROP_ID_BASE, None)
    graph.select_plan(0)
    with pytest.raises(NotImplementedError, match=error):
        graph.build_plans()
