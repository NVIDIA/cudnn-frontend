# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-only topology checks for dense forward convolution graphs."""

import cudnn
import pytest

from cudnn.conv.frost.graph_analyzer import analyze_fprop
from shared_engine_utils import make_graph

pytestmark = [pytest.mark.L0, pytest.mark.cpu_only_test]


def _dense_conv():
    graph = make_graph(image=(1, 64, 2, 7, 9), weight=(64, 64, 1, 3, 3), padding=(0, 1, 1), stride=(1, 1, 1), dilation=(1, 1, 1))
    acc = graph.nodes[0].outputs["Y"].set_output(False).set_data_type(cudnn.data_type.FLOAT)
    return graph, acc


@pytest.mark.parametrize(
    "alpha_op,residual_op,reverse,unary",
    [
        (None, None, False, False),
        ("mul", None, False, True),
        (None, "direct", True, False),
        (None, "scale", False, True),
        ("scale", "direct", True, True),
        ("mul", "scale", True, False),
        ("scale", "mul", False, True),
    ],
)
def test_dense_scale_residual(alpha_op, residual_op, reverse, unary):
    graph, acc = _dense_conv()

    def binary(mode, left, right):
        return getattr(graph, mode)(right, left) if reverse else getattr(graph, mode)(left, right)

    alpha = beta = residual = None
    if alpha_op:
        alpha = graph.tensor_scalar(1.0, cudnn.scalar_type.RUNTIME_PARAM).set_data_type(cudnn.data_type.FLOAT)
    if residual_op:
        residual = graph.tensor(dim=acc.dim, stride=acc.stride, data_type=cudnn.data_type.HALF)
        source = residual
        if residual_op != "direct":
            beta = alpha if reverse and alpha is not None else graph.tensor(dim=(1,), stride=(1,), data_type=cudnn.data_type.FLOAT, is_pass_by_value=True)
            source = binary(residual_op, residual, beta)
    result = binary(alpha_op, acc, alpha) if alpha_op else acc
    if residual_op:
        result = binary("add", result, source)
    binary_nodes = graph.nodes[1:]
    if unary:
        result = graph.relu(result, negative_slope=0.25)
    result.set_output(True).set_data_type(cudnn.data_type.HALF)
    analysis = analyze_fprop(graph)
    assert analysis.output is result
    assert analysis.epilogue == ("relu" if unary else "identity")
    assert analysis.epilogue_attrs == ((("negative_slope", 0.25),) if unary else ())
    matched_binary = []
    if alpha_op:
        assert analysis.alpha_scale is not None
        assert analysis.alpha_scale.alpha is alpha
        matched_binary.append(analysis.alpha_scale.scale_node)
    else:
        assert analysis.alpha_scale is None
    if residual_op:
        assert analysis.beta_residual is not None
        assert analysis.beta_residual.residual is residual and analysis.beta_residual.beta is beta
        matched_binary.append(analysis.beta_residual.add_node)
        if beta is not None:
            assert analysis.beta_residual.scale_node is not None
            matched_binary.append(analysis.beta_residual.scale_node)
        else:
            assert analysis.beta_residual.scale_node is None
    else:
        assert analysis.beta_residual is None
    assert set(matched_binary) == set(binary_nodes)


def test_dense_duplicate_names_cannot_hide_materialized_intermediate():
    graph, acc = _dense_conv()
    output = graph.relu(acc).set_output(True)
    acc.set_name(output.name)
    assert analyze_fprop(graph).output is output
    acc.set_output(True)
    with pytest.raises(NotImplementedError, match="virtual"):
        analyze_fprop(graph)


@pytest.mark.parametrize(
    "case,reason",
    [
        ("fanout", "consuming port"),
        ("repeated", "consuming port"),
        ("early_relu", "Unrecognized node"),
        ("disconnected", "Unrecognized node"),
        ("device_scale", "alpha"),
        ("vector", "alpha"),
        ("virtual", "virtual"),
        ("pbv", "residual"),
        ("attribute", "mode"),
        ("ports", "IN_1"),
        ("output", "OUT_0"),
    ],
)
def test_dense_declines_invalid_scale_residual(case, reason):
    graph, acc = _dense_conv()
    c = graph.tensor(dim=acc.dim, stride=acc.stride, is_virtual=case == "virtual", is_pass_by_value=case == "pbv")
    scalar = graph.tensor(dim=(2 if case == "vector" else 1,), stride=(1,), is_pass_by_value=case != "device_scale")
    scaled = graph.mul(acc, scalar)
    if case == "fanout":
        graph.relu(acc).set_output(True)
    elif case == "early_relu":
        scaled = graph.relu(scaled)
    elif case == "disconnected":
        graph.relu(c).set_output(True)
    elif case == "attribute":
        graph.nodes[-1].params["axis"] = 1
    elif case == "ports":
        graph.nodes[-1].inputs["IN_2"] = scalar
    result = graph.add(scaled, scaled if case == "repeated" else c)
    if case == "output":
        graph.nodes[-1].outputs["Y"] = graph.nodes[-1].outputs.pop("OUT_0")
    result.set_output(True)
    with pytest.raises(NotImplementedError, match=reason):
        analyze_fprop(graph)
