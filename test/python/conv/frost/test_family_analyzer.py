# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Graph-fact contracts, independent of compilation and heuristic choices."""

from itertools import combinations

import cudnn
import pytest

from shared_engine_utils import make_graph, channels_last

pytestmark = pytest.mark.L0


def facts(graph):
    from cudnn.conv.frost.fprop_heuristics import analyze_facts as analyze

    return graph._facts_for(analyze)


@pytest.mark.parametrize("dtype", [cudnn.data_type.HALF, cudnn.data_type.BFLOAT16])
@pytest.mark.parametrize("suffix", [s for n in range(4) for s in combinations(("bias", "residual", "relu"), n)])
def test_accepts_grouped_fusion_and_records_precision(dtype, suffix):
    graph = make_graph(dtype=dtype, suffix=suffix)
    result = facts(graph)
    assert result.reason is None
    f = result.require_2d()
    assert f.groups == 2 and not f.depthwise
    assert f.image.dim == (2, 6, 7, 9)
    assert f.output.dim == (2, 12, 7, 9)
    assert f.stride == (1, 1) and f.pre_padding == f.post_padding == (1, 1)
    assert bool(f.bias) == ("bias" in suffix)
    assert bool(f.residual) == ("residual" in suffix)
    assert f.relu == ("relu" in suffix)
    assert f.intermediate_dtypes == (cudnn.data_type.FLOAT,) * len(suffix)


def test_depthwise_multiplier_and_ordinary_dense():
    depthwise = facts(make_graph(image=(1, 6, 7, 9), weight=(12, 1, 3, 3))).require_2d()
    assert depthwise.depthwise and depthwise.channel_multiplier == 2
    dense = facts(make_graph(weight=(12, 6, 3, 3))).require_2d()
    assert dense.groups == 1 and not dense.depthwise and dense.channel_multiplier is None


@pytest.mark.parametrize("stride,dilation,spatial", [((2, 3), (1, 1), (4, 3)), ((1, 1), (2, 3), (5, 5)), ((2, 2), (2, 1), (3, 5))])
@pytest.mark.parametrize("intermediate", [cudnn.data_type.FLOAT, cudnn.data_type.HALF])
def test_strided_dilated_depthwise_fusion_preserves_geometry_and_rounding(stride, dilation, spatial, intermediate):
    graph = make_graph(image=(2, 6, 7, 9), weight=(12, 1, 3, 3), stride=stride, dilation=dilation, suffix=("bias", "residual", "relu"))
    for node in graph.nodes[:-1]:
        next(iter(node.outputs.values())).set_data_type(intermediate)
    f = facts(graph).require_2d()
    # Explicit expected extents are independent of the builder/reader formula.
    assert f.output.dim == (2, 12, *spatial)
    assert f.residual.dim == f.output.dim
    assert f.stride == stride and f.dilation == dilation
    assert f.groups == 6 and f.depthwise and f.channel_multiplier == 2
    assert f.intermediate_dtypes == (intermediate,) * 3


def test_unexpected_2d_reader_failure_warns_with_traceback(monkeypatch, caplog):
    import logging
    from cudnn.conv.frost import family_analyzer

    def broken_reader(graph):
        raise RuntimeError("injected reader defect")

    monkeypatch.setattr(family_analyzer, "_analyze_2d", broken_reader)
    with caplog.at_level(logging.WARNING, logger="cudnn.conv.frost.family_analyzer"):
        result = facts(make_graph())
    records = [r for r in caplog.records if r.name == "cudnn.conv.frost.family_analyzer"]
    assert len(records) == 1, "unexpected reader exceptions must emit one WARNING"
    assert records[0].levelno == logging.WARNING and records[0].exc_info[0] is RuntimeError
    assert "broken_reader" in records[0].getMessage() and "injected reader defect" in records[0].getMessage()
    assert result.conv2d is None and "injected reader defect" in result.reason


@pytest.mark.parametrize("channels_out", [1, 8])
def test_single_input_channel_is_dense(channels_out):
    f = facts(make_graph(image=(2, 1, 7, 9), weight=(channels_out, 1, 3, 3))).require_2d()
    assert f.groups == 1
    assert not f.depthwise
    assert f.channel_multiplier is None


@pytest.mark.parametrize("stride", [(12, 1, 1, 1), (0, 1, 0, 0), (123, 1, 55, 9)])
def test_singleton_strides_do_not_change_channels_last_layout(stride):
    graph = make_graph(suffix=("bias", "residual", "relu"))
    bias = graph.nodes[1].inputs["IN_1"]
    # The ordinary contiguous spelling of (1, K, 1, 1).
    bias.set_stride(stride)
    f = facts(graph).require_2d()
    assert f.bias.uid == bias.uid and f.bias.stride == stride


def test_virtual_intermediates_need_geometry_and_precision_without_storage_layout():
    graph = make_graph(suffix=("bias", "residual", "relu"))
    for node in graph.nodes[:-1]:
        current = next(iter(node.outputs.values()))
        current.set_stride((756, 63, 9, 1))
    f = facts(graph).require_2d()
    assert f.intermediate_dtypes == (cudnn.data_type.FLOAT,) * 3
    assert f.output.stride == channels_last(f.output.dim)


@pytest.mark.parametrize("suffix", [("residual",), ("bias", "residual", "relu")])
def test_exact_output_geometry_is_residual_when_batch_and_height_are_one(suffix):
    graph = make_graph(image=(1, 6, 1, 9), weight=(12, 3, 1, 3), padding=(0, 1), suffix=suffix)
    f = facts(graph).require_2d()
    assert f.residual is not None and f.residual.dim == f.output.dim == (1, 12, 1, 9)
    assert bool(f.bias) == ("bias" in suffix)


@pytest.mark.parametrize("suffix", [("residual",), ("bias", "residual"), ("residual", "bias")])
def test_full_output_channel_broadcast_ambiguity_preserves_add_order(suffix):
    graph = make_graph(image=(1, 6, 3, 3), weight=(12, 3, 3, 3), padding=(0, 0), suffix=suffix)
    f = facts(graph).require_2d()
    adds = [node for node in graph.nodes if node.node_type == cudnn.NodeType.POINTWISE]
    assert f.output.dim == (1, 12, 1, 1)
    assert f.residual.uid == adds[-1].inputs["IN_1"].uid
    if len(adds) == 2:
        # Both operands have identical geometry: retain first-add/second-add
        # order as canonical bias/residual, regardless of tensor names.
        assert f.bias.uid == adds[0].inputs["IN_1"].uid
    else:
        assert f.bias is None
    assert f.intermediate_dtypes == (cudnn.data_type.FLOAT,) * len(adds)


@pytest.mark.parametrize("relu", [False, True])
def test_accepts_public_fe_bias_builder(relu):
    graph = make_graph()
    current = graph.nodes[0].outputs["Y"]
    current.set_is_virtual(True).set_data_type(cudnn.data_type.FLOAT)
    bias = graph.tensor(dim=(1, 12, 1, 1), stride=(12, 1, 1, 1), data_type=cudnn.data_type.HALF, name="bias")
    current = graph.bias(input=current, bias=bias, name="bias_op")
    current.set_dim((2, 12, 7, 9)).set_stride(channels_last((2, 12, 7, 9)))
    if relu:
        current = graph.relu(input=current)
        current.set_dim((2, 12, 7, 9)).set_stride(channels_last((2, 12, 7, 9)))
    current.set_output(True).set_data_type(cudnn.data_type.HALF)
    f = facts(graph).require_2d()
    assert f.bias.uid == bias.uid and f.residual is None and f.relu == relu


@pytest.mark.parametrize("dtype_name,expected", [("float16", cudnn.data_type.HALF), ("bfloat16", cudnn.data_type.BFLOAT16)])
def test_normalizes_torch_tensor_dtype_through_fe_accessor(dtype_name, expected):
    import torch

    graph = make_graph(dtype=expected, suffix=("bias", "residual", "relu"))
    for tensor in graph.tensors.values():
        if not tensor.is_virtual:
            tensor.set_data_type(getattr(torch, dtype_name))
    f = facts(graph).require_2d()
    assert all(t.data_type == expected for t in f.bindings)


@pytest.mark.parametrize("error", [RuntimeError, ValueError])
def test_2d_reader_failure_records_diagnostic(monkeypatch, error):
    from cudnn.conv.frost import family_analyzer as module

    def fail(graph):
        raise error("injected reader failure")

    monkeypatch.setattr(module, "_analyze_2d", fail)
    result = facts(make_graph())
    assert result.conv2d is None
    assert error.__name__ in result.reason and "injected reader failure" in result.reason


@pytest.mark.parametrize("error", [RuntimeError, ValueError])
def test_dense_reader_retains_upstream_exception_behavior(monkeypatch, error):
    from cudnn.conv.frost import fprop_heuristics as heuristics

    def fail(graph):
        raise error("injected dense reader failure")

    monkeypatch.setattr(heuristics, "analyze_fprop", fail)
    graph = make_graph(image=(1, 64, 2, 7, 9), weight=(64, 64, 1, 3, 3), padding=(0, 1, 1), stride=(1, 1, 1), dilation=(1, 1, 1))
    with pytest.raises(error, match="injected dense reader failure"):
        facts(graph)
    # A 2D graph never calls the dense reader, even for shared fused grammar.
    assert facts(make_graph(suffix=("bias", "relu"))).require_2d().bias is not None


def test_2d_reader_exception_preserves_optout_backend_planning(monkeypatch, cudnn_handle):
    from cudnn.conv.frost import family_analyzer as module

    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "0")

    def fail(graph):
        raise RuntimeError("injected reader failure")

    monkeypatch.setattr(module, "_analyze_2d", fail)
    graph = make_graph()
    graph._handle = cudnn_handle
    graph.validate()
    graph.build_operation_graph()
    graph.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    graph.check_support()
    assert graph.get_execution_plan_count() > 0
    graph.build_plans()
    assert graph.selected_engine is None


@pytest.mark.parametrize(
    "case,reason",
    [
        ("layout", "channels-last"),
        ("dtype", "fp16/bf16"),
        ("groups", "divis"),
        ("output", "output shape"),
        ("compute", "FP32"),
        ("order", "order"),
        ("materialized", "virtual"),
        ("disconnected", "unrecognized"),
        ("fanout", "consumer"),
        ("bias", "broadcast"),
        ("residual", "residual"),
        ("relu", "ReLU"),
        ("index", "32-bit"),
        ("padding", "padding"),
        ("stride", "stride"),
        ("mode", "convolution mode"),
        ("virtual_input", "input"),
        ("virtual_output", "output"),
        ("reordered", "reordering"),
        ("pbv", "pass-by-value"),
    ],
)
def test_declines_with_concrete_reason(case, reason):
    graph = make_graph(suffix=("bias", "residual", "relu"))
    x, w = graph.nodes[0].inputs.values()
    conv = graph.nodes[0]
    if case == "layout":
        x.set_stride((378, 63, 9, 1))
    elif case == "dtype":
        x.set_data_type(cudnn.data_type.FLOAT)
    elif case == "groups":
        x.set_dim((2, 7, 7, 9))
        x.set_stride(channels_last(x.dim))
    elif case == "output":
        graph.nodes[-1].outputs["OUT_0"].set_dim((2, 12, 6, 9))
    elif case == "compute":
        conv.compute_data_type = cudnn.data_type.HALF
    elif case == "order":
        graph = make_graph(suffix=("relu", "bias"))
    elif case == "materialized":
        conv.outputs["Y"].set_output(True)
    elif case == "disconnected":
        graph.relu(x, name="unrelated").set_output(True)
    elif case == "fanout":
        graph.relu(conv.outputs["Y"], name="branch").set_output(True)
    elif case == "bias":
        graph.nodes[1].inputs["IN_1"].set_dim((1, 12, 1, 2))
    elif case == "residual":
        graph.nodes[2].inputs["IN_1"].set_stride((756, 63, 9, 1))
    elif case == "relu":
        graph.nodes[-1].params["negative_slope"] = 0.5
    elif case == "index":
        graph = make_graph(image=(2**30, 6, 7, 9))
    elif case in ("padding", "stride"):
        conv.params[case] = (-1, 1) if case == "padding" else (0, 1)
    elif case == "mode":
        conv.params["convolution_mode"] = "invalid"
    elif case == "virtual_input":
        x.set_is_virtual(True)
    elif case == "virtual_output":
        graph.nodes[-1].outputs["OUT_0"].set_is_virtual(True)
    elif case == "reordered":
        x.set_reordering_type(cudnn.tensor_reordering.F8_128x4)
    elif case == "pbv":
        x.set_is_pass_by_value(True)
    result = facts(graph)
    assert result.conv2d is None
    with pytest.raises(NotImplementedError, match=reason):
        result.require_2d()


def test_legacy_description_survives_2d_decline():
    from cudnn.conv.frost.graph_analyzer import analyze_fprop as legacy

    graph = make_graph(image=(1, 64, 2, 7, 9), weight=(64, 64, 1, 3, 3), padding=(0, 1, 1), stride=(1, 1, 1), dilation=(1, 1, 1), suffix=("tanh",))
    old, result = legacy(graph), facts(graph)
    assert result == old
    assert not hasattr(result, "conv2d")


def test_legacy_decline_does_not_hide_new_fusion():
    from cudnn.conv.frost.graph_analyzer import analyze_fprop as dense

    graph = make_graph(suffix=("bias", "relu"))
    result = facts(graph)
    assert result.require_2d().bias is not None
    with pytest.raises(NotImplementedError, match="unsupported unary epilogue"):
        dense(graph)


def test_facts_recompute_while_mutable_and_share_once_frozen(monkeypatch):
    from cudnn.conv.frost import family_analyzer as module

    graph = make_graph()
    assert facts(graph) is not facts(graph)
    graph.nodes[0].inputs["image"].set_stride((378, 63, 9, 1))
    assert "channels-last" in facts(graph).reason
    graph = make_graph()
    graph._freeze()
    first = facts(graph)
    monkeypatch.setattr(module, "_analyze_2d", lambda graph: pytest.fail("read a frozen graph twice"))
    assert facts(graph) is first


def test_dense_analysis_is_independent_of_the_family_cache():
    from cudnn.conv.frost.fprop_engine import analyze_fprop as dense

    graph = make_graph(image=(1, 64, 2, 7, 9), weight=(64, 64, 1, 3, 3), padding=(0, 1, 1), stride=(1, 1, 1), dilation=(1, 1, 1))
    graph._freeze()
    assert dense(graph) == facts(graph)
    assert dense(graph) is not facts(graph)


def test_family_facts_resolve_target_without_a_graph_handle(monkeypatch):
    from cudnn.frost import device

    monkeypatch.setattr(device, "current_device", lambda: 7)
    monkeypatch.setattr(device, "compute_capability", lambda ordinal: (10, 7) if ordinal == 7 else pytest.fail("wrong target device"))
    assert facts(make_graph()).require_2d().device_cc == (10, 7)


def test_target_query_failure_declines_new_reader_only(monkeypatch):
    from cudnn.frost import device

    def fail():
        raise RuntimeError("injected device query failure")

    monkeypatch.setattr(device, "current_device", fail)
    result = facts(make_graph())
    assert result.conv2d is None
    assert "injected device query failure" in result.reason
