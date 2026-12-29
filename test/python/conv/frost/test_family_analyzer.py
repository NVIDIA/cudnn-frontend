# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Graph-fact contracts, independent of compilation and heuristic choices."""

import cudnn
import pytest

from shared_engine_utils import make_graph, channels_last

pytestmark = pytest.mark.L0


def facts(graph):
    from cudnn.conv.frost.fprop_heuristics import analyze_facts as analyze

    return graph._facts_for(analyze)


@pytest.mark.parametrize("dtype", [cudnn.data_type.HALF, cudnn.data_type.BFLOAT16])
def test_accepts_plain_grouped_convolution(dtype):
    graph = make_graph(dtype=dtype)
    result = facts(graph)
    assert result.reason is None
    f = result.require_2d()
    assert f.groups == 2 and not f.depthwise
    assert f.image.dim == (2, 6, 7, 9)
    assert f.output.dim == (2, 12, 7, 9)
    assert f.stride == (1, 1) and f.pre_padding == f.post_padding == (1, 1)
    assert f.bias is f.residual is None and not f.relu
    assert f.intermediate_dtypes == ()


def test_depthwise_multiplier_and_ordinary_dense():
    depthwise = facts(make_graph(image=(1, 6, 7, 9), weight=(12, 1, 3, 3))).require_2d()
    assert depthwise.depthwise and depthwise.channel_multiplier == 2
    dense = facts(make_graph(weight=(12, 6, 3, 3))).require_2d()
    assert dense.groups == 1 and not dense.depthwise and dense.channel_multiplier is None


@pytest.mark.parametrize("dtype", [cudnn.data_type.HALF, cudnn.data_type.BFLOAT16])
@pytest.mark.parametrize(
    "suffix", [("bias",), ("residual",), ("relu",), ("bias", "residual"), ("bias", "relu"), ("residual", "relu"), ("bias", "residual", "relu")]
)
def test_accepts_ordered_epilogue_and_binds_only_external_tensors(dtype, suffix):
    graph = make_graph(dtype=dtype, suffix=suffix)
    f = facts(graph).require_2d()
    assert (f.bias is not None, f.residual is not None, f.relu) == tuple(op in suffix for op in ("bias", "residual", "relu"))
    assert f.output.uid == graph.nodes[-1].outputs["OUT_0"].uid
    assert f.intermediate_dtypes == (cudnn.data_type.FLOAT,) * len(suffix)
    expected = ["image", "weight", *(op for op in suffix if op != "relu"), f.output.name]
    assert [t.name for t in f.bindings] == expected
    assert all(not graph.tensors[t.name].is_virtual for t in f.bindings)
    if f.bias:
        assert f.bias.dim == (1, 12, 1, 1)
    if f.residual:
        assert f.residual.dim == f.output.dim == (2, 12, 7, 9)


@pytest.mark.parametrize("bias_mode", ["add", "bias"])
def test_epilogue_follows_edges_and_commutative_operands(bias_mode):
    graph = make_graph(suffix=("bias", "residual", "relu"), bias_mode=bias_mode)
    for node in graph.nodes[1:3]:
        node.inputs["IN_0"], node.inputs["IN_1"] = node.inputs["IN_1"], node.inputs["IN_0"]
    graph.nodes.reverse()
    f = facts(graph).require_2d()
    assert f.bias.name == "bias" and f.residual.name == "residual" and f.relu


def test_epilogue_preserves_declared_auxiliary_and_intermediate_dtypes():
    graph = make_graph(suffix=("bias", "residual", "relu"))
    graph.nodes[0].outputs["Y"].set_data_type(cudnn.data_type.HALF)
    graph.nodes[1].inputs["IN_1"].set_data_type(cudnn.data_type.FLOAT)
    graph.nodes[2].inputs["IN_1"].set_data_type(cudnn.data_type.DOUBLE)
    f = facts(graph).require_2d()
    assert f.intermediate_dtypes == (cudnn.data_type.HALF, cudnn.data_type.FLOAT, cudnn.data_type.FLOAT)
    assert f.bias.data_type == cudnn.data_type.FLOAT and f.residual.data_type == cudnn.data_type.DOUBLE


def test_explicit_default_relu_attributes_are_supported():
    graph = make_graph(suffix=("relu",))
    graph.nodes[-1].params.update(negative_slope=0.0, lower_clip=0.0, upper_clip=float("inf"))
    assert facts(graph).require_2d().relu


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("suffix", [("residual", "bias"), ("relu", "residual"), ("bias", "bias"), ("residual", "residual"), ("relu", "relu"), ("tanh",)])
def test_unsupported_epilogue_order_declines(suffix):
    with pytest.raises(NotImplementedError, match="suffix"):
        facts(make_graph(suffix=suffix)).require_2d()


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "case,reason",
    [
        ("fanout", "consumer"),
        ("observable", "intermediate"),
        ("virtual_aux", "external"),
        ("produced_aux", "external"),
        ("repeated_input", "operand"),
        ("cycle", "external|cycle"),
        ("bias_shape", "bias|residual"),
        ("residual_shape", "bias|residual"),
        ("aux_layout", "channels-last"),
        ("intermediate_shape", "intermediate shape"),
        ("pointwise_compute", "FP32"),
        ("negative_slope", "ReLU"),
        ("lower_clip", "ReLU"),
        ("upper_clip", "ReLU"),
        ("unknown_attr", "attributes"),
        ("add_attr", "attributes"),
        ("extra_input", "operand"),
        ("extra_output", "output"),
        ("duplicate_producer", "producer"),
    ],
)
def test_epilogue_rejects_unsupported_topology_and_attributes(case, reason):
    graph = make_graph(suffix=("bias", "residual", "relu"))
    conv, bias, residual, relu = graph.nodes
    intermediate = conv.outputs["Y"]
    if case == "fanout":
        graph.relu(intermediate, name="branch").set_output(True)
    elif case == "observable":
        intermediate.set_output(True)
    elif case == "virtual_aux":
        bias.inputs["IN_1"].set_is_virtual(True)
    elif case == "produced_aux":
        bias.inputs["IN_1"] = graph.relu(bias.inputs["IN_1"]).set_output(True)
    elif case == "repeated_input":
        bias.inputs["IN_1"] = intermediate
    elif case == "cycle":
        conv.inputs["image"] = relu.outputs["OUT_0"]
    elif case in ("bias_shape", "residual_shape"):
        (bias if case == "bias_shape" else residual).inputs["IN_1"].set_dim((1, 1, 7, 9))
    elif case == "aux_layout":
        residual.inputs["IN_1"].set_stride((756, 63, 9, 1))
    elif case == "intermediate_shape":
        intermediate.set_dim((2, 12, 6, 9))
    elif case == "pointwise_compute":
        bias.compute_data_type = cudnn.data_type.HALF
    elif case in ("negative_slope", "lower_clip", "upper_clip"):
        relu.params[case] = 0.5
    elif case in ("unknown_attr", "add_attr"):
        (relu if case == "unknown_attr" else bias).params["alpha"] = 2.0
    elif case == "extra_input":
        relu.inputs["IN_1"] = conv.inputs["image"]
    elif case == "extra_output":
        relu.outputs["OUT_1"] = graph.tensor(dim=(2, 12, 7, 9), stride=channels_last((2, 12, 7, 9)), data_type=cudnn.data_type.HALF)
    elif case == "duplicate_producer":
        graph.relu(conv.inputs["image"]).set_output(True)
        graph.nodes[-1].outputs["OUT_0"] = intermediate
    with pytest.raises(NotImplementedError, match=reason):
        facts(graph).require_2d()


@pytest.mark.parametrize("stride,dilation,spatial", [((2, 3), (1, 1), (4, 3)), ((1, 1), (2, 3), (5, 5)), ((2, 2), (2, 1), (3, 5))])
def test_strided_dilated_depthwise_preserves_geometry(stride, dilation, spatial):
    graph = make_graph(image=(2, 6, 7, 9), weight=(12, 1, 3, 3), stride=stride, dilation=dilation)
    f = facts(graph).require_2d()
    # Explicit expected extents are independent of the builder/reader formula.
    assert f.output.dim == (2, 12, *spatial)
    assert f.stride == stride and f.dilation == dilation
    assert f.groups == 6 and f.depthwise and f.channel_multiplier == 2
    assert f.intermediate_dtypes == ()


@pytest.mark.cpu_only_test
def test_unexpected_2d_reader_failure_warns_with_traceback(monkeypatch, caplog):
    import logging
    from cudnn.conv.frost import family_analyzer

    def failing_reader(graph):
        raise RuntimeError("injected reader defect")

    monkeypatch.setattr(family_analyzer, "_analyze_2d", failing_reader)
    with caplog.at_level(logging.WARNING, logger="cudnn.conv.frost.family_analyzer"):
        result = facts(make_graph())
    records = [r for r in caplog.records if r.name == "cudnn.conv.frost.family_analyzer"]
    assert len(records) == 1, "unexpected reader exceptions must emit one WARNING"
    assert records[0].levelno == logging.WARNING and records[0].exc_info[0] is RuntimeError
    assert "failing_reader" in records[0].getMessage() and "injected reader defect" in records[0].getMessage()
    assert result.conv2d is None and "injected reader defect" in result.reason


@pytest.mark.parametrize("channels_out", [1, 8])
def test_single_input_channel_is_dense(channels_out):
    f = facts(make_graph(image=(2, 1, 7, 9), weight=(channels_out, 1, 3, 3))).require_2d()
    assert f.groups == 1
    assert not f.depthwise
    assert f.channel_multiplier is None


@pytest.mark.parametrize("stride", [(12, 1, 1, 1), (0, 1, 0, 0), (123, 1, 55, 9)])
def test_singleton_strides_do_not_change_channels_last_layout(stride):
    graph = make_graph(image=(1, 6, 1, 1), weight=(12, 3, 1, 1), padding=(0, 0))
    output = graph.nodes[0].outputs["Y"]
    output.set_stride(stride)
    f = facts(graph).require_2d()
    assert f.output.uid == output.uid and f.output.stride == stride


@pytest.mark.parametrize("dtype_name,expected", [("float16", cudnn.data_type.HALF), ("bfloat16", cudnn.data_type.BFLOAT16)])
def test_normalizes_torch_tensor_dtype_through_fe_accessor(dtype_name, expected):
    import torch

    graph = make_graph(dtype=expected)
    for tensor in graph.tensors.values():
        if not tensor.is_virtual:
            tensor.set_data_type(getattr(torch, dtype_name))
    f = facts(graph).require_2d()
    assert all(t.data_type == expected for t in f.bindings)


@pytest.mark.cpu_only_test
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
    # A 2D graph never calls the dense reader.
    assert facts(make_graph()).require_2d().groups == 2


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


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "case,reason",
    [
        ("layout", "channels-last"),
        ("dtype", "fp16/bf16"),
        ("groups", "divis"),
        ("output", "output shape"),
        ("compute", "FP32"),
        ("order", "suffix"),
        ("disconnected", "disconnected"),
        ("fanout", "intermediate"),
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
    graph = make_graph()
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
        graph.nodes[0].outputs["Y"].set_dim((2, 12, 6, 9))
    elif case == "compute":
        conv.compute_data_type = cudnn.data_type.HALF
    elif case == "order":
        graph = make_graph(suffix=("relu", "bias"))
    elif case == "disconnected":
        graph.relu(x, name="unrelated").set_output(True)
    elif case == "fanout":
        graph.relu(conv.outputs["Y"], name="branch").set_output(True)
    elif case == "index":
        graph = make_graph(image=(2**30, 6, 7, 9))
    elif case in ("padding", "stride"):
        conv.params[case] = (-1, 1) if case == "padding" else (0, 1)
    elif case == "mode":
        conv.params["convolution_mode"] = "invalid"
    elif case == "virtual_input":
        x.set_is_virtual(True)
    elif case == "virtual_output":
        graph.nodes[0].outputs["Y"].set_is_virtual(True)
    elif case == "reordered":
        x.set_reordering_type(cudnn.tensor_reordering.F8_128x4)
    elif case == "pbv":
        x.set_is_pass_by_value(True)
    result = facts(graph)
    assert result.conv2d is None
    with pytest.raises(NotImplementedError, match=reason):
        result.require_2d()


def _dense_conv():
    graph = make_graph(image=(1, 64, 2, 7, 9), weight=(64, 64, 1, 3, 3), padding=(0, 1, 1), stride=(1, 1, 1), dilation=(1, 1, 1))
    acc = graph.nodes[0].outputs["Y"].set_output(False).set_data_type(cudnn.data_type.FLOAT)
    return graph, acc


@pytest.mark.cpu_only_test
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
def test_dense_scale_blend(alpha_op, residual_op, reverse, unary):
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
            beta = alpha if reverse else graph.tensor(dim=(1,), stride=(1,), data_type=cudnn.data_type.FLOAT, is_pass_by_value=True)
            source = binary(residual_op, residual, beta)
    result = binary(alpha_op, acc, alpha) if alpha_op else acc
    if residual_op:
        result = binary("add", result, source)
    binary_nodes = graph.nodes[1:]
    if unary:
        result = graph.relu(result, negative_slope=0.25)
    result.set_output(True).set_data_type(cudnn.data_type.HALF)
    analysis = facts(graph)
    assert analysis.output is result
    assert analysis.epilogue == ("relu" if unary else "identity")
    assert analysis.epilogue_attrs == ((("negative_slope", 0.25),) if unary else ())
    blend = analysis.scale_blend
    if not binary_nodes:
        assert blend is None
    else:
        assert blend.alpha is alpha and blend.beta is beta and blend.residual is residual
        assert set(blend.pointwise_nodes) == set(binary_nodes)


@pytest.mark.cpu_only_test
def test_dense_duplicate_names_cannot_hide_materialized_intermediate():
    from cudnn.conv.frost.graph_analyzer import analyze_fprop

    graph, acc = _dense_conv()
    output = graph.relu(acc).set_output(True)
    acc.set_name(output.name)
    assert analyze_fprop(graph).output is output
    acc.set_output(True)
    with pytest.raises(NotImplementedError, match="virtual"):
        analyze_fprop(graph)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "case", ["fanout", "repeated", "early_relu", "disconnected", "device_scale", "vector", "virtual", "pbv", "attribute", "ports", "output"]
)
def test_dense_declines_invalid_scale_blend(case):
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
    assert facts(graph) is None


@pytest.mark.cpu_only_test
def test_legacy_description_survives_2d_decline():
    from cudnn.conv.frost.graph_analyzer import analyze_fprop as legacy

    graph = make_graph(image=(1, 64, 2, 7, 9), weight=(64, 64, 1, 3, 3), padding=(0, 1, 1), stride=(1, 1, 1), dilation=(1, 1, 1), suffix=("tanh",))
    old, result = legacy(graph), facts(graph)
    assert result == old
    assert not hasattr(result, "conv2d")


@pytest.mark.cpu_only_test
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


@pytest.mark.cpu_only_test
def test_dense_analysis_is_independent_of_the_family_cache():
    from cudnn.conv.frost.fprop_engine import analyze_fprop as dense

    graph = make_graph(image=(1, 64, 2, 7, 9), weight=(64, 64, 1, 3, 3), padding=(0, 1, 1), stride=(1, 1, 1), dilation=(1, 1, 1))
    graph._freeze()
    assert dense(graph) == facts(graph)
    assert dense(graph) is not facts(graph)


@pytest.mark.cpu_only_test
def test_family_facts_resolve_target_without_a_graph_handle(monkeypatch):
    from cudnn.frost import device

    monkeypatch.setattr("cudnn._pygraph._current_stream", lambda ordinal: 0)
    monkeypatch.setattr("cudnn._device.execution_partition", lambda stream, ordinal: None)
    monkeypatch.setattr(device, "current_device", lambda: 7)
    # The mock device has no CUDA stream or execution partition.
    monkeypatch.setattr("cudnn._pygraph._current_stream", lambda ordinal: 0)
    monkeypatch.setattr("cudnn._device.execution_partition", lambda stream, ordinal: None)
    monkeypatch.setattr(device, "compute_capability", lambda ordinal: (10, 7) if ordinal == 7 else pytest.fail("wrong target device"))
    assert facts(make_graph()).require_2d().device_cc == (10, 7)


@pytest.mark.cpu_only_test
def test_target_query_failure_declines_new_reader_only(monkeypatch):
    from cudnn.frost import device

    def fail():
        raise RuntimeError("injected device query failure")

    monkeypatch.setattr(device, "current_device", fail)
    result = facts(make_graph())
    assert result.conv2d is None
    assert "injected device query failure" in result.reason
