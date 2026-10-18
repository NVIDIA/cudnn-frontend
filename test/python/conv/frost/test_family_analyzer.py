# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Graph-fact contracts, independent of compilation and heuristic choices."""

from itertools import combinations

import cudnn
import pytest

from shared_engine_utils import make_graph, channels_last

pytestmark = pytest.mark.L0


def facts(graph):
    from cudnn.conv.frost.heuristics import analyze_facts as analyze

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
    assert facts(make_graph(image=(1, 6, 7, 9), weight=(12, 1, 3, 3))).require_2d().depthwise
    assert facts(make_graph(weight=(12, 6, 3, 3))).require_2d().groups == 1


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
    from cudnn.conv.frost.graph_analyzer import analyze as legacy

    graph = make_graph(image=(1, 64, 2, 7, 9), weight=(64, 64, 1, 3, 3), padding=(0, 1, 1), stride=(1, 1, 1), dilation=(1, 1, 1), suffix=("tanh",))
    old, result = legacy(graph), facts(graph)
    assert result == old
    assert not hasattr(result, "conv2d")


def test_legacy_decline_does_not_hide_new_fusion():
    from cudnn.conv.frost.graph_analyzer import analyze as dense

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
    from cudnn.conv.frost.engine import analyze as dense

    graph = make_graph(image=(1, 64, 2, 7, 9), weight=(64, 64, 1, 3, 3), padding=(0, 1, 1), stride=(1, 1, 1), dilation=(1, 1, 1))
    graph._freeze()
    assert dense(graph) == facts(graph)
    assert dense(graph) is not facts(graph)


def test_family_facts_resolve_target_without_a_graph_handle(monkeypatch):
    from cudnn.frost import buffers, device

    monkeypatch.setattr(buffers, "current_device_id", lambda: 7)
    monkeypatch.setattr(device, "compute_capability", lambda ordinal: (10, 7) if ordinal == 7 else pytest.fail("wrong target device"))
    assert facts(make_graph()).require_2d().device_cc == (10, 7)
