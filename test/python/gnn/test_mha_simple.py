# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
from pathlib import Path
import subprocess
import sys
import threading
import warnings

import pytest
import torch

import cudnn
from cudnn.gnn import CscGraph, mha_simple
from determinism_utils import assert_bitwise, assert_replays, snapshot
from gnn._mha_test_utils import _reference_mha_simple, _require_gnn_mha, _tolerances


@pytest.mark.host_only_test
@pytest.mark.L0
def test_gnn_mha_simple_reference_uses_fp64_intermediates():
    graph = CscGraph(torch.tensor([0, 2], dtype=torch.int32), torch.tensor([0, 1], dtype=torch.int32), num_src_nodes=2)
    # FP32 summation loses the middle 1; FP64 must retain logits [1, 0].
    key = torch.tensor([[1e8, 1.0, -1e8, 0.0], [0.0, 0.0, 0.0, 0.0]], dtype=torch.float32, requires_grad=True)
    query = torch.ones((1, 4), dtype=torch.float32)
    value = torch.tensor([[1.0] * 4, [0.0] * 4], dtype=torch.float32)
    output, attention = _reference_mha_simple(graph, key, query, value, None, None, None, None, 1, True, False)
    expected = torch.softmax(torch.tensor([1.0, 0.0], dtype=torch.float64), dim=0).float()
    torch.testing.assert_close(attention[0], expected, atol=0, rtol=0)
    torch.testing.assert_close(output, expected[0].expand_as(output), atol=0, rtol=0)
    attention[0, 0].backward()
    torch.testing.assert_close(key.grad[0], (expected[0] * expected[1]).expand(4))


@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param(torch.float32, marks=pytest.mark.L0),
        pytest.param(torch.float16, marks=pytest.mark.L1),
        pytest.param(torch.bfloat16, marks=pytest.mark.L1),
    ],
)
@pytest.mark.parametrize(
    "use_edge,use_bias,use_weight,use_dropout,concat_heads,norm_by_dim,return_attention,deterministic",
    [
        pytest.param(False, False, False, False, True, True, False, False, id="baseline"),
        pytest.param(True, True, True, True, True, True, True, False, id="all-optional"),
        pytest.param(True, False, True, False, False, False, True, True, id="edge-weight-no-scale-deterministic"),
        pytest.param(False, True, False, False, True, True, True, False, id="bias-only"),
        pytest.param(False, False, True, False, True, True, False, False, id="weight-only"),
        pytest.param(True, False, False, False, True, True, False, False, id="edge-only"),
        pytest.param(False, False, False, True, False, True, True, True, id="dropout-only-deterministic"),
    ],
)
def test_gnn_mha_simple_forward_backward(
    small_reverse_csc_graph,
    dtype,
    use_edge,
    use_bias,
    use_weight,
    use_dropout,
    concat_heads,
    norm_by_dim,
    return_attention,
    deterministic,
):
    _require_gnn_mha("simple")
    torch.manual_seed(1234)
    graph = small_reverse_csc_graph
    num_heads = 2
    dim_node = 8
    key = torch.randn((graph.num_src_nodes, dim_node), device="cuda", dtype=dtype, requires_grad=True)
    query = torch.randn((graph.num_dst_nodes, dim_node), device="cuda", dtype=dtype, requires_grad=True)
    value = torch.randn((graph.num_src_nodes, dim_node), device="cuda", dtype=dtype, requires_grad=True)
    edge = torch.randn((graph.num_edges, dim_node), device="cuda", dtype=dtype, requires_grad=True) if use_edge else None
    score_bias = torch.randn((num_heads, graph.num_edges), device="cuda", requires_grad=True) if use_bias else None
    score_weight = torch.randn((num_heads, graph.num_edges), device="cuda", requires_grad=True) if use_weight else None
    dropout_mask = torch.tensor([[0.0, 1.25, 1.25, 1.25, 0.0], [1.25, 0.0, 1.25, 1.25, 1.25]], device="cuda") if use_dropout else None

    actual = mha_simple(
        graph,
        key,
        query,
        value,
        edge_features=edge,
        score_bias=score_bias,
        score_weight=score_weight,
        dropout_mask=dropout_mask,
        num_heads=num_heads,
        concat_heads=concat_heads,
        norm_by_dim=norm_by_dim,
        return_attention_weights=return_attention,
        deterministic=deterministic,
    )

    reference_key = key.detach().clone().requires_grad_()
    reference_query = query.detach().clone().requires_grad_()
    reference_value = value.detach().clone().requires_grad_()
    reference_edge = None if edge is None else edge.detach().clone().requires_grad_()
    reference_bias = None if score_bias is None else score_bias.detach().clone().requires_grad_()
    reference_weight = None if score_weight is None else score_weight.detach().clone().requires_grad_()
    expected_output, expected_attention = _reference_mha_simple(
        graph,
        reference_key,
        reference_query,
        reference_value,
        reference_edge,
        reference_bias,
        reference_weight,
        dropout_mask,
        num_heads,
        concat_heads,
        norm_by_dim,
    )

    output_tolerance, gradient_tolerance = _tolerances(dtype)
    if return_attention:
        actual_output, actual_attention = actual
        torch.testing.assert_close(actual_attention, expected_attention, atol=output_tolerance, rtol=output_tolerance)
        grad_attention = torch.randn_like(actual_attention)
        torch.autograd.backward((actual_output, actual_attention), (torch.ones_like(actual_output), grad_attention))
        torch.autograd.backward((expected_output, expected_attention), (torch.ones_like(expected_output), grad_attention))
    else:
        actual_output = actual
        actual_output.sum().backward()
        expected_output.sum().backward()
    torch.testing.assert_close(actual_output, expected_output, atol=output_tolerance, rtol=output_tolerance)

    for actual_tensor, reference_tensor in (
        (key, reference_key),
        (query, reference_query),
        (value, reference_value),
        (edge, reference_edge),
        (score_bias, reference_bias),
        (score_weight, reference_weight),
    ):
        if actual_tensor is not None:
            torch.testing.assert_close(actual_tensor.grad, reference_tensor.grad, atol=gradient_tolerance, rtol=gradient_tolerance)


@pytest.mark.L0
def test_gnn_mha_simple_returns_pre_dropout_attention():
    _require_gnn_mha("simple")
    graph = CscGraph(
        torch.tensor([0, 2], device="cuda", dtype=torch.int32),
        torch.tensor([0, 1], device="cuda", dtype=torch.int32),
        num_src_nodes=2,
    )
    key = torch.zeros((2, 4), device="cuda", requires_grad=True)
    query = torch.ones((1, 4), device="cuda", requires_grad=True)
    value = torch.randn((2, 4), device="cuda", requires_grad=True)
    dropout_mask = torch.tensor([[0.0, 2.0]], device="cuda")
    output, attention = mha_simple(
        graph,
        key,
        query,
        value,
        dropout_mask=dropout_mask,
        return_attention_weights=True,
    )
    torch.testing.assert_close(attention, torch.tensor([[0.5, 0.5]], device="cuda"))
    torch.testing.assert_close(output, value[1:2])

    # Direct gradients of returned pre-dropout attention are not masked out.
    attention.backward(torch.tensor([[1.0, -1.0]], device="cuda"))
    assert torch.count_nonzero(key.grad).item() > 0
    assert torch.count_nonzero(query.grad).item() == 0
    torch.testing.assert_close(value.grad, torch.zeros_like(value))


@pytest.mark.L0
@pytest.mark.parametrize("mapped", [False, True])
def test_gnn_mha_simple_edge_order(mapped):
    _require_gnn_mha("simple")
    torch.manual_seed(2468)
    offsets = torch.tensor([0, 2, 5], device="cuda", dtype=torch.int32)
    indices = torch.tensor([0, 2, 1, 2, 3], device="cuda", dtype=torch.int32)
    edge_map = torch.tensor([3, 0, 4, 1, 2], device="cuda", dtype=torch.int32) if mapped else None
    graph = CscGraph(offsets, indices, num_src_nodes=4, map_csc_to_coo=edge_map)
    key = torch.randn((4, 8), device="cuda", requires_grad=True)
    query = torch.randn((2, 8), device="cuda", requires_grad=True)
    value = torch.randn((4, 8), device="cuda", requires_grad=True)
    edge = torch.randn((5, 8), device="cuda", requires_grad=True)
    score_bias = torch.randn((2, 5), device="cuda", requires_grad=True)
    score_weight = torch.randn((2, 5), device="cuda", requires_grad=True)
    dropout_mask = torch.tensor([[0.0, 1.25, 1.25, 1.25, 0.0], [1.25, 0.0, 1.25, 1.25, 1.25]], device="cuda")

    actual_output, actual_attention = mha_simple(
        graph,
        key,
        query,
        value,
        edge_features=edge,
        score_bias=score_bias,
        score_weight=score_weight,
        dropout_mask=dropout_mask,
        num_heads=2,
        return_attention_weights=True,
    )
    reference_key = key.detach().clone().requires_grad_()
    reference_query = query.detach().clone().requires_grad_()
    reference_value = value.detach().clone().requires_grad_()
    reference_edge = edge.detach().clone().requires_grad_()
    reference_bias = score_bias.detach().clone().requires_grad_()
    reference_weight = score_weight.detach().clone().requires_grad_()
    expected_output, expected_attention = _reference_mha_simple(
        graph,
        reference_key,
        reference_query,
        reference_value,
        reference_edge,
        reference_bias,
        reference_weight,
        dropout_mask,
        2,
        True,
        True,
    )
    torch.testing.assert_close(actual_output, expected_output, atol=5e-4, rtol=5e-4)
    torch.testing.assert_close(actual_attention, expected_attention, atol=5e-4, rtol=5e-4)
    grad_output = torch.randn_like(actual_output)
    grad_attention = torch.randn_like(actual_attention)
    torch.autograd.backward((actual_output, actual_attention), (grad_output, grad_attention))
    torch.autograd.backward((expected_output, expected_attention), (grad_output, grad_attention))
    for actual_tensor, reference_tensor in (
        (key, reference_key),
        (query, reference_query),
        (value, reference_value),
        (edge, reference_edge),
        (score_bias, reference_bias),
        (score_weight, reference_weight),
    ):
        torch.testing.assert_close(actual_tensor.grad, reference_tensor.grad, atol=6e-3, rtol=6e-3)


@pytest.mark.L0
@pytest.mark.parametrize("deterministic", [False, True])
def test_gnn_mha_simple_noncontiguous_inputs(deterministic):
    _require_gnn_mha("simple")
    graph = CscGraph(
        torch.tensor([0, 2, 5], device="cuda", dtype=torch.int32),
        torch.tensor([0, 2, 1, 2, 3], device="cuda", dtype=torch.int32),
        num_src_nodes=4,
        map_csc_to_coo=torch.tensor([3, 0, 4, 1, 2], device="cuda", dtype=torch.int32),
    ).with_reverse_csc()
    key = torch.randn((8, 4), device="cuda").T.detach().requires_grad_()
    query = torch.randn((8, 2), device="cuda").T.detach().requires_grad_()
    value = torch.randn((8, 4), device="cuda").T.detach().requires_grad_()
    edge = torch.randn((8, 5), device="cuda").T.detach().requires_grad_()
    assert not key.is_contiguous() and not query.is_contiguous() and not value.is_contiguous() and not edge.is_contiguous()

    actual = mha_simple(graph, key, query, value, edge_features=edge, num_heads=2, deterministic=deterministic)
    reference_key = key.detach().clone().requires_grad_()
    reference_query = query.detach().clone().requires_grad_()
    reference_value = value.detach().clone().requires_grad_()
    reference_edge = edge.detach().clone().requires_grad_()
    expected, _ = _reference_mha_simple(graph, reference_key, reference_query, reference_value, reference_edge, None, None, None, 2, True, True)
    torch.testing.assert_close(actual, expected, atol=5e-4, rtol=5e-4)
    grad = torch.randn_like(actual)
    actual.backward(grad)
    expected.backward(grad)
    for actual_tensor, reference_tensor in (
        (key, reference_key),
        (query, reference_query),
        (value, reference_value),
        (edge, reference_edge),
    ):
        torch.testing.assert_close(actual_tensor.grad, reference_tensor.grad, atol=6e-3, rtol=6e-3)


@pytest.mark.L0
def test_gnn_mha_simple_rejects_invalid_inputs():
    graph = CscGraph(
        torch.tensor([0, 1], device="cuda", dtype=torch.int32),
        torch.tensor([0], device="cuda", dtype=torch.int32),
        num_src_nodes=1,
    )
    key = torch.randn((1, 8), device="cuda")
    query = torch.randn((1, 8), device="cuda")
    value = torch.randn((1, 8), device="cuda")
    with pytest.raises(ValueError, match="query_features must have shape"):
        mha_simple(graph, key, torch.randn((2, 8), device="cuda"), value)
    with pytest.raises(ValueError, match="value_features must have shape"):
        mha_simple(graph, key, query, torch.randn((2, 8), device="cuda"))
    with pytest.raises(ValueError, match="divisible by num_heads"):
        mha_simple(graph, key, query, value, num_heads=3)
    with pytest.raises(TypeError, match="score_bias must have dtype float32"):
        mha_simple(graph, key, query, value, score_bias=torch.ones((1, 1), device="cuda", dtype=torch.float16))
    with pytest.raises(ValueError, match="dropout_mask must not require gradients"):
        mha_simple(graph, key, query, value, dropout_mask=torch.ones((1, 1), device="cuda", requires_grad=True))
    with pytest.raises(ValueError, match="deterministic backward requires"):
        mha_simple(graph, key, query, value, deterministic=True)


@pytest.mark.L0
def test_gnn_mha_simple_default_returns_only_output():
    _require_gnn_mha("simple")
    graph = CscGraph(
        torch.tensor([0, 2], device="cuda", dtype=torch.int32),
        torch.tensor([0, 1], device="cuda", dtype=torch.int32),
        num_src_nodes=2,
    )
    key = torch.randn((2, 8), device="cuda", requires_grad=True)
    query = torch.randn((1, 8), device="cuda", requires_grad=True)
    value = torch.randn((2, 8), device="cuda", requires_grad=True)
    output = mha_simple(graph, key, query, value, num_heads=2)
    assert isinstance(output, torch.Tensor)
    assert output.shape == (1, 8)


@pytest.mark.L0
@pytest.mark.parametrize("deterministic", [False, True])
def test_gnn_mha_simple_empty_destination_set(deterministic):
    _require_gnn_mha("simple")
    graph = CscGraph(
        torch.tensor([0], device="cuda", dtype=torch.int32),
        torch.empty((0,), device="cuda", dtype=torch.int32),
        num_src_nodes=3,
    ).with_reverse_csc()
    key = torch.randn((3, 8), device="cuda", requires_grad=True)
    query = torch.empty((0, 8), device="cuda", requires_grad=True)
    value = torch.randn((3, 8), device="cuda", requires_grad=True)
    score_bias = torch.empty((2, 0), device="cuda", requires_grad=True)
    score_weight = torch.empty((2, 0), device="cuda", requires_grad=True)
    output, attention = mha_simple(
        graph,
        key,
        query,
        value,
        score_bias=score_bias,
        score_weight=score_weight,
        num_heads=2,
        return_attention_weights=True,
        deterministic=deterministic,
    )
    assert output.shape == (0, 8)
    assert attention.shape == (2, 0)
    (output.sum() + attention.sum()).backward()
    for tensor in (key, query, value, score_bias, score_weight):
        torch.testing.assert_close(tensor.grad, torch.zeros_like(tensor))


@pytest.mark.L0
@pytest.mark.parametrize("deterministic", [False, True])
def test_gnn_mha_simple_zero_degree_destination(deterministic):
    _require_gnn_mha("simple")
    graph = CscGraph(
        torch.tensor([0, 0, 2], device="cuda", dtype=torch.int32),
        torch.tensor([0, 2], device="cuda", dtype=torch.int32),
        num_src_nodes=3,
    ).with_reverse_csc()
    key = torch.randn((3, 8), device="cuda", requires_grad=True)
    query = torch.randn((2, 8), device="cuda", requires_grad=True)
    value = torch.randn((3, 8), device="cuda", requires_grad=True)
    actual = mha_simple(graph, key, query, value, num_heads=2, deterministic=deterministic)
    reference_key = key.detach().clone().requires_grad_()
    reference_query = query.detach().clone().requires_grad_()
    reference_value = value.detach().clone().requires_grad_()
    expected, _ = _reference_mha_simple(
        graph,
        reference_key,
        reference_query,
        reference_value,
        None,
        None,
        None,
        None,
        2,
        True,
        True,
    )
    torch.testing.assert_close(actual, expected, atol=5e-4, rtol=5e-4)
    torch.testing.assert_close(actual[0], torch.zeros_like(actual[0]))
    grad = torch.randn_like(actual)
    actual.backward(grad)
    expected.backward(grad)
    for actual_tensor, reference_tensor in ((key, reference_key), (query, reference_query), (value, reference_value)):
        torch.testing.assert_close(actual_tensor.grad, reference_tensor.grad, atol=6e-3, rtol=6e-3)


@pytest.mark.L0
@pytest.mark.parametrize("grad_target", ["key", "query", "value", "edge", "bias", "weight"])
def test_gnn_mha_simple_selective_gradients(small_reverse_csc_graph, grad_target):
    _require_gnn_mha("simple")
    graph = small_reverse_csc_graph
    key = torch.randn((graph.num_src_nodes, 8), device="cuda", requires_grad=grad_target == "key")
    query = torch.randn((graph.num_dst_nodes, 8), device="cuda", requires_grad=grad_target == "query")
    value = torch.randn((graph.num_src_nodes, 8), device="cuda", requires_grad=grad_target == "value")
    edge = torch.randn((graph.num_edges, 8), device="cuda", requires_grad=grad_target == "edge")
    score_bias = torch.randn((2, graph.num_edges), device="cuda", requires_grad=grad_target == "bias")
    score_weight = torch.randn((2, graph.num_edges), device="cuda", requires_grad=grad_target == "weight")
    mha_simple(
        graph,
        key,
        query,
        value,
        edge_features=edge,
        score_bias=score_bias,
        score_weight=score_weight,
        num_heads=2,
        deterministic=True,
    ).sum().backward()
    for name, tensor in (
        ("key", key),
        ("query", query),
        ("value", value),
        ("edge", edge),
        ("bias", score_bias),
        ("weight", score_weight),
    ):
        assert (tensor.grad is not None) == (name == grad_target)


@pytest.mark.L0
def test_gnn_mha_simple_uses_current_stream():
    _require_gnn_mha("simple")
    graph = CscGraph(
        torch.tensor([0, 2, 4], device="cuda", dtype=torch.int32),
        torch.tensor([0, 1, 1, 2], device="cuda", dtype=torch.int32),
        num_src_nodes=3,
    )
    key = torch.randn((3, 8), device="cuda")
    query = torch.randn((2, 8), device="cuda")
    value = torch.randn((3, 8), device="cuda")
    expected = mha_simple(graph, key, query, value, num_heads=2)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        actual = mha_simple(graph, key, query, value, num_heads=2)
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(actual, expected)


@pytest.mark.L0
@pytest.mark.xfail(
    "torch.cuda.is_available() and torch.cuda.get_device_capability() == (8, 0)",
    reason="#3518: the cold-thread child intermittently aborts with 'terminate called without an active exception' on sm80",
    strict=False,
)
def test_gnn_mha_simple_backward_initializes_cuda_context_on_new_thread():
    _require_gnn_mha("simple")
    # A fresh thread starts on device 0. Remap the selected physical GPU to 0
    # in a fresh process rather than initializing CUDA in the cold worker.
    device = torch.cuda.current_device()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    selected = str(device) if visible is None else visible.split(",")[device].strip()
    child = """
import faulthandler
from pathlib import Path
import runpy
import sys
faulthandler.dump_traceback_later(100, exit=True)
sys.path.insert(0, str(Path(sys.argv[1]).resolve().parents[1]))
scope = runpy.run_path(sys.argv[1])
scope['_check_backward_on_new_thread'](0, cold=True)
"""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=selected)
    try:
        result = subprocess.run([sys.executable, "-c", child, str(Path(__file__).resolve())], env=env, capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired as error:
        pytest.fail(f"cold-thread child timed out\nstdout: {error.stdout}\nstderr: {error.stderr}")
    assert result.returncode == 0, f"cold-thread child failed\n{result.stdout}\n{result.stderr}"


@pytest.mark.L0
def test_gnn_mha_simple_backward_on_nonzero_device_thread():
    _require_gnn_mha("simple")
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two visible CUDA devices")
    with torch.cuda.device(1):
        _check_backward_on_new_thread(1, cold=False)


def _check_backward_on_new_thread(device, *, cold):
    _require_gnn_mha("simple")
    offsets = torch.tensor([0, 2], device="cuda", dtype=torch.int32)
    indices = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    key = torch.randn((2, 8), device="cuda", dtype=torch.float32)
    query = torch.randn((1, 8), device="cuda", dtype=torch.float32)
    value = torch.randn((2, 8), device="cuda", dtype=torch.float32)
    output = torch.empty((1, 8), device="cuda", dtype=torch.float32)
    sm_scores = torch.empty((2, 2, 2), device="cuda", dtype=torch.float32)
    cudnn.gnn_mha_simple_forward(
        torch.cuda.current_stream().cuda_stream,
        offsets.data_ptr(),
        indices.data_ptr(),
        0,
        2,
        1,
        2,
        4,  # CUDNN_DATA_INT32
        key.data_ptr(),
        query.data_ptr(),
        value.data_ptr(),
        0,
        0,
        0,
        0,
        output.data_ptr(),
        sm_scores.data_ptr(),
        8,
        True,
        2,
        True,
        0,  # CUDNN_DATA_FLOAT
    )
    torch.cuda.synchronize()
    grad_output = torch.randn_like(output)
    grad_key = torch.empty_like(key)
    grad_query = torch.empty_like(query)
    grad_value = torch.empty_like(value)
    grad_sm_scores = torch.empty_like(sm_scores)
    errors = []

    def run_backward():
        try:
            if not cold:
                torch.cuda.set_device(device)
            # The cold case makes no CUDA calls here before entering the binding.
            cudnn.gnn_mha_simple_backward(
                0,
                offsets.data_ptr(),
                indices.data_ptr(),
                0,
                2,
                1,
                2,
                4,  # CUDNN_DATA_INT32
                grad_output.data_ptr(),
                key.data_ptr(),
                query.data_ptr(),
                value.data_ptr(),
                0,
                0,
                sm_scores.data_ptr(),
                0,
                0,
                grad_key.data_ptr(),
                grad_query.data_ptr(),
                grad_value.data_ptr(),
                0,
                0,
                grad_sm_scores.data_ptr(),
                0,
                0,
                8,
                True,
                2,
                True,
                0,  # CUDNN_DATA_FLOAT
                0,
                0,
                0,  # CUDNN_DATA_FLOAT
            )
        except Exception as error:
            errors.append(error)

    worker = threading.Thread(target=run_backward)
    worker.start()
    worker.join()
    if errors:
        raise errors[0]
    torch.cuda.synchronize(device)
    assert torch.isfinite(grad_key).all()
    assert torch.isfinite(grad_query).all()
    assert torch.isfinite(grad_value).all()
    reference_inputs = [tensor.detach().clone().requires_grad_() for tensor in (key, query, value)]
    reference_output, _ = _reference_mha_simple(CscGraph(offsets, indices, num_src_nodes=2), *reference_inputs, None, None, None, None, 2, True, True)
    reference_grads = torch.autograd.grad(reference_output, reference_inputs, grad_output)
    for actual, expected in zip((grad_key, grad_query, grad_value), reference_grads):
        torch.testing.assert_close(actual, expected, atol=0.006, rtol=0.006)


@pytest.mark.L0
def test_gnn_mha_simple_torch_compile():
    _require_gnn_mha("simple")
    graph = CscGraph(
        torch.tensor([0, 2], device="cuda", dtype=torch.int32),
        torch.tensor([0, 1], device="cuda", dtype=torch.int32),
        num_src_nodes=2,
    )

    def fn(key, query, value):
        return mha_simple(graph, key, query, value, num_heads=2)

    key = torch.randn((2, 8), device="cuda")
    query = torch.randn((1, 8), device="cuda")
    value = torch.randn((2, 8), device="cuda")
    compiled = torch.compile(fn, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(key, query, value), fn(key, query, value))


@pytest.mark.L0
def test_gnn_mha_simple_cuda_graph_forward_backward(small_reverse_csc_graph):
    _require_gnn_mha("simple")
    graph = small_reverse_csc_graph
    shapes = [(4, 8), (2, 8), (4, 8), (5, 8), (2, 5), (2, 5)]
    inputs = [torch.randn(shape, device="cuda", dtype=torch.float32, requires_grad=True) for shape in shapes]
    dropout = torch.tensor([[0.0, 1.25, 1.25, 1.25, 0.0], [1.25, 0.0, 1.25, 1.25, 1.25]], device="cuda")
    grad_output = torch.randn((2, 8), device="cuda", dtype=torch.float32)
    grad_attention = torch.randn((2, 5), device="cuda", dtype=torch.float32)
    names = ("output", "attention", "dkey", "dquery", "dvalue", "dedge", "dbias", "dweight")

    def execute():
        key, query, value, edge, bias, weight = inputs
        output, attention = mha_simple(
            graph,
            key,
            query,
            value,
            edge_features=edge,
            score_bias=bias,
            score_weight=weight,
            dropout_mask=dropout,
            num_heads=2,
            return_attention_weights=True,
            deterministic=True,
        )
        grads = torch.autograd.grad((output, attention), inputs, (grad_output, grad_attention))
        return dict(zip(names, (output, attention, *grads)))

    # Warm both native directions and autograd on a side stream before capture.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            execute()
    torch.cuda.current_stream().wait_stream(stream)
    captured_graph = torch.cuda.CUDAGraph()
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*CUDA Graph is empty.*")
        with torch.cuda.graph(captured_graph, stream=stream):
            captured = execute()
    torch.cuda.current_stream().wait_stream(stream)

    previous_output = None
    for replay in range(2):
        if replay:
            with torch.no_grad():
                inputs[0].add_(0.25)
                inputs[2].mul_(0.5)
        # Keep eager and captured autograd on the same stream; retained leaf
        # AccumulateGrad nodes otherwise carry the warmup stream into this call.
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            eager = snapshot(execute())
        torch.cuda.current_stream().wait_stream(stream)
        captured_graph.replay()
        torch.cuda.synchronize()
        assert_bitwise(snapshot(captured), eager, f"CUDA Graph replay {replay}")
        if previous_output is not None:
            assert not torch.equal(captured["output"], previous_output), "replay did not consume changed inputs"
        previous_output = captured["output"].detach().clone()


@pytest.mark.L0
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_gnn_mha_simple_deterministic_gradients_are_repeatable(small_reverse_csc_graph, dtype):
    _require_gnn_mha("simple")
    graph = small_reverse_csc_graph
    key_value = torch.randn((4, 8), device="cuda", dtype=dtype)
    query_value = torch.randn((2, 8), device="cuda", dtype=dtype)
    value_value = torch.randn((4, 8), device="cuda", dtype=dtype)
    edge_value = torch.randn((5, 8), device="cuda", dtype=dtype)
    bias_value = torch.randn((2, 5), device="cuda", dtype=torch.float32)
    weight_value = torch.randn((2, 5), device="cuda", dtype=torch.float32)
    dropout_mask = torch.tensor([[0.0, 1.25, 1.25, 1.25, 0.0], [1.25, 0.0, 1.25, 1.25, 1.25]], device="cuda")

    def gradients():
        key = key_value.clone().requires_grad_()
        query = query_value.clone().requires_grad_()
        value = value_value.clone().requires_grad_()
        edge = edge_value.clone().requires_grad_()
        score_bias = bias_value.clone().requires_grad_()
        score_weight = weight_value.clone().requires_grad_()
        output, attention = mha_simple(
            graph,
            key,
            query,
            value,
            edge_features=edge,
            score_bias=score_bias,
            score_weight=score_weight,
            dropout_mask=dropout_mask,
            num_heads=2,
            return_attention_weights=True,
            deterministic=True,
        )
        torch.autograd.backward((output, attention), (torch.ones_like(output), torch.ones_like(attention)))
        return dict(
            zip(
                ("output", "attention", "dkey", "dquery", "dvalue", "dedge", "dbias", "dweight"),
                (output, attention, key.grad, query.grad, value.grad, edge.grad, score_bias.grad, score_weight.grad),
            )
        )

    actual = assert_replays(gradients)
    reference_inputs = [tensor.detach().clone().requires_grad_() for tensor in (key_value, query_value, value_value, edge_value, bias_value, weight_value)]
    reference_output, reference_attention = _reference_mha_simple(graph, *reference_inputs, dropout_mask, 2, True, True)
    reference_grads = torch.autograd.grad(
        (reference_output, reference_attention), reference_inputs, (torch.ones_like(reference_output), torch.ones_like(reference_attention))
    )
    expected = dict(zip(actual, (reference_output, reference_attention, *reference_grads)))
    output_tolerance, gradient_tolerance = _tolerances(dtype)
    for name, tensor in actual.items():
        tolerance = output_tolerance if name in ("output", "attention") else gradient_tolerance
        torch.testing.assert_close(tensor, expected[name], atol=tolerance, rtol=tolerance)


@pytest.mark.L1
@pytest.mark.parametrize("num_heads", [1, 3, 5])
@pytest.mark.parametrize("dim_head", [3, 16])
def test_gnn_mha_simple_head_dimensions(num_heads, dim_head):
    _require_gnn_mha("simple")
    graph = CscGraph(
        torch.tensor([0, 2, 5], device="cuda", dtype=torch.int32),
        torch.tensor([0, 2, 1, 2, 3], device="cuda", dtype=torch.int32),
        num_src_nodes=4,
    )
    dim_node = num_heads * dim_head
    key = torch.randn((4, dim_node), device="cuda", requires_grad=True)
    query = torch.randn((2, dim_node), device="cuda", requires_grad=True)
    value = torch.randn((4, dim_node), device="cuda", requires_grad=True)
    actual = mha_simple(graph, key, query, value, num_heads=num_heads, concat_heads=False)
    reference_key = key.detach().clone().requires_grad_()
    reference_query = query.detach().clone().requires_grad_()
    reference_value = value.detach().clone().requires_grad_()
    expected, _ = _reference_mha_simple(
        graph,
        reference_key,
        reference_query,
        reference_value,
        None,
        None,
        None,
        None,
        num_heads,
        False,
        True,
    )
    assert actual.shape == (graph.num_dst_nodes, dim_head)
    torch.testing.assert_close(actual, expected, atol=5e-4, rtol=5e-4)
    grad = torch.randn_like(actual)
    actual.backward(grad)
    expected.backward(grad)
    for actual_tensor, reference_tensor in ((key, reference_key), (query, reference_query), (value, reference_value)):
        torch.testing.assert_close(actual_tensor.grad, reference_tensor.grad, atol=6e-3, rtol=6e-3)


@pytest.mark.L1
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("high_precision_dgrad", [False, True])
def test_gnn_mha_simple_feature_gradient_dtype(small_reverse_csc_graph, dtype, high_precision_dgrad):
    _require_gnn_mha("simple")
    if high_precision_dgrad and dtype != torch.float32 and not hasattr(torch.Tensor, "grad_dtype"):
        pytest.skip("FP32 leaf gradients for half inputs require Tensor.grad_dtype")
    graph = small_reverse_csc_graph
    key = torch.randn((graph.num_src_nodes, 8), device="cuda", dtype=dtype, requires_grad=True)
    query = torch.randn((graph.num_dst_nodes, 8), device="cuda", dtype=dtype, requires_grad=True)
    value = torch.randn((graph.num_src_nodes, 8), device="cuda", dtype=dtype, requires_grad=True)
    edge = torch.randn((graph.num_edges, 8), device="cuda", dtype=dtype, requires_grad=True)
    expected_grad_dtype = torch.float32 if high_precision_dgrad else dtype
    if high_precision_dgrad and dtype != torch.float32:
        key.grad_dtype = expected_grad_dtype
        query.grad_dtype = expected_grad_dtype
        value.grad_dtype = expected_grad_dtype
        edge.grad_dtype = expected_grad_dtype
    output = mha_simple(
        graph,
        key,
        query,
        value,
        edge_features=edge,
        num_heads=2,
        deterministic=True,
        high_precision_dgrad=high_precision_dgrad,
    )
    output.sum().backward()
    assert key.grad.dtype == expected_grad_dtype
    assert query.grad.dtype == expected_grad_dtype
    assert value.grad.dtype == expected_grad_dtype
    assert edge.grad.dtype == expected_grad_dtype


@pytest.mark.L2
def test_gnn_mha_simple_medium_graph(medium_reverse_csc_graph):
    _require_gnn_mha("simple")
    torch.manual_seed(2345)
    graph = medium_reverse_csc_graph
    key = torch.randn((graph.num_src_nodes, 32), device="cuda", requires_grad=True)
    query = torch.randn((graph.num_dst_nodes, 32), device="cuda", requires_grad=True)
    value = torch.randn((graph.num_src_nodes, 32), device="cuda", requires_grad=True)
    edge = torch.randn((graph.num_edges, 32), device="cuda", requires_grad=True)
    score_bias = torch.randn((4, graph.num_edges), device="cuda", requires_grad=True)
    score_weight = torch.randn((4, graph.num_edges), device="cuda", requires_grad=True)
    actual_output, actual_attention = mha_simple(
        graph,
        key,
        query,
        value,
        edge_features=edge,
        score_bias=score_bias,
        score_weight=score_weight,
        num_heads=4,
        return_attention_weights=True,
        deterministic=True,
    )
    reference_inputs = [tensor.detach().clone().requires_grad_() for tensor in (key, query, value, edge, score_bias, score_weight)]
    expected_output, expected_attention = _reference_mha_simple(graph, *reference_inputs, None, 4, True, True)
    torch.testing.assert_close(actual_output, expected_output, atol=5e-4, rtol=5e-4)
    torch.testing.assert_close(actual_attention, expected_attention, atol=5e-4, rtol=5e-4)

    grad_output = torch.randn_like(actual_output)
    grad_attention = torch.randn_like(actual_attention)
    torch.autograd.backward((actual_output, actual_attention), (grad_output, grad_attention))
    torch.autograd.backward((expected_output, expected_attention), (grad_output, grad_attention))
    for actual_tensor, reference_tensor in zip((key, query, value, edge, score_bias, score_weight), reference_inputs):
        torch.testing.assert_close(actual_tensor.grad, reference_tensor.grad, atol=6e-3, rtol=6e-3)
