# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Relax-style token groups, packed isolation, caller workspace and replay."""

import subprocess
import sys
import inspect

import pytest
import torch

from cudnn.ops import qsa_indexed_forward, qsa_indexed_backward
from cudnn.QSA.indexed.api import _plan
from QSA.cutedsl.test_qsa import make_inputs, reference, assert_close, skip_without_cuda13_for_12q1kv, supported_gpu

pytestmark = pytest.mark.L0


@pytest.fixture(autouse=True)
def indexed_supported_device():
    if torch.cuda.is_available() and torch.cuda.get_device_capability() not in ((9, 0), (10, 0), (10, 3), (10, 7)):
        pytest.skip("Indexed QSA requires SM90, SM100, SM103 or SM107")


def indices_for(inputs):
    total, blocks = inputs["sel_blocks"].shape
    tokens = inputs["block_first"][None, :, None] + torch.arange(4, device="cuda", dtype=torch.int32)
    valid = (
        (inputs["sel_blocks"][:, :, None] != 0)
        & (tokens <= inputs["block_last"][None, :, None])
        & (tokens <= inputs["hi"][:, None, None])
        & (tokens >= inputs["lo"][:, None, None])
    )
    groups = torch.where(valid, tokens, -1)
    order = torch.rand((total, blocks), device="cuda").argsort(dim=1)
    return groups.gather(1, order[:, :, None].expand(-1, -1, 4)).reshape(total, 4 * blocks).contiguous()


def check_case(inputs, indices):
    out = qsa_indexed_forward(inputs["q"], inputs["k"], inputs["v"], indices, inputs["scale"])
    for actual, expected in zip(out, reference(inputs)):
        assert_close(actual, expected)
    skip_without_cuda13_for_12q1kv(1)
    grad = inputs["q"].clone()
    grads = qsa_indexed_backward(grad, inputs["q"], inputs["k"], inputs["v"], out["out_fp32"], out["lse"], indices, inputs["scale"])
    for actual, expected in zip(grads, reference(inputs, grad, out["out_fp32"], out["lse"])):
        assert_close(actual, expected)
    return out, grads


@pytest.mark.parametrize("lengths", [(1,), (3, 5, 7), (129, 133), (2049,)])
def test_indexed_packed_reference(supported_gpu, lengths):
    inputs = make_inputs(lengths, 12, 1, empty=True, all_selected=True)
    check_case(inputs, indices_for(inputs))


@pytest.mark.parametrize("hq,hkv", [(12, 1), (6, 1), (8, 1), (16, 2)])
@pytest.mark.parametrize("lengths", [(3, 5, 7), (2049,)])
def test_indexed_fp16(supported_gpu, lengths, hq, hkv):
    """BF16 and FP16 calls of one shape alternate in one process, so each must build its own plan."""
    for dtype in (torch.bfloat16, torch.float16, torch.bfloat16):
        inputs = make_inputs(lengths, hq, hkv, empty=True, all_selected=True, dtype=dtype)
        out, grads = check_case(inputs, indices_for(inputs))
        assert all(tensor.dtype == dtype for tensor in (out["out"], *grads))


@pytest.mark.parametrize("lengths", [(3, 5, 7), (129, 133)])
def test_indexed_six_query_heads(supported_gpu, lengths):
    """6Q/1KV runs the same forward kernels and backward engine as 12Q/1KV, with six head rows per query."""
    inputs = make_inputs(lengths, 6, 1, empty=True, all_selected=True)
    check_case(inputs, indices_for(inputs))


@pytest.mark.parametrize("lengths", [(3, 5, 7), (2049,)])
def test_indexed_two_kv_heads(supported_gpu, lengths):
    """24Q/2KV: each query head reads the KV head of its twelve-head group, and dK / dV gather per KV head."""
    inputs = make_inputs(lengths, 24, 2, empty=True, all_selected=True)
    check_case(inputs, indices_for(inputs))


def test_indexed_changed_values_replay(supported_gpu):
    skip_without_cuda13_for_12q1kv(1)
    inputs = make_inputs((3, 65), 12, 1, all_selected=True)
    indices = indices_for(inputs)
    clean_indices = indices.clone()
    out, grads = check_case(inputs, indices)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph, stream=stream):
            captured = qsa_indexed_forward(inputs["q"], inputs["k"], inputs["v"], indices)
            captured_grad = qsa_indexed_backward(inputs["q"], inputs["q"], inputs["k"], inputs["v"], captured["out_fp32"], captured["lse"], indices)
        indices.fill_(-1)
        for tensor in (*captured, *captured_grad):
            tensor.fill_(torch.nan)
        graph.replay()
        torch.cuda.synchronize()
        for tensor in (captured["out"], captured["out_fp32"], *captured_grad):
            assert torch.count_nonzero(tensor) == 0
        assert torch.isneginf(captured["lse"]).all()
        indices.copy_(clean_indices)
        inputs["k"][3:] = torch.nan
        inputs["v"][3:] = torch.inf
        for tensor in (*captured, *captured_grad):
            tensor.fill_(torch.nan)
        graph.replay()
        torch.cuda.synchronize()
        for name in ("dq", "dk", "dv"):
            torch.testing.assert_close(captured_grad[name][:3], grads[name][:3], atol=0.04, rtol=0.04)
        torch.testing.assert_close(captured["out"][:3], out["out"][:3], atol=0.04, rtol=0.04)
    finally:
        graph.reset()


def _forbidden(*args, **kwargs):
    raise AssertionError("execute allocated, converted, or synchronized")


def _execute_on_caller_storage(monkeypatch, plan, *args):
    with monkeypatch.context() as patch:
        for name in ("empty", "empty_like", "zeros", "zeros_like", "arange"):
            patch.setattr(torch, name, _forbidden)
        patch.setattr(torch.cuda, "synchronize", _forbidden)
        for name in ("cpu", "to", "item", "tolist", "numpy"):
            patch.setattr(torch.Tensor, name, _forbidden)
        plan.execute(*args)


def test_indexed_execute_uses_only_caller_storage(supported_gpu, monkeypatch):
    skip_without_cuda13_for_12q1kv(1)
    inputs = make_inputs((3, 9), 12, 1, all_selected=True)
    q, k, v = (inputs[name] for name in ("q", "k", "v"))
    indices = indices_for(inputs)
    out, expected = check_case(inputs, indices)
    plan = _plan(q.shape[0], indices.shape[1], q.device, "bprop")
    outputs = tuple(torch.empty_like(expected[name]) for name in ("dq", "dk", "dv"))
    workspace = torch.empty(plan.scratch_workspace_bytes(), dtype=torch.uint8, device=q.device)
    _execute_on_caller_storage(monkeypatch, plan, q, k, v, indices, outputs, 1 / 16, workspace, q, out["out_fp32"], out["lse"])
    for actual, ref in zip(outputs, expected):
        assert_close(actual, ref)
    with monkeypatch.context() as patch:
        patch.setattr(plan, "_metadata", _forbidden)
        with pytest.raises(ValueError, match="workspace"):
            plan.execute(q, k, v, indices, outputs, 1 / 16, workspace[:0], q, out["out_fp32"], out["lse"])
        with pytest.raises(ValueError, match="overlap"):
            plan.execute(q, k, v, indices, (q, *outputs[1:]), 1 / 16, workspace, q, out["out_fp32"], out["lse"])
        with pytest.raises(ValueError, match="aligned"):
            bad = torch.empty(q.numel() + 1, device=q.device, dtype=q.dtype)[1:].view(q.shape)
            plan.execute(bad, k, v, indices, outputs, 1 / 16, workspace, q, out["out_fp32"], out["lse"])


def test_indexed_contract_rejection(supported_gpu):
    inputs = make_inputs((5,), 12, 1)
    q, k, v = (inputs[name] for name in ("q", "k", "v"))
    indices = indices_for(inputs)
    for invalid in (indices[:, :3].contiguous(), torch.empty((5, 2056), dtype=torch.int32, device=q.device)):
        with pytest.raises(NotImplementedError, match="width"):
            qsa_indexed_forward(q, k, v, invalid)
    with pytest.raises(ValueError, match="dtype"):
        qsa_indexed_forward(q, k, v, indices.long())
    with pytest.raises(ValueError, match="finite"):
        qsa_indexed_forward(q, k, v, indices, float("nan"))
    with pytest.raises(NotImplementedError, match="12Q"):
        qsa_indexed_forward(q[:, :3].contiguous(), k, v, indices)
    with pytest.raises(ValueError, match="at least as many rows"):
        qsa_indexed_forward(q, k[:-1], v[:-1], indices)
    with pytest.raises(ValueError, match="v must have shape"):
        qsa_indexed_forward(q, torch.cat((k, k[:4])), v, indices)


@pytest.mark.host_only_test
def test_indexed_exports_are_lazy():
    code = """import sys
import cudnn
import cudnn.ops
assert "torch" not in sys.modules and "cutlass" not in sys.modules
from cudnn.ops import qsa_indexed_forward, qsa_indexed_backward
assert callable(qsa_indexed_forward) and callable(qsa_indexed_backward)
assert not hasattr(cudnn.DSA, "qsa_indexed_backward")
"""
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.fixture
def canonical_inputs(supported_gpu):
    from cudnn.QSA import _backward as engine
    from QSA.cutedsl.qsa_index_list_reference import make_inputs as canonical

    if torch.cuda.get_device_capability() != (9, 0) and engine.dsl_cuda_major() < 13:
        pytest.skip("12Q/1KV QSA backward requires the CUDA 13 DSL compiler")
    return canonical


def _canonical_call(inputs, **kwargs):
    return qsa_indexed_backward(
        inputs["dout"],
        inputs["q"],
        inputs["k"],
        inputs["v"],
        inputs["out"],
        inputs["lse"],
        inputs["topk_idxs"],
        selection_mode="causal_topk",
        cu_seqlens=inputs.get("cu_seqlens"),
        **kwargs,
    )


@pytest.mark.parametrize("total, bounds", [(4099, None), (32769, None), (32769, [0, 3, 3, 32769])])
@pytest.mark.parametrize("h_q,h_kv", [(12, 1), (8, 1), (16, 2)])
def test_public_causal_topk_uses_native_saved_state(canonical_inputs, total, bounds, h_q, h_kv):
    from QSA.cutedsl.qsa_index_list_reference import reference_backward, assert_grads_close

    inputs = canonical_inputs(total, 71, h_q=h_q, h_kv=h_kv, cu_seqlens=bounds, width=2052, saved_output_dtype=torch.float32)
    # Use saved state from the actual public forward, not a private test-only path.
    out = qsa_indexed_forward(inputs["q"], inputs["k"], inputs["v"], inputs["topk_idxs"])
    inputs["out"], inputs["lse"] = out["out_fp32"], out["lse"]
    actual = _canonical_call(inputs)
    expected = reference_backward(**{k: inputs[k] for k in ("q", "k", "v", "out", "dout", "lse", "topk_idxs")})
    for name, value, ref in zip(("dq", "dk", "dv"), actual, expected):
        assert_grads_close(name, value, ref)
    assert tuple(actual.keys()) == ("dq", "dk", "dv")


def test_public_causal_topk_graph_refreshes_packed_bounds(canonical_inputs):
    from QSA.cutedsl.qsa_index_list_reference import reference_backward, assert_grads_close

    inputs = canonical_inputs(32773, 73, h_kv=1, cu_seqlens=[0, 3, 32773], width=2052, saved_output_dtype=torch.float32)
    _canonical_call(inputs)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph, stream=stream):
            outputs = _canonical_call(inputs)
        # First remove all sparse rows, then restore them with an empty document.
        for bounds in ([0, 16385, 32773], [0, 0, 32773]):
            fresh = canonical_inputs(32773, 79, h_kv=1, cu_seqlens=bounds, width=2052, saved_output_dtype=torch.float32)
            for name, tensor in inputs.items():
                if isinstance(tensor, torch.Tensor):
                    tensor.copy_(fresh[name])
            for tensor in outputs:
                tensor.fill_(torch.nan)
            graph.replay()
            torch.cuda.synchronize()
            expected = reference_backward(**{k: inputs[k] for k in ("q", "k", "v", "out", "dout", "lse", "topk_idxs")})
            for name, value, ref in zip(("dq", "dk", "dv"), outputs, expected):
                assert_grads_close(name, value, ref)
    finally:
        graph.reset()


def test_indexed_execute_on_a_sparse_plan_uses_only_caller_storage(canonical_inputs, monkeypatch):
    from QSA.cutedsl.qsa_index_list_reference import reference_backward, assert_grads_close

    inputs = canonical_inputs(28000, 83, h_kv=1, width=2052, saved_output_dtype=torch.float32)
    q, k, v, indices = (inputs[name] for name in ("q", "k", "v", "topk_idxs"))
    plan = _plan(q.shape[0], indices.shape[1], q.device, "bprop", 0, 12)
    assert plan.engine_plan.has_sparse
    outputs = (torch.empty_like(q), torch.empty_like(k), torch.empty_like(v))
    workspace = torch.empty(plan.scratch_workspace_bytes(), dtype=torch.uint8, device=q.device)
    _execute_on_caller_storage(monkeypatch, plan, q, k, v, indices, outputs, 1 / 16, workspace, inputs["dout"], inputs["out"], inputs["lse"])
    expected = reference_backward(*(inputs[name] for name in ("q", "k", "v", "out", "dout", "lse", "topk_idxs")))
    for name, value, ref in zip(("dq", "dk", "dv"), outputs, expected):
        assert_grads_close(name, value, ref)


# Queries that are the last rows of a longer K/V, as a contiguous context-parallel shard holds them: query i at key
# position Q0 + i. One case per path: Q0 off the four-row group grid with a partial last query tile; Q0 inside the dense
# prefix of a sparse-length document, and past it, so that no query is dense; a shard that starts inside a packed
# document on the dense path and on the sparse record windows; a long document that ends before Q0, whose sparse queries
# all lie behind the shard; six query heads per KV head (one box per query in the dense kernel), two KV heads, FP16, and
# general selection, which takes packed documents as one sequence without cu_seqlens.
QUERIES_BEHIND_KEYS = [
    pytest.param([0, 4099], 1026, 12, 1, torch.bfloat16, "causal_topk", False, id="single-dense-q0-off-grid"),
    pytest.param([0, 24005], 4003, 12, 1, torch.bfloat16, "causal_topk", False, id="single-dense-and-sparse"),
    pytest.param([0, 24005], 3000, 12, 1, torch.bfloat16, "causal_topk", False, id="single-sparse-only"),
    pytest.param([0, 3499, 7000, 21000], 17497, 12, 1, torch.bfloat16, "causal_topk", False, id="packed-dense-mid-document"),
    pytest.param([0, 3, 2054, 24583], 17500, 12, 1, torch.bfloat16, "causal_topk", False, id="packed-sparse-mid-document"),
    pytest.param([0, 22600, 30000], 7000, 12, 1, torch.bfloat16, "causal_topk", False, id="packed-sparse-document-before-q0"),
    pytest.param([0, 4099], 1026, 6, 1, torch.bfloat16, "causal_topk", False, id="q6-kv1-single-dense-q0-off-grid"),
    pytest.param([0, 4099], 1026, 8, 1, torch.bfloat16, "causal_topk", True, id="q8-kv1-single-dense-q0-off-grid-det"),
    pytest.param([0, 24005], 4003, 16, 2, torch.bfloat16, "causal_topk", True, id="q16-kv2-single-dense-and-sparse-det"),
    pytest.param([0, 24005], 3000, 8, 1, torch.float16, "causal_topk", True, id="q8-kv1-fp16-single-sparse-only-det"),
    pytest.param([0, 3, 2054, 24583], 17500, 24, 2, torch.bfloat16, "causal_topk", False, id="q24-kv2-packed-sparse-mid-document"),
    pytest.param([0, 3499, 7000, 21000], 17497, 12, 1, torch.float16, "causal_topk", False, id="fp16-packed-dense-mid-document"),
    pytest.param([0, 3499, 7000, 21000], 17497, 12, 1, torch.bfloat16, "general", False, id="general-packed-dense-mid-document"),
]


@pytest.mark.parametrize("bounds, queries, h_q, h_kv, dtype, selection_mode, deterministic", QUERIES_BEHIND_KEYS)
def test_queries_behind_keys_match_padded_rows_and_reference(canonical_inputs, bounds, queries, h_q, h_kv, dtype, selection_mode, deterministic):
    """The forward and backward of Tq < Tk against the fp32 reference and against the call that puts the queries behind
    Q0 zero rows without ids, zero upstream gradient and +inf LSE. A key before the first query's document gets zero."""
    from QSA.cutedsl.qsa_index_list_reference import assert_grads_close, queries_behind_keys, reference_backward, reference_forward

    inputs, q0, options = queries_behind_keys(bounds, queries, seed=bounds[-1] + queries, h_q=h_q, h_kv=h_kv, dtype=dtype)
    if selection_mode == "general":
        options = {}
    q, k, v, indices, dout = (inputs[name] for name in ("q", "k", "v", "topk_idxs", "dout"))
    if torch.cuda.get_device_capability() == (10, 7):
        with pytest.raises(NotImplementedError, match="more K/V rows than queries"):
            qsa_indexed_forward(q[q0:], k, v, indices[q0:])
        out_fp32 = torch.empty(q[q0:].shape, dtype=torch.float32, device=q.device)
        lse = torch.empty((h_q, queries), dtype=torch.float32, device=q.device)
        with pytest.raises(NotImplementedError, match="more K/V rows than queries"):
            qsa_indexed_backward(dout[q0:], q[q0:], k, v, out_fp32, lse, indices[q0:], deterministic=deterministic, **options)
        return
    out = qsa_indexed_forward(q[q0:], k, v, indices[q0:])
    grads = qsa_indexed_backward(dout[q0:], q[q0:], k, v, out["out_fp32"], out["lse"], indices[q0:], deterministic=deterministic, **options)
    assert all(tensor.dtype == dtype for tensor in (out["out"], *grads))
    assert grads["dk"].shape == k.shape and grads["dv"].shape == v.shape

    padded_q = torch.cat((torch.zeros_like(q[:q0]), q[q0:]))
    padded_indices = torch.cat((torch.full_like(indices[:q0], -1), indices[q0:]))
    padded = qsa_indexed_forward(padded_q, k, v, padded_indices)
    padded_lse = torch.cat((torch.full_like(padded["lse"][:, :q0], torch.inf), padded["lse"][:, q0:]), dim=1).contiguous()
    padded_dout = torch.cat((torch.zeros_like(dout[:q0]), dout[q0:]))
    padded_grads = qsa_indexed_backward(padded_dout, padded_q, k, v, padded["out_fp32"], padded_lse, padded_indices, deterministic=deterministic, **options)

    expected_out, expected_lse = reference_forward(q[q0:], k, v, indices[q0:], torch.float32)
    assert_grads_close("out_fp32", out["out_fp32"], expected_out)
    assert_grads_close("out", out["out"], expected_out)
    assert_close(out["lse"], expected_lse.T)
    assert_grads_close("out_fp32 against the padded call", out["out_fp32"], padded["out_fp32"][q0:])
    assert_close(out["lse"], padded["lse"][:, q0:])

    expected = reference_backward(q[q0:], k, v, out["out_fp32"], dout[q0:], out["lse"], indices[q0:])
    padded_rows = (padded_grads["dq"][q0:], padded_grads["dk"], padded_grads["dv"])
    for name, actual, reference, padded_value in zip(("dq", "dk", "dv"), grads, expected, padded_rows):
        assert_grads_close(name, actual, reference)
        assert_grads_close(f"{name} against the padded call", actual, padded_value)
    document_start = max(bound for bound in bounds if bound <= q0)
    for name in ("dk", "dv"):
        assert torch.count_nonzero(grads[name][:document_start]) == 0, f"{name} of a key no query selects is not zero"


def test_general_selection_keeps_empty_rows(supported_gpu):
    inputs = make_inputs((3, 9), 12, 1, empty=True)
    small = indices_for(inputs)
    indices = torch.full((12, 2052), -1, dtype=torch.int32, device="cuda")
    indices[:, : small.shape[1]] = small
    check_case(inputs, indices)


def test_causal_topk_options_are_explicit_and_append_only(supported_gpu):
    signature = inspect.signature(qsa_indexed_backward)
    assert list(signature.parameters)[:8] == ["grad_out", "q", "k", "v", "out_fp32", "lse", "indices", "scale"]
    assert all(p.kind == inspect.Parameter.KEYWORD_ONLY for p in list(signature.parameters.values())[8:])
    inputs = make_inputs((5,), 12, 1, all_selected=True)
    q, k, v = (inputs[name] for name in ("q", "k", "v"))
    indices = indices_for(inputs)
    out = qsa_indexed_forward(q, k, v, indices)
    args = (q, q, k, v, out["out_fp32"], out["lse"], indices)
    for kwargs, message in [
        ({"selection_mode": "two_pass"}, "selection_mode"),
        ({"selection_mode": None}, "selection_mode"),
        ({"cu_seqlens": torch.tensor([0, 5], device="cuda", dtype=torch.int32)}, "require selection_mode"),
        ({"max_seq_len": 5}, "require selection_mode"),
        ({"deterministic": 1}, "deterministic"),
    ]:
        with pytest.raises(ValueError, match=message):
            qsa_indexed_backward(*args, **kwargs)
    with pytest.raises(NotImplementedError, match="width 2052"):
        qsa_indexed_backward(*args, selection_mode="causal_topk")
    padded = torch.full((5, 2052), -1, dtype=torch.int32, device="cuda")
    padded[:, : indices.shape[1]] = indices
    args = (*args[:-1], padded)
    for value in (True, 3.5, 0, 6):
        with pytest.raises(ValueError, match="host integer"):
            qsa_indexed_backward(*args, selection_mode="causal_topk", max_seq_len=value)
    with pytest.raises(ValueError, match="single sequence"):
        qsa_indexed_backward(*args, selection_mode="causal_topk", max_seq_len=3)
    with pytest.raises(NotImplementedError, match="scale"):
        qsa_indexed_backward(*args, scale=0.5, selection_mode="causal_topk")
    with pytest.raises(ValueError, match="dtype"):
        qsa_indexed_backward(*args, selection_mode="causal_topk", cu_seqlens=torch.tensor([0, 5], device="cuda", dtype=torch.int64))


@pytest.mark.parametrize("version", [None, ("nvidia-cutlass-dsl", "4.6.2")])
def test_indexed_dsl_gate_precedes_kernel_import(supported_gpu, monkeypatch, version):
    from cudnn.QSA.indexed.api import _QsaIndexedPlan
    from cudnn.frost import buffers

    plan = _QsaIndexedPlan(7, 4, torch.device("cuda", torch.cuda.current_device()), "bprop")
    monkeypatch.setattr(buffers, "cutedsl_state", lambda: (version is not None, version))
    with pytest.raises(ImportError, match="nvidia-cutlass-dsl.*4.8.0"):
        plan.compile()
