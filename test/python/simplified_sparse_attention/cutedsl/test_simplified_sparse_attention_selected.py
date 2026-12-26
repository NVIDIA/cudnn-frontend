# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contract of the selected-key forward entry."""

import pytest
import torch

from cudnn.ops import simplified_sparse_attention_selected_forward
from determinism_utils import assert_bitwise
from selected_reference import check_reference, pool, rows, run
from test_simplified_sparse_attention import supported_gpu

pytestmark = pytest.mark.usefixtures("supported_gpu")


@pytest.mark.L0
def test_caller_buffers_and_graph_replay():
    key, value = pool(2048)
    query, indices, lengths = rows(7, 32, 1024, 2048)
    out = torch.empty_like(query)
    lse = torch.empty(7, 32, device="cuda")
    with torch.no_grad():
        result = simplified_sparse_attention_selected_forward(query, key, value, indices, lengths, out=out, lse=lse)
        assert result["output"].data_ptr() == out.data_ptr() and result["lse"].data_ptr() == lse.data_ptr()
        expected = {"output": out.clone(), "lse": lse.clone()}
        check_reference(query, key, value, indices, lengths, expected)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            simplified_sparse_attention_selected_forward(query, key, value, indices, lengths, out=out, lse=lse)
        out.fill_(float("nan"))
        lse.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
    assert_bitwise({"output": out, "lse": lse}, expected, "graph replay")


@pytest.mark.L0
def test_rejects_capture_before_first_call(monkeypatch):
    from cudnn.simplified_sparse_attention.cutedsl import backend

    monkeypatch.setattr(backend, "_selected_compiled", set())
    key, value = pool(1024)
    query, indices, lengths = rows(2, 16, 512, 1024)
    graph = torch.cuda.CUDAGraph()
    with torch.no_grad(), pytest.raises(NotImplementedError, match="eagerly"):
        with torch.cuda.graph(graph):
            simplified_sparse_attention_selected_forward(query, key, value, indices, lengths)


@pytest.mark.L0
def test_rejects_output_overlapping_inputs():
    # Paired-row route: row 0 stores its output before row 1 gathers its value row.
    value = torch.arange(32, device="cuda", dtype=torch.float32).repeat_interleave(256).view(32, 1, 256).bfloat16()
    key = torch.zeros_like(value)
    query = torch.zeros(2, 16, 256, device="cuda", dtype=torch.bfloat16)
    indices = torch.stack([torch.full((512,), 31), torch.zeros(512)]).int().cuda()
    lengths = torch.ones(2, device="cuda", dtype=torch.int32)
    call = simplified_sparse_attention_selected_forward
    with torch.no_grad():
        with pytest.raises(ValueError, match="overlaps"):
            call(query, key, value, indices, lengths, out=value.view(2, 16, 256))
        with pytest.raises(ValueError, match="overlaps"):
            call(query, key, value, indices, lengths, lse=query.view(-1).view(torch.float32)[:32].view(2, 16))
        out = torch.empty(2, 16, 256, device="cuda", dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="overlaps"):
            call(query, key, value, indices, lengths, out=out, lse=out.view(-1).view(torch.float32)[:32].view(2, 16))
        result = call(query, key, value, indices, lengths)
    assert torch.equal(result["output"][0], torch.full_like(result["output"][0], 31))
    assert torch.equal(result["output"][1], torch.zeros_like(result["output"][1]))


@pytest.mark.L0
def test_contiguous_cache_and_full_lengths():
    key = (0.5 * torch.randn(1500, 1, 256, device="cuda")).bfloat16()
    value = (0.5 * torch.randn(1500, 1, 256, device="cuda")).bfloat16()
    query, indices, _ = rows(3, 16, 512, 1500)
    lengths = torch.full((3,), 512, device="cuda", dtype=torch.int32)
    check_reference(query, key, value, indices, lengths, run(query, key, value, indices, lengths))


@pytest.mark.L0
def test_rejects_unsupported_inputs():
    key, value = pool(1024)
    query, indices, lengths = rows(2, 32, 512, 1024)
    call = simplified_sparse_attention_selected_forward
    with torch.no_grad():
        with pytest.raises(NotImplementedError, match="Hq"):
            call(query[:, :8], key, value, indices, lengths)
        with pytest.raises(NotImplementedError, match="topk"):
            call(query, key, value, indices[:, :256].contiguous(), lengths)
        with pytest.raises(ValueError, match="int32"):
            call(query, key, value, indices.long(), lengths)
        with pytest.raises(ValueError, match="lengths"):
            call(query, key, value, indices, lengths[:1])
        with pytest.raises(NotImplementedError, match="aligned"):
            call(query, key[::1, :, :].as_strided(key.shape, (260, 256, 1)), value, indices, lengths)
        with pytest.raises(ValueError, match="out"):
            call(query, key, value, indices, lengths, out=torch.empty(2, 32, 256, device="cuda"))
    with pytest.raises(NotImplementedError, match="autograd"):
        call(query.clone().requires_grad_(), key, value, indices, lengths)
    with pytest.raises(NotImplementedError, match="autograd"):
        call(query, key, value, indices, lengths, out=torch.empty_like(query).requires_grad_())


# Scaled logits near 7e9: the max slot's weight must be exactly 1, so one live key returns its value row bit for bit.
@pytest.mark.L0
@pytest.mark.parametrize("heads", [16, 32, 96])
@pytest.mark.parametrize("count", [1, 300])
def test_one_live_key_large_logits(heads, count):
    tokens = 64
    key, value = pool(tokens)
    key = torch.full_like(key, 16384.0)
    query = torch.full((count, heads, 256), 17920.0, dtype=torch.bfloat16, device="cuda")
    indices = torch.randint(0, tokens, (count, 2048), dtype=torch.int32, device="cuda")
    lengths = torch.ones(count, dtype=torch.int32, device="cuda")
    actual = run(query, key, value, indices, lengths)
    expected = value[indices[:, 0].long(), 0][:, None, :].expand(count, heads, 256)
    assert torch.equal(actual["output"], expected)
    assert torch.isfinite(actual["lse"]).all()


# Two chunks whose maxes differ by 64 near 2^30: rn(max * c) maps both to one value, but the second chunk's weight is
# 1 / (1 + e^-4). Every input and every FP32 partial sum of S is exact.
@pytest.mark.L0
@pytest.mark.parametrize("heads", [16, 32, 96])
@pytest.mark.parametrize("count", [1, 300])
def test_two_chunks_close_large_logits(heads, count):
    query = torch.full((count, heads, 256), 2048.0, dtype=torch.bfloat16, device="cuda")
    query[..., 0] = 1.0
    key = torch.full((2, 1, 256), 2048.0, dtype=torch.bfloat16, device="cuda")
    key[0, 0, 0] = 0.0
    key[1, 0, 0] = 64.0
    value = torch.zeros(2, 1, 256, dtype=torch.bfloat16, device="cuda")
    value[1] = 1.0
    indices = torch.zeros(count, 1024, dtype=torch.int32, device="cuda")
    indices[:, 512:] = 1
    lengths = torch.full((count,), 1024, dtype=torch.int32, device="cuda")
    actual = run(query, key, value, indices, lengths)
    check_reference(query, key, value, indices, lengths, actual)
