# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contract of the selected-key forward entry."""

import pytest
import torch

from cudnn.ops import simplified_sparse_attention_selected_forward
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
        out.zero_()
        with torch.cuda.graph(graph):
            simplified_sparse_attention_selected_forward(query, key, value, indices, lengths, out=out, lse=lse)
        graph.replay()
        torch.cuda.synchronize()
    assert torch.equal(out, expected["output"]) and torch.equal(lse, expected["lse"])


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
        with pytest.raises(NotImplementedError, match="token stride"):
            call(query, key[::1, :, :].as_strided(key.shape, (260, 256, 1)), value, indices, lengths)
        with pytest.raises(ValueError, match="out"):
            call(query, key, value, indices, lengths, out=torch.empty(2, 32, 256, device="cuda"))
    with pytest.raises(NotImplementedError, match="autograd"):
        call(query.clone().requires_grad_(), key, value, indices, lengths)
