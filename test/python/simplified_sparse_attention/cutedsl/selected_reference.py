# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixed inputs and an independent reference for selected-key sparse attention."""

import torch

from cudnn.ops import simplified_sparse_attention_selected_forward
from determinism_utils import snapshot

ROUTES = [(16, 512), (16, 1024), (16, 2048), (32, 512), (32, 1024), (32, 2048), (96, 512), (96, 1024), (96, 2048)]
ROUTE_IDS = [f"h{heads}-k{topk}" for heads, topk in ROUTES]


def pool(tokens, seed=5):
    """K and V as strided views of one interleaved [Tk, 1, 512] cache."""
    generator = torch.Generator().manual_seed(seed)
    cache = (0.5 * torch.randn(tokens, 1, 512, generator=generator)).bfloat16().cuda()
    return cache[..., :256], cache[..., 256:]


def rows(count, heads, topk, tokens, seed=17):
    """Queries, indices and ragged lengths; lengths include 1 and topk."""
    generator = torch.Generator().manual_seed(seed)
    query = (0.5 * torch.randn(count, heads, 256, generator=generator)).bfloat16().cuda()
    indices = torch.randint(0, tokens, (count, topk), generator=generator, dtype=torch.int32).cuda()
    lengths = torch.randint(1, topk + 1, (count,), generator=generator, dtype=torch.int32)
    lengths[0] = topk
    if count > 1:
        lengths[1] = 1
    if count > 2:
        lengths[2] = topk - 1
    return query, indices, lengths.cuda()


def run(query, key, value, indices, lengths):
    with torch.no_grad():
        result = simplified_sparse_attention_selected_forward(query, key, value, indices, lengths)
    return snapshot({"output": result["output"], "lse": result["lse"]})


def check_reference(query, key, value, indices, lengths, actual, chunk=64):
    for start in range(0, query.shape[0], chunk):
        stop = min(start + chunk, query.shape[0])
        idx = indices[start:stop].long()
        k = key[:, 0].float()[idx]
        v = value[:, 0].float()[idx]
        scores = torch.einsum("rhd,rsd->rhs", query[start:stop].float(), k) / 16
        live = torch.arange(idx.shape[1], device=idx.device)[None, :] < lengths[start:stop, None]
        scores = scores.masked_fill(~live[:, None, :], -torch.inf)
        output = torch.einsum("rhs,rsd->rhd", scores.softmax(-1), v)
        torch.testing.assert_close(actual["output"][start:stop].float(), output, atol=1e-2, rtol=2e-2)
        torch.testing.assert_close(actual["lse"][start:stop], scores.logsumexp(-1), atol=2e-3, rtol=1e-4)
