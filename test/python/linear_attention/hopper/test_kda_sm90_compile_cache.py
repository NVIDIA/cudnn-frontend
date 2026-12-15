# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Packed-token totals may change within one SM90 KDA launch specialization."""

from itertools import accumulate
from unittest.mock import Mock

import pytest
import torch

from linear_attention.hopper.test_kda_sm90_cuda import requires_hopper

pytestmark = [pytest.mark.L0, requires_hopper]


def test_compile_count(monkeypatch):
    from cudnn.linear_attention.hopper.kernel import kda_prefill_sm90 as kda

    # Fix the device occupancy input so only the PREP split changes below.
    monkeypatch.setattr(kda, "multiprocessor_count", lambda device: 1)
    monkeypatch.setattr(kda, "_ws", lambda *args: (Mock(),) * 12)
    monkeypatch.setattr(kda, "_CACHE", {})
    compile_kernel = Mock()
    monkeypatch.setattr(kda.cute, "compile", compile_kernel)
    operands = [Mock() for _ in range(9)]
    for total, nseq, expected_builds in [(1, 1, 1), (16, 1, 1), (17, 1, 1), (8176, 1, 1), (8177, 1, 2), (8193, 1, 2), (31, 2, 3), (65, 2, 3)]:
        kda.run_cute(*operands, total, 1, 128, nseq, torch.device("cuda:0"), 0)
        assert compile_kernel.call_count == expected_builds


@pytest.mark.parametrize(
    "batches",
    [[(1, 15), (3, 14), (16, 17), (2, 63)], [(513,), (545,)], [(8193,), (8177,)]],
    ids=["ragged-single-segment", "single-sequence-four-segments", "split-prep-shrinking-grid"],
)
def test_reuse_across_ragged_totals(monkeypatch, batches):
    from cudnn.linear_attention.hopper.kernel import kda_prefill_sm90 as kda

    monkeypatch.setattr(kda, "_CACHE", {})
    # Pin the heuristic input to exercise both segment programs on every Hopper.
    monkeypatch.setattr(kda, "multiprocessor_count", lambda device: 4)
    for lengths in batches:
        total = sum(lengths)
        cu = torch.tensor([0, *accumulate(lengths)], dtype=torch.int32, device="cuda")
        q = torch.zeros(total, 1, 128, dtype=torch.bfloat16, device="cuda")
        q[:, :, 0] = 1
        v = (torch.arange(total * 128, device="cuda") % 7 - 3).to(q.dtype).view_as(q)
        g = torch.zeros_like(q, dtype=torch.float32)
        beta = torch.ones(total, 1, dtype=torch.float32, device="cuda")
        state = torch.zeros(len(lengths), 1, 128, 128, dtype=torch.float32, device="cuda")
        o, final_state = torch.full_like(q, float("nan")), torch.full_like(state, float("nan"))
        kda.run(q, q, v, g, beta, cu, state, o, final_state)

        # With q=k=e0, beta=1 and no decay, each token replaces column 0
        # of its sequence's state with v. All other columns remain zero.
        expected = torch.zeros_like(state)
        expected[:, :, :, 0] = v[cu[1:].long() - 1].float()
        torch.testing.assert_close(final_state, expected, atol=1e-5, rtol=0)
        torch.testing.assert_close(o, v * (128**-0.5), atol=0.002, rtol=0.01)
        assert len(kda._CACHE) == 1

    # Warm capture uses the final shape and the artifact built for the first.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        kda.run(q, q, v, g, beta, cu, state, o, final_state)
    for _ in range(2):
        v.neg_()
        expected.neg_()
        o.fill_(float("nan"))
        final_state.fill_(float("nan"))
        graph.replay()
        torch.testing.assert_close(final_state, expected, atol=1e-5, rtol=0)
        torch.testing.assert_close(o, v * (128**-0.5), atol=0.002, rtol=0.01)
    assert len(kda._CACHE) == 1
