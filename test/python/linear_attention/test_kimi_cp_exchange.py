# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from itertools import accumulate

import pytest
import torch

from cudnn.linear_attention.kimi_cp import Layout, _select_strategy


@pytest.mark.L0
@pytest.mark.parametrize("size,edges", [(1, 0), (2, 1), (4, 4), (8, 16), (16, 56)])
def test_packed_edges(size, edges):
    bounds = tuple(accumulate([0] + [1024] * 20 + [120832] * 2))
    layouts = [Layout.from_bounds(bounds, size, r) for r in range(size)]
    fwd = {(r, d) for r, x in enumerate(layouts) for d in x.following}
    assert fwd == {(s, r) for r, x in enumerate(layouts) for s in x.preceding}
    assert len(fwd) == edges
    for r, x in enumerate(layouts):
        lo, hi = [k * bounds[-1] // size for k in (r, r + 1)]
        assert x.offsets == (0, *(v - lo for v in bounds if lo < v < hi), hi - lo)


@pytest.mark.L0
def test_boundary_at_slab_and_invalid_layout():
    assert all(not Layout.from_bounds([0, 4, 8], 2, r).preceding for r in range(2))
    for bad in ([0, 0, 8], [1, 8], [0, 3], [0]):
        with pytest.raises(ValueError):
            Layout.from_bounds(bad, 2, 0)


@pytest.mark.L0
def test_piece_offsets_and_document_scans():
    from cudnn.linear_attention._kimi_cp_pieces import PieceExchange

    # Document 1 begins before the nominal midpoint and continues onto rank 1.
    # The ranks need different numbers of wire rows.
    bounds = [0, 18, 77, 128]
    left, right = (PieceExchange(bounds, 2, rank, 2, torch.device("cpu")) for rank in range(2))
    assert left.counts == right.counts == [2, 3]
    assert left.cu.tolist() == [0, 18, 64]
    assert right.cu.tolist() == [0, 13, 29, 64]
    assert left.spans == [(0, 1, 0, 1), (1, 3, 0, 1)]
    assert right.spans == [(1, 3, 1, 2), (3, 5, 0, 2)]


@pytest.mark.L0
@pytest.mark.parametrize(
    "bounds,expected",
    [
        ([0, 2, 4, 8, 12, 16], [["local"], ["local"], ["local"], ["local"]]),
        ([0, 1, 6, 9, 16], [["local", "start"], ["end", "start"], ["end", "start"], ["end"]]),
        ([0, 1, 3, 7, 8, 11, 16], [["local", "start"], ["end", "local"], ["local", "start"], ["end"]]),
        ([0, 16], [["start"], ["middle"], ["middle"], ["end"]]),
    ],
)
def test_document_boundary_runs(bounds, expected):
    from cudnn.linear_attention._kimi_cp_boundary import document_runs

    for rank, roles in enumerate(expected):
        layout = Layout.from_bounds(bounds, 4, rank)
        runs = document_runs(layout)
        assert [role for role, _ in runs] == roles
        joined = [runs[0][1][0], *(end for _, offsets in runs for end in offsets[1:])]
        assert tuple(joined) == layout.offsets


@pytest.mark.L0
@pytest.mark.parametrize(
    "bounds, expected",
    [
        ([0, 4, 8, 12, 16], "doc_boundary"),
        ([0, 2, 6, 8, 12, 16], "doc_boundary"),
        ([0, 1, 5, 8, 12, 16], "pieces"),
        ([0, 3, 9, 16], "pieces"),
        ([0, 16], "pieces"),
    ],
)
def test_auto_strategy(bounds, expected):
    assert _select_strategy(bounds, 4) == expected


@pytest.mark.L0
def test_auto_distributed_replay():
    """Run with torchrun --standalone --nproc-per-node=4 -m pytest on four SM100 ranks."""
    import os

    import torch.distributed as dist
    from cudnn.linear_attention.kimi_cp import prepare_kda_cp, kda_cp_forward, kda_cp_backward

    if os.environ.get("WORLD_SIZE") != "4" or "LOCAL_RANK" not in os.environ:
        pytest.skip("requires a four-rank torchrun launch")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    own_group = not dist.is_initialized()
    if own_group:
        dist.init_process_group("nccl", device_id=device)
    try:
        torch.manual_seed(811 + dist.get_rank())
        q, k = (torch.nn.functional.normalize(torch.randn(64, 2, 128, device=device), dim=-1).bfloat16() for _ in range(2))
        v, dy = torch.randn_like(q), torch.randn_like(q)
        g, beta = -torch.rand_like(q, dtype=torch.float32), torch.rand(64, 2, device=device)
        for bounds, explicit in (([0, 48, 80, 128, 192, 256], {"strategy": "doc_boundary"}), ([0, 256], {"pieces_per_rank": 2})):
            results = []
            for options in (explicit, {"strategy": "auto"}):
                plan = prepare_kda_cp(torch.tensor(bounds), dist.group.WORLD, **options)
                o, frame = kda_cp_forward(q, k, v, g, beta, plan=plan)
                results.append((o, *kda_cp_backward(dy, frame)))
                plan.close()
            for x, y in zip(*results, strict=True):
                assert torch.isfinite(x).all() and torch.equal(x.view(torch.uint8), y.view(torch.uint8))
    finally:
        if own_group:
            dist.destroy_process_group()
