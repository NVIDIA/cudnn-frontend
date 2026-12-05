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
def test_packed_boundary_runs():
    from cudnn.linear_attention._kimi_cp_boundary import document_runs
    from cudnn.linear_attention.kimi_cp import prepare_kda_cp

    layout = Layout.from_bounds([0, 52, 76, 82, 98, 120, 138, 192], 3, 1)
    assert document_runs(layout, 0.5) == [("end", (0, 12, 18, 34)), ("start", (34, 56, 64))]
    assert document_runs(layout, 0.25) == [("end", (0, 12, 18)), ("start", (18, 34, 56, 64))]
    for bounds in ([0, 192], [0, 64, 72, 128, 192], [0, *range(70, 124), 192]):
        layout = Layout.from_bounds(bounds, 3, 1)
        assert document_runs(layout, 0.5) == document_runs(layout)
    for strategy, split in (("auto", 0.5), ("doc_boundary", 0.0), ("doc_boundary", 1.0), ("doc_boundary", float("nan"))):
        with pytest.raises(ValueError, match="boundary_split"):
            prepare_kda_cp(torch.tensor([0, 64]), None, strategy=strategy, boundary_split=split)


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
    """Run under torchrun on four or eight SM100 ranks."""
    import os

    import torch.distributed as dist
    import cudnn
    from cudnn.ops import prepare_kda_cp, kda_cp_forward, kda_cp_backward
    from cudnn.linear_attention.ops import kimi_delta_attention

    size = int(os.environ.get("WORLD_SIZE", "1"))
    if size not in (4, 8) or "LOCAL_RANK" not in os.environ:
        pytest.skip("requires a four- or eight-rank torchrun launch")
    if not torch.cuda.is_available() or not dist.is_nccl_available():
        pytest.skip("requires CUDA and NCCL")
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
        # Exercise the ordinary pinned KDA on each local shard before posting P2P.
        # A mixed group collectively skips if any process has no compatible plan.
        supported = torch.ones((), dtype=torch.int32, device=device)
        try:
            kimi_delta_attention(q, k, v, g, beta, torch.tensor([0, 64], device=device, dtype=torch.int32), plan_name="kda_frost")
        except cudnn.cudnnGraphNotSupportedError:
            supported.zero_()
        dist.all_reduce(supported, op=dist.ReduceOp.MIN)
        if not supported.item():
            pytest.skip("a participating rank has no compatible FROST KDA plan")
        # The interior ranks send and receive gradients for different documents.
        adjacent = [0, *(t for edge in range(64, 64 * size, 64) for t in (edge - 16, edge + 16)), 64 * size]
        isolated = [0, 48, 80, *range(128, 64 * size + 1, 64)]
        for bounds, explicit in (
            (isolated, {"strategy": "doc_boundary"}),
            (adjacent, {"strategy": "doc_boundary"}),
            ([0, 64 * size], {"pieces_per_rank": 2}),
        ):
            results = []
            for options in (explicit, {"strategy": "auto"}, {}):
                plan = prepare_kda_cp(torch.tensor(bounds), dist.group.WORLD, **options)
                if bounds == adjacent and plan.doc_boundary is not None:
                    assert plan.doc_boundary.batched
                    # Compare auto with the previous schedule on identical token runs.
                    if options == explicit:
                        plan.doc_boundary.batched = False
                o, frame = kda_cp_forward(q, k, v, g, beta, plan=plan)
                results.append((o, *kda_cp_backward(dy, frame)))
                plan.close()
            identical = all(torch.isfinite(x).all() and torch.equal(x.view(torch.uint8), y.view(torch.uint8)) for x, y in zip(*results[:2], strict=True))
            # Rank summaries use a different association from the chosen automatic strategy.
            accurate = all(
                (x.float() - y.float()).norm() <= limit * x.float().norm().clamp_min(1e-12)
                for x, y, limit in zip(results[0], results[2], [0.02] + [0.05] * 5, strict=True)
            )
            passed = torch.tensor(int(identical and accurate), device=device)
            dist.all_reduce(passed, op=dist.ReduceOp.MIN)
            assert passed.item(), "nonfinite or unequal output on a CP rank"
        # Place a complete document on both sides of the split. Exercise grouped KV
        # with an initial state on the first row and a terminal gradient on the last.
        bounds = sorted([*adjacent, *(r * 64 + 32 for r in range(size))])
        data = (q, k[:, :1].contiguous(), v[:, :1].contiguous(), g, beta)
        reference = None
        for split in (None, 0.5):
            plan = prepare_kda_cp(torch.tensor(bounds), dist.group.WORLD, strategy="doc_boundary", boundary_split=split)
            out, frame = kda_cp_forward(*data, plan=plan)
            values = (out, *kda_cp_backward(dy, frame))
            plan.close()
            if reference is None:
                reference = values
            else:
                errors = torch.stack([(v.float() - t.float()).norm() / t.float().norm().clamp_min(1e-12) for v, t in zip(values, reference, strict=True)])
                dist.all_reduce(errors, op=dist.ReduceOp.MAX)
                assert (errors <= errors.new_tensor([0.02] + [0.05] * 5)).all(), errors.tolist()
        # Move and duplicate one identical 16-token document, changing all its neighbors.
        for options in ({}, {"pieces_per_rank": 2}, {"strategy": "doc_boundary"}):
            reference = None
            for order in ((0,), (1, 0, 2, 0), (0, 3, 0, 1)):
                data = tuple(torch.cat([x[j * 16 : (j + 1) * 16] for j in order]) for x in (q, k, v, g, beta, dy))
                bounds = torch.arange(0, size * len(data[0]) + 1, 16)
                plan = prepare_kda_cp(bounds, dist.group.WORLD, **options)
                passed = torch.ones((), dtype=torch.int32, device=device)
                for _ in range(2):
                    out, frame = kda_cp_forward(*data[:5], plan=plan)
                    # A sum-like, zero-stride gradient and a dense gradient must agree.
                    upstream = data[-1].new_ones(()).expand_as(out)
                    values = (out, *kda_cp_backward(upstream if _ == 0 else upstream.contiguous(), frame))
                    if reference is None:
                        reference = tuple(x[:16].clone() for x in values)
                    for j, item in enumerate(order):
                        if item == 0:
                            for expected, actual in zip(reference, values, strict=True):
                                passed &= (expected.view(torch.uint8) == actual[j * 16 : (j + 1) * 16].view(torch.uint8)).all()
                plan.close()
                dist.all_reduce(passed, op=dist.ReduceOp.MIN)
                assert passed.item(), "target document changed across packing, replay or upstream gradient strides"
    finally:
        if own_group:
            dist.destroy_process_group()


@pytest.mark.L0
def test_fragmented_piece_wire_capacity():
    from cudnn.linear_attention._kimi_cp_pieces import PieceExchange

    n = 16384
    bounds = [*range(n), *range(2 * n + 1, 4 * n + 1)]
    for rank in range(4):
        exchange = PieceExchange(bounds, 4, rank, 2, torch.device("cpu")).compact
        crossing = [b for b in exchange.blocks if b.scan is not None and len(b.scan.counts) > 1]
        assert len(crossing) == 1 and crossing[0].scan.counts == [1, 2, 1, 0]
        assert sum(b.tokens.stop - b.tokens.start for b in exchange.blocks) == n


@pytest.mark.L0
def test_sampled_oracle_intervals():
    import runpy
    from pathlib import Path

    reference = Path(__file__).resolve().parents[3] / "benchmark" / "linear_attention" / "kimi_cp_fp64_reference.py"
    intervals = runpy.run_path(str(reference))["_sample_intervals"]
    n = 1 << 18
    # A million one-token documents need just one FP64 triple per sampled token.
    assert intervals(range(4 * n + 1), n, n, [0], 1) == [(0, 1)]
    # Keep crossing prefixes/suffixes for other ranks, skipping unsampled local documents.
    assert intervals([0, 72, 80, 96, 112, 120, 192], 64, 64, [16], 16) == [(0, 8), (16, 32), (56, 64)]
    assert intervals([0, 3 * 8192], 8192, 8192, [4], 16) == [(0, 4), (4, 20), (20, 4096), (4096, 8192)]
