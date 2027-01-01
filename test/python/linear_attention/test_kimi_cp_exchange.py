# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from contextlib import closing, contextmanager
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
@pytest.mark.cpu_only_test
@pytest.mark.parametrize("size,slab", [(32, 8192), (32, 16384), (64, 4096), (64, 8192)])
def test_short_chain_limit(size, slab):
    from cudnn.linear_attention.kimi_cp import _prefer_short_chain

    def prefers(end):
        rest = range((end // slab + 1) * slab, size * slab + 1, slab)
        return _prefer_short_chain([0, 1, end, *rest], size)

    # A document ending exactly at a slab boundary still ends on the preceding rank.
    ends = range(2 * slab, size * slab, slab)
    choices = [prefers(end) for end in ends]
    assert choices[0] and not choices[-1]
    assert choices == sorted(choices, reverse=True)
    assert [prefers(end + 1) for end in ends] == choices[1:] + [False]
    assert not _prefer_short_chain([0, 2 * slab, size * slab], size)
    assert not _prefer_short_chain(list(range(0, size * slab + 1, slab)), size)
    assert not _prefer_short_chain([0, 2 * slab, 4 * slab], 4)


@pytest.mark.L0
@pytest.mark.cpu_only_test
def test_short_chain_dispatch(monkeypatch):
    import sys
    from unittest.mock import Mock

    import torch.distributed as dist
    from cudnn.linear_attention.kimi_cp import kda_cp_forward
    from cudnn.ops import prepare_kda_cp

    # Prepare rank zero of a CP32 pack on the host. The first document spans two slabs.
    size, slab = 32, 8192
    bounds = torch.tensor([0, *range(2 * slab, size * slab + 1, slab)], device="cpu")
    monkeypatch.setitem(sys.modules, "cudnn.linear_attention.frost.engine", Mock())
    monkeypatch.setattr(dist, "get_world_size", lambda group: size)
    monkeypatch.setattr(dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(dist, "get_global_rank", lambda group, rank: rank)
    monkeypatch.setattr(dist, "all_gather_into_tensor", lambda out, local, group: out.copy_(local))
    zeros, tensor = torch.zeros, torch.tensor
    monkeypatch.setattr(torch, "zeros", lambda shape, *, device, dtype: zeros(shape, dtype=dtype, device="cpu"))
    monkeypatch.setattr(torch, "tensor", lambda data, *, device, dtype: tensor(data, dtype=dtype, device="cpu"))
    monkeypatch.setattr(torch.cuda, "Stream", Mock())
    monkeypatch.setattr(torch.cuda, "current_stream", Mock())

    plan = prepare_kda_cp(bounds, None)
    assert plan.compact_pieces is not None
    assert plan.strategy_for_heads(64) == "doc_boundary"
    assert plan.strategy_for_heads(32) == "pieces"
    assert plan.boundary_for_heads(32) is None
    boundary = plan.boundary_for_heads(64)
    assert set(boundary.links) == {1}
    plan.close()
    assert not boundary.links

    with closing(prepare_kda_cp(bounds, None, head_exchange=True)) as plan:
        assert plan.strategy_for_heads(64) == "doc_boundary"
        assert plan.strategy_for_heads(32) == "head_exchange"
        assert plan.strategy_for_heads(48) == "head_exchange"
        assert plan.strategy_for_heads(16) == "pieces"
    with pytest.raises(ValueError, match="head_exchange"):
        prepare_kda_cp(bounds, None, head_exchange=1)

    sys.modules["cudnn.linear_attention.frost.engine"].check_frost_la_runtime.return_value = 90
    compiler_mock = Mock()
    monkeypatch.setitem(sys.modules, "cudnn.linear_attention.cake", Mock(compiler=compiler_mock))
    monkeypatch.setitem(sys.modules, "cudnn.linear_attention.cake.compiler", compiler_mock)
    compiler_mock.cuda_include_dirs.side_effect = RuntimeError("missing cuda_bf16.h")
    with pytest.raises(NotImplementedError, match="NVRTC.*CUDA headers"):
        prepare_kda_cp(bounds, None, head_exchange=True)
    compiler_mock.cuda_include_dirs.side_effect = None
    with closing(prepare_kda_cp(bounds, None, head_exchange=True)) as plan:
        assert plan.strategy_for_heads(64) == "head_exchange"
        assert plan.strategy_for_heads(16) == "pieces"
        assert plan.boundary_for_heads(64) is None
        q = torch.empty(slab, 1, 128, dtype=torch.bfloat16)
        half = q.half()
        with pytest.raises(ValueError, match="SM90.*BF16"):
            kda_cp_forward(half, half, half, half, half[:, :, 0], plan=plan)
        grouped = q.expand(-1, 2, -1)
        with pytest.raises(ValueError, match="equal head counts"):
            kda_cp_forward(grouped, q, q, grouped, grouped[:, :, 0], plan=plan)
        too_many = q.expand(-1, 65536, -1)
        with monkeypatch.context() as check, pytest.raises(ValueError, match="65535"):
            check.setattr("cudnn.linear_attention.kimi_cp._aligned_thd", Mock(side_effect=AssertionError("unexpected packing")))
            kda_cp_forward(too_many, too_many, too_many, too_many, too_many[:, :, 0], plan=plan)
        for options, error in (({"checkpoint_every_n_tokens": 16}, "checkpoint_every_n_tokens"), ({"use_qk_l2norm": 1}, "use_qk_l2norm")):
            with pytest.raises((TypeError, ValueError), match=error):
                kda_cp_forward(q, q, q, q, q[:, :, 0], plan=plan, **options)
        seen = {}
        fake_saved = Mock()
        monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, stream: None)
        monkeypatch.setattr("cudnn.linear_attention.kimi_cp._forward", lambda tensors, *args: (seen.setdefault("tensors", tensors)[0], fake_saved))
        padded = torch.empty(slab, 2, 136, dtype=torch.bfloat16).zero_()[..., :128]
        beta = torch.full((slab, 2), 0.5, dtype=torch.bfloat16)
        kda_cp_forward(padded, padded, padded, padded, beta, plan=plan, safe_gate=False)
        assert all(t.is_contiguous() for t in seen["tensors"])
        assert seen["tensors"][3].dtype == torch.float32 and seen["tensors"][4].dtype == torch.float32


@pytest.mark.L0
@pytest.mark.cpu_only_test
def test_junction_reduces_only_the_outgoing_fragment(monkeypatch):
    from cudnn.linear_attention._kimi_cp_pieces import CrossingPieceExchange

    exchange = CrossingPieceExchange([0, 12, 24], 3, 1, torch.device("cpu"))
    updates = torch.arange(1, 4, dtype=torch.float32).view(3, 1, 1, 1)
    transitions = updates + 10
    # The opposite fragment has two pieces. Its chain must never launch.
    monkeypatch.setattr(exchange, "_get_local_chain", lambda *_: pytest.fail("unexpected chain for the opposite fragment"))
    h, m = exchange._reduce_local_frags(updates, transitions, (2, 1), False, 0)
    g, _ = exchange._reduce_local_frags(updates, transitions, (1, 2), True, 0)
    assert (h.item(), m.item(), g.item()) == (3, 13, 1)


@pytest.mark.L0
@pytest.mark.cpu_only_test
def test_crossing_scan_discards_padding(monkeypatch):
    from types import SimpleNamespace

    from cudnn.linear_attention._kimi_cp_pieces import CrossingPieceExchange

    # Ranks 0, 3 and 7 are local-only. Two crossing documents meet on rank 5.
    exchange = CrossingPieceExchange([0, 8, 24, 32, 44, 56, 64], 8, 5, torch.device("cpu"))
    scan, _, _, _ = exchange._schedule_for_heads(32)

    def gather(out, local, group):
        assert out.shape[0] == 8 * len(local)
        out.view(8, -1).copy_(torch.arange(8)[:, None])

    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", gather)
    plan = SimpleNamespace(group=None, sent_bytes=0, received_bytes=0)
    row = torch.zeros(1, 1, 1, 1)
    h, m = scan.gather_pair(row, row, plan)
    g = scan.gather(row, plan)
    assert m.untyped_storage().nbytes() == 5 * row.nbytes
    for rows in (h, m, g):
        assert rows.flatten().tolist() == [1, 2, 4, 5, 6]
    assert scan.spans == [(2, 4, 1, 2), (3, 5, 0, 1)]


@pytest.mark.L0
@pytest.mark.cpu_only_test
@pytest.mark.parametrize("heads, rank", [(8, 0), (10, 0), (10, 2)])
def test_head_exchange_junction(monkeypatch, heads, rank):
    """Rank 0 owns heads despite having no crossing tokens. Rank 2 is a junction."""
    from types import SimpleNamespace

    from cudnn.linear_attention._kimi_cp_pieces import CrossingPieceExchange

    plan = SimpleNamespace(group=None, sent_bytes=0, received_bytes=0)
    exchange = CrossingPieceExchange([0, 8, 20, 32], 4, rank, torch.device("cpu"), head_exchange=True)
    scan, runs, _, _ = exchange._schedule_for_heads(heads)
    assert bool(runs) == (rank == 2)
    # Each crossing rank and head has a distinct value. Rank 2 owns heads
    # 5 and 6 in the uneven split, but receives all ten heads in order.
    updates = torch.arange(4 * heads, dtype=torch.float32).view(4, heads, 1, 1)
    updates[0].zero_()
    owned = updates[:, :2] if rank == 0 else updates[:, 5:7]
    packed = torch.cat((owned, torch.ones_like(owned)), dim=2).view(8, 2, 1)
    expected = iter((packed, None, -owned.flatten(0, 1), None))
    incoming = iter((updates[1], -updates[3]))
    returned = []

    def exchange_rows(out, local, group, input_split_sizes=None, output_split_sizes=None):
        rows = next(expected)
        if heads == 10:
            owners, tokens = [2, 3, 2, 3], [2] * 4
            assert (input_split_sizes, output_split_sizes) == ((tokens, owners) if rows is None else (owners, tokens))
            assert (len(local), len(out)) == (sum(input_split_sizes), sum(output_split_sizes))
        if rows is None:
            returned.append(local.view_as(owned))
            out.view_as(updates[0]).copy_(next(incoming) if rank == 2 else updates[0])
        else:
            if rank == 0:
                assert local.count_nonzero() == 0
            out.copy_(rows)

    def two_rank_scan(h, m, states, reverse):
        assert len(h) == 2 and m.eq(1).all()
        states.zero_()
        states[0 if reverse else 1].copy_(h[1 if reverse else 0])

    monkeypatch.setattr(torch.distributed, "all_to_all_single", exchange_rows)
    monkeypatch.setattr(scan, "_scan_into", two_rank_scan)
    local = updates[:0] if rank == 0 else updates[2:3]
    seeds, m = scan.forward_seeds(local, torch.ones_like(local), plan)
    grads = scan.backward_seeds(-local, m, plan)
    assert m.untyped_storage().nbytes() == 8 * 4
    if rank == 0:
        assert seeds is None and grads is None
    else:
        # Only the left fragment receives a state, and only the right a gradient.
        assert torch.equal(seeds, updates[[1, 0]])
        assert torch.equal(grads, -updates[[0, 3]])
    assert torch.equal(returned[0], owned[[0, 0, 1, 2]])
    assert torch.equal(returned[1], -owned[[0, 2, 3, 0]])
    assert plan.sent_bytes == (3 * (heads - 2) + 2 * 6) * 4
    assert plan.received_bytes == (3 * 6 + 2 * (heads - 2)) * 4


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
    from cudnn.linear_attention.kimi_cp import _prepare_strategy

    layout = Layout.from_bounds([0, 52, 76, 82, 98, 120, 138, 192], 3, 1)
    assert document_runs(layout, 0.5) == [("end", (0, 12, 18, 34)), ("start", (34, 56, 64))]
    assert document_runs(layout, 0.25) == [("end", (0, 12, 18)), ("start", (18, 34, 56, 64))]
    for bounds in ([0, 192], [0, 64, 72, 128, 192], [0, *range(70, 124), 192]):
        layout = Layout.from_bounds(bounds, 3, 1)
        assert document_runs(layout, 0.5) == document_runs(layout)
    for strategy, split in (("auto", 0.5), ("doc_boundary", 0.0), ("doc_boundary", 1.0), ("doc_boundary", float("nan"))):
        with pytest.raises(ValueError, match="boundary_split"):
            _prepare_strategy(strategy=strategy, boundary_split=split)


@pytest.mark.L0
def test_rank_summary_accounts_for_distinct_crossing_documents_and_padded_rows():
    from cudnn.linear_attention._kimi_cp_pieces import PiecePartition

    # Four 4K slabs allow four padded rows per rank. Placing the third cut
    # on the midpoint fits exactly. Moving it off that cut adds a fifth row.
    size, slab = 4, 4096
    for third, expected in ((slab // 2, None), (48, "baseline")):
        bounds = [0, 16, 32, third, slab + 32, 2 * slab + 64, 3 * slab, 4 * slab]
        partition = PiecePartition(bounds, size, 2)
        assert partition.counts[0] == (5 if expected else 4)
        assert partition.compact_route(bounds) == expected
    # Two independent crossing documents serialize at most one slab each.
    bounds = [0, 16, 32, 48, slab + 32, slab + 80, 2 * slab + 64, 3 * slab, 4 * slab]
    assert PiecePartition(bounds, size, 2).compact_route(bounds) == "doc_boundary"
    # Three crossed edges in one document still share a single set of gathers.
    bounds = [0, 16, 32, 48, 4 * slab]
    partition = PiecePartition(bounds, size, 2)
    assert partition.compact and partition.compact_route(bounds) is None


@pytest.mark.L0
@pytest.mark.parametrize(
    "bounds",
    [[0, 4, 8, 12, 16], [0, 2, 6, 8, 12, 16], [0, 1, 5, 8, 12, 16], [0, 3, 9, 16], [0, 16], [0, 3, 9, 12, 16]],
)
def test_auto_route_preserves_document_cuts(bounds):
    from cudnn.linear_attention._kimi_cp_boundary import document_runs
    from cudnn.linear_attention._kimi_cp_pieces import PieceExchange

    size = 4
    slab = bounds[-1] // size
    route = _select_strategy(bounds, size)
    for rank in range(size):
        local = Layout.from_bounds(bounds, size, rank)
        if route == "pieces":
            cuts = PieceExchange(bounds, size, rank, 2, torch.device("cpu")).cu.tolist()
        elif route == "doc_boundary":
            cuts = [0, *(t for _, run in document_runs(local) for t in run[1:])]
        else:
            assert route == "baseline"
            cuts = local.offsets
        assert cuts[0] == 0 and cuts[-1] == slab and all(a < b for a, b in zip(cuts, cuts[1:]))
        assert all(t - rank * slab in cuts for t in bounds if rank * slab < t < (rank + 1) * slab)


@pytest.mark.L0
@pytest.mark.parametrize(
    "options, error",
    [
        ({"strategy": "unknown"}, "expected auto"),
        ({"strategy": "baseline", "pieces_per_rank": 2}, "one rank summary"),
        ({"strategy": "pieces", "pieces_per_rank": 1}, "at least two"),
        ({"strategy": "auto", "pieces_per_rank": 0}, "positive integer"),
        ({"pieces_per_rank": True}, "positive integer"),
    ],
)
def test_invalid_prepare_options(options, error):
    from cudnn.linear_attention.kimi_cp import _prepare_strategy

    with pytest.raises(ValueError, match=error):
        _prepare_strategy(**options)


@pytest.mark.L0
def test_middle_pieces():
    from cudnn.linear_attention._kimi_cp_boundary import _middle_offsets, _middle_piece_count

    for tokens in (17, 1024, 2047, 4096, 8192, 131072):
        for heads in (1, 16, 64, 96, 128, 256):
            for sms in (16, 64, 148):
                count = _middle_piece_count(tokens, heads, sms)
                assert 1 <= count <= max(1, min(8, tokens // 1024, (2 * sms) // heads))
                offsets = _middle_offsets(tokens, count)
                assert len(offsets) == count + 1 and offsets[0] == 0 and offsets[-1] == tokens
                assert all(a % 16 == 0 and a < b for a, b in zip(offsets, offsets[1:]))
    assert _middle_piece_count(65536, 96, 148) == 3
    assert _middle_piece_count(65536, 64, 148) == 4
    assert _middle_offsets(65, 4) == [0, 16, 32, 48, 65]
    assert _middle_offsets(17, 8) == [0, 16, 17]


@contextmanager
def _collective_checks(group):
    """Share local check failures before any rank starts the next collective."""
    import torch.distributed as dist

    failure = error = None
    try:
        yield
    except (Exception, pytest.fail.Exception) as exc:
        error = exc
        failure = f"rank {dist.get_rank(group)}: {type(exc).__name__}: {exc}"
    failures = [None] * dist.get_world_size(group)
    dist.all_gather_object(failures, failure, group=group)
    if error is not None and not isinstance(error, AssertionError):
        raise error
    assert not any(failures), "\n".join(message for message in failures if message)


def _check_default_head_dispatch(group, device, choose):
    import torch.distributed as dist
    from cudnn.linear_attention.kimi_cp import _prepare_kda_cp
    from cudnn.ops import prepare_kda_cp, kda_cp_forward, kda_cp_backward

    # The compact fallback bounds the two endpoints but leaves the interior
    # rank free to choose summary pieces for each forward's head count.
    slab, size = 8192, dist.get_world_size(group)
    packed = [0, *range(16, 1024, 16), 3 * slab // 4, 2 * slab + 5 * slab // 8, 3 * slab - 48, 3 * slab + 48, *(r * slab for r in range(4, size + 1))]
    compact = prepare_kda_cp(torch.tensor(packed), group)
    with _collective_checks(group):
        assert compact.strategy_for_heads(16) == "doc_boundary"
        if dist.get_rank(group) == 1:
            assert compact.doc_boundary.middle_run(16).cu.numel() > compact.doc_boundary.middle_run(96).cu.numel()
    compact.close()

    n, size = 2048, dist.get_world_size(group)
    bounds = torch.tensor([0, n * 3 // 4, n * 2 + n // 4, *(r * n for r in range(3, size + 1))])
    # Exercise two different forward schedules on one plan independently of tuning.
    counts = {1: 2, 16: 2, 128: 1}
    choose.setattr("cudnn.linear_attention._kimi_cp_boundary._middle_piece_count", lambda tokens, heads, sms: counts[heads])
    choose.setattr("cudnn.linear_attention.kimi_cp._select_strategy", lambda *_: "doc_boundary")
    plan = prepare_kda_cp(bounds, group)
    with _collective_checks(group):
        assert plan.strategy == "doc_boundary"
    for offsets, count, route in ((bounds, 4, "doc_boundary"), (torch.tensor([0, n * size]), 1, "baseline"), (torch.tensor([0, n * size]), 4, "pieces")):
        requested = "doc_boundary" if route == "doc_boundary" else "pieces"
        choose.setattr("cudnn.linear_attention.kimi_cp._select_strategy", lambda *_: requested)
        pinned = _prepare_kda_cp(offsets, group, strategy="auto", pieces_per_rank=count)
        with _collective_checks(group):
            assert pinned.strategy == route
            if route == "doc_boundary" and dist.get_rank(group) == 1:
                assert pinned.doc_boundary.middle_run(128).cu.numel() == count + 1
        pinned.close()
    frames = []
    for heads in (16, 128):
        pieces = counts[heads]
        q, k = (torch.nn.functional.normalize(torch.randn(n, heads, 128, device=device), dim=-1).bfloat16() for _ in range(2))
        v, dy = torch.randn_like(q), torch.randn_like(q)
        g, beta = -torch.rand_like(q, dtype=torch.float32), torch.rand(n, heads, device=device)
        fixed = _prepare_kda_cp(bounds, group, strategy="doc_boundary", pieces_per_rank=pieces)
        expected, ctx = kda_cp_forward(q, k, v, g, beta, safe_gate=False, plan=fixed)
        expected_grads = kda_cp_backward(dy, ctx)
        result = kda_cp_forward(q, k, v, g, beta, safe_gate=False, plan=plan)
        output, saved = result
        with _collective_checks(group):
            assert tuple(result.keys()) == ("output", "saved")
            assert result["output"] is output and result[1] is saved
            if dist.get_rank(group) == 1:
                assert saved.piece_transitions is not None and saved.piece_transitions.shape[0] == pieces
        frames.append((saved, dy, expected_grads, torch.equal(output.view(torch.uint8), expected.view(torch.uint8))))
        fixed.close()

    consumer = torch.cuda.Stream()
    consumer.wait_stream(torch.cuda.current_stream())
    checks = []
    with torch.cuda.stream(consumer):
        for saved, dy, expected_grads, output_equal in reversed(frames):
            grads = kda_cp_backward(dy, saved)
            with _collective_checks(group):
                assert tuple(grads.keys()) == ("dq", "dk", "dv", "dg", "dbeta")
            checks.append(output_equal and all(torch.equal(x.view(torch.uint8), y.view(torch.uint8)) for x, y in zip(grads, expected_grads, strict=True)))
    torch.cuda.current_stream().wait_stream(consumer)
    ok = torch.tensor(int(all(checks)), device=device)
    dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=group)
    assert ok.item(), "automatic outputs or gradients differ from pinned interior cuts"
    plan.close()


def _require_cp_runtime(device):
    import torch.distributed as dist
    from linear_attention.test_la import frost_la_unavailable

    available = torch.tensor(int(frost_la_unavailable() is None), device=device)
    dist.all_reduce(available, op=dist.ReduceOp.MIN)
    if not available.item():
        pytest.skip("a participating rank has no compatible FROST environment")


def _require_cp_frost(q, k, v, g, beta):
    from cudnn.linear_attention.ops import kimi_delta_attention

    _require_cp_runtime(q.device)
    kimi_delta_attention(q, k, v, g, beta, torch.tensor([0, len(q)], device=q.device, dtype=torch.int32), plan_name="kda_frost")


@pytest.mark.L0
@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
@pytest.mark.parametrize("mode", ["log_gates", "default", "parameters", "bias_only"])
def test_grouped_kv_cp_backward_summary_frost(mode):
    """Check all CP routes against a grouped-KV FP64 recurrence on one or more ranks."""
    import os

    import torch.distributed as dist
    from cudnn.linear_attention.kimi_cp import _prepare_kda_cp
    from cudnn.ops import kda_cp_backward, kda_cp_forward, prepare_kda_cp

    if not torch.cuda.is_available() or not dist.is_nccl_available():
        pytest.skip("requires CUDA and NCCL")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]) if "LOCAL_RANK" in os.environ else torch.cuda.current_device())
    torch.cuda.set_device(device)
    own_group = not dist.is_initialized()
    if own_group:
        # Independent single-rank workers can inherit the same rendezvous port.
        if int(os.environ.get("WORLD_SIZE", "1")) > 1:
            store, rank, size = next(dist.rendezvous("env://"))
            # Other distributed tests can reuse torchrun's store in the same process.
            store = dist.PrefixStore(f"test_grouped_kv_cp_backward_summary_{mode}", store)
        else:
            store, rank, size = dist.HashStore(), 0, 1
        dist.init_process_group("nccl", store=store, rank=rank, world_size=size, device_id=device)
    try:
        _require_cp_runtime(device)
        from linear_attention.reference_kda import kda_reference
        from linear_attention.test_la import make_case, thd_tensors

        size, rank = dist.get_world_size(), dist.get_rank()
        case = make_case(
            "kda", torch.bfloat16, seq_lens=[19, 64 * size - 19], H=4, HK=2, HV=2, K=128, V=128, gate_dtype=torch.float32, beta_dtype=torch.float32
        )
        inputs = list(thd_tensors(case))
        for x in inputs:
            dist.broadcast(x, src=0)
        safe_gate = mode != "log_gates"
        gate = {} if safe_gate else {"safe_gate": False}
        reference_gate = {}
        parameters = {}
        heads = inputs[3].shape[1]
        if safe_gate:
            inputs[3] = inputs[3] - 3.0
        if mode == "parameters":
            parameters["a_log"] = torch.linspace(-0.1, 0.1, heads, device=device)
        if mode in ("parameters", "bias_only"):
            bias = torch.linspace(-0.2, 0.2, heads * 128 + 1, device=device)[1:].view(heads, 128)
            assert bias.is_contiguous() and bias.data_ptr() % 16 == 4
            parameters["dt_bias"] = bias
            gate = dict(safe_gate=True, gate_lower_bound=-3.5, **parameters)
        leaves = [x.detach().double().requires_grad_() for x in (*inputs, *parameters.values())]
        if safe_gate:
            reference_gate = dict(
                safe_gate=True,
                gate_lower_bound=gate.get("gate_lower_bound"),
                a_log=torch.zeros(heads, device=device),
                dt_bias=torch.zeros(heads, 128, device=device),
            )
            reference_gate.update(zip(parameters, leaves[5:], strict=True))
        full, _ = kda_reference(*(x.unsqueeze(0) for x in leaves[:5]), cu_seqlens=case.cu, **reference_gate)
        reference = full.squeeze(0)
        dy = torch.randn(reference.shape, device=device, dtype=inputs[0].dtype)
        dist.broadcast(dy, src=0)
        expected = (reference, *torch.autograd.grad(reference, leaves, dy.double()))
        slab = slice(64 * rank, 64 * (rank + 1))
        local = [x.detach()[slab] for x in inputs]
        for options in ({}, {"strategy": "baseline"}, {"pieces_per_rank": 2}, {"strategy": "doc_boundary"}):
            plan = _prepare_kda_cp(case.cu.cpu(), dist.group.WORLD, **options) if options else prepare_kda_cp(case.cu.cpu(), dist.group.WORLD)
            try:
                output, saved = kda_cp_forward(*local, plan=plan, checkpoint_every_n_tokens=16, **gate)
                actual = (output, *kda_cp_backward(dy[slab], saved))
                if not options and mode == "parameters":
                    # Same logical inputs, opposite storage. A raw pointer alone loses the negative bit.
                    snapshot = [x.clone() for x in actual]
                    neg_gate = {**gate, **{name: torch._neg_view(-x) for name, x in parameters.items()}}
                    repeated, frame = kda_cp_forward(*(torch._neg_view(-x) for x in local), plan=plan, **neg_gate)
                    replay = (repeated, *kda_cp_backward(torch._neg_view(-dy[slab]), frame))
                    with _collective_checks(dist.group.WORLD):
                        for first, second in zip(snapshot, replay, strict=True):
                            assert torch.equal(first.contiguous().view(torch.uint8), second.contiguous().view(torch.uint8))
                if not options and size in (4, 8) and mode in ("default", "parameters"):
                    snapshot = [x.clone() for x in actual]
                    busy = torch.cuda.Stream(device=device)
                    with torch.cuda.stream(busy):
                        torch.cuda._sleep(50_000_000)
                    repeated, frame = kda_cp_forward(*local, plan=plan, **gate)
                    replay = (repeated, *kda_cp_backward(dy[slab], frame))
                    torch.cuda.current_stream(device).wait_stream(busy)
                    with _collective_checks(dist.group.WORLD):
                        for first, second in zip(snapshot, replay, strict=True):
                            assert torch.equal(first.view(torch.uint8), second.view(torch.uint8)), "safe-gate packed CP replay changed"
                if parameters:
                    for grad in actual[6:]:
                        dist.all_reduce(grad)
                with _collective_checks(dist.group.WORLD):
                    if "dt_bias" in parameters:
                        assert saved.gate["dt_bias"].data_ptr() % 16 == 0
                    for name, value, ref, dtype, limit in zip(
                        ("output", "dq", "dk", "dv", "dg", "dbeta", *(f"d_{p}" for p in parameters)),
                        actual,
                        expected,
                        (inputs[0].dtype, *(x.dtype for x in (*inputs, *parameters.values()))),
                        (0.02, *([0.05] * len(leaves))),
                        strict=True,
                    ):
                        target = ref.detach() if name in ("d_a_log", "d_dt_bias") else ref.detach()[slab]
                        assert value.dtype == dtype and value.shape == target.shape, (options, name, value.dtype, dtype, value.shape, target.shape)
                        error = (value.double() - target).norm() / target.norm().clamp_min(1e-12)
                        assert error <= limit, (options, name, error.item(), limit)
            finally:
                plan.close()
        if size in (4, 8) and mode in ("default", "parameters"):
            # Replicated parameter gradients sum over the entire pack. Compare
            # token gradients of the target across packs and all gradients above on a fixed pack.
            target = None
            for order in ((0,), (1, 0, 2, 0), (0, 3, 0, 1)):
                packed = [torch.cat([x[16 * j : 16 * (j + 1)] for j in order]) for x in (*local, dy[slab])]
                bounds = torch.arange(0, size * len(packed[0]) + 1, 16, device="cpu")
                plan = prepare_kda_cp(bounds, dist.group.WORLD)
                try:
                    out, frame = kda_cp_forward(*packed[:5], plan=plan, **gate)
                    grads = kda_cp_backward(packed[-1], frame)
                    tokens = (out, *(grads[key] for key in ("dq", "dk", "dv", "dg", "dbeta")))
                    if target is None:
                        target = [t.clone() for t in tokens]
                    with _collective_checks(dist.group.WORLD):
                        for j, doc in enumerate(order):
                            if doc == 0:
                                for t, ref in zip(tokens, target, strict=True):
                                    assert torch.equal(t[j * 16 : (j + 1) * 16].view(torch.uint8), ref.view(torch.uint8)), "packed target changed"
                finally:
                    plan.close()
    finally:
        if own_group:
            dist.destroy_process_group()


def _check_packed_head_dispatch(group, device, choose, route):
    import torch.distributed as dist
    from cudnn.ops import prepare_kda_cp

    size = dist.get_world_size(group)
    slab = 1024 * size  # Four padded piece rows per rank fit the wire budget.
    bounds = [0, *(t for edge in range(slab, size * slab, slab) for t in (edge - 32, edge + 16)), size * slab]
    cuts = tuple(r * slab + slab // 2 for r in range(size))
    # Exercise each prepared alternative independently of tuning.
    choose.setattr("cudnn.linear_attention._kimi_cp_schedule.packed_schedule", lambda *_: (route, cuts if route == "pieces" else ()))
    with closing(prepare_kda_cp(torch.tensor(bounds), group)) as plan:
        with _collective_checks(group):
            assert plan.compact_pieces is None
            assert plan.boundary_for_heads(32) is plan.doc_boundary
            assert plan.boundary_for_heads(64) is not plan.doc_boundary
            assert plan.strategy_for_heads(64) == ("pieces" if route == "pieces" else "doc_boundary")
        _check_head_replay(group, device, slab, plan, {32: plan, 64: plan})


def _check_head_replay(group, device, slab, plan, references):
    from cudnn.ops import kda_cp_forward, kda_cp_backward

    frames = []
    for heads, reference in references.items():
        q, k = (torch.nn.functional.normalize(torch.randn(slab, heads, 128, device=device), dim=-1).bfloat16() for _ in range(2))
        v, dy = torch.randn_like(q), torch.randn_like(q)
        g, beta = -torch.rand_like(q, dtype=torch.float32), torch.rand(slab, heads, device=device)
        args = (q, k, v, g, beta)
        ref, first = kda_cp_forward(*args, safe_gate=False, plan=reference)
        ref = ref.clone()
        grads = tuple(x.clone() for x in kda_cp_backward(dy, first))
        out, second = kda_cp_forward(*args, safe_gate=False, plan=plan)
        with _collective_checks(group):
            assert torch.equal(out.contiguous().view(torch.uint8), ref.contiguous().view(torch.uint8))
        frames.append((dy, second, grads))

    consumer = torch.cuda.Stream()
    consumer.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(consumer):
        for dy, saved, expected in reversed(frames):
            got = kda_cp_backward(dy, saved)
            with _collective_checks(group):
                assert all(torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)) for a, b in zip(got, expected, strict=True))
    consumer.synchronize()


@pytest.mark.L0
def test_auto_distributed_replay(monkeypatch):
    """Run under torchrun on four or eight SM100 ranks."""
    import os

    import torch.distributed as dist
    from cudnn.linear_attention.kimi_cp import _prepare_kda_cp
    from cudnn.ops import prepare_kda_cp, kda_cp_forward, kda_cp_backward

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
        _require_cp_frost(q, k, v, g, beta)
        with monkeypatch.context() as choose:
            _check_default_head_dispatch(dist.group.WORLD, device, choose)
        with monkeypatch.context() as choose:
            for route in ("pieces", "isolated"):
                _check_packed_head_dispatch(dist.group.WORLD, device, choose, route)
        # The interior ranks send and receive gradients for different documents.
        adjacent = [0, *(t for edge in range(64, 64 * size, 64) for t in (edge - 16, edge + 16)), 64 * size]
        isolated = [0, 48, 80, *range(128, 64 * size + 1, 64)]
        balanced = [0, *(2048 * i - 1024 for i in range(1, 6 * size)), 12288 * size]
        for bounds, explicit in (
            (isolated, {"strategy": "doc_boundary"}),
            ([0, 16, 72, *range(128, 64 * size + 1, 64)], {"strategy": "doc_boundary"}),
            (adjacent, {"strategy": "doc_boundary"}),
            ([0, *(2048 * i - 128 for i in range(1, 4 * size)), 8192 * size], {"strategy": "doc_boundary", "boundary_split": 0.5}),
            (balanced, {"strategy": "doc_boundary", "boundary_split": 0.25}),
            (balanced, {"strategy": "doc_boundary", "boundary_split": 0.5}),
            ([0, 64 * size], {"pieces_per_rank": 2}),
        ):
            xs = (q, k, v, g, beta, dy)
            repeats = bounds[-1] // (size * len(q))
            if repeats > 1:
                xs = tuple(x.repeat(repeats, *(1 for _ in x.shape[1:])) for x in xs)
            cu = torch.tensor(bounds)
            group = dist.group.WORLD

            def execute(plan):
                o, frame = kda_cp_forward(*xs[:5], safe_gate=False, plan=plan)
                outputs = (o, *kda_cp_backward(xs[5], frame))
                plan.close()
                return outputs

            fixed = _prepare_kda_cp(cu, group, **explicit)
            if bounds == adjacent:
                # Compare separate and batched transport on identical document runs.
                fixed.doc_boundary.batched = False
            expected = execute(fixed)
            with monkeypatch.context() as choose:
                route = explicit.get("strategy", "pieces")
                fraction = explicit.get("boundary_split")
                choose.setattr("cudnn.linear_attention.kimi_cp._select_strategy", lambda *_: route)
                choose.setattr("cudnn.linear_attention.kimi_cp._auto_boundary_split", lambda *_: fraction)
                prepared = prepare_kda_cp(cu, group)
                selected = prepared.strategy == route and (prepared.doc_boundary is None or prepared.doc_boundary.fraction == fraction)
                replay = execute(prepared)

            actual = execute(prepare_kda_cp(cu, group))
            reference = execute(_prepare_kda_cp(cu, group, strategy="baseline"))
            identical = all(torch.isfinite(x).all() and torch.equal(x.view(torch.uint8), y.view(torch.uint8)) for x, y in zip(expected, replay, strict=True))
            accurate = all(
                torch.isfinite(x).all() and torch.isfinite(ref).all() and (x.float() - ref.float()).norm() <= limit * ref.float().norm().clamp_min(1e-12)
                for outputs in (expected, actual)
                for x, ref, limit in zip(outputs, reference, [0.02] + [0.05] * 5, strict=True)
            )
            passed = torch.tensor(int(selected and identical and accurate), device=device)
            dist.all_reduce(passed, op=dist.ReduceOp.MIN)
            assert passed.item(), "nonfinite or unequal output on a CP rank"
        # A halfword-offset beta view and an odd document cut exercise both
        # the input pointer and the per-fragment dbeta destination.
        cu = torch.tensor([0, 19, 75, *range(128, 64 * size + 1, 64)])
        plan = _prepare_kda_cp(cu, dist.group.WORLD, strategy="doc_boundary")
        for dtype in (torch.bfloat16, torch.float16):
            for heads in (1, 2):
                half_beta = torch.empty(64 * heads + 1, device=device, dtype=dtype)[1:].view(64, heads).copy_(beta[:, :heads])
                operands = [x[:, :heads].to(dtype) for x in (q, k, v)] + [g[:, :heads]]
                upstream = dy[:, :heads].to(dtype)
                expected_out, ref = kda_cp_forward(*operands, half_beta.float(), safe_gate=False, plan=plan)
                expected = (expected_out, *kda_cp_backward(upstream, ref))
                if heads == 1 and dist.get_rank(group) == 1:
                    operands[0] = torch.empty_strided((64, 1, 128), (128, 129, 1), device=device, dtype=dtype).copy_(operands[0])
                out, frame = kda_cp_forward(*operands, half_beta, safe_gate=False, plan=plan)
                actual = (out, *kda_cp_backward(upstream, frame))
                with _collective_checks(group):
                    if heads == 1 and dist.get_rank(group) == 1:
                        assert frame.inputs[0].data_ptr() != operands[0].data_ptr()
                    assert actual[-1].dtype == dtype, "dbeta dtype"
                    assert frame.inputs[-1].data_ptr() % 4 == frame.inputs[-1][19:].data_ptr() % 4 == 0, "beta alignment"
                    for name, x, ref in zip(("output", "dq", "dk", "dv", "dg", "dbeta"), actual, expected, strict=True):
                        torch.testing.assert_close(x, ref.to(x.dtype), rtol=0.01, atol=1e-5, msg=lambda detail: f"{name}, {dtype}, H={heads}: {detail}")
        plan.close()
        # Split only interior ranks. Different forward invocations retain their own
        # piece seeds/checkpoints for reverse-order backward on another stream.
        bounds = torch.tensor([0, 33, 64 * size - 7, 64 * size])
        reference = None
        for count in (1, 2):
            plan = _prepare_kda_cp(bounds, dist.group.WORLD, strategy="doc_boundary", pieces_per_rank=count)
            isolated_frames = []
            for values, upstream in ((v, dy), (-v, -dy)):
                out, saved = kda_cp_forward(q, k, values, g, beta, safe_gate=False, plan=plan)
                isolated_frames.append(out.clone())
                isolated_frames.extend(grad.clone() for grad in kda_cp_backward(upstream, saved))
            first, saved_first = kda_cp_forward(q, k, v, g, beta, safe_gate=False, plan=plan)
            second, saved_second = kda_cp_forward(q, k, -v, g, beta, safe_gate=False, plan=plan)
            consumer = torch.cuda.Stream()
            consumer.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(consumer):
                grad_second = kda_cp_backward(-dy, saved_second)
                grad_first = kda_cp_backward(dy, saved_first)
            torch.cuda.current_stream().wait_stream(consumer)
            values = (first, *grad_first, second, *grad_second)
            same = all(torch.equal(x.view(torch.uint8), ref.view(torch.uint8)) for x, ref in zip(values, isolated_frames, strict=True))
            ok = torch.tensor(int(same), dtype=torch.int32, device=device)
            dist.all_reduce(ok, op=dist.ReduceOp.MIN)
            assert ok.item(), "an outstanding frame changed relative to isolated execution"
            if reference is None:
                reference = values
                wire = plan.sent_bytes, plan.received_bytes
            else:
                errors = torch.stack([(x.float() - y.float()).norm() / y.float().norm().clamp_min(1e-12) for x, y in zip(values, reference, strict=True)])
                dist.all_reduce(errors, op=dist.ReduceOp.MAX)
                assert (errors <= errors.new_tensor(([0.02] + [0.05] * 5) * 2)).all(), errors.tolist()
                with _collective_checks(group):
                    assert (plan.sent_bytes, plan.received_bytes) == wire
            plan.close()
        # Place a complete document on both sides of the split. Exercise grouped KV
        # with an initial state on the first row and a terminal gradient on the last.
        bounds = sorted([*adjacent, *(r * 64 + 32 for r in range(size))])
        data = (q, k[:, :1].contiguous(), v[:, :1].contiguous(), g, beta)
        reference = None
        for split in (None, 0.5):
            plan = _prepare_kda_cp(torch.tensor(bounds), dist.group.WORLD, strategy="doc_boundary", boundary_split=split)
            out, frame = kda_cp_forward(*data, safe_gate=False, plan=plan)
            values = (out, *kda_cp_backward(dy, frame))
            plan.close()
            if reference is None:
                reference = values
            else:
                errors = torch.stack([(v.float() - t.float()).norm() / t.float().norm().clamp_min(1e-12) for v, t in zip(values, reference, strict=True)])
                dist.all_reduce(errors, op=dist.ReduceOp.MAX)
                assert (errors <= errors.new_tensor([0.02] + [0.05] * 5)).all(), errors.tolist()
        # Move and duplicate one identical 16-token document, changing all its neighbors.
        for options in ({"strategy": "baseline"}, {"pieces_per_rank": 2}, {"strategy": "doc_boundary"}):
            reference = None
            for order in ((0,), (1, 0, 2, 0), (0, 3, 0, 1)):
                data = tuple(torch.cat([x[j * 16 : (j + 1) * 16] for j in order]) for x in (q, k, v, g, beta, dy))
                bounds = torch.arange(0, size * len(data[0]) + 1, 16)
                plan = _prepare_kda_cp(bounds, dist.group.WORLD, **options)
                passed = torch.ones((), dtype=torch.int32, device=device)
                for _ in range(2):
                    out, frame = kda_cp_forward(*data[:5], safe_gate=False, plan=plan)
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
        # Exercise CrossingPieceExchange (slab >= 4096 with mixed local + multi-rank crossing docs,
        # multi-piece local reduction/expansion at H=32, ranks with zero and two crossing fragments, and
        # transition release on non-crossing ranks): verify accuracy against baseline and
        # reverse-order backward on a separate stream.
        from cudnn.linear_attention._kimi_cp_pieces import CrossingPieceExchange

        c_slab, c_heads = 4096, 32
        if size == 8:
            c_bounds = torch.tensor([0, 4096, 8192, 15360, 20480, 30720, 31744, 32768], dtype=torch.int64)
            c_expected_fragments = [0, 0, 1, 2, 1, 1, 1, 1]
        else:
            c_bounds = torch.tensor([0, 4096, 11264, 16384], dtype=torch.int64)
            c_expected_fragments = [0, 1, 2, 1]
        torch.manual_seed(1811 + dist.get_rank())
        c_q, c_k = (torch.nn.functional.normalize(torch.randn(c_slab, c_heads, 128, device=device), dim=-1).bfloat16() for _ in range(2))
        c_v, c_dy = torch.randn_like(c_q), torch.randn_like(c_q)
        c_g, c_beta = -torch.rand_like(c_q, dtype=torch.float32), torch.rand(c_slab, c_heads, device=device)
        c_xs = (c_q, c_k, c_v, c_g, c_beta, c_dy)
        c_plan = prepare_kda_cp(c_bounds, dist.group.WORLD)
        c_ref_plan = _prepare_kda_cp(c_bounds, dist.group.WORLD, strategy="baseline")
        try:
            with _collective_checks(group):
                assert c_plan.strategy == "pieces" and isinstance(c_plan.compact_pieces, CrossingPieceExchange)
                c_scan, c_crossing_runs, c_frag_pieces, _ = c_plan.compact_pieces._schedule_for_heads(c_heads)
                assert len(c_frag_pieces) == c_expected_fragments[dist.get_rank()]
                assert c_scan.capacity == 1
            # Exercise both routes on one plan even on the smaller CP4/CP8 test groups.
            with monkeypatch.context() as choose:
                choose.setattr("cudnn.linear_attention.kimi_cp._prefer_short_chain", lambda *_: True)
                mixed = prepare_kda_cp(c_bounds, group)
            with closing(mixed), closing(_prepare_kda_cp(c_bounds, group, strategy="doc_boundary")) as neighbor:
                with _collective_checks(group):
                    assert mixed.strategy_for_heads(32) == "pieces"
                    assert mixed.strategy_for_heads(64) == "doc_boundary"
                _check_head_replay(group, device, c_slab, mixed, {32: c_plan, 64: neighbor})
            # Reuse one plan across equal and uneven head splits. Run the
            # backward passes in reverse order on a separate stream.
            with closing(prepare_kda_cp(c_bounds, group, head_exchange=True)) as sharded:
                with _collective_checks(group):
                    assert sharded.strategy_for_heads(c_heads) == "head_exchange"
                uneven = 3 * size // 2
                _check_head_replay(group, device, c_slab, sharded, {size: c_plan, uneven: c_plan, c_heads: c_plan})
                with _collective_checks(group):
                    row_bytes = (size + c_heads) * 128 * 128 * 4
                    even_bytes = 5 * (row_bytes // size) * (size - 1)
                    owned = 1 + dist.get_rank(group) % 2
                    sent = 3 * (uneven - owned) + 2 * owned * (size - 1)
                    received = 3 * owned * (size - 1) + 2 * (uneven - owned)
                    assert sharded.sent_bytes == even_bytes + sent * 128 * 128 * 4
                    assert sharded.received_bytes == even_bytes + received * 128 * 128 * 4
            c_max_pieces = torch.tensor(max(c_frag_pieces, default=0), dtype=torch.int32, device=device)
            dist.all_reduce(c_max_pieces, op=dist.ReduceOp.MAX)
            assert c_max_pieces.item() > 1, "CrossingPieceExchange test did not enter multi-piece fold/expansion"
            c_ref_out, c_ref_saved = kda_cp_forward(*c_xs[:5], safe_gate=False, plan=c_ref_plan)
            c_ref = (c_ref_out, *kda_cp_backward(c_xs[5], c_ref_saved))
            c_isolated = []
            sent, received = c_plan.sent_bytes, c_plan.received_bytes
            for c_v_in, c_dy_in in ((c_xs[2], c_xs[5]), (-c_xs[2], -c_xs[5])):
                c_out, c_saved = kda_cp_forward(c_xs[0], c_xs[1], c_v_in, c_xs[3], c_xs[4], safe_gate=False, plan=c_plan)
                with _collective_checks(group):
                    assert (c_saved.piece_transitions is None) == (not c_crossing_runs)
                    if c_crossing_runs:
                        active = sum(count > 0 for count in c_expected_fragments)
                        assert c_saved.piece_transitions.untyped_storage().nbytes() == active * c_heads * 128 * 128 * 4
                c_isolated.append(c_out.clone())
                c_isolated.extend(grad.clone() for grad in kda_cp_backward(c_dy_in, c_saved))
            # Two forward matrices and one backward matrix per peer, even at a document junction.
            expected_bytes = 2 * 3 * (size - 1) * c_heads * 128 * 128 * 4
            with _collective_checks(group):
                assert c_plan.sent_bytes - sent == c_plan.received_bytes - received == expected_bytes
            c_first, c_saved_first = kda_cp_forward(*c_xs[:5], safe_gate=False, plan=c_plan)
            c_second, c_saved_second = kda_cp_forward(c_xs[0], c_xs[1], -c_xs[2], c_xs[3], c_xs[4], safe_gate=False, plan=c_plan)
            with _collective_checks(group):
                assert (c_saved_first.piece_transitions is None) == (not c_crossing_runs)
                assert (c_saved_second.piece_transitions is None) == (not c_crossing_runs)
            c_consumer = torch.cuda.Stream()
            c_consumer.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(c_consumer):
                c_grad_second = kda_cp_backward(-c_xs[5], c_saved_second)
                c_grad_first = kda_cp_backward(c_xs[5], c_saved_first)
            torch.cuda.current_stream().wait_stream(c_consumer)
            c_values = (c_first, *c_grad_first, c_second, *c_grad_second)
            c_same = all(torch.equal(a.view(torch.uint8), b.view(torch.uint8)) for a, b in zip(c_values, c_isolated, strict=True))
            c_ok = torch.tensor(int(c_same), dtype=torch.int32, device=device)
            dist.all_reduce(c_ok, op=dist.ReduceOp.MIN)
            assert c_ok.item(), "CrossingPieceExchange reverse-order backward changed relative to isolated execution"
            c_actual = (c_first, *c_grad_first)
            c_errs = torch.stack([(a.float() - r.float()).norm() / r.float().norm().clamp_min(1e-12) for a, r in zip(c_actual, c_ref, strict=True)])
            dist.all_reduce(c_errs, op=dist.ReduceOp.MAX)
            assert (c_errs <= c_errs.new_tensor([0.02] + [0.05] * 5)).all(), c_errs.tolist()
        finally:
            c_plan.close()
            c_ref_plan.close()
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


@pytest.mark.L0
@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), 0.0, -1.0])
def test_calibration_rejects_invalid_rank_samples(invalid):
    import runpy
    from pathlib import Path

    benchmark = Path(__file__).resolve().parents[3] / "benchmark" / "linear_attention" / "benchmark_kimi_cp_boundary.py"
    evaluate = runpy.run_path(str(benchmark))["evaluate_routes"]
    ranks = [[dict(mode="route", repeat=i, ms=[1.0, 1.0], peak_GiB=1.0) for i in range(3)] for _ in range(2)]
    assert evaluate(ranks, {"route": {}})["within_3pct"]
    # A later rank's invalid sample can disappear when taking the per-step maximum.
    ranks[1][-1]["ms"][0] = invalid
    with pytest.raises(ValueError, match="rank 1.*route.*round 2.*step 0"):
        evaluate(ranks, {"route": {}})


@pytest.mark.L0
@pytest.mark.cpu_only_test
def test_head_exchange_benchmark_cp16(tmp_path, monkeypatch, capsys):
    import runpy
    import sys
    from pathlib import Path

    benchmark = Path(__file__).resolve().parents[3] / "benchmark" / "linear_attention" / "benchmark_kimi_cp_boundary.py"
    monkeypatch.setenv("WORLD_SIZE", "16")
    monkeypatch.setenv("LOCAL_RANK", "0")
    output = str(tmp_path / "result.json")
    monkeypatch.setattr(
        sys, "argv", [str(benchmark), "--compare-head-exchange", "--case", "five", "--gate", "safe-learned", "--use-qk-l2norm", "--output", output]
    )

    def device_setup(rank):
        assert rank == 0
        raise RuntimeError("reached CUDA setup")

    monkeypatch.setattr(torch.cuda, "set_device", device_setup)
    with pytest.raises(RuntimeError, match="reached CUDA setup"):
        runpy.run_path(str(benchmark), run_name="__main__")

    sys.argv.extend(["--heads", "15"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(benchmark), run_name="__main__")
    assert exc.value.code == 2
    assert "at least one output head per rank" in capsys.readouterr().err


@pytest.mark.L0
@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "options, error",
    [('{"gate":"safe-learned"}', "check learned gate parameter gradients"), ('{"use_qk_l2norm":true}', "pre-normalized Q/K")],
)
def test_recipe_rejects_unsupported_inputs_before_device_setup(tmp_path, monkeypatch, capsys, options, error):
    import runpy
    import sys
    from pathlib import Path

    bench = Path(__file__).resolve().parents[3] / "benchmark" / "linear_attention"
    recipe = tmp_path / "recipe.json"
    recipe.write_text(options)
    monkeypatch.syspath_prepend(str(bench))
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(torch.cuda, "set_device", lambda *_: pytest.fail("unsupported recipe reached CUDA setup"))
    monkeypatch.setattr(sys, "argv", ["check_kimi_cp_boundary.py", "--recipe", str(recipe), "--output", str(tmp_path / "check.json")])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(bench / "check_kimi_cp_boundary.py"), run_name="__main__")
    assert exc.value.code == 2
    assert error in capsys.readouterr().err


@pytest.mark.L0
@pytest.mark.parametrize("flag", ["--recipe", "--report"])
def test_native_safe_gate_report_reaches_device_setup(tmp_path, monkeypatch, flag):
    import runpy
    import sys
    from pathlib import Path

    bench = Path(__file__).resolve().parents[3] / "benchmark" / "linear_attention"
    report = tmp_path / "safe.json"
    report.write_text('{"cp_size":8,"gate":"safe","case":"packed","heads":96,"offsets":[0,65,512],"tuning":{"options":{}}}')
    monkeypatch.syspath_prepend(str(bench))
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(sys, "argv", ["check_kimi_cp_boundary.py", flag, str(report), "--output", str(tmp_path / "check.json")])

    def device_setup(rank):
        assert rank == 0
        raise RuntimeError("reached CUDA setup")

    monkeypatch.setattr(torch.cuda, "set_device", device_setup)
    with pytest.raises(RuntimeError, match="reached CUDA setup"):
        runpy.run_path(str(bench / "check_kimi_cp_boundary.py"), run_name="__main__")


@pytest.mark.L0
def test_calibration_includes_adaptive_interiors():
    import runpy
    from pathlib import Path

    benchmark = Path(__file__).resolve().parents[3] / "benchmark" / "linear_attention" / "benchmark_kimi_cp_boundary.py"
    tuning = runpy.run_path(str(benchmark))["tuning_options"]
    for size in (4, 8):
        assert tuning([0, 2048 * size], size)["boundary_middle"] == {"strategy": "doc_boundary", "pieces_per_rank": None}
        assert "boundary_middle" not in tuning([0, 1024 * size], size)
        assert "boundary_middle" not in tuning(list(range(0, 2048 * size + 1, 2048)), size)


@pytest.mark.L0
def test_short_slab_keeps_available_piece_cut():
    from cudnn.linear_attention._kimi_cp_pieces import PieceExchange

    for rank in range(2):
        plan = PieceExchange([0, 34], 2, rank, 2, torch.device("cpu"))
        assert plan.cu.tolist() == [0, 16, 17]


@pytest.mark.L0
def test_kda_upstream_alignment():
    from cudnn.linear_attention.kimi_cp import _aligned_thd

    dense = torch.arange(64 * 2 * 128, dtype=torch.float32).reshape(64, 2, 128).bfloat16()
    padded = torch.empty(64, 2, 136, dtype=dense.dtype)[..., :128]
    assert _aligned_thd(dense) is dense and _aligned_thd(padded) is padded
    negative = torch._neg_view(-dense)
    assert negative.is_neg() and negative.data_ptr() % 16 == 0
    resolved = _aligned_thd(negative)
    assert not resolved.is_neg() and torch.equal(resolved, dense)
    for x in (torch.empty(64, 2, 129, dtype=dense.dtype)[..., :128], torch.empty(dense.numel() + 1, dtype=dense.dtype)[1:].view_as(dense)):
        x.copy_(dense)
        out = _aligned_thd(x)
        assert out.data_ptr() != x.data_ptr() and out.data_ptr() % 16 == 0 and out.is_contiguous()
        assert torch.equal(out, dense)
    for shape, strides in (((64, 1, 128), (128, 129, 1)), ((1, 2, 128), (257, 128, 1))):
        expected = dense[: shape[0], : shape[1]].contiguous()
        x = torch.empty_strided(shape, strides, dtype=dense.dtype).copy_(expected)
        assert x.is_contiguous() and _aligned_thd(expected) is expected
        out = _aligned_thd(x)
        assert out.data_ptr() != x.data_ptr() and all(s * out.element_size() % 16 == 0 for s in out.stride()[:-1])
        assert torch.equal(out, expected)


def _cp_impulse(bounds, doc, rank, n, heads, device, dtype):
    pos = torch.arange(rank * n, (rank + 1) * n, device=device)
    first, last = bounds[doc], bounds[doc + 1] - 1
    q, k, v = (torch.zeros((n, heads, 128), device=device, dtype=dtype) for _ in range(3))
    g, beta = torch.zeros_like(q, dtype=torch.float32), torch.full((n, heads), 0.5, device=device)
    q[pos == last, :, 0] = 1
    k[pos == first, :, 0] = v[pos == first, :, 0] = 1
    dy = q.clone()
    # The first token injects S[0,0] = 1/2; the last reads that entry at scale one.
    # Each intervening log gate differentiates the same exactly representable state.
    dg, dbeta = torch.zeros_like(g), torch.zeros_like(beta)
    dg[(pos > first) & (pos <= last), :, 0] = 0.5
    dbeta[pos == first] = 1
    golden = (q * 0.5, q * 0.5, k * 0.5, v * 0.5, dg, dbeta)
    return (q, k, v, g, beta), dy, golden


@pytest.mark.L0
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_cp_exact_impulse_golden(dtype):
    """Carry an exactly representable scalar state between two active tokens on different ranks."""
    import os
    from contextlib import nullcontext

    import torch.distributed as dist
    from cudnn.linear_attention._kimi_cp_pieces import CrossingPieceExchange
    from cudnn.linear_attention.kimi_cp import _prepare_kda_cp
    from cudnn.ops import kda_cp_backward, kda_cp_forward, prepare_kda_cp

    size = int(os.environ.get("WORLD_SIZE", "1"))
    if size not in (4, 8) or "LOCAL_RANK" not in os.environ or not torch.cuda.is_available() or not dist.is_nccl_available():
        pytest.skip("requires four or eight NCCL ranks")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    own_group = not dist.is_initialized()
    if own_group:
        store, rank, size = next(dist.rendezvous("env://"))
        dist.init_process_group("nccl", store=dist.PrefixStore(f"test_cp_exact_impulse_golden/{dtype}", store), rank=rank, world_size=size, device_id=device)
    try:
        n, rank = 64, dist.get_rank()
        full, pair = [0, n * size], [0, n - 16, n + 16, *range(2 * n, size * n + 1, n)]
        # Rank 2 sends the left document's gradient and the right document's state.
        # A local document separates its two crossing runs. Rank 0 only sends padding.
        junction = [0, n, 2 * n + 16, 3 * n - 16, n * size]
        fragmented = [*range(n), *range(n + 1, size * n + 1)]
        for bounds, doc, options in (
            (pair, 1, {}),
            (junction, 1, {}),
            (junction, 3, {}),
            (junction, 1, {"head_exchange": True}),
            (junction, 3, {"head_exchange": True}),
            (full, 0, {"strategy": "baseline"}),
            (full, 0, {"pieces_per_rank": 2}),
            (pair, 1, {"pieces_per_rank": 2}),
            (pair, 1, {"strategy": "doc_boundary"}),
            (fragmented, n - 1, {"strategy": "doc_boundary"}),
            (fragmented, n - 1, {"pieces_per_rank": 2}),
            (fragmented, n - 1, {"strategy": "baseline"}),
            (full, 0, {"strategy": "doc_boundary", "pieces_per_rank": 2}),
        ):
            heads = size if options.get("head_exchange") else 2
            (q, k, v, g, beta), dy, golden = _cp_impulse(bounds, doc, rank, n, heads, device, dtype)
            if not options or options.get("strategy") == "baseline":
                _require_cp_frost(q, k, v, g, beta)
            plan = _prepare_kda_cp(torch.tensor(bounds), dist.group.WORLD, **options) if options else prepare_kda_cp(torch.tensor(bounds), dist.group.WORLD)
            from cudnn.linear_attention.ops import kda

            caches = (kda.fprop_cache, kda.bprop_cache, kda.summary_cache)
            previous_keys = tuple(set(cache) for cache in caches)
            replay = None
            ok = torch.ones((), device=device, dtype=torch.int32)
            if bounds is junction:
                ok &= isinstance(plan.compact_pieces, CrossingPieceExchange)
            if options.get("head_exchange"):
                ok &= plan.strategy_for_heads(heads) == "head_exchange"
            for repeat in range(2):
                upstream = dy
                if repeat and rank == 0:
                    upstream = dy.new_empty(dy.numel() + 1)[1:].view_as(dy).copy_(dy)
                elif repeat:
                    upstream = dy.new_empty((n, heads, 129))[..., :128].copy_(dy)
                alternate = (device.index + 1) % torch.cuda.device_count()
                with torch.cuda.device(alternate) if rank == 0 else nullcontext():
                    if repeat:
                        q_view = q.new_empty(q.numel() + 1)[1:].view_as(q).copy_(q)
                    else:
                        q_view = q.new_empty((n, heads, 136))[..., :128].copy_(q)
                    out, saved = kda_cp_forward(q_view, k, v, g, beta, safe_gate=False, plan=plan, scale=1.0)
                    # Check the public wrapper before backward releases any caller references.
                    retained = saved.inputs[0].untyped_storage().data_ptr() == q_view.untyped_storage().data_ptr()
                    ok &= retained == (not repeat)
                    values = (out, *kda_cp_backward(upstream, saved))
                    if bounds is fragmented:
                        if plan.doc_boundary is not None:
                            for run in plan.doc_boundary.local_runs:
                                ok &= run.single_chunk and saved.frames[run.tokens.start][1] is None
                        else:
                            for i, block in enumerate((plan.compact_pieces or plan.rank_blocks).blocks):
                                if block.single_chunk:
                                    ok &= saved.frames[i][1] is None
                    if rank == 0:
                        ok &= torch.cuda.current_device() == alternate
                for actual, expected in zip(values, golden, strict=True):
                    ok &= (actual == expected).all()
                if replay is None:
                    replay = tuple(x.clone() for x in values)
                else:
                    for actual, expected in zip(values, replay, strict=True):
                        ok &= (actual.view(torch.uint8) == expected.view(torch.uint8)).all()
            consumer = torch.cuda.Stream(device=device)
            upstream = torch.zeros_like(out[:, :1])
            consumer.wait_stream(torch.cuda.current_stream(device))
            # Keep the update pending until the consumer queues its broadcast copy.
            # The fresh forward records its ready event after the producer's write.
            torch.cuda._sleep(50_000_000)
            upstream.copy_(out[:, :1])
            _, saved = kda_cp_forward(q, k, v, g, beta, safe_gate=False, plan=plan, scale=1.0)
            with torch.cuda.stream(consumer):
                grads = kda_cp_backward(upstream.expand_as(out), saved)
                producer_check = tuple(grad.clone() for grad in grads)
                finished = torch.cuda.current_stream(device).record_event()
            torch.cuda.current_stream(device).wait_event(finished)
            for grad, expected in zip(producer_check, golden[1:], strict=True):
                grad.record_stream(torch.cuda.current_stream(device))
                ok &= (grad == expected * 0.5).all()
            ok &= bool(plan.graphs)
            plan.close()
            ok &= not plan.graphs and all(set(cache) == keys for cache, keys in zip(caches, previous_keys, strict=True))
            dist.all_reduce(ok, op=dist.ReduceOp.MIN)
            assert ok.item(), (bounds, doc, options)
    finally:
        if own_group:
            dist.destroy_process_group()


@pytest.mark.L0
def test_collective_prepare_failure():
    import os
    from contextlib import ExitStack, nullcontext
    from unittest.mock import patch

    import torch.distributed as dist
    from cudnn.ops import prepare_kda_cp

    size = int(os.environ.get("WORLD_SIZE", "1"))
    if size not in (4, 8) or "LOCAL_RANK" not in os.environ or not torch.cuda.is_available() or not dist.is_nccl_available():
        pytest.skip("requires four or eight NCCL ranks")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    own_group = not dist.is_initialized()
    if own_group:
        store, rank, size = next(dist.rendezvous("env://"))
        dist.init_process_group("nccl", store=dist.PrefixStore("test_collective_prepare_failure", store), rank=rank, world_size=size, device_id=device)
    try:
        _require_cp_runtime(device)
        failing = dist.get_rank() == 1
        bounds = torch.tensor([0, 64 * size])
        group = dist.group.WORLD

        @contextmanager
        def expect_prepare_error(kind, message):
            # A wrong type, a missing error or a bad message must fail all
            # participants before anyone can enter the next preparation vote.
            with _collective_checks(group), pytest.raises(kind, match=message):
                yield

        with expect_prepare_error(ValueError if failing else RuntimeError, "CPU integer" if failing else "another rank"):
            prepare_kda_cp(bounds.to(device) if failing else bounds, group)
        with expect_prepare_error(ValueError if failing else RuntimeError, "strictly increasing" if failing else "another rank"):
            prepare_kda_cp(torch.tensor([0, 0]) if failing else bounds, group)
        with expect_prepare_error(ValueError, "identical"):
            prepare_kda_cp(bounds, group, head_exchange=failing)
        # Both layouts are locally valid, have the same length and token count,
        # and select the same route, but disagree about the first document.
        with expect_prepare_error(ValueError, "identical"):
            prepare_kda_cp(torch.tensor([0, 16 + int(failing), 64 * size]), group)
        with ExitStack() as stack:
            if failing:
                stack.enter_context(patch("cudnn.frost.buffers.current_sm", return_value=107))
                stack.enter_context(patch("cudnn.frost.buffers._cutedsl_has_sm107", return_value=False))
            with expect_prepare_error(NotImplementedError if failing else RuntimeError, "sm_107a" if failing else "another rank"):
                prepare_kda_cp(bounds, group)
        with ExitStack() as stack:
            if failing:
                stack.enter_context(patch("cudnn.frost.buffers.current_sm", return_value=107))
                stack.enter_context(patch("cudnn.frost.buffers._cutedsl_has_sm107", return_value=True))
                stack.enter_context(patch("cudnn.frost.buffers.cutedsl_compiler_version", return_value=(12, 9)))
            with expect_prepare_error(NotImplementedError if failing else RuntimeError, "CUDA 13.4" if failing else "another rank"):
                prepare_kda_cp(bounds, group)
        for target in ("kimi_cp.Layout.from_bounds", "_kimi_cp_boundary.BoundaryExchange"):
            inject = patch("cudnn.linear_attention." + target, side_effect=torch.OutOfMemoryError("injected setup failure"))
            with inject if failing else nullcontext():
                with expect_prepare_error(torch.OutOfMemoryError if failing else RuntimeError, "injected setup failure" if failing else "another rank"):
                    prepare_kda_cp(torch.arange(size + 1) * 64, group)
    finally:
        if own_group:
            dist.destroy_process_group()


@pytest.mark.L0
def test_fragmented_checkpoint_batches():
    from cudnn.linear_attention.kimi_cp import _local_batches

    bounds = [*range(131073), 139264]
    batches = list(_local_batches(bounds))
    rebuilt = [start for local, _ in batches for start in local[:-1]] + [batches[-1][0][-1]]
    assert rebuilt == bounds
    assert all(len(local) <= 257 for local, _ in batches)
    assert all(short == (max(b - a for a, b in zip(local, local[1:])) <= 16) for local, short in batches)
    checkpoint_rows = sum((local[-1] - local[0]) // 16 + len(local) - 1 for local, short in batches if not short)
    assert checkpoint_rows == 513


@pytest.mark.L0
def test_exact_chunk_checkpoint_batches():
    from cudnn.linear_attention.kimi_cp import _local_batches

    batches = list(_local_batches(range(0, 262145, 16)))
    assert len(batches) == 64
    assert all(short and len(batch) == 257 for batch, short in batches)

    mixed = [x for start in range(0, 73728, 18) for x in (start, start + 1)] + [73728]
    batches = list(_local_batches(mixed))
    assert len(batches) == 32
    assert all(not short and len(batch) == 257 for batch, short in batches)

    from itertools import accumulate

    sparse_long = [0, *accumulate(([1] * 255 + [17]) * 400)]
    batches = list(_local_batches(sparse_long))
    assert len(batches) == 800
    rows = sum((batch[-1] - batch[0]) // 16 + len(batch) - 1 for batch, short in batches if not short)
    assert rows == 800


@pytest.mark.L0
@pytest.mark.parametrize("weight", [8, 15])
def test_short_boundary_schedule(weight):
    from cudnn.linear_attention._kimi_cp_pieces import PieceExchange
    from cudnn.linear_attention._kimi_cp_schedule import packed_schedule
    from cudnn.linear_attention.kimi_cp import _auto_boundary_split

    size, slab = 4, 131072
    bounds = {0, size * slab}
    for rank in range(size):
        lo, hi = rank * slab + 127, (rank + 1) * slab - 63
        bounds.update((lo, lo + (hi - lo) * weight // 16, hi))
    bounds = sorted(bounds)
    route, cuts = packed_schedule(bounds, size, _auto_boundary_split(bounds, size))
    assert route in (None, "isolated", "pieces")
    if route == "pieces":
        assert all((cut - max(x for x in bounds if x < cut)) % 16 == 0 for cut in cuts)
        for rank in range(size):
            layout = Layout.from_bounds(bounds, size, rank)
            ex = PieceExchange(bounds, size, rank, 1, torch.device("cpu"), extra_cuts=cuts)
            local_cuts = [cut - rank * slab for cut in cuts if rank * slab < cut < (rank + 1) * slab]
            assert ex.compact is None
            assert ex.cu.tolist() == sorted([*layout.offsets, *local_cuts])
    else:
        assert not cuts


@pytest.mark.L0
@pytest.mark.parametrize("left,right,expected", [(64, 512, None), (512, 64, None), (512, 512, "isolated")])
def test_short_boundary_near_tie(monkeypatch, left, right, expected):
    from cudnn.linear_attention import _kimi_cp_schedule as schedule

    # Hold the cost gap at 0.8%. Only the balance of the crossed edge varies.
    costs = iter((100.0, 100.8))
    monkeypatch.setattr(schedule, "_neighbor_cost", lambda groups: next(costs))
    slab = 8192
    bounds = [0, slab - left, slab + right, 2 * slab]
    assert schedule.packed_schedule(bounds, 2, 0.25) == (expected, ())


@pytest.mark.L0
def test_short_boundary_planner_fallbacks():
    from cudnn.linear_attention._kimi_cp_schedule import packed_schedule

    n = 131072
    assert packed_schedule([0, 4 * n], 4, 0.25) == (None, ())
    assert packed_schedule([0, n, 2 * n], 2, 0.5) == (None, ())
    # Only rank zero is fragmented. Every rank must decline the alternative.
    bounds = [*range(500), n - 17, n + 31, 2 * n]
    assert packed_schedule(bounds, 2, 0.5) == (None, ())


@pytest.mark.L0
@pytest.mark.cpu_only_test
def test_hopper_cp_scan_grid():
    from cudnn.linear_attention._kimi_cp_pieces import CrossingPieceExchange

    # 256 sequences fit at H=255 but exceed the backward grid by one at H=256.
    device = torch.device("cpu")
    exchange = CrossingPieceExchange(list(range(1025)), 4, 1, device, hopper=True)
    for heads, counts in ((255, [256]), (256, [255, 1]), (255, [256])):
        _, _, _, blocks = exchange._schedule_for_heads(heads)
        assert [len(block.cu) - 1 for block in blocks] == counts
        assert [i + block.tokens.start for block in blocks for i in block.cu.tolist()[:-1]] == list(range(256))
        assert blocks[-1].tokens.stop == 256

    junction = CrossingPieceExchange([0, 12, 24], 3, 1, device, hopper=True)
    for heads, lengths in ((32767, [2]), (32768, [1, 1])):
        runs = junction._schedule_for_heads(heads)[1]
        assert [pieces for _, _, pieces in runs] == lengths
        assert [i + span.start for span, cu, _ in runs for i in cu.tolist()[:-1]] == [0, 4]


@pytest.mark.L0
def test_crossing_piece_exchange_schedule():
    from cudnn.linear_attention._kimi_cp_pieces import CrossingPieceExchange, _fragment_cuts

    assert _fragment_cuts(65536, 3) == [0, 21840, 43680, 65536]
    assert _fragment_cuts(65, 4) == [0, 16, 32, 48, 65]
    assert _fragment_cuts(17, 8) == [0, 16, 17]

    # 4 ranks x 65536 tokens:
    # - rank 0 has two wholly-local docs [0, 16384), [16384, 32768) plus a crossing doc starting at 32768
    # - doc [32768, 229376) spans ranks 0, 1, 2, 3
    # - rank 3 has a trailing wholly-local doc [229376, 262144)
    size, slab = 4, 65536
    bounds = [0, 16384, 32768, 3 * slab + 32768, size * slab]
    for rank in range(size):
        ex = CrossingPieceExchange(bounds, size, rank, torch.device("cpu"))
        scan, crossing_runs, frag_piece_counts, blocks = ex._schedule_for_heads(96)
        # Exactly one crossing fragment per rank -> 1 wire row per rank regardless of local piece splits.
        assert list(scan.counts) == [1, 1, 1, 1]
        assert scan.capacity == 1
        assert len(crossing_runs) == 1
        if rank in (0, 3):
            assert len(blocks) == 1
            assert frag_piece_counts == (3,)
        else:
            assert len(blocks) == 0
            assert frag_piece_counts == (3,)

    # Both documents include rank 1 in their scans, but each direction only sends one row.
    bounds_two = [0, slab + 16384, 3 * slab + 16384, size * slab]
    ex_r1 = CrossingPieceExchange(bounds_two, size, 1, torch.device("cpu"))
    scan, crossing_runs, frag_piece_counts, _ = ex_r1._schedule_for_heads(96)
    assert scan.capacity == 1
    assert scan.spans == [(0, 2, 1, 2), (1, 4, 0, 1)]
    assert len(crossing_runs) == 1
    assert crossing_runs[0][0] == slice(0, slab)
    assert len(frag_piece_counts) == 2
    assert crossing_runs[0][2] == sum(frag_piece_counts)

    # CP8 mixed layout at H=32 (148 SMs on CPU): local-only ranks, two crossing fragments, and 4-piece local splits.
    bounds_cp8 = [0, 4096, 8192, 15360, 20480, 30720, 31744, 32768]
    for rank in range(8):
        ex = CrossingPieceExchange(bounds_cp8, 8, rank, torch.device("cpu"))
        scan, crossing_runs, frag_piece_counts, _ = ex._schedule_for_heads(32)
        assert scan.capacity == 1
        if rank in (0, 1):
            assert crossing_runs == [] and frag_piece_counts == () and scan.spans == []
        elif rank == 3:
            assert len(crossing_runs) == 1 and frag_piece_counts == (1, 1)
        elif rank in (2, 4, 5, 6):
            assert len(crossing_runs) == 1 and frag_piece_counts == (4,)
        else:
            assert len(crossing_runs) == 1 and frag_piece_counts == (1,)


@pytest.mark.L0
def test_kda_cp_public_api_metadata():
    from cudnn._api import ApiInfo, api_info
    from cudnn.ops import kda_cp_backward, kda_cp_forward, prepare_kda_cp

    for name, fn in (
        ("prepare_kda_cp", prepare_kda_cp),
        ("kda_cp_forward", kda_cp_forward),
        ("kda_cp_backward", kda_cp_backward),
    ):
        assert api_info(fn) == ApiInfo(f"cudnn.ops.{name}", "experimental")


@pytest.mark.L0
@pytest.mark.cpu_only_test
@pytest.mark.parametrize("learn_amplitude,learn_bias", [(False, False), (True, False), (False, True), (True, True)])
def test_cp_input_gradients(learn_amplitude, learn_bias):
    from cudnn.linear_attention.kimi_cp import _hopper_gate, _qk_l2norm

    generator = torch.Generator().manual_seed(42)
    x = torch.randn(11, 3, 128, generator=generator)
    x[0].zero_()
    x.requires_grad_()
    dy = torch.randn(x.shape, generator=generator)
    unit = x / torch.sqrt(x.square().sum(-1, keepdim=True) + 1e-6)
    torch.testing.assert_close(_qk_l2norm(x), unit)
    torch.testing.assert_close(_qk_l2norm(x, dy), torch.autograd.grad(unit, x, dy)[0])

    a = torch.randn(3, generator=generator, requires_grad=learn_amplitude)
    b = torch.randn(3, 128, generator=generator, requires_grad=learn_bias)
    gate = dict(gate_lower_bound=-3.5, a_log=a if learn_amplitude else None, dt_bias=b if learn_bias else None)
    logits = (x + b if learn_bias else x) * (a.exp()[:, None] if learn_amplitude else 1)
    value = -3.5 * logits.sigmoid()
    torch.testing.assert_close(_hopper_gate(x, gate), value)
    expected = torch.autograd.grad(value, [t for t in (x, a, b) if t.requires_grad], dy)
    actual = _hopper_gate(x, gate, dy)
    torch.testing.assert_close(tuple(g for g in actual if g is not None), expected)
    if not learn_amplitude and not learn_bias:
        x_bf16 = x.detach().bfloat16()
        assert _qk_l2norm(x_bf16).dtype == torch.bfloat16
        assert _qk_l2norm(x_bf16, dy.bfloat16()).dtype == torch.bfloat16
        assert _hopper_gate(x_bf16, {}).dtype == torch.float32
        assert torch.equal(_hopper_gate(x_bf16, {}), x_bf16.float())
        (dg_bf16,) = _hopper_gate(x_bf16, {}, dy)
        assert dg_bf16.dtype == torch.bfloat16 and torch.equal(dg_bf16, dy.bfloat16())


def _require_hopper_cp_runtime(device):
    import torch.distributed as dist
    from cudnn.linear_attention.kimi_cp import _check_cp_runtime

    # All ranks must reach the same skip decision. Unexpected errors should
    # fail the group before any participant enters plan preparation.
    with _collective_checks(dist.group.WORLD):
        try:
            supported = _check_cp_runtime() == 90
        except NotImplementedError:
            supported = False
    available = torch.tensor(int(supported), device=device)
    dist.all_reduce(available, op=dist.ReduceOp.MIN)
    if not available.item():
        pytest.skip("a participating rank has no compatible SM90 KDA CP environment")


@pytest.mark.L0
@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
def test_hopper_cp_safe_gate_l2norm(monkeypatch):
    """Run under torchrun. A junction and an uneven head split exercise both transposes."""
    import os

    import torch.distributed as dist
    from cudnn.ops import kda_cp_backward, kda_cp_forward, prepare_kda_cp
    from determinism_utils import assert_bitwise, snapshot
    from linear_attention.reference_kda import kda_reference

    size = int(os.environ.get("WORLD_SIZE", "1"))
    if size not in (4, 8, 16) or "LOCAL_RANK" not in os.environ or not torch.cuda.is_available() or not dist.is_nccl_available():
        pytest.skip("requires torchrun with 4, 8 or 16 NCCL ranks")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    own_group = not dist.is_initialized()
    if own_group:
        dist.init_process_group("nccl", device_id=device)
    try:
        _require_hopper_cp_runtime(device)
        group, rank = dist.group.WORLD, dist.get_rank()
        # Keep the head split uneven. CP16 also exercises the wide H/M kernel.
        slab, heads = 32, 2 * size + 1
        total = size * slab
        bounds = torch.tensor([0, slab + 9, slab + 13, total - 5, total], dtype=torch.int32)
        # Fail toolchain discovery on one rank, then reuse the communicator.
        with monkeypatch.context() as missing, _collective_checks(group):
            if rank == 1:
                from unittest.mock import Mock

                missing.setattr("cudnn.linear_attention.cake.compiler.nvrtc_version", Mock(side_effect=RuntimeError("missing NVRTC")))
            with pytest.raises(NotImplementedError if rank == 1 else RuntimeError, match="NVRTC" if rank == 1 else "another rank"):
                prepare_kda_cp(bounds, group, head_exchange=True)

        gen = torch.Generator().manual_seed(335)

        def draw(*shape):
            return torch.randn(shape, generator=gen).to(device)

        q, k, v, dy = (draw(total, heads, 128).bfloat16() for _ in range(4))
        g = (draw(total, heads, 128) - 5).bfloat16()
        beta = draw(total, heads).sigmoid().bfloat16()
        a, bias = draw(heads) * 0.1, draw(heads, 128) * 0.1
        sl = slice(rank * slab, (rank + 1) * slab)

        def forward(plan, *, padded=False):
            def local(x):
                # Keep the last stride and base alignment valid while changing the row pitch.
                return torch.nn.functional.pad(x[sl], (0, 16))[..., :128] if padded else x[sl]

            return kda_cp_forward(
                local(q), local(k), local(v), local(g), beta[sl], plan=plan, safe_gate=True, gate_lower_bound=-3.5, a_log=a, dt_bias=bias, use_qk_l2norm=True
            )

        def run(plan):
            out, saved = forward(plan)
            return dict(output=out, **kda_cp_backward(dy[sl], saved))

        with closing(prepare_kda_cp(bounds, group)) as base, closing(prepare_kda_cp(bounds, group, head_exchange=True)) as exchange:
            assert base.hopper and exchange.hopper
            assert exchange.strategy_for_heads(heads) == "head_exchange"
            assert base.strategy_for_heads(heads) == "pieces"
            from cudnn.linear_attention.hopper.summary_engine import KdaSummaryHopperScanPlan

            launches = 0
            original = KdaSummaryHopperScanPlan._launch

            def counted(self, *args, **kwargs):
                nonlocal launches
                launches += 1
                return original(self, *args, **kwargs)

            monkeypatch.setattr(KdaSummaryHopperScanPlan, "_launch", counted)
            with _collective_checks(group):
                expected = snapshot(run(base))
            with _collective_checks(group):
                result = snapshot(run(exchange))
                assert_bitwise(result, expected, "SM90 compact AllGather")
                assert 0 < exchange.sent_bytes < base.sent_bytes

            # Hand the saved inputs back to the original stream. Backward must
            # wait on the saved event, even with a dense but misaligned dO.
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                out, saved = forward(exchange, padded=True)
            upstream = dy.new_empty(dy[sl].numel() + 1)[1:].view_as(dy[sl]).copy_(dy[sl])
            replay = dict(output=out, **kda_cp_backward(upstream, saved))
            out.record_stream(torch.cuda.current_stream())
            with _collective_checks(group):
                assert_bitwise(snapshot(replay), result, "SM90 head exchange replay")
                assert launches >= 3  # Each call must use the state-only reverse scan.

            # Reuse the plan with preactivated gates and a known exact state
            # that crosses the junction and reaches the last rank.
            inputs, upstream, golden = _cp_impulse(bounds.tolist(), 2, rank, slab, heads, device, torch.bfloat16)
            out, saved = kda_cp_forward(*inputs, plan=exchange, safe_gate=False, scale=1.0)
            values = (out, *kda_cp_backward(upstream, saved))
            with _collective_checks(group):
                for value, target in zip(values, golden, strict=True):
                    torch.testing.assert_close(value, target, atol=0, rtol=0)

        # The two transports share local kernels. Check the full derivative
        # independently, including each rank's share of both gate reductions.
        xs = [x.double().requires_grad_() for x in (q, k, v, g, beta, a, bias)]
        qf, kf = (x / (x.square().sum(-1, keepdim=True) + 1e-6).sqrt() for x in xs[:2])
        ref, _ = kda_reference(*(x[None] for x in (qf, kf, *xs[2:5])), cu_seqlens=bounds, safe_gate=True, gate_lower_bound=-3.5, a_log=xs[5], dt_bias=xs[6])
        grads = torch.autograd.grad(ref, xs, dy.double()[None])
        for key in ("d_a_log", "d_dt_bias"):
            dist.all_reduce(result[key], group=group)
        with _collective_checks(group):
            references = (ref[0, sl], *(x[sl] for x in grads[:5]), *grads[5:])
            for (name, value), reference in zip(result.items(), references, strict=True):
                error = (value.double() - reference).norm() / reference.norm().clamp_min(1e-12)
                assert error < (0.02 if name == "output" else 0.05), (name, error)
    finally:
        if own_group:
            dist.destroy_process_group()
