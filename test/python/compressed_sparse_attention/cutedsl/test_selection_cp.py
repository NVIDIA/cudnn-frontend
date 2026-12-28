# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from itertools import accumulate
import os
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from cudnn.ops import dsa
from cudnn.csa.selection_cp import _exchange, _exchange_pair
from cudnn.csa.selection_cp._heuristic import _routing_cost
from cudnn.csa.selection_cp._layout import CsaCPSelectionPlan
from cudnn.csa.selection_cp._planner import THDPlannerConfig, THDRankLayout, THDSpan
from cudnn.csa.selection_cp._routing import THDRedistributionPlan, _peer_route, _permutations, _sparse_route
from cudnn.csa.selection_cp._windows import DsaSelectionPlan

pytestmark = pytest.mark.L0


def test_auto_policy_arguments():
    with pytest.raises(TypeError, match="cost_model"):
        dsa.prepare_selection_cp((0, 16), group=None, policy="auto", cost_model={})
    with pytest.raises(ValueError, match="rank_domain_ids"):
        CsaCPSelectionPlan.from_cu_seqlens((0, 16), rank=0, world_size=1, top_k=8, policy="zigzag", rank_domain_ids=[0])


@pytest.mark.parametrize("version", [None, ("nvidia-cutlass-dsl", "4.7.0")])
def test_prepare_checks_dsl_before_device_setup(monkeypatch, version):
    from cudnn.frost import buffers

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_backend", lambda group: "nccl")
    monkeypatch.setattr(buffers, "cutedsl_state", lambda: (version is not None, version))
    with pytest.raises(RuntimeError, match="4.7.0" if version else "not installed"):
        dsa.prepare_selection_cp((0, 16), group=object())


@pytest.mark.parametrize("world", [8, 32, 64])
def test_profile_free_layout(world):
    # Interleaved logical domains also exercise group-relative rank numbering.
    domains = tuple(r % max(1, world // 8) for r in range(world))
    options = dict(world_size=world, top_k=512, policy="auto", rank_domain_ids=domains)
    cu = (0, 1 << 21)
    plans = [CsaCPSelectionPlan.from_cu_seqlens(cu, rank=r, **options) for r in range(world)]
    plan = plans[0]
    assert plan.policy != "contiguous"
    assert dict(plan.candidate_costs)[plan.policy] < 0.90
    if world > 8:
        assert plan.policy == "domain-paired"
        for src, prepared in enumerate(plans):
            assert all(domains[src] == domains[dst] for dst, count in enumerate(prepared.exchange.send_counts) if count)
    assert all(p.ranks == plan.ranks and p.candidate_costs == plan.candidate_costs for p in plans)
    for src, p in enumerate(plans):
        assert sum(p.exchange.send_counts) == p.exchange.source_rows
        assert all(count == plans[dst].exchange.receive_counts[src] for dst, count in enumerate(p.exchange.send_counts))
    balanced = tuple(16384 * r for r in range(world + 1))
    assert CsaCPSelectionPlan.from_cu_seqlens(balanced, rank=0, **options).candidate_costs == (("contiguous", 1.0),)
    unknown = CsaCPSelectionPlan.from_cu_seqlens(cu, rank=0, **{**options, "rank_domain_ids": None})
    separate = CsaCPSelectionPlan.from_cu_seqlens(cu, rank=0, **{**options, "rank_domain_ids": tuple(range(world))})
    assert unknown.candidate_costs == separate.candidate_costs


@pytest.mark.parametrize(
    "domains, expected",
    [((0,) * 8, "long-tail"), ((0, 0, 1, 1, 2, 2, 3, 3), "domain-long-tail"), ((0, 1) * 4, "long-tail")],
)
def test_mixed_long_tails(domains, expected):
    # Four long documents each start on a heavy rank. Uniform short documents occupy its neighbor.
    lengths = ([4096] * 32 + [131072]) * 4
    cu = tuple(accumulate(lengths, initial=0))
    opts = dict(rank=0, world_size=8, top_k=512, rank_domain_ids=domains, config=THDPlannerConfig(min_chunk_tokens=1024))
    plan = CsaCPSelectionPlan.from_cu_seqlens(cu, policy="auto", **opts)
    assert plan.policy == expected
    cursor = 0
    moved = 0
    for start, end, doc, dst in sorted((s.token_start, s.token_end, s.sequence, r.rank) for r in plan.ranks for s in r.spans):
        assert start == cursor and cu[doc] <= start < end <= cu[doc + 1]
        assert start % 4 == end % 4 == 0 and end - start >= 1024
        src = start // 131072
        if dst != src:
            assert lengths[doc] == 131072
            if expected.startswith("domain"):
                assert domains[dst] == domains[src]
            moved += end - start
        cursor = end
    assert cursor == cu[-1]
    if expected != "contiguous":
        # The costly suffix takes less than half of each long document to balance the pair.
        assert 0 < moved < 4 * 65536
        assert dict(plan.candidate_costs)[expected] < 0.90
        capped = CsaCPSelectionPlan.from_cu_seqlens(cu, policy="auto", max_tokens_per_rank=131072, **opts)
        assert max(r.local_tokens for r in capped.ranks) == 131072
        assert expected not in dict(capped.candidate_costs)


@pytest.mark.parametrize("long_first", [False, True])
def test_multi_domain_copy_allowance(long_first):
    lengths = ([1024] * 256 + [49152]) * 3
    if long_first:
        lengths.sort(reverse=True)
    plan = CsaCPSelectionPlan.from_cu_seqlens(
        tuple(accumulate(lengths, initial=0)),
        rank=0,
        world_size=16,
        top_k=512,
        rank_domain_ids=(0,) * 8 + (1,) * 8,
        config=THDPlannerConfig(min_chunk_tokens=1024),
    )
    assert plan.exchange.identity
    assert plan.candidate_costs == (("contiguous", 1.0),)


@pytest.mark.parametrize("tokens, expected", [(131072, "contiguous"), (262144, "contiguous"), (524288, "rank-paired"), (1048576, "rank-paired")])
def test_single_document_across_two_nodes(tokens, expected):
    plan = CsaCPSelectionPlan.from_cu_seqlens((0, tokens), rank=0, world_size=16, top_k=512, rank_domain_ids=(0,) * 8 + (1,) * 8)
    assert plan.policy == expected


def test_cross_domain_skew_and_fragment_floor():
    # Both long documents are on the first node. Local balancing alone cannot
    # distribute their causal work to the other eight ranks.
    lengths = [262144] * 2 + [1024] * 512
    cu = tuple(accumulate(lengths, initial=0))
    domains = (0,) * 8 + (1,) * 8
    opts = dict(world_size=16, top_k=512, rank_domain_ids=domains, config=THDPlannerConfig(min_chunk_tokens=1024))
    plan = CsaCPSelectionPlan.from_cu_seqlens(cu, rank=0, **opts)
    costs = dict(plan.candidate_costs)
    assert costs[plan.policy] < 0.95 * min(value for name, value in costs.items() if name.startswith("domain") or name == "contiguous")
    assert any(domains[r.rank] != domains[s.token_start // 65536] for r in plan.ranks for s in r.spans)
    for r in plan.ranks:
        assert r.local_tokens <= 131072
        for s in r.spans:
            assert s.tokens >= 1024
            if s.sequence >= 2:
                assert s.owner == s.token_start // 65536


@pytest.mark.parametrize("moved, expected", [(0, 0.0), (4, 0.125), (32, 1.0)])
def test_cross_domain_margin_scales_with_rows(moved, expected):
    def span(start, end, owner):
        return THDSpan(0, start, end, 0, 64, owner)

    ranks = (THDRankLayout(0, (span(0, 32 - moved, 0),) if moved < 32 else ()), THDRankLayout(1, (span(32 - moved, 64, 1),)))
    _, exposure = _routing_cost(ranks, (0, 32, 64), (0, 1), 20608, {0: 1, 1: 1})
    assert exposure == expected
    _, local = _routing_cost(ranks, (0, 32, 64), (0, 0), 20608, {0: 2})
    assert local == 0


def test_busiest_external_endpoint_has_a_cost():
    offsets = tuple(4096 * i for i in range(9))
    domains = (0,) * 4 + (1,) * 4
    costs = []
    for concentrated in (False, True):
        ranks = [[] for _ in range(8)]
        for src in range(8):
            peers = (src ^ 1, src ^ 4)
            if concentrated:
                peers = (src ^ 4, src ^ 5) if src % 4 < 2 else (src ^ 1, src ^ 1)
            for lo, hi, dst in ((0, 1024, peers[0]), (1024, 2048, peers[1]), (2048, 4096, src)):
                ranks[dst].append(THDSpan(0, offsets[src] + lo, offsets[src] + hi, 0, offsets[-1], dst))
        layouts = tuple(THDRankLayout(i, tuple(spans)) for i, spans in enumerate(ranks))
        costs.append(_routing_cost(layouts, offsets, domains, 20608, {0: 4, 1: 4}))
    # Identical retained rows, aggregate external bytes and maximum peer count.
    assert costs[0][1] == costs[1][1]
    assert costs[0][0] < costs[1][0]


def test_idle_ranks_charge_collective_staging():
    offsets = tuple(1024 * i for i in range(9))
    domains = (0,) * 4 + (1,) * 4

    def cost(active):
        ranks = [[] for _ in range(8)]
        for src in range(8):
            start = offsets[src]
            other = src ^ 1 if src < active else src
            for a, b, dst in ((start, start + 512, src), (start + 512, start + 1024, other)):
                ranks[dst].append(THDSpan(0, a, b, 0, offsets[-1], dst))
        layouts = tuple(THDRankLayout(i, tuple(parts)) for i, parts in enumerate(ranks))
        return _routing_cost(layouts, offsets, domains, 20608, {0: 4, 1: 4})[0]

    # Same busiest endpoint, peer count and external bytes. With two active
    # ranks the remaining six must participate in the split-size collective.
    assert cost(2) > cost(8)


def test_sparse_route_coalesces_only_adjacent_self_views():
    # Source 0 retains three disjoint ranges. Two local ranges become
    # neighbors at their destination after the remote rows move.
    assignments = (((0, 4), (8, 12), (16, 32), (36, 40)), ((4, 8), (12, 16), (32, 36), (40, 64)))
    ranks = tuple(THDRankLayout(r, tuple(THDSpan(0, a, b, 0, 64, r) for a, b in parts)) for r, parts in enumerate(assignments))
    routes = [_sparse_route(THDRedistributionPlan.build(ranks, (0, 32, 64), r)) for r in range(2)]
    assert routes[0].kept == ((0, 4, 0, 4), (8, 12, 4, 8), (16, 32, 8, 24))
    assert routes[0].sends == ((4, 8), (12, 16))
    assert routes[0].receives == ((24, 28),)
    for r, route in enumerate(routes):
        assert route.send_counts[r] == route.receive_counts[r] == 0
        assert route.send_counts[1 - r] == routes[1 - r].receive_counts[r]


@pytest.mark.parametrize("idle, expected", [(False, True), (True, False)])
def test_peer_route_requires_group_wide_participation(idle, expected):
    offsets = (0, 16, 32, 48, 64)
    partners = (1, 0, 2, 3) if idle else (1, 0, 3, 2)
    ranks = []
    for rank, partner in enumerate(partners):
        start, end = offsets[rank : rank + 2]
        remote = offsets[partner] + 8
        parts = ((start, start + 4), (start + 4, start + 8), (remote, remote + 8))
        ranks.append(THDRankLayout(rank, tuple(THDSpan(0, a, b, 0, offsets[-1], rank) for a, b in parts)))
    for rank, partner in enumerate(partners):
        exchange = THDRedistributionPlan.build(ranks, offsets, rank)
        layout = SimpleNamespace(exchange=exchange, source_offsets=offsets, ranks=ranks)
        route = _peer_route(layout, lambda peer: 2 * peer + 1)
        assert (route is not None) == expected
        if expected:
            assert route.kept == ((0, 0, 8),)
            assert route.sends == route.receives == ((2 * partner + 1, 8, 8),)


def test_mixed_zigzag_keeps_short_source_spans():
    lengths = [1024] * 20 + [514048] * 2
    cu = tuple(accumulate(lengths, initial=0))
    opts = dict(rank=0, world_size=8, top_k=512, config=THDPlannerConfig(min_chunk_tokens=1024))
    local = CsaCPSelectionPlan.from_cu_seqlens(cu, policy="contiguous", **opts)
    fixed = CsaCPSelectionPlan.from_cu_seqlens(cu, policy="zigzag", **opts)
    plan = CsaCPSelectionPlan.from_cu_seqlens(cu, rank_domain_ids=(0,) * 8, **opts)
    assert plan.policy == "long-zigzag"
    for owned, striped, selected in zip(local.ranks, fixed.ranks, plan.ranks):
        assert selected.spans == tuple(s for s in owned.spans if s.sequence < 20) + tuple(s for s in striped.spans if s.sequence >= 20)
    capped = CsaCPSelectionPlan.from_cu_seqlens(cu, rank_domain_ids=(0,) * 8, max_tokens_per_rank=cu[-1] // 8, **opts)
    assert "long-zigzag" not in dict(capped.candidate_costs)
    assert max(r.local_tokens for r in capped.ranks) <= cu[-1] // 8
    unknown = CsaCPSelectionPlan.from_cu_seqlens(cu, **opts)
    assert "long-zigzag" not in dict(unknown.candidate_costs)


@pytest.mark.parametrize("tokens", [65536, 393216, 524288, 524292])
def test_single_document_auto_admission(tokens):
    args = dict(rank=3, world_size=8, top_k=512)
    plan = CsaCPSelectionPlan.from_cu_seqlens((0, tokens), policy="auto", rank_domain_ids=(0,) * 8, **args)
    costs = dict(plan.candidate_costs)
    assert costs["contiguous"] == 1.0
    assert max(r.local_tokens for r in plan.ranks) <= 2 * max(b - a for a, b in zip(plan.source_offsets, plan.source_offsets[1:]))
    assert sum(r.local_tokens for r in plan.ranks) == tokens
    if plan.policy == "contiguous":
        assert plan.exchange.identity and min(costs.values()) >= 0.90
    else:
        assert costs[plan.policy] < 0.90
    if plan.policy == "zigzag":
        fixed = CsaCPSelectionPlan.from_cu_seqlens((0, tokens), policy="zigzag", **args)
        assert (plan.ranks, plan.exchange, plan.selection) == (fixed.ranks, fixed.exchange, fixed.selection)
        assert costs["zigzag"] <= 1.05 * min(costs.values())


def test_profile_free_fragment_floor():
    # Neither paired halves nor zigzag may introduce a sub-floor fragment.
    plan = CsaCPSelectionPlan.from_cu_seqlens(
        (0, 1 << 20),
        rank=0,
        world_size=8,
        top_k=512,
        policy="auto",
        rank_domain_ids=(0,) * 8,
        config=THDPlannerConfig(min_chunk_tokens=1 << 17),
        max_tokens_per_rank=1 << 17,
    )
    assert plan.candidate_costs == (("contiguous", 1.0),)
    assert plan.exchange.identity


@pytest.mark.parametrize("documents, expected_sizes", [(65_535, [65_535]), (65_536, [65_535, 1])])
def test_window_sequence_limit(documents, expected_sizes):
    plan = DsaSelectionPlan.from_cu_seqlens(range(0, 4 * documents + 1, 4), range(documents + 1), top_k=8)
    assert [len(w.cu_seqlens_q) - 1 for w in plan.windows] == expected_sizes
    first = 0
    for w, size in zip(plan.windows, expected_sizes):
        assert (w.query_start, w.query_end) == (4 * first, 4 * (first + size))
        assert (w.key_start, w.key_end) == (first, first + size)
        assert (w.max_seqlen_q, w.max_seqlen_k, w.candidate_floats) == (4, 1, size)
        first += size


@pytest.mark.parametrize("policy", ["contiguous", "zigzag"])
def test_host_windows(policy):
    cu = (0, 4, 8, 12, 16, 20, 24, 28, 32, 100)
    for rank in range(4):
        p = CsaCPSelectionPlan.from_cu_seqlens(cu, rank=rank, world_size=4, top_k=8, policy=policy, candidate_budget_bytes=80, max_tokens_per_rank=100)
        assert p.candidate_costs == ()
        assert p.source_offsets == (0, 24, 48, 72, 100)
        assert p.exchange.source_rows == sum(p.exchange.send_counts)
        if p.selection:
            assert p.selection.candidate_workspace_floats <= 20
            windows = p.selection.windows
            assert sum(w.query_end - w.query_start for w in windows) == p.exchange.target_rows
            for w in windows:
                assert w.max_seqlen_q == max(b - a for a, b in zip(w.cu_seqlens_q, w.cu_seqlens_q[1:]))
                assert w.max_seqlen_k == max(b - a for a, b in zip(w.cu_seqlens_k, w.cu_seqlens_k[1:]))
                counts = [sum((o + i + 1) // 4 for i in range(b - a)) for a, b, o in zip(w.cu_seqlens_q, w.cu_seqlens_q[1:], w.q_causal_offsets)]
                assert tuple(b - a for a, b in zip(w.candidate_offsets, w.candidate_offsets[1:])) == tuple(counts)


def _init_test_group(device, tmp_path_factory):
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        dist.init_process_group("nccl", device_id=device)
    else:
        path = tmp_path_factory.mktemp("cp") / "rendezvous"
        dist.init_process_group("nccl", init_method=path.as_uri(), rank=0, world_size=1, device_id=device)


def test_worker_rendezvous(monkeypatch, tmp_path_factory):
    calls = []
    monkeypatch.setattr(dist, "init_process_group", lambda backend, **kwargs: calls.append(kwargs))
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", "29500")
    device = torch.device("cuda", 0)
    for _ in range(2):
        _init_test_group(device, tmp_path_factory)
    first, second = (call["init_method"] for call in calls)
    assert first.startswith("file://") and second.startswith("file://") and first != second
    monkeypatch.setenv("WORLD_SIZE", "2")
    _init_test_group(device, tmp_path_factory)
    assert calls[-1] == {"device_id": device}


@pytest.fixture(scope="module")
def cp_group(tmp_path_factory):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    from cudnn.deepseek_sparse_attention.utils.runtime import device_capability
    from cudnn.frost.buffers import cutedsl_requirement_error, cutedsl_arch_requirement_error

    arch = device_capability(device)
    if arch not in ((9, 0), (10, 0), (10, 3)):
        pytest.skip("CP selection targets SM90, SM100 and SM103")
    reason = cutedsl_requirement_error("CSA selection", require_installed=True) or cutedsl_arch_requirement_error(arch)
    if reason:
        pytest.skip(reason)
    owned = not dist.is_initialized()
    if owned:
        _init_test_group(device, tmp_path_factory)
    group = dist.group.WORLD
    if dist.get_world_size() >= 4:
        for ranks in (list(range(0, dist.get_world_size(), 2)), list(range(1, dist.get_world_size(), 2))):
            subgroup = dist.new_group(ranks)
            if dist.get_rank() in ranks:
                group = subgroup
    yield group, device
    if owned:
        dist.destroy_process_group()


def test_peer_exchange_round_trip(cp_group):
    group, device = cp_group
    rank, world = dist.get_rank(group), dist.get_world_size(group)
    if world < 2 or world % 2:
        pytest.skip("requires paired ranks")
    offsets = tuple(range(0, 16 * (world + 1), 16))
    ranks = tuple(
        THDRankLayout(r, (THDSpan(0, 16 * r, 16 * r + 8, 0, offsets[-1], r), THDSpan(0, 16 * (r ^ 1) + 8, 16 * (r ^ 1) + 16, 0, offsets[-1], r)))
        for r in range(world)
    )
    exchange = THDRedistributionPlan.build(ranks, offsets, rank)
    layout = SimpleNamespace(exchange=exchange, source_offsets=offsets, ranks=ranks)
    route = _peer_route(layout, lambda peer: dist.get_global_rank(group, peer))
    plan = SimpleNamespace(peer_route=route, group=group)
    source = torch.arange(offsets[rank], offsets[rank + 1], dtype=torch.int32, device=device)
    inputs = (source, (source.float() + 0.5).view(-1, 1))
    routed = tuple(torch.empty_like(x) for x in inputs)
    _exchange_pair(inputs, routed, plan, {})
    expected = [i for s in ranks[rank].spans for i in range(s.token_start, s.token_end)]
    assert routed[0].tolist() == expected
    assert routed[1].flatten().tolist() == [i + 0.5 for i in expected]
    restored = tuple(torch.empty_like(x) for x in inputs)
    _exchange_pair(routed, restored, plan, {}, reverse=True)
    assert all(torch.equal(actual, ref) for actual, ref in zip(restored, inputs))


def test_sparse_and_dense_ranks_share_collective(cp_group):
    group, device = cp_group
    rank, world = dist.get_rank(group), dist.get_world_size(group)
    if world < 3:
        pytest.skip("requires three CP ranks")
    parts = [[(0, 8), (12, 20), (24, 32), (32, 48)], [(8, 12), (20, 24), (56, 64)], [(48, 56), (64, 96)]]
    parts.extend([[(32 * r, 32 * (r + 1))] for r in range(3, world)])
    ranks = tuple(THDRankLayout(r, tuple(THDSpan(0, a, b, 0, 32 * world, r) for a, b in spans)) for r, spans in enumerate(parts))
    exchange = THDRedistributionPlan.build(ranks, tuple(range(0, 32 * (world + 1), 32)), rank)
    route = _sparse_route(exchange)
    assert (route is None) == (rank == 1)
    send, send_inv = _permutations(exchange.send_ranges, exchange.source_rows, device)
    recv, recv_inv = _permutations(exchange.receive_ranges, exchange.target_rows, device)
    plan = SimpleNamespace(
        layout=SimpleNamespace(exchange=exchange),
        group=group,
        sparse_route=route,
        send_order=send,
        send_inverse=send_inv,
        receive_order=recv,
        receive_inverse=recv_inv,
    )
    scratch = {
        name: torch.empty(8 * max(exchange.source_rows, exchange.target_rows), dtype=torch.uint8, device=device)
        for name in ("sparse_source", "sparse_target", "source_staging", "target_staging")
    }
    rows = torch.arange(32 * rank, 32 * (rank + 1), device=device)
    routed = rows.new_empty(exchange.target_rows)
    _exchange(rows, routed, plan, scratch)
    assert routed.tolist() == [v for a, b in parts[rank] for v in range(a, b)]
    assert torch.equal(_exchange(routed, torch.empty_like(rows), plan, scratch, reverse=True), rows)


@pytest.mark.parametrize(
    "tiny,policy,weight_dtype,deterministic,k",
    [
        (True, "zigzag", torch.float32, False, 8),
        (False, "zigzag", torch.bfloat16, True, 8),
        (False, "contiguous", torch.float32, True, 8),
        (False, "auto", torch.bfloat16, False, 8),
        (False, "auto", torch.float32, False, 8),
        (False, "contiguous", torch.float32, False, 1),
    ],
)
def test_selection_cp_reference(cp_group, tiny, policy, weight_dtype, deterministic, k):
    group, dev = cp_group
    rank, world = dist.get_rank(group), dist.get_world_size(group)
    cu = tuple(range(0, 4 * (world + 2), 4)) if tiny else (0, 12, 16, 4 * (world * 17 + 5))
    plan = dsa.prepare_selection_cp(
        cu,
        group=group,
        top_k_blocks=k,
        weight_dtype=weight_dtype,
        policy=policy,
        rank_domain_ids=(0,) * world if policy == "auto" and weight_dtype == torch.bfloat16 else None,
        candidate_budget_bytes=cu[-1] + 256,
        max_tokens_per_rank=cu[-1],
    )
    if policy == "auto":
        assert plan.cost_source == "heuristic"
        assert dict(plan.candidate_costs)["contiguous"] == 1.0
    else:
        assert plan.cost_source == "fixed"
        assert plan.candidate_costs == ()
    if tiny and world > 1:
        assert any(not layout.local_tokens for layout in plan.layout.ranks)
    ws = torch.empty(plan.workspace_bytes, dtype=torch.uint8, device=dev)
    lo, hi = plan.source_offsets[rank : rank + 2]
    rows = torch.arange(lo, hi, device=dev)
    if not plan.layout.exchange.identity:
        scratch = {name: ws[off : off + size].view(dtype).view(shape) for name, off, size, dtype, shape in plan.buffers}
        routed = rows.new_empty(plan.layout.exchange.target_rows)
        _exchange_pair((rows,), (routed,), plan, scratch)
        spans = plan.layout.ranks[rank].spans
        expected = [r for s in spans for r in range(s.token_start, s.token_end)]
        assert routed.tolist() == expected
        restored = torch.empty_like(rows)
        _exchange_pair((routed,), (restored,), plan, scratch, reverse=True)
        assert torch.equal(restored, rows)
    # Exactly representable dot products test both routing directions and raw logits.
    q = torch.zeros((hi - lo, 64, 128), device=dev, dtype=torch.bfloat16)
    q[:, 0, 0] = 1 + rows % 3
    weights = torch.zeros((hi - lo, 64), device=dev, dtype=weight_dtype)
    weights[:, 0] = 1 + (rows % 2)
    keys = torch.zeros((cu[-1] // 4, 1, 128), device=dev, dtype=torch.bfloat16)
    keys[:, 0, 0] = torch.arange(len(keys), device=dev) % 101 + 1
    saved = dsa.selection_cp_forward(q, keys, weights, plan=plan, workspace=ws, deterministic=deterministic)
    snapshot = tuple(x.clone() for x in saved)
    if k == 1:
        outputs = [x.new_empty((1, hi - lo)).T for x in saved]
        assert all(x.is_contiguous() and x.stride(-1) != 1 for x in outputs)
    else:
        outputs = [torch.empty_like(x) for x in saved]
    consumer = torch.cuda.Stream(device=dev)
    producer = torch.cuda.current_stream(dev)
    consumer.wait_stream(producer)
    with torch.cuda.stream(consumer):
        current = dsa.selection_cp_forward(
            q, keys, weights, plan=plan, workspace=ws, out_block_ids=outputs[0], out_scores=outputs[1], deterministic=deterministic
        )
    producer.wait_stream(consumer)
    assert all(x is y for x, y in zip(outputs, current))
    for idx, row in enumerate(range(lo, hi)):
        start = max(b for b in cu if b <= row)
        visible = (row - start + 1) // 4
        expected = {j: float((start // 4 + j) % 101 + 1) * float(1 + row % 3) * float(1 + row % 2) for j in range(visible)}
        slots = current.block_ids[idx].tolist()
        valid_ids = [j for j in slots if j >= 0]
        assert len(valid_ids) == len(set(valid_ids)) == min(k, visible)
        actual = [s for j, s in zip(slots, current.scores[idx].tolist()) if j >= 0]
        assert actual == [expected[j] for j in valid_ids]
        assert sorted(actual, reverse=True) == sorted(expected.values(), reverse=True)[:k]
    assert torch.equal(current.scores == -torch.inf, current.block_ids == -1)
    keys.zero_()
    ties = dsa.selection_cp_forward(q, keys, weights, plan=plan, workspace=ws, deterministic=deterministic)
    for idx, row in enumerate(range(lo, hi)):
        start = max(b for b in cu if b <= row)
        visible = (row - start + 1) // 4
        slots = ties.block_ids[idx].tolist()
        logits = ties.scores[idx].tolist()
        valid_ids = [j for j in slots if j >= 0]
        assert len(valid_ids) == len(set(valid_ids)) == min(k, visible)
        assert all(j == -1 or 0 <= j < visible for j in slots)
        assert logits == [0.0 if j >= 0 else -torch.inf for j in slots]
        if deterministic:
            assert sorted(valid_ids) == list(range(min(k, visible)))
    assert all(torch.equal(val, old) for val, old in zip(saved, snapshot))
    with pytest.raises(ValueError, match="overlap"):
        dsa.selection_cp_forward(q, keys, weights, plan=plan, workspace=ws, out_block_ids=outputs[0], out_scores=outputs[0].view(torch.float32))
    with pytest.raises(ValueError, match="workspace"):
        dsa.selection_cp_forward(
            q, keys, weights, plan=plan, workspace=torch.empty(0, device=dev, dtype=torch.uint8) if plan.workspace_bytes else ws.view(torch.int32)
        )


@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
def test_selection_cp_deterministic_pairs(cp_group, weight_dtype):
    from determinism_utils import assert_bitwise, assert_replays

    group, device = cp_group
    world, rank = dist.get_world_size(group), dist.get_rank(group)
    rng = torch.Generator().manual_seed(20261208)

    def document(rows):
        def values(shape, dtype):
            return torch.randn(shape, generator=rng).to(device=device, dtype=dtype)

        return values((rows, 64, 128), torch.bfloat16), values((rows // 4, 1, 128), torch.bfloat16), values((rows, 64), weight_dtype)

    subject, neighbor, changed = (document(rows * world) for rows in (132, 28, 28))

    def select(documents):
        lengths = [len(q) for q, _, _ in documents]
        plan = dsa.prepare_selection_cp(tuple(accumulate(lengths, initial=0)), group=group, policy="zigzag", top_k_blocks=8, weight_dtype=weight_dtype)
        lo, hi = plan.source_offsets[rank : rank + 2]
        q, k, weights = (torch.cat(parts) for parts in zip(*documents))
        ws = torch.empty(plan.workspace_bytes, device=device, dtype=torch.uint8)
        ids, scores = dsa.selection_cp_forward(q[lo:hi], k, weights[lo:hi], plan=plan, workspace=ws, deterministic=True)
        # Slot order is unspecified. Keep each raw logit paired with its document-local ID.
        order = ids.argsort(dim=1)
        result = {}
        for name, local in (("ids", ids), ("scores", scores)):
            full = local.new_empty((sum(lengths), local.size(1)))
            dist.all_gather_into_tensor(full, local.gather(1, order), group=group)
            result[name] = full
        return result

    expected = assert_replays(lambda: select([subject]), allowed_inf={"scores": -torch.inf})
    for pack in ([neighbor, subject], [subject, neighbor], [changed, subject, subject]):
        actual = select(pack)
        start = 0
        for doc in pack:
            end = start + len(doc[0])
            if doc is subject:
                assert_bitwise({name: t[start:end] for name, t in actual.items()}, expected, "repacked document")
            start = end


def test_split_document_key_views(cp_group):
    group, device = cp_group
    # Each rank has two zigzag spans of the same document in separate native windows.
    rows = 64 * dist.get_world_size(group)
    plan = dsa.prepare_selection_cp((0, rows), group=group, policy="zigzag", top_k_blocks=8, candidate_budget_bytes=rows, device=device)
    assert len(plan.windows) >= 2
    assert all(name != "keys" for name, *_ in plan.buffers)
    assert all(key_rows == slice(0, rows // 4) for _, key_rows, *_ in plan.windows)


def test_prepare_rejections(cp_group):
    group, device = cp_group
    cu = (0, 4 * dist.get_world_size(group) + 16)
    for options, message in [
        ({"policy": "auto", "rank_domain_ids": [-1]}, "rank_domain_ids"),
        ({"candidate_budget_bytes": 4}, "one row"),
        ({"min_chunk_tokens": 3}, "multiple"),
        ({"max_tokens_per_rank": 1}, "max_tokens_per_rank"),
    ]:
        with pytest.raises(ValueError, match=message):
            dsa.prepare_selection_cp(cu, group=group, device=device, **options)
    with pytest.raises(ValueError, match="CPU tensor"):
        dsa.prepare_selection_cp(torch.tensor(cu, device=device), group=group)
