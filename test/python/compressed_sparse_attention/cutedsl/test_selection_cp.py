# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from itertools import accumulate
import os

import pytest
import torch
import torch.distributed as dist

from cudnn.ops import dsa
from cudnn.csa.selection_cp import _exchange
from cudnn.csa.selection_cp._layout import CsaCPSelectionPlan
from cudnn.csa.selection_cp._planner import THDSelectionCostModel, THDPlannerConfig, plan_thd_selection

pytestmark = pytest.mark.L0


def test_adaptive_layout():
    # With effectively free transport, a single long causal document should move.
    model = THDSelectionCostModel(
        candidate_ns=16, query_ns=0, span_us=0, bytes_per_query=20608, intra_node_gbps=1e6, inter_node_gbps=1e6, rank_node_ids=(0,) * 4
    )
    opts = dict(rank=0, world_size=4, top_k=512, policy="auto", cost_model=model)
    p = CsaCPSelectionPlan.from_cu_seqlens([0, 65536], **opts)
    assert p.policy != "contiguous"
    costs = dict(p.candidate_costs)
    assert costs["contiguous"] == 1.0
    assert 0 < costs[p.policy] < 1.0
    assert max(r.local_tokens for r in p.ranks) <= 2 * 16384
    p = CsaCPSelectionPlan.from_cu_seqlens([0, 16, 32, 48, 64], **opts)
    assert p.policy == "contiguous"
    free = CsaCPSelectionPlan.from_cu_seqlens([0, 65536], **{**opts, "cost_model": replace(model, candidate_ns=0)})
    assert free.candidate_costs == (("contiguous", 1.0),)
    with pytest.raises(ValueError, match="rank_domain_ids"):
        CsaCPSelectionPlan.from_cu_seqlens([0, 128], rank_domain_ids=[0] * 4, **opts)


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
    [((0,) * 8, "long-tail"), ((0, 0, 1, 1, 2, 2, 3, 3), "domain-long-tail"), ((0, 1) * 4, "contiguous")],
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
            assert lengths[doc] == 131072 and domains[dst] == domains[src]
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


@pytest.mark.parametrize(
    "tokens, expected", [(65536, "contiguous"), (393216, "rank-paired"), (412940, "rank-paired"), (412944, "zigzag"), (524288, "zigzag"), (524292, "zigzag")]
)
def test_single_document_auto_crossover(tokens, expected):
    args = dict(rank=3, world_size=8, top_k=512)
    plan = CsaCPSelectionPlan.from_cu_seqlens((0, tokens), policy="auto", rank_domain_ids=(0,) * 8, **args)
    assert plan.policy == expected
    if expected == "zigzag":
        fixed = CsaCPSelectionPlan.from_cu_seqlens((0, tokens), policy="zigzag", **args)
        assert (plan.ranks, plan.exchange, plan.selection) == (fixed.ranks, fixed.exchange, fixed.selection)
        costs = dict(plan.candidate_costs)
        assert costs["zigzag"] < 0.90 and costs["zigzag"] <= 1.05 * min(costs.values())
        unknown = CsaCPSelectionPlan.from_cu_seqlens((0, tokens), policy="auto", **args)
        assert unknown.policy != "zigzag"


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


@pytest.mark.parametrize(
    "lengths, policy, score, rows",
    [
        ([1 << 20], "selection-local-2x", 244.55018576379067, (131072,) * 8),
        ([16384] * 64, "contiguous", 3.7837525951213915, (131072,) * 8),
        ([512] * 512 + [262144, 524288], "selection-local-6x", 82.55985004323989, (218460, 218452, 109220, 109228, 87380, 87380, 109232, 109224)),
    ],
)
def test_calibrated_planner_parity(lengths, policy, score, rows):
    # Generated independently with cuLA #140 (8ceeabd), B300 CP8 profile and amortized setup.
    model = THDSelectionCostModel(
        candidate_ns=0.01381271460590644,
        query_ns=0,
        span_us=9.547858289905301,
        bytes_per_query=20608,
        rank_node_ids=(0,) * 8,
        intra_node_gbps=661.3111749180831,
        inter_node_gbps=661.3111749180831,
        packing_ns_per_query=28.482437529561206,
        exchange_us=185.84198535775175,
        peer_gbps=407.8016423963969,
        peer_startup_us=2.0219781415624504e-17,
        local_copy_gbps=3594.331337476197,
    )
    result = plan_thd_selection(
        tuple(accumulate(lengths, initial=0)), world_size=8, max_tokens_per_rank=262144, config=THDPlannerConfig(min_chunk_tokens=1024), cost_model=model
    )
    assert result.policy == policy
    assert tuple(r.local_tokens for r in result.ranks) == rows
    assert model.estimate_ms(result.ranks, block_size=4) == pytest.approx(score, rel=1e-12)
    baseline = CsaCPSelectionPlan.from_cu_seqlens(tuple(accumulate(lengths, initial=0)), rank=0, world_size=8, top_k=512, policy="contiguous")
    baseline_ms = model.estimate_ms(baseline.ranks, block_size=4)
    assert dict(result.candidate_costs)[policy] == pytest.approx(score / baseline_ms, rel=1e-12)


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
                counts = [sum((o + i + 1) // 4 for i in range(b - a)) for a, b, o in zip(w.cu_seqlens_q, w.cu_seqlens_q[1:], w.q_causal_offsets)]
                assert tuple(b - a for a, b in zip(w.candidate_offsets, w.candidate_offsets[1:])) == tuple(counts)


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
        if "RANK" in os.environ:
            dist.init_process_group("nccl", device_id=device)
        else:
            path = tmp_path_factory.mktemp("cp") / "rendezvous"
            dist.init_process_group("nccl", init_method=path.as_uri(), rank=0, world_size=1, device_id=device)
    group = dist.group.WORLD
    if dist.get_world_size() >= 4:
        for ranks in (list(range(0, dist.get_world_size(), 2)), list(range(1, dist.get_world_size(), 2))):
            subgroup = dist.new_group(ranks)
            if dist.get_rank() in ranks:
                group = subgroup
    yield group, device
    if owned:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "tiny,policy,weight_dtype,deterministic",
    [
        (True, "zigzag", torch.float32, False),
        (False, "zigzag", torch.bfloat16, True),
        (False, "contiguous", torch.float32, True),
        (False, "auto", torch.bfloat16, False),
        (False, "auto", torch.float32, False),
    ],
)
def test_selection_cp_reference(cp_group, tiny, policy, weight_dtype, deterministic):
    group, dev = cp_group
    rank, world = dist.get_rank(group), dist.get_world_size(group)
    cu = tuple(range(0, 4 * (world + 2), 4)) if tiny else (0, 12, 16, 4 * (world * 17 + 5))
    k = 8
    model = (
        dict(candidate_ns=10, query_ns=0, span_us=0, intra_node_gbps=100, inter_node_gbps=25, rank_node_ids=[0] * world)
        if policy == "auto" and weight_dtype == torch.bfloat16
        else None
    )
    plan = dsa.prepare_selection_cp(
        cu,
        group=group,
        top_k_blocks=k,
        weight_dtype=weight_dtype,
        policy=policy,
        cost_model=model,
        candidate_budget_bytes=cu[-1] + 256,
        max_tokens_per_rank=cu[-1],
    )
    if policy == "auto":
        assert plan.cost_source == ("calibrated" if model else "heuristic")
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
        _exchange(rows, routed, plan, scratch)
        spans = plan.layout.ranks[rank].spans
        expected = [r for s in spans for r in range(s.token_start, s.token_end)]
        assert routed.tolist() == expected
        assert torch.equal(_exchange(routed, torch.empty_like(rows), plan, scratch, reverse=True), rows)
    # Exactly representable dot products test both routing directions and raw logits.
    q = torch.zeros((hi - lo, 64, 128), device=dev, dtype=torch.bfloat16)
    q[:, 0, 0] = 1 + rows % 3
    weights = torch.zeros((hi - lo, 64), device=dev, dtype=weight_dtype)
    weights[:, 0] = 1 + (rows % 2)
    keys = torch.zeros((cu[-1] // 4, 1, 128), device=dev, dtype=torch.bfloat16)
    keys[:, 0, 0] = torch.arange(len(keys), device=dev) % 101 + 1
    saved = dsa.selection_cp_forward(q, keys, weights, plan=plan, workspace=ws, deterministic=deterministic)
    snapshot = tuple(x.clone() for x in saved)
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
