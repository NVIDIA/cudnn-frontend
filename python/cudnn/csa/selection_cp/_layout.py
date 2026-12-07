# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Prepared CSA indexer selection with adaptive CP routing and inverse mapping."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from ._heuristic import choose_layout
from ._metadata import as_boundaries, balanced_shards
from ._routing import THDRedistributionPlan
from ._planner import (
    THDPlannerConfig,
    THDRankLayout,
    THDSelectionCostModel,
    THDSpan,
    plan_thd_selection,
    zigzag_thd_layout,
)
from ._windows import DsaSelectionPlan


@dataclass(frozen=True, slots=True)
class CsaCPSelectionPlan:
    """Host-only selection plan for one rank of a packed THD batch.

    Source tokens are contiguous, balanced in complete pooling blocks. All
    ranks must use identical global boundaries, policy, capacity and costs.
    Documents must be block-aligned; selection destinations may be empty.
    No CUDA metadata is read, hardware probed, or process group accessed here.
    Build once per packed layout and reuse across compatible CSA layers;
    the plan contains no activations or selected block IDs.
    """

    global_cu_seqlens: tuple[int, ...]
    source_offsets: tuple[int, ...]
    ranks: tuple[THDRankLayout, ...]
    policy: str
    candidate_costs: tuple[tuple[str, float], ...]
    top_k: int
    block_size: int
    exchange: THDRedistributionPlan
    selection: DsaSelectionPlan | None
    key_ranges: tuple[tuple[int, int], ...]
    cost_model: THDSelectionCostModel | None

    @classmethod
    def from_cu_seqlens(
        cls,
        global_cu_seqlens: torch.Tensor | Sequence[int],
        *,
        rank: int,
        world_size: int,
        top_k: int,
        policy: str = "auto",
        cost_model: THDSelectionCostModel | None = None,
        rank_domain_ids: Sequence[int] | None = None,
        weight_bytes: int = 2,
        max_tokens_per_rank: int | None = None,
        config: THDPlannerConfig | None = None,
        candidate_budget_bytes: int = 512 << 20,
    ) -> CsaCPSelectionPlan:
        """Choose a layout, then prepare native selection-window metadata.

        ``auto`` uses a topology heuristic or caller-supplied calibrated costs. Fixed ``contiguous``
        and complete per-document ``zigzag`` policies need no cost model.
        The default destination row cap is twice the largest source shard;
        it is separate from the native compact-logit scratch budget.
        """
        for name, value, minimum in (("world_size", world_size, 1), ("rank", rank, 0), ("top_k", top_k, 1)):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if rank >= world_size or top_k > 2048:
            raise ValueError("rank must be below world_size and top_k must be <= 2048")
        config = THDPlannerConfig() if config is None else config
        if not isinstance(config, THDPlannerConfig):
            raise TypeError("config must be a THDPlannerConfig")
        block = config.block_size
        if isinstance(block, bool) or not isinstance(block, int) or block < 1:
            raise ValueError("config.block_size must be a positive integer")
        if policy not in ("contiguous", "zigzag", "auto"):
            raise ValueError("policy must be contiguous, zigzag, or auto")
        if cost_model is not None and not isinstance(cost_model, THDSelectionCostModel):
            raise TypeError("cost_model must be a THDSelectionCostModel")
        if cost_model is not None and len(cost_model.rank_node_ids) != world_size:
            raise ValueError("cost-model node map must match the process-group size")
        if rank_domain_ids is not None:
            if cost_model is not None or policy != "auto":
                raise ValueError("rank_domain_ids applies only to auto without a calibrated cost_model")
            if not isinstance(rank_domain_ids, Sequence) or len(rank_domain_ids) != world_size or any(type(d) is not int or d < 0 for d in rank_domain_ids):
                raise ValueError("rank_domain_ids must contain one nonnegative host integer per group rank")
        if candidate_budget_bytes is not None and (
            isinstance(candidate_budget_bytes, bool) or not isinstance(candidate_budget_bytes, int) or candidate_budget_bytes < 4
        ):
            raise ValueError("candidate_budget_bytes must hold at least one FP32 element")
        cu = as_boundaries(global_cu_seqlens, name="global_cu_seqlens")
        if cu[-1] >= 2**31 or any(x % block for x in cu):
            raise ValueError("document boundaries must be block-aligned and fit int32")
        offsets = tuple(x * block for x in balanced_shards(cu[-1] // block, world_size))
        source_cap = max(z - a for a, z in zip(offsets, offsets[1:]))
        cap = 2 * source_cap if max_tokens_per_rank is None else max_tokens_per_rank
        if isinstance(cap, bool) or not isinstance(cap, int) or cap < source_cap or cap % block:
            raise ValueError("max_tokens_per_rank must be block-aligned and fit every source shard")
        costs = ()
        if policy == "auto" and cost_model is not None:
            planned = plan_thd_selection(cu, world_size=world_size, max_tokens_per_rank=cap, cost_model=cost_model, config=config)
            ranks, policy, costs = planned.ranks, planned.policy, planned.candidate_costs
        elif policy == "zigzag":
            ranks = zigzag_thd_layout(cu, world_size=world_size, block_size=block)
        else:
            ranks = tuple(
                THDRankLayout(
                    owner,
                    tuple(
                        THDSpan(seq, max(left, a), min(right, z), a, z, owner)
                        for seq in range(bisect_right(cu, left) - 1, bisect_left(cu, right))
                        for a, z in (cu[seq : seq + 2],)
                    ),
                )
                for owner, (left, right) in enumerate(zip(offsets, offsets[1:]))
            )
            if policy == "auto":
                # Without a topology hint price every off-rank transfer as cross-domain.
                domains = tuple(range(world_size)) if rank_domain_ids is None else tuple(rank_domain_ids)
                payload = 64 * (128 * 2 + weight_bytes) + 8 * top_k
                planned = choose_layout(ranks, cu, offsets, domains, payload, top_k, config, cap)
                ranks, policy, costs = planned.ranks, planned.policy, planned.candidate_costs
        if any(r.local_tokens > cap for r in ranks):
            raise ValueError("selected layout exceeds max_tokens_per_rank")
        local = ranks[rank]
        ranges = tuple((s.sequence_start // block, s.sequence_end // block) for s in local.spans)
        prefix = [0]
        for a, z in ranges:
            prefix.append(prefix[-1] + z - a)
        native = None
        if local.local_tokens:
            native = DsaSelectionPlan.from_cu_seqlens(
                local.local_cu_seqlens,
                prefix,
                top_k=top_k,
                block_size=block,
                q_causal_offsets=local.causal_offsets,
                candidate_budget_bytes=candidate_budget_bytes,
            )
        return cls(
            cu,
            offsets,
            ranks,
            policy,
            costs,
            top_k,
            block,
            THDRedistributionPlan.build(ranks, offsets, rank),
            native,
            ranges,
            cost_model,
        )
