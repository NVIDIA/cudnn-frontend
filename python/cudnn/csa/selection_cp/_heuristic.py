# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Profile-free CP layout search. All scores are in units of causal query/block pairs."""

from collections import defaultdict
from dataclasses import replace

from ._planner import THDLayoutPlan, THDRankLayout, _append_zigzag, _candidate_work, _source_intersections, zigzag_thd_layout

_LOCAL_BYTE_COST = 0.25
_REMOTE_BYTE_COST = 2
_PEER_STARTUP = 1 << 19


def _work(layout, block_size, top_k):
    # Include query/output processing even when few compressed blocks are visible.
    return sum(_candidate_work(s.causal_offset, s.tokens, block_size) + top_k * s.tokens for s in layout.spans)


def _pair_ranks(source, work, groups, config):
    """Swap the trailing half of long spans between light and heavy source ranks."""
    spans = [[] for _ in source]
    block = config.block_size
    partner = list(range(len(source)))
    for group in groups:
        ordered = sorted(group, key=lambda r: (work[r], r))
        for rank, peer in zip(ordered, reversed(ordered)):
            if work[rank] != work[peer]:
                partner[rank] = peer
    for layout in source:
        rank, peer = layout.rank, partner[layout.rank]
        for span in layout.spans:
            split = span.token_start + (span.tokens // (2 * block)) * block
            if (
                rank == peer
                or span.sequence_end - span.sequence_start < 2 * config.min_split_tokens
                or min(split - span.token_start, span.token_end - split) < max(block, config.min_chunk_tokens)
            ):
                spans[rank].append(span)
            else:
                spans[rank].append(replace(span, token_end=split))
                spans[peer].append(replace(span, token_start=split, owner=peer))
    return tuple(THDRankLayout(r, tuple(sorted(parts, key=lambda s: s.token_start))) for r, parts in enumerate(spans))


def _suffix_rows(span, budget, capacity, block, top_k, floor):
    """Largest aligned suffix within the receiver's work and row budgets."""
    lo, hi = 0, min(span.tokens, capacity) // block
    end = span.causal_offset + span.tokens
    while lo < hi:
        mid = (lo + hi + 1) // 2
        rows = mid * block
        if _candidate_work(end - rows, rows, block) + rows * top_k <= budget:
            lo = mid
        else:
            hi = mid - 1
    rows = lo * block
    if rows < span.tokens:
        rows = min(rows, span.tokens - floor)
        if rows < floor:
            return 0
    return rows


def _balance_long_tails(source, work, groups, config, top_k, capacity):
    """Move expensive suffixes from overloaded source ranks to underloaded peers."""
    spans = [[] for _ in source]
    block = config.block_size
    floor = max(block, config.min_chunk_tokens)
    for group in groups:
        mean = sum(work[r] for r in group) // len(group)
        deficit = {r: mean - work[r] for r in group if work[r] < mean}
        room = {r: capacity - source[r].local_tokens for r in deficit}
        for rank in sorted(group, key=work.__getitem__, reverse=True):
            excess = work[rank] - mean
            movable = []
            for span in source[rank].spans:
                if excess > 0 and span.sequence_end - span.sequence_start >= 2 * config.min_split_tokens:
                    movable.append(span)
                else:
                    spans[rank].append(span)
            # Later causal positions provide the most work relief per row moved.
            for span in sorted(movable, key=lambda s: s.causal_offset + s.tokens, reverse=True):
                for dst in sorted(deficit, key=deficit.__getitem__, reverse=True):
                    budget = min(excess, deficit[dst])
                    if budget <= 0:
                        break
                    rows = _suffix_rows(span, budget, room[dst], block, top_k, floor)
                    if not rows:
                        continue
                    split = span.token_end - rows
                    moved = _candidate_work(split - span.sequence_start, rows, block) + rows * top_k
                    spans[dst].append(replace(span, token_start=split, owner=dst))
                    excess -= moved
                    deficit[dst] -= moved
                    room[dst] -= rows
                    if split == span.token_start:
                        span = None
                        break
                    span = replace(span, token_end=split)
                if span is not None:
                    spans[rank].append(span)
    return tuple(THDRankLayout(r, tuple(sorted(parts, key=lambda s: s.token_start))) for r, parts in enumerate(spans))


def _mixed_zigzag(source, cu, config):
    """Stripe dominant documents evenly across ranks and retain shorter source spans."""
    world = len(source)
    floor = max(config.min_chunk_tokens, config.block_size)
    threshold = max(2 * config.min_split_tokens, 2 * world * floor)
    long_docs = {i for i, (start, end) in enumerate(zip(cu, cu[1:])) if end - start >= threshold}
    if not long_docs or len(long_docs) * world > 4 * (world + len(cu) - 1):
        return None
    retained = cu[-1] - sum(cu[i + 1] - cu[i] for i in long_docs)
    spans = [[s for s in rank.spans if s.sequence not in long_docs] for rank in source]
    for i in sorted(long_docs):
        _append_zigzag(spans, i, cu[i], cu[i + 1], config.block_size)
    name = "long-zigzag" if retained else "zigzag"
    return name, tuple(THDRankLayout(i, tuple(sorted(parts, key=lambda s: s.token_start))) for i, parts in enumerate(spans))


def _routing_cost(ranks, offsets, domains, payload, domain_sizes):
    # Relative penalties in candidate-equivalent units. Count the busiest endpoint
    # in each direction and aggregate traffic sharing a domain's external links.
    kept = [0] * len(ranks)
    outgoing, incoming = [0] * len(ranks), [0] * len(ranks)
    cross_out, cross_in = [0] * len(ranks), [0] * len(ranks)
    domain_out, domain_in = defaultdict(int), defaultdict(int)
    peers_out, peers_in = [set() for _ in ranks], [set() for _ in ranks]
    for layout in ranks:
        dst = layout.rank
        for span in layout.spans:
            for src, rows in _source_intersections(span, offsets):
                if src == dst:
                    kept[dst] += rows
                    continue
                cross_domain = domains[src] != domains[dst]
                units = rows * payload
                outgoing[src] += units
                incoming[dst] += units
                peers_out[src].add(dst)
                peers_in[dst].add(src)
                if cross_domain:
                    cross_out[src] += units
                    cross_in[dst] += units
                    domain_out[domains[src]] += units
                    domain_in[domains[dst]] += units
    peer_count = max(map(len, peers_out + peers_in))
    if not peer_count:
        return 0, 0.0
    # Charge every endpoint for the routed payload. Model external bandwidth
    # per participating rank in the declared domain; an uneven sender still
    # pays the endpoint charge. Singleton (including unknown) domains share
    # no links with peers and retain the full external penalty.
    external = max(
        (
            max(domain_out.get(d, 0), domain_in.get(d, 0)) * (_REMOTE_BYTE_COST if size == 1 else 2 * _LOCAL_BYTE_COST) / size
            for d, size in domain_sizes.items()
        ),
        default=0,
    )
    # A domain average can hide a single rank carrying most of the external
    # payload. Its traffic has to pass its own endpoint in either direction.
    external = max(external, 2 * _LOCAL_BYTE_COST * max(max(cross_out), max(cross_in)))
    # When most rows are retained, only peer payload has to be packed; local
    # copies use device memory bandwidth. Fragmented routes may need staging.
    staged = transfer = 0
    for rank, a, b, local, sent, received in zip(ranks, offsets, offsets[1:], kept, outgoing, incoming):
        rows = max(b - a, rank.local_tokens)
        sparse = local > 0 and 2 * local >= rows
        # Sparse routes exchange peer rows directly or pack only the selected
        # ranges. Dense routes permute and stage the entire shard.
        endpoint = max(sent, received) * _LOCAL_BYTE_COST
        transfer = max(transfer, endpoint / 2 if sparse else endpoint)
        staged = max(staged, rows - local + local / 8 if sparse else rows)
    # An idle rank prevents group-wide batched P2P. Reserve a shard copy
    # for staging through the split-size collective on multi-domain jobs.
    if len(domain_sizes) > 1 and any(not sent and not received for sent, received in zip(outgoing, incoming)):
        transfer += _LOCAL_BYTE_COST * payload * max(b - a for a, b in zip(offsets, offsets[1:]))
    # A half-pack exchange (as in global rank pairing) pays the full
    # uncertainty margin. Scale the guard down for sparse external edges.
    exposure = min(1.0, 2 * sum(domain_out.values()) / (offsets[-1] * payload))
    return transfer + external + staged * payload / 8 + (1 << 23) + peer_count * _PEER_STARTUP, exposure


def choose_layout(source, cu, offsets, domains, payload, top_k, config, capacity):
    """Compare source, domain-paired, globally paired and per-document zigzag layouts."""
    world = len(source)
    work = [_work(r, config.block_size, top_k) for r in source]
    baseline = max(work)
    scores = [("contiguous", 1.0)]
    # Leave headroom for communication jitter around the short-context crossover.
    migration_limit = 0.90
    groups = defaultdict(list)
    for rank, domain in enumerate(domains):
        groups[domain].append(rank)
    mean_work = sum(work) / world
    domain_peak = max(sum(work[r] for r in group) / len(group) for group in groups.values())
    domain_skew = mean_work < migration_limit * domain_peak
    # Mixed packs can move just a suffix. Pairing a single document on
    # skewed domains sends entire half-shards in each direction.
    byte_cost = _REMOTE_BYTE_COST if len(cu) == 2 and domain_skew else _LOCAL_BYTE_COST
    copy_allowance = byte_cost * payload * max(r.local_tokens for r in source) if len(groups) > 1 else 0
    if mean_work + copy_allowance >= migration_limit * baseline:
        return THDLayoutPlan("contiguous", source, tuple(scores))

    domain_sizes = {domain: len(peers) for domain, peers in groups.items()}
    mixed_long = len(cu) > 2 and any(b - a >= 2 * config.min_split_tokens for a, b in zip(cu, cu[1:]))

    def candidates():
        if 1 < len(groups) < world:
            yield "domain-paired", _pair_ranks(source, work, groups.values(), config)
        yield "rank-paired", _pair_ranks(source, work, [range(world)], config)
        if mixed_long:
            if 1 < len(groups) < world:
                yield "domain-long-tail", _balance_long_tails(source, work, groups.values(), config, top_k, capacity)
            yield "long-tail", _balance_long_tails(source, work, [range(world)], config, top_k, capacity)
        # Avoid O(documents * CP) construction for packs dominated by short docs.
        if (len(cu) - 1) * world <= 4 * (world + len(cu) - 1):
            zigzag = zigzag_thd_layout(cu, world_size=world, block_size=config.block_size)
            if config.min_chunk_tokens:
                original = {(s.token_start, s.token_end) for rank in source for s in rank.spans}
                if any(s.tokens < config.min_chunk_tokens and (s.token_start, s.token_end) not in original for rank in zigzag for s in rank.spans):
                    return
            yield "zigzag", zigzag

    # If work is already balanced between domains, require the full migration
    # margin before adding external traffic. A skewed domain has no local
    # way to share its excess work, so allow the smaller cross-domain margin.
    domain_margin = 0.05 if domain_skew else 1 - migration_limit
    local_best = (1.0, "contiguous", source)
    cross_candidates = []
    single_doc_zigzag = None
    for name, ranks in candidates():
        if ranks == source or any(rank.local_tokens > capacity for rank in ranks):
            continue
        compute = max(_work(r, config.block_size, top_k) for r in ranks)
        route, exposure = _routing_cost(ranks, offsets, domains, payload, domain_sizes)
        cost = (compute + route) / baseline
        scores.append((name, cost))
        if cost >= migration_limit:
            continue
        if name == "zigzag" and len(cu) == 2:
            single_doc_zigzag = (cost, name, ranks, exposure)
        if exposure:
            cross_candidates.append((cost, name, ranks, exposure))
        elif cost < local_best[0]:
            local_best = (cost, name, ranks)
    chosen = local_best
    for cost, name, ranks, exposure in cross_candidates:
        if cost < chosen[0] and cost < (1 - domain_margin * exposure) * local_best[0]:
            chosen = cost, name, ranks
    # Pairing retains about half a source shard. For a single document, compare
    # the extra half-shard and peer startups of canonical zigzag with mean
    # causal work. This length gate is smooth across block/shard remainders.
    # The actual layout scores still guard irregular splits and domain traffic.
    if single_doc_zigzag is not None:
        cost, name, ranks, exposure = single_doc_zigzag
        extra_route = cu[-1] * payload * _LOCAL_BYTE_COST / (2 * world) + min(3, world - 1) * _PEER_STARTUP
        domain_ok = not exposure or cost < (1 - domain_margin * exposure) * local_best[0]
        if domain_ok and cost <= 1.05 * chosen[0] and extra_route <= 0.05 * sum(work) / world:
            chosen = cost, name, ranks
    # Moving only suffixes can equalize causal pair counts while leaving early
    # and late rows on different ranks. For compute-heavy mixed packs, allow
    # balanced early/late pieces the same margin reserved for migration jitter.
    if len(groups) < world and mixed_long:
        candidate = _mixed_zigzag(source, cu, config)
        if candidate is not None:
            name, ranks = candidate
            if all(r.local_tokens <= capacity for r in ranks):
                cost = dict(scores).get(name)
                route, exposure = _routing_cost(ranks, offsets, domains, payload, domain_sizes)
                if cost is None:
                    cost = (max(_work(r, config.block_size, top_k) for r in ranks) + route) / baseline
                    scores.append((name, cost))
                premium = (1 - migration_limit) * sum(work) / (world * baseline)
                if cost < migration_limit and cost <= chosen[0] + premium and (not exposure or cost < (1 - domain_margin * exposure) * local_best[0]):
                    chosen = cost, name, ranks
    return THDLayoutPlan(chosen[1], chosen[2], tuple(scores))
