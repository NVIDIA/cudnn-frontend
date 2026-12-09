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


def _mixed_zigzag(source, cu, offsets, config):
    """Stripe dominant documents evenly across ranks and retain shorter source spans."""
    world = len(source)
    floor = max(config.min_chunk_tokens, config.block_size)
    threshold = max(2 * config.min_split_tokens, 2 * world * floor)
    long_docs = {i for i, (start, end) in enumerate(zip(cu, cu[1:])) if end - start >= threshold}
    if not long_docs or len(long_docs) * world > 4 * (world + len(cu) - 1):
        return None
    retained = cu[-1] - sum(cu[i + 1] - cu[i] for i in long_docs)
    # When several long documents share the pack, a full source shard of
    # retained rows can dominate a receiver. Let suffix balancing handle it.
    if len(long_docs) > 1 and retained > max(b - a for a, b in zip(offsets, offsets[1:])):
        return None
    spans = [[s for s in rank.spans if s.sequence not in long_docs] for rank in source]
    for i in sorted(long_docs):
        _append_zigzag(spans, i, cu[i], cu[i + 1], config.block_size)
    name = "long-zigzag" if retained else "zigzag"
    return name, tuple(THDRankLayout(i, tuple(sorted(parts, key=lambda s: s.token_start))) for i, parts in enumerate(spans))


def _routing_cost(ranks, offsets, domains, payload):
    # Relative penalties in candidate-equivalent units. Count the busiest endpoint
    # in each direction and aggregate traffic sharing a domain's external links.
    outgoing, incoming = [0] * len(ranks), [0] * len(ranks)
    domain_out, domain_in = defaultdict(int), defaultdict(int)
    peers_out, peers_in = [set() for _ in ranks], [set() for _ in ranks]
    for layout in ranks:
        dst = layout.rank
        for span in layout.spans:
            for src, rows in _source_intersections(span, offsets):
                if src == dst:
                    continue
                cross_domain = domains[src] != domains[dst]
                # Charge one candidate per four local bytes or two per remote byte.
                units = rows * payload * (_REMOTE_BYTE_COST if cross_domain else _LOCAL_BYTE_COST)
                outgoing[src] += units
                incoming[dst] += units
                peers_out[src].add(dst)
                peers_in[dst].add(src)
                if cross_domain:
                    domain_out[domains[src]] += rows * payload
                    domain_in[domains[dst]] += rows * payload
    peer_count = max(map(len, peers_out + peers_in))
    if not peer_count:
        return 0, False
    transfer = max(max(outgoing), max(incoming), max(domain_out.values(), default=0), max(domain_in.values(), default=0))
    # Even retained rows can be staged by a nonidentity collective.
    staged = max(max(b - a, rank.local_tokens) for rank, a, b in zip(ranks, offsets, offsets[1:]))
    return transfer + staged * payload / 8 + (1 << 23) + peer_count * _PEER_STARTUP, bool(domain_out)


def choose_layout(source, cu, offsets, domains, payload, top_k, config, capacity):
    """Compare source, domain-paired, globally paired and per-document zigzag layouts."""
    world = len(source)
    work = [_work(r, config.block_size, top_k) for r in source]
    baseline = max(work)
    scores = [("contiguous", 1.0)]
    # Leave headroom for communication jitter around the short-context crossover.
    migration_limit = 0.90
    # Even perfect compute balance could not clear the migration threshold.
    if sum(work) >= migration_limit * baseline * world:
        return THDLayoutPlan("contiguous", source, tuple(scores))

    groups = defaultdict(list)
    for rank, domain in enumerate(domains):
        groups[domain].append(rank)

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

    local_best = (1.0, "contiguous", source)
    cross_best = None
    single_doc_zigzag = None
    for name, ranks in candidates():
        if ranks == source or any(rank.local_tokens > capacity for rank in ranks):
            continue
        compute = max(_work(r, config.block_size, top_k) for r in ranks)
        route, crosses_domains = _routing_cost(ranks, offsets, domains, payload)
        cost = (compute + route) / baseline
        scores.append((name, cost))
        if cost >= migration_limit:
            continue
        if name == "zigzag" and len(cu) == 2:
            single_doc_zigzag = (cost, name, ranks, crosses_domains)
        if crosses_domains:
            if cross_best is None or cost < cross_best[0]:
                cross_best = (cost, name, ranks)
        elif cost < local_best[0]:
            local_best = (cost, name, ranks)
    # A marginal advantage over a local alternative does not warrant inter-domain traffic.
    chosen = cross_best if cross_best is not None and cross_best[0] < 0.95 * local_best[0] else local_best
    # Pairing retains about half a source shard. For a single document, compare
    # the extra half-shard and peer startups of canonical zigzag with mean
    # causal work. This length gate is smooth across block/shard remainders.
    # The actual layout scores still guard irregular splits and domain traffic.
    if single_doc_zigzag is not None:
        cost, name, ranks, crosses_domains = single_doc_zigzag
        byte_cost = _REMOTE_BYTE_COST if crosses_domains else _LOCAL_BYTE_COST
        extra_route = cu[-1] * payload * byte_cost / (2 * world) + min(3, world - 1) * _PEER_STARTUP
        domain_ok = not crosses_domains or cost < 0.95 * local_best[0]
        if domain_ok and cost <= 1.05 * chosen[0] and extra_route <= 0.05 * sum(work) / world:
            chosen = cost, name, ranks
    # Moving only suffixes can equalize causal pair counts while leaving early
    # and late rows on different ranks. For compute-heavy mixed packs, allow
    # balanced early/late pieces the same margin reserved for migration jitter.
    if len(groups) == 1 and chosen[1] == "long-tail":
        candidate = _mixed_zigzag(source, cu, offsets, config)
        if candidate is not None:
            name, ranks = candidate
            if all(r.local_tokens <= capacity for r in ranks):
                cost = dict(scores).get(name)
                if cost is None:
                    route, _ = _routing_cost(ranks, offsets, domains, payload)
                    cost = (max(_work(r, config.block_size, top_k) for r in ranks) + route) / baseline
                    scores.append((name, cost))
                premium = (1 - migration_limit) * sum(work) / (world * baseline)
                if cost < migration_limit and cost <= chosen[0] + premium:
                    chosen = cost, name, ranks
    return THDLayoutPlan(chosen[1], chosen[2], tuple(scores))
