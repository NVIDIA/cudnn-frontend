# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-only checks of the reference routing of the hybrid MSA attention schedule (``msa_routing_reference``)."""

import math

import pytest
import torch

from msa.msa_reference import BLOCK_SIZE, build_layout, generate_block_ids, token_positions
from msa.msa_routing_reference import (
    ALPHA,
    BETA,
    GROUP_TOKENS,
    MAX_USERS,
    MIN_BOUND,
    MIN_DIVERTED,
    MIN_WINDOW_PAIRS,
    PACKED_WINDOWS,
    WINDOW_GROUPS,
    plan_routing,
)

SCALE = 128**-0.5


def _inputs(pattern, seed=3, num_kv_heads=2, **layout):
    cu_q, cu_k, frag, _, _ = build_layout(device="cpu", **layout)
    ids = generate_block_ids(cu_q, cu_k, frag, num_kv_heads, pattern=pattern, seed=seed)
    return ids, cu_q, cu_k, frag


def _brute_force(ids, cu_q, cu_k, frag, scale):
    """The routing rule with Python sets, one window at a time: {(kv head, token): diverted blocks} and the tiles."""
    _, _, _, pos = token_positions(cu_q, cu_k, frag)
    cu = cu_q.tolist()
    diverted, tiles, window = {}, [], 0
    for r in range(ids.shape[0]):
        window = 0
        for b in range(len(cu) - 1):
            packed = math.ceil((cu[b + 1] - cu[b]) / (GROUP_TOKENS * WINDOW_GROUPS)) >= PACKED_WINDOWS
            for t0 in range(cu[b], cu[b + 1], GROUP_TOKENS * WINDOW_GROUPS):
                t1 = min(t0 + GROUP_TOKENS * WINDOW_GROUPS, cu[b + 1])
                sel = {t: {i for i in ids[r, t].tolist() if 0 <= i <= int(pos[t]) // BLOCK_SIZE} if pos[t] >= 0 else set() for t in range(t0, t1)}
                groups = [list(range(g, min(g + GROUP_TOKENS, t1))) for g in range(t0, t1, GROUP_TOKENS)]
                cand = {}
                for gi, toks in enumerate(groups):
                    bound = max(0, int(pos[toks[0]])) // BLOCK_SIZE
                    for blk in set().union(*(sel[t] for t in toks)):
                        users = [t for t in toks if blk in sel[t]]
                        if len(users) <= MAX_USERS and blk < bound and bound >= MIN_BOUND and scale > 0:
                            cand[(gi, blk)] = users
                stats = {}
                for (gi, blk), users in cand.items():
                    u, n = stats.get(blk, (0, 0))
                    stats[blk] = (u + 1, n + len(users))
                chosen = {key for key in cand if packed or 20 * stats[key[1]][0] >= 32 * math.ceil(stats[key[1]][1] / GROUP_TOKENS) + 5 * stats[key[1]][1]}
                count = {}
                for gi, _ in chosen:
                    count[gi] = count.get(gi, 0) + 1
                chosen = {key for key in chosen if count[key[0]] >= MIN_DIVERTED}
                if sum(len(cand[key]) for key in chosen) < MIN_WINDOW_PAIRS:
                    chosen = set()
                for blk in sorted({blk for _, blk in chosen}):
                    toks = sorted(t for (gi, b2) in chosen if b2 == blk for t in cand[(gi, b2)])
                    for t in toks:
                        diverted.setdefault((r, t), []).append(blk)
                    tiles += [(r, window, blk, tuple(toks[i : i + GROUP_TOKENS])) for i in range(0, len(toks), GROUP_TOKENS)]
                window += 1
    return {key: sorted(v) for key, v in diverted.items()}, tiles


def _as_dict(plan):
    out = {}
    for r, t in (plan.diverted[:, :, 0] >= 0).nonzero().tolist():
        row = plan.diverted[r, t]
        out[(r, t)] = row[row >= 0].tolist()
    return out


CASES = {
    "b0p99_local_spread": dict(pattern="b0p99_local_spread", docs=[10000]),
    "random_pack": dict(pattern="random", docs=[700, 1, 129, 9500]),
    "b0p99_local_hot4_cp": dict(pattern="b0p99_local_hot4", cp_docs=[[12000, [[1, 130], [3000, 3001], [8500, 12000]]]]),
    "random_dead_rows": dict(pattern="random", docs=[10000], pad_anywhere=True, dead_row_ratio=0.1),
    "recent": dict(pattern="recent", docs=[10000]),
}


@pytest.mark.L0
@pytest.mark.parametrize("case", list(CASES))
def test_routing_matches_the_rule(case):
    """The vectorized routing equals a set-based implementation of the rule, and its records are consistent."""
    layout = dict(CASES[case])
    pattern = layout.pop("pattern")
    gen = {k: layout.pop(k) for k in ("pad_anywhere", "dead_row_ratio") if k in layout}
    cu_q, cu_k, frag, _, _ = build_layout(device="cpu", **layout)
    ids = generate_block_ids(cu_q, cu_k, frag, 2, pattern=pattern, seed=3, **gen)
    plan = plan_routing(ids, cu_q, cu_k, frag, SCALE)
    expected, tiles = _brute_force(ids, cu_q, cu_k, frag, SCALE)
    assert _as_dict(plan) == expected
    assert plan.tiles == tiles
    assert all(len(tokens) <= GROUP_TOKENS for *_, tokens in plan.tiles)
    assert sum(len(tokens) for *_, tokens in plan.tiles) == plan.pairs
    assert int((plan.diverted >= 0).sum(dim=2).max()) <= 15
    # Each group's union shrinks by the blocks it diverts, and a group diverts none or at least MIN_DIVERTED.
    moved = plan.union_before - plan.union_after
    assert bool(((moved == 0) | (moved >= MIN_DIVERTED)).all())
    assert plan.cost() <= plan.union_before.sum().item() + ALPHA * len(plan.tiles) + BETA * plan.pairs


@pytest.mark.L0
def test_low_sharing_selections_divert_and_high_sharing_ones_do_not():
    for pattern in ("recent", "first", "evenly_spaced", "b0p99_local_recent"):
        assert not plan_routing(*_inputs(pattern, docs=[16384]), SCALE).tiles, pattern
    for pattern in ("b0p99_local_spread", "b0p99_local_hot4", "random"):
        plan = plan_routing(*_inputs(pattern, docs=[16384]), SCALE)
        assert plan.tiles and plan.union_after.sum() < plan.union_before.sum(), pattern


def _lone_blocks(tokens, selecting=None):
    """One KV head, one fragment of ``tokens`` queries late in a long document: every token selects its own block and
    15 blocks no other token of its window selects (the first ``selecting`` tokens of each window only, if given)."""
    keys = 256 * 1024
    cu_q, cu_k, frag, _, _ = build_layout(cp_docs=[[keys, [[keys - tokens, keys]]]], device="cpu")
    pos = torch.arange(keys - tokens, keys)
    ids = torch.full((1, tokens, 16), -1, dtype=torch.int32)
    ids[0, :, 0] = (pos // BLOCK_SIZE).to(torch.int32)
    in_window = torch.arange(tokens) % (GROUP_TOKENS * WINDOW_GROUPS)
    lone = in_window.unsqueeze(1) * 15 + torch.arange(15)
    chosen = torch.ones(tokens, dtype=torch.bool) if selecting is None else in_window < selecting
    ids[0, :, 1:] = torch.where(chosen.unsqueeze(1), lone, -1).to(torch.int32)
    return ids, cu_q, cu_k, frag


@pytest.mark.L0
def test_lone_blocks_divert_only_in_segments_whose_tiles_pack():
    """A block only one token of the window selected costs a whole tile in a short segment (the tile holds no other
    window's pairs) and stays in the union; a segment of PACKED_WINDOWS windows diverts it."""
    window = GROUP_TOKENS * WINDOW_GROUPS
    short = plan_routing(*_lone_blocks((PACKED_WINDOWS - 1) * window), SCALE)
    assert not short.tiles
    long = plan_routing(*_lone_blocks(PACKED_WINDOWS * window), SCALE)
    assert long.pairs == PACKED_WINDOWS * window * 15


@pytest.mark.L0
def test_windows_with_few_diverted_pairs_keep_them():
    """A window keeps its diversions only when they move at least MIN_WINDOW_PAIRS pairs."""
    window = GROUP_TOKENS * WINDOW_GROUPS
    tokens = -(-MIN_WINDOW_PAIRS // 15)
    few = plan_routing(*_lone_blocks(PACKED_WINDOWS * window, selecting=tokens - 1), SCALE)
    assert not few.tiles
    enough = plan_routing(*_lone_blocks(PACKED_WINDOWS * window, selecting=tokens), SCALE)
    assert enough.pairs == PACKED_WINDOWS * tokens * 15


@pytest.mark.L0
def test_groups_that_see_few_blocks_divert_nothing():
    """Below position MIN_BOUND * 128 a group's union is a large part of what it can see: it keeps every block."""
    plan = plan_routing(*_inputs("random", docs=[16384]), SCALE)
    tokens = (plan.diverted[:, :, 0] >= 0).nonzero()[:, 1]
    assert tokens.numel() and int(tokens.min()) >= MIN_BOUND * BLOCK_SIZE


@pytest.mark.L0
def test_nonpositive_scale_diverts_nothing():
    inputs = _inputs("random", docs=[10000])
    for scale in (0.0, -SCALE):
        plan = plan_routing(*inputs, scale)
        assert not plan.tiles and torch.equal(plan.union_before, plan.union_after)


@pytest.mark.L0
def test_duplicate_ids_count_once():
    ids, cu_q, cu_k, frag = _inputs("random", docs=[10000])
    duplicated = ids.clone()
    duplicated[:, :, 15] = torch.where(ids[:, :, 15] >= 0, ids[:, :, 0], ids[:, :, 15])
    reference = ids.clone()
    reference[:, :, 15] = torch.where(ids[:, :, 15] >= 0, -1, ids[:, :, 15])
    a, b = plan_routing(duplicated, cu_q, cu_k, frag, SCALE), plan_routing(reference, cu_q, cu_k, frag, SCALE)
    assert torch.equal(a.diverted, b.diverted) and a.tiles == b.tiles and torch.equal(a.union_after, b.union_after)


@pytest.mark.L0
def test_routing_of_a_document_does_not_depend_on_the_pack():
    docs = [9000, 129, 10000]
    ids, cu_q, cu_k, frag = _inputs("random", docs=docs)
    packed = plan_routing(ids, cu_q, cu_k, frag, SCALE)
    start = 0
    for n in docs:
        alone = plan_routing(*_inputs_slice(ids, start, n), SCALE)
        assert torch.equal(alone.diverted, packed.diverted[:, start : start + n])
        start += n


def _inputs_slice(ids, start, n):
    cu_q, cu_k, frag, _, _ = build_layout(docs=[n], device="cpu")
    return ids[:, start : start + n], cu_q, cu_k, frag
