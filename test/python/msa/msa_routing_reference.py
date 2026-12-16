# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reference routing of the hybrid MSA attention schedule: which (token, block) pairs leave the query-outer union
walk for key-outer gather tiles.

The attention kernel walks, per 8-token group and KV head, the union of the blocks the group's tokens selected; its
time grows with the union. A block that few tokens of each group selected but many groups of a window selected is
cheaper to compute once per block for those tokens (a gather tile of up to 8 tokens) and merge as a partial result.

Definitions, per segment and KV head (``block_ids`` and positions as in ``msa_reference``):

* Groups are 8 consecutive tokens anchored at the segment's first token; windows are 16 consecutive groups (128
  tokens), also anchored at the segment start. Routing reads only a window's own selections, so a token's routing
  does not depend on other segments of the pack.
* A token's selection is its ids in ``[0, pos // 128]`` (``pos >= 0``), each id once.
* A block is a candidate in a group when at most ``MAX_USERS`` of the group's tokens selected it and it lies before
  the own block of the group's first token (``block < pos_first // 128``), so every key of it is visible to every
  token of the group and no token's own block is ever a candidate, and that token sees at least ``MIN_BOUND`` blocks
  (``pos_first // 128 >= MIN_BOUND``).
* In a segment of at least ``PACKED_WINDOWS`` windows every candidate is diverted. In a shorter one a block is
  diverted in a window when ``20 * users >= 32 * ceil(n / 8) + 5 * n``, with ``users`` the window's groups where it is
  a candidate and ``n`` their tokens that selected it: keeping it costs one union step per group, diverting it
  ``ALPHA = 1.6`` steps per gather tile and ``BETA = 0.25`` steps per partial result written and merged.
* A group keeps its diversions only when it diverts at least ``MIN_DIVERTED`` blocks, and a window only when its
  groups' kept diversions move at least ``MIN_WINDOW_PAIRS`` pairs; otherwise the candidates stay in the unions.
* Tiles list, per window and KV head, the diverted blocks ascending, each with its tokens ascending, at most 8 per
  tile. A token's diverted blocks, ascending, are ranks ``0 .. k - 1`` (``k <= 15``).
* No block is diverted when ``softmax_scale <= 0``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from cudnn.msa.frost.sm100.attention import route as kernel_route
from msa.msa_reference import BLOCK_SIZE, token_positions

GROUP_TOKENS = 8
WINDOW_GROUPS = 16
# The routing's thresholds and window rule are the kernel's own; the oracle reimplements how they are applied.
MAX_USERS = kernel_route._MAX_USERS
MIN_BOUND = kernel_route._MIN_BOUND
MIN_DIVERTED = kernel_route._MIN_DIVERTED
PACKED_WINDOWS = kernel_route._PACKED_WINDOWS
MIN_WINDOW_PAIRS = kernel_route._MIN_WINDOW_PAIRS
ALPHA = 1.6
BETA = 0.25


@dataclass
class RoutingPlan:
    """Routing of one ``sparse_attention_forward`` call.

    ``union_before`` / ``union_after``: ``[H_kv, G]`` union sizes per group (groups numbered segment by segment, as the
    kernel numbers them) without and with diversion. ``diverted``: ``[H_kv, T_q, 15]`` int32, each token's diverted
    blocks ascending, then ``-1``. ``tiles``: ``(kv_head, window, block, tokens)`` tuples, windows numbered segment by
    segment, in (kv head, window, block, first token) order.
    """

    union_before: torch.Tensor
    union_after: torch.Tensor
    diverted: torch.Tensor
    tiles: list = field(default_factory=list)

    @property
    def pairs(self) -> int:
        """Diverted (token, KV head, block) pairs."""
        return int((self.diverted >= 0).sum().item())

    def cost(self, alpha: float = ALPHA, beta: float = BETA) -> float:
        """Modelled work in union block steps: the walked unions, the gather tiles and the partial results."""
        return float(self.union_after.sum().item()) + alpha * len(self.tiles) + beta * self.pairs


def _segment_groups(cu_seqlens_q: torch.Tensor):
    """Per segment: (first token, end token, first global group, first global window)."""
    cu = cu_seqlens_q.long().tolist()
    out, groups, windows = [], 0, 0
    for b in range(len(cu) - 1):
        q0, q1 = cu[b], cu[b + 1]
        out.append((q0, q1, groups, windows))
        n = q1 - q0
        groups += -(-n // GROUP_TOKENS)
        windows += -(-n // (GROUP_TOKENS * WINDOW_GROUPS))
    return out, groups


def divert(users: torch.Tensor, n: torch.Tensor, packed: bool) -> torch.Tensor:
    """The block rule: every candidate in a ``packed`` segment, else ``20 * users >= 32 * ceil(n / 8) + 5 * n``."""
    return kernel_route._diverts(users, n, packed)


@torch.no_grad()
def plan_routing(
    block_ids: torch.Tensor, cu_seqlens_q: torch.Tensor, cu_seqlens_k: torch.Tensor, fragment_indices: torch.Tensor, softmax_scale: float
) -> RoutingPlan:
    """The routing the hybrid schedule computes for these selections (see the module docstring)."""
    ids_all = block_ids.long().cpu()
    h_kv, t_q, slots = ids_all.shape
    _, _, _, pos_all = token_positions(cu_seqlens_q.cpu(), cu_seqlens_k.cpu(), fragment_indices.cpu())
    segments, n_groups = _segment_groups(cu_seqlens_q)
    union_before = torch.zeros((h_kv, n_groups), dtype=torch.int64)
    union_after = torch.zeros((h_kv, n_groups), dtype=torch.int64)
    diverted = torch.full((h_kv, t_q, slots - 1), -1, dtype=torch.int32)
    tiles = []
    window_tokens = GROUP_TOKENS * WINDOW_GROUPS
    for r in range(h_kv):
        for q0, q1, group0, window0 in segments:
            packed = -(-(q1 - q0) // window_tokens) >= PACKED_WINDOWS
            for w, t0 in enumerate(range(q0, q1, window_tokens)):
                t1 = min(t0 + window_tokens, q1)
                pos = pos_all[t0:t1]
                ids = ids_all[r, t0:t1]
                ok = (ids >= 0) & (ids <= torch.div(pos, BLOCK_SIZE, rounding_mode="floor").unsqueeze(1)) & (pos >= 0).unsqueeze(1)
                tok = torch.arange(t1 - t0).unsqueeze(1).expand_as(ids)[ok]
                blk = ids[ok]
                if blk.numel() == 0:
                    continue
                span = int(blk.max().item()) + 1
                pair = torch.unique(tok * span + blk)  # each (token, block) once
                tok, blk = torch.div(pair, span, rounding_mode="floor"), pair % span
                grp = torch.div(tok, GROUP_TOKENS, rounding_mode="floor")
                entry, users_in_group = torch.unique(grp * span + blk, return_counts=True)
                e_grp, e_blk = torch.div(entry, span, rounding_mode="floor"), entry % span
                n_local = -(-(t1 - t0) // GROUP_TOKENS)
                g_global = group0 + w * WINDOW_GROUPS + torch.arange(n_local)
                union_before[r, g_global] = torch.bincount(e_grp, minlength=n_local)
                first_pos = pos[torch.arange(n_local) * GROUP_TOKENS]
                bound = torch.div(first_pos.clamp(min=0), BLOCK_SIZE, rounding_mode="floor")
                cand = (users_in_group <= MAX_USERS) & (e_blk < bound[e_grp]) & (bound[e_grp] >= MIN_BOUND) & (softmax_scale > 0)
                users = torch.bincount(e_blk[cand], minlength=span)
                n = torch.bincount(e_blk[cand], weights=users_in_group[cand].double(), minlength=span).long()
                chosen = cand & divert(users, n, packed)[e_blk]
                per_group = torch.bincount(e_grp[chosen], minlength=n_local)
                chosen &= per_group[e_grp] >= MIN_DIVERTED
                if int(users_in_group[chosen].sum()) < MIN_WINDOW_PAIRS:
                    chosen &= False
                union_after[r, g_global] = union_before[r, g_global] - torch.bincount(e_grp[chosen], minlength=n_local)
                moved = torch.zeros(n_local * span, dtype=torch.bool)
                moved[entry[chosen]] = True
                pair_moved = moved[grp * span + blk]
                m_tok, m_blk = tok[pair_moved], blk[pair_moved]
                # Pairs are sorted by token, then block: a pair's rank is its index past its token's first pair.
                rank = torch.arange(m_tok.numel()) - torch.searchsorted(m_tok, m_tok)
                diverted[r, t0 + m_tok, rank] = m_blk.to(torch.int32)
                order = torch.argsort(m_blk * window_tokens + m_tok)
                m_tok, m_blk = m_tok[order].tolist(), m_blk[order].tolist()
                i = 0
                while i < len(m_blk):
                    j = i
                    while j < len(m_blk) and m_blk[j] == m_blk[i]:
                        j += 1
                    for s in range(i, j, GROUP_TOKENS):
                        tiles.append((r, window0 + w, m_blk[i], tuple(t0 + t for t in m_tok[s : min(s + GROUP_TOKENS, j)])))
                    i = j
    return RoutingPlan(union_before, union_after, diverted, tiles)
