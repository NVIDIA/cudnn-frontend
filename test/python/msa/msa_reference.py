# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP32 references and synthetic inputs for MiniMax Sparse Attention (MSA).

This module depends on torch only and is self-contained, so it can also be loaded on its own.

Packed layout (THD) shared by every function here:

* ``cu_seqlens_q`` / ``cu_seqlens_k`` are int32 ``[B + 1]`` cumulative offsets with one entry per segment.
* ``fragment_indices`` is int32 ``[B]``. Segment ``b`` reads keys ``k[cu_seqlens_k[fragment_indices[b]] :
  cu_seqlens_k[b + 1]]``; the identity mapping gives every segment its own keys, while fragments of one document
  (context parallelism) point at the document's first segment and so share one copy of its keys.
* Queries are bottom-right aligned: query ``l`` of segment ``b`` sits at position
  ``pos = kv_len_b - q_len_b + l`` of its key range. A query with ``pos < 0`` attends to nothing.
* ``block_ids`` is int32, logically ``[H_kv, T_q, K]``: per query token and KV head, the indices of the selected
  ``BLOCK_SIZE``-key blocks, numbered from the start of the segment's key range. ``-1`` marks an empty slot; order
  is unspecified. A row attends to the keys of its selected blocks at positions ``<= pos``.

An attention row with no visible key produces ``o = 0`` and ``lse = -inf``.
"""

from __future__ import annotations

import math

import torch

BLOCK_SIZE = 128
TOP_K = 16
HEAD_DIM = 128
INDEX_HEAD_DIM = 128
_REF_CHUNK_TOKENS = 256

# ---------------------------------------------------------------------------------------------------------------
# Packed layout helpers
# ---------------------------------------------------------------------------------------------------------------


def token_positions(cu_seqlens_q: torch.Tensor, cu_seqlens_k: torch.Tensor, fragment_indices: torch.Tensor):
    """Per query token: segment id, key-range start, key-range length and position (all int64)."""
    device = cu_seqlens_q.device
    cu_q = cu_seqlens_q.long()
    cu_k = cu_seqlens_k.long()
    frag = fragment_indices.long()
    q_lens = cu_q[1:] - cu_q[:-1]
    kv_start_seg = cu_k[frag]
    kv_len_seg = cu_k[1:] - kv_start_seg
    num_segments = q_lens.numel()
    seg = torch.repeat_interleave(torch.arange(num_segments, device=device), q_lens)
    local = torch.arange(int(cu_q[-1]), device=device) - cu_q[:-1][seg]
    kv_start = kv_start_seg[seg]
    kv_len = kv_len_seg[seg]
    pos = kv_len - q_lens[seg] + local
    return seg, kv_start, kv_len, pos


def _check_layout(q_tokens: int, cu_seqlens_q, cu_seqlens_k, fragment_indices) -> None:
    if cu_seqlens_q.shape != cu_seqlens_k.shape or fragment_indices.numel() != cu_seqlens_q.numel() - 1:
        raise ValueError("cu_seqlens_q, cu_seqlens_k and fragment_indices describe different segment counts")
    if int(cu_seqlens_q[-1]) != q_tokens:
        raise ValueError("cu_seqlens_q[-1] must equal the number of query tokens")


# ---------------------------------------------------------------------------------------------------------------
# Sparse attention forward reference
# ---------------------------------------------------------------------------------------------------------------


@torch.no_grad()
def sparse_attention_forward_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_ids: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    fragment_indices: torch.Tensor,
    softmax_scale: float,
    block_size: int = BLOCK_SIZE,
    chunk_tokens: int = _REF_CHUNK_TOKENS,
):
    """FP32 MSA attention forward. Returns ``(o [T_q, H_q, D] in q.dtype, lse [T_q, H_q] fp32 natural log)``."""
    t_q, h_q, d = q.shape
    h_kv = k.shape[1]
    if h_q % h_kv != 0:
        raise ValueError("H_q must be a multiple of H_kv")
    group = h_q // h_kv
    num_slots = block_ids.shape[2]
    _check_layout(t_q, cu_seqlens_q, cu_seqlens_k, fragment_indices)
    _, kv_start, _, pos = token_positions(cu_seqlens_q, cu_seqlens_k, fragment_indices)

    o = torch.zeros((t_q, h_q, d), dtype=torch.float32, device=q.device)
    lse = torch.full((t_q, h_q), float("-inf"), dtype=torch.float32, device=q.device)
    offs = torch.arange(block_size, device=q.device)
    # Chunks never span segments, so a token's arithmetic does not depend on its neighbours in the pack and the
    # reference is itself invariant to document order and batch composition.
    cu_q = cu_seqlens_q.long().tolist()
    chunks = [(s, min(s + chunk_tokens, cu_q[b + 1])) for b in range(len(cu_q) - 1) for s in range(cu_q[b], cu_q[b + 1], chunk_tokens)]
    for start, end in chunks:
        c_pos = pos[start:end]
        c_kv_start = kv_start[start:end]
        for r in range(h_kv):
            ids = block_ids[r, start:end].long()  # [C, K]
            # Duplicate ids select the same keys once: keep the first occurrence of each id per row.
            dup = (ids.unsqueeze(2) == ids.unsqueeze(1)).tril(diagonal=-1).any(dim=2)
            valid_slot = (ids >= 0) & ~dup
            key_rel = ids.clamp(min=0).unsqueeze(2) * block_size + offs  # [C, K, BLK]
            key_rel = key_rel.reshape(end - start, num_slots * block_size)
            key_ok = valid_slot.repeat_interleave(block_size, dim=1) & (key_rel <= c_pos.unsqueeze(1))
            key_abs = (c_kv_start.unsqueeze(1) + key_rel).clamp(max=k.shape[0] - 1)
            kk = k[key_abs, r].float()  # [C, K*BLK, D]
            vv = v[key_abs, r].float()
            qq = q[start:end, r * group : (r + 1) * group].float()  # [C, G, D]
            s = torch.einsum("cgd,cnd->cgn", qq, kk) * softmax_scale
            s = s.masked_fill(~key_ok.unsqueeze(1), float("-inf"))
            row_lse = torch.logsumexp(s, dim=2)  # [C, G]
            live = torch.isfinite(row_lse)
            p = torch.exp(s - torch.where(live, row_lse, torch.zeros_like(row_lse)).unsqueeze(2))
            p = torch.where(live.unsqueeze(2), p, torch.zeros_like(p))
            o[start:end, r * group : (r + 1) * group] = torch.einsum("cgn,cnd->cgd", p, vv)
            lse[start:end, r * group : (r + 1) * group] = row_lse
    return o.to(q.dtype), lse


def check_sparse_attention_outputs(
    ref_outputs: dict,
    user_outputs: dict,
    *,
    o_rel_l2: float = 6e-3,
    o_row_rel: float = 3e-2,
    lse_atol: float = 2e-3,
) -> dict:
    """Compare attention outputs: global and per-row relative error on ``o``, absolute error on finite ``lse``,
    exact zeros / ``-inf`` on rows without visible keys."""
    ref_o = ref_outputs["o"].float()
    usr_o = user_outputs["o"].float()
    ref_lse = ref_outputs["lse"].float()
    usr_lse = user_outputs["lse"].float()
    result = {}

    if not torch.isfinite(usr_o).all():
        result["o"] = {"passed": False, "metadata": {"message": "o contains NaN or infinity"}}
    else:
        dead = ~torch.isfinite(ref_lse)  # [T, H]
        diff = usr_o - ref_o
        rel_l2 = (diff.norm() / ref_o.norm().clamp(min=1e-12)).item()
        row_err = diff.norm(dim=2) / ref_o.norm(dim=2).clamp(min=1e-3)
        row_err = torch.where(dead, torch.zeros_like(row_err), row_err)
        worst_row = row_err.max().item() if row_err.numel() else 0.0
        dead_nonzero = int((usr_o.abs().amax(dim=2) > 0)[dead].sum().item()) if dead.any() else 0
        ok = rel_l2 <= o_rel_l2 and worst_row <= o_row_rel and dead_nonzero == 0
        result["o"] = {
            "passed": bool(ok),
            "metadata": {
                "message": f"rel_l2={rel_l2:.3e} (<= {o_rel_l2}), worst_row_rel={worst_row:.3e} (<= {o_row_rel}), " f"nonzero_dead_rows={dead_nonzero}",
                "max_absolute_error": diff.abs().max().item() if diff.numel() else 0.0,
            },
        }

    ref_dead = ~torch.isfinite(ref_lse)
    usr_neg_inf = torch.isneginf(usr_lse)
    if torch.isnan(usr_lse).any() or torch.isposinf(usr_lse).any():
        result["lse"] = {"passed": False, "metadata": {"message": "lse contains NaN or +inf"}}
    elif not torch.equal(ref_dead, usr_neg_inf):
        mism = int((ref_dead != usr_neg_inf).sum().item())
        result["lse"] = {"passed": False, "metadata": {"message": f"{mism} rows disagree on -inf (empty rows)"}}
    else:
        live = ~ref_dead
        err = (usr_lse - ref_lse).abs()[live]
        worst = err.max().item() if err.numel() else 0.0
        result["lse"] = {
            "passed": bool(worst <= lse_atol),
            "metadata": {"message": f"max_abs_err={worst:.3e} (<= {lse_atol})", "max_absolute_error": worst},
        }
    return result


# ---------------------------------------------------------------------------------------------------------------
# Indexer forward reference (block-max scores, top-k with the own block forced)
# ---------------------------------------------------------------------------------------------------------------


def _select_blocks(block_score: torch.Tensor, pos: torch.Tensor, top_k: int, block_size: int):
    """Own block plus the ``top_k - 1`` highest-scoring strictly earlier blocks of each row.

    ``block_score`` is ``[C, H, N]``; scores of blocks at or past a row's own block ``pos // block_size`` are ignored.
    Every earlier block is a candidate whatever its score, so a row with fewer than ``top_k`` visible blocks selects
    all of them; equal scores go to the lower block id. A row with ``pos < 0`` selects nothing. Returns ``sel``
    ``[C, H, min(top_k - 1, N) + 1]`` (selected ids, ``-1`` for unused slots, unordered) and ``ordered``
    ``[C, H, top_k]`` (selected ids ascending, then ``-1``), both int64.
    """
    rows, heads, n_blocks = block_score.shape
    device = block_score.device
    own = torch.div(pos, block_size, rounding_mode="floor")  # [C]
    blk = torch.arange(n_blocks, device=device)
    candidate = blk.unsqueeze(0) < own.unsqueeze(1)  # strictly earlier blocks
    cand_score = block_score.masked_fill(~candidate.unsqueeze(1), float("-inf"))
    # Stable sort of -score keeps ascending block id among ties; candidates precede the masked blocks among -inf.
    order = torch.sort(-cand_score, dim=2, stable=True).indices
    n_pick = min(top_k - 1, n_blocks)
    picked = order[:, :, :n_pick]
    picked_ok = torch.gather(candidate.unsqueeze(1).expand_as(cand_score), 2, picked)
    own_e = own.view(-1, 1, 1).expand(-1, heads, 1)
    sel = torch.cat([torch.where(picked_ok, picked, torch.full_like(picked, -1)), own_e], dim=2)
    sel = torch.where((pos >= 0).view(-1, 1, 1), sel, torch.full_like(sel, -1))
    ordered = torch.sort(torch.where(sel < 0, torch.full_like(sel, 1 << 30), sel), dim=2).values
    ordered = torch.where(ordered == (1 << 30), torch.full_like(ordered, -1), ordered)
    out = torch.full((rows, heads, top_k), -1, dtype=torch.long, device=device)
    out[:, :, : ordered.shape[2]] = ordered
    return sel, out


@torch.no_grad()
def indexer_forward_reference(
    qi: torch.Tensor,
    ki: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    fragment_indices: torch.Tensor,
    softmax_scale: float,
    top_k: int = TOP_K,
    block_size: int = BLOCK_SIZE,
    chunk_tokens: int = _REF_CHUNK_TOKENS,
):
    """FP32 MSA indexer forward.

    ``qi`` is ``[T_q, H_idx, D_idx]`` (one index head per KV head) and ``ki`` is ``[T_k, 1, D_idx]`` (one shared
    index key). For query token ``i`` and index head ``r`` the score of key ``j`` is ``qi[i, r] . ki[j] * scale``
    over keys ``j <= pos``; a block's score is the maximum over its visible keys. The own block ``pos // BLOCK``
    is always selected and the remaining ``top_k - 1`` slots take the highest-scoring earlier blocks (ties go to
    the lower block id). Returns ``block_ids`` int32 ``[H_idx, T_q, top_k]`` in ascending block order with ``-1``
    after the selected ids, and ``indexer_lse`` fp32 ``[T_q, H_idx]``: the natural-log sum of ``exp(score)`` over
    the visible keys of the selected blocks.
    """
    t_q, h_idx, _ = qi.shape
    _check_layout(t_q, cu_seqlens_q, cu_seqlens_k, fragment_indices)
    seg, kv_start, kv_len, pos = token_positions(cu_seqlens_q, cu_seqlens_k, fragment_indices)
    device = qi.device
    block_ids = torch.full((h_idx, t_q, top_k), -1, dtype=torch.int32, device=device)
    lse = torch.full((t_q, h_idx), float("-inf"), dtype=torch.float32, device=device)
    ki2 = ki[:, 0].float()

    cu_q = cu_seqlens_q.long().tolist()
    for b in range(len(cu_q) - 1):
        q0, q1 = cu_q[b], cu_q[b + 1]
        if q1 == q0:
            continue
        ks = int(kv_start[q0])
        kl = int(kv_len[q0])
        n_blocks = (kl + block_size - 1) // block_size
        if n_blocks == 0:
            continue
        keys = ki2[ks : ks + kl]  # [kl, D]
        key_pos = torch.arange(n_blocks * block_size, device=device)
        # Bound the [C, H, keys] score tile to about 2**26 elements for long documents.
        step = max(16, min(chunk_tokens, (1 << 26) // max(1, h_idx * n_blocks * block_size)))
        for start in range(q0, q1, step):
            end = min(start + step, q1)
            c_pos = pos[start:end]  # [C]
            qq = qi[start:end].float()  # [C, H, D]
            s = torch.einsum("chd,nd->chn", qq, keys) * softmax_scale  # [C, H, kl]
            s = torch.nn.functional.pad(s, (0, n_blocks * block_size - kl), value=float("-inf"))
            visible = key_pos.unsqueeze(0) <= c_pos.unsqueeze(1)  # [C, nk]
            s = s.masked_fill(~visible.unsqueeze(1), float("-inf"))
            block_score = s.view(end - start, h_idx, n_blocks, block_size).amax(dim=3)  # [C, H, nb]
            sel, out = _select_blocks(block_score, c_pos, top_k, block_size)
            block_ids[:, start:end] = out.permute(1, 0, 2).to(torch.int32)
            # Selected-set LSE.
            blk = torch.arange(n_blocks, device=device)
            in_sel = (sel.unsqueeze(3) == blk.view(1, 1, 1, -1)).any(dim=2)  # [C, H, nb]; -1 matches nothing
            key_sel = in_sel.repeat_interleave(block_size, dim=2)
            s_sel = s.masked_fill(~key_sel, float("-inf"))
            lse[start:end] = torch.logsumexp(s_sel, dim=2)
    return block_ids, lse


@torch.no_grad()
def top_k_forward_reference(
    block_scores: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    fragment_indices: torch.Tensor,
    top_k: int = TOP_K,
    block_size: int = BLOCK_SIZE,
) -> torch.Tensor:
    """MSA block selection from caller scores ``block_scores [H, T_q, N]`` (fp32), as in the indexer: the own block
    plus the ``top_k - 1`` highest-scoring earlier blocks. Returns int32 ``[H, T_q, top_k]``, ascending, then -1."""
    _check_layout(block_scores.shape[1], cu_seqlens_q, cu_seqlens_k, fragment_indices)
    _, _, _, pos = token_positions(cu_seqlens_q, cu_seqlens_k, fragment_indices)
    _, out = _select_blocks(block_scores.permute(1, 0, 2).float(), pos, top_k, block_size)
    return out.permute(1, 0, 2).to(torch.int32).contiguous()


def check_indexer_outputs(
    ref_outputs: dict,
    user_outputs: dict,
    *,
    max_mismatch_ratio: float = 1e-3,
    lse_atol: float = 2e-3,
) -> dict:
    """Compare indexer outputs as sets per row.

    A row matches when its sorted ids equal the reference. Near-ties in fp32 block scores may swap one selected
    block, so up to ``max_mismatch_ratio`` of the live rows may differ, by exactly one id each, provided every row
    keeps the reference's own block and id count and has no duplicates. ``indexer_lse`` is compared on matching
    rows only.
    """
    ref_ids = ref_outputs["block_ids"].long()
    usr_ids = user_outputs["block_ids"].long()
    big = 1 << 30
    ref_sorted = torch.sort(torch.where(ref_ids < 0, torch.full_like(ref_ids, big), ref_ids), dim=2).values
    usr_sorted = torch.sort(torch.where(usr_ids < 0, torch.full_like(usr_ids, big), usr_ids), dim=2).values
    count_ok = torch.equal((ref_ids >= 0).sum(dim=2), (usr_ids >= 0).sum(dim=2))
    dup = (usr_sorted[:, :, 1:] == usr_sorted[:, :, :-1]) & (usr_sorted[:, :, 1:] != big)
    own_ref = torch.where(ref_ids >= 0, ref_ids, torch.full_like(ref_ids, -1)).amax(dim=2)
    own_present = ((usr_ids == own_ref.unsqueeze(2)) | (own_ref < 0).unsqueeze(2)).any(dim=2)
    row_match = (ref_sorted == usr_sorted).all(dim=2)
    differing = (ref_sorted.unsqueeze(3) == usr_sorted.unsqueeze(2)).any(dim=3)
    n_diff = ((~differing) & (ref_sorted != big)).sum(dim=2)
    live_rows = int((own_ref >= 0).sum().item())
    mismatch = int((~row_match).sum().item())
    # The selected ids of a row come first and -1 fills the rest.
    gap = ((usr_ids[:, :, 1:] >= 0) & (usr_ids[:, :, :-1] < 0)).any()
    ok_ids = (
        not bool(gap)
        and count_ok
        and not bool(dup.any())
        and bool(own_present.all())
        and bool((n_diff <= 1).all())
        and mismatch <= max(2, int(max_mismatch_ratio * live_rows))
    )
    result = {
        "block_ids": {
            "passed": bool(ok_ids),
            "metadata": {
                "message": f"mismatched_rows={mismatch}/{live_rows}, counts_equal={count_ok}, duplicates={int(dup.sum())}, "
                f"minus_one_before_id={bool(gap)}, "
                f"own_block_missing={int((~own_present).sum())}, max_ids_differing={int(n_diff.max()) if n_diff.numel() else 0}"
            },
        }
    }
    ref_lse = ref_outputs["indexer_lse"].float()
    usr_lse = user_outputs["indexer_lse"].float()
    match_rows = row_match.transpose(0, 1)  # [T, H]
    ref_dead = ~torch.isfinite(ref_lse)
    if torch.isnan(usr_lse).any() or torch.isposinf(usr_lse).any():
        result["indexer_lse"] = {"passed": False, "metadata": {"message": "indexer_lse contains NaN or +inf"}}
    elif not torch.equal(ref_dead & match_rows, torch.isneginf(usr_lse) & match_rows):
        result["indexer_lse"] = {"passed": False, "metadata": {"message": "rows disagree on -inf"}}
    else:
        sel = match_rows & ~ref_dead
        err = (usr_lse - ref_lse).abs()[sel]
        worst = err.max().item() if err.numel() else 0.0
        result["indexer_lse"] = {
            "passed": bool(worst <= lse_atol),
            "metadata": {"message": f"max_abs_err={worst:.3e} (<= {lse_atol})", "max_absolute_error": worst},
        }
    return result


def same_bytes(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Whether two tensors have the same shape, dtype and raw bytes."""
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def check_top_k_outputs(ref_outputs: dict, user_outputs: dict) -> dict:
    """Compare ``top_k_forward`` outputs: the selection involves no arithmetic, so every row must equal the reference
    exactly (selected ids ascending, then ``-1``)."""
    ref_ids = ref_outputs["block_ids"]
    usr_ids = user_outputs["block_ids"]
    mismatched = (ref_ids != usr_ids).any(dim=-1)
    count = int(mismatched.sum().item())
    return {"block_ids": {"passed": count == 0, "metadata": {"message": f"mismatched_rows={count}/{mismatched.numel()}"}}}


# ---------------------------------------------------------------------------------------------------------------
# Synthetic layouts and selections
# ---------------------------------------------------------------------------------------------------------------


def build_layout(docs=None, cp_docs=None, device="cuda"):
    """Build ``(cu_seqlens_q, cu_seqlens_k, fragment_indices, max_seqlen_q, max_seqlen_k)``.

    ``docs``: list of document lengths; each document is one segment querying all of its tokens.
    ``cp_docs``: list of ``[doc_len, [[q_begin, q_end], ...]]``; each fragment is a segment querying positions
    ``[q_begin, q_end)`` of the document, the fragments ascending and non-overlapping. The document's keys are
    stored once, up to its last fragment's end.
    """
    q_lens, k_ends, frag = [], [], []
    k_total = 0
    if docs is not None:
        for n in docs:
            frag.append(len(q_lens))
            q_lens.append(int(n))
            k_total += int(n)
            k_ends.append(k_total)
    if cp_docs is not None:
        for doc_len, frags in cp_docs:
            first = len(q_lens)
            doc_start = k_total
            last_end = 0
            for q_begin, q_end in frags:
                if not (0 <= q_begin <= q_end <= doc_len and q_begin >= last_end):
                    raise ValueError("fragments must be ascending, non-overlapping and inside the document")
                frag.append(first)
                q_lens.append(int(q_end - q_begin))
                k_ends.append(doc_start + int(q_end))
                last_end = q_end
            k_total = doc_start + last_end
    cu_q = [0]
    for n in q_lens:
        cu_q.append(cu_q[-1] + n)
    cu_k = [0] + k_ends
    kv_lens = [cu_k[b + 1] - cu_k[frag[b]] for b in range(len(q_lens))]
    to = lambda x: torch.tensor(x, dtype=torch.int32, device=device)  # noqa: E731
    return to(cu_q), to(cu_k), to(frag), max(q_lens, default=0), max(kv_lens, default=0)


def generate_block_ids(
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    fragment_indices: torch.Tensor,
    num_kv_heads: int,
    *,
    pattern: str = "b0_local_hot",
    top_k: int = TOP_K,
    block_size: int = BLOCK_SIZE,
    p_block0: float = 0.99,
    n_hot: int = 4,
    coherence: float = 0.9,
    pad_anywhere: bool = False,
    dead_row_ratio: float = 0.0,
    seed: int = 0,
) -> torch.Tensor:
    """Synthetic selections ``[H_kv, T_q, top_k]`` int32 that obey the MSA rule: the own block is always selected,
    every other id is an earlier block, ids are distinct, and a row with fewer than ``top_k`` visible blocks selects
    all of them. Slot order is random; ``-1`` fills the tail (anywhere with ``pad_anywhere``).

    Patterns rank the earlier blocks of each row:

    * ``recent``: the most recent blocks (neighbouring tokens share almost everything).
    * ``b0_local_hot``: block 0 with probability ``p_block0``, ``n_hot`` hot blocks per (segment, head), and a
      random tail shared by runs of consecutive tokens (mean run length ``1 / (1 - coherence)``).
    * ``spread``: block 0 and hot blocks as above, the tail drawn independently per token.
    * ``random``: every earlier block equally likely, independently per token.

    ``dead_row_ratio`` empties that fraction of rows (all ``-1``) to exercise rows without visible keys.
    """
    device = cu_seqlens_q.device
    gen = torch.Generator(device=device).manual_seed(int(seed))
    seg, _, _, pos = token_positions(cu_seqlens_q, cu_seqlens_k, fragment_indices)
    t_q = pos.numel()
    own = torch.div(pos.clamp(min=0), block_size, rounding_mode="floor")
    n_blk = int(own.max().item()) + 1 if t_q else 1
    blk = torch.arange(n_blk, device=device)

    def rand(*shape):
        return torch.rand(shape, generator=gen, device=device)

    out = torch.full((num_kv_heads, t_q, top_k), -1, dtype=torch.int32, device=device)
    n_seg = int(seg.max().item()) + 1 if t_q else 0
    # Runs of consecutive tokens share a tail (coherence); run boundaries are drawn once for all heads.
    new_run = rand(t_q) >= coherence
    if t_q:
        new_run[0] = True
        new_run[1:] |= seg[1:] != seg[:-1]
    run_id = torch.cumsum(new_run.long(), dim=0) - 1
    n_runs = int(run_id[-1].item()) + 1 if t_q else 0
    chunk = 2048
    for r in range(num_kv_heads):
        hot_score = rand(max(n_seg, 1), n_blk)
        hot_rank = torch.argsort(torch.argsort(-hot_score, dim=1), dim=1)  # rank of each block within a segment
        run_prio = rand(max(n_runs, 1), n_blk)
        for start in range(0, t_q, chunk):
            end = min(start + chunk, t_q)
            c_own = own[start:end]
            c_seg = seg[start:end]
            earlier = blk.unsqueeze(0) < c_own.unsqueeze(1)  # [C, nb]
            if pattern == "recent":
                prio = blk.float().unsqueeze(0).expand(end - start, -1).clone()
            elif pattern in ("b0_local_hot", "spread"):
                tail = run_prio[run_id[start:end]] if pattern == "b0_local_hot" else rand(end - start, n_blk)
                prio = tail.clone()
                prio += (hot_rank[c_seg] < n_hot).float() * 2.0
                take_b0 = (rand(end - start) < p_block0).float()
                prio[:, 0] += take_b0 * 4.0
            elif pattern == "random":
                prio = rand(end - start, n_blk)
            else:
                raise ValueError(f"unknown pattern {pattern!r}")
            prio = prio.masked_fill(~earlier, float("-inf"))
            n_pick = min(top_k - 1, n_blk)
            top = torch.topk(prio, n_pick, dim=1)
            picked = torch.where(torch.isfinite(top.values), top.indices, torch.full_like(top.indices, -1))
            row = torch.cat([picked, c_own.unsqueeze(1)], dim=1)  # [C, <=top_k]
            row = torch.where((pos[start:end] >= 0).unsqueeze(1), row, torch.full_like(row, -1))
            full = torch.full((end - start, top_k), -1, dtype=torch.long, device=device)
            full[:, : row.shape[1]] = row
            # Valid ids first in random order, -1 after (or shuffled in with pad_anywhere).
            key = rand(end - start, top_k)
            if not pad_anywhere:
                key = key + (full < 0).float() * 2.0
            perm = torch.argsort(key, dim=1)
            full = torch.gather(full, 1, perm)
            if dead_row_ratio > 0:
                dead = rand(end - start) < dead_row_ratio
                full = torch.where(dead.unsqueeze(1), torch.full_like(full, -1), full)
            out[r, start:end] = full.to(torch.int32)
    return out


def generate_attention_inputs(
    num_q_heads: int,
    num_kv_heads: int,
    device,
    seed: int,
    *,
    docs=None,
    cp_docs=None,
    pattern: str = "b0_local_hot",
    q_std: float = 1.5,
    **pattern_kwargs,
) -> dict:
    """Inputs of one ``sparse_attention_forward`` call over the layout of :func:`build_layout`."""
    h_q, h_kv, d = int(num_q_heads), int(num_kv_heads), HEAD_DIM
    cu_q, cu_k, frag, max_q, max_k = build_layout(docs=docs, cp_docs=cp_docs, device=device)
    t_q = int(cu_q[-1])
    t_k = int(cu_k[-1])
    gen = torch.Generator(device=device).manual_seed(int(seed))
    q = (torch.randn((t_q, h_q, d), generator=gen, device=device) * q_std).to(torch.bfloat16)
    k = torch.randn((t_k, h_kv, d), generator=gen, device=device).to(torch.bfloat16)
    v = torch.randn((t_k, h_kv, d), generator=gen, device=device).to(torch.bfloat16)
    block_ids = generate_block_ids(cu_q, cu_k, frag, h_kv, pattern=pattern, seed=seed + 1, **pattern_kwargs)
    return {
        "q": q,
        "k": k,
        "v": v,
        "block_ids": block_ids,
        "cu_seqlens_q": cu_q,
        "cu_seqlens_k": cu_k,
        "fragment_indices": frag,
        "max_seqlen_q": max_q,
        "max_seqlen_k": max_k,
        "softmax_scale": 1.0 / math.sqrt(d),
    }


def generate_indexer_inputs(
    num_heads: int,
    device,
    seed: int,
    *,
    docs=None,
    cp_docs=None,
    q_std: float = 1.0,
) -> dict:
    """Inputs of one ``indexer_forward`` call with ``num_heads`` index heads over the layout of :func:`build_layout`."""
    h_idx, d = int(num_heads), INDEX_HEAD_DIM
    cu_q, cu_k, frag, max_q, max_k = build_layout(docs=docs, cp_docs=cp_docs, device=device)
    t_q = int(cu_q[-1])
    t_k = int(cu_k[-1])
    gen = torch.Generator(device=device).manual_seed(int(seed))
    qi = torch.randn((t_q, h_idx, d), generator=gen, device=device) * q_std
    ki = torch.randn((t_k, 1, d), generator=gen, device=device)
    return {
        "qi": qi.to(torch.bfloat16),
        "ki": ki.to(torch.bfloat16),
        "cu_seqlens_q": cu_q,
        "cu_seqlens_k": cu_k,
        "fragment_indices": frag,
        "max_seqlen_q": max_q,
        "max_seqlen_k": max_k,
        "softmax_scale": 1.0 / math.sqrt(d),
    }


def generate_top_k_inputs(
    num_heads: int,
    device,
    seed: int,
    *,
    docs=None,
    cp_docs=None,
    pattern: str = "random",
    levels: int | None = None,
    minus_inf: float = 0.0,
    extra_blocks: int = 0,
) -> dict:
    """Inputs of one ``top_k_forward`` call: FP32 ``block_scores [num_heads, T_q, N]`` over the blocks of the longest
    key range plus ``extra_blocks``.

    ``pattern`` ``"random"`` draws N(0, 1) scores. ``"recent"`` adds a ramp of 0.05 per block id, so later blocks
    tend to score higher, as with local attention, and most candidates enter a row's running top-k. ``levels``
    quantizes the scores to force ties; ``minus_inf`` sets that fraction of the scores to ``-inf``.
    """
    heads = int(num_heads)
    cu_q, cu_k, frag, max_q, max_k = build_layout(docs=docs, cp_docs=cp_docs, device=device)
    tokens = int(cu_q[-1])
    blocks = -(-max_k // BLOCK_SIZE) + extra_blocks
    gen = torch.Generator(device=device).manual_seed(int(seed))
    scores = torch.randn((heads, tokens, blocks), generator=gen, device=device)
    if pattern == "recent":
        scores = scores + 0.05 * torch.arange(blocks, device=device, dtype=torch.float32)
    elif pattern != "random":
        raise ValueError(f"unknown pattern {pattern!r}")
    if levels:
        scores = torch.round(scores * levels) / levels
    if minus_inf:
        scores = scores.masked_fill(torch.rand(scores.shape, generator=gen, device=device) < minus_inf, float("-inf"))
    return {
        "block_scores": scores,
        "cu_seqlens_q": cu_q,
        "cu_seqlens_k": cu_k,
        "fragment_indices": frag,
        "max_seqlen_q": max_q,
        "max_seqlen_k": max_k,
    }


# ---------------------------------------------------------------------------------------------------------------
# Batch split / join over documents (for batch-invariance checks)
# ---------------------------------------------------------------------------------------------------------------


def _document_groups(fragment_indices: torch.Tensor):
    """Lists of segment ids that share a key range (one document each), in order."""
    groups = {}
    for b, root in enumerate(fragment_indices.long().tolist()):
        groups.setdefault(root, []).append(b)
    return [groups[root] for root in sorted(groups)]


def split_documents(inputs: dict, outputs: dict, per_token_inputs: tuple, per_key_inputs: tuple, per_token_outputs: tuple, head_major: tuple = ()):
    """Cut one packed call into its documents.

    ``per_token_inputs`` / ``per_key_inputs`` / ``per_token_outputs`` name tensors indexed by query token / key
    token along dim 0; names in ``head_major`` are indexed by query token along dim 1 instead.
    """
    cu_q = inputs["cu_seqlens_q"].long().tolist()
    cu_k = inputs["cu_seqlens_k"].long().tolist()
    frag = inputs["fragment_indices"]
    samples = []
    for segs in _document_groups(frag):
        q0, q1 = cu_q[segs[0]], cu_q[segs[-1] + 1]
        k0, k1 = cu_k[segs[0]], cu_k[segs[-1] + 1]
        s_in = {}
        for name in per_token_inputs:
            t = inputs[name]
            s_in[name] = t[:, q0:q1] if name in head_major else t[q0:q1]
        for name in per_key_inputs:
            s_in[name] = inputs[name][k0:k1]
        dev = inputs["cu_seqlens_q"].device
        s_in["cu_seqlens_q"] = torch.tensor([cu_q[b] - q0 for b in segs] + [q1 - q0], dtype=torch.int32, device=dev)
        s_in["cu_seqlens_k"] = torch.tensor([cu_k[b] - k0 for b in segs] + [k1 - k0], dtype=torch.int32, device=dev)
        s_in["fragment_indices"] = torch.zeros(len(segs), dtype=torch.int32, device=dev)
        s_out = {}
        for name in per_token_outputs:
            t = outputs[name]
            s_out[name] = t[:, q0:q1] if name in head_major else t[q0:q1]
        samples.append({"inputs": s_in, "outputs": s_out})
    return samples


def join_documents(samples: list, shared: dict, per_token_inputs: tuple, per_key_inputs: tuple, head_major: tuple = ()):
    """Rebuild one packed call from chosen documents (inverse of :func:`split_documents`)."""
    dev = shared["cu_seqlens_q"].device
    out = {}
    for name in per_token_inputs:
        dim = 1 if name in head_major else 0
        out[name] = torch.cat([s[name] for s in samples], dim=dim)
    for name in per_key_inputs:
        out[name] = torch.cat([s[name] for s in samples], dim=0)
    cu_q, cu_k, frag = [0], [0], []
    q_base = k_base = 0
    for s in samples:
        sq = s["cu_seqlens_q"].long().tolist()
        sk = s["cu_seqlens_k"].long().tolist()
        first = len(frag)
        for b in range(len(sq) - 1):
            frag.append(first)
            cu_q.append(q_base + sq[b + 1])
            cu_k.append(k_base + sk[b + 1])
        q_base += sq[-1]
        k_base += sk[-1]
    out["cu_seqlens_q"] = torch.tensor(cu_q, dtype=torch.int32, device=dev)
    out["cu_seqlens_k"] = torch.tensor(cu_k, dtype=torch.int32, device=dev)
    out["fragment_indices"] = torch.tensor(frag, dtype=torch.int32, device=dev)
    q_lens = [cu_q[b + 1] - cu_q[b] for b in range(len(frag))]
    kv_lens = [cu_k[b + 1] - cu_k[frag[b]] for b in range(len(frag))]
    out["max_seqlen_q"] = max(q_lens, default=0)
    out["max_seqlen_k"] = max(kv_lens, default=0)
    for name, value in shared.items():
        out.setdefault(name, value)
    return out
