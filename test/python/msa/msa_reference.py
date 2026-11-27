# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP32 references, checks and synthetic inputs for MiniMax Sparse Attention (MSA).

This module depends on torch only and is self-contained, so it can also be loaded on its own. Inputs follow the
MiniMax msa_v1 tests by default (N(0, 0.2) operands, MiniMax's selection patterns); ``std=1.0`` gives the vLLM tests'
operands. The attention check is the FlashAttention-style bound of the vLLM tests; the indexer check is MiniMax's.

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
    upcast: bool = True,
):
    """MSA attention forward. Returns ``(o [T_q, H_q, D], lse [T_q, H_q] fp32 natural log)``.

    ``upcast`` computes in FP32 and returns FP32 ``o``. Without it the operands stay in ``q.dtype`` through the
    scaled query, the scores, the softmax and the output, as a plain PyTorch implementation in that dtype would; its
    error from the FP32 result sets the attention tolerance (:func:`check_sparse_attention_outputs`).
    """
    t_q, h_q, d = q.shape
    h_kv = k.shape[1]
    if h_q % h_kv != 0:
        raise ValueError("H_q must be a multiple of H_kv")
    group = h_q // h_kv
    num_slots = block_ids.shape[2]
    _check_layout(t_q, cu_seqlens_q, cu_seqlens_k, fragment_indices)
    _, kv_start, _, pos = token_positions(cu_seqlens_q, cu_seqlens_k, fragment_indices)

    o = torch.zeros((t_q, h_q, d), dtype=torch.float32 if upcast else q.dtype, device=q.device)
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
            kk = k[key_abs, r]  # [C, K*BLK, D]
            vv = v[key_abs, r]
            qq = q[start:end, r * group : (r + 1) * group]  # [C, G, D]
            if upcast:
                s = torch.einsum("cgd,cnd->cgn", qq.float(), kk.float()) * softmax_scale
            else:
                s = torch.einsum("cgd,cnd->cgn", qq * softmax_scale, kk)
            s = s.masked_fill(~key_ok.unsqueeze(1), float("-inf"))
            row_lse = torch.logsumexp(s.float(), dim=2)  # [C, G]
            live = torch.isfinite(row_lse).unsqueeze(2)
            if upcast:
                p = torch.exp(s - torch.where(live, row_lse.unsqueeze(2), torch.zeros_like(s)))
                p = torch.where(live, p, torch.zeros_like(p))
                o[start:end, r * group : (r + 1) * group] = torch.einsum("cgn,cnd->cgd", p, vv.float())
            else:
                p = torch.softmax(torch.where(live, s, torch.zeros_like(s)), dim=2)
                p = torch.where(live, p, torch.zeros_like(p))
                o[start:end, r * group : (r + 1) * group] = torch.einsum("cgn,cnd->cgd", p, vv)
            lse[start:end, r * group : (r + 1) * group] = row_lse
    return o, lse


def attention_reference(inputs: dict) -> dict:
    """The references :func:`check_sparse_attention_outputs` takes, for inputs of :func:`generate_attention_inputs`:
    FP32 ``o`` and ``lse``, and ``o_lowp``, the same computation in the operands' dtype."""
    args = [inputs[name] for name in ("q", "k", "v", "block_ids", "cu_seqlens_q", "cu_seqlens_k", "fragment_indices", "softmax_scale")]
    o, lse = sparse_attention_forward_reference(*args)
    o_lowp, _ = sparse_attention_forward_reference(*args, upcast=False)
    return {"o": o, "o_lowp": o_lowp, "lse": lse}


def check_sparse_attention_outputs(ref_outputs: dict, user_outputs: dict, *, lse_tol: float = 1e-3) -> dict:
    """Compare attention outputs with the references of :func:`attention_reference`.

    ``o``: the largest error from the FP32 reference may be at most twice that of the same computation in the
    operands' dtype, plus an FP32 rounding floor (the FlashAttention / vLLM test bound). The tensor-wide maximum is
    set by the rows with few keys, whose outputs are largest, so the same bound is also applied to every row's error
    relative to the row's largest output. Rows without a visible key must be exactly 0. ``lse``:
    ``|err| <= lse_tol * (1 + |ref|)`` on live rows, and exactly the reference's rows are ``-inf``. The relative L2
    error of ``o`` is reported, not gated.
    """
    ref_o = ref_outputs["o"].float()
    lowp_o = ref_outputs["o_lowp"].float()
    usr_o = user_outputs["o"].float()
    ref_lse = ref_outputs["lse"].float()
    usr_lse = user_outputs["lse"].float()
    result = {}

    def _max(t):
        return t.abs().max().item() if t.numel() else 0.0

    if not torch.isfinite(usr_o).all():
        result["o"] = {"passed": False, "metadata": {"message": "o contains NaN or infinity"}}
    else:
        dead = ~torch.isfinite(ref_lse)  # [T, H]
        kernel_err = _max(usr_o - ref_o)
        lowp_err = _max(lowp_o - ref_o)
        floor = 2 * _max((ref_o + 0.3 - 0.3) - ref_o)
        bound = 2 * lowp_err + floor
        row_scale = ref_o.abs().amax(dim=2)
        scaled = ~dead & (row_scale > 0)
        row_kernel = _max(((usr_o - ref_o).abs().amax(dim=2) / row_scale)[scaled])
        row_lowp = _max(((lowp_o - ref_o).abs().amax(dim=2) / row_scale)[scaled])
        row_bound = 2 * row_lowp + 2 * torch.finfo(torch.float32).eps
        rel_l2 = ((usr_o - ref_o).norm() / ref_o.norm().clamp(min=1e-12)).item()
        dead_nonzero = int((usr_o.abs().amax(dim=2) > 0)[dead].sum().item()) if dead.any() else 0
        result["o"] = {
            "passed": bool(kernel_err <= bound and row_kernel <= row_bound and dead_nonzero == 0),
            "metadata": {
                "message": f"max_abs_err={kernel_err:.3e} (<= {bound:.3e} = 2 x {lowp_err:.3e} + {floor:.1e}), "
                f"max_row_err={row_kernel:.3e} (<= {row_bound:.3e}), rel_l2={rel_l2:.3e}, nonzero_dead_rows={dead_nonzero}",
                "max_absolute_error": kernel_err,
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
        excess = ((usr_lse - ref_lse).abs() - lse_tol * (1 + ref_lse.abs()))[live]
        worst = _max((usr_lse - ref_lse)[live])
        result["lse"] = {
            "passed": bool(excess.numel() == 0 or excess.max().item() <= 0),
            "metadata": {"message": f"max_abs_err={worst:.3e} (atol = rtol = {lse_tol})", "max_absolute_error": worst},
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


def _indexer_scores(qi, ki, cu_seqlens_q, cu_seqlens_k, fragment_indices, softmax_scale, block_size, chunk_tokens):
    """Yield ``(start, end, pos, s, block_score)`` per chunk of query tokens of one segment: FP32 scaled scores
    ``s [C, H, nb * block_size]`` with invisible keys at ``-inf`` and ``block_score [C, H, nb]``, their block maxima."""
    _check_layout(qi.shape[0], cu_seqlens_q, cu_seqlens_k, fragment_indices)
    _, kv_start, kv_len, pos = token_positions(cu_seqlens_q, cu_seqlens_k, fragment_indices)
    h_idx = qi.shape[1]
    ki2 = ki[:, 0].float()
    cu_q = cu_seqlens_q.long().tolist()
    for b in range(len(cu_q) - 1):
        q0, q1 = cu_q[b], cu_q[b + 1]
        if q1 == q0:
            continue
        ks, kl = int(kv_start[q0]), int(kv_len[q0])
        n_blocks = (kl + block_size - 1) // block_size
        if n_blocks == 0:
            continue
        keys = ki2[ks : ks + kl]
        key_pos = torch.arange(n_blocks * block_size, device=qi.device)
        # Bound the [C, H, keys] score tile to about 2**26 elements for long documents.
        step = max(16, min(chunk_tokens, (1 << 26) // max(1, h_idx * n_blocks * block_size)))
        for start in range(q0, q1, step):
            end = min(start + step, q1)
            c_pos = pos[start:end]
            s = torch.einsum("chd,nd->chn", qi[start:end].float(), keys) * softmax_scale
            s = torch.nn.functional.pad(s, (0, n_blocks * block_size - kl), value=float("-inf"))
            s = s.masked_fill(~(key_pos.unsqueeze(0) <= c_pos.unsqueeze(1)).unsqueeze(1), float("-inf"))
            yield start, end, c_pos, s, s.view(end - start, h_idx, n_blocks, block_size).amax(dim=3)


def _selected_lse(s: torch.Tensor, sel: torch.Tensor, block_size: int) -> torch.Tensor:
    """Natural-log sum of ``exp(s)`` over the keys of the blocks in ``sel [C, H, K]`` (``-1`` selects nothing)."""
    blk = torch.arange(s.shape[2] // block_size, device=s.device)
    in_sel = (sel.unsqueeze(3) == blk.view(1, 1, 1, -1)).any(dim=2)
    return torch.logsumexp(s.masked_fill(~in_sel.repeat_interleave(block_size, dim=2), float("-inf")), dim=2)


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
    block_ids = torch.full((h_idx, t_q, top_k), -1, dtype=torch.int32, device=qi.device)
    lse = torch.full((t_q, h_idx), float("-inf"), dtype=torch.float32, device=qi.device)
    args = (qi, ki, cu_seqlens_q, cu_seqlens_k, fragment_indices, softmax_scale, block_size, chunk_tokens)
    for start, end, c_pos, s, block_score in _indexer_scores(*args):
        sel, out = _select_blocks(block_score, c_pos, top_k, block_size)
        block_ids[:, start:end] = out.permute(1, 0, 2).to(torch.int32)
        lse[start:end] = _selected_lse(s, sel, block_size)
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


@torch.no_grad()
def check_indexer_outputs(
    inputs: dict,
    user_outputs: dict,
    *,
    top_k: int = TOP_K,
    block_size: int = BLOCK_SIZE,
    score_slack: float = 5e-3,
    lse_tol: float = 2e-3,
) -> dict:
    """Check ``indexer_forward`` outputs (``block_ids``, ``lse``) for :func:`generate_indexer_inputs` inputs, with
    the criterion of the MiniMax msa_v1 tests.

    ``block_ids``: each row lists ``min(visible blocks, top_k)`` distinct ids in ascending order, then ``-1``; the
    last id is the own block; and where more than ``top_k`` blocks are visible, every selected earlier block scores
    at least the ``(top_k - 1)``-th best earlier score minus ``score_slack`` (scaled-score units), so near-ties may
    go either way. ``lse``: within ``lse_tol * (1 + |ref|)`` of the FP32 LSE over the row's own selection, and
    ``-inf`` exactly on rows without visible keys. Rows whose selection differs from the reference are reported.
    """
    usr_ids = user_outputs["block_ids"]
    usr_lse = user_outputs["lse"].float()
    structural = below_threshold = differing = lse_bad = 0
    worst = 0.0
    slot = torch.arange(top_k, device=usr_ids.device)
    _, _, _, pos = token_positions(inputs["cu_seqlens_q"], inputs["cu_seqlens_k"], inputs["fragment_indices"])
    visible = torch.where(pos >= 0, torch.div(pos, block_size, rounding_mode="floor") + 1, 0)
    count = visible.clamp(max=top_k)
    # Rows outside every scored chunk (empty key ranges) select nothing.
    covered = torch.zeros_like(pos, dtype=torch.bool)
    args = [inputs[n] for n in ("qi", "ki", "cu_seqlens_q", "cu_seqlens_k", "fragment_indices", "softmax_scale")]
    for start, end, c_pos, s, block_score in _indexer_scores(*args, block_size, _REF_CHUNK_TOKENS):
        covered[start:end] = True
        ids = usr_ids[:, start:end].permute(1, 0, 2).long()  # [C, H, K]
        c_vis = visible[start:end].view(-1, 1, 1)
        c_cnt = count[start:end].view(-1, 1, 1)
        valid = slot.view(1, 1, -1) < c_cnt
        bad = ((ids >= 0) != valid) | (valid & (ids >= c_vis))
        bad[:, :, 1:] |= valid[:, :, 1:] & (ids[:, :, 1:] <= ids[:, :, :-1])
        last = torch.gather(ids, 2, (c_cnt - 1).clamp(min=0).expand(-1, ids.shape[1], 1))
        bad[:, :, :1] |= (c_cnt > 0) & (last != c_vis - 1)
        bad_row = bad.any(dim=2)
        structural += int(bad_row.sum().item())
        safe = ids.clamp(min=0, max=block_score.shape[2] - 1)
        long_row = (c_vis > top_k).squeeze(2)
        if bool(long_row.any()):
            local = (c_vis - 1).expand(-1, ids.shape[1], 1)
            earlier = block_score.scatter(2, local, float("-inf"))
            threshold = torch.topk(earlier, top_k - 1, dim=2).values[:, :, -1]
            chosen = torch.gather(block_score, 2, safe).masked_fill(~valid | (ids == local), float("inf"))
            low = long_row & (chosen.amin(dim=2) < threshold - score_slack) & ~bad_row
            below_threshold += int(low.sum().item())
        _, ref = _select_blocks(block_score, c_pos, top_k, block_size)
        differing += int((ref != ids).any(dim=2).sum().item())
        ref_lse = _selected_lse(s, torch.where(valid, ids, -1), block_size)
        u = usr_lse[start:end]
        live = torch.isfinite(ref_lse)
        err = (u - ref_lse).abs().masked_fill(~live, 0.0)
        lse_bad += int(((live & ~(err <= lse_tol * (1 + ref_lse.abs()))) | (~live & ~torch.isneginf(u))).sum().item())
        worst = max(worst, err.max().item() if err.numel() else 0.0)
    rest = ~covered
    structural += int((usr_ids[:, rest] != -1).any(dim=2).sum().item())
    lse_bad += int((~torch.isneginf(usr_lse[rest])).sum().item())
    rows = usr_ids.shape[0] * usr_ids.shape[1]
    return {
        "block_ids": {
            "passed": structural == 0 and below_threshold == 0,
            "metadata": {
                "message": f"malformed_rows={structural}, rows_below_threshold={below_threshold} (slack {score_slack}), "
                f"rows_differing_from_reference={differing}/{rows}"
            },
        },
        "lse": {
            "passed": lse_bad == 0,
            "metadata": {"message": f"bad_rows={lse_bad}, max_abs_err={worst:.3e} (atol = rtol = {lse_tol})", "max_absolute_error": worst},
        },
    }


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


# Four rank layouts (``cp_docs`` of :func:`build_layout`) of MiniMax's 192K-token, 16-way context-parallel training
# cases, named by case id and rank: two long documents, one 190K document in 12 fragments, a mix of six documents, and
# 33 short documents.
MINIMAX_CP16_LAYOUTS = {
    "case0_rank0": [
        [169984, [[8192, 9216], [16384, 17408], [38912, 40960], [70656, 72704], [103424, 105472], [136192, 138240], [168960, 169984]]],
        [8850, [[7826, 8850]]],
    ],
    "case17_rank1": [
        [
            190186,
            [
                [746, 1770],
                [25322, 26346],
                [28394, 29418],
                [58090, 59114],
                [61162, 62186],
                [90858, 91882],
                [93930, 94954],
                [123626, 124650],
                [126698, 127722],
                [156394, 157418],
                [159466, 160490],
                [189162, 190186],
            ],
        ]
    ],
    "case97_rank0": [
        [18432, [[0, 1024], [5120, 6144], [10240, 12288], [17408, 18432]]],
        [18458, [[17434, 18458]]],
        [34434, [[24278, 25302], [33494, 34434]]],
        [46164, [[0, 84], [20564, 21588], [45140, 46164]]],
        [28408, [[27384, 28408]]],
        [6974, [[5950, 6974]]],
    ],
    "case16_rank0": [
        [420, [[292, 420]]],
        [896, [[0, 896]]],
        [1544, [[654, 1544]]],
        [134, [[0, 134]]],
        [1281, [[257, 1281]]],
        [741, [[17, 741]]],
        [300, [[0, 300]]],
        [1105, [[793, 1105]]],
        [263, [[0, 263]]],
        [86, [[0, 86]]],
        [363, [[0, 363]]],
        [637, [[622, 637]]],
        [195, [[0, 195]]],
        [202, [[0, 202]]],
        [172, [[0, 172]]],
        [366, [[0, 366]]],
        [74, [[0, 74]]],
        [13287, [[12263, 13287]]],
        [1682, [[1335, 1682]]],
        [114, [[0, 114]]],
        [372, [[0, 372]]],
        [150, [[0, 150]]],
        [41, [[0, 41]]],
        [1897, [[873, 1897]]],
        [492, [[67, 492]]],
        [256, [[0, 256]]],
        [343, [[0, 343]]],
        [1061, [[561, 1061]]],
        [524, [[0, 524]]],
        [570, [[492, 570]]],
        [374, [[0, 374]]],
        [104, [[0, 104]]],
        [468, [[0, 468]]],
    ],
}


def _coprime_step(n: torch.Tensor) -> torch.Tensor:
    """Per element of ``n >= 1``: the first of 127, 61, 31, 17, 13, 7, 5, 3, 1 coprime with it."""
    step = torch.ones_like(n)
    for candidate in (3, 5, 7, 13, 17, 31, 61, 127):
        step = torch.where(torch.gcd(n, torch.full_like(n, candidate)) == 1, torch.full_like(n, candidate), step)
    return step


def _block0_local_fill(pattern: str, local: torch.Tensor, token: torch.Tensor, head: int, seed: int, n_fill: int) -> torch.Tensor:
    """MiniMax's ``b0p99_local_*`` earlier blocks for rows with ``local > n_fill``: ``[C, n_fill]``.

    Block 0 for every token except one in 100 (``(token * 73 + seed) % 100 == 0``), then the first valid blocks of a
    candidate list: ``b0p99_local_recent`` walks back from ``local - 1``; ``b0p99_local_hot{N}`` lists the hot blocks
    ``1..N`` and then a per-(token, head) permutation of ``[N + 1, local]`` with a coprime stride, which moves by 16
    positions from one token to the next (``b0p99_local_spread`` is ``N = 0``). MiniMax draws the permutation over a
    batch-wide pool; here each row's pool ends at its own block.
    """
    device = local.device
    if pattern == "b0p99_local_recent":
        cand = local.unsqueeze(1) - 1 - torch.arange(n_fill + 3, device=device)
        ok = cand > 0
    else:
        hot = 0 if pattern == "b0p99_local_spread" else int(pattern.removeprefix("b0p99_local_hot"))
        if not 0 <= hot <= n_fill - 1:
            raise ValueError(f"unknown pattern {pattern!r}")
        hot_ids = torch.arange(1, hot + 1, device=device).expand(local.numel(), -1)
        size = (local - hot).clamp(min=1)
        slot = torch.arange(n_fill + 2, device=device)
        base = (token * 16 + head * 37) % size
        tail = hot + 1 + (base.unsqueeze(1) + slot * _coprime_step(size).unsqueeze(1)) % size.unsqueeze(1)
        cand = torch.cat([hot_ids, tail], dim=1)
        ok = torch.cat([hot_ids < local.unsqueeze(1), slot < size.unsqueeze(1)], dim=1) & (cand > 0)
    ok &= cand != local.unsqueeze(1)
    order = torch.arange(cand.shape[1], device=device) + (~ok) * (2 * cand.shape[1])
    fill = torch.gather(cand, 1, torch.topk(order, n_fill, dim=1, largest=False, sorted=True).indices)
    with_block0 = torch.cat([torch.zeros_like(fill[:, :1]), fill[:, :-1]], dim=1)
    return torch.where((((token * 73 + seed) % 100) != 0).unsqueeze(1), with_block0, fill)


SELECTION_PATTERNS = (
    "recent",
    "first",
    "evenly_spaced",
    "b0p99_local_recent",
    "b0p99_local_spread",
    "b0p99_local_hot4",
    "random",
)
"""The selection patterns of :func:`generate_block_ids`; ``b0p99_local_hot{N}`` takes any ``N`` in ``0..14``."""


def generate_block_ids(
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    fragment_indices: torch.Tensor,
    num_kv_heads: int,
    *,
    pattern: str = "recent",
    top_k: int = TOP_K,
    block_size: int = BLOCK_SIZE,
    pad_anywhere: bool = False,
    dead_row_ratio: float = 0.0,
    seed: int = 0,
) -> torch.Tensor:
    """Selections ``[H_kv, T_q, top_k]`` int32 that obey the MSA rule: each row holds the token's own block
    ``local = pos // block_size`` and ``top_k - 1`` distinct earlier blocks, or every visible block when there are
    at most ``top_k``. Slot order is random; ``-1`` fills the tail (anywhere with ``pad_anywhere``).

    The patterns follow the MiniMax msa_v1 tests (``token`` is the row's index in the pack):

    * ``recent``: the ``top_k - 1`` most recent earlier blocks (MiniMax's training selection).
    * ``first``: blocks ``0 .. top_k - 2`` (MiniMax's ``make_causal_topk``).
    * ``evenly_spaced``: ``floor(j * local / (top_k - 1))`` for ``j < top_k - 1`` (MiniMax's inference selection).
    * ``b0p99_local_recent``, ``b0p99_local_spread``, ``b0p99_local_hot{N}``: MiniMax's block-0 patterns, see
      :func:`_block0_local_fill`. Neighbouring tokens share block 0 and the hot blocks and little else.
    * ``random``: ``top_k - 1`` earlier blocks drawn uniformly per (token, head), as in the vLLM tests.

    ``dead_row_ratio`` empties that fraction of rows (all ``-1``) to exercise rows without visible keys.
    """
    device = cu_seqlens_q.device
    gen = torch.Generator(device=device).manual_seed(int(seed))
    _, _, _, pos = token_positions(cu_seqlens_q, cu_seqlens_k, fragment_indices)
    t_q = pos.numel()
    local = torch.div(pos.clamp(min=0), block_size, rounding_mode="floor")
    n_blk = int(local.max().item()) + 1 if t_q else 1
    n_fill = top_k - 1
    slot = torch.arange(n_fill, device=device)

    def rand(*shape):
        return torch.rand(shape, generator=gen, device=device)

    out = torch.full((num_kv_heads, t_q, top_k), -1, dtype=torch.int32, device=device)
    chunk = 2048
    for r in range(num_kv_heads):
        for start in range(0, t_q, chunk):
            end = min(start + chunk, t_q)
            c_local = local[start:end]
            token = torch.arange(start, end, device=device)
            long_row = (c_local > n_fill).unsqueeze(1)
            if pattern == "recent":
                fill = c_local.unsqueeze(1) - 1 - slot
            elif pattern == "first":
                fill = slot.expand(end - start, -1)
            elif pattern == "evenly_spaced":
                fill = torch.div(slot * c_local.unsqueeze(1), n_fill, rounding_mode="floor")
            elif pattern == "random":
                keys = rand(end - start, n_blk).masked_fill(torch.arange(n_blk, device=device) >= c_local.unsqueeze(1), 2.0)
                fill = torch.topk(keys, min(n_fill, n_blk), dim=1, largest=False).indices
                fill = torch.nn.functional.pad(fill, (0, n_fill - fill.shape[1]), value=-1)
            elif pattern.startswith("b0p99_local_"):
                fill = _block0_local_fill(pattern, c_local, token, r, int(seed), n_fill)
            else:
                raise ValueError(f"unknown pattern {pattern!r}")
            fill = torch.where(long_row, fill, torch.where(slot < c_local.unsqueeze(1), slot, -1))
            row = torch.cat([fill, c_local.unsqueeze(1)], dim=1)
            row = torch.where((pos[start:end] >= 0).unsqueeze(1), row, torch.full_like(row, -1))
            # Valid ids first in random order, -1 after (or shuffled in with pad_anywhere).
            key = rand(end - start, top_k)
            if not pad_anywhere:
                key = key + (row < 0).float() * 2.0
            row = torch.gather(row, 1, torch.argsort(key, dim=1))
            if dead_row_ratio > 0:
                dead = rand(end - start) < dead_row_ratio
                row = torch.where(dead.unsqueeze(1), torch.full_like(row, -1), row)
            out[r, start:end] = row.to(torch.int32)
    return out


def generate_attention_inputs(
    num_q_heads: int,
    num_kv_heads: int,
    device,
    seed: int,
    *,
    docs=None,
    cp_docs=None,
    pattern: str = "recent",
    std: float = 0.2,
    **pattern_kwargs,
) -> dict:
    """Inputs of one ``sparse_attention_forward`` call over the layout of :func:`build_layout`: ``q``, ``k``, ``v``
    drawn from N(0, ``std``) in BF16 (0.2 in the MiniMax tests, 1.0 in the vLLM tests) and ``block_ids`` from
    :func:`generate_block_ids`."""
    h_q, h_kv, d = int(num_q_heads), int(num_kv_heads), HEAD_DIM
    cu_q, cu_k, frag, max_q, max_k = build_layout(docs=docs, cp_docs=cp_docs, device=device)
    t_q = int(cu_q[-1])
    t_k = int(cu_k[-1])
    gen = torch.Generator(device=device).manual_seed(int(seed))
    q = (torch.randn((t_q, h_q, d), generator=gen, device=device) * std).to(torch.bfloat16)
    k = (torch.randn((t_k, h_kv, d), generator=gen, device=device) * std).to(torch.bfloat16)
    v = (torch.randn((t_k, h_kv, d), generator=gen, device=device) * std).to(torch.bfloat16)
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
    std: float = 0.2,
) -> dict:
    """Inputs of one ``indexer_forward`` call with ``num_heads`` index heads over the layout of :func:`build_layout`:
    ``qi`` and ``ki`` drawn from N(0, ``std``) in BF16."""
    h_idx, d = int(num_heads), INDEX_HEAD_DIM
    cu_q, cu_k, frag, max_q, max_k = build_layout(docs=docs, cp_docs=cp_docs, device=device)
    t_q = int(cu_q[-1])
    t_k = int(cu_k[-1])
    gen = torch.Generator(device=device).manual_seed(int(seed))
    qi = torch.randn((t_q, h_idx, d), generator=gen, device=device) * std
    ki = torch.randn((t_k, 1, d), generator=gen, device=device) * std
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
