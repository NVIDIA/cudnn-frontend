# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Gather-based fp32 references for Qwen Sparse Attention (QSA) and its index layout."""

import torch

GROUP = 12  # query heads per KV head that make_inputs draws by default. The references read theirs from the tensors.
D = 256
BLOCK = 4
TOPK_BLOCKS = 512
W = TOPK_BLOCKS * BLOCK + BLOCK - 1
SCALE = D**-0.5
CHUNK = 512  # query rows per gather, which bounds the fp32 K / V gathers to a few GB


def make_topk_idxs(seq_len, generator, cu_seqlens=None, width=W):
    """Index rows in the QSA indexer layout, selecting uniformly random complete blocks.

    Rows are packed-buffer token ids. With ``cu_seqlens`` (a Python list of sequence bounds) the blocks of every
    sequence start at its first token and the rows of its tokens select among them only.
    """
    device = generator.device
    bounds = [0, seq_len] if cu_seqlens is None else list(cu_seqlens)
    idx = torch.full((seq_len, width + 1), -1, dtype=torch.int64, device=device)
    for s, e in zip(bounds[:-1], bounds[1:]):
        L = e - s
        if L == 0:
            continue
        pos = torch.arange(L, device=device)
        ncb = (pos + 1) // BLOCK
        nsel = ncb.clamp(max=TOPK_BLOCKS)
        rows = torch.full((L, width + 1), -1, dtype=torch.int64, device=device)
        for r0 in range(0, L, 4096):  # rows per batch, which bounds the random-score tensor
            r1 = min(r0 + 4096, L)
            nb = int(ncb[r1 - 1])
            if nb == 0:
                continue
            scores = torch.rand((r1 - r0, nb), device=device, generator=generator)
            scores.masked_fill_(torch.arange(nb, device=device)[None, :] >= ncb[r0:r1, None], -1.0)
            top = scores.topk(min(TOPK_BLOCKS, nb), dim=1).indices
            top = top.masked_fill(torch.arange(top.shape[1], device=device)[None, :] >= nsel[r0:r1, None], -1)
            tok = torch.where(top[:, :, None] >= 0, s + top[:, :, None] * BLOCK + torch.arange(BLOCK, device=device), -1)
            rows[r0:r1, : tok.shape[1] * BLOCK] = tok.flatten(1)
        j = torch.arange(BLOCK - 1, device=device)
        in_tail = j[None, :] < ((pos + 1) % BLOCK)[:, None]
        rows.scatter_(1, torch.where(in_tail, nsel[:, None] * BLOCK + j, width), torch.where(in_tail, s + ncb[:, None] * BLOCK + j, -1))
        idx[s:e] = rows
    return idx[:, :width].to(torch.int32).contiguous()


def reference_forward(q, k, v, topk_idxs, output_dtype=torch.bfloat16, scale=SCALE):
    """bf16 output and fp32 natural-log LSE of the scaled scores, the backward's saved tensors."""
    h_q, h_kv = q.shape[1], k.shape[1]
    group = h_q // h_kv
    out = torch.empty_like(q, dtype=output_dtype)
    lse = torch.empty((q.shape[0], h_q), dtype=torch.float32, device=q.device)
    kf, vf = k.float(), v.float()
    for r0 in range(0, q.shape[0], CHUNK):
        r1 = min(r0 + CHUNK, q.shape[0])
        idx = topk_idxs[r0:r1].long()
        valid = (idx >= 0)[:, None, None, :]
        flat = idx.clamp(min=0).reshape(-1)
        ks = kf.index_select(0, flat).view(*idx.shape, h_kv, D)
        vs = vf.index_select(0, flat).view(*idx.shape, h_kv, D)
        s = torch.einsum("nhgd,nwhd->nhgw", q[r0:r1].float().view(-1, h_kv, group, D), ks) * scale
        s = s.masked_fill(~valid, float("-inf"))
        row_lse = s.logsumexp(-1)
        # an empty row keeps out = 0 and lse = -inf, as the forward kernels return
        o = torch.einsum("nhgw,nwhd->nhgd", torch.exp(s - row_lse[..., None]).masked_fill(~valid, 0), vs)
        out[r0:r1] = o.reshape(-1, h_q, D).to(out.dtype)
        lse[r0:r1] = row_lse.reshape(-1, h_q)
    return out, lse


def reference_backward(q, k, v, out, dout, lse, topk_idxs, scale=SCALE, dtype=torch.float32):
    """(dq, dk, dv) in ``dtype`` from the saved bf16 ``out`` and fp32 ``lse``, the operands the backward consumes.

    Not autograd: rows with few keys cancel in dP - Delta, so a Delta from the unrounded O misses the tolerance.
    """
    if out.dtype == torch.float32:
        lse = lse.T
    h_q, h_kv = q.shape[1], k.shape[1]
    group = h_q // h_kv
    kf, vf = k.to(dtype), v.to(dtype)
    dq = torch.empty(q.shape, dtype=dtype, device=q.device)
    dk = torch.zeros(k.shape, dtype=dtype, device=q.device)
    dv = torch.zeros(v.shape, dtype=dtype, device=q.device)
    for r0 in range(0, q.shape[0], CHUNK):
        r1 = min(r0 + CHUNK, q.shape[0])
        idx = topk_idxs[r0:r1].long()
        valid = (idx >= 0)[:, None, None, :]
        flat = idx.clamp(min=0).reshape(-1)
        ks = kf.index_select(0, flat).view(*idx.shape, h_kv, D)
        vs = vf.index_select(0, flat).view(*idx.shape, h_kv, D)
        qf = q[r0:r1].to(dtype).view(-1, h_kv, group, D)
        dof = dout[r0:r1].to(dtype).view(-1, h_kv, group, D)
        s = torch.einsum("nhgd,nwhd->nhgw", qf, ks) * scale
        # an empty row (lse = -inf) contributes nothing
        p = torch.exp(s.masked_fill(~valid, float("-inf")) - lse[r0:r1].to(dtype).view(-1, h_kv, group, 1)).masked_fill(~valid, 0)
        delta = (dof * out[r0:r1].to(dtype).view(-1, h_kv, group, D)).sum(-1, keepdim=True)
        ds = p * (torch.einsum("nhgd,nwhd->nhgw", dof, vs) - delta)
        dq[r0:r1] = (torch.einsum("nhgw,nwhd->nhgd", ds, ks) * scale).reshape(-1, h_q, D)
        dk.index_add_(0, flat, (torch.einsum("nhgw,nhgd->nwhd", ds, qf) * scale).reshape(-1, h_kv, D))
        dv.index_add_(0, flat, torch.einsum("nhgw,nhgd->nwhd", p, dof).reshape(-1, h_kv, D))
    return dq, dk, dv


def make_inputs(
    seq_len, seed, grad_scale=1.0, device="cuda", h_kv=2, cu_seqlens=None, width=W, saved_output_dtype=torch.bfloat16, h_q=None, dtype=torch.bfloat16
):
    """Random QSA backward operands. ``grad_scale`` shrinks dO to training-like gradient magnitudes.

    ``cu_seqlens`` (a Python list) packs several sequences into the T rows; the returned dict then carries it as an
    int32 device tensor. ``h_q`` defaults to GROUP query heads per KV head.
    """
    generator = torch.Generator(device=device).manual_seed(seed)
    h_q = GROUP * h_kv if h_q is None else h_q

    def randn(*shape):
        return torch.randn(shape, device=device, generator=generator, dtype=torch.float32).to(dtype)

    q, k, v = randn(seq_len, h_q, D), randn(seq_len, h_kv, D), randn(seq_len, h_kv, D)
    dout = (torch.randn((seq_len, h_q, D), device=device, generator=generator) * grad_scale).to(dtype)
    topk_idxs = make_topk_idxs(seq_len, generator, cu_seqlens, width)
    out, lse = reference_forward(q, k, v, topk_idxs, saved_output_dtype)
    if saved_output_dtype == torch.float32:
        lse = lse.T.contiguous()
    inputs = {"q": q, "k": k, "v": v, "out": out, "dout": dout, "lse": lse, "topk_idxs": topk_idxs}
    if cu_seqlens is not None:
        inputs["cu_seqlens"] = torch.tensor(cu_seqlens, dtype=torch.int32, device=device)
    return inputs


def assert_grads_close(name, actual, expected, rel_l2_tol=1e-2, row_rel_tol=5e-2, row_floor=0.1):
    """Global relative L2 error plus a per-(token, head) row bound that catches localized errors.

    Both bounds are relative because gradient magnitudes vary by orders of magnitude across rows.
    """
    a, e = actual.float(), expected.float()
    assert torch.isfinite(a).all(), f"{name} has non-finite values"
    err = a - e
    rel_l2 = float(err.norm() / e.norm().clamp_min(1e-30))
    row_ref = e.norm(dim=-1)
    row_rel = err.norm(dim=-1) / (row_ref + row_floor * row_ref.pow(2).mean().sqrt()).clamp_min(1e-30)
    worst = float(row_rel.max())
    assert rel_l2 <= rel_l2_tol, f"{name}: relative L2 error {rel_l2:.3e} > {rel_l2_tol}"
    assert worst <= row_rel_tol, f"{name}: worst row error {worst:.3e} > {row_rel_tol} at row {divmod(int(row_rel.argmax()), row_rel.shape[1])}"


def queries_behind_keys(bounds, queries, seed, device="cuda", h_q=12, h_kv=1, dtype=torch.bfloat16):
    """Operands of an indexed QSA call whose ``queries`` are the last rows of the K/V rows ``bounds`` describes.

    ``bounds`` (a Python list) holds the document boundaries of the K/V rows. Returns the operands of all K/V rows
    (index width 2052), the first query's key position ``Q0``, and the ``qsa_indexed_backward`` options of the
    ``causal_topk`` mode, whose ``cu_seqlens`` and ``max_seq_len`` describe the K/V rows. The rows from ``Q0`` on of
    ``q``, ``dout`` and ``topk_idxs`` are the call's queries.
    """
    keys = bounds[-1]
    packed = len(bounds) > 2
    inputs = make_inputs(
        keys,
        seed,
        device=device,
        h_kv=h_kv,
        cu_seqlens=bounds if packed else None,
        width=2052,
        saved_output_dtype=torch.float32,
        h_q=h_q,
        dtype=dtype,
    )
    options = {"selection_mode": "causal_topk", "max_seq_len": max(end - start for start, end in zip(bounds[:-1], bounds[1:]))}
    if packed:
        options["cu_seqlens"] = inputs["cu_seqlens"]
    return inputs, keys - queries, options
