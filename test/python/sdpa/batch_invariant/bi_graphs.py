# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Graphs, references and row maps for the batch-invariant attention class (SM100 / SM103 / SM107).

A :class:`Problem` is a list of requests (query tokens over keys, token-major bf16 tensors) and per-head sinks. The
builders run it through ``pygraph.sdpa`` with the ``BATCH_INVARIANT`` note in one graph form each -- THD queries over a
paged pool (one or two page tables, NHD or HND pages) or over ragged K/V, dense BHSD queries over dense or paged K/V --
and return every (request, token) row's O ``[Hq, D]`` and Stats ``[Hq]``. The FlashInfer references run the same
requests through FlashInfer's ``batch_invariant=True`` wrappers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import pytest
import torch

import cudnn

ENGINE = "sdpa_fwd_sm100_bi_class"
ARCHS = ((10, 0), (10, 3), (10, 7))


def device_cc():
    return torch.cuda.get_device_capability() if torch.cuda.is_available() else (0, 0)


requires_class = pytest.mark.skipif(device_cc() not in ARCHS, reason="the class runs on SM100, SM103 and SM107")


@dataclass
class Problem:
    """Requests ``(q_len, kv_len)`` of ``Hq`` / ``Hkv`` heads at head dim ``D``: request ``r``'s query tokens are the last
    ``q_len`` of its ``kv_len`` positions (bottom-right aligned)."""

    D: int
    Hq: int
    Hkv: int
    lens: List[Tuple[int, int]]
    seed: int = 0
    q: List[torch.Tensor] = field(default_factory=list)
    k: List[torch.Tensor] = field(default_factory=list)
    v: List[torch.Tensor] = field(default_factory=list)
    sinks: Optional[torch.Tensor] = None

    def __post_init__(self):
        gen = torch.Generator(device="cuda").manual_seed(self.seed)
        for ql, kl in self.lens:
            self.q.append(torch.randn(ql, self.Hq, self.D, generator=gen, device="cuda").to(torch.bfloat16))
            self.k.append(torch.randn(kl, self.Hkv, self.D, generator=gen, device="cuda").to(torch.bfloat16))
            self.v.append(torch.randn(kl, self.Hkv, self.D, generator=gen, device="cuda").to(torch.bfloat16))
        self.sinks = torch.linspace(-2.0, 2.0, self.Hq, device="cuda")

    @property
    def B(self) -> int:
        return len(self.lens)

    @property
    def q_lens(self):
        return [ql for ql, _ in self.lens]

    @property
    def kv_lens(self):
        return [kl for _, kl in self.lens]


Rows = Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]]


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16 if t.element_size() == 2 else torch.int32)


def assert_rows_equal(reference: Rows, rows: Rows, label: str) -> None:
    assert rows and rows.keys() == reference.keys(), label
    for key, (o, st) in rows.items():
        ref_o, ref_st = reference[key]
        assert torch.equal(bits(o), bits(ref_o)), f"{label}: O bits differ at (request, token) {key}"
        assert torch.equal(bits(st), bits(ref_st)), f"{label}: Stats bits differ at (request, token) {key}"


def _graph():
    return cudnn.pygraph(io_data_type=cudnn.data_type.BFLOAT16, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)


def _offsets(g, port, starts, multiplier, vp, dtype=torch.int64):
    t = torch.tensor(starts, dtype=dtype, device="cuda").view(-1, 1, 1, 1)
    node = g.tensor_like(t)
    port.set_ragged_offset(node).set_ragged_offset_multiplier(multiplier)
    vp[node] = t


def _lengths(g, values, vp):
    t = torch.tensor(values, dtype=torch.int32, device="cuda").view(-1, 1, 1, 1)
    node = g.tensor_like(t)
    vp[node] = t
    return node


def _starts(lens: Sequence[int], gap: int) -> List[int]:
    return [sum(lens[:i]) + (i + 1) * gap for i in range(len(lens) + 1)]


def _packed(parts: Sequence[torch.Tensor], starts: Sequence[int]) -> torch.Tensor:
    out = torch.full((starts[-1], *parts[0].shape[1:]), float("nan"), dtype=parts[0].dtype, device="cuda")
    for x, lo in zip(parts, starts):
        out[lo : lo + x.shape[0]] = x
    return out


class Built:
    """A built graph, its variant pack and its row map."""

    def __init__(self, g, vp, out, row):
        self.g, self.vp, self.out, self.row = g, vp, out, row
        self.g.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
        self.g.validate()
        self.g.build_operation_graph()
        self.g.create_execution_plans([cudnn.heur_mode.A])
        names = [self.g.get_plan_name_at_index(i) for i in range(len(self.g.plans))]
        assert names == [ENGINE], names
        self.g.check_support()
        self.g.build_plans()
        self.ws = torch.empty(max(1, self.g.get_workspace_size()), dtype=torch.uint8, device="cuda")

    def launch(self, problem: Problem) -> Rows:
        for t in self.out.values():
            t.fill_(float("nan"))
        self.ws.fill_(0xFF)  # the workspace's contents never matter
        self.g.execute(self.vp, self.ws)
        torch.cuda.synchronize()
        return {(r, i): tuple(x.clone() for x in self.row(r, i)) for r in range(problem.B) for i in range(problem.q_lens[r])}


def _sdpa(g, p: Problem, q, k, v, ql, kl, *, causal, window, sinks, stats_log2, vp, **paging):
    sink = None
    if sinks:
        sink = g.tensor(dim=[1, p.Hq, 1, 1], stride=[p.Hq, 1, 1, 1], data_type=cudnn.data_type.FLOAT)
        vp[sink] = p.sinks.view(1, p.Hq, 1, 1)
    mask = {"use_causal_mask_bottom_right": True} if causal else {}
    if window is not None:
        mask["diagonal_band_left_bound"] = window + 1
    return g.sdpa(
        q=q,
        k=k,
        v=v,
        generate_stats=True,
        attn_scale=1.0 / math.sqrt(p.D),
        use_padding_mask=True,
        seq_len_q=ql,
        seq_len_kv=kl,
        sink_token=sink,
        stats_use_log2=stats_log2,
        **mask,
        **paging,
    )


def _pool(p: Problem, page: int, hnd: bool, seed: int = 77, nan_junk: bool = True):
    """A paged pool holding every request's keys in shuffled pages; spare pages and every row past a request's last key
    hold NaN. Returns ``(k_pool, v_pool, table)``: pools ``[pages, Hkv, page, D]`` (an NHD or HND storage order) and the
    ``(B, 1, max_pages, 1)`` table, padded with a NaN page."""
    gen = torch.Generator().manual_seed(seed)
    counts = [-(-kl // page) for kl in p.kv_lens]
    total = sum(counts) + 3
    order = torch.randperm(total, generator=gen).tolist()
    shape = (total, p.Hkv, page, p.D) if hnd else (total, page, p.Hkv, p.D)
    fill = float("nan") if nan_junk else 0.0
    pools = [torch.full(shape, fill, dtype=torch.bfloat16, device="cuda") for _ in range(2)]
    table = torch.full((p.B, 1, max(1, max(counts)), 1), order[-1], dtype=torch.int32)
    used = 0
    for b, kl in enumerate(p.kv_lens):
        for i in range(counts[b]):
            phys = order[used]
            used += 1
            table[b, 0, i, 0] = phys
            lo, hi = i * page, min(kl, (i + 1) * page)
            for pool, src in zip(pools, (p.k[b], p.v[b])):
                rows = src[lo:hi]
                if hnd:
                    pool[phys, :, : hi - lo] = rows.transpose(0, 1)
                else:
                    pool[phys, : hi - lo] = rows
    views = [pool if hnd else pool.permute(0, 2, 1, 3) for pool in pools]  # [pages, Hkv, page, D]
    return views[0], views[1], table.cuda()


def thd(
    p: Problem,
    *,
    page: Optional[int] = None,
    causal: bool = True,
    window: Optional[int] = None,
    sinks: bool = False,
    stats_log2: bool = False,
    gaps: Tuple[int, int, int, int] = (0, 0, 0, 0),
    hnd: bool = False,
    two_tables: bool = True,
    offsets_dtype=torch.int64,
) -> Built:
    """THD queries (ragged Q, O and Stats, each with its own offsets tensor and ``gaps`` spare tokens before each
    sequence) over paged K/V (``page``; two page tables when ``two_tables``) or over ragged K/V."""
    g, vp = _graph(), {}
    D, Hq, Hkv, B = p.D, p.Hq, p.Hkv, p.B
    s_q = max(p.q_lens)
    starts_q = _starts(p.q_lens, gaps[0])
    q = g.tensor(dim=[B, Hq, s_q, D], stride=[s_q * Hq * D, D, Hq * D, 1], data_type=cudnn.data_type.BFLOAT16)
    _offsets(g, q, starts_q, Hq * D, vp, offsets_dtype)
    vp[q] = _packed(p.q, starts_q)
    paging = {}
    if page is None:
        s_kv = max(p.kv_lens)
        starts_kv = _starts(p.kv_lens, gaps[1])
        k = g.tensor(dim=[B, Hkv, s_kv, D], stride=[s_kv * Hkv * D, D, Hkv * D, 1], data_type=cudnn.data_type.BFLOAT16)
        v = g.tensor(dim=[B, Hkv, s_kv, D], stride=[s_kv * Hkv * D, D, Hkv * D, 1], data_type=cudnn.data_type.BFLOAT16)
        t = torch.tensor(starts_kv, dtype=offsets_dtype, device="cuda").view(-1, 1, 1, 1)
        node = g.tensor_like(t)
        k.set_ragged_offset(node).set_ragged_offset_multiplier(Hkv * D)
        v.set_ragged_offset(node).set_ragged_offset_multiplier(Hkv * D)
        vp[node] = t
        vp[k], vp[v] = _packed(p.k, starts_kv), _packed(p.v, starts_kv)
    else:
        kp, vpool, table = _pool(p, page, hnd)
        k = g.tensor(dim=list(kp.shape), stride=list(kp.stride()), data_type=cudnn.data_type.BFLOAT16)
        v = g.tensor(dim=list(vpool.shape), stride=list(vpool.stride()), data_type=cudnn.data_type.BFLOAT16)
        vp[k], vp[v] = kp, vpool
        tk = g.tensor_like(table)
        vp[tk] = table
        tv = tk
        if two_tables:
            tv = g.tensor_like(table)
            vp[tv] = table.clone()
        paging = dict(paged_attention_k_table=tk, paged_attention_v_table=tv, paged_attention_max_seq_len_kv=table.shape[2] * page)
    ql, kl = _lengths(g, p.q_lens, vp), _lengths(g, p.kv_lens, vp)
    o, st = _sdpa(g, p, q, k, v, ql, kl, causal=causal, window=window, sinks=sinks, stats_log2=stats_log2, vp=vp, **paging)
    starts_o, starts_s = _starts(p.q_lens, gaps[2]), _starts(p.q_lens, gaps[3])
    out = {
        "o": torch.empty(starts_o[-1], Hq, D, dtype=torch.bfloat16, device="cuda"),
        "stats": torch.empty(starts_s[-1], Hq, dtype=torch.float32, device="cuda"),
    }
    o.set_output(True).set_dim([B, Hq, s_q, D]).set_stride([s_q * Hq * D, D, Hq * D, 1])
    _offsets(g, o, starts_o, Hq * D, vp, offsets_dtype)
    st.set_output(True).set_dim([B, Hq, s_q, 1]).set_stride([s_q * Hq, 1, Hq, 1]).set_data_type(cudnn.data_type.FLOAT)
    _offsets(g, st, starts_s, Hq, vp, offsets_dtype)
    vp[o], vp[st] = out["o"], out["stats"]
    built = Built(g, vp, out, lambda r, i: (out["o"][starts_o[r] + i], out["stats"][starts_s[r] + i]))
    built.kv_lens = vp[kl]
    built.gap_rows = {"o": [i for lo in starts_o[:-1] for i in range(lo - gaps[2], lo)], "stats": [i for lo in starts_s[:-1] for i in range(lo - gaps[3], lo)]}
    return built


def dense(p: Problem, *, page: Optional[int] = None, causal: bool = True, window: Optional[int] = None, sinks: bool = False, stats_log2: bool = False) -> Built:
    """Dense padded BHSD queries, O and Stats ``(B, Hq, S_q, 1)``; dense padded BHSD K/V, or a paged pool."""
    g, vp = _graph(), {}
    D, Hq, Hkv, B = p.D, p.Hq, p.Hkv, p.B
    s_q, s_kv = max(p.q_lens), max(p.kv_lens)
    qd = torch.full((B, Hq, s_q, D), float("nan"), dtype=torch.bfloat16, device="cuda")
    for b in range(B):
        qd[b, :, : p.q_lens[b]] = p.q[b].transpose(0, 1)
    q = g.tensor_like(qd)
    vp[q] = qd
    paging = {}
    if page is None:
        kd, vd = (torch.full((B, Hkv, s_kv, D), float("nan"), dtype=torch.bfloat16, device="cuda") for _ in range(2))
        for b in range(B):
            kd[b, :, : p.kv_lens[b]] = p.k[b].transpose(0, 1)
            vd[b, :, : p.kv_lens[b]] = p.v[b].transpose(0, 1)
        k, v = g.tensor_like(kd), g.tensor_like(vd)
        vp[k], vp[v] = kd, vd
    else:
        kp, vpool, table = _pool(p, page, hnd=False)
        k = g.tensor(dim=list(kp.shape), stride=list(kp.stride()), data_type=cudnn.data_type.BFLOAT16)
        v = g.tensor(dim=list(vpool.shape), stride=list(vpool.stride()), data_type=cudnn.data_type.BFLOAT16)
        vp[k], vp[v] = kp, vpool
        tk, tv = g.tensor_like(table), g.tensor_like(table)
        vp[tk], vp[tv] = table, table.clone()
        paging = dict(paged_attention_k_table=tk, paged_attention_v_table=tv, paged_attention_max_seq_len_kv=table.shape[2] * page)
    ql, kl = _lengths(g, p.q_lens, vp), _lengths(g, p.kv_lens, vp)
    o, st = _sdpa(g, p, q, k, v, ql, kl, causal=causal, window=window, sinks=sinks, stats_log2=stats_log2, vp=vp, **paging)
    out = {
        "o": torch.empty(B, Hq, s_q, D, dtype=torch.bfloat16, device="cuda"),
        "stats": torch.empty(B, Hq, s_q, 1, dtype=torch.float32, device="cuda"),
    }
    o.set_output(True).set_dim(list(out["o"].shape)).set_stride(list(out["o"].stride()))
    st.set_output(True).set_dim(list(out["stats"].shape)).set_stride(list(out["stats"].stride())).set_data_type(cudnn.data_type.FLOAT)
    vp[o], vp[st] = out["o"], out["stats"]
    built = Built(g, vp, out, lambda r, i: (out["o"][r, :, i], out["stats"][r, :, i, 0]))
    built.kv_lens = vp[kl]
    return built


def reference(p: Problem, *, causal=True, window=None, sinks=False) -> Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]]:
    """FP64 rows: O and the natural-log Stats of every (request, token)."""
    out = {}
    g = p.Hq // p.Hkv
    for r, (ql, kl) in enumerate(p.lens):
        q, k, v = (x.double() for x in (p.q[r], p.k[r], p.v[r]))
        s = torch.einsum("qhd,khd->hqk", q, k.repeat_interleave(g, 1)) / math.sqrt(p.D)
        pos = torch.arange(kl - ql, kl, device="cuda")[:, None]
        key = torch.arange(kl, device="cuda")[None, :]
        masked = (key > pos) if causal else torch.zeros_like(key > pos)
        if window is not None:
            masked |= key < pos - window
        s = s.masked_fill(masked, -torch.inf)
        lse = s.logsumexp(-1)
        if sinks:
            lse = torch.logaddexp(lse, p.sinks.double()[:, None])
        o = torch.einsum("hqk,khd->qhd", torch.exp(s - lse[..., None]), v.repeat_interleave(g, 1))
        for i in range(ql):
            out[(r, i)] = (o[i], lse[:, i])
    return out


def flashinfer_rows(p: Problem, kind: str, *, page: int = 16, causal=True, window=None, sinks=False) -> Rows:
    """The rows of FlashInfer's ``batch_invariant=True`` wrapper ``kind`` (``"paged"``, ``"ragged"``, ``"decode"``) on the
    same requests, with base-2 LSE."""
    flashinfer = pytest.importorskip("flashinfer")
    D, Hq, Hkv = p.D, p.Hq, p.Hkv
    ws = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")
    qo = torch.tensor(_starts(p.q_lens, 0), dtype=torch.int32, device="cuda")
    q = torch.cat(p.q)
    wl = -1 if window is None else window
    sink = p.sinks if sinks else None
    if kind == "ragged":
        kv = torch.tensor(_starts(p.kv_lens, 0), dtype=torch.int32, device="cuda")
        w = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(ws, "NHD", batch_invariant=True)
        w.plan(qo, kv, Hq, Hkv, D, causal=causal, q_data_type=torch.bfloat16, window_left=wl)
        if sinks:
            w._sinks = sink
        out, lse = w.run(q, torch.cat(p.k), torch.cat(p.v), return_lse=True)
    else:
        kp, vpool, table = _pool(p, page, hnd=False, nan_junk=False)
        counts = [-(-kl // page) for kl in p.kv_lens]
        indptr = torch.tensor(_starts(counts, 0), dtype=torch.int32, device="cuda")
        indices = torch.cat([table[b, 0, : counts[b], 0] for b in range(p.B)])
        last = torch.tensor([kl - (c - 1) * page for kl, c in zip(p.kv_lens, counts)], dtype=torch.int32, device="cuda")
        cache = (kp.permute(0, 2, 1, 3), vpool.permute(0, 2, 1, 3))  # back to [pages, page, Hkv, D]
        if kind == "decode":
            assert all(ql == 1 for ql in p.q_lens)
            w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws, "NHD", batch_invariant=True)
            w.plan(indptr, indices, last, Hq, Hkv, D, page, q_data_type=torch.bfloat16, window_left=wl)
            out, lse = w.run(q, cache, return_lse=True, sinks=sink)
        else:
            w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, "NHD", batch_invariant=True)
            w.plan(qo, indptr, indices, last, Hq, Hkv, D, page, causal=causal, q_data_type=torch.bfloat16, window_left=wl)
            out, lse = w.run(q, cache, return_lse=True, sinks=sink)
    torch.cuda.synchronize()
    starts = _starts(p.q_lens, 0)
    return {(r, i): (out[starts[r] + i].clone(), lse[starts[r] + i].clone()) for r in range(p.B) for i in range(p.q_lens[r])}
