# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The batch-invariant SDPA forward classes (SM90; SM100 / SM103) through the public graph API.

One token-level problem -- requests whose lengths cross the class's 512-key chunks -- runs through every graph form
that requests the ``BATCH_INVARIANT`` numerical note. A segment ``(request, q_lo, kv_len)`` runs the request's query
tokens ``[q_lo, kv_len)`` over its keys ``[0, kv_len)`` under bottom-right causal masking, so token ``p`` always sees
keys ``[0, p]``: a full prefill, a chunked prefill, one decode step and a multi-token decode step are all segments.
Every (request, token, head) row must carry the same O and Stats bits in every layout (dense padded, THD ragged, paged
K/V under THD or dense Q), batch composition, plan and launch, and stay within tolerance of an FP64 reference.
"""

import math

import pytest
import torch

import cudnn
from frost_test_utils import _SM, requires_dsl

# Per arch: the class's engine, whether it serves THD queries, its head dims besides 128, and whether its split
# placement serves THD queries over paged K/V.
_CLASSES = {
    90: ("sdpa_fwd_sm90_bi", True, (64, 256, 512, (192, 128)), True),
    100: ("sdpa_fwd_sm100_bi", True, (64, 256), False),
    103: ("sdpa_fwd_sm100_bi", True, (64, 256), False),
}
pytestmark = [requires_dsl, pytest.mark.skipif(_SM not in _CLASSES, reason="requires native SM90, SM100 or SM103")]

BI, THD_Q, EXTRA_DIMS, THD_SPLIT = _CLASSES.get(_SM, (None, False, (), False))
THD_SPLIT_LABELS = {"THD-Q paged decode", "THD-Q paged multi-token decode"} if THD_SPLIT else set()
# Head dims whose paged decode is also checked across every plan and batch composition (the swap-AB placement's own width).
DECODE_PLAN_DIMS = {100: (256,), 103: (256,)}.get(_SM, ())
# Head dims whose class takes FP8 K/V (widened exactly into the half KV ring; the caller folds the scales).
FP8_KV_DIMS = {100: (64, 128), 103: (64, 128)}.get(_SM, ())
# Head dims whose class takes NVFP4 K/V (E2M1 values times their E4M3 block scales, widened exactly into the half KV ring).
NVFP4_KV_DIMS = {100: (64, 128), 103: (64, 128)}.get(_SM, ())
# Head dims whose class takes per-token FP8 K/V (float32 K / V scales per (token, KV head), applied in the softmax).
TOKEN_KV_DIMS = {100: (64, 128), 103: (64, 128)}.get(_SM, ())
H_Q, H_KV = 8, 2
LENGTHS = (1100, 517, 64, 1)
# D256 folds 2048-key chunks: its requests cross them (and the merged-O scratch's merges).
LENGTHS_D256 = (4500, 2100, 64, 1)


def _lengths_for(d):
    return LENGTHS_D256 if d == 256 else LENGTHS


_CUDNN_DTYPES = {
    torch.bfloat16: cudnn.data_type.BFLOAT16,
    torch.float16: cudnn.data_type.HALF,
    torch.float8_e4m3fn: cudnn.data_type.FP8_E4M3,
    torch.float8_e5m2: cudnn.data_type.FP8_E5M2,
}


def _io(dtype):
    return _CUDNN_DTYPES[dtype]


def _dims(d):
    """``d`` is one head dim or a ``(D_QK, D_V)`` pair."""
    return (d, d) if isinstance(d, int) else d


def _problem(dtype, d, lengths=LENGTHS, seed=1234, kv_dtype=None):
    """Per request (Q, K, V); K and V are stored as ``kv_dtype`` (default: ``dtype``)."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    dq, dv = _dims(d)
    kv_dtype = kv_dtype or dtype
    reqs = []
    for n in lengths:
        q, k, v = (torch.randn(n, h, w, generator=gen, device="cuda", dtype=torch.float32) for h, w in ((H_Q, dq), (H_KV, dq), (H_KV, dv)))
        reqs.append((q.to(dtype), k.to(kv_dtype), v.to(kv_dtype)))
    return reqs


# The E2M1 code points: code c is ``_E2M1[c]`` (sign in bit 3).
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
# An E4M3 NaN: the scale of every spare NVFP4 row, so the row reads NaN as the half pools' spare rows do.
_E4M3_NAN = 0x7F


def _nvfp4_problem(dtype, d, lengths=LENGTHS, seed=1234):
    """Per request (Q, K, V) with K and V the exact half values of an NVFP4 cache, and per request the cache itself:
    ``((K codes, K scales), (V codes, V scales))``, one E2M1 code per value and one E4M3 scale per 16 d elements."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    dq, dv = _dims(d)
    points = torch.tensor(_E2M1, device="cuda")
    reqs, quant = [], []
    for n in lengths:
        q = torch.randn(n, H_Q, dq, generator=gen, device="cuda").to(dtype)
        kv, cache = [], []
        for w in (dq, dv):
            codes = torch.randint(0, 16, (n, H_KV, w), generator=gen, device="cuda", dtype=torch.uint8)
            exponent = torch.randint(-5, 0, (n, H_KV, w // 16), generator=gen, device="cuda")
            mantissa = torch.randint(0, 8, (n, H_KV, w // 16), generator=gen, device="cuda")
            scales = (torch.exp2(exponent.float()) * (1 + mantissa / 8)).to(torch.float8_e4m3fn)
            # e2m1 * e4m3 is exact in either half type.
            kv.append((points[codes.long()] * scales.float().repeat_interleave(16, -1)).to(dtype))
            cache.append((codes, scales))
        reqs.append((q, *kv))
        quant.append(tuple(cache))
    return reqs, quant


def _nvfp4_nodes(g, codes, scales, vp):
    """An NVFP4 operand: the FP4_E2M1 node over its byte container (two codes per byte, low nibble first, in the codes'
    own layout) and the E4M3 scale node."""
    node = g.tensor(dim=list(codes.shape), stride=list(codes.stride()), data_type=cudnn.data_type.FP4_E2M1)
    order = sorted(range(codes.dim()), key=lambda i: -codes.stride(i))
    storage = codes.permute(order)
    vp[node] = (storage[..., 0::2] | (storage[..., 1::2] << 4)).permute([order.index(i) for i in range(codes.dim())])
    sf = g.tensor_like(scales)
    vp[sf] = scales
    return node, sf


def _nvfp4_store(shape, d):
    """Zero codes under NaN scales: an NVFP4 store whose every row reads NaN until written."""
    codes = torch.zeros(*shape, d, dtype=torch.uint8, device="cuda")
    scales = torch.full((*shape, d // 16), _E4M3_NAN, dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn)
    return codes, scales


def _v_sf_swizzle(scales):
    """A paged V's block scales ``(pages, heads, page, n)`` in the 4-token swizzle: within each group of four tokens of a page
    and head, block ``b`` of token ``t`` moves to token ``(t // 4) * 4 + b // (n / 4)``, block ``(b % (n / 4)) * 4 + t % 4``."""
    n = scales.shape[-1]
    t = torch.arange(scales.shape[2], device=scales.device)[:, None]
    b = torch.arange(n, device=scales.device)[None, :]
    out = torch.empty_like(scales).view(torch.uint8)
    out[:, :, (t // 4) * 4 + b // (n // 4), (b % (n // 4)) * 4 + t % 4] = scales.view(torch.uint8)
    return out.view(scales.dtype)


def _token_problem(dtype, d, lengths=LENGTHS, seed=1234, kv_dtype=torch.float8_e4m3fn):
    """Per request (Q, K, V) over an FP8 cache, and per request its float32 scales ``(K scales, V scales)``, one per (token,
    KV head): ``2^u * (1 + f)`` with ``u`` in [-1, 1) and ``f`` in [0, 1)."""
    reqs = _problem(dtype, d, lengths=lengths, seed=seed, kv_dtype=kv_dtype)
    gen = torch.Generator(device="cuda").manual_seed(seed + 1)
    token = []
    for q, _, _ in reqs:
        shape = (q.shape[0], H_KV)
        token.append(
            tuple(
                torch.exp2(torch.randint(-1, 1, shape, generator=gen, device="cuda").float()) * (1 + torch.rand(shape, generator=gen, device="cuda"))
                for _ in range(2)
            )
        )
    return reqs, token


def _graph(dtype):
    return cudnn.pygraph(io_data_type=_io(dtype), intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)


def _sdpa(g, q, k, v, ql, kl, d, sink=None, window=None, **paging):
    return g.sdpa(
        q=q,
        k=k,
        v=v,
        generate_stats=True,
        attn_scale=1.0 / math.sqrt(_dims(d)[0]),
        use_causal_mask_bottom_right=True,
        use_padding_mask=True,
        seq_len_q=ql,
        seq_len_kv=kl,
        sink_token=sink,
        diagonal_band_left_bound=window,
        **paging,
    )


def _plans(g):
    """Request the class, then build every plan the note offers. Returns the plan indices."""
    g.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    names = [g.get_plan_name_at_index(i) for i in range(len(g.plans))]
    assert names and all(name.startswith(BI) for name in names), names
    g.check_support()
    # One plan at a time: building all plans at once drops a plan that fails to build instead of raising.
    for i in reversed(range(len(g.plans))):
        g.select_plan(i)
        g.build_plans()
    return range(len(g.plans))


def _ragged(g, x, rows_per_token, starts, vp):
    ro = torch.tensor(starts, dtype=torch.int64, device="cuda").view(-1, 1, 1, 1)
    node = g.tensor_like(ro)
    x.set_ragged_offset(node).set_ragged_offset_multiplier(rows_per_token)
    vp[node] = ro


def _lengths(g, values, vp):
    t = torch.tensor(values, dtype=torch.int32, device="cuda").view(-1, 1, 1, 1)
    node = g.tensor_like(t)
    vp[node] = t
    return node


class _Run:
    """A built graph over a list of segments; ``rows()`` maps (request, token) -> (O [H_q, D], Stats [H_q])."""

    def __init__(self, g, vp, out, segments, plans):
        self.g, self.vp, self.out, self.segments, self.plans = g, vp, out, segments, plans
        self.ws = torch.empty(max(g.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")

    def launch(self, plan=None):
        if plan is not None:
            self.g.select_plan(plan)
            self.g.build_plans()
            # Each plan sizes its own workspace: a split placement holds its chunk partials there.
            self.ws = torch.empty(max(self.g.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
        self.out["o"].fill_(float("nan"))
        self.out["stats"].fill_(float("nan"))
        # 255 everywhere: also the D256 merged-O scratch's slot locks, which the binder must reset before the launch.
        self.ws.fill_(255)
        self.g.execute(self.vp, self.ws)
        torch.cuda.synchronize()
        return self.rows()

    def rows(self):
        """A snapshot: the rows are copies, so a later launch into the same buffers cannot change a saved reference."""
        result = {}
        for i, (r, q_lo, kv_len) in enumerate(self.segments):
            for j in range(kv_len - q_lo):
                result[(r, q_lo + j)] = tuple(t.clone() for t in self.out["row"](i, j))
        return result


def _starts(lens, gap):
    """Each sequence's first token with ``gap`` spare tokens before it: compact prefixes when ``gap`` is 0."""
    return [sum(lens[:i]) + (i + 1) * gap for i in range(len(lens) + 1)]


def _store(parts, starts, gap):
    """The sequences at ``starts``, NaN in every gap."""
    out = torch.full((starts[-1], *parts[0].shape[1:]), float("nan"), dtype=parts[0].dtype, device="cuda")
    for x, lo in zip(parts, starts):
        out[lo : lo + x.shape[0]] = x
    return out


def _thd(reqs, segments, d, dtype, sink=None, window=None, page=None, gaps=(0, 0, 0, 0, 0), soft_cap=None):
    """THD (ragged) queries; K/V ragged too, or paged with permuted tables and NaN-filled spare pages. ``gaps`` puts the
    Q, K, V, O and Stats sequences at independent, noncompact origins: that many spare tokens before each sequence."""
    g, vp = _graph(dtype), {}
    dq, dv = _dims(d)
    b = len(segments)
    q_lens = [kv - lo for _, lo, kv in segments]
    kv_lens = [kv for _, _, kv in segments]
    s_q, s_kv = max(q_lens), max(kv_lens)
    starts_q = _starts(q_lens, gaps[0])
    q_store = _store([reqs[r][0][lo:kv] for r, lo, kv in segments], starts_q, gaps[0])
    q = g.tensor(dim=[b, H_Q, s_q, dq], stride=[s_q * H_Q * dq, dq, H_Q * dq, 1], data_type=_io(dtype))
    _ragged(g, q, H_Q * dq, starts_q, vp)
    vp[q] = q_store
    paging = {}
    if page is None:
        kv = {}
        for idx, name, w in ((1, "k", dq), (2, "v", dv)):
            starts_kv = _starts(kv_lens, gaps[idx])
            store = _store([reqs[r][idx][:n] for r, _, n in segments], starts_kv, gaps[idx])
            node = g.tensor(dim=[b, H_KV, s_kv, w], stride=[s_kv * H_KV * w, w, H_KV * w, 1], data_type=_io(store.dtype))
            _ragged(g, node, H_KV * w, starts_kv, vp)
            vp[node] = store
            kv[name] = node
    else:
        kv, paging = _paged_kv(g, reqs, segments, d, dtype, page, vp)
    ql, kl = _lengths(g, q_lens, vp), _lengths(g, kv_lens, vp)
    sink_node = None
    if sink is not None:
        sink_t = sink.view(1, H_Q, 1, 1)
        sink_node = g.tensor_like(sink_t)
        vp[sink_node] = sink_t
    o, st = _sdpa(g, q, kv["k"], kv["v"], ql, kl, d, sink=sink_node, window=window, logits_soft_cap=soft_cap, **paging)
    starts_o, starts_st = _starts(q_lens, gaps[3]), _starts(q_lens, gaps[4])
    out = {"o": torch.empty(starts_o[-1], H_Q, dv, dtype=dtype, device="cuda"), "stats": torch.empty(starts_st[-1], H_Q, dtype=torch.float32, device="cuda")}
    o.set_output(True).set_dim([b, H_Q, s_q, dv]).set_stride([s_q * H_Q * dv, dv, H_Q * dv, 1])
    _ragged(g, o, H_Q * dv, starts_o, vp)
    st.set_output(True).set_dim([b, H_Q, s_q, 1]).set_stride([s_q * H_Q, 1, H_Q, 1]).set_data_type(cudnn.data_type.FLOAT)
    _ragged(g, st, H_Q, starts_st, vp)
    vp[o], vp[st] = out["o"], out["stats"]
    out["row"] = lambda i, j: (out["o"][starts_o[i] + j], out["stats"][starts_st[i] + j])
    out["gaps"] = {k: [i for lo in starts[:-1] for i in range(lo - gap, lo)] for k, starts, gap in (("o", starts_o, gaps[3]), ("stats", starts_st, gaps[4]))}
    return _Run(g, vp, out, segments, _plans(g))


def _paged_kv(g, reqs, segments, d, dtype, page, vp, quant=None, nhd=False, v_sf_swizzled=False, token=None):
    """A shared K/V pool: each segment's pages in a random order, every unreferenced page and every row past a
    segment's length NaN. ``quant`` (from :func:`_nvfp4_problem`) stores the requests' NVFP4 cache instead, its V block
    scales in the 4-token swizzle with ``v_sf_swizzled``; ``token`` (from :func:`_token_problem`) adds the requests' per-token
    K / V scales, NaN at the same spare rows. The pages are HND ([page, head, row, d] in memory), or NHD ([page, row, head, d])
    with ``nhd``."""
    gen = torch.Generator().manual_seed(77)
    max_pages = max(-(-kv // page) for _, _, kv in segments)
    count = sum(-(-kv // page) for _, _, kv in segments) + 3
    order = torch.randperm(count, generator=gen).tolist()
    shape = (count, page, H_KV) if nhd else (count, H_KV, page)
    if quant is None:
        pools = [(torch.full((*shape, w), float("nan"), dtype=reqs[0][idx].dtype, device="cuda"),) for w, idx in zip(_dims(d), (1, 2))]
    else:
        pools = [_nvfp4_store(shape, w) for w in _dims(d)]
    if token is not None:
        # The per-token scales ride each operand's pool as a second store: (pages, heads, page, 1).
        pools = [(*pool, torch.full((*shape, 1), float("nan"), dtype=torch.float32, device="cuda")) for pool in pools]
    if nhd:
        pools = [tuple(x.transpose(1, 2) for x in pool) for pool in pools]
    table = torch.full((len(segments), 1, max_pages, 1), count - 1, dtype=torch.int32)
    used = 0
    for i, (r, _, kv) in enumerate(segments):
        for p in range(-(-kv // page)):
            phys = order[used]
            used += 1
            table[i, 0, p, 0] = phys
            lo, hi = p * page, min(kv, (p + 1) * page)
            for pool, idx in zip(pools, (1, 2)):
                parts = (reqs[r][idx],) if quant is None else quant[r][idx - 1]
                if token is not None:
                    parts = (*parts, token[r][idx - 1][..., None])
                for store, x in zip(pool, parts):
                    store[phys, :, : hi - lo] = x[lo:hi].transpose(0, 1)
    table = table.cuda()
    nodes, paging = {}, {}
    if v_sf_swizzled:
        pools[1] = (pools[1][0], _v_sf_swizzle(pools[1][1]))
        paging["sf_v_swizzled"] = True
    for name, pool in zip(("k", "v"), pools):
        if quant is None:
            nodes[name] = g.tensor_like(pool[0])
            vp[nodes[name]] = pool[0]
        else:
            nodes[name], paging["sf_" + name] = _nvfp4_nodes(g, *pool[:2], vp)
        if token is not None:
            paging["sf_" + name] = g.tensor_like(pool[-1])
            vp[paging["sf_" + name]] = pool[-1]
    tables = []
    for _ in range(2):
        t = g.tensor_like(table)
        vp[t] = table
        tables.append(t)
    return nodes, dict(paging, paged_attention_k_table=tables[0], paged_attention_v_table=tables[1], paged_attention_max_seq_len_kv=max_pages * page)


def _dense(reqs, segments, d, dtype, sink=None, window=None, page=None, quant=None, nhd=False, v_sf_swizzled=False, token=None, soft_cap=None):
    """Dense padded queries [B, H_q, S_q, D]; dense padded K/V, or paged K/V (HND pages, or NHD with ``nhd``).
    ``quant`` (from :func:`_nvfp4_problem`) stores the requests' NVFP4 cache as K/V instead of their half values; ``token``
    (from :func:`_token_problem`) binds the FP8 cache's per-token K / V scales."""
    g, vp = _graph(dtype), {}
    dq, dv = _dims(d)
    b = len(segments)
    q_lens = [kv - lo for _, lo, kv in segments]
    kv_lens = [kv for _, _, kv in segments]
    s_q, s_kv = max(q_lens), max(kv_lens)
    q_store = torch.full((b, H_Q, s_q, dq), float("nan"), dtype=dtype, device="cuda")
    for i, (r, lo, kv) in enumerate(segments):
        q_store[i, :, : kv - lo] = reqs[r][0][lo:kv].transpose(0, 1)
    q = g.tensor_like(q_store)
    vp[q] = q_store
    paging = {}
    if page is None:
        kv = {}
        for idx, name, w in ((1, "k", dq), (2, "v", dv)):
            if quant is None:
                stores = (torch.full((b, H_KV, s_kv, w), float("nan"), dtype=reqs[0][idx].dtype, device="cuda"),)
            else:
                stores = _nvfp4_store((b, H_KV, s_kv), w)
            if token is not None:
                stores = (*stores, torch.full((b, H_KV, s_kv, 1), float("nan"), dtype=torch.float32, device="cuda"))
            for i, (r, _, n) in enumerate(segments):
                parts = (reqs[r][idx],) if quant is None else quant[r][idx - 1]
                if token is not None:
                    parts = (*parts, token[r][idx - 1][..., None])
                for store, x in zip(stores, parts):
                    store[i, :, :n] = x[:n].transpose(0, 1)
            if quant is None:
                kv[name] = g.tensor_like(stores[0])
                vp[kv[name]] = stores[0]
            else:
                kv[name], paging["sf_" + name] = _nvfp4_nodes(g, *stores[:2], vp)
            if token is not None:
                paging["sf_" + name] = g.tensor_like(stores[-1])
                vp[paging["sf_" + name]] = stores[-1]
    else:
        kv, paging = _paged_kv(g, reqs, segments, d, dtype, page, vp, quant=quant, nhd=nhd, v_sf_swizzled=v_sf_swizzled, token=token)
    ql, kl = _lengths(g, q_lens, vp), _lengths(g, kv_lens, vp)
    sink_node = None
    if sink is not None:
        sink_t = sink.view(1, H_Q, 1, 1)
        sink_node = g.tensor_like(sink_t)
        vp[sink_node] = sink_t
    o, st = _sdpa(g, q, kv["k"], kv["v"], ql, kl, d, sink=sink_node, window=window, logits_soft_cap=soft_cap, **paging)
    out = {"o": torch.empty(b, H_Q, s_q, dv, dtype=dtype, device="cuda"), "stats": torch.empty(b, H_Q, s_q, 1, dtype=torch.float32, device="cuda")}
    o.set_output(True).set_dim(list(out["o"].shape)).set_stride(list(out["o"].stride()))
    st.set_output(True).set_dim(list(out["stats"].shape)).set_stride(list(out["stats"].stride())).set_data_type(cudnn.data_type.FLOAT)
    vp[o], vp[st] = out["o"], out["stats"]
    out["row"] = lambda i, j: (out["o"][i, :, j], out["stats"][i, :, j, 0])
    return _Run(g, vp, out, segments, _plans(g))


def _bits(t):
    return t.contiguous().view(torch.int16 if t.element_size() == 2 else torch.int32)


def _assert_rows_equal(reference, rows, label):
    assert rows, label
    for key, (o, st) in rows.items():
        ref_o, ref_st = reference[key]
        assert torch.equal(_bits(o), _bits(ref_o)), f"{label}: O bits differ at (request, token) {key}"
        assert torch.equal(_bits(st), _bits(ref_st)), f"{label}: Stats bits differ at (request, token) {key}"


def _reference(reqs, d, sink=None, window=None, token=None, soft_cap=None):
    """FP64 rows of every (request, token). A left band bound ``window`` shows the row its last ``window`` keys. ``token``
    (from :func:`_token_problem`): every score times its key's K scale, every value row times its key's V scale."""
    out = {}
    for r, (q, k, v) in enumerate(reqs):
        n = q.shape[0]
        g = H_Q // H_KV
        s = torch.einsum("qhd,khd->hqk", q.double(), k.double().repeat_interleave(g, 1)) / math.sqrt(_dims(d)[0])
        if token is not None:
            s = s * token[r][0].double().repeat_interleave(g, 1).T[:, None, :]
            v = v.double() * token[r][1].double()[..., None]
        if soft_cap is not None:
            s = soft_cap * torch.tanh(s / soft_cap)
        qi, ki = torch.arange(n, device="cuda")[:, None], torch.arange(n, device="cuda")[None, :]
        masked = ki > qi
        if window is not None:
            masked |= ki <= qi - window
        s = s.masked_fill(masked, -torch.inf)
        lse = s.logsumexp(-1)
        if sink is not None:
            lse = torch.logaddexp(lse, sink.double()[:, None])
        o = torch.einsum("hqk,khd->qhd", torch.exp(s - lse[..., None]), v.double().repeat_interleave(g, 1))
        for p in range(n):
            out[(r, p)] = (o[p], lse[:, p])
    return out


def _full(reqs):
    return [(r, 0, q.shape[0]) for r, (q, _, _) in enumerate(reqs)]


def _layout():
    """The class's reference layout: THD where it serves THD queries, else dense padded."""
    return _thd if THD_Q else _dense


def _check_phases(dtype, d, sink_value=None, window=None, kv_dtype=None, soft_cap=None):
    """``kv_dtype`` "nvfp4": the phases run over the requests' NVFP4 cache and must store the rows of the reference,
    which runs over the cache's exact half values; NVFP4 K/V serves dense or padded queries only."""
    token = None
    if kv_dtype == "nvfp4":
        reqs, quant = _nvfp4_problem(dtype, d, lengths=_lengths_for(d))
    elif kv_dtype == "e4m3_token":
        (reqs, token), quant = _token_problem(dtype, d, lengths=_lengths_for(d)), None
    else:
        reqs, quant = _problem(dtype, d, lengths=_lengths_for(d), kv_dtype=kv_dtype), None
    sink = None if sink_value is None else torch.linspace(-sink_value, sink_value, H_Q, device="cuda")
    kw = dict(sink=sink, window=window)
    if soft_cap is not None:
        kw["soft_cap"] = soft_cap
    if token is not None:
        # The per-token member serves dense or padded queries: its reference is the dense layout's.
        kw["token"] = token
        reference = _dense(reqs, _full(reqs), d, dtype, **kw).launch()
    else:
        reference = _layout()(reqs, _full(reqs), d, dtype, **kw).launch()
    # Accuracy, against FP64. NVFP4 values reach 6x their block scale and the per-token scales grow the values, so the
    # bound of those members follows the output's magnitude.
    exact = _reference(reqs, d, sink, window, token=token, soft_cap=soft_cap)
    worst_o = max((o.double() - exact[key][0]).abs().max().item() for key, (o, _) in reference.items())
    worst_lse = max((st.double() - exact[key][1]).abs().max().item() for key, (_, st) in reference.items())
    scaled = quant is not None or token is not None
    magnitude = max(1.0, max(o.abs().max().item() for o, _ in exact.values())) if scaled else 1.0
    # The soft cap's tanh.approx.f32 is good to ~2^-11 of the capped logit: up to cap * 2^-11 on a score and on the LSE.
    lse_bound = 1e-4 if soft_cap is None else 1e-4 + soft_cap * 2.0**-11
    assert worst_o < (2e-2 if dtype == torch.bfloat16 else 4e-3) * magnitude * (2 if soft_cap else 1) and worst_lse < lse_bound, (worst_o, worst_lse, magnitude)
    long_r = 0
    n = reqs[long_r][0].shape[0]
    chunked = [(long_r, 0, 300), (long_r, 300, 512), (long_r, 512, 700), (long_r, 700, n)]
    decode = [(long_r, p, p + 1) for p in sorted({0, 63, 64, 511, 512, 1023, 2047, 2048, 4095, n - 1} & set(range(n)))] + [(1, 516, 517)]
    mtp = [(long_r, 1020, 1025), (1, 513, 517), (2, 60, 64)]
    phases = {
        "dense prefill, batch reversed": _dense(reqs, _full(reqs)[::-1], d, dtype, quant=quant, **kw),
        "dense prefill over paged K/V": _dense(reqs, _full(reqs), d, dtype, page=16, quant=quant, **kw),
        "chunked dense prefill": _dense(reqs, chunked, d, dtype, quant=quant, **kw),
        "decode over paged K/V": _dense(reqs, decode, d, dtype, page=64, quant=quant, **kw),
        "decode over NHD paged K/V": _dense(reqs, decode, d, dtype, page=64, quant=quant, nhd=True, **kw),
        "decode over dense K/V": _dense(reqs, decode, d, dtype, quant=quant, **kw),
        "multi-token decode over paged K/V": _dense(reqs, mtp, d, dtype, page=8, quant=quant, **kw),
    }
    if quant is not None:
        phases["decode over NHD paged K/V, swizzled V scales"] = _dense(reqs, decode, d, dtype, page=64, quant=quant, nhd=True, v_sf_swizzled=True, **kw)
    if THD_Q and quant is None and token is None:
        phases.update(
            {
                "THD prefill over paged K/V": _thd(reqs, _full(reqs), d, dtype, page=16, **kw),
                "chunked THD prefill": _thd(reqs, chunked, d, dtype, **kw),
                "multi-token THD decode over paged K/V": _thd(reqs, mtp, d, dtype, page=8, **kw),
                "THD decode": _thd(reqs, [(r, q.shape[0] - 1, q.shape[0]) for r, (q, _, _) in enumerate(reqs)], d, dtype, **kw),
                "THD decode over paged K/V": _thd(reqs, decode, d, dtype, page=64, **kw),
            }
        )
    for label, run in phases.items():
        _assert_rows_equal(reference, run.launch(), label)


@pytest.mark.L0
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_phases_agree_d128(dtype):
    _check_phases(dtype, 128)


@pytest.mark.L0
@pytest.mark.parametrize("kv_dtype", [torch.float8_e4m3fn, torch.float8_e5m2], ids=["e4m3", "e5m2"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("d", [128, 64])
def test_phases_agree_fp8_kv(d, dtype, kv_dtype):
    if d not in FP8_KV_DIMS:
        pytest.skip(f"head dim {d} takes no FP8 K/V on this arch")
    _check_phases(dtype, d, kv_dtype=kv_dtype)


@pytest.mark.L0
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("d", [128, 64])
def test_phases_agree_nvfp4_kv(d, dtype):
    """NVFP4 K/V widens exactly (an E2M1 value times its E4M3 block scale is exact in either half type), so every phase
    over the cache stores the class's rows over its dequantized values."""
    if d not in NVFP4_KV_DIMS:
        pytest.skip(f"head dim {d} takes no NVFP4 K/V on this arch")
    _check_phases(dtype, d, kv_dtype="nvfp4")


@pytest.mark.L0
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("d", [128, 256])
def test_phases_agree_soft_cap(d, dtype):
    """The soft-capped member (scores cap * tanh(scale * q.k / cap), the mask after the cap): every phase, layout and
    placement -- single-Q, swap-AB decode, the D256 lookahead -- stores the same rows."""
    if d != 128 and d not in EXTRA_DIMS:
        pytest.skip(f"head dim {d} is outside this arch's class")
    if _SM not in (100, 103):
        pytest.skip("the soft-capped member is the SM100 / SM103 class's")
    _check_phases(dtype, d, soft_cap=5.0)


@pytest.mark.L1
@pytest.mark.parametrize("d", [64, 128, 256])
def test_phases_agree_soft_cap_with_sink_and_window(d):
    if (d != 128 and d not in EXTRA_DIMS) or _SM not in (100, 103):
        pytest.skip(f"head dim {d} takes no soft cap on this arch")
    _check_phases(torch.bfloat16, d, sink_value=3.0, window=200, soft_cap=30.0)


@pytest.mark.L0
@pytest.mark.skipif(_SM not in (100, 103), reason="the SM100 class's admission")
@pytest.mark.parametrize("cap", [0.0, -1.0, float("nan")], ids=["zero", "negative", "nan"])
def test_soft_cap_values(cap):
    """``logits_soft_cap=0`` is uncapped (the class's own rows); a negative or NaN cap is not a valid graph."""
    dtype, d = torch.bfloat16, 128
    reqs = _problem(dtype, d)
    segments = [(r, q.shape[0] - 1, q.shape[0]) for r, (q, _, _) in enumerate(reqs)]
    if cap == 0.0:
        _assert_rows_equal(_dense(reqs, segments, d, dtype, page=64).launch(), _dense(reqs, segments, d, dtype, page=64, soft_cap=cap).launch(), "cap 0")
        return
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="logits_soft_cap"):
        _dense(reqs, segments, d, dtype, page=64, soft_cap=cap)


@pytest.mark.L0
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("d", [128, 64])
def test_phases_agree_token_scaled_kv(d, dtype):
    """Per-token FP8 K/V (float32 K / V scales per (token, KV head)): every dense-Q phase stores the member's rows."""
    if d not in TOKEN_KV_DIMS:
        pytest.skip(f"head dim {d} takes no per-token FP8 K/V on this arch")
    _check_phases(dtype, d, kv_dtype="e4m3_token")


@pytest.mark.L1
@pytest.mark.parametrize("d", [64, 128])
def test_phases_agree_token_scaled_kv_with_sink_and_window(d):
    if d not in TOKEN_KV_DIMS:
        pytest.skip(f"head dim {d} takes no per-token FP8 K/V on this arch")
    _check_phases(torch.bfloat16, d, sink_value=3.0, window=200, kv_dtype="e4m3_token")


@pytest.mark.L0
@pytest.mark.parametrize("kv_dtype", [torch.float8_e4m3fn, torch.float8_e5m2], ids=["e4m3", "e5m2"])
@pytest.mark.parametrize("d", [128, 64])
def test_unit_token_scales_are_the_fp8_class(d, kv_dtype):
    """With every per-token scale 1 both multiplies are exact: the member stores the FP8 class's bytes under every plan."""
    if d not in TOKEN_KV_DIMS:
        pytest.skip(f"head dim {d} takes no per-token FP8 K/V on this arch")
    dtype = torch.bfloat16
    reqs = _problem(dtype, d, kv_dtype=kv_dtype)
    ones = [tuple(torch.ones(q.shape[0], H_KV, device="cuda") for _ in range(2)) for q, _, _ in reqs]
    reference = _layout()(reqs, _full(reqs), d, dtype).launch()
    n = reqs[0][0].shape[0]
    decode = [(0, p, p + 1) for p in (511, 512, 1023, n - 1)] + [(1, 516, 517), (3, 0, 1)]
    for label, run in (
        ("paged decode", _dense(reqs, decode, d, dtype, page=64, token=ones)),
        ("dense prefill", _dense(reqs, _full(reqs), d, dtype, token=ones)),
    ):
        for plan in run.plans:
            _assert_rows_equal(reference, run.launch(plan), f"{label}, plan {run.g.get_plan_name_at_index(plan)}")


@pytest.mark.L1
@pytest.mark.parametrize("d", [64, 128])
def test_phases_agree_nvfp4_kv_with_sink_and_window(d):
    if d not in NVFP4_KV_DIMS:
        pytest.skip(f"head dim {d} takes no NVFP4 K/V on this arch")
    _check_phases(torch.bfloat16, d, sink_value=3.0, window=200, kv_dtype="nvfp4")


@pytest.mark.L1
@pytest.mark.parametrize("kv_dtype", [torch.float8_e4m3fn, torch.float8_e5m2], ids=["e4m3", "e5m2"])
@pytest.mark.parametrize("d", [64, 128])
def test_phases_agree_fp8_kv_with_sink_and_window(d, kv_dtype):
    if d not in FP8_KV_DIMS:
        pytest.skip(f"head dim {d} takes no FP8 K/V on this arch")
    _check_phases(torch.bfloat16, d, sink_value=3.0, window=200, kv_dtype=kv_dtype)


@pytest.mark.L1
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("d", [64, 256, 512, (192, 128)], ids=["64", "256", "512", "192x128"])
def test_phases_agree_head_dims(d, dtype):
    if d not in EXTRA_DIMS:
        pytest.skip(f"head dim {d} is outside this arch's class")
    _check_phases(dtype, d)


@pytest.mark.L1
@pytest.mark.parametrize("d", [128, 256])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_phases_agree_with_sink_and_window(dtype, d):
    if d != 128 and d not in EXTRA_DIMS:
        pytest.skip(f"head dim {d} is outside this arch's class")
    _check_phases(dtype, d, sink_value=3.0, window=200)


@pytest.mark.L0
@pytest.mark.skipif(not THD_Q, reason="the class serves no THD queries on this arch")
@pytest.mark.parametrize("page", [None, 16], ids=["ragged_kv", "paged_kv"])
@pytest.mark.parametrize("sink_value", [None, 3.0], ids=["no_sink", "sink"])
@pytest.mark.parametrize("d", [128, 64])
def test_thd_independent_origins(d, sink_value, page):
    """THD ports at independent, noncompact origins (spare tokens before each sequence, a different count for each of Q, K,
    V, O and Stats) store the compact layout's rows under every plan, and leave every gap of O and Stats untouched."""
    dtype = torch.bfloat16
    reqs = _problem(dtype, d)
    sink = None if sink_value is None else torch.linspace(-sink_value, sink_value, H_Q, device="cuda")
    reference = _thd(reqs, _full(reqs), d, dtype, sink=sink, page=page).launch()
    decode = [(r, q.shape[0] - 1, q.shape[0]) for r, (q, _, _) in enumerate(reqs)]
    for phase, segments in (("prefill", _full(reqs)), ("decode", decode)):
        run = _thd(reqs, segments, d, dtype, sink=sink, page=page, gaps=(2, 9, 5, 12, 7))
        for plan in run.plans:
            _assert_rows_equal(reference, run.launch(plan), f"{phase}, plan {run.g.get_plan_name_at_index(plan)}")
            gaps = run.out["gaps"]
            assert run.out["o"][gaps["o"]].isnan().all() and run.out["stats"][gaps["stats"]].isnan().all(), "a gap row was written"


@pytest.mark.L0
@pytest.mark.parametrize("kv_dtype", [None, torch.float8_e4m3fn, "nvfp4", "e4m3_token"], ids=["half_kv", "e4m3_kv", "nvfp4_kv", "e4m3_token_kv"])
def test_batch_composition_plans_and_replay(kv_dtype):
    """NVFP4 K/V runs dense padded queries over paged K/V, against the class's reference rows over the dequantized cache;
    per-token FP8 K/V runs dense padded queries over paged K/V against its own first run."""
    dtype, d = torch.bfloat16, 128
    dims = {"nvfp4": NVFP4_KV_DIMS, "e4m3_token": TOKEN_KV_DIMS}.get(kv_dtype, FP8_KV_DIMS)
    if kv_dtype is not None and d not in dims:
        pytest.skip(f"this arch's class takes no {kv_dtype} K/V")
    if kv_dtype == "e4m3_token":
        reqs, token = _token_problem(dtype, d)

        def layout(reqs, segments, d, dtype):
            return _dense(reqs, segments, d, dtype, page=64, token=token)

        base = layout(reqs, _full(reqs), d, dtype)
        reference = base.launch()
    elif kv_dtype == "nvfp4":
        reqs, quant = _nvfp4_problem(dtype, d)

        def layout(reqs, segments, d, dtype):
            return _dense(reqs, segments, d, dtype, page=64, quant=quant)

        reference = _layout()(reqs, _full(reqs), d, dtype).launch()
        base = layout(reqs, _full(reqs), d, dtype)
        _assert_rows_equal(reference, base.launch(), "NVFP4 cache")
    else:
        reqs, layout = _problem(dtype, d, kv_dtype=kv_dtype), _layout()
        base = layout(reqs, _full(reqs), d, dtype)
        reference = base.launch()
    # Repeats, every offered plan (the class's placements), and CUDA graph replay.
    for plan in base.plans:
        _assert_rows_equal(reference, base.launch(plan), f"plan {base.g.get_plan_name_at_index(plan)}")
    _assert_rows_equal(reference, base.launch(), "repeat")
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        base.launch()
        cuda_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cuda_graph, stream=stream):
            base.g.execute(base.vp, base.ws)
    base.out["o"].fill_(float("nan"))
    cuda_graph.replay()
    torch.cuda.synchronize()
    _assert_rows_equal(reference, base.rows(), "CUDA graph replay")
    # Permuted, sub-batched and duplicated batches.
    for order in ([3, 0, 2, 1], [1], [0, 0, 2], [2, 1, 1, 3, 0]):
        segments = [(r, 0, reqs[r][0].shape[0]) for r in order]
        _assert_rows_equal(reference, layout(reqs, segments, d, dtype).launch(), f"batch order {order}")


@pytest.mark.L0
@pytest.mark.parametrize("d", [256])
def test_decode_head_dims_every_plan(d):
    """Paged decode keeps each row's bits across every offered plan (fused and split), batch order, sub-batches and
    duplicates, and stays within the usual tolerance of FP64."""
    if d not in DECODE_PLAN_DIMS:
        pytest.skip(f"head dim {d} is not checked here on this arch")
    dtype = torch.bfloat16
    reqs = _problem(dtype, d, lengths=_lengths_for(d))
    n = reqs[0][0].shape[0]
    decode = [(0, p, p + 1) for p in (0, 63, 511, 512, 1023, 2047, 2048, n - 1)] + [(1, 516, 517), (1, 2099, 2100), (2, 63, 64), (3, 0, 1)]
    base = _dense(reqs, decode, d, dtype, page=64)
    reference = base.launch()
    exact = _reference(reqs, d)
    assert max((o.double() - exact[key][0]).abs().max().item() for key, (o, _) in reference.items()) < 2e-2
    assert max((st.double() - exact[key][1]).abs().max().item() for key, (_, st) in reference.items()) < 1e-4
    split_seen = False
    for plan in base.plans:
        split_seen |= base.g.get_engine_and_knobs_at_index(plan)[1].get(cudnn.knob_type.KV_CHUNK_SPLIT, 0) == 1
        _assert_rows_equal(reference, base.launch(plan), f"plan {base.g.get_plan_name_at_index(plan)}")
    assert split_seen
    for order in (decode[::-1], decode[5:6], decode + decode[:3]):
        _assert_rows_equal(reference, _dense(reqs, order, d, dtype, page=64).launch(), f"segments {order}")


@pytest.mark.L0
def test_note_selects_only_the_class():
    dtype, d = torch.bfloat16, 128
    reqs = _problem(dtype, d, lengths=(70,))
    q, k, v = (x.transpose(0, 1).unsqueeze(0).contiguous() for x in reqs[0])

    def graph(note, scale=None):
        g = _graph(dtype)
        qi, ki, vi = (g.tensor_like(x) for x in (q, k, v))
        o, st = g.sdpa(q=qi, k=ki, v=vi, generate_stats=True, attn_scale=scale, use_causal_mask_bottom_right=True)
        o.set_output(True)
        st.set_output(True).set_data_type(cudnn.data_type.FLOAT)
        if note:
            g.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
        g.validate()
        g.build_operation_graph()
        g.create_execution_plans([cudnn.heur_mode.A])
        return g

    plain = graph(False)
    assert not any(plain.get_plan_name_at_index(i).startswith(BI) for i in range(len(plain.plans)))
    g = graph(True)
    assert g.plans and all(g.get_plan_name_at_index(i).startswith(BI) for i in range(len(g.plans)))
    with pytest.raises(cudnn.cudnnGraphNotSupportedError):
        graph(True, scale=-0.125).check_support()


def _dense_graph(dtype, q, k, v, bias=None, causal=True):
    g = _graph(dtype)
    qi, ki, vi = (g.tensor_like(x) for x in (q, k, v))
    pack = {qi: q, ki: k, vi: v}
    extra = {}
    if bias is not None:
        bi = g.tensor_like(bias)
        pack[bi] = bias
        extra["bias"] = bi
    oi, si = g.sdpa(q=qi, k=ki, v=vi, generate_stats=True, attn_scale=q.shape[-1] ** -0.5, use_causal_mask_bottom_right=causal, **extra)
    o = torch.empty_like(q)
    st = torch.empty(*q.shape[:3], 1, device="cuda", dtype=torch.float32)
    oi.set_output(True).set_dim(list(o.shape)).set_stride(list(o.stride()))
    si.set_output(True).set_dim(list(st.shape)).set_stride(list(st.stride())).set_data_type(cudnn.data_type.FLOAT)
    pack.update({oi: o, si: st})
    return g, pack, o, st


def _execute(g, pack, o, st):
    ws = torch.empty(max(g.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    o.fill_(float("nan"))
    st.fill_(float("nan"))
    g.execute(pack, ws)
    torch.cuda.synchronize()
    return o.clone(), st.clone()


@pytest.mark.L0
def test_note_timing_selects_the_same_class_plan():
    """The note before planning, after the heuristics, or after a non-BI plan was built selects the same BI plan and
    the same bits; the built non-BI plan is invalidated, never run under the note."""
    dtype, d = torch.bfloat16, 128
    gen = torch.Generator(device="cuda").manual_seed(5)
    q, k, v = (torch.randn(2, h, 600, d, generator=gen, device="cuda").to(dtype) for h in (H_Q, H_KV, H_KV))
    results = {}
    for when in ("before_plans", "after_plans", "after_build"):
        g, pack, o, st = _dense_graph(dtype, q, k, v)
        note = lambda: g.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])  # noqa: E731
        if when == "before_plans":
            note()
        g.validate()
        g.build_operation_graph()
        g.create_execution_plans([cudnn.heur_mode.A])
        if when == "after_plans":
            note()
        g.check_support()
        g.build_plans()
        if when == "after_build":
            assert not g.get_plan_name_at_index(g._plan_index).startswith(BI)
            _execute(g, pack, o, st)
            note()
            assert g.get_plan_name_at_index(g._plan_index).startswith(BI)
            g.build_plans()
        assert g.get_plan_name_at_index(g._plan_index).startswith(BI), when
        results[when] = (g.get_engine_and_knobs_at_index(g._plan_index), *_execute(g, pack, o, st))
    reference = results["before_plans"]
    for when, (plan, out, stats) in results.items():
        assert plan == reference[0], when
        assert torch.equal(_bits(out), _bits(reference[1])) and torch.equal(_bits(stats), _bits(reference[2])), when


@pytest.mark.L0
@pytest.mark.parametrize("when", ["before_plans", "after_build"])
def test_unserved_request_raises_instead_of_falling_back(when):
    """An additive bias is outside the class: the note never lets a non-BI plan run, whenever it is requested."""
    dtype, d = torch.bfloat16, 128
    gen = torch.Generator(device="cuda").manual_seed(6)
    q, k, v = (torch.randn(1, h, 128, d, generator=gen, device="cuda").to(dtype) for h in (H_Q, H_KV, H_KV))
    bias = torch.randn(1, H_Q, 128, 128, generator=gen, device="cuda").to(dtype)
    # Unmasked: a non-BI plan serves this graph, so a fallback would have something to run.
    g, pack, o, st = _dense_graph(dtype, q, k, v, bias=bias, causal=False)
    if when == "before_plans":
        g.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
        with pytest.raises(cudnn.cudnnGraphNotSupportedError):
            g.validate()
            g.build_operation_graph()
            g.create_execution_plans([cudnn.heur_mode.A])
            g.check_support()
            g.build_plans()
        return
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    g.check_support()
    g.build_plans()
    _execute(g, pack, o, st)
    g.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    with pytest.raises(cudnn.cudnnGraphNotSupportedError):
        g.build_plans()
    with pytest.raises(Exception):
        _execute(g, pack, o, st)


@pytest.mark.L0
@pytest.mark.skipif(_SM not in (100, 103), reason="the SM100 class's admission")
@pytest.mark.parametrize("case", ["d96", "fp8_kv_d256", "runtime_scale_d256"])
def test_note_declines_what_the_class_does_not_serve(case):
    """The class serves exact head dims with a positive build-time scale, and FP8 K/V only on its single-Q row body: a D96
    graph, BF16 Q over FP8 K/V at D256 and a runtime (pass-by-value) attn_scale, whose sign is unknown at build, get no
    plan from the note."""
    d = {"d96": 96}.get(case, 256)
    io, kv = cudnn.data_type.BFLOAT16, cudnn.data_type.FP8_E4M3 if case == "fp8_kv_d256" else cudnn.data_type.BFLOAT16
    g = _graph(torch.bfloat16)
    q = g.tensor(dim=[2, H_Q, 256, d], stride=[256 * H_Q * d, d, H_Q * d, 1], data_type=io)
    k, v = (g.tensor(dim=[2, H_KV, 256, d], stride=[256 * H_KV * d, d, H_KV * d, 1], data_type=kv) for _ in range(2))
    scale = d**-0.5
    if case == "runtime_scale_d256":
        scale = g.tensor(dim=[1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.FLOAT, is_pass_by_value=True)
    o, st = g.sdpa(q=q, k=k, v=v, generate_stats=True, attn_scale=scale, use_causal_mask=True)
    o.set_output(True).set_dim([2, H_Q, 256, d]).set_stride([256 * H_Q * d, d, H_Q * d, 1]).set_data_type(io)
    st.set_output(True).set_dim([2, H_Q, 256, 1]).set_stride([256 * H_Q, 256, 1, 1]).set_data_type(cudnn.data_type.FLOAT)
    g.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    g.validate()
    g.build_operation_graph()
    with pytest.raises(cudnn.cudnnGraphNotSupportedError):
        g.create_execution_plans([cudnn.heur_mode.A])
        g.check_support()


@pytest.mark.L0
@pytest.mark.skipif(_SM not in (100, 103), reason="the SM100 class's admission")
@pytest.mark.parametrize("case", ["d256", "thd", "no_scales", "short_scales", "swizzled_dense"])
def test_nvfp4_kv_declines(case):
    """NVFP4 K/V is served at D64 / D128 with dense or padded queries, and only with both block scales in K's / V's
    dims with d -> d / 16: a D256 graph and a THD graph get no plan from the note, and an FP4 K / V without its scales,
    with scales of the wrong extent, or with the paged 4-token V-scale swizzle over dense K/V, is not a valid graph."""
    d, b, s = (256 if case == "d256" else 128), 2, 256
    g = _graph(torch.bfloat16)
    q = g.tensor(dim=[b, H_Q, s, d], stride=[s * H_Q * d, d, H_Q * d, 1], data_type=cudnn.data_type.BFLOAT16)
    k, v = (g.tensor(dim=[b, H_KV, s, d], stride=[s * H_KV * d, d, H_KV * d, 1], data_type=cudnn.data_type.FP4_E2M1) for _ in range(2))
    sf_d = d // 32 if case == "short_scales" else d // 16
    sf_k, sf_v = (g.tensor(dim=[b, H_KV, s, sf_d], stride=[s * H_KV * sf_d, sf_d, H_KV * sf_d, 1], data_type=cudnn.data_type.FP8_E4M3) for _ in range(2))
    lens = {}
    if case == "thd":
        for x, rows in ((q, H_Q * d), (k, H_KV * d), (v, H_KV * d)):
            x.set_ragged_offset(g.tensor(dim=[b + 1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.INT64)).set_ragged_offset_multiplier(rows)
        ql, kl = (g.tensor(dim=[b, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.INT32) for _ in range(2))
        lens = dict(use_padding_mask=True, seq_len_q=ql, seq_len_kv=kl)
    scales = {} if case == "no_scales" else dict(sf_k=sf_k, sf_v=sf_v, **({"sf_v_swizzled": True} if case == "swizzled_dense" else {}))
    o, st = g.sdpa(q=q, k=k, v=v, generate_stats=True, attn_scale=d**-0.5, use_causal_mask=True, **lens, **scales)
    o.set_output(True).set_dim([b, H_Q, s, d]).set_stride([s * H_Q * d, d, H_Q * d, 1]).set_data_type(cudnn.data_type.BFLOAT16)
    st.set_output(True).set_dim([b, H_Q, s, 1]).set_stride([s * H_Q, s, 1, 1]).set_data_type(cudnn.data_type.FLOAT)
    if case == "thd":
        o.set_ragged_offset(g.tensor(dim=[b + 1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.INT64)).set_ragged_offset_multiplier(H_Q * d)
    g.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    token = {"no_scales": "sf_k", "short_scales": "sf_k", "swizzled_dense": "sf_v_swizzled"}.get(case, "NVFP4")
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match=token):
        g.validate()
        g.build_operation_graph()
        g.create_execution_plans([cudnn.heur_mode.A])
        g.check_support()


@pytest.mark.L0
@pytest.mark.skipif(_SM not in (100, 103), reason="the SM100 class's admission")
@pytest.mark.parametrize("case", ["d256", "thd", "wide_scales", "half_kv"])
def test_token_scaled_kv_declines(case):
    """Per-token K/V scales are applied at D64 / D128 to an FP8 K / V with dense or padded queries, in K's / V's dims with
    d -> 1: a D256 graph (whose rows take no FP8 K/V) and a THD graph get no plan from the note, and scales of another extent,
    or FLOAT scales on a half K / V, are not a valid graph."""
    d, b, s = (256 if case == "d256" else 128), 2, 256
    g = _graph(torch.bfloat16)
    kv_dt = cudnn.data_type.BFLOAT16 if case == "half_kv" else cudnn.data_type.FP8_E4M3
    q = g.tensor(dim=[b, H_Q, s, d], stride=[s * H_Q * d, d, H_Q * d, 1], data_type=cudnn.data_type.BFLOAT16)
    k, v = (g.tensor(dim=[b, H_KV, s, d], stride=[s * H_KV * d, d, H_KV * d, 1], data_type=kv_dt) for _ in range(2))
    n = 2 if case == "wide_scales" else 1
    sf_k, sf_v = (g.tensor(dim=[b, H_KV, s, n], stride=[s * H_KV * n, n, H_KV * n, 1], data_type=cudnn.data_type.FLOAT) for _ in range(2))
    lens = {}
    if case == "thd":
        for x, rows in ((q, H_Q * d), (k, H_KV * d), (v, H_KV * d)):
            x.set_ragged_offset(g.tensor(dim=[b + 1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.INT64)).set_ragged_offset_multiplier(rows)
        ql, kl = (g.tensor(dim=[b, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.INT32) for _ in range(2))
        lens = dict(use_padding_mask=True, seq_len_q=ql, seq_len_kv=kl)
    o, st = g.sdpa(q=q, k=k, v=v, generate_stats=True, attn_scale=d**-0.5, use_causal_mask=True, sf_k=sf_k, sf_v=sf_v, **lens)
    o.set_output(True).set_dim([b, H_Q, s, d]).set_stride([s * H_Q * d, d, H_Q * d, 1]).set_data_type(cudnn.data_type.BFLOAT16)
    st.set_output(True).set_dim([b, H_Q, s, 1]).set_stride([s * H_Q, s, 1, 1]).set_data_type(cudnn.data_type.FLOAT)
    if case == "thd":
        o.set_ragged_offset(g.tensor(dim=[b + 1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.INT64)).set_ragged_offset_multiplier(H_Q * d)
    g.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    # D256: the lookahead row takes no FP8 K/V at all, ahead of any scale.
    token = {"wide_scales": "sf_k", "half_kv": "sf_k", "d256": "dtypes must match Q"}.get(case, "per-token")
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match=token):
        g.validate()
        g.build_operation_graph()
        g.create_execution_plans([cudnn.heur_mode.A])
        g.check_support()


@pytest.mark.L0
@pytest.mark.skipif(_SM not in (100, 103), reason="the SM100 class's split launch")
@pytest.mark.parametrize("batch", [1000, 1024])
def test_explicit_chunk_split_respects_the_launch_grid(batch):
    """KV_CHUNK_SPLIT=1 alone (no SPLIT_KV) is checked at the chunk count it launches: a natural-order paged decode over
    65 chunks fits gridDim.z at batch 1000 (65,000 planes) and is declined at batch 1024 (66,560)."""
    from cudnn.engines.manifest import family_for

    d, page, pages = 128, 64, 520
    g = _graph(torch.bfloat16)
    q = g.tensor(dim=[batch, H_Q, 1, d], stride=[H_Q * d, d, H_Q * d, 1], data_type=cudnn.data_type.BFLOAT16)
    k, v = (g.tensor(dim=[4, H_KV, page, d], stride=[H_KV * page * d, page * d, d, 1], data_type=cudnn.data_type.BFLOAT16) for _ in range(2))
    tables = [g.tensor(dim=[batch, 1, pages, 1], stride=[pages, pages, 1, 1], data_type=cudnn.data_type.INT32) for _ in range(2)]
    ql, kl = (g.tensor(dim=[batch, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.INT32) for _ in range(2))
    o, st = g.sdpa(
        q=q,
        k=k,
        v=v,
        generate_stats=True,
        attn_scale=d**-0.5,
        use_padding_mask=True,
        seq_len_q=ql,
        seq_len_kv=kl,
        paged_attention_k_table=tables[0],
        paged_attention_v_table=tables[1],
        paged_attention_max_seq_len_kv=pages * page,
    )
    o.set_output(True).set_dim([batch, H_Q, 1, d]).set_stride([H_Q * d, d, H_Q * d, 1])
    st.set_output(True).set_dim([batch, H_Q, 1, 1]).set_stride([H_Q, 1, 1, 1]).set_data_type(cudnn.data_type.FLOAT)
    g.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    g.validate()
    g.build_operation_graph()
    knobs = {cudnn.knob_type.KV_CHUNK_SPLIT: 1, cudnn.knob_type.SCHED_POLICY: 0}
    engine = family_for(g).offered_ids(g)[BI]
    # A pinned record is admitted when its plan builds.
    g.create_execution_plan(engine, knobs)
    g.check_support()
    if batch * 65 <= 65535:
        g.build_plans()
        return
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="gridDim"):
        g.build_plans()


@pytest.mark.L0
@pytest.mark.skipif(_SM not in (100, 103), reason="the swap-AB decode placement is SM100 / SM103")
@pytest.mark.parametrize("d", [64, 128, 256])
@pytest.mark.parametrize("h_q, s_q", [(6, 2), (6, 1), (10, 1), (12, 1)], ids=["g3_s2", "g3_s1", "g5_s1", "g6_s1"])
def test_every_advertised_decode_plan_builds(d, h_q, s_q):
    """Every plan the note advertises for a dense-Q paged decode step builds, whatever the GQA group: a group the
    placement's 16-row tile cannot pack is offered unpacked only."""
    if d != 128 and d not in EXTRA_DIMS + DECODE_PLAN_DIMS:
        pytest.skip(f"head dim {d} is outside this arch's class")
    batch, page, pages = 2, 64, 16
    g = _graph(torch.float16)
    q = g.tensor(dim=[batch, h_q, s_q, d], stride=[h_q * s_q * d, s_q * d, d, 1], data_type=cudnn.data_type.HALF)
    k, v = (g.tensor(dim=[batch * pages, H_KV, page, d], stride=[H_KV * page * d, page * d, d, 1], data_type=cudnn.data_type.HALF) for _ in range(2))
    tables = [g.tensor(dim=[batch, 1, pages, 1], stride=[pages, pages, 1, 1], data_type=cudnn.data_type.INT32) for _ in range(2)]
    ql, kl = (g.tensor(dim=[batch, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.INT32) for _ in range(2))
    paging = dict(paged_attention_k_table=tables[0], paged_attention_v_table=tables[1], paged_attention_max_seq_len_kv=pages * page)
    o, st = _sdpa(g, q, k, v, ql, kl, d, **paging)
    o.set_output(True).set_dim([batch, h_q, s_q, d]).set_stride([h_q * s_q * d, s_q * d, d, 1])
    st.set_output(True).set_dim([batch, h_q, s_q, 1]).set_stride([h_q * s_q, s_q, 1, 1]).set_data_type(cudnn.data_type.FLOAT)
    assert len(_plans(g)) > 0


@pytest.mark.L0
@pytest.mark.parametrize(
    "dtype, sink_value, kv_dtype",
    [(torch.bfloat16, None, None), (torch.bfloat16, 2.0, None), (torch.float16, 2.0, None), (torch.bfloat16, 2.0, torch.float8_e4m3fn)],
    ids=["bf16-no_sink", "bf16-sink", "fp16-sink", "bf16-sink-e4m3_kv"],
)
def test_every_plan_matches_the_fused_rows(dtype, sink_value, kv_dtype):
    """Every plan the note offers for dense-Q graphs and THD-Q graphs over paged K/V -- the fused fold and the split
    placement (KV_CHUNK_SPLIT: one absolute chunk per CTA, then the ordered fixup), packed or not, in any scheduler
    order -- stores the THD fused rows. Each decode form offers a split plan."""
    d = 128
    if kv_dtype is not None and d not in FP8_KV_DIMS:
        pytest.skip("the class takes FP8 K/V on SM100 / SM103")
    reqs = _problem(dtype, d, kv_dtype=kv_dtype)
    sink = None if sink_value is None else torch.linspace(-sink_value, sink_value, H_Q, device="cuda")
    reference = _layout()(reqs, _full(reqs), d, dtype, sink=sink).launch()
    n = reqs[0][0].shape[0]
    split_labels = set()
    for label, run in (
        ("paged decode", _dense(reqs, [(0, p, p + 1) for p in (511, 512, 1023, n - 1)] + [(1, 516, 517), (3, 0, 1)], d, dtype, sink=sink, page=64)),
        ("dense prefill", _dense(reqs, _full(reqs), d, dtype, sink=sink)),
        ("THD-Q paged decode", _thd(reqs, [(0, p, p + 1) for p in (511, 512, 1023, n - 1)] + [(1, 516, 517), (3, 0, 1)], d, dtype, sink=sink, page=64)),
        ("THD-Q paged multi-token decode", _thd(reqs, [(0, 1020, 1025), (1, 513, 517), (2, 60, 64)], d, dtype, sink=sink, page=8)),
    ):
        for plan in run.plans:
            knobs = run.g.get_engine_and_knobs_at_index(plan)[1]
            if knobs.get(cudnn.knob_type.KV_CHUNK_SPLIT, 0) == 1:
                split_labels.add(label)
            _assert_rows_equal(reference, run.launch(plan), f"{label}, plan {run.g.get_plan_name_at_index(plan)}")
    assert {"paged decode"} | THD_SPLIT_LABELS <= split_labels, split_labels


@pytest.mark.L0
@pytest.mark.skipif(128 not in FP8_KV_DIMS, reason="the class takes FP8 K/V on SM100 / SM103")
@pytest.mark.parametrize("kv", ["e4m3", "nvfp4", "e4m3_token"])
def test_converted_kv_raw_slots_under_warm_stress(kv):
    """FP8 / NVFP4 K/V: the converter warps hand each raw slot (NVFP4 and per-token K/V: and its scale rows, refilled by
    cp.async) back to the load warp right after widening it, and per-token K/V refills the softmax's scale ring (AGENTS.md
    Rule 11). A paged prefill that refills the slots many times per CTA stores the same O and Stats bytes across warm
    launches and launches behind a shared-memory poison."""
    import warm_stress

    dtype, d = torch.bfloat16, 128
    token = None
    if kv == "nvfp4":
        if d not in NVFP4_KV_DIMS:
            pytest.skip("the class takes NVFP4 K/V on SM100 / SM103")
        reqs, quant = _nvfp4_problem(dtype, d)
    elif kv == "e4m3_token":
        if d not in TOKEN_KV_DIMS:
            pytest.skip("the class takes per-token FP8 K/V on SM100 / SM103")
        (reqs, token), quant = _token_problem(dtype, d), None
    else:
        reqs, quant = _problem(dtype, d, kv_dtype=torch.float8_e4m3fn), None
    run = _dense(reqs, _full(reqs), d, dtype, page=64, quant=quant, token=token)
    run.g.select_plan(0)
    run.g.build_plans()
    run.ws = torch.empty(max(run.g.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    # Causal prefill: query tile t of a request reads K/V tiles [0, t]; each read refills the K slot and the V slot once.
    refills = sum(t + 1 for q, _, _ in reqs for t in range(-(-q.shape[0] // 128)))
    case = warm_stress.StressCase(
        name=f"BI {kv} K/V raw slots (paged prefill, page 64)",
        launch=lambda: run.g.execute(run.vp, run.ws),
        outputs={"o": run.out["o"], "stats": run.out["stats"]},
        thread_blocks=torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count,
        refills_per_launch=refills,
    )
    warm_stress.assert_warm_stress(case)


@pytest.mark.L0
def test_sm_count_does_not_change_bits(monkeypatch):
    """The proposer reads the SM count (the split placement leads on a sparse grid); the rows never do."""
    from cudnn.sdpa import graph_analyzer

    dtype, d = torch.bfloat16, 128
    reqs = _problem(dtype, d)
    segments = [(0, p, p + 1) for p in (511, 1023, 1099)] + [(1, 516, 517)]
    reference = _layout()(reqs, _full(reqs), d, dtype).launch()
    for sm_count in (1, 8, 1000):
        monkeypatch.setattr(graph_analyzer, "_device_sm_count", lambda n=sm_count: n)
        _assert_rows_equal(reference, _dense(reqs, segments, d, dtype, page=64).launch(), f"SM count {sm_count}")


@pytest.mark.L1
def test_split_fold_matches_fused_past_one_fold_segment():
    """A decode step over 137 absolute chunks: the split plans' ordered fixup (folded in segments of slots) stores the
    fused fold's rows."""
    dtype, d = torch.bfloat16, 128
    reqs = _problem(dtype, d, lengths=(70000,), seed=9)
    run = _dense(reqs, [(0, 69999, 70000)], d, dtype, page=64)
    by_split = {}
    for plan in run.plans:
        split = run.g.get_engine_and_knobs_at_index(plan)[1].get(cudnn.knob_type.KV_CHUNK_SPLIT, 0) == 1
        by_split.setdefault(split, []).append(run.launch(plan))
    assert by_split.get(True) and by_split.get(False)
    reference = by_split[False][0]
    for rows in by_split[True] + by_split[False][1:]:
        _assert_rows_equal(reference, rows, "split vs fused over 137 chunks")


def _unpadded(reqs, r, d, dtype):
    """One request as a dense, unpadded B=1 graph: the training-forward form the D128 placement serves."""
    g, vp = _graph(dtype), {}
    q, k, v = (x.transpose(0, 1).unsqueeze(0).contiguous() for x in reqs[r])
    qi, ki, vi = (g.tensor_like(x) for x in (q, k, v))
    vp.update({qi: q, ki: k, vi: v})
    o, st = g.sdpa(q=qi, k=ki, v=vi, generate_stats=True, attn_scale=1.0 / math.sqrt(d), use_causal_mask_bottom_right=True)
    n = q.shape[2]
    out = {"o": torch.empty_like(q), "stats": torch.empty(1, H_Q, n, 1, dtype=torch.float32, device="cuda")}
    o.set_output(True).set_dim(list(out["o"].shape)).set_stride(list(out["o"].stride()))
    st.set_output(True).set_dim(list(out["stats"].shape)).set_stride(list(out["stats"].stride())).set_data_type(cudnn.data_type.FLOAT)
    vp[o], vp[st] = out["o"], out["stats"]
    out["row"] = lambda i, j: (out["o"][0, :, j], out["stats"][0, :, j, 0])
    return _Run(g, vp, out, [(r, 0, n)], _plans(g))


@pytest.mark.L0
@pytest.mark.skipif(_SM != 90, reason="the D128 body placement belongs to the SM90 class")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_d128_placement_matches_the_class(dtype):
    """The dedicated D128 body's 128 x 128 placement (each 128-key load as two class tile steps) stores the three-WG
    body's bits for every row of a dense training-forward prefill, whichever plan the note offers."""
    d = 128
    reqs = _problem(dtype, d)
    reference = _thd(reqs, _full(reqs), d, dtype).launch()
    for r in (0, 1):
        run = _unpadded(reqs, r, d, dtype)
        tiles = [run.g.get_engine_and_knobs_at_index(plan)[1].get(cudnn.knob_type.TILE_M) for plan in run.plans]
        assert 128 in tiles, tiles
        for plan in run.plans:
            _assert_rows_equal(reference, run.launch(plan), f"request {r}, plan {run.g.get_plan_name_at_index(plan)}")


@pytest.mark.L0
@pytest.mark.skipif(_SM != 90, reason="the D128 body placement belongs to the SM90 class")
def test_d128_placement_keeps_uniform_lengths():
    """A padded exact (128, 128) graph with per-batch lengths gets no 128 x 128 plan from the note, and V rows past
    kv_len (NaN here) never reach O or Stats."""
    dtype, d, b, s_q, s_kv = torch.bfloat16, 128, 2, 256, 384
    gen = torch.Generator(device="cuda").manual_seed(11)
    q = torch.randn(b, H_Q, s_q, d, generator=gen, device="cuda").to(dtype)
    k = torch.randn(b, H_KV, s_kv, d, generator=gen, device="cuda").to(dtype)
    v = torch.randn(b, H_KV, s_kv, d, generator=gen, device="cuda").to(dtype)
    v[:, :, 200:] = float("nan")
    g, vp = _graph(dtype), {}
    qi, ki, vi = (g.tensor_like(x) for x in (q, k, v))
    vp.update({qi: q, ki: k, vi: v})
    ql, kl = _lengths(g, [s_q, 130], vp), _lengths(g, [200, 130], vp)
    o, st = g.sdpa(q=qi, k=ki, v=vi, generate_stats=True, attn_scale=1.0 / math.sqrt(d), use_padding_mask=True, seq_len_q=ql, seq_len_kv=kl)
    out = {"o": torch.empty_like(q), "stats": torch.empty(b, H_Q, s_q, 1, dtype=torch.float32, device="cuda")}
    o.set_output(True).set_dim(list(out["o"].shape)).set_stride(list(out["o"].stride()))
    st.set_output(True).set_dim(list(out["stats"].shape)).set_stride(list(out["stats"].stride())).set_data_type(cudnn.data_type.FLOAT)
    vp[o], vp[st] = out["o"], out["stats"]
    run = _Run(g, vp, out, [], _plans(g))
    tiles = [run.g.get_engine_and_knobs_at_index(plan)[1].get(cudnn.knob_type.TILE_M) for plan in run.plans]
    assert 128 not in tiles, tiles
    for plan in run.plans:
        run.launch(plan)
        assert not out["o"][0].isnan().any() and not out["stats"][0].isnan().any()
        assert not out["o"][1, :, :130].isnan().any() and not out["stats"][1, :, :130].isnan().any()


@pytest.mark.L0
def test_keyless_row_stores_the_sink():
    """A live query with no real key keeps O = +0 and stores the sink logit itself as Stats (natural base), whether the
    head's sink is disabled (-inf) or finite, as the non-invariant normalizer does; fused and split (the fixup) alike."""
    dtype, d, b, s_q, s_kv = torch.bfloat16, 128, 2, 5, 1100
    gen = torch.Generator(device="cuda").manual_seed(7)
    q = torch.randn(b, H_Q, s_q, d, generator=gen, device="cuda").to(dtype)
    k = torch.randn(b, H_KV, s_kv, d, generator=gen, device="cuda").to(dtype)
    v = torch.randn(b, H_KV, s_kv, d, generator=gen, device="cuda").to(dtype)
    sink = torch.tensor([float("-inf"), 0.9375] * (H_Q // 2), device="cuda").view(1, H_Q, 1, 1)
    g, vp = _graph(dtype), {}
    qi, ki, vi, si = (g.tensor_like(x) for x in (q, k, v, sink))
    vp.update({qi: q, ki: k, vi: v, si: sink})
    ql, kl = _lengths(g, [s_q, s_q], vp), _lengths(g, [0, s_kv], vp)
    o, st = g.sdpa(q=qi, k=ki, v=vi, generate_stats=True, attn_scale=1.0 / math.sqrt(d), use_padding_mask=True, seq_len_q=ql, seq_len_kv=kl, sink_token=si)
    out = {"o": torch.empty_like(q), "stats": torch.empty(b, H_Q, s_q, 1, dtype=torch.float32, device="cuda")}
    o.set_output(True).set_dim(list(out["o"].shape)).set_stride(list(out["o"].stride()))
    st.set_output(True).set_dim(list(out["stats"].shape)).set_stride(list(out["stats"].stride())).set_data_type(cudnn.data_type.FLOAT)
    vp[o], vp[st] = out["o"], out["stats"]
    run = _Run(g, vp, out, [], _plans(g))
    # On SM100 the generic split capability declines this padded, unpaged graph, so its plans are all fused.
    if _SM == 90:
        assert any(run.g.get_engine_and_knobs_at_index(plan)[1].get(cudnn.knob_type.KV_CHUNK_SPLIT, 0) == 1 for plan in run.plans)
    for plan in run.plans:
        run.launch(plan)
        assert torch.equal(_bits(out["o"][0]), _bits(torch.zeros_like(out["o"][0]))), "a keyless row's O is +0"
        expected = sink.view(H_Q, 1).expand(H_Q, s_q)
        assert torch.equal(_bits(out["stats"][0, :, :, 0]), _bits(expected.contiguous())), "a keyless row's Stats is its sink logit"
        assert not out["o"][1].isnan().any() and not out["stats"][1].isnan().any()


@pytest.mark.L0
@pytest.mark.parametrize("d", [128, 256])
def test_keyless_paged_decode_row_stores_the_sink(d):
    """Paged decode, where every class offers fused and split plans: a keyless row stores O = +0 and the sink logit as
    Stats under every plan, and every plan stores the same bits."""
    if d != 128 and d not in DECODE_PLAN_DIMS:
        pytest.skip(f"head dim {d} has no decode-only placement on this arch")
    dtype, b = torch.bfloat16, 2
    # Long enough to cross a chunk at every head dim (2048 keys at D256), so the note offers a split plan.
    n = _lengths_for(d)[0]
    reqs = _problem(dtype, d, _lengths_for(d))
    sink = torch.tensor([float("-inf"), 0.9375] * (H_Q // 2), device="cuda").view(1, H_Q, 1, 1)
    g, vp = _graph(dtype), {}
    q = torch.randn(b, H_Q, 1, d, generator=torch.Generator(device="cuda").manual_seed(5), device="cuda").to(dtype)
    qi, si = g.tensor_like(q), g.tensor_like(sink)
    vp.update({qi: q, si: sink})
    kv, paging = _paged_kv(g, reqs, [(0, 0, 0), (0, 0, n)], d, dtype, 64, vp)
    ql, kl = _lengths(g, [1, 1], vp), _lengths(g, [0, n], vp)
    o, st = g.sdpa(
        q=qi,
        k=kv["k"],
        v=kv["v"],
        generate_stats=True,
        attn_scale=1.0 / math.sqrt(d),
        use_padding_mask=True,
        seq_len_q=ql,
        seq_len_kv=kl,
        sink_token=si,
        **paging,
    )
    out = {"o": torch.empty_like(q), "stats": torch.empty(b, H_Q, 1, 1, dtype=torch.float32, device="cuda")}
    o.set_output(True).set_dim(list(out["o"].shape)).set_stride(list(out["o"].stride()))
    st.set_output(True).set_dim(list(out["stats"].shape)).set_stride(list(out["stats"].stride())).set_data_type(cudnn.data_type.FLOAT)
    vp[o], vp[st] = out["o"], out["stats"]
    run = _Run(g, vp, out, [], _plans(g))
    splits = {run.g.get_engine_and_knobs_at_index(plan)[1].get(cudnn.knob_type.KV_CHUNK_SPLIT, 0) for plan in run.plans}
    assert splits == {0, 1}, splits
    first = None
    for plan in run.plans:
        run.launch(plan)
        bits = (_bits(out["o"]).clone(), _bits(out["stats"]).clone())
        assert torch.equal(bits[0][0], _bits(torch.zeros_like(out["o"][0]))), "a keyless row's O is +0"
        assert torch.equal(bits[1][0, :, 0, 0], _bits(sink.view(H_Q).contiguous())), "a keyless row's Stats is its sink logit"
        first = first or bits
        assert torch.equal(bits[0], first[0]) and torch.equal(bits[1], first[1]), run.g.get_plan_name_at_index(plan)


_SERDES_CHILD = r"""
import hashlib, json, sys, torch, cudnn
from cudnn.frost import compiled_cache
mode, blob_dir = sys.argv[1:3]
gen = torch.Generator(device="cuda").manual_seed(11)
q, k, v = (torch.randn(1, h, 1100, 128, generator=gen, device="cuda").to(torch.bfloat16) for h in (8, 2, 2))
o, st = torch.empty_like(q), torch.empty(1, 8, 1100, 1, device="cuda", dtype=torch.float32)
pack = {1: q, 2: k, 3: v, 4: o, 5: st}

def run(g):
    ws = torch.empty(max(g.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    o.fill_(float("nan")); st.fill_(float("nan"))
    g.execute(pack, ws); torch.cuda.synchronize()
    return [hashlib.sha256(x.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest() for x in (o, st)]

def graph():
    g = cudnn.pygraph(io_data_type=cudnn.data_type.BFLOAT16, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    qi, ki, vi = (g.tensor_like(x).set_uid(u) for u, x in ((1, q), (2, k), (3, v)))
    oi, si = g.sdpa(q=qi, k=ki, v=vi, generate_stats=True, attn_scale=128 ** -0.5, use_causal_mask_bottom_right=True)
    oi.set_output(True).set_dim(list(o.shape)).set_stride(list(o.stride())).set_uid(4)
    si.set_output(True).set_dim(list(st.shape)).set_stride(list(st.stride())).set_data_type(cudnn.data_type.FLOAT).set_uid(5)
    g.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    g.validate(); g.build_operation_graph(); g.create_execution_plans([cudnn.heur_mode.A]); g.check_support()
    return g

out = {}
if mode == "produce":
    for i in range(len(graph().plans)):
        g = graph()
        g.select_plan(i); g.build_plans()
        split = g.get_engine_and_knobs_at_index(i)[1].get(cudnn.knob_type.KV_CHUNK_SPLIT, 0) == 1
        out[str(i)] = dict(split=split, digest=run(g), name=g.get_plan_name_at_index(i))
        open(f"{blob_dir}/{i}.bin", "wb").write(g.serialize(as_bytes=True))
else:
    for i in sys.argv[3:]:
        g = cudnn.pygraph()
        g.deserialize(open(f"{blob_dir}/{i}.bin", "rb").read(), enforce_precompiled=True)
        out[i] = dict(digest=run(g), misses=compiled_cache.stats()["misses"])
print(json.dumps(out))
"""


def _serdes_child(cache_dir, *argv):
    import json
    import os
    import subprocess
    import sys

    env = dict(os.environ, CUDNN_FRONTEND_COMPILED_CACHE=str(cache_dir))
    env.pop("CUDNN_FRONTEND_DISABLE_COMPILED_CACHE", None)
    out = subprocess.run([sys.executable, "-c", _SERDES_CHILD, *map(str, argv)], env=env, capture_output=True, text=True, timeout=900)
    assert out.returncode == 0, out.stderr[-3000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


@pytest.mark.L0
def test_every_plan_restores_precompiled_in_a_fresh_process(tmp_path):
    """Every plan the note offers, the split placement's ordered fixup included, serializes with all its kernels: a fresh
    process with an empty compiled cache restores it with compilation refused and stores the same bits."""
    produced = _serdes_child(tmp_path / "producer_cache", "produce", tmp_path)
    assert any(p["split"] for p in produced.values()), produced
    restored = _serdes_child(tmp_path / "consumer_cache", "consume", tmp_path, *produced)
    for i, plan in produced.items():
        assert restored[i]["digest"] == plan["digest"], plan["name"]
    assert all(r["misses"] == 0 for r in restored.values()), restored
