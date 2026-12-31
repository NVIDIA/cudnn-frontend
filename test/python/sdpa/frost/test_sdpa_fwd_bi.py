# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The batch-invariant SDPA forward classes (SM90; SM100 / SM103; SM107; SM120 / SM121) through the public graph API.

One token-level problem -- requests whose lengths cross the class's 512-key chunks -- runs through every graph form
that requests the ``BATCH_INVARIANT`` numerical note. A segment ``(request, q_lo, kv_len)`` runs the request's query
tokens ``[q_lo, kv_len)`` over its keys ``[0, kv_len)`` under bottom-right causal masking, so token ``p`` always sees
keys ``[0, p]``: a full prefill, a chunked prefill, one decode step and a multi-token decode step are all segments.
Every (request, token, head) row must carry the same O and Stats bits in every layout (dense padded, THD ragged, paged
K/V under THD or dense Q), batch composition, plan and launch, and stay within tolerance of an FP64 reference.
"""

import math
import sys
import types

import pytest
import torch

import cudnn
from determinism_utils import assert_golden
from frost_test_utils import _SM, requires_dsl

# Per arch: the class's engine, whether it serves THD queries, its head dims besides 128, and whether its split
# placement serves THD queries over paged K/V.
_CLASSES = {
    90: ("sdpa_fwd_sm90_bi", True, (64, 256, 512, (192, 128)), True),
    100: ("sdpa_fwd_sm100_bi", True, (64, 256), False),
    103: ("sdpa_fwd_sm100_bi", True, (64, 256), False),
    107: ("sdpa_fwd_sm107_bi", True, (64, 256), False),
    120: ("sdpa_fwd_sm120_bi", True, (64,), False),
    121: ("sdpa_fwd_sm120_bi", True, (64,), False),
}
pytestmark = [requires_dsl, pytest.mark.skipif(_SM not in _CLASSES, reason="requires native SM90, SM100, SM103, SM107, SM120 or SM121")]

BI, THD_Q, EXTRA_DIMS, THD_SPLIT = _CLASSES.get(_SM, (None, False, (), False))
THD_SPLIT_LABELS = {"THD-Q paged decode", "THD-Q paged multi-token decode"} if THD_SPLIT else set()
# Whether the class has a split placement (KV_CHUNK_SPLIT); the SM120 class walks a row's whole KV range in one CTA.
HAS_SPLIT = _SM in (90, 100, 103, 107)
# Head dims whose paged decode is also checked across every plan and batch composition: the quadrant placement's D64 and
# the swap-AB placement's own width.
DECODE_PLAN_DIMS = {100: (64, 256), 103: (64, 256), 107: (64, 256)}.get(_SM, ())
# The SM100 / SM103 class's quadrant placement (D64 decode-shaped units of at most 32 live rows).
# The class's decode placements on the SM100 / SM103 and SM107 rows.
QUAD = f"{BI}_quad"
SWAP = f"{BI}_swap"
# Its D128 prefill placement on the 2-Q body.
MULTI_Q = "sdpa_fwd_sm100_bi_multi_q"
# Its D256 placement on the CTA pair.
LOOKAHEAD = "sdpa_fwd_sm100_bi_lookahead"
# Head dims whose class takes FP8 K/V (widened exactly into the half KV ring; the caller folds the scales).
# SM100 / SM103 / SM107 also take per-tensor FP8 K/V at D256 (the lookahead placement; on SM100 / SM103 also the swap-AB
# placement for paged decode).
FP8_KV_DIMS = {90: (64, 128), 100: (64, 128, 256), 103: (64, 128, 256), 107: (64, 128, 256)}.get(_SM, ())
# NVFP4 K/V and per-(token, KV head) FP8 scales without the note: the SM100 / SM103 single-Q row only.
LOW_BIT_EXT_DIMS = (64, 128) if _SM in (100, 103) else ()
# Per-(token, KV head) FP8 scales in the class: SM90 / SM100 / SM103 / SM107; D256 on the SM100 / SM103 lookahead pair.
TH_KV_DIMS = (64, 128, 256) if _SM in (100, 103) else (64, 128) if _SM in (90, 107) else ()
# NVFP4 K/V in the class: SM90 / SM100 / SM103 / SM107; D256 on the SM100 / SM103 lookahead pair.
NVFP4_KV_DIMS = (64, 128, 256) if _SM in (100, 103) else (64, 128) if _SM in (90, 107) else ()
# NVFP4 K/V over ragged K/V: the SM100 / SM103 single-Q and lookahead rows.
NVFP4_RAGGED_KV = _SM in (100, 103)
# Low-bit K/V without the note runs on the SM100 / SM103 single-Q row; SM107 has no non-invariant low-bit provider here.
NON_BI_LOW_BIT = _SM in (100, 103)
H_Q, H_KV = 8, 2
LENGTHS = (1100, 517, 64, 1)
# D256 requests cross many chunks, and so the merged-O scratch's merges.
LENGTHS_D256 = (4500, 2100, 64, 1)


def _lengths_for(d):
    return LENGTHS_D256 if d == 256 else LENGTHS


_CUDNN_DTYPES = {
    torch.bfloat16: cudnn.data_type.BFLOAT16,
    torch.float16: cudnn.data_type.HALF,
    torch.float8_e4m3fn: cudnn.data_type.FP8_E4M3,
    torch.float8_e5m2: cudnn.data_type.FP8_E5M2,
    torch.float32: cudnn.data_type.FLOAT,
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


def _graph(dtype):
    return cudnn.pygraph(io_data_type=_io(dtype), intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)


def _descales(g, vp, descale):
    """Pass-by-value FP32 ``descale_k`` / ``descale_v`` nodes for a ``(dk, dv)`` pair (either may be None)."""
    kw = {}
    for name, value in zip(("descale_k", "descale_v"), descale or (None, None)):
        if value is not None:
            node = g.tensor(dim=[1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.FLOAT, is_pass_by_value=True)
            vp[node] = torch.full((1, 1, 1, 1), value, dtype=torch.float32)
            kw[name] = node
    return kw


def _sdpa(g, q, k, v, ql, kl, d, sink=None, window=None, descales=None, causal=True, bi_class=None, right_bound=None, **paging):
    """``bi_class``: the op's batch-invariant class (sdpa's ``batch_invariant``); None leaves it to the note. ``right_bound``:
    the band's right bound on a bottom-right anchor, in place of ``causal``; a bound past every key leaves a non-causal row
    whose left bound ``window`` is anchored at its own position."""
    if bi_class is not None:
        paging["batch_invariant"] = bi_class
    if right_bound is None:
        paging["use_causal_mask_bottom_right"] = causal
    else:
        paging.update(diagonal_alignment=cudnn.diagonal_alignment.BOTTOM_RIGHT, diagonal_band_right_bound=right_bound)
    return g.sdpa(
        q=q,
        k=k,
        v=v,
        generate_stats=True,
        attn_scale=1.0 / math.sqrt(_dims(d)[0]),
        use_padding_mask=True,
        seq_len_q=ql,
        seq_len_kv=kl,
        sink_token=sink,
        diagonal_band_left_bound=window,
        **(descales or {}),
        **paging,
    )


def _plans(g, bi=True):
    """Request the class (``bi``; else the default heuristics), then build every plan offered. Returns the plan indices."""
    if bi:
        g.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    names = [g.get_plan_name_at_index(i) for i in range(len(g.plans))]
    assert names and (not bi or all(name.startswith(BI) for name in names)), names
    g.check_support()
    # One plan at a time: building all plans at once drops a plan that fails to build instead of raising.
    for i in reversed(range(len(g.plans))):
        g.select_plan(i)
        g.build_plans()
    return range(len(g.plans))


def _ragged(g, x, rows_per_token, starts, vp, share=None):
    """Bind ``starts`` (token units) as ``x``'s ragged offset; ``share``: another port's offset node, reused as is."""
    node = share
    if node is None:
        ro = torch.tensor(starts, dtype=torch.int64, device="cuda").view(-1, 1, 1, 1)
        node = g.tensor_like(ro)
        vp[node] = ro
    x.set_ragged_offset(node).set_ragged_offset_multiplier(rows_per_token)
    return node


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
        """A snapshot: the rows are copies, so a later launch into the same buffers cannot change a saved reference. A
        (request, token) a duplicated segment repeats maps to its first copy; the later copies are in ``.repeats``."""
        result = _Rows()
        for i, (r, q_lo, kv_len) in enumerate(self.segments):
            for j in range(kv_len - q_lo):
                row = tuple(t.clone() for t in self.out["row"](i, j))
                if (r, q_lo + j) in result:
                    result.repeats.append(((r, q_lo + j), row))
                else:
                    result[(r, q_lo + j)] = row
        return result


class _Rows(dict):
    """(request, token) -> (O, Stats), plus ``repeats``: the (key, row) pairs of every later copy of a duplicated row."""

    def __init__(self):
        super().__init__()
        self.repeats = []


def _starts(lens, gap):
    """Each sequence's first token with ``gap`` spare tokens before it: compact prefixes when ``gap`` is 0."""
    return [sum(lens[:i]) + (i + 1) * gap for i in range(len(lens) + 1)]


def _store(parts, starts, gap):
    """The sequences at ``starts``, NaN in every gap."""
    out = torch.full((starts[-1], *parts[0].shape[1:]), float("nan"), dtype=parts[0].dtype, device="cuda")
    for x, lo in zip(parts, starts):
        out[lo : lo + x.shape[0]] = x
    return out


def _thd(
    reqs,
    segments,
    d,
    dtype,
    sink=None,
    window=None,
    page=None,
    gaps=(0, 0, 0, 0, 0),
    descale=None,
    bi=True,
    causal=True,
    key_mask=None,
    bi_class=None,
    kv_pitch=1,
):
    """THD (ragged) queries; K/V ragged too, or paged with permuted tables and NaN-filled spare pages. ``gaps`` puts the
    Q, K, V, O and Stats sequences at independent, noncompact origins: that many spare tokens before each sequence.
    ``kv_pitch``: ragged K / V are declared with that many times their row as token stride, but bound compact.
    ``key_mask(n, r)``: the request's [n, n] visibility matrix, bound as the graph's key_mask in its padded per-request form."""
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
        kv, offsets = {}, {}
        # Per-key scales (ks / vs) sit at K's / V's token rows and carry K's / V's ragged offset tensor.
        for idx, name, w in ((1, "k", dq), (2, "v", dv)) + (((3, "ks", 1), (4, "vs", 1)) if len(reqs[0]) == 5 else ()):
            port = idx if idx < 3 else idx - 2
            starts_kv = _starts(kv_lens, gaps[port])
            store = _store([reqs[r][idx][:n] for r, _, n in segments], starts_kv, gaps[port])
            ts = H_KV * w * (kv_pitch if idx < 3 else 1)
            node = g.tensor(dim=[b, H_KV, s_kv, w], stride=[s_kv * ts, w, ts, 1], data_type=_io(store.dtype))
            offsets[port] = _ragged(g, node, ts, starts_kv, vp, share=offsets.get(port))
            vp[node] = store
            kv[name] = node
    else:
        kv, paging = _paged_kv(g, reqs, segments, d, dtype, page, vp, finite_tail=not bi)
    if key_mask is not None:
        walk = max(-(-n // page) for n in kv_lens) * page if page else s_kv
        words = _key_mask_words(reqs, segments, key_mask, walk)
        paging["key_mask"] = g.tensor_like(words)
        vp[paging["key_mask"]] = words
    ql, kl = _lengths(g, q_lens, vp), _lengths(g, kv_lens, vp)
    sink_node = None
    if sink is not None:
        sink_t = sink.view(1, H_Q, 1, 1)
        sink_node = g.tensor_like(sink_t)
        vp[sink_node] = sink_t
    descales = dict(descale_k=kv["ks"], descale_v=kv["vs"]) if "ks" in kv else _descales(g, vp, descale)
    o, st = _sdpa(g, q, kv["k"], kv["v"], ql, kl, d, sink=sink_node, window=window, descales=descales, causal=causal, bi_class=bi_class, **paging)
    starts_o, starts_st = _starts(q_lens, gaps[3]), _starts(q_lens, gaps[4])
    out = {"o": torch.empty(starts_o[-1], H_Q, dv, dtype=dtype, device="cuda"), "stats": torch.empty(starts_st[-1], H_Q, dtype=torch.float32, device="cuda")}
    o.set_output(True).set_dim([b, H_Q, s_q, dv]).set_stride([s_q * H_Q * dv, dv, H_Q * dv, 1])
    _ragged(g, o, H_Q * dv, starts_o, vp)
    st.set_output(True).set_dim([b, H_Q, s_q, 1]).set_stride([s_q * H_Q, 1, H_Q, 1]).set_data_type(cudnn.data_type.FLOAT)
    _ragged(g, st, H_Q, starts_st, vp)
    vp[o], vp[st] = out["o"], out["stats"]
    out["row"] = lambda i, j: (out["o"][starts_o[i] + j], out["stats"][starts_st[i] + j])
    out["gaps"] = {k: [i for lo in starts[:-1] for i in range(lo - gap, lo)] for k, starts, gap in (("o", starts_o, gaps[3]), ("stats", starts_st, gaps[4]))}
    out["lens"] = (vp[ql], vp[kl])
    if key_mask is not None:
        out["key_mask"] = words
    return _Run(g, vp, out, segments, _plans(g, bi))


def _paged_kv(g, reqs, segments, d, dtype, page, vp, page_pitch=None, nan_before_window=None, capacity=1, finite_tail=False):
    """A shared K/V pool: each segment's pages in a random order, every unreferenced page and every row past a
    segment's length NaN; ``finite_tail`` zeroes the rows past the length in the last live page instead, as the paged
    contract requires of callers outside the batch-invariant class. ``page_pitch`` (elements) pads the pages apart; the live pages then follow one NaN page 0.
    ``nan_before_window``: a left band bound; the pages wholly before the first key a segment's first query row sees
    under it stay NaN too (the pages serving engines recycle behind a sliding window). ``capacity`` widens the table and
    paged_attention_max_seq_len_kv past the longest segment, as a CUDA-graph caller sizes them by its pool."""
    gen = torch.Generator().manual_seed(77)
    max_pages = max(-(-kv // page) for _, _, kv in segments) * capacity
    live = sum(-(-kv // page) for _, _, kv in segments)
    cols = tuple(zip(_dims(d), (1, 2))) + (((1, 3), (1, 4)) if len(reqs[0]) == 5 else ())
    if page_pitch is None:
        count = live + 3
        order = torch.randperm(count, generator=gen).tolist()
        pools = [torch.full((count, H_KV, page, w), float("nan"), dtype=reqs[0][idx].dtype, device="cuda") for w, idx in cols]
    else:
        count = live + 1
        order = list(range(1, count))
        pools = []
        for w, idx in cols:
            flat = torch.full(((count - 1) * page_pitch + H_KV * page * w,), float("nan"), dtype=reqs[0][idx].dtype, device="cuda")
            pools.append(flat.as_strided((count, H_KV, page, w), (page_pitch, page * w, w, 1)))
    table = torch.full((len(segments), 1, max_pages, 1), count - 1, dtype=torch.int32)
    used = 0
    for i, (r, q_lo, kv) in enumerate(segments):
        for p in range(-(-kv // page)):
            phys = order[used]
            used += 1
            table[i, 0, p, 0] = phys
            lo, hi = p * page, min(kv, (p + 1) * page)
            if nan_before_window is not None and hi <= q_lo - nan_before_window + 1:
                continue
            for pool, (_, idx) in zip(pools, cols):
                pool[phys, :, : hi - lo] = reqs[r][idx][lo:hi].transpose(0, 1)
                if finite_tail:
                    pool[phys, :, hi - lo :] = 0
    table = table.cuda()
    nodes = {}
    for name, pool in zip(("k", "v", "ks", "vs"), pools):
        nodes[name] = g.tensor_like(pool)
        vp[nodes[name]] = pool
    tables = []
    for _ in range(2):
        t = g.tensor_like(table)
        vp[t] = table
        tables.append(t)
    return nodes, dict(paged_attention_k_table=tables[0], paged_attention_v_table=tables[1], paged_attention_max_seq_len_kv=max_pages * page)


def _key_mask_words(reqs, segments, key_mask, walk):
    """The graph's key_mask: int32 words (B, 1, S_q, W) over the ``walk`` keys, row (segment, token) taken from the
    request's ``key_mask(n, r)`` [n, n] matrix; keys past a segment's length keep their bit set (padding masks them)."""
    s_q = max(kv - lo for _, lo, kv in segments)
    w = -(-walk // 128) * 4
    bits = torch.zeros(len(segments), s_q, w * 32, dtype=torch.bool, device="cuda")
    for i, (r, lo, kv) in enumerate(segments):
        m = key_mask(reqs[r][0].shape[0], r)
        bits[i, : kv - lo, :kv] = m[lo:kv, :kv]
        bits[i, : kv - lo, kv:] = True
    words = (bits.view(len(segments), s_q, w, 32).to(torch.int64) << torch.arange(32, device="cuda")).sum(-1)
    return torch.where(words >= 2**31, words - 2**32, words).to(torch.int32).view(len(segments), 1, s_q, w)


def _dense(
    reqs,
    segments,
    d,
    dtype,
    sink=None,
    window=None,
    page=None,
    page_pitch=None,
    descale=None,
    bi=True,
    nan_before_window=False,
    key_mask=None,
    capacity=1,
    causal=True,
    bi_class=None,
    right_bound=None,
):
    """Dense padded queries [B, H_q, S_q, D]; dense padded K/V, or paged K/V. ``key_mask(n, r)``: the request's [n, n]
    visibility matrix, bound as the graph's key_mask."""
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
        for idx, name, w in ((1, "k", dq), (2, "v", dv)) + (((3, "ks", 1), (4, "vs", 1)) if len(reqs[0]) == 5 else ()):
            store = torch.full((b, H_KV, s_kv, w), float("nan") if bi else 0.0, dtype=reqs[0][idx].dtype, device="cuda")
            for i, (r, _, n) in enumerate(segments):
                store[i, :, :n] = reqs[r][idx][:n].transpose(0, 1)
            kv[name] = g.tensor_like(store)
            vp[kv[name]] = store
    else:
        kv, paging = _paged_kv(g, reqs, segments, d, dtype, page, vp, page_pitch, window if nan_before_window else None, capacity, not bi)
    if key_mask is not None:
        walk = max(-(-n // page) for n in kv_lens) * page if page else s_kv
        words = _key_mask_words(reqs, segments, key_mask, walk)
        paging["key_mask"] = g.tensor_like(words)
        vp[paging["key_mask"]] = words
    ql, kl = _lengths(g, q_lens, vp), _lengths(g, kv_lens, vp)
    sink_node = None
    if sink is not None:
        sink_t = sink.view(1, H_Q, 1, 1)
        sink_node = g.tensor_like(sink_t)
        vp[sink_node] = sink_t
    descales = dict(descale_k=kv["ks"], descale_v=kv["vs"]) if "ks" in kv else _descales(g, vp, descale)
    o, st = _sdpa(
        g, q, kv["k"], kv["v"], ql, kl, d, sink=sink_node, window=window, descales=descales, causal=causal, bi_class=bi_class, right_bound=right_bound, **paging
    )
    out = {"o": torch.empty(b, H_Q, s_q, dv, dtype=dtype, device="cuda"), "stats": torch.empty(b, H_Q, s_q, 1, dtype=torch.float32, device="cuda")}
    o.set_output(True).set_dim(list(out["o"].shape)).set_stride(list(out["o"].stride()))
    st.set_output(True).set_dim(list(out["stats"].shape)).set_stride(list(out["stats"].stride())).set_data_type(cudnn.data_type.FLOAT)
    vp[o], vp[st] = out["o"], out["stats"]
    out["row"] = lambda i, j: (out["o"][i, :, j], out["stats"][i, :, j, 0])
    if key_mask is not None:
        out["key_mask"] = words
    return _Run(g, vp, out, segments, _plans(g, bi))


def _bits(t):
    return t.contiguous().view(torch.int16 if t.element_size() == 2 else torch.int32)


def _assert_rows_equal(reference, rows, label):
    assert rows, label
    for key, (o, st) in [*rows.items(), *getattr(rows, "repeats", [])]:
        ref_o, ref_st = reference[key]
        assert torch.equal(_bits(o), _bits(ref_o)), f"{label}: O bits differ at (request, token) {key}"
        assert torch.equal(_bits(st), _bits(ref_st)), f"{label}: Stats bits differ at (request, token) {key}"


def _reference(reqs, d, sink=None, window=None, key_mask=None, causal=True):
    """FP64 rows of every (request, token). A left band bound ``window`` shows the row its last ``window`` keys;
    ``key_mask(n, r)`` hides the keys its [n, n] matrix clears; ``causal`` False shows every row all its request's keys."""
    out = {}
    for r, (q, k, v) in enumerate(reqs):
        n = q.shape[0]
        g = H_Q // H_KV
        s = torch.einsum("qhd,khd->hqk", q.double(), k.double().repeat_interleave(g, 1)) / math.sqrt(_dims(d)[0])
        qi, ki = torch.arange(n, device="cuda")[:, None], torch.arange(n, device="cuda")[None, :]
        masked = ki > qi if causal else torch.zeros_like(ki > qi)
        if window is not None:
            masked |= ki <= qi - window
        if key_mask is not None:
            masked |= ~key_mask(n, r)
        s = s.masked_fill(masked, -torch.inf)
        lse = s.logsumexp(-1)
        if sink is not None:
            lse = torch.logaddexp(lse, sink.double()[:, None])
        o = torch.einsum("hqk,khd->qhd", torch.exp(s - lse[..., None]), v.double().repeat_interleave(g, 1))
        for p in range(n):
            out[(r, p)] = (o[p], lse[:, p])
    return out


def _worst(errors):
    """The largest error, NaN if any is NaN: Python's max() drops a NaN that is not first."""
    errors = list(errors)
    return math.nan if any(e != e for e in errors) else max(errors)


@pytest.mark.L0
def test_worst_error_keeps_a_later_row_nan():
    assert math.isnan(_worst(iter([0.0, math.nan])))


def _full(reqs):
    return [(r, 0, req[0].shape[0]) for r, req in enumerate(reqs)]


def _layout():
    """The class's reference layout: THD where it serves THD queries, else dense padded."""
    return _thd if THD_Q else _dense


def _check_phases(dtype, d, sink_value=None, window=None, kv_dtype=None, bi_class=None):
    reqs = _problem(dtype, d, lengths=_lengths_for(d), kv_dtype=kv_dtype)
    sink = None if sink_value is None else torch.linspace(-sink_value, sink_value, H_Q, device="cuda")
    kw = dict(sink=sink, window=window, bi_class=bi_class)
    reference = _layout()(reqs, _full(reqs), d, dtype, **kw).launch()
    # Accuracy, against FP64.
    exact = _reference(reqs, d, sink, window)
    worst_o = _worst((o.double() - exact[key][0]).abs().max().item() for key, (o, _) in reference.items())
    worst_lse = _worst((st.double() - exact[key][1]).abs().max().item() for key, (_, st) in reference.items())
    assert worst_o < (2e-2 if dtype == torch.bfloat16 else 4e-3) and worst_lse < 1e-4, (worst_o, worst_lse)
    long_r = 0
    n = reqs[long_r][0].shape[0]
    chunked = [(long_r, 0, 300), (long_r, 300, 512), (long_r, 512, 700), (long_r, 700, n)]
    decode = [(long_r, p, p + 1) for p in sorted({0, 63, 64, 511, 512, 1023, 2047, 2048, 4095, n - 1} & set(range(n)))] + [(1, 516, 517)]
    mtp = [(long_r, 1020, 1025), (1, 513, 517), (2, 60, 64)]
    phases = {
        "dense prefill, batch reversed": _dense(reqs, _full(reqs)[::-1], d, dtype, **kw),
        "dense prefill over paged K/V": _dense(reqs, _full(reqs), d, dtype, page=16, **kw),
        "chunked dense prefill": _dense(reqs, chunked, d, dtype, **kw),
        "decode over paged K/V": _dense(reqs, decode, d, dtype, page=64, **kw),
        "decode over dense K/V": _dense(reqs, decode, d, dtype, **kw),
        "multi-token decode over paged K/V": _dense(reqs, mtp, d, dtype, page=8, **kw),
    }
    if THD_Q:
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
        if kv_dtype is not None:  # the quadrant placement has no converter warpgroup
            assert not any(run.g.get_plan_name_at_index(p).startswith(QUAD) for p in run.plans), label


@pytest.mark.L0
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_phases_agree_d128(dtype):
    _check_phases(dtype, 128)


@pytest.mark.L0
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("d", [128, 64])
def test_non_causal_rows_agree(d, dtype):
    """Bidirectional attention (no causal mask: every query token sees all its request's keys): each row keeps its bits in every layout, batch order, sub-batch, duplicate, query sub-range
    and plan, and stays within tolerance of FP64."""
    if d != 128 and d not in EXTRA_DIMS:
        pytest.skip(f"head dim {d} is outside this arch's class")
    reqs = _problem(dtype, d)
    kw = dict(causal=False)
    base = _layout()(reqs, _full(reqs), d, dtype, **kw)
    reference = base.launch()
    exact = _reference(reqs, d, causal=False)
    worst_o = _worst((o.double() - exact[key][0]).abs().max().item() for key, (o, _) in reference.items())
    worst_lse = _worst((st.double() - exact[key][1]).abs().max().item() for key, (_, st) in reference.items())
    assert worst_o < (2e-2 if dtype == torch.bfloat16 else 4e-3) and worst_lse < 1e-4, (worst_o, worst_lse)
    for plan in base.plans:
        _assert_rows_equal(reference, base.launch(plan), f"plan {base.g.get_plan_name_at_index(plan)}")
    n = reqs[0][0].shape[0]
    # A query sub-range over the request's whole KV: the same rows as the full request without a causal mask.
    tails = [(0, 300, n), (0, n - 1, n), (1, 516, 517), (2, 0, 64), (3, 0, 1)]
    phases = {
        "dense, batch reversed": _dense(reqs, _full(reqs)[::-1], d, dtype, **kw),
        "dense over paged K/V": _dense(reqs, _full(reqs), d, dtype, page=16, **kw),
        "dense query sub-ranges over paged K/V": _dense(reqs, tails, d, dtype, page=64, **kw),
        "dense sub-batch and duplicates": _dense(reqs, [(2, 0, 64), (0, 0, n), (2, 0, 64)], d, dtype, **kw),
    }
    if THD_Q:
        phases.update(
            {
                "THD, batch permuted": _thd(reqs, [_full(reqs)[i] for i in (3, 0, 2, 1)], d, dtype, **kw),
                "THD over paged K/V": _thd(reqs, _full(reqs), d, dtype, page=16, **kw),
                "THD query sub-ranges": _thd(reqs, tails, d, dtype, **kw),
            }
        )
    for label, run in phases.items():
        for plan in run.plans:
            _assert_rows_equal(reference, run.launch(plan), f"{label}, plan {run.g.get_plan_name_at_index(plan)}")


@pytest.mark.L0
@pytest.mark.skipif(_SM not in (120, 121), reason="the SM120 / SM121 class runs one fixed KV tile, unsplit")
def test_pinned_knobs_outside_the_class_are_declined():
    """A pinned record round-trips with its offered knobs; a SPLIT_KV (0 included) or TILE_N the class does not run is
    declined, never rewritten to the value it would run."""
    reqs = _problem(torch.bfloat16, 128)
    run = _dense(reqs, _full(reqs), 128, torch.bfloat16, causal=False)
    reference = run.launch(run.plans[0])
    engine, knobs = run.g.get_engine_and_knobs_at_index(run.plans[0])
    run.g.create_execution_plan(engine, knobs)
    pinned = run.g.get_execution_plan_count() - 1
    run.g.select_plan(pinned)
    run.g.check_support()
    assert tuple(run.g.get_engine_and_knobs_at_index(pinned)) == (engine, knobs)
    _assert_rows_equal(reference, run.launch(pinned), "pinned offered plan")
    refused = (({cudnn.knob_type.SPLIT_KV: 2}, "split"), ({cudnn.knob_type.SPLIT_KV: 0}, "split"), ({cudnn.knob_type.TILE_N: 64}, "128-key"))
    for change, reason in refused:
        with pytest.raises((cudnn.cudnnGraphNotSupportedError, ValueError, NotImplementedError, RuntimeError), match="(?i)" + reason):
            run.g.create_execution_plan(engine, {**knobs, **change})
            run.g.select_plan(run.g.get_execution_plan_count() - 1)
            run.g.check_support()
            run.g.build_plans()


@pytest.mark.L0
@pytest.mark.parametrize("kv_dtype", [torch.float8_e4m3fn, torch.float8_e5m2], ids=["e4m3", "e5m2"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("d", [128, 64])
def test_phases_agree_fp8_kv(d, dtype, kv_dtype):
    if d not in FP8_KV_DIMS:
        pytest.skip(f"head dim {d} takes no FP8 K/V on this arch")
    _check_phases(dtype, d, kv_dtype=kv_dtype)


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
@pytest.mark.skipif(BI != "sdpa_fwd_sm100_bi", reason="the SM100 / SM103 class's THD PackGQA")
@pytest.mark.parametrize("page", [16, None], ids=["paged_kv", "ragged_kv"])
def test_thd_offers_packed_and_unpacked_plans(page):
    """D128 THD queries with more than one token per sequence, over paged or ragged K/V, get the class's PackGQA plan and
    its unpacked plan, on SM100 and SM103 alike, and both store the same O and Stats bytes."""
    dtype, d = torch.bfloat16, 128
    reqs = _problem(dtype, d)
    mtp = [(r, max(0, q.shape[0] - 3), q.shape[0]) for r, (q, _, _) in enumerate(reqs)]
    for phase, segments in (("prefill", _full(reqs)), ("multi-token decode", mtp)):
        run = _thd(reqs, segments, d, dtype, page=page)
        by_pack = {}
        for plan in run.plans:
            name = run.g.get_plan_name_at_index(plan)
            if name.startswith(BI + "["):
                by_pack.setdefault(run.g.get_engine_and_knobs_at_index(plan)[1].get(cudnn.knob_type.PACK_GQA, 0), plan)
        assert set(by_pack) == {0, 1}, (phase, [run.g.get_plan_name_at_index(p) for p in run.plans])
        reference = run.launch(by_pack[0])
        _assert_rows_equal(reference, run.launch(by_pack[1]), f"{phase}, plan {run.g.get_plan_name_at_index(by_pack[1])}")


@pytest.mark.L0
@pytest.mark.parametrize("kv_dtype", [None, torch.float8_e4m3fn], ids=["half_kv", "e4m3_kv"])
def test_batch_composition_plans_and_replay(kv_dtype):
    dtype, d = torch.bfloat16, 128
    if kv_dtype is not None and d not in FP8_KV_DIMS:
        pytest.skip("this arch's class takes no FP8 K/V")
    reqs = _problem(dtype, d, kv_dtype=kv_dtype)
    base = _layout()(reqs, _full(reqs), d, dtype)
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
        _assert_rows_equal(reference, _layout()(reqs, segments, d, dtype).launch(), f"batch order {order}")


@pytest.mark.L0
@pytest.mark.parametrize("h_q, h_kv", [(8, 8), (8, 1)], ids=["mha", "mqa"])
def test_group_size_keeps_the_bits(h_q, h_kv, monkeypatch):
    """Packing and split-unit counts follow the GQA group; at G = 1 (MHA) and G = H_Q (MQA) every plan, batch order,
    sub-batch and the paged decode steps store the reference layout's rows."""
    monkeypatch.setitem(globals(), "H_Q", h_q)
    monkeypatch.setitem(globals(), "H_KV", h_kv)
    dtype, d = torch.bfloat16, 128
    reqs = _problem(dtype, d)
    base = _layout()(reqs, _full(reqs), d, dtype)
    reference = base.launch()
    for plan in base.plans:
        _assert_rows_equal(reference, base.launch(plan), f"plan {base.g.get_plan_name_at_index(plan)}")
    for order in ([3, 0, 2, 1], [1], [0, 0, 2]):
        segments = [(r, 0, reqs[r][0].shape[0]) for r in order]
        _assert_rows_equal(reference, _layout()(reqs, segments, d, dtype).launch(), f"batch order {order}")
    decode = _dense(reqs, _paged_decode(reqs), d, dtype, page=64)
    for plan in decode.plans:
        _assert_rows_equal(reference, decode.launch(plan), f"paged decode, plan {decode.g.get_plan_name_at_index(plan)}")


@pytest.mark.L0
def test_empty_sequences_leave_the_other_rows():
    """A request with no query rows (its K/V present, or none at all) contributes no rows and leaves every other row's
    bytes, in the reference layout and in paged decode, under every plan."""
    dtype, d = torch.bfloat16, 128
    reqs = _problem(dtype, d)
    reference = _layout()(reqs, _full(reqs), d, dtype).launch()
    n0 = reqs[0][0].shape[0]
    batches = {
        "layout": (_layout(), [(2, 64, 64), (0, 0, n0), (3, 0, 0), (1, 0, 517)], {}),
        "paged decode": (_dense, [(0, n0 - 1, n0), (2, 64, 64), (1, 516, 517), (3, 0, 0)], dict(page=64)),
    }
    for name, (layout, segments, kw) in batches.items():
        run = layout(reqs, segments, d, dtype, **kw)
        for plan in run.plans:
            _assert_rows_equal(reference, run.launch(plan), f"{name}, plan {run.g.get_plan_name_at_index(plan)}")


@pytest.mark.L0
@pytest.mark.parametrize("d", [64, 256])
def test_decode_head_dims_every_plan(d):
    """Paged decode keeps each row's bits across every offered plan (fused and split), batch order, sub-batches and
    duplicates, and stays within the usual tolerance of FP64."""
    if d not in DECODE_PLAN_DIMS:
        pytest.skip(f"head dim {d} is not checked here on this arch")
    dtype = torch.bfloat16
    reqs = _problem(dtype, d, lengths=_lengths_for(d))
    n = reqs[0][0].shape[0]
    steps = [(0, p) for p in (0, 63, 511, 512, 1023, 2047, 2048, n - 1)] + [(1, 516), (1, 2099), (2, 63), (3, 0)]
    decode = [(r, p, p + 1) for r, p in steps if p < reqs[r][0].shape[0]]
    base = _dense(reqs, decode, d, dtype, page=64)
    reference = base.launch()
    exact = _reference(reqs, d)
    assert _worst((o.double() - exact[key][0]).abs().max().item() for key, (o, _) in reference.items()) < 2e-2
    assert _worst((st.double() - exact[key][1]).abs().max().item() for key, (_, st) in reference.items()) < 1e-4
    split_seen = False
    for plan in base.plans:
        split_seen |= base.g.get_engine_and_knobs_at_index(plan)[1].get(cudnn.knob_type.KV_CHUNK_SPLIT, 0) == 1
        _assert_rows_equal(reference, base.launch(plan), f"plan {base.g.get_plan_name_at_index(plan)}")
    assert split_seen
    if d == 64:
        assert any(base.g.get_plan_name_at_index(plan).startswith(QUAD) for plan in base.plans)
    for order in (decode[::-1], decode[5:6], decode + decode[:3]):
        _assert_rows_equal(reference, _dense(reqs, order, d, dtype, page=64).launch(), f"segments {order}")


@pytest.mark.L0
def test_decode_bits_do_not_depend_on_the_table_capacity():
    """A CUDA-graph caller sizes the block table and paged_attention_max_seq_len_kv by its pool, so a split plan runs
    chunks no request reaches. Every plan keeps the rows of the tightly sized graph."""
    dtype, d = torch.bfloat16, 128
    reqs = _problem(dtype, d)
    n = reqs[0][0].shape[0]
    decode = [(0, n - 1, n), (1, 516, 517), (3, 0, 1)]
    reference = _dense(reqs, decode, d, dtype, page=64).launch()
    wide = _dense(reqs, decode, d, dtype, page=64, capacity=8)
    split_seen = False
    for plan in wide.plans:
        split_seen |= wide.g.get_engine_and_knobs_at_index(plan)[1].get(cudnn.knob_type.KV_CHUNK_SPLIT, 0) == 1
        _assert_rows_equal(reference, wide.launch(plan), f"capacity 8, plan {wide.g.get_plan_name_at_index(plan)}")
    assert split_seen or not HAS_SPLIT


@pytest.mark.L1
@pytest.mark.parametrize("chunks", [34, 64, 100, 129])
@pytest.mark.parametrize("d", [64, 128])
def test_long_kv_decode_fixup_every_plan(d, chunks):
    """The ordered fixup over more than 32 chunks, with a short request's dead trailing slots in the same batch: every plan
    keeps the fused rows, within the usual tolerance of FP64. A batch padded with short requests until its fixup grid spans
    several waves stores the same rows in every split plan."""
    if not HAS_SPLIT:
        pytest.skip("no split placement on this arch")
    dtype = torch.bfloat16
    lengths = (chunks * 512 - 5, (chunks // 2) * 512 + 1, 517)
    reqs = _problem(dtype, d, lengths=lengths)
    decode = [(r, n - 1, n) for r, n in enumerate(lengths)]
    base = _dense(reqs, decode, d, dtype, page=64)
    reference = base.launch()
    g = H_Q // H_KV
    for r, p, _ in decode:
        q, k, v = reqs[r]
        s = torch.einsum("hd,khd->hk", q[p].double(), k.double().repeat_interleave(g, 1)) / math.sqrt(_dims(d)[0])
        o = torch.einsum("hk,khd->hd", torch.softmax(s, -1), v.double().repeat_interleave(g, 1))
        assert (reference[(r, p)][0].double() - o).abs().max().item() < 2e-2, (r, p)
    widest = 0
    for plan in base.plans:
        widest = max(widest, base.g.get_engine_and_knobs_at_index(plan)[1].get(cudnn.knob_type.SPLIT_KV, 1))
        _assert_rows_equal(reference, base.launch(plan), f"plan {base.g.get_plan_name_at_index(plan)}")
    assert widest >= chunks, widest
    extra = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count // H_Q + 1
    wide_reqs = reqs + _problem(dtype, d, lengths=(517,) * extra, seed=99)
    wide = _dense(wide_reqs, [(r, q.shape[0] - 1, q.shape[0]) for r, (q, _, _) in enumerate(wide_reqs)], d, dtype, page=64)
    splits = [plan for plan in wide.plans if wide.g.get_engine_and_knobs_at_index(plan)[1].get(cudnn.knob_type.SPLIT_KV, 1) >= chunks]
    assert splits, [wide.g.get_plan_name_at_index(plan) for plan in wide.plans]
    for plan in splits:
        rows = {key: row for key, row in wide.launch(plan).items() if key in reference}
        _assert_rows_equal(reference, rows, f"wide batch, plan {wide.g.get_plan_name_at_index(plan)}")


@pytest.mark.L0
@pytest.mark.parametrize("lengths", [(1536, 517), (34 * 512 + 3, 517)], ids=["one_segment", "segments"])
def test_split_fixup_from_a_fresh_workspace(lengths):
    """Run under Compute Sanitizer initcheck with PYTORCH_NO_CUDA_MEMORY_CACHING=1: numerics alone cannot see the read.

    A short request's trailing chunk slots are never stored by the split, so in a fresh workspace their O partials stay
    uninitialized; the ordered fixup must read O only through each segment's last live slot. Every split plan stores the
    fused plan's rows from a workspace that was never filled, within and past 32 chunks."""
    if not HAS_SPLIT:
        pytest.skip("no split placement on this arch")
    dtype, d = torch.bfloat16, 128
    reqs = _problem(dtype, d, lengths=lengths)
    run = _dense(reqs, [(r, n - 1, n) for r, n in enumerate(lengths)], d, dtype, page=64)
    reference = run.launch()
    splits = [plan for plan in run.plans if run.g.get_engine_and_knobs_at_index(plan)[1].get(cudnn.knob_type.SPLIT_KV, 1) > 1]
    assert splits, [run.g.get_plan_name_at_index(plan) for plan in run.plans]
    for plan in splits:
        run.g.select_plan(plan)
        run.g.build_plans()
        workspace = torch.empty(max(run.g.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
        run.out["o"].fill_(float("nan"))
        run.out["stats"].fill_(float("nan"))
        run.g.execute(run.vp, workspace)
        torch.cuda.synchronize()
        _assert_rows_equal(reference, run.rows(), f"plan {run.g.get_plan_name_at_index(plan)}")


@pytest.mark.L1
@pytest.mark.parametrize("page", [8, 32, 64, 256])
def test_swap_ab_last_tile_dead_rows_every_plan(page):
    """The swap-AB placement zeroes the last 128-key tile's dead V rows only through the partial page's end (later pages
    load as TMA-OOB zeros; a page of a whole tile or more keeps every dead row). The pool past each length is NaN, and the
    lengths leave 1, a page -1, a page +1 and 127 live keys in the last tile: every plan keeps the fused rows."""
    dtype, d = torch.bfloat16, 128
    reqs = _problem(dtype, d)
    decode = [(0, 895 + t, 896 + t) for t in sorted({1, page - 1, page + 1, 127} & set(range(1, 128)))]
    base = _dense(reqs, decode, d, dtype, page=page)
    if not any("_bi_swap" in base.g.get_plan_name_at_index(plan) for plan in base.plans):
        pytest.skip("no swap-AB decode plan on this arch")
    reference = base.launch()
    exact = _reference(reqs, d)
    assert _worst((o.double() - exact[key][0]).abs().max().item() for key, (o, _) in reference.items()) < 2e-2
    for plan in base.plans:
        _assert_rows_equal(reference, base.launch(plan), f"page {page}, plan {base.g.get_plan_name_at_index(plan)}")


@pytest.mark.L0
@pytest.mark.parametrize("page", [1, 2, 4])
@pytest.mark.parametrize("d", [64, 128, 256, 512])
@pytest.mark.skipif(_SM not in (90, 100, 103, 107), reason="small pages are served on SM90, SM100 / SM103 and SM107")
def test_small_pages_keep_the_page16_rows(d, page):
    """Pools of 1, 2 and 4 keys per page (SM100 / SM103 / SM107: the swap-AB placement's gather stage; SM90: the producer
    warpgroup's cp.async gather through D256 and at D512 page 1, one TMA box per page otherwise) store the bytes the same
    rows store at page 16, under every offered plan and CUDA graph replay, for decode and multi-token decode; on SM100 /
    SM103 also verify-width steps and chunked prefill (D64 and D128: the single-Q body's TMA-LDG warp gather; D256: the
    lookahead pair's TMA boxes of one page)."""
    if d == 512 and _SM != 90:
        pytest.skip("D512 is in the SM90 class only")
    dtype = torch.bfloat16
    reqs = _problem(dtype, d, lengths=_lengths_for(d))
    n = reqs[0][0].shape[0]
    steps = {
        "decode": [(0, p, p + 1) for p in (0, 511, 512, n - 1)] + [(1, 516, 517), (3, 0, 1)],
        "multi-token decode": [(0, n - 4, n), (1, 513, 517), (2, 60, 64)],
    }
    if (d in (64, 128) and _SM != 90) or (d == 256 and _SM in (100, 103)):
        steps["verify"] = [(0, n - 32, n), (1, 517 - 64, 517), (2, 48, 64)]
        steps["chunked prefill"] = [(0, 300, 700), (1, 0, 517), (3, 0, 1)]
    for phase, segments in steps.items():
        reference = _dense(reqs, segments, d, dtype, page=16).launch()
        small = _dense(reqs, segments, d, dtype, page=page)
        assert small.plans, f"{phase}: no plan at page {page}"
        if phase in ("verify", "chunked prefill"):
            body = LOOKAHEAD if d == 256 else BI + "["
            assert any(small.g.get_plan_name_at_index(plan).startswith(body) for plan in small.plans), phase
        for plan in small.plans:
            _assert_rows_equal(reference, small.launch(plan), f"{phase}, page {page}, plan {small.g.get_plan_name_at_index(plan)}")
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            small.launch()
            cuda_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cuda_graph, stream=stream):
                small.g.execute(small.vp, small.ws)
        small.out["o"].fill_(float("nan"))
        cuda_graph.replay()
        torch.cuda.synchronize()
        _assert_rows_equal(reference, small.rows(), f"{phase}, page {page}, CUDA graph replay")


@pytest.mark.L1
def test_small_pages_keep_a_4gib_page_pitch():
    """A padded pool whose page pitch is 4 GiB (2**31 BF16 elements) stores the compact pool's bytes under every plan,
    including the single-Q body's warp gather: the page offset must not wrap at 32 bits onto the NaN page 0."""
    if _SM not in (100, 103, 107):
        pytest.skip("small pages are an SM100 / SM103 swap-AB placement")
    pitch = 2**31
    if torch.cuda.mem_get_info()[0] < 2 * 2 * pitch + 2**30:
        pytest.skip("needs two 4 GiB pools")
    dtype = torch.bfloat16
    reqs = _problem(dtype, 128, lengths=(4,))
    segments = [(0, 0, 4)]
    reference = _dense(reqs, segments, 128, dtype, page=4).launch()
    wide = _dense(reqs, segments, 128, dtype, page=4, page_pitch=pitch)
    assert any(wide.g.get_plan_name_at_index(plan).startswith(BI + "[") for plan in wide.plans)
    for plan in wide.plans:
        _assert_rows_equal(reference, wide.launch(plan), f"4 GiB page pitch, plan {wide.g.get_plan_name_at_index(plan)}")


def _check_small_pages_window(d, page):
    """Pools of 1, 2 and 4 keys per page (SM100 / SM103: the swap-AB placement's gather stage, and for the verify-width step
    at D128 the single-Q body's warp gather, at D256 the lookahead pair's TMA boxes of one page, for verify-width steps and
    chunked prefill; SM90: the producer warpgroup's cp.async gather, or one TMA box
    per page where it does not gather) under a left band bound: the pages wholly
    before each segment's window hold NaN, and every offered plan stores the bytes the dense K/V rows store. A masked
    key gets P = +0, but 0 * NaN read from such a page would still reach O."""
    if _SM not in (90, 100, 103, 107):
        pytest.skip("small pages are served on SM90, SM100 / SM103 and SM107")
    if d == 512 and _SM != 90:
        pytest.skip("D512 is in the SM90 class only")
    dtype, window = torch.bfloat16, 200
    reqs = _problem(dtype, d, lengths=_lengths_for(d))
    n = reqs[0][0].shape[0]
    steps = {
        "decode": [(0, p, p + 1) for p in (511, 512, n - 1)] + [(1, 516, 517)],
        "multi-token decode": [(0, n - 4, n), (1, 513, 517)],
        # 16 and 12 unpacked rows: the swap-AB placement's 16-column tile.
        "16-row multi-token decode": [(0, n - 16, n), (1, 505, 517)],
    }
    if d == 128 or (d == 256 and _SM in (100, 103)):
        steps["verify width"] = [(0, n - 64, n), (1, 453, 517)]
    if d == 256 and _SM in (100, 103):
        steps["chunked prefill"] = [(0, n - 400, n), (1, 317, 517)]
    for phase, segments in steps.items():
        reference = _dense(reqs, segments, d, dtype, window=window).launch()
        small = _dense(reqs, segments, d, dtype, window=window, page=page, nan_before_window=True)
        assert small.plans, f"{phase}: no plan at page {page}"
        for plan in small.plans:
            _assert_rows_equal(reference, small.launch(plan), f"{phase}, page {page}, plan {small.g.get_plan_name_at_index(plan)}")


@pytest.mark.L0
def test_small_pages_skip_pages_before_the_window():
    _check_small_pages_window(128, 1)


@pytest.mark.L1
@pytest.mark.parametrize("d, page", [(128, 2), (128, 4), (256, 1), (256, 2), (256, 4), (512, 1)])
def test_small_pages_skip_pages_before_the_window_sweep(d, page):
    _check_small_pages_window(d, page)


@pytest.mark.L0
@pytest.mark.parametrize(
    "d, page, kv_dtype",
    [(64, 16, None), (64, 1, None), (128, 16, None), (128, 1, None), (256, 16, None), (256, 1, None), (256, 16, torch.float8_e4m3fn)],
    ids=["64-16", "64-1", "128-16", "128-1", "256-16", "256-1", "256-16-e4m3_kv"],
)
def test_swap_ab_sixteen_live_rows(d, page, kv_dtype):
    """Units of 9 to 16 live query rows (multi-token decode unpacked, and packed GQA groups) run the swap-AB placement's
    16-column tile and store the bytes every other plan stores for the same rows at page 16, also under CUDA graph replay.
    FP8 K/V at D256 runs the same tile behind its converter warps."""
    if _SM not in (100, 103, 107):
        pytest.skip("the swap-AB decode placement is SM100 / SM103 / SM107")
    if kv_dtype is not None and _SM == 107:
        pytest.skip("FP8 K/V at D256 runs the lookahead placement on SM107")
    dtype = torch.bfloat16
    reqs = _problem(dtype, d, lengths=_lengths_for(d), kv_dtype=kv_dtype)
    n = reqs[0][0].shape[0]
    steps = {
        # S_q 16 / 12 / 9 / 1: unpacked units of up to 16 rows.
        "unpacked": [(0, n - 16, n), (1, 505, 517), (2, 55, 64), (3, 0, 1)],
        # S_q 4 x G 4 = 16 packed rows; S_q 3 x G 4 = 12.
        "packed": [(0, n - 4, n), (1, 514, 517), (2, 61, 64)],
    }
    for phase, segments in steps.items():
        base = _dense(reqs, segments, d, dtype, page=16)
        reference = base.launch()
        runs = [base] if page == 16 else [base, _dense(reqs, segments, d, dtype, page=page)]
        swap_seen = False
        for run in runs:
            assert run.plans, f"{phase}: no plan at page {page}"
            for plan in run.plans:
                name = run.g.get_plan_name_at_index(plan)
                swap_seen |= name.startswith(SWAP)
                _assert_rows_equal(reference, run.launch(plan), f"{phase}, page {page}, plan {name}")
        assert swap_seen, f"{phase}: the swap-AB placement is not offered at page {page}"
        run = runs[-1]
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            run.launch()
            cuda_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cuda_graph, stream=stream):
                run.g.execute(run.vp, run.ws)
        run.out["o"].fill_(float("nan"))
        cuda_graph.replay()
        torch.cuda.synchronize()
        _assert_rows_equal(reference, run.rows(), f"{phase}, page {page}, CUDA graph replay")


@pytest.mark.L0
@pytest.mark.parametrize("page", [16, 1])
def test_swap_ab_subnormal_row_max_keeps_the_bits(page):
    """A raw score maximum below the fp32 normal range (2^-128 here) is flushed to zero by every plan, so the packed
    16-column swap-AB tile (S_q 4 x G 4) stores the Stats bytes of the unpacked and dense plans."""
    if _SM not in (100, 103, 107):
        pytest.skip("the swap-AB decode placement is SM100 / SM103 / SM107")
    d, n = 128, 4
    q = torch.zeros(n, H_Q, d, device="cuda")
    k = torch.zeros(n, H_KV, d, device="cuda")
    q[..., 0] = k[..., 0] = 2.0**-64
    v = torch.randn(n, H_KV, d, device="cuda", generator=torch.Generator(device="cuda").manual_seed(7))
    reqs = [(q.bfloat16(), k.bfloat16(), v.bfloat16())]
    segments = [(0, 0, n)]
    reference = _dense(reqs, segments, d, torch.bfloat16).launch()
    run = _dense(reqs, segments, d, torch.bfloat16, page=page)
    names = [run.g.get_plan_name_at_index(plan) for plan in run.plans]
    assert any(name.startswith(SWAP) and "PACK_GQA=1" in name for name in names), names
    for plan, name in zip(run.plans, names):
        _assert_rows_equal(reference, run.launch(plan), f"page {page}, plan {name}")


@pytest.mark.L0
@pytest.mark.parametrize("window", [93, None], ids=["window", "no-window"])
def test_swap_ab_odd_group_offers_only_buildable_plans(window, monkeypatch):
    """GQA 6/2 (a group of 3, no factor in common with the 128-row tile), D128, S_q 3 at page 1: every offered plan builds
    and stores the dense rows' bytes. A windowed launch below one wave compiles the D128 envelope's divisor PackGQA form,
    which cannot pack this group, so the class must not offer a packed swap-AB plan there."""
    if _SM not in (100, 103, 107):
        pytest.skip("the swap-AB decode placement is SM100 / SM103 / SM107")
    monkeypatch.setitem(globals(), "H_Q", 6)
    dtype, d = torch.bfloat16, 128
    reqs = _problem(dtype, d, lengths=(533,))
    segments = [(0, 530, 533)]
    reference = _dense(reqs, segments, d, dtype, window=window).launch()
    run = _dense(reqs, segments, d, dtype, window=window, page=1)
    assert any(run.g.get_plan_name_at_index(plan).startswith(SWAP) for plan in run.plans)
    for plan in run.plans:
        _assert_rows_equal(reference, run.launch(plan), f"plan {run.g.get_plan_name_at_index(plan)}")


@pytest.mark.L0
@pytest.mark.skipif(_SM not in (100, 103, 107), reason="the D256 lookahead placement of the SM100 / SM103 / SM107 class")
def test_d256_partial_pack_gqa_builds_and_keeps_the_bits(monkeypatch):
    """GQA 24/2 (a group of 12, which does not divide the 128-row tile), D256 dense prefill: the lookahead placement packs
    a partial group of 4, and every offered plan, packed or not, builds and stores the same rows."""
    monkeypatch.setitem(globals(), "H_Q", 24)
    dtype, d = torch.bfloat16, 256
    reqs = _problem(dtype, d, lengths=(300, 128))
    run = _dense(reqs, _full(reqs), d, dtype)
    names = [run.g.get_plan_name_at_index(plan) for plan in run.plans]
    assert any("PACK_GQA=1" in name for name in names), names
    reference = run.launch(run.plans[0])
    for plan, name in zip(run.plans, names):
        _assert_rows_equal(reference, run.launch(plan), f"plan {name}")


@pytest.mark.L0
def test_decode_pack_form_follows_sm_count_not_bits(monkeypatch):
    """GQA 12/2: a group of 6 does not divide the 128-row tile. A windowed D128 two-row decode below one wave (B x H_KV < SM
    count) compiles its divisor PackGQA form, at or above one wave the whole-group form. Which form runs follows the SM
    count the adapter reads; both store the THD rows' bytes under every plan."""
    if _SM not in (100, 103):
        pytest.skip("the divisor PackGQA decode form is SM100 / SM103")
    from cudnn.sdpa import graph_analyzer
    from cudnn.sdpa.fwd import api_dsl

    monkeypatch.setitem(globals(), "H_Q", 12)
    dtype, d, window = torch.bfloat16, 128, 93
    reqs = _problem(dtype, d)
    reference = _thd(reqs, _full(reqs), d, dtype, window=window).launch()
    original = api_dsl.decode_tile_packs_whole
    whole = {}
    for sm_count in (1, 1000):
        for module in (graph_analyzer, api_dsl):
            monkeypatch.setattr(module, "_device_sm_count", lambda *_, n=sm_count: n)
        seen = whole.setdefault(sm_count, set())
        monkeypatch.setattr(api_dsl, "decode_tile_packs_whole", lambda *a, seen=seen: seen.add(original(*a)) or original(*a))
        run = _dense(reqs, [(r, p - 1, e) for r, p, e in _paged_decode(reqs) if p > 0], d, dtype, window=window, page=64)
        for plan in run.plans:
            _assert_rows_equal(reference, run.launch(plan), f"SM count {sm_count}, plan {run.g.get_plan_name_at_index(plan)}")
    # Five two-row decodes over two KV heads: one wave of 12 CTAs or more packs whole, a wider part the divisor form.
    assert whole == {1: {True}, 1000: {False}}, whole


@pytest.mark.L0
@pytest.mark.parametrize("d", [128, 256])
def test_sm_count_launch_arguments_keep_the_kernel_and_the_bits(d, monkeypatch):
    """The merged-O slot count (D128 2-Q, D256 lookahead) and the persistent CTA count (swap-AB split) follow the SM count
    as launch arguments: another count loads no new template and every plan stores the same rows."""
    if _SM not in (100, 103):
        pytest.skip("the SM100 / SM103 slotted and persistent placements")
    from cudnn.frost import template_loader
    from cudnn.sdpa.fwd.kernels.sm100.d128_f16_multi_q import batch_invariant as multi_q
    from cudnn.sdpa.fwd.kernels.sm100.d256_f16_lookahead import batch_invariant as lookahead
    from cudnn.sdpa.fwd.kernels.sm100.d256_f16_swap_ab import batch_invariant as swap_ab

    dtype = torch.bfloat16
    reqs = _problem(dtype, d, lengths=_lengths_for(d))
    mtp = [(0, 1020, 1025), (1, 513, 517), (2, 60, 64)]

    def runs():
        return {
            "decode over paged K/V": _dense(reqs, _paged_decode(reqs), d, dtype, page=64),
            "multi-token decode over paged K/V": _dense(reqs, mtp, d, dtype, page=8),
            "dense prefill over paged K/V": _dense(reqs, _full(reqs), d, dtype, page=16),
        }

    persistent = set()

    def launch_all():
        rows = {}
        for label, run in runs().items():
            for p in run.plans:
                name = run.g.get_plan_name_at_index(p)
                if name.startswith(SWAP) and run.g.get_engine_and_knobs_at_index(p)[1].get(cudnn.knob_type.KV_CHUNK_SPLIT, 0) == 2:
                    persistent.add(label)
                rows[label, name] = run.launch(p)
        return rows

    reference = launch_all()
    loaded = len(template_loader._MODULES)
    slots = []
    for module in (multi_q, lookahead):

        def wider(*args, om_slots=0, _geometry=module.Geometry, **kw):
            slots.append(om_slots)
            return _geometry(*args, om_slots=2 * om_slots, **kw)

        monkeypatch.setattr(module, "Geometry", wider)
    monkeypatch.setattr(swap_ab, "PERSIST_CTAS_PER_SM", swap_ab.PERSIST_CTAS_PER_SM + 1)
    rerun = launch_all()
    assert any(slots), "no slotted placement was lowered"
    assert d != 256 or persistent, "no persistent swap-AB plan was lowered"
    assert rerun.keys() == reference.keys()
    for key, rows in rerun.items():
        _assert_rows_equal(reference[key], rows, f"{key[0]}, plan {key[1]}")
    assert len(template_loader._MODULES) == loaded


@pytest.mark.L0
@pytest.mark.skipif(_SM != 90, reason="the SM90 three-WG producer's cp.async page gather")
@pytest.mark.parametrize("d", [128, 256])
def test_sm90_page_gather_under_warm_stress(d):
    """SM90, page 1: the four producer warps gather K/V rows with cp.async into a ring each CTA refills many times (D256:
    four keys per pass, the swizzle term per copy). Warm launches and launches behind a shared-memory poison store the
    page-16 bytes."""
    import warm_stress

    dtype = torch.bfloat16
    reqs = _problem(dtype, d)
    segments = [(0, 1096, 1100), (1, 513, 517), (2, 60, 64), (0, 4, 8)] * 50  # four tokens each, no padded rows; ~3 CTAs per SM
    reference = _dense(reqs, segments, d, dtype, page=16)
    reference.g.select_plan(0)
    reference.g.build_plans()
    reference.ws = torch.empty(max(reference.g.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    run = _dense(reqs, segments, d, dtype, page=1)
    run.g.select_plan(0)
    run.g.build_plans()
    run.ws = torch.empty(max(run.g.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    reference.g.execute(reference.vp, reference.ws)
    torch.cuda.synchronize()
    # One CTA per (segment, KV head) walks its keys 64 at a time; every step refills a K slot and a V slot.
    case = warm_stress.StressCase(
        name=f"BI SM90 cp.async page gather (D{d} multi-token decode, page 1)",
        launch=lambda: run.g.execute(run.vp, run.ws),
        outputs={"o": run.out["o"], "stats": run.out["stats"]},
        thread_blocks=len(segments) * H_KV,
        refills_per_launch=H_KV * sum(-(-kv // 64) for _, _, kv in segments),
        reference={"o": reference.out["o"].clone(), "stats": reference.out["stats"].clone()},
    )
    warm_stress.assert_warm_stress(case)


@pytest.mark.L0
@pytest.mark.parametrize("page", [64, None], ids=["paged", "dense"])
def test_d64_quadrant_placement_stores_the_single_q_rows(page):
    """The quadrant placement stores the single-Q placement's rows bit for bit -- one- and four-token steps, fused and
    split, packed or not -- and a packed unit past 32 live rows is not offered it, nor led by its unpacked form."""
    if _SM not in (100, 103, 107):
        pytest.skip("the quadrant placement is the SM100 / SM103 class's")
    dtype, d = torch.bfloat16, 64
    reqs = _problem(dtype, d)
    n = reqs[0][0].shape[0]
    run = _dense(reqs, [(0, n - 4, n), (1, 513, 517), (2, 60, 64), (3, 0, 1), (0, 511, 512)], d, dtype, page=page)
    names = {plan: run.g.get_plan_name_at_index(plan) for plan in run.plans}
    single = [plan for plan, name in names.items() if name.startswith(BI + "[")]
    assert single and any(name.startswith(QUAD) for name in names.values()), names
    reference = run.launch(single[0])
    for plan, name in names.items():
        _assert_rows_equal(reference, run.launch(plan), f"plan {name}")
    # The lead on both sides of 32 packed rows. Eight tokens of a four-head group fill the quadrants and lead packed. Nine
    # tokens (36 rows) are not offered a packed quadrant plan, and the unpacked one must not lead the packed single-Q plan.
    full = _dense(reqs, [(0, n - 8, n), (1, 509, 517)], d, dtype, page=page)
    lead = full.g.get_plan_name_at_index(full.plans[0])
    assert lead.startswith(QUAD) and "PACK_GQA=1" in lead, lead
    wide = _dense(reqs, [(0, n - 9, n), (1, 508, 517)], d, dtype, page=page)
    for plan in wide.plans:
        name = wide.g.get_plan_name_at_index(plan)
        assert not (name.startswith(QUAD) and "PACK_GQA=1" in name), name
    lead = wide.g.get_plan_name_at_index(wide.plans[0])
    assert not lead.startswith(QUAD) and "PACK_GQA=1" in lead, lead


def _check_multi_q_rows(runs):
    """Each run leads with the single-Q placement (the decode-optimized class) and offers the 2-Q placement at both CTA
    pairings (THD queries over unpaged K/V: the pair only); every 2-Q plan stores the rows of the single-Q plan of the same
    run. ``runs``: label -> (run, unpaged THD)."""
    for label, (run, unpaged_thd) in runs.items():
        names = {plan: run.g.get_plan_name_at_index(plan) for plan in run.plans}
        assert names[run.plans[0]].startswith(BI + "["), (label, names)
        single = [plan for plan, name in names.items() if name.startswith(BI + "[")]
        multi = [plan for plan, name in names.items() if name.startswith(MULTI_Q)]
        cgas = {run.g.get_engine_and_knobs_at_index(plan)[1].get(cudnn.knob_type.TILE_CGA_M, 0) for plan in multi}
        assert single and cgas == ({2} if unpaged_thd else {1, 2}), (label, names, cgas)
        reference = run.launch(single[0])
        for plan in multi:
            _assert_rows_equal(reference, run.launch(plan), f"{label}, {names[plan]}")


@pytest.mark.L0
@pytest.mark.skipif(_SM not in (100, 103), reason="the SM100 / SM103 2-Q placement")
@pytest.mark.parametrize("causal", [True, False], ids=["causal", "bidir"])
def test_d128_multi_q_placement_stores_the_single_q_rows(causal):
    """In the decode-optimized class the 2-Q placement is offered for D128 prefill after the single-Q plans and stores the
    single-Q placement's rows bit for bit, at either CTA pairing: dense Q over 16-key pages and THD Q over ragged K/V."""
    dtype, d = torch.bfloat16, 128
    reqs = _problem(dtype, d)
    _check_multi_q_rows(
        {
            "dense Q over paged K/V": (_dense(reqs, _full(reqs), d, dtype, page=16, causal=causal), False),
            "THD Q over ragged K/V": (_thd(reqs, _full(reqs), d, dtype, causal=causal), True),
        }
    )


# The prefill-optimized class (sdpa(batch_invariant="prefill_optimized")): one fold over every key tile of a row, served
# by the SM100 / SM103 2-Q (D128 prefill) and single-Q placements.
PREFILL = "prefill_optimized"
PREFILL_SM = (100, 103)


@pytest.mark.L0
@pytest.mark.skipif(_SM not in PREFILL_SM, reason="the prefill-optimized class runs on SM100 / SM103")
@pytest.mark.parametrize("dtype,d", [(torch.bfloat16, 128), (torch.float16, 128), (torch.bfloat16, 64)], ids=["bf16-d128", "fp16-d128", "bf16-d64"])
def test_prefill_class_phases_agree(dtype, d):
    """Every layout and phase (prefill, chunked prefill, decode, multi-token decode; dense, THD, paged) stores the same rows
    in the prefill-optimized class, within tolerance of FP64."""
    _check_phases(dtype, d, bi_class=PREFILL)


@pytest.mark.L0
@pytest.mark.skipif(_SM not in PREFILL_SM, reason="the prefill-optimized class runs on SM100 / SM103")
@pytest.mark.parametrize("d", [128, 64])
@pytest.mark.parametrize("causal", [True, False], ids=["causal", "bidir"])
def test_prefill_class_plans_batches_and_replay(causal, d):
    """The 2-Q placement leads; every plan (2-Q at either CTA pairing, single-Q) stores the same bits; permuted, sub-batched
    and duplicated batches, a CUDA graph replay and concurrent work keep them; FP64 agrees; no plan splits the KV."""
    dtype = torch.bfloat16
    reqs = _problem(dtype, d)
    kw = dict(causal=causal, bi_class=PREFILL)
    for label, run in {
        "THD over ragged K/V": _thd(reqs, _full(reqs), d, dtype, **kw),
        "dense over 16-key pages": _dense(reqs, _full(reqs), d, dtype, page=16, **kw),
    }.items():
        names = [run.g.get_plan_name_at_index(p) for p in run.plans]
        assert names[0].startswith(MULTI_Q) and any(n.startswith(BI + "[") for n in names), (label, names)
        assert all(run.g.get_engine_and_knobs_at_index(p)[1].get(cudnn.knob_type.SPLIT_KV, 1) == 1 for p in run.plans), (label, names)
        reference = run.launch()
        exact = _reference(reqs, d, causal=causal)
        worst_o = _worst((o.double() - exact[key][0]).abs().max().item() for key, (o, _) in reference.items())
        worst_lse = _worst((st.double() - exact[key][1]).abs().max().item() for key, (_, st) in reference.items())
        assert worst_o < 2e-2 and worst_lse < 1e-4, (label, worst_o, worst_lse)
        for plan in run.plans:
            _assert_rows_equal(reference, run.launch(plan), f"{label}, plan {names[plan]}")
    run.g.select_plan(0)
    run.g.build_plans()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        run.launch()
        cuda_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cuda_graph, stream=stream):
            run.g.execute(run.vp, run.ws)
    run.out["o"].fill_(float("nan"))
    busy = torch.randn(4096, 4096, device="cuda")
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        for _ in range(4):
            busy = busy @ busy.T / 64
    cuda_graph.replay()
    torch.cuda.synchronize()
    _assert_rows_equal(reference, run.rows(), "CUDA graph replay beside concurrent work")
    for order in ([3, 0, 2, 1], [1], [0, 0, 2], [2, 1, 1, 3, 0]):
        segments = [(r, 0, reqs[r][0].shape[0]) for r in order]
        _assert_rows_equal(reference, _thd(reqs, segments, d, dtype, **kw).launch(), f"batch order {order}")


@pytest.mark.L0
@pytest.mark.skipif(_SM not in PREFILL_SM, reason="the prefill-optimized class runs on SM100 / SM103")
def test_prefill_class_differs_from_decode_class_past_one_chunk():
    """The two classes fold a row of at most 512 keys the same way, so those rows agree; a longer row folds its chunks
    separately in the decode-optimized class, and some such row's bits differ."""
    dtype, d = torch.bfloat16, 128
    reqs = _problem(dtype, d)
    prefill = _thd(reqs, _full(reqs), d, dtype, bi_class=PREFILL).launch()
    decode = _thd(reqs, _full(reqs), d, dtype, bi_class="decode_optimized").launch()
    note_only = _thd(reqs, _full(reqs), d, dtype).launch()
    _assert_rows_equal(decode, note_only, "the note alone selects the decode-optimized class")
    short = _Rows()
    short.update({key: row for key, row in prefill.items() if key[1] < 512})
    _assert_rows_equal(decode, short, "rows within one 512-key chunk")
    assert any(not torch.equal(_bits(prefill[key][0]), _bits(decode[key][0])) for key in prefill if key[1] >= 512)


@pytest.mark.L0
@pytest.mark.skipif(_SM not in PREFILL_SM, reason="the prefill-optimized class runs on SM100 / SM103")
def test_prefill_class_declines_what_it_does_not_serve():
    """A KV split, a head dim outside the class's bodies, a key_mask and an unknown class are refused, never served by another class."""
    dtype = torch.bfloat16
    reqs = _problem(dtype, 128)
    run = _dense(reqs, _full(reqs), 128, dtype, bi_class=PREFILL)
    engine, knobs = run.g.get_engine_and_knobs_at_index(run.plans[-1])
    with pytest.raises((cudnn.cudnnGraphNotSupportedError, ValueError, NotImplementedError, RuntimeError), match="(?i)split"):
        run.g.create_execution_plan(engine, {**knobs, cudnn.knob_type.SPLIT_KV: 3})
        run.g.select_plan(run.g.get_execution_plan_count() - 1)
        run.g.check_support()
        run.g.build_plans()
    with pytest.raises(cudnn.cudnnGraphNotSupportedError):
        _dense(_problem(dtype, 256, lengths=(600, 3)), [(0, 0, 600), (1, 0, 3)], 256, dtype, bi_class=PREFILL)
    with pytest.raises(Exception, match="batch_invariant"):
        _dense(reqs, _full(reqs), 128, dtype, bi_class="training_optimized")
    with pytest.raises(cudnn.cudnnGraphNotSupportedError):
        _dense(reqs, _full(reqs), 128, dtype, key_mask=_causal_key_mask, bi_class=PREFILL)
    # The decode class keeps D64 off the 2-Q body (its merged-O slot is laid out for D128).
    reqs64 = _problem(dtype, 64)
    run = _dense(reqs64, _full(reqs64), 64, dtype)
    assert not any(run.g.get_plan_name_at_index(p).startswith(MULTI_Q) for p in run.plans)


@pytest.mark.L1
@pytest.mark.skipif(_SM not in (100, 103), reason="the SM100 / SM103 2-Q placement")
@pytest.mark.parametrize("causal", [True, False], ids=["causal", "bidir"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_d128_multi_q_placement_sweep(dtype, causal):
    """The 2-Q placement over the remaining layouts, a sink and chunked prefill."""
    d = 128
    reqs = _problem(dtype, d)
    n = reqs[0][0].shape[0]
    chunked = [(0, 0, 300), (0, 300, 700), (0, 700, n), (1, 0, 517)]
    sink = torch.linspace(-2.0, 2.0, H_Q, device="cuda")
    _check_multi_q_rows(
        {
            "dense Q over dense K/V": (_dense(reqs, _full(reqs), d, dtype, causal=causal), False),
            "dense Q over 64-key pages, with a sink": (_dense(reqs, _full(reqs), d, dtype, page=64, sink=sink, causal=causal), False),
            "THD Q over 16-key pages": (_thd(reqs, _full(reqs)[::-1], d, dtype, page=16, causal=causal), False),
            "chunked THD Q over 16-key pages, noncompact origins": (_thd(reqs, chunked[::-1], d, dtype, page=16, gaps=(3, 5, 7, 2, 4), causal=causal), False),
            "chunked THD Q over ragged K/V, noncompact origins": (_thd(reqs, chunked, d, dtype, gaps=(3, 5, 7, 2, 4), causal=causal), True),
        }
    )


@pytest.mark.L0
@pytest.mark.skipif(_SM not in (100, 103), reason="the SM100 / SM103 D256 fold")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_d256_multi_chunk_decode_golden(dtype):
    """Stored O and Stats bytes for D256 paged decode rows over many chunks. The phase tests compare plans with each
    other and with FP64, so a fold change that every plan adopts together passes them; this golden does not."""
    reqs = _problem(dtype, 256, lengths=_lengths_for(256))
    decode = [(0, 4499, 4500), (1, 2099, 2100), (2, 63, 64), (3, 0, 1)]
    rows = _dense(reqs, decode, 256, dtype, page=64).launch()
    keys = sorted(rows)
    inputs = {name: torch.cat([r[i] for r in reqs]) for i, name in enumerate("qkv")}
    outputs = {"o": torch.stack([rows[key][0] for key in keys]), "stats": torch.stack([rows[key][1] for key in keys])}
    assert_golden(f"sdpa-sm100-bi-d256-paged-decode-{str(dtype).split('.')[-1]}", inputs, outputs)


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
@pytest.mark.skipif(_SM not in (100, 103, 107), reason="the SM100 class's admission, on SM100 / SM103 and the Rubin row")
@pytest.mark.parametrize("case", ["d96", "runtime_scale_d256", "bias"])
def test_note_declines_what_the_class_does_not_serve(case):
    """The class serves exact head dims with a positive build-time scale and no bias: a D96 graph, a runtime
    (pass-by-value) attn_scale, whose sign is unknown at build, and an additive bias get no plan from the note."""
    d = {"d96": 96, "bias": 128}.get(case, 256)
    io = cudnn.data_type.BFLOAT16
    g = _graph(torch.bfloat16)
    q = g.tensor(dim=[2, H_Q, 256, d], stride=[256 * H_Q * d, d, H_Q * d, 1], data_type=io)
    k, v = (g.tensor(dim=[2, H_KV, 256, d], stride=[256 * H_KV * d, d, H_KV * d, 1], data_type=io) for _ in range(2))
    scale = d**-0.5
    if case == "runtime_scale_d256":
        scale = g.tensor(dim=[1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.FLOAT, is_pass_by_value=True)
    extra = {}
    if case == "bias":
        extra["bias"] = g.tensor(dim=[2, H_Q, 256, 256], stride=[H_Q * 256 * 256, 256 * 256, 256, 1], data_type=io)
    o, st = g.sdpa(q=q, k=k, v=v, generate_stats=True, attn_scale=scale, use_causal_mask=True, **extra)
    o.set_output(True).set_dim([2, H_Q, 256, d]).set_stride([256 * H_Q * d, d, H_Q * d, 1]).set_data_type(io)
    st.set_output(True).set_dim([2, H_Q, 256, 1]).set_stride([256 * H_Q, 256, 1, 1]).set_data_type(cudnn.data_type.FLOAT)
    g.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    g.validate()
    g.build_operation_graph()
    with pytest.raises(cudnn.cudnnGraphNotSupportedError):
        g.create_execution_plans([cudnn.heur_mode.A])
        g.check_support()


@pytest.mark.L0
@pytest.mark.skipif(_SM not in (100, 103, 107), reason="the SM100 class's split launch, also behind the SM107 class")
@pytest.mark.parametrize("batch", [1000, 1024])
@pytest.mark.parametrize("engine, d", [(BI, 128), (QUAD, 64)], ids=["single-q", "quad"])
def test_explicit_chunk_split_respects_the_launch_grid(batch, engine, d):
    """KV_CHUNK_SPLIT=1 alone (no SPLIT_KV) is checked at the chunk count it launches: a natural-order paged decode over
    65 chunks fits gridDim.z at batch 1000 (65,000 planes) and is declined at batch 1024 (66,560)."""
    from cudnn.engines.manifest import family_for

    page, pages = 64, 520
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
    engine = family_for(g).offered_ids(g)[engine]
    # A pinned record is admitted when its plan builds.
    g.create_execution_plan(engine, knobs)
    g.check_support()
    if batch * 65 <= 65535:
        g.build_plans()
        return
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="gridDim"):
        g.build_plans()


@pytest.mark.L0
@pytest.mark.skipif(_SM not in (100, 103, 107), reason="the swap-AB decode placement is SM100 / SM103 / SM107")
@pytest.mark.parametrize("d, kv", [(64, "half"), (128, "half"), (256, "half"), (256, "e4m3")])
@pytest.mark.parametrize("h_q, s_q", [(6, 2), (6, 1), (10, 1), (12, 1)], ids=["g3_s2", "g3_s1", "g5_s1", "g6_s1"])
def test_every_advertised_decode_plan_builds(d, kv, h_q, s_q):
    """Every plan the note advertises for a dense-Q paged decode step builds, whatever the GQA group: a group the
    placement's 16-row tile cannot pack is offered unpacked only. FP8 K/V at D256 too (the swap-AB converter forms). On
    SM107 the D256 lookahead packs only even groups, so it offers an odd group's decode step unpacked plans only."""
    if d != 128 and d not in EXTRA_DIMS + DECODE_PLAN_DIMS:
        pytest.skip(f"head dim {d} is outside this arch's class")
    if kv != "half" and d not in FP8_KV_DIMS:
        pytest.skip(f"the class takes FP8 K/V at D{d} on SM100 / SM103 only")
    kv_type = cudnn.data_type.HALF if kv == "half" else cudnn.data_type.FP8_E4M3
    batch, page, pages = 2, 64, 16
    g = _graph(torch.float16)
    q = g.tensor(dim=[batch, h_q, s_q, d], stride=[h_q * s_q * d, s_q * d, d, 1], data_type=cudnn.data_type.HALF)
    k, v = (g.tensor(dim=[batch * pages, H_KV, page, d], stride=[H_KV * page * d, page * d, d, 1], data_type=kv_type) for _ in range(2))
    tables = [g.tensor(dim=[batch, 1, pages, 1], stride=[pages, pages, 1, 1], data_type=cudnn.data_type.INT32) for _ in range(2)]
    ql, kl = (g.tensor(dim=[batch, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.INT32) for _ in range(2))
    paging = dict(paged_attention_k_table=tables[0], paged_attention_v_table=tables[1], paged_attention_max_seq_len_kv=pages * page)
    o, st = _sdpa(g, q, k, v, ql, kl, d, **paging)
    o.set_output(True).set_dim([batch, h_q, s_q, d]).set_stride([h_q * s_q * d, s_q * d, d, 1])
    st.set_output(True).set_dim([batch, h_q, s_q, 1]).set_stride([h_q * s_q, s_q, 1, 1]).set_data_type(cudnn.data_type.FLOAT)
    names = [g.get_plan_name_at_index(plan) for plan in _plans(g)]
    assert names
    if _SM == 107 and d == 256 and (h_q // H_KV) % 2:
        lookahead = [name for name in names if name.startswith(f"{BI}_lookahead")]
        assert lookahead, names
        assert not any("PACK_GQA=1" in name for name in lookahead), lookahead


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
        pytest.skip("the class takes FP8 K/V on SM90 / SM100 / SM103 / SM107")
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
    if HAS_SPLIT:
        assert {"paged decode"} | THD_SPLIT_LABELS <= split_labels, split_labels
    else:
        assert not split_labels, split_labels


@pytest.mark.L1
@pytest.mark.skipif(_SM not in (100, 103, 107), reason="the SM100 class's ascending fixup, also behind the SM107 class")
@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("chunks", [32, 33])
def test_split_fixup_across_fold_segments(d, chunks):
    """The ordered fixup folds 32-chunk segments: a one-request decode over one and over two segments (32 and 33 chunks)
    stores the fused plan's bytes under every split plan."""
    dtype = torch.bfloat16
    reqs = _problem(dtype, d, lengths=(chunks * 512,))
    run = _dense(reqs, [(0, chunks * 512 - 1, chunks * 512)], d, dtype, page=64)
    # A persistent-walk plan runs the same fixup, so only an unsplit plan is an independent reference.
    split = [p for p in run.plans if run.g.get_engine_and_knobs_at_index(p)[1].get(cudnn.knob_type.KV_CHUNK_SPLIT, 0) > 0]
    fused = [p for p in run.plans if p not in split]
    assert split and fused, run.plans
    reference = run.launch(fused[0])
    for plan in split:
        _assert_rows_equal(reference, run.launch(plan), f"plan {run.g.get_plan_name_at_index(plan)}")


@pytest.mark.L0
@pytest.mark.skipif(_SM not in (100, 107), reason="the swap-AB cluster fold is verified on SM100 and SM107")
@pytest.mark.parametrize("d", [64, 128, 256])
@pytest.mark.parametrize("sink_value", [None, 2.0], ids=["no_sink", "sink"])
def test_cluster_fold_matches_the_fixup_split(d, sink_value):
    """The swap-AB split that folds its chunks inside one cluster launch (CLUSTER_K_REDUCE) stores the bytes of the fused
    plan and of the two-launch split, for decode and multi-token rows, short and empty KV, with and without a sink; the
    padded query slots of the shorter steps hold O = +0 and Stats = -inf."""
    dtype = torch.bfloat16
    reqs = _problem(dtype, d, lengths=(4 * 512, 3 * 512 + 7, 600, 5))
    sink = None if sink_value is None else torch.linspace(-sink_value, sink_value, H_Q, device="cuda")
    for label, segments in (
        ("decode", [(0, 2047, 2048), (1, 1542, 1543), (2, 599, 600), (3, 4, 5)]),
        ("multi-token", [(0, 2044, 2048), (1, 1541, 1543), (2, 599, 600)]),
    ):
        run = _dense(reqs, segments, d, dtype, sink=sink, page=64)
        knobs = {p: run.g.get_engine_and_knobs_at_index(p)[1] for p in run.plans}
        fold = [p for p, k in knobs.items() if k.get(cudnn.knob_type.CLUSTER_K_REDUCE, 0) == 1]
        fixup = [p for p, k in knobs.items() if k.get(cudnn.knob_type.KV_CHUNK_SPLIT, 0) == 1 and p not in fold]
        fused = [p for p in run.plans if p not in fold and p not in fixup]
        assert fold and fixup and fused, (label, [run.g.get_plan_name_at_index(p) for p in run.plans])
        reference = run.launch(fused[0])
        live = [kv_len - q_lo for _, q_lo, kv_len in segments]
        for plan in fold + fixup:
            name = run.g.get_plan_name_at_index(plan)
            _assert_rows_equal(reference, run.launch(plan), f"{label}, plan {name}")
            for i, n in enumerate(live):
                for j in range(n, max(live)):
                    o, st = run.out["row"](i, j)
                    assert not torch.any(o.contiguous().view(torch.int16)), (label, name, i, j)
                    assert bool(torch.all(st == float("-inf"))), (label, name, i, j)


@pytest.mark.L0
@pytest.mark.skipif(_SM not in (100, 103), reason="the D256 swap-AB placement takes FP8 K/V on SM100 / SM103")
def test_cluster_fold_leaves_fp8_kv_to_the_scaled_fixup():
    """FP8 K/V with descale_v keep the two-launch split, whose fixup applies descale_v: no offered plan folds in the
    cluster, a pinned fold is declined, and over unit V every plan stores O = descale_v."""
    d, dtype, descale_v = 256, torch.bfloat16, 2.5
    reqs = [(q, k, torch.ones(v.shape, device="cuda").to(v.dtype)) for q, k, v in _problem(dtype, d, lengths=(1024, 1024), kv_dtype=torch.float8_e4m3fn)]
    run = _dense(reqs, [(0, 1023, 1024), (1, 1023, 1024)], d, dtype, page=64, descale=(1.0, descale_v))
    knobs = {p: run.g.get_engine_and_knobs_at_index(p) for p in run.plans}
    split = [p for p, (_, k) in knobs.items() if k.get(cudnn.knob_type.KV_CHUNK_SPLIT, 0) == 1]
    assert split, [run.g.get_plan_name_at_index(p) for p in run.plans]
    assert not any(k.get(cudnn.knob_type.CLUSTER_K_REDUCE, 0) for _, k in knobs.values())
    for plan in run.plans:
        for key, (o, _) in run.launch(plan).items():
            assert torch.all(o.float() == descale_v), (run.g.get_plan_name_at_index(plan), key)
    engine, split_knobs = knobs[split[0]]
    with pytest.raises((cudnn.cudnnGraphNotSupportedError, ValueError, NotImplementedError, RuntimeError), match="CLUSTER_K_REDUCE"):
        run.g.create_execution_plan(engine, {**split_knobs, cudnn.knob_type.CLUSTER_K_REDUCE: 1})
        run.g.select_plan(run.g.get_execution_plan_count() - 1)
        run.g.check_support()
        run.g.build_plans()


@pytest.mark.L0
@pytest.mark.skipif(256 not in NVFP4_KV_DIMS, reason="the D256 lookahead pair's chunk split: SM100 / SM103")
@pytest.mark.parametrize("kv", ["bf16", "e4m3", "e4m3_token_head", "nvfp4"])
def test_d256_lookahead_split_matches_the_fused_rows(kv):
    """D256 decode and multi-token decode on the lookahead pair offer its chunk split (one absolute chunk per CTA pair,
    then the ordered fixup) for half, FP8 (per-tensor or per-key scales) and NVFP4 K / V, and its walk (consecutive chunks
    per CTA pair, each stored raw, chunks a row never reaches at the init state) exactly where the one-chunk split
    overfills a wave of pairs on this device or partition; every plan stores the dense prefill's rows."""
    from cudnn.sdpa import graph_analyzer as ga
    from cudnn.sdpa.fwd.kernels.sm100.d256_f16_lookahead import batch_invariant as lookahead

    d, dtype = 256, torch.bfloat16
    if kv == "nvfp4":
        reqs = _nvfp4_problem(d, lengths=LENGTHS_D256)

        def make(segments, **kw):
            return _nvfp4_dense(reqs, segments, d, **kw)

    else:
        if kv == "e4m3_token_head":
            reqs = _th_problem(d, lengths=LENGTHS_D256)
        else:
            reqs = _problem(dtype, d, lengths=LENGTHS_D256, kv_dtype=torch.float8_e4m3fn if kv == "e4m3" else None)

        def make(segments, **kw):
            return _dense(reqs, segments, d, dtype, **kw)

    n = reqs[0][0].shape[0]
    reference = make(_full(reqs)).launch()
    for label, segments in (
        ("decode", [(0, p, p + 1) for p in (511, 512, n - 1)] + [(1, 516, 517), (3, 0, 1)]),
        ("multi-token decode", [(0, n - 4, n), (1, 2096, 2100)]),
    ):
        run = make(segments, page=64)
        modes = {
            run.g.get_engine_and_knobs_at_index(p)[1].get(cudnn.knob_type.KV_CHUNK_SPLIT, 0)
            for p in run.plans
            if run.g.get_plan_name_at_index(p).startswith(LOOKAHEAD)
        }
        facts = run.g._facts_for(ga.analyze)
        walks = any(lookahead.walk_domain(facts, pack) for pack in (True, False))
        assert modes - {0} == ({1, 2} if walks else {1}), (label, facts.device_sm_count, [run.g.get_plan_name_at_index(p) for p in run.plans])
        for plan in run.plans:
            _assert_rows_equal(reference, run.launch(plan), f"{label}, plan {run.g.get_plan_name_at_index(plan)}")


@pytest.mark.L0
@pytest.mark.skipif(256 not in NVFP4_KV_DIMS, reason="the D256 lookahead pair's chunk split: SM100 / SM103")
@pytest.mark.parametrize("s_kv", [512, 513])
def test_d256_lookahead_chunk_split_needs_two_chunks(s_kv):
    """A pinned KV_CHUNK_SPLIT=1 on the lookahead pair builds over two or more absolute 512-key chunks; over one chunk the
    placement's admission declines it with its own reason (the template would otherwise refuse a split with no slots)."""
    from cudnn.engines.manifest import family_for

    d, bf16 = 256, cudnn.data_type.BFLOAT16
    g = _graph(torch.bfloat16)
    q = g.tensor(dim=[1, H_Q, 1, d], stride=[H_Q * d, d, H_Q * d, 1], data_type=bf16)
    k, v = (g.tensor(dim=[1, H_KV, s_kv, d], stride=[H_KV * s_kv * d, s_kv * d, d, 1], data_type=bf16) for _ in range(2))
    o, st = g.sdpa(q=q, k=k, v=v, generate_stats=True, attn_scale=d**-0.5)
    o.set_output(True).set_dim([1, H_Q, 1, d]).set_stride([H_Q * d, d, H_Q * d, 1])
    st.set_output(True).set_dim([1, H_Q, 1, 1]).set_stride([H_Q, 1, 1, 1]).set_data_type(cudnn.data_type.FLOAT)
    g.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    g.validate()
    g.build_operation_graph()
    g.create_execution_plan(family_for(g).offered_ids(g)[LOOKAHEAD], {cudnn.knob_type.KV_CHUNK_SPLIT: 1})
    g.check_support()
    if s_kv > 512:
        g.build_plans()
        return
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="KV_CHUNK_SPLIT needs at least two absolute 512-key chunks"):
        g.build_plans()


@pytest.mark.L0
def test_sm107_d256_lookahead_declines_a_kv_split():
    """The SM107 D256 placement shares the SM100 lookahead pair's admission but runs the fused fold only: a pinned
    KV_CHUNK_SPLIT (bare, without SPLIT_KV) or SPLIT_KV is declined, not dropped by the lowering. Declarations only, with
    the graph's facts retargeted to cc 10.7, so it runs on any device."""
    import dataclasses

    from cudnn.sdpa import graph_analyzer as ga
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS, SdpaFwdKnobs, mismatch
    from cudnn.sdpa.fwd.kernels.sm107.shared_d256_f16_lookahead import batch_invariant as sm107_lookahead

    d, s_kv, bf16 = 256, 513, cudnn.data_type.BFLOAT16
    g = _graph(torch.bfloat16)
    q = g.tensor(dim=[1, H_Q, 1, d], stride=[H_Q * d, d, H_Q * d, 1], data_type=bf16)
    k, v = (g.tensor(dim=[1, H_KV, s_kv, d], stride=[H_KV * s_kv * d, s_kv * d, d, 1], data_type=bf16) for _ in range(2))
    o, st = g.sdpa(q=q, k=k, v=v, generate_stats=True, attn_scale=d**-0.5)
    o.set_output(True).set_dim([1, H_Q, 1, d]).set_stride([H_Q * d, d, H_Q * d, 1])
    st.set_output(True).set_dim([1, H_Q, 1, 1]).set_stride([H_Q, 1, 1, 1]).set_data_type(cudnn.data_type.FLOAT)
    g.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    g.validate()
    g.build_operation_graph()
    facts = dataclasses.replace(g._facts_for(ga.analyze), device_cc=(10, 7))
    caps = next(sp for sp in ENGINE_SPECS if sp.name == sm107_lookahead.NAME).capabilities
    assert not sm107_lookahead.split_domain(facts)
    assert sm107_lookahead.mismatch(facts, SdpaFwdKnobs()) is None
    for knobs in (SdpaFwdKnobs(kv_chunk_split=1), SdpaFwdKnobs(kv_chunk_split=2), SdpaFwdKnobs(split_kv=2)):
        assert mismatch(caps, facts, knobs) is not None, knobs


@pytest.mark.L0
@pytest.mark.skipif(256 not in NVFP4_KV_DIMS, reason="the D256 lookahead pair's chunk split: SM100 / SM103")
@pytest.mark.parametrize(
    "kv, batch, s_kv, admitted",
    [
        # 64 chunks per row: the one-chunk split fits gridDim.z at batch 1023 (65472), not at 1024 (65536).
        ("bf16", 1023, 32768, {1}),
        ("bf16", 1024, 32768, set()),
        # 4096 chunks per row: the one-chunk split would put 65536 on gridDim.z; where the device walks (16 units on at
        # least 32 CTA pairs), the walk puts 16 x ceil(4096 / walk).
        ("nvfp4", 16, 1 << 21, {2}),
    ],
)
def test_d256_lookahead_split_admission_reads_its_launch_grid(kv, batch, s_kv, admitted):
    """Admission judges each KV_CHUNK_SPLIT mode on the lookahead pair by the gridDim.z its SCHED_POLICY=NATURAL launch
    puts there: batch x chunks for the one-chunk split, batch x ceil(chunks / walk) for the walk. A declined mode inside
    its domain names the grid, and the heuristics offer no declined mode. Declarations only: nothing is allocated or built."""
    from cudnn.sdpa import graph_analyzer as ga
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS, SdpaFwdKnobs, mismatch
    from cudnn.sdpa.fwd.kernels.sm100.d256_f16_lookahead import batch_invariant as lookahead

    d, h, bf16 = 256, 1, cudnn.data_type.BFLOAT16
    g, kw = _graph(torch.bfloat16), {}
    q = g.tensor(dim=[batch, h, 1, d], stride=[h * d, d, h * d, 1], data_type=bf16)
    kv_type = cudnn.data_type.FP4_E2M1 if kv == "nvfp4" else bf16
    k, v = (g.tensor(dim=[batch, h, s_kv, d], stride=[h * s_kv * d, s_kv * d, d, 1], data_type=kv_type) for _ in range(2))
    if kv == "nvfp4":
        sf = dict(dim=[batch, h, s_kv, d // 16], stride=[h * s_kv * d // 16, s_kv * d // 16, d // 16, 1], data_type=cudnn.data_type.FP8_E4M3)
        kw.update(_descales(g, {}, _DESCALE), block_descale_k=g.tensor(**sf), block_descale_v=g.tensor(**sf))
    o, st = g.sdpa(q=q, k=k, v=v, generate_stats=True, attn_scale=d**-0.5, **kw)
    o.set_output(True).set_dim([batch, h, 1, d]).set_stride([h * d, d, h * d, 1])
    st.set_output(True).set_dim([batch, h, 1, 1]).set_stride([h, 1, 1, 1]).set_data_type(cudnn.data_type.FLOAT)
    g.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    g.validate()
    g.build_operation_graph()
    facts = g._facts_for(ga.analyze)
    caps = next(sp for sp in ENGINE_SPECS if sp.name == LOOKAHEAD).capabilities
    if not lookahead.walk_domain(facts, False):
        admitted = admitted - {2}  # this device's wave of CTA pairs leaves the walk nothing to do
    why = {mode: mismatch(caps, facts, SdpaFwdKnobs(kv_chunk_split=mode)) for mode in (1, 2)}
    assert {mode for mode, reason in why.items() if reason is None} == admitted, why
    for mode in {1, 2} - admitted:
        if mode == 1 or lookahead.walk_domain(facts, False):
            assert "gridDim" in why[mode], why
    g.create_execution_plans([cudnn.heur_mode.A])
    offered = set()
    for p in range(len(g.plans)):
        if g.get_plan_name_at_index(p).startswith(LOOKAHEAD):
            offered.add(g.get_engine_and_knobs_at_index(p)[1].get(cudnn.knob_type.KV_CHUNK_SPLIT, 0))
    assert offered - {0} <= admitted, offered


@pytest.mark.L0
@pytest.mark.skipif(_SM not in (100, 103, 107), reason="the SM100 class's ascending fixup, also behind the SM107 class")
@pytest.mark.parametrize("chunks, overflow", [(65, 1), (97, 33)], ids=["first-buffer", "second-buffer"])
def test_split_fixup_never_folds_a_stale_overflowed_partial(chunks, overflow):
    """The ordered fixup's two register buffers alternate 32-chunk segments, so a last segment of one chunk (65 or 97
    chunks) reuses registers that still hold an earlier segment's partials. With Q = K = 0 and V = 2^126 in column 0 of
    chunk ``overflow``, that chunk's partial O overflows to +inf: every split plan stores the fused plan's bytes (+inf in
    column 0), not the NaN of inf * 0 from a stale slot past the last live one."""
    dtype, d = torch.bfloat16, 64
    n = chunks * 512
    q = torch.zeros(n, H_Q, d, dtype=dtype, device="cuda")
    k = torch.zeros(n, H_KV, d, dtype=dtype, device="cuda")
    v = torch.zeros(n, H_KV, d, dtype=dtype, device="cuda")
    v[overflow * 512 : (overflow + 1) * 512, :, 0] = 2.0**126
    run = _dense([(q, k, v)], [(0, n - 1, n)], d, dtype, page=64)
    split = [p for p in run.plans if run.g.get_engine_and_knobs_at_index(p)[1].get(cudnn.knob_type.KV_CHUNK_SPLIT, 0) > 0]
    fused = [p for p in run.plans if p not in split]
    assert split and fused, run.plans
    reference = run.launch(fused[0])
    assert torch.isinf(reference[(0, n - 1)][0].float()[..., 0]).all(), "the fused plan's column 0 overflows to +inf"
    for plan in split:
        _assert_rows_equal(reference, run.launch(plan), f"plan {run.g.get_plan_name_at_index(plan)}")


@pytest.mark.L0
@pytest.mark.skipif(_SM != 90, reason="the whole-group pack belongs to the SM90 three-WG body")
@pytest.mark.parametrize("h_q", [10, 12], ids=["g5", "g6"])
def test_whole_group_pack_matches_the_fused_rows(h_q, monkeypatch):
    """A GQA group that does not divide the 64-row tile packs whole on the multi-token decode band (dead tail rows in
    each tile). Every plan the note offers, packed or not, split or fused, stores the THD fused rows, which stay within
    tolerance of FP64."""
    monkeypatch.setitem(globals(), "H_Q", h_q)
    dtype, d = torch.bfloat16, 128
    reqs = _problem(dtype, d)
    sink = torch.linspace(-2.0, 2.0, h_q, device="cuda")
    reference = _thd(reqs, _full(reqs), d, dtype, sink=sink).launch()
    exact = _reference(reqs, d, sink)
    worst_o = _worst((o.double() - exact[key][0]).abs().max().item() for key, (o, _) in reference.items())
    worst_lse = _worst((st.double() - exact[key][1]).abs().max().item() for key, (_, st) in reference.items())
    assert worst_o < 2e-2 and worst_lse < 1e-4, (worst_o, worst_lse)
    # 5, 10, 16 and 4 tokens: one tile, and sequences that cross a tile edge (G5 holds 12 tokens per tile, G6 10).
    mtp = [(0, 1020, 1025), (0, 1090, 1100), (1, 501, 517), (2, 60, 64)]
    packed = 0
    for label, run in (
        ("multi-token decode over paged K/V", _dense(reqs, mtp, d, dtype, sink=sink, page=8)),
        ("THD-Q multi-token decode over paged K/V", _thd(reqs, mtp, d, dtype, sink=sink, page=8)),
    ):
        for plan in run.plans:
            packed += run.g.get_engine_and_knobs_at_index(plan)[1].get(cudnn.knob_type.PACK_GQA, 0) == 1
            _assert_rows_equal(reference, run.launch(plan), f"{label}, plan {run.g.get_plan_name_at_index(plan)}")
    assert packed >= 2, packed


def _d256_stress_shape(run, reqs):
    """For plan 0 of a D256 paged prefill on the lookahead pair: ``(thread blocks, slab refills per launch)``."""
    # 256-row tiles of packed rows (token x packed head; PackGQA packs the whole group here) over 128-key tiles, a grid
    # of (row tiles x 2 CTAs, heads / packed, batch). Row tile t reads the K/V tiles up to its last token's; each read
    # refills a K slab and a V slab per CTA.
    packed = H_Q // H_KV if run.g.get_engine_and_knobs_at_index(0)[1].get(cudnn.knob_type.PACK_GQA, 0) else 1
    rows = max(r[0].shape[0] for r in reqs) * packed
    thread_blocks = -(-rows // 256) * 2 * (H_Q // packed) * len(reqs)
    refills = sum(min(-(-((256 * t + 255) // packed + 1) // 128), -(-q.shape[0] // 128)) for q, *_ in reqs for t in range(-(-q.shape[0] * packed // 256)))
    return thread_blocks, refills


def _d256_stress_plan(run, reqs, half_reqs, dtype):
    """For plan 0, already built, of a D256 paged prefill on the lookahead pair: ``(thread blocks, slab refills per launch, reference)``,
    the reference being the bytes the same plan stores over the half K/V ``half_reqs`` behind the stress helper's
    sentinel fill (padding rows included)."""
    import warm_stress

    d = 256
    thread_blocks, refills = _d256_stress_shape(run, reqs)
    half = _dense(half_reqs, _full(reqs), d, dtype, page=64)
    name = run.g.get_plan_name_at_index(0)
    half.g.select_plan(next(i for i in half.plans if half.g.get_plan_name_at_index(i) == name))
    half.g.build_plans()
    half.ws = torch.empty(max(half.g.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    for out in ("o", "stats"):
        half.out[out].view(torch.uint8).fill_(warm_stress.SENTINEL_BYTE)
    half.g.execute(half.vp, half.ws)
    torch.cuda.synchronize()
    return thread_blocks, refills, {out: half.out[out].clone() for out in ("o", "stats")}


@pytest.mark.L0
@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
@pytest.mark.parametrize("d, page", [(128, 64), (64, 64), (256, 64), (128, 2), (256, 1)], ids=["d128", "d64", "d256", "d128-page2", "d256-page1"])
def test_fp8_kv_raw_slots_under_warm_stress(d, page):
    """FP8 K/V: the converter warps hand each raw slot back to the load warp's TMA right after widening it (AGENTS.md
    Rule 11). A paged prefill that refills the slots many times per CTA stores the same O and Stats bytes across warm
    launches and launches behind a shared-memory poison. D64 runs a ring of two raw slots per side; at page 2 the load
    warp's lanes refill the one raw slot per side with cp.async instead of TMA. D256 runs one K slab
    and one V slab per CTA of the pair, which its load and store warps widen and its load warp refills (at page 1 its
    lanes, with cp.async on the slab's counted arrivals); its control runs in clusters of two, and its reference is the
    half rows over the widened K/V."""
    import warm_stress

    if d not in FP8_KV_DIMS:
        pytest.skip(f"the class takes FP8 K/V at D{d} on SM100 / SM103 / SM107")
    if page < 8 and _SM not in (100, 103):
        pytest.skip("the class gathers FP8 K/V pages below 8 keys on SM100 / SM103")
    dtype = torch.bfloat16
    reqs = _problem(dtype, d, lengths=_lengths_for(d), kv_dtype=torch.float8_e4m3fn)
    run = _dense(reqs, _full(reqs), d, dtype, page=page)
    run.g.select_plan(0)
    run.g.build_plans()
    run.ws = torch.empty(max(run.g.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    extra, validation = {}, None
    if d == 256:
        thread_blocks, refills, extra["reference"] = _d256_stress_plan(run, reqs, [(q, k.to(dtype), v.to(dtype)) for q, k, v in reqs], dtype)
        validation = warm_stress.stress_validation(cluster=2)
    else:
        # Causal prefill: query tile t of a request reads K/V tiles [0, t]; each read refills the K slot and the V slot once.
        thread_blocks = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        refills = sum(t + 1 for q, _, _ in reqs for t in range(-(-q.shape[0] // 128)))
    case = warm_stress.StressCase(
        name=f"BI FP8 K/V raw slots (D{d} paged prefill, page {page})",
        launch=lambda: run.g.execute(run.vp, run.ws),
        outputs={"o": run.out["o"], "stats": run.out["stats"]},
        thread_blocks=thread_blocks,
        refills_per_launch=refills,
        **extra,
    )
    warm_stress.assert_warm_stress(case, validation=validation)


@pytest.mark.L0
@pytest.mark.skipif(_SM not in (100, 103), reason="the swap-AB persistent walk is the SM100 / SM103 class's")
@pytest.mark.parametrize("d, kv_dtype", [(128, None), (256, None), (256, torch.float8_e4m3fn)], ids=["d128", "d256", "d256-e4m3_kv"])
def test_swap_ab_walk_rows_match_fused_over_unbalanced_lengths(d, kv_dtype):
    """The persistent walk's CTAs find their shares of the launch's chunks by scanning the requests 32 at a time, so over
    more than 32 requests whose lengths differ by orders of magnitude, most ending in a partial chunk, a share starts in a
    later block of requests and mid-way through a request's chunks. Every row stores the fused plan's bits."""
    from cudnn.sdpa.fwd.kernels.sm100.d256_f16_swap_ab.batch_invariant import PERSIST_CTAS_PER_SM

    if kv_dtype is not None and d not in FP8_KV_DIMS:
        pytest.skip("the swap-AB placement takes FP8 K/V at D256")
    dtype = torch.bfloat16
    sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    lengths = (6100, 1, 513, 64, 2049, 1500, 777, 4097, 129, 3000) * 12
    # More chunks than the walk has CTAs, so its shares cut inside requests.
    assert H_KV * sum(-(-n // 512) for n in lengths) > PERSIST_CTAS_PER_SM * sms
    reqs = _problem(dtype, d, lengths=lengths, kv_dtype=kv_dtype)
    run = _dense(reqs, [(r, n - 1, n) for r, n in enumerate(lengths)], d, dtype, page=64)
    swap = {}
    for plan in run.plans:
        name = run.g.get_plan_name_at_index(plan)
        knobs = run.g.get_engine_and_knobs_at_index(plan)[1]
        if name.startswith(SWAP) and knobs.get(cudnn.knob_type.PACK_GQA, 0):
            swap.setdefault(knobs.get(cudnn.knob_type.KV_CHUNK_SPLIT, 0), plan)
    assert {0, 2} <= set(swap), [run.g.get_plan_name_at_index(p) for p in run.plans]
    fused = run.launch(swap[0])
    _assert_rows_equal(fused, run.launch(swap[2]), f"persistent walk against {run.g.get_plan_name_at_index(swap[0])}")


@pytest.mark.L0
@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
def test_fp8_kv_token_head_scale_ring_under_warm_stress():
    """Per-(token, KV head) FP8 scales at D256: the load warp stages each tile's K and V scales into a three-slot ring
    that the softmax releases after its last read (AGENTS.md Rule 11). A paged prefill that refills the ring many times
    per CTA, with scales that differ key by key, stores the same O and Stats bytes across warm launches and launches
    behind a shared-memory poison; the control runs in clusters of two."""
    import warm_stress

    d, dtype = 256, torch.bfloat16
    if d not in TH_KV_DIMS:
        pytest.skip("the class takes per-key scales at D256 on SM100 / SM103")
    reqs = _th_problem(d, lengths=_lengths_for(d))
    run = _dense(reqs, _full(reqs), d, dtype, page=64)
    run.g.select_plan(0)
    run.g.build_plans()
    run.ws = torch.empty(max(run.g.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    thread_blocks, refills = _d256_stress_shape(run, reqs)
    case = warm_stress.StressCase(
        name="BI FP8 K/V per-key scale ring (D256 paged prefill, page 64)",
        launch=lambda: run.g.execute(run.vp, run.ws),
        outputs={"o": run.out["o"], "stats": run.out["stats"]},
        thread_blocks=thread_blocks,
        refills_per_launch=refills,
    )
    warm_stress.assert_warm_stress(case, validation=warm_stress.stress_validation(cluster=2))


@pytest.mark.L0
@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
@pytest.mark.parametrize("page", [64, 2])
def test_nvfp4_kv_scale_slabs_under_warm_stress(page):
    """NVFP4 K/V at D256: the load warp stages each tile's E4M3 block scales beside the packed slab it refills (AGENTS.md
    Rule 11); at page 2 its lanes copy the packed slab with cp.async too, both on the slab's counted arrivals. A paged
    prefill that refills both many times per CTA stores, across warm launches and launches behind a shared-memory poison,
    the bytes the same plan stores over half K/V holding the dequantized values (unit descales); the control runs in
    clusters of two."""
    import warm_stress

    d, dtype = 256, torch.bfloat16
    if d not in NVFP4_KV_DIMS:
        pytest.skip("the class takes NVFP4 K/V at D256 on SM100 / SM103")
    reqs = _nvfp4_problem(d, lengths=_lengths_for(d))
    run = _nvfp4_dense(reqs, _full(reqs), d, page=page, descale=(1.0, 1.0))
    run.g.select_plan(0)
    run.g.build_plans()
    run.ws = torch.empty(max(run.g.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    thread_blocks, refills, reference = _d256_stress_plan(run, reqs, [(q, k[2].to(dtype), v[2].to(dtype)) for q, k, v in reqs], dtype)
    case = warm_stress.StressCase(
        name=f"BI NVFP4 K/V packed and scale slabs (D256 paged prefill, page {page})",
        launch=lambda: run.g.execute(run.vp, run.ws),
        outputs={"o": run.out["o"], "stats": run.out["stats"]},
        thread_blocks=thread_blocks,
        refills_per_launch=refills,
        reference=reference,
    )
    warm_stress.assert_warm_stress(case, validation=warm_stress.stress_validation(cluster=2))


@pytest.mark.L0
@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
@pytest.mark.parametrize(
    "kv, walk, page, rows",
    [
        pytest.param("e4m3", walk, page, rows, id=f"{'tile16' if rows == 16 else 'tile32-mtp'}-{walk}-{page}")
        for page in (64, 2)
        for walk in ("fused", "persistent")
        for rows in (16, 32)
    ]
    + [pytest.param("nvfp4", "fused", 64, 16, id="nvfp4-tile16-fused-64"), pytest.param("nvfp4", "persistent", 2, 32, id="nvfp4-tile32-mtp-persistent-2")],
)
def test_low_bit_kv_swap_raw_slots_under_warm_stress(kv, walk, page, rows, monkeypatch):
    """Low-bit K/V on the swap-AB decode placement: its converter warps hand each raw slot (NVFP4: its packed bytes and the
    block-scale rows staged beside them) back to the TMA warp's refill right after widening it (AGENTS.md Rule 11): a TMA
    refill at page 64, a cp.async refill at page 2. A paged decode over many units stores the same O and Stats bytes across
    warm launches and behind a shared-memory poison, on the fused plan and on the persistent walk (whose raw ring runs
    across segments); the reference is the half rows over the widened K/V (NVFP4: the dequantized values, unit descales) on
    the plan of the same knobs. ``tile32-mtp``: four-token steps at a group of 8 on the 32-row tile, whose ring has four raw
    slots."""
    import warm_stress
    from cudnn.sdpa.fwd.kernels.sm100.d256_f16_swap_ab.batch_invariant import PERSIST_CTAS_PER_SM

    if _SM not in (100, 103) or 256 not in FP8_KV_DIMS:
        pytest.skip("the swap-AB placement takes low-bit K/V at D256 on SM100 / SM103")
    dtype, d = torch.bfloat16, 256
    sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    if rows == 32:
        monkeypatch.setitem(globals(), "H_Q", 16)
    last = 696 if rows == 32 else 699
    decode = [(r, last, 700) for r in range(sms)]
    if kv == "nvfp4":
        packed = _nvfp4_problem(d, lengths=(700,) * sms)
        run = _nvfp4_dense(packed, decode, d, page=page, descale=(1.0, 1.0))
        reqs = [(q, k[2], v[2]) for q, k, v in packed]
    else:
        reqs = _problem(dtype, d, lengths=(700,) * sms, kv_dtype=torch.float8_e4m3fn)
        run = _dense(reqs, decode, d, dtype, page=page)
    split = 0 if walk == "fused" else 2
    plan = next(
        (
            p
            for p in run.plans
            if run.g.get_plan_name_at_index(p).startswith(SWAP)
            and run.g.get_engine_and_knobs_at_index(p)[1].get(cudnn.knob_type.KV_CHUNK_SPLIT, 0) == split
            and run.g.get_engine_and_knobs_at_index(p)[1].get(cudnn.knob_type.TILE_M) == rows
        ),
        None,
    )
    assert plan is not None, f"no swap-AB plan with KV_CHUNK_SPLIT={split}"
    name = run.g.get_plan_name_at_index(plan)
    packed = run.g.get_engine_and_knobs_at_index(plan)[1].get(cudnn.knob_type.PACK_GQA, 0)
    groups = H_KV if packed else H_Q
    run.g.select_plan(plan)
    run.g.build_plans()
    run.ws = torch.empty(max(run.g.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    half = _dense([(q, k.to(dtype), v.to(dtype)) for q, k, v in reqs], decode, d, dtype, page=64)
    # Half K/V has no 32-row tile; the class stores the same rows on the swap-AB plan of the same split.
    same = (
        (lambda p: half.g.get_plan_name_at_index(p) == name)
        if rows == 16
        else (
            lambda p: half.g.get_plan_name_at_index(p).startswith(SWAP)
            and half.g.get_engine_and_knobs_at_index(p)[1].get(cudnn.knob_type.KV_CHUNK_SPLIT, 0) == split
        )
    )
    half.g.select_plan(next(p for p in half.plans if same(p)))
    half.g.build_plans()
    half.ws = torch.empty(max(half.g.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    for out in ("o", "stats"):
        half.out[out].view(torch.uint8).fill_(warm_stress.SENTINEL_BYTE)
    half.g.execute(half.vp, half.ws)
    torch.cuda.synchronize()
    # A unit (head group, request) refills two raw half slots for each of its tiles' K and V; the fused grid is the units, the
    # walk's a fixed grid of PERSIST_CTAS_PER_SM CTAs per SM.
    refills = sum(4 * groups * -(-q.shape[0] // 128) for q, _, _ in reqs)
    case = warm_stress.StressCase(
        name=f"BI {'NVFP4' if kv == 'nvfp4' else 'FP8'} K/V swap-AB raw slots (D256 paged decode, {rows}-row tile, page {page}, {walk})",
        launch=lambda: run.g.execute(run.vp, run.ws),
        outputs={"o": run.out["o"], "stats": run.out["stats"]},
        thread_blocks=groups * len(reqs) if walk == "fused" else PERSIST_CTAS_PER_SM * sms,
        refills_per_launch=refills,
        reference={out: half.out[out].clone() for out in ("o", "stats")},
    )
    warm_stress.assert_warm_stress(case)


@pytest.mark.L0
@pytest.mark.skipif(_SM not in (100, 103) or 256 not in NVFP4_KV_DIMS, reason="the swap-AB placement takes NVFP4 K/V at D256 on SM100 / SM103")
@pytest.mark.parametrize("side", ["k", "v"])
@pytest.mark.parametrize("page", [2, 16])
def test_nvfp4_kv_swap_unaligned_block_scales(page, side):
    """NVFP4 K/V on the swap-AB decode placement with one operand's block-scale pool one byte into its allocation: every
    scale row misses cp.async's alignment and is stored byte by byte, by each copying warp at page 2 and by the TMA warp at
    page 16, before the converters read the slot. Over a decode of many units (repeated raw-slot refills), every swap-AB
    plan stores, launch after launch, the O and Stats bytes it stores over the aligned pool."""
    d = 256
    sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    reqs = _nvfp4_problem(d, lengths=(700,) * sms)
    decode = [(r, 699, 700) for r in range(sms)]
    aligned = _nvfp4_dense(reqs, decode, d, page=page, descale=(1.0, 1.0))
    offset = _nvfp4_dense(reqs, decode, d, page=page, descale=(1.0, 1.0), sf_offset=(side,))
    assert sum(t.dtype == torch.float8_e4m3fn and t.data_ptr() % 2 == 1 for t in offset.vp.values()) == 1

    swap = [p for p in offset.plans if offset.g.get_plan_name_at_index(p).startswith(SWAP)]
    assert swap, "no swap-AB plan"
    by_key = {_plan_key(aligned, p): p for p in aligned.plans}
    for p in swap:
        outs = []
        for run, plan in ((aligned, by_key[_plan_key(offset, p)]), (offset, p)):
            run.g.select_plan(plan)
            run.g.build_plans()
            ws = torch.empty(max(run.g.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
            for _ in range(1 if run is aligned else 3):
                for out in ("o", "stats"):
                    run.out[out].view(torch.uint8).fill_(0xFF)
                run.g.execute(run.vp, ws)
                torch.cuda.synchronize()
                outs.append({out: run.out[out].view(torch.uint8).clone() for out in ("o", "stats")})
        for i, got in enumerate(outs[1:]):
            for out in ("o", "stats"):
                assert torch.equal(got[out], outs[0][out]), (_plan_key(offset, p), side, page, i, out)


@pytest.mark.L0
@pytest.mark.skipif(_SM not in (100, 103) or 256 not in FP8_KV_DIMS, reason="the swap-AB placement takes FP8 K/V at D256 on SM100 / SM103")
def test_fp8_kv_swap_declines_key_mask():
    """FP8 K/V decode with a key_mask declines with the swap-AB placement's reason instead of reading FP8 bytes as half
    (its key_mask plans bind without the descales). The lookahead pair declines it too, so the graph has no plan."""
    dtype, d = torch.bfloat16, 256
    reqs = _problem(dtype, d, lengths=(600, 130), kv_dtype=torch.float8_e4m3fn)
    decode = [(0, 599, 600), (1, 129, 130)]
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="key_mask on the batch-invariant swap-AB placement"):
        _dense(reqs, decode, d, dtype, page=64, key_mask=_causal_key_mask)


@pytest.mark.L0
@pytest.mark.skipif(_SM not in (100, 103) or 256 not in FP8_KV_DIMS, reason="the swap-AB placement takes FP8 K/V at D256 on SM100 / SM103")
@pytest.mark.parametrize("page", [1, 2, 4])
@pytest.mark.parametrize("kv", ["fp8_tensor", "fp8_token_head", "nvfp4"])
def test_low_bit_kv_d256_small_pages_keep_the_page16_rows(kv, page):
    """Low-bit K/V at D256 over pools of 1, 2 and 4 keys per page (the swap-AB TMA warp copies each raw half slot, and NVFP4's
    block-scale rows, with cp.async; the lookahead pair loads one TMA box per page, or copies the raw tile with cp.async
    where a box would span less than 128 bytes: FP8 at page 1, NVFP4 at pages 1 and 2): FP8 with per-tensor descales or
    per-(token, KV head) scales, and NVFP4 (V block scales in the 4-token in-page layout at page 4, linear below), store
    the bytes the same rows store at page 16 under every offered plan (swap-AB: fused, one chunk per CTA and the
    persistent walk) and CUDA graph replay, for decode and multi-token decode on the swap-AB placement and chunked
    prefill on the lookahead pair."""
    dtype, d = torch.bfloat16, 256
    if kv == "nvfp4":
        reqs = _nvfp4_problem(d, lengths=_lengths_for(d))

        def build(segments, pg):
            return _nvfp4_dense(reqs, segments, d, page=pg, swizzle=page == 4)

    else:
        if kv == "fp8_token_head":
            reqs, descale = _th_problem(d, lengths=_lengths_for(d)), {}
        else:
            reqs, descale = _problem(dtype, d, lengths=_lengths_for(d), kv_dtype=torch.float8_e4m3fn), {"descale": _DESCALE}

        def build(segments, pg):
            return _dense(reqs, segments, d, dtype, page=pg, **descale)

    n = reqs[0][0].shape[0]
    steps = {
        "decode": [(0, p, p + 1) for p in (0, 511, 512, n - 1)] + [(1, 516, 517), (3, 0, 1)],
        "multi-token decode": [(0, n - 4, n), (1, 513, 517), (2, 60, 64)],
        "chunked prefill": [(0, 300, 700), (1, 0, 517), (2, 0, 64)],
    }
    splits = set()
    for phase, segments in steps.items():
        reference = build(segments, 16).launch()
        small = build(segments, page)
        assert small.plans, f"{phase}: no plan at page {page}"
        names = [small.g.get_plan_name_at_index(plan) for plan in small.plans]
        assert any(name.startswith(LOOKAHEAD if phase == "chunked prefill" else SWAP) for name in names), (phase, names)
        for plan, name in zip(small.plans, names):
            assert name.startswith((SWAP, LOOKAHEAD)), name
            if name.startswith(SWAP):
                splits.add(small.g.get_engine_and_knobs_at_index(plan)[1].get(cudnn.knob_type.KV_CHUNK_SPLIT, 0))
            _assert_rows_equal(reference, small.launch(plan), f"{phase}, page {page}, plan {name}")
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            small.launch()
            cuda_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cuda_graph, stream=stream):
                small.g.execute(small.vp, small.ws)
        small.out["o"].fill_(float("nan"))
        cuda_graph.replay()
        torch.cuda.synchronize()
        _assert_rows_equal(reference, small.rows(), f"{phase}, page {page}, CUDA graph replay")
    assert splits == {0, 1, 2}, splits


@pytest.mark.L0
@pytest.mark.skipif(_SM not in (100, 103) or 128 not in FP8_KV_DIMS, reason="the single-Q body gathers low-bit K/V pages below 8 keys on SM100 / SM103")
@pytest.mark.parametrize("page", [1, 2, 4])
@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("kv", ["fp8_tensor", "fp8_token_head", "nvfp4"])
def test_low_bit_kv_small_pages_keep_the_page16_rows(kv, d, page):
    """Low-bit K/V at D64 / D128 over pools of 1, 2 and 4 keys per page (the single-Q body's TMA-LDG warp copies each raw
    tile with cp.async): FP8 with per-tensor descales or per-(token, KV head) scales, and NVFP4 (V block scales in the
    4-token in-page layout at page 4, linear below), store the bytes the same rows store at page 16 under every offered
    plan and CUDA graph replay, for decode, multi-token decode, verify-width steps and chunked prefill."""
    if kv == "fp8_token_head" and d not in TH_KV_DIMS:
        pytest.skip(f"the class takes per-key scales at D{d} here")
    dtype = torch.bfloat16
    if kv == "nvfp4":
        reqs = _nvfp4_problem(d)

        def build(segments, pg):
            return _nvfp4_dense(reqs, segments, d, page=pg, swizzle=page == 4)

    else:
        if kv == "fp8_token_head":
            reqs, descale = _th_problem(d, lengths=_lengths_for(d)), {}
        else:
            reqs, descale = _problem(dtype, d, lengths=_lengths_for(d), kv_dtype=torch.float8_e4m3fn), {"descale": _DESCALE}

        def build(segments, pg):
            return _dense(reqs, segments, d, dtype, page=pg, **descale)

    n = reqs[0][0].shape[0]
    steps = {
        "decode": [(0, p, p + 1) for p in (0, 511, 512, n - 1)] + [(1, 516, 517), (3, 0, 1)],
        "multi-token decode": [(0, n - 4, n), (1, 513, 517), (2, 60, 64)],
        "verify": [(0, n - 32, n), (1, 517 - 64, 517), (2, 48, 64)],
        "chunked prefill": [(0, 300, 700), (1, 0, 517), (3, 0, 1)],
    }
    for phase, segments in steps.items():
        reference = build(segments, 16).launch()
        small = build(segments, page)
        assert small.plans, f"{phase}: no plan at page {page}"
        for plan in small.plans:
            _assert_rows_equal(reference, small.launch(plan), f"{phase}, page {page}, plan {small.g.get_plan_name_at_index(plan)}")
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            small.launch()
            cuda_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cuda_graph, stream=stream):
                small.g.execute(small.vp, small.ws)
        small.out["o"].fill_(float("nan"))
        cuda_graph.replay()
        torch.cuda.synchronize()
        _assert_rows_equal(reference, small.rows(), f"{phase}, page {page}, CUDA graph replay")


@pytest.mark.L0
@pytest.mark.skipif(_SM in (100, 103) or 128 not in FP8_KV_DIMS, reason="the class gathers low-bit K/V pages below 8 keys on SM100 / SM103")
@pytest.mark.parametrize("page", [1, 2, 4])
@pytest.mark.parametrize("kv", ["fp8", "nvfp4"])
def test_low_bit_kv_small_pages_off_sm100_get_no_plan(kv, page):
    """Off SM100 / SM103 (SM90's class, SM107's row on the shared body) FP8 or NVFP4 K/V over pages below 8 keys is
    declined while plans are ranked."""
    with pytest.raises(cudnn.cudnnGraphNotSupportedError):
        if kv == "nvfp4":
            reqs = _nvfp4_problem(128)
            _nvfp4_dense(reqs, _paged_decode(reqs), 128, page=page, swizzle=page == 4)
        else:
            reqs = _problem(torch.bfloat16, 128, kv_dtype=torch.float8_e4m3fn)
            _dense(reqs, _paged_decode(reqs), 128, torch.bfloat16, page=page, descale=_DESCALE)


@pytest.mark.L0
@pytest.mark.skipif(_SM not in (100, 103) or 256 not in FP8_KV_DIMS, reason="the swap-AB placement takes FP8 K/V at D256 on SM100 / SM103")
@pytest.mark.parametrize("page", [16, 2])
@pytest.mark.parametrize("kv", ["fp8_tensor", "fp8_token_head", "nvfp4"])
def test_low_bit_kv_d256_packed_mtp_fills_the_32_row_tile(kv, page, monkeypatch):
    """Four-token steps at a group of 8 (32 live rows per KV head) pack into the swap-AB placement's 32-row tile with
    low-bit K/V at D256 (FP8 with per-tensor descales or per-(token, KV head) scales, or NVFP4), over TMA-loaded pages and
    pages the TMA warp copies; every offered plan (fused, one chunk per CTA and the persistent walk, packed or not) stores
    the dense prefill's rows bit for bit."""
    monkeypatch.setitem(globals(), "H_Q", 16)
    dtype, d = torch.bfloat16, 256
    if kv == "nvfp4":
        reqs = _nvfp4_problem(d, lengths=_lengths_for(d))

        def build(segments, pg):
            return _nvfp4_dense(reqs, segments, d, page=pg)

    else:
        if kv == "fp8_token_head":
            reqs, descale = _th_problem(d, lengths=_lengths_for(d)), {}
        else:
            reqs, descale = _problem(dtype, d, lengths=_lengths_for(d), kv_dtype=torch.float8_e4m3fn), {"descale": _DESCALE}

        def build(segments, pg):
            return _dense(reqs, segments, d, dtype, page=pg, **descale)

    n = reqs[0][0].shape[0]
    reference = build(_full(reqs), 64).launch()
    run = build([(0, n - 4, n), (1, 513, 517), (2, 60, 64)], page)
    wide = set()
    for plan in run.plans:
        name = run.g.get_plan_name_at_index(plan)
        knobs = run.g.get_engine_and_knobs_at_index(plan)[1]
        if name.startswith(SWAP) and knobs.get(cudnn.knob_type.TILE_M) == 32:
            wide.add(knobs.get(cudnn.knob_type.KV_CHUNK_SPLIT, 0))
        _assert_rows_equal(reference, run.launch(plan), f"page {page}, plan {name}")
    assert wide == {0, 1, 2}, (wide, [run.g.get_plan_name_at_index(p) for p in run.plans])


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
    if not HAS_SPLIT:
        pytest.skip("the class has no split placement on this arch")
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


def _unpadded(reqs, r, d, dtype, descale=None):
    """One request as a dense, unpadded B=1 graph: the training-forward form the D128 placement serves."""
    g, vp = _graph(dtype), {}
    q, k, v = (x.transpose(0, 1).unsqueeze(0).contiguous() for x in reqs[r])
    qi, ki, vi = (g.tensor_like(x) for x in (q, k, v))
    vp.update({qi: q, ki: k, vi: v})
    o, st = g.sdpa(q=qi, k=ki, v=vi, generate_stats=True, attn_scale=1.0 / math.sqrt(d), use_causal_mask_bottom_right=True, **_descales(g, vp, descale))
    n = q.shape[2]
    out = {"o": torch.empty_like(q), "stats": torch.empty(1, H_Q, n, 1, dtype=torch.float32, device="cuda")}
    o.set_output(True).set_dim(list(out["o"].shape)).set_stride(list(out["o"].stride()))
    st.set_output(True).set_dim(list(out["stats"].shape)).set_stride(list(out["stats"].stride())).set_data_type(cudnn.data_type.FLOAT)
    vp[o], vp[st] = out["o"], out["stats"]
    out["row"] = lambda i, j: (out["o"][0, :, j], out["stats"][0, :, j, 0])
    return _Run(g, vp, out, [(r, 0, n)], _plans(g))


@pytest.mark.L0
@pytest.mark.skipif(_SM != 90, reason="the D128 body placement belongs to the SM90 class")
@pytest.mark.parametrize(
    "kv_dtype, descale",
    [(None, None), (torch.float8_e4m3fn, None), (torch.float8_e5m2, None), (torch.float8_e4m3fn, (0.37, 2.5))],
    ids=["half", "e4m3", "e5m2", "e4m3-descaled"],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_d128_placement_matches_the_class(dtype, kv_dtype, descale):
    """The dedicated D128 body's 128 x 128 placement (each 128-key load as two class tile steps) stores the three-WG
    body's bits for every row of a dense training-forward prefill, whichever plan the note offers; the THD prefill
    (at its bound ragged offsets) offers the placement too and stores the same bits on every plan. FP8 K/V: both
    bodies widen the same raw tiles exactly, and apply per-tensor descales the same way."""
    d = 128
    reqs = _problem(dtype, d, kv_dtype=kv_dtype)
    thd = _thd(reqs, _full(reqs), d, dtype, descale=descale)
    reference = thd.launch()
    tiles = [thd.g.get_engine_and_knobs_at_index(plan)[1].get(cudnn.knob_type.TILE_M) for plan in thd.plans]
    assert 128 in tiles, tiles
    for plan in thd.plans:
        _assert_rows_equal(reference, thd.launch(plan), f"THD plan {thd.g.get_plan_name_at_index(plan)}")
    for r in (0, 1):
        run = _unpadded(reqs, r, d, dtype, descale=descale)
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


def _uniform(reqs, segments, d, dtype, causal=True):
    """Equal-length segments as one dense, unpadded graph (no sequence lengths): the form the D128 placement serves."""
    g, vp = _graph(dtype), {}
    q = torch.stack([reqs[r][0][lo:kv] for r, lo, kv in segments]).transpose(1, 2).contiguous()
    k, v = (torch.stack([reqs[r][i][:kv] for r, _, kv in segments]).transpose(1, 2).contiguous() for i in (1, 2))
    qi, ki, vi = (g.tensor_like(x) for x in (q, k, v))
    vp.update({qi: q, ki: k, vi: v})
    o, st = g.sdpa(q=qi, k=ki, v=vi, generate_stats=True, attn_scale=1.0 / math.sqrt(d), use_causal_mask_bottom_right=causal)
    b, n = q.shape[0], q.shape[2]
    out = {"o": torch.empty_like(q), "stats": torch.empty(b, H_Q, n, 1, dtype=torch.float32, device="cuda")}
    o.set_output(True).set_dim(list(out["o"].shape)).set_stride(list(out["o"].stride()))
    st.set_output(True).set_dim(list(out["stats"].shape)).set_stride(list(out["stats"].stride())).set_data_type(cudnn.data_type.FLOAT)
    vp[o], vp[st] = out["o"], out["stats"]
    out["row"] = lambda i, j: (out["o"][i, :, j], out["stats"][i, :, j, 0])
    return _Run(g, vp, out, segments, _plans(g))


@pytest.mark.L0
@pytest.mark.skipif(_SM != 90, reason="the D128 body placement belongs to the SM90 class")
@pytest.mark.parametrize("case", ["non_causal", "chunk", "batch_of_two"])
def test_d128_placement_shapes(case):
    """The D128 placement off the B = 1 causal full prefill: non-causal, a chunk of queries over a longer K/V, and two
    equal-length requests in one graph each get a 128 x 128 plan, and every plan stores the THD rows' bytes."""
    dtype, d = torch.bfloat16, 128
    lengths, segments, causal = {
        "non_causal": ((1100,), [(0, 0, 1100)], False),
        "chunk": ((1100,), [(0, 700, 1100)], True),
        "batch_of_two": ((640, 640), [(1, 0, 640), (0, 0, 640)], True),
    }[case]
    reqs = _problem(dtype, d, lengths=lengths)
    reference = _thd(reqs, _full(reqs), d, dtype, causal=causal).launch()
    run = _uniform(reqs, segments, d, dtype, causal=causal)
    tiles = [run.g.get_engine_and_knobs_at_index(plan)[1].get(cudnn.knob_type.TILE_M) for plan in run.plans]
    assert 128 in tiles, tiles
    for plan in run.plans:
        _assert_rows_equal(reference, run.launch(plan), f"{case}, plan {run.g.get_plan_name_at_index(plan)}")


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
    assert {0, 1} <= splits if HAS_SPLIT else splits == {0}, splits
    first = None
    for plan in run.plans:
        run.launch(plan)
        bits = (_bits(out["o"]).clone(), _bits(out["stats"]).clone())
        assert torch.equal(bits[0][0], _bits(torch.zeros_like(out["o"][0]))), "a keyless row's O is +0"
        assert torch.equal(bits[1][0, :, 0, 0], _bits(sink.view(H_Q).contiguous())), "a keyless row's Stats is its sink logit"
        first = first or bits
        assert torch.equal(bits[0], first[0]) and torch.equal(bits[1], first[1]), run.g.get_plan_name_at_index(plan)


@pytest.mark.L0
@pytest.mark.skipif(256 not in FP8_KV_DIMS, reason="the SM100 / SM103 class takes FP8 K/V at D256")
def test_fp8_kv_d256_keyless_row_between_live_rows():
    """FP8 K/V at D256 decode: a keyless request between live requests of an odd (9) and an even (12) count of 128-key
    tiles. Under every plan the keyless row stores O = +0 and the sink logit as Stats, and each live row stores the bytes
    it stores alone. The empty work item must leave the raw slabs' barrier phase where the next live item expects it."""
    dtype, d = torch.bfloat16, 256
    reqs = _problem(dtype, d, lengths=(1100, 1500), kv_dtype=torch.float8_e4m3fn)
    segs = [(0, 0, 1100), (0, 0, 0), (1, 0, 1500)]
    q_rows = torch.randn(len(segs), H_Q, 1, d, generator=torch.Generator(device="cuda").manual_seed(5), device="cuda").to(dtype)
    sink = torch.tensor([float("-inf"), 0.9375] * (H_Q // 2), device="cuda").view(1, H_Q, 1, 1)

    def build(picks):
        g, vp = _graph(dtype), {}
        q = q_rows[list(picks)].contiguous()
        qi, si = g.tensor_like(q), g.tensor_like(sink)
        vp.update({qi: q, si: sink})
        kv, paging = _paged_kv(g, reqs, [segs[i] for i in picks], d, dtype, 64, vp)
        ql, kl = _lengths(g, [1] * len(picks), vp), _lengths(g, [segs[i][2] for i in picks], vp)
        o, st = _sdpa(g, qi, kv["k"], kv["v"], ql, kl, d, sink=si, descales=_descales(g, vp, _DESCALE), causal=False, **paging)
        out = {"o": torch.empty_like(q), "stats": torch.empty(len(picks), H_Q, 1, 1, dtype=torch.float32, device="cuda")}
        o.set_output(True).set_dim(list(out["o"].shape)).set_stride(list(out["o"].stride()))
        st.set_output(True).set_dim(list(out["stats"].shape)).set_stride(list(out["stats"].stride())).set_data_type(cudnn.data_type.FLOAT)
        vp[o], vp[st] = out["o"], out["stats"]
        return _Run(g, vp, out, [], _plans(g))

    alone = {}
    for i in (0, 2):
        run = build((i,))
        run.launch(run.plans[0])
        alone[i] = (_bits(run.out["o"][0]).clone(), _bits(run.out["stats"][0]).clone())
    run = build((0, 1, 2))
    assert run.plans
    for plan in run.plans:
        name = run.g.get_plan_name_at_index(plan)
        run.launch(plan)
        o, st = _bits(run.out["o"]), _bits(run.out["stats"])
        assert torch.equal(o[1], _bits(torch.zeros_like(run.out["o"][1]))), f"{name}: a keyless row's O is +0"
        assert torch.equal(st[1, :, 0, 0], _bits(sink.view(H_Q).contiguous())), f"{name}: a keyless row's Stats is its sink logit"
        for i in (0, 2):
            assert torch.equal(o[i], alone[i][0]) and torch.equal(st[i], alone[i][1]), f"{name}: request {i} differs from its rows alone"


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
    assert any(p["split"] for p in produced.values()) or not HAS_SPLIT, produced
    restored = _serdes_child(tmp_path / "consumer_cache", "consume", tmp_path, *produced)
    for i, plan in produced.items():
        assert restored[i]["digest"] == plan["digest"], plan["name"]
    assert all(r["misses"] == 0 for r in restored.values()), restored


# FP8 K/V per-tensor descales (pass-by-value FP32): descale_k folds into the softmax scale, descale_v multiplies O before
# its one rounding. The pair below is not a power of two, so a missed or doubled multiply changes the bits.
_DESCALE = (0.37, 2.5)


def _scaled(reqs, dk, dv):
    """The problem the descaled graph computes: K and V times their descales, exactly (FP64)."""
    return [(q, k.double() * dk, v.double() * dv) for q, k, v in reqs]


def _plan_key(run, plan):
    return run.g.get_plan_name_at_index(plan), tuple(sorted((int(k), v) for k, v in run.g.get_engine_and_knobs_at_index(plan)[1].items()))


def _descale_bufs(run):
    """The graph's descale buffers (the only host FP32 tensors these graphs bind), in declaration order."""
    return [t for t in run.vp.values() if isinstance(t, torch.Tensor) and t.device.type == "cpu" and t.dtype == torch.float32]


def _paged_decode(reqs):
    n = reqs[0][0].shape[0]
    return [(0, p, p + 1) for p in (511, 512, 1023, n - 1)] + [(1, 516, 517), (3, 0, 1)]


@pytest.mark.L0
@pytest.mark.skipif(128 not in FP8_KV_DIMS, reason="the class takes FP8 K/V on SM90 / SM100 / SM103 / SM107")
@pytest.mark.parametrize("bi", [True, False], ids=["bi", "default"])
def test_fp8_kv_unit_descales_keep_the_bits(bi):
    """descale_k = descale_v = 1 stores, plan for plan, the bits of the same graph without descales."""
    if not bi and not NON_BI_LOW_BIT:
        pytest.skip("low-bit K/V without the note runs on the SM100 / SM103 single-Q row")
    dtype, d = torch.bfloat16, 128
    reqs = _problem(dtype, d, kv_dtype=torch.float8_e4m3fn)
    builds = [("dense paged decode", lambda **kw: _dense(reqs, _paged_decode(reqs), d, dtype, page=64, bi=bi, **kw))]
    if bi:
        builds.append(("THD prefill", lambda **kw: _thd(reqs, _full(reqs), d, dtype, bi=bi, **kw)))
    for label, build in builds:
        plain, unit = build(), build(descale=(1.0, 1.0))
        plain_plans = {_plan_key(plain, p): p for p in plain.plans}
        compared = 0
        for plan in unit.plans:
            key = _plan_key(unit, plan)
            if key in plain_plans:
                _assert_rows_equal(plain.launch(plain_plans[key]), unit.launch(plan), f"{label}, plan {key[0]}")
                compared += 1
        assert compared, (label, [_plan_key(unit, p) for p in unit.plans])


@pytest.mark.L0
@pytest.mark.skipif(128 not in FP8_KV_DIMS, reason="the class takes FP8 K/V on SM90 / SM100 / SM103 / SM107")
@pytest.mark.parametrize("kv_dtype", [torch.float8_e4m3fn, torch.float8_e5m2], ids=["e4m3", "e5m2"])
def test_fp8_kv_descales_phases_plans_and_rebind(kv_dtype):
    """With descales, every phase and every plan (the split placement's ordered fixup included) stores the THD fused
    rows, within tolerance of FP64 over the descaled K / V. Descales are read at every execute: rewriting the bound host
    scalars between launches gives the rows of a graph built for the new values."""
    dtype, d = torch.bfloat16, 128
    dk, dv = _DESCALE
    reqs = _problem(dtype, d, kv_dtype=kv_dtype)
    reference = _thd(reqs, _full(reqs), d, dtype, descale=_DESCALE).launch()
    exact = _reference(_scaled(reqs, dk, dv), d)
    worst_o = _worst((o.double() - exact[key][0]).abs().max().item() for key, (o, _) in reference.items()) / dv
    worst_lse = _worst((st.double() - exact[key][1]).abs().max().item() for key, (_, st) in reference.items())
    assert worst_o < 2e-2 and worst_lse < 1e-4, (worst_o, worst_lse)
    split = 0
    for label, run in (
        ("dense prefill", _dense(reqs, _full(reqs), d, dtype, descale=_DESCALE)),
        ("dense paged decode", _dense(reqs, _paged_decode(reqs), d, dtype, page=64, descale=_DESCALE)),
        ("THD paged decode", _thd(reqs, _paged_decode(reqs), d, dtype, page=64, descale=_DESCALE)),
        ("multi-token THD decode over paged K/V", _thd(reqs, [(0, 1020, 1025), (1, 513, 517), (2, 60, 64)], d, dtype, page=8, descale=_DESCALE)),
    ):
        for plan in run.plans:
            split += run.g.get_engine_and_knobs_at_index(plan)[1].get(cudnn.knob_type.KV_CHUNK_SPLIT, 0) == 1
            _assert_rows_equal(reference, run.launch(plan), f"{label}, plan {run.g.get_plan_name_at_index(plan)}")
    assert split, "no split placement was exercised"
    rebound = (0.8, 0.6)
    fresh = _thd(reqs, _full(reqs), d, dtype, descale=rebound).launch()
    run = _dense(reqs, _paged_decode(reqs), d, dtype, page=64, descale=_DESCALE)
    for buf, value in zip(_descale_bufs(run), rebound):
        buf.fill_(value)
    for plan in run.plans:
        _assert_rows_equal(fresh, run.launch(plan), f"rebound, plan {run.g.get_plan_name_at_index(plan)}")


@pytest.mark.L0
@pytest.mark.skipif(256 not in FP8_KV_DIMS, reason="the class takes FP8 K/V at D256 on SM100 / SM103 / SM107")
@pytest.mark.parametrize("dtype, kv_dtype", [(torch.bfloat16, torch.float8_e4m3fn), (torch.float16, torch.float8_e5m2)], ids=["bf16-e4m3", "fp16-e5m2"])
def test_fp8_kv_d256_phases_plans_and_descales(dtype, kv_dtype):
    """FP8 K/V at D256 (the lookahead placement, and on SM100 / SM103 the swap-AB placement for decode: fused, one chunk per
    CTA and the persistent walk): every phase stores the reference layout's rows and stays within tolerance of FP64, and the rows are
    those of half K/V holding the widened values (the widening is exact); every offered plan, a repeat and every plan with
    descales store the descaled reference rows."""
    d = 256
    _check_phases(dtype, d, kv_dtype=kv_dtype)
    reqs = _problem(dtype, d, lengths=_lengths_for(d), kv_dtype=kv_dtype)
    base = _layout()(reqs, _full(reqs), d, dtype)
    reference = base.launch()
    widened = [(q, k.to(dtype), v.to(dtype)) for q, k, v in reqs]
    _assert_rows_equal(reference, _layout()(widened, _full(reqs), d, dtype).launch(), "half K/V holding the widened values")
    for plan in base.plans:
        _assert_rows_equal(reference, base.launch(plan), f"plan {base.g.get_plan_name_at_index(plan)}")
    _assert_rows_equal(reference, base.launch(), "repeat")
    dk, dv = _DESCALE
    scaled = _layout()(reqs, _full(reqs), d, dtype, descale=_DESCALE).launch()
    exact = _reference(_scaled(reqs, dk, dv), d)
    worst_o = _worst((o.double() - exact[key][0]).abs().max().item() for key, (o, _) in scaled.items()) / dv
    worst_lse = _worst((st.double() - exact[key][1]).abs().max().item() for key, (_, st) in scaled.items())
    assert worst_o < (2e-2 if dtype == torch.bfloat16 else 4e-3) and worst_lse < 1e-4, (worst_o, worst_lse)
    n = reqs[0][0].shape[0]
    decode = [(0, p, p + 1) for p in (511, 512, n - 1)] + [(1, 516, 517)]
    for label, run in (
        ("dense prefill over paged K/V", _dense(reqs, _full(reqs)[::-1], d, dtype, page=16, descale=_DESCALE)),
        ("decode over paged K/V", _dense(reqs, decode, d, dtype, page=64, descale=_DESCALE)),
    ):
        for plan in run.plans:
            _assert_rows_equal(scaled, run.launch(plan), f"{label}, plan {run.g.get_plan_name_at_index(plan)}")
    # On SM100 / SM103 the decode step leads with the swap-AB placement's FP8 forms: fused, one chunk per CTA, and the
    # persistent walk. SM107 serves FP8 K/V at D256 on the lookahead placement only.
    swap = [p for p in run.plans if run.g.get_plan_name_at_index(p).startswith(SWAP)]
    if _SM == 107:
        assert not swap, [run.g.get_plan_name_at_index(p) for p in run.plans]
    else:
        splits = {run.g.get_engine_and_knobs_at_index(p)[1].get(cudnn.knob_type.KV_CHUNK_SPLIT, 0) for p in swap}
        assert swap and swap[0] == run.plans[0] and {0, 1, 2} <= splits, splits


@pytest.mark.L0
@pytest.mark.skipif(not NON_BI_LOW_BIT or 128 not in FP8_KV_DIMS, reason="low-bit K/V without the note runs on the SM100 / SM103 single-Q row")
def test_fp8_kv_descales_default_heuristics_numerics():
    """Without the note, the plans that take descales (the single-Q row) agree with FP64 over the descaled K / V."""
    dtype, d = torch.bfloat16, 128
    dk, dv = _DESCALE
    reqs = _problem(dtype, d, kv_dtype=torch.float8_e4m3fn)
    exact = _reference(_scaled(reqs, dk, dv), d)
    run = _dense(reqs, _paged_decode(reqs), d, dtype, page=64, descale=_DESCALE, bi=False)
    for plan in run.plans:
        rows = run.launch(plan)
        worst_o = _worst((o.double() - exact[key][0]).abs().max().item() for key, (o, _) in rows.items()) / dv
        worst_lse = _worst((st.double() - exact[key][1]).abs().max().item() for key, (_, st) in rows.items())
        assert worst_o < 2e-2 and worst_lse < 1e-4, (run.g.get_plan_name_at_index(plan), worst_o, worst_lse)


@pytest.mark.L0
@pytest.mark.skipif(not NON_BI_LOW_BIT or 128 not in FP8_KV_DIMS, reason="low-bit K/V without the note runs on the SM100 / SM103 single-Q row")
def test_fp8_kv_descales_packed_thd_split_numerics():
    """Without the note, long paged THD prefixes take the packed THD split; its plans carry descale_v into every split's
    partial O and agree with FP64 over the descaled K / V, also after descale_v is rewritten between launches."""
    dtype, d = torch.bfloat16, 128
    dk, dv = _DESCALE
    reqs = _problem(dtype, d, lengths=(4096, 2050), kv_dtype=torch.float8_e4m3fn)
    segments = [(0, 4096 - 17, 4096), (1, 2050 - 18, 2050)]
    run = _thd(reqs, segments, d, dtype, page=64, descale=_DESCALE, bi=False)
    split = [p for p in run.plans if run.g.get_engine_and_knobs_at_index(p)[1].get(cudnn.knob_type.SPLIT_KV, 1) > 1]
    assert split, [run.g.get_plan_name_at_index(p) for p in run.plans]
    g = H_Q // H_KV
    exact = {}
    for r, lo, kv in segments:
        q, k, v = (x.double() for x in reqs[r])
        s = torch.einsum("qhd,khd->hqk", q[lo:kv], (k * dk).repeat_interleave(g, 1)) / math.sqrt(d)
        s = s.masked_fill(torch.arange(kv, device="cuda")[None, :] > torch.arange(lo, kv, device="cuda")[:, None], -torch.inf)
        lse = s.logsumexp(-1)
        o = torch.einsum("hqk,khd->qhd", torch.exp(s - lse[..., None]), (v * dv).repeat_interleave(g, 1))
        exact.update({(r, lo + j): (o[j], lse[:, j]) for j in range(kv - lo)})
    for value in (dv, 0.6):
        _descale_bufs(run)[1].fill_(value)
        for plan in split:
            rows = run.launch(plan)
            worst_o = _worst((o.double() - exact[key][0] * (value / dv)).abs().max().item() for key, (o, _) in rows.items()) / value
            worst_lse = _worst((st.double() - exact[key][1]).abs().max().item() for key, (_, st) in rows.items())
            assert worst_o < 2e-2 and worst_lse < 1e-4, (run.g.get_plan_name_at_index(plan), value, worst_o, worst_lse)


def _descale_graph(case):
    """A small dense graph declaring descales in one way the class refuses."""
    d = 128
    kv_io = cudnn.data_type.BFLOAT16 if case == "half_kv" else cudnn.data_type.FP8_E4M3
    v_io = cudnn.data_type.FP8_E5M2 if case == "kv_dtypes_differ" else kv_io
    g = _graph(torch.bfloat16)
    q = g.tensor(dim=[2, H_Q, 64, d], stride=[64 * H_Q * d, d, H_Q * d, 1], data_type=cudnn.data_type.BFLOAT16)
    k, v = (g.tensor(dim=[2, H_KV, 64, d], stride=[64 * H_KV * d, d, H_KV * d, 1], data_type=io) for io in (kv_io, v_io))
    host = dict(dim=[1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.FLOAT, is_pass_by_value=True)
    if case == "device_descale":
        host.pop("is_pass_by_value")
    elif case == "token_head_descale":
        host.update(dim=[2, H_KV, 64, 1], stride=[64 * H_KV, 64, 1, 1], is_pass_by_value=False)
    elif case == "rank1_descale":
        host.update(dim=[1], stride=[1])
    dsc = g.tensor(**host)
    scale = g.tensor(dim=[1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.FLOAT, is_pass_by_value=True) if case == "runtime_scale" else d**-0.5
    o, st = g.sdpa(q=q, k=k, v=v, generate_stats=True, attn_scale=scale, use_causal_mask=True, descale_k=dsc)
    o.set_output(True).set_dim([2, H_Q, 64, d]).set_stride([64 * H_Q * d, d, H_Q * d, 1]).set_data_type(cudnn.data_type.BFLOAT16)
    st.set_output(True).set_dim([2, H_Q, 64, 1]).set_stride([64 * H_Q, 64, 1, 1]).set_data_type(cudnn.data_type.FLOAT)
    g.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    return g


@pytest.mark.L0
@pytest.mark.skipif(128 not in FP8_KV_DIMS, reason="the class takes FP8 K/V on SM90 / SM100 / SM103 / SM107")
@pytest.mark.parametrize("case", ["half_kv", "device_descale", "token_head_descale", "rank1_descale", "runtime_scale", "kv_dtypes_differ"])
def test_fp8_kv_descales_refused(case):
    """Descales apply to FP8 K / V of one dtype only, as per-tensor pass-by-value FP32 (1, 1, 1, 1) scalars, over a static
    attn_scale."""
    g = _descale_graph(case)
    with pytest.raises(Exception, match="low-bit K / V dtypes must match" if case == "kv_dtypes_differ" else "descale_k"):
        g.validate()
        g.build_operation_graph()
        g.create_execution_plans([cudnn.heur_mode.A])
        g.check_support()


def _causal_key_mask(n, r):
    return torch.ones(n, n, dtype=torch.bool, device="cuda").tril()


def _tree_key_mask(n, r):
    """A hashed per-row key set (each row keeps its own key): every multiple-of-3 row of a long request drops its whole
    first 512-key chunk, request 2's row 37 sees no key, and the bits past the causal edge stay set (causal still masks)."""
    p, k = torch.arange(n, device="cuda")[:, None], torch.arange(n, device="cuda")[None, :]
    keep = (k == p) | (((r * 1000003 + p * 7919 + k * 104729) % 5 != 0) & ~((p % 3 == 0) & (k < 512)))
    if r == 2 and n > 37:
        keep[37] = False
    return keep


@pytest.mark.L0
@pytest.mark.skipif(_SM not in (100, 103, 107), reason="key_mask is served by the SM100 / SM103 / SM107 class")
@pytest.mark.parametrize("d", [128, 64, 256])
def test_key_mask_of_the_causal_pattern_keeps_the_causal_bits(d):
    """A key_mask equal to the causal pattern stores the unmasked causal graph's bits under every plan: the mask only ANDs
    into the band, and the walk stays the causal / padding bound."""
    if d == 256 and _SM == 107:
        pytest.skip(_SM107_D256_KEY_MASK)
    dtype = torch.bfloat16
    reqs = _problem(dtype, d)
    n = reqs[0][0].shape[0]
    decode = [(0, p, p + 1) for p in (0, 63, 511, 512, 1023, n - 1)] + [(1, 516, 517), (3, 0, 1)]
    mtp = [(0, 1020, 1025), (1, 513, 517), (2, 60, 64)]
    for label, segments, page in (("dense prefill", _full(reqs), None), ("paged decode", decode, 64), ("paged multi-token decode", mtp, 16)):
        reference = _dense(reqs, segments, d, dtype, page=page).launch()
        masked = _dense(reqs, segments, d, dtype, page=page, key_mask=_causal_key_mask)
        for plan in masked.plans:
            _assert_rows_equal(reference, masked.launch(plan), f"{label}, plan {masked.g.get_plan_name_at_index(plan)}")


@pytest.mark.L0
@pytest.mark.skipif(_SM not in (100, 103, 107), reason="key_mask is served by the SM100 / SM103 / SM107 class")
@pytest.mark.parametrize("d", [128, 64, 256])
def test_key_mask_rows_keep_their_bits(d):
    """Tree-shaped key masks (speculative verify): a row's bits depend only on its own key set, across phases, batch
    composition, page size, every plan and CUDA graph replay, within the usual tolerance of FP64; a row with no visible
    key stores O = +0 and Stats = -inf."""
    if d == 256 and _SM == 107:
        pytest.skip(_SM107_D256_KEY_MASK)
    dtype = torch.bfloat16
    reqs = _problem(dtype, d)
    kw = dict(key_mask=_tree_key_mask)
    base = _dense(reqs, _full(reqs), d, dtype, **kw)
    reference = base.launch()
    keyless = reference.pop((2, 37))
    assert torch.equal(_bits(keyless[0]), _bits(torch.zeros_like(keyless[0]))), "a keyless row's O is +0"
    assert bool((keyless[1] == float("-inf")).all()), "a keyless row's Stats is -inf"
    exact = _reference(reqs, d, key_mask=_tree_key_mask)
    assert _worst((o.double() - exact[key][0]).abs().max().item() for key, (o, _) in reference.items()) < 2e-2
    assert _worst((st.double() - exact[key][1]).abs().max().item() for key, (_, st) in reference.items()) < 1e-4
    reference[(2, 37)] = keyless
    n = reqs[0][0].shape[0]
    decode = [(0, p, p + 1) for p in (0, 63, 510, 511, 512, 1023, n - 1)] + [(1, 516, 517), (2, 37, 38), (3, 0, 1)]
    mtp = [(0, 1020, 1025), (0, 509, 513), (1, 513, 517), (2, 34, 40)]
    phases = {
        "dense prefill, batch reversed": (_full(reqs)[::-1], None),
        "prefill over paged K/V": (_full(reqs), 16),
        "chunked prefill": ([(0, 0, 300), (0, 300, 512), (0, 512, 700), (0, 700, n)], None),
        "paged decode": (decode, 64),
        "paged decode, reversed": (decode[::-1], 8),
        "paged multi-token decode": (mtp, 16),
        "dense multi-token decode": (mtp, None),
    }
    names = set()
    for label, (segments, page) in phases.items():
        run = _dense(reqs, segments, d, dtype, page=page, **kw)
        for plan in run.plans:
            names.add(run.g.get_plan_name_at_index(plan).split("[")[0])
            _assert_rows_equal(reference, run.launch(plan), f"{label}, plan {run.g.get_plan_name_at_index(plan)}")
    assert {LOOKAHEAD if d == 256 else BI, SWAP} | ({QUAD} if d == 64 else set()) <= names, names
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
    # The mask buffer rewritten in place between replays (a captured verify step taking the next tree): the replay reads
    # the new bits, here the causal pattern, and stores the unmasked causal graph's bytes.
    walk = base.out["key_mask"].shape[-1] * 32
    base.out["key_mask"].copy_(_key_mask_words(reqs, _full(reqs), _causal_key_mask, walk))
    base.out["o"].fill_(float("nan"))
    cuda_graph.replay()
    torch.cuda.synchronize()
    _assert_rows_equal(_dense(reqs, _full(reqs), d, dtype).launch(), base.rows(), "CUDA graph replay, mask rewritten in place")


@pytest.mark.L0
@pytest.mark.skipif(_SM not in (100, 103, 107), reason="key_mask is served by the SM100 / SM103 / SM107 class")
@pytest.mark.parametrize("d", [128, 256])
def test_key_mask_with_a_sink_over_padded_queries(d):
    """key_mask, a finite sink and padded query lengths on paged multi-token decode: every plan, the split ones whose
    combine folds the sink and keeps the padded rows dead included, matches FP64; the keyless row stores O = +0 and the
    sink logit as Stats."""
    if d == 256 and _SM == 107:
        pytest.skip("D256 key_mask is the SM100 / SM103 swap-AB placement")
    dtype = torch.bfloat16
    reqs = _problem(dtype, d, _lengths_for(d))
    n0, n1 = _lengths_for(d)[:2]
    sink = torch.linspace(-0.75, 0.9375, H_Q, device="cuda")
    segments = [(0, n0 - 4, n0), (1, n1 - 2, n1), (2, 34, 40)]
    run = _dense(reqs, segments, d, dtype, sink=sink, page=16, key_mask=_tree_key_mask)
    splits = {run.g.get_engine_and_knobs_at_index(plan)[1].get(cudnn.knob_type.KV_CHUNK_SPLIT, 0) for plan in run.plans}
    assert 1 in splits, splits
    exact = _reference(reqs, d, sink=sink, key_mask=_tree_key_mask)
    for plan in run.plans:
        rows = run.launch(plan)
        name = run.g.get_plan_name_at_index(plan)
        o, st = rows[(2, 37)]
        assert torch.equal(_bits(o), _bits(torch.zeros_like(o))), f"{name}: a keyless row's O is +0"
        assert torch.equal(st, sink), f"{name}: a keyless row's Stats is its sink logit"
        assert _worst((o.double() - exact[key][0]).abs().max().item() for key, (o, _) in rows.items()) < 2e-2, name
        assert _worst((st.double() - exact[key][1]).abs().max().item() for key, (_, st) in rows.items()) < 1e-4, name


# The SM107 class serves D256 key_mask on its swap-AB decode placement only: its lookahead pair declines it.
_SM107_D256_KEY_MASK = "D256 key_mask prefill is the SM100 / SM103 lookahead placement"


def _all_keys_mask(n, r):
    return torch.ones(n, n, dtype=torch.bool, device="cuda")


@pytest.mark.L0
@pytest.mark.skipif(_SM not in (100, 103, 107), reason="key_mask is served by the SM100 / SM103 / SM107 class")
@pytest.mark.parametrize("d", [128, 64, 256])
def test_key_mask_with_a_sliding_window(d):
    """key_mask ANDed with a left band bound: an all-keys mask stores the window-only graph's bits, and a tree mask with
    a window and a sink stores, under every plan and phase (decode and verify rows of mixed lengths, pages wholly before
    the window filled with NaN), the dense prefill's rows, within the usual tolerance of FP64 over mask AND window."""
    if d == 256 and _SM == 107:
        pytest.skip(_SM107_D256_KEY_MASK)
    dtype, window = torch.bfloat16, 200
    lengths = _lengths_for(d)
    reqs = _problem(dtype, d, lengths)
    n0, n1 = lengths[:2]
    sink = torch.linspace(-0.75, 0.9375, H_Q, device="cuda")
    decode = [(0, p, p + 1) for p in (0, 199, 511, 512, n0 - 1)] + [(1, n1 - 1, n1), (2, 37, 38), (3, 0, 1)]
    verify = [(0, n0 - 5, n0), (1, n1 - 2, n1), (2, 34, 40)]  # mixed draft lengths (tree verify)
    unmasked = _dense(reqs, _full(reqs), d, dtype, window=window).launch()
    for label, segments, page in (("prefill", _full(reqs), None), ("paged decode", decode, 16), ("paged verify", verify, 16)):
        run = _dense(reqs, segments, d, dtype, window=window, page=page, nan_before_window=page is not None, key_mask=_all_keys_mask)
        for plan in run.plans:
            _assert_rows_equal(unmasked, run.launch(plan), f"all-keys mask + window, {label}, plan {run.g.get_plan_name_at_index(plan)}")
    reference = _dense(reqs, _full(reqs), d, dtype, sink=sink, window=window, key_mask=_tree_key_mask).launch()
    exact = _reference(reqs, d, sink=sink, window=window, key_mask=_tree_key_mask)
    assert _worst((o.double() - exact[key][0]).abs().max().item() for key, (o, _) in reference.items()) < 2e-2
    assert _worst((st.double() - exact[key][1]).abs().max().item() for key, (_, st) in reference.items()) < 1e-4
    o, st = reference[(2, 37)]
    assert torch.equal(_bits(o), _bits(torch.zeros_like(o))) and torch.equal(st, sink), "a keyless row stores O = +0 and its sink logit"
    phases = {
        "paged decode, NaN before the window": (decode, 16),
        "paged decode, reversed": (decode[::-1], 64),
        "paged verify, NaN before the window": (verify, 16),
        "prefill over paged K/V, NaN before the window": (_full(reqs), 16),
        "chunked prefill": ([(0, 0, 300), (0, 300, 512), (0, 512, 700), (0, 700, n0)], None),
    }
    for label, (segments, page) in phases.items():
        run = _dense(reqs, segments, d, dtype, sink=sink, window=window, page=page, nan_before_window=page is not None, key_mask=_tree_key_mask)
        for plan in run.plans:
            _assert_rows_equal(reference, run.launch(plan), f"{label}, plan {run.g.get_plan_name_at_index(plan)}")


# A right bound past every key: the window's left edge on a bottom-right anchor, with no causal edge.
_PAST_EVERY_KEY = 1 << 29


def _causal_tree_key_mask(n, r):
    """The tree key set inside the causal edge: a row's set does not depend on how many keys follow it."""
    p, k = torch.arange(n, device="cuda")[:, None], torch.arange(n, device="cuda")[None, :]
    return _tree_key_mask(n, r) & (k <= p)


def _image_span_key_mask(n, r):
    """Causal rows plus a bidirectional span (an image): tokens 100 .. 355 see each other, later keys included."""
    p, k = torch.arange(n, device="cuda")[:, None], torch.arange(n, device="cuda")[None, :]
    keep = k <= p
    keep[100:356, 100:356] = True
    return keep


@pytest.mark.L0
@pytest.mark.skipif(_SM not in (100, 103), reason="key_mask is served by the SM100 / SM103 class")
@pytest.mark.parametrize("d", [128, 64, 256])
@pytest.mark.parametrize("mask", ["causal_tree", "image_span"])
def test_key_set_with_a_window_under_a_wide_band(d, mask):
    """An explicit key set ANDed with a sliding window (FlashInfer's custom mask with ``window_left``), spelled as a
    non-causal band: a bottom-right anchor, the window as the left bound and a right bound past every key. An all-keys mask
    stores the unmasked band's bits; every row stores, under every plan and phase whose rows see the same key set (pages
    wholly before the window filled with NaN, requests reversed), the reference rows' bits, which are within the usual
    tolerance of FP64 over mask AND window, a sink included. A row's set under the image span reaches keys after it, so its
    phases keep every request's full key range; the causal tree's sets do not depend on the keys after a row, so it also
    runs chunked prefill and decode at earlier positions. D256 checks decode and verify rows over pages."""
    dtype, window = torch.bfloat16, 200
    key_mask = {"causal_tree": _causal_tree_key_mask, "image_span": _image_span_key_mask}[mask]
    lengths = _lengths_for(d)
    if d == 256 and mask == "image_span":
        # D256 checks decode and verify rows only: request 1 ends inside the span, so its verify row 354 sees key 355
        lengths = (lengths[0], 356) + tuple(lengths[2:])
    reqs = _problem(dtype, d, lengths)
    n0, n1, n2 = lengths[:3]
    sink = torch.linspace(-0.75, 0.9375, H_Q, device="cuda")
    band = dict(window=window, right_bound=_PAST_EVERY_KEY)
    # every segment ends at its request's length, so each row sees its whole request
    tails = [(0, n0 - 1, n0), (1, n1 - 1, n1), (2, n2 - 1, n2), (3, 0, 1)]
    verify = [(0, n0 - 5, n0), (1, n1 - 2, n1), (2, n2 - 6, n2)]
    earlier = [(0, p, p + 1) for p in (0, 199, 511, 512)] + [(1, 300, 301), (2, 37, 38)] if mask == "causal_tree" else []
    if d == 256:
        reference = _dense(reqs, tails + verify + earlier, d, dtype, sink=sink, page=64, key_mask=key_mask, **band).launch()
    else:
        for label, segments, page in (("prefill", _full(reqs), None), ("paged decode", tails, 16)):
            unmasked = _dense(reqs, segments, d, dtype, page=page, **band).launch()
            run = _dense(reqs, segments, d, dtype, page=page, nan_before_window=page is not None, key_mask=_all_keys_mask, **band)
            for plan in run.plans:
                _assert_rows_equal(unmasked, run.launch(plan), f"all-keys mask under the wide band, {label}, plan {run.g.get_plan_name_at_index(plan)}")
        reference = _dense(reqs, _full(reqs), d, dtype, sink=sink, key_mask=key_mask, **band).launch()
    if mask == "image_span":
        # a causal upper bound must fail the reference check: some reference row sees a key after itself
        assert any(key_mask(lengths[r], r)[row, row + 1 :].any().item() for r, row in reference), "no reference row sees a later key"
    exact = _reference(reqs, d, sink=sink, window=window, key_mask=key_mask, causal=False)
    assert _worst((o.double() - exact[key][0]).abs().max().item() for key, (o, _) in reference.items()) < 2e-2
    assert _worst((st.double() - exact[key][1]).abs().max().item() for key, (_, st) in reference.items()) < 1e-4
    phases = {
        "paged decode, NaN before the window": (tails, 16),
        "paged decode, reversed": (tails[::-1], 64),
        "paged verify, NaN before the window": (verify, 16),
    }
    if d != 256:
        phases["prefill over paged K/V, NaN before the window"] = (_full(reqs), 16)
    if mask == "causal_tree":
        phases["paged decode at earlier positions"] = (earlier, 16)
        if d != 256:
            phases["chunked prefill"] = ([(0, 0, 300), (0, 300, 512), (0, 512, 700), (0, 700, n0)], None)
    for label, (segments, page) in phases.items():
        run = _dense(reqs, segments, d, dtype, sink=sink, page=page, nan_before_window=page is not None, key_mask=key_mask, **band)
        for plan in run.plans:
            _assert_rows_equal(reference, run.launch(plan), f"{label}, plan {run.g.get_plan_name_at_index(plan)}")


@pytest.mark.L0
@pytest.mark.skipif(_SM not in (100, 103), reason="key_mask is served by the SM100 / SM103 class")
def test_band_bound_past_the_mask_arithmetic_is_declined():
    """A right bound at 2**30 or a left bound past it is refused at admission, naming the parameter."""
    reqs = _problem(torch.bfloat16, 128)
    for band, name in (
        (dict(window=200, right_bound=1 << 30), "diagonal_band_right_bound"),
        (dict(window=(1 << 30) + 1, right_bound=0), "diagonal_band_left_bound"),
    ):
        with pytest.raises(cudnn.cudnnGraphNotSupportedError, match=name):
            _dense(reqs, _full(reqs), 128, torch.bfloat16, key_mask=_causal_tree_key_mask, **band)


@pytest.mark.L0
@pytest.mark.skipif(_SM not in (100, 103, 107), reason="key_mask is served by the SM100 / SM103 / SM107 class")
@pytest.mark.parametrize("d", [128, 64, 256])
def test_key_mask_thd_rows_keep_the_dense_rows(d):
    """Tree-shaped key masks over THD (ragged) queries, the mask in its padded (B, 1, S_q, W) form: each row stores the
    dense padded rows' bytes across mixed query lengths (tree verify), prefill, chunked prefill, multi-token decode and
    decode with an empty request, paged and ragged K/V, independent noncompact origins, batch order, every plan, CUDA
    graph replay and a mask rewritten in place; the single-Q placement serves it at D64 / D128, the lookahead pair at D256."""
    if d == 256 and _SM == 107:
        pytest.skip(_SM107_D256_KEY_MASK)
    dtype = torch.bfloat16
    reqs = _problem(dtype, d)
    kw = dict(key_mask=_tree_key_mask)
    reference = _dense(reqs, _full(reqs), d, dtype, **kw).launch()
    n = reqs[0][0].shape[0]
    verify = [(0, n - 5, n), (1, 515, 517), (2, 34, 40), (3, 0, 1)]  # 5, 2, 6 and 1 rows, row (2, 37) keyless
    mtp = [(0, 1020, 1025), (0, 509, 513), (1, 513, 517), (2, 34, 40)]
    phases = {
        "tree verify, mixed query lengths, paged K/V": (verify, dict(page=16)),
        "tree verify, reversed, ragged K/V": (verify[::-1], {}),
        "prefill over paged K/V": (_full(reqs), dict(page=16)),
        "chunked prefill": ([(0, 0, 300), (0, 300, 512), (0, 512, 700), (0, 700, n)], {}),
        "multi-token decode, independent origins": (mtp, dict(page=8, gaps=(2, 9, 5, 12, 7))),
        "decode, empty final request": ([(0, n - 1, n), (2, 37, 38), (1, 516, 517), (2, 64, 64)], dict(page=64)),
    }
    names = set()
    for label, (segments, layout) in phases.items():
        run = _thd(reqs, segments, d, dtype, **layout, **kw)
        for plan in run.plans:
            names.add(run.g.get_plan_name_at_index(plan).split("[")[0])
            _assert_rows_equal(reference, run.launch(plan), f"{label}, plan {run.g.get_plan_name_at_index(plan)}")
    assert names == {BI + "_lookahead" if d == 256 else BI}, names
    base = _thd(reqs, verify, d, dtype, page=16, **kw)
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
    walk = base.out["key_mask"].shape[-1] * 32
    base.out["key_mask"].copy_(_key_mask_words(reqs, verify, _causal_key_mask, walk))
    base.out["o"].fill_(float("nan"))
    cuda_graph.replay()
    torch.cuda.synchronize()
    _assert_rows_equal(_dense(reqs, _full(reqs), d, dtype).launch(), base.rows(), "CUDA graph replay, mask rewritten in place")


@pytest.mark.L0
@pytest.mark.skipif(_SM not in (100, 103, 107), reason="key_mask is served by the SM100 / SM103 / SM107 class")
@pytest.mark.parametrize("d", [128, 256])
def test_key_mask_thd_dead_units_store_nothing(monkeypatch, d):
    """Rule S11 over the THD key mask (also run under compute-sanitizer memcheck / initcheck): an over-launched grid and an
    empty final request keep the live rows' bytes and write no gap row, and a CUDA graph replay with every length zero
    stores nothing."""
    if d == 256 and _SM == 107:
        pytest.skip(_SM107_D256_KEY_MASK)
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    envelope = SdpaFwdDslSm100._thd_unit_envelope
    monkeypatch.setattr(SdpaFwdDslSm100, "_thd_unit_envelope", lambda self: envelope(self) + 7)
    dtype = torch.bfloat16
    reqs = _problem(dtype, d)
    reference = _dense(reqs, _full(reqs), d, dtype, key_mask=_tree_key_mask).launch()
    n = reqs[0][0].shape[0]
    segments = [(0, n - 3, n), (2, 34, 40), (1, 516, 517), (3, 1, 1)]
    for page in (None, 16):
        run = _thd(reqs, segments, d, dtype, page=page, gaps=(0, 0, 0, 3, 2), key_mask=_tree_key_mask)
        for plan in run.plans:
            _assert_rows_equal(reference, run.launch(plan), f"page {page}, plan {run.g.get_plan_name_at_index(plan)}")
            gaps = run.out["gaps"]
            assert run.out["o"][gaps["o"]].isnan().all() and run.out["stats"][gaps["stats"]].isnan().all(), "a gap row was written"
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        run.launch()
        cuda_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cuda_graph, stream=stream):
            run.g.execute(run.vp, run.ws)
    for lens in run.out["lens"]:
        lens.zero_()
    run.out["o"].fill_(float("nan"))
    run.out["stats"].fill_(float("nan"))
    cuda_graph.replay()
    torch.cuda.synchronize()
    assert run.out["o"].isnan().all() and run.out["stats"].isnan().all(), "a replay with every length zero stored a row"


@pytest.mark.L0
@pytest.mark.skipif(_SM not in (100, 103), reason="key_mask is served by the SM100 / SM103 class")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_key_mask_thd_non_causal_partial_tiles(dtype):
    """Non-causal THD at D256 (also run under compute-sanitizer memcheck): two 65-token requests leave partial query
    tiles, whose lanes past a request's length read inside the exact (B, 1, S_q, W) mask; the rows store the dense
    padded rows' bytes."""
    d = 256
    reqs = _problem(dtype, d, (65, 65))
    kw = dict(causal=False, key_mask=_tree_key_mask)
    reference = _dense(reqs, _full(reqs), d, dtype, **kw).launch()
    run = _thd(reqs, _full(reqs), d, dtype, **kw)
    assert run.out["key_mask"].is_contiguous() and run.out["key_mask"].shape[2] == 65
    for plan in run.plans:
        assert run.g.get_plan_name_at_index(plan).startswith(LOOKAHEAD + "[")
        _assert_rows_equal(reference, run.launch(plan), f"plan {run.g.get_plan_name_at_index(plan)}")


@pytest.mark.L0
@pytest.mark.skipif(_SM not in (100, 103), reason="key_mask is served by the SM100 / SM103 class")
@pytest.mark.parametrize("d", [128, 256])
def test_key_mask_declines_fp8_kv(d):
    """key_mask serves half K/V only: an FP8 K/V graph that binds one gets no plan from the note, dense or THD."""
    dtype = torch.bfloat16
    reqs = _problem(dtype, d, (300, 64), kv_dtype=torch.float8_e4m3fn)
    for build in (_dense, _thd):
        with pytest.raises(cudnn.cudnnGraphNotSupportedError):
            build(reqs, _full(reqs), d, dtype, page=16, key_mask=_tree_key_mask)


@pytest.mark.L0
@pytest.mark.skipif(_SM != 107, reason="the SM100 / SM103 class serves D256 THD key_mask on the lookahead pair")
def test_key_mask_declines_d256_thd_queries():
    """The SM107 class serves key_mask over THD queries at D64 / D128 (the single-Q placement): a D256 THD graph that
    binds one gets no plan from the note."""
    dtype, d = torch.bfloat16, 256
    reqs = _problem(dtype, d, (300, 64))
    with pytest.raises(cudnn.cudnnGraphNotSupportedError):
        _thd(reqs, _full(reqs), d, dtype, page=16, key_mask=_tree_key_mask)


@pytest.mark.L0
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("note", [False, True])
def test_key_mask_has_no_other_engine(note):
    """key_mask is served by the SM100 / SM103 / SM107 batch-invariant rows only: without the note, or on any other
    architecture, the graph gets no plan (the backend has no field for it), rather than a plan that drops the mask."""
    if note and _SM in (100, 103, 107):
        pytest.skip("the batch-invariant rows serve this graph")
    dtype, d, s = torch.bfloat16, 128, 256
    g = _graph(dtype)
    q, k, v = (torch.randn(1, h, s, d, dtype=dtype, device="cuda") for h in (H_Q, H_KV, H_KV))
    nodes = [g.tensor_like(t) for t in (q, k, v)]
    words = torch.full((1, 1, s, s // 32), -1, dtype=torch.int32, device="cuda")
    o, _ = g.sdpa(q=nodes[0], k=nodes[1], v=nodes[2], generate_stats=True, attn_scale=1.0 / math.sqrt(d), use_causal_mask=True, key_mask=g.tensor_like(words))
    o.set_output(True)
    if note:
        g.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    g.validate()
    g.build_operation_graph()
    with pytest.raises(cudnn.cudnnGraphNotSupportedError):
        g.create_execution_plans([cudnn.heur_mode.A])
        g.check_support()


def _nvfp4_graph(case):
    """A small dense FP4_E2M1 K / V graph, well formed except for what ``case`` breaks."""
    d, s_kv = 128, 64
    fp4, e4m3, f32 = cudnn.data_type.FP4_E2M1, cudnn.data_type.FP8_E4M3, cudnn.data_type.FLOAT
    kv_io = cudnn.data_type.FP8_E4M3 if case.startswith("fp8_kv") else fp4
    g = _graph(torch.bfloat16)
    q = g.tensor(dim=[2, H_Q, 64, d], stride=[64 * H_Q * d, d, H_Q * d, 1], data_type=cudnn.data_type.BFLOAT16)
    k, v = (g.tensor(dim=[2, H_KV, s_kv, d], stride=[s_kv * H_KV * d, d, H_KV * d, 1], data_type=kv_io) for _ in range(2))
    ds = d // 16
    sf = dict(dim=[2, H_KV, s_kv, ds], stride=[s_kv * H_KV * ds, ds, H_KV * ds, 1], data_type=e4m3)
    # An interleaved view: the right dims, every other byte of a twice-as-wide buffer.
    strided = dict(sf, stride=[2 * s_kv * H_KV * ds, 2 * ds, 2 * H_KV * ds, 2])
    bdsc_k = g.tensor(**{"block_descale_fp32": dict(sf, data_type=f32), "block_descale_k_strided": strided}.get(case, sf))
    backward = dict(sf, stride=[s_kv * H_KV * ds, ds, -H_KV * ds, 1])  # rows step down from the base
    bdsc_v = g.tensor(
        **{"block_descale_dims": dict(sf, dim=[2, H_KV, s_kv, d // 32]), "block_descale_v_strided": strided, "block_descale_v_backward": backward}.get(case, sf)
    )
    host = dict(dim=[1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=f32, is_pass_by_value=True)
    kw = dict(descale_k=g.tensor(**host), descale_v=g.tensor(**host), block_descale_k=bdsc_k, block_descale_v=bdsc_v)
    if case == "missing_descale_k":
        kw.pop("descale_k")
    if case == "missing_block_descale_v":
        kw.pop("block_descale_v")
    if case in ("fp8_kv_layout", "swizzle_dense", "bad_layout"):
        kw = dict(descale_k=kw["descale_k"], descale_v=kw["descale_v"]) if case == "fp8_kv_layout" else kw
        kw["block_descale_v_layout"] = "swizzle4" if case == "bad_layout" else "token_swizzle_4"
    if case == "key_mask":
        kw["key_mask"] = g.tensor(dim=[2, 1, 64, 4], stride=[256, 256, 4, 1], data_type=cudnn.data_type.INT32)
    o, st = g.sdpa(q=q, k=k, v=v, generate_stats=True, attn_scale=d**-0.5, use_causal_mask=True, **kw)
    o.set_output(True).set_dim([2, H_Q, 64, d]).set_stride([64 * H_Q * d, d, H_Q * d, 1]).set_data_type(cudnn.data_type.BFLOAT16)
    st.set_output(True).set_dim([2, H_Q, 64, 1]).set_stride([64 * H_Q, 64, 1, 1]).set_data_type(cudnn.data_type.FLOAT)
    g.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    return g


_NVFP4_REFUSALS = {
    "fp8_kv_block_descale": "block_descale_k",
    "fp8_kv_layout": "block_descale_v_layout",
    "missing_descale_k": "descale_k",
    "missing_block_descale_v": "block_descale_v",
    "block_descale_fp32": "block_descale_k",
    "block_descale_dims": "block_descale_v",
    "block_descale_k_strided": "block_descale_k",
    "block_descale_v_strided": "block_descale_v",
    "block_descale_v_backward": "block_descale_v",
    "swizzle_dense": "block_descale_v_layout",
    "bad_layout": "block_descale_v_layout",
}


@pytest.mark.L0
@pytest.mark.skipif(128 not in NVFP4_KV_DIMS, reason="the class takes low-bit K/V on SM90 / SM100 / SM103 / SM107")
@pytest.mark.parametrize("case", sorted(_NVFP4_REFUSALS))
def test_nvfp4_kv_contract_refused(case):
    """FP4_E2M1 K / V need both per-tensor descales and E4M3 block scales shaped like K / V with D -> D / 16 and a
    contiguous scale axis; block scales and their layout apply to FP4 K / V only, and the 4-token swizzle to paged caches only."""
    g = _nvfp4_graph(case)
    with pytest.raises(Exception, match=_NVFP4_REFUSALS[case]):
        g.validate()
        g.build_operation_graph()
        g.create_execution_plans([cudnn.heur_mode.A])
        g.check_support()


class _ClaimsDevice:
    """A scale buffer described by torch-style metadata whose ``device`` names CUDA device ``index``."""

    def __init__(self, tensor, index):
        self.storage, self.shape, self.dtype = tensor, tensor.shape, tensor.dtype
        self.device = types.SimpleNamespace(type="cuda", index=index)

    def data_ptr(self):
        return self.storage.data_ptr()

    def stride(self):
        return self.storage.stride()


@pytest.mark.L0
@pytest.mark.skipif(128 not in NVFP4_KV_DIMS, reason="the class takes low-bit K/V on SM90 / SM100 / SM103 / SM107")
@pytest.mark.parametrize("side", ["block_descale_k", "block_descale_v"])
def test_nvfp4_kv_block_scales_on_another_device_refused(side):
    """A block-scale buffer whose producer names another CUDA device is refused at execute, naming the operand; the
    native binders take these addresses raw."""
    reqs = _nvfp4_problem(128, lengths=(70, 3))
    run = _nvfp4_dense(reqs, _full(reqs), 128)
    scales = [key for key, buf in run.vp.items() if isinstance(buf, torch.Tensor) and buf.dtype == torch.float8_e4m3fn]
    assert len(scales) == 2
    key = scales[side == "block_descale_v"]
    here = torch.cuda.current_device()
    run.vp[key] = _ClaimsDevice(run.vp[key], here)
    run.launch()
    run.vp[key] = _ClaimsDevice(run.vp[key].storage, here + 1)
    with pytest.raises(ValueError, match=f"{side} must be on CUDA device {here}"):
        run.launch()


@pytest.mark.L0
@pytest.mark.skipif(128 not in NVFP4_KV_DIMS, reason="the class takes low-bit K/V on SM90 / SM100 / SM103 / SM107")
def test_nvfp4_kv_with_key_mask_gets_no_plan():
    """key_mask serves half K/V only: an FP4_E2M1 K / V graph that binds one is declined while plans are ranked."""
    g = _nvfp4_graph("key_mask")
    g.validate()
    g.build_operation_graph()
    with pytest.raises(cudnn.cudnnGraphNotSupportedError):
        g.create_execution_plans([cudnn.heur_mode.A])
        g.check_support()


@pytest.mark.L0
@pytest.mark.skipif(128 not in FP8_KV_DIMS, reason="the class takes FP8 K/V on SM90 / SM100 / SM103 / SM107")
@pytest.mark.parametrize("value", [0.0, -1.0, float("inf")], ids=["zero", "negative", "inf"])
def test_fp8_kv_descale_value_refused_at_execute(value):
    """A descale that is not positive and finite is refused at execute, naming the operand."""
    dtype, d = torch.bfloat16, 128
    reqs = _problem(dtype, d, lengths=(70, 3), kv_dtype=torch.float8_e4m3fn)
    run = _dense(reqs, _full(reqs), d, dtype, descale=_DESCALE)
    _descale_bufs(run)[1].fill_(value)
    with pytest.raises(ValueError, match="descale_v"):
        run.launch()


# NVFP4 K / V: packed e2m1 (element 2i in the low nibble of byte i), one E4M3 scale per 16 elements along D, and the
# per-tensor descales. Every byte the graph does not address (a row past a sequence's length, a spare page) is random
# e2m1 code under a NaN scale, so a stray read shows up in O.
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E4M3_NAN = 0x7F


def _nvfp4_problem(d, lengths=LENGTHS, seed=4321):
    """Per request (Q, K, V) where K and V are ``(packed [n, H_kv, D/2] uint8, scales [n, H_kv, D/16] uint8, dequantized
    [n, H_kv, D] float32)``."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    lut = torch.tensor(_E2M1, device="cuda")

    def kv(n):
        packed = torch.randint(0, 256, (n, H_KV, d // 2), generator=gen, device="cuda", dtype=torch.uint8)
        sf = (torch.rand(n, H_KV, d // 16, generator=gen, device="cuda") * 0.9 + 0.1).to(torch.float8_e4m3fn)
        nib = torch.stack([(packed & 0xF).long(), (packed >> 4).long()], dim=-1).flatten(-2)
        deq = lut[nib & 7] * torch.where(nib >= 8, -1.0, 1.0) * sf.float().repeat_interleave(16, dim=-1)
        return packed, sf.view(torch.uint8), deq

    return [((torch.randn(n, H_Q, d, generator=gen, device="cuda") * 0.5).to(torch.bfloat16), kv(n), kv(n)) for n in lengths]


def _swizzle_sf(pool):
    """FlashInfer's 4-token in-page block-scale swizzle of a ``[pages, H_kv, page, D/16]`` pool: logical (token, block)
    lands at token ``(token // 4) * 4 + block // per`` and block ``(block % per) * 4 + token % 4``, ``per = D / 64``."""
    page, nb = pool.shape[2], pool.shape[3]
    per = nb // 4
    tok = torch.arange(page, device=pool.device).view(page, 1).expand(page, nb)
    blk = torch.arange(nb, device=pool.device).view(1, nb).expand(page, nb)
    out = torch.empty_like(pool)
    out[:, :, ((tok // 4) * 4 + blk // per).flatten(), ((blk % per) * 4 + tok % 4).flatten()] = pool[:, :, tok.flatten(), blk.flatten()]
    return out


def _poisoned(shape, gen, scales):
    if scales:
        return torch.full(shape, _E4M3_NAN, dtype=torch.uint8, device="cuda")
    return torch.randint(0, 256, shape, generator=gen, dtype=torch.uint8).cuda()


def _nvfp4_dense(
    reqs,
    segments,
    d,
    page=None,
    swizzle=False,
    descale=_DESCALE,
    bi=True,
    thd=False,
    window=None,
    nan_before_window=False,
    dtype=torch.bfloat16,
    sf_offset=(),
    gaps=(0, 0, 0),
    kv_pitch=1,
):
    """Dense padded Q over dense padded or paged NVFP4 K / V (``swizzle``: V scales in the 4-token in-page layout);
    ``thd``: ragged Q, O and Stats instead, over paged or ragged K / V. Ragged K / V and their block scales share one
    offset tensor per port; ``gaps`` puts the Q, K and V sequences that many poisoned tokens apart, ``kv_pitch`` declares
    ragged K / V with that many times their row as token stride. ``nan_before_window``: the pages wholly before the first
    key a segment's first query row sees under ``window`` keep their poison (NaN scales), as recycled pages would.
    ``sf_offset``: the operands (``"k"`` / ``"v"``) whose block-scale pool starts one byte into its allocation."""
    fp4, e4m3 = cudnn.data_type.FP4_E2M1, cudnn.data_type.FP8_E4M3
    g, vp = _graph(dtype), {}
    gen = torch.Generator().manual_seed(99)
    b = len(segments)
    q_lens = [kv - lo for _, lo, kv in segments]
    kv_lens = [kv for _, _, kv in segments]
    s_q, s_kv = max(q_lens), max(kv_lens)
    if thd:
        starts_q = _starts(q_lens, gaps[0])
        q = g.tensor(dim=[b, H_Q, s_q, d], stride=[s_q * H_Q * d, d, H_Q * d, 1], data_type=_io(dtype))
        _ragged(g, q, H_Q * d, starts_q, vp)
        vp[q] = _store([reqs[r][0][lo:kv] for r, lo, kv in segments], starts_q, gaps[0])
    else:
        q_store = torch.full((b, H_Q, s_q, d), float("nan"), dtype=dtype, device="cuda")
        for i, (r, lo, kv) in enumerate(segments):
            q_store[i, :, : kv - lo] = reqs[r][0][lo:kv].transpose(0, 1)
        q = g.tensor_like(q_store)
        vp[q] = q_store
    paging = {}
    if page is None:
        rows, fill = (b, s_kv), lambda store, i, n, x: store[i, :, :n].copy_(x[:n].transpose(0, 1))
        sources = [(i, r, n) for i, (r, _, n) in enumerate(segments)]
    else:
        max_pages = max(-(-kv // page) for kv in kv_lens)
        count = sum(-(-kv // page) for kv in kv_lens) + 3
        order = torch.randperm(count, generator=gen).tolist()
        table = torch.full((b, 1, max_pages, 1), count - 1, dtype=torch.int32)
        sources, used = [], 0
        for i, (r, q_lo, kv) in enumerate(segments):
            for p in range(-(-kv // page)):
                table[i, 0, p, 0] = order[used]
                if not (nan_before_window and min(kv, (p + 1) * page) <= q_lo - window + 1):
                    sources.append((order[used], r, (p * page, min(kv, (p + 1) * page))))
                used += 1
        rows = (count, page)
        fill = lambda store, i, span, x: store[i, :, : span[1] - span[0]].copy_(x[span[0] : span[1]].transpose(0, 1))
        table = table.cuda()
        for name in ("k", "v"):
            t = g.tensor_like(table)
            vp[t] = table
            paging[f"paged_attention_{name}_table"] = t
        paging["paged_attention_max_seq_len_kv"] = max_pages * page
    nodes = {}
    for idx, name in ((1, "k"), (2, "v")):
        if thd and page is None:
            starts_kv = _starts(kv_lens, gaps[idx])
            packed = _poisoned((starts_kv[-1], H_KV, d // 2), gen, scales=False)
            sf = _poisoned((starts_kv[-1], H_KV, d // 16), gen, scales=True)
            for (r, _, n), lo in zip(segments, starts_kv):
                packed[lo : lo + n], sf[lo : lo + n] = reqs[r][idx][0][:n], reqs[r][idx][1][:n]
            if name in sf_offset:
                sf = torch.empty(sf.numel() + 16, dtype=torch.uint8, device="cuda")[1 : 1 + sf.numel()].view(sf.shape).copy_(sf)
            ts, ts_sf = H_KV * d * kv_pitch, H_KV * (d // 16)
            nodes[name] = g.tensor(dim=[b, H_KV, s_kv, d], stride=[s_kv * ts, d, ts, 1], data_type=fp4)
            nodes[f"sf_{name}"] = g.tensor(dim=[b, H_KV, s_kv, d // 16], stride=[s_kv * ts_sf, d // 16, ts_sf, 1], data_type=e4m3)
            offsets = _ragged(g, nodes[name], ts, starts_kv, vp)
            _ragged(g, nodes[f"sf_{name}"], ts_sf, starts_kv, vp, share=offsets)
            vp[nodes[name]], vp[nodes[f"sf_{name}"]] = packed, sf.view(torch.float8_e4m3fn)
            continue
        packed = _poisoned((rows[0], H_KV, rows[1], d // 2), gen, scales=False)
        sf = _poisoned((rows[0], H_KV, rows[1], d // 16), gen, scales=True)
        for i, r, span in sources:
            fill(packed, i, span, reqs[r][idx][0])
            fill(sf, i, span, reqs[r][idx][1])
            if not bi:
                sf[i, :, (span if page is None else span[1] - span[0]) :] = 0
        if swizzle and name == "v":
            sf = _swizzle_sf(sf)
        if name in sf_offset:
            sf = torch.empty(sf.numel() + 16, dtype=torch.uint8, device="cuda")[1 : 1 + sf.numel()].view(sf.shape).copy_(sf)
        nodes[name] = g.tensor(dim=[rows[0], H_KV, rows[1], d], stride=[H_KV * rows[1] * d, rows[1] * d, d, 1], data_type=fp4)
        nodes[f"sf_{name}"] = g.tensor(dim=list(sf.shape), stride=list(sf.stride()), data_type=e4m3)
        vp[nodes[name]], vp[nodes[f"sf_{name}"]] = packed, sf.view(torch.float8_e4m3fn)
    ql, kl = _lengths(g, q_lens, vp), _lengths(g, kv_lens, vp)
    kw = dict(_descales(g, vp, descale), block_descale_k=nodes["sf_k"], block_descale_v=nodes["sf_v"])
    if swizzle:
        kw["block_descale_v_layout"] = "token_swizzle_4"
    o, st = _sdpa(g, q, nodes["k"], nodes["v"], ql, kl, d, window=window, descales=kw, **paging)
    if thd:
        out = {"o": torch.empty(starts_q[-1], H_Q, d, dtype=dtype, device="cuda"), "stats": torch.empty(starts_q[-1], H_Q, dtype=torch.float32, device="cuda")}
        o.set_output(True).set_dim([b, H_Q, s_q, d]).set_stride([s_q * H_Q * d, d, H_Q * d, 1])
        _ragged(g, o, H_Q * d, starts_q, vp)
        st.set_output(True).set_dim([b, H_Q, s_q, 1]).set_stride([s_q * H_Q, 1, H_Q, 1]).set_data_type(cudnn.data_type.FLOAT)
        _ragged(g, st, H_Q, starts_q, vp)
        out["row"] = lambda i, j: (out["o"][starts_q[i] + j], out["stats"][starts_q[i] + j])
    else:
        out = {"o": torch.empty(b, H_Q, s_q, d, dtype=dtype, device="cuda"), "stats": torch.empty(b, H_Q, s_q, 1, dtype=torch.float32, device="cuda")}
        o.set_output(True).set_dim(list(out["o"].shape)).set_stride(list(out["o"].stride()))
        st.set_output(True).set_dim(list(out["stats"].shape)).set_stride(list(out["stats"].stride())).set_data_type(cudnn.data_type.FLOAT)
        out["row"] = lambda i, j: (out["o"][i, :, j], out["stats"][i, :, j, 0])
    vp[o], vp[st] = out["o"], out["stats"]
    return _Run(g, vp, out, segments, _plans(g, bi))


def _nvfp4_exact(reqs, d, descale=_DESCALE):
    dk, dv = descale
    return _reference([(q, k[2].double() * dk, v[2].double() * dv) for q, k, v in reqs], d)


def _assert_close_to(exact, rows, label, dv=_DESCALE[1]):
    worst_o = _worst((o.double() - exact[key][0]).abs().max().item() for key, (o, _) in rows.items()) / dv
    worst_lse = _worst((st.double() - exact[key][1]).abs().max().item() for key, (_, st) in rows.items())
    assert worst_o < 2e-2 and worst_lse < 1e-4, (label, worst_o, worst_lse)


@pytest.mark.L0
@pytest.mark.skipif(128 not in NVFP4_KV_DIMS, reason="the class takes low-bit K/V on SM90 / SM100 / SM103 / SM107")
@pytest.mark.parametrize("d", [128, 64, 256])
def test_nvfp4_kv_phases_agree(d):
    """NVFP4 K / V in the class: every phase, storage form and V-scale layout stores the dense prefill's rows bit for
    bit, within tolerance of FP64 over the dequantized, descaled K / V."""
    if d not in NVFP4_KV_DIMS:
        pytest.skip(f"the class takes NVFP4 K/V at D{d} on SM100 / SM103")
    reqs = _nvfp4_problem(d)
    reference = _nvfp4_dense(reqs, _full(reqs), d).launch()
    _assert_close_to(_nvfp4_exact(reqs, d), reference, "dense prefill")
    long_r, n = 0, reqs[0][0].shape[0]
    chunked = [(long_r, 0, 300), (long_r, 300, 512), (long_r, 512, 700), (long_r, 700, n)]
    mtp = [(long_r, 1020, 1025), (1, 513, 517), (2, 60, 64)]
    phases = {
        "dense prefill, batch reversed": _nvfp4_dense(reqs, _full(reqs)[::-1], d),
        "dense prefill over paged K/V": _nvfp4_dense(reqs, _full(reqs), d, page=16),
        "dense prefill over paged K/V, swizzled V scales": _nvfp4_dense(reqs, _full(reqs), d, page=16, swizzle=True),
        "chunked dense prefill": _nvfp4_dense(reqs, chunked, d),
        "decode over dense K/V": _nvfp4_dense(reqs, _paged_decode(reqs), d),
        "decode over paged K/V, swizzled V scales": _nvfp4_dense(reqs, _paged_decode(reqs), d, page=64, swizzle=True),
        "multi-token decode over paged K/V": _nvfp4_dense(reqs, mtp, d, page=8, swizzle=True),
    }
    if THD_Q:
        phases.update(
            {
                "THD prefill over paged K/V": _nvfp4_dense(reqs, _full(reqs), d, page=16, thd=True),
                "multi-token THD decode over paged K/V, swizzled V scales": _nvfp4_dense(reqs, mtp, d, page=8, swizzle=True, thd=True),
                "THD decode over paged K/V": _nvfp4_dense(reqs, _paged_decode(reqs), d, page=64, thd=True),
            }
        )
    if THD_Q and NVFP4_RAGGED_KV:
        phases.update(
            {
                "THD prefill over ragged K/V": _nvfp4_dense(reqs, _full(reqs), d, thd=True),
                "THD prefill over ragged K/V at independent origins": _nvfp4_dense(reqs, _full(reqs)[::-1], d, thd=True, gaps=(3, 2, 5), sf_offset=("v",)),
                "chunked THD prefill over ragged K/V": _nvfp4_dense(reqs, [(0, 0, 300), (1, 0, 200), (0, 300, n), (2, 0, 64)], d, thd=True),
                "THD decode over ragged K/V": _nvfp4_dense(reqs, _paged_decode(reqs), d, thd=True, gaps=(0, 1, 0)),
            }
        )
    for label, run in phases.items():
        assert not any(run.g.get_plan_name_at_index(p).startswith(QUAD) for p in run.plans), label
        for plan in run.plans:
            _assert_rows_equal(reference, run.launch(plan), f"{label}, plan {run.g.get_plan_name_at_index(plan)}")


@pytest.mark.L0
@pytest.mark.skipif(128 not in NVFP4_KV_DIMS, reason="the class takes low-bit K/V on SM90 / SM100 / SM103 / SM107")
@pytest.mark.parametrize("d, dtype", [(64, torch.float16), (128, torch.bfloat16), (256, torch.float16)])
def test_nvfp4_kv_decodes_every_code_and_scale(d, dtype):
    """One visible key under zero Q and K and unit descales: O is the decoded V exactly and Stats is 0. The V blocks hold
    all 16 E2M1 codes under every positive finite E4M3 scale, from the smallest subnormal to 448."""
    if d not in NVFP4_KV_DIMS:
        pytest.skip(f"the class takes NVFP4 K/V at D{d} on SM100 / SM103")
    lut = torch.tensor(_E2M1, device="cuda")
    codes = torch.arange(16, device="cuda")
    block = (codes[0::2] | (codes[1::2] << 4)).to(torch.uint8)
    blocks_per_key = H_KV * d // 16
    n_req = -(-126 // blocks_per_key)
    scales = (torch.arange(n_req * blocks_per_key, device="cuda") % 126 + 1).to(torch.uint8).view(n_req, 1, H_KV, d // 16)
    value = lut[codes & 7] * torch.where(codes >= 8, -1.0, 1.0)
    reqs = []
    for r in range(n_req):
        sf = scales[r]
        deq = value.repeat(H_KV, d // 16).view(1, H_KV, d) * sf.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=-1)
        k = (torch.zeros(1, H_KV, d // 2, dtype=torch.uint8, device="cuda"), torch.full_like(sf, 0x38), torch.zeros(1, H_KV, d, device="cuda"))
        v = (block.repeat(H_KV, d // 16).view(1, H_KV, d // 2), sf, deq)
        reqs.append((torch.zeros(1, H_Q, d, dtype=dtype, device="cuda"), k, v))
    run = _nvfp4_dense(reqs, _full(reqs), d, descale=(1.0, 1.0), dtype=dtype)
    for plan in run.plans:
        for (r, _), (o, st) in run.launch(plan).items():
            expected = reqs[r][2][2][0].repeat_interleave(H_Q // H_KV, 0).to(dtype)
            assert torch.equal(o, expected), (plan, r, (o.float() - expected.float()).abs().max().item())
            assert torch.equal(st, torch.zeros_like(st)), (plan, r)


def _low_bit_window_runs(fmt, d, page, chunked=False):
    """{phase: (run over dense K / V, run over paged K / V whose pages wholly before each window hold NaN)} for one
    low-bit format under a left window; ``chunked`` adds a chunked prefill phase."""
    window = 200
    if fmt == "nvfp4":
        reqs = _nvfp4_problem(d)
        build = lambda segs, pg: _nvfp4_dense(reqs, segs, d, page=pg, window=window, nan_before_window=pg is not None)
    else:
        reqs = _th_problem(d) if fmt == "fp8_per_key" else _problem(torch.bfloat16, d, kv_dtype=torch.float8_e4m3fn)
        descale = None if fmt == "fp8_per_key" else _DESCALE
        build = lambda segs, pg: _dense(reqs, segs, d, torch.bfloat16, window=window, page=pg, descale=descale, nan_before_window=pg is not None)
    n = reqs[0][0].shape[0]
    steps = {"decode": [(0, p, p + 1) for p in (511, 512, n - 1)] + [(1, 516, 517)], "multi-token decode": [(0, n - 4, n), (1, 513, 517)]}
    if chunked:
        steps["chunked prefill"] = [(0, n - 400, n), (1, 317, 517)]
    return {phase: (build(segs, None), build(segs, page)) for phase, segs in steps.items()}


@pytest.mark.L0
@pytest.mark.skipif(_SM not in (100, 103) or 256 not in FP8_KV_DIMS, reason="the lookahead pair copies low-bit pages below one TMA box on SM100 / SM103")
@pytest.mark.parametrize("fmt, page", [("fp8", 1), ("fp8_per_key", 1), ("nvfp4", 1), ("nvfp4", 2)])
def test_low_bit_kv_d256_copied_pages_skip_pages_before_the_window(fmt, page):
    """Low-bit K / V at D256 over pages whose one-page TMA box would span less than 128 bytes (FP8: page 1, NVFP4: pages 1
    and 2), where the lookahead pair's TMA warp copies the raw tile with cp.async, under a left window: the pages wholly
    before each segment's window hold NaN (codes and scales) and are copied as zeros, so every offered plan stores the
    bytes the dense K / V rows store, for decode and multi-token decode on the swap-AB placement and chunked prefill on the
    lookahead pair."""
    for phase, (dense, paged) in _low_bit_window_runs(fmt, 256, page, chunked=True).items():
        reference = dense.launch()
        assert paged.plans, f"{phase}: no plan at page {page}"
        names = [paged.g.get_plan_name_at_index(plan) for plan in paged.plans]
        assert any(name.startswith(LOOKAHEAD if phase == "chunked prefill" else SWAP) for name in names), (phase, names)
        for plan, name in zip(paged.plans, names):
            _assert_rows_equal(reference, paged.launch(plan), f"{fmt}, {phase}, page {page}, plan {name}")


@pytest.mark.L0
@pytest.mark.skipif(128 not in FP8_KV_DIMS, reason="the class takes FP8 K/V on SM90 / SM100 / SM103 / SM107")
@pytest.mark.parametrize("page", [16, 64])
@pytest.mark.parametrize("fmt, d", [("fp8", 128), ("fp8_per_key", 128), ("fp8_per_key", 256), ("nvfp4", 128), ("nvfp4", 256)])
def test_low_bit_kv_skips_pages_before_the_window(fmt, d, page):
    """Low-bit K / V under a left window: the pages wholly before each segment's window hold NaN (codes and scales),
    and every offered plan stores the bytes the dense K / V rows store. A masked key gets P = +0, but 0 * a NaN read
    from such a page (a raw value or its scale) would still reach O."""
    if fmt == "nvfp4" and d not in NVFP4_KV_DIMS or fmt == "fp8_per_key" and d not in TH_KV_DIMS:
        pytest.skip(f"the class takes {fmt} K/V at D{d} on SM90 / SM100 / SM103")
    for phase, (dense, paged) in _low_bit_window_runs(fmt, d, page).items():
        reference = dense.launch()
        assert paged.plans, f"{phase}: no plan at page {page}"
        for plan in paged.plans:
            _assert_rows_equal(reference, paged.launch(plan), f"{fmt} {phase}, page {page}, plan {paged.g.get_plan_name_at_index(plan)}")


@pytest.mark.L0
@pytest.mark.skipif(128 not in LOW_BIT_EXT_DIMS, reason="low-bit K/V without the note runs on the SM100 / SM103 single-Q row")
def test_nvfp4_kv_default_heuristics_numerics():
    """Without the note, the plans that take NVFP4 K / V (the single-Q row) agree with FP64; the descales are read at
    every execute."""
    d = 128
    reqs = _nvfp4_problem(d)
    exact = _nvfp4_exact(reqs, d)
    for label, run in (
        ("dense prefill", _nvfp4_dense(reqs, _full(reqs), d, bi=False)),
        ("paged decode, swizzled V scales", _nvfp4_dense(reqs, _paged_decode(reqs), d, page=64, swizzle=True, bi=False)),
    ):
        for plan in run.plans:
            _assert_close_to(exact, run.launch(plan), f"{label}, plan {run.g.get_plan_name_at_index(plan)}")
    rebound = (0.8, 0.6)
    for buf, value in zip(_descale_bufs(run), rebound):
        buf.fill_(value)
    _assert_close_to(_nvfp4_exact(reqs, d, rebound), run.launch(), "rebound descales", dv=rebound[1])


# FP8 K / V with per-(token, KV head) FP32 scales (``descale_k`` / ``descale_v`` shaped like K / V with D -> 1): the score
# of key k is mul(s_k, ks_k) before the mask and the max, its PV operand cvt(mul(p_k, vs_k)), and l sums the unscaled
# p_k. Scale rows the graph does not address (past a sequence's length, a spare page) are NaN.


# The largest per-key scale _th_problem draws: O errors are measured relative to it, as the per-tensor tests divide by dv.
_TH_MAX = 4 * 1.0123


def _th_problem(d, kv_dtype=torch.float8_e4m3fn, unit=False, seed=2468, lengths=LENGTHS):
    """``_problem``'s requests plus per-key K and V scales ``[n, H_kv, 1]`` FP32 (spread over 2^-2 .. 2^2, not powers of two)."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    out = []
    for q, k, v in _problem(torch.bfloat16, d, lengths=lengths, kv_dtype=kv_dtype):
        n = q.shape[0]
        scales = [
            torch.ones(n, H_KV, 1, device="cuda") if unit else torch.exp2((torch.rand(n, H_KV, 1, generator=gen, device="cuda") * 4 - 2).cpu()).cuda() * 1.0123
            for _ in range(2)
        ]
        out.append((q, k, v, *scales))
    return out


def _th_exact(reqs, d):
    return _reference([(q, k.double() * ks.double(), v.double() * vs.double()) for q, k, v, ks, vs in reqs], d)


@pytest.mark.L0
@pytest.mark.skipif(128 not in TH_KV_DIMS, reason="the class takes per-key FP8 K/V scales on SM90 / SM100 / SM103 / SM107")
@pytest.mark.parametrize(
    "d,kv_dtype", [(128, torch.float8_e4m3fn), (64, torch.float8_e5m2), (256, torch.float8_e4m3fn)], ids=["d128-e4m3", "d64-e5m2", "d256-e4m3"]
)
def test_fp8_kv_token_head_scales_phases_agree(d, kv_dtype):
    """Per-key K / V scales in the class: every phase, storage form and plan stores the dense prefill's rows bit for bit,
    within tolerance of FP64 over the scaled K / V."""
    if d not in TH_KV_DIMS:
        pytest.skip(f"the class takes per-key scales at D{d} on SM100 / SM103")
    dtype = torch.bfloat16
    reqs = _th_problem(d, kv_dtype)
    reference = _dense(reqs, _full(reqs), d, dtype).launch()
    _assert_close_to(_th_exact(reqs, d), reference, "dense prefill", dv=_TH_MAX)
    n = reqs[0][0].shape[0]
    phases = {
        "dense prefill, batch reversed": _dense(reqs, _full(reqs)[::-1], d, dtype),
        "dense prefill over paged K/V": _dense(reqs, _full(reqs), d, dtype, page=16),
        "chunked dense prefill": _dense(reqs, [(0, 0, 300), (0, 300, 512), (0, 512, 700), (0, 700, n)], d, dtype),
        "decode over dense K/V": _dense(reqs, _paged_decode(reqs), d, dtype),
        "decode over paged K/V": _dense(reqs, _paged_decode(reqs), d, dtype, page=64),
        "multi-token decode over paged K/V": _dense(reqs, [(0, 1020, 1025), (1, 513, 517), (2, 60, 64)], d, dtype, page=8),
    }
    if THD_Q:
        phases.update(
            {
                "THD prefill over ragged K/V": _thd(reqs, _full(reqs), d, dtype),
                "THD prefill over ragged K/V at independent origins": _thd(reqs, _full(reqs)[::-1], d, dtype, gaps=(3, 2, 5, 1, 4)),
                "chunked THD prefill over ragged K/V": _thd(reqs, [(0, 0, 300), (1, 0, 200), (0, 300, n), (2, 0, 64)], d, dtype),
                "THD decode over ragged K/V": _thd(reqs, _paged_decode(reqs), d, dtype),
                "THD prefill over paged K/V": _thd(reqs, _full(reqs), d, dtype, page=16),
                "multi-token THD decode over paged K/V": _thd(reqs, [(0, 1020, 1025), (1, 513, 517), (2, 60, 64)], d, dtype, page=8),
                "THD decode over paged K/V": _thd(reqs, _paged_decode(reqs), d, dtype, page=64),
            }
        )
    for label, run in phases.items():
        assert not any(run.g.get_plan_name_at_index(p).startswith(QUAD) for p in run.plans), label
        for plan in run.plans:
            _assert_rows_equal(reference, run.launch(plan), f"{label}, plan {run.g.get_plan_name_at_index(plan)}")


@pytest.mark.L0
@pytest.mark.skipif(128 not in TH_KV_DIMS or not THD_Q, reason="ragged K/V with per-key scales is served on SM90 / SM100 / SM103 / SM107")
@pytest.mark.parametrize("case", ["own_offsets", "no_offsets"])
def test_fp8_kv_token_head_scales_ragged_kv_need_kv_offsets(case, monkeypatch):
    """Over ragged K / V the scales sit at K's / V's token rows, so each must carry its port's ragged offset tensor: a scale
    tensor with its own offset tensor, or with none, is refused."""
    real = _ragged

    def ragged(g, x, rows, starts, vp, share=None):
        if share is None or case == "own_offsets":
            return real(g, x, rows, starts, vp)
        return share

    monkeypatch.setattr(sys.modules[__name__], "_ragged", ragged)
    reqs = _th_problem(128)
    with pytest.raises(Exception, match="ragged offset"):
        _thd(reqs, _full(reqs), 128, torch.bfloat16)


@pytest.mark.L0
@pytest.mark.skipif(_SM != 90, reason="the SM90 stand-alone adapter")
@pytest.mark.parametrize("thd", [False, True], ids=["dense", "ragged"])
def test_fp8_kv_token_head_scales_sm90_standalone_declined(thd):
    """The SM90 stand-alone execute() binds no per-key K / V scales, so its support check declines them before compiling:
    only the graph, which binds them, admits the plan."""
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm90

    q, o = (torch.empty(1, 8, 64, 128, dtype=torch.bfloat16, device="cuda") for _ in range(2))
    k, v = (torch.empty(1, 2, 64, 128, device="cuda").to(torch.float8_e4m3fn) for _ in range(2))
    kw = dict(thd=True, cu_seq_q_lens=True, cu_seq_kv_lens=True) if thd else {}
    api = SdpaFwdDslSm90(q, k, v, o, batch_invariant=True, kv_scale_th=True, **kw)
    with pytest.raises(NotImplementedError, match="graph API"):
        api.check_support()


@pytest.mark.L0
@pytest.mark.skipif(128 not in TH_KV_DIMS or not THD_Q, reason="ragged K/V with per-key scales is served on SM90 / SM100 / SM103 / SM107")
@pytest.mark.parametrize("port", [0, 1], ids=["descale_k", "descale_v"])
def test_fp8_kv_token_head_scales_ragged_kv_undersized_refused(port):
    """A ragged scale buffer holding fewer tokens than its K / V buffer is refused at execute: the kernel reads scales at
    K's / V's token rows."""
    reqs = _th_problem(128)
    run = _thd(reqs, _full(reqs), 128, torch.bfloat16)
    scales = [n for n, t in run.vp.items() if t.dtype == torch.float32 and t.dim() == 3 and t.shape[-1] == 1]
    assert len(scales) == 2
    run.vp[scales[port]] = run.vp[scales[port]][:-64].clone()
    with pytest.raises(ValueError, match="holds"):
        run.launch()


@pytest.mark.L0
@pytest.mark.skipif(128 not in TH_KV_DIMS or not THD_Q, reason="ragged K/V with per-key scales is served on SM90 / SM100 / SM103 / SM107")
def test_fp8_kv_token_head_scales_ragged_kv_bound_stride_refused():
    """K / V declared with twice their row as token stride but bound compact are refused at execute: the scale rows follow
    the declared token units, which the bound buffer no longer has, and its scales would be counted on the wrong rows."""
    reqs = _th_problem(128)
    run = _thd(reqs, _full(reqs), 128, torch.bfloat16, kv_pitch=2)
    with pytest.raises(ValueError, match="token stride"):
        run.launch()


@pytest.mark.L0
@pytest.mark.skipif(128 not in TH_KV_DIMS or not THD_Q, reason="ragged K/V with per-key scales is served on SM90 / SM100 / SM103 / SM107")
def test_fp8_kv_token_head_scales_ragged_kv_singleton_axis_pitch_refused():
    """A (B, H, 1, D) K view whose token stride is twice the declared one is refused at execute: its sequence axis is
    one, but the binder still addresses several rows of the buffer by that stride, and the scales by the declared one."""
    reqs = _th_problem(128)
    run = _thd(reqs, _full(reqs), 128, torch.bfloat16)
    k = next(n for n, t in run.vp.items() if t.dtype == torch.float8_e4m3fn)
    store, b = run.vp[k], len(reqs)
    assert b >= 3 and store.shape[0] >= b
    t = store.shape[1] * store.shape[2]
    run.vp[k] = store.as_strided((b, store.shape[1], 1, store.shape[2]), (t, store.shape[2], 2 * t, 1))
    with pytest.raises(ValueError, match="token stride"):
        run.launch()


@pytest.mark.L0
@pytest.mark.skipif(not (THD_Q and NVFP4_RAGGED_KV), reason="ragged K/V with NVFP4 K/V is served on SM100 / SM103")
@pytest.mark.parametrize("case", ["own_offsets", "no_offsets", "undersized_k", "undersized_v", "bound_stride", "swizzle"])
def test_nvfp4_kv_ragged_kv_contract_refused(case, monkeypatch):
    """Over ragged K / V the block scales sit at K's / V's token rows: each must carry its port's ragged offset tensor,
    hold as many tokens as its K / V buffer, and K / V must bind at their declared token stride. The 4-token swizzle
    applies to paged caches only."""
    reqs = _nvfp4_problem(128)
    if case in ("own_offsets", "no_offsets"):
        real = _ragged

        def ragged(g, x, rows, starts, vp, share=None):
            if share is None or case == "own_offsets":
                return real(g, x, rows, starts, vp)
            return share

        monkeypatch.setattr(sys.modules[__name__], "_ragged", ragged)
        with pytest.raises(Exception, match="ragged offset"):
            _nvfp4_dense(reqs, _full(reqs), 128, thd=True)
        return
    if case == "swizzle":
        with pytest.raises(Exception, match="block_descale_v_layout"):
            _nvfp4_dense(reqs, _full(reqs), 128, thd=True, swizzle=True)
        return
    run = _nvfp4_dense(reqs, _full(reqs), 128, thd=True, kv_pitch=2 if case == "bound_stride" else 1)
    if case.startswith("undersized"):
        scales = [n for n, t in run.vp.items() if t.dtype == torch.float8_e4m3fn]
        assert len(scales) == 2
        port = scales[case == "undersized_v"]
        run.vp[port] = run.vp[port][:-64].clone()
    with pytest.raises(ValueError, match="token stride" if case == "bound_stride" else "holds"):
        run.launch()


class _Planned(Exception):
    """Raised by the patched ``_plans`` with the plan names the graph was offered, before any plan is built."""

    def __init__(self, names):
        super().__init__(names)
        self.names = names


@pytest.mark.L0
@pytest.mark.skipif(128 not in NVFP4_KV_DIMS or 128 not in TH_KV_DIMS, reason="the class takes low-bit K/V on SM90 / SM100 / SM103 / SM107")
@pytest.mark.parametrize("side", ["k", "v"])
@pytest.mark.parametrize("page", [None, 16], ids=["dense", "paged"])
@pytest.mark.parametrize("fmt", ["nvfp4", "token_head"])
def test_low_bit_kv_scale_offsets_refused_on_unragged_kv(fmt, page, side, monkeypatch):
    """Over dense or paged K / V, a block-scale or per-key scale tensor carrying a ragged offset tensor gets no plan: its
    rows would be bound as ragged (token origins, no declared span) while the kernel addresses them by batch or page."""
    real_sdpa = _sdpa
    attach = [False]

    def sdpa(g, q, k, v, *args, descales=None, **kw):
        if attach[0]:
            b = q.get_dim()[0]
            off = g.tensor(dim=[b + 1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.INT64)
            descales[("block_descale_" if fmt == "nvfp4" else "descale_") + side].set_ragged_offset(off).set_ragged_offset_multiplier(1)
        return real_sdpa(g, q, k, v, *args, descales=descales, **kw)

    def plans(g, bi=True):
        g.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
        g.validate()
        g.build_operation_graph()
        try:
            g.create_execution_plans([cudnn.heur_mode.A])
        except cudnn.cudnnGraphNotSupportedError as e:
            raise _Planned([]) from e
        raise _Planned([g.get_plan_name_at_index(i) for i in range(len(g.plans))])

    monkeypatch.setattr(sys.modules[__name__], "_sdpa", sdpa)
    monkeypatch.setattr(sys.modules[__name__], "_plans", plans)
    if fmt == "nvfp4":
        reqs = _nvfp4_problem(128)
        build = lambda: _nvfp4_dense(reqs, _full(reqs), 128, page=page)
    else:
        reqs = _th_problem(128)
        build = lambda: _dense(reqs, _full(reqs), 128, torch.bfloat16, page=page)
    offered = {}
    for attach[0] in (False, True):
        with pytest.raises(_Planned) as planned:
            build()
        offered[attach[0]] = [n for n in planned.value.names if n.startswith(BI)]
    assert offered[False], "control: the graph without the offset tensor gets a plan"
    assert not offered[True], offered[True]


class _FakeTensor:
    def __init__(self, uid, dim, stride, ragged=True):
        self.uid, self.dim, self.stride, self.ragged_offset = uid, dim, stride, object() if ragged else None

    def get_uid(self):
        return self.uid

    def get_dim(self):
        return self.dim

    def get_stride(self):
        return self.stride


class _FakePack:
    """Observed buffer facts of a ragged-K/V call, without device memory: ``nbytes`` and the K / V (T, H, D) geometry."""

    def __init__(self, nbytes, kv_geometry):
        self.device, self._bytes, self._kv = 0, nbytes, kv_geometry
        self.native = self

    def pointer(self, i):
        return 1 << 20

    def observed_device(self, i):
        return 2, 0

    def observed_bytes(self, i):
        return self._bytes[i]

    def shape(self, i):
        return self._kv[i][0]

    def stride(self, i):
        return self._kv[i][1]


@pytest.mark.L0
@pytest.mark.parametrize("per_key", [False, True], ids=["nvfp4", "token_head"])
def test_ragged_kv_scale_rows_bounded(per_key):
    """Ragged side scales are staged at row (token origin + key) in 32-bit arithmetic: a K / V buffer whose rows, plus a
    tile of dead keys, would reach 2^31 scale elements is refused per side at execute; one row less is accepted."""
    from cudnn.sdpa.fwd.prepared import KvBlockScales, _SCALE_ROW_LIMIT, _SCALE_ROW_SLACK

    d = 64
    w, kv_bytes = (1, d) if per_key else (d // 16, d // 2)  # scale elements and K / V bytes per token (one KV head)
    itemsize = 4 if per_key else 1
    sf = [_FakeTensor(10 + p, [2, 1, 8, w], [8 * w, w, w, 1]) for p in range(2)]
    kv = [_FakeTensor(20 + p, [2, 1, 8, d], [8 * d, d, d, 1]) for p in range(2)]
    scales = KvBlockScales(sf[0], sf[1], per_key=per_key, kv=kv)
    scales.prepare(lambda uid: uid)
    largest = (_SCALE_ROW_LIMIT - w) // w - _SCALE_ROW_SLACK  # the most K / V tokens whose scale rows stay addressable

    def read(k_tokens, v_tokens):
        tokens = {20: k_tokens, 21: v_tokens}
        nbytes = {10: k_tokens * w * itemsize, 11: v_tokens * w * itemsize, 20: k_tokens * kv_bytes, 21: v_tokens * kv_bytes}
        geometry = {u: ((t, 1, kv_bytes), (kv_bytes, kv_bytes, 1)) for u, t in tokens.items()}
        return scales.read(_FakePack(nbytes, geometry))

    assert len(read(largest, 64)) == 4
    for k_tokens, v_tokens in ((largest + 1, 64), (64, largest + 1)):
        with pytest.raises(ValueError, match="2\\^31"):
            read(k_tokens, v_tokens)


@pytest.mark.L0
@pytest.mark.skipif(128 not in TH_KV_DIMS, reason="the class takes per-key FP8 K/V scales on SM90 / SM100 / SM103 / SM107")
@pytest.mark.parametrize("d", [128, 256])
def test_fp8_kv_unit_token_head_scales_keep_the_bits(d):
    """Per-key scales of 1 store, plan for plan, the bits of the same FP8 graph without scales (both multiplies are
    identities and the chain is otherwise the FP8 class's)."""
    if d not in TH_KV_DIMS:
        pytest.skip(f"the class takes per-key scales at D{d} on SM100 / SM103")
    dtype = torch.bfloat16
    reqs = _th_problem(d, unit=True)
    for label, segments, page in (("dense prefill", _full(reqs), None), ("paged decode", _paged_decode(reqs), 64)):
        plain = _dense([r[:3] for r in reqs], segments, d, dtype, page=page)
        unit = _dense(reqs, segments, d, dtype, page=page)
        plain_plans = {_plan_key(plain, p): p for p in plain.plans}
        compared = 0
        for plan in unit.plans:
            key = _plan_key(unit, plan)
            if key in plain_plans:
                _assert_rows_equal(plain.launch(plain_plans[key]), unit.launch(plan), f"{label}, plan {key[0]}")
                compared += 1
        assert compared, (label, [_plan_key(unit, p) for p in unit.plans])


@pytest.mark.L0
@pytest.mark.skipif(128 not in LOW_BIT_EXT_DIMS, reason="per-key FP8 K/V scales without the note run on the SM100 / SM103 single-Q row")
def test_fp8_kv_token_head_scales_default_heuristics_numerics():
    """Without the note, the plans that take per-key scales (the single-Q row) agree with FP64 over the scaled K / V."""
    dtype, d = torch.bfloat16, 128
    reqs = _th_problem(d)
    exact = _th_exact(reqs, d)
    for label, run in (
        ("dense prefill", _dense(reqs, _full(reqs), d, dtype, bi=False)),
        ("paged decode", _dense(reqs, _paged_decode(reqs), d, dtype, page=64, bi=False)),
    ):
        for plan in run.plans:
            _assert_close_to(exact, run.launch(plan), f"{label}, plan {run.g.get_plan_name_at_index(plan)}", dv=_TH_MAX)


def _th_graph(case):
    """A small dense FP8 K / V graph with per-key scales, well formed except for what ``case`` breaks."""
    d, s_kv = 128, 64
    f32 = cudnn.data_type.FLOAT
    kv_io = cudnn.data_type.FP4_E2M1 if case == "nvfp4_kv" else cudnn.data_type.FP8_E4M3
    g = _graph(torch.bfloat16)
    q = g.tensor(dim=[2, H_Q, 64, d], stride=[64 * H_Q * d, d, H_Q * d, 1], data_type=cudnn.data_type.BFLOAT16)
    k, v = (g.tensor(dim=[2, H_KV, s_kv, d], stride=[s_kv * H_KV * d, d, H_KV * d, 1], data_type=kv_io) for _ in range(2))
    th = dict(dim=[2, H_KV, s_kv, 1], stride=[s_kv * H_KV, 1, H_KV, 1], data_type=f32)
    kw = dict(descale_k=g.tensor(**th), descale_v=g.tensor(**th))
    if case == "k_only":
        kw.pop("descale_v")
    elif case == "mixed_granularity":
        kw["descale_v"] = g.tensor(dim=[1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=f32, is_pass_by_value=True)
    elif case == "bad_dims":
        kw["descale_v"] = g.tensor(**dict(th, dim=[2, H_KV, s_kv, 2], stride=[s_kv * H_KV * 2, 2, H_KV * 2, 1]))
    elif case == "half_scales":
        kw["descale_k"] = g.tensor(**dict(th, data_type=cudnn.data_type.BFLOAT16))
    elif case == "backward_rows":
        kw["descale_v"] = g.tensor(**dict(th, stride=[s_kv * H_KV, 1, -H_KV, 1]))
    elif case == "nvfp4_kv":
        e4m3, ds = cudnn.data_type.FP8_E4M3, d // 16
        sf = dict(dim=[2, H_KV, s_kv, ds], stride=[s_kv * H_KV * ds, ds, H_KV * ds, 1], data_type=e4m3)
        kw.update(block_descale_k=g.tensor(**sf), block_descale_v=g.tensor(**sf))
    o, st = g.sdpa(q=q, k=k, v=v, generate_stats=True, attn_scale=d**-0.5, use_causal_mask=True, **kw)
    o.set_output(True).set_dim([2, H_Q, 64, d]).set_stride([64 * H_Q * d, d, H_Q * d, 1]).set_data_type(cudnn.data_type.BFLOAT16)
    st.set_output(True).set_dim([2, H_Q, 64, 1]).set_stride([64 * H_Q, 64, 1, 1]).set_data_type(cudnn.data_type.FLOAT)
    g.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    return g


_TH_REFUSALS = {
    "k_only": "descale_k / descale_v",
    "mixed_granularity": "descale_k / descale_v",
    "bad_dims": "descale_v",
    "half_scales": "descale_k",
    "backward_rows": "descale_v",
    "nvfp4_kv": "descale_k / descale_v",
}


@pytest.mark.L0
@pytest.mark.skipif(128 not in TH_KV_DIMS, reason="the class takes per-key FP8 K/V scales on SM90 / SM100 / SM103 / SM107")
@pytest.mark.parametrize("case", sorted(_TH_REFUSALS))
def test_fp8_kv_token_head_scales_contract_refused(case):
    """Per-key scales come in pairs over FP8 K / V, FLOAT, each with its K / V dims and D -> 1."""
    g = _th_graph(case)
    with pytest.raises(Exception, match=_TH_REFUSALS[case]):
        g.validate()
        g.build_operation_graph()
        g.create_execution_plans([cudnn.heur_mode.A])
        g.check_support()


def _paged_thd_graph(fmt, monkeypatch):
    """The paged D128 THD graph of one K/V format (fp8: per-tensor descales; fp8_per_key; nvfp4), long enough to split,
    with no plan requested yet."""
    graphs = []
    monkeypatch.setattr(sys.modules[__name__], "_plans", lambda g, bi=True: graphs.append(g) or range(0))
    monkeypatch.setattr(sys.modules[__name__], "_Run", lambda *args: None)
    d, lengths = 128, (4096, 2050)
    segments = [(0, 4096 - 17, 4096), (1, 2050 - 18, 2050)]
    if fmt == "nvfp4":
        _nvfp4_dense(_nvfp4_problem(d, lengths=lengths), segments, d, page=64, bi=False, thd=True)
    else:
        per_key = fmt == "fp8_per_key"
        reqs = _th_problem(d, lengths=lengths) if per_key else _problem(torch.bfloat16, d, lengths=lengths, kv_dtype=torch.float8_e4m3fn)
        _thd(reqs, segments, d, torch.bfloat16, page=64, descale=None if per_key else _DESCALE, bi=False)
    (g,) = graphs
    g.validate()
    g.build_operation_graph()
    return g


@pytest.mark.L0
@pytest.mark.skipif(_SM not in (100, 103), reason="the device-chosen THD split count is served on SM100 / SM103")
@pytest.mark.parametrize("fmt", ["fp8", "fp8_per_key", "nvfp4"])
def test_device_split_count_declined_for_kv_side_scales(fmt, monkeypatch):
    """SPLIT_KV_RUNTIME (the THD split count chosen on the device) serves paged D128 THD over FP8 K/V with per-tensor
    descales. NVFP4 and per-key-scale K/V keep a compile-time count: their default plans split with a compiled count, and
    the pinned knob is declined before anything is compiled."""
    from cudnn.engines.manifest import family_for

    g = _paged_thd_graph(fmt, monkeypatch)
    g.create_execution_plans([cudnn.heur_mode.A])
    knobs = [g.get_engine_and_knobs_at_index(i)[1] for i in range(len(g.plans))]
    names = [g.get_plan_name_at_index(i) for i in range(len(g.plans))]
    runtime = [k.get(cudnn.knob_type.SPLIT_KV_RUNTIME, 0) for k in knobs]
    if fmt == "fp8":
        assert any(runtime), names
        return
    assert not any(runtime), names
    assert any(k.get(cudnn.knob_type.SPLIT_KV, 1) > 1 for k in knobs), names
    eid = family_for(g).offered_ids()["sdpa_fwd_sm100_d128_single_q"]
    with pytest.raises(Exception, match="SPLIT_KV_RUNTIME"):
        g.create_execution_plan(eid, {cudnn.knob_type.SPLIT_KV: 2, cudnn.knob_type.SPLIT_KV_RUNTIME: 1})
        g.select_plan(g.get_execution_plan_count() - 1)
        g.check_support()
        g.build_plans()


@pytest.mark.L0
@pytest.mark.skipif(_SM not in (100, 103), reason="the packed THD split over low-bit K/V is served on SM100 / SM103")
@pytest.mark.parametrize("fmt", ["fp8_per_key", "nvfp4"])
def test_kv_side_scales_packed_thd_split_numerics(fmt):
    """Without the note, long paged D128 THD prefixes over NVFP4 or per-key-scale K/V take the packed THD split with a
    compiled count; every offered plan builds, binds the side scales and agrees with FP64 over the scaled K / V."""
    d, lengths = 128, (4096, 2050)
    segments = [(0, 4096 - 17, 4096), (1, 2050 - 18, 2050)]
    if fmt == "nvfp4":
        reqs = _nvfp4_problem(d, lengths=lengths)
        run = _nvfp4_dense(reqs, segments, d, page=64, bi=False, thd=True)
        dk, dv = _DESCALE
        kv = [(q, k[2].double() * dk, v[2].double() * dv) for q, k, v in reqs]
        o_unit = dv
    else:
        reqs = _th_problem(d, lengths=lengths)
        run = _thd(reqs, segments, d, torch.bfloat16, page=64, bi=False)
        kv = [(q, k.double() * ks.double(), v.double() * vs.double()) for q, k, v, ks, vs in reqs]
        o_unit = _TH_MAX
    names = [run.g.get_plan_name_at_index(p) for p in run.plans]
    assert any(run.g.get_engine_and_knobs_at_index(p)[1].get(cudnn.knob_type.SPLIT_KV, 1) > 1 for p in run.plans), names
    g = H_Q // H_KV
    exact = {}
    for r, lo, n in segments:
        q, k, v = kv[r]
        s = torch.einsum("qhd,khd->hqk", q[lo:n].double(), k[:n].repeat_interleave(g, 1)) / math.sqrt(d)
        s = s.masked_fill(torch.arange(n, device="cuda")[None, :] > torch.arange(lo, n, device="cuda")[:, None], -torch.inf)
        lse = s.logsumexp(-1)
        o = torch.einsum("hqk,khd->qhd", torch.exp(s - lse[..., None]), v[:n].repeat_interleave(g, 1))
        exact.update({(r, lo + j): (o[j], lse[:, j]) for j in range(n - lo)})
    for plan, name in zip(run.plans, names):
        _assert_close_to(exact, run.launch(plan), f"{fmt}, plan {name}", dv=o_unit)


@pytest.mark.L0
@pytest.mark.parametrize("ascending", [True, False], ids=["sm100-ascending", "sm90-descending"])
def test_fixup_pdl_waits_behind_an_early_releasing_split(ascending):
    """The ordered fixup's programmatic-dependent-launch form reads no partial in front of its wait. The predecessor releases
    its dependents first and only then writes the partial slabs (``pdl_dependent_copy.EarlyReleaseWriter``: one thread
    block, many passes, only the last leaves the written bytes), so the fixup may start while the slabs hold other bytes.
    The PDL fixup must store the plain fixup's O and Stats bytes, eager and under CUDA graph replay. A control without a
    wait must see the early start first; where it does not reproduce, the cell skips (a coverage gap, not a pass)."""
    from cudnn.frost.compiled_cache import positional_entry
    from cudnn.sdpa.fwd.kernels.sm90.f16_three_wg import bi_fixup
    from pdl_dependent_copy import DependentCopy, EarlyReleaseWriter

    dev = torch.device("cuda")
    B, H, SQ, D, n = 2, 4, 1, 128, 5
    gen = torch.Generator(device="cpu").manual_seed(91)
    o_part = torch.randn(B * n, SQ, H, D, generator=gen)
    ms = torch.randn(B * n, H, SQ, generator=gen) * 4
    ell = torch.rand(B * n, H, SQ, generator=gen) * 50 + 1
    o_bytes = o_part.numel() * 4
    new_bytes = torch.cat([o_part.reshape(-1), ms.reshape(-1), ell.reshape(-1)]).view(torch.uint8).to(dev)
    stale = torch.full_like(new_bytes, 0x7F)  # FP32 0x7F7F7F7F: finite, far from every written value
    buf = stale.clone()
    o_partial, ml_partial = buf[:o_bytes].view(torch.float32), buf[o_bytes:].view(torch.float32)

    def entry(pdl):
        return positional_entry(bi_fixup.compile_ptr(dtype_o="bf16", d_v=D, has_lse=True, ascending=ascending, use_pdl=pdl))

    plain, pdl = entry(False), entry(True)
    o_out = torch.empty(B, SQ, H, D, dtype=torch.bfloat16, device=dev)
    lse_out = torch.empty(B, H, SQ, dtype=torch.float32, device=dev)

    def fixup(fn):
        stream = torch.cuda.current_stream(dev).cuda_stream
        # The fixup frame ends with o_scale (None unless compiled in), as the native binder passes it.
        fn(o_partial.data_ptr(), ml_partial.data_ptr(), o_out.data_ptr(), lse_out.data_ptr(), (B, H, SQ, D), n, o_out.stride(), lse_out.stride(), stream, None)

    buf.copy_(new_bytes)
    fixup(plain)
    torch.cuda.synchronize()
    want = (o_out.clone(), lse_out.clone())

    writer, unwaited = EarlyReleaseWriter(dev), DependentCopy(dev, wait=False)
    tail = 4096
    seen = torch.zeros(tail, dtype=torch.uint8, device=dev)

    def control():
        writer(new_bytes, buf)
        unwaited(buf[-tail:], seen)

    def runs(run, check):
        hits = 0
        for _ in range(4):
            buf.copy_(stale)
            seen.zero_()
            o_out.fill_(float("nan"))
            lse_out.fill_(float("nan"))
            torch.cuda.synchronize()
            run()
            torch.cuda.synchronize()
            assert torch.equal(buf, new_bytes), "the writer leaves the written bytes"
            hits += check()
        return hits

    def replayed(body):
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph):
                body()
            return graph.replay
        except Exception:
            graph.reset()
            raise

    control()
    torch.cuda.synchronize()
    early = runs(control, lambda: int(not torch.equal(seen, new_bytes[-tail:])))
    early += runs(replayed(control), lambda: int(not torch.equal(seen, new_bytes[-tail:])))
    if early == 0:
        pytest.skip("a dependent without a wait never started early on this device (a coverage gap, not a pass)")

    def chain():
        writer(new_bytes, buf)
        fixup(pdl)

    def same():
        assert torch.equal(o_out.view(torch.int16), want[0].view(torch.int16)), "O bytes differ from the plain fixup's"
        assert torch.equal(lse_out.view(torch.int32), want[1].view(torch.int32)), "Stats bytes differ from the plain fixup's"
        return 0

    runs(chain, same)
    runs(replayed(chain), same)


@pytest.mark.L0
@pytest.mark.skipif(_SM not in (100, 103, 107), reason="the SM100 class's ascending fixup, also behind the SM107 class")
@pytest.mark.parametrize("d, n", [(256, 16), (256, 97), (64, 40)])
@pytest.mark.parametrize("hinted", [False, True], ids=["unhinted", "hinted"])
def test_fixup_never_reads_a_dead_slot_after_the_last_live_one(d, n, hinted):
    """The ascending fixup folds each row through its last live slot (L > 0); a later slot's O may never have been stored.
    Rows with empty slots inside their live chunks (stored zero O), dead slots after them and no live slot at all, over one to
    four 32-slot segments, store the same O and Stats bytes whether those dead slots hold NaN or zeros, and finite O. With the
    plan's split capacity as a hint, a fixup that never passes 32 slots folds one segment per warp; otherwise, and without
    the hint, one slot per lane."""
    from cudnn.frost.compiled_cache import positional_entry
    from cudnn.sdpa.fwd.kernels.sm90.f16_three_wg import bi_fixup

    B, H, SQ = 1, 4, 1
    gen = torch.Generator(device="cpu").manual_seed(7 + n)
    o_part = torch.randn(B * n, SQ, H, d, generator=gen) * 8
    ms = torch.randn(B * n, H, SQ, generator=gen) * 4
    ell = torch.rand(B * n, H, SQ, generator=gen) * 50 + 1
    after = torch.zeros(B * n, SQ, H, d, dtype=torch.bool)
    for h, live in enumerate((n, n - 9, 1, 0)):
        for k in range(n):
            if k >= live or k % 7 == 3:
                ms[k, h, 0], ell[k, h, 0] = -float("inf"), 0.0
                o_part[k, 0, h] = 0.0
                after[k, 0, h] = k >= live
    ml = torch.cat([ms.reshape(-1), ell.reshape(-1)]).cuda()
    hints = dict(max_splits=n) if hinted else {}
    fn = positional_entry(bi_fixup.compile_ptr(dtype_o="bf16", d_v=d, has_lse=True, ascending=True, **hints))
    outs = []
    for dead in (0.0, float("nan")):
        slab = o_part.masked_fill(after, dead).cuda()
        o_out = torch.full((B, SQ, H, d), float("nan"), dtype=torch.bfloat16, device="cuda")
        lse_out = torch.full((B, H, SQ), float("nan"), device="cuda")
        stream = torch.cuda.current_stream().cuda_stream
        fn(slab.data_ptr(), ml.data_ptr(), o_out.data_ptr(), lse_out.data_ptr(), (B, H, SQ, d), n, o_out.stride(), lse_out.stride(), stream, None)
        torch.cuda.synchronize()
        assert torch.isfinite(o_out.float()).all(), f"dead slots holding {dead}: a never-stored slot reached O"
        outs.append((o_out.view(torch.int16), lse_out.view(torch.int32)))
    assert torch.equal(outs[0][0], outs[1][0]), "O bytes depend on a dead slot after the last live one"
    assert torch.equal(outs[0][1], outs[1][1]), "Stats bytes depend on a dead slot after the last live one"


@pytest.mark.L0
def test_fixup_compiles_a_portable_entry(monkeypatch, tmp_path):
    """The ordered fixup's cached object depends on no SM count, L2 or part name: it lands under a portable environment, so
    a compiled-kernel bundle built on one part serves every part of the compute capability."""
    import json

    from cudnn.frost import compiled_cache, pdl
    from cudnn.sdpa.fwd.kernels.sm90.f16_three_wg import bi_fixup

    monkeypatch.setattr(compiled_cache, "_dir_override", tmp_path)
    monkeypatch.setenv("CUDNN_FRONTEND_COMPILED_CACHE_INPROCESS_MEMO", "0")
    monkeypatch.delenv("CUDNN_FRONTEND_DISABLE_COMPILED_CACHE", raising=False)
    # An earlier test in this worker that read both PDL policies turns persistence off (pdl.cache_tag).
    monkeypatch.setattr(pdl, "_SEEN", set())
    bi_fixup.compile_ptr(dtype_o="bf16", d_v=128, has_lse=True, ascending=_SM != 90)
    manifests = list(tmp_path.rglob("manifest.json"))
    assert manifests, f"the fixup wrote no compiled-cache entry: {compiled_cache.stats()}"
    assert {json.loads(m.read_text()).get("tier") for m in manifests} == {"portable"}


_SWAP_PDL_PROBE = """
import os
os.environ["CUDNN_FRONTEND_ENABLE_FROST_ENGINES"] = "1"
import sys
import torch
import cudnn
import test_sdpa_fwd_bi as t


def one_split_swap_plan(g, bi=True):
    # Build one split swap-AB plan (attention + ordered fixup), so the child compiles and dumps only that plan's kernels.
    g.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    g.check_support()
    names = [g.get_plan_name_at_index(i) for i in range(len(g.plans))]
    plan = next(i for i, name in enumerate(names) if name.startswith(t.SWAP) and "KV_CHUNK_SPLIT=1" in name)
    g.select_plan(plan)
    g.build_plans()
    return [plan]


t._plans = one_split_swap_plan
dtype, d = torch.bfloat16, 128
segments = [(r, n - 1, n) for r, n in enumerate(t.LENGTHS)]
run = t._dense(t._problem(dtype, d), segments, d, dtype, page=int(sys.argv[1]))
for plan in run.plans:
    run.launch(plan)
torch.cuda.synchronize()
"""


@pytest.mark.L0
@pytest.mark.parametrize("opt_out", [False, True], ids=["pdl", "opt-out"])
def test_swap_ab_decode_launches_with_pdl(tmp_path, monkeypatch, opt_out):
    """The public swap-AB decode placement (page 16, and page 1 through its gather stage) launches its attention and ordered
    fixup with PDL, every PDL kernel waiting before its global reads; ``CUDNN_FRONTEND_DISABLE_PDL`` launches them plain."""
    if _SM not in (100, 103, 107):
        pytest.skip("the swap-AB decode placement is SM100 / SM103 / SM107")
    import pathlib
    import re

    from pdl_hazards import _bodies, dump_ptx, s1_violations, s3_violations

    entry = re.compile(r"\.entry\s+([A-Za-z_$][\w$]*)")

    from cudnn.frost import pdl

    # A process that read both policies marks its compiled cache "unknown" (pdl.cache_tag); keep this test's reads its own.
    monkeypatch.setattr(pdl, "_SEEN", set())
    if opt_out:
        monkeypatch.setenv("CUDNN_FRONTEND_DISABLE_PDL", "1")
    else:
        monkeypatch.delenv("CUDNN_FRONTEND_DISABLE_PDL", raising=False)
    here = pathlib.Path(__file__).resolve().parent
    # One probe per page size, each building one split swap-AB plan: the dump holds exactly that plan's kernels.
    for page in (16, 1):
        work = tmp_path / f"page{page}"
        work.mkdir()
        dump = dump_ptx(work, _SWAP_PDL_PROBE, page, paths=[here, here.parent.parent])
        if opt_out:
            assert not any(dump.launches.values()), (page, dump.launches)
            continue
        # The attention kernel and its ordered fixup, every launch with PDL.
        assert len(dump.launches) >= 2 and all(dump.launches.values()), (page, dump.launches)
        # The launch hook names the swap-AB attention by its TMA arguments, not by its PTX symbol, so the waits are checked
        # over the plan's compiled kernels: each waits, none reads global memory in front of its first wait (S1) or spins
        # after releasing its dependents (S3).
        kernels = {name: lines for text in dump.ptx.values() for name, lines in _bodies(text) if name in set(entry.findall(text))}
        assert len(kernels) >= 2, (page, sorted(kernels))
        unwaited = sorted(name for name, lines in kernels.items() if not any("griddepcontrol.wait" in ln for ln in lines))
        assert not unwaited, (page, unwaited)
        findings = [f"{fn}: {line}" for text in dump.ptx.values() for fn, line in s1_violations(text)]
        findings += [f"{fn}: spins at {label}" for text in dump.ptx.values() for fn, label in s3_violations(text)]
        assert not findings, f"page {page}:\n" + "\n".join(findings)


_ONE_PLAN_PDL_PROBE = """
import os
os.environ["CUDNN_FRONTEND_ENABLE_FROST_ENGINES"] = "1"
import re
import sys
import torch
import cudnn
import test_sdpa_fwd_bi as t

engine, d, page = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
own = re.compile(re.escape(engine) + "(?![A-Za-z0-9_])")


def one_plan(g, bi=True):
    # Build one plan of the engine, split when one is offered (attention + ordered fixup), so the dump holds only its kernels.
    g.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    g.check_support()
    names = [(i, g.get_plan_name_at_index(i)) for i in range(len(g.plans))]
    mine = [(i, name) for i, name in names if own.match(name)]
    assert mine, [name for _, name in names]
    plan = next((i for i, name in mine if "KV_CHUNK_SPLIT=1" in name), mine[0][0])
    g.select_plan(plan)
    g.build_plans()
    return [plan]


t._plans = one_plan
dtype = torch.bfloat16
segments = [(r, n - 1, n) for r, n in enumerate(t.LENGTHS)]
run = t._dense(t._problem(dtype, d), segments, d, dtype, page=page)
for plan in run.plans:
    run.launch(plan)
torch.cuda.synchronize()
"""


@pytest.mark.L0
@pytest.mark.parametrize("opt_out", [False, True], ids=["pdl", "opt-out"])
@pytest.mark.parametrize("engine, d", [("single-q", 128), ("quad", 64)], ids=["single-q", "quad"])
def test_single_q_decode_launches_with_pdl(tmp_path, monkeypatch, engine, d, opt_out):
    """The single-Q and quad BI decode placements launch every kernel with PDL, each waiting before its global reads;
    ``CUDNN_FRONTEND_DISABLE_PDL`` launches them plain."""
    if _SM not in (100, 103, 107) or (_SM == 107 and engine == "single-q"):
        pytest.skip("the single-Q BI placement launches with PDL on SM100 / SM103, the quad placement also on SM107")
    engine = BI if engine == "single-q" else QUAD
    import pathlib
    import re

    from pdl_hazards import _bodies, dump_ptx, s1_violations, s3_violations

    entry = re.compile(r"\.entry\s+([A-Za-z_$][\w$]*)")
    from cudnn.frost import pdl

    # A process that read both policies marks its compiled cache "unknown" (pdl.cache_tag); keep this test's reads its own.
    monkeypatch.setattr(pdl, "_SEEN", set())
    if opt_out:
        monkeypatch.setenv("CUDNN_FRONTEND_DISABLE_PDL", "1")
    else:
        monkeypatch.delenv("CUDNN_FRONTEND_DISABLE_PDL", raising=False)
    here = pathlib.Path(__file__).resolve().parent
    dump = dump_ptx(tmp_path, _ONE_PLAN_PDL_PROBE, engine, d, 16, paths=[here, here.parent.parent])
    if opt_out:
        assert dump.launches and not any(dump.launches.values()), dump.launches
        return
    assert dump.launches and all(dump.launches.values()), dump.launches
    kernels = {name: lines for text in dump.ptx.values() for name, lines in _bodies(text) if name in set(entry.findall(text))}
    assert kernels, sorted(dump.ptx)
    unwaited = sorted(name for name, lines in kernels.items() if not any("griddepcontrol.wait" in ln for ln in lines))
    assert not unwaited, unwaited
    findings = [f"{fn}: {line}" for text in dump.ptx.values() for fn, line in s1_violations(text)]
    findings += [f"{fn}: spins at {label}" for text in dump.ptx.values() for fn, label in s3_violations(text)]
    assert not findings, "\n".join(findings)


@pytest.mark.L0
@pytest.mark.parametrize(
    "case, split, early",
    [
        ({}, 4, True),
        ({"shape_overrides": True}, 4, True),  # the binder caps a split launch at the declared B and S_q
        ({"shape_overrides": True}, 1, False),  # an unsplit plan may rebind B past the build-time grid
        ({"b": 64}, 4, False),  # 128 x 4 CTAs: more than one wave
        ({"has_sink": True}, 4, False),  # a split sink launches plain
    ],
    ids=["one-wave", "override-split", "override-unsplit", "two-waves", "sink"],
)
def test_swap_ab_pdl_release_point(case, split, early, monkeypatch):
    """The swap-AB placement releases its fixup after the prologue only when every launch the plan admits fits one wave."""
    from types import SimpleNamespace

    from cudnn.frost import pdl
    from cudnn.sdpa.fwd.kernels.sm100.d256_f16_swap_ab import batch_invariant as swap

    monkeypatch.setattr(pdl, "_SEEN", set())
    monkeypatch.delenv(pdl.ENV_DISABLE, raising=False)
    facts = SimpleNamespace(**{**dict(b=4, h_q=8, h_kv=2, has_sink=False, shape_overrides=False, device_sm_count=148), **case})
    assert swap.pdl_early_release(facts, SimpleNamespace(split_kv=split, pack_gqa=True)) is early
