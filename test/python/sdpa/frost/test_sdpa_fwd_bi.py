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

# Per arch: the class's engine, whether it serves THD queries, and its head dims besides 128.
_CLASSES = {
    90: ("sdpa_fwd_sm90_bi", True, (64, 256, 512)),
    100: ("sdpa_fwd_sm100_bi", True, (64, 256)),
    103: ("sdpa_fwd_sm100_bi", True, (64, 256)),
}
pytestmark = [requires_dsl, pytest.mark.skipif(_SM not in _CLASSES, reason="requires native SM90, SM100 or SM103")]

BI, THD_Q, EXTRA_DIMS = _CLASSES.get(_SM, (None, False, ()))
# Head dims whose paged decode is also checked across every plan and batch composition: the quadrant placement's D64 and
# the swap-AB placement's own width.
DECODE_PLAN_DIMS = {100: (64, 256), 103: (64, 256)}.get(_SM, ())
# The SM100 / SM103 class's quadrant placement (D64 decode-shaped units of at most 32 live rows).
QUAD = "sdpa_fwd_sm100_bi_quad"
H_Q, H_KV = 8, 2
LENGTHS = (1100, 517, 64, 1)
# D256 folds 2048-key chunks: its requests cross them (and the merged-O scratch's merges).
LENGTHS_D256 = (4500, 2100, 64, 1)


def _lengths_for(d):
    return LENGTHS_D256 if d == 256 else LENGTHS


def _io(dtype):
    return cudnn.data_type.BFLOAT16 if dtype == torch.bfloat16 else cudnn.data_type.HALF


def _problem(dtype, d, lengths=LENGTHS, seed=1234):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    reqs = []
    for n in lengths:
        q, k, v = (torch.randn(n, h, d, generator=gen, device="cuda", dtype=torch.float32).to(dtype) for h in (H_Q, H_KV, H_KV))
        reqs.append((q, k, v))
    return reqs


def _graph(dtype):
    return cudnn.pygraph(io_data_type=_io(dtype), intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)


def _sdpa(g, q, k, v, ql, kl, d, sink=None, window=None, **paging):
    return g.sdpa(
        q=q,
        k=k,
        v=v,
        generate_stats=True,
        attn_scale=1.0 / math.sqrt(d),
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
        self.ws.fill_(255)
        self.g.execute(self.vp, self.ws)
        torch.cuda.synchronize()
        return self.rows()

    def rows(self):
        result = {}
        for i, (r, q_lo, kv_len) in enumerate(self.segments):
            for j in range(kv_len - q_lo):
                result[(r, q_lo + j)] = self.out["row"](i, j)
        return result


def _thd(reqs, segments, d, dtype, sink=None, window=None, page=None):
    """THD (ragged) queries; K/V ragged too, or paged with permuted tables and NaN-filled spare pages."""
    g, vp = _graph(dtype), {}
    b = len(segments)
    q_lens = [kv - lo for _, lo, kv in segments]
    kv_lens = [kv for _, _, kv in segments]
    s_q, s_kv = max(q_lens), max(kv_lens)
    starts_q = [sum(q_lens[:i]) for i in range(b + 1)]
    q_store = torch.cat([reqs[r][0][lo:kv] for r, lo, kv in segments])
    q = g.tensor(dim=[b, H_Q, s_q, d], stride=[s_q * H_Q * d, d, H_Q * d, 1], data_type=_io(dtype))
    _ragged(g, q, H_Q * d, starts_q, vp)
    vp[q] = q_store
    paging = {}
    if page is None:
        starts_kv = [sum(kv_lens[:i]) for i in range(b + 1)]
        kv = {}
        for idx, name in ((1, "k"), (2, "v")):
            store = torch.cat([reqs[r][idx][:n] for r, _, n in segments])
            node = g.tensor(dim=[b, H_KV, s_kv, d], stride=[s_kv * H_KV * d, d, H_KV * d, 1], data_type=_io(dtype))
            _ragged(g, node, H_KV * d, starts_kv, vp)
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
    o, st = _sdpa(g, q, kv["k"], kv["v"], ql, kl, d, sink=sink_node, window=window, **paging)
    total = starts_q[-1]
    out = {"o": torch.empty(total, H_Q, d, dtype=dtype, device="cuda"), "stats": torch.empty(total, H_Q, dtype=torch.float32, device="cuda")}
    o.set_output(True).set_dim([b, H_Q, s_q, d]).set_stride([s_q * H_Q * d, d, H_Q * d, 1])
    _ragged(g, o, H_Q * d, starts_q, vp)
    st.set_output(True).set_dim([b, H_Q, s_q, 1]).set_stride([s_q * H_Q, 1, H_Q, 1]).set_data_type(cudnn.data_type.FLOAT)
    _ragged(g, st, H_Q, starts_q, vp)
    vp[o], vp[st] = out["o"], out["stats"]
    out["row"] = lambda i, j: (out["o"][starts_q[i] + j], out["stats"][starts_q[i] + j])
    return _Run(g, vp, out, segments, _plans(g))


def _paged_kv(g, reqs, segments, d, dtype, page, vp):
    """A shared K/V pool: each segment's pages in a random order, every unreferenced page and every row past a
    segment's length NaN."""
    gen = torch.Generator().manual_seed(77)
    max_pages = max(-(-kv // page) for _, _, kv in segments)
    count = sum(-(-kv // page) for _, _, kv in segments) + 3
    order = torch.randperm(count, generator=gen).tolist()
    pools = [torch.full((count, H_KV, page, d), float("nan"), dtype=dtype, device="cuda") for _ in range(2)]
    table = torch.full((len(segments), 1, max_pages, 1), count - 1, dtype=torch.int32)
    used = 0
    for i, (r, _, kv) in enumerate(segments):
        for p in range(-(-kv // page)):
            phys = order[used]
            used += 1
            table[i, 0, p, 0] = phys
            lo, hi = p * page, min(kv, (p + 1) * page)
            for pool, idx in zip(pools, (1, 2)):
                pool[phys, :, : hi - lo] = reqs[r][idx][lo:hi].transpose(0, 1)
    table = table.cuda()
    nodes = {}
    for name, pool in zip(("k", "v"), pools):
        nodes[name] = g.tensor_like(pool)
        vp[nodes[name]] = pool
    tables = []
    for _ in range(2):
        t = g.tensor_like(table)
        vp[t] = table
        tables.append(t)
    return nodes, dict(paged_attention_k_table=tables[0], paged_attention_v_table=tables[1], paged_attention_max_seq_len_kv=max_pages * page)


def _dense(reqs, segments, d, dtype, sink=None, window=None, page=None):
    """Dense padded queries [B, H_q, S_q, D]; dense padded K/V, or paged K/V."""
    g, vp = _graph(dtype), {}
    b = len(segments)
    q_lens = [kv - lo for _, lo, kv in segments]
    kv_lens = [kv for _, _, kv in segments]
    s_q, s_kv = max(q_lens), max(kv_lens)
    q_store = torch.full((b, H_Q, s_q, d), float("nan"), dtype=dtype, device="cuda")
    for i, (r, lo, kv) in enumerate(segments):
        q_store[i, :, : kv - lo] = reqs[r][0][lo:kv].transpose(0, 1)
    q = g.tensor_like(q_store)
    vp[q] = q_store
    paging = {}
    if page is None:
        kv = {}
        for idx, name in ((1, "k"), (2, "v")):
            store = torch.full((b, H_KV, s_kv, d), float("nan"), dtype=dtype, device="cuda")
            for i, (r, _, n) in enumerate(segments):
                store[i, :, :n] = reqs[r][idx][:n].transpose(0, 1)
            kv[name] = g.tensor_like(store)
            vp[kv[name]] = store
    else:
        kv, paging = _paged_kv(g, reqs, segments, d, dtype, page, vp)
    ql, kl = _lengths(g, q_lens, vp), _lengths(g, kv_lens, vp)
    sink_node = None
    if sink is not None:
        sink_t = sink.view(1, H_Q, 1, 1)
        sink_node = g.tensor_like(sink_t)
        vp[sink_node] = sink_t
    o, st = _sdpa(g, q, kv["k"], kv["v"], ql, kl, d, sink=sink_node, window=window, **paging)
    out = {"o": torch.empty(b, H_Q, s_q, d, dtype=dtype, device="cuda"), "stats": torch.empty(b, H_Q, s_q, 1, dtype=torch.float32, device="cuda")}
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


def _reference(reqs, d, sink=None, window=None):
    """FP64 rows of every (request, token). A left band bound ``window`` shows the row its last ``window`` keys."""
    out = {}
    for r, (q, k, v) in enumerate(reqs):
        n = q.shape[0]
        g = H_Q // H_KV
        s = torch.einsum("qhd,khd->hqk", q.double(), k.double().repeat_interleave(g, 1)) / math.sqrt(d)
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


def _check_phases(dtype, d, sink_value=None, window=None):
    reqs = _problem(dtype, d, lengths=_lengths_for(d))
    sink = None if sink_value is None else torch.linspace(-sink_value, sink_value, H_Q, device="cuda")
    kw = dict(sink=sink, window=window)
    reference = _layout()(reqs, _full(reqs), d, dtype, **kw).launch()
    # Accuracy, against FP64.
    exact = _reference(reqs, d, sink, window)
    worst_o = max((o.double() - exact[key][0]).abs().max().item() for key, (o, _) in reference.items())
    worst_lse = max((st.double() - exact[key][1]).abs().max().item() for key, (_, st) in reference.items())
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


@pytest.mark.L0
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_phases_agree_d128(dtype):
    _check_phases(dtype, 128)


@pytest.mark.L1
@pytest.mark.parametrize("d", [64, 256, 512])
def test_phases_agree_head_dims(d):
    if d not in EXTRA_DIMS:
        pytest.skip(f"head dim {d} is outside this arch's class")
    _check_phases(torch.bfloat16, d)


@pytest.mark.L1
@pytest.mark.parametrize("d", [128, 256])
def test_phases_agree_with_sink_and_window(d):
    if d != 128 and d not in EXTRA_DIMS:
        pytest.skip(f"head dim {d} is outside this arch's class")
    _check_phases(torch.bfloat16, d, sink_value=3.0, window=200)


@pytest.mark.L0
def test_batch_composition_plans_and_replay():
    dtype, d = torch.bfloat16, 128
    reqs = _problem(dtype, d)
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
    assert max((o.double() - exact[key][0]).abs().max().item() for key, (o, _) in reference.items()) < 2e-2
    assert max((st.double() - exact[key][1]).abs().max().item() for key, (_, st) in reference.items()) < 1e-4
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
@pytest.mark.parametrize("page", [64, None], ids=["paged", "dense"])
def test_d64_quadrant_placement_stores_the_single_q_rows(page):
    """The quadrant placement stores the single-Q placement's rows bit for bit -- one- and four-token steps, fused and
    split, packed or not -- and a packed unit past 32 live rows is not offered it."""
    if _SM not in (100, 103):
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
    # Nine tokens of a four-head group are 36 packed rows.
    wide = _dense(reqs, [(0, n - 9, n)], d, dtype, page=page)
    for plan in wide.plans:
        name = wide.g.get_plan_name_at_index(plan)
        assert not (name.startswith(QUAD) and "PACK_GQA=1" in name), name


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
@pytest.mark.parametrize("sink_value", [None, 2.0], ids=["no_sink", "sink"])
def test_every_plan_matches_the_fused_rows(sink_value):
    """Every plan the note offers for dense-Q graphs -- the fused fold and the split placement (KV_CHUNK_SPLIT: one
    absolute chunk per CTA, then the ordered fixup), packed or not, in any scheduler order -- stores the THD fused rows."""
    dtype, d = torch.bfloat16, 128
    reqs = _problem(dtype, d)
    sink = None if sink_value is None else torch.linspace(-sink_value, sink_value, H_Q, device="cuda")
    reference = _layout()(reqs, _full(reqs), d, dtype, sink=sink).launch()
    n = reqs[0][0].shape[0]
    split_seen = False
    for label, run in (
        ("paged decode", _dense(reqs, [(0, p, p + 1) for p in (511, 512, 1023, n - 1)] + [(1, 516, 517), (3, 0, 1)], d, dtype, sink=sink, page=64)),
        ("dense prefill", _dense(reqs, _full(reqs), d, dtype, sink=sink)),
    ):
        for plan in run.plans:
            knobs = run.g.get_engine_and_knobs_at_index(plan)[1]
            split_seen |= knobs.get(cudnn.knob_type.KV_CHUNK_SPLIT, 0) == 1
            _assert_rows_equal(reference, run.launch(plan), f"{label}, plan {run.g.get_plan_name_at_index(plan)}")
    assert split_seen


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
