# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""dSink of every FROST deterministic backward plan: FP64 agreement and bitwise replay.

O and Stats come from an FP64 reference, so no forward engine is involved and every arch with a FROST sink row runs.
Dense BSHD and packed THD whose sequences sit at ragged offsets with gaps between them; the gaps hold finite garbage
that would show in dSink if read. dSink sums over every sequence, so it is not batch-isolated; dQ / dK / dV isolation
is ``test_sdpa_bi_fwd_det_bwd.py``'s. A cell no FROST row serves is named by ``_gap`` and skips with that reason; any
other decline, or a graph with no FROST plan, fails.
"""

import math

import pytest
import torch

import cudnn
from cudnn.engines import is_python_engine
from determinism_utils import assert_bitwise, assert_replays, snapshot
from frost_test_utils import _SM, requires_dsl

pytestmark = requires_dsl

H_Q, H_KV = 8, 2
DENSE_LENS = (320, 320, 320)
THD_LENS = (300, 1, 129)
GAP = 7
GARBAGE = 1.0e4
IO = cudnn.data_type.BFLOAT16


def _gap(kind, d):
    """Why no deterministic FROST sink backward serves this cell on this arch, or None when one must."""
    if _SM == 86 and d == 256:
        return "SM86: sdpa_bwd_sm80_f16_two_subgroup stops at D128 on SM86"
    if kind == "thd" and _SM == 90:
        return "packed THD on SM90: sdpa_bwd_sm90 serves dense graphs only"
    if kind == "thd" and _SM == 107:
        return "packed THD on SM107: the deterministic FROST rows at D128 / D256 serve dense graphs only"
    if kind == "thd" and _SM // 10 == 12:
        return "packed THD on SM12x: no deterministic backward plan from the backend or the SM120 rows (GitHub #3659)"
    return None


def _frost_plans(case, **layout):
    """The graph and the FROST plans that build for it; skips a ``_gap`` cell, fails any other cell without one."""
    gap = _gap(case.kind, case.d)
    try:
        g, p, vp = case.graph(**layout)
    except cudnn.cudnnGraphNotSupportedError:
        if gap:
            pytest.skip(gap)
        raise
    plans = []
    for i in range(len(g.plans)):
        if not is_python_engine(g.plans[i].engine_id):
            continue
        try:
            g.select_plan(i)
            g.check_support()
            g.build_plans()
        except cudnn.cudnnGraphNotSupportedError:
            continue
        plans.append(i)
    if not plans and gap:
        pytest.skip(gap)
    assert plans, f"SM{_SM} {case.kind} D{case.d}: no FROST deterministic sink backward plan"
    return g, p, vp, plans


def _io(dtype):
    return cudnn.data_type.BFLOAT16 if dtype == torch.bfloat16 else cudnn.data_type.HALF


def _reference(q, k, v, do, sink, scale):
    """FP64 O, natural-log Stats and dSink of causal GQA attention with a sink over one sequence ([n, h, D])."""
    n, rep = q.shape[0], H_Q // H_KV
    s = torch.einsum("qhd,khd->hqk", q.double(), k.double().repeat_interleave(rep, 1)) * scale
    s = s.masked_fill(torch.ones(n, n, dtype=torch.bool, device="cuda").triu(1), -torch.inf)
    sk = sink.double().requires_grad_()
    full = torch.cat([s, sk.view(H_Q, 1, 1).expand(H_Q, n, 1)], -1)
    stats = torch.logsumexp(full, -1)
    o = torch.einsum("hqk,khd->qhd", torch.softmax(full, -1)[..., :n], v.double().repeat_interleave(rep, 1))
    o.backward(do.double())
    return o, stats.t(), sk.grad


class _Case:
    def __init__(self, kind, d, dtype):
        self.kind, self.d, self.dtype = kind, d, dtype
        self.lens = THD_LENS if kind == "thd" else DENSE_LENS
        self.b, self.s = len(self.lens), max(self.lens)
        gap = GAP if kind == "thd" else 0
        self.starts = [sum(self.lens[:i]) + i * gap for i in range(self.b)]
        self.rows = self.starts[-1] + self.lens[-1] + gap if kind == "thd" else self.b * self.s
        if kind == "dense":
            self.starts = [i * self.s for i in range(self.b)]
        self.scale = 1 / math.sqrt(d)
        gen = torch.Generator(device="cuda").manual_seed(11)
        self.sink = torch.linspace(-1.5, 1.5, H_Q, device="cuda")
        self.t = {name: torch.full((self.rows, h, d), GARBAGE, dtype=dtype, device="cuda") for name, h in self._ports()}
        self.stats = torch.zeros(self.rows, H_Q, device="cuda") if kind == "thd" else torch.zeros(self.b, H_Q, self.s, device="cuda")
        self.dsink = torch.zeros(H_Q, dtype=torch.float64, device="cuda")
        for i, (lo, n) in enumerate(zip(self.starts, self.lens)):
            q, do = (torch.randn(n, H_Q, d, generator=gen, device="cuda").to(dtype) for _ in range(2))
            k, v = (torch.randn(n, H_KV, d, generator=gen, device="cuda").to(dtype) for _ in range(2))
            o, st, ds = _reference(q, k, v, do, self.sink, self.scale)
            for name, x in (("q", q), ("k", k), ("v", v), ("o", o.to(dtype)), ("do", do)):
                self.t[name][lo : lo + n] = x
            if kind == "thd":
                self.stats[lo : lo + n] = st.float()
            else:
                self.stats[i, :, :n] = st.t().float()
            self.dsink += ds

    @staticmethod
    def _ports():
        return (("q", H_Q), ("k", H_KV), ("v", H_KV), ("o", H_Q), ("do", H_Q))

    def graph(self, dq_pitch=None, dsink_head_stride=1):
        """``dq_pitch``: dQ's padded row length (elements); ``dsink_head_stride``: dSink's head stride (elements)."""
        g = cudnn.pygraph(io_data_type=_io(self.dtype), intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
        vp, offsets, p = {}, {}, {}
        b, s, d = self.b, self.s, self.d

        def ragged(t, per_token):
            if self.kind != "thd":
                return
            if per_token not in offsets:
                ro = torch.tensor([*(x * per_token for x in self.starts), self.rows * per_token], dtype=torch.int64, device="cuda").view(-1, 1, 1, 1)
                offsets[per_token] = g.tensor_like(ro)
                vp[offsets[per_token]] = ro
            t.set_ragged_offset(offsets[per_token])

        for name, h in self._ports():
            p[name] = g.tensor(dim=[b, h, s, d], stride=[s * h * d, d, h * d, 1], data_type=_io(self.dtype))
            ragged(p[name], h * d)
        stride = [s * H_Q, 1, H_Q, 1] if self.kind == "thd" else [H_Q * s, s, 1, 1]
        p["stats"] = g.tensor(dim=[b, H_Q, s, 1], stride=stride, data_type=cudnn.data_type.FLOAT)
        ragged(p["stats"], H_Q)
        p["sink"] = g.tensor(dim=[1, H_Q, 1, 1], stride=[H_Q, 1, 1, 1], data_type=cudnn.data_type.FLOAT)
        p["dsink"] = g.tensor(dim=[1, H_Q, 1, 1], stride=[H_Q * dsink_head_stride, dsink_head_stride, 1, 1], data_type=cudnn.data_type.FLOAT)
        kw = dict(use_causal_mask=True, sink_token=p["sink"], dSink_token=p["dsink"], use_deterministic_algorithm=True)
        if self.kind == "thd":
            for name in ("seq_len_q", "seq_len_kv"):
                lens = torch.tensor(self.lens, dtype=torch.int32, device="cuda").view(-1, 1, 1, 1)
                kw[name] = g.tensor_like(lens)
                vp[kw[name]] = lens
            kw.update(use_padding_mask=True, max_total_seq_len_q=self.rows, max_total_seq_len_kv=self.rows)
        grads = g.sdpa_backward(q=p["q"], k=p["k"], v=p["v"], o=p["o"], dO=p["do"], stats=p["stats"], attn_scale=self.scale, **kw)
        for name, t, h in zip(("dq", "dk", "dv"), grads, (H_Q, H_KV, H_KV)):
            pitch = dq_pitch if name == "dq" and dq_pitch else d
            t.set_output(True).set_data_type(_io(self.dtype)).set_dim([b, h, s, d]).set_stride([s * h * pitch, pitch, h * pitch, 1])
            ragged(t, h * d)
            p[name] = t
        p["dsink"].set_output(True)
        g.validate()
        g.build_operation_graph()
        g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
        return g, p, vp

    def run(self, g, p, vp):
        out = {name: torch.full((self.rows, h, self.d), float("nan"), dtype=self.dtype, device="cuda") for name, h in (("dq", H_Q), ("dk", H_KV), ("dv", H_KV))}
        out["dsink"] = torch.full((1, H_Q, 1, 1), float("nan"), device="cuda")
        pack = dict(vp)
        pack.update({p[n]: self.t[n] for n, _ in self._ports()})
        pack.update({p["stats"]: self.stats, p["sink"]: self.sink.view(1, H_Q, 1, 1)})
        pack.update({p[n]: t for n, t in out.items()})
        ws = torch.empty(max(g.get_workspace_size(), 1), dtype=torch.uint8, device="cuda").fill_(255)
        g.execute(pack, ws)
        torch.cuda.synchronize()
        return {"dsink": out["dsink"], **{n: torch.cat([out[n][lo : lo + k] for lo, k in zip(self.starts, self.lens)]) for n in ("dq", "dk", "dv")}}


@pytest.mark.L0
@pytest.mark.parametrize("d", [128, 256])
@pytest.mark.parametrize("kind", ["dense", "thd"])
def test_frost_dsink_repeats_and_matches_fp64(kind, d):
    case = _Case(kind, d, torch.bfloat16)
    g, p, vp, plans = _frost_plans(case)
    scale = case.dsink.abs().max().item()
    for i in plans:
        name = g.get_plan_name_at_index(i)
        g.select_plan(i)
        g.build_plans()
        first = snapshot(case.run(g, p, vp))
        err = (first["dsink"].view(H_Q).double() - case.dsink).abs().max().item() / scale
        assert err < 1e-2, f"SM{_SM} {kind} D{d} {name}: dSink relative error {err:.3g}"
        assert_bitwise(assert_replays(lambda: case.run(g, p, vp), repeats=4), first, f"SM{_SM} {kind} D{d} {name}")


def _admission_graph(h=H_Q, h_kv=H_KV, s=256, d=128, dsink=None):
    """A dense causal deterministic sink backward, declared only (no data); ``dsink`` = (dim, stride, cudnn dtype)."""
    g = cudnn.pygraph(io_data_type=IO, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    port = lambda hh: g.tensor(dim=[2, hh, s, d], stride=[s * hh * d, d, hh * d, 1], data_type=IO)
    q, k, v, o, do = port(h), port(h_kv), port(h_kv), port(h), port(h)
    stats = g.tensor(dim=[2, h, s, 1], stride=[h * s, s, 1, 1], data_type=cudnn.data_type.FLOAT)
    sink = g.tensor(dim=[1, h, 1, 1], stride=[h, 1, 1, 1], data_type=cudnn.data_type.FLOAT)
    dim, stride, dt = dsink or ([1, h, 1, 1], [h, 1, 1, 1], cudnn.data_type.FLOAT)
    ds = g.tensor(dim=dim, stride=stride, data_type=dt)
    grads = g.sdpa_backward(
        q=q, k=k, v=v, o=o, dO=do, stats=stats, attn_scale=d**-0.5, use_causal_mask=True, sink_token=sink, dSink_token=ds, use_deterministic_algorithm=True
    )
    for t, hh in zip(grads, (h, h_kv, h_kv)):
        t.set_output(True).set_data_type(IO).set_dim([2, hh, s, d]).set_stride([s * hh * d, d, hh * d, 1])
    ds.set_output(True)
    return g


_MALFORMED = {
    "scalar": ([1, 1, 1, 1], [1, 1, 1, 1], cudnn.data_type.FLOAT),
    "zero_head_stride": ([1, H_Q, 1, 1], [1, 0, 1, 1], cudnn.data_type.FLOAT),
    "bf16": ([1, H_Q, 1, 1], [H_Q, 1, 1, 1], cudnn.data_type.BFLOAT16),
}


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("kind", sorted(_MALFORMED))
def test_pass_rows_decline_malformed_dsink(kind, monkeypatch):
    """Every row that lowers dSink through the pass declines a dSink it cannot write one FP32 per query head into, on
    each row's own arch; a well-formed twin is admitted by the same row."""
    from cudnn.sdpa import graph_analyzer as ga
    from cudnn.sdpa.bwd.engines import ENGINE_SPECS, mismatch

    checked = []
    for spec in ENGINE_SPECS:
        if not spec.capabilities.dsink_pass:
            continue
        lo = spec.capabilities.sm_lo
        monkeypatch.setattr(ga, "_device_cc", lambda lo=lo: (lo // 10, lo % 10))
        for d in (128, 256):
            if mismatch(spec.capabilities, ga.analyze(_admission_graph(d=d))) is not None:
                continue
            reason = mismatch(spec.capabilities, ga.analyze(_admission_graph(d=d, dsink=_MALFORMED[kind])))
            assert reason is not None and "dsink" in reason.lower(), (spec.name, d, reason)
            checked.append((spec.name, d))
    assert len(checked) >= 3, checked


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_pass_rows_decline_heads_past_grid_y(monkeypatch):
    from cudnn.sdpa import graph_analyzer as ga
    from cudnn.sdpa.bwd.dsink_pass import MAX_HEADS, port_mismatch
    from cudnn.sdpa.bwd.engines import ENGINE_SPECS, mismatch

    for spec in ENGINE_SPECS:
        if not spec.capabilities.dsink_pass:
            continue
        lo = spec.capabilities.sm_lo
        monkeypatch.setattr(ga, "_device_cc", lambda lo=lo: (lo // 10, lo % 10))
        facts = ga.analyze(_admission_graph(h=MAX_HEADS + 1, h_kv=MAX_HEADS + 1, s=64, d=64))
        assert str(MAX_HEADS) in port_mismatch(facts)
        assert mismatch(spec.capabilities, facts) is not None, spec.name


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_pass_declines_tokens_past_int32():
    from cudnn.sdpa import graph_analyzer as ga
    from cudnn.sdpa.bwd.dsink_pass import port_mismatch

    assert port_mismatch(ga.analyze(_admission_graph(s=2**30 - 32, d=64))) is None
    assert "2**31" in port_mismatch(ga.analyze(_admission_graph(s=2**30, d=64)))


@pytest.mark.L0
@pytest.mark.parametrize("bad", ["short_dsink", "sink_in_workspace", "dq_in_pass_scratch", "dsink_on_dq"])
def test_composite_refuses_bad_sink_binding_before_writing(bad):
    """The pass's binding is checked against the whole caller workspace, and dQ / dK / dV against the pass's scratch and
    dSink, before the row's chain writes a gradient."""
    if bad == "dsink_on_dq" and _SM // 10 == 12:
        pytest.skip("SM12x rows compute dSink in their own chain, whose binder does not check it against dQ (GitHub #3725)")
    case = _Case("dense", 128, torch.bfloat16)
    g, p, vp, plans = _frost_plans(case)
    for i in plans:
        g.select_plan(i)
        g.build_plans()
        size = g.get_workspace_size()
        dq_bytes = case.rows * H_Q * case.d * case.dtype.itemsize
        ws = torch.zeros(size + dq_bytes, dtype=torch.uint8, device="cuda")
        canary = {n: torch.full((case.rows, h, case.d), 7.0, dtype=case.dtype, device="cuda") for n, h in (("dq", H_Q), ("dk", H_KV), ("dv", H_KV))}
        if bad == "dq_in_pass_scratch":
            # The pass's scratch is the workspace's tail; dQ starts in its last 64 bytes, past the row's own carve.
            canary["dq"] = ws[size - 64 : size - 64 + dq_bytes].view(case.dtype).view(case.rows, H_Q, case.d).fill_(7.0)
        sink = case.sink.view(1, H_Q, 1, 1)
        dsink = torch.full((1, H_Q, 1, 1), 7.0, device="cuda")
        if bad == "short_dsink":
            dsink = torch.full((H_Q // 2,), 7.0, device="cuda")
        elif bad == "dsink_on_dq":
            dsink = canary["dq"].view(-1)[: 2 * H_Q].view(torch.float32).view(1, H_Q, 1, 1)
        elif bad == "sink_in_workspace":
            sink = ws[: 4 * H_Q].view(torch.float32).view(1, H_Q, 1, 1)
            sink.copy_(case.sink.view(1, H_Q, 1, 1))
        pack = dict(vp)
        pack.update({p[n]: case.t[n] for n, _ in case._ports()})
        pack.update({p["stats"]: case.stats, p["sink"]: sink, p["dsink"]: dsink, **{p[n]: t for n, t in canary.items()}})
        with pytest.raises(ValueError, match="dsink|sink|dq"):
            g.execute(pack, ws)
        torch.cuda.synchronize()
        for n, t in canary.items():
            assert bool((t == 7.0).all()), f"{g.get_plan_name_at_index(i)}: {n} written before the refusal"


@pytest.mark.L0
def test_dsink_on_a_packed_thd_dk_token_is_refused():
    """THD packs dK's tokens at its ragged offsets, so a padded batch stride is no gap when S_kv = 1: a dSink on dK's second
    packed token overlaps it. Checked against the addresses dK's kernel writes, not its declared batch stride."""
    from cudnn.sdpa.bwd.engines import ENGINE_SPECS

    b, sq, d = 2, 64, 128
    g = cudnn.pygraph(io_data_type=IO, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    vp, p = {}, {}

    def ragged(t, per_token, s):
        ro = torch.arange(b + 1, dtype=torch.int64, device="cuda").view(-1, 1, 1, 1) * (s * per_token)
        offsets = g.tensor_like(ro)
        vp[offsets] = ro
        t.set_ragged_offset(offsets)

    def port(name, h, s, pitch=None):
        p[name] = g.tensor(dim=[b, h, s, d], stride=[pitch or s * h * d, d, h * d, 1], data_type=IO)
        ragged(p[name], h * d, s)

    for name, h, s in (("q", H_Q, sq), ("k", H_KV, 1), ("v", H_KV, 1), ("o", H_Q, sq), ("do", H_Q, sq)):
        port(name, h, s)
    p["stats"] = g.tensor(dim=[b, H_Q, sq, 1], stride=[sq * H_Q, 1, H_Q, 1], data_type=cudnn.data_type.FLOAT)
    ragged(p["stats"], H_Q, sq)
    p["sink"] = g.tensor(dim=[1, H_Q, 1, 1], stride=[H_Q, 1, 1, 1], data_type=cudnn.data_type.FLOAT)
    p["dsink"] = g.tensor(dim=[1, H_Q, 1, 1], stride=[H_Q, 1, 1, 1], data_type=cudnn.data_type.FLOAT)
    kw = dict(sink_token=p["sink"], dSink_token=p["dsink"], use_deterministic_algorithm=True, use_padding_mask=True)
    for name, s in (("seq_len_q", sq), ("seq_len_kv", 1)):
        lens = torch.full((b, 1, 1, 1), s, dtype=torch.int32, device="cuda")
        kw[name] = g.tensor_like(lens)
        vp[kw[name]] = lens
    kw.update(max_total_seq_len_q=b * sq, max_total_seq_len_kv=b)
    grads = g.sdpa_backward(q=p["q"], k=p["k"], v=p["v"], o=p["o"], dO=p["do"], stats=p["stats"], attn_scale=d**-0.5, **kw)
    for name, t, h, s in zip(("dq", "dk", "dv"), grads, (H_Q, H_KV, H_KV), (sq, 1, 1)):
        # dK / dV declare a padded batch stride, which packed THD does not use.
        t.set_output(True).set_data_type(IO).set_dim([b, h, s, d]).set_stride([s * h * d if name == "dq" else 2 * h * d, d, h * d, 1])
        ragged(t, h * d, s)
        p[name] = t
    p["dsink"].set_output(True)
    try:
        g.validate()
        g.build_operation_graph()
        g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    except cudnn.cudnnGraphNotSupportedError:
        if _gap("thd", d):
            pytest.skip(_gap("thd", d))
        raise
    pass_rows = {spec.name for spec in ENGINE_SPECS if spec.capabilities.dsink_pass}
    plans = []
    for i in range(len(g.plans)):
        if not is_python_engine(g.plans[i].engine_id) or g.get_plan_name_at_index(i).split("[")[0] not in pass_rows:
            continue
        try:
            g.select_plan(i)
            g.check_support()
            g.build_plans()
        except cudnn.cudnnGraphNotSupportedError:
            continue
        plans.append(i)
    if not plans and _gap("thd", d):
        pytest.skip(_gap("thd", d))
    assert plans, f"SM{_SM}: no shared-pass FROST plan serves packed THD with S_kv = 1"
    for i in plans:
        g.select_plan(i)
        g.build_plans()
        ws = torch.zeros(max(g.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
        t = {
            n: torch.zeros(b * s, h, d, dtype=torch.bfloat16, device="cuda")
            for n, h, s in (("q", H_Q, sq), ("k", H_KV, 1), ("v", H_KV, 1), ("o", H_Q, sq), ("do", H_Q, sq))
        }
        canary = {n: torch.full((b * s, h, d), 7.0, dtype=torch.bfloat16, device="cuda") for n, h, s in (("dq", H_Q, sq), ("dk", H_KV, 1), ("dv", H_KV, 1))}
        dsink = canary["dk"][1].view(-1).view(torch.float32)[:H_Q].view(1, H_Q, 1, 1)
        pack = dict(vp)
        pack.update({p[n]: x for n, x in t.items()})
        pack.update({p["stats"]: torch.zeros(b * sq, H_Q, device="cuda"), p["sink"]: torch.zeros(1, H_Q, 1, 1, device="cuda"), p["dsink"]: dsink})
        pack.update({p[n]: x for n, x in canary.items()})
        with pytest.raises(ValueError, match="dsink overlaps dk"):
            g.execute(pack, ws)
        torch.cuda.synchronize()
        for n, x in canary.items():
            assert bool((x == 7.0).all()), f"{g.get_plan_name_at_index(i)}: {n} written before the refusal"


@pytest.mark.L0
def test_dsink_in_the_padding_of_dq_is_served():
    """dSink's heads in the row padding of a padded dQ share dQ's span but no address (Rule S5): every shared-pass row that
    takes this layout serves it, with the dQ and dSink bytes of separate buffers."""
    from cudnn.sdpa.bwd.engines import ENGINE_SPECS

    if _SM // 10 == 8:
        pytest.skip("SM80 / SM89 rows require a contiguous dSink")
    if _SM // 10 == 12:
        pytest.skip("SM12x rows compute dSink in their own chain, which takes a contiguous dSink (GitHub #3725)")
    if _SM == 107:
        pytest.skip("SM107 rows take compact BSHD gradients only; the D256 rows admit a padded dQ and refuse it at build (GitHub #3735)")
    case = _Case("dense", 128, torch.bfloat16)
    pitch = case.d + 8
    stride = pitch * case.dtype.itemsize // 4  # one FP32 per padded dQ row: head h lands in row h's padding
    g, p, vp, plans = _frost_plans(case, dq_pitch=pitch, dsink_head_stride=stride)
    pass_rows = {spec.name for spec in ENGINE_SPECS if spec.capabilities.dsink_pass}
    plans = [i for i in plans if g.get_plan_name_at_index(i).split("[")[0] in pass_rows]
    assert plans, f"SM{_SM} D{case.d}: no shared-pass FROST plan serves a padded dQ with a strided dSink"
    for i in plans:
        g.select_plan(i)
        g.build_plans()
        ws = torch.empty(max(g.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")

        def run(shared):
            store = torch.full((case.rows * H_Q * pitch,), float("nan"), dtype=case.dtype, device="cuda")
            dq = store.as_strided((case.rows, H_Q, case.d), (H_Q * pitch, pitch, 1))
            base = store.view(torch.float32)[case.d * case.dtype.itemsize // 4 :] if shared else torch.empty(H_Q * stride, device="cuda")
            dsink = base.as_strided((1, H_Q, 1, 1), (H_Q * stride, stride, 1, 1))
            pack = dict(vp)
            pack.update({p[n]: case.t[n] for n, _ in case._ports()})
            pack.update({p["stats"]: case.stats, p["sink"]: case.sink.view(1, H_Q, 1, 1), p["dq"]: dq, p["dsink"]: dsink})
            pack.update({p[n]: torch.empty(case.rows, H_KV, case.d, dtype=case.dtype, device="cuda") for n in ("dk", "dv")})
            g.execute(pack, ws)
            torch.cuda.synchronize()
            return dq.contiguous().view(torch.int16), dsink.reshape(H_Q).contiguous().view(torch.int32)

        alone, shared = run(False), run(True)
        name = g.get_plan_name_at_index(i)
        assert torch.equal(alone[0], shared[0]), f"{name}: dQ bytes changed with dSink in its padding"
        assert torch.equal(alone[1], shared[1]), f"{name}: dSink bytes changed in dQ's padding"


@pytest.mark.L0
def test_backend_deterministic_dsink_repeats_or_is_declined():
    """Before cuDNN 9.30.0 the backend reduces dSink in hardware order, so the node declines a deterministic dSink and
    only FROST plans remain; from 9.30.0.27 every backend plan that builds repeats dSink bitwise. Earlier 9.30.0 builds
    report the same version and xfail."""
    case = _Case("dense", 128, torch.bfloat16)
    try:
        g, p, vp = case.graph()
    except cudnn.cudnnGraphNotSupportedError:
        pytest.skip(f"SM{_SM}: no plan for a deterministic sink backward")
    backend = [i for i in range(len(g.plans)) if not is_python_engine(g.plans[i].engine_id)]
    if cudnn.backend_version() < 93000:
        assert not backend, [g.get_plan_name_at_index(i) for i in backend]
        return
    built, unrepeatable = 0, []
    for i in backend:
        g.select_plan(i)
        try:
            g.check_support()
            g.build_plans()
        except cudnn.cudnnGraphNotSupportedError:
            continue
        built += 1
        label = f"SM{_SM} {g.get_plan_name_at_index(i)}"
        first = snapshot(case.run(g, p, vp))
        dsinks = []

        def grads():
            out = case.run(g, p, vp)
            dsinks.append(snapshot({"dsink": out["dsink"]}))
            return {n: out[n] for n in ("dq", "dk", "dv")}

        assert_bitwise(assert_replays(grads, repeats=8), {n: first[n] for n in ("dq", "dk", "dv")}, label)
        try:
            for dsink in dsinks:
                assert_bitwise(dsink, {"dsink": first["dsink"]}, label)
        except AssertionError as error:
            unrepeatable.append(str(error))
    if unrepeatable:
        # Every 9.30.0 build reports 93000, but the fixed-order dSink first ships in 9.30.0.27.
        assert cudnn.backend_version() == 93000, unrepeatable
        pytest.xfail(f"cuDNN 9.30.0 build older than 9.30.0.27: dSink is not fixed-order (GitHub #3649): {unrepeatable}")
    if not built:
        pytest.skip(f"SM{_SM}: the backend builds no deterministic sink backward plan")
