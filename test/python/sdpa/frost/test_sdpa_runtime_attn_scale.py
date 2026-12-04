# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A runtime attn_scale on the FROST rows that serve it.

The graph declares attn_scale as a pass-by-value FP32 (1, 1, 1, 1) tensor, the form TransformerEngine binds, over THD
(packed ragged) Q/K/V/O with per-sequence lengths. One built plan runs with scales that change between executes,
including a negative scale and zero, the last zero with raw logits of +-2^100. Each output is checked against an FP32
reference, and each nonzero value also byte for byte against the plan of a graph that declares the same value statically.

The dense forward rows TransformerEngine reaches also run over its packed QKV layouts, whose Q / K / V it binds as
strided slices of one buffer, under a static and a runtime scale.
"""

import pytest
import torch

import cudnn
from frost_test_utils import _SM, requires_dsl, select_engine

LENGTHS = (130, 67)  # ragged, off the 128-key tile
HQ, HKV = 4, 2
CASES = (
    # (direction, engine, device ccs, head dim)
    ("fwd", "sdpa_fwd_sm100_d128_multi_q", (100,), 128),
    ("fwd", "sdpa_fwd_sm100_d256_lookahead", (100,), 256),
    ("fwd", "sdpa_fwd_sm100_d512_2x2", (100, 103), 512),
    ("fwd", "sdpa_fwd_sm107_d512_2x2", (107,), 512),
    ("bwd", "sdpa_bwd_sm100_d512_role_split", (100, 103), 512),
    pytest.param("bwd", "sdpa_bwd_sm107_d256_f16_4x1", (107,), 256, marks=pytest.mark.d512_thd_guard),
)


# Rows that decline THD (this file's graphs are THD).
_DECLINES_THD = {("bwd", "sdpa_bwd_sm107_d256_f16_4x1")}


def _scales(d):
    base = d**-0.5
    return (base, 2 * base, -base, 0.0)


def _prefix(lengths):
    out = [0]
    for n in lengths:
        out.append(out[-1] + n)
    return out


class _Thd:
    """The THD tensors of one case: packed (T, H, D) buffers, offsets in elements and per-sequence lengths."""

    def __init__(self, d, backward):
        torch.manual_seed(0)
        self.d, self.backward = d, backward
        self.T = sum(LENGTHS)
        bf = torch.bfloat16
        self.q = torch.randn(self.T, HQ, d, device="cuda", dtype=bf)
        self.k = torch.randn(self.T, HKV, d, device="cuda", dtype=bf)
        self.v = torch.randn(self.T, HKV, d, device="cuda", dtype=bf)
        self.do = torch.randn(self.T, HQ, d, device="cuda", dtype=bf)
        self.lens = torch.tensor(LENGTHS, dtype=torch.int32, device="cuda").view(-1, 1, 1, 1)

    def reference(self, scale):
        """FP32 O, natural-log LSE and dQ/dK/dV per sequence (causal, top-left)."""
        outs = {"o": [], "lse": [], "dq": [], "dk": [], "dv": []}
        for start, n in zip(_prefix(LENGTHS), LENGTHS):
            q, k, v, do = (t[start : start + n].float().transpose(0, 1) for t in (self.q, self.k, self.v, self.do))
            q, k, v = (t.clone().requires_grad_() for t in (q, k, v))
            rep = HQ // HKV
            s = (q @ k.repeat_interleave(rep, 0).transpose(-1, -2)) * scale
            s = s.masked_fill(torch.ones(n, n, dtype=torch.bool, device="cuda").triu(1), float("-inf"))
            o = torch.softmax(s, -1) @ v.repeat_interleave(rep, 0)
            o.backward(do)
            outs["o"].append(o.detach().transpose(0, 1))
            outs["lse"].append(torch.logsumexp(s, -1).detach().transpose(0, 1))
            for name, t in (("dq", q), ("dk", k), ("dv", v)):
                outs[name].append(t.grad.transpose(0, 1))
        return {name: torch.cat(parts) for name, parts in outs.items()}

    def graph(self, scale, stats):
        """The graph, its variant pack and its outputs. ``scale`` None declares a runtime (pass-by-value) scale; ``stats``
        is the forward Stats a backward graph reads."""
        d, B, T = self.d, len(LENGTHS), self.T
        g = cudnn.pygraph(io_data_type=cudnn.data_type.BFLOAT16, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
        pack = {}

        def offsets(name, heads, width):
            # Token-major rows: a sequence starts prefix * heads * width elements in.
            off = g.tensor(name=name + "_off", dim=(B + 1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT32)
            pack[off] = torch.tensor([p * heads * width for p in _prefix(LENGTHS)], dtype=torch.int32, device="cuda")
            return off

        def ragged(name, buf, heads, width):
            t = g.tensor(name=name, dim=(B, heads, T, width), stride=(T * heads * width, width, heads * width, 1), data_type=_dtype(buf))
            t.set_ragged_offset(offsets(name, heads, width))
            pack[t] = buf
            return t

        def finish(name, t, buf, heads, width):
            t.set_output(True).set_dim((B, heads, T, width)).set_stride((T * heads * width, width, heads * width, 1)).set_data_type(_dtype(buf))
            t.set_ragged_offset(offsets(name, heads, width))
            pack[t] = buf

        q, k, v = ragged("q", self.q, HQ, d), ragged("k", self.k, HKV, d), ragged("v", self.v, HKV, d)
        if scale is None:
            attn_scale = g.tensor(name="attn_scale", dim=(1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.FLOAT, is_pass_by_value=True)
            pack[attn_scale] = torch.zeros(1, dtype=torch.float32)  # rebound per execute
        else:
            attn_scale = scale
        kw = dict(attn_scale=attn_scale, use_padding_mask=True, diagonal_alignment=cudnn.diagonal_alignment.TOP_LEFT, diagonal_band_right_bound=0)
        # Lengths as TransformerEngine declares them: (B+1) prefix sums on the forward, (B) lengths on the backward.
        if self.backward:
            lens, form = self.lens, dict(seq_len_q="sq", seq_len_kv="skv")
        else:
            lens = torch.tensor(_prefix(LENGTHS), dtype=torch.int32, device="cuda").view(-1, 1, 1, 1)
            form = dict(cu_seq_len_q="sq", cu_seq_len_kv="skv")
            kw["implementation"] = cudnn.attention_implementation.UNIFIED
        for key, name in form.items():
            t = g.tensor(name=name, dim=tuple(lens.shape), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT32)
            pack[t] = lens
            kw[key] = t
        if not self.backward:
            o, lse = g.sdpa(q, k, v, generate_stats=True, **kw)
            out = {"o": torch.empty_like(self.q), "lse": torch.empty(T, HQ, 1, dtype=torch.float32, device="cuda")}
            finish("o", o, out["o"], HQ, d)
            finish("stats", lse, out["lse"], HQ, 1)
        else:
            o_ref, lse_ref = stats
            o = ragged("o", o_ref, HQ, d)
            do = ragged("do", self.do, HQ, d)
            lse = ragged("stats", lse_ref, HQ, 1)
            dq, dk, dv = g.sdpa_backward(q, k, v, o, do, lse, max_total_seq_len_q=T, max_total_seq_len_kv=T, **kw)
            out = {"dq": torch.empty_like(self.q), "dk": torch.empty_like(self.k), "dv": torch.empty_like(self.v)}
            finish("dq", dq, out["dq"], HQ, d)
            finish("dk", dk, out["dk"], HKV, d)
            finish("dv", dv, out["dv"], HKV, d)
        return g, pack, out, (attn_scale if scale is None else None)


def _dtype(buf):
    return {torch.bfloat16: cudnn.data_type.BFLOAT16, torch.float32: cudnn.data_type.FLOAT}[buf.dtype]


def _build(g, engine):
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    select_engine(g, engine)
    g.check_support()
    g.build_plans()
    return torch.empty(max(g.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")


def _run(g, pack, out, ws):
    for buf in out.values():
        buf.fill_(float("nan"))
    g.execute(pack, ws)
    torch.cuda.synchronize()
    return {name: buf.clone() for name, buf in out.items()}


def _check(got, ref, case):
    for name, value in got.items():
        r = ref[name].reshape(value.shape)
        err = (value.float() - r).abs().max().item()
        bound = 0.02 * r.abs().max().item() + 2e-3
        assert torch.isfinite(value).all() and err <= bound, f"{case} {name}: max error {err:.3e} > {bound:.3e}"


def _assert_declined(case, engine, scale=None, spec=None):
    """The public graph entry offers no plan of ``engine`` for this graph: it raises, or the offered plans exclude it."""
    stats = (torch.empty_like(case.q), torch.empty(case.T, HQ, 1, dtype=torch.float32, device="cuda"))
    g, _, _, _ = case.graph(scale, stats)
    g.validate()
    g.build_operation_graph()
    if spec is not None:
        from cudnn.sdpa import graph_analyzer as ga
        from cudnn.sdpa.bwd import engines as bwd_engines

        facts = ga.analyze(g)
        assert facts.thd and (scale is None) == facts.dynamic_scale
        assert bwd_engines.mismatch(spec.capabilities, facts) is not None, f"{engine}: support must decline this THD graph"
    try:
        g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    except cudnn.cudnnGraphNotSupportedError:
        return
    names = [g.get_plan_name_at_index(i) for i in range(g.get_execution_plan_count())]
    assert not any(engine in name for name in names), f"{engine} must decline THD; offered {names}"


@requires_dsl
@pytest.mark.L0
@pytest.mark.parametrize("direction, engine, sms, d", CASES, ids=[(c.values if hasattr(c, "values") else c)[1] for c in CASES])
def test_runtime_scale_changes_between_executes(direction, engine, sms, d):
    if _SM not in sms:
        pytest.skip(f"{engine}: the runtime scale is admitted on sm_{sms}; have sm_{_SM}")
    case = _Thd(d, direction == "bwd")
    if (direction, engine) in _DECLINES_THD:
        _assert_declined(case, engine)
        return
    # A backward reads the forward's O and Stats: refilled from the reference at every scale below.
    stats = (torch.empty_like(case.q), torch.empty(case.T, HQ, 1, dtype=torch.float32, device="cuda")) if direction == "bwd" else None
    g, pack, out, scale_t = case.graph(None, stats)
    ws = _build(g, engine)
    for scale, huge in [(scale, False) for scale in _scales(d)] + [(0.0, True)]:
        if huge:
            # Raw logits +-2^100 (+ on even tokens, - on odd): at scale 0 every unmasked key still gets equal weight.
            case.q[..., 0] = 2.0**50
            case.k[..., 0] = torch.where(torch.arange(case.T, device="cuda")[:, None] % 2 == 0, 2.0**50, -(2.0**50))
        ref = case.reference(scale)
        if direction == "bwd":
            stats[0].copy_(ref["o"].to(torch.bfloat16))
            stats[1].copy_(ref["lse"].unsqueeze(-1))
        pack[scale_t] = torch.tensor([scale], dtype=torch.float32)
        got = _run(g, pack, out, ws)
        _check(got, ref, f"{engine} scale {scale:+.4f}{' (logits 2^100)' if huge else ''}")
        if scale != 0.0:
            gs, ps, os_, _ = case.graph(scale, stats)
            got_static = _run(gs, ps, os_, _build(gs, engine))
            for name in got:
                assert torch.equal(
                    got[name].view(torch.uint8), got_static[name].view(torch.uint8)
                ), f"{engine} scale {scale}: {name} differs from the static plan"


@requires_dsl
@pytest.mark.L0
@pytest.mark.d512_thd_guard
@pytest.mark.parametrize(
    "engine, sms, d",
    [("sdpa_bwd_sm107_d256_f16_4x1", (107,), 256)],
)
@pytest.mark.parametrize("static", [False, True], ids=["runtime_scale", "static_scale"])
def test_bwd_declines_thd(engine, sms, d, static):
    """These backward rows decline THD with a static or a runtime scale: each rejects a bucketed max_total_seq_len above the
    bound buffers at execute, which plan time cannot see."""
    if _SM not in sms:
        pytest.skip(f"{engine} is cc {sms}")
    case = _Thd(d, True)
    from cudnn.sdpa.bwd import engines as bwd_engines

    spec = bwd_engines._sm107_d256_native_spec() if engine == "sdpa_bwd_sm107_d256_f16_4x1" else None
    _assert_declined(case, engine, scale=d**-0.5 if static else None, spec=spec)


@requires_dsl
@pytest.mark.L0
@pytest.mark.parametrize("engine", ["sdpa_bwd_sm107_d256_f16_4x1"])
def test_dense_runtime_scale_is_still_offered(engine):
    """Control for the THD decline: the same row still serves a dense backward graph with a runtime attn_scale."""
    if _SM != 107:
        pytest.skip(f"{engine} is cc 10.7")
    B, H, S, d = 2, 4, 128, 256
    bf = cudnn.data_type.BFLOAT16
    g = cudnn.pygraph(io_data_type=bf, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)

    def t(name, width):
        return g.tensor(name=name, dim=(B, H, S, width), stride=(S * H * width, width, H * width, 1), data_type=bf)

    q, k, v, o, do = (t(n, d) for n in ("q", "k", "v", "o", "do"))
    stats = g.tensor(name="stats", dim=(B, H, S, 1), stride=(H * S, S, 1, 1), data_type=cudnn.data_type.FLOAT)
    scale = g.tensor(name="attn_scale", dim=(1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.FLOAT, is_pass_by_value=True)
    outs = g.sdpa_backward(q, k, v, o, do, stats, attn_scale=scale, use_causal_mask=True)
    for out, width in zip(outs, (d, d, d)):
        out.set_output(True).set_dim((B, H, S, width)).set_stride((S * H * width, width, H * width, 1)).set_data_type(bf)
    g.validate()
    g.build_operation_graph()
    from cudnn.sdpa import graph_analyzer as ga
    from cudnn.sdpa.bwd import engines as bwd_engines

    facts = ga.analyze(g)
    spec = bwd_engines._sm107_d256_native_spec()
    assert facts.dynamic_scale and not facts.thd
    assert bwd_engines.mismatch(spec.capabilities, facts) is None, bwd_engines.mismatch(spec.capabilities, facts)


@requires_dsl
@pytest.mark.L0
def test_device_resident_runtime_scale_is_declined():
    """A tensor attn_scale bound on the device would need a host sync to read: no FROST row admits it."""
    from cudnn.sdpa import graph_analyzer as ga

    if _SM not in (100, 103, 107):
        pytest.skip("the runtime scale rows are SM100 / SM103 / SM107")
    case = _Thd(128, False)
    g, pack, out, scale_t = case.graph(None, None)
    scale_t.set_is_pass_by_value(False)
    g.validate()
    g.build_operation_graph()
    facts = ga.analyze(g)
    assert facts.dynamic_scale and ga.runtime_scale_decline(facts) is not None


# TransformerEngine's packed QKV layouts: the slices of one buffer it binds AS THEY ARE, (B, S, H, D) or (S, B, H, D)
# shaped, for a graph that declares (B, H, S, D) with their strides. Each spells (q, k, v) as (buffer, slot) pairs.
PACKED_LAYOUTS = {
    "bshd_bs2hd": ("bshd", "bs2hd", "bs2hd"),
    "sbhd_sb2hd": ("sbhd", "sb2hd", "sb2hd"),
    "bs3hd": ("bs3hd",) * 3,
    "sb3hd": ("sb3hd",) * 3,
    "sbh3d": ("sbh3d",) * 3,
}
PACKED_ROWS = (
    # (engine, device ccs serving it, ccs where it also takes a runtime scale, head dim)
    ("sdpa_fwd_sm100_d128_multi_q", (100, 103), (100,), 64),
    ("sdpa_fwd_sm100_d128_multi_q", (100, 103), (100,), 96),
    ("sdpa_fwd_sm100_d128_multi_q", (100, 103), (100,), 128),
    ("sdpa_fwd_sm100_d256_lookahead", (100, 103), (100,), 256),
    ("sdpa_fwd_sm100_d512_2x2", (100, 103), (100, 103), 512),
    ("sdpa_fwd_sm107_d512_2x2", (107,), (107,), 512),
)


def _packed_operands(layout, b, s, h, d):
    """Bound (q, k, v, o) tensors in TransformerEngine's storage shapes, and their (B, H, S, D) views."""
    bufs, bound = {}, []
    for role, form in zip("qkv", PACKED_LAYOUTS[layout]):
        slot = "qkv".index(role) - (1 if form.endswith("2hd") else 0)
        if form in ("bshd", "sbhd"):
            t = torch.randn(*((b, s) if form == "bshd" else (s, b)), h, d, device="cuda", dtype=torch.bfloat16)
        else:
            n = 2 if form.endswith("2hd") else 3
            if form not in bufs:
                lead = (b, s) if form.startswith("bs") else (s, b)
                inner = (h, n, d) if form == "sbh3d" else (n, h, d)
                bufs[form] = torch.randn(*lead, *inner, device="cuda", dtype=torch.bfloat16)
            t = bufs[form][:, :, :, slot] if form == "sbh3d" else bufs[form][:, :, slot]
        bound.append(t)
    sb = PACKED_LAYOUTS[layout][0].startswith("sb")
    bound.append(torch.empty(s, b, h, d, device="cuda", dtype=torch.bfloat16) if sb else torch.empty(b, s, h, d, device="cuda", dtype=torch.bfloat16))
    views = [t.permute(1, 2, 0, 3) if sb else t.permute(0, 2, 1, 3) for t in bound]
    return bound, views


def _check_packed_layout(layout, engine, sms, runtime_sms, d, runtime, b=2, s=256, h=4):
    if _SM not in sms or (runtime and _SM not in runtime_sms):
        pytest.skip(f"{engine}: serves sm_{sms}, a runtime scale on sm_{runtime_sms}; have sm_{_SM}")
    torch.manual_seed(0)
    (q, k, v, o), views = _packed_operands(layout, b, s, h, d)
    g = cudnn.pygraph(io_data_type=cudnn.data_type.BFLOAT16, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    tq, tk, tv = (g.tensor(name=n, dim=list(t.shape), stride=list(t.stride()), data_type=cudnn.data_type.BFLOAT16) for n, t in zip("qkv", views))
    pack = {tq: q, tk: k, tv: v}
    scale = d**-0.5
    if runtime:
        attn_scale = g.tensor(name="attn_scale", dim=(1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.FLOAT, is_pass_by_value=True)
        pack[attn_scale] = torch.full((1, 1, 1, 1), scale, dtype=torch.float32)
    else:
        attn_scale = scale
    out, _ = g.sdpa(q=tq, k=tk, v=tv, attn_scale=attn_scale, generate_stats=False, use_causal_mask=True)
    out.set_output(True).set_dim(list(views[3].shape)).set_stride(list(views[3].stride()))
    pack[out] = o
    ws = _build(g, engine)
    o.fill_(float("nan"))
    g.execute(pack, ws)
    torch.cuda.synchronize()
    ref = torch.nn.functional.scaled_dot_product_attention(*(t.float() for t in views[:3]), is_causal=True, scale=scale)
    err = (views[3].float() - ref).abs().max().item()
    assert torch.isfinite(views[3]).all() and err <= 0.02 * ref.abs().max().item() + 2e-3, f"{engine} {layout}: max error {err:.3e}"


_PACKED_IDS = [f"{row[0]}-d{row[3]}" for row in PACKED_ROWS]


@requires_dsl
@pytest.mark.L0
@pytest.mark.parametrize("runtime", [False, True], ids=["static", "runtime"])
@pytest.mark.parametrize("row", PACKED_ROWS, ids=_PACKED_IDS)
@pytest.mark.parametrize("layout", ["bshd_bs2hd", "sbh3d"])
def test_packed_qkv_views_bind_as_declared(layout, row, runtime):
    """Q / K / V bound as the strided slices of TransformerEngine's packed buffers serve as the declared (B, H, S, D)
    views, as on the backend, under a static and a runtime scale."""
    _check_packed_layout(layout, *row, runtime)


@requires_dsl
@pytest.mark.L1
@pytest.mark.parametrize("runtime", [False, True], ids=["static", "runtime"])
@pytest.mark.parametrize("row", PACKED_ROWS, ids=_PACKED_IDS)
@pytest.mark.parametrize("layout", ["sbhd_sb2hd", "bs3hd", "sb3hd"])
def test_packed_qkv_views_bind_as_declared_other_layouts(layout, row, runtime):
    """The other packed layouts of :func:`test_packed_qkv_views_bind_as_declared`."""
    _check_packed_layout(layout, *row, runtime)


@requires_dsl
@pytest.mark.L0
@pytest.mark.parametrize("runtime", [False, True], ids=["static", "runtime"])
@pytest.mark.parametrize("row", PACKED_ROWS, ids=_PACKED_IDS)
@pytest.mark.parametrize("layout", ["bshd_bs2hd", "bs3hd", "sb3hd"])
def test_packed_qkv_views_bind_as_declared_when_heads_equal_sequence_length(layout, row, runtime):
    """With H == S a (B, S, H, D) slice has the shape of its (B, H, S, D) declaration; the declaration still names the
    axes."""
    _check_packed_layout(layout, *row, runtime, b=1, s=256, h=256)
