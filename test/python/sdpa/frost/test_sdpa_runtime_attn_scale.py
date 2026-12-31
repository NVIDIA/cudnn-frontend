# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A runtime attn_scale on the FROST rows that serve it.

The graph declares attn_scale as a pass-by-value FP32 (1, 1, 1, 1) tensor, the form TransformerEngine binds, over THD
(packed ragged) Q/K/V/O with per-sequence lengths. One built plan runs with scales that change between executes,
including a negative scale and zero, the last zero with raw logits of +-2^100. Each output is checked against an FP32
reference, and each nonzero value also byte for byte against the plan of a graph that declares the same value statically.

The dense forward rows TransformerEngine reaches also run over its packed QKV layouts, whose Q / K / V it binds as
strided slices of one buffer, under a static and a runtime scale.

A device-resident FP32 (1, 1, 1, 1) attn_scale (the form FlashInfer binds when its Q / K calibration scales are tensors)
is read by the SM100 D128 multi-Q and single-Q, SM107 D128 multi-Q and D256 lookahead, and SM120 general and D256 half kernels
at launch: values written to the same device buffer between executes and between
CUDA Graph replays, negative and zero included, are each checked against the reference. Zero is attention with equal weight
on the live keys.
"""

import re

import pytest
import torch

import cudnn
from frost_test_utils import _SM, offers_engine, requires_dsl, select_engine

LENGTHS = (130, 67)  # ragged, off the 128-key tile
HQ, HKV = 4, 2
CASES = (
    # (direction, engine, device ccs, head dim, signs the row refuses at execute: "-" negative, "0" zero)
    ("fwd", "sdpa_fwd_sm100_d128_multi_q", (100, 103), 128, ""),
    ("fwd", "sdpa_fwd_sm100_d256_lookahead", (100, 103), 256, ""),
    ("fwd", "sdpa_fwd_sm100_d512_2x2", (100, 103), 512, ""),
    ("fwd", "sdpa_fwd_sm100_d512_role_split", (100, 103), 512, "-0"),
    ("fwd", "sdpa_fwd_sm107_d128_multi_q", (107,), 128, "-0"),
    ("fwd", "sdpa_fwd_sm107_d256_lookahead", (107,), 256, "-0"),
    ("fwd", "sdpa_fwd_sm107_d512_2x2", (107,), 512, ""),
    ("fwd", "sdpa_fwd_sm120_f16_general", (120,), 128, "-0"),
    ("fwd", "sdpa_fwd_sm120_d256_all_compute", (120,), 256, "-0"),
    ("fwd", "sdpa_fwd_sm80_f16_k_prefetch", (80, 86, 89), 128, "-0"),
    ("fwd", "sdpa_fwd_sm90_d128_multi_q", (90,), 128, ""),
    ("fwd", "sdpa_fwd_sm90_f16_three_wg", (90,), 512, "-0"),
    ("bwd", "sdpa_bwd_sm100_d512_role_split", (100, 103), 512, ""),
    ("bwd", "sdpa_bwd_sm100_d256", (100, 103), 256, ""),
    ("bwd", "sdpa_bwd_sm100_d128_accumulation", (100, 103, 107), 128, "-0"),
    ("bwd", "sdpa_bwd_sm107_d256_f16_4x1", (107,), 256, ""),
    ("bwd", "sdpa_bwd_sm107_d512", (107,), 512, ""),
    ("bwd", "sdpa_bwd_sm120_f16_two_subgroup", (120,), 128, ""),
    ("bwd", "sdpa_bwd_sm89", (86, 89), 64, ""),
    ("bwd", "sdpa_bwd_sm80_f16_two_subgroup", (80,), 128, ""),
)


# Backward rows whose THD dQ reduction over KV tiles has one fixed order: their dQ is byte-compared with the static plan.
# Other rows may reduce dQ through FP32 atomics in any order; their dQ is checked against the reference only.
ORDERED_DQ = frozenset({"sdpa_bwd_sm100_d512_role_split", "sdpa_bwd_sm100_d256"})

# Rows whose runtime-scale kernel applies a negative sign differently from the constant plan's compiled negative mode: a
# negative value is checked against the reference only. A positive value is still byte-compared.
SIGNED_BODY = frozenset({"sdpa_fwd_sm90_d128_multi_q"})

# Refusing rows whose error must name an offered row that admits the same graph and serves any sign, and the device ccs
# where such a row exists. On cc 10.7 no other FROST backward row serves the D128 graph at a runtime scale of any sign.
NAMES_ANY_SIGN = {"sdpa_fwd_sm100_d512_role_split": (100, 103), "sdpa_bwd_sm100_d128_accumulation": (100, 103)}

# Rows that keep a constant attn_scale: the SM80 bodies compiled for a later part and the cc 10.7 D256-geometry envelope.
CONSTANT_SCALE_ROWS = (
    # (direction, engine, device ccs, head dim)
    ("fwd", "sdpa_fwd_prefill_sm80_later_parts", (90, 100, 103, 107, 120, 121), 128),
    ("bwd", "sdpa_bwd_sm90_f16_two_subgroup", (90,), 128),
    ("bwd", "sdpa_bwd_sm100_f16_two_subgroup", (100, 103, 107), 128),
    ("bwd", "sdpa_bwd_sm107_d256_envelope", (107,), 192),
)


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

    def graph(self, scale, stats, device=False):
        """The graph, its variant pack and its outputs. ``scale`` None declares a runtime (pass-by-value) scale, or with
        ``device`` a device-resident one; ``stats`` is the forward Stats a backward graph reads."""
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
            attn_scale = g.tensor(name="attn_scale", dim=(1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.FLOAT, is_pass_by_value=not device)
            # Rebound per execute; the device buffer is rewritten in place.
            pack[attn_scale] = torch.zeros(1, 1, 1, 1, dtype=torch.float32, device="cuda") if device else torch.zeros(1, dtype=torch.float32)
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
    """Build the plan of row ``engine``: its ranked entry, or an explicit plan where the heuristics rank another row first."""
    from cudnn.engines import manifest

    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    if offers_engine(g, engine):
        select_engine(g, engine)
    else:
        g.create_execution_plan(next(e for e in manifest.engines_for(g) if e.name == engine).engine_id, {})
        g.select_plan(g.get_execution_plan_count() - 1)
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


@requires_dsl
@pytest.mark.L0
@pytest.mark.parametrize("direction, engine, sms, d, refused", CASES, ids=[c[1] for c in CASES])
def test_runtime_scale_changes_between_executes(direction, engine, sms, d, refused):
    if _SM not in sms:
        pytest.skip(f"{engine}: the runtime scale is admitted on sm_{sms}; have sm_{_SM}")
    case = _Thd(d, direction == "bwd")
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
        if (scale < 0 and "-" in refused) or (scale == 0 and "0" in refused):
            # A sign the row's constant admission refuses: refused at execute, never computed.
            with pytest.raises(ValueError, match="attn_scale") as refusal:
                _run(g, pack, out, ws)
            named = re.search(r"such as engine (\d+) \((\w+)\), which serves any sign", str(refusal.value))
            assert named or _SM not in NAMES_ANY_SIGN.get(engine, ()), f"{engine}: the refusal names no any-sign engine: {refusal.value}"
            if named:
                from cudnn.engines import manifest

                engine_id, name = int(named.group(1)), named.group(2)
                # The named engine serves this graph at this scale, under the id the message gives.
                ga, pa, oa, sa = case.graph(None, stats)
                pa[sa] = torch.tensor([scale], dtype=torch.float32)
                wa = _build(ga, name)
                assert {e.engine_id for e in manifest.engines_for(ga) if e.name == name} == {
                    engine_id
                }, f"{engine}: the refusal names {name} as engine {engine_id}"
                _check(_run(ga, pa, oa, wa), ref, f"{name}, named by {engine}, scale {scale:+.4f}")
            continue
        got = _run(g, pack, out, ws)
        _check(got, ref, f"{engine} scale {scale:+.4f}{' (logits 2^100)' if huge else ''}")
        if scale > 0.0 or (scale < 0.0 and engine not in SIGNED_BODY):
            gs, ps, os_, _ = case.graph(scale, stats)
            got_static = _run(gs, ps, os_, _build(gs, engine))
            _check(got_static, ref, f"{engine} static scale {scale:+.4f}")
            for name in (n for n in got if not (direction == "bwd" and n == "dq" and engine not in ORDERED_DQ)):
                assert torch.equal(
                    got[name].view(torch.uint8), got_static[name].view(torch.uint8)
                ), f"{engine} scale {scale}: {name} differs from the static plan"


@requires_dsl
@pytest.mark.L0
@pytest.mark.parametrize("direction, engine, sms, d", CONSTANT_SCALE_ROWS, ids=[c[1] for c in CONSTANT_SCALE_ROWS])
def test_constant_scale_row_declines_a_runtime_scale(direction, engine, sms, d):
    """The row declines the graph whose attn_scale is a runtime tensor and serves the same graph with a constant one."""
    from cudnn.engines import manifest

    if _SM not in sms:
        pytest.skip(f"{engine} runs on sm_{sms}; have sm_{_SM}")
    case = _Thd(d, direction == "bwd")
    stats = (torch.empty_like(case.q), torch.empty(case.T, HQ, 1, dtype=torch.float32, device="cuda")) if direction == "bwd" else None
    g, _, _, _ = case.graph(None, stats)
    g.validate()
    g.build_operation_graph()
    g.create_execution_plan(next(e for e in manifest.engines_for(g) if e.name == engine).engine_id, {})
    g.select_plan(g.get_execution_plan_count() - 1)
    with pytest.raises(NotImplementedError, match="attn_scale"):
        g.check_support()
    scale = d**-0.5
    ref = case.reference(scale)
    if direction == "bwd":
        stats[0].copy_(ref["o"].to(torch.bfloat16))
        stats[1].copy_(ref["lse"].unsqueeze(-1))
    gs, ps, os_, _ = case.graph(scale, stats)
    _check(_run(gs, ps, os_, _build(gs, engine)), ref, f"{engine} static scale {scale:+.4f}")


DEVICE_SCALE_ROWS = (
    # (engine, device ccs, head dim)
    ("sdpa_fwd_sm100_d128_multi_q", (100, 103), 128),
    ("sdpa_fwd_sm100_d128_multi_q", (100, 103), 64),
    ("sdpa_fwd_sm120_f16_general", (120, 121), 128),
    ("sdpa_fwd_sm120_f16_general", (120, 121), 64),
    ("sdpa_fwd_sm120_d256_all_compute", (120, 121), 256),
    ("sdpa_fwd_sm100_d256_lookahead", (100, 103), 256),
    ("sdpa_fwd_sm90_f16_three_wg", (90,), 128),
    ("sdpa_fwd_sm90_f16_three_wg", (90,), 256),
    ("sdpa_fwd_sm107_d128_multi_q", (107,), 128),
    ("sdpa_fwd_sm107_d256_lookahead", (107,), 256),
)


@requires_dsl
@pytest.mark.L0
@pytest.mark.parametrize("engine, sms, d", DEVICE_SCALE_ROWS, ids=[f"{c[0]}-d{c[2]}" for c in DEVICE_SCALE_ROWS])
def test_device_scale_changes_between_executes_and_replays(engine, sms, d):
    if _SM not in sms:
        pytest.skip(f"{engine}: a device attn_scale is read on sm_{sms}; have sm_{_SM}")
    case = _Thd(d, False)
    g, pack, out, scale_t = case.graph(None, None, device=True)
    ws = _build(g, engine)
    value = pack[scale_t]
    for scale, huge in [(scale, False) for scale in _scales(d)] + [(0.0, True)]:
        if huge:
            # Raw logits +-2^100: at scale 0 every unmasked key still gets equal weight.
            case.q[..., 0] = 2.0**50
            case.k[..., 0] = torch.where(torch.arange(case.T, device="cuda")[:, None] % 2 == 0, 2.0**50, -(2.0**50))
        value.fill_(scale)
        got = _run(g, pack, out, ws)
        ref = case.reference(scale)
        _check(got, ref, f"{engine} device scale {scale:+.4f}{' (logits 2^100)' if huge else ''}")

    # A CUDA Graph captured once reads the device scale at every replay.
    case = _Thd(d, False)
    g, pack, out, scale_t = case.graph(None, None, device=True)
    ws = _build(g, engine)
    value = pack[scale_t]
    value.fill_(1.0)
    g.execute(pack, ws)  # warm: compile and first-launch work stay out of the capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g.execute(pack, ws)
    for scale in _scales(d):
        value.fill_(scale)
        for buf in out.values():
            buf.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        _check({k: v.clone() for k, v in out.items()}, case.reference(scale), f"{engine} device scale {scale:+.4f} (graph replay)")


DENSE_LENGTHS = (150, 77)  # padded (B, H, S, D) with S = 192: rows and keys past each length are padding
DENSE_S = 192
DENSE_ROWS = (
    tuple(("sdpa_fwd_sm100_d128_multi_q", (100, 103), f, 128) for f in ("padded", "sink", "score_outputs", "stats_log2"))
    + tuple(("sdpa_fwd_sm120_f16_general", (120, 121), f, 128) for f in ("padded", "sink", "stats_log2"))
    + tuple(("sdpa_fwd_sm90_f16_three_wg", (90,), f, 128) for f in ("padded", "sink", "stats_log2"))
    + (("sdpa_fwd_sm90_f16_three_wg", (90,), "padded", 256),)
    + tuple(("sdpa_fwd_sm107_d128_multi_q", (107,), f, 128) for f in ("padded", "sink", "score_outputs", "stats_log2"))
)


def _dense_device_case(feature, d=128):
    """A padded dense causal graph with a device-resident attn_scale and ``feature``; its pack, outputs, scale buffer and
    an FP64 reference ``ref(scale)`` over the live rows."""
    torch.manual_seed(0)
    B, S, bf = len(DENSE_LENGTHS), DENSE_S, torch.bfloat16
    q = torch.randn(B, HQ, S, d, device="cuda", dtype=bf)
    k = torch.randn(B, HKV, S, d, device="cuda", dtype=bf)
    v = torch.randn(B, HKV, S, d, device="cuda", dtype=bf)
    sink = torch.linspace(-1.0, 2.0, HQ, device="cuda", dtype=torch.float32).view(1, HQ, 1, 1)
    lens = torch.tensor(DENSE_LENGTHS, dtype=torch.int32, device="cuda").view(-1, 1, 1, 1)
    g = cudnn.pygraph(io_data_type=cudnn.data_type.BFLOAT16, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    pack = {}

    def inp(name, t, dt=None):
        node = g.tensor(name=name, dim=tuple(t.shape), stride=tuple(t.stride()), data_type=dt or _dtype(t))
        pack[node] = t
        return node

    qn, kn, vn = inp("q", q), inp("k", k), inp("v", v)
    scale_t = g.tensor(name="attn_scale", dim=(1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.FLOAT, is_pass_by_value=False)
    value = torch.zeros(1, 1, 1, 1, dtype=torch.float32, device="cuda")
    pack[scale_t] = value
    sq, skv = inp("sq", lens, cudnn.data_type.INT32), inp("skv", lens, cudnn.data_type.INT32)
    out = {"o": torch.empty_like(q), "lse": torch.empty(B, HQ, S, 1, dtype=torch.float32, device="cuda")}
    kw = dict(
        attn_scale=scale_t,
        use_padding_mask=True,
        seq_len_q=sq,
        seq_len_kv=skv,
        diagonal_alignment=cudnn.diagonal_alignment.TOP_LEFT,
        diagonal_band_right_bound=0,
        generate_stats=True,
        stats_use_log2=feature == "stats_log2",
    )
    if feature == "sink":
        kw["sink_token"] = inp("sink", sink)
    if feature == "score_outputs":
        for name in ("score_max", "score_sum_exp"):
            node = g.tensor(name=name, dim=(B, HQ, S, 1), stride=(HQ * S, S, 1, 1), data_type=cudnn.data_type.FLOAT)
            node.set_output(True)
            out[name] = torch.empty(B, HQ, S, 1, dtype=torch.float32, device="cuda")
            pack[node] = out[name]
            kw[name] = node
    o, lse = g.sdpa(qn, kn, vn, **kw)
    o.set_output(True).set_dim(tuple(q.shape)).set_stride(tuple(q.stride())).set_data_type(cudnn.data_type.BFLOAT16)
    lse.set_output(True).set_dim((B, HQ, S, 1)).set_stride((HQ * S, S, 1, 1)).set_data_type(cudnn.data_type.FLOAT)
    pack[o], pack[lse] = out["o"], out["lse"]

    def ref(scale):
        r = {name: [] for name in out}
        rep = HQ // HKV
        for b, n in enumerate(DENSE_LENGTHS):
            qb, kb, vb = (t[b, :, :n].double() for t in (q, k, v))
            s = (qb @ kb.repeat_interleave(rep, 0).transpose(-1, -2)) * scale
            s = s.masked_fill(torch.ones(n, n, dtype=torch.bool, device="cuda").triu(1), float("-inf"))
            if feature == "sink":
                s = torch.cat([s, sink.double().view(HQ, 1, 1).expand(HQ, n, 1)], -1)
            p = torch.softmax(s, -1)[..., :n]
            r["o"].append(p @ vb.repeat_interleave(rep, 0))
            lse_b = torch.logsumexp(s, -1, keepdim=True)
            r["lse"].append(lse_b * (1.4426950408889634 if feature == "stats_log2" else 1.0))
            if feature == "score_outputs":
                m = s.amax(-1, keepdim=True)
                r["score_max"].append(m)
                r["score_sum_exp"].append(torch.exp(s - m).sum(-1, keepdim=True))
        return r

    return g, pack, out, value, ref


@requires_dsl
@pytest.mark.L0
@pytest.mark.parametrize("engine, sms, feature, d", DENSE_ROWS, ids=[f"{c[0]}-{c[2]}" + ("" if c[3] == 128 else f"-d{c[3]}") for c in DENSE_ROWS])
def test_dense_device_scale(engine, sms, feature, d):
    """The dense (padded) launch of each device-scale row reads a device-resident attn_scale, alone and with each output or
    operand the row admits beside it; every live row is checked against the FP64 reference at each sign and at zero."""
    if _SM not in sms:
        pytest.skip(f"{engine}: a device attn_scale is read on sm_{sms}; have sm_{_SM}")
    g, pack, out, value, ref = _dense_device_case(feature, d)
    ws = _build(g, engine)
    for scale in _scales(d):
        value.fill_(scale)
        got = _run(g, pack, out, ws)
        want = ref(scale)
        for b, n in enumerate(DENSE_LENGTHS):
            live = {name: got[name][b, :, :n] for name in got}
            _check(live, {name: want[name][b] for name in want}, f"{engine} dense {feature} device scale {scale:+.4f} batch {b}")


@pytest.mark.L0
def test_device_scale_refuses_a_producer_shorter_than_one_element():
    """An override can describe an empty FP32 producer as the (1, 1, 1, 1) scale: the address is aligned and non-null but
    spans no element, and the kernel loads element 0 unconditionally. Reading the scale refuses it; a producer of one
    element, and a bare address of unknown span, pass. Host metadata only: nothing is launched."""
    from types import SimpleNamespace

    from cudnn import _pybind_module as native
    from cudnn.sdpa.fwd.prepared import DeviceScale

    spec, addr, unit = SimpleNamespace(device_index=0), 0x10000, [1, 1, 1, 1]
    reader = DeviceScale.__new__(DeviceScale)
    reader._index = 0

    def read(shape, span_bytes):
        pack = native.VariantPackNative(1)
        pack.set_operand(0, addr, shape, [1] * len(shape), 2, 32, 1, span_bytes, 2, 0)  # FP32 on CUDA device 0
        pack.override_operand(0, unit, unit, 2, 32, 1)
        return reader.read(spec, SimpleNamespace(native=pack))

    with pytest.raises(ValueError, match="spans 0 elements"):
        read([0], 0)
    assert read(unit, 4) == addr
    assert read(unit, -1) == addr


@requires_dsl
@pytest.mark.L0
def test_device_resident_scale_rows():
    """The D128 multi-Q row reads a device-resident attn_scale; a row without the load declines it."""
    from cudnn.sdpa import graph_analyzer as ga
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    case = _Thd(128, False)
    g, pack, out, scale_t = case.graph(None, None, device=True)
    g.validate()
    g.build_operation_graph()
    facts = ga.analyze(g)
    assert facts.dynamic_scale and ga.device_scale(facts)
    assert ga.runtime_scale_decline(facts) is not None and ga.runtime_scale_decline(facts, device_ok=True) is None
    rows = {spec.name: spec for spec in ENGINE_SPECS}
    assert rows["sdpa_fwd_sm100_d128_multi_q"].capabilities.device_scale
    assert rows["sdpa_fwd_sm100_d128_single_q"].capabilities.device_scale
    assert not rows["sdpa_fwd_sm100_bi"].capabilities.device_scale
    assert rows["sdpa_fwd_sm120_f16_general"].capabilities.device_scale
    assert rows["sdpa_fwd_sm120_d256_all_compute"].capabilities.device_scale
    assert rows["sdpa_fwd_sm90_f16_three_wg"].capabilities.device_scale
    # The SM90 batch-invariant class derived from the three-warpgroup row keeps a build-time scale.
    assert not rows["sdpa_fwd_sm90_bi"].capabilities.device_scale
    # The SM120 rows beside the general body that do not load it, the batch-invariant class derived from it included.
    for name in ("sdpa_fwd_prefill_sm120", "sdpa_fwd_sm120_bi"):
        assert not rows[name].capabilities.device_scale, name
    assert not rows["sdpa_fwd_sm100_bi_multi_q"].capabilities.device_scale
    assert rows["sdpa_fwd_sm100_d256_lookahead"].capabilities.device_scale
    assert rows["sdpa_fwd_sm107_d128_multi_q"].capabilities.device_scale
    assert rows["sdpa_fwd_sm107_d256_lookahead"].capabilities.device_scale
    assert rows["sdpa_fwd_sm107_shared_single_q"].capabilities.device_scale
    assert not rows["sdpa_fwd_sm107_bi"].capabilities.device_scale
    assert rows["sdpa_fwd_sm107_shared_d256_lookahead"].capabilities.device_scale
    assert not rows["sdpa_fwd_sm107_bi_lookahead"].capabilities.device_scale
    # The batch-invariant placement derived from the lookahead row keeps a build-time scale.
    bi_lookahead = rows["sdpa_fwd_sm100_bi_lookahead"].capabilities
    assert not bi_lookahead.device_scale
    wide, _, _, _ = _Thd(256, False).graph(None, None, device=True)
    wide.validate()
    wide.build_operation_graph()
    wide_facts = ga.analyze(wide)
    assert "device-resident" in (ga.runtime_scale_decline(wide_facts, device_ok=bi_lookahead.device_scale) or "")


PAGED_CASES = {
    # FlashInfer's batch-prefill graph over a paged cache: (Q lengths, KV lengths, page).
    "decode": ((1, 1, 1, 1, 1), (513, 2048, 7, 100, 4000), 16),
    "mtp": ((4, 4, 4, 4), (700, 1900, 33, 4096), 64),
    "prefill": ((37, 300, 1, 128), (37, 812, 64, 128), 16),
}
PAGED_ROWS = {
    # row (the engine, "@d<head dim>" where one engine has several rows): (device ccs, head dim, golden prefix, cases,
    # whether a split plan must rank)
    "sdpa_fwd_sm100_d128_single_q": ((100, 103), 128, "sdpa-fwd-sm100-single-q", ("decode", "mtp"), True),
    "sdpa_fwd_sm120_d256_all_compute": ((120, 121), 256, "sdpa-fwd-sm120-d256-all-compute", ("prefill", "mtp"), False),
    "sdpa_fwd_sm100_d256_lookahead": ((100, 103), 256, "sdpa-fwd-sm100-d256-lookahead", ("prefill", "mtp"), False),
    "sdpa_fwd_sm90_f16_three_wg": ((90,), 128, "sdpa-fwd-sm90-three-wg", ("decode", "mtp", "prefill"), False),
    # Exact D64 reaches the three-warpgroup body over paged K/V (FlashInfer's D64 batch prefill).
    "sdpa_fwd_sm90_f16_three_wg@d64": ((90,), 64, "sdpa-fwd-sm90-three-wg-d64", ("decode", "prefill"), False),
    "sdpa_fwd_sm107_d128_multi_q": ((107,), 128, "sdpa-fwd-sm107-multi-q", ("decode", "mtp", "prefill"), False),
    # The SM100 D128 single-Q body as Rubin loads it for paged MTP.
    "sdpa_fwd_sm107_shared_single_q": ((107,), 128, "sdpa-fwd-sm107-shared-single-q", ("mtp",), False),
    # The SM100 D256 lookahead body as Rubin loads it for paged THD prefill.
    "sdpa_fwd_sm107_shared_d256_lookahead": ((107,), 256, "sdpa-fwd-sm107-shared-d256-lookahead", ("prefill", "mtp"), False),
}


class _PagedThd:
    """FlashInfer's cudnn_batch_prefill graph: ragged THD Q / O / Stats, paged K / V, per-request lengths, the bottom-right causal
    diagonal and a device-resident (1, 1, 1, 1) FP32 attn_scale (or a float)."""

    def __init__(self, q_lens, kv_lens, page, d=128, hq=8, hkv=2):
        torch.manual_seed(0)
        self.q_lens, self.kv_lens, self.page, self.d, self.hq, self.hkv = q_lens, kv_lens, page, d, hq, hkv
        self.B, self.T = len(q_lens), sum(q_lens)
        bf = torch.bfloat16
        self.q = torch.randn(self.T, hq, d, device="cuda", dtype=bf)
        pages = [-(-n // page) for n in kv_lens]
        self.k_pool = torch.randn(sum(pages), hkv, page, d, device="cuda", dtype=bf)
        self.v_pool = torch.randn(sum(pages), hkv, page, d, device="cuda", dtype=bf)
        perm = torch.randperm(sum(pages), generator=torch.Generator().manual_seed(1)).to(torch.int32)
        self.table = torch.zeros(self.B, 1, max(pages), 1, dtype=torch.int32)
        start = 0
        for b, n in enumerate(pages):
            self.table[b, 0, :n, 0] = perm[start : start + n]
            start += n
        self.table = self.table.cuda()

    def reference(self, scale):
        o, lse = [], []
        rep = self.hq // self.hkv
        for b, (start, n, kv) in enumerate(zip(_prefix(self.q_lens), self.q_lens, self.kv_lens)):
            ids = self.table[b, 0, : -(-kv // self.page), 0].long()
            k, v = (pool[ids].permute(1, 0, 2, 3).reshape(self.hkv, -1, self.d)[:, :kv].double() for pool in (self.k_pool, self.v_pool))
            q = self.q[start : start + n].double().transpose(0, 1)
            s = (q @ k.repeat_interleave(rep, 0).transpose(-1, -2)) * scale
            keep = torch.arange(kv, device="cuda")[None, :] <= torch.arange(n, device="cuda")[:, None] + (kv - n)
            s = s.masked_fill(~keep, float("-inf"))
            o.append((torch.softmax(s, -1) @ v.repeat_interleave(rep, 0)).transpose(0, 1))
            lse.append(torch.logsumexp(s, -1).transpose(0, 1))
        return {"o": torch.cat(o), "lse": torch.cat(lse)}

    def graph(self, scale=None):
        """``scale`` None declares the device-resident scale; a float declares it on the host."""
        B, T, d, hq, hkv = self.B, self.T, self.d, self.hq, self.hkv
        g = cudnn.pygraph(io_data_type=cudnn.data_type.BFLOAT16, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
        pack = {}

        def offsets(name, width):
            off = g.tensor(name=name + "_off", dim=(B + 1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT32)
            pack[off] = torch.tensor([p * hq * width for p in _prefix(self.q_lens)], dtype=torch.int32, device="cuda")
            return off

        def inp(name, t, dt=cudnn.data_type.INT32):
            node = g.tensor(name=name, dim=tuple(t.shape), stride=tuple(t.stride()), data_type=dt)
            pack[node] = t
            return node

        q = g.tensor(name="q", dim=(B, hq, T, d), stride=(T * hq * d, d, hq * d, 1), data_type=cudnn.data_type.BFLOAT16)
        q.set_ragged_offset(offsets("q", d))
        pack[q] = self.q
        k, v = inp("k", self.k_pool, cudnn.data_type.BFLOAT16), inp("v", self.v_pool, cudnn.data_type.BFLOAT16)
        lens = lambda xs: torch.tensor(xs, dtype=torch.int32, device="cuda").view(-1, 1, 1, 1)  # noqa: E731
        scale_t = scale
        if scale is None:
            scale_t = g.tensor(name="attn_scale", dim=(1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.FLOAT, is_pass_by_value=False)
            pack[scale_t] = torch.zeros(1, 1, 1, 1, dtype=torch.float32, device="cuda")
        o, lse = g.sdpa(
            q,
            k,
            v,
            attn_scale=scale_t,
            generate_stats=True,
            use_padding_mask=True,
            seq_len_q=inp("sq", lens(self.q_lens)),
            seq_len_kv=inp("skv", lens(self.kv_lens)),
            paged_attention_k_table=inp("tk", self.table),
            paged_attention_v_table=inp("tv", self.table),
            paged_attention_max_seq_len_kv=max(self.kv_lens),
            use_causal_mask_bottom_right=True,
        )
        out = {"o": torch.empty_like(self.q), "lse": torch.empty(T, hq, 1, dtype=torch.float32, device="cuda")}
        for name, node, width in (("o", o, d), ("stats", lse, 1)):
            buf = out["o" if name == "o" else "lse"]
            node.set_output(True).set_dim((B, hq, T, width)).set_stride((T * hq * width, width, hq * width, 1)).set_data_type(_dtype(buf))
            node.set_ragged_offset(offsets(name, width))
            pack[node] = buf
        return g, pack, out, (pack[scale_t] if scale is None else None)


def _paged_row(row):
    sms, d, prefix, _, must_split = PAGED_ROWS[row]
    engine = row.partition("@")[0]
    if _SM not in sms:
        pytest.skip(f"{engine}: a device attn_scale is read on sm_{sms}; have sm_{_SM}")
    return engine, d, prefix, must_split


def _ranked(g, engine):
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    return [i for i in range(len(g.plans)) if g.get_plan_name_at_index(i).startswith(engine + "[")]


@requires_dsl
@pytest.mark.L0
@pytest.mark.parametrize("row, case_id", [(r, c) for r, spec in PAGED_ROWS.items() for c in spec[3]])
def test_paged_thd_device_scale(row, case_id):
    """A device-scale row reads a device-resident attn_scale on FlashInfer's paged batch-prefill graph, through every ranked
    split of the row (the THD split hosts included), at each sign and at zero, and across CUDA Graph replays; the default
    plan of the device-scale graph is the default plan of the same graph at a float scale."""
    engine, d, _, must_split = _paged_row(row)
    q_lens, kv_lens, page = PAGED_CASES[case_id]
    case = _PagedThd(q_lens, kv_lens, page, d=d)

    g_float = case.graph(scale=d**-0.5)[0]
    _ranked(g_float, engine)
    g_float.check_support()
    g_float.build_plans()
    g, pack, out, value = case.graph()
    plans = _ranked(g, engine)
    assert plans, f"{engine} declines the device-scale graph"
    g.check_support()
    g.build_plans()
    assert getattr(g.selected_engine, "name", "backend") == getattr(g_float.selected_engine, "name", "backend")

    seen = set()
    for i in plans:
        split = g.plans[i].knobs.split_kv
        if split in seen:
            continue
        seen.add(split)
        g.select_plan(i)
        g.build_plans()
        ws = torch.empty(max(g.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
        for scale in _scales(d):
            value.fill_(scale)
            _check(_run(g, pack, out, ws), case.reference(scale), f"{g.get_plan_name_at_index(i)} device scale {scale:+.4f}")
    assert not must_split or any((s or 1) > 1 for s in seen), f"no split plan ranked: {seen}"

    # A CUDA Graph captured once reads the device scale at every replay.
    value.fill_(1.0)
    g.execute(pack, ws)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g.execute(pack, ws)
    for scale in _scales(d):
        value.fill_(scale)
        for buf in out.values():
            buf.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        _check({k: v.clone() for k, v in out.items()}, case.reference(scale), f"{engine} device scale {scale:+.4f} (graph replay)")


@requires_dsl
@pytest.mark.L0
@pytest.mark.parametrize(
    "row, case_id, scale",
    [
        ("sdpa_fwd_sm100_d128_single_q", "decode", -(128**-0.5)),
        ("sdpa_fwd_sm100_d128_single_q", "mtp", 0.0),
        ("sdpa_fwd_sm120_d256_all_compute", "mtp", -0.0625),
        ("sdpa_fwd_sm120_d256_all_compute", "prefill", 0.0),
        ("sdpa_fwd_sm100_d256_lookahead", "mtp", 0.0),
        ("sdpa_fwd_sm100_d256_lookahead", "prefill", -0.0625),
        ("sdpa_fwd_sm90_f16_three_wg", "decode", -(128**-0.5)),
        ("sdpa_fwd_sm90_f16_three_wg@d64", "prefill", 0.0),
        ("sdpa_fwd_sm107_d128_multi_q", "mtp", -(128**-0.5)),
        ("sdpa_fwd_sm107_d128_multi_q", "prefill", 0.0),
        ("sdpa_fwd_sm107_shared_single_q", "mtp", -(128**-0.5)),
        ("sdpa_fwd_sm107_shared_d256_lookahead", "mtp", -0.0625),
        ("sdpa_fwd_sm107_shared_d256_lookahead", "prefill", 0.0),
    ],
    ids=[
        "single_q-decode-negative",
        "single_q-mtp-zero",
        "d256-mtp-negative",
        "d256-prefill-zero",
        "lookahead-mtp-zero",
        "lookahead-prefill-negative",
        "three_wg-decode-negative",
        "three_wg-d64-prefill-zero",
        "sm107-multi_q-mtp-negative",
        "sm107-multi_q-prefill-zero",
        "sm107-shared-single_q-mtp-negative",
        "sm107-shared-lookahead-mtp-negative",
        "sm107-shared-lookahead-prefill-zero",
    ],
)
def test_paged_thd_device_scale_determinism(row, case_id, scale):
    """Repeatability of a device-scale row's first ranked split plan (its first plan where none splits) with a device-resident
    attn_scale: raw-byte replays under concurrent work into fresh outputs, the FP64 reference at the bound scale, and the
    golden. These rows' split counts follow the batch, so batch invariance is outside their contract."""
    import determinism_utils as det

    engine, d, prefix, must_split = _paged_row(row)
    q_lens, kv_lens, page = PAGED_CASES[case_id]
    case = _PagedThd(q_lens, kv_lens, page, d=d)
    g, pack, out, value = case.graph()
    plans = _ranked(g, engine)
    split_plans = [i for i in plans if (g.plans[i].knobs.split_kv or 1) > 1]
    assert split_plans or not must_split, f"{engine} {case_id}: no split plan ranked"
    plan = (split_plans or plans)[0]
    g.select_plan(plan)
    g.check_support()
    g.build_plans()
    split = g.plans[plan].knobs.split_kv
    ws = torch.empty(max(g.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    value.fill_(scale)
    o_node, lse_node = (node for node, buf in pack.items() if buf is out["o"] or buf is out["lse"])

    def run():
        fresh = {"o": torch.full_like(out["o"], float("nan")), "lse": torch.full_like(out["lse"], float("nan"))}
        g.execute({**pack, o_node: fresh["o"], lse_node: fresh["lse"]}, ws)
        torch.cuda.synchronize()
        return fresh

    got = det.assert_replays(run)
    _check(got, case.reference(scale), f"{engine} split {split} device scale {scale:+.4f}")
    inputs = {"q": case.q, "k": case.k_pool, "v": case.v_pool, "block_table": case.table, "attn_scale": value}
    det.assert_golden(f"{prefix}-paged-thd-{case_id}-split{split}-device-scale{scale:+.4f}", inputs, got)


THD_DETERMINISM = (
    # (engine, device ccs, head dim, scale, golden prefix)
    ("sdpa_fwd_sm107_d256_lookahead", (107,), 256, -(256**-0.5), "sdpa-fwd-sm107-d256-lookahead"),
    ("sdpa_fwd_sm107_d256_lookahead", (107,), 256, 0.0, "sdpa-fwd-sm107-d256-lookahead"),
)


@requires_dsl
@pytest.mark.L0
@pytest.mark.parametrize("engine, sms, d, scale, prefix", THD_DETERMINISM, ids=["sm107-lookahead-negative", "sm107-lookahead-zero"])
def test_thd_device_scale_determinism(engine, sms, d, scale, prefix):
    """Repeatability of a device-scale row's plan over nonpaged ragged THD Q/K/V (causal prefill) with a device-resident
    attn_scale: raw-byte replays under concurrent work into fresh outputs, the FP32 reference and the golden."""
    import determinism_utils as det

    if _SM not in sms:
        pytest.skip(f"{engine}: a device attn_scale is read on sm_{sms}; have sm_{_SM}")
    case = _Thd(d, False)
    g, pack, out, scale_t = case.graph(None, None, device=True)
    ws = _build(g, engine)
    pack[scale_t].fill_(scale)
    o_node, lse_node = (node for node, buf in pack.items() if buf is out["o"] or buf is out["lse"])

    def run():
        fresh = {"o": torch.full_like(out["o"], float("nan")), "lse": torch.full_like(out["lse"], float("nan"))}
        g.execute({**pack, o_node: fresh["o"], lse_node: fresh["lse"]}, ws)
        torch.cuda.synchronize()
        return fresh

    got = det.assert_replays(run)
    _check(got, case.reference(scale), f"{engine} device scale {scale:+.4f}")
    inputs = {"q": case.q, "k": case.k, "v": case.v, "attn_scale": pack[scale_t]}
    det.assert_golden(f"{prefix}-thd-device-scale{scale:+.4f}", inputs, got)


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
    # (engine, device ccs serving it, head dim, sequence length)
    ("sdpa_fwd_sm100_d128_multi_q", (100, 103), 64, 256),
    ("sdpa_fwd_sm100_d128_multi_q", (100, 103), 96, 256),
    ("sdpa_fwd_sm100_d128_multi_q", (100, 103), 128, 256),
    ("sdpa_fwd_sm100_d128_single_q", (100, 103), 128, 256),
    ("sdpa_fwd_sm100_d64_quadrant", (100, 103), 64, 32),  # at most 32 live Q rows
    ("sdpa_fwd_sm100_d256_lookahead", (100, 103), 256, 256),
    ("sdpa_fwd_sm100_d512_2x2", (100, 103), 512, 256),
    ("sdpa_fwd_sm107_d128_multi_q", (107,), 128, 256),
    ("sdpa_fwd_sm107_d512_2x2", (107,), 512, 256),
    ("sdpa_fwd_sm120_f16_general", (120,), 128, 256),
    ("sdpa_fwd_sm80_f16_k_prefetch", (80, 86, 89), 128, 256),
    ("sdpa_fwd_sm90_d64_one_wg", (90,), 64, 256),
    ("sdpa_fwd_sm90_d128_multi_q", (90,), 128, 256),
    ("sdpa_fwd_sm90_d128_multi_q", (90,), 256, 256),
    ("sdpa_fwd_sm90_f16_three_wg", (90,), 512, 256),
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


def _check_packed_layout(layout, engine, sms, d, s, runtime, b=2, h=4):
    if _SM not in sms:
        pytest.skip(f"{engine}: serves sm_{sms}; have sm_{_SM}")
    o, ref = _run_packed_layout(layout, engine, d, runtime, b, s, h)
    err = (o.float() - ref).abs().max().item()
    assert torch.isfinite(o).all() and err <= 0.02 * ref.abs().max().item() + 2e-3, f"{engine} {layout}: max error {err:.3e}"
    if runtime:
        static, _ = _run_packed_layout(layout, engine, d, False, b, s, h)
        assert torch.equal(o.view(torch.uint8), static.view(torch.uint8)), f"{engine} {layout}: the runtime scale differs from the static plan"


def _run_packed_layout(layout, engine, d, runtime, b, s, h):
    """O of one packed-layout graph (the (B, H, S, D) view) and its FP32 reference."""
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
    return views[3], ref


_PACKED_IDS = [f"{row[0]}-d{row[2]}" for row in PACKED_ROWS]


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
    _check_packed_layout(layout, *row, runtime, b=1, h=row[3])


@requires_dsl
@pytest.mark.L0
@pytest.mark.parametrize(
    "engine, d, behind_backend",
    [("sdpa_fwd_sm100_d128_multi_q", 128, True), ("sdpa_fwd_sm100_d256_lookahead", 256, True), ("sdpa_fwd_sm100_d512_2x2", 512, False)],
)
def test_cc103_runtime_scale_is_admitted_and_placed(engine, d, behind_backend):
    """On cc 10.3 every SM100 forward row admits a runtime scale; placement ranks the backend ahead of the D128 multi-Q and
    D256 lookahead rows for it. Decided from the graph facts with the device cc set to 10.3, so a part without cc 10.3
    checks it too."""
    import copy

    from cudnn.sdpa import graph_analyzer as ga
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS, mismatch
    from cudnn.sdpa.fwd.placement import TRAIL, place

    if _SM not in (100, 103, 107):
        pytest.skip("the runtime scale rows are SM100 / SM103 / SM107")
    g, *_ = _Thd(d, False).graph(None, None)
    g.validate()
    g.build_operation_graph()
    facts = copy.copy(ga.analyze(g))
    object.__setattr__(facts, "device_cc", (10, 3))
    spec = next(s for s in ENGINE_SPECS if s.name == engine)
    assert mismatch(spec.capabilities, facts) is None, f"{engine} on cc 10.3"
    if behind_backend:
        assert place(spec, facts) == TRAIL, f"{engine} on cc 10.3"


@requires_dsl
@pytest.mark.L0
@pytest.mark.parametrize(
    "engine, d, paged",
    [
        ("sdpa_fwd_sm100_d128_multi_q", 128, False),
        ("sdpa_fwd_sm100_d256_lookahead", 256, False),
        ("sdpa_fwd_sm100_d128_single_q", 128, True),
        ("sdpa_fwd_sm100_d128_single_q", 64, True),
    ],
)
@pytest.mark.parametrize("cc", [(10, 0), (10, 3)])
def test_device_scale_keeps_the_native_engine_off_and_leads(engine, d, paged, cc):
    """A device-resident attn_scale (sign unknown while planning) keeps the backend's native engine 10 off the graph
    (backend_guard, non-finite O at a value of zero or below), and the rows that read the value on the device lead the
    backend's remaining plans."""
    import copy

    from cudnn.sdpa import graph_analyzer as ga
    from cudnn.sdpa.fwd.backend_guard import backend_engine_guard
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS, mismatch
    from cudnn.sdpa.fwd.placement import LEAD, place

    if _SM not in (100, 103, 107):
        pytest.skip("the device-scale rows are SM100 / SM103")
    if paged:
        g = _PagedThd(*PAGED_CASES["decode"], d=d).graph()[0]
    else:
        g = _Thd(d, False).graph(None, None, device=True)[0]
    g.validate()
    g.build_operation_graph()
    facts = copy.copy(ga.analyze(g))
    object.__setattr__(facts, "device_cc", cc)
    spec = next(s for s in ENGINE_SPECS if s.name == engine)
    assert ga.device_scale(facts) and mismatch(spec.capabilities, facts) is None, f"{engine} d{d} on cc {cc}"
    assert "device-resident attn_scale" in backend_engine_guard(None, facts).get(10, ""), f"{engine} d{d} on cc {cc}"
    assert place(spec, facts) == LEAD, f"{engine} d{d} on cc {cc}"
