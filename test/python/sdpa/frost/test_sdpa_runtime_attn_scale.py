# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A runtime attn_scale on the FROST rows that serve it.

The graph declares attn_scale as a pass-by-value FP32 (1, 1, 1, 1) tensor, the form TransformerEngine binds, over THD
(packed ragged) Q/K/V/O with per-sequence lengths. One built plan runs with scales that change between executes,
including a negative scale and zero, the last zero with raw logits of +-2^100. Each output is checked against an FP32
reference, and each nonzero value also byte for byte against the plan of a graph that declares the same value statically.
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
    ("bwd", "sdpa_bwd_sm107_d256_f16_4x1", (107,), 256),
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


@requires_dsl
@pytest.mark.L0
@pytest.mark.parametrize("direction, engine, sms, d", CASES, ids=[c[1] for c in CASES])
def test_runtime_scale_changes_between_executes(direction, engine, sms, d):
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


@requires_dsl
@pytest.mark.L0
@pytest.mark.parametrize(
    "engine, d, admitted",
    [("sdpa_fwd_sm100_d128_multi_q", 128, False), ("sdpa_fwd_sm100_d256_lookahead", 256, False), ("sdpa_fwd_sm100_d512_2x2", 512, True)],
)
def test_cc103_runtime_scale_admission_follows_the_gate(engine, d, admitted):
    """On cc 10.3 the SM100 forward rows admit the runtime scale only where their cc 10.3 gate passed. Decided from the graph
    facts with the device cc set to 10.3, so a part without cc 10.3 checks it too."""
    import copy

    from cudnn.sdpa import graph_analyzer as ga
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS, mismatch

    if _SM not in (100, 103, 107):
        pytest.skip("the runtime scale rows are SM100 / SM103 / SM107")
    g, *_ = _Thd(d, False).graph(None, None)
    g.validate()
    g.build_operation_graph()
    facts = copy.copy(ga.analyze(g))
    object.__setattr__(facts, "device_cc", (10, 3))
    spec = next(s for s in ENGINE_SPECS if s.name == engine)
    reason = mismatch(spec.capabilities, facts)
    if admitted:
        assert reason is None, f"{engine} on cc 10.3: {reason!r}"
    else:
        assert "attn_scale" in (reason or ""), f"{engine} on cc 10.3: {reason!r}"
