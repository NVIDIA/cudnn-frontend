# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``sdpa_mxfp8_backward(delta_mode="matched")`` on ``sdpa_bwd_sm100_d128_mxfp8``: delta = sum_j P dP / sum_j P from the
backward's own quantized operands (Delta-Matching, arXiv 2609.37852), formed by pass 0 of the chain.

The delta the chain writes to its workspace (rows ``(b * h_q + h) * S_ALLOC + s`` of the first fp32 array) is checked
against an fp32 recompute from the dequantized operands, through the property it exists for: ``sum_j P (dP - delta)``
vanishes at fp32 round-off while the default (``rowsum(dO * O)``) delta leaves the larger residual the stale delta
causes.  Gradients are checked against the fp32 reference, repeats byte-for-byte, and the declines / unlocks of the op
attribute are asserted through the plan list.
"""

from __future__ import annotations

import math

import pytest
import torch

import cudnn

from test_sdpa_bwd_mxfp8_sm100_d128 import (
    _D,
    _ENGINE,
    _bits,
    _build_graph,
    _execute,
    _inputs,
    _plan_index,
    _plan_names,
    requires_dsl,
    requires_sm100_family,
)

pytestmark = [requires_sm100_family, requires_dsl]


@pytest.fixture(autouse=True)
def _opt_in(monkeypatch):
    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")


def _dequant(x, sf):
    return x.float() * sf.view(x.shape)


def _run(b=1, hq=8, hkv=2, s=512, causal=True, delta_mode="matched", seed=0):
    inp = _inputs(b, hq, hkv, s, seed=seed, causal=causal)
    kw = dict(use_causal_mask=True) if causal else {}
    if delta_mode is not None:
        kw["delta_mode"] = delta_mode
    g, t, outs = _build_graph(b, hq, hkv, s, scale=inp["scale"], **kw)
    g.create_execution_plans([cudnn.heur_mode.A])
    idx = _plan_index(g)
    assert idx is not None, f"{_ENGINE} not offered; plans = {_plan_names(g)}"
    g.select_plan(idx)
    g.check_support()
    g.build_plans()
    got, _, pack, ws = _execute(g, t, outs, inp, b, hq, hkv, s)
    return inp, got, ws, (g, pack)


def _workspace_delta(ws, b, hq, s):
    """delta rows of the chain's workspace: the first fp32 array, S rounded up to 256 per head."""
    s_alloc = -(-s // 256) * 256
    return ws[: b * hq * s_alloc * 4].view(torch.float32).view(b, hq, s_alloc)[:, :, :s]


def _recompute(inp, b, hq, hkv, s, causal):
    """fp32 P, dP of the dequantized operands (S from the forward's LSE, as the kernels do) and the matched delta."""
    Q, K, V, DO = inp["Q"], inp["K"], inp["V"], inp["DO"]
    grp = hq // hkv
    qd = _dequant(Q["row"], Q["sf_row_ref"]).view(b, hq, s, _D)
    kd = _dequant(K["row"], K["sf_row_ref"]).view(b, hkv, s, _D).repeat_interleave(grp, dim=1)
    vd = _dequant(V["row"], V["sf_row_ref"]).view(b, hkv, s, _D).repeat_interleave(grp, dim=1)
    dod = _dequant(DO["row"], DO["sf_row_ref"]).view(b, hq, s, _D)
    score = torch.matmul(qd, kd.transpose(-1, -2)) * inp["scale"]
    if causal:
        score = score.masked_fill(torch.ones(s, s, dtype=torch.bool, device=score.device).triu(1), float("-inf"))
    p = torch.exp(score - inp["stats"].view(b, hq, s, 1))
    dp = torch.matmul(dod, vd.transpose(-1, -2))
    return p, dp, (p * dp).sum(-1) / p.sum(-1)


def _residual(p, dp, delta):
    """|sum_j P (dP - delta)| / sum_j P |dP| per row: the row sum of dS relative to its terms."""
    return ((p * (dp - delta.unsqueeze(-1))).sum(-1).abs() / (p * dp).abs().sum(-1)).max().item()


@pytest.mark.L0
@pytest.mark.parametrize(
    "hq,hkv,s,causal", [(8, 2, 512, True), (4, 4, 640, True), (8, 2, 1000, True), (4, 2, 512, False)], ids=["gqa", "mha-b", "tail", "dense"]
)
def test_matched_delta_is_the_row_correction(hq, hkv, s, causal):
    """The delta pass 0 stores matches the fp32 recompute and zeroes sum_j dS where the default delta does not."""
    b = 2 if s == 640 else 1
    inp, got, ws, _ = _run(b, hq, hkv, s, causal)
    p, dp, ref = _recompute(inp, b, hq, hkv, s, causal)
    delta = _workspace_delta(ws, b, hq, s)
    scale = dp.abs().max().item()
    assert (delta - ref).abs().max().item() <= 1e-4 * scale, ((delta - ref).abs().max().item(), scale)
    matched = _residual(p, dp, delta)
    stale = _residual(p, dp, (inp["o"].float() * inp["dO"].float()).sum(-1))
    assert matched <= 2e-5, matched
    assert matched * 8 < stale, (matched, stale)


@pytest.mark.L0
def test_matched_gradients_against_fp32():
    """dQ / dK / dV of the matched backward stay at the FP8 floor against exact attention (A/B with the default delta)."""
    b, hq, hkv, s = 1, 8, 2, 512
    inp, got_m, _, _ = _run(b, hq, hkv, s, True, "matched")
    _, got_s, _, _ = _run(b, hq, hkv, s, True, None)
    q, k, v = (x.clone().requires_grad_(True) for x in inp["raw"][:3])
    grp = hq // hkv
    out = torch.nn.functional.scaled_dot_product_attention(q, k.repeat_interleave(grp, 1), v.repeat_interleave(grp, 1), is_causal=True, scale=inp["scale"])
    out.backward(inp["raw"][3])
    refs = (q.grad, k.grad, v.grad)
    for name, m, st, r in zip(("dQ", "dK", "dV"), got_m, got_s, refs):
        err_m = ((m.float() - r).norm() / r.norm()).item()
        err_s = ((st.float() - r).norm() / r.norm()).item()
        assert err_m < 0.12, (name, err_m)
        assert err_m < err_s * 1.5 + 0.01, (name, "matched", err_m, "stale", err_s)


@pytest.mark.L0
def test_matched_is_deterministic():
    """Raw-byte equality of two runs into poisoned outputs, and the matched gradients differ from the default's."""
    inp, first, ws1, (g, pack) = _run(b=1, hq=8, hkv=2, s=640, causal=True)
    for out in first:
        out.copy_(torch.full_like(out, float("nan")))
    wsb = torch.full_like(ws1, 0x7F)
    g.execute(pack, wsb)
    torch.cuda.synchronize()
    inp2, second, _, _ = _run(b=1, hq=8, hkv=2, s=640, causal=True)
    for a, c in zip(first, second):
        assert torch.equal(_bits(a), _bits(c))
    _, default, _, _ = _run(b=1, hq=8, hkv=2, s=640, causal=True, delta_mode=None)
    assert any(not torch.equal(_bits(a), _bits(c)) for a, c in zip(first, default))


@pytest.mark.L0
def test_default_delta_unchanged_by_the_attribute():
    """An explicit delta_mode='stale' is the default kernels' bytes."""
    _, a, _, _ = _run(hq=8, hkv=2, s=512, causal=True, delta_mode=None)
    _, c, _, _ = _run(hq=8, hkv=2, s=512, causal=True, delta_mode="stale")
    for x, y in zip(a, c):
        assert torch.equal(_bits(x), _bits(y))


@pytest.mark.L0
def test_matched_graph_is_served_by_the_chain_only(monkeypatch):
    """The attribute is python-only: the backend and the other MXFP8 rows decline it, and it unlocks the opt-in chain."""
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    g, _, _ = _build_graph(1, 8, 2, 512, scale=1.0 / math.sqrt(_D), use_causal_mask=True, delta_mode="matched")
    g.create_execution_plans([cudnn.heur_mode.A])
    names = _plan_names(g)
    assert names and all(n == _ENGINE or n.startswith(_ENGINE + "[") for n in names), names


@pytest.mark.L0
def test_matched_rejects_unknown_mode():
    with pytest.raises(Exception, match="delta_mode"):
        g, _, _ = _build_graph(1, 8, 2, 512, scale=1.0 / math.sqrt(_D), use_causal_mask=True, delta_mode="exact")
        g.create_execution_plans([cudnn.heur_mode.A])
