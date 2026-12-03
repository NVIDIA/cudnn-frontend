# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Packed THD per-tensor FP8 backward on the SM100 D128 pair (``sdpa_bwd_sm100_d128_fp8_pair``).

Oracle: every sequence of a packed batch is bitwise the dense pair's result for that sequence alone (same inputs, scales
and LSE); the amax outputs are the maxima over the per-sequence dense runs; rows outside the sequences are never written.
"""

import math

import cudnn
import pytest
import torch

from frost_test_utils import requires_dsl, requires_pre_rubin_blackwell, select_engine

pytestmark = [pytest.mark.L0, requires_dsl, requires_pre_rubin_blackwell]

_ENGINE = "sdpa_bwd_sm100_d128_fp8_pair"
_D = 128
_FP8 = cudnn.data_type.FP8_E4M3
_E4M3 = torch.float8_e4m3fn
_SCALARS = (
    "descale_q",
    "descale_k",
    "descale_v",
    "descale_o",
    "descale_dO",
    "descale_s",
    "descale_dP",
    "scale_s",
    "scale_dQ",
    "scale_dK",
    "scale_dV",
    "scale_dP",
)
_AMAX = ("amax_dQ", "amax_dK", "amax_dV", "amax_dP")
_VALUES = dict(
    descale_q=1 / 64,
    descale_k=1 / 64,
    descale_v=1 / 64,
    descale_o=1 / 64,
    descale_dO=1 / 64,
    descale_s=1 / 256,
    descale_dP=1 / 32,
    scale_s=256.0,
    scale_dQ=16.0,
    scale_dK=16.0,
    scale_dV=16.0,
    scale_dP=32.0,
)
_NAN_BYTE = 0x7F  # NaN in e4m3fn; 0x7F7F is NaN in bf16 / fp16


def _bshd(h, s):
    return (s * h * _D, _D, h * _D, 1)


def _graph(b, hq, hkv, sq, skv, causal, grad, thd=None):
    """``sdpa_fp8_backward`` at D128 with all four amax outputs; ``thd = (t_q, t_kv)`` makes every port ragged (INT64 element
    offsets, token-major Stats) with the declared packed capacities."""
    g = cudnn.pygraph(io_data_type=_FP8, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    ts = dict(
        q=g.tensor(dim=(b, hq, sq, _D), stride=_bshd(hq, sq), data_type=_FP8, name="q"),
        k=g.tensor(dim=(b, hkv, skv, _D), stride=_bshd(hkv, skv), data_type=_FP8, name="k"),
        v=g.tensor(dim=(b, hkv, skv, _D), stride=_bshd(hkv, skv), data_type=_FP8, name="v"),
        o=g.tensor(dim=(b, hq, sq, _D), stride=_bshd(hq, sq), data_type=_FP8, name="o"),
        dO=g.tensor(dim=(b, hq, sq, _D), stride=_bshd(hq, sq), data_type=_FP8, name="dO"),
        stats=g.tensor(dim=(b, hq, sq, 1), stride=(sq * hq, 1, hq, 1) if thd else (hq * sq, sq, 1, 1), data_type=cudnn.data_type.FLOAT, name="stats"),
    )
    for name in _SCALARS:
        ts[name] = g.tensor(dim=(1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.FLOAT, name=name)
    kw = dict(use_causal_mask=causal, attn_scale=1.0 / math.sqrt(_D))
    if thd:
        for port in ("q", "k", "v", "o", "dO", "stats"):
            ts["ro_" + port] = g.tensor(dim=(b + 1,), stride=(1,), data_type=cudnn.data_type.INT64, name="ro_" + port)
            ts[port].set_ragged_offset(ts["ro_" + port])
        ts["seq_len_q"] = g.tensor(dim=(b, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT32, name="seq_len_q")
        ts["seq_len_kv"] = g.tensor(dim=(b, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT32, name="seq_len_kv")
        kw.update(use_padding_mask=True, seq_len_q=ts["seq_len_q"], seq_len_kv=ts["seq_len_kv"], max_total_seq_len_q=thd[0], max_total_seq_len_kv=thd[1])
    outs = g.sdpa_fp8_backward(name="fb", **{k: ts[k] for k in ("q", "k", "v", "o", "dO", "stats", *_SCALARS)}, **kw)
    ts.update(zip(("dQ", "dK", "dV") + _AMAX, outs))
    for name, h, s in (("dQ", hq, sq), ("dK", hkv, skv), ("dV", hkv, skv)):
        ts[name].set_output(True).set_dim((b, h, s, _D)).set_stride(_bshd(h, s)).set_data_type(grad)
    if thd:
        for name, port in (("dQ", "q"), ("dK", "k"), ("dV", "v")):
            ts[name].set_ragged_offset(ts["ro_" + port])
    for name in _AMAX:
        ts[name].set_output(True).set_dim((1, 1, 1, 1)).set_stride((1, 1, 1, 1)).set_data_type(cudnn.data_type.FLOAT)
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    select_engine(g, _ENGINE)
    g.check_support()
    g.build_plans()
    return g, ts


def _sc(value):
    return torch.full((1, 1, 1, 1), float(value), device="cuda", dtype=torch.float32)


def _codes(shape, gen):
    """Finite E4M3 payloads (|x| <= 4 * 64 well inside the format)."""
    return (torch.randn(shape, generator=gen) * 64).clamp(-240, 240).to(_E4M3).cuda()


def _lse(q8, k8, causal):
    """fp32 log-sum-exp of one sequence's scaled scores ([S, H, D] payloads, GQA by head repetition); -inf on rows without keys."""
    sq, hq, _ = q8.shape
    skv, hkv, _ = k8.shape
    if skv == 0:
        return torch.full((sq, hq), float("-inf"), device="cuda")
    q = q8.float() * _VALUES["descale_q"]
    k = (k8.float() * _VALUES["descale_k"]).repeat_interleave(hq // hkv, dim=1)
    s = torch.einsum("qhd,khd->hqk", q, k) / math.sqrt(_D)
    if causal:
        s = s.masked_fill(torch.ones(sq, skv, device="cuda", dtype=torch.bool).triu(1), float("-inf"))
    return torch.logsumexp(s, dim=-1).transpose(0, 1).contiguous()


def _poison(t):
    t.view(torch.uint8).fill_(_NAN_BYTE)


class _Case:
    def __init__(self, lens_q, lens_kv, hq, hkv, causal, grad, gap, seed=0):
        self.lens_q, self.lens_kv, self.hq, self.hkv, self.causal, self.grad, self.gap = lens_q, lens_kv, hq, hkv, causal, grad, gap
        b = len(lens_q)
        gen = torch.Generator().manual_seed(seed)
        # Ragged origins with ``gap`` poisoned tokens before every sequence (0 = packed: the origins are the length prefix).
        self.off_q = [sum(lens_q[:i]) + gap * (i + 1) for i in range(b + 1)]
        self.off_kv = [sum(lens_kv[:i]) + gap * (i + 1) for i in range(b + 1)]
        self.t_q, self.t_kv = self.off_q[-1], self.off_kv[-1]
        self.q, self.o, self.do = (_codes((self.t_q, hq, _D), gen) for _ in range(3))
        self.k, self.v = (_codes((self.t_kv, hkv, _D), gen) for _ in range(2))
        self.stats = torch.full((self.t_q, hq), float("nan"), device="cuda")
        self.live_q = torch.zeros(self.t_q, dtype=torch.bool, device="cuda")
        self.live_kv = torch.zeros(self.t_kv, dtype=torch.bool, device="cuda")
        for i in range(b):
            sq, skv = slice(self.off_q[i], self.off_q[i] + lens_q[i]), slice(self.off_kv[i], self.off_kv[i] + lens_kv[i])
            self.live_q[sq] = True
            self.live_kv[skv] = True
            if lens_q[i]:
                self.stats[sq] = _lse(self.q[sq], self.k[skv], causal)
        for t, live in ((self.q, self.live_q), (self.o, self.live_q), (self.do, self.live_q), (self.k, self.live_kv), (self.v, self.live_kv)):
            t.view(torch.uint8)[~live] = _NAN_BYTE  # a stray read of a gap / tail row turns an output NaN

    def run_thd(self, runs=1):
        b, hq, hkv = len(self.lens_q), self.hq, self.hkv
        g, ts = _graph(b, hq, hkv, max(self.lens_q), max(self.lens_kv), self.causal, self.grad_cudnn, thd=(self.t_q, self.t_kv))
        offs_q = torch.tensor(self.off_q, dtype=torch.int64, device="cuda")
        offs_kv = torch.tensor(self.off_kv, dtype=torch.int64, device="cuda")
        outs = dict(
            dQ=torch.empty((self.t_q, hq, _D), device="cuda", dtype=self.grad),
            dK=torch.empty((self.t_kv, hkv, _D), device="cuda", dtype=self.grad),
            dV=torch.empty((self.t_kv, hkv, _D), device="cuda", dtype=self.grad),
        )
        amax = {n: torch.empty((1, 1, 1, 1), device="cuda") for n in _AMAX}
        pack = {ts["q"]: self.q, ts["k"]: self.k, ts["v"]: self.v, ts["o"]: self.o, ts["dO"]: self.do, ts["stats"]: self.stats}
        pack.update({ts[n]: _sc(_VALUES[n]) for n in _SCALARS})
        pack.update({ts[n]: outs[n] for n in outs})
        pack.update({ts[n]: amax[n] for n in _AMAX})
        pack[ts["seq_len_q"]] = torch.tensor(self.lens_q, dtype=torch.int32, device="cuda")
        pack[ts["seq_len_kv"]] = torch.tensor(self.lens_kv, dtype=torch.int32, device="cuda")
        for port, offs, h in (("q", offs_q, hq), ("o", offs_q, hq), ("dO", offs_q, hq), ("k", offs_kv, hkv), ("v", offs_kv, hkv)):
            pack[ts["ro_" + port]] = (offs * h * _D).contiguous()
        pack[ts["ro_stats"]] = (offs_q * hq).contiguous()
        ws = torch.empty(max(g.get_workspace_size(), 1), device="cuda", dtype=torch.uint8)
        results = []
        for _ in range(runs):
            for t in outs.values():
                _poison(t)
            for t in amax.values():
                t.fill_(float("nan"))
            ws.fill_(0xFF)
            g.execute(pack, ws)
            torch.cuda.synchronize()
            results.append(({n: t.clone() for n, t in outs.items()}, {n: t.item() for n, t in amax.items()}))
        return results

    @property
    def grad_cudnn(self):
        from cudnn.datatypes import torch_to_cudnn_data_type

        return torch_to_cudnn_data_type(self.grad)

    def run_dense(self, i):
        """The dense pair on sequence ``i`` alone."""
        hq, hkv = self.hq, self.hkv
        lq, lk = self.lens_q[i], self.lens_kv[i]
        sq, skv = slice(self.off_q[i], self.off_q[i] + lq), slice(self.off_kv[i], self.off_kv[i] + lk)

        def bhsd(x):
            return x.contiguous().unsqueeze(0).permute(0, 2, 1, 3)

        outs = dict(
            dQ=torch.empty((1, lq, hq, _D), device="cuda", dtype=self.grad),
            dK=torch.empty((1, lk, hkv, _D), device="cuda", dtype=self.grad),
            dV=torch.empty((1, lk, hkv, _D), device="cuda", dtype=self.grad),
        )
        amax = {n: torch.full((1, 1, 1, 1), float("nan"), device="cuda") for n in _AMAX}
        inputs = {p: bhsd(getattr(self, a)[s]) for p, a, s in (("q", "q", sq), ("k", "k", skv), ("v", "v", skv), ("o", "o", sq), ("dO", "do", sq))}
        inputs["stats"] = self.stats[sq].transpose(0, 1).contiguous().view(1, hq, lq, 1)
        grads = {n: outs[n].permute(0, 2, 1, 3) for n in outs}
        for t in outs.values():
            _poison(t)
        if lq == lk == 1:
            # The graph validator refuses S_q = S_kv = 1; the dense pair's own adapter runs it.
            from cudnn.sdpa.bwd.api_dsl_sm100_d128_fp8 import SdpaBwdDslSm100D128Fp8

            api = SdpaBwdDslSm100D128Fp8(
                *(inputs[p] for p in ("q", "k", "v", "o", "dO", "stats")),
                *(grads[n] for n in ("dQ", "dK", "dV")),
                is_causal=self.causal,
                scale_softmax=1.0 / math.sqrt(_D),
                amax_requested=_AMAX,
            )
            api.check_support()
            api.compile()
            ws = torch.empty(max(api.scratch_workspace_bytes(), 1), device="cuda", dtype=torch.uint8)
            scalars = {n: _sc(_VALUES[n]).view(1) for n in _SCALARS}
            api.execute(
                *(inputs[p] for p in ("q", "k", "v", "o", "dO", "stats")),
                *(grads[n] for n in ("dQ", "dK", "dV")),
                workspace=ws,
                **scalars,
                **{n: amax[n].view(1) for n in _AMAX},
            )
        else:
            g, ts = _graph(1, hq, hkv, lq, lk, self.causal, self.grad_cudnn)
            pack = {ts[p]: x for p, x in inputs.items()}
            pack.update({ts[n]: _sc(_VALUES[n]) for n in _SCALARS})
            pack.update({ts[n]: grads[n] for n in grads})
            pack.update({ts[n]: amax[n] for n in _AMAX})
            ws = torch.empty(max(g.get_workspace_size(), 1), device="cuda", dtype=torch.uint8)
            g.execute(pack, ws)
        torch.cuda.synchronize()
        return {n: t[0] for n, t in outs.items()}, {n: t.item() for n, t in amax.items()}

    def check(self, runs=1):
        results = self.run_thd(runs)
        outs, amax = results[0]
        for later in results[1:]:
            for n in outs:
                assert torch.equal(outs[n].view(torch.uint8), later[0][n].view(torch.uint8)), f"{n}: replay is not bitwise"
            assert amax == later[1], "amax: replay is not bitwise"
        want_amax = {n: 0.0 for n in _AMAX}
        for i, (lq, lk) in enumerate(zip(self.lens_q, self.lens_kv)):
            sq, skv = slice(self.off_q[i], self.off_q[i] + lq), slice(self.off_kv[i], self.off_kv[i] + lk)
            if lq == 0 or lk == 0:
                # No dense twin: a sequence without queries has zero dK / dV, one without keys a zero dQ.
                if lk:
                    for n in ("dK", "dV"):
                        assert not outs[n][skv].float().any(), f"seq {i}: {n} of a sequence without queries must be zero"
                if lq:
                    assert not outs["dQ"][sq].float().any(), f"seq {i}: dQ of a sequence without keys must be zero"
                continue
            ref, ref_amax = self.run_dense(i)
            for n, s in (("dQ", sq), ("dK", skv), ("dV", skv)):
                got = outs[n][s]
                assert torch.isfinite(ref[n].float()).all(), f"seq {i}: dense {n} is not finite"
                assert torch.equal(got.view(torch.uint8), ref[n].view(torch.uint8)), (
                    f"seq {i} (S_q {lq}, S_kv {lk}): THD {n} differs from the dense pair in "
                    f"{int((got.view(torch.uint8) != ref[n].view(torch.uint8)).any(-1).sum())} rows"
                )
            for n in _AMAX:
                want_amax[n] = max(want_amax[n], ref_amax[n])
        for n in _AMAX:
            assert math.isfinite(amax[n]) and amax[n] > 0, f"{n}: THD amax {amax[n]!r} is not a positive maximum"
            assert amax[n] == want_amax[n], f"{n}: THD {amax[n]!r} vs max over the dense sequences {want_amax[n]!r}"
        for n, live in (("dQ", self.live_q), ("dK", self.live_kv), ("dV", self.live_kv)):
            assert (outs[n].view(torch.uint8)[~live] == _NAN_BYTE).all(), f"{n}: a row outside every sequence was written"
        return results


_LENS = [128, 1, 300, 0, 517, 1024]


@pytest.mark.parametrize("causal", [True, False], ids=["causal", "dense"])
@pytest.mark.parametrize("hq,hkv", [(8, 2), (4, 4)], ids=["gqa8_2", "mha4"])
def test_thd_matches_dense_per_sequence(hq, hkv, causal):
    _Case(_LENS, _LENS, hq, hkv, causal, torch.bfloat16, gap=0).check()


@pytest.mark.parametrize("hq,hkv", [(8, 2), (4, 4)], ids=["gqa8_2", "mha4"])
def test_thd_padded_origins_and_replay(hq, hkv):
    """Bound ragged offsets with gaps between sequences (not the length prefix): same per-sequence bytes, gaps untouched, and a
    second execute is bitwise the first."""
    _Case(_LENS, _LENS, hq, hkv, True, torch.bfloat16, gap=37).check(runs=2)


def test_thd_e4m3_gradients():
    _Case(_LENS, _LENS, 8, 2, True, _E4M3, gap=5).check()


def test_thd_ragged_q_and_kv_lengths():
    """Cross lengths, including a sequence without keys and one without queries."""
    _Case([200, 64, 0, 129, 333], [150, 0, 77, 129, 700], 8, 2, True, torch.bfloat16, gap=3).check()
