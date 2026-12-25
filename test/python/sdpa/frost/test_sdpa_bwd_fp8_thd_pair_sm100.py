# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Packed THD per-tensor FP8 backward on the SM100 FP8 pair (``sdpa_bwd_sm100_d128_fp8_pair``).

Oracle: every sequence of a packed batch is bitwise the dense pair's result for that sequence alone (same inputs, scales
and LSE; the dense pair runs through its own prepared host, the artifact its graph route runs); the amax outputs are the
maxima over the per-sequence dense runs; rows outside the sequences are never written.  The D64 / windowed pair, which no
dense graph routes to on this branch, is also compared numerically with the dense accumulation engine.
"""

import math

import cudnn
import pytest
import torch

from frost_test_utils import _SM, requires_dsl, select_engine

pytestmark = [pytest.mark.L0, requires_dsl, pytest.mark.skipif(_SM is None or not (100 <= _SM <= 107), reason="SM100-line FP8 pair")]

ENGINE = "sdpa_bwd_sm100_d128_fp8_pair"
FP8 = cudnn.data_type.FP8_E4M3
E4M3 = torch.float8_e4m3fn
SCALARS = (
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
AMAX = ("amax_dQ", "amax_dK", "amax_dV", "amax_dP")
VALUES = dict(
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
NAN_BYTE = 0x7F  # NaN in e4m3fn; 0x7F7F is NaN in bf16 / fp16
LENS = [128, 1, 300, 0, 517, 1024]
requires_sm100_103 = pytest.mark.skipif(_SM not in (100, 103), reason="the D64 / windowed THD pair is served on cc 10.0 / 10.3")


def _bshd(h, s, d):
    return (s * h * d, d, h * d, 1)


def build_graph(b, hq, hkv, sq, skv, d, causal, grad, left=None, thd=None, engine=ENGINE, offsets=("int64", 1), deterministic=False):
    """``sdpa_fp8_backward`` with all four amax outputs, pinned to ``engine``; ``thd = (t_q, t_kv)`` makes every port ragged
    (``offsets`` = (dtype, multiplier) of the Q/K/V/O/dO/dQ/dK/dV offsets; token-major ragged Stats with INT64 element offsets)
    with the declared packed capacities."""
    g = cudnn.pygraph(io_data_type=FP8, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    ts = dict(
        q=g.tensor(dim=(b, hq, sq, d), stride=_bshd(hq, sq, d), data_type=FP8, name="q"),
        k=g.tensor(dim=(b, hkv, skv, d), stride=_bshd(hkv, skv, d), data_type=FP8, name="k"),
        v=g.tensor(dim=(b, hkv, skv, d), stride=_bshd(hkv, skv, d), data_type=FP8, name="v"),
        o=g.tensor(dim=(b, hq, sq, d), stride=_bshd(hq, sq, d), data_type=FP8, name="o"),
        dO=g.tensor(dim=(b, hq, sq, d), stride=_bshd(hq, sq, d), data_type=FP8, name="dO"),
        stats=g.tensor(dim=(b, hq, sq, 1), stride=(sq * hq, 1, hq, 1) if thd else (hq * sq, sq, 1, 1), data_type=cudnn.data_type.FLOAT, name="stats"),
    )
    for name in SCALARS:
        ts[name] = g.tensor(dim=(1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.FLOAT, name=name)
    kw = dict(use_causal_mask=causal, attn_scale=1.0 / math.sqrt(d))
    if deterministic:
        kw["use_deterministic_algorithm"] = True
    if left is not None:
        kw["left_bound"] = left
    if thd:
        for port in ("q", "k", "v", "o", "dO", "stats"):
            dtype = cudnn.data_type.INT32 if offsets[0] == "int32" and port != "stats" else cudnn.data_type.INT64
            ts["ro_" + port] = g.tensor(dim=(b + 1,), stride=(1,), data_type=dtype, name="ro_" + port)
            ts[port].set_ragged_offset(ts["ro_" + port])
            if port != "stats" and offsets[1] != 1:
                ts[port].set_ragged_offset_multiplier(offsets[1])
        ts["seq_len_q"] = g.tensor(dim=(b, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT32, name="seq_len_q")
        ts["seq_len_kv"] = g.tensor(dim=(b, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT32, name="seq_len_kv")
        kw.update(use_padding_mask=True, seq_len_q=ts["seq_len_q"], seq_len_kv=ts["seq_len_kv"], max_total_seq_len_q=thd[0], max_total_seq_len_kv=thd[1])
    outs = g.sdpa_fp8_backward(name="fb", **{k: ts[k] for k in ("q", "k", "v", "o", "dO", "stats", *SCALARS)}, **kw)
    ts.update(zip(("dQ", "dK", "dV") + AMAX, outs))
    for name, h, s in (("dQ", hq, sq), ("dK", hkv, skv), ("dV", hkv, skv)):
        ts[name].set_output(True).set_dim((b, h, s, d)).set_stride(_bshd(h, s, d)).set_data_type(grad)
    if thd:
        for name, port in (("dQ", "q"), ("dK", "k"), ("dV", "v")):
            ts[name].set_ragged_offset(ts["ro_" + port])
            if offsets[1] != 1:
                ts[name].set_ragged_offset_multiplier(offsets[1])
    for name in AMAX:
        ts[name].set_output(True).set_dim((1, 1, 1, 1)).set_stride((1, 1, 1, 1)).set_data_type(cudnn.data_type.FLOAT)
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    select_engine(g, engine)
    g.check_support()
    g.build_plans()
    return g, ts


def scalar(value):
    return torch.full((1, 1, 1, 1), float(value), device="cuda", dtype=torch.float32)


def codes(shape, gen):
    """Finite E4M3 payloads."""
    return (torch.randn(shape, generator=gen) * 64).clamp(-240, 240).to(E4M3).cuda()


def lse(q8, k8, causal, left=None):
    """fp32 log-sum-exp of one sequence's scaled scores ([S, H, D] payloads, GQA by head repetition); -inf on rows without keys."""
    sq, hq, d = q8.shape
    skv, hkv, _ = k8.shape
    if skv == 0:
        return torch.full((sq, hq), float("-inf"), device="cuda")
    q = q8.float() * VALUES["descale_q"]
    k = (k8.float() * VALUES["descale_k"]).repeat_interleave(hq // hkv, dim=1)
    s = torch.einsum("qhd,khd->hqk", q, k) / math.sqrt(d)
    i = torch.arange(sq, device="cuda")[:, None]
    j = torch.arange(skv, device="cuda")[None, :]
    masked = torch.zeros(sq, skv, dtype=torch.bool, device="cuda")
    if causal:
        masked |= j > i
    if left is not None:
        masked |= j <= i - left  # graph left_bound L: the L keys up to the diagonal
    return torch.logsumexp(s.masked_fill(masked, float("-inf")), dim=-1).transpose(0, 1).contiguous()


def poison(t):
    t.view(torch.uint8).fill_(NAN_BYTE)


def dense_pair(inputs, d, causal, left, grad, ratio):
    """The dense pair on one sequence through its prepared host: ``inputs`` are ``[S, H, D]`` payloads and ``[S, H]`` Stats."""
    import cutlass

    from cudnn.frost.compiled_cache import positional_entry
    from cudnn.sdpa.bwd.kernels.sm100.prepared_d192_fp8_host import FP8_SCALARS, compile_host, workspace_layout

    q, k, v, o, do, stats = (inputs[n] for n in ("q", "k", "v", "o", "dO", "stats"))
    sq, hq, _ = q.shape
    skv, hkv, _ = k.shape

    def geo(s, h):
        return ((1, s, h, d), (s * h * d, h * d, d, 1))

    geometry = (geo(sq, hq), geo(skv, hkv), geo(skv, hkv), geo(sq, hq), geo(sq, hq), ((1, hq, sq), (hq * sq, sq, 1)), geo(sq, hq), geo(skv, hkv), geo(skv, hkv))
    regions, total = workspace_layout(1, hq, sq)
    major, minor = torch.cuda.get_device_capability()
    dsl_grad = {torch.bfloat16: cutlass.BFloat16, torch.float16: cutlass.Float16, E4M3: cutlass.Float8E4M3FN}[grad]
    window = 0 if left is None else left  # the graph's left_bound is the window width (window_size_left = left_bound - 1)
    fn = positional_entry(compile_host(geometry, regions, dsl_grad, causal, major * 10 + minor, (True,) * 4, d, d, ratio, window))
    outs = dict(dQ=torch.empty((sq, hq, d), device="cuda", dtype=grad), dK=torch.empty((skv, hkv, d), device="cuda", dtype=grad))
    outs["dV"] = torch.empty_like(outs["dK"])
    for t in outs.values():
        poison(t)
    amax = {n: torch.full((1,), float("nan"), device="cuda") for n in AMAX}
    scal = {n: torch.full((1,), VALUES[n], device="cuda") for n in FP8_SCALARS}
    ws = torch.empty(total, device="cuda", dtype=torch.uint8)
    tensors = (q.contiguous(), k.contiguous(), v.contiguous(), o.contiguous(), do.contiguous(), stats.transpose(0, 1).contiguous())
    tensors += (outs["dQ"], outs["dK"], outs["dV"])
    frame = [t.data_ptr() for t in tensors] + [scal[n].data_ptr() for n in FP8_SCALARS] + [amax[n].data_ptr() for n in AMAX]
    fn(*frame, ws.data_ptr(), 1.0 / math.sqrt(d), torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return outs, {n: t.item() for n, t in amax.items()}


class Packed:
    """A packed batch: per-sequence payloads at ragged origins with ``gap`` NaN-poisoned tokens before every sequence."""

    def __init__(self, lens_q, lens_kv, hq, hkv, d, causal, grad, gap=0, left=None, seed=0, sequences=None, offsets=("int64", 1), deterministic=False):
        self.deterministic = deterministic
        self.lens_q, self.lens_kv, self.hq, self.hkv, self.d, self.causal, self.grad, self.gap, self.left = lens_q, lens_kv, hq, hkv, d, causal, grad, gap, left
        self.offsets = offsets
        b = len(lens_q)
        gen = torch.Generator().manual_seed(seed)
        self.off_q = [sum(lens_q[:i]) + gap * (i + 1) for i in range(b + 1)]
        self.off_kv = [sum(lens_kv[:i]) + gap * (i + 1) for i in range(b + 1)]
        self.t_q, self.t_kv = self.off_q[-1], self.off_kv[-1]
        self.data = dict(q=codes((self.t_q, hq, d), gen), o=codes((self.t_q, hq, d), gen), dO=codes((self.t_q, hq, d), gen))
        self.data.update(k=codes((self.t_kv, hkv, d), gen), v=codes((self.t_kv, hkv, d), gen))
        self.data["stats"] = torch.full((self.t_q, hq), float("nan"), device="cuda")
        self.live_q = torch.zeros(self.t_q, dtype=torch.bool, device="cuda")
        self.live_kv = torch.zeros(self.t_kv, dtype=torch.bool, device="cuda")
        for i in range(b):
            sq, skv = self.rows(i)
            self.live_q[sq] = True
            self.live_kv[skv] = True
            if sequences is not None:  # given per-sequence payloads (batch-invariance suites): place them, keep their bytes
                for name, value in sequences[i].items():
                    self.data[name][skv if name in ("k", "v") else sq] = value
            elif lens_q[i]:
                self.data["stats"][sq] = lse(self.data["q"][sq], self.data["k"][skv], causal, left)
        for name in ("q", "o", "dO", "k", "v"):
            live = self.live_kv if name in ("k", "v") else self.live_q
            self.data[name].view(torch.uint8)[~live] = NAN_BYTE  # a stray read of a gap / tail row turns an output NaN

    def rows(self, i):
        return slice(self.off_q[i], self.off_q[i] + self.lens_q[i]), slice(self.off_kv[i], self.off_kv[i] + self.lens_kv[i])

    def sequence(self, i):
        sq, skv = self.rows(i)
        return {n: t[skv if n in ("k", "v") else sq] for n, t in self.data.items()}

    @property
    def grad_cudnn(self):
        from cudnn.datatypes import torch_to_cudnn_data_type

        return torch_to_cudnn_data_type(self.grad)

    def graph(self, capacity=None, envelope=None):
        """The pinned THD graph; ``envelope`` overrides the declared S_max (the lengths stay runtime data below it)."""
        t = capacity or (self.t_q, self.t_kv)
        sq, skv = (envelope, envelope) if envelope else (max(self.lens_q), max(self.lens_kv))
        return build_graph(
            len(self.lens_q),
            self.hq,
            self.hkv,
            sq,
            skv,
            self.d,
            self.causal,
            self.grad_cudnn,
            self.left,
            thd=t,
            offsets=self.offsets,
            deterministic=self.deterministic,
        )

    def bind(self, ts, outs, amax):
        """The variant pack over this batch's buffers."""
        pack = {ts[n]: self.data[n] for n in ("q", "k", "v", "o", "dO", "stats")}
        pack.update({ts[n]: scalar(VALUES[n]) for n in SCALARS})
        pack.update({ts[n]: outs[n] for n in outs})
        pack.update({ts[n]: amax[n] for n in AMAX})
        pack[ts["seq_len_q"]] = torch.tensor(self.lens_q, dtype=torch.int32, device="cuda")
        pack[ts["seq_len_kv"]] = torch.tensor(self.lens_kv, dtype=torch.int32, device="cuda")
        offs_q = torch.tensor(self.off_q, dtype=torch.int64, device="cuda")
        offs_kv = torch.tensor(self.off_kv, dtype=torch.int64, device="cuda")
        dtype, multiplier = torch.int32 if self.offsets[0] == "int32" else torch.int64, self.offsets[1]
        for port, offs, h in (("q", offs_q, self.hq), ("o", offs_q, self.hq), ("dO", offs_q, self.hq), ("k", offs_kv, self.hkv), ("v", offs_kv, self.hkv)):
            pack[ts["ro_" + port]] = (offs * h * self.d // multiplier).to(dtype).contiguous()
        pack[ts["ro_stats"]] = (offs_q * self.hq).contiguous()
        return pack

    def outputs(self):
        outs = dict(
            dQ=torch.empty((self.t_q, self.hq, self.d), device="cuda", dtype=self.grad),
            dK=torch.empty((self.t_kv, self.hkv, self.d), device="cuda", dtype=self.grad),
            dV=torch.empty((self.t_kv, self.hkv, self.d), device="cuda", dtype=self.grad),
        )
        for t in outs.values():
            poison(t)
        return outs, {n: torch.full((1, 1, 1, 1), float("nan"), device="cuda") for n in AMAX}

    def run(self, runs=1, graph=None):
        g, ts = graph or self.graph()
        ws = torch.empty(max(g.get_workspace_size(), 1), device="cuda", dtype=torch.uint8)
        results = []
        for _ in range(runs):
            outs, amax = self.outputs()
            ws.fill_(0xFF)
            g.execute(self.bind(ts, outs, amax), ws)
            torch.cuda.synchronize()
            results.append((outs, {n: t.item() for n, t in amax.items()}))
        return results

    def check(self, runs=1):
        results = self.run(runs)
        outs, amax = results[0]
        for later in results[1:]:
            for n in outs:
                assert torch.equal(outs[n].view(torch.uint8), later[0][n].view(torch.uint8)), f"{n}: replay is not bitwise"
            assert amax == later[1], "amax: replay is not bitwise"
        want_amax = {n: 0.0 for n in AMAX}
        for i, (lq, lk) in enumerate(zip(self.lens_q, self.lens_kv)):
            sq, skv = self.rows(i)
            if lq == 0 or lk == 0:
                # No dense twin: a sequence without queries has zero dK / dV, one without keys a zero dQ.
                if lk:
                    for n in ("dK", "dV"):
                        assert not outs[n][skv].float().any(), f"seq {i}: {n} of a sequence without queries must be zero"
                if lq:
                    assert not outs["dQ"][sq].float().any(), f"seq {i}: dQ of a sequence without keys must be zero"
                continue
            ref, ref_amax = dense_pair(self.sequence(i), self.d, self.causal, self.left, self.grad, self.hq // self.hkv)
            for n, s in (("dQ", sq), ("dK", skv), ("dV", skv)):
                got = outs[n][s]
                assert torch.isfinite(ref[n].float()).all(), f"seq {i}: dense {n} is not finite"
                assert torch.equal(got.view(torch.uint8), ref[n].view(torch.uint8)), (
                    f"seq {i} (S_q {lq}, S_kv {lk}): THD {n} differs from the dense pair in "
                    f"{int((got.view(torch.uint8) != ref[n].view(torch.uint8)).any(-1).sum())} rows"
                )
            for n in AMAX:
                want_amax[n] = max(want_amax[n], ref_amax[n])
        for n in AMAX:
            assert math.isfinite(amax[n]) and amax[n] > 0, f"{n}: THD amax {amax[n]!r} is not a positive maximum"
            assert amax[n] == want_amax[n], f"{n}: THD {amax[n]!r} vs max over the dense sequences {want_amax[n]!r}"
        for n, live in (("dQ", self.live_q), ("dK", self.live_kv), ("dV", self.live_kv)):
            assert (outs[n].view(torch.uint8)[~live] == NAN_BYTE).all(), f"{n}: a row outside every sequence was written"
        return results


@pytest.mark.parametrize("causal", [True, False], ids=["causal", "dense"])
@pytest.mark.parametrize("hq,hkv", [(8, 2), (4, 4)], ids=["gqa8_2", "mha4"])
def test_thd_matches_dense_per_sequence(hq, hkv, causal):
    Packed(LENS, LENS, hq, hkv, 128, causal, torch.bfloat16).check()


@pytest.mark.parametrize("d,left", [(128, None), pytest.param(64, 128, marks=requires_sm100_103)], ids=["d128", "d64-window128"])
def test_thd_deterministic_request_runs_the_pair(d, left):
    """``use_deterministic_algorithm`` on a packed graph: the pair is offered, passes check_support, builds, matches the
    per-sequence dense oracle and replays bitwise (it has no reduction across CTAs)."""
    Packed(LENS, LENS, 8, 2, d, True, torch.bfloat16, gap=3, left=left, deterministic=True).check(runs=2)


@pytest.mark.parametrize("hq,hkv", [(8, 2), (4, 4)], ids=["gqa8_2", "mha4"])
def test_thd_padded_origins_and_replay(hq, hkv):
    """Bound ragged offsets with gaps between sequences (not the length prefix): same per-sequence bytes, gaps untouched, and a
    second execute is bitwise the first."""
    Packed(LENS, LENS, hq, hkv, 128, True, torch.bfloat16, gap=37).check(runs=2)


@pytest.mark.parametrize("grad", [E4M3, torch.float16], ids=["e4m3", "fp16"])
def test_thd_gradient_dtypes(grad):
    Packed(LENS, LENS, 8, 2, 128, True, grad, gap=5).check()


def test_thd_int32_offsets_with_multiplier():
    """INT32 offsets in units of D elements (``ragged_offset_multiplier`` = D) on the eight tensor ports."""
    Packed(LENS, LENS, 8, 2, 128, True, torch.bfloat16, gap=6, offsets=("int32", 128)).check()


def test_thd_ragged_q_and_kv_lengths():
    """Cross lengths, including a sequence without keys and one without queries."""
    Packed([200, 64, 0, 129, 333], [150, 0, 77, 129, 700], 8, 2, 128, True, torch.bfloat16, gap=3).check()


@requires_sm100_103
@pytest.mark.parametrize(
    "hq,hkv,left,grad",
    [(8, 2, None, torch.bfloat16), (8, 2, 128, torch.bfloat16), (4, 4, 128, torch.bfloat16), (8, 2, 63, torch.float16)],
    ids=["gqa-causal-bf16", "gqa-window128-bf16", "mha-window128-bf16", "gqa-window63-fp16"],
)
def test_thd_d64(hq, hkv, left, grad):
    Packed(LENS, LENS, hq, hkv, 64, True, grad, gap=2, left=left).check()


@requires_sm100_103
@pytest.mark.parametrize("left", [None, 128], ids=["causal", "window128"])
def test_d64_pair_agrees_with_the_accumulation_engine(left):
    """The dense D64 pair (the THD oracle above) against the dense accumulation engine, which owns dense D64 graphs: an
    independent FP8 implementation of the same contract, so the comparison is numerical."""
    lq = 700
    batch = Packed([lq], [lq], 8, 2, 64, True, torch.bfloat16, left=left)
    pair, _ = dense_pair(batch.sequence(0), 64, True, left, torch.bfloat16, 4)
    g, ts = build_graph(1, 8, 2, lq, lq, 64, True, cudnn.data_type.BFLOAT16, left, engine="sdpa_bwd_sm100_d128_fp8_accumulation")
    outs, amax = batch.outputs()
    pack = {ts[n]: batch.data[n].unsqueeze(0).permute(0, 2, 1, 3) for n in ("q", "k", "v", "o", "dO")}
    pack[ts["stats"]] = batch.data["stats"].transpose(0, 1).contiguous().view(1, 8, lq, 1)
    pack.update({ts[n]: scalar(VALUES[n]) for n in SCALARS})
    pack.update({ts[n]: outs[n].unsqueeze(0).permute(0, 2, 1, 3) for n in outs})
    pack.update({ts[n]: amax[n] for n in AMAX})
    g.execute(pack, torch.empty(max(g.get_workspace_size(), 1), device="cuda", dtype=torch.uint8))
    torch.cuda.synchronize()
    for n in ("dQ", "dK", "dV"):
        want, got = outs[n].float(), pair[n].float()
        err = ((got - want).norm() / want.norm()).item()
        assert want.norm() > 0 and err < 0.05, f"{n}: pair vs accumulation relative error {err:.4f}"


def replay_rebound(first, second):
    """Capture one execute of ``first`` into a CUDA graph, write ``second``'s payloads, Stats, lengths and offsets into the
    captured buffers and replay: returns the replayed ``(outputs, amax)``.  The two batches share B, S_max and capacities."""
    assert (len(first.lens_q), max(first.lens_q), max(first.lens_kv), first.t_q, first.t_kv) == (
        len(second.lens_q),
        max(second.lens_q),
        max(second.lens_kv),
        second.t_q,
        second.t_kv,
    )
    g, ts = first.graph()
    outs, amax = first.outputs()
    pack = first.bind(ts, outs, amax)
    ws = torch.empty(max(g.get_workspace_size(), 1), device="cuda", dtype=torch.uint8)
    handle = cudnn.create_handle()
    stream = torch.cuda.Stream()
    cudnn.set_stream(handle=handle, stream=stream.cuda_stream)
    stream.wait_stream(torch.cuda.current_stream())
    captured = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        g.execute(pack, ws, handle=handle)
        torch.cuda.synchronize()
        with torch.cuda.graph(captured, stream=stream):
            g.execute(pack, ws, handle=handle)
    torch.cuda.synchronize()
    fresh = second.bind(ts, *second.outputs())
    for name in ("q", "k", "v", "o", "dO", "stats", "seq_len_q", "seq_len_kv", "ro_q", "ro_k", "ro_v", "ro_o", "ro_dO", "ro_stats"):
        pack[ts[name]].copy_(fresh[ts[name]])
    for t in outs.values():
        poison(t)
    captured.replay()
    torch.cuda.synchronize()
    captured.reset()
    return outs, {n: t.item() for n, t in amax.items()}


def test_thd_cuda_graph_replay_with_changed_lengths():
    """A captured execute replays the payloads, lengths and offsets present at replay time: a second batch with reordered
    lengths written into the captured buffers gives the bytes of an eager execute of that batch."""
    first = Packed(LENS, LENS, 8, 2, 128, True, torch.bfloat16, gap=4, seed=1)
    order = [5, 4, 3, 2, 0, 1]
    second = Packed([LENS[i] for i in order], [LENS[i] for i in order], 8, 2, 128, True, torch.bfloat16, gap=4, seed=2)
    eager_outs, eager_amax = second.run()[0]
    outs, amax = replay_rebound(first, second)
    for n in ("dQ", "dK", "dV"):
        assert torch.equal(outs[n].view(torch.uint8), eager_outs[n].view(torch.uint8)), f"{n}: replay with new lengths differs from eager"
    assert amax == eager_amax, "amax: replay with new lengths differs from eager"
