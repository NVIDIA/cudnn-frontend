# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The batch-invariant SDPA forward paired with the deterministic SDPA backward, as an RL trainer runs them.

The forward requests the ``BATCH_INVARIANT`` numerical note and writes O and FP32 Stats. Those bytes feed
``pygraph.sdpa_backward(use_deterministic_algorithm=True)`` over the same Q/K/V and an upstream dO. There is no
batch-invariant backward: the contract checked here is that every plan the deterministic backward offers

* stores the same dQ / dK / dV (and dSink) bytes on every launch, into fresh or NaN-filled outputs and a poisoned
  workspace, with other work running on a side stream (a backend plan's dSink is the one named exception below);
* keeps one sequence's dQ / dK / dV bytes when every other sequence's Q / K / V / dO is redrawn (batch isolation; the
  forward's rows for that sequence keep their bytes too, by the class's contract);
* matches an FP64 reference within tolerance.

Layouts: dense BSHD (equal lengths, causal) and packed THD (ragged lengths, causal, padding mask), at D64 / D128 / D256,
FP16 and BF16, with and without an attention sink. A sink cell is offered every FROST plan its no-sink twin is. A cell
neither half serves is named by ``_gap`` and skips with that reason; any other decline fails. dSink sums over every
sequence, so batch isolation covers dQ / dK / dV only.
"""

import math

import pytest
import torch

import cudnn
import test_sdpa_fwd_bi as bi
from cudnn.engines import is_python_engine
from determinism_utils import assert_bitwise, assert_replays, snapshot
from frost_test_utils import _SM, requires_dsl

pytestmark = [requires_dsl, pytest.mark.skipif(bi.BI is None, reason="no batch-invariant forward class on this arch")]

H_Q, H_KV = 8, 2
# Dense: equal lengths that cross the forward's 512-key chunk. THD: ragged, a partial tile and a single token.
DENSE_LENS = (640, 640, 640)
THD_LENS = (700, 257, 1, 130)
# The sequence whose bytes must survive its neighbours being redrawn: not first, so its offsets are nonzero.
TARGET = 1

# On the backend's deterministic backward dQ / dK / dV repeat but dSink moves in its last bits between launches. Only a
# backend plan may show it, and only within a relative 1e-5 of dSink's magnitude; the cell then xfails. Remove this when
# the backend's dSink repeats.
_BACKEND_DSINK_GAP = "the backend's deterministic backward does not repeat dSink bitwise"


def _gap(kind, sink, provider):
    """Why ``provider`` may offer no plan for a cell. Any other empty cell fails, unless the other provider serves it and
    ``provider`` is the backend."""
    if provider == "frost" and kind == "thd" and _SM == 90:
        return "packed THD on SM90: sdpa_bwd_sm90 serves dense graphs only"
    if provider == "frost" and kind == "thd" and _SM == 107:
        return "packed THD on SM107: the deterministic FROST rows at D64 / D128 / D256 serve dense graphs only"
    if kind == "thd" and _SM // 10 == 12:
        return "packed THD on SM12x: no deterministic backward plan from the backend or the SM120 rows (GitHub #3659)"
    if provider == "backend" and kind == "thd" and sink and cudnn.backend_version() < 92600:
        return "packed THD with a sink: the backend's ragged sink backward needs cuDNN 9.26"
    if provider == "backend" and sink and cudnn.backend_version() < 93000:
        return "a sink: the frontend declines the backend's deterministic dSink below cuDNN 9.30 (unordered reduction)"
    return None


def _io(dtype):
    return cudnn.data_type.BFLOAT16 if dtype == torch.bfloat16 else cudnn.data_type.HALF


class _Layout:
    """Token tensors as [B, H, S, D] with BSHD strides; THD adds element-unit ragged offsets per port family."""

    def __init__(self, kind, lens):
        self.kind, self.lens, self.b = kind, list(lens), len(lens)
        self.s = max(lens)
        self.starts = [sum(lens[:i]) for i in range(self.b + 1)]

    @property
    def thd(self):
        return self.kind == "thd"

    def storage(self, h, w, dtype, fill=float("nan")):
        rows = self.starts[-1] if self.thd else self.b * self.s
        return torch.full((rows, h, w), fill, dtype=dtype, device="cuda")

    def pack(self, seqs, h, w, dtype):
        """Per-sequence [n, h, w] tensors into this layout's storage."""
        out = self.storage(h, w, dtype)
        for i, x in enumerate(seqs):
            lo = self.starts[i] if self.thd else i * self.s
            out[lo : lo + x.shape[0]] = x
        return out

    def unpack(self, store, i):
        lo = self.starts[i] if self.thd else i * self.s
        return store[lo : lo + self.lens[i]]

    def declare(self, g, vp, h, w, dt, offsets):
        """A [B, h, S, w] tensor; THD ports share one offset node per (h, w) through ``offsets``."""
        t = g.tensor(dim=[self.b, h, self.s, w], stride=[self.s * h * w, w, h * w, 1], data_type=dt)
        if self.thd:
            self._ragged(g, vp, t, h * w, offsets)
        return t

    def stats_stride(self):
        # THD: token-major packed Stats (stride_h 1, stride_s H), the ragged-Stats form both engines read.
        return [self.s * H_Q, 1, H_Q, 1] if self.thd else [H_Q * self.s, self.s, 1, 1]

    def declare_stats(self, g, vp, offsets):
        t = g.tensor(dim=[self.b, H_Q, self.s, 1], stride=self.stats_stride(), data_type=cudnn.data_type.FLOAT)
        if self.thd:
            self._ragged(g, vp, t, H_Q, offsets)
        return t

    def stats_storage(self):
        n = self.starts[-1] * H_Q if self.thd else self.b * H_Q * self.s
        return torch.full((n,), float("nan"), dtype=torch.float32, device="cuda")

    def stats_rows(self, store, i):
        """Sequence ``i``'s Stats as [n, H_Q]."""
        if self.thd:
            return store.view(-1, H_Q)[self.starts[i] : self.starts[i + 1]]
        return store.view(self.b, H_Q, self.s)[i, :, : self.lens[i]].t()

    def _ragged(self, g, vp, t, per_token, offsets):
        node = offsets.get(per_token)
        if node is None:
            ro = torch.tensor([s * per_token for s in self.starts], dtype=torch.int64, device="cuda").view(-1, 1, 1, 1)
            node = offsets[per_token] = g.tensor_like(ro)
            vp[node] = ro
        t.set_ragged_offset(node)

    def masks(self, g, vp):
        """The mask arguments both graphs share: causal; THD adds the padding mask over the per-sequence lengths."""
        kw = dict(use_causal_mask=True)
        if self.thd:
            for name in ("seq_len_q", "seq_len_kv"):
                t = torch.tensor(self.lens, dtype=torch.int32, device="cuda").view(-1, 1, 1, 1)
                kw[name] = g.tensor_like(t)
                vp[kw[name]] = t
            kw["use_padding_mask"] = True
        return kw


def _graph(dtype):
    return cudnn.pygraph(io_data_type=_io(dtype), intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)


def _sink_node(g, vp, sink):
    t = sink.view(1, H_Q, 1, 1)
    node = g.tensor(dim=[1, H_Q, 1, 1], stride=[H_Q, 1, 1, 1], data_type=cudnn.data_type.FLOAT)
    vp[node] = t
    return node


class _Pair:
    """The batch-invariant forward and the deterministic backward over one batch, sharing every input port."""

    def __init__(self, layout, d, dtype, sink, provider):
        self.lay, self.d, self.dtype, self.has_sink = layout, d, dtype, sink is not None
        self.scale = 1.0 / math.sqrt(d)
        self.inputs = {}
        self.fwd, self.fwd_ports = self._forward(sink)
        self.bwd, self.bwd_ports, self.bwd_vp, offered = self._backward(sink, build=provider)
        self.plans = [i for i in offered if self.provider(i) == provider]
        self.other_provider_plans = len(offered) - len(self.plans)

    def _ports(self, g, vp, names):
        offsets, ports = {}, {}
        for name in names:
            h = H_KV if name in ("k", "v", "dk", "dv") else H_Q
            ports[name] = self.lay.declare(g, vp, h, self.d, _io(self.dtype), offsets)
        return offsets, ports

    def _forward(self, sink):
        g, vp = _graph(self.dtype), {}
        offsets, p = self._ports(g, vp, ("q", "k", "v"))
        kw = self.lay.masks(g, vp)
        if sink is not None:
            kw["sink_token"] = _sink_node(g, vp, sink)
        o, st = g.sdpa(q=p["q"], k=p["k"], v=p["v"], generate_stats=True, attn_scale=self.scale, **kw)
        o.set_output(True).set_dim([self.lay.b, H_Q, self.lay.s, self.d]).set_stride([self.lay.s * H_Q * self.d, self.d, H_Q * self.d, 1])
        if self.lay.thd:
            self.lay._ragged(g, vp, o, H_Q * self.d, offsets)
        st.set_output(True).set_dim([self.lay.b, H_Q, self.lay.s, 1]).set_stride(self.lay.stats_stride()).set_data_type(cudnn.data_type.FLOAT)
        if self.lay.thd:
            self.lay._ragged(g, vp, st, H_Q, offsets)
        p["o"], p["stats"] = o, st
        g.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
        g.validate()
        g.build_operation_graph()
        g.create_execution_plans([cudnn.heur_mode.A])
        names = [g.get_plan_name_at_index(i) for i in range(len(g.plans))]
        assert names and all(n.startswith(bi.BI) for n in names), names
        g.check_support()
        g.build_plans()
        self.fwd_name = g.get_plan_name_at_index(g._plan_index)
        self.fwd_vp = vp
        return g, p

    def _backward(self, sink, build=None):
        """The graph, its ports and variant pack, and the plans it supports; those of provider ``build`` are built."""
        g, vp = _graph(self.dtype), {}
        offsets, p = self._ports(g, vp, ("q", "k", "v", "o", "do"))
        p["stats"] = self.lay.declare_stats(g, vp, offsets)
        kw = self.lay.masks(g, vp)
        if self.lay.thd:
            kw.update(max_total_seq_len_q=self.lay.starts[-1], max_total_seq_len_kv=self.lay.starts[-1])
        if sink is not None:
            kw["sink_token"] = _sink_node(g, vp, sink)
            p["dsink"] = g.tensor(dim=[1, H_Q, 1, 1], stride=[H_Q, 1, 1, 1], data_type=cudnn.data_type.FLOAT)
            kw["dSink_token"] = p["dsink"]
        grads = g.sdpa_backward(
            q=p["q"], k=p["k"], v=p["v"], o=p["o"], dO=p["do"], stats=p["stats"], attn_scale=self.scale, use_deterministic_algorithm=True, **kw
        )
        for name, t in zip(("dq", "dk", "dv"), grads):
            h = H_KV if name != "dq" else H_Q
            t.set_output(True).set_data_type(_io(self.dtype)).set_dim([self.lay.b, h, self.lay.s, self.d]).set_stride(
                [self.lay.s * h * self.d, self.d, h * self.d, 1]
            )
            if self.lay.thd:
                self.lay._ragged(g, vp, t, h * self.d, offsets)
            p[name] = t
        if sink is not None:
            p["dsink"].set_output(True)
        g.validate()
        g.build_operation_graph()
        g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
        plans = []
        for i in range(len(g.plans)):
            try:
                g.select_plan(i)
                g.check_support()
                if build == ("frost" if is_python_engine(g.plans[i].engine_id) else "backend"):
                    g.build_plans()
            except cudnn.cudnnGraphNotSupportedError:
                continue
            plans.append(i)
        return g, p, vp, plans

    def plan_name(self, i):
        name = self.bwd.get_plan_name_at_index(i)
        return f"{name} ({self.provider(i)})"

    def provider(self, i):
        return "frost" if is_python_engine(self.bwd.plans[i].engine_id) else "backend"

    def frost_engines(self, sink):
        """The FROST engines whose plans the deterministic backward offers this batch with or without a sink (supported, not built)."""
        g, _, _, plans = self._backward(sink)
        return {g.get_plan_name_at_index(i).split("[")[0] for i in plans if is_python_engine(g.plans[i].engine_id)}

    def set_inputs(self, seqs):
        """``seqs``: per sequence (q, k, v, do) as [n, h, D] in the I/O dtype."""
        self.seqs = seqs
        for idx, (name, h) in enumerate((("q", H_Q), ("k", H_KV), ("v", H_KV), ("do", H_Q))):
            self.inputs[name] = self.lay.pack([s[idx] for s in seqs], h, self.d, self.dtype)

    def forward(self):
        o = self.lay.storage(H_Q, self.d, self.dtype)
        st = self.lay.stats_storage()
        vp = dict(self.fwd_vp)
        vp.update({self.fwd_ports[n]: self.inputs[n] for n in ("q", "k", "v")})
        vp[self.fwd_ports["o"]], vp[self.fwd_ports["stats"]] = o, st
        ws = torch.empty(max(self.fwd.get_workspace_size(), 1), dtype=torch.uint8, device="cuda").fill_(255)
        self.fwd.execute(vp, ws)
        torch.cuda.synchronize()
        self.o, self.stats = o, st
        return o, st

    def backward(self, plan):
        """One launch of ``plan`` into fresh NaN-filled gradients and a poisoned workspace; returns the gradients."""
        g = self.bwd
        g.select_plan(plan)
        g.build_plans()
        out = {
            "dq": self.lay.storage(H_Q, self.d, self.dtype),
            "dk": self.lay.storage(H_KV, self.d, self.dtype),
            "dv": self.lay.storage(H_KV, self.d, self.dtype),
        }
        if self.has_sink:
            out["dsink"] = torch.full((1, H_Q, 1, 1), float("nan"), dtype=torch.float32, device="cuda")
        vp = dict(self.bwd_vp)
        vp.update({self.bwd_ports[n]: self.inputs[n] for n in ("q", "k", "v", "do")})
        vp[self.bwd_ports["o"]], vp[self.bwd_ports["stats"]] = self.o, self.stats
        vp.update({self.bwd_ports[n]: t for n, t in out.items()})
        ws = torch.empty(max(g.get_workspace_size(), 1), dtype=torch.uint8, device="cuda").fill_(255)
        g.execute(vp, ws)
        torch.cuda.synchronize()
        return out


def _problem(lens, d, dtype, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return [tuple(torch.randn(n, h, d, generator=gen, device="cuda", dtype=torch.float32).to(dtype) for h in (H_Q, H_KV, H_KV, H_Q)) for n in lens]


def _reference(q, k, v, do, scale, sink):
    """FP64 dQ, dK, dV (and dSink) of causal GQA attention over one sequence; tensors are [n, h, D]."""
    q, k, v = (x.double().requires_grad_() for x in (q, k, v))
    n, rep = q.shape[0], H_Q // H_KV
    s = torch.einsum("qhd,khd->hqk", q, k.repeat_interleave(rep, 1)) * scale
    s = s.masked_fill(torch.ones(n, n, dtype=torch.bool, device="cuda").triu(1), -torch.inf)
    leaves = [q, k, v]
    if sink is not None:
        sk = sink.double().requires_grad_()
        leaves.append(sk)
        s = torch.cat([s, sk.view(H_Q, 1, 1).expand(H_Q, n, 1)], -1)
    p = torch.softmax(s, -1)[..., :n]
    o = torch.einsum("hqk,khd->qhd", p, v.repeat_interleave(rep, 1))
    o.backward(do.double())
    return [x.grad for x in leaves]


def _err(x, ref, scale):
    """Max abs error over ``scale``, the gradient's largest magnitude across the batch: a one-token sequence's dQ is
    exactly zero, so a per-sequence scale would divide rounding noise by zero."""
    return (x.double() - ref).abs().max().item() / scale


@pytest.mark.L0
@pytest.mark.parametrize("provider", ["frost", "backend"])
@pytest.mark.parametrize("sink", [False, True], ids=["nosink", "sink"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("d", [64, 128, 256])
@pytest.mark.parametrize("kind", ["dense", "thd"])
def test_bi_forward_feeds_deterministic_backward(kind, d, dtype, sink, provider):
    if d != 128 and d not in bi.EXTRA_DIMS:
        pytest.skip(f"D{d}: the batch-invariant forward class on SM{_SM} does not serve this head dim")
    lens = THD_LENS if kind == "thd" else DENSE_LENS
    lay = _Layout(kind, lens)
    sink_t = torch.linspace(-1.5, 1.5, H_Q, device="cuda") if sink else None
    label = f"SM{_SM} {kind} D{d} {str(dtype)[6:]} {'sink' if sink else 'nosink'} {provider}"
    gap = _gap(kind, sink, provider)
    try:
        pair = _Pair(lay, d, dtype, sink_t, provider)
    except cudnn.cudnnGraphNotSupportedError as error:
        if gap:
            pytest.skip(f"gap: {gap}")
        raise AssertionError(f"{label}: not served ({str(error).splitlines()[0][:300]})") from error
    print(f"@@@@ BITRAIN {label}: forward {pair.fwd_name}; backward plans {[pair.plan_name(i) for i in pair.plans]}")
    if sink and provider == "frost":
        lost = pair.frost_engines(None) - pair.frost_engines(sink_t)
        assert not lost, f"{label}: FROST engines that serve the no-sink twin but not the sink graph: {sorted(lost)}"
    if not pair.plans:
        if gap:
            pytest.skip(f"gap: {gap}")
        if provider == "backend" and pair.other_provider_plans:
            pytest.skip("the backend offers no deterministic plan for this cell; FROST serves it")
        raise AssertionError(f"{label}: no buildable {provider} plan ({pair.other_provider_plans} from the other provider)")

    seqs = _problem(lens, d, dtype, seed=2026)
    pair.set_inputs(seqs)
    o, st = pair.forward()
    o_t, st_t = lay.unpack(o, TARGET).clone(), lay.stats_rows(st, TARGET).clone()
    exact = [_reference(*s, pair.scale, sink_t) for s in seqs]
    tol = 3e-2 if dtype == torch.bfloat16 else 1e-2

    # Redraw every sequence but TARGET.
    other = _problem(lens, d, dtype, seed=7)
    moved = [s if i == TARGET else other[i] for i, s in enumerate(seqs)]

    unrepeatable_dsink = set()
    for plan in pair.plans:
        name = pair.plan_name(plan)
        pair.set_inputs(seqs)
        pair.forward()
        consumed = snapshot({**pair.inputs, "o": pair.o, "stats": pair.stats})
        first = snapshot(pair.backward(plan))
        for gi, gname in enumerate(("dq", "dk", "dv")):
            scale = max(e[gi].abs().max().item() for e in exact)
            for i in range(lay.b):
                err = _err(lay.unpack(first[gname], i), exact[i][gi], scale)
                assert err < tol, f"{label} plan {name}: sequence {i} {gname} error {err:.3g} of its batch scale >= {tol}"
        if sink:
            exact_dsink = sum(e[3] for e in exact)
            err = _err(first["dsink"].view(H_Q), exact_dsink, exact_dsink.abs().max().item())
            assert err < tol, f"{label} plan {name}: dSink relative error {err:.3g} >= {tol}"

        # Repeat: fresh NaN-filled outputs and a poisoned workspace per launch, under side-stream work. A FROST plan's dSink
        # repeats with the rest.
        frost = provider == "frost"
        kept = lambda out: {g: t for g, t in out.items() if frost or g != "dsink"}
        grads = assert_replays(lambda: kept(pair.backward(plan)), repeats=4)
        assert_bitwise(grads, kept(first), f"{label} plan {name}")
        if sink and not frost:
            again = pair.backward(plan)["dsink"]
            spread = (again - first["dsink"]).abs().max().item()
            if spread or not torch.equal(again, first["dsink"]):
                # A backend plan may move dSink only in its last bits.
                assert spread <= 1e-5 * exact_dsink.abs().max().item(), f"{label} plan {name}: dSink moved by {spread:.3g} between launches"
                unrepeatable_dsink.add(name)
        assert_bitwise({**pair.inputs, "o": pair.o, "stats": pair.stats}, consumed, f"{label} plan {name}: inputs mutated")

        # Batch isolation: TARGET's forward rows and gradients keep their bytes when its neighbours change.
        pair.set_inputs(moved)
        o2, st2 = pair.forward()
        assert_bitwise({"o": lay.unpack(o2, TARGET), "stats": lay.stats_rows(st2, TARGET)}, {"o": o_t, "stats": st_t}, f"{label}: forward rows")
        iso = pair.backward(plan)
        assert_bitwise(
            {g: lay.unpack(iso[g], TARGET) for g in ("dq", "dk", "dv")},
            {g: lay.unpack(first[g], TARGET) for g in ("dq", "dk", "dv")},
            f"{label} plan {name}: sequence {TARGET} with its neighbours redrawn",
        )
    if unrepeatable_dsink:
        pytest.xfail(f"gap: {_BACKEND_DSINK_GAP} ({sorted(unrepeatable_dsink)}); dQ / dK / dV repeat and isolate")
