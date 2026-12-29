# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``sdpa_fwd_sm90_f16_three_wg`` reads the bound ragged offsets of a THD graph.

A ragged graph binds one ragged-offset tensor per port, and a padded THD layout -- TE's
``cu_seqlens_padded`` -- puts a sequence's rows somewhere other than ``prefix(lengths)``.
Q/K/V must be read, and O written, where the caller put them, and the O gaps are never written
(they hold a sentinel). Every port may be padded differently (TE pads the Q side and the KV side
independently), and the offsets may be element counts or token counts with a multiplier. The
addressing cases fill the gaps with finite values; a separate case fills them with NaN, which a
K/V tile that runs past its sequence end into the gap would turn into a NaN output (a masked
probability of exactly 0 times NaN is NaN), so the gaps must not reach the PV product either.
The packed case (offsets == prefix(lengths) * token stride) is the existing suite's. Stats rows
follow their own offsets too, in both packed Stats layouts, and an offset past its buffer stays
inside it (the setup launch clamps every origin and clips every map).
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

import cudnn
from determinism_utils import assert_bitwise, snapshot
from frost_test_utils import _SM, requires_dsl
from frost_test_utils import select_engine as _select_engine

from test_sdpa_fwd_dsl_sm100 import _mask_graph_kwargs, _mask_ref_kwargs, _ref_sdpa_full

pytestmark = [
    pytest.mark.L0,
    pytest.mark.skipif(_SM != 90, reason="needs an SM90 Hopper GPU, have " + ("none" if _SM is None else f"sm_{_SM}")),
    requires_dsl,
]

_D = 512
_SENTINEL = 2048.0


def _starts(lens, pads, lead=0):
    """Padded start rows: ``lead`` empty rows, then sequence ``b`` occupies ``[start[b], start[b] + lens[b])``,
    then ``pads[b]`` empty rows."""
    starts, t = [], lead
    for n, p in zip(lens, pads, strict=True):
        starts.append(t)
        t += n + p
    return starts, t


def _run_padded_full(
    lens_q,
    lens_kv,
    pads,
    *,
    h_q=2,
    h_kv=2,
    mask="none",
    units="elements",
    dtype=torch.float16,
    seed=0,
    gap="nan",
    offset_dtype=torch.int64,
    stats=None,
    edit_offsets=None,
    lead=None,
    slack=0,
    handles=False,
    sink=False,
    runtime_scale=False,
    cu_offsets=False,
    scores=None,
    inputs=None,
    d_qk=None,
    d_v=None,
    stats_log2=False,
    multi_q=False,
    packed_kv=False,
    score_ports=("score_max", "score_sum_exp"),
    scale=None,
    sched_policy=None,
):
    """Build and execute a padded THD forward graph on the SM90 row; returns the packed Q/K/V,
    the O (and Stats) storage and the per-port geometry. ``stats`` is None, ``"token_major"``
    (packed (T, H)) or ``"head_major"`` (packed (H, T)); ``edit_offsets(port, values)`` may
    rewrite a port's offset values after the geometry is laid out; ``lead`` gives a port empty
    rows before its first sequence; ``slack`` adds spare rows to every buffer. ``scores`` is None or the
    packed Stats layout (``"token_major"`` / ``"head_major"``) of the ``score_max`` / ``score_sum_exp``
    outputs requested by ``score_ports``, which share the Stats port's offsets. The fourth value
    is None, or with ``handles`` the graph, its variant pack, workspace, offset and length tensors
    and token strides, for a caller that re-executes or captures the plan. ``inputs`` gives the packed Q/K/V by port
    instead of random data. ``d_qk`` / ``d_v`` (default the module's D) set the Q/K and V/O head dims; ``stats_log2``
    asks for base-2 Stats. ``cu_offsets`` declares the lengths as ``cu_seq_len_q/kv`` and binds those same tensors as
    every port's offsets (in tokens, so ``pads`` must be empty). A failure after the plan is built raises ``ExecuteFailed``."""
    assert not (cu_offsets and any(any(p) for p in pads.values())), "cu_seq_len offsets are the packed prefixes"
    dev = "cuda"
    gen = torch.Generator(device=dev).manual_seed(seed)
    b = len(lens_q)
    d = d_qk or _D
    dims = {"q": d, "k": d, "v": d_v or d, "o": d_v or d}
    io = cudnn.data_type.HALF if dtype == torch.float16 else cudnn.data_type.BFLOAT16
    lead = lead or {}
    geom = {
        port: _starts(lens_q if port in ("q", "o", "stats") else lens_kv, pads.get(port, [0] * b), lead.get(port, 0)) for port in ("q", "k", "v", "o", "stats")
    }
    # One declared extent per side: the widest port's padded total bounds the views.
    tot = {port: max(geom[p][1] for p in (("q", "o") if port in ("q", "o", "stats") else ("k", "v"))) for port in geom}
    heads = {"q": h_q, "o": h_q, "k": h_kv, "v": h_kv}
    s_max_q, s_max_kv = max(lens_q), max(lens_kv)
    if multi_q:
        # The plan is a prefill. A live one-token sequence can still run within its envelope.
        s_max_q = max(2, s_max_q)

    packed, stor = {}, {}
    for port in ("q", "k", "v"):
        lens = lens_q if port == "q" else lens_kv
        packed[port] = inputs[port] if inputs is not None else torch.randn(sum(lens), heads[port], dims[port], generator=gen, device=dev, dtype=dtype)
        rows = tot[port] + max(s_max_q, s_max_kv) + slack
        if gap == "nan":
            buf = torch.full((rows, heads[port], dims[port]), float("nan"), device=dev, dtype=dtype)
        else:
            buf = torch.randn(rows, heads[port], dims[port], generator=gen, device=dev, dtype=dtype) * 4
        cu = 0
        for i, n in enumerate(lens):
            buf[geom[port][0][i] : geom[port][0][i] + n] = packed[port][cu : cu + n]
            cu += n
        stor[port] = buf
    if packed_kv:
        # TE's T2HD views share backing storage and a bucketed total can exceed its capacity.
        stor["k"], stor["v"] = torch.stack((stor["k"], stor["v"]), dim=1).unbind(1)
    stor["o"] = torch.full((tot["o"] + s_max_q + slack, h_q, dims["o"]), _SENTINEL, device=dev, dtype=dtype)

    g = cudnn.pygraph(io_data_type=io, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    vp, t = {}, {}

    ro_type = {torch.int32: cudnn.data_type.INT32, torch.int64: cudnn.data_type.INT64}[offset_dtype]
    ro_by_port, ts_by_port, ro_graph = {}, {}, {}
    cu = {}
    if cu_offsets:
        for side, lens in (("q", lens_q), ("kv", lens_kv)):
            vals = torch.tensor([0] + lens, dtype=torch.int32, device=dev).cumsum(0, dtype=torch.int32).view(b + 1, 1, 1, 1)
            cu[side] = (g.tensor_like(vals), vals)
            vp[cu[side][0]] = vals

    def ragged(port, x, ts):
        if cu_offsets:
            node, vals = cu["kv" if port in ("k", "v") else "q"]
            x.set_ragged_offset(node)
            x.set_ragged_offset_multiplier(ts)
            ro_by_port[port], ts_by_port[port] = vals, ts
            return
        vals = geom[port][0] + [geom[port][1]]
        if edit_offsets is not None:
            vals = edit_offsets(port, vals)
        vals = torch.tensor(vals, dtype=torch.int64, device=dev)
        ro_t = (vals if units == "tokens" else vals * ts).to(offset_dtype).view(b + 1, 1, 1, 1)
        ro = g.tensor(name=f"{port}_ro", dim=[b + 1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=ro_type)
        x.set_ragged_offset(ro)
        if units == "tokens":
            x.set_ragged_offset_multiplier(ts)
        vp[ro] = ro_t
        ro_by_port[port], ts_by_port[port], ro_graph[port] = ro_t, ts, ro

    def ragged_shared(port, x, ts):
        """``ragged`` for a port that may already have its offset tensor (Stats and the score outputs share one)."""
        if port not in ro_graph:
            return ragged(port, x, ts)
        x.set_ragged_offset(ro_graph[port])
        if units == "tokens":
            x.set_ragged_offset_multiplier(ts)

    for port, s_max in (("q", s_max_q), ("k", s_max_kv), ("v", s_max_kv)):
        ts = stor[port].stride(0)
        t[port] = g.tensor(name=port, dim=[b, heads[port], s_max, dims[port]], stride=[s_max * ts, dims[port], ts, 1], data_type=io)
        ragged(port, t[port], ts)
        vp[t[port]] = stor[port]
    # Score outputs: Stats' layout and Stats' ragged-offset tensor, whether or not the graph also asks for Stats.
    score_kwargs, score_nodes = {}, {}
    if scores is not None:
        rows = tot["stats"] + s_max_q + slack
        for name in score_ports:
            if scores == "token_major":
                stor[name] = torch.full((rows, h_q), _SENTINEL, device=dev, dtype=torch.float32)
                dim_stride = ([b, h_q, s_max_q, 1], [s_max_q * h_q, 1, h_q, 1], h_q)
            else:
                stor[name] = torch.full((h_q, rows), _SENTINEL, device=dev, dtype=torch.float32)
                dim_stride = ([b, h_q, s_max_q, 1], [h_q * rows, rows, 1, 1], 1)
            node = g.tensor(name=name, dim=dim_stride[0], stride=dim_stride[1], data_type=cudnn.data_type.FLOAT).set_output(True)
            ragged_shared("stats", node, dim_stride[2])
            vp[node] = stor[name]
            score_kwargs[name] = node
    slq = torch.tensor(lens_q, dtype=torch.int32, device=dev).view(b, 1, 1, 1)
    slk = torch.tensor(lens_kv, dtype=torch.int32, device=dev).view(b, 1, 1, 1)
    if cu_offsets:
        lens_kw = dict(cu_seq_len_q=cu["q"][0], cu_seq_len_kv=cu["kv"][0])
    else:
        sq, skv = g.tensor_like(slq), g.tensor_like(slk)
        vp[sq], vp[skv] = slq, slk
        lens_kw = dict(seq_len_q=sq, seq_len_kv=skv)
    if packed_kv:
        lens_kw.update(max_total_seq_len_q=1024, max_total_seq_len_kv=1024)
    sink_kw, sink_t = {}, None
    if sink:
        sink_t = torch.randn(1, h_q, 1, 1, generator=torch.Generator(device=dev).manual_seed(seed + 1), device=dev, dtype=torch.float32)
        sink_node = g.tensor_like(sink_t)
        vp[sink_node] = sink_t
        sink_kw["sink_token"] = sink_node
    attn_scale = 1.0 / math.sqrt(d) if scale is None else scale
    if runtime_scale:
        # TE's form: a pass-by-value FP32 scalar bound at execute.
        attn_scale = g.tensor(name="attn_scale", dim=[1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.FLOAT)
        attn_scale.set_is_pass_by_value(True)
        vp[attn_scale] = torch.full((1, 1, 1, 1), 1.0 / math.sqrt(d), dtype=torch.float32)
    o, st = g.sdpa(
        name="sdpa",
        q=t["q"],
        k=t["k"],
        v=t["v"],
        generate_stats=stats is not None,
        attn_scale=attn_scale,
        use_padding_mask=True,
        **lens_kw,
        **_mask_graph_kwargs(mask),
        **sink_kw,
        **score_kwargs,
        **({"stats_use_log2": True} if stats_log2 else {}),
    )
    ts_o = h_q * dims["o"]
    o.set_output(True).set_dim([b, h_q, s_max_q, dims["o"]]).set_stride([s_max_q * ts_o, dims["o"], ts_o, 1])
    ragged("o", o, ts_o)
    vp[o] = stor["o"]
    if stats is not None:
        rows = tot["stats"] + s_max_q + slack
        if stats == "token_major":
            stor["stats"] = torch.full((rows, h_q), _SENTINEL, device=dev, dtype=torch.float32)
            st.set_output(True).set_dim([b, h_q, s_max_q, 1]).set_stride([s_max_q * h_q, 1, h_q, 1]).set_data_type(cudnn.data_type.FLOAT)
            ragged_shared("stats", st, h_q)
        else:
            stor["stats"] = torch.full((h_q, rows), _SENTINEL, device=dev, dtype=torch.float32)
            st.set_output(True).set_dim([b, h_q, s_max_q, 1]).set_stride([h_q * rows, rows, 1, 1]).set_data_type(cudnn.data_type.FLOAT)
            ragged_shared("stats", st, 1)
        vp[st] = stor["stats"]

    g.validate()
    g.build_operation_graph()
    if multi_q:
        # THD multi-Q is pinned-only. At D64 there may be no automatic plan to enumerate.
        from cudnn.engines.manifest import family_for

        engine = family_for(g).offered_ids()["sdpa_fwd_sm90_d128_multi_q"]
        g.create_execution_plan(engine, {cudnn.knob_type.TILE_M: 128})
        g.select_plan(g.get_execution_plan_count() - 1)
        assert g.get_engine_and_knobs_at_index(g._plan_index)[0] == engine
    else:
        g.create_execution_plans([cudnn.heur_mode.A])
        _select_engine(g, "sdpa_fwd_sm90_f16_three_wg", sched_policy=sched_policy)
    g.check_support()
    g.build_plans()
    workspace = torch.empty(max(g.get_workspace_size(), 1), device=dev, dtype=torch.uint8)
    try:
        g.execute(vp, workspace)
        torch.cuda.synchronize()
    except Exception as e:  # noqa: BLE001  a built plan that fails is never a decline
        raise ExecuteFailed(f"{type(e).__name__}: {e}") from e
    if handles:
        return (
            packed,
            stor,
            geom,
            SimpleNamespace(
                g=g, vp=vp, workspace=workspace, ro=ro_by_port, ts=ts_by_port, slq=slq, slk=slk, sink=sink_t, scale=vp[attn_scale] if runtime_scale else None
            ),
        )
    return packed, stor, geom, None


class ExecuteFailed(RuntimeError):
    """The plan built, then executing it raised."""


def _run_padded(*args, **kwargs):
    """``_run_padded_full`` without the handles: the packed Q/K/V, the O (and Stats) storage and the geometry."""
    return _run_padded_full(*args, **kwargs)[:3]


def _check(lens_q, lens_kv, packed, stor, geom, mask, stats=None, skip=(), scores=None, stats_log2=False, sinks=None):
    """Every sequence's O (and Stats) rows at its origin; nothing written outside them.
    Sequences in ``skip`` (deliberately bad offsets) are not compared, but their rows still
    count as live. ``scores`` is the layout of the score outputs, checked against an fp32 reference and, with Stats,
    for ``Stats == score_max + ln(score_sum_exp)``. ``sinks`` is the graph's (1, H_q, 1, 1) sink tensor, if any."""
    o_starts = geom["o"][0]
    cu_q, cu_k = 0, 0
    live = torch.zeros(stor["o"].shape[0], dtype=torch.bool, device=stor["o"].device)
    st_rows = 0 if stats is None else stor["stats"].shape[0 if stats == "token_major" else 1]
    st_live = torch.zeros(st_rows, dtype=torch.bool, device=stor["o"].device)
    for i, (nq, nkv) in enumerate(zip(lens_q, lens_kv)):
        live[o_starts[i] : o_starts[i] + nq] = True
        st0 = geom["stats"][0][i]
        st_live[st0 : st0 + nq] = True
        if i not in skip and nq:
            qb = packed["q"][cu_q : cu_q + nq].permute(1, 0, 2).unsqueeze(0)
            kb = packed["k"][cu_k : cu_k + nkv].permute(1, 0, 2).unsqueeze(0)
            vb = packed["v"][cu_k : cu_k + nkv].permute(1, 0, 2).unsqueeze(0)
            ref, lse_ref = _ref_sdpa_full(qb, kb, vb, scale=1.0 / math.sqrt(qb.shape[-1]), sinks=sinks, return_stats=True, **_mask_ref_kwargs(mask))
            got = stor["o"][o_starts[i] : o_starts[i] + nq].permute(1, 0, 2).unsqueeze(0)
            torch.testing.assert_close(got, ref, atol=5e-2, rtol=3e-2, msg=f"sequence {i}")
            if stats is not None:
                rows = stor["stats"][st0 : st0 + nq].transpose(0, 1) if stats == "token_major" else stor["stats"][:, st0 : st0 + nq]
                want = lse_ref[0] * (math.log2(math.e) if stats_log2 else 1.0)
                torch.testing.assert_close(rows, want, atol=2e-2, rtol=2e-2, msg=f"Stats of sequence {i}")
        cu_q += nq
        cu_k += nkv
    assert (stor["o"][~live] == _SENTINEL).all(), "a gap or tail row of O was written"
    if scores is not None:
        _check_scores(lens_q, lens_kv, packed, stor, geom, mask, scores, stats, skip, stats_log2)
    if stats is not None:
        dead = stor["stats"][~st_live] if stats == "token_major" else stor["stats"][:, ~st_live]
        assert (dead == _SENTINEL).all(), "a gap or tail row of Stats was written"


def _score_rows(buf, layout, start, n):
    """One sequence's rows of a packed Stats-layout buffer as (H, n)."""
    return buf[start : start + n].transpose(0, 1) if layout == "token_major" else buf[:, start : start + n]


def _check_scores(lens_q, lens_kv, packed, stor, geom, mask, layout, stats, skip, stats_log2=False):
    """score_max = scale * max_j s_j and score_sum_exp = sum_j exp(scale * s_j - score_max) per row, at the Stats origins,
    in natural units whatever ``stats_log2``; a row without a visible key holds (-inf, 0). The gaps and tails keep their
    sentinel."""
    h_q, h_kv = stor["o"].shape[1], packed["k"].shape[1]
    scale = 1.0 / math.sqrt(packed["q"].shape[-1])
    rows = stor["score_max"].shape[0 if layout == "token_major" else 1]
    live = torch.zeros(rows, dtype=torch.bool, device=stor["o"].device)
    cu_q = cu_k = 0
    for i, (nq, nkv) in enumerate(zip(lens_q, lens_kv)):
        st0 = geom["stats"][0][i]
        live[st0 : st0 + nq] = True
        if i not in skip and nq:
            qb = packed["q"][cu_q : cu_q + nq].float().permute(1, 0, 2)
            kb = packed["k"][cu_k : cu_k + nkv].float().permute(1, 0, 2).repeat_interleave(h_q // h_kv, 0)
            sc = qb @ kb.transpose(-1, -2) * scale
            rows_i = torch.arange(nq, device=sc.device)[:, None]
            cols = torch.arange(nkv, device=sc.device)[None, :]
            if mask == "causal":
                sc = sc.masked_fill(cols > rows_i, float("-inf"))
            elif mask == "causal_br":
                sc = sc.masked_fill(cols > rows_i + (nkv - nq), float("-inf"))
            ref_max = sc.amax(-1) if nkv else torch.full(sc.shape[:-1], float("-inf"), device=sc.device)
            keyless = torch.isneginf(ref_max)
            ref_sum = torch.exp(sc - ref_max.masked_fill(keyless, 0.0)[..., None]).sum(-1)
            got_max = _score_rows(stor["score_max"], layout, st0, nq)
            got_sum = _score_rows(stor["score_sum_exp"], layout, st0, nq)
            torch.testing.assert_close(got_max, ref_max, atol=3e-2, rtol=0, msg=f"score_max of sequence {i}")
            torch.testing.assert_close(got_sum, ref_sum, atol=0, rtol=5e-2, msg=f"score_sum_exp of sequence {i}")
            if stats is not None:
                lse = _score_rows(stor["stats"], stats, st0, nq)
                want = (got_max + torch.log(got_sum)) * (math.log2(math.e) if stats_log2 else 1.0)
                torch.testing.assert_close(lse, want, atol=1e-4, rtol=1e-4, msg=f"Stats of sequence {i}")
        cu_q += nq
        cu_k += nkv
    for name in ("score_max", "score_sum_exp"):
        dead = stor[name][~live] if layout == "token_major" else stor[name][:, ~live]
        assert (dead == _SENTINEL).all(), f"a gap or tail row of {name} was written"


_LENS_Q = [130, 64, 7]
_LENS_KV = [130, 200, 7]


@pytest.mark.parametrize(
    "pads",
    [
        pytest.param({"q": [5, 0, 9], "o": [5, 0, 9], "k": [3, 11, 0], "v": [3, 11, 0]}, id="te-padded"),
        pytest.param({"q": [0, 17, 1], "o": [4, 4, 4], "k": [0, 0, 0], "v": [8, 0, 2]}, id="per-port"),
        pytest.param({"k": [64, 1, 64], "v": [64, 1, 64]}, id="kv-only"),
    ],
)
@pytest.mark.parametrize("units", ["elements", "tokens"])
def test_sm90_thd_reads_ragged_offsets(pads, units):
    packed, stor, geom = _run_padded(_LENS_Q, _LENS_KV, pads, units=units, gap="finite")
    _check(_LENS_Q, _LENS_KV, packed, stor, geom, "none")


@pytest.mark.parametrize("mask", ["causal", "causal_br"])
def test_sm90_thd_ragged_offsets_masked(mask):
    pads = {"q": [5, 0, 9], "o": [5, 0, 9], "k": [3, 11, 0], "v": [3, 11, 0]}
    packed, stor, geom = _run_padded(_LENS_Q, _LENS_KV, pads, h_q=4, h_kv=2, mask=mask, dtype=torch.bfloat16, seed=1, gap="finite")
    _check(_LENS_Q, _LENS_KV, packed, stor, geom, mask)


def test_sm90_thd_gap_rows_never_reach_the_output():
    """NaN in the gaps: a K/V tile that reads past a sequence end into its gap poisons that sequence."""
    pads = {"q": [5, 0, 9], "o": [5, 0, 9], "k": [3, 11, 0], "v": [3, 11, 0]}
    packed, stor, geom = _run_padded(_LENS_Q, _LENS_KV, pads, gap="nan")
    _check(_LENS_Q, _LENS_KV, packed, stor, geom, "none")


def test_sm90_thd_packed_offsets_unchanged():
    """Offsets equal to prefix(lengths): the packed layout every existing caller binds."""
    packed, stor, geom = _run_padded(_LENS_Q, _LENS_KV, {})
    _check(_LENS_Q, _LENS_KV, packed, stor, geom, "none")


@pytest.mark.parametrize("stats", ["token_major", "head_major"])
@pytest.mark.parametrize("units", ["elements", "tokens"])
def test_sm90_thd_stats_read_their_own_offsets(stats, units):
    """Stats rows land at the Stats port's own origins, which may differ from O's."""
    pads = {"q": [5, 0, 9], "o": [5, 0, 9], "k": [3, 11, 0], "v": [3, 11, 0], "stats": [2, 7, 0]}
    packed, stor, geom = _run_padded(_LENS_Q, _LENS_KV, pads, units=units, gap="nan", stats=stats)
    _check(_LENS_Q, _LENS_KV, packed, stor, geom, "none", stats=stats)


@pytest.mark.parametrize("with_stats", [False, True], ids=["scores-only", "with-stats"])
@pytest.mark.parametrize("layout", ["token_major", "head_major"])
@pytest.mark.parametrize("units", ["elements", "tokens"])
def test_sm90_thd_score_outputs_read_the_stats_offsets(layout, units, with_stats):
    """score_max / score_sum_exp land at the Stats port's origins in both packed layouts, with or without Stats."""
    pads = {"q": [5, 0, 9], "o": [5, 0, 9], "k": [3, 11, 0], "v": [3, 11, 0], "stats": [2, 7, 0]}
    stats = layout if with_stats else None
    packed, stor, geom = _run_padded(_LENS_Q, _LENS_KV, pads, units=units, gap="nan", stats=stats, scores=layout)
    _check(_LENS_Q, _LENS_KV, packed, stor, geom, "none", stats=stats, scores=layout)


@pytest.mark.parametrize("mask", ["causal", "causal_br"])
def test_sm90_thd_score_outputs_masked(mask):
    """Causal bands, GQA and bf16: the rows' maxima and sums see only the visible keys."""
    pads = {"q": [5, 0, 9], "o": [5, 0, 9], "k": [3, 11, 0], "v": [3, 11, 0], "stats": [2, 7, 0]}
    packed, stor, geom = _run_padded(
        _LENS_Q, _LENS_KV, pads, h_q=4, h_kv=2, mask=mask, dtype=torch.bfloat16, seed=1, gap="nan", stats="token_major", scores="token_major"
    )
    _check(_LENS_Q, _LENS_KV, packed, stor, geom, mask, stats="token_major", scores="token_major")


@pytest.mark.parametrize("d", [_D, 128, 192])
def test_sm90_thd_score_outputs_keyless_rows(d):
    """Rows without a visible key (bottom-right causal with more queries than keys, and a sequence with no keys)
    store score_max = -inf and score_sum_exp = 0, and Stats stays score_max + ln(score_sum_exp)."""
    lens_q, lens_kv = [130, 64, 7], [130, 20, 0]
    pads = {"q": [5, 0, 9], "o": [5, 0, 9], "k": [3, 11, 0], "v": [3, 11, 0], "stats": [2, 7, 0]}
    packed, stor, geom = _run_padded(
        lens_q,
        lens_kv,
        pads,
        mask="causal_br",
        gap="nan",
        stats="token_major",
        scores="token_major",
        multi_q=d != _D,
        d_qk=d,
        d_v=128 if d == 192 else d,
    )
    assert torch.isneginf(_score_rows(stor["score_max"], "token_major", geom["stats"][0][1], 44)).all()
    _check(lens_q, lens_kv, packed, stor, geom, "causal_br", stats="token_major", scores="token_major")


def test_sm90_thd_score_outputs_reporter_dims_base2_stats():
    """The #3085 graph class: d_qk 192 / d_v 128, bf16, causal, with base-2 Stats; the score outputs stay in natural units."""
    pads = {"q": [5, 0, 9], "o": [5, 0, 9], "k": [3, 11, 0], "v": [3, 11, 0], "stats": [2, 7, 0]}
    kw = dict(h_q=4, h_kv=4, mask="causal", dtype=torch.bfloat16, gap="nan", stats="token_major", scores="token_major", stats_log2=True)
    packed, stor, geom = _run_padded(_LENS_Q, _LENS_Q, pads, d_qk=192, d_v=128, **kw)
    _check(_LENS_Q, _LENS_Q, packed, stor, geom, "causal", stats="token_major", scores="token_major", stats_log2=True)


@pytest.mark.parametrize("units", ["elements", "tokens"])
def test_sm90_thd_int32_offsets(units):
    pads = {"q": [0, 17, 1], "o": [4, 4, 4], "k": [0, 0, 0], "v": [8, 0, 2]}
    packed, stor, geom = _run_padded(_LENS_Q, _LENS_KV, pads, units=units, offset_dtype=torch.int32, gap="nan")
    _check(_LENS_Q, _LENS_KV, packed, stor, geom, "none")


def test_sm90_thd_single_padded_sequence():
    """B = 1 takes the setup's single-writer path; a leading gap still moves every port."""
    lead = {"q": 3, "o": 6, "k": 9, "v": 1, "stats": 4}
    packed, stor, geom = _run_padded([77], [150], {}, gap="nan", stats="token_major", lead=lead)
    _check([77], [150], packed, stor, geom, "none", stats="token_major")


def test_sm90_thd_many_padded_sequences():
    """B = 40 (more sequences than the setup's map-writing warps and a prefix warp's lanes),
    random gaps on every port, empty Q sequences, GQA, causal, NaN gaps."""
    gen = torch.Generator().manual_seed(7)
    b = 40
    lens_q = torch.randint(0, 70, (b,), generator=gen).tolist()
    lens_kv = [max(n, 1) + int(x) for n, x in zip(lens_q, torch.randint(0, 30, (b,), generator=gen))]
    pads = {port: torch.randint(0, 10, (b,), generator=gen).tolist() for port in ("q", "k", "v", "o")}
    packed, stor, geom = _run_padded(lens_q, lens_kv, pads, h_q=4, h_kv=2, mask="causal_br", dtype=torch.bfloat16, gap="nan")
    _check(lens_q, lens_kv, packed, stor, geom, "causal_br")


def test_sm90_thd_offset_past_the_buffer_stays_inside_it():
    """A K/V offset past its buffer is clamped into it: the launch completes, the other
    sequences are exact, and nothing outside O's sequences is written."""
    pads = {"q": [5, 0, 9], "o": [5, 0, 9], "k": [3, 11, 0], "v": [3, 11, 0]}

    def far(port, vals):
        return vals[:2] + [10**7] + vals[3:] if port in ("k", "v") else vals

    packed, stor, geom = _run_padded(_LENS_Q, _LENS_KV, pads, gap="nan", edit_offsets=far)
    _check(_LENS_Q, _LENS_KV, packed, stor, geom, "none", skip=(2,))
    torch.cuda.synchronize()


def test_sm90_thd_cuda_graph_replay_reads_new_offsets():
    """TE replays one captured graph while ``cu_seqlens_padded`` changes every step: a replay
    reads the offsets and lengths bound at replay time, not the capture's."""
    pads_a = {"q": [5, 0, 9], "o": [5, 0, 9], "k": [3, 11, 0], "v": [3, 11, 0], "stats": [2, 7, 0]}
    packed, stor, geom, h = _run_padded_full(_LENS_Q, _LENS_KV, pads_a, gap="nan", stats="token_major", slack=96, handles=True)
    _check(_LENS_Q, _LENS_KV, packed, stor, geom, "none", stats="token_major")
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            h.g.execute(h.vp, h.workspace)

        def replay():
            stor["o"].fill_(_SENTINEL)
            stor["stats"].fill_(_SENTINEL)
            graph.replay()
            torch.cuda.synchronize()

        replay()
        _check(_LENS_Q, _LENS_KV, packed, stor, geom, "none", stats="token_major")

        # A new step: other lengths, other gaps, the same buffers rewritten in place.
        lens_q, lens_kv = [64, 130, 30], [100, 7, 200]
        pads_b = {"q": [0, 33, 2], "o": [12, 0, 1], "k": [40, 0, 5], "v": [0, 9, 9], "stats": [0, 3, 30]}
        geom_b = {port: _starts(lens_q if port in ("q", "o", "stats") else lens_kv, pads_b[port]) for port in pads_b}
        gen = torch.Generator(device="cuda").manual_seed(3)
        packed_b = {}
        for port in ("q", "k", "v"):
            lens = lens_q if port == "q" else lens_kv
            packed_b[port] = torch.randn(sum(lens), stor[port].shape[1], _D, generator=gen, device="cuda", dtype=stor[port].dtype)
            assert geom_b[port][1] <= stor[port].shape[0]
            stor[port].fill_(float("nan"))
            cu = 0
            for start, n in zip(geom_b[port][0], lens):
                stor[port][start : start + n] = packed_b[port][cu : cu + n]
                cu += n
        for port, ro in h.ro.items():
            ro.copy_((torch.tensor(geom_b[port][0] + [geom_b[port][1]], device="cuda") * h.ts[port]).view_as(ro))
        h.slq.copy_(torch.tensor(lens_q, dtype=torch.int32, device="cuda").view_as(h.slq))
        h.slk.copy_(torch.tensor(lens_kv, dtype=torch.int32, device="cuda").view_as(h.slk))
        replay()
        _check(lens_q, lens_kv, packed_b, stor, geom_b, "none", stats="token_major")
    finally:
        graph.reset()


@pytest.mark.parametrize(
    "d,dv,mask,sink,scores",
    [(256, 256, "swa_br", True, None), (192, 128, "band_swa", False, None), (64, 64, "band_br", True, None), (128, 128, "causal", False, "head_major")],
)
def test_sm90_multi_q_thd_padded(d, dv, mask, sink, scores):
    """Partial tiles, distinct origins, NaN gaps and an optional score-only binding."""
    q, kv = [385, 77, 13], [421, 302, 96]
    pads = {"q": [5, 3, 9], "k": [7, 13, 0], "v": [3, 11, 0], "o": [9, 0, 9], "stats": [2, 7, 0]}
    stats = None if scores else "token_major"
    packed, stor, geom, bound = _run_padded_full(
        q, kv, pads, h_q=4, h_kv=2, d_qk=d, d_v=dv, multi_q=True, dtype=torch.bfloat16, mask=mask, stats=stats, sink=sink, scores=scores, handles=True
    )
    _check(q, kv, packed, stor, geom, mask, stats=stats, scores=scores, sinks=bound.sink)


def test_sm90_multi_q_runtime_scale():
    """Change the sign and magnitude on one compiled graph with an empty sequence."""
    lens = [131, 0, 19]
    packed, stor, geom, bound = _run_padded_full(lens, lens, {}, d_qk=128, multi_q=True, stats="token_major", runtime_scale=True, handles=True, packed_kv=True)
    for scale in (0.125, -0.25, 0.0):
        bound.scale.fill_(scale)
        bound.g.execute(bound.vp, bound.workspace)
        start = 0
        for count in lens:
            if count:
                sl = slice(start, start + count)
                q, k, v = (packed[p][sl].transpose(0, 1).double() for p in ("q", "k", "v"))
                scores = (q @ k.transpose(-2, -1)) * scale
                torch.testing.assert_close(stor["o"][sl].transpose(0, 1).double(), torch.softmax(scores, -1) @ v, atol=2e-2, rtol=2e-2)
                torch.testing.assert_close(stor["stats"][sl].t().double(), torch.logsumexp(scores, -1), atol=1e-3, rtol=1e-4)
            start += count


def test_sm90_thd_cuda_graph_compact_and_gapped_kv_transition():
    """A captured multi-Q graph with B > 8 switches in place between gapped, aligned-compact, and unaligned-NaN-neighbor K/V."""
    from cudnn.frost.tile_dsl.thd import TENSOR_MAP_QWORDS, THD_MAPS_OFF

    lens_q = [128, 128, 0] + [128] * 6 + [63]
    lens_kv = [256, 128, 0] + [128] * 6 + [95]
    pads = {port: [4, 7, 3] + [5] * 7 for port in ("q", "k", "v", "o", "stats")}
    packed, stor, geom, h = _run_padded_full(
        lens_q,
        lens_kv,
        pads,
        h_q=4,
        h_kv=2,
        multi_q=True,
        d_qk=128,
        d_v=128,
        mask="causal_br",
        dtype=torch.bfloat16,
        gap="nan",
        stats="token_major",
        slack=96,
        handles=True,
    )
    _check(lens_q, lens_kv, packed, stor, geom, "causal_br", stats="token_major")
    b = len(lens_q)
    flag_off = THD_MAPS_OFF(b) * 4 + b * TENSOR_MAP_QWORDS * 8
    orig_o, orig_stats = stor["o"].clone(), stor["stats"].clone()
    orig_k, orig_v = stor["k"].clone(), stor["v"].clone()
    orig_rok, orig_rov = h.ro["k"].clone(), h.ro["v"].clone()
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            h.g.execute(h.vp, h.workspace)

        # 1. Switch in place to compact K/V with tile-aligned nonfinal sequences and NaN capacity tail -> compact_kv == 1.
        total_kv = sum(lens_kv)
        cu_kv = [0] + torch.tensor(lens_kv).cumsum(0).tolist()
        stor["k"].fill_(float("nan"))
        stor["v"].fill_(float("nan"))
        stor["k"][:total_kv].copy_(packed["k"])
        stor["v"][:total_kv].copy_(packed["v"])
        h.ro["k"].copy_((torch.tensor(cu_kv, device="cuda") * h.ts["k"]).view_as(h.ro["k"]))
        h.ro["v"].copy_((torch.tensor(cu_kv, device="cuda") * h.ts["v"]).view_as(h.ro["v"]))
        stor["o"].fill_(_SENTINEL)
        stor["stats"].fill_(_SENTINEL)
        graph.replay()
        torch.cuda.synchronize()
        assert int(h.workspace[flag_off : flag_off + 8].view(torch.int64).item()) == 1
        geom_compact = {**geom, "k": (cu_kv[:-1], total_kv), "v": (cu_kv[:-1], total_kv)}
        _check(lens_q, lens_kv, packed, stor, geom_compact, "causal_br", stats="token_major")

        # 2. Switch in place to unaligned nonfinal KV where a queryless neighbor holds NaN V -> compact_kv == 0, no NaN leak.
        lens_kv_unaligned = [64, 64, 64] + [128] * 6 + [95]
        cu_kv_u = [0] + torch.tensor(lens_kv_unaligned).cumsum(0).tolist()
        total_u = cu_kv_u[-1]
        packed_u_k = torch.randn_like(packed["k"][:total_u])
        packed_u_v = torch.randn_like(packed["v"][:total_u])
        packed_u_v[cu_kv_u[2] : cu_kv_u[3]].fill_(float("nan"))  # Queryless sequence 2 holds NaN V!
        stor["k"].fill_(float("nan"))
        stor["v"].fill_(float("nan"))
        stor["k"][:total_u].copy_(packed_u_k)
        stor["v"][:total_u].copy_(packed_u_v)
        h.slk.copy_(torch.tensor(lens_kv_unaligned, dtype=torch.int32, device="cuda").view_as(h.slk))
        h.ro["k"].copy_((torch.tensor(cu_kv_u, device="cuda") * h.ts["k"]).view_as(h.ro["k"]))
        h.ro["v"].copy_((torch.tensor(cu_kv_u, device="cuda") * h.ts["v"]).view_as(h.ro["v"]))
        stor["o"].fill_(_SENTINEL)
        stor["stats"].fill_(_SENTINEL)
        graph.replay()
        torch.cuda.synchronize()
        assert int(h.workspace[flag_off : flag_off + 8].view(torch.int64).item()) == 0
        geom_u = {**geom, "k": (cu_kv_u[:-1], total_u), "v": (cu_kv_u[:-1], total_u)}
        _check(lens_q, lens_kv_unaligned, {**packed, "k": packed_u_k, "v": packed_u_v}, stor, geom_u, "causal_br", stats="token_major")

        # 3. Restore gapped layout in place -> exact match.
        stor["k"].copy_(orig_k)
        stor["v"].copy_(orig_v)
        h.slk.copy_(torch.tensor(lens_kv, dtype=torch.int32, device="cuda").view_as(h.slk))
        h.ro["k"].copy_(orig_rok)
        h.ro["v"].copy_(orig_rov)
        stor["o"].fill_(_SENTINEL)
        stor["stats"].fill_(_SENTINEL)
        graph.replay()
        torch.cuda.synchronize()
        _check(lens_q, lens_kv, packed, stor, geom, "causal_br", stats="token_major")
        assert torch.equal(stor["o"].contiguous().view(torch.uint8), orig_o.contiguous().view(torch.uint8))
        assert torch.equal(stor["stats"].contiguous().view(torch.uint8), orig_stats.contiguous().view(torch.uint8))
    finally:
        graph.reset()


def _check_packed_mla_scores(stor, geom, q_lens, kv_lens, scores, starts, scale, *, causal=False):
    expected = {name: torch.full_like(t, _SENTINEL, dtype=torch.float64) for name, t in scores.items()}
    for nq, nk, q0, k0, m0 in zip(q_lens, kv_lens, geom["q"][0], geom["k"][0], starts, strict=True):
        q = stor["q"][q0 : q0 + nq].double().transpose(0, 1)
        k = stor["k"][k0 : k0 + nk].double().permute(1, 2, 0)
        logits = (q @ k) * scale
        if causal:
            logits.masked_fill_(torch.ones((nq, nk), dtype=torch.bool, device=q.device).triu(1), -torch.inf)
        peak = logits.amax(-1) if nk else torch.full(logits.shape[:2], -torch.inf, device=q.device)
        if "score_max" in scores:
            expected["score_max"][m0 : m0 + nq] = peak.T
        if "score_sum_exp" in scores:
            expected["score_sum_exp"][m0 : m0 + nq] = (logits - peak.unsqueeze(-1)).exp().sum(-1).T
    for name, ref in expected.items():
        torch.testing.assert_close(scores[name].double(), ref, atol=1e-5, rtol=1e-5)
        assert (scores[name][ref == _SENTINEL] == _SENTINEL).all()


_MAX = ("score_max",)
_BOTH = ("score_max", "score_sum_exp")


@pytest.mark.parametrize(
    ("packing", "dtype", "scale", "heads", "ports"),
    [
        ("token_major", torch.bfloat16, 0.125, 2, _MAX),
        ("head_major", torch.float16, -0.125, 2, _MAX),
        ("token_major", torch.bfloat16, 0.125, 128, _MAX),
        ("head_major", torch.float16, -0.125, 2, _BOTH),
        ("token_major", torch.bfloat16, 0.125, 128, _BOTH),
        ("token_major", torch.bfloat16, 0.0, 2, ("score_sum_exp",)),
    ],
)
def test_sm90_thd_mla_score_max_replay(packing, dtype, scale, heads, ports):
    # Q, O and the score outputs have independent origins.
    q_lengths, kv_lengths = [71, 37, 5], [85, 23, 0]
    pads = {"q": [2, 0, 1], "k": [5, 3, 0], "v": [0, 7, 0], "o": [6, 2, 0], "stats": [9, 3, 0]}
    _, stor, geom, h = _run_padded_full(
        q_lengths,
        kv_lengths,
        pads,
        h_q=heads,
        h_kv=heads,
        dtype=dtype,
        scores=packing,
        score_ports=ports,
        d_qk=192,
        d_v=128,
        scale=scale,
        slack=24,
        handles=True,
    )
    scores = {name: stor[name] if packing == "token_major" else stor[name].T for name in ports}

    starts = geom["stats"][0]
    _check_packed_mla_scores(stor, geom, q_lengths, kv_lengths, scores, starts, scale)
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            h.g.execute(h.vp, h.workspace)
        # Change lengths and only the score outputs' physical offsets in-place after capture.
        q_lengths, kv_lengths = [65, 9, 5], [17, 21, 0]
        new_starts = [x + 4 for x in starts]
        h.slq.copy_(torch.tensor(q_lengths, device="cuda").view_as(h.slq))
        h.slk.copy_(torch.tensor(kv_lengths, device="cuda").view_as(h.slk))
        offsets = h.ro["stats"]
        offsets.copy_((torch.tensor(new_starts + [geom["stats"][1] + 4], device="cuda") * h.ts["stats"]).view_as(offsets))
        outputs = {"O": stor["o"], **scores}
        for tensor in outputs.values():
            tensor.fill_(_SENTINEL)
        graph.replay()
        _check_packed_mla_scores(stor, geom, q_lengths, kv_lengths, scores, new_starts, scale)
        previous = snapshot(outputs, allowed_inf={"score_max": -torch.inf})
        # Poison just the live rows. Gaps retain their sentinel for the full-buffer comparison.
        for n, o0, m0 in zip(q_lengths, geom["o"][0], new_starts, strict=True):
            stor["o"][o0 : o0 + n].fill_(float("nan"))
            for tensor in scores.values():
                tensor[m0 : m0 + n].fill_(float("nan"))
        graph.replay()
        assert_bitwise(outputs, previous, "packed MLA fixed-input replay")
    finally:
        graph.reset()


@pytest.mark.parametrize(
    ("heads", "ports", "stats"),
    [(3, _MAX, None), (32, _MAX, None), (128, _MAX, None), (4, _BOTH, None), (128, _BOTH, None), (4, ("score_sum_exp",), None), (4, _BOTH, "token_major")],
)
def test_sm90_packed_mla_causal_tile_order(heads, ports, stats):
    from cudnn.frost.tile_dsl.constants import SCHED_LPT, SCHED_NATURAL

    # Unequal lengths, partial tiles and a zero-Q sequence. Padded gaps also catch writes by idle CTAs.
    args = ([89, 0, 131], [97, 5, 80], {"q": [0, 8, 2], "o": [4, 2, 11], "stats": [2, 12, 1]})

    options = dict(h_q=heads, h_kv=heads, mask="causal", stats=stats, scores="token_major", score_ports=ports, d_qk=192, d_v=128)
    packed, natural, geom = _run_padded(*args, **options, sched_policy=SCHED_NATURAL)
    _check(args[0], args[1], packed, natural, geom, "causal", stats=stats)
    scores = {name: natural[name] for name in ports}
    _check_packed_mla_scores(natural, geom, args[0], args[1], scores, geom["stats"][0], 1.0 / math.sqrt(packed["q"].size(-1)), causal=True)
    expected = snapshot({name: natural[name] for name in ("o", *ports, "stats") if name in natural})
    _, lpt, _ = _run_padded(*args, **options, sched_policy=SCHED_LPT, inputs=packed)
    assert_bitwise({port: lpt[port] for port in expected}, expected, "packed MLA NATURAL vs LPT")
