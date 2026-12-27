# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Frontend integration for the SM80 (A100) FROST SDPA engines
(``sdpa_fwd_prefill_sm80`` / ``sdpa_bwd_sm80``): registration, probe
eligibility/rejection, and graph-level forward + backward end-to-end against
a torch reference.  The end-to-end tests need an SM80 device (they run on the
Ampere leg of the frost CI job); registration/probe tests run anywhere."""

from __future__ import annotations

import dataclasses
import math
import types
import pytest
import torch

import cudnn
import cudnn.sdpa  # noqa: F401 — the SM80 capability tables live here
from cudnn.engines import MANIFEST, is_python_engine
from frost_test_utils import SM80_BWD_OWNERS, half_engine_names, select_engine, sm80_owner

from cudnn.sdpa import graph_analyzer as ga
from cudnn.sdpa.bwd import engines as engines_bwd_sm80
from cudnn.sdpa.fwd import engines as engines_fwd

_FWD = "sdpa_fwd_prefill_sm80"
_BWD = "sdpa_bwd_sm80"
_BWD_SPEC = next(sp for sp in engines_bwd_sm80.ENGINE_SPECS if sp.name == _BWD)


def _fwd_caps(facts):
    return next(sp for sp in engines_fwd.ENGINE_SPECS if sp.name == sm80_owner(facts.d_qk, facts.d_v, facts)).capabilities


def _is_sm80() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability(torch.cuda.current_device()) == (8, 0)


_SM80 = pytest.mark.skipif(not _is_sm80(), reason="needs an SM80 (A100) GPU")
_SM8X = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.get_device_capability(torch.cuda.current_device()) in ((8, 0), (8, 6), (8, 9))),
    reason="needs a cc 8.0 / 8.6 / 8.9 GPU (the SM80 row's parts)",
)


def _has_supported_cutedsl() -> bool:
    """Rule 7 (python/cudnn/AGENTS.md): skip below CUTEDSL_MIN_VERSION instead of
    failing inside the DSL when the kernel module loads."""
    from cudnn.frost.buffers import cutedsl_state, cutedsl_too_old

    installed, version = cutedsl_state()
    return bool(installed) and not cutedsl_too_old(version)


pytestmark = pytest.mark.skipif(not _has_supported_cutedsl(), reason="requires nvidia-cutlass-dsl at or above cudnn.frost.buffers.CUTEDSL_MIN_VERSION")

B, H, S, D = 2, 4, 512, 128
_HALF = cudnn.data_type.HALF
_SCALE = 1.0 / math.sqrt(D)


def _bshd_stride(b, h, s, d):
    return (s * h * d, d, h * d, 1)


def _buf(d=D):
    return torch.randn(B, S, H, d, dtype=torch.float16, device="cuda").permute(0, 2, 1, 3)


def _build_fwd_graph(*, d=D, stats_stride=None, **sdpa_kwargs):
    g = cudnn.pygraph(io_data_type=_HALF, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    st = _bshd_stride(B, H, S, d)
    q = g.tensor(name="q", dim=(B, H, S, d), stride=st, data_type=_HALF)
    k = g.tensor(name="k", dim=(B, H, S, d), stride=st, data_type=_HALF)
    v = g.tensor(name="v", dim=(B, H, S, d), stride=st, data_type=_HALF)
    o, stats = g.sdpa(q=q, k=k, v=v, attn_scale=1.0 / math.sqrt(d), use_causal_mask=True, generate_stats=True, **sdpa_kwargs)
    o.set_output(True).set_dim((B, H, S, d)).set_stride(st).set_data_type(_HALF)
    stats.set_output(True).set_data_type(cudnn.data_type.FLOAT)
    if stats_stride is not None:
        stats.set_dim((B, H, S, 1)).set_stride(stats_stride)
    return g, q, k, v, o, stats


def _ws(g):
    """The graph's carved-scratch workspace (issue #514): a non-zero
    workspace_bytes executor carves from the caller's buffer."""
    n = g.get_workspace_size()
    return torch.empty(n, dtype=torch.uint8, device="cuda") if n else None


def _native_then_pin(g, engine):
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    select_engine(g, engine)
    g.check_support()
    g.build_plans()


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_sm80_engines_registered():
    from cudnn.sdpa.bwd.engine import FrostSdpaBwdEngines
    from cudnn.sdpa.fwd.engine import FrostSdpaFwdEngines

    fwd_row = next(r for r in MANIFEST if r.factory == "FrostSdpaFwdEngines")
    bwd_row = next(r for r in MANIFEST if r.factory == "FrostSdpaBwdEngines")
    fwd_ids = fwd_row.offered_ids()
    bwd_ids = bwd_row.offered_ids()
    assert _FWD in fwd_ids and _BWD in bwd_ids  # opt-in fixture enables them
    fwd = {e.name: e for e in FrostSdpaFwdEngines(fwd_ids)}
    bwd = {e.name: e for e in FrostSdpaBwdEngines(bwd_ids)}
    assert _FWD in fwd and fwd_row.owns(fwd[_FWD].engine_id)
    assert _BWD in bwd and bwd_row.owns(bwd[_BWD].engine_id)
    assert is_python_engine(fwd[_FWD].engine_id) and is_python_engine(bwd[_BWD].engine_id)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_probe_rejects_unsupported_features():
    """A dropout graph must leave the SM80 forward engine ineligible for a
    feature (not an arch) reason — normalize device_cc so this runs anywhere."""
    g = cudnn.pygraph(io_data_type=_HALF, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    st = _bshd_stride(B, H, S, D)
    q = g.tensor(name="q", dim=(B, H, S, D), stride=st, data_type=_HALF)
    k = g.tensor(name="k", dim=(B, H, S, D), stride=st, data_type=_HALF)
    v = g.tensor(name="v", dim=(B, H, S, D), stride=st, data_type=_HALF)
    seed = g.tensor(name="seed", dim=(1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT64)
    offset = g.tensor(name="offset", dim=(1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT64)
    o, _ = g.sdpa(q=q, k=k, v=v, generate_stats=False, dropout=(0.1, seed, offset))
    o.set_output(True).set_data_type(_HALF)

    facts = ga.analyze(g)
    assert facts is not None and not facts.invalid
    assert facts.has_dropout
    facts = dataclasses.replace(facts, device_cc=(8, 0))
    reason = engines_fwd.mismatch(_fwd_caps(facts), facts)
    assert reason is not None and "dropout" in reason


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_direction_cross_rejection():
    """The fwd engine must reject sdpa_backward graphs and vice versa."""
    g, *_ = _build_fwd_graph()
    facts = dataclasses.replace(ga.analyze(g), device_cc=(8, 0))
    assert engines_fwd.mismatch(_fwd_caps(facts), facts) is None
    assert "sdpa_backward" in engines_bwd_sm80.mismatch(_BWD_SPEC.capabilities, facts)


_FP8_KV = [cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2]


def _fp8_kv_decode_graph(kv_dtype, b=2, h_q=8, h_kv=2, s_kv=1024, d=D):
    g = cudnn.pygraph(io_data_type=cudnn.data_type.BFLOAT16, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    q = g.tensor(name="q", dim=(b, h_q, 1, d), stride=(h_q * d, d, h_q * d, 1), data_type=cudnn.data_type.BFLOAT16)
    k = g.tensor(name="k", dim=(b, h_kv, s_kv, d), stride=_bshd_stride(b, h_kv, s_kv, d), data_type=kv_dtype)
    v = g.tensor(name="v", dim=(b, h_kv, s_kv, d), stride=_bshd_stride(b, h_kv, s_kv, d), data_type=kv_dtype)
    o, _ = g.sdpa(q=q, k=k, v=v, attn_scale=1.0 / math.sqrt(d), generate_stats=False)
    o.set_output(True).set_dim((b, h_q, 1, d)).set_stride((h_q * d, d, h_q * d, 1)).set_data_type(cudnn.data_type.BFLOAT16)
    return g


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("kv_dtype", _FP8_KV, ids=["e4m3", "e5m2"])
def test_fp8_kv_sm8x_rows_decline_alike(kv_dtype):
    """Outside the FP8 K/V head dims every SM8x forward row declines for the missing FP8 path, not for its head-dim envelope."""
    facts = dataclasses.replace(ga.analyze(_fp8_kv_decode_graph(kv_dtype, d=256)), device_cc=(8, 0))
    rows = [sp for sp in engines_fwd.ENGINE_SPECS if sp.capabilities.sm_hi < 90]
    assert rows
    for sp in rows:
        assert "has no FP8 attention path" in engines_fwd.mismatch(sp.capabilities, facts), sp.name


@_SM80
@pytest.mark.L0
@pytest.mark.parametrize("kv_dtype", _FP8_KV, ids=["e4m3", "e5m2"])
def test_fp8_kv_no_plan_names_sm80_first(kv_dtype):
    g = _fp8_kv_decode_graph(kv_dtype, d=256)
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="has no FP8 attention path") as info:
        g.validate()
        g.build_operation_graph()
        g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
        g.check_support()
        g.build_plans()
    message = str(info.value)
    # Other architectures' rows are listed after this device's reasons.
    assert message.index("has no FP8 attention path") < message.index("current device is")


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("d", [64, 128])
def test_fp8_kv_served_by_owner_row(d):
    facts = dataclasses.replace(ga.analyze(_fp8_kv_decode_graph(cudnn.data_type.FP8_E4M3, d=d)), device_cc=(8, 0))
    assert engines_fwd.mismatch(_fwd_caps(facts), facts) is None


_TORCH_FP8 = {cudnn.data_type.FP8_E4M3: torch.float8_e4m3fn, cudnn.data_type.FP8_E5M2: torch.float8_e5m2}
_TORCH_IO = {torch.bfloat16: cudnn.data_type.BFLOAT16, torch.float16: _HALF}


def _run_fp8_kv(q, k, v, lk, table, s_kv, descale=None, plan=None, attn_scale=None, knobs=None):
    """Run the SM80 owner's plan (or the plan named ``plan``) over BSHD Q with dense or paged K/V; returns (O, Stats, plan name).
    ``knobs`` ({knob name: value}) overrides the chosen plan's knobs."""
    d = q.shape[-1]
    lq = torch.full((q.shape[0], 1, 1, 1), q.shape[2], dtype=torch.int32, device="cuda")

    def build():
        g = cudnn.pygraph(io_data_type=_TORCH_IO[q.dtype], intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
        tq, tk, tv, tlq, tlk = (g.tensor_like(x) for x in (q, k, v, lq, lk))
        for t, x in ((tk, k), (tv, v)):
            t.set_data_type(next((c for c, td in _TORCH_FP8.items() if td == x.dtype), _TORCH_IO.get(x.dtype)))
        kw, pack = {}, {tq: q, tk: k, tv: v, tlq: lq, tlk: lk}
        if table is not None:
            tt = g.tensor_like(table)
            kw = dict(paged_attention_k_table=tt, paged_attention_v_table=tt, paged_attention_max_seq_len_kv=s_kv)
            pack[tt] = table
        for name, value in zip(("descale_k", "descale_v"), descale or ()):
            node = g.tensor(dim=[1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.FLOAT, is_pass_by_value=True)
            kw[name], pack[node] = node, torch.full((1, 1, 1, 1), value, dtype=torch.float32)
        o, stats = g.sdpa(
            q=tq,
            k=tk,
            v=tv,
            generate_stats=True,
            attn_scale=d**-0.5 if attn_scale is None else attn_scale,
            use_causal_mask_bottom_right=True,
            use_padding_mask=True,
            seq_len_q=tlq,
            seq_len_kv=tlk,
            **kw,
        )
        o.set_output(True).set_dim(list(q.shape)).set_stride(list(q.stride()))
        stats.set_output(True).set_data_type(cudnn.data_type.FLOAT)
        g.validate()
        g.build_operation_graph()
        return g, o, stats, pack

    g, o, stats, pack = build()
    g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    g.check_support()
    names = [g.get_plan_name_at_index(i) for i in range(g.get_execution_plan_count())]
    owner = sm80_owner(d, d, types.SimpleNamespace(b=q.shape[0], h_q=q.shape[1], s_q=q.shape[2], has_paged_kv=table is not None))
    index = names.index(plan) if plan is not None else next(i for i, n in enumerate(names) if n.startswith(owner))
    if knobs:
        engine, chosen = g.get_engine_and_knobs_at_index(index)
        chosen = {**chosen, **{getattr(cudnn.knob_type, name): value for name, value in knobs.items()}}
        g, o, stats, pack = build()
        g.create_execution_plan(engine, chosen)
        g.check_support()
        names, index = [g.get_plan_name_at_index(0)], 0
    o_buf = torch.full_like(q, float("nan"))
    stats_buf = torch.full((*q.shape[:3], 1), float("nan"), dtype=torch.float32, device="cuda")
    pack.update({o: o_buf, stats: stats_buf})
    g.build_plan_at_index(index)
    ws = torch.empty(max(g.get_workspace_size_plan_at_index(index), 1), dtype=torch.uint8, device="cuda")
    g.execute_plan_at_index(pack, ws, index=index)
    torch.cuda.synchronize()
    return o_buf, stats_buf, names[index]


def _fp8_kv_inputs(q_dtype, kv_dtype, d, page, s_q, b=2, h_q=8, h_kv=2, s_kv=640):
    gen = torch.Generator(device="cuda").manual_seed(7)
    q = torch.randn(b, s_q, h_q, d, device="cuda", dtype=q_dtype, generator=gen).permute(0, 2, 1, 3)
    if page:
        pages = b * (s_kv // page)
        shape = (pages, h_kv, page, d)
        table = torch.randperm(pages, device="cuda", dtype=torch.int32, generator=gen).view(b, 1, s_kv // page, 1).contiguous()
    else:
        shape, table = (b, h_kv, s_kv, d), None
    k = (torch.randn(shape, device="cuda", generator=gen) * 2).to(_TORCH_FP8[kv_dtype])
    v = torch.randn(shape, device="cuda", generator=gen).to(_TORCH_FP8[kv_dtype])
    lk = torch.tensor([s_kv, s_kv - 77], dtype=torch.int32, device="cuda").view(b, 1, 1, 1)
    return q, k, v, lk, table, s_kv


_FP8_KV_CASES = [
    pytest.param(torch.bfloat16, cudnn.data_type.FP8_E4M3, 128, 0, 4, marks=pytest.mark.L0, id="bf16-e4m3-d128-dense-q4"),
    pytest.param(torch.float16, cudnn.data_type.FP8_E5M2, 64, 16, 1, marks=pytest.mark.L0, id="f16-e5m2-d64-paged-q1"),
] + [
    pytest.param(qt, kt, d, page, s_q, marks=pytest.mark.L1, id=f"{str(qt)[6:]}-{kt.name}-d{d}-p{page}-q{s_q}")
    for qt in (torch.bfloat16, torch.float16)
    for kt in _FP8_KV
    for d in (64, 128)
    for page in (0, 16)
    for s_q in (1, 192)
]


@_SM8X
@pytest.mark.parametrize("q_dtype,kv_dtype,d,page,s_q", _FP8_KV_CASES)
def test_fp8_kv_matches_widened_plan(q_dtype, kv_dtype, d, page, s_q):
    """FP8 K/V is widened exactly to the Q dtype on load: O and Stats bytes equal the same plan over pre-widened K/V."""
    q, k, v, lk, table, s_kv = _fp8_kv_inputs(q_dtype, kv_dtype, d, page, s_q)
    o, stats, plan = _run_fp8_kv(q, k, v, lk, table, s_kv)
    o_ref, stats_ref, _ = _run_fp8_kv(q, k.to(q_dtype), v.to(q_dtype), lk, table, s_kv, plan=plan)
    assert torch.equal(o.view(torch.uint8), o_ref.view(torch.uint8)), plan
    assert torch.equal(stats.view(torch.uint8), stats_ref.view(torch.uint8)), plan


@_SM8X
@pytest.mark.L0
@pytest.mark.parametrize("page", [0, 16], ids=["dense", "paged"])
def test_fp8_kv_descales(page):
    """descale_k scales the logits and descale_v the output (power-of-two scales keep the reference exact)."""
    dk, dv = 0.5, 2.0
    q, k, v, lk, table, s_kv = _fp8_kv_inputs(torch.bfloat16, cudnn.data_type.FP8_E4M3, 128, page, 4)
    o, stats, plan = _run_fp8_kv(q, k, v, lk, table, s_kv, descale=(dk, dv))
    o_ref, stats_ref, _ = _run_fp8_kv(q, (k.float() * dk).to(q.dtype), v.to(q.dtype), lk, table, s_kv, plan=plan)
    torch.testing.assert_close(o.float(), o_ref.float() * dv, rtol=0, atol=2e-2)
    torch.testing.assert_close(stats, stats_ref, rtol=0, atol=1e-4)


@_SM8X
@pytest.mark.L0
@pytest.mark.parametrize("split", [1, 2])
def test_fp8_kv_descale_v_applies_after_split_reduction(split):
    """Each split's partial is the softmax average over its own keys: scaling it by descale_v before the reduction overflows
    the half dtype (2 x 49152 > 65504) although the final O, 2 x 49152 / 2, is finite."""
    d, s_kv = 64, 1024
    q = torch.zeros(1, 1, 1, d, dtype=torch.float16, device="cuda")
    k = torch.zeros(1, 1, s_kv, d, device="cuda").to(torch.float8_e5m2)
    v = torch.zeros(1, 1, s_kv, d, device="cuda")
    v[:, :, : s_kv // 2] = 49152.0
    v = v.to(torch.float8_e5m2)
    lk = torch.full((1, 1, 1, 1), s_kv, dtype=torch.int32, device="cuda")
    o, stats, plan = _run_fp8_kv(q, k, v, lk, None, s_kv, descale=(1.0, 2.0), knobs={"SPLIT_KV": split})
    assert f"SPLIT_KV={split}" in plan, plan
    assert torch.equal(o, torch.full_like(o, 49152.0)), (plan, o.float().unique())
    torch.testing.assert_close(stats, torch.full_like(stats, math.log(s_kv)), rtol=0, atol=1e-4)


@_SM8X
@pytest.mark.L0
@pytest.mark.parametrize(
    "kv_dtype,attn_scale,descale",
    [
        pytest.param(torch.float8_e5m2, 1.0, (math.log(2) / 2, 1.0), id="e5m2-folded-scale-half"),
        pytest.param(torch.float8_e5m2, None, None, id="e5m2"),
        pytest.param(torch.float16, None, None, id="f16"),
    ],
)
def test_query_with_no_visible_key_returns_empty_row(kv_dtype, attn_scale, descale):
    """Bottom-right causal over Q 64 / KV 63 leaves query 0 without a visible key while its tile stays live: that row is
    O = 0 and Stats = -inf, never the average of V over the masked columns."""
    d, s = 64, 64
    q = torch.zeros(1, 1, s, d, dtype=torch.float16, device="cuda")
    k = torch.zeros(1, 1, s, d, device="cuda").to(kv_dtype)
    v = torch.ones(1, 1, s, d, device="cuda").to(kv_dtype)
    lk = torch.full((1, 1, 1, 1), s - 1, dtype=torch.int32, device="cuda")
    o, stats, plan = _run_fp8_kv(q, k, v, lk, None, s, descale=descale, attn_scale=attn_scale)
    assert torch.equal(o[0, 0, 0], torch.zeros_like(o[0, 0, 0])), (plan, o[0, 0, 0].unique())
    assert stats[0, 0, 0, 0].item() == -math.inf, (plan, stats[0, 0, 0, 0].item())
    # Query i > 0 sees keys 0 .. i - 1, all with score 0 and V = 1.
    assert torch.equal(o[0, 0, 1:], torch.ones_like(o[0, 0, 1:])), plan
    visible = torch.arange(1, s, dtype=torch.float32, device="cuda")
    torch.testing.assert_close(stats[0, 0, 1:, 0], visible.log(), rtol=0, atol=1e-4)


@_SM80
@pytest.mark.L0
def test_fwd_engine_end_to_end():
    g, q, k, v, o, stats = _build_fwd_graph()
    _native_then_pin(g, half_engine_names("sm80"))

    torch.manual_seed(0)
    q_buf, k_buf, v_buf = _buf(), _buf(), _buf()
    o_buf = torch.empty_like(q_buf)
    stats_buf = torch.empty(B, H, S, 1, dtype=torch.float32, device="cuda")
    g.execute({q: q_buf, k: k_buf, v: v_buf, o: o_buf, stats: stats_buf}, _ws(g))
    torch.cuda.synchronize()

    ref = torch.nn.functional.scaled_dot_product_attention(q_buf.float(), k_buf.float(), v_buf.float(), is_causal=True, scale=_SCALE).to(torch.float16)
    torch.testing.assert_close(o_buf, ref, rtol=1e-2, atol=4e-3)
    assert torch.isfinite(stats_buf).all()


def _check_fwd_engine_strided_stats(d, stats_use_log2=False):
    sentinel = -12345.0
    stats_storage = torch.full((S + 7, H + 2, B), sentinel, dtype=torch.float32, device="cuda")
    strided_stats_buf = stats_storage.permute(2, 1, 0)[:, :H, :S].unsqueeze(-1)
    compact_stats_buf = torch.empty(B, H, S, 1, dtype=torch.float32, device="cuda")
    compact_graph = _build_fwd_graph(d=d, stats_stride=compact_stats_buf.stride(), stats_use_log2=stats_use_log2)
    strided_graph = _build_fwd_graph(d=d, stats_stride=strided_stats_buf.stride(), stats_use_log2=stats_use_log2)
    _native_then_pin(compact_graph[0], half_engine_names("sm80"))
    _native_then_pin(strided_graph[0], half_engine_names("sm80"))

    torch.manual_seed(0)
    q_buf, k_buf, v_buf = _buf(d), _buf(d), _buf(d)
    for graph_tensors, stats_buf in ((compact_graph, compact_stats_buf), (strided_graph, strided_stats_buf)):
        graph, q, k, v, o, stats = graph_tensors
        graph.execute({q: q_buf, k: k_buf, v: v_buf, o: torch.empty_like(q_buf), stats: stats_buf}, _ws(graph))
    torch.cuda.synchronize()

    scale = 1.0 / math.sqrt(d)
    scores = torch.matmul(q_buf.float(), k_buf.float().transpose(-1, -2)) * scale
    causal_mask = torch.ones(S, S, dtype=torch.bool, device="cuda").triu(diagonal=1)
    stats_ref = torch.logsumexp(scores.masked_fill(causal_mask, float("-inf")), dim=-1)
    if stats_use_log2:
        stats_ref = stats_ref * math.log2(math.e)
    torch.testing.assert_close(strided_stats_buf, compact_stats_buf, rtol=0, atol=0)
    torch.testing.assert_close(strided_stats_buf.squeeze(-1), stats_ref, rtol=3e-2, atol=5e-2)

    gaps = torch.ones_like(stats_storage, dtype=torch.bool)
    gaps[:S, :H, :] = False
    assert torch.all(stats_storage[gaps] == sentinel), "the LSE store touched padding outside its declared view"


@_SM80
@pytest.mark.L0
@pytest.mark.parametrize("stats_use_log2", [False, True], ids=["ln", "log2"])
def test_fwd_engine_strided_stats(stats_use_log2):
    """The SM80 L0 half flavor writes LSE into a permuted, gapped layout, in either base."""
    _check_fwd_engine_strided_stats(128, stats_use_log2=stats_use_log2)


@_SM80
@pytest.mark.L1
def test_fwd_engine_strided_stats_d256():
    """The SM80 D256 half flavor preserves dense Stats strides."""
    _check_fwd_engine_strided_stats(256)


def _check_bwd_engine_end_to_end(d):
    """Forward on the SM80 engine, then the backward graph pinned to sdpa_bwd_sm80 at head dim
    ``d``; dQ/dK/dV against torch autograd."""
    scale = 1.0 / math.sqrt(d)
    # Forward via the SM80 engine to produce O / stats.
    g, q, k, v, o, stats = _build_fwd_graph(d=d)
    _native_then_pin(g, half_engine_names("sm80"))
    torch.manual_seed(0)
    q_buf, k_buf, v_buf = _buf(d), _buf(d), _buf(d)
    o_buf = torch.empty_like(q_buf)
    stats_buf = torch.empty(B, H, S, 1, dtype=torch.float32, device="cuda")
    g.execute({q: q_buf, k: k_buf, v: v_buf, o: o_buf, stats: stats_buf}, _ws(g))

    gb = cudnn.pygraph(io_data_type=_HALF, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    st = _bshd_stride(B, H, S, d)
    qb = gb.tensor(name="q", dim=(B, H, S, d), stride=st, data_type=_HALF)
    kb = gb.tensor(name="k", dim=(B, H, S, d), stride=st, data_type=_HALF)
    vb = gb.tensor(name="v", dim=(B, H, S, d), stride=st, data_type=_HALF)
    ob = gb.tensor(name="o", dim=(B, H, S, d), stride=st, data_type=_HALF)
    dob = gb.tensor(name="dO", dim=(B, H, S, d), stride=st, data_type=_HALF)
    statsb = gb.tensor(name="stats", dim=(B, H, S, 1), stride=(H * S, S, 1, 1), data_type=cudnn.data_type.FLOAT)
    dq, dk, dv = gb.sdpa_backward(q=qb, k=kb, v=vb, o=ob, dO=dob, stats=statsb, attn_scale=scale, use_causal_mask=True)
    # Output layout is honored only when DECLARED (the graph invariant:
    # IR-inferred output strides are provisional) — bind BSHD-physical.
    for t in (dq, dk, dv):
        t.set_output(True).set_data_type(_HALF).set_stride(st)
    _native_then_pin(gb, SM80_BWD_OWNERS)

    do_buf = _buf(d)
    dq_buf, dk_buf, dv_buf = torch.empty_like(q_buf), torch.empty_like(k_buf), torch.empty_like(v_buf)
    gb.execute(
        {qb: q_buf, kb: k_buf, vb: v_buf, ob: o_buf, dob: do_buf, statsb: stats_buf, dq: dq_buf, dk: dk_buf, dv: dv_buf},
        _ws(gb),
    )
    torch.cuda.synchronize()

    q_ref = q_buf.detach().float().requires_grad_()
    k_ref = k_buf.detach().float().requires_grad_()
    v_ref = v_buf.detach().float().requires_grad_()
    o_ref = torch.nn.functional.scaled_dot_product_attention(q_ref, k_ref, v_ref, is_causal=True, scale=scale)
    o_ref.backward(do_buf.float())

    torch.testing.assert_close(dq_buf.float(), q_ref.grad, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(dk_buf.float(), k_ref.grad, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(dv_buf.float(), v_ref.grad, rtol=3e-2, atol=3e-2)


@_SM80
@pytest.mark.L0
def test_bwd_engine_end_to_end():
    """Default (d=128) backward through the graph API on the SM80 engine."""
    _check_bwd_engine_end_to_end(D)


@_SM80
@pytest.mark.L0
def test_bwd_engine_end_to_end_d256():
    """d=256 backward through the GRAPH API on SM80 (issues #704 / #864).

    Invariant: validate() must not apply the native backward node's Ampere
    ``hidden_dim <= 128`` gate to a graph a python engine is a candidate for;
    the SM80 backward row advertises d <= 256 and serves it. Without the
    python-native validate() this raised cudnnGraphNotSupportedError from
    g.validate() and the row was unreachable from the graph API / torch provider.
    """
    _check_bwd_engine_end_to_end(256)


@_SM80
@pytest.mark.L0
@pytest.mark.parametrize("gqa", [1, 4], ids=["mha", "gqa4x"])
def test_fwd_engine_bhsd_contiguous_layout(gqa):
    """dense_flex delivery: BHSD-contiguous buffers (the test_mhas_v2 norm)
    and native GQA must both address the declared layout correctly — this was
    the CI 'stride order' failure of 2026-07-29."""
    h_kv = H // gqa
    g = cudnn.pygraph(io_data_type=_HALF, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    st_q = (H * S * D, S * D, D, 1)  # BHSD-contiguous
    st_kv = (h_kv * S * D, S * D, D, 1)
    q = g.tensor(name="q", dim=(B, H, S, D), stride=st_q, data_type=_HALF)
    k = g.tensor(name="k", dim=(B, h_kv, S, D), stride=st_kv, data_type=_HALF)
    v = g.tensor(name="v", dim=(B, h_kv, S, D), stride=st_kv, data_type=_HALF)
    o, stats = g.sdpa(q=q, k=k, v=v, attn_scale=_SCALE, use_causal_mask=True, generate_stats=True)
    o.set_output(True).set_data_type(_HALF)
    stats.set_output(True).set_data_type(cudnn.data_type.FLOAT)
    _native_then_pin(g, half_engine_names("sm80"))

    torch.manual_seed(0)
    q_buf = torch.randn(B, H, S, D, dtype=torch.float16, device="cuda")
    k_buf = torch.randn(B, h_kv, S, D, dtype=torch.float16, device="cuda")
    v_buf = torch.randn(B, h_kv, S, D, dtype=torch.float16, device="cuda")
    o_buf = torch.empty_like(q_buf)
    stats_buf = torch.empty(B, H, S, 1, dtype=torch.float32, device="cuda")
    g.execute({q: q_buf, k: k_buf, v: v_buf, o: o_buf, stats: stats_buf}, _ws(g))
    torch.cuda.synchronize()

    ref = torch.nn.functional.scaled_dot_product_attention(
        q_buf.float(), k_buf.float().repeat_interleave(gqa, dim=1), v_buf.float().repeat_interleave(gqa, dim=1), is_causal=True, scale=_SCALE
    ).to(torch.float16)
    torch.testing.assert_close(o_buf, ref, rtol=1e-2, atol=4e-3)


@_SM80
@pytest.mark.L0
def test_bwd_engine_bhsd_contiguous_layout():
    """Backward counterpart of the dense_flex layout regression."""
    st = (H * S * D, S * D, D, 1)  # BHSD-contiguous
    dims = (B, H, S, D)
    torch.manual_seed(0)
    bufs = {n: torch.randn(dims, dtype=torch.float16, device="cuda") for n in ("q", "k", "v", "do")}

    # LSE from a matching fwd run (wrapper path; layout-independent).
    from cudnn.sdpa.fwd import sdpa_fwd_wrapper_sm80

    def phys(t):
        return t.permute(0, 2, 1, 3).contiguous().permute(0, 2, 1, 3)

    fwd = sdpa_fwd_wrapper_sm80(q_tensor=phys(bufs["q"]), k_tensor=phys(bufs["k"]), v_tensor=phys(bufs["v"]), is_causal=True, scale_softmax=_SCALE)
    o_buf = fwd["o_tensor"].contiguous()  # BHSD-contiguous view of O
    stats_buf = fwd["lse_tensor"].reshape(B, H, S, 1).contiguous()

    gb = cudnn.pygraph(io_data_type=_HALF, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    qb = gb.tensor(name="q", dim=dims, stride=st, data_type=_HALF)
    kb = gb.tensor(name="k", dim=dims, stride=st, data_type=_HALF)
    vb = gb.tensor(name="v", dim=dims, stride=st, data_type=_HALF)
    ob = gb.tensor(name="o", dim=dims, stride=st, data_type=_HALF)
    dob = gb.tensor(name="dO", dim=dims, stride=st, data_type=_HALF)
    statsb = gb.tensor(name="stats", dim=(B, H, S, 1), stride=(H * S, S, 1, 1), data_type=cudnn.data_type.FLOAT)
    dq, dk, dv = gb.sdpa_backward(q=qb, k=kb, v=vb, o=ob, dO=dob, stats=statsb, attn_scale=_SCALE, use_causal_mask=True)
    for t in (dq, dk, dv):
        t.set_output(True).set_data_type(_HALF)
    _native_then_pin(gb, SM80_BWD_OWNERS)

    dq_buf, dk_buf, dv_buf = (torch.empty(dims, dtype=torch.float16, device="cuda") for _ in range(3))
    gb.execute(
        {qb: bufs["q"], kb: bufs["k"], vb: bufs["v"], ob: o_buf, dob: bufs["do"], statsb: stats_buf, dq: dq_buf, dk: dk_buf, dv: dv_buf},
        _ws(gb),
    )
    torch.cuda.synchronize()

    q_ref = bufs["q"].detach().float().requires_grad_()
    k_ref = bufs["k"].detach().float().requires_grad_()
    v_ref = bufs["v"].detach().float().requires_grad_()
    o_ref = torch.nn.functional.scaled_dot_product_attention(q_ref, k_ref, v_ref, is_causal=True, scale=_SCALE)
    o_ref.backward(bufs["do"].float())
    torch.testing.assert_close(dq_buf.float(), q_ref.grad, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(dk_buf.float(), k_ref.grad, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(dv_buf.float(), v_ref.grad, rtol=3e-2, atol=3e-2)


@pytest.mark.L0
@_SM80
def test_engine_execute_does_not_allocate():
    """Issue #514: after the first (JIT + cache-warming) execute, re-executing
    either SM80 engine must not touch the CUDA caching allocator — every
    per-execute buffer is carved from the caller's workspace.  Asserted on the
    allocator's cumulative allocation COUNTER, which any torch.empty/zeros/
    clone/contiguous on the execute path would advance.  The geometry is
    chosen to cover native forward GQA/strided Stats and the backward's
    remaining staging. Forward addresses both layouts directly; any workspace it
    reports is the split-KV partials of the selected plan."""
    H_KV = H // 2
    st_kv = _bshd_stride(B, H_KV, S, D)
    # Strided stats: (B, H, S, 1) declared with a 2-element row gap — the
    # layout mhas draws under randomized stats strides (cuDNN >= 9.26, #304).
    stats_stride = (2 * H * S, 2 * S, 2, 1)

    g = cudnn.pygraph(io_data_type=_HALF, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    st = _bshd_stride(B, H, S, D)
    q = g.tensor(name="q", dim=(B, H, S, D), stride=st, data_type=_HALF)
    k = g.tensor(name="k", dim=(B, H_KV, S, D), stride=st_kv, data_type=_HALF)
    v = g.tensor(name="v", dim=(B, H_KV, S, D), stride=st_kv, data_type=_HALF)
    o, stats = g.sdpa(q=q, k=k, v=v, attn_scale=_SCALE, use_causal_mask=True, generate_stats=True)
    o.set_output(True).set_data_type(_HALF)
    stats.set_output(True).set_data_type(cudnn.data_type.FLOAT).set_stride(stats_stride)
    _native_then_pin(g, half_engine_names("sm80"))
    torch.manual_seed(0)
    q_buf = _buf()
    k_buf = torch.randn(B, S, H_KV, D, dtype=torch.float16, device="cuda").permute(0, 2, 1, 3)
    v_buf = torch.randn(B, S, H_KV, D, dtype=torch.float16, device="cuda").permute(0, 2, 1, 3)
    o_buf = torch.empty_like(q_buf)
    stats_buf = torch.empty(2 * B * H * S, dtype=torch.float32, device="cuda").as_strided((B, H, S, 1), stats_stride)
    ws = _ws(g)
    vp = {q: q_buf, k: k_buf, v: v_buf, o: o_buf, stats: stats_buf}

    # Backward graph on the same geometry (GQA + the same strided stats input).
    gb = cudnn.pygraph(io_data_type=_HALF, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    qb = gb.tensor(name="q", dim=(B, H, S, D), stride=st, data_type=_HALF)
    kb = gb.tensor(name="k", dim=(B, H_KV, S, D), stride=st_kv, data_type=_HALF)
    vb = gb.tensor(name="v", dim=(B, H_KV, S, D), stride=st_kv, data_type=_HALF)
    ob = gb.tensor(name="o", dim=(B, H, S, D), stride=st, data_type=_HALF)
    dob = gb.tensor(name="dO", dim=(B, H, S, D), stride=st, data_type=_HALF)
    statsb = gb.tensor(name="stats", dim=(B, H, S, 1), stride=stats_stride, data_type=cudnn.data_type.FLOAT)
    dq, dk, dv = gb.sdpa_backward(q=qb, k=kb, v=vb, o=ob, dO=dob, stats=statsb, attn_scale=_SCALE, use_causal_mask=True)
    # Declared BSHD-physical output layouts (IR-inferred strides are provisional).
    dq.set_output(True).set_data_type(_HALF).set_stride(st)
    dk.set_output(True).set_data_type(_HALF).set_stride(st_kv)
    dv.set_output(True).set_data_type(_HALF).set_stride(st_kv)
    _native_then_pin(gb, SM80_BWD_OWNERS)
    assert gb.get_workspace_size() > 0, "the SM80 bwd executor must report its carved scratch"
    do_buf = _buf()
    dq_buf = torch.empty_like(q_buf)
    dk_buf, dv_buf = torch.empty_like(k_buf), torch.empty_like(v_buf)
    wsb = _ws(gb)
    vpb = {qb: q_buf, kb: k_buf, vb: v_buf, ob: o_buf, dob: do_buf, statsb: stats_buf, dq: dq_buf, dk: dk_buf, dv: dv_buf}

    # Warm run: kernel JIT, dummy caches, cublas handles, everything.
    g.execute(vp, ws)
    gb.execute(vpb, wsb)
    torch.cuda.synchronize()

    ref_o = o_buf.clone()
    ref_dq, ref_dk, ref_dv = dq_buf.clone(), dk_buf.clone(), dv_buf.clone()
    before = torch.cuda.memory_stats()["allocation.all.allocated"]
    for _ in range(3):
        g.execute(vp, ws)
        gb.execute(vpb, wsb)
    torch.cuda.synchronize()
    after = torch.cuda.memory_stats()["allocation.all.allocated"]
    assert after == before, f"execute allocated {after - before} times; the SM80 engine paths must carve from the workspace only"
    # And the carved re-executes still compute the same thing.
    torch.testing.assert_close(o_buf, ref_o, rtol=0, atol=0)
    torch.testing.assert_close(dq_buf, ref_dq, rtol=0, atol=0)
    torch.testing.assert_close(dk_buf, ref_dk, rtol=0, atol=0)
    torch.testing.assert_close(dv_buf, ref_dv, rtol=0, atol=0)
