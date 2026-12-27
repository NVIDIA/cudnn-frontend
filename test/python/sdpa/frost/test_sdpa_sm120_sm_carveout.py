# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM120 persistent SDPA forward engines honor ``pygraph(sm_count=T)`` carve-outs (#3322)."""

import math
import sys
import types
import pytest
import torch

import cudnn
from frost_test_utils import _SM, requires_dsl

_gpu = [pytest.mark.L0, requires_dsl, pytest.mark.skipif(_SM not in (120, 121), reason="requires SM120 or SM121")]


def _device_sms() -> int:
    return torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count


def _ck(result):
    err, *rest = result
    assert int(err) == 0, f"CUDA driver error {err}"
    return rest[0] if len(rest) == 1 else rest


def _record_grids(launch):
    """Return non-helper CUDA kernel grids recorded via CUPTI, or None if unavailable."""
    from launch_records import kernel_records

    launch_error = None

    def checked():
        nonlocal launch_error
        try:
            launch()
            torch.cuda.synchronize()
        except Exception as exc:
            launch_error = exc
            raise

    try:
        records = kernel_records(checked)
    except Exception:  # noqa: BLE001 -- CUPTI unavailable on this box
        if launch_error is not None:
            raise launch_error
        return None
    kernels = [r for r in records if all(tok not in r.name.lower() for tok in ("memset", "memcpy", "_reset_amax_kernel", "_unscale_amax_kernel"))]
    if not kernels or any(r.grid is None for r in kernels):
        return None
    return [(r.name, r.grid) for r in kernels]


def _dense_half_graph(
    b=8,
    hq=8,
    hk=4,
    sq=256,
    skv=1024,
    d=512,
    sm_count=None,
    *,
    engine_prefix="sdpa_fwd_sm120_d512_paired",
    bi=False,
    causal: bool = True,
    create_plans: bool = True,
):
    torch.manual_seed(3322)
    dt = torch.bfloat16
    q = (torch.randn(b, sq, hq, d, device="cuda", dtype=dt) * 0.25).transpose(1, 2)
    k = (torch.randn(b, skv, hk, d, device="cuda", dtype=dt) * 0.25).transpose(1, 2)
    v = (torch.randn(b, skv, hk, d, device="cuda", dtype=dt) * 0.25).transpose(1, 2)
    o = torch.full((b, sq, hq, d), float("nan"), device="cuda", dtype=dt).transpose(1, 2)
    lse = torch.full((b, hq, sq, 1), float("nan"), device="cuda", dtype=torch.float32)
    g = cudnn.pygraph(
        io_data_type=cudnn.data_type.BFLOAT16,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
        sm_count=sm_count,
    )
    if bi:
        g.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    tq = g.tensor(dim=[b, hq, sq, d], stride=list(q.stride()), data_type=cudnn.data_type.BFLOAT16, name="q")
    tk = g.tensor(dim=[b, hk, skv, d], stride=list(k.stride()), data_type=cudnn.data_type.BFLOAT16, name="k")
    tv = g.tensor(dim=[b, hk, skv, d], stride=list(v.stride()), data_type=cudnn.data_type.BFLOAT16, name="v")
    to, ts = g.sdpa(q=tq, k=tk, v=tv, generate_stats=True, attn_scale=1.0 / math.sqrt(d), use_causal_mask=causal)
    to.set_output(True).set_dim([b, hq, sq, d]).set_stride(list(o.stride())).set_data_type(cudnn.data_type.BFLOAT16)
    ts.set_output(True).set_dim([b, hq, sq, 1]).set_stride(list(lse.stride())).set_data_type(cudnn.data_type.FLOAT)
    g.validate()
    g.build_operation_graph()
    if not create_plans:
        return g, None, None, (o, lse)
    g.create_execution_plans([cudnn.heur_mode.A])
    idx = next((i for i in range(len(g.plans)) if g.get_plan_name_at_index(i).startswith(engine_prefix)), None)
    if idx is None:
        return g, None, None, (o, lse)
    g.select_plan(idx)
    g.build_plans()
    ws = torch.empty(max(g.get_workspace_size(), 1), device="cuda", dtype=torch.uint8)
    vp = {tq: q, tk: k, tv: v, to: o, ts: lse}
    return g, vp, ws, (o, lse)


def _thd_half_graph(
    b=8,
    hq=8,
    hk=4,
    seq=512,
    d=128,
    sm_count=None,
    *,
    engine_prefix="sdpa_fwd_sm120_f16_general",
    bi=False,
    causal: bool = True,
):
    torch.manual_seed(3322)
    dt = torch.bfloat16
    tot = b * seq
    q = torch.randn(tot, hq, d, device="cuda", dtype=dt) * 0.25
    k = torch.randn(tot, hk, d, device="cuda", dtype=dt) * 0.25
    v = torch.randn(tot, hk, d, device="cuda", dtype=dt) * 0.25
    o = torch.full((tot, hq, d), float("nan"), device="cuda", dtype=dt)
    lse = torch.full((tot, hq), float("nan"), device="cuda", dtype=torch.float32)
    lens = torch.full((b, 1, 1, 1), seq, device="cuda", dtype=torch.int32)
    ro_q = torch.arange(b + 1, device="cuda", dtype=torch.int64).view(-1, 1, 1, 1) * (seq * hq * d)
    ro_kv = torch.arange(b + 1, device="cuda", dtype=torch.int64).view(-1, 1, 1, 1) * (seq * hk * d)
    ro_lse = torch.arange(b + 1, device="cuda", dtype=torch.int64).view(-1, 1, 1, 1) * (seq * hq)
    g = cudnn.pygraph(
        io_data_type=cudnn.data_type.BFLOAT16,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
        sm_count=sm_count,
    )
    if bi:
        g.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    tq = g.tensor(dim=[b, hq, seq, d], stride=[seq * hq * d, d, hq * d, 1], data_type=cudnn.data_type.BFLOAT16, name="q")
    tk = g.tensor(dim=[b, hk, seq, d], stride=[seq * hk * d, d, hk * d, 1], data_type=cudnn.data_type.BFLOAT16, name="k")
    tv = g.tensor(dim=[b, hk, seq, d], stride=[seq * hk * d, d, hk * d, 1], data_type=cudnn.data_type.BFLOAT16, name="v")
    sq_t, skv_t = g.tensor_like(lens), g.tensor_like(lens)
    roq_t, rokv_t, rol_t = g.tensor_like(ro_q), g.tensor_like(ro_kv), g.tensor_like(ro_lse)
    tq.set_ragged_offset(roq_t)
    tk.set_ragged_offset(rokv_t)
    tv.set_ragged_offset(rokv_t)
    to, ts = g.sdpa(
        q=tq,
        k=tk,
        v=tv,
        generate_stats=True,
        attn_scale=1.0 / math.sqrt(d),
        use_causal_mask=causal,
        use_padding_mask=True,
        seq_len_q=sq_t,
        seq_len_kv=skv_t,
        max_total_seq_len_q=tot,
        max_total_seq_len_kv=tot,
    )
    to.set_output(True).set_dim([b, hq, seq, d]).set_stride([seq * hq * d, d, hq * d, 1]).set_ragged_offset(roq_t)
    ts.set_output(True).set_dim([b, hq, seq, 1]).set_stride([seq * hq, 1, hq, 1]).set_data_type(cudnn.data_type.FLOAT).set_ragged_offset(rol_t)
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    idx = next((i for i in range(len(g.plans)) if g.get_plan_name_at_index(i).startswith(engine_prefix)), None)
    if idx is None:
        return g, None, None, (o, lse)
    g.select_plan(idx)
    g.build_plans()
    ws = torch.empty(max(g.get_workspace_size(), 1), device="cuda", dtype=torch.uint8)
    vp = {tq: q, tk: k, tv: v, sq_t: lens, skv_t: lens, roq_t: ro_q, rokv_t: ro_kv, rol_t: ro_lse, to: o, ts: lse}
    return g, vp, ws, (o, lse)


def _thd_quant_graph(kind, b=4, hq=8, hk=4, seq=256, d=128, sm_count=None, *, prefix=None):
    tot = b * seq
    lens = torch.full((b, 1, 1, 1), seq, device="cuda", dtype=torch.int32)
    ro_q = torch.arange(b + 1, device="cuda", dtype=torch.int64).view(-1, 1, 1, 1) * (seq * hq * d)
    ro_kv = torch.arange(b + 1, device="cuda", dtype=torch.int64).view(-1, 1, 1, 1) * (seq * hk * d)
    ro_lse = torch.arange(b + 1, device="cuda", dtype=torch.int64).view(-1, 1, 1, 1) * (seq * hq)
    g = cudnn.pygraph(
        io_data_type=cudnn.data_type.FP8_E4M3,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
        sm_count=sm_count,
    )
    if kind == "fp8":
        torch.manual_seed(3322)
        q = (torch.randn(tot, hq, d, device="cuda") * 0.25).to(torch.float8_e4m3fn)
        k = (torch.randn(tot, hk, d, device="cuda") * 0.25).to(torch.float8_e4m3fn)
        v = (torch.randn(tot, hk, d, device="cuda") * 0.25).to(torch.float8_e4m3fn)
        o = torch.full((tot, hq, d), float("nan"), device="cuda", dtype=torch.bfloat16)
        lse = torch.full((tot, hq), float("nan"), device="cuda", dtype=torch.float32)
        amax_b = torch.full((1, 1, 1, 1), float("nan"), device="cuda", dtype=torch.float32)
        tq = g.tensor(dim=[b, hq, seq, d], stride=[seq * hq * d, d, hq * d, 1], data_type=cudnn.data_type.FP8_E4M3)
        tk = g.tensor(dim=[b, hk, seq, d], stride=[seq * hk * d, d, hk * d, 1], data_type=cudnn.data_type.FP8_E4M3)
        tv = g.tensor(dim=[b, hk, seq, d], stride=[seq * hk * d, d, hk * d, 1], data_type=cudnn.data_type.FP8_E4M3)
        sq_t, skv_t = g.tensor_like(lens), g.tensor_like(lens)
        roq_t, rokv_t, rol_t = g.tensor_like(ro_q), g.tensor_like(ro_kv), g.tensor_like(ro_lse)
        tq.set_ragged_offset(roq_t)
        tk.set_ragged_offset(rokv_t)
        tv.set_ragged_offset(rokv_t)
        ones = {n: torch.ones(1, 1, 1, 1, device="cuda", dtype=torch.float32) for n in ("dq", "dk", "dv", "ds", "ss", "so")}
        sc_t = {n: g.tensor_like(t) for n, t in ones.items()}
        to, ts, _, amax = g.sdpa_fp8(
            q=tq,
            k=tk,
            v=tv,
            descale_q=sc_t["dq"],
            descale_k=sc_t["dk"],
            descale_v=sc_t["dv"],
            descale_s=sc_t["ds"],
            scale_s=sc_t["ss"],
            scale_o=sc_t["so"],
            generate_stats=True,
            attn_scale=1.0 / math.sqrt(d),
            use_causal_mask=True,
            use_padding_mask=True,
            seq_len_q=sq_t,
            seq_len_kv=skv_t,
            max_total_seq_len_q=tot,
            max_total_seq_len_kv=tot,
        )
        amax.set_output(True).set_dim([1, 1, 1, 1]).set_stride([1, 1, 1, 1]).set_data_type(cudnn.data_type.FLOAT)
        vp = {tq: q, tk: k, tv: v, sq_t: lens, skv_t: lens, roq_t: ro_q, rokv_t: ro_kv, rol_t: ro_lse, to: o, ts: lse, amax: amax_b}
        vp.update({sc_t[n]: t for n, t in ones.items()})
        prefix = prefix or "sdpa_fwd_sm120_fp8_general"
    else:
        import test_sdpa_fwd_mxfp8_sm120 as mx

        torch.manual_seed(3322)
        gen = torch.Generator(device="cuda").manual_seed(3322)
        q_seqs, k_seqs, v_seqs = [], [], []
        for _ in range(b):
            qf = torch.randn(1, hq, seq, d, device="cuda", generator=gen) * 0.5
            kf = torch.randn(1, hk, seq, d, device="cuda", generator=gen) * 0.5
            vf = torch.randn(1, hk, seq, d, device="cuda", generator=gen) * 0.5
            q_seqs.append(mx._quantize_seq(qf, torch.float8_e4m3fn, columnwise=False))
            k_seqs.append(mx._quantize_seq(kf, torch.float8_e4m3fn, columnwise=False))
            v_seqs.append(mx._quantize_seq(vf, torch.float8_e4m3fn, columnwise=True))
        q = torch.cat([s.data.squeeze(0).permute(1, 0, 2) for s in q_seqs], dim=0).contiguous()
        k = torch.cat([s.data.squeeze(0).permute(1, 0, 2) for s in k_seqs], dim=0).contiguous()
        v = torch.cat([s.data.squeeze(0).permute(1, 0, 2) for s in v_seqs], dim=0).contiguous()
        sfq = torch.cat([s.sf_tiles for s in q_seqs], dim=1).contiguous()
        sfk = torch.cat([s.sf_tiles for s in k_seqs], dim=1).contiguous()
        sfv = torch.cat([s.sf_tiles for s in v_seqs], dim=1).contiguous()
        o = torch.full((tot, hq, d), float("nan"), device="cuda", dtype=torch.bfloat16)
        lse = torch.full((tot, hq), float("nan"), device="cuda", dtype=torch.float32)
        amax_b = torch.full((1, 1, 1, 1), float("nan"), device="cuda", dtype=torch.float32)
        tq = g.tensor(dim=[b, hq, seq, d], stride=[seq * hq * d, d, hq * d, 1], data_type=cudnn.data_type.FP8_E4M3)
        tk = g.tensor(dim=[b, hk, seq, d], stride=[seq * hk * d, d, hk * d, 1], data_type=cudnn.data_type.FP8_E4M3)
        tv = g.tensor(dim=[b, hk, seq, d], stride=[seq * hk * d, d, hk * d, 1], data_type=cudnn.data_type.FP8_E4M3)
        sq_t, skv_t = g.tensor_like(lens), g.tensor_like(lens)
        roq_t, rokv_t, rol_t = g.tensor_like(ro_q), g.tensor_like(ro_kv), g.tensor_like(ro_lse)
        tq.set_ragged_offset(roq_t)
        tk.set_ragged_offset(rokv_t)
        tv.set_ragged_offset(rokv_t)
        sfq_t = mx._sf_tensor(g, (b, hq, mx._cdiv(seq, 128) * 128, mx._qk_sf_cols(d)))
        sfk_t = mx._sf_tensor(g, (b, hk, mx._cdiv(seq, 128) * 128, mx._qk_sf_cols(d)))
        sfv_t = mx._sf_tensor(g, (b, hk, mx._cdiv(seq, 128) * 4, mx._cdiv(d, 128) * 128))
        to, ts, amax = g.sdpa_mxfp8(
            q=tq,
            k=tk,
            v=tv,
            descale_q=sfq_t,
            descale_k=sfk_t,
            descale_v=sfv_t,
            generate_stats=True,
            attn_scale=1.0 / math.sqrt(d),
            use_causal_mask=True,
            use_padding_mask=True,
            seq_len_q=sq_t,
            seq_len_kv=skv_t,
            max_total_seq_len_q=tot,
            max_total_seq_len_kv=tot,
        )
        amax.set_output(True).set_dim([1, 1, 1, 1]).set_stride([1, 1, 1, 1]).set_data_type(cudnn.data_type.FLOAT)
        vp = {
            tq: q,
            tk: k,
            tv: v,
            sfq_t: sfq,
            sfk_t: sfk,
            sfv_t: sfv,
            sq_t: lens,
            skv_t: lens,
            roq_t: ro_q,
            rokv_t: ro_kv,
            rol_t: ro_lse,
            to: o,
            ts: lse,
            amax: amax_b,
        }
        prefix = prefix or "sdpa_fwd_sm120_mxfp8_general"
    to.set_output(True).set_dim([b, hq, seq, d]).set_stride([seq * hq * d, d, hq * d, 1]).set_data_type(cudnn.data_type.BFLOAT16).set_ragged_offset(roq_t)
    ts.set_output(True).set_dim([b, hq, seq, 1]).set_stride([seq * hq, 1, hq, 1]).set_data_type(cudnn.data_type.FLOAT).set_ragged_offset(rol_t)
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    idx = next(i for i in range(len(g.plans)) if g.get_plan_name_at_index(i).startswith(prefix))
    g.select_plan(idx)
    g.build_plans()
    ws = torch.empty(max(g.get_workspace_size(), 1), device="cuda", dtype=torch.uint8)
    return g, vp, ws, (o, lse, amax_b)


@pytest.mark.L0
@pytest.mark.cpu_only_test
def test_build_sm_budget_nesting_and_normalization(monkeypatch):
    import cudnn._device as dev_mod
    from cudnn._pygraph import _effective_sm_budget
    from cudnn.frost.device import build_scope_sm_budget, build_sm_budget

    assert build_scope_sm_budget() is None
    with build_sm_budget(8):
        assert build_scope_sm_budget() == 8
        with build_sm_budget(None):
            assert build_scope_sm_budget() is None
        assert build_scope_sm_budget() == 8
        with build_sm_budget(0):
            assert build_scope_sm_budget() is None
        assert build_scope_sm_budget() == 8
    assert build_scope_sm_budget() is None

    monkeypatch.setattr(dev_mod, "device_info", lambda ordinal: types.SimpleNamespace(sm_count=36))
    assert _effective_sm_budget(None, 0) is None
    assert _effective_sm_budget(0, 0) is None
    assert _effective_sm_budget(-1, 0) is None
    assert _effective_sm_budget(36, 0) is None
    assert _effective_sm_budget(100, 0) is None
    assert _effective_sm_budget(18, 0) == 18


@pytest.mark.L0
@pytest.mark.cpu_only_test
def test_planning_scope_keeps_sm_count_inside_build_device(monkeypatch):
    import cudnn._device as dev_mod
    from cudnn.frost.device import build_device, build_scope_sm_budget

    monkeypatch.setattr(dev_mod, "device_info", lambda ordinal: types.SimpleNamespace(sm_count=36))
    g = cudnn.pygraph(sm_count=8)
    with build_device(0):
        with g._planning_scope():
            assert build_scope_sm_budget() == 8
        assert build_scope_sm_budget() is None
    g_full = cudnn.pygraph(sm_count=36)
    with build_device(0):
        with g_full._planning_scope():
            assert build_scope_sm_budget() is None


@pytest.mark.L0
@pytest.mark.cpu_only_test
def test_compiled_cache_memo_key_separates_sm_budget(monkeypatch):
    from cudnn.frost import compiled_cache as cc
    from cudnn.frost.device import build_sm_budget

    calls = []
    fake_cute = types.SimpleNamespace(compile=lambda fn, *a, **kw: calls.append(len(calls)) or object())
    monkeypatch.setitem(sys.modules, "cutlass", types.SimpleNamespace(cute=fake_cute))
    monkeypatch.setitem(sys.modules, "cutlass.cute", fake_cute)
    monkeypatch.setenv(cc._ENV_DISABLE, "1")
    monkeypatch.setattr(cc, "_MEMO", {})
    monkeypatch.setattr(cc, "_memo_device", lambda: (0, 0))

    with build_sm_budget(None):
        a = cc.compile_cached(lambda: None, cache_key="k", options="--enable-tvm-ffi")
    with build_sm_budget(8):
        b = cc.compile_cached(lambda: None, cache_key="k", options="--enable-tvm-ffi")
    with build_sm_budget(8):
        assert cc.compile_cached(lambda: None, cache_key="k", options="--enable-tvm-ffi") is b
    assert a is not b and len(calls) == 2
    assert {k[-1] for k in cc._MEMO} == {None, 8}

    with build_sm_budget(None):
        pa = cc.compile_cached(lambda: None, cache_key="kp", options="--enable-tvm-ffi", portable=True)
    with build_sm_budget(8):
        pb = cc.compile_cached(lambda: None, cache_key="kp", options="--enable-tvm-ffi", portable=True)
    assert pa is pb and len(calls) == 3


@pytest.mark.L0
@pytest.mark.cpu_only_test
def test_sm_carveout_mode_mismatch():
    from cudnn.sdpa.fwd.engines import Capabilities, SdpaFwdKnobs, mismatch
    from cudnn.sdpa.graph_analyzer import SdpaGraphFacts

    def _facts(*, thd, carveout=(18, 36)):
        return types.SimpleNamespace(
            invalid="",
            mixed_qkv_ragged=False,
            is_backward=False,
            device_cc=(12, 0),
            thd=thd,
            sm_carveout=carveout,
        )

    def _has_sm_count_decline(caps, facts, knobs):
        try:
            msg = mismatch(caps, facts, knobs)
        except AttributeError:
            return False
        return "sm_count" in (msg or "")

    k1 = SdpaFwdKnobs(cga=1, tile_m=64, tile_n=64, split_kv=1, sched_policy=0, pack_gqa=False)
    k2 = SdpaFwdKnobs(cga=1, tile_m=64, tile_n=64, split_kv=2, sched_policy=0, pack_gqa=False)
    caps_thd = Capabilities(sm_lo=120, sm_hi=121, phase="prefill", d_shapes=frozenset(), sm_carveout_mode="persistent_thd")
    caps_all = Capabilities(sm_lo=120, sm_hi=121, phase="prefill", d_shapes=frozenset(), sm_carveout_mode="persistent_all")
    caps_none = Capabilities(sm_lo=120, sm_hi=121, phase="prefill", d_shapes=frozenset(), sm_carveout_mode="")
    assert _has_sm_count_decline(caps_thd, _facts(thd=False), k1)
    assert not _has_sm_count_decline(caps_thd, _facts(thd=True), k1)
    assert _has_sm_count_decline(caps_thd, _facts(thd=True), k2)
    assert not _has_sm_count_decline(caps_all, _facts(thd=False), k1)
    assert not _has_sm_count_decline(caps_all, _facts(thd=True), k1)
    assert _has_sm_count_decline(caps_all, _facts(thd=False), k2)
    assert not _has_sm_count_decline(caps_none, _facts(thd=False), k1)
    assert SdpaGraphFacts.__dataclass_fields__["sm_carveout"].default is None


@_gpu[0]
@_gpu[1]
@_gpu[2]
@pytest.mark.parametrize("budget_mode", ["half", "one_short"])
def test_dense_d512_paired_honors_sm_count_and_matches_reference(budget_mode):
    sms = _device_sms()
    budget = sms // 2 if budget_mode == "half" else sms - 1
    g_ref, vp_ref, ws_ref, (o_ref, lse_ref) = _dense_half_graph(sm_count=None)
    g_ref.execute(vp_ref, ws_ref)
    g, vp, ws, (o, lse) = _dense_half_graph(sm_count=budget)
    assert g.selected_engine.name == "sdpa_fwd_sm120_d512_paired"
    grids = _record_grids(lambda: g.execute(vp, ws))
    if grids is not None:
        assert all(grid[0] <= budget for _, grid in grids), f"grid exceeded sm_count={budget}: {grids}"
    else:
        g.execute(vp, ws)
    torch.testing.assert_close(o, o_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(lse, lse_ref, atol=1e-3, rtol=1e-3)


@_gpu[0]
@_gpu[1]
@_gpu[2]
def test_dense_d512_paired_sm_count_one_boundary():
    g_ref, vp_ref, ws_ref, (o_ref, lse_ref) = _dense_half_graph(b=2, hq=2, hk=2, sq=128, skv=256, d=512, sm_count=None)
    g_ref.execute(vp_ref, ws_ref)
    g, vp, ws, (o, lse) = _dense_half_graph(b=2, hq=2, hk=2, sq=128, skv=256, d=512, sm_count=1)
    assert g.selected_engine.name == "sdpa_fwd_sm120_d512_paired"
    grids = _record_grids(lambda: g.execute(vp, ws))
    if grids is not None:
        assert all(grid[0] == 1 for _, grid in grids), f"expected grid 1 for sm_count=1: {grids}"
    else:
        g.execute(vp, ws)
    torch.testing.assert_close(o, o_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(lse, lse_ref, atol=1e-3, rtol=1e-3)


@_gpu[0]
@_gpu[1]
@_gpu[2]
def test_dense_d512_fp8_and_mxfp8_honor_sm_count():
    import test_sdpa_fwd_mxfp8_sm120 as mx
    import test_sdpa_prepared_fp8 as shared

    budget = _device_sms() // 2
    g_fp8, vp, ws, bufs, _ = shared._case(arch="sm120", b=4, heads=(8, 4), d=512, sq=256, skv=512, output_dtype=torch.bfloat16)
    g_fp8.execute(vp, ws)
    b, hq, hk, sq, skv, d = 4, 8, 4, 256, 512, 512
    q = bufs["q"]
    g = cudnn.pygraph(
        io_data_type=cudnn.data_type.FP8_E4M3,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
        sm_count=budget,
    )
    tq = g.tensor(dim=[b, hq, sq, d], stride=list(q.stride()), data_type=cudnn.data_type.FP8_E4M3)
    tk = g.tensor(dim=[b, hk, skv, d], stride=list(bufs["k"].stride()), data_type=cudnn.data_type.FP8_E4M3)
    tv = g.tensor(dim=[b, hk, skv, d], stride=list(bufs["v"].stride()), data_type=cudnn.data_type.FP8_E4M3)
    sc = {
        n: g.tensor_like(bufs[k])
        for n, k in (("dq", "descale_q"), ("dk", "descale_k"), ("dv", "descale_v"), ("ds", "descale_s"), ("ss", "scale_s"), ("so", "scale_o"))
    }
    to, ts, _, amax = g.sdpa_fp8(
        q=tq,
        k=tk,
        v=tv,
        descale_q=sc["dq"],
        descale_k=sc["dk"],
        descale_v=sc["dv"],
        descale_s=sc["ds"],
        scale_s=sc["ss"],
        scale_o=sc["so"],
        generate_stats=True,
        attn_scale=1.0 / math.sqrt(d),
    )
    o = torch.full_like(bufs["o"], float("nan"))
    lse = torch.full_like(bufs["lse"], float("nan"))
    amax_b = torch.full_like(bufs["amax_o"], float("nan"))
    to.set_output(True).set_dim([b, hq, sq, d]).set_stride(list(o.stride())).set_data_type(cudnn.data_type.BFLOAT16)
    ts.set_output(True).set_dim([b, hq, sq, 1]).set_stride([hq * sq, sq, 1, 1]).set_data_type(cudnn.data_type.FLOAT)
    amax.set_output(True).set_dim([1, 1, 1, 1]).set_stride([1, 1, 1, 1]).set_data_type(cudnn.data_type.FLOAT)
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    idx = next(i for i in range(len(g.plans)) if g.get_plan_name_at_index(i).startswith("sdpa_fwd_sm120_d512_fp8_paired"))
    g.select_plan(idx)
    g.build_plans()
    vp_c = {
        tq: bufs["q"],
        tk: bufs["k"],
        tv: bufs["v"],
        to: o,
        ts: lse,
        amax: amax_b,
        sc["dq"]: bufs["descale_q"],
        sc["dk"]: bufs["descale_k"],
        sc["dv"]: bufs["descale_v"],
        sc["ds"]: bufs["descale_s"],
        sc["ss"]: bufs["scale_s"],
        sc["so"]: bufs["scale_o"],
    }
    ws_c = torch.empty(max(g.get_workspace_size(), 1), device="cuda", dtype=torch.uint8)
    grids = _record_grids(lambda: g.execute(vp_c, ws_c))
    if grids is not None:
        assert all(grid[0] <= budget for _, grid in grids), f"fp8 d512 grid exceeded sm_count={budget}: {grids}"
    else:
        g.execute(vp_c, ws_c)
    torch.testing.assert_close(o, bufs["o"], atol=1e-2, rtol=1e-2)
    assert torch.isfinite(amax_b).all()
    torch.testing.assert_close(amax_b, bufs["amax_o"], atol=1e-3, rtol=1e-3)

    q_op, k_op, v_op = mx._draw(b, hq, hk, sq, skv, d, d, torch.float8_e4m3fn)
    qb, kb, vb = mx._bshd(q_op.data), mx._bshd(k_op.data), mx._bshd(v_op.data)

    def _run_mxfp8(sm_count):
        gm = cudnn.pygraph(
            io_data_type=cudnn.data_type.FP8_E4M3,
            intermediate_data_type=cudnn.data_type.FLOAT,
            compute_data_type=cudnn.data_type.FLOAT,
            sm_count=sm_count,
        )
        tqm, tkm, tvm = gm.tensor_like(qb), gm.tensor_like(kb), gm.tensor_like(vb)
        sfqt, sfkt, sfvt = (mx._sf_tensor(gm, op.sf_dims) for op in (q_op, k_op, v_op))
        tom, tsm, tamax = gm.sdpa_mxfp8(
            q=tqm, k=tkm, v=tvm, descale_q=sfqt, descale_k=sfkt, descale_v=sfvt, generate_stats=True, attn_scale=1.0 / math.sqrt(d), use_causal_mask=True
        )
        om_storage = torch.full((b, sq, hq, d), float("nan"), device="cuda", dtype=torch.bfloat16)
        om = om_storage.transpose(1, 2)
        lsem = torch.full((b, hq, sq, 1), float("nan"), device="cuda", dtype=torch.float32)
        amax_m = torch.full((1, 1, 1, 1), float("nan"), device="cuda", dtype=torch.float32)
        tom.set_output(True).set_dim([b, hq, sq, d]).set_stride(list(om.stride())).set_data_type(cudnn.data_type.BFLOAT16)
        tsm.set_output(True).set_dim([b, hq, sq, 1]).set_stride(list(lsem.stride())).set_data_type(cudnn.data_type.FLOAT)
        tamax.set_output(True).set_dim([1, 1, 1, 1]).set_stride([1, 1, 1, 1]).set_data_type(cudnn.data_type.FLOAT)
        gm.validate()
        gm.build_operation_graph()
        gm.create_execution_plans([cudnn.heur_mode.A])
        idxm = next(i for i in range(len(gm.plans)) if gm.get_plan_name_at_index(i).startswith("sdpa_fwd_sm120_d512_mxfp8_paired"))
        gm.select_plan(idxm)
        gm.build_plans()
        vpm = {tqm: qb, tkm: kb, tvm: vb, sfqt: q_op.sf, sfkt: k_op.sf, sfvt: v_op.sf, tom: om, tsm: lsem, tamax: amax_m}
        wsm = torch.empty(max(gm.get_workspace_size(), 1), device="cuda", dtype=torch.uint8)
        return gm, vpm, wsm, om_storage, lsem, amax_m

    gm_ref, vpm_ref, wsm_ref, om_ref, lsem_ref, amax_ref = _run_mxfp8(None)
    gm_ref.execute(vpm_ref, wsm_ref)
    gm, vpm, wsm, om_storage, lsem, amax_m = _run_mxfp8(budget)
    grids_m = _record_grids(lambda: gm.execute(vpm, wsm))
    if grids_m is not None:
        assert all(grid[0] <= budget for _, grid in grids_m), f"mxfp8 d512 grid exceeded sm_count={budget}: {grids_m}"
    else:
        gm.execute(vpm, wsm)
    torch.testing.assert_close(om_storage, om_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(lsem, lsem_ref, atol=1e-3, rtol=1e-3)
    assert torch.isfinite(amax_m).all()
    torch.testing.assert_close(amax_m, amax_ref, atol=1e-3, rtol=1e-3)


@_gpu[0]
@_gpu[1]
@_gpu[2]
def test_distinct_sm_counts_and_env_clamp_are_isolated(monkeypatch):
    sms = _device_sms()
    b_lo = max(2, sms // 4)
    b_hi = max(b_lo + 1, sms // 2)
    b_mid = max(2, sms // 3)
    monkeypatch.setenv("FROST_THD_CTAS_PER_SM", "2")
    g_lo, vp_lo, ws_lo, _ = _dense_half_graph(sm_count=b_lo)
    g_hi, vp_hi, ws_hi, _ = _dense_half_graph(sm_count=b_hi)
    grids_lo = _record_grids(lambda: g_lo.execute(vp_lo, ws_lo))
    grids_hi = _record_grids(lambda: g_hi.execute(vp_hi, ws_hi))
    if grids_lo is None or grids_hi is None:
        pytest.skip("CUPTI unavailable")
    assert grids_lo[0][1] == (b_lo, 1, 1), grids_lo
    assert grids_hi[0][1] == (b_hi, 1, 1), grids_hi

    # sm_count >= device_sms must not act as a carve-out or clamp FROST_THD_CTAS_PER_SM.
    g_eq, vp_eq, ws_eq, _ = _dense_half_graph(b=max(8, sms), sm_count=sms)
    grids_eq = _record_grids(lambda: g_eq.execute(vp_eq, ws_eq))
    assert grids_eq is not None and grids_eq[0][1] == (2 * sms, 1, 1), grids_eq

    monkeypatch.delenv("FROST_THD_CTAS_PER_SM", raising=False)
    monkeypatch.setenv("FROST_THD_CTAS", "999")
    g_mid, vp_mid, ws_mid, _ = _dense_half_graph(sm_count=b_mid)
    grids_mid = _record_grids(lambda: g_mid.execute(vp_mid, ws_mid))
    assert grids_mid is not None and grids_mid[0][1] == (b_mid, 1, 1), grids_mid


@_gpu[0]
@_gpu[1]
@_gpu[2]
@pytest.mark.parametrize("kind", ["half", "bi", "fp8", "mxfp8"])
def test_thd_general_and_bi_honor_sm_count(kind):
    budget = _device_sms() // 2
    if kind in ("half", "bi"):
        prefix = "sdpa_fwd_sm120_bi" if kind == "bi" else "sdpa_fwd_sm120_f16_general"
        g_ref, vp_ref, ws_ref, (o_ref, lse_ref) = _thd_half_graph(sm_count=None, engine_prefix=prefix, bi=kind == "bi")
        g_ref.execute(vp_ref, ws_ref)
        g, vp, ws, (o, lse) = _thd_half_graph(sm_count=budget, engine_prefix=prefix, bi=kind == "bi")
        amax_pair = None
    else:
        g_ref, vp_ref, ws_ref, (o_ref, lse_ref, amax_ref) = _thd_quant_graph(kind, sm_count=None)
        g_ref.execute(vp_ref, ws_ref)
        g, vp, ws, (o, lse, amax) = _thd_quant_graph(kind, sm_count=budget)
        amax_pair = (amax, amax_ref)
    grids = _record_grids(lambda: g.execute(vp, ws))
    if grids is not None:
        assert all(grid[0] <= budget for _, grid in grids), f"{kind} THD grid exceeded sm_count={budget}: {grids}"
    else:
        g.execute(vp, ws)
    torch.testing.assert_close(o, o_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(lse, lse_ref, atol=1e-3, rtol=1e-3)
    if amax_pair is not None:
        amax, amax_ref = amax_pair
        assert torch.isfinite(amax).all()
        torch.testing.assert_close(amax, amax_ref, atol=1e-3, rtol=1e-3)


@_gpu[0]
@_gpu[1]
@_gpu[2]
@pytest.mark.parametrize("kind", ["fp8", "mxfp8"])
def test_d512_quant_thd_honors_sm_count(kind):
    budget = _device_sms() // 2
    prefix = f"sdpa_fwd_sm120_d512_{kind}_paired"
    g_ref, vp_ref, ws_ref, (o_ref, lse_ref, amax_ref) = _thd_quant_graph(kind, b=4, hq=8, hk=4, seq=128, d=512, sm_count=None, prefix=prefix)
    g_ref.execute(vp_ref, ws_ref)
    g, vp, ws, (o, lse, amax) = _thd_quant_graph(kind, b=4, hq=8, hk=4, seq=128, d=512, sm_count=budget, prefix=prefix)
    assert g.selected_engine.name == prefix
    grids = _record_grids(lambda: g.execute(vp, ws))
    if grids is not None:
        assert all(grid[0] <= budget for _, grid in grids), f"{kind} d512 THD grid exceeded sm_count={budget}: {grids}"
    else:
        g.execute(vp, ws)
    torch.testing.assert_close(o, o_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(lse, lse_ref, atol=1e-3, rtol=1e-3)
    assert torch.isfinite(amax).all()
    torch.testing.assert_close(amax, amax_ref, atol=1e-3, rtol=1e-3)


@_gpu[0]
@_gpu[1]
@_gpu[2]
def test_paged_d512_paired_honors_sm_count():
    budget = _device_sms() // 2
    b, hq, hk, sq, page, pages, d = 8, 8, 4, 64, 64, 4, 512
    pool = b * pages + 4
    torch.manual_seed(3322)
    dt = torch.bfloat16
    q = torch.randn(b, hq, sq, d, device="cuda", dtype=dt) * 0.25
    k = torch.randn(pool, hk, page, d, device="cuda", dtype=dt) * 0.25
    v = torch.randn(pool, hk, page, d, device="cuda", dtype=dt) * 0.25
    kt = torch.randperm(pool, device="cuda")[: b * pages].view(b, 1, pages, 1).to(torch.int32)
    vt = torch.randperm(pool, device="cuda")[: b * pages].view(b, 1, pages, 1).to(torch.int32)
    ql = torch.full((b, 1, 1, 1), sq, device="cuda", dtype=torch.int32)
    kl = torch.full((b, 1, 1, 1), pages * page, device="cuda", dtype=torch.int32)

    def _build(sm_count):
        o = torch.full((b, hq, sq, d), float("nan"), device="cuda", dtype=dt)
        lse = torch.full((b, hq, sq, 1), float("nan"), device="cuda", dtype=torch.float32)
        g = cudnn.pygraph(
            io_data_type=cudnn.data_type.BFLOAT16,
            intermediate_data_type=cudnn.data_type.FLOAT,
            compute_data_type=cudnn.data_type.FLOAT,
            sm_count=sm_count,
        )
        tq, tk, tv = g.tensor_like(q), g.tensor_like(k), g.tensor_like(v)
        tkt, tvt, tql, tkl = g.tensor_like(kt), g.tensor_like(vt), g.tensor_like(ql), g.tensor_like(kl)
        to, ts = g.sdpa(
            q=tq,
            k=tk,
            v=tv,
            generate_stats=True,
            attn_scale=1.0 / math.sqrt(d),
            use_padding_mask=True,
            seq_len_q=tql,
            seq_len_kv=tkl,
            paged_attention_k_table=tkt,
            paged_attention_v_table=tvt,
            paged_attention_max_seq_len_kv=pages * page,
        )
        to.set_output(True).set_dim(o.shape).set_stride(o.stride()).set_data_type(cudnn.data_type.BFLOAT16)
        ts.set_output(True).set_dim(lse.shape).set_stride(lse.stride()).set_data_type(cudnn.data_type.FLOAT)
        g.validate()
        g.build_operation_graph()
        g.create_execution_plans([cudnn.heur_mode.A])
        idx = next(i for i in range(len(g.plans)) if g.get_plan_name_at_index(i).startswith("sdpa_fwd_sm120_d512_paired"))
        g.select_plan(idx)
        g.build_plans()
        ws = torch.empty(max(g.get_workspace_size(), 1), device="cuda", dtype=torch.uint8)
        vp = {tq: q, tk: k, tv: v, tkt: kt, tvt: vt, tql: ql, tkl: kl, to: o, ts: lse}
        return g, vp, ws, o, lse

    g_ref, vp_ref, ws_ref, o_ref, lse_ref = _build(None)
    g_ref.execute(vp_ref, ws_ref)
    g, vp, ws, o, lse = _build(budget)
    grids = _record_grids(lambda: g.execute(vp, ws))
    if grids is not None:
        assert all(grid[0] <= budget for _, grid in grids), f"paged d512 grid exceeded sm_count={budget}: {grids}"
    else:
        g.execute(vp, ws)
    torch.testing.assert_close(o, o_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(lse, lse_ref, atol=1e-3, rtol=1e-3)


@_gpu[0]
@_gpu[1]
@_gpu[2]
def test_carved_out_plan_serialize_deserialize_enforce_precompiled(tmp_path):
    """Serialize a carved-out THD plan in a clean producer process, assert the main kernel is
    embedded, and restore it with enforce_precompiled=True in a clean consumer process with an
    empty compiled cache (so neither _MEMO nor an outer template lru_cache can mask a miss)."""
    import json
    import os
    import subprocess

    import cudnn._plan_serdes as ps

    budget = _device_sms() // 2
    blob_path = tmp_path / "carved_thd.bin"
    test_dir = os.path.dirname(os.path.abspath(__file__))
    test_root = os.path.dirname(os.path.dirname(test_dir))
    py_dir = os.path.dirname(os.path.dirname(os.path.abspath(cudnn.__file__)))
    producer = f"""
import hashlib, json, sys, torch
sys.path.insert(0, {test_root!r})
sys.path.insert(0, {test_dir!r})
import test_sdpa_sm120_sm_carveout as T
g, vp, ws, (o, lse) = T._thd_half_graph(b=4, hq=8, hk=4, seq=256, d=128, sm_count={budget})
grids = T._record_grids(lambda: g.execute(vp, ws))
if grids is not None:
    assert all(grid[0] <= {budget} for _, grid in grids), f"producer grid exceeded {budget}: {{grids}}"
else:
    g.execute(vp, ws)
torch.cuda.synchronize()
blob = bytes(g.serialize(include_kernels=True))
open({str(blob_path)!r}, "wb").write(blob)
def sha(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
print(json.dumps({{"engine": g.selected_engine.name, "o_sha": sha(o), "lse_sha": sha(lse)}}))
"""
    src_env = dict(os.environ, PYTHONPATH=py_dir, CUDNN_FRONTEND_COMPILED_CACHE=str(tmp_path / "src"))
    src_env.pop("CUDNN_FRONTEND_DISABLE_COMPILED_CACHE", None)
    p1 = subprocess.run([sys.executable, "-c", producer], env=src_env, capture_output=True, text=True, timeout=600)
    assert p1.returncode == 0, p1.stderr[-3000:]
    meta = json.loads(p1.stdout.strip().splitlines()[-1])

    blob = blob_path.read_bytes()
    start = len(ps.MAGIC) + ps._LEN.size
    (hlen,) = ps._LEN.unpack_from(blob, len(ps.MAGIC))
    header = json.loads(blob[start : start + hlen].decode("utf-8"))
    symbols = [k.get("record", {}).get("symbol") for k in header["kernels"]]
    assert "frost_sdpa_fwd_prepared" in symbols, f"blob missing main kernel: {symbols}"

    consumer = f"""
import hashlib, json, sys, torch, cudnn
sys.path.insert(0, {test_root!r})
sys.path.insert(0, {test_dir!r})
import test_sdpa_sm120_sm_carveout as T
restored = cudnn.pygraph()
restored.deserialize(open({str(blob_path)!r}, "rb").read(), enforce_precompiled=True)
assert restored.selected_engine.name == {meta['engine']!r}
g_in, vp_in, _, (o_ref, lse_ref) = T._thd_half_graph(b=4, hq=8, hk=4, seq=256, d=128, sm_count={budget})
o_r = torch.full_like(o_ref, float("nan"))
lse_r = torch.full_like(lse_ref, float("nan"))
vp_r = {{restored._tensor_by_uid[t.uid]: (o_r if buf is o_ref else lse_r if buf is lse_ref else buf) for t, buf in vp_in.items()}}
ws_r = torch.empty(max(restored.get_workspace_size(), 1), device="cuda", dtype=torch.uint8)
grids = T._record_grids(lambda: restored.execute(vp_r, ws_r))
if grids is not None:
    assert all(grid[0] <= {budget} for _, grid in grids), f"consumer grid exceeded {budget}: {{grids}}"
else:
    restored.execute(vp_r, ws_r)
torch.cuda.synchronize()
def sha(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
print(json.dumps({{"o_sha": sha(o_r), "lse_sha": sha(lse_r)}}))
"""
    dst_env = dict(os.environ, PYTHONPATH=py_dir, CUDNN_FRONTEND_COMPILED_CACHE=str(tmp_path / "dst"))
    dst_env.pop("CUDNN_FRONTEND_DISABLE_COMPILED_CACHE", None)
    p2 = subprocess.run([sys.executable, "-c", consumer], env=dst_env, capture_output=True, text=True, timeout=600)
    assert p2.returncode == 0, p2.stderr[-3000:]
    got = json.loads(p2.stdout.strip().splitlines()[-1])
    assert got["o_sha"] == meta["o_sha"]
    assert got["lse_sha"] == meta["lse_sha"]


@_gpu[0]
@_gpu[1]
@_gpu[2]
def test_carveout_declines_nonpersistent_dense_split_kv_and_negative_sm_count():
    from cudnn.engines.heuristics import decline_reasons

    budget = _device_sms() // 2
    g_gen, *_ = _dense_half_graph(d=128, sm_count=budget, engine_prefix="sdpa_fwd_sm120_f16_general", create_plans=False)
    declined, _ = decline_reasons(g_gen._candidate_engines(), g_gen)
    assert "sm_count" in declined.get("sdpa_fwd_sm120_f16_general", "")
    with pytest.raises(cudnn.cudnnGraphNotSupportedError):
        g_gen.create_execution_plans([cudnn.heur_mode.A])
    g_bi, *_ = _dense_half_graph(d=128, sm_count=budget, engine_prefix="sdpa_fwd_sm120_bi", bi=True, create_plans=False)
    declined_bi, _ = decline_reasons(g_bi._candidate_engines(), g_bi)
    assert "sm_count" in declined_bi.get("sdpa_fwd_sm120_bi", "")
    with pytest.raises(cudnn.cudnnGraphNotSupportedError):
        g_bi.create_execution_plans([cudnn.heur_mode.A])

    g_split, vp_s, ws_s, (o_s, _) = _dense_half_graph(b=1, hq=2, hk=2, sq=64, skv=4096, d=512, sm_count=budget)
    assert g_split.plans[g_split._plan_index].knobs.split_kv in (None, 1)
    g_split.execute(vp_s, ws_s)
    assert torch.isfinite(o_s).all()

    g_bad = cudnn.pygraph(
        io_data_type=cudnn.data_type.BFLOAT16,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
        sm_count=budget,
    )
    tq = g_bad.tensor(dim=[1, 2, 64, 512], stride=[2 * 64 * 512, 512, 2 * 512, 1], data_type=cudnn.data_type.BFLOAT16)
    tk = g_bad.tensor(dim=[1, 2, 4096, 512], stride=[2 * 4096 * 512, 512, 2 * 512, 1], data_type=cudnn.data_type.BFLOAT16)
    tv = g_bad.tensor(dim=[1, 2, 4096, 512], stride=[2 * 4096 * 512, 512, 2 * 512, 1], data_type=cudnn.data_type.BFLOAT16)
    to, ts = g_bad.sdpa(q=tq, k=tk, v=tv, generate_stats=True, attn_scale=1.0 / math.sqrt(512))
    to.set_output(True).set_dim([1, 2, 64, 512]).set_stride([2 * 64 * 512, 512, 2 * 512, 1]).set_data_type(cudnn.data_type.BFLOAT16)
    ts.set_output(True).set_dim([1, 2, 64, 1]).set_stride([128, 64, 1, 1]).set_data_type(cudnn.data_type.FLOAT)
    g_bad.validate()
    g_bad.create_execution_plan(20526, {cudnn.knob_type.SPLIT_KV: 2})
    g_bad.select_plan(0)
    with pytest.raises((cudnn.cudnnGraphNotSupportedError, NotImplementedError), match="sm_count"):
        g_bad.build_plans()

    g_neg, *_ = _dense_half_graph(sm_count=-1, create_plans=False)
    declined_neg, accepted_neg = decline_reasons(g_neg._candidate_engines(), g_neg)
    assert accepted_neg == []
    assert "negative" in declined_neg.get("sdpa_fwd_sm120_d512_paired", "")
    try:
        g_neg.create_execution_plans([cudnn.heur_mode.A])
    except cudnn.cudnnGraphNotSupportedError:
        pass
    else:
        assert not any(g_neg.get_plan_name_at_index(i).startswith("sdpa_fwd_sm120_") for i in range(len(g_neg.plans)))


_PROBE = r"""
extern "C" __global__ void delay_mark(unsigned long long* t, unsigned long long ns) {
  if (threadIdx.x == 0) {
    unsigned long long s, now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(s));
    do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now)); } while (now - s < ns);
    *t = now;
  }
}
extern "C" __global__ void stamp(unsigned long long* t) {
  extern __shared__ char s[];
  if (threadIdx.x == 0) { unsigned long long g; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g)); t[blockIdx.x] = g; s[0] = 1; }
}
extern "C" __global__ void mark(unsigned long long* t) {
  if (threadIdx.x == 0) { unsigned long long g; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g)); *t = g; }
}
"""


def _probe_kernels():
    drv = pytest.importorskip("cuda.bindings.driver")
    nvrtc = pytest.importorskip("cuda.bindings.nvrtc")
    major, minor = torch.cuda.get_device_capability()
    prog = _ck(nvrtc.nvrtcCreateProgram(_PROBE.encode(), b"probe.cu", 0, [], []))
    opts = [f"--gpu-architecture=sm_{major}{minor}".encode()]
    assert int(nvrtc.nvrtcCompileProgram(prog, len(opts), opts)[0]) == 0
    cubin = b" " * _ck(nvrtc.nvrtcGetCUBINSize(prog))
    _ck(nvrtc.nvrtcGetCUBIN(prog, cubin))
    mod = _ck(drv.cuModuleLoadData(cubin))
    delay_mark, stamp, mark = (_ck(drv.cuModuleGetFunction(mod, n)) for n in (b"delay_mark", b"stamp", b"mark"))
    smem = torch.cuda.get_device_properties(torch.cuda.current_device()).shared_memory_per_block_optin
    _ck(drv.cuFuncSetAttribute(stamp, drv.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem))
    return drv, delay_mark, stamp, mark, smem


@pytest.mark.L2
@_gpu[1]
@_gpu[2]
@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
@pytest.mark.parametrize("case", ["dense_d512", "thd_general"])
def test_coresident_probe_overlaps_carved_out_sm_count_and_waits_unbounded(case):
    """Reserved SMs run a full-SMEM probe concurrently with the carved-out SDPA kernel;
    with sm_count=None the same probe is serialized behind the full-GPU launch."""
    import ctypes

    sms = _device_sms()
    budget = sms // 2
    probe_ctas = max(1, sms - budget - 2)
    batch = max(12, sms // 3)
    drv, delay_mark, stamp, mark, smem = _probe_kernels()

    def run_once(sm_count):
        if case == "dense_d512":
            g, vp, ws, _ = _dense_half_graph(b=batch, hq=8, hk=4, sq=512, skv=1024, d=512, sm_count=sm_count, causal=False)
        else:
            g, vp, ws, _ = _thd_half_graph(b=batch, hq=8, hk=4, seq=1024, d=128, sm_count=sm_count, causal=False)
        sa = torch.cuda.Stream()
        sb = torch.cuda.Stream()
        t_start = torch.zeros(1, device="cuda", dtype=torch.int64)
        t_end = torch.zeros(1, device="cuda", dtype=torch.int64)
        t_delay_end = torch.zeros(1, device="cuda", dtype=torch.int64)
        t_probe = torch.zeros(probe_ctas, device="cuda", dtype=torch.int64)
        ev = torch.cuda.Event()
        w0 = torch.cuda.Event(enable_timing=True)
        w1 = torch.cuda.Event(enable_timing=True)

        def launch_mark(buf, stream):
            ptr = ctypes.c_void_p(buf.data_ptr())
            args = (ctypes.c_void_p * 1)(ctypes.addressof(ptr))
            _ck(drv.cuLaunchKernel(mark, 1, 1, 1, 1, 1, 1, 0, stream.cuda_stream, args, 0))

        def launch_delay(delay_ns):
            ptr = ctypes.c_void_p(t_delay_end.data_ptr())
            ns = ctypes.c_uint64(delay_ns)
            args = (ctypes.c_void_p * 2)(ctypes.addressof(ptr), ctypes.addressof(ns))
            _ck(drv.cuLaunchKernel(delay_mark, 1, 1, 1, 32, 1, 1, 0, sb.cuda_stream, args, 0))

        def launch_stamp():
            ptr = ctypes.c_void_p(t_probe.data_ptr())
            args = (ctypes.c_void_p * 1)(ctypes.addressof(ptr))
            _ck(drv.cuLaunchKernel(stamp, probe_ctas, 1, 1, 32, 1, 1, smem, sb.cuda_stream, args, 0))

        # Warmup and size the side-stream delay (~25% of warmup time, capped to 200-300 us)
        # so the probe cannot slip in ahead of the persistent kernel after THD metadata setup.
        g.execute(vp, ws)
        torch.cuda.synchronize()
        w0.record()
        g.execute(vp, ws)
        w1.record()
        torch.cuda.synchronize()
        warmup_ns = int(w0.elapsed_time(w1) * 1e6)
        delay_ns = min(300_000, max(100_000, warmup_ns // 4))

        with torch.cuda.stream(sa):
            launch_mark(t_start, sa)
            ev.record(sa)
            g.execute(vp, ws)
            launch_mark(t_end, sa)
        sb.wait_event(ev)
        with torch.cuda.stream(sb):
            launch_delay(delay_ns)
            launch_stamp()
        torch.cuda.synchronize()
        s0, s1 = int(t_start.item()), int(t_end.item())
        td = int(t_delay_end.item())
        ps = [int(x) for x in t_probe.tolist()]
        return s0, td, s1, ps

    s0, td, s1, ps = run_once(budget)
    assert (
        s0 < td < min(ps) and max(ps) < s0 + (s1 - s0) * 3 // 4
    ), f"{case}: expected probe CTAs inside ({td}, {s0 + (s1 - s0) * 3 // 4}) within ({s0}, {s1}), got {ps}"
    fs0, _, fs1, fps = run_once(None)
    assert min(fps) > fs0 + (fs1 - fs0) * 3 // 4, f"{case}: negative control (sm_count=None) expected probe delayed past 75% of ({fs0}, {fs1}), got {fps}"
