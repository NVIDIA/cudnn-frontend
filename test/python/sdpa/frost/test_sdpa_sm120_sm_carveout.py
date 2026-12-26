# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM120 persistent SDPA forward engines honor ``pygraph(sm_count=T)`` carve-outs (#3322)."""

import math
import pytest
import torch

import cudnn
from frost_test_utils import _SM, requires_dsl

pytestmark = [pytest.mark.L0, requires_dsl, pytest.mark.skipif(_SM not in (120, 121), reason="requires SM120 or SM121")]

drv = pytest.importorskip("cuda.bindings.driver")
nvrtc = pytest.importorskip("cuda.bindings.nvrtc")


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


def _thd_quant_graph(kind, b=4, hq=8, hk=4, seq=256, d=128, sm_count=None):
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
        amax_b = torch.zeros(1, 1, 1, 1, device="cuda", dtype=torch.float32)
        vp = {tq: q, tk: k, tv: v, sq_t: lens, skv_t: lens, roq_t: ro_q, rokv_t: ro_kv, rol_t: ro_lse, to: o, ts: lse, amax: amax_b}
        vp.update({sc_t[n]: t for n, t in ones.items()})
        prefix = "sdpa_fwd_sm120_fp8_general"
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
        amax_b = torch.zeros(1, 1, 1, 1, device="cuda", dtype=torch.float32)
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
        prefix = "sdpa_fwd_sm120_mxfp8_general"
    to.set_output(True).set_dim([b, hq, seq, d]).set_stride([seq * hq * d, d, hq * d, 1]).set_data_type(cudnn.data_type.BFLOAT16).set_ragged_offset(roq_t)
    ts.set_output(True).set_dim([b, hq, seq, 1]).set_stride([seq * hq, 1, hq, 1]).set_data_type(cudnn.data_type.FLOAT).set_ragged_offset(rol_t)
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    idx = next(i for i in range(len(g.plans)) if g.get_plan_name_at_index(i).startswith(prefix))
    g.select_plan(idx)
    g.build_plans()
    ws = torch.empty(max(g.get_workspace_size(), 1), device="cuda", dtype=torch.uint8)
    return g, vp, ws, (o, lse)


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


def test_dense_d512_fp8_and_mxfp8_honor_sm_count():
    import test_sdpa_fwd_mxfp8_sm120 as mx
    import test_sdpa_prepared_fp8 as shared

    budget = _device_sms() // 2
    g_fp8, vp, ws, bufs, _ = shared._case(arch="sm120", b=4, heads=(8, 4), d=512, sq=256, skv=512, output_dtype=torch.bfloat16)
    g_fp8.execute(vp, ws)
    # Build carved-out FP8 D512 graph directly.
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
    amax_b = torch.zeros_like(bufs["amax_o"])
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

    q_op, k_op, v_op = mx._draw(b, hq, hk, sq, skv, d, d, torch.float8_e4m3fn)
    qb, kb, vb = mx._bshd(q_op.data), mx._bshd(k_op.data), mx._bshd(v_op.data)
    gm = cudnn.pygraph(
        io_data_type=cudnn.data_type.FP8_E4M3,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
        sm_count=budget,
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
    grids_m = _record_grids(lambda: gm.execute(vpm, wsm))
    if grids_m is not None:
        assert all(grid[0] <= budget for _, grid in grids_m), f"mxfp8 d512 grid exceeded sm_count={budget}: {grids_m}"
    else:
        gm.execute(vpm, wsm)
    assert torch.isfinite(om_storage).all() and torch.isfinite(lsem).all()


def test_distinct_sm_counts_and_env_clamp_are_isolated(monkeypatch):
    monkeypatch.setenv("FROST_THD_CTAS_PER_SM", "2")
    g8, vp8, ws8, _ = _dense_half_graph(sm_count=8)
    g18, vp18, ws18, _ = _dense_half_graph(sm_count=18)
    grids8 = _record_grids(lambda: g8.execute(vp8, ws8))
    grids18 = _record_grids(lambda: g18.execute(vp18, ws18))
    if grids8 is not None and grids18 is not None:
        assert grids8[0][1] == (8, 1, 1), grids8
        assert grids18[0][1] == (18, 1, 1), grids18
    monkeypatch.delenv("FROST_THD_CTAS_PER_SM", raising=False)
    monkeypatch.setenv("FROST_THD_CTAS", "999")
    g12, vp12, ws12, _ = _dense_half_graph(sm_count=12)
    grids12 = _record_grids(lambda: g12.execute(vp12, ws12))
    if grids12 is not None:
        assert grids12[0][1] == (12, 1, 1), grids12


@pytest.mark.parametrize("kind", ["half", "bi", "fp8", "mxfp8"])
def test_thd_general_and_bi_honor_sm_count(kind):
    budget = _device_sms() // 2
    if kind in ("half", "bi"):
        prefix = "sdpa_fwd_sm120_bi" if kind == "bi" else "sdpa_fwd_sm120_f16_general"
        g_ref, vp_ref, ws_ref, (o_ref, lse_ref) = _thd_half_graph(sm_count=None, engine_prefix=prefix, bi=kind == "bi")
        g_ref.execute(vp_ref, ws_ref)
        g, vp, ws, (o, lse) = _thd_half_graph(sm_count=budget, engine_prefix=prefix, bi=kind == "bi")
    else:
        g_ref, vp_ref, ws_ref, (o_ref, lse_ref) = _thd_quant_graph(kind, sm_count=None)
        g_ref.execute(vp_ref, ws_ref)
        g, vp, ws, (o, lse) = _thd_quant_graph(kind, sm_count=budget)
    grids = _record_grids(lambda: g.execute(vp, ws))
    if grids is not None:
        assert all(grid[0] <= budget for _, grid in grids), f"{kind} THD grid exceeded sm_count={budget}: {grids}"
    else:
        g.execute(vp, ws)
    torch.testing.assert_close(o, o_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(lse, lse_ref, atol=1e-3, rtol=1e-3)


def test_carveout_declines_nonpersistent_dense_split_kv_and_negative_sm_count():
    from cudnn.engines.heuristics import decline_reasons

    budget = _device_sms() // 2
    # Dense f16_general and BI are non-persistent and must decline under a carve-out.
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

    # Small-batch long-KV dense D512 under a carve-out must choose split_kv=1, while explicit split_kv=2 declines.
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

    # Negative sm_count is declined even by honoring Python engines.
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
extern "C" __global__ void stamp(unsigned long long* t) {
  extern __shared__ char s[];
  if (threadIdx.x == 0) { unsigned long long g; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g)); t[blockIdx.x] = g; s[0] = 1; }
}
extern "C" __global__ void mark(unsigned long long* t) {
  if (threadIdx.x == 0) { unsigned long long g; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g)); *t = g; }
}
"""


def _probe_kernels():
    major, minor = torch.cuda.get_device_capability()
    prog = _ck(nvrtc.nvrtcCreateProgram(_PROBE.encode(), b"probe.cu", 0, [], []))
    opts = [f"--gpu-architecture=sm_{major}{minor}".encode()]
    assert int(nvrtc.nvrtcCompileProgram(prog, len(opts), opts)[0]) == 0
    cubin = b" " * _ck(nvrtc.nvrtcGetCUBINSize(prog))
    _ck(nvrtc.nvrtcGetCUBIN(prog, cubin))
    mod = _ck(drv.cuModuleLoadData(cubin))
    stamp, mark = (_ck(drv.cuModuleGetFunction(mod, n)) for n in (b"stamp", b"mark"))
    smem = torch.cuda.get_device_properties(torch.cuda.current_device()).shared_memory_per_block_optin
    _ck(drv.cuFuncSetAttribute(stamp, drv.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem))
    return stamp, mark, smem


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
    stamp, mark, smem = _probe_kernels()

    def run_once(sm_count):
        if case == "dense_d512":
            g, vp, ws, _ = _dense_half_graph(b=12, hq=8, hk=4, sq=512, skv=1024, d=512, sm_count=sm_count, causal=False)
        else:
            g, vp, ws, _ = _thd_half_graph(b=12, hq=8, hk=4, seq=1024, d=128, sm_count=sm_count, causal=False)
        sa = torch.cuda.Stream()
        sb = torch.cuda.Stream()
        t_start = torch.zeros(1, device="cuda", dtype=torch.int64)
        t_end = torch.zeros(1, device="cuda", dtype=torch.int64)
        t_probe = torch.zeros(probe_ctas, device="cuda", dtype=torch.int64)
        ev = torch.cuda.Event()

        def launch_mark(buf, stream):
            ptr = ctypes.c_void_p(buf.data_ptr())
            args = (ctypes.c_void_p * 1)(ctypes.addressof(ptr))
            _ck(drv.cuLaunchKernel(mark, 1, 1, 1, 1, 1, 1, 0, stream.cuda_stream, args, 0))

        def launch_stamp():
            ptr = ctypes.c_void_p(t_probe.data_ptr())
            args = (ctypes.c_void_p * 1)(ctypes.addressof(ptr))
            _ck(drv.cuLaunchKernel(stamp, probe_ctas, 1, 1, 32, 1, 1, smem, sb.cuda_stream, args, 0))

        # Warmup before timing.
        g.execute(vp, ws)
        torch.cuda.synchronize()
        with torch.cuda.stream(sa):
            launch_mark(t_start, sa)
            ev.record(sa)
            g.execute(vp, ws)
            launch_mark(t_end, sa)
        sb.wait_event(ev)
        with torch.cuda.stream(sb):
            launch_stamp()
        torch.cuda.synchronize()
        s0, s1 = int(t_start.item()), int(t_end.item())
        ps = [int(x) for x in t_probe.tolist()]
        return s0, s1, ps

    s0, s1, ps = run_once(budget)
    assert s0 < min(ps) and max(ps) < s0 + (s1 - s0) // 2, f"{case}: expected probe CTAs inside first half of ({s0}, {s1}), got {ps}"
    fs0, fs1, fps = run_once(None)
    assert min(fps) > fs0 + (fs1 - fs0) * 3 // 4, f"{case}: negative control (sm_count=None) expected probe delayed past 75% of ({fs0}, {fs1}), got {fps}"
