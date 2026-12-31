# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM120 D128 MHA packed backward: pinned native routing and CPU FP64 oracle."""

import pytest
import torch

import cudnn
from d128_thd_test_utils import (
    GRADS,
    ROLES,
    adapter_arguments,
    check_case,
    copy_case_storage,
    make_adapter,
    make_case,
    make_graph,
    make_workspace,
    poison,
    variant_pack,
)
from frost_test_utils import _SM, requires_dsl

pytestmark = [pytest.mark.L0, requires_dsl, pytest.mark.skipif(_SM not in (120, 121), reason="requires SM120 or SM121")]


def _graph_case(case):
    graph, refs = make_graph(case, engine_name="sdpa_bwd_sm120_f16_two_subgroup", engine_id=20621)
    spec = graph._compiled_plans[graph._plan_index]._prepared.spec
    assert spec.name == "sdpa_bwd_sm80"  # The shared native ABI retains its output-alias guards.
    assert len(spec.roles) == 24 and spec.native is not None
    return graph, refs, variant_pack(case, refs), make_workspace(graph.get_workspace_size())


def _adapter_arguments(case):
    # The shared mma.sync standalone adapter consumes logical BHSD views;
    # graph bindings remain raw caller storage under the graph declaration.
    args = adapter_arguments(case)
    for role in ROLES:
        if role != "stats":
            args[role + "_tensor"] = case.tensors[role].transpose(1, 2)
    return args


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("stats_layout", ["TH1", "HN"])
def test_frost_thd_standalone(dtype, stats_layout):
    from cudnn.sdpa.bwd.api_dsl_sm120_thd import SdpaBwdDslSm120Thd

    case = make_case((65, 0, 3), (17, 129, 0), dtype=dtype, stats_layout=stats_layout)
    api = make_adapter(case, api_type=SdpaBwdDslSm120Thd)
    assert api._params.qo_stages == 1 and api._params.dq_smem_coalesce is False
    workspace = make_workspace(api.scratch_workspace_bytes())
    poison(case, workspace)
    api.execute(**_adapter_arguments(case), workspace=workspace.tensor)
    check_case(case, workspace)


@pytest.mark.parametrize(
    "lens_q,lens_kv,dtype,causal",
    [
        ((1, 63, 64, 65, 127, 128, 129), (129, 128, 127, 65, 64, 63, 1), torch.bfloat16, False),
        ((129, 0, 65, 1), (3, 257, 0, 129), torch.float16, True),
        ((0, 0), (1, 129), torch.float16, False),
        ((1, 129), (0, 0), torch.bfloat16, True),
        ((0, 0), (0, 0), torch.float16, False),
    ],
)
@pytest.mark.parametrize("stats_layout", ["TH1", "HN"])
def test_frost_thd_independent_origins(lens_q, lens_kv, dtype, causal, stats_layout):
    envelope = (128, 128) if not any(lens_q) and not any(lens_kv) else None
    case = make_case(lens_q, lens_kv, dtype=dtype, causal=causal, stats_layout=stats_layout, envelope=envelope)
    assert len(set(case.origins.values())) == len(ROLES)
    graph, _, pack, workspace = _graph_case(case)
    for _ in range(2):
        poison(case, workspace)
        graph.execute(pack, workspace.tensor)
        check_case(case, workspace)


@pytest.mark.parametrize(
    "declared",
    [
        dict(d_qk=64, d_v=128),
        dict(d_qk=8, d_v=256, kv_heads=1, causal=True),
        dict(window_left=5, causal=True),
        dict(window_left=40, causal=True, bottom_right=True, d_qk=256, d_v=256),
        dict(window_left=3, d_qk=64, d_v=64),
        dict(scale=-0.1, causal=True),
        dict(scale=-0.1, d_qk=256, d_v=256),
        dict(scale=0.0, causal=True, d_qk=256, d_v=256),
        dict(scale=0.0),
    ],
    ids=[
        "d64x128",
        "d8x256-mqa-causal",
        "window",
        "d256-bottom-right-window",
        "d64-left-window",
        "negative-scale-causal",
        "d256-negative-scale",
        "d256-zero-scale-causal",
        "zero-scale",
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_frost_thd_head_pairs_windows_and_scale_signs(dtype, declared):
    """D_QK < D_V, sliding windows and attn_scale <= 0 on packed graphs up to D256: every gradient against the FP64 oracle."""
    case = make_case((65, 0, 130, 1), (70, 129, 140, 0), dtype=dtype, **declared)
    graph, _, pack, workspace = _graph_case(case)
    for _ in range(2):
        poison(case, workspace)
        graph.execute(pack, workspace.tensor)
        check_case(case, workspace)


@pytest.mark.parametrize("stats_layout,dtype", [("TH1", torch.bfloat16), ("HN", torch.float16)])
def test_frost_thd_rebind_and_retained_capture(stats_layout, dtype):
    options = dict(dtype=dtype, stats_layout=stats_layout, envelope=(257, 257), capacities=(1024, 1024))
    old = make_case((129, 0, 65), (3, 257, 0), **options)
    fresh = make_case((1, 127, 0), (129, 0, 65), seed=151, layout_shift=7, **options)
    changed = make_case((0, 193, 1), (17, 0, 129), seed=153, layout_shift=13, **options)
    graph, refs, pack, workspace = _graph_case(old)
    fresh_workspace = make_workspace(graph.get_workspace_size())
    stream, ambient = torch.cuda.Stream(), torch.cuda.Stream()
    handle, capture = cudnn.create_handle(), torch.cuda.CUDAGraph()
    cudnn.set_stream(handle, stream.cuda_stream)
    try:
        poison(old, workspace)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(ambient):
            graph.execute(pack, workspace.tensor, handle=handle)
        torch.cuda.current_stream().wait_stream(stream)
        check_case(old, workspace)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.graph(capture, stream=stream):
            with torch.cuda.stream(ambient):
                graph.execute(pack, workspace.tensor, handle=handle)
        poison(fresh, fresh_workspace)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(ambient):
            graph.execute(variant_pack(fresh, refs), fresh_workspace.tensor, handle=handle)
        torch.cuda.current_stream().wait_stream(stream)
        check_case(fresh, fresh_workspace)
        snapshots = {r: fresh.tensors[r].clone() for r in GRADS}
        copy_case_storage(old, changed)
        for _ in range(3):
            poison(old, workspace)
            capture.replay()
            check_case(old, workspace)
        for role in GRADS:
            torch.testing.assert_close(fresh.tensors[role], snapshots[role], rtol=0, atol=0)
    finally:
        capture.reset()
        cudnn.destroy_handle(handle)


def test_frost_thd_hot_path_has_five_native_launches(monkeypatch):
    import cutlass.cute as cute
    from cudnn.sdpa.bwd import prepared

    case = make_case((129, 0, 65), (3, 257, 0), stats_layout="HN")
    graph, _, pack, workspace = _graph_case(case)
    graph.execute(pack, workspace.tensor)
    check_case(case, workspace)
    torch.cuda.synchronize()
    before = torch.cuda.memory_stats()["allocation.all.allocated"]

    def forbidden(*args, **kwargs):
        raise AssertionError("packed execute allocated, read device data, rebuilt a tensor or compiled")

    sync = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        with pytest.raises(RuntimeError):
            case.lengths["seq_q"][0].item()
        with monkeypatch.context() as patch:
            patch.setattr(cute, "compile", forbidden)
            patch.setattr(prepared, "facts_of_roles", forbidden)
            for name in ("empty", "empty_like", "zeros", "zeros_like", "ones", "full", "tensor"):
                patch.setattr(torch, name, forbidden)
            for name in ("view", "reshape", "as_strided", "permute", "transpose", "cpu", "item", "tolist"):
                patch.setattr(torch.Tensor, name, forbidden)
            graph.execute(pack, workspace.tensor)
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
    finally:
        torch.cuda.set_sync_debug_mode(sync)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
        graph.execute(pack, workspace.tensor)
    names = [e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    assert len(names) == 5, names  # accumulator clear, metadata, delta, five-GEMM main, dQ cast
    assert all("cudnn" in n for n in names), names
    assert not any("dtoh" in n.lower() or "device to host" in n.lower() for n in names), names
    check_case(case, workspace)


@pytest.mark.parametrize("prefix_q,prefix_kv", [(True, False), (False, True)])
@pytest.mark.parametrize("offset_dtype,units", [(torch.int32, "elements"), (torch.int64, "tokens")])
def test_frost_thd_standalone_prefixes_stay_independent(prefix_q, prefix_kv, offset_dtype, units):
    from cudnn.sdpa.bwd.api_dsl_sm120_thd import SdpaBwdDslSm120Thd

    case = make_case((65, 0, 3), (17, 129, 0), stats_layout="HN", offset_dtype=offset_dtype, units=units)
    api = make_adapter(case, api_type=SdpaBwdDslSm120Thd)
    workspace = make_workspace(api.scratch_workspace_bytes())
    args = _adapter_arguments(case)
    for role, lengths, prefix in (("seq_q_lens", case.lens_q, prefix_q), ("seq_kv_lens", case.lens_kv, prefix_kv)):
        if prefix:
            values = [37]
            for n in lengths:
                values.append(values[-1] + n)
            args[role] = torch.tensor(values, dtype=torch.int32, device="cuda")
    poison(case, workspace)
    api.execute(**args, workspace=workspace.tensor)
    check_case(case, workspace)


@pytest.mark.parametrize("invalid", ["missing_length", "short_length", "stats_dtype", "short_origin", "empty_dv", "gradient_alias", "workspace"])
def test_frost_thd_current_bindings_validate_before_writes(invalid):
    case = make_case((65, 0, 3), (17, 129, 0), stats_layout="HN")
    graph, refs, pack, workspace = _graph_case(case)
    graph.execute(pack, workspace.tensor)
    check_case(case, workspace)
    poison(case, workspace)
    saved_workspace = workspace.raw.clone()
    saved_outputs = {r: case.raw[r].clone() for r in GRADS}
    pack = dict(pack)
    ws = workspace.tensor
    if invalid == "missing_length":
        del pack[refs["seq_q"]]
    elif invalid == "short_length":
        pack[refs["seq_q"]] = case.lengths["seq_q"][:-1]
    elif invalid == "stats_dtype":
        pack[refs["stats"]] = case.tensors["stats"].half()
    elif invalid == "short_origin":
        pack[refs["q_ro"]] = case.offsets["q"][:-1]
    elif invalid == "empty_dv":
        # A gradient at ragged offsets may hold only the rows below offsets[B], which the host does not read; empty is the
        # one size it can refuse.
        pack[refs["dv"]] = torch.empty(0, dtype=case.dtype, device="cuda")
    elif invalid == "gradient_alias":
        pack[refs["dv"]] = case.tensors["dk"]
    else:
        ws = None
    with pytest.raises((ValueError, RuntimeError, KeyError)):
        graph.execute(pack, ws)
    torch.testing.assert_close(workspace.raw, saved_workspace, rtol=0, atol=0)
    for role in GRADS:
        torch.testing.assert_close(case.raw[role], saved_outputs[role], rtol=0, atol=0, equal_nan=True)
    poison(case, workspace)
    graph.execute(variant_pack(case, refs), workspace.tensor)
    check_case(case, workspace)


def test_frost_thd_changed_prefix_replay():
    from cudnn.sdpa.bwd.api_dsl_sm120_thd import SdpaBwdDslSm120Thd

    options = dict(dtype=torch.float16, stats_layout="HN", envelope=(129, 129), capacities=(512, 512))
    case = make_case((65, 0, 3), (17, 129, 0), **options)
    changed = make_case((0, 97, 1), (17, 0, 129), seed=157, layout_shift=5, **options)
    api = make_adapter(case, api_type=SdpaBwdDslSm120Thd)
    workspace = make_workspace(api.scratch_workspace_bytes())
    args = _adapter_arguments(case)

    def prefix(lengths, base):
        values = [base]
        for n in lengths:
            values.append(values[-1] + n)
        return torch.tensor(values, dtype=torch.int32, device="cuda")

    args["seq_q_lens"], args["seq_kv_lens"] = prefix(case.lens_q, 37), prefix(case.lens_kv, 51)
    capture, stream = torch.cuda.CUDAGraph(), torch.cuda.Stream()
    try:
        poison(case, workspace)
        api.execute(**args, workspace=workspace.tensor)
        check_case(case, workspace)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.graph(capture, stream=stream):
            api.execute(**args, workspace=workspace.tensor, current_stream=stream.cuda_stream)
        copy_case_storage(case, changed)
        args["seq_q_lens"].copy_(prefix(changed.lens_q, 73))
        args["seq_kv_lens"].copy_(prefix(changed.lens_kv, 101))
        for _ in range(3):
            poison(case, workspace)
            capture.replay()
            check_case(case, workspace)
    finally:
        capture.reset()


@pytest.mark.parametrize("invalid", ["length_dtype", "scale_nan", "scale_inf"])
def test_frost_thd_standalone_rejects_current_metadata(invalid):
    from cudnn.sdpa.bwd.api_dsl_sm120_thd import SdpaBwdDslSm120Thd

    case = make_case((65, 0, 3), (17, 129, 0))
    api = make_adapter(case, api_type=SdpaBwdDslSm120Thd)
    workspace = make_workspace(api.scratch_workspace_bytes())
    args = _adapter_arguments(case)
    api.execute(**args, workspace=workspace.tensor)
    check_case(case, workspace)
    poison(case, workspace)
    saved = workspace.raw.clone()
    if invalid == "length_dtype":
        args["seq_q_lens"] = case.lengths["seq_q"].long()
    else:
        args["scale_softmax"] = {"scale_nan": float("nan"), "scale_inf": float("inf")}[invalid]
    with pytest.raises(ValueError, match="int32|finite"):
        api.execute(**args, workspace=workspace.tensor)
    torch.testing.assert_close(workspace.raw, saved, rtol=0, atol=0)


def _thd_sink_fp64_ref(lens_q, lens_kv, h_q, h_kv, d_qk, d_v, dtype, *, causal, window_left, scale, with_dsink):
    torch.manual_seed(3659)
    rep = h_q // h_kv
    seqs = []
    for sq, skv in zip(lens_q, lens_kv):
        q = (torch.randn(sq, h_q, d_qk, device="cuda") * 0.3).to(dtype)
        k = (torch.randn(skv, h_kv, d_qk, device="cuda") * 0.3).to(dtype)
        v = (torch.randn(skv, h_kv, d_v, device="cuda") * 0.3).to(dtype)
        do = (torch.randn(sq, h_q, d_v, device="cuda") * 0.3).to(dtype)
        seqs.append((q, k, v, do))
    sink = (torch.randn(h_q, device="cuda") * 0.4).float()
    ref_dq, ref_dk, ref_dv, outs, stats_list = [], [], [], [], []
    sk_ref = sink.double().requires_grad_()
    for q, k, v, do in seqs:
        sq, skv = q.shape[0], k.shape[0]
        if sq == 0:
            outs.append(torch.zeros(0, h_q, d_v, device="cuda", dtype=dtype))
            stats_list.append(torch.zeros(0, h_q, device="cuda", dtype=torch.float32))
            ref_dq.append(torch.zeros(0, h_q, d_qk, device="cuda", dtype=torch.float64))
            ref_dk.append(torch.zeros(skv, h_kv, d_qk, device="cuda", dtype=torch.float64))
            ref_dv.append(torch.zeros(skv, h_kv, d_v, device="cuda", dtype=torch.float64))
            continue
        qg = q.double().requires_grad_()
        kg = k.double().requires_grad_()
        vg = v.double().requires_grad_()
        if skv == 0:
            o = torch.zeros(sq, h_q, d_v, device="cuda", dtype=torch.float64)
            lse = sk_ref[None, :].expand(sq, h_q)
            outs.append(o.to(dtype))
            stats_list.append(lse.float().detach())
            ref_dq.append(torch.zeros_like(qg))
            ref_dk.append(torch.zeros_like(kg))
            ref_dv.append(torch.zeros_like(vg))
            continue
        scores = torch.einsum("qhd,khd->hqk", qg, kg.repeat_interleave(rep, 1)) * scale
        qi = torch.arange(sq, device="cuda")[:, None]
        ki = torch.arange(skv, device="cuda")[None, :]
        mask = torch.zeros(sq, skv, device="cuda", dtype=torch.bool)
        if causal:
            mask |= ki > qi
        if window_left is not None:
            mask |= ki < qi - window_left
        scores = scores.masked_fill(mask[None], -torch.inf)
        denom = torch.cat([scores, sk_ref[:, None, None].expand(h_q, sq, 1)], dim=-1)
        lse = denom.logsumexp(dim=-1)
        p = (scores - lse[:, :, None]).exp()
        o = torch.einsum("hqk,khd->qhd", p, vg.repeat_interleave(rep, 1))
        (o * do.double()).sum().backward()
        outs.append(o.detach().to(dtype))
        stats_list.append(lse.transpose(0, 1).contiguous().float().detach())
        ref_dq.append(qg.grad.detach())
        ref_dk.append(kg.grad.detach())
        ref_dv.append(vg.grad.detach())
    ref_dsink = sk_ref.grad.detach().float() if (with_dsink and sk_ref.grad is not None) else torch.zeros_like(sink)
    return seqs, outs, stats_list, sink, ref_dq, ref_dk, ref_dv, ref_dsink


def _run_thd_sink_case(lens_q, lens_kv, h_q, h_kv, d_qk, d_v, dtype, stats_layout, *, deterministic, with_dsink, causal, window_left, replay=False):
    b, sq_max, skv_max = len(lens_q), max(max(lens_q), 1), max(max(lens_kv), 1)
    tq_tot, tkv_tot = max(sum(lens_q), 1), max(sum(lens_kv), 1)
    scale = d_qk**-0.5
    seqs, outs, stats_list, sink, ref_dq, ref_dk, ref_dv, ref_dsink = _thd_sink_fp64_ref(
        lens_q, lens_kv, h_q, h_kv, d_qk, d_v, dtype, causal=causal, window_left=window_left, scale=scale, with_dsink=with_dsink
    )
    q_s = torch.zeros(tq_tot, h_q, d_qk, device="cuda", dtype=dtype)
    k_s = torch.zeros(tkv_tot, h_kv, d_qk, device="cuda", dtype=dtype)
    v_s = torch.zeros(tkv_tot, h_kv, d_v, device="cuda", dtype=dtype)
    o_s = torch.zeros(tq_tot, h_q, d_v, device="cuda", dtype=dtype)
    do_s = torch.zeros(tq_tot, h_q, d_v, device="cuda", dtype=dtype)
    st_s = torch.zeros((tq_tot, h_q) if stats_layout == "TH1" else (h_q, tq_tot), device="cuda", dtype=torch.float32)
    off_q, off_kv = [0], [0]
    for i, (q, k, v, do) in enumerate(seqs):
        lq, lkv = lens_q[i], lens_kv[i]
        q_s[off_q[-1] : off_q[-1] + lq] = q
        o_s[off_q[-1] : off_q[-1] + lq] = outs[i]
        do_s[off_q[-1] : off_q[-1] + lq] = do
        if stats_layout == "TH1":
            st_s[off_q[-1] : off_q[-1] + lq] = stats_list[i]
        else:
            st_s[:, off_q[-1] : off_q[-1] + lq] = stats_list[i].transpose(0, 1)
        k_s[off_kv[-1] : off_kv[-1] + lkv] = k
        v_s[off_kv[-1] : off_kv[-1] + lkv] = v
        off_q.append(off_q[-1] + lq)
        off_kv.append(off_kv[-1] + lkv)
    dq_s = torch.full_like(q_s, float("nan"))
    dk_s = torch.full_like(k_s, float("nan"))
    dv_s = torch.full_like(v_s, float("nan"))
    sink_b = sink.view(1, h_q, 1, 1).contiguous()
    dsink_b = torch.full((1, h_q, 1, 1), float("nan"), device="cuda", dtype=torch.float32) if with_dsink else None
    seq_q = torch.tensor(lens_q, device="cuda", dtype=torch.int32).view(b, 1, 1, 1)
    seq_kv = torch.tensor(lens_kv, device="cuda", dtype=torch.int32).view(b, 1, 1, 1)
    ro_q = torch.tensor(off_q, device="cuda", dtype=torch.int64).view(b + 1, 1, 1, 1) * (h_q * d_qk)
    ro_o = torch.tensor(off_q, device="cuda", dtype=torch.int64).view(b + 1, 1, 1, 1) * (h_q * d_v)
    ro_kv = torch.tensor(off_kv, device="cuda", dtype=torch.int64).view(b + 1, 1, 1, 1) * (h_kv * d_qk)
    ro_v = torch.tensor(off_kv, device="cuda", dtype=torch.int64).view(b + 1, 1, 1, 1) * (h_kv * d_v)
    ro_st = torch.tensor(off_q, device="cuda", dtype=torch.int64).view(b + 1, 1, 1, 1) * (h_q if stats_layout == "TH1" else 1)

    io_dt = cudnn.data_type.BFLOAT16 if dtype == torch.bfloat16 else cudnn.data_type.HALF
    g = cudnn.pygraph(io_data_type=io_dt, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    q_t = g.tensor(dim=[b, h_q, sq_max, d_qk], stride=[sq_max * h_q * d_qk, d_qk, h_q * d_qk, 1], data_type=io_dt)
    k_t = g.tensor(dim=[b, h_kv, skv_max, d_qk], stride=[skv_max * h_kv * d_qk, d_qk, h_kv * d_qk, 1], data_type=io_dt)
    v_t = g.tensor(dim=[b, h_kv, skv_max, d_v], stride=[skv_max * h_kv * d_v, d_v, h_kv * d_v, 1], data_type=io_dt)
    o_t = g.tensor(dim=[b, h_q, sq_max, d_v], stride=[sq_max * h_q * d_v, d_v, h_q * d_v, 1], data_type=io_dt)
    do_t = g.tensor(dim=[b, h_q, sq_max, d_v], stride=[sq_max * h_q * d_v, d_v, h_q * d_v, 1], data_type=io_dt)
    st_stride = [sq_max * h_q, 1, h_q, 1] if stats_layout == "TH1" else [sq_max, tq_tot, 1, 1]
    st_t = g.tensor(dim=[b, h_q, sq_max, 1], stride=st_stride, data_type=cudnn.data_type.FLOAT)
    sq_t, skv_t = g.tensor_like(seq_q), g.tensor_like(seq_kv)
    roq_t, roo_t, rokv_t, rov_t, rost_t = (g.tensor_like(x) for x in (ro_q, ro_o, ro_kv, ro_v, ro_st))
    q_t.set_ragged_offset(roq_t)
    k_t.set_ragged_offset(rokv_t)
    v_t.set_ragged_offset(rov_t)
    o_t.set_ragged_offset(roo_t)
    do_t.set_ragged_offset(roo_t)
    st_t.set_ragged_offset(rost_t)
    sk_t = g.tensor(dim=[1, h_q, 1, 1], stride=[h_q, 1, 1, 1], data_type=cudnn.data_type.FLOAT)
    dsk_t = g.tensor(dim=[1, h_q, 1, 1], stride=[h_q, 1, 1, 1], data_type=cudnn.data_type.FLOAT) if with_dsink else None
    dq_t, dk_t, dv_t = g.sdpa_backward(
        q=q_t,
        k=k_t,
        v=v_t,
        o=o_t,
        dO=do_t,
        stats=st_t,
        attn_scale=scale,
        use_causal_mask=causal,
        diagonal_band_left_bound=(window_left + 1 if window_left is not None else None),
        use_padding_mask=True,
        seq_len_q=sq_t,
        seq_len_kv=skv_t,
        max_total_seq_len_q=tq_tot,
        max_total_seq_len_kv=tkv_tot,
        sink_token=sk_t,
        dSink_token=dsk_t,
        use_deterministic_algorithm=deterministic,
    )
    dq_t.set_output(True).set_dim([b, h_q, sq_max, d_qk]).set_stride([sq_max * h_q * d_qk, d_qk, h_q * d_qk, 1]).set_ragged_offset(roq_t)
    dk_t.set_output(True).set_dim([b, h_kv, skv_max, d_qk]).set_stride([skv_max * h_kv * d_qk, d_qk, h_kv * d_qk, 1]).set_ragged_offset(rokv_t)
    dv_t.set_output(True).set_dim([b, h_kv, skv_max, d_v]).set_stride([skv_max * h_kv * d_v, d_v, h_kv * d_v, 1]).set_ragged_offset(rov_t)
    if with_dsink:
        dsk_t.set_output(True)
    g.validate()
    g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    idx = next(i for i in range(len(g.plans)) if g.get_plan_name_at_index(i).startswith("sdpa_bwd_sm120_f16_two_subgroup"))
    g.select_plan(idx)
    g.build_plans()
    ws = torch.zeros(max(g.get_workspace_size(), 1), device="cuda", dtype=torch.uint8)
    vp = {
        q_t: q_s,
        k_t: k_s,
        v_t: v_s,
        o_t: o_s,
        do_t: do_s,
        st_t: st_s,
        sq_t: seq_q,
        skv_t: seq_kv,
        roq_t: ro_q,
        roo_t: ro_o,
        rokv_t: ro_kv,
        rov_t: ro_v,
        rost_t: ro_st,
        sk_t: sink_b,
        dq_t: dq_s,
        dk_t: dk_s,
        dv_t: dv_s,
    }
    if with_dsink:
        vp[dsk_t] = dsink_b
    g.execute(vp, ws)
    torch.cuda.synchronize()
    tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    exp_dq = torch.cat(ref_dq, dim=0)
    exp_dk = torch.cat(ref_dk, dim=0)
    exp_dv = torch.cat(ref_dv, dim=0)
    torch.testing.assert_close(dq_s[: exp_dq.shape[0]].double(), exp_dq, atol=tol, rtol=tol)
    torch.testing.assert_close(dk_s[: exp_dk.shape[0]].double(), exp_dk, atol=tol, rtol=tol)
    torch.testing.assert_close(dv_s[: exp_dv.shape[0]].double(), exp_dv, atol=tol, rtol=tol)
    if with_dsink:
        torch.testing.assert_close(dsink_b.view(-1), ref_dsink, atol=tol, rtol=tol)
    if replay:
        eager = (dq_s.clone(), dk_s.clone(), dv_s.clone(), dsink_b.clone() if with_dsink else None)
        stream, cap = torch.cuda.Stream(), torch.cuda.CUDAGraph()
        try:
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.graph(cap, stream=stream):
                g.execute(vp, ws)
            for t in (dq_s, dk_s, dv_s) + ((dsink_b,) if with_dsink else ()):
                t.fill_(float("nan"))
            cap.replay()
            torch.cuda.synchronize()
            for got, want in zip((dq_s, dk_s, dv_s), eager[:3]):
                assert torch.equal(got.view(torch.uint16), want.view(torch.uint16))
            if with_dsink:
                assert torch.equal(dsink_b.view(torch.uint32), eager[3].view(torch.uint32))
        finally:
            cap.reset()


@pytest.mark.parametrize("stats_layout", ["TH1", "HN"])
@pytest.mark.parametrize("with_dsink", [False, True])
@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_frost_thd_sink_modes_and_stats_packings(stats_layout, with_dsink, deterministic, dtype):
    _run_thd_sink_case(
        (65, 0, 33),
        (65, 17, 33),
        4,
        2,
        128,
        128,
        dtype,
        stats_layout,
        deterministic=deterministic,
        with_dsink=with_dsink,
        causal=True,
        window_left=None,
    )


@pytest.mark.parametrize("dims", [(64, 64), (192, 128), (256, 256)])
def test_frost_thd_sink_shapes_window_and_cuda_graph_replay(dims):
    _run_thd_sink_case(
        (67, 1, 0, 33),
        (67, 1, 15, 33),
        4,
        2,
        dims[0],
        dims[1],
        torch.bfloat16,
        "TH1",
        deterministic=True,
        with_dsink=True,
        causal=True,
        window_left=20,
        replay=True,
    )
