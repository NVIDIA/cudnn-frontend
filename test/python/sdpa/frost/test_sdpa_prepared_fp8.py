# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Prepared FP8 launches rebind device scales and storage through the public graph API."""

import sdpa_binding_reference as binding_reference

import math
from contextlib import contextmanager

import pytest
import torch

import cudnn
from frost_test_utils import fp8_engine_names, requires_dsl, requires_pre_rubin_blackwell, select_engine

pytestmark = [pytest.mark.L0, requires_dsl, requires_pre_rubin_blackwell]


@contextmanager
def _cuda_graph():
    """Release the CUDA executable outside later captures, independent of Python GC."""
    graph = torch.cuda.CUDAGraph()
    try:
        yield graph
    finally:
        graph.reset()


def _case(
    *,
    thd=False,
    stats=True,
    amax=True,
    override=False,
    dtype=torch.float8_e4m3fn,
    b=2,
    sq=128,
    skv=128,
    d=128,
    dv=None,
    padded=False,
    output_dtype=torch.bfloat16,
    output_padding=0,
    arch="sm100",
    split_kv=1,
    gate=None,
    sink=None,
    sdpa_kwargs=None,
    heads=(4, 2),
    seq_lens=None,
    independent_o_offsets=False,
    record=None,
    output_batch_stride=0,
    page_size=0,
    runtime_scale=False,
    attn_scale=None,
):
    dv = d if dv is None else dv
    torch.manual_seed(827)
    hq, hk = heads
    g = cudnn.pygraph(
        io_data_type=cudnn.data_type.FP8_E4M3,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
        is_override_shape_enabled=override,
    )
    buffers, tensors, vp = {}, {}, {}
    input_type = cudnn.data_type.FP8_E4M3 if dtype == torch.float8_e4m3fn else cudnn.data_type.FP8_E5M2
    for name, h, seq, dim in (("q", hq, sq, d), ("k", hk, skv, d), ("v", hk, skv, dv)):
        raw = (torch.randn(b, seq, h, dim + (16 if padded else 0), device="cuda") * 0.4).to(dtype)
        buf = raw.reshape(b * seq, h, dim) if thd else raw[..., :dim].transpose(1, 2)
        strides = [seq * h * dim, dim, h * dim, 1] if thd else list(buf.stride())
        if page_size and name != "q":
            # Pages land at random pool slots; unused slots and the tail past skv hold NaN.
            pps = -(-seq // page_size)
            pool = torch.full((b * pps + 3, h, page_size, dim), 0x7F, device="cuda", dtype=torch.uint8).view(dtype)
            table = torch.randperm(b * pps + 3, device="cuda")[: b * pps].to(torch.int32).view(b, 1, pps, 1)
            for i in range(b):
                for p in range(pps):
                    rows = buf[i, :, p * page_size : (p + 1) * page_size]
                    pool[table[i, 0, p], :, : rows.shape[1]] = rows
            t = g.tensor(dim=list(pool.shape), stride=list(pool.stride()), data_type=input_type, name=name)
            buffers[name], buffers[name + "_pool"], tensors[name], vp[t] = buf, pool, t, pool
            tt = g.tensor(dim=list(table.shape), stride=list(table.stride()), data_type=cudnn.data_type.INT32, name=name + "_table")
            buffers[name + "_table"], tensors[name + "_table"], vp[tt] = table, tt, table
            continue
        t = g.tensor(dim=[b, h, seq, dim], stride=strides, data_type=input_type, name=name)
        buffers[name], tensors[name], vp[t] = buf, t, buf
    kwargs = dict(sdpa_kwargs or {})
    if thd:
        for name, seq, h in (("q", sq, hq), ("kv", skv, hk)):
            cu = torch.arange(b + 1, device="cuda", dtype=torch.int32) * seq
            lens = g.tensor(dim=[b if arch == "sm120" else b + 1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.INT32, name="cu_" + name)
            off = g.tensor(dim=[b + 1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.INT32, name="off_" + name)
            vp[lens], vp[off] = (torch.full((b,), seq, device="cuda", dtype=torch.int32) if arch == "sm120" else cu), cu * h * d
            tensors["cu_" + name], tensors["off_" + name] = lens, off
            for role in (("q",) if name == "q" else ("k", "v")):
                tensors[role].set_ragged_offset(off)
            if name == "kv" and dv != d:
                off_v = g.tensor(dim=[b + 1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.INT32, name="off_v")
                tensors["v"].set_ragged_offset(off_v)
                tensors["off_v"], vp[off_v] = off_v, cu * hk * dv
            kwargs[("seq_len_" if arch == "sm120" else "cu_seq_len_") + name] = lens
        kwargs["use_padding_mask"] = True
    if page_size and seq_lens is None:
        seq_lens = ([sq] * b, [skv] * b)
    if page_size:
        assert not thd
        kwargs.update(paged_attention_k_table=tensors["k_table"], paged_attention_v_table=tensors["v_table"], paged_attention_max_seq_len_kv=skv)
    if seq_lens is not None:
        assert not thd
        for name, values in zip(("seq_q", "seq_kv"), seq_lens):
            value = torch.tensor(values, device="cuda", dtype=torch.int32).view(b, 1, 1, 1)
            tensor = g.tensor_like(value)
            buffers[name], tensors[name], vp[tensor] = value, tensor, value
        kwargs.update(use_padding_mask=True, seq_len_q=tensors["seq_q"], seq_len_kv=tensors["seq_kv"])
    for name, val in (("descale_q", 0.8), ("descale_k", 0.9), ("descale_v", 0.7), ("descale_s", 1.0), ("scale_s", 1.0), ("scale_o", 1.3)):
        t = g.tensor(dim=[1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.FLOAT, name=name)
        buf = torch.full((1,), val, device="cuda", dtype=torch.float32)
        buffers[name], tensors[name], vp[t] = buf, t, buf
        kwargs[name] = t
    if sink is not None:
        t = g.tensor_like(sink)
        buffers["sinks"], tensors["sinks"], vp[t] = sink, t, sink
        kwargs["sink_token"] = t
    attn_scale = 1 / math.sqrt(d) if attn_scale is None else attn_scale
    if runtime_scale:
        # TransformerEngine's form: a pass-by-value FP32 scalar, read on the host at execute.
        value = torch.full((1, 1, 1, 1), attn_scale, dtype=torch.float32)
        attn_scale = g.tensor(dim=[1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.FLOAT, is_pass_by_value=True, name="attn_scale")
        tensors["attn_scale"], vp[attn_scale] = attn_scale, value
    o, lse, _, am = g.sdpa_fp8(q=tensors["q"], k=tensors["k"], v=tensors["v"], attn_scale=attn_scale, generate_stats=stats, **kwargs)
    out_type = {
        torch.bfloat16: cudnn.data_type.BFLOAT16,
        torch.float16: cudnn.data_type.HALF,
        torch.float8_e4m3fn: cudnn.data_type.FP8_E4M3,
        torch.float8_e5m2: cudnn.data_type.FP8_E5M2,
    }[output_dtype]
    if gate is not None:
        assert not thd
        o.set_data_type(out_type).set_dim([b, hq, sq, dv]).set_stride([sq * hq * dv, dv, hq * dv, 1])
        gate_t = g.tensor_like(gate)
        buffers["gate"], tensors["gate"], vp[gate_t] = gate, gate_t, gate
        o = g.mul(a=o, b=g.sigmoid(input=gate_t, name="sigmoid_gate"), name="gated_o")
    o.set_output(True).set_data_type(out_type).set_dim([b, hq, sq, dv]).set_stride([sq * hq * dv, dv, hq * dv, 1])
    out = torch.empty((b * sq, hq, dv) if thd else (b, sq, hq, dv), device="cuda", dtype=output_dtype)
    if not thd:
        out = out.transpose(1, 2)
    if output_padding:
        assert not thd
        storage = torch.full((b, sq, hq, dv + output_padding), 12, device="cuda", dtype=output_dtype)
        out = storage[..., :dv].transpose(1, 2)
        buffers["o_storage"] = storage
        o.set_stride(out.stride())
    if thd:
        if dv == d and not independent_o_offsets:
            o.set_ragged_offset(tensors["off_q"])
        else:
            offset_type = cudnn.data_type.INT64 if independent_o_offsets else cudnn.data_type.INT32
            offset_dtype = torch.int64 if independent_o_offsets else torch.int32
            off_o = g.tensor(dim=[b + 1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=offset_type, name="off_o")
            o.set_ragged_offset(off_o)
            tensors["off_o"], vp[off_o] = off_o, torch.arange(b + 1, device="cuda", dtype=offset_dtype) * sq * hq * dv
    if output_batch_stride:
        assert not thd and not output_padding
        out = torch.empty_strided((b, hq, sq, dv), (output_batch_stride, dv, hq * dv, 1), device="cuda", dtype=output_dtype)
        o.set_stride(out.stride())
    buffers["o"], tensors["o"], vp[o] = out, o, out
    if stats:
        lse.set_output(True).set_data_type(cudnn.data_type.FLOAT).set_dim([b, hq, sq, 1])
        if thd:
            lse.set_stride([sq * hq, 1, hq, 1])
            off = g.tensor(dim=[b + 1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.INT32)
            lse.set_ragged_offset(off)
            vp[off] = torch.arange(b + 1, device="cuda", dtype=torch.int32) * sq * hq
            tensors["off_lse"] = off
            lse_buf = torch.empty((b * sq, hq), device="cuda")
        else:
            lse.set_stride([hq * sq, sq, 1, 1])
            lse_buf = torch.empty((b, hq, sq), device="cuda")
        buffers["lse"], tensors["lse"], vp[lse] = lse_buf, lse, lse_buf
    if amax:
        am.set_output(True).set_data_type(cudnn.data_type.FLOAT).set_dim([1, 1, 1, 1]).set_stride([1, 1, 1, 1])
        buffers["amax_o"] = torch.empty((1,), device="cuda")
        tensors["amax_o"], vp[am] = am, buffers["amax_o"]
    g.validate()
    g.build_operation_graph()
    if record is None:
        g.create_execution_plans([cudnn.heur_mode.A])
    else:
        g.create_execution_plan(*record)
    unpacked = {"pack_gqa": False} if arch == "sm120" else {}
    unpack = False
    try:
        chosen = select_engine(g, fp8_engine_names(arch), **unpacked)
    except AssertionError:
        if not (unpacked and override and split_kv > 1):
            raise
        # A dense override graph declared at S_q > 1 proposes no split plan, so a flavor whose ranked unpacked plans all
        # split proposes only packed ones; the explicit split built below unpacks the ranked plan.
        chosen, unpack = select_engine(g, fp8_engine_names(arch)), True
    if unpack or (chosen.knobs.split_kv or 1) != split_kv:
        from dataclasses import replace

        # The auto plan's in-launch reduction (CLUSTER_K_REDUCE) needs at least two KV chunks.
        knobs = replace(chosen.knobs, split_kv=split_kv, sched_policy=0, cluster_reduce=chosen.knobs.cluster_reduce if split_kv > 1 else None)
        if unpack:
            knobs = replace(knobs, pack_gqa=False)
        if split_kv > 1:
            # The auto plan copied above may run its dense unsplit leg at a CGA
            # width the split leg does not build at (the SM100 d128 and d192x128
            # FP8 split legs are cga2-only).  Ask the engine for the split leg's
            # domain of the flavor this graph lands on -- its exact shape or its
            # envelope -- instead of listing shapes here.
            from cudnn.sdpa import graph_analyzer as ga
            from cudnn.sdpa.fwd import engines

            spec = next(s for s in engines.ENGINE_SPECS if s.name == g.get_plan_name_at_index(g._plan_index).split("[")[0])
            domain = engines.effective_cgas(spec.capabilities, g._facts_for(ga.analyze), split_kv)
            if domain and knobs.cga not in domain:
                knobs = replace(knobs, cga=min(domain))
        g.create_execution_plan(chosen.engine_id, knobs)
        g.select_plan(len(g.plans) - 1)
    assert (g.plans[g._plan_index].knobs.split_kv or 1) == split_kv
    g.check_support()
    g.build_plans()
    workspace = torch.empty(max(g.get_workspace_size(), 1), device="cuda", dtype=torch.uint8)
    return g, vp, workspace, buffers, tensors


def _reference(bufs, *, thd, b=2, sq=128, skv=128):
    def dense(x, h, seq):
        return x.reshape(b, seq, h, x.shape[-1]).transpose(1, 2).float() if thd else x.float()

    hq, hk = (4, 2) if thd else (bufs["q"].shape[1], bufs["k"].shape[1])
    q = dense(bufs["q"], hq, sq) * bufs["descale_q"]
    k = dense(bufs["k"], hk, skv).repeat_interleave(hq // hk, 1) * bufs["descale_k"]
    v = dense(bufs["v"], hk, skv).repeat_interleave(hq // hk, 1) * bufs["descale_v"]
    scores = q @ k.transpose(-1, -2) / math.sqrt(bufs["q"].shape[-1])
    if "sinks" in bufs:
        scores_with_sink = torch.cat((scores, bufs["sinks"].view(1, hq, 1, 1).expand(b, hq, sq, 1)), dim=-1)
        out = scores_with_sink.softmax(-1)[..., :-1] @ v
        lse = scores_with_sink.logsumexp(-1)
    else:
        out = scores.softmax(-1) @ v
        lse = scores.logsumexp(-1)
    am = out.abs().amax()
    out *= bufs["scale_o"]
    if "gate" in bufs:
        out *= torch.sigmoid(bufs["gate"].float())
    if thd:
        out = out.transpose(1, 2).reshape(b * sq, hq, bufs["v"].shape[-1])
        lse = lse.transpose(1, 2).reshape(b * sq, hq)
    return out, lse, am


def _check(bufs, *, thd, b=2, sq=128, skv=128):
    ref, stats, am = _reference(bufs, thd=thd, b=b, sq=sq, skv=skv)
    atol = 0.03
    if bufs["o"].dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        # Same quantization-floor rule as the existing FP8 output suite.
        floor = (ref - ref.to(bufs["o"].dtype).float()).abs().max().item()
        atol = max(atol, 3.0 * floor)
    torch.testing.assert_close(bufs["o"].float(), ref, atol=atol, rtol=0.03)
    if "lse" in bufs:
        torch.testing.assert_close(bufs["lse"], stats, atol=0.01, rtol=0.01)
    if "amax_o" in bufs:
        torch.testing.assert_close(bufs["amax_o"][0], am, atol=0.03, rtol=0.03)


@pytest.mark.parametrize("thd", [False, True])
@pytest.mark.parametrize("stats,amax", [(True, True), (False, False)])
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("d,dv", [(128, 128), (192, 128), (256, 256), (512, 512)])
@pytest.mark.parametrize("output_dtype", [torch.bfloat16, torch.float16, torch.float8_e4m3fn, torch.float8_e5m2])
def test_prepared_fp8_rebind_scales_and_buffers(thd, stats, amax, dtype, d, dv, output_dtype, monkeypatch):
    """All scalar output dtypes use the pointer entry, including every THD route."""
    import cutlass.cute.runtime as runtime

    def legacy_fake(*args, **kwargs):
        pytest.fail("prepared launch reentered the legacy tensor compiler")

    monkeypatch.setattr(runtime, "make_fake_tensor", legacy_fake)
    monkeypatch.setattr(runtime, "make_fake_compact_tensor", legacy_fake)
    g, vp, ws, bufs, tensors = _case(d=d, dv=dv, thd=thd, stats=stats, amax=amax, dtype=dtype, output_dtype=output_dtype)
    plan = g._compiled_plans[g._plan_index]
    assert plan._prepared is not None, "FP8 must use the normalized prepared executor"
    for iteration in range(2):
        if iteration:
            for name in ("q", "k", "v", "o", "descale_q", "descale_k", "descale_v", "scale_o"):
                bufs[name] = bufs[name].clone()
                vp[tensors[name]] = bufs[name]
            bufs["descale_q"].fill_(1.9)
            bufs["descale_k"].fill_(1.7)
            bufs["descale_v"].fill_(0.3)
            bufs["scale_o"].fill_(1.8)
            for name in ("lse", "amax_o"):
                if name in bufs:
                    bufs[name] = bufs[name].clone()
                    vp[tensors[name]] = bufs[name]
            ws = torch.empty_like(ws)
        bufs["o"].fill_(float("nan"))
        if amax:
            bufs["amax_o"].fill_(999)
        g.execute(vp, ws)
        _check(bufs, thd=thd)


@pytest.mark.parametrize("thd", [False, True])
@pytest.mark.parametrize("d,dv", [(128, 128), (192, 128), (256, 256), (512, 512)])
@pytest.mark.parametrize("output_dtype", [torch.bfloat16, torch.float16, torch.float8_e4m3fn, torch.float8_e5m2])
def test_prepared_fp8_capture_replay_reads_current_scales(thd, monkeypatch, d, dv, output_dtype):
    g, vp, ws, bufs, _ = _case(d=d, dv=dv, thd=thd, output_dtype=output_dtype)
    assert g._compiled_plans[g._plan_index]._prepared is not None
    g.execute(vp, ws)
    torch.cuda.synchronize()
    import cutlass.cute as cute

    monkeypatch.setattr(cute, "compile", lambda *a, **k: pytest.fail("execute must not compile"))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with _cuda_graph() as graph:
        with torch.cuda.stream(stream):
            torch.cuda.set_sync_debug_mode("error")
            try:
                before = torch.cuda.memory_stats()["allocation.all.allocated"]
                g.execute(vp, ws)
                assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
            finally:
                torch.cuda.set_sync_debug_mode("default")
            with torch.cuda.graph(graph, stream=stream):
                g.execute(vp, ws)
        torch.cuda.current_stream().wait_stream(stream)
        for value in (0.4, 1.1):
            bufs["descale_v"].fill_(value)
            bufs["o"].fill_(float("nan"))
            bufs["amax_o"].fill_(999)
            graph.replay()
            _check(bufs, thd=thd)


@pytest.mark.parametrize("thd", [False, True])
def test_prepared_fp8_declared_override_is_admitted(thd):
    g, vp, ws, bufs, _ = _case(thd=thd, override=True)
    assert g._compiled_plans[g._plan_index]._prepared is not None
    g.execute(vp, ws)
    _check(bufs, thd=thd)


@pytest.mark.parametrize("thd", [False, True])
@pytest.mark.parametrize("d,dv", [(128, 128), (192, 128), (256, 256), (512, 512)])
def test_prepared_fp8_bounded_batch_override(thd, monkeypatch, d, dv):
    g, vp, ws, bufs, tensors = _case(d=d, dv=dv, thd=thd, override=True)
    plan = g._compiled_plans[g._plan_index]
    assert plan._prepared is not None
    owner = plan._prepared.spec.owner
    uids, shapes, strides = [], [], []
    for name in ("q", "k", "v", "o", "lse"):
        t = tensors[name]
        bufs[name] = bufs[name][: 128 if thd else 1].clone()
        vp[t] = bufs[name]
        shape = list(t.get_dim())
        shape[0] = 1
        uids.append(t.get_uid())
        shapes.append(shape)
        strides.append(list(t.get_stride()))
    if thd:
        for name in ("cu_q", "cu_kv", "off_q", "off_kv", "off_lse") + (("off_v", "off_o") if d != dv else ()):
            t = tensors[name]
            vp[t] = vp[t][:2].clone()
            uids.append(t.get_uid())
            shapes.append([2, 1, 1, 1])
            strides.append([1, 1, 1, 1])
    import cutlass.cute as cute

    monkeypatch.setattr(cute, "compile", lambda *a, **k: pytest.fail("an override must reuse the artifact"))
    if not thd and plan._prepared.spec.lpt_grid_fixed:
        monkeypatch.setattr(plan._prepared.spec, "fn", lambda *a: pytest.fail("invalid override must not launch"))
        if plan._prepared.spec.native is not None:
            monkeypatch.setattr(plan._prepared.spec, "native", cudnn._pybind_module._SdpaDenseBinder(plan._prepared.spec))
        with pytest.raises(ValueError, match="grouped LPT schedule"):
            g.execute(vp, ws, override_uids=uids, override_shapes=shapes, override_strides=strides)
        return
    g.execute(vp, ws, override_uids=uids, override_shapes=shapes, override_strides=strides)
    assert plan._prepared.spec.owner is owner
    _check(bufs, thd=thd, b=1)


@pytest.mark.parametrize("role,kind", [("descale_q", "span"), ("scale_o", "alignment"), ("amax_o", "alias"), ("amax_o", "bare_alias")])
def test_prepared_fp8_invalid_scalars_do_not_launch(role, kind, monkeypatch):
    from cudnn.sdpa.fwd import prepared as prep

    g, vp, ws, bufs, _ = _case()
    spec = g._compiled_plans[g._plan_index]._prepared.spec
    facts = {name: prep.facts_of_tensor(t) for name, t in bufs.items()}
    if kind == "span":
        facts[role] = facts[role]._replace(span=0)
    elif kind == "alignment":
        facts[role] = facts[role]._replace(ptr=facts[role].ptr + 1)
    else:
        facts[role] = facts[role]._replace(ptr=facts["scale_o"].ptr)
        if kind == "bare_alias":
            facts[role] = facts[role]._replace(span=-1)
            facts["scale_o"] = facts["scale_o"]._replace(span=-1)
    monkeypatch.setattr(spec, "fn", lambda *a: pytest.fail("invalid scalar reached the kernel"))
    monkeypatch.setattr(prep._buffers, "memset_zero_async", lambda *a: pytest.fail("invalid scalar mutated output"))
    with pytest.raises(ValueError, match=role):
        binding_reference.execute_quantized(spec, facts, ws.data_ptr(), None, 0)


@pytest.mark.parametrize("bare", [False, True])
def test_prepared_fp8_workspace_overlap_is_rejected(bare, monkeypatch):
    from cudnn.sdpa.fwd import prepared as prep

    g, vp, ws, bufs, _ = _case()
    spec = g._compiled_plans[g._plan_index]._prepared.spec
    facts = {name: prep.facts_of_tensor(t) for name, t in bufs.items()}
    if bare:
        facts["q"] = facts["q"]._replace(span=-1)
    monkeypatch.setattr(spec, "fn", lambda *a: pytest.fail("aliased workspace reached the kernel"))
    with pytest.raises(ValueError, match="workspace overlaps"):
        binding_reference.execute_quantized(spec, facts, facts["q"].ptr, None, 0)


@pytest.mark.parametrize("thd", [False, True])
@pytest.mark.parametrize("d,dv", [(128, 128), (192, 128), (256, 256), (512, 512)])
def test_prepared_fp8_graph_and_adapter_bind_the_same_frame(thd, monkeypatch, d, dv):
    g, vp, ws, bufs, _ = _case(d=d, dv=dv, thd=thd)
    plan = g._compiled_plans[g._plan_index]
    prepared = plan._prepared
    assert prepared is not None
    frames = []
    original = prepared.spec.fn

    def record(*args):
        frames.append(args)
        return original(*args)

    monkeypatch.setattr(prepared.spec, "fn", record)
    if prepared.spec.native is not None:
        monkeypatch.setattr(prepared.spec, "native", type(prepared.spec.native)(prepared.spec))
    g.execute(vp, ws)
    _check(bufs, thd=thd)
    plan._prepared, plan.takes_variant_pack = None, False
    try:
        g.execute(vp, ws)
        _check(bufs, thd=thd)
    finally:
        plan._prepared, plan.takes_variant_pack = prepared, True
    assert len(frames) == 2
    for i, name in enumerate(prepared.spec.order):
        if name != "stream":
            assert str(frames[0][i]) == str(frames[1][i]), name


@pytest.mark.parametrize("thd", [False, True])
def test_prepared_fp8_accepts_declared_bare_scalar_pointers(thd):
    g, vp, ws, bufs, tensors = _case(thd=thd)
    for name in ("descale_q", "descale_k", "descale_v", "scale_o", "amax_o"):
        vp[tensors[name]] = bufs[name].data_ptr()
    g.execute(vp, ws)
    _check(bufs, thd=thd)


@pytest.mark.gpu_exclusive
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("d,dv", [(128, 128), (192, 128), (256, 256), (512, 512)])
def test_prepared_fp8_thd_output_row_stride_above_int32(dtype, d, dv, thd=True):
    """The Int64 host ABI must not narrow again in device-side descriptor setup."""
    row_stride = 2**32 + 4 * dv
    if torch.cuda.mem_get_info()[0] < 2 * row_stride + 2**30:
        pytest.skip("wide physical row-stride regression needs 9 GiB free")
    g, vp, ws, bufs, tensors = _case(d=d, dv=dv, thd=thd, override=True, dtype=dtype, sq=1, skv=64, independent_o_offsets=thd)
    plan = g._compiled_plans[g._plan_index]
    assert plan._prepared is not None
    owner = plan._prepared.spec.owner
    try:
        shape = (2, 4, dv) if thd else (2, 4, 1, dv)
        strides = (row_stride, dv, 1) if thd else (row_stride, dv, 4 * dv, 1)
        bufs["o"] = torch.empty_strided(shape, strides, device="cuda", dtype=torch.bfloat16)
    except torch.OutOfMemoryError:
        # A concurrent pytest worker may consume memory after the precheck.
        # Numerical failures and launch errors remain outside this guard.
        pytest.skip("wide physical row-stride storage unavailable under current GPU memory pressure")
    vp[tensors["o"]] = bufs["o"]
    if thd:
        # Origins count physical elements; Q keeps its compact offsets when O moves.
        vp[tensors["off_o"]] = torch.arange(3, device="cuda", dtype=torch.int64) * row_stride
    overrides = dict(
        override_uids=[tensors["o"].get_uid()], override_shapes=[[2, 4, 1, dv]], override_strides=[[4 * dv, dv, row_stride, 1] if thd else list(strides)]
    )
    bufs["o"].fill_(float("nan"))
    g.execute(vp, ws, **overrides)
    _check(bufs, thd=thd, sq=1, skv=64)
    with _cuda_graph() as graph:
        with torch.cuda.graph(graph):
            g.execute(vp, ws, **overrides)
        bufs["descale_v"].fill_(0.3)
        bufs["o"].fill_(float("nan"))
        bufs["lse"].fill_(float("nan"))
        bufs["amax_o"].fill_(999)
        graph.replay()
        _check(bufs, thd=thd, sq=1, skv=64)
        assert plan._prepared.spec.owner is owner


@pytest.mark.parametrize("d,dv", [(128, 128), (192, 128), (256, 256), (512, 512)])
def test_prepared_fp8_dense_kv_override(d, dv, monkeypatch):
    import cutlass.cute as cute

    g, vp, ws, bufs, tensors = _case(d=d, dv=dv, skv=256, override=True)
    owner = g._compiled_plans[g._plan_index]._prepared.spec.owner
    for name in ("k", "v"):
        bufs[name] = bufs[name][:, :, :128]
        vp[tensors[name]] = bufs[name]
    monkeypatch.setattr(cute, "compile", lambda *a, **k: pytest.fail("override must reuse the artifact"))
    g.execute(
        vp,
        ws,
        override_uids=[tensors[n].get_uid() for n in ("k", "v")],
        override_shapes=[list(bufs[n].shape) for n in ("k", "v")],
        override_strides=[list(bufs[n].stride()) for n in ("k", "v")],
    )
    _check(bufs, thd=False, skv=128)
    assert g._compiled_plans[g._plan_index]._prepared.spec.owner is owner


@pytest.mark.parametrize("d,dv", [(128, 128), (192, 128), (256, 256), (512, 512)])
def test_prepared_fp8_dense_input_strides(d, dv):
    """In particular, D192's rank-five K descriptor must use the caller's pitch."""
    g, vp, ws, bufs, tensors = _case(d=d, dv=dv, padded=True)
    assert g._compiled_plans[g._plan_index]._prepared is not None
    g.execute(vp, ws)
    _check(bufs, thd=False)
    with _cuda_graph() as captured:
        with torch.cuda.graph(captured):
            g.execute(vp, ws)
        bufs["descale_k"].fill_(1.5)
        bufs["o"].fill_(float("nan"))
        captured.replay()
        _check(bufs, thd=False)


@pytest.mark.parametrize("d,dv", [(128, 128), (192, 128), (256, 256), (512, 512)])
def test_prepared_fp8_empty_thd_resets_amax_without_attention(d, dv, monkeypatch):
    """An empty packed Q has no host launch, but its reduction output is zero."""
    g, vp, ws, bufs, tensors = _case(d=d, dv=dv, thd=True)
    for name in ("q", "o", "lse"):
        buf = bufs[name]
        bufs[name] = torch.empty((0, *buf.shape[1:]), device=buf.device, dtype=buf.dtype)
        vp[tensors[name]] = bufs[name]
    for name in ("cu_q", "off_q", "off_o", "off_lse"):
        if name in tensors:
            vp[tensors[name]] = torch.zeros_like(vp[tensors[name]])
    spec = g._compiled_plans[g._plan_index]._prepared.spec
    monkeypatch.setattr(spec, "fn", lambda *a: pytest.fail("empty Q must not launch attention"))
    if spec.native is not None:
        monkeypatch.setattr(spec, "native", type(spec.native)(spec))
    bufs["amax_o"].fill_(999)
    g.execute(vp, ws)
    torch.testing.assert_close(bufs["amax_o"], torch.zeros_like(bufs["amax_o"]))
    with _cuda_graph() as captured:
        with torch.cuda.graph(captured):
            g.execute(vp, ws)
        bufs["amax_o"].fill_(999)
        captured.replay()
        torch.testing.assert_close(bufs["amax_o"], torch.zeros_like(bufs["amax_o"]))


@pytest.mark.parametrize("output_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("padding", [8, 16])
def test_fp8_output_pitch_requires_native_byte_alignment(output_dtype, padding, monkeypatch):
    """One-byte O needs 16-element TMA alignment; unsupported pitches decline."""
    if padding == 8:
        with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="o: native dense forward.*16-byte outer-stride alignment"):
            _case(output_dtype=output_dtype, output_padding=padding)
        return
    g, vp, ws, bufs, _ = _case(output_dtype=output_dtype, output_padding=padding)
    plan = g._compiled_plans[g._plan_index]
    assert plan._prepared is not None
    prepared_calls = []
    execute = plan._prepared.execute

    def record(*args, **kwargs):
        prepared_calls.append(True)
        return execute(*args, **kwargs)

    monkeypatch.setattr(plan._prepared, "execute", record)
    g.execute(vp, ws)
    assert len(prepared_calls) == 1
    _check(bufs, thd=False)
    with _cuda_graph() as captured:
        with torch.cuda.graph(captured):
            g.execute(vp, ws)
        assert len(prepared_calls) == 2
        bufs["descale_v"].mul_(0.5)
        bufs["o"].fill_(float("nan"))
        captured.replay()
        _check(bufs, thd=False)
        assert torch.all(bufs["o_storage"][..., 128:] == 12)


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("output_dtype", [torch.float16, torch.bfloat16, torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("pack", [False, True])
@pytest.mark.parametrize("b,batch_stride", [(2, 0), (4, 2**31 - 65536), (2, 2**32 + 65536)], ids=["compact", "wide_product", "wide_stride"])
def test_decode_fp8_physical_output_strides_replay(dtype, output_dtype, pack, b, batch_stride):
    """The actual swap-AB body addresses wide O pitches in elements for every scalar output type."""
    import inspect

    from determinism_utils import assert_bitwise, snapshot

    from cudnn.engines.manifest import MANIFEST
    from cudnn.sdpa.fwd.engines import SdpaFwdKnobs
    from cudnn.sdpa.fwd.kernels.sm100.d128_fp8_swap_ab.contract import NAME

    family = next(f for f in MANIFEST if f.name == "frost_sdpa_fwd")
    knobs = SdpaFwdKnobs(tile_m=16, tile_n=128, cga=1, pack_gqa=pack, split_kv=1, sched_policy=0)
    g, vp, ws, bufs, _ = _case(
        b=b,
        sq=1,
        skv=128,
        dtype=dtype,
        output_dtype=output_dtype,
        output_batch_stride=batch_stride,
        record=(family.offered_ids()[NAME], knobs.to_public()),
    )
    assert g.selected_engine.name == NAME
    compiled = g._compiled_plans[g._plan_index]._compiled
    assert compiled.kernel_template == "decode_d128_fp8"
    api = inspect.getclosurevars(compiled.default_stream).nonlocals["api"]
    assert api._k_mod.__file__.endswith("/sm100/d128_fp8_swap_ab/kernel.py")
    bufs["o"].fill_(11)
    g.execute(vp, ws)
    _check(bufs, thd=False, b=b, sq=1, skv=128)
    baseline = snapshot({name: bufs[name] for name in ("o", "lse", "amax_o")})
    original_v = bufs["v"].clone()
    with _cuda_graph() as capture:
        with torch.cuda.graph(capture):
            previous = torch.cuda.get_sync_debug_mode()
            torch.cuda.set_sync_debug_mode("error")
            try:
                g.execute(vp, ws)
            finally:
                torch.cuda.set_sync_debug_mode(previous)
        capture.replay()
        assert_bitwise({name: bufs[name] for name in baseline}, baseline, "unchanged wide-output replay")
        bufs["v"].copy_((-0.5 * bufs["v"].float()).to(dtype))
        bufs["descale_v"].fill_(0.3)
        bufs["scale_o"].fill_(1.7)
        bufs["o"].fill_(11)
        bufs["lse"].fill_(float("nan"))
        bufs["amax_o"].fill_(999)
        capture.replay()
        _check(bufs, thd=False, b=b, sq=1, skv=128)
        bufs["v"].copy_(original_v)
        bufs["descale_v"].fill_(0.7)
        bufs["scale_o"].fill_(1.3)
        bufs["o"].fill_(11)
        bufs["lse"].fill_(float("nan"))
        bufs["amax_o"].fill_(999)
        capture.replay()
        assert_bitwise({name: bufs[name] for name in baseline}, baseline, "restored wide-output replay")
