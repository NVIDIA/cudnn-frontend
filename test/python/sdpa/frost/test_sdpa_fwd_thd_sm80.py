# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SM80 packed-THD forward through the graph API (issue #377). The same suite runs the SM80 bodies compiled for a
later part (cc 9.0, 10.0, 10.3, 10.7, 12.0, 12.1) through that part's ``sdpa_fwd_prefill_sm80_later_parts`` row."""

from __future__ import annotations

import math

import pytest
import torch

import cudnn
from cudnn.sdpa import graph_analyzer as ga
from cudnn.sdpa.fwd import engines as fwd_engines
from frost_test_utils import half_engine_names, requires_dsl, select_engine, sm80_owner

from cudnn.sdpa.native_sm80 import SM80_FORWARD_LATER_PARTS

_CC = tuple(torch.cuda.get_device_capability()) if torch.cuda.is_available() else None
_LATER_PART = _CC in SM80_FORWARD_LATER_PARTS
_SM80 = pytest.mark.skipif(
    (_CC != (8, 0) and not _LATER_PART) or not cudnn.frost.cutedsl_runtime_available(_CC),
    reason="needs an SM80 (A100) GPU or a later part that runs the SM80 bodies, and a CuTe DSL that builds for it",
)
pytestmark = [pytest.mark.L0, _SM80, requires_dsl]
_ENGINE = "sdpa_fwd_prefill_sm80"
_LATER_PARTS_ROW = "sdpa_fwd_prefill_sm80_later_parts"


def _engines():
    """The engines a graph of this suite is pinned to on this device."""
    return (_LATER_PARTS_ROW,) if _LATER_PART else half_engine_names("sm80")


def _owner(d_qk, d_v, paged=False):
    return _LATER_PARTS_ROW if _LATER_PART else sm80_owner(d_qk, d_v, paged)


def _make_graph(
    lens_q,
    lens_kv,
    *,
    h=2,
    hkv=None,
    d=128,
    dv=None,
    dtype=torch.float16,
    causal=False,
    bottom_right=False,
    cu_lens=False,
    stats_layout="head_major",
    cap_extra=0,
    stats_output=True,
    stats_log2=False,
    sdpa_kwargs=None,
    declare_total=True,
    skv_max=None,
    sq_max=None,
):
    b = len(lens_q)
    assert b == len(lens_kv)
    hkv = h if hkv is None else hkv
    dv = d if dv is None else dv
    dev = "cuda"
    sq, skv = max(lens_q), max(lens_kv)
    sq = sq if sq_max is None else sq_max
    skv = skv if skv_max is None else skv_max
    tq, tkv = sum(lens_q), sum(lens_kv)
    io = cudnn.data_type.HALF if dtype == torch.float16 else cudnn.data_type.BFLOAT16
    graph = cudnn.pygraph(io_data_type=io, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    vp = {}
    cu_q = [0]
    cu_kv = [0]
    for nq, nkv in zip(lens_q, lens_kv, strict=True):
        cu_q.append(cu_q[-1] + nq)
        cu_kv.append(cu_kv[-1] + nkv)

    def port(name, smax, total, cu, nh, dd):
        stride = (smax * nh * dd, dd, nh * dd, 1)
        node = graph.tensor(name=name, dim=(b, nh, smax, dd), stride=stride, data_type=io)
        offset = graph.tensor(name=f"{name}_ro", dim=(b + 1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT64)
        node.set_ragged_offset(offset)
        vp[offset] = (torch.tensor(cu, dtype=torch.int64, device=dev) * nh * dd).view(b + 1, 1, 1, 1)
        vp[node] = torch.randn(1, total + cap_extra, nh, dd, dtype=dtype, device=dev)
        if cap_extra:
            vp[node][0, total:] = float("nan")
        return node

    q = port("q", sq, tq, cu_q, h, d)
    k = port("k", skv, tkv, cu_kv, hkv, d)
    v = port("v", skv, tkv, cu_kv, hkv, dv)
    q_is_cu, kv_is_cu = (cu_lens, cu_lens) if isinstance(cu_lens, bool) else cu_lens
    nq_lens, nkv_lens = b + int(q_is_cu), b + int(kv_is_cu)
    q_len = graph.tensor(name="cu_seq_len_q" if q_is_cu else "seq_len_q", dim=(nq_lens, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT32)
    kv_len = graph.tensor(name="cu_seq_len_kv" if kv_is_cu else "seq_len_kv", dim=(nkv_lens, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT32)
    vp[q_len] = torch.tensor(cu_q if q_is_cu else lens_q, dtype=torch.int32, device=dev).view(nq_lens, 1, 1, 1)
    vp[kv_len] = torch.tensor(cu_kv if kv_is_cu else lens_kv, dtype=torch.int32, device=dev).view(nkv_lens, 1, 1, 1)
    kw = dict(
        name="sdpa",
        q=q,
        k=k,
        v=v,
        attn_scale=1 / math.sqrt(d),
        generate_stats=stats_output,
        use_padding_mask=True,
        use_causal_mask=causal,
        use_causal_mask_bottom_right=bottom_right,
        stats_use_log2=stats_log2,
    )
    if declare_total:
        kw.update(max_total_seq_len_q=tq, max_total_seq_len_kv=tkv)
    kw.update({("cu_seq_len_q" if q_is_cu else "seq_len_q"): q_len, ("cu_seq_len_kv" if kv_is_cu else "seq_len_kv"): kv_len})
    kw.update(sdpa_kwargs or {})
    o, stats = graph.sdpa(**kw)
    o.set_output(True).set_data_type(io).set_dim((b, h, sq, dv)).set_stride((sq * h * dv, dv, h * dv, 1))
    o_ro = graph.tensor(name="o_ro", dim=(b + 1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT64)
    o.set_ragged_offset(o_ro)
    vp[o_ro] = (torch.tensor(cu_q, dtype=torch.int64, device=dev) * h * dv).view(b + 1, 1, 1, 1)
    vp[o] = torch.full((1, tq + cap_extra, h, dv), float("nan"), dtype=dtype, device=dev)

    if stats_output:
        stats.set_output(True).set_data_type(cudnn.data_type.FLOAT)
        if stats_layout in ("head_major", "head_major_padded"):
            head_stride = tq if stats_layout == "head_major" else ((tq + 63) // 64) * 64
            stats.set_dim((b, h, sq, 1)).set_stride((h * head_stride, head_stride, 1, 1))
        else:
            assert stats_layout == "token_major"
            stats.set_dim((b, h, sq, 1)).set_stride((sq * h, 1, h, 1))
        stats_ro = graph.tensor(name="stats_ro", dim=(b + 1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT64)
        stats.set_ragged_offset(stats_ro)
        vp[stats_ro] = (torch.tensor(cu_q, dtype=torch.int64, device=dev) * (h if stats_layout == "token_major" else 1)).view(b + 1, 1, 1, 1)
        vp[stats] = torch.full((tq, h) if stats_layout == "token_major" else (1, h, head_stride), float("nan"), dtype=torch.float32, device=dev)
    return graph, vp, (q, k, v, o, stats), (cu_q, cu_kv)


def _plan(graph):
    _build_plan(graph)
    return torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")


def _build_plan(graph):
    graph.validate()
    graph.build_operation_graph()
    graph.create_execution_plans([cudnn.heur_mode.A])
    select_engine(graph, _engines())
    graph.check_support()
    graph.build_plans()


@pytest.mark.parametrize(
    "dtype,hkv,d,dv,causal,bottom_right,cu_lens,stats_layout,stats_output,stats_log2",
    [
        (torch.float16, 2, 128, 128, False, False, False, "head_major", True, False),
        (torch.bfloat16, 1, 128, 128, True, False, False, "head_major", True, False),
        (torch.float16, 2, 64, 64, False, False, False, "head_major", True, False),
        (torch.bfloat16, 1, 192, 128, False, False, False, "head_major", True, False),
        (torch.float16, 2, 256, 256, True, False, False, "head_major", True, False),
        (torch.float16, 2, 128, 128, False, False, True, "head_major", True, False),
        (torch.float16, 2, 128, 128, False, False, (True, False), "head_major", True, False),
        (torch.float16, 2, 128, 128, False, False, (False, True), "head_major", True, False),
        (torch.float16, 2, 64, 64, False, False, True, "head_major", True, False),
        (torch.bfloat16, 1, 192, 128, False, False, True, "head_major", True, False),
        (torch.float16, 2, 256, 256, False, False, True, "head_major", True, False),
        (torch.float16, 2, 128, 128, False, False, False, "token_major", True, False),
        (torch.float16, 2, 128, 128, False, False, False, "head_major_padded", True, False),
        (torch.bfloat16, 2, 128, 128, False, True, False, "head_major", True, True),
        (torch.float16, 2, 128, 128, False, False, False, "head_major", False, False),
    ],
    ids=(
        "d128_fp16",
        "d128_bf16_gqa_causal",
        "d64_fp16",
        "d192x128_bf16_gqa",
        "d256_fp16_causal",
        "d128_cu_lens",
        "d128_cu_q_only",
        "d128_cu_kv_only",
        "d64_cu_lens",
        "d192x128_cu_lens",
        "d256_cu_lens",
        "d128_token_major_stats",
        "d128_padded_head_stride",
        "d128_bottom_right_log2",
        "d128_no_stats",
    ),
)
def test_graph_thd_forward_unequal_lengths(dtype, hkv, d, dv, causal, bottom_right, cu_lens, stats_layout, stats_output, stats_log2):
    torch.manual_seed(7)
    graph, vp, nodes, (cu_q, cu_kv) = _make_graph(
        (144, 96),
        (160, 128),
        hkv=hkv,
        d=d,
        dv=dv,
        dtype=dtype,
        causal=causal,
        bottom_right=bottom_right,
        cu_lens=cu_lens,
        stats_layout=stats_layout,
        stats_output=stats_output,
        stats_log2=stats_log2,
    )
    q, k, v, o, stats = nodes
    offset_buffers = {node.get_name(): tensor.view(-1) for node, tensor in vp.items() if node.get_name().endswith("_ro")}
    for name, cu, heads, width in (("q", cu_q, 2, d), ("k", cu_kv, hkv, d), ("v", cu_kv, hkv, dv), ("o", cu_q, 2, dv)):
        expected = torch.tensor(cu, dtype=torch.int64, device="cuda") * heads * width
        torch.testing.assert_close(offset_buffers[f"{name}_ro"], expected)
    facts = ga.analyze(graph)
    assert facts is not None and facts.thd and facts.packed_layout
    caps = next(spec.capabilities for spec in fwd_engines.ENGINE_SPECS if spec.name == _owner(facts.d_qk, facts.d_v, facts.has_paged_kv))
    assert fwd_engines.mismatch(caps, facts) is None

    workspace = _plan(graph)
    graph.execute(vp, workspace)
    torch.cuda.synchronize()

    scale = 1 / math.sqrt(d)
    for batch in range(2):
        q_slice = vp[q][0, cu_q[batch] : cu_q[batch + 1]].transpose(0, 1).double()
        k_slice = vp[k][0, cu_kv[batch] : cu_kv[batch + 1]].transpose(0, 1).double()
        v_slice = vp[v][0, cu_kv[batch] : cu_kv[batch + 1]].transpose(0, 1).double()
        if hkv != 2:
            k_slice = k_slice.repeat_interleave(2 // hkv, dim=0)
            v_slice = v_slice.repeat_interleave(2 // hkv, dim=0)
        scores = (q_slice @ k_slice.transpose(-1, -2)) * scale
        if causal:
            masked = torch.ones(scores.shape[-2:], dtype=torch.bool, device="cuda").triu(1)
            scores = scores.masked_fill(masked, float("-inf"))
        if bottom_right:
            nq, nkv = scores.shape[-2:]
            qi = torch.arange(nq, device="cuda").view(nq, 1)
            ki = torch.arange(nkv, device="cuda").view(1, nkv)
            scores = scores.masked_fill(ki > qi + (nkv - nq), float("-inf"))
        ref_o = (scores.softmax(-1) @ v_slice).transpose(0, 1)
        ref_lse = scores.logsumexp(-1) * (math.log2(math.e) if stats_log2 else 1)
        got_o = vp[o][0, cu_q[batch] : cu_q[batch + 1]]
        torch.testing.assert_close(got_o.float(), ref_o.float(), rtol=1e-2, atol=4e-3)
        if stats_output:
            got_lse = vp[stats][cu_q[batch] : cu_q[batch + 1]].T if stats_layout == "token_major" else vp[stats][0, :, cu_q[batch] : cu_q[batch + 1]]
            torch.testing.assert_close(got_lse, ref_lse.float(), rtol=3e-2, atol=5e-2)


def _check_graph_thd_scale_and_replay(scale, d, dv):
    torch.manual_seed(13)
    graph, vp, nodes, (cu_q, cu_kv) = _make_graph((129, 64), (65, 95), hkv=1, d=d, dv=dv, bottom_right=True, cap_extra=32, sdpa_kwargs={"attn_scale": scale})
    q, k, v, o, stats = nodes
    workspace = _plan(graph)

    def check():
        for batch in range(2):
            qs = vp[q][0, cu_q[batch] : cu_q[batch + 1]].transpose(0, 1).double()
            ks = vp[k][0, cu_kv[batch] : cu_kv[batch + 1]].transpose(0, 1).double().repeat_interleave(2, dim=0)
            vs = vp[v][0, cu_kv[batch] : cu_kv[batch + 1]].transpose(0, 1).double().repeat_interleave(2, dim=0)
            nq, nkv = qs.shape[1], ks.shape[1]
            qi = torch.arange(nq, device=qs.device).view(nq, 1)
            ki = torch.arange(nkv, device=qs.device).view(1, nkv)
            scores = ((qs @ ks.transpose(-1, -2)) * scale).masked_fill(ki > qi + nkv - nq, float("-inf"))
            expected = (scores.softmax(-1).nan_to_num() @ vs).transpose(0, 1).float()
            torch.testing.assert_close(vp[o][0, cu_q[batch] : cu_q[batch + 1]].float(), expected, rtol=1e-2, atol=4e-3)
            torch.testing.assert_close(vp[stats][0, :, cu_q[batch] : cu_q[batch + 1]], scores.logsumexp(-1).float(), rtol=3e-2, atol=5e-2)
        assert torch.count_nonzero(vp[o][0, :64]) == 0
        assert torch.isneginf(vp[stats][0, :, :64]).all()
        assert torch.isnan(vp[o][0, cu_q[-1] :]).all()

    graph.execute(vp, workspace)
    torch.cuda.synchronize()
    check()
    captured = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(captured):
            graph.execute(vp, workspace)
        vp[v].mul_(0.5)
        vp[o].fill_(float("nan"))
        vp[stats].fill_(float("nan"))
        captured.replay()
        torch.cuda.synchronize()
        check()
    finally:
        captured.reset()


@pytest.mark.parametrize("scale", [0.0, -0.125, 0.125])
@pytest.mark.parametrize("d,dv", [(64, 64), (192, 128)])
def test_graph_thd_nonpositive_scale_and_replay(scale, d, dv):
    _check_graph_thd_scale_and_replay(scale, d, dv)


def test_graph_thd_zero_kv_and_poisoned_tail():
    """A keyless sequence is zero/-inf; unused capacity must not contaminate its neighbor."""
    torch.manual_seed(11)
    graph, vp, nodes, (cu_q, cu_kv) = _make_graph((96, 144), (0, 160), cap_extra=32)
    q, k, v, o, stats = nodes
    graph.execute(vp, _plan(graph))
    torch.cuda.synchronize()

    assert torch.count_nonzero(vp[o][0, : cu_q[1]]) == 0
    assert torch.isneginf(vp[stats][0, :, : cu_q[1]]).all()
    assert torch.isnan(vp[o][0, cu_q[-1] :]).all()
    q1 = vp[q][0, cu_q[1] : cu_q[2]].transpose(0, 1).double()
    k1 = vp[k][0, cu_kv[1] : cu_kv[2]].transpose(0, 1).double()
    v1 = vp[v][0, cu_kv[1] : cu_kv[2]].transpose(0, 1).double()
    scores = (q1 @ k1.transpose(-1, -2)) / math.sqrt(128)
    torch.testing.assert_close(vp[o][0, cu_q[1] : cu_q[2]].float(), (scores.softmax(-1) @ v1).transpose(0, 1).float(), rtol=1e-2, atol=4e-3)
    torch.testing.assert_close(vp[stats][0, :, cu_q[1] : cu_q[2]], scores.logsumexp(-1).float(), rtol=3e-2, atol=5e-2)


def test_graph_thd_all_kv_empty():
    graph, vp, nodes, _ = _make_graph((96, 144), (0, 0), skv_max=128)
    facts = ga.analyze(graph)
    caps = next(spec.capabilities for spec in fwd_engines.ENGINE_SPECS if spec.name == _owner(facts.d_qk, facts.d_v, facts.has_paged_kv))
    assert fwd_engines.mismatch(caps, facts) is None
    graph.execute(vp, _plan(graph))
    torch.cuda.synchronize()
    assert torch.count_nonzero(vp[nodes[3]]) == 0
    assert torch.isneginf(vp[nodes[4]]).all()


def test_graph_thd_all_q_empty():
    graph, vp, nodes, _ = _make_graph((0, 0), (96, 144), sq_max=128)
    facts = ga.analyze(graph)
    caps = next(spec.capabilities for spec in fwd_engines.ENGINE_SPECS if spec.name == _owner(facts.d_qk, facts.d_v, facts.has_paged_kv))
    assert fwd_engines.mismatch(caps, facts) is None
    graph.execute(vp, _plan(graph))
    torch.cuda.synchronize()
    assert vp[nodes[3]].numel() == 0
    assert vp[nodes[4]].numel() == 0


def test_graph_thd_execute_does_not_allocate_or_sync(monkeypatch):
    from cudnn.sdpa.fwd.kernels.sm80 import prepared_host

    compile_thd_host = prepared_host.compile_thd_host
    launches = []

    def compile_spy(*args, **kwargs):
        assert kwargs["initialize_outputs"] is False
        artifact, launch = compile_thd_host(*args, **kwargs)

        def launch_spy(*launch_args):
            import inspect

            # Physical-origin operands append after the legacy stream slot.
            aux_index = tuple(inspect.signature(inspect.unwrap(prepared_host.thd_host)).parameters).index("aux_strides")
            assert launch_args[aux_index] == (1, 1, 1)
            launches.append(True)
            return launch(*launch_args)

        return artifact, launch_spy

    monkeypatch.setattr(prepared_host, "compile_thd_host", compile_spy)
    graph, vp, nodes, _ = _make_graph((144, 96), (160, 128))
    workspace = _plan(graph)
    graph.execute(vp, workspace)
    torch.cuda.synchronize()
    ref = vp[nodes[3]].clone()
    assert len(launches) == 1, "THD graph did not use the prepared pointer host"

    before = torch.cuda.memory_stats()["allocation.all.allocated"]
    for _ in range(3):
        graph.execute(vp, workspace)
    torch.cuda.synchronize()
    after = torch.cuda.memory_stats()["allocation.all.allocated"]
    assert after == before, f"THD graph execute allocated {after - before} CUDA blocks"
    assert len(launches) == 4
    torch.testing.assert_close(vp[nodes[3]], ref, rtol=0, atol=0)

    prior_mode = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        with pytest.raises(RuntimeError):
            torch.zeros(1, device="cuda").item()
        graph.execute(vp, workspace)
    finally:
        torch.cuda.set_sync_debug_mode(prior_mode)
    torch.cuda.synchronize()


def test_graph_thd_build_does_not_allocate_or_sync():
    warm, _, _, _ = _make_graph((144, 96), (160, 128))
    _build_plan(warm)
    graph, vp, _, _ = _make_graph((144, 96), (160, 128))
    torch.cuda.synchronize()
    before = torch.cuda.memory_stats()["allocation.all.allocated"]
    prior_mode = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        _build_plan(graph)
    finally:
        torch.cuda.set_sync_debug_mode(prior_mode)
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == before, "THD graph build allocated device memory"
    workspace = torch.empty(graph.get_workspace_size(), dtype=torch.uint8, device="cuda")
    graph.execute(vp, workspace)
    torch.cuda.synchronize()


def test_graph_thd_compile_key_ignores_packed_totals():
    from cudnn.sdpa.fwd.kernels.sm80.prepared_host import compile_thd_host

    first, vp1, _, _ = _make_graph((144, 96), (160, 128), stats_layout="token_major")
    first.execute(vp1, _plan(first))
    torch.cuda.synchronize()
    before = compile_thd_host.cache_info()
    second, vp2, _, _ = _make_graph((144, 64), (160, 64), stats_layout="token_major")
    second.execute(vp2, _plan(second))
    torch.cuda.synchronize()
    after = compile_thd_host.cache_info()
    assert before.misses > 0
    assert after.misses == before.misses, "a different live token total minted a new compiled SM80 artifact"
    assert after.hits > before.hits, "same plan-time geometry should hit the SM80 compile cache"


def test_graph_thd_rebinds_smaller_live_total_on_one_plan():
    graph, vp, nodes, _ = _make_graph((144, 96), (160, 128), stats_layout="head_major_padded")
    workspace = _plan(graph)
    graph.execute(vp, workspace)
    torch.cuda.synchronize()

    def buffer(name):
        return vp[next(node for node in vp if node.get_name() == name)]

    buffer("seq_len_q").view(-1)[1] = 64
    buffer("seq_len_kv").view(-1)[1] = 64
    for name in ("q_ro", "o_ro"):
        buffer(name).view(-1)[-1] = 208 * 2 * 128
    for name in ("k_ro", "v_ro"):
        buffer(name).view(-1)[-1] = 224 * 2 * 128
    buffer("stats_ro").view(-1)[-1] = 208
    out, stats = vp[nodes[3]], vp[nodes[4]]
    out.fill_(float("nan"))
    stats.fill_(float("nan"))
    graph.execute(vp, workspace)
    torch.cuda.synchronize()

    q1 = vp[nodes[0]][0, 144:208].transpose(0, 1).double()
    k1 = vp[nodes[1]][0, 160:224].transpose(0, 1).double()
    v1 = vp[nodes[2]][0, 160:224].transpose(0, 1).double()
    scores = (q1 @ k1.transpose(-1, -2)) / math.sqrt(128)
    torch.testing.assert_close(out[0, 144:208].float(), (scores.softmax(-1) @ v1).transpose(0, 1).float(), rtol=1e-2, atol=4e-3)
    torch.testing.assert_close(stats[0, :, 144:208], scores.logsumexp(-1).float(), rtol=3e-2, atol=5e-2)
    assert torch.isnan(out[0, 208:]).all()
    assert torch.isnan(stats[0, :, 208:240]).all()


def test_graph_thd_head_major_stats_without_declared_total():
    graph, vp, nodes, _ = _make_graph((144, 96), (160, 128), declare_total=False)
    graph.execute(vp, _plan(graph))
    torch.cuda.synchronize()
    q1 = vp[nodes[0]][0, 144:240].transpose(0, 1).double()
    k1 = vp[nodes[1]][0, 160:288].transpose(0, 1).double()
    v1 = vp[nodes[2]][0, 160:288].transpose(0, 1).double()
    scores = (q1 @ k1.transpose(-1, -2)) / math.sqrt(128)
    torch.testing.assert_close(vp[nodes[3]][0, 144:240].float(), (scores.softmax(-1) @ v1).transpose(0, 1).float(), rtol=1e-2, atol=4e-3)


def test_graph_thd_head_major_stats_bounds_overallocated_q_without_declared_total():
    graph, vp, nodes, _ = _make_graph((144, 96), (160, 128), declare_total=False)
    q, _, _, o, _ = nodes
    vp[q] = torch.cat((vp[q], torch.full((1, 32, 2, 128), float("nan"), dtype=vp[q].dtype, device="cuda")), dim=1)
    vp[o] = torch.full((1, 272, 2, 128), float("nan"), dtype=vp[o].dtype, device="cuda")
    graph.execute(vp, _plan(graph))
    torch.cuda.synchronize()
    q1 = vp[nodes[0]][0, 144:240].transpose(0, 1).double()
    k1 = vp[nodes[1]][0, 160:288].transpose(0, 1).double()
    v1 = vp[nodes[2]][0, 160:288].transpose(0, 1).double()
    scores = (q1 @ k1.transpose(-1, -2)) / math.sqrt(128)
    torch.testing.assert_close(vp[o][0, 144:240].float(), (scores.softmax(-1) @ v1).transpose(0, 1).float(), rtol=1e-2, atol=4e-3)
    assert torch.isnan(vp[o][0, 240:]).all()


@pytest.mark.parametrize("stats_layout", ["head_major", "token_major", "none"])
@pytest.mark.parametrize("overallocated_side", ["q", "kv"])
def test_graph_thd_accepts_overallocated_buffers_without_declared_total(stats_layout, overallocated_side):
    torch.manual_seed(7)
    lens_q, lens_kv = (144, 96), (160, 128)
    graph, vp, nodes, (cu_q, cu_kv) = _make_graph(
        lens_q,
        lens_kv,
        declare_total=False,
        cap_extra=160,
        stats_layout="head_major" if stats_layout == "none" else stats_layout,
        stats_output=stats_layout != "none",
    )
    q, k, v, o, stats = nodes
    # Keep only one side over-allocated, beyond even B * S_max, so each
    # capacity bug is exercised independently with unchanged legal lengths.
    for node in (k, v) if overallocated_side == "q" else (q, o):
        vp[node] = vp[node][:, : cu_kv[-1] if node is k or node is v else cu_q[-1]]
    if stats_layout == "token_major":
        # Without a declared total, token-major Stats covers the planned Q
        # envelope, while only the live rows may be written.
        vp[stats] = torch.full((len(lens_q) * max(lens_q), 2), float("nan"), dtype=torch.float32, device="cuda")
    workspace = _plan(graph)

    def check():
        for batch in range(len(lens_q)):
            qs = vp[q][0, cu_q[batch] : cu_q[batch + 1]].transpose(0, 1).double()
            ks = vp[k][0, cu_kv[batch] : cu_kv[batch + 1]].transpose(0, 1).double()
            vs = vp[v][0, cu_kv[batch] : cu_kv[batch + 1]].transpose(0, 1).double()
            scores = (qs @ ks.transpose(-1, -2)) / math.sqrt(128)
            actual = vp[o][0, cu_q[batch] : cu_q[batch + 1]].transpose(0, 1).float()
            torch.testing.assert_close(actual, (scores.softmax(-1) @ vs).float(), rtol=1e-2, atol=4e-3)
            if stats_layout != "none":
                actual_stats = vp[stats][cu_q[batch] : cu_q[batch + 1]].T if stats_layout == "token_major" else vp[stats][0, :, cu_q[batch] : cu_q[batch + 1]]
                torch.testing.assert_close(actual_stats, scores.logsumexp(-1).float(), rtol=3e-2, atol=5e-2)
        for node, total in ((q, cu_q[-1]), (k, cu_kv[-1]), (v, cu_kv[-1]), (o, cu_q[-1])):
            assert torch.isnan(vp[node][0, total:]).all()
        if stats_layout == "token_major":
            assert torch.isnan(vp[stats][cu_q[-1] :]).all()

    graph.execute(vp, workspace)
    torch.cuda.synchronize()
    check()
    captured = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(captured):
            graph.execute(vp, workspace)
        vp[v].mul_(0.5)
        vp[o].fill_(float("nan"))
        if stats_layout != "none":
            vp[stats].fill_(float("nan"))
        captured.replay()
        torch.cuda.synchronize()
        check()
    finally:
        captured.reset()


def test_graph_thd_head_major_stats_accepts_strided_view():
    graph, vp, nodes, _ = _make_graph((144, 96), (160, 128), stats_layout="head_major_padded")
    vp[nodes[4]] = vp[nodes[4]][:, :, :240]
    assert vp[nodes[4]].stride()[1] > vp[nodes[4]].shape[2]
    graph.execute(vp, _plan(graph))
    torch.cuda.synchronize()
    q1 = vp[nodes[0]][0, 144:240].transpose(0, 1).double()
    k1 = vp[nodes[1]][0, 160:288].transpose(0, 1).double()
    v1 = vp[nodes[2]][0, 160:288].transpose(0, 1).double()
    scores = (q1 @ k1.transpose(-1, -2)) / math.sqrt(128)
    torch.testing.assert_close(vp[nodes[4]][0, :, 144:240], scores.logsumexp(-1).float(), rtol=3e-2, atol=5e-2)


def test_graph_thd_token_major_stats_rebinds_shorter_buffers():
    graph, vp, nodes, _ = _make_graph((144, 96), (160, 128), stats_layout="token_major")
    workspace = _plan(graph)
    graph.execute(vp, workspace)
    torch.cuda.synchronize()
    for node in nodes[:4]:
        new_total = 208 if node is nodes[0] or node is nodes[3] else 224
        vp[node] = vp[node][:, :new_total]
    for node, tensor in vp.items():
        name = node.get_name()
        if name in ("q_ro", "o_ro"):
            tensor.view(-1)[-1] = 208 * 2 * 128
        elif name in ("k_ro", "v_ro"):
            tensor.view(-1)[-1] = 224 * 2 * 128
        elif name == "stats_ro":
            tensor.view(-1)[-1] = 208 * 2
        elif name in ("seq_len_q", "seq_len_kv"):
            tensor.view(-1)[1] = 64
    vp[nodes[3]].fill_(float("nan"))
    vp[nodes[4]].fill_(float("nan"))
    graph.execute(vp, workspace)
    torch.cuda.synchronize()
    q1 = vp[nodes[0]][0, 144:208].transpose(0, 1).double()
    k1 = vp[nodes[1]][0, 160:224].transpose(0, 1).double()
    v1 = vp[nodes[2]][0, 160:224].transpose(0, 1).double()
    scores = (q1 @ k1.transpose(-1, -2)) / math.sqrt(128)
    torch.testing.assert_close(vp[nodes[3]][0, 144:208].float(), (scores.softmax(-1) @ v1).transpose(0, 1).float(), rtol=1e-2, atol=4e-3)
    torch.testing.assert_close(vp[nodes[4]][144:208].T, scores.logsumexp(-1).float(), rtol=3e-2, atol=5e-2)


def test_graph_thd_cumulative_lengths_normalize_nonzero_base():
    graph, vp, nodes, _ = _make_graph((144, 96), (160, 128), cu_lens=True)
    workspace = _plan(graph)
    for node, tensor in vp.items():
        if node.get_name() == "cu_seq_len_q":
            tensor.add_(11)
        elif node.get_name() == "cu_seq_len_kv":
            tensor.add_(23)
    graph.execute(vp, workspace)
    torch.cuda.synchronize()

    q1 = vp[nodes[0]][0, 144:240].transpose(0, 1).double()
    k1 = vp[nodes[1]][0, 160:288].transpose(0, 1).double()
    v1 = vp[nodes[2]][0, 160:288].transpose(0, 1).double()
    scores = (q1 @ k1.transpose(-1, -2)) / math.sqrt(128)
    torch.testing.assert_close(vp[nodes[3]][0, 144:240].float(), (scores.softmax(-1) @ v1).transpose(0, 1).float(), rtol=1e-2, atol=4e-3)
    torch.testing.assert_close(vp[nodes[4]][0, :, 144:240], scores.logsumexp(-1).float(), rtol=3e-2, atol=5e-2)


@pytest.mark.parametrize(
    "sdpa_kwargs",
    ({"use_causal_mask": True, "sliding_window_length": 64}, {"diagonal_band_right_bound": 16}),
    ids=("causal_left_window", "right_band"),
)
def test_graph_thd_mask_family(sdpa_kwargs):
    graph, vp, nodes, _ = _make_graph((144, 96), (160, 128), sdpa_kwargs=sdpa_kwargs)
    graph.execute(vp, _plan(graph))
    torch.cuda.synchronize()

    q1 = vp[nodes[0]][0, 144:240].transpose(0, 1).double()
    k1 = vp[nodes[1]][0, 160:288].transpose(0, 1).double()
    v1 = vp[nodes[2]][0, 160:288].transpose(0, 1).double()
    scores = (q1 @ k1.transpose(-1, -2)) / math.sqrt(128)
    qi = torch.arange(96, device="cuda").view(96, 1)
    ki = torch.arange(128, device="cuda").view(1, 128)
    right = sdpa_kwargs.get("diagonal_band_right_bound", 0)
    keep = ki <= qi + right
    if "sliding_window_length" in sdpa_kwargs:
        keep = keep & (ki > qi - sdpa_kwargs["sliding_window_length"])
    scores = scores.masked_fill(~keep, float("-inf"))
    torch.testing.assert_close(vp[nodes[3]][0, 144:240].float(), (scores.softmax(-1) @ v1).transpose(0, 1).float(), rtol=1e-2, atol=4e-3)
    torch.testing.assert_close(vp[nodes[4]][0, :, 144:240], scores.logsumexp(-1).float(), rtol=3e-2, atol=5e-2)


def test_graph_thd_respects_handle_stream_and_captures():
    graph, vp, nodes, _ = _make_graph((144, 96), (160, 128))
    workspace = _plan(graph)
    out = vp[nodes[3]]
    handle = cudnn.create_handle()
    graph.execute(vp, workspace, handle=handle)
    torch.cuda.synchronize()
    reference = out.clone()
    assert torch.isfinite(reference).all()

    side = torch.cuda.Stream()
    cudnn.set_stream(handle=handle, stream=side.cuda_stream)
    out.fill_(float("nan"))
    torch.cuda.synchronize()
    graph.execute(vp, workspace, handle=handle)
    side.synchronize()
    torch.testing.assert_close(out, reference, rtol=0, atol=0)

    with torch.cuda.stream(side):
        for _ in range(3):
            graph.execute(vp, workspace, handle=handle)
    side.synchronize()
    captured = torch.cuda.CUDAGraph()
    with torch.cuda.graph(captured, stream=side):
        graph.execute(vp, workspace, handle=handle)
    out.fill_(float("nan"))
    torch.cuda.synchronize()
    captured.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out, reference, rtol=0, atol=0)


@pytest.mark.parametrize("d,accepted", [(96, True), (94, False)])
def test_graph_thd_head_dim_envelope(d, accepted):
    graph, _, _, _ = _make_graph((144, 96), (160, 128), d=d)
    facts = ga.analyze(graph)
    caps = next(spec.capabilities for spec in fwd_engines.ENGINE_SPECS if spec.name == _owner(facts.d_qk, facts.d_v, facts.has_paged_kv))
    reason = fwd_engines.mismatch(caps, facts)
    if accepted:
        assert reason is None
    else:
        assert reason is not None and "multiples of 8" in reason


@pytest.mark.parametrize("sched_policy", (fwd_engines.SCHED_LPT, fwd_engines.SCHED_LPT_L2))
def test_graph_thd_declines_linear_grid_schedulers(sched_policy):
    graph, _, _, _ = _make_graph((144, 96), (160, 128), causal=True)
    facts = ga.analyze(graph)
    caps = next(spec.capabilities for spec in fwd_engines.ENGINE_SPECS if spec.name == _owner(facts.d_qk, facts.d_v, facts.has_paged_kv))
    reason = fwd_engines.mismatch(caps, facts, fwd_engines.SdpaFwdKnobs(sched_policy=sched_policy))
    assert reason is not None and "natural scheduler" in reason


def test_graph_thd_builds_a_record_that_names_one_cta():
    """A record with TILE_CGA_M = 1, the only clustering of these bodies, builds on every part that runs them."""
    from cudnn.engines.manifest import MANIFEST

    graph, _, _, _ = _make_graph((144, 96), (160, 128), causal=True)
    graph.validate()
    graph.build_operation_graph()
    graph.create_execution_plans([cudnn.heur_mode.A])
    engine_id = next(f for f in MANIFEST if f.name == "frost_sdpa_fwd").offered_ids()[_owner(128, 128)]
    graph.create_execution_plan(engine_id, {cudnn.knob_type.TILE_CGA_M: 1})
    graph.select_plan(graph.get_execution_plan_count() - 1)
    graph.check_support()
    graph.build_plans()
    assert graph.get_workspace_size() >= 0


def test_graph_thd_declines_dense_padded_stats():
    graph, _, nodes, _ = _make_graph((144, 96), (160, 128))
    nodes[4].set_ragged_offset(None)
    facts = ga.analyze(graph)
    caps = next(spec.capabilities for spec in fwd_engines.ENGINE_SPECS if spec.name == _owner(facts.d_qk, facts.d_v, facts.has_paged_kv))
    reason = fwd_engines.mismatch(caps, facts)
    assert reason is not None and "ragged stats offsets" in reason


def test_graph_thd_declines_overlapping_token_stride():
    graph, _, nodes, _ = _make_graph((144, 96), (160, 128))
    q = nodes[0]
    q.set_stride((7, 128, 248, 1))
    facts = ga.analyze(graph)
    caps = next(spec.capabilities for spec in fwd_engines.ENGINE_SPECS if spec.name == _owner(facts.d_qk, facts.d_v, facts.has_paged_kv))
    reason = fwd_engines.mismatch(caps, facts)
    assert reason is not None and "Q" in reason and "non-overlapping" in reason


@pytest.mark.parametrize("d,dv", [(48, 32), (64, 64), (64, 96), (96, 80), (128, 128), (192, 112), (192, 128), (224, 208), (256, 256)])
@pytest.mark.parametrize("stats_layout", ["head_major_padded", "token_major"])
@pytest.mark.parametrize("stats_carrier", ["canonical", "th1"])
def test_graph_thd_independent_pitches_rebind_replay(d, dv, stats_layout, stats_carrier, cudnn_handle, dtype=None):
    """Declared pitches reach every address; padding and allocation tails stay untouched."""
    from test_sdpa_bwd_staged_sm80 import _assert_kernel_count

    lens_q, lens_kv = (33, 0, 17), (41, 3, 23)
    dtype = dtype if dtype is not None else (torch.bfloat16 if d == 192 else torch.float16)
    graph, vp, nodes, _ = _make_graph(lens_q, lens_kv, h=4, hkv=2, d=d, dv=dv, dtype=dtype, stats_layout=stats_layout, cap_extra=5)
    q, k, v, o, stats = nodes
    stats_view = vp[stats]

    def bind_stats():
        # Graph producers also expose packed Stats as (T, H, 1), including
        # head-major storage with an independent, padded head pitch.
        vp[stats] = stats_view
        if stats_carrier == "th1":
            vp[stats] = stats_view.unsqueeze(-1) if stats_layout == "token_major" else stats_view[0, :, : sum(lens_q)].T.unsqueeze(-1)
        elif stats_carrier == "flat":
            vp[stats] = stats_view.view(-1)
        elif stats_carrier == "capacity":
            # Like the nightly's BSHD allocation: its logical axes are a
            # carrier only. The graph's descriptor owns Stats packing.
            vp[stats] = stats_view.view(2, -1, 4, 1).transpose(1, 2)

    bind_stats()
    storage = {}
    for index, node in enumerate((q, k, v, o)):
        _, heads, _, width = node.get_dim()
        total = sum(lens_q if node in (q, o) else lens_kv)
        head_stride = width + 8 * (index + 1)
        token_stride = heads * head_stride + 8 * (index + 2)
        span = (total + 4) * token_stride + (heads - 1) * head_stride + width
        backing = torch.full((span + 24,), 77.0 if node is o else float("nan"), dtype=dtype, device="cuda")
        view = backing.as_strided((1, total + 5, heads, width), (0, token_stride, head_stride, 1), 8)
        if node is not o:
            view[:, :total].normal_()
        node.set_stride((7, head_stride, token_stride, 1))
        # Bind by declared tensor identity: an SDPA output need not be named "o".
        offset = node.ragged_offset
        vp[offset].div_(node.get_dim()[1] * width, rounding_mode="floor").mul_(token_stride)
        vp[node] = view
        storage[node] = backing
    output_padding = torch.ones_like(storage[o], dtype=torch.bool)
    output_padding.as_strided(vp[o][:, : sum(lens_q)].shape, vp[o].stride(), 8).fill_(False)
    workspace = _plan(graph)

    def poison():
        vp[o][:, : sum(lens_q)].fill_(float("nan"))
        vp[stats].fill_(float("nan"))
        workspace.fill_(0xA5)

    def check(q_lengths, kv_lengths):
        oq = ok = 0
        for nq, nk in zip(q_lengths, kv_lengths, strict=True):
            if nq:
                qd = vp[q][0, oq : oq + nq].transpose(0, 1).double()
                kd = vp[k][0, ok : ok + nk].transpose(0, 1).double().repeat_interleave(2, dim=0)
                vd = vp[v][0, ok : ok + nk].transpose(0, 1).double().repeat_interleave(2, dim=0)
                if nk:
                    scores = qd @ kd.transpose(-1, -2) / math.sqrt(d)
                    ref_o, ref_lse = scores.softmax(-1) @ vd, scores.logsumexp(-1)
                else:
                    ref_o = torch.zeros((4, nq, dv), dtype=torch.float64, device="cuda")
                    ref_lse = torch.full((4, nq), -float("inf"), dtype=torch.float64, device="cuda")
                torch.testing.assert_close(vp[o][0, oq : oq + nq].transpose(0, 1).float(), ref_o.float(), rtol=1e-2, atol=4e-3)
                got_lse = stats_view[oq : oq + nq].T if stats_layout == "token_major" else stats_view[0, :, oq : oq + nq]
                torch.testing.assert_close(got_lse, ref_lse.float(), rtol=1e-3, atol=2e-3)
            oq += nq
            ok += nk
        assert torch.all(storage[o][output_padding] == 77)
        if stats_layout != "token_major":
            assert torch.isnan(stats_view[0, :, oq:]).all()

    poison()
    graph.execute(vp, workspace)
    torch.cuda.synchronize()
    check(lens_q, lens_kv)
    if stats_carrier == "th1":
        good = vp[stats]
        # Graph buffers are raw storage: carrier strides cannot override the
        # declared layout. A short exposed span must still fail before launch.
        for bad in (good[:-1],):
            poison()
            vp[stats] = bad
            with pytest.raises(ValueError, match="SM80 THD .*Stats"):
                graph.execute(vp, workspace)
            assert torch.isnan(vp[o][:, : sum(lens_q)]).all()
            assert torch.all(workspace == 0xA5)
            vp[stats] = good
    # Fresh allocations with the same pitches must not retain any previous pointer.
    for node in (q, k, v, o):
        storage[node] = storage[node].clone()
        vp[node] = storage[node].as_strided(vp[node].shape, vp[node].stride(), 8)
    stats_view = stats_view.clone()
    bind_stats()
    vp[v][:, : sum(lens_kv)].mul_(0.7)
    poison()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    captured = torch.cuda.CUDAGraph(keep_graph=True)
    try:
        handle = cudnn_handle
        previous_stream = cudnn.get_stream(handle)
        try:
            cudnn.set_stream(handle, stream.cuda_stream)
            with torch.cuda.graph(captured, stream=stream):
                graph.execute(vp, workspace, handle=handle)
            _assert_kernel_count(captured, 2)  # device lengths metadata + attention, no layout copies
        finally:
            cudnn.set_stream(handle, previous_stream)
        new_q, new_kv = (0, 25, 25), (26, 0, 41)
        for node in vp:
            name = node.get_name()
            if name in ("seq_len_q", "seq_len_kv"):
                vp[node].copy_(torch.tensor(new_q if name == "seq_len_q" else new_kv, dtype=torch.int32, device="cuda").view_as(vp[node]))
            elif name.endswith("_ro"):
                lengths = new_kv if name in ("k_ro", "v_ro") else new_q
                prefix = [0, lengths[0], lengths[0] + lengths[1], sum(lengths)]
                data_node = next((n for n in (q, k, v, o) if n.ragged_offset is node), None)
                pitch = data_node.get_stride()[2] if data_node is not None else (4 if stats_layout == "token_major" else 1)
                vp[node].copy_(torch.tensor(prefix, dtype=torch.int64, device="cuda").view_as(vp[node]) * pitch)
        captured.replay()
        torch.cuda.synchronize()
        check(new_q, new_kv)
    finally:
        captured.reset()


@pytest.mark.parametrize("d", [128, 256])
@pytest.mark.parametrize("stats_layout", ["token_major", "head_major_padded"])
@pytest.mark.parametrize("stats_carrier", ["flat", "capacity"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_graph_thd_stats_storage_carriers(d, stats_layout, stats_carrier, dtype, cudnn_handle):
    test_graph_thd_independent_pitches_rebind_replay(d, d, stats_layout, stats_carrier, cudnn_handle, dtype)


def test_graph_thd_rejects_undersized_workspace():
    graph, vp, _, _ = _make_graph((144, 96), (160, 128))
    workspace = _plan(graph)
    assert workspace.numel() > 1
    with pytest.raises(ValueError, match="workspace"):
        graph.execute(vp, torch.empty(1, dtype=torch.uint8, device="cuda"))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_graph_paged_thd_d128_lists_and_runs(dtype, cudnn_handle, monkeypatch):
    """A paged packed D128 prefill graph: the row that runs these bodies on this part lists a plan for it, and the plan
    matches the reference through rebinding and replay."""
    import test_sdpa_fwd_paged_sm80 as paged

    class Declared:
        """Stands in for the cc 8.0 standalone adapter on a later part, where only the graph runs."""

        def __init__(self, *descs, **options):
            pass

        def check_support(self):
            return True

    monkeypatch.setattr(paged, "half_engine_names", lambda arch: _engines())
    if _LATER_PART:
        monkeypatch.setattr(paged, "SdpaFwdDslSm80", Declared)
    paged.test_native_paged_adapter_rebind_replay((128, 128, 64, "NHD", "HND", "causal"), dtype, True, True, cudnn_handle, monkeypatch)
