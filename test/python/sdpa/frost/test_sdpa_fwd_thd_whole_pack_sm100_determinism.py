# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM100 / SM103 D128 multi-Q nonpaged THD with a GQA group packed whole (no factor in common with the 128-row tile):
replay, packing, reordering, duplication and neighbour isolation of O and Stats, through the graph with the engine pinned.
The device-scale cases bind attn_scale as a device-resident FP32 tensor (negative, and zero) that the kernel loads."""

import math

import pytest
import torch

from determinism_utils import assert_bitwise, assert_golden, assert_replays, snapshot
from frost_test_utils import _SM, requires_dsl

pytestmark = [pytest.mark.L0, requires_dsl, pytest.mark.skipif(_SM not in (100, 103), reason="requires SM100 / SM103")]

ENGINE = "sdpa_fwd_sm100_d128_multi_q"
SENTINEL = -123.0


@pytest.mark.parametrize(
    "dtype_name,h_q,h_kv,sched,device_scale",
    [
        ("bfloat16", 10, 2, 0, None),
        ("float16", 6, 2, 1, None),
        ("bfloat16", 14, 2, 1, None),
        ("bfloat16", 10, 2, 0, -1 / math.sqrt(128)),
        ("float16", 6, 2, 1, 0.0),
    ],
    ids=["bf16-g5-natural", "fp16-g3-lpt", "bf16-g7-lpt", "bf16-g5-natural-device-negative", "fp16-g3-lpt-device-zero"],
)
def test_thd_whole_pack_batch_and_golden(monkeypatch, dtype_name, h_q, h_kv, sched, device_scale):
    import cudnn
    from cudnn.engines.manifest import family_for
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    dtype = getattr(torch, dtype_name)
    io = cudnn.data_type.BFLOAT16 if dtype == torch.bfloat16 else cudnn.data_type.HALF
    d, g = 128, h_q // h_kv
    tokens = 128 // g
    compiled = []
    original = SdpaFwdDslSm100.compile

    def compile_checked(api):
        original(api)
        compiled.append((api._k_mod.CFG.PACK_G, api._k_mod.LIVE_Q_ROWS))

    monkeypatch.setattr(SdpaFwdDslSm100, "compile", compile_checked)
    rng = torch.Generator().manual_seed(100661)
    # A multi-tile sequence whose last tile is partial, one exactly one tile of tokens, one a token past it, an empty one,
    # a one-token one and a long-KV one: dead tail rows sit next to live tokens of the following tile.
    qlens = [3 * tokens + 7, tokens, tokens + 1, 0, 1, 2 * tokens]
    klens = [3 * tokens + 7, 40, tokens + 1, 9, 1, 1500]
    q = [(torch.randn(n, h_q, d, generator=rng) * 0.5).to(dtype).cuda() for n in qlens]
    k = [(torch.randn(n, h_kv, d, generator=rng) * 0.5).to(dtype).cuda() for n in klens]
    v = [(torch.randn(n, h_kv, d, generator=rng) * 0.5).to(dtype).cuda() for n in klens]
    inputs = {f"{name}{i}": t for name, ts in (("q", q), ("k", k), ("v", v)) for i, t in enumerate(ts)}
    scale = 1 / math.sqrt(d) if device_scale is None else device_scale
    scale_buf = None if device_scale is None else torch.full((1, 1, 1, 1), device_scale, device="cuda", dtype=torch.float32)
    if scale_buf is not None:
        inputs["attn_scale"] = scale_buf
    graphs = {}
    handle = cudnn.create_handle()

    def graph_for(b, s_q, s_kv):
        if (b, s_q, s_kv) in graphs:
            return graphs[(b, s_q, s_kv)]
        gr = cudnn.pygraph(handle=handle, io_data_type=io, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
        sd = lambda h, s: [s * h * d, d, h * d, 1]
        qt = gr.tensor(name="q", dim=[b, h_q, s_q, d], stride=sd(h_q, s_q), data_type=io, uid=1)
        kt = gr.tensor(name="k", dim=[b, h_kv, s_kv, d], stride=sd(h_kv, s_kv), data_type=io, uid=2)
        vt = gr.tensor(name="v", dim=[b, h_kv, s_kv, d], stride=sd(h_kv, s_kv), data_type=io, uid=3)
        mk = lambda n, u, dt: gr.tensor(name=n, dim=[b + 1 if "rag" in n else b, 1, 1, 1], stride=[1, 1, 1, 1], data_type=dt, uid=u)
        sq_t, skv_t = mk("seq_len_q", 5, cudnn.data_type.INT32), mk("seq_len_kv", 6, cudnn.data_type.INT32)
        rq, rk, rv, ro, rs = (mk(n, u, cudnn.data_type.INT64) for n, u in (("rag_q", 7), ("rag_k", 8), ("rag_v", 11), ("rag_o", 9), ("rag_s", 12)))
        qt.set_ragged_offset(rq)
        kt.set_ragged_offset(rk)
        vt.set_ragged_offset(rv)
        attn_scale = 1 / math.sqrt(d)
        if scale_buf is not None:
            attn_scale = gr.tensor(name="attn_scale", dim=[1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.FLOAT, uid=13)
        ot, st = gr.sdpa(name="sdpa", q=qt, k=kt, v=vt, generate_stats=True, attn_scale=attn_scale, use_padding_mask=True, seq_len_q=sq_t, seq_len_kv=skv_t)
        ot.set_uid(100).set_output(True).set_dim([b, h_q, s_q, d]).set_stride(sd(h_q, s_q)).set_data_type(io)
        ot.set_ragged_offset(ro)
        st.set_uid(101).set_output(True).set_dim([b, h_q, s_q, 1]).set_stride([s_q * h_q, 1, h_q, 1]).set_data_type(cudnn.data_type.FLOAT)
        st.set_ragged_offset(rs)
        gr.validate()
        gr.build_operation_graph()
        # Pin the engine and its packing: a missing plan must fail, not select another provider.
        knobs = {cudnn.knob_type.PACK_GQA: 1, cudnn.knob_type.SCHED_POLICY: sched, cudnn.knob_type.SPLIT_KV: 1}
        gr.create_execution_plan(family_for(gr).offered_ids()[ENGINE], knobs)
        gr.check_support()
        gr.build_plans()
        ws = torch.empty(max(gr.get_workspace_size_plan_at_index(0), 1), device="cuda", dtype=torch.uint8)
        graphs[(b, s_q, s_kv)] = (gr, ws)
        return gr, ws

    def run(order):
        before = snapshot(inputs)
        lq, lk = [qlens[i] for i in order], [klens[i] for i in order]
        tq, tk = sum(lq), sum(lk)
        cap = tq + 2 * tokens
        qb = torch.cat([q[i] for i in order] + [torch.full((cap - tq, h_q, d), torch.nan, device="cuda", dtype=dtype)])
        kb = torch.cat([k[i] for i in order])
        vb = torch.cat([v[i] for i in order])
        ob = torch.full((cap, h_q, d), SENTINEL, device="cuda", dtype=dtype)
        lb = torch.full((cap, h_q), SENTINEL, device="cuda", dtype=torch.float32)
        cq = torch.tensor([0] + torch.tensor(lq).cumsum(0).tolist(), device="cuda", dtype=torch.int64)
        ck = torch.tensor([0] + torch.tensor(lk).cumsum(0).tolist(), device="cuda", dtype=torch.int64)
        gr, ws = graph_for(len(order), max(max(lq), 1), max(max(lk), 1))
        col = lambda t: t.view(-1, 1, 1, 1).contiguous()
        bufs = [qb, kb, vb, ob, col((cq[1:] - cq[:-1]).int()), col((ck[1:] - ck[:-1]).int()), col(cq * h_q * d), col(ck * h_kv * d), col(ck * h_kv * d)]
        bufs += [col(cq * h_q * d), lb, col(cq * h_q)]
        uids = [1, 2, 3, 100, 5, 6, 7, 8, 11, 9, 101, 12]
        if scale_buf is not None:
            bufs.append(scale_buf)
            uids.append(13)
        q_before = qb.clone()
        gr.execute_plan_at_index(bufs, ws, 0, handle=handle, tensor_uids=uids)
        torch.cuda.synchronize()
        assert torch.all(ob[tq:] == SENTINEL), "packed O capacity tail was written"
        assert torch.all(lb[tq:] == SENTINEL), "packed Stats capacity tail was written"
        assert_bitwise({"q": qb}, {"q": q_before}, "packed Q bytes")
        assert_bitwise(inputs, before, "source bytes")
        offset = 0
        for i, nq in zip(order, lq):
            if nq:
                qq = q[i].double().transpose(0, 1)
                kk = k[i].double().transpose(0, 1).repeat_interleave(g, 0)
                vv = v[i].double().transpose(0, 1).repeat_interleave(g, 0)
                scores = qq @ kk.transpose(-1, -2) * scale
                ref_o = (scores.softmax(-1) @ vv).transpose(0, 1)
                ref_lse = scores.logsumexp(-1).t()
                torch.testing.assert_close(ob[offset : offset + nq].double(), ref_o, atol=0.004, rtol=0.02)
                torch.testing.assert_close(lb[offset : offset + nq].double(), ref_lse, atol=0.001, rtol=0)
            offset += nq
        return {"o": ob[:tq], "lse": lb[:tq]}

    target = assert_replays(lambda: run([0]), repeats=4)
    for order in ([1, 0, 2], [2, 3, 0], [0, 1, 0, 2, 4], [5, 4, 0], [1] * 40 + [0] + [2] * 40):
        actual = snapshot(run(order))
        offset = 0
        for i in order:
            if i == 0:
                assert_bitwise({n: actual[n][offset : offset + qlens[0]] for n in target}, target, f"packed origin {offset}")
            offset += qlens[i]
    neighbour = q[1].clone()
    q[1].neg_()
    changed = snapshot(run([1, 0, 2]))
    assert_bitwise({n: changed[n][qlens[1] : qlens[1] + qlens[0]] for n in target}, target, "changed neighbour")
    q[1].copy_(neighbour)
    assert compiled and all(c == (g, tokens * g) for c in compiled), compiled
    actual = assert_replays(lambda: run([0, 1, 2, 3, 4, 5]), repeats=3)
    suffix = "" if device_scale is None else f"-device-scale{device_scale:+.4f}"
    assert_golden(f"sdpa-sm100-half-d128-thd-whole-pack-{dtype_name}-g{g}-sched{sched}{suffix}", inputs, actual)


@pytest.mark.parametrize(
    "dtype_name,d,cga,split_kv,h_q,h_kv",
    [
        ("bfloat16", 64, 1, 2, 10, 2),
        ("float16", 64, 1, 9, 14, 2),
        ("bfloat16", 128, 1, 3, 12, 2),
        ("float16", 128, 1, 2, 6, 2),
        ("bfloat16", 128, 2, 1, 10, 2),
        ("float16", 128, 2, 1, 12, 2),
        ("bfloat16", 256, 2, 1, 10, 2),
        ("float16", 256, 2, 3, 12, 2),
    ],
    ids=[
        "bf16-d64-g5-split2",
        "fp16-d64-g7-split9",
        "bf16-d128-g6-split3",
        "fp16-d128-g3-split2",
        "bf16-d128-multi-q-g5",
        "fp16-d128-multi-q-g6",
        "bf16-d256-g5",
        "fp16-d256-g6-split3",
    ],
)
def test_paged_whole_pack_batch_and_golden(dtype_name, d, cga, split_kv, h_q, h_kv):
    """Paged THD: the packed split bodies (D64 / D128), the D128 multi-Q and the D256 lookahead pack a group the tile does not
    divide whole."""
    from native_d64_paged_thd_determinism import test_thd_batch_and_golden

    test_thd_batch_and_golden(dtype_name, cga, True, 128, split_kv=split_kv, d=d, arch="sm100", h=h_q, kh=h_kv)


@pytest.mark.parametrize(
    "dtype_name,split_kv,h_q,h_kv",
    [("bfloat16", 2, 8, 2), ("float16", 3, 16, 2)],
    ids=["bf16-d128-g4-split2-nhd", "fp16-d128-g8-split3-nhd"],
)
def test_paged_nhd_split_batch_and_golden(dtype_name, split_kv, h_q, h_kv):
    """Paged THD single-Q split over a token-major (NHD) K pool, FlashInfer's default cache layout."""
    from native_d64_paged_thd_determinism import test_thd_batch_and_golden

    test_thd_batch_and_golden(dtype_name, 1, True, 128, split_kv=split_kv, d=128, arch="sm100", h=h_q, kh=h_kv, k_nhd=True)
