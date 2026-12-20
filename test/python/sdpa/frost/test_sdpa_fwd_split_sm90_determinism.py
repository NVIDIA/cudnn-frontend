# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bytewise repeatability and batch independence of the SM90 split forward path."""

import math

import pytest
import torch

from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm90
from determinism_utils import assert_bitwise, assert_golden, assert_replays, snapshot
from frost_test_utils import _SM, requires_dsl

pytestmark = [pytest.mark.L0, requires_dsl, pytest.mark.skipif(_SM != 90, reason="requires native SM90")]


def _d64_decode_graph(q, k, v, o, stats, ql, kl, sink, splits, paged):
    import cudnn
    from cudnn.engines.manifest import family_for

    b, h, _, d = q.shape
    g = cudnn.pygraph(
        io_data_type=cudnn.data_type.HALF if q.dtype == torch.float16 else cudnn.data_type.BFLOAT16,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
    )
    lengths = [x.view(b, 1, 1, 1) for x in (ql, kl)]
    qlen, klen = (g.tensor_like(x) for x in lengths)
    sinks = sink.view(1, h, 1, 1)
    si = g.tensor_like(sinks)
    paging = {}
    bindings = dict(zip((qlen, klen, si), (*lengths, sinks)))
    if paged:
        blocks, page = k.shape[0] // b, k.shape[2]
        table = torch.arange(b * blocks, device="cuda", dtype=torch.int32).view(b, 1, blocks, 1)
        kt, vt = g.tensor_like(table), g.tensor_like(table)
        bindings.update({kt: table, vt: table})
        paging = dict(paged_attention_k_table=kt, paged_attention_v_table=vt, paged_attention_max_seq_len_kv=blocks * page)
    qi, ki, vi = (g.tensor_like(x) for x in (q, k, v))
    bindings.update({qi: q, ki: k, vi: v})
    oi, li = g.sdpa(
        q=qi,
        k=ki,
        v=vi,
        seq_len_q=qlen,
        seq_len_kv=klen,
        sink_token=si,
        generate_stats=True,
        attn_scale=d**-0.5,
        use_padding_mask=True,
        use_causal_mask_bottom_right=True,
        sliding_window_length=64,
        **paging,
    )
    oi.set_output(True).set_dim(o.shape).set_stride(o.stride())
    li.set_output(True).set_dim((*stats.shape, 1)).set_stride((*stats.stride(), 1)).set_data_type(cudnn.data_type.FLOAT)
    g.validate()
    g.build_operation_graph()
    engine = family_for(g).offered_ids()["sdpa_fwd_sm90_f16_three_wg"]
    knobs = {cudnn.knob_type.PACK_GQA: 1, cudnn.knob_type.SPLIT_KV: splits}
    g.create_execution_plan(engine, knobs)
    g.check_support()
    g.build_plans()
    assert g.get_engine_and_knobs_at_index(0) == (engine, knobs)
    ws = torch.empty(g.get_workspace_size(), dtype=torch.uint8, device="cuda")

    def launch(output=o, stats_out=stats, scratch=ws):
        g.execute({**bindings, oi: output, li: stats_out}, scratch)

    return launch, ws


def _check_split_forward(splits, pack_gqa, dtype, group=4, d=512, graph_layout=None):
    h, hk, sq, sk = 2 * group, 2, 4 if graph_layout else 17, 257
    rng = torch.Generator().manual_seed(941)
    records = [tuple(torch.randn(shape, generator=rng).to(dtype) * 0.25 for shape in ((h, sq, d), (hk, sk, d), (hk, sk, d))) for _ in range(3)]
    sink_cpu = torch.linspace(-3, 3, h)
    sink = sink_cpu.cuda()

    def prepare(batch):
        q = torch.empty(batch, h, sq, d, dtype=dtype, device="cuda")
        if graph_layout == "paged":
            page = 16
            pools = [torch.empty(batch, math.ceil(sk / page), page, hk, d, dtype=dtype, device="cuda") for _ in range(2)]
            k, v = [pool.flatten(1, 2)[:, :sk].transpose(1, 2) for pool in pools]
            graph_kv = [pool.flatten(0, 1).transpose(1, 2) for pool in pools]
        else:
            k = torch.empty(batch, hk, sk, d, dtype=dtype, device="cuda")
            v = torch.empty_like(k)
            graph_kv = (k, v)
        o = torch.empty_like(q)
        lse = torch.empty(batch, h, sq, device="cuda")
        ql = torch.empty(batch, dtype=torch.int32, device="cuda")
        kl = torch.empty_like(ql)

        def bind(order):
            for i, index in enumerate(order):
                if index >= 0:
                    for dst, src in zip((q, k, v), records[index]):
                        dst[i].copy_(src)
                else:
                    q[i].fill_(float("nan"))
                    k[i].fill_(float("nan"))
                    v[i].fill_(float("nan"))
            ql.copy_(torch.tensor([sq if i >= 0 else 0 for i in order], dtype=torch.int32, device="cuda"))
            kl.copy_(torch.tensor([sk if i >= 0 else 0 for i in order], dtype=torch.int32, device="cuda"))

        if graph_layout:
            launch, ws = _d64_decode_graph(q, *graph_kv, o, lse, ql, kl, sink, splits, graph_layout == "paged")
        else:
            api = SdpaFwdDslSm90(
                q,
                k,
                v,
                o,
                sample_lse=lse,
                split_kv=splits,
                pack_gqa=pack_gqa,
                sched_policy=0,
                has_sink=True,
                seq_q_lens_present=True,
                seq_kv_lens_present=True,
                is_causal=True,
                causal_bottom_right=True,
                window_size_left=63,
            )
            assert api.check_support()
            api.compile()
            ws = torch.empty(api.scratch_workspace_bytes(), dtype=torch.uint8, device="cuda")

            def launch(output=o, stats=lse, scratch=ws):
                api.execute(q, k, v, output, stats, sinks=sink, seq_q_lens=ql, seq_kv_lens=kl, workspace=scratch)

        return q, k, v, o, lse, ws, bind, launch

    q, k, v, o, lse, ws, bind, launch = prepare(1)
    bind((0,))

    def fresh():
        oo, ll = torch.empty_like(o), torch.empty_like(lse)
        ww = torch.full_like(ws, 255)
        launch(oo, ll, ww)
        return {"o": oo[0], "lse": ll[0]}

    expected = assert_replays(fresh, repeats=4)
    qq, kk, vv = records[0]
    scores = qq.double() @ kk.double().repeat_interleave(h // hk, 0).transpose(-1, -2) / math.sqrt(d)
    qp, kp = torch.arange(sq)[:, None] + sk - sq, torch.arange(sk)[None, :]
    scores.masked_fill_((kp > qp) | (kp < qp - 63), -torch.inf)
    lr = torch.logaddexp(scores.logsumexp(-1), sink_cpu.double()[:, None])
    ref = torch.exp(scores - lr[..., None]) @ vv.double().repeat_interleave(h // hk, 0)
    torch.testing.assert_close(expected["o"].cpu().double(), ref, atol=3e-3, rtol=1e-2)
    torch.testing.assert_close(expected["lse"].cpu().double(), lr, atol=2e-3, rtol=1e-3)
    for got, want in zip((q[0], k[0], v[0]), records[0]):
        assert torch.equal(got.cpu(), want)

    q, k, v, o, lse, ws, bind, launch = prepare(129)
    bind([0] + [-1] * 128)
    launch()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph, stream=stream):
            launch()
        torch.cuda.current_stream().wait_stream(stream)
        for order in ([0] + [-1] * 128, [1, 0, 0] + [-1] * 126, [1, 2] * 64 + [0]):
            bind(order)
            ws.fill_(127)
            graph.replay()
            for batch, index in enumerate(order):
                if index == 0:
                    assert_bitwise(snapshot({"o": o[batch], "lse": lse[batch]}), expected, f"batch slot {batch}")
            empty = [i for i, x in enumerate(order) if x < 0]
            if empty:
                assert torch.all(o[empty] == 0) and torch.all(lse[empty] == -torch.inf)
        k[0].mul_(-0.5)
        v[0].add_(0.75)
        graph.replay()
        assert_bitwise(snapshot({"o": o[128], "lse": lse[128]}), expected, "changed neighbor")
        layout = graph_layout or "dense"
        group_tag = f"-g{group}" if group != 4 else ""
        assert_golden(
            f"sdpa-sm90-{layout}-d{d}{group_tag}-split{splits}-pack{int(pack_gqa)}-{str(dtype).split('.')[-1]}",
            {"q": qq, "k": kk, "v": vv, "sink": sink_cpu},
            expected,
        )
    finally:
        graph.reset()


@pytest.mark.parametrize("splits,pack_gqa", [(3, False), (17, True)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_split_forward_determinism(splits, pack_gqa, dtype, _group=4, _d=512):
    _check_split_forward(splits, pack_gqa, dtype, group=_group, d=_d)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("group", [12, 128])
def test_partial_pack_forward_determinism(group, dtype):
    _check_split_forward(3, True, dtype, group=group)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("layout", ["dense", "paged"])
def test_d64_decode_graph_replay_and_batch(layout, dtype):
    _check_split_forward(3, True, dtype, group=8, d=64, graph_layout=layout)
