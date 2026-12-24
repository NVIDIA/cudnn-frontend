# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bytewise repeatability and batch independence of the SM80 split forward path."""

import math

import pytest
import torch

from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm80
from determinism_utils import assert_bitwise, assert_golden, assert_replays, snapshot
from frost_test_utils import _SM, requires_dsl

pytestmark = [pytest.mark.L0, requires_dsl, pytest.mark.skipif(_SM != 80, reason="requires native SM80")]


@pytest.mark.parametrize("d,splits", [(128, 3), (512, 17)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_split_forward_determinism(
    d, splits, dtype, tile_m=None, tile_n=None, golden_suffix="", pack_gqa=False, heads=(8, 2), has_sink=True, s_kv=257, window=63, s_q=17
):
    h, hk = heads
    sq, sk = s_q, s_kv
    rng = torch.Generator().manual_seed(941)
    records = [tuple(torch.randn(shape, generator=rng).to(dtype) * 0.25 for shape in ((h, sq, d), (hk, sk, d), (hk, sk, d))) for _ in range(3)]
    sink_cpu = torch.linspace(-3, 3, h)
    sink = sink_cpu.cuda() if has_sink else None

    def prepare(batch):
        q = torch.empty(batch, h, sq, d, dtype=dtype, device="cuda")
        k = torch.empty(batch, hk, sk, d, dtype=dtype, device="cuda")
        v = torch.empty_like(k)
        o = torch.empty_like(q)
        lse = torch.empty(batch, h, sq, device="cuda")
        ql = torch.empty(batch, dtype=torch.int32, device="cuda")
        kl = torch.empty_like(ql)
        api = SdpaFwdDslSm80(
            q,
            k,
            v,
            o,
            sample_lse=lse,
            split_kv=splits,
            pack_gqa=pack_gqa,
            sched_policy=0,
            tile_m=tile_m,
            tile_n=tile_n,
            has_sink=has_sink,
            seq_q_lens_present=True,
            seq_kv_lens_present=True,
            is_causal=True,
            causal_bottom_right=True,
            window_size_left=window,
        )
        assert api.check_support()
        api.compile()
        ws = torch.empty(api.scratch_workspace_bytes(), dtype=torch.uint8, device="cuda")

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
    scores.masked_fill_((kp > qp) | (kp < qp - (sk if window is None else window)), -torch.inf)
    lr = torch.logaddexp(scores.logsumexp(-1), sink_cpu.double()[:, None]) if has_sink else scores.logsumexp(-1)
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
        inputs = {"q": qq, "k": kk, "v": vv, "sink": sink_cpu} if has_sink else {"q": qq, "k": kk, "v": vv}
        assert_golden(f"sdpa-sm80-dense-d{d}-split{splits}-{str(dtype).split('.')[-1]}{golden_suffix}", inputs, expected)
    finally:
        graph.reset()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_sink_free_split_forward_determinism_past_sixteen_splits(dtype):
    """Without a sink the combine may take its decode-grid form, which past 16 splits rounds differently from the other
    forms: batch 1 and batch 129 must still take the same one.  Every split holds live keys, in both chains."""
    test_split_forward_determinism(64, 32, dtype, tile_m=16, tile_n=16, golden_suffix="-nosink-m16-n16", has_sink=False, s_kv=1024, window=None)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_sink_free_split_forward_determinism_across_combine_forms(dtype):
    """Past 16 splits a small grid takes the decode-grid combine and a large one the chain walk: batch 1 (8 lean blocks) and
    batch 129 (1032) take different forms here and must still store the same bytes."""
    test_split_forward_determinism(64, 32, dtype, tile_m=16, tile_n=16, golden_suffix="-nosink-q4-m16-n16", has_sink=False, s_kv=1024, window=None, s_q=4)
