# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native SM80 split-KV qualification over independently bound page pools."""

import pytest
import torch
import cudnn
from frost_test_utils import _SM, requires_dsl
from test_sdpa_fwd_paged_sm80 import test_native_paged_adapter_rebind_replay as _paged_probe

pytestmark = [pytest.mark.L0, requires_dsl, pytest.mark.skipif(_SM != 80, reason="requires native SM80")]


def test_split_launch_domain():
    from dataclasses import replace
    from types import SimpleNamespace
    from cudnn.sdpa.fwd import config_sm80, engines

    params = config_sm80.TemplateParams(split_kv=3)
    config_sm80.validate_params(params)
    config_sm80.validate_params(replace(params, thd_varlen=True))
    for splits in (0, 65536):
        with pytest.raises(ValueError, match="split_kv"):
            config_sm80.validate_params(replace(params, split_kv=splits))
    caps = next(s.capabilities for s in engines.ENGINE_SPECS if s.name == "sdpa_fwd_prefill_sm80")
    # Batch times splits may exceed gridDim.z: the producer flattens batch
    # into x, while the combine places only the unsplit batch on z.
    knobs = engines.SdpaFwdKnobs(split_kv=3, sched_policy=0)
    assert engines.launch_grid_mismatch(caps, SimpleNamespace(b=65535, h_q=1, thd=False), knobs) is None
    for batch, heads, splits in ((65536, 1, 3), (1, 65536, 3), (1, 1, 65536)):
        assert "65535" in engines.launch_grid_mismatch(caps, SimpleNamespace(b=batch, h_q=heads, thd=False), replace(knobs, split_kv=splits))
    # THD launches batch x split_kv on gridDim.z.
    assert engines.launch_grid_mismatch(caps, SimpleNamespace(b=21845, h_q=1, thd=True), knobs) is None
    assert "65535" in engines.launch_grid_mismatch(caps, SimpleNamespace(b=21846, h_q=1, thd=True), knobs)


def test_combine_form_keeps_the_own_forms_up_to_sixteen_splits():
    from cudnn.sdpa.fwd.kernels.sm100 import split_combine as comb
    from cudnn.sdpa.fwd.kernels.sm80.prepared_host import SM80_DECODE_GRID_MAX_LEAN_BLOCKS, combine_form

    on, off, walk = comb.DECODE_GRID_ON, comb.DECODE_GRID_OFF, comb.DECODE_GRID_CHAIN_WALK
    assert combine_form(1, 8, 4, 128, 16, False) == off and combine_form(128, 8, 4, 128, 16, False) == off
    for splits in (17, 64, 128):
        assert combine_form(1, 8, 4, 512, splits, False) == on
        assert combine_form(128, 8, 4, 512, splits, False) == walk
    small = SM80_DECODE_GRID_MAX_LEAN_BLOCKS
    assert combine_form(1, small, 1, 128, 32, False) == on and combine_form(1, small + 1, 1, 128, 32, False) == walk
    assert combine_form(1, 8, 4, 128, 32, True) == off and combine_form(1, 8, 4, 66, 32, False) == off


@pytest.mark.parametrize("dims", [(64, 64), (128, 128), (192, 128), (256, 256), (512, 512), (576, 512)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("graph_mode", [False, True])
def test_paged_split_rebind(dims, dtype, graph_mode, cudnn_handle, monkeypatch):
    single_q = graph_mode
    splits = 17 if single_q else 3
    knobs = {cudnn.knob_type.SPLIT_KV: splits, cudnn.knob_type.SCHED_POLICY: 0}
    _paged_probe(
        (*dims, 16, "HND", "NHD", "br_swa"),
        dtype,
        False,
        graph_mode,
        cudnn_handle,
        monkeypatch,
        case_index=31,
        split_kv=splits,
        graph_knobs=knobs,
        single_q=single_q,
        has_sink=True,
        sink_endpoints=True,
        sink_stride=1,
    )


@pytest.mark.parametrize("dims", [(128, 128), (512, 512), (576, 512)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("stats_log2", [False, True])
def test_dense_split_partial_initialization(dims, dtype, stats_log2, pack_gqa=False):
    """Every scratch row is written before reduction, under replay and empty KV."""
    import math
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm80

    d, dv = dims
    b, h, hk, sq, sk = 3, 8, 2, 5, 129
    gen = torch.Generator().manual_seed(321)
    qc = torch.randn((b, sq, h, d + 8), generator=gen, dtype=dtype)
    kc = torch.randn((b, hk, sk, d + 8), generator=gen, dtype=dtype)
    vc = torch.randn((b, sk, hk, dv + 8), generator=gen, dtype=dtype)
    q = qc.cuda()[..., :d].transpose(1, 2)
    k = kc.cuda()[..., :d]
    v = vc.cuda()[..., :dv].transpose(1, 2)
    ob = torch.full((b, sq, h, dv + 8), 77, dtype=dtype, device="cuda")
    o = ob[..., :dv].transpose(1, 2)
    lb = torch.full((b, h, sq * 2), 77.0, device="cuda")
    lse = lb[..., ::2] if stats_log2 else None
    sink = torch.tensor([-float("inf"), float("inf"), -3, 2, -float("inf"), float("inf"), -2, 3], device="cuda")
    qlens = torch.tensor([sq, 3, 0], dtype=torch.int32, device="cuda")
    klens = torch.tensor([sk, 0, 17], dtype=torch.int32, device="cuda")
    api = SdpaFwdDslSm80(
        q,
        k,
        v,
        o,
        sample_lse=lse,
        split_kv=17,
        pack_gqa=pack_gqa,
        sched_policy=1,
        has_sink=True,
        seq_q_lens_present=True,
        seq_kv_lens_present=True,
        is_causal=True,
        causal_bottom_right=True,
        window_size_left=31,
        stats_log2=stats_log2,
    )
    assert api.check_support()
    api.compile()
    ws = torch.empty(api.scratch_workspace_bytes(), dtype=torch.uint8, device="cuda")

    def execute(workspace=ws):
        api.execute(q, k, v, o, lse, sinks=sink, seq_q_lens=qlens, seq_kv_lens=klens, workspace=workspace)

    # Rejections precede all scratch or output writes.
    if dims == (128, 128) and dtype == torch.bfloat16 and stats_log2:
        for bad in (None, ws[:-1], torch.empty(ws.numel() + 16, dtype=torch.uint8, device="cuda")[1 : ws.numel() + 1], torch.empty_like(ws, device="cpu")):
            with pytest.raises(ValueError, match="workspace"):
                execute(bad)
            assert torch.all(ob == 77) and torch.all(lb == 77)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(stream):
            execute()
            with torch.cuda.graph(graph, stream=stream):
                execute()
        torch.cuda.current_stream().wait_stream(stream)
        baseline = None
        for poison in (0, 255, 127):
            ws.fill_(poison)
            ob.fill_(77)
            lb.fill_(77)
            graph.replay()
            torch.cuda.synchronize()
            actual = (o.cpu(), None if lse is None else lse.cpu())
            if baseline is not None:
                assert torch.equal(actual[0].view(torch.uint8), baseline[0].view(torch.uint8))
                if lse is not None:
                    assert torch.equal(actual[1].view(torch.uint8), baseline[1].view(torch.uint8))
            baseline = actual
            for batch, (nq, nk) in enumerate(zip((sq, 3, 0), (sk, 0, 17))):
                qq = qc[batch, :nq, :, :d].transpose(0, 1).double()
                kk = kc[batch, :, :nk, :d].double().repeat_interleave(h // hk, 0)
                vv = vc[batch, :nk, :, :dv].transpose(0, 1).double().repeat_interleave(h // hk, 0)
                scores = qq @ kk.transpose(-1, -2) / math.sqrt(d)
                qp = torch.arange(nq)[:, None] + nk - nq
                kp = torch.arange(nk)[None, :]
                scores.masked_fill_((kp > qp) | (kp < qp - 31), -float("inf"))
                logsum = torch.logaddexp(scores.logsumexp(-1), sink.cpu().double()[:, None])
                weights = torch.where(torch.isfinite(logsum[..., None]), torch.exp(scores - logsum[..., None]), 0.0)
                ref = weights @ vv
                torch.testing.assert_close(actual[0][batch, :, :nq].double(), ref, atol=4e-3, rtol=1e-2)
                assert torch.all(actual[0][batch, :, nq:] == 0)
                if lse is not None:
                    torch.testing.assert_close(actual[1][batch, :, :nq].double(), logsum * math.log2(math.e), atol=2e-3, rtol=1e-3)
                    assert torch.all(actual[1][batch, :, nq:] == -float("inf"))
            assert torch.all(ob[..., dv:] == 77)
            assert torch.all(lb[..., 1::2] == 77)
    finally:
        graph.reset()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("graph_mode", [False, True])
@pytest.mark.parametrize("pack_gqa", [False, True])
def test_split_workspace_128_byte_alignment(dtype, graph_mode, pack_gqa, cudnn_handle, monkeypatch):
    # 2 splits * B3 * Q65 * H3 * D200 * 2 bytes has a 128-byte aligned
    # partial-O extent which is not 256-byte aligned. Guard the exact advertised
    # workspace during independent page-table rebinding and graph replay.
    knobs = {cudnn.knob_type.SPLIT_KV: 2, cudnn.knob_type.SCHED_POLICY: 0, cudnn.knob_type.PACK_GQA: int(pack_gqa)}
    _paged_probe(
        (200, 200, 16, "HND", "NHD", "br_swa"),
        dtype,
        False,
        graph_mode,
        cudnn_handle,
        monkeypatch,
        case_index=103,
        split_kv=2,
        graph_knobs=knobs,
        pack_gqa=pack_gqa,
        heads=(3, 1),
    )


@pytest.mark.parametrize("sq", [65535, 65536])
def test_chain_walk_long_query_launch(sq):
    """A deep sink-free split over a long dense query takes the chain walk; its rows past grid Y's 65535 still launch."""
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm80
    from cudnn.sdpa.fwd.kernels.sm80 import prepared_host
    from cudnn.sdpa.fwd.kernels.sm100 import split_combine as comb

    b, h, d, sk, splits = 1, 1, 64, 4096, 32
    assert prepared_host.combine_form(b, h, sq, d, splits, False) == comb.DECODE_GRID_CHAIN_WALK
    gen = torch.Generator(device="cuda").manual_seed(5)
    q = torch.randn((b, sq, h, d), generator=gen, device="cuda", dtype=torch.float16).transpose(1, 2)
    k = torch.randn((b, h, sk, d), generator=gen, device="cuda", dtype=torch.float16)
    v = torch.randn((b, sk, h, d), generator=gen, device="cuda", dtype=torch.float16).transpose(1, 2)
    o = torch.full((b, sq, h, d), float("nan"), device="cuda", dtype=torch.float16).transpose(1, 2)
    api = SdpaFwdDslSm80(q, k, v, o, split_kv=splits)
    assert api.check_support()
    api.compile()
    ws = torch.empty(api.scratch_workspace_bytes(), dtype=torch.uint8, device="cuda")
    api.execute(q, k, v, o, None, workspace=ws)
    torch.cuda.synchronize()
    ref = torch.nn.functional.scaled_dot_product_attention(q.float(), k.float(), v.float())
    torch.testing.assert_close(o.float(), ref, atol=4e-3, rtol=1e-2)
