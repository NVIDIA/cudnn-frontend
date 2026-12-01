# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Absorbed-MLA decode (D576/V512, one latent KV head, paged) through the public graph: the default plan is the MLA
decode body, and it matches an fp32 reference on ragged KV lengths, shuffled pages, split and unsplit launches."""

import math

import pytest
import torch

from frost_test_utils import requires_dsl, requires_pre_rubin_blackwell

LATENT, ROPE = 512, 64


def _graph(cudnn, q, kv, table, seq_kv, o, scale, s_q):
    graph = cudnn.pygraph(
        io_data_type=cudnn.data_type.BFLOAT16 if q.dtype == torch.bfloat16 else cudnn.data_type.HALF,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
    )
    v_pool = kv[..., :LATENT]
    tq, tk, tv = graph.tensor_like(q), graph.tensor_like(kv), graph.tensor_like(v_pool)
    t_seq_q = graph.tensor_like(torch.full_like(seq_kv, s_q))
    t_seq_kv, t_kt, t_vt = graph.tensor_like(seq_kv), graph.tensor_like(table), graph.tensor_like(table)
    kwargs = dict(
        name="sdpa",
        q=tq,
        k=tk,
        v=tv,
        generate_stats=False,
        attn_scale=scale,
        use_padding_mask=True,
        seq_len_q=t_seq_q,
        seq_len_kv=t_seq_kv,
        paged_attention_k_table=t_kt,
        paged_attention_v_table=t_vt,
        paged_attention_max_seq_len_kv=int(table.shape[2]) * kv.shape[2],
    )
    if s_q > 1:
        kwargs.update(diagonal_band_right_bound=0, diagonal_alignment=cudnn.diagonal_alignment.BOTTOM_RIGHT)
    to, _ = graph.sdpa(**kwargs)
    to.set_output(True).set_dim(o.size()).set_stride(o.stride())
    graph.validate()
    graph.build_operation_graph()
    graph.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    graph.check_support()
    graph.build_plans()
    pack = {tq: q, tk: kv, tv: v_pool, to: o, t_seq_q: torch.full_like(seq_kv, s_q), t_seq_kv: seq_kv, t_kt: table, t_vt: table}
    return graph, pack


def _reference(q, kv, table, kv_lens, scale, s_q):
    b, h = q.shape[0], q.shape[1]
    page = kv.shape[2]
    out = torch.zeros(b, h, s_q, LATENT, dtype=torch.float32, device=q.device)
    for i, n in enumerate(kv_lens):
        if n == 0:
            continue
        pages = table[i, 0, : -(-n // page), 0]
        rows = kv[pages.long(), 0].reshape(-1, LATENT + ROPE)[:n].float()
        s = torch.einsum("hqd,nd->hqn", q[i].float(), rows) * scale
        # bottom-right causal: query token t of s_q sees keys [0, n - s_q + t]
        keep = torch.arange(n, device=q.device)[None, :] <= (n - s_q + torch.arange(s_q, device=q.device))[:, None]
        s = s.masked_fill(~keep[None], float("-inf"))
        out[i] = torch.einsum("hqn,nd->hqd", torch.softmax(s, -1), rows[:, :LATENT])
    return out


@pytest.mark.L0
@requires_dsl
@requires_pre_rubin_blackwell
@pytest.mark.parametrize(
    "heads,s_q,batch,dtype",
    [
        (128, 1, 2, torch.bfloat16),  # few requests: split KV + reducer
        (128, 2, 3, torch.bfloat16),  # MTP: two query tokens fold into M
        (16, 1, 3, torch.float16),
        (64, 1, 160, torch.bfloat16),  # enough requests to fill the GPU unsplit
    ],
)
def test_mla_decode_matches_reference(heads, s_q, batch, dtype):
    import cudnn

    torch.manual_seed(20261201 + heads + s_q + batch)
    page, max_kv = 64, 1100
    kv_lens = [max_kv, 1, 257, 64, 1000, 130][:batch] if batch <= 6 else [(37 * i) % max_kv + 1 for i in range(batch)]
    kv_lens = [max(n, s_q) for n in kv_lens]
    max_pages = -(-max_kv // page)
    used = sum(-(-n // page) for n in kv_lens)
    pool = used + 7
    kv = (torch.randn(pool, 1, page, LATENT + ROPE, device="cuda") * 0.5).to(dtype)
    perm = torch.randperm(pool, device="cuda").to(torch.int32)
    table = torch.zeros(batch, 1, max_pages, 1, dtype=torch.int32, device="cuda")
    start = 0
    for i, n in enumerate(kv_lens):
        k = -(-n // page)
        table[i, 0, :k, 0] = perm[start : start + k]
        start += k
    seq_kv = torch.tensor(kv_lens, dtype=torch.int32, device="cuda").view(batch, 1, 1, 1)
    q = (torch.randn(batch, s_q, heads, LATENT + ROPE, device="cuda") * 0.5).to(dtype).transpose(1, 2)
    o = torch.full((batch, s_q, heads, LATENT), float("nan"), device="cuda", dtype=dtype).transpose(1, 2)
    scale = 1 / math.sqrt(192)

    graph, pack = _graph(cudnn, q, kv, table, seq_kv, o, scale, s_q)
    assert graph.get_plan_name_at_index(graph._plan_index).startswith("sdpa_fwd_sm100_mla_decode")
    workspace = torch.empty(max(graph.get_workspace_size(), 1), device="cuda", dtype=torch.uint8)
    graph.execute(pack, workspace)
    torch.cuda.synchronize()

    ref = _reference(q, kv, table, kv_lens, scale, s_q)
    torch.testing.assert_close(o.float(), ref, atol=2e-2, rtol=2e-2)


def _fp8_graph(cudnn, q, kv, table, seq_kv, o, scale, s_q, scales, want_amax):
    graph = cudnn.pygraph(io_data_type=cudnn.data_type.FP8_E4M3, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    v_pool = kv[..., :LATENT]
    tq, tk, tv = graph.tensor_like(q), graph.tensor_like(kv), graph.tensor_like(v_pool)
    seq_q = torch.full_like(seq_kv, s_q)
    t_seq_q, t_seq_kv, t_kt, t_vt = graph.tensor_like(seq_q), graph.tensor_like(seq_kv), graph.tensor_like(table), graph.tensor_like(table)
    t_sc = {n: graph.tensor_like(t) for n, t in scales.items()}
    kwargs = dict(
        q=tq,
        k=tk,
        v=tv,
        descale_q=t_sc["dq"],
        descale_k=t_sc["dk"],
        descale_v=t_sc["dv"],
        descale_s=t_sc["ds"],
        scale_s=t_sc["ss"],
        scale_o=t_sc["so"],
        is_inference=True,
        attn_scale=scale,
        name="sdpa_fp8",
        use_padding_mask=True,
        seq_len_q=t_seq_q,
        seq_len_kv=t_seq_kv,
        paged_attention_k_table=t_kt,
        paged_attention_v_table=t_vt,
        paged_attention_max_seq_len_kv=int(table.shape[2]) * kv.shape[2],
    )
    if s_q > 1:
        kwargs["use_causal_mask_bottom_right"] = True
    ret = graph.sdpa_fp8(**kwargs)
    to, t_amax = ret[0], ret[3]
    to.set_output(True).set_dim(o.size()).set_stride(o.stride()).set_data_type(
        cudnn.data_type.BFLOAT16 if o.dtype == torch.bfloat16 else cudnn.data_type.FP8_E4M3
    )
    amax = torch.full((1, 1, 1, 1), -1.0, device="cuda")
    if want_amax:
        t_amax.set_output(True).set_dim([1, 1, 1, 1]).set_stride([1, 1, 1, 1]).set_data_type(cudnn.data_type.FLOAT)
    graph.validate()
    graph.build_operation_graph()
    graph.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    graph.check_support()
    graph.build_plans()
    pack = {tq: q, tk: kv, tv: v_pool, to: o, t_seq_q: seq_q, t_seq_kv: seq_kv, t_kt: table, t_vt: table, **{t_sc[n]: t for n, t in scales.items()}}
    if want_amax:
        pack[t_amax] = amax
    return graph, pack, amax


@pytest.mark.L0
@requires_dsl
@requires_pre_rubin_blackwell
@pytest.mark.parametrize(
    "heads,s_q,batch,out",
    [
        (128, 1, 2, "bf16"),  # split + reducer, BF16 O
        (128, 1, 2, "e4m3"),  # split: the reducer writes O and Amax_O
        (16, 2, 160, "e4m3"),  # unsplit MTP: the attention epilogue writes O and Amax_O
        (64, 1, 160, "bf16"),
    ],
)
def test_mla_decode_fp8_matches_reference(heads, s_q, batch, out):
    import cudnn

    torch.manual_seed(20261202 + heads + s_q + batch)
    page, max_kv = 64, 1100
    kv_lens = [max_kv, 1, 257][:batch] if batch <= 3 else [(37 * i) % max_kv + 1 for i in range(batch)]
    kv_lens = [max(n, s_q) for n in kv_lens]
    max_pages = -(-max_kv // page)
    pool = sum(-(-n // page) for n in kv_lens) + 7
    f8 = torch.float8_e4m3fn
    kv = torch.randn(pool, 1, page, LATENT + ROPE, device="cuda").to(f8)
    perm = torch.randperm(pool, device="cuda").to(torch.int32)
    table = torch.zeros(batch, 1, max_pages, 1, dtype=torch.int32, device="cuda")
    start = 0
    for i, n in enumerate(kv_lens):
        k = -(-n // page)
        table[i, 0, :k, 0] = perm[start : start + k]
        start += k
    seq_kv = torch.tensor(kv_lens, dtype=torch.int32, device="cuda").view(batch, 1, 1, 1)
    q = torch.randn(batch, s_q, heads, LATENT + ROPE, device="cuda").to(f8).transpose(1, 2)
    o_dtype = torch.bfloat16 if out == "bf16" else f8
    o = torch.zeros(batch, s_q, heads, LATENT, device="cuda", dtype=o_dtype).transpose(1, 2)
    dq, dk, dv, so = 0.5, 0.25, 0.75, 4.0
    scales = {n: torch.full((1, 1, 1, 1), x, device="cuda") for n, x in (("dq", dq), ("dk", dk), ("dv", dv), ("ds", 1.0), ("ss", 1.0), ("so", so))}
    scale = 1 / math.sqrt(192)

    graph, pack, amax = _fp8_graph(cudnn, q, kv, table, seq_kv, o, scale, s_q, scales, want_amax=out == "e4m3")
    assert graph.get_plan_name_at_index(graph._plan_index).startswith("sdpa_fwd_sm100_mla_decode_fp8")
    workspace = torch.empty(max(graph.get_workspace_size(), 1), device="cuda", dtype=torch.uint8)
    graph.execute(pack, workspace)
    torch.cuda.synchronize()

    # Reference over the dequantized inputs; P is quantized to e4m3 unscaled, as the kernel does.
    ref = torch.zeros(batch, heads, s_q, LATENT, device="cuda")
    for i, n in enumerate(kv_lens):
        pages = table[i, 0, : -(-n // page), 0]
        rows = kv[pages.long(), 0].reshape(-1, LATENT + ROPE)[:n].float()
        s = torch.einsum("hqd,nd->hqn", q[i].float() * dq, rows * dk) * scale
        keep = torch.arange(n, device="cuda")[None, :] <= (n - s_q + torch.arange(s_q, device="cuda"))[:, None]
        s = s.masked_fill(~keep[None], float("-inf"))
        un = torch.exp(s - s.amax(-1, keepdim=True))
        ref[i] = torch.einsum("hqn,nd->hqd", un.to(f8).float(), rows[:, :LATENT] * dv) / un.sum(-1, keepdim=True)
    got = o.float() / so
    torch.testing.assert_close(got, ref, atol=0.1 if out == "e4m3" else 0.03, rtol=0.13)
    if out == "e4m3":
        assert abs(amax.item() - ref.abs().max().item()) <= 0.02 * ref.abs().max().item()
