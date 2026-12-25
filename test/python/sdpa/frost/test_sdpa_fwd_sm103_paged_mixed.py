# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise SM103 paged THD decode and split prefill with separate K/V layouts and page tables."""

import pytest
import torch

import cudnn
from cudnn.sdpa.fwd.kernels.sm100.d128_f16_single_q import contract as single_q
from frost_test_utils import _is_plan_for, requires_dsl
from test_sdpa_fwd_paged_sm100 import _pools, _ref_rows

pytestmark = [pytest.mark.L0, requires_dsl]


@pytest.mark.parametrize("s_q", [1, 16])
@pytest.mark.parametrize("k_hnd,v_hnd", [(False, True), (True, False)], ids=["nhd-hnd", "hnd-nhd"])
@pytest.mark.parametrize("v_page_stride", [1, 2])
def test_sm103_paged_thd_mixed_pool_replay(s_q, k_hnd, v_hnd, v_page_stride):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("SM103 mixed-pool heuristic")
    h, hk, d, page, pages = 32, 8, 128, 16, 512
    rng = torch.Generator(device="cuda").manual_seed(3038)
    k_pool, v_pool, k, v, kt = _pools(1, hk, d, page, pages, k_hnd, torch.bfloat16, generator=rng, v_hnd=v_hnd)
    # Mirror physical page IDs for V. Unused columns are valid but wrong page IDs.
    vt = torch.zeros((1, 1, pages * v_page_stride, 1), dtype=torch.int32, device="cuda")[:, :, ::v_page_stride]
    vt.copy_(v_pool.size(0) - 1 - kt)
    # Five masked tokens in the final page would have an outsized contribution if loaded as live.
    v[vt.flatten()[-1:].long(), :, -5:] = 512
    q = torch.randn(s_q, h, d, dtype=torch.bfloat16, generator=rng, device="cuda")
    cu = torch.tensor([0, s_q], dtype=torch.int32, device="cuda").view(2, 1, 1, 1)
    kv = torch.tensor([pages * page - 5], dtype=torch.int32, device="cuda").view(1, 1, 1, 1)
    bufs = dict(q=q, k=k, v=v, kt=kt, vt=vt, cu=cu, kv=kv, o=torch.empty_like(q), lse=torch.empty(s_q, h, dtype=torch.float32, device="cuda"))
    io = cudnn.data_type.BFLOAT16
    g = cudnn.pygraph(io_data_type=io, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    t = {n: g.tensor_like(x) for n, x in bufs.items() if n not in ("q", "o", "lse")}
    dim, stride = (1, h, s_q, d), (s_q * h * d, d, h * d, 1)
    t["q"] = g.tensor(dim=dim, stride=stride, data_type=io)
    t["q"].set_ragged_offset(t["cu"]).set_ragged_offset_multiplier(h * d)
    t["o"], t["lse"] = g.sdpa(
        q=t["q"],
        k=t["k"],
        v=t["v"],
        generate_stats=True,
        attn_scale=d**-0.5,
        use_padding_mask=True,
        use_causal_mask_bottom_right=True,
        cu_seq_len_q=t["cu"],
        seq_len_kv=t["kv"],
        paged_attention_k_table=t["kt"],
        paged_attention_v_table=t["vt"],
        paged_attention_max_seq_len_kv=page * pages,
        implementation=cudnn.attention_implementation.UNIFIED,
    )
    t["o"].set_output(True).set_dim(dim).set_stride(stride).set_data_type(io)
    t["o"].set_ragged_offset(t["cu"]).set_ragged_offset_multiplier(h * d)
    t["lse"].set_output(True).set_dim((1, h, s_q, 1)).set_stride((s_q * h, 1, h, 1)).set_data_type(cudnn.data_type.FLOAT)
    t["lse"].set_ragged_offset(t["cu"]).set_ragged_offset_multiplier(h)
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    g.check_support()
    g.build_plans()
    plan = g.get_plan_name_at_index(g._plan_index)
    assert _is_plan_for(plan, single_q.NAME), plan
    _, knobs = g.get_engine_and_knobs_at_index(g._plan_index)
    assert knobs[cudnn.knob_type.SPLIT_KV] > 1, plan
    ws = torch.empty(g.get_workspace_size(), device="cuda", dtype=torch.uint8)
    pack = {t[n]: x for n, x in bufs.items()}
    # Undo the V page-ID permutation for the independent, single-table reference.
    ref_o, ref_lse = _ref_rows(q.transpose(0, 1)[None], k_pool, v_pool.flip(0), kt.view(1, pages), kv.flatten(), k_hnd, d**-0.5, causal_br=True, v_hnd=v_hnd)
    o, lse = bufs["o"], bufs["lse"]
    g.execute(pack, ws)
    torch.testing.assert_close(o.float(), ref_o[0].transpose(0, 1), atol=2e-3, rtol=2e-2)
    torch.testing.assert_close(lse, ref_lse[0].T, atol=1e-3, rtol=1e-3)
    first_o, first_lse = o.clone(), lse.clone()
    captured = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(captured):
            g.execute(pack, ws)
        o.fill_(torch.nan)
        lse.fill_(torch.nan)
        ws.fill_(255)
        captured.replay()
        assert torch.equal(o.view(torch.uint8), first_o.view(torch.uint8))
        assert torch.equal(lse.view(torch.uint8), first_lse.view(torch.uint8))
    finally:
        captured.reset()
