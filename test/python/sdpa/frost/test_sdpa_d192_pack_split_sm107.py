# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Packed D192/V128 split records on the native multi-Q engine."""

import pytest
import torch

from frost_test_utils import requires_dsl


@pytest.mark.L0
@requires_dsl
@pytest.mark.parametrize("dtype,page,d_qk,d_v", [(torch.bfloat16, 16, 192, 128), (torch.float16, 64, 192, 128), (torch.float16, 64, 160, 96)])
def test_paged_packed_split(dtype, page, d_qk, d_v):
    import cudnn
    from test_sdpa_fwd_paged_sm100 import _run_graph
    from test_sdpa_fwd_dsl_sm107 import _rubin_only

    _rubin_only()
    knobs = {cudnn.knob_type.TILE_CGA_M: 2, cudnn.knob_type.SPLIT_KV: 4, cudnn.knob_type.PACK_GQA: 1}
    _run_graph(
        3,
        32,
        2,
        d_qk,
        page,
        1024 // page,
        [1023, 85, 0],
        True,
        dtype=dtype,
        stats=True,
        s_q=8,
        d_v=d_v,
        sink=True,
        window_left=127,
        causal_br=True,
        pack_gqa=True,
        v_hnd=False,
        replay=True,
        arch="sm107",
        record=(20556, knobs),
    )


@pytest.mark.L0
@requires_dsl
@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
def test_packed_split_batch_invariance(dtype_name):
    from native_d128_dense_paged_determinism import test_replay_batch_and_golden

    test_replay_batch_and_golden(dtype_name, dtype_name, 2, 4, 128, head_dim=192, value_dim=128)


@pytest.mark.L0
@requires_dsl
def test_dense_packed_split_replay():
    from sm107_half_test_utils import _half_prefold_api, _half_oracle, _rubin_only
    from warm_stress import StressCase, assert_warm_stress

    _rubin_only()
    batch, heads, kv_heads, q_len, kv_len, splits = 16, 32, 2, 3, 2048, 4
    api, t = _half_prefold_api(
        192,
        128,
        torch.bfloat16,
        prefolded=False,
        with_stats=True,
        split_kv=splits,
        b=batch,
        hq=heads,
        hkv=kv_heads,
        s_q=q_len,
        s_kv=kv_len,
        pack_gqa=True,
    )
    api.check_support()
    api.compile()
    assert (api._k_mod.CFG.TILE_K, api._k_mod.CFG.TILE_O, api._k_mod.CFG.PACK_G) == (192, 128, 16)
    ws = torch.empty(api.scratch_workspace_bytes(), device="cuda", dtype=torch.uint8)

    def execute():
        api.execute(t["q"], t["k"], t["v"], t["out"], t["lse"], workspace=ws)

    execute()
    expected, stats = _half_oracle(t["q"].cpu(), t["k"].cpu(), t["v"].cpu(), logit_scale=t["attn_scale"], masked=None, sinks=None)
    torch.testing.assert_close(t["out"].cpu().double(), expected, atol=0.005, rtol=0.02)
    torch.testing.assert_close(t["lse"].cpu().double(), stats, atol=6e-4, rtol=0)
    case = StressCase(
        name="sm107-d192-packed-split",
        launch=execute,
        outputs={"o": t["out"].transpose(1, 2), "lse": t["lse"]},
        thread_blocks=batch * kv_heads * splits * 2,
        refills_per_launch=kv_len // (splits * 128) - 2,
    )
    assert_warm_stress(case, warm=512, poisoned=512)
