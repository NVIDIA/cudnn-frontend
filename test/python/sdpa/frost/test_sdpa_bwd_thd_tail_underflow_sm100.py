# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM100 D512 THD backward: a sequence whose last row fully underflows.

A padded lane of the last q tile (length off the tile) reads the clamped last row's LSE. When that LSE is very negative,
exp2(score - LSE) overflows to inf in the padded lane, and inf * 0 is NaN, which the gradient GEMMs spread over the whole
(sequence, kv-head) dK/dV block. The row's own data decides it, so no graph fact predicts it.
"""

import pytest
import torch

import cudnn
from frost_test_utils import requires_dsl, requires_pre_rubin_blackwell
import test_sdpa_bwd_thd_sm100 as base

pytestmark = [pytest.mark.L0, requires_pre_rubin_blackwell, requires_dsl]

_D = 512


@pytest.mark.parametrize("twin", [False, True], ids=["role_split", "2x2"])
@pytest.mark.parametrize("lens_q, lens_kv", [((33, 65, 17), (47, 147, 80)), ((47, 100, 80), (47, 100, 80))], ids=["q_ne_kv", "q_eq_kv"])
def test_underflowed_last_row_does_not_poison_the_block(lens_q, lens_kv, twin):
    case = base._thd_case(lens_q, lens_kv, 4, _D, torch.bfloat16, hkv=2, tail_underflow=True)
    g, vp, (dq_t, dk_t, dv_t) = base._build_thd_bwd_graph(case, hkv=2, stats_layout="token_major")
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    g.select_plan(base._plan_index(g, "sdpa_bwd_sm100_d512_2x2" if twin else "sdpa_bwd_sm100_d512_role_split"))
    g.check_support()
    g.build_plans()
    dq, dk, dv = torch.zeros_like(case.q), torch.zeros_like(case.k), torch.zeros_like(case.v)
    vp.update({dq_t: dq, dk_t: dk, dv_t: dv})
    ws = torch.empty(max(g.get_workspace_size(), 1), device="cuda", dtype=torch.uint8)
    g.execute(vp, ws)
    torch.cuda.synchronize()
    assert all(torch.isfinite(x).all() for x in (dq, dk, dv)), "a gradient block is NaN"
    base._check(case, dq, dk, dv, hkv=2)
    # Replay on fresh outputs and a poisoned workspace: raw-byte equal.
    first = [x.clone() for x in (dq, dk, dv)]
    for x in (dq, dk, dv):
        x.zero_()
    ws.fill_(0xFF)
    g.execute(vp, ws)
    torch.cuda.synchronize()
    for a, b in zip(first, (dq, dk, dv)):
        assert torch.equal(a.view(torch.int16), b.view(torch.int16)), "replay differs byte for byte"
