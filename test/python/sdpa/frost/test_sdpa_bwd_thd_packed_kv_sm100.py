# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM100 THD backward: K/V and dK/dV as the two halves of a ``[T, 2, H, D]`` record.

D512 serves them; the d256 row cannot bind interleaved gradient views and declines at support time
instead of failing in ``build_plans`` / ``execute``.
"""

import pytest
import torch

import cudnn
from frost_test_utils import requires_dsl, requires_pre_rubin_blackwell
import test_sdpa_bwd_thd_sm100 as base

pytestmark = [requires_pre_rubin_blackwell, requires_dsl]

_D = 512


def _execute(case, *, hkv, packed_kv=False, stats_layout="token_major"):
    g, vp, (dq_t, dk_t, dv_t) = base._build_thd_bwd_graph(case, hkv=hkv, packed_kv=packed_kv, stats_layout=stats_layout)
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    g.select_plan(base._plan_index(g))
    g.check_support()
    g.build_plans()
    dq = torch.zeros_like(case.q)
    if packed_kv:
        dkv = torch.zeros(1, case.k.shape[1], 2, hkv, _D, device="cuda", dtype=case.dtype)
        dk, dv = dkv[:, :, 0], dkv[:, :, 1]
    else:
        dk, dv = torch.zeros_like(case.k), torch.zeros_like(case.v)
    vp.update({dq_t: dq, dk_t: dk, dv_t: dv})
    ws = torch.empty(max(g.get_workspace_size(), 1), device="cuda", dtype=torch.uint8)
    g.execute(vp, ws)
    torch.cuda.synchronize()
    return dq, dk, dv


def _packed_kv_case(lens, h, hkv, d=_D):
    case = base._thd_case(lens, lens, h, d, torch.bfloat16, hkv=hkv)
    kv = torch.empty(1, case.t_kv, 2, hkv, d, device="cuda", dtype=case.dtype)
    kv[:, :, 0], kv[:, :, 1] = case.k, case.v
    case.k, case.v = kv[:, :, 0], kv[:, :, 1]
    return case


@pytest.mark.L0
@pytest.mark.parametrize("h,hkv", [(4, 2), (2, 2), (4, 1)], ids=["gqa", "mha", "mqa"])
def test_k_v_as_halves_of_an_interleaved_record(h, hkv):
    case = _packed_kv_case((90, 40, 33), h, hkv)
    dq, dk, dv = _execute(case, hkv=hkv, packed_kv=True)
    base._check(case, dq, dk, dv, hkv=hkv)


@pytest.mark.L0
def test_d256_declines_interleaved_gradient_views_at_support_time():
    """The d128-contract launch cannot bind interleaved dK/dV; it must not be offered the graph."""
    case = _packed_kv_case((90, 40, 33), 4, 2, d=256)
    g, _, _ = base._build_thd_bwd_graph(case, hkv=2, packed_kv=True, stats_layout="token_major")
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    assert base._plan_index(g, "sdpa_bwd_sm100_d256") is None
