# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM100 D512 THD backward: bucketed token capacity and padded gaps.

* ``max_total_seq_len_*`` bounds the token count, not the allocation: buffers holding only the live tokens are valid
  under a larger declaration (TE declares a power-of-two bucket and binds the real tokens).
* A padded layout (gaps between sequences, bound offsets) gives the same bytes whatever the gaps hold.
"""

import pytest
import torch

import cudnn
from frost_test_utils import requires_dsl, requires_pre_rubin_blackwell
import test_sdpa_bwd_thd_sm100 as base
from thd_padded_test_utils import padded

pytestmark = [pytest.mark.L0, requires_pre_rubin_blackwell, requires_dsl]

_D = 512


def _execute(case, *, hkv, declared=None, workspace_inside_q=None):
    kw = {} if declared is None else dict(max_total_seq_len_q=declared, max_total_seq_len_kv=declared)
    g, vp, (dq_t, dk_t, dv_t) = base._build_thd_bwd_graph(case, hkv=hkv, stats_layout="token_major", **kw)
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    g.select_plan(base._plan_index(g))
    g.check_support()
    g.build_plans()
    dq, dk, dv = torch.zeros_like(case.q), torch.zeros_like(case.k), torch.zeros_like(case.v)
    vp.update({dq_t: dq, dk_t: dk, dv_t: dv})
    ws = torch.empty(max(g.get_workspace_size(), 1), device="cuda", dtype=torch.uint8)
    if workspace_inside_q is not None:
        # The workspace starts 4 KiB into Q's live storage: past the first element, inside the bound buffer.
        ws = workspace_inside_q[4096 : 4096 + ws.numel()]
    g.execute(vp, ws)
    torch.cuda.synchronize()
    return dq, dk, dv


@pytest.mark.parametrize("bucket", [1280, 2048], ids=["tight", "pow2"])
def test_declared_total_above_the_bound_buffers(bucket):
    case = base._thd_case((90, 40, 33), (90, 40, 33), 4, _D, torch.bfloat16, hkv=2)
    assert case.t_q < bucket
    dq, dk, dv = _execute(case, hkv=2, declared=bucket)
    for x, n in ((dq, case.t_q), (dk, case.t_kv), (dv, case.t_kv)):
        assert x.shape[1] == n and torch.isfinite(x).all()
    base._check(case, dq, dk, dv)


def test_padded_gaps_never_reach_the_results():
    """Raw-byte equality of every gradient row across what the gaps hold and how wide they are."""
    base_case = base._thd_case((90, 40, 33), (90, 40, 33), 4, _D, torch.bfloat16, hkv=2)
    live = []
    for gaps, fill in (([5, 0, 9], float("nan")), ([5, 0, 9], 1e4), ([5, 0, 9], "rand"), ([64, 17, 3], float("nan"))):
        case = padded(base_case, gaps, fill)
        dq, dk, dv = _execute(case, hkv=2)
        base._check(case, dq, dk, dv)
        rows = []
        for i in range(case.b):
            q0, k0 = case.cu_q[i], case.cu_k[i]
            rows += [dq[0, q0 : q0 + case.lens_q[i]], dk[0, k0 : k0 + case.lens_kv[i]], dv[0, k0 : k0 + case.lens_kv[i]]]
        live.append(torch.cat([r.reshape(-1).view(torch.int16) for r in rows]))
    assert all(torch.equal(live[0], other) for other in live[1:])


def test_workspace_inside_a_bound_buffer_is_rejected():
    """A ragged-origin port is admitted on one element but occupies the storage it was bound with."""
    case = base._thd_case((600, 400, 233), (600, 400, 233), 8, _D, torch.bfloat16, hkv=4)
    big = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")
    q = big[: case.q.numel() * case.q.element_size()].view(case.q.dtype).view(case.q.shape)
    q.copy_(case.q)
    case.q = q
    with pytest.raises((ValueError, RuntimeError), match="overlap"):
        _execute(case, hkv=4, declared=2048, workspace_inside_q=big)
