# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""THD backward: bucketed token capacity and padded gaps.

* ``max_total_seq_len_*`` bounds the token count, not the allocation: buffers holding only the live tokens are valid
  under a larger declaration (TE declares a power-of-two bucket and binds the real tokens). Checked on every FROST plan
  the current GPU admits, across head widths.
* A padded layout (gaps between sequences, bound offsets) gives the same bytes whatever the gaps hold (SM100 D512).
"""

import pytest
import torch

import cudnn
from cudnn.engines.engine_ids import is_python_engine
from frost_test_utils import requires_dsl, requires_pre_rubin_blackwell
import test_sdpa_bwd_thd_sm100 as base
from thd_padded_test_utils import padded

pytestmark = [pytest.mark.L0, requires_dsl]

_D = 512
# Head widths with a FROST THD backward row, per compute capability.
_SERVED = {(8, 0): (128, 256), (8, 6): (128, 256), (8, 9): (128, 256), (10, 0): (128, 256, 512), (12, 0): (128, 256, 512)}


def _graph(case, hkv, declared):
    kw = {} if declared is None else dict(max_total_seq_len_q=declared, max_total_seq_len_kv=declared)
    g, vp, outs = base._build_thd_bwd_graph(case, hkv=hkv, stats_layout="token_major", **kw)
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    return g, vp, outs


def _frost_plans(case, hkv, declared):
    try:
        g = _graph(case, hkv, declared)[0]
    except cudnn.cudnnGraphNotSupportedError:
        return []
    return [(i, g.get_plan_name_at_index(i)) for i in range(g.get_execution_plan_count()) if is_python_engine(g.get_engine_and_knobs_at_index(i)[0])]


def _built(case, hkv, declared, plan_index):
    g, vp, outs = _graph(case, hkv, declared)
    g.select_plan(base._plan_index(g) if plan_index is None else plan_index)
    g.check_support()
    g.build_plans()
    return g, vp, outs


def _execute(case, *, hkv, declared=None, workspace_inside_q=None, plan_index=None, built=None):
    g, vp, (dq_t, dk_t, dv_t) = built or _built(case, hkv, declared, plan_index)
    dq, dk, dv = torch.zeros_like(case.q), torch.zeros_like(case.k), torch.zeros_like(case.v)
    vp.update({dq_t: dq, dk_t: dk, dv_t: dv})
    ws = torch.empty(max(g.get_workspace_size(), 1), device="cuda", dtype=torch.uint8)
    if workspace_inside_q is not None:
        # The workspace starts 4 KiB into Q's live storage: past the first element, inside the bound buffer.
        ws = workspace_inside_q[4096 : 4096 + ws.numel()]
    g.execute(vp, ws)
    torch.cuda.synchronize()
    return dq, dk, dv


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("d", [128, 256, 512])
def test_every_plan_serves_buffers_below_the_declared_total(d, dtype, monkeypatch):
    """Every FROST plan that admits the bucketed graph computes it from buffers that hold only the live tokens."""
    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    case = base._thd_case((90, 40, 33), (90, 40, 33), 4, d, dtype, hkv=2)
    served = []
    for index, name in _frost_plans(case, 2, 2048):
        try:
            built = _built(case, 2, 2048, index)
        except (NotImplementedError, cudnn.cudnnGraphNotSupportedError):
            continue
        dq, dk, dv = _execute(case, hkv=2, declared=2048, built=built)
        for x, n in ((dq, case.t_q), (dk, case.t_kv), (dv, case.t_kv)):
            assert x.shape[1] == n and torch.isfinite(x).all(), name
        base._check(case, dq, dk, dv)
        served.append(name)
    if not served:
        assert d not in _SERVED.get(torch.cuda.get_device_capability(), ()), f"no FROST plan served a bucketed D{d} THD backward"
        pytest.skip(f"no FROST plan admits a bucketed D{d} THD backward here")


@requires_pre_rubin_blackwell
@pytest.mark.parametrize("bucket", [1280, 2048], ids=["tight", "pow2"])
def test_declared_total_above_the_bound_buffers(bucket):
    case = base._thd_case((90, 40, 33), (90, 40, 33), 4, _D, torch.bfloat16, hkv=2)
    assert case.t_q < bucket
    dq, dk, dv = _execute(case, hkv=2, declared=bucket)
    for x, n in ((dq, case.t_q), (dk, case.t_kv), (dv, case.t_kv)):
        assert x.shape[1] == n and torch.isfinite(x).all()
    base._check(case, dq, dk, dv)


@requires_pre_rubin_blackwell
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


@requires_pre_rubin_blackwell
def test_workspace_inside_a_bound_buffer_is_rejected():
    """A ragged-origin port is admitted on one element but occupies the storage it was bound with."""
    case = base._thd_case((600, 400, 233), (600, 400, 233), 8, _D, torch.bfloat16, hkv=4)
    big = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")
    q = big[: case.q.numel() * case.q.element_size()].view(case.q.dtype).view(case.q.shape)
    q.copy_(case.q)
    case.q = q
    with pytest.raises((ValueError, RuntimeError), match="overlap"):
        _execute(case, hkv=4, declared=2048, workspace_inside_q=big)
