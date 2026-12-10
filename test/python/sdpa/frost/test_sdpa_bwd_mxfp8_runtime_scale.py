# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A runtime attn_scale on the D256 MXFP8 backward rows.

The graph declares attn_scale as a pass-by-value FP32 (1, 1, 1, 1) tensor, the form TransformerEngine binds. The row serving
D256 on the device runs the case: ``sdpa_bwd_sm100_d256_mxfp8`` on cc 10.0 / 10.3 and ``sdpa_bwd_sm107_mxfp8`` on cc 10.7.
The harness is the SM100 suite's (``test_sdpa_bwd_mxfp8_sm100._run``).
"""

import pytest
import torch

import cudnn
import test_sdpa_bwd_mxfp8_sm100 as mx100
from frost_test_utils import requires_dsl

pytestmark = [requires_dsl]

_D = 256
_SCALES = (_D**-0.5, 2 * _D**-0.5, -(_D**-0.5), 0.0)
_CASE = dict(hq=8, hkv=2, sq=257, skv=256, causal=True, d=_D)


def _require_d256_row():
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("the D256 MXFP8 backward rows are SM100 / SM103 / SM107")


def _bits(run):
    return tuple(x.view(torch.int16) for x in run.expected)


@pytest.mark.L0
@pytest.mark.parametrize("scale", _SCALES, ids=lambda x: f"{x:+.4f}")
def test_runtime_attn_scale_matches_static(scale):
    """The plan reads the scale at execute: it reproduces the MXFP8 reference at any finite value (negative and zero included)
    and is bit-identical to the plan of a graph that declares the same value."""
    _require_d256_row()
    runtime = mx100._run(scale_value=scale, runtime_scale=True, **_CASE)
    if scale == 0.0:  # a static zero is declined by the SM100 row; the runtime plan is checked against the reference (exact zero dQ / dK)
        return
    static = mx100._run(scale_value=scale, **_CASE)
    for got, ref in zip(_bits(runtime), _bits(static)):
        torch.testing.assert_close(got, ref, rtol=0, atol=0)


@pytest.mark.L0
def test_runtime_attn_scale_follows_the_value_at_every_execute():
    """One built plan, three values: each execute reads the scale bound at that call. O and Stats stay those of the first
    scale, so the result is the backward at the new scale over fixed inputs, and matches the static plan of that value."""
    _require_d256_row()
    first, *later = _SCALES[:3]
    run = mx100._run(scale_value=first, runtime_scale=True, **_CASE)
    scale_t = run.refs["attn_scale"]
    outs = [run.pack[run.refs[name]] for name in ("dq", "dk", "dv")]
    for scale in later:
        run.pack[scale_t] = torch.tensor([scale], dtype=torch.float32)
        for out in outs:
            out.fill_(float("nan"))
        run.graph.execute(run.pack, run.workspace)
        torch.cuda.synchronize()
        static = mx100._run(scale_value=scale, stats_scale=first, **_CASE)
        for name, out, ref in zip(("dQ", "dK", "dV"), outs, _bits(static)):
            assert not torch.isnan(out).any(), f"scale {scale}: {name} has NaN"
            torch.testing.assert_close(out.view(torch.int16), ref, rtol=0, atol=0)


@pytest.mark.L0
@pytest.mark.parametrize("d,dv", [(128, 128), (192, 128)], ids=["d128", "d192"])
def test_runtime_attn_scale_is_not_served_on_the_kernel_pair(d, dv):
    """The pair heads require a finite positive compiled-in scale: the MXFP8 pair row is not offered a runtime scale."""
    g, *_ = mx100._build_graph(1, 2, 2, 256, 256, d=d, dv=dv, runtime_scale=True)
    g.create_execution_plans([cudnn.heur_mode.A])
    names = [g.get_plan_name_at_index(i) for i in range(g.get_execution_plan_count())]
    assert not any(n.startswith("sdpa_bwd_sm100_mxfp8_pair") for n in names), names
