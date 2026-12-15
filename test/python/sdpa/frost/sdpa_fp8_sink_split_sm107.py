# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native Rubin FP8 split partials exclude sinks until the final combine."""

from dataclasses import replace

import pytest
import torch

from frost_test_utils import requires_dsl, requires_rubin
import test_sdpa_prepared_fp8 as shared

pytestmark = [pytest.mark.L0, requires_dsl, requires_rubin]


@pytest.mark.parametrize("d,dv", [(64, 64), (128, 128), (192, 128)])
@pytest.mark.parametrize("split", [2, 9])
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("output", [torch.bfloat16, torch.float8_e4m3fn])
def test_native_fp8_sink_split_rebind_replay(d, dv, split, dtype, output):
    sq = 1 if split == 2 else 17
    sink = torch.linspace(-120, 120, 4, device="cuda").view(1, 4, 1, 1)
    g, vp, ws, bufs, tensors = shared._case(arch="sm107", d=d, dv=dv, sq=sq, skv=256, split_kv=split, dtype=dtype, output_dtype=output, sink=sink)
    from cudnn.engines.manifest import family_for
    from cudnn.sdpa.fwd.kernels.sm107.d128_fp8_multi_q.contract import NAME as MULTI_Q, Geometry as MultiQ

    selected = g.plans[g._plan_index]
    eid, knobs = selected.engine_id, replace(selected.knobs, pack_gqa=split == 9, sched_policy=split % 3)
    multi_q = family_for(g).offered_ids()[MULTI_Q]
    if d != 192 and eid != multi_q:
        # Decode defaults to the swap-AB record, and this test covers the native multi-Q body.
        eid, knobs = multi_q, MultiQ(d_flavor=d, cga=1).canonical_knobs(knobs)
    g.create_execution_plan(eid, knobs)
    g.select_plan(len(g.plans) - 1)
    g.check_support()
    g.build_plans()
    ws = torch.empty(max(1, g.get_workspace_size()), dtype=torch.uint8, device="cuda")
    expected = "sm107/d192_fp8_multi_q/kernel.py" if d == 192 else "sm107/d128_fp8_multi_q/kernel.py"
    module = g._compiled_plans[g._plan_index]._compiled.kernel_module
    assert module.__file__.endswith(expected)
    assert module.CFG.SPLIT_KV == split and bool(module.CFG.PACK_GQA) == (split == 9)
    prepared = g._compiled_plans[g._plan_index]._prepared
    assert prepared.spec.has_sink and prepared.spec.split == split and prepared.spec.combine is not None
    for iteration in range(2):
        if iteration:
            for name in ("q", "k", "v", "o", "lse", "amax_o", "sinks", "descale_q", "scale_o"):
                bufs[name] = bufs[name].clone()
                vp[tensors[name]] = bufs[name]
            bufs["sinks"].fill_(5)
            bufs["scale_o"].fill_(1.9)
            ws = torch.empty_like(ws)
        g.execute(vp, ws)
        shared._check(bufs, thd=False, sq=sq, skv=256)
        with shared._cuda_graph() as capture:
            torch.cuda.set_sync_debug_mode("error")
            try:
                before = torch.cuda.memory_stats()["allocation.all.allocated"]
                g.execute(vp, ws)
                assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
            finally:
                torch.cuda.set_sync_debug_mode("default")
            with torch.cuda.graph(capture):
                g.execute(vp, ws)
            fresh = {name: value.clone() for name, value in bufs.items()}
            rebound = dict(vp)
            for name, tensor in tensors.items():
                if name in fresh:
                    rebound[tensor] = fresh[name]
            fresh["sinks"].fill_(7)
            fresh_ws = torch.empty_like(ws)
            g.execute(rebound, fresh_ws)
            shared._check(fresh, thd=False, sq=sq, skv=256)
            bufs["sinks"].fill_(-3)
            for name in ("o", "lse", "amax_o"):
                bufs[name].fill_(float("nan"))
            capture.replay()
            shared._check(bufs, thd=False, sq=sq, skv=256)


@pytest.mark.parametrize("d,dv", [(64, 64), (128, 128), (192, 128)])
@pytest.mark.parametrize("output", [torch.bfloat16, torch.float8_e4m3fn])
def test_native_fp8_sink_split_standalone(d, dv, output):
    from test_sdpa_prepared_fp8_split import test_prepared_fp8_split_standalone_default_scales

    test_prepared_fp8_split_standalone_default_scales("sm107", d, dv, output, sink=True)


@pytest.mark.parametrize("d", [512])
def test_native_fp8_sink_keeps_independent_split_domain(d):
    from cudnn.sdpa.fwd import engines
    from test_sdpa_fwd_dsl_sm107 import _caps, _quant_facts

    knobs = engines.SdpaFwdKnobs(split_kv=4, cga=4)
    facts = _quant_facts(d_qk=d, d_v=d, s_q=16, s_kv=256, has_sink=True)
    assert engines.mismatch(_caps("sdpa_fwd_sm107_d512_fp8_role_split"), facts, knobs) is None
    # Per-tensor D512 gained split partials; the block-scaled sibling retains its own decline.
    blocked = engines.mismatch(_caps("sdpa_fwd_prefill_sm107_mxfp8"), _quant_facts(is_mx=True, d_qk=d, d_v=d, has_sink=True), replace(knobs, cga=2))
    assert blocked is not None and "split" in blocked, blocked
