# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""D256/D512 per-tensor FP8 backward through the graph contract."""

from functools import partial

import pytest
import torch
import test_sdpa_bwd_fp8_sm107 as fp8
import d512_fp8_bwd_checks as d512_checks
from frost_test_utils import requires_dsl, requires_pre_rubin_blackwell

pytestmark = [pytest.mark.L0, requires_dsl, requires_pre_rubin_blackwell]


class TestD512Fp8Backward:
    @pytest.fixture(params=[(512, torch.float8_e4m3fn), (256, torch.float8_e4m3fn), (256, torch.float8_e5m2)], ids=["d512", "d256-e4m3", "d256-e5m2"])
    def d512(self, monkeypatch, request):
        from cudnn.frost.buffers import cutedsl_state
        from cudnn.sdpa.bwd.d512_fp8_contract import environment_error

        error = environment_error(torch.cuda.get_device_capability(), cutedsl_state()[1])
        if error is not None:
            pytest.skip(error)
        width, input_dtype = request.param
        monkeypatch.setattr(fp8, "_D", width)
        monkeypatch.setattr(fp8, "_run_fp8", partial(fp8._run_fp8, input_dtype=input_dtype, deterministic=True))
        monkeypatch.setattr(fp8, "_ENGINE", "sdpa_bwd_d512_fp8")
        return fp8

    test_unsupported_graphs_decline = staticmethod(d512_checks.test_unsupported_graphs_decline)
    test_graph_numerics = staticmethod(d512_checks.test_graph_numerics)
    test_replay_batch_and_golden = staticmethod(d512_checks.test_replay_batch_and_golden)
    test_default_planning_serves_large_head = staticmethod(d512_checks.test_default_planning_serves_large_head)
    test_non_reciprocal_s_scales = staticmethod(d512_checks.test_non_reciprocal_s_scales)

    @pytest.mark.gpu_exclusive
    @pytest.mark.xdist_group("gpu_exclusive")
    def test_refilled_stage(self, d512):
        from warm_stress import StressCase, assert_warm_stress

        run = d512._run_fp8(b=16, hq=8, hkv=4, sq=257, skv=385, grad_dtype=torch.bfloat16, record=(20614, {})).check()
        assert_warm_stress(
            StressCase(
                name=f"FP8 backward D{d512._D} {run.inputs['q'].dtype}",
                launch=lambda: run.graph.execute(run.pack, run.workspace),
                outputs={**run.outs_t, **{"amax_" + k: v for k, v in run.amax_t.items()}},
                thread_blocks=16 * 4 * 4 * (d512._D // 128),
                refills_per_launch=11,
                reset=lambda: run.workspace.fill_(255),
            )
        )


def test_d256_input_format_cache_isolation(monkeypatch):
    monkeypatch.setattr(fp8, "_D", 256)
    monkeypatch.setattr(fp8, "_ENGINE", "sdpa_bwd_d512_fp8")
    for payload in (torch.float8_e4m3fn, torch.float8_e5m2, torch.float8_e4m3fn):
        fp8._run_fp8(sq=17, skv=33, input_dtype=payload, grad_dtype=torch.float8_e5m2, record=(20614, {})).check()


@pytest.mark.parametrize("payload", [torch.float8_e4m3fn, torch.float8_e5m2])
def test_d256_e5m2_gradient_replay(monkeypatch, payload):
    monkeypatch.setattr(fp8, "_D", 256)
    monkeypatch.setattr(fp8, "_ENGINE", "sdpa_bwd_d512_fp8")
    monkeypatch.setattr(fp8, "_run_fp8", partial(fp8._run_fp8, input_dtype=payload, deterministic=True))
    d512_checks._check_replay_batch_and_golden(fp8, torch.float8_e5m2)
