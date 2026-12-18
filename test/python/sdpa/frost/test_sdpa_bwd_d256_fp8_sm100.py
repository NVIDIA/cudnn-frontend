# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""D256 per-tensor FP8 backward on the D256 chain (``sdpa_bwd_sm100_d256_fp8``) through the graph contract."""

from functools import partial

import pytest
import torch
import test_sdpa_bwd_fp8_sm107 as fp8
import d512_fp8_bwd_checks as d512_checks
from frost_test_utils import requires_dsl

_ENGINE = "sdpa_bwd_sm100_d256_fp8"
_CCS = ((10, 0), (10, 3))

pytestmark = [
    pytest.mark.L0,
    requires_dsl,
    pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() not in _CCS, reason="SM100 / SM103 only"),
]


@pytest.fixture
def row(monkeypatch):
    monkeypatch.setattr(fp8, "_D", 256)
    monkeypatch.setattr(fp8, "_ENGINE", _ENGINE)
    monkeypatch.setattr(fp8, "_run_fp8", partial(fp8._run_fp8, deterministic=True))
    monkeypatch.setattr(fp8, "_REPLAY_LEFT", None, raising=False)
    monkeypatch.setattr(fp8, "_GOLDEN", "sdpa_d256_fp8_chain_bwd", raising=False)
    return fp8


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(left_bound=127),
        dict(fp8=fp8.cudnn.data_type.FP8_E5M2),
        dict(bottom_right=True),
        dict(right_bound=4),
        dict(padded=True),
        dict(sink=True),
        dict(d=192),
        dict(stride_fn=fp8._bhsd),
    ],
    ids=["window", "e5m2", "bottom-right", "right-band", "padded", "sink", "d192", "bhsd"],
)
def test_unsupported_graphs_decline(row, monkeypatch, kwargs):
    kwargs = {"d": 256, **kwargs}
    assert fp8._decline_reason(monkeypatch, engine=_ENGINE, cc=torch.cuda.get_device_capability(), **kwargs) is not None


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float16, torch.bfloat16], ids=["e4m3", "fp16", "bf16"])
@pytest.mark.parametrize(
    "shape",
    [(256, 256, 2, 2, False), (257, 129, 2, 1, True), (200, 320, 4, 2, False), (129, 385, 4, 1, True)],
    ids=["mha-full", "gqa-causal-tail", "gqa-rect-tail", "mqa-causal-rect"],
)
def test_graph_numerics(row, dtype, shape):
    sq, sk, hq, hk, causal = shape
    run = row._run_fp8(sq=sq, skv=sk, hq=hq, hkv=hk, causal=causal, grad_dtype=dtype, runs=2, ws_poison=255).check()
    assert run.graph.selected_engine.name == _ENGINE
    for name in run.outs[0]:
        assert torch.equal(run.outs[0][name].view(torch.uint8), run.outs[1][name].view(torch.uint8)), name
    for name in run.amax[0]:
        assert torch.equal(run.amax[0][name].view(torch.uint8), run.amax[1][name].view(torch.uint8)), name


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float16, torch.bfloat16], ids=["e4m3", "fp16", "bf16"])
def test_replay_batch_and_golden(row, dtype):
    d512_checks._check_replay_batch_and_golden(row, dtype)


def test_default_planning(row, monkeypatch):
    """The default walk serves D256 per-tensor FP8 from this row, and a window graph from ``sdpa_bwd_d512_fp8``."""
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    run = row._run_fp8(sq=129, skv=257, hq=2, hkv=1, causal=True, pin=False)
    assert run.graph.selected_engine is not None and run.graph.selected_engine.name == _ENGINE, run.graph.selected_engine
    run.check()
    run = row._run_fp8(sq=129, skv=257, hq=2, hkv=1, causal=True, left=63, pin=False)
    assert run.graph.selected_engine is not None and run.graph.selected_engine.name == "sdpa_bwd_d512_fp8", run.graph.selected_engine
    run.check()


@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group("gpu_exclusive")
def test_refilled_stage(row):
    from warm_stress import StressCase, assert_warm_stress

    b, hq, hk, sq, sk = 16, 8, 4, 257, 385
    run = row._run_fp8(b=b, hq=hq, hkv=hk, sq=sq, skv=sk, grad_dtype=torch.bfloat16).check()
    tiles = lambda s: (s + 255) // 256 * 2
    assert_warm_stress(
        StressCase(
            name="FP8 backward D256 chain",
            launch=lambda: run.graph.execute(run.pack, run.workspace),
            outputs={**run.outs_t, **{"amax_" + k: v for k, v in run.amax_t.items()}},
            thread_blocks=b * hq * tiles(sq) + b * hk * tiles(sk),
            refills_per_launch=(sq + 127) // 128,
            reset=lambda: run.workspace.fill_(255),
        )
    )
