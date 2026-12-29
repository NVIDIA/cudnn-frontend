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
_E4, _E5 = fp8.cudnn.data_type.FP8_E4M3, fp8.cudnn.data_type.FP8_E5M2
# (Q/K/V/O, dO) payloads beyond uniform E4M3: uniform E5M2 and HYBRID (E5M2 dO, so dS rounds to E5M2).
_PAYLOADS = {"e5m2": (torch.float8_e5m2, torch.float8_e5m2), "hybrid": (torch.float8_e4m3fn, torch.float8_e5m2)}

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
        dict(fp8=_E5, do_dtype=_E4),
        dict(o_dtype=_E5, do_dtype=_E5),
        dict(do_dtype=_E5, left_bound=127),
        dict(bottom_right=True),
        dict(right_bound=4),
        dict(padded=True),
        dict(sink=True),
        dict(d=192),
        dict(stride_fn=fp8._bhsd),
    ],
    ids=["window", "e5m2-q-e4m3-do", "hybrid-e5m2-o", "hybrid-window", "bottom-right", "right-band", "padded", "sink", "d192", "bhsd"],
)
def test_unsupported_graphs_decline(row, monkeypatch, kwargs):
    kwargs = {"d": 256, **kwargs}
    assert fp8._decline_reason(monkeypatch, engine=_ENGINE, cc=torch.cuda.get_device_capability(), **kwargs) is not None


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float16, torch.bfloat16], ids=["e4m3", "fp16", "bf16"])
@pytest.mark.parametrize(
    "shape",
    [(256, 256, 2, 2, False), (257, 129, 2, 1, True), (200, 320, 4, 2, False), (129, 385, 4, 1, True), (256, 129, 2, 2, False), (128, 200, 4, 2, False)],
    ids=["mha-full", "gqa-causal-tail", "gqa-rect-tail", "mqa-causal-rect", "mha-kv-tail", "gqa-short-q"],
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


@pytest.mark.parametrize(
    "engine, d, d_v",
    [
        ("sdpa_bwd_d512_fp8", 256, None),
        ("sdpa_bwd_d512_fp8", 512, None),
        ("sdpa_bwd_sm100_d192_fp8", 192, 128),
        ("sdpa_bwd_sm100_d128_fp8_pair", 128, None),
        ("sdpa_bwd_sm100_d128_fp8_accumulation", 128, None),
    ],
)
def test_hybrid_is_served_only_by_this_row(row, monkeypatch, engine, d, d_v):
    reason = fp8._decline_reason(monkeypatch, engine=engine, cc=torch.cuda.get_device_capability(), d=d, d_v=d_v, causal=False, do_dtype=_E5)
    assert reason is not None, engine


_NUMERICS_PAYLOADS = {**_PAYLOADS, "e4m3": (torch.float8_e4m3fn, torch.float8_e4m3fn)}
_GRADS = {"bf16": torch.bfloat16, "e5m2": torch.float8_e5m2}
_NUMERICS_CASES = [(p, g) for p in _PAYLOADS for g in _GRADS] + [("e4m3", "e5m2")]


@pytest.mark.parametrize("payload,grad", _NUMERICS_CASES, ids=[f"{p}-{g}" for p, g in _NUMERICS_CASES])
@pytest.mark.parametrize("shape", [(256, 256, 2, 2, False), (257, 129, 2, 1, True)], ids=["mha-full", "gqa-causal-tail"])
def test_e5m2_payload_numerics(row, payload, grad, shape):
    sq, sk, hq, hk, causal = shape
    q_dtype, do_dtype = _NUMERICS_PAYLOADS[payload]
    run = row._run_fp8(
        sq=sq, skv=sk, hq=hq, hkv=hk, causal=causal, grad_dtype=_GRADS[grad], runs=2, ws_poison=255, input_dtype=q_dtype, do_dtype=do_dtype
    ).check()
    assert run.graph.selected_engine.name == _ENGINE
    for name in run.outs[0]:
        assert torch.equal(run.outs[0][name].view(torch.uint8), run.outs[1][name].view(torch.uint8)), name


@pytest.mark.parametrize("payload", list(_PAYLOADS))
def test_e5m2_payload_replay_batch_and_golden(row, payload):
    d512_checks._check_replay_batch_and_golden(row, torch.bfloat16, payload_dtypes=_PAYLOADS[payload])


def _negative_scores(randn):
    """Positive Q and negative K make every in-range score negative, so a zero-filled out-of-range key or query (score 0)
    gets P = exp(-LSE) > 1. ``_run_fp8`` draws Q, dO, K, V in that order."""
    draws = iter(range(1 << 20))

    def draw(*args, **kwargs):
        x = randn(*args, **kwargs)
        role = next(draws) % 4
        return x.abs() + 1 if role == 0 else -(x.abs() + 1) if role == 2 else x

    return draw


@pytest.mark.parametrize(
    "shape, dtype",
    [((256, 129, 2, 2), torch.bfloat16), ((200, 320, 4, 2), torch.float8_e4m3fn), ((128, 200, 4, 2), torch.float16)],
    ids=["kv-tail", "residual-kv-tail", "short-q"],
)
def test_tail_rows_stay_out_of_amax(row, monkeypatch, shape, dtype):
    """Unmasked graphs: rows past S_q or S_kv enter neither P, dS nor the four amaxes."""
    sq, sk, hq, hk = shape
    with monkeypatch.context() as m:
        m.setattr(torch, "randn", _negative_scores(torch.randn))
        run = row._run_fp8(sq=sq, skv=sk, hq=hq, hkv=hk, causal=False, grad_dtype=dtype, seed=2781)
    run.check()


@pytest.mark.parametrize("s_descale_mul", [2.0, 0.25])
def test_non_reciprocal_s_scales(row, s_descale_mul):
    """descale_s need not be 1 / scale_s: it descales the quantized P into dV, while dS uses the unscaled P."""
    row._run_fp8(sq=256, skv=200, hq=4, hkv=2, causal=True, grad_dtype=torch.bfloat16, s_descale_mul=s_descale_mul).check()


@pytest.mark.parametrize("scale_dp", [0.0, 3.0], ids=["zero", "non-po2"])
def test_amax_dp_does_not_read_scale_dp(row, scale_dp):
    """amax_dP is max|dS| before the scale_dP cast: defined at scale_dP = 0 and the same bytes at any scale."""
    run = row._run_fp8(sq=256, skv=200, hq=4, hkv=2, causal=True, grad_dtype=torch.bfloat16).check()
    want = run.amax[0]["dP"].clone()
    run.pack[run.ts["scale_dP"]].fill_(scale_dp)
    run.amax_t["dP"].fill_(float("nan"))
    run.graph.execute(run.pack, run.workspace)
    torch.cuda.synchronize()
    assert torch.equal(run.amax_t["dP"].view(torch.int32), want.view(torch.int32)), (run.amax_t["dP"].item(), want.item())


def test_kv_tail_golden(row):
    """Golden bytes for an unmasked graph whose S_kv and S_q end inside a tile."""
    from determinism_utils import assert_golden

    run = row._run_fp8(b=2, hq=4, hkv=2, sq=128, skv=200, causal=False, grad_dtype=torch.bfloat16, runs=2, ws_poison=255).check()
    outputs = [{**out, **{"amax_" + k: v for k, v in amax.items()}} for out, amax in zip(run.outs, run.amax)]
    for name in outputs[0]:
        assert torch.equal(outputs[0][name].view(torch.uint8), outputs[1][name].view(torch.uint8)), name
    scalars = {name: run.pack[run.ts[name]].clone() for name in row._SCALARS}
    assert_golden("sdpa_d256_fp8_chain_bwd_kv_tail_bfloat16", {**run.inputs, **scalars}, outputs[0])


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
