# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Backend engine guards for SDPA with dropout.

Forward, cc 9.0: the native engine (9; 2 under COMPOSITE) can return a wrong O while the GPU runs other work
(``sdpa/fwd/backend_guard.py``); engine 8 (composite: 1) serves the graph. Backward, cc 10.x: with dropout and a bias or
ALiBi the native engine (5; 17 on cc 10.7) scales dQ and dK by an extra (1 - p) (``sdpa/bwd/backend_guard.py``); nothing
else serves the graph, so it is declined. References apply the forward's ``rng_dump`` keep mask.

Both bounds are 93001: the fixes are in 9.30.0.42 and every 9.30.0 build reports 93000, so on 9.30.0 a detector accepts
either outcome. The forward detector is opt-in (``CUDNN_TEST_BACKEND_FAULT_DETECTOR=1``): the defect needs a busy GPU and
was not reproduced here, so the run is a long stress loop that skips when it sees nothing.
"""

from dataclasses import replace
import math
import os

import cudnn
import pytest

from cudnn.sdpa.bwd import backend_guard as bwd
from cudnn.sdpa import graph_analyzer
from cudnn.sdpa.fwd import backend_guard as fwd
from cudnn.sdpa.graph_analyzer import SdpaGraphFacts

pytestmark = pytest.mark.L0

_DETECTOR_OPT_IN = "CUDNN_TEST_BACKEND_FAULT_DETECTOR"
_B, _H, _S, _D, _P = 2, 4, 512, 128, 0.3


def _facts(**over):
    base = dict(b=_B, h_q=_H, h_kv=_H, s_q=_S, s_kv=_S, d_qk=_D, d_v=_D, dtype=cudnn.data_type.BFLOAT16, dtype_o=cudnn.data_type.BFLOAT16)
    return replace(SdpaGraphFacts(**base, has_dropout=True), **over)


# ------------------------------------------------------------------------------------------------- host-only domain


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("dtype", [cudnn.data_type.HALF, cudnn.data_type.BFLOAT16])
def test_sm90_dropout_guard_arms(monkeypatch, dtype):
    monkeypatch.setattr(cudnn, "backend_version", lambda: 93000)
    excluded = fwd.backend_engine_guard(None, _facts(device_cc=(9, 0), dtype=dtype, dtype_o=dtype))
    assert {9, 2} <= set(excluded) and 8 not in excluded and 1 not in excluded
    assert all("dropout" in excluded[engine] for engine in (9, 2))


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "over",
    [dict(has_dropout=False), dict(device_cc=(10, 0)), dict(device_cc=(8, 0)), dict(is_backward=True), dict(invalid="bad graph")],
)
def test_sm90_dropout_guard_leaves_other_graphs_alone(monkeypatch, over):
    monkeypatch.setattr(cudnn, "backend_version", lambda: 93000)
    excluded = fwd.backend_engine_guard(None, _facts(**{"device_cc": (9, 0), **over}))
    assert not {9, 2} & set(excluded)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("cc, engine", [((10, 0), 5), ((10, 3), 5), ((10, 7), 17)])
@pytest.mark.parametrize("extra", [dict(has_bias=True), dict(has_alibi=True)])
def test_dropout_bias_guard_arms(monkeypatch, cc, engine, extra):
    monkeypatch.setattr(cudnn, "backend_version", lambda: 93000)
    excluded = bwd.backend_engine_guard(None, _facts(is_backward=True, device_cc=cc, **extra))
    assert set(excluded) == {engine} and "(1 - p)" in excluded[engine]


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "over",
    [
        dict(has_bias=False, has_alibi=False),
        dict(has_dropout=False),
        dict(device_cc=(9, 0)),
        dict(device_cc=(12, 0)),
        dict(is_backward=False),
        dict(is_fp8=True, dtype=cudnn.data_type.FP8_E4M3),
    ],
)
def test_dropout_bias_guard_leaves_other_graphs_alone(monkeypatch, over):
    monkeypatch.setattr(cudnn, "backend_version", lambda: 93000)
    facts = _facts(**{"is_backward": True, "device_cc": (10, 0), "has_bias": True, **over})
    assert not {5, 17} & set(bwd.backend_engine_guard(None, facts))


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("version, armed", [(92400, True), (93000, True), (93001, False)])
def test_dropout_guards_version_bound(monkeypatch, version, armed):
    monkeypatch.setattr(cudnn, "backend_version", lambda: version)
    assert bool(fwd._sm90_dropout_engine_guard(None, _facts(device_cc=(9, 0)))) is armed
    assert bool(bwd._dropout_bias_engine_guard(_facts(is_backward=True, device_cc=(10, 0), has_bias=True))) is armed


# ------------------------------------------------------------------------------------------------------- device cases


def _torch():
    import torch

    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    return torch


def _operands(torch):
    gen = torch.Generator(device="cuda").manual_seed(0)
    q, k, v, dO = (torch.randn(_B, _S, _H, _D, device="cuda", dtype=torch.bfloat16, generator=gen).transpose(1, 2) for _ in range(4))
    bias = (torch.randn(1, _H, _S, _S, device="cuda", generator=gen) * 0.5).to(torch.bfloat16)
    seed = torch.full((1, 1, 1, 1), 123, dtype=torch.int64, device="cuda")
    offset = torch.full((1, 1, 1, 1), 456, dtype=torch.int64, device="cuda")
    return q, k, v, dO, bias, seed, offset


def _graph():
    return cudnn.pygraph(io_data_type=cudnn.data_type.BFLOAT16, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)


_MASK = dict(diagonal_band_right_bound=0, diagonal_alignment=cudnn.diagonal_alignment.TOP_LEFT)


def _forward(torch, ops, bias, alibi, impl=None):
    """A causal BF16 forward with dropout and an rng_dump: graph, variant pack, O, Stats and the keep mask."""
    q, k, v, _, bias_t, seed, offset = ops
    g = _graph()
    values = [q, k, v, seed, offset] + ([bias_t] if bias else [])
    tq, tk, tv, ts, to, *tb = (g.tensor_like(t) for t in values)
    mask = torch.zeros(_B, _H, _S, _S, device="cuda", dtype=torch.float32)
    tm = g.tensor_like(mask)
    o = torch.empty(_B, _S, _H, _D, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    stats = torch.empty(_B, _H, _S, 1, device="cuda", dtype=torch.float32)
    kw = dict(implementation=impl) if impl is not None else {}
    O, ST = g.sdpa(q=tq, k=tk, v=tv, bias=tb[0] if tb else None, use_alibi_mask=alibi, attn_scale=_D**-0.5, generate_stats=True,
                   dropout=(_P, ts, to), rng_dump=tm, **_MASK, **kw)  # fmt: skip
    O.set_output(True).set_dim(list(o.shape)).set_stride(list(o.stride()))
    ST.set_output(True).set_data_type(cudnn.data_type.FLOAT).set_dim(list(stats.shape)).set_stride(list(stats.stride()))
    g.validate()
    g.build_operation_graph()
    return g, {**dict(zip([tq, tk, tv, ts, to, *tb], values)), tm: mask, O: o, ST: stats}, o, stats, mask


def _run(torch, g, pack, index=0):
    g.build_plan_at_index(index)
    g.execute_plan_at_index(pack, torch.empty(max(1, g.get_workspace_size_plan_at_index(index)), device="cuda", dtype=torch.uint8), index)
    torch.cuda.synchronize()


def _plans(g):
    g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    return [(index, int(plan.engine_id)) for index, plan in enumerate(g.plans)]


def _straddles(fixed_in):
    """9.30.0.42 carries the fix but reports 93000 like the earlier 9.30.0 builds: such a build may measure either way."""
    return fixed_in == cudnn.backend_version() + 1


def _forward_ref(torch, ops, bias, alibi, mask):
    from sdpa.fp16_ref import compute_ref

    q, k, v, _, bias_t, _, _ = ops
    return compute_ref(q, k, v, attn_scale=_D**-0.5, bias=bias_t if bias else None, is_alibi=alibi, right_bound=0, dropout_prob=_P,
                       dropout_mask=mask, torch_type=torch.bfloat16)[0]  # fmt: skip


@pytest.mark.parametrize("bias, alibi", [(False, False), (True, False), (False, True)])
def test_sm90_dropout_default_avoids_the_native_engine(monkeypatch, bias, alibi):
    """While guarded the default forward with dropout on cc 9.0 runs another engine, and its O matches the reference."""
    torch = _torch()
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("the SM90 dropout guard covers cc 9.0")
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    ops = _operands(torch)
    g, pack, o, _, mask = _forward(torch, ops, bias, alibi)
    plans = _plans(g)
    if fwd._sm90_dropout_engine_guard(g, g._facts_for(graph_analyzer.analyze)):
        assert not {9, 2} & {engine for _, engine in plans}, plans
    _run(torch, g, pack)
    assert (o.float() - _forward_ref(torch, ops, bias, alibi, mask)).abs().max().item() < 0.05


def test_sm90_dropout_guard_is_current(monkeypatch):
    """Detector for SM90_DROPOUT_WRONG_O_FIXED_IN: with the guard lifted, engines 9 and 2 run the graph repeatedly while
    another stream keeps the GPU busy. At or above the bound every run must be right. Below it a wrong O confirms the
    guard; a clean loop skips, because the defect is timing dependent."""
    if os.environ.get(_DETECTOR_OPT_IN) != "1":
        pytest.skip(f"maintenance detector: set {_DETECTOR_OPT_IN}=1 to stress the installed backend")
    torch = _torch()
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("the SM90 dropout guard covers cc 9.0")
    fixed_in = fwd.SM90_DROPOUT_WRONG_O_FIXED_IN
    below = fixed_in is None or cudnn.backend_version() < fixed_in
    monkeypatch.setattr(fwd, "SM90_DROPOUT_WRONG_O_FIXED_IN", 0)
    ops = _operands(torch)
    side, big = torch.cuda.Stream(), torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
    worst, runs = 0.0, 0
    for impl in (cudnn.attention_implementation.AUTO, cudnn.attention_implementation.COMPOSITE):
        for bias, alibi in ((False, False), (True, False)):
            g, pack, o, _, mask = _forward(torch, ops, bias, alibi, impl)
            for index, engine in _plans(g):
                if engine not in (9, 2):
                    continue
                for _ in range(20):
                    o.fill_(float("nan"))
                    with torch.cuda.stream(side):
                        for _ in range(6):
                            big @ big
                    _run(torch, g, pack, index)
                    worst = max(worst, (o.float() - _forward_ref(torch, ops, bias, alibi, mask)).abs().max().nan_to_num(float("inf")).item())
                    runs += 1
    if not runs:
        pytest.skip(f"cuDNN {cudnn.backend_version()} offers neither engine 9 nor 2 for this graph")
    if not below:
        assert worst < 0.05, f"cuDNN {cudnn.backend_version()} at or above the bound returns a wrong O with dropout (worst {worst:.4f})"
    elif worst < 0.05:
        pytest.skip(f"not reproduced in {runs} busy runs (worst |O - ref| {worst:.4f}); the guard rests on the backend team's report")


def _backward(torch, ops, o, stats, bias, alibi):
    q, k, v, dO, bias_t, seed, offset = ops
    g = _graph()
    values = [q, k, v, o, dO, stats, seed, offset] + ([bias_t] if bias else [])
    tq, tk, tv, to, tdo, tst, ts, tof, *tb = (g.tensor_like(t) for t in values)
    grads = [torch.empty(_B, _S, _H, _D, device="cuda", dtype=torch.bfloat16).transpose(1, 2) for _ in range(3)]
    outs = g.sdpa_backward(q=tq, k=tk, v=tv, o=to, dO=tdo, stats=tst, bias=tb[0] if tb else None, use_alibi_mask=alibi, attn_scale=_D**-0.5,
                           dropout=(_P, ts, tof), **_MASK)  # fmt: skip
    for tensor, grad in zip(outs, grads):
        tensor.set_output(True).set_dim(list(grad.shape)).set_stride(list(grad.stride()))
    g.validate()
    g.build_operation_graph()
    return g, {**dict(zip([tq, tk, tv, to, tdo, tst, ts, tof, *tb], values)), **dict(zip(outs, grads))}, grads


def _backward_case(torch, bias, alibi):
    """Forward through the default plan (its O, Stats and keep mask), the backward graph and the reference gradients."""
    from sdpa.fp16_ref import compute_ref_backward

    ops = _operands(torch)
    g, pack, o, stats, mask = _forward(torch, ops, bias, alibi)
    _plans(g)
    _run(torch, g, pack)
    q, k, v, dO, bias_t, _, _ = ops
    ref = compute_ref_backward(q, k, v, o, dO, attn_scale=_D**-0.5, bias=bias_t if bias else None, is_alibi=alibi, right_bound=0,
                               dropout_prob=_P, dropout_mask=mask, torch_type=torch.bfloat16)[:3]  # fmt: skip
    return ops, o, stats, ref


def _rel(got, want):
    return ((got.float() - want).abs().max() / want.abs().max()).nan_to_num(float("inf")).item()


def _requires_dropout_bias_device(torch):
    if torch.cuda.get_device_capability() not in bwd.DROPOUT_BIAS_GRAD_ENGINES:
        pytest.skip("the dropout-with-bias backward guard covers cc 10.0 / 10.3 / 10.7")


@pytest.mark.parametrize("bias, alibi", [(True, False), (False, True)])
def test_dropout_bias_backward_is_declined_while_guarded(monkeypatch, bias, alibi):
    torch = _torch()
    _requires_dropout_bias_device(torch)
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    if cudnn.backend_version() >= bwd.DROPOUT_BIAS_GRAD_FIXED_IN:
        pytest.skip(f"cuDNN {cudnn.backend_version()} is at or above the recorded fix")
    ops, o, stats, _ = _backward_case(torch, bias, alibi)
    g, _, _ = _backward(torch, ops, o, stats, bias, alibi)
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match=r"\(1 - p\)"):
        g.build([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])


@pytest.mark.parametrize("bias, alibi", [(True, False), (False, True)])
def test_dropout_bias_guard_is_current(monkeypatch, bias, alibi):
    """Detector for DROPOUT_BIAS_GRAD_FIXED_IN: with the guard lifted the native engine's dQ / dK must be wrong below the
    bound and right at or above it; dV is right throughout."""
    torch = _torch()
    _requires_dropout_bias_device(torch)
    recorded = cudnn.backend_version() < bwd.DROPOUT_BIAS_GRAD_FIXED_IN
    straddles = _straddles(bwd.DROPOUT_BIAS_GRAD_FIXED_IN)
    monkeypatch.setattr(bwd, "DROPOUT_BIAS_GRAD_FIXED_IN", 0)
    ops, o, stats, ref = _backward_case(torch, bias, alibi)
    g, pack, grads = _backward(torch, ops, o, stats, bias, alibi)
    native = [index for index, engine in _plans(g) if engine in bwd.DROPOUT_BIAS_GRAD_ENGINES[torch.cuda.get_device_capability()]]
    if not native:
        pytest.skip(f"cuDNN {cudnn.backend_version()} does not offer the native backward engine for this graph")
    for index in native:
        # Finite sentinels (exact in bf16, distinct per gradient): an unwritten element stays finite and matches no arm.
        def run():
            for i, grad in enumerate(grads):
                grad.fill_(2.0 ** (8 + i))
            _run(torch, g, pack, index)
            assert _rel(grads[2], ref[2]) < 0.05, ("dV", _rel(grads[2], ref[2]))
            return [not torch.isfinite(got).all() for got in grads[:2]]

        first = run()
        if not recorded:
            assert not any(first), f"cuDNN {cudnn.backend_version()} at or above the recorded fix: dQ / dK non-finite {first}"
        nonfinite = all(first) and all(run())
        err = [_rel(got, want) for got, want in zip(grads, ref)]
        scaled = [_rel(got, (1 - _P) * want) for got, want in zip(grads[:2], ref[:2])]
        # Only the reported signals count as the defect: dQ and dK both scaled by (1 - p), or both non-finite on two runs (below the bound only).
        wrong = max(scaled) < 0.05 or nonfinite
        assert wrong or max(err[:2]) < 0.05, f"dQ / dK match neither the reference nor the recorded defect: {err[:2]}, scaled {scaled}"
        assert straddles or wrong == recorded, (
            f"cuDNN {cudnn.backend_version()} {g.get_plan_name_at_index(index)}: dQ / dK relative errors {err[:2]}, "
            f"guard says {'wrong' if recorded else 'right'}: update DROPOUT_BIAS_GRAD_FIXED_IN in sdpa/bwd/backend_guard.py"
        )
