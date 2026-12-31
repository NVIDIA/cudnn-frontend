# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Legacy SM90 ragged-backward exclusion, replay protection, and version detector."""

import sys
from dataclasses import replace

import cudnn
import pytest
from cudnn.engines import manifest
from cudnn.sdpa import graph_analyzer
from cudnn.sdpa.bwd import backend_guard as guard
from cudnn.sdpa.graph_analyzer import SdpaGraphFacts

pytestmark = pytest.mark.L0


def _facts(**overrides):
    facts = SdpaGraphFacts(is_backward=True, device_cc=(9, 0), thd=True, d_qk=200, d_v=72, dtype=cudnn.data_type.BFLOAT16)
    return replace(facts, **overrides)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "version,excluded",
    [
        (90000, True),
        (91002, True),
        (91600, True),
        (91801, True),
        (91901, True),
        (92000, True),
        (92101, True),
        (92200, True),
        (92301, True),
        (92302, True),
        (92400, True),
        (92401, True),
        (92500, True),
        (92501, False),
        (92700, False),
    ],
)
@pytest.mark.parametrize("dtype", [cudnn.data_type.HALF, cudnn.data_type.BFLOAT16])
def test_ragged_backward_guard_version_bounds(monkeypatch, version, excluded, dtype):
    monkeypatch.setattr(cudnn, "backend_version", lambda: version)
    result = guard.backend_engine_guard(None, _facts(dtype=dtype))
    assert set(result) == ({6} if excluded else set())
    if excluded:
        assert "fixed in cuDNN 9.25.1" in result[6]


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "overrides",
    [
        dict(d_qk=192),
        dict(d_qk=128),
        dict(d_qk=512),
        dict(d_v=64),
        dict(d_v=192),
        dict(thd=False),
        dict(device_cc=(8, 0)),
        dict(device_cc=(10, 0)),
        dict(device_cc=(10, 7)),
        dict(device_cc=(12, 0)),
        dict(is_backward=False),
        dict(is_fp8=True),
        dict(is_mxfp8=True),
        dict(dtype=cudnn.data_type.FLOAT),
        dict(invalid="bad graph"),
    ],
)
@pytest.mark.parametrize("version", [91801, 92400])
def test_ragged_backward_guard_preserves_other_domains(monkeypatch, overrides, version):
    monkeypatch.setattr(cudnn, "backend_version", lambda: version)
    assert guard.backend_engine_guard(None, _facts(**overrides)) == {}


@pytest.mark.cpu_only_test
def test_ragged_backward_guard_manifest_and_missing_facts():
    family = next(f for f in manifest.MANIFEST if f.name == "frost_sdpa_bwd")
    assert manifest.resolve_backend_engine_guard(family) is guard.backend_engine_guard
    assert guard.backend_engine_guard(None, None) == {}


def _graph(dtype=cudnn.data_type.BFLOAT16, *, ragged_q=True, ragged_kv=True):
    g = cudnn.pygraph(io_data_type=dtype, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    b, h, s, dqk, dv = 2, 1, 129, 200, 72

    def tensor(name, width, dt=dtype, ragged=ragged_q):
        result = g.tensor(name=name, dim=(b, h, s, width), stride=(h * s * width, width, h * width, 1), data_type=dt)
        if ragged:
            offset = g.tensor(name=name + "_offset", dim=(b + 1,), stride=(1,), data_type=cudnn.data_type.INT64)
            result.set_ragged_offset(offset)
        return result

    q, k, v, o, do, stats = (
        tensor("q", dqk),
        tensor("k", dqk, ragged=ragged_kv),
        tensor("v", dv, ragged=ragged_kv),
        tensor("o", dv),
        tensor("do", dv),
        tensor("stats", 1, cudnn.data_type.FLOAT),
    )
    seq_q = g.tensor(name="seq_q", dim=(b, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT32)
    seq_kv = g.tensor(name="seq_kv", dim=(b, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT32)
    grads = g.sdpa_backward(q=q, k=k, v=v, o=o, dO=do, stats=stats, attn_scale=dqk**-0.5, use_padding_mask=True, seq_len_q=seq_q, seq_len_kv=seq_kv)
    for grad, source in zip(grads, (q, k, v)):
        grad.set_output(True).set_dim(source.get_dim()).set_stride(source.get_stride()).set_ragged_offset(source.ragged_offset)
    g.validate()
    g.build_operation_graph()
    return g


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("ragged_q,ragged_kv", [(True, True), (False, False), (True, False), (False, True)])
def test_mixed_ragged_layout_is_provider_support_not_invalid(monkeypatch, ragged_q, ragged_kv):
    from cudnn.sdpa.fwd import engines as fwd
    from cudnn.sdpa.bwd import engines as bwd

    monkeypatch.setattr(graph_analyzer, "_device_cc", lambda: (9, 0))
    g = _graph(ragged_q=ragged_q, ragged_kv=ragged_kv)
    facts = graph_analyzer.analyze(g)
    assert facts.invalid is None
    assert facts.is_backward and facts.device_cc == (9, 0)
    assert (facts.d_qk, facts.d_v, facts.dtype) == (200, 72, cudnn.data_type.BFLOAT16)
    assert facts.thd == ragged_q
    assert facts.mixed_qkv_ragged == (ragged_q != ragged_kv)
    if facts.mixed_qkv_ragged:
        # Neither direction may treat a legal backend layout as a FROST layout.
        # Check every registered row, including explicit public engine replay.
        for spec in bwd.ENGINE_SPECS:
            assert "all dense or all ragged" in bwd.mismatch(spec.capabilities, facts)
        for spec in fwd.ENGINE_SPECS:
            assert "all dense or all ragged" in fwd.mismatch(spec.capabilities, replace(facts, is_backward=False))


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("ragged_kv", [True, False], ids=["ragged-kv", "dense-kv"])
@pytest.mark.parametrize("knobs", [{}, {cudnn.knob_type.STREAM_K: 1}])
@pytest.mark.parametrize("version", [91600, 91801, 92302, 92400, 92500])
def test_ragged_backward_explicit_replay_declines_before_lowering(monkeypatch, knobs, version, ragged_kv):
    monkeypatch.setattr(cudnn, "backend_version", lambda: version)
    monkeypatch.setattr(graph_analyzer, "_device_cc", lambda: (9, 0))
    g = _graph(ragged_kv=ragged_kv)
    facts = graph_analyzer.analyze(g)
    assert facts.invalid is None and facts.thd and facts.is_backward
    monkeypatch.setattr(g, "_lower_backend_graph", lambda: pytest.fail("an excluded engine must not be lowered"))
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="ragged tile mapping is fixed"):
        g.create_execution_plan(6, knobs)


@pytest.mark.parametrize("ragged_kv", [True, False], ids=["ragged-kv", "dense-kv"])
@pytest.mark.parametrize("mode", [cudnn.heur_mode.A, cudnn.heur_mode.B, cudnn.heur_mode.OPENSOURCE])
def test_ragged_backward_default_has_no_unsafe_plan(mode, ragged_kv):
    import torch

    if torch.cuda.get_device_capability() != (9, 0) or cudnn.backend_version() >= guard.RAGGED_TILE_MAPPING_FIXED_IN:
        pytest.skip("requires native SM90 with an affected backend before cuDNN 9.25.1")
    g = _graph(ragged_kv=ragged_kv)
    try:
        g.create_execution_plans([mode, cudnn.heur_mode.FALLBACK])
    except cudnn.cudnnGraphNotSupportedError:
        return
    from cudnn.engines.engine_ids import BACKEND_HEURISTIC_ENGINE_ID

    assert all(plan.engine_id != 6 for plan in g.plans)
    if any(plan.engine_id == BACKEND_HEURISTIC_ENGINE_ID for plan in g.plans):
        # OPENSOURCE can leave an opaque candidate even with no concrete
        # backend configs. On this old SM90 stack that candidate must decline;
        # merely appearing in the unbuilt list is not successful execution.
        assert g._lowered_graph.get_execution_plan_count() == 0
        with pytest.raises(cudnn.cudnnGraphNotSupportedError):
            g.check_support()
            g.build_plans()


@pytest.mark.parametrize("ragged_kv", [True, False], ids=["ragged-kv", "dense-kv"])
@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
@pytest.mark.parametrize("deterministic", [False, True])
def test_ragged_backward_fix_version_detector(monkeypatch, request, cudnn_handle, dtype_name, deterministic, ragged_kv):
    """Known-old failure is a detector result, not a qualified numerical case."""
    import torch
    from sdpa.fp16 import TensorUid, exec_sdpa
    from sdpa.random_config import ExecConfig

    if torch.cuda.get_device_capability() != (9, 0) or cudnn.backend_version() < 91000:
        pytest.skip("requires native SM90 and the numerical harness's cuDNN 9.10+ baseline")
    affected = cudnn.backend_version() < guard.RAGGED_TILE_MAPPING_FIXED_IN
    monkeypatch.setattr(guard, "RAGGED_TILE_MAPPING_FIXED_IN", 0)
    original_plans = cudnn.pygraph.create_execution_plans

    def pin_backend_backward(graph, heuristics=None):
        original_plans(graph, heuristics)
        if graph_analyzer.analyze(graph).is_backward:
            index = next((i for i, plan in enumerate(graph.plans) if plan.engine_id == 6), None)
            if index is None:
                pytest.skip(f"cuDNN {cudnn.backend_version()} no longer offers engine 6 for the detector graph")
            graph.select_plan(index)

    monkeypatch.setattr(cudnn.pygraph, "create_execution_plans", pin_backend_backward)
    if not ragged_kv:
        from cudnn.graph_types import Tensor

        set_ragged_offset = Tensor.set_ragged_offset
        kv_uids = {int(uid) for uid in (TensorUid.k, TensorUid.v, TensorUid.dK, TensorUid.dV)}

        def dense_kv_offset(tensor, offset):
            if tensor.get_uid() in kv_uids:
                # Full equal lengths make the harness's dense and packed K/V
                # byte offsets identical. Only the graph declaration changes.
                assert tensor.get_stride()[0] == tensor.get_dim()[2] * tensor.get_stride()[2]
                offset = None
            return set_ragged_offset(tensor, offset)

        monkeypatch.setattr(Tensor, "set_ragged_offset", dense_kv_offset)
    cfg = ExecConfig(
        data_type=getattr(torch, dtype_name),
        rng_geom_seed=829,
        rng_data_seed=857,
        is_infer=False,
        is_padding=True,
        is_ragged=True,
        is_determin=deterministic,
        batches=2,
        d_qk=200,
        d_v=72,
        s_q=129,
        s_kv=129,
        h_q=1,
        h_k=1,
        h_v=1,
        seq_len_q=[129, 103] if ragged_kv else [129, 129],
        seq_len_kv=[129, 112] if ragged_kv else [129, 129],
        diag_align=cudnn.diagonal_alignment.TOP_LEFT,
        right_bound=None,
        with_ragged_token_gap=False,
        with_ragged_head_gap=False,
    )
    cfg.fill_derived_fields()
    if affected:
        with pytest.raises(pytest.fail.Exception, match="disallowed mismatches"):
            exec_sdpa(cfg, request, cudnn_handle)
    else:
        exec_sdpa(cfg, request, cudnn_handle)


# ------------------------------------------------------------------------------- non-positive attn_scale engine guard
# Backend backward engines return non-finite gradients at attn_scale <= 0 where a score is masked: the native engines of
# cc 10.x on every graph, engines 6 / 7 on dense graphs without a causal mask whose last key tile is partial.

_NONPOSITIVE = dict(thd=False, d_qk=64, d_v=64, s_q=300, s_kv=300, scale=-0.1)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "cc,over,engines",
    [
        ((10, 0), dict(), {5, 7}),
        ((10, 3), dict(), {5, 7}),
        ((10, 7), dict(), {17, 7}),
        ((10, 0), dict(causal=True), {5}),
        ((10, 0), dict(thd=True), {5}),
        ((10, 7), dict(s_kv=256), {17}),
        ((9, 0), dict(), {6, 7}),
        ((8, 0), dict(), {7}),
        ((8, 6), dict(), {7}),
        ((8, 9), dict(s_kv=65), {7}),
        ((12, 0), dict(), {7}),
        ((12, 1), dict(s_kv=65), {7}),
    ],
)
@pytest.mark.parametrize("scale", [0.0, -0.1])
def test_nonpositive_scale_guard_arms(monkeypatch, cc, over, engines, scale):
    monkeypatch.setattr(cudnn, "backend_version", lambda: 92900)
    monkeypatch.setattr(cudnn, "backend_version_string", lambda: "9.29.0")
    result = guard.backend_engine_guard(None, _facts(**{**_NONPOSITIVE, "device_cc": cc, "scale": scale, **over}))
    assert set(result) == engines and all("attn_scale <= 0" in reason for reason in result.values())


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "over",
    [
        dict(scale=0.1),
        dict(scale=None),  # a tensor attn_scale: its value is unknown while planning
        dict(device_cc=(8, 0), causal=True),
        dict(device_cc=(8, 0), thd=True),
        dict(device_cc=(9, 0), s_kv=256),
        dict(device_cc=(9, 0), s_kv=128, s_q=300),
        dict(device_cc=(12, 0), causal=True),
        dict(device_cc=(12, 1), thd=True),
        dict(is_backward=False),
        dict(is_fp8=True),
        dict(is_mxfp8=True),
        dict(dtype=cudnn.data_type.FLOAT),
    ],
)
def test_nonpositive_scale_guard_preserves_other_domains(monkeypatch, over):
    monkeypatch.setattr(cudnn, "backend_version", lambda: 92900)
    assert guard.backend_engine_guard(None, _facts(**{**_NONPOSITIVE, "device_cc": (10, 0), **over})) == {}


@pytest.mark.cpu_only_test
def test_nonpositive_scale_guard_version_bound(monkeypatch):
    facts = _facts(**{**_NONPOSITIVE, "device_cc": (10, 0)})
    monkeypatch.setattr(cudnn, "backend_version", lambda: 93100)
    monkeypatch.setattr(guard, "NONPOSITIVE_SCALE_NAN_FIXED_IN", 93100)
    assert guard.backend_engine_guard(None, facts) == {}
    monkeypatch.setattr(guard, "NONPOSITIVE_SCALE_NAN_FIXED_IN", 93101)
    assert set(guard.backend_engine_guard(None, facts)) == {5, 7}


def _guarded_part():
    import torch

    cc = tuple(torch.cuda.get_device_capability()) if torch.cuda.is_available() else None
    if cc not in guard.NONPOSITIVE_SCALE_NAN_TAIL_ENGINES:
        pytest.skip("the non-positive attn_scale backward guard covers cc 8.x, 9.0, 10.x and 12.x devices")
    return cc


def _nonpositive_scale_case(scale, causal):
    """Dense bf16 backward whose last key tile is partial; gradients against the fp64 reference."""
    import torch

    import test_sdpa_bwd_dsl_sm107 as helper

    b, h, s, d, dt = 2, 4, 300, 64, torch.bfloat16
    gen = torch.Generator(device="cpu").manual_seed(21)
    q, k, v, do = (torch.randn(b, s, h, d, generator=gen).to(device="cuda", dtype=dt).permute(0, 2, 1, 3) for _ in range(4))
    o64, lse, _, *want = helper._reference64(q, k, v, do, helper._causal_keep(s, s) if causal else None, 1, scale=scale)
    tensors = dict(q=q, k=k, v=v, do=do, o=helper._bshd_empty(b, s, h, d, dt).copy_(o64), stats=lse.float().unsqueeze(-1).contiguous())
    tensors.update({name: helper._bshd_empty(b, s, h, d, dt, fill=float("nan")) for name in ("dq", "dk", "dv")})
    graph, refs, outputs = helper._half_bwd_graph(b=b, hq=h, sq=s, skv=s, d=d, dt=dt, scale=scale, use_causal_mask=causal)
    graph.validate()
    graph.build_operation_graph()
    refs.update(zip(("dq", "dk", "dv"), outputs))
    return graph, {refs[name]: value for name, value in tensors.items()}, tensors, want, helper


def _run_backend_plan(graph, pack, tensors, index):
    import torch

    for name in ("dq", "dk", "dv"):
        tensors[name].fill_(float("nan"))
    graph.select_plan(index)
    graph.check_support()
    graph.build_plans()
    graph.execute(pack, torch.empty(max(graph.get_workspace_size(), 1), device="cuda", dtype=torch.uint8))
    torch.cuda.synchronize()


def _gradients_wrong(tensors, want):
    import torch

    for name, ref in zip(("dq", "dk", "dv"), want):
        got = tensors[name].double()
        if not bool(torch.isfinite(got).all()) or float((got - ref).abs().max()) > 0.08 * max(float(ref.abs().max()), 1e-30):
            return True
    return False


@pytest.mark.parametrize("scale", [0.0, -0.1], ids=["zero", "negative"])
@pytest.mark.parametrize("causal", [False, True], ids=["unmasked", "causal"])
def test_nonpositive_scale_backend_plans_are_right_or_withheld(monkeypatch, scale, causal):
    """Default rank: every backend plan offered for the graph returns the reference gradients; a part whose every plan is
    withheld declines the graph by type."""
    from cudnn.engines.engine_ids import is_python_engine

    _guarded_part()
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    graph, pack, tensors, want, _ = _nonpositive_scale_case(scale, causal)
    try:
        graph.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    except cudnn.cudnnGraphNotSupportedError as error:
        assert "attn_scale <= 0" in str(error)
        return
    excluded = guard.backend_engine_guard(graph, graph._facts_for(graph_analyzer.analyze))
    backend = [i for i, plan in enumerate(graph.plans) if not is_python_engine(plan.engine_id)]
    assert not {int(graph.plans[i].engine_id) for i in backend} & set(excluded)
    executed = False
    for index in backend:
        try:
            _run_backend_plan(graph, pack, tensors, index)
        except RuntimeError as error:
            message = str(error)
            if "SDPA requires a finite, positive attention scale" in message and "CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND" in message:
                continue
            raise
        executed = True
        assert not _gradients_wrong(tensors, want), graph.get_plan_name_at_index(index)
    if not executed:
        pytest.skip(f"cuDNN {cudnn.backend_version()} offers no executable backend plans for this graph")


def test_nonpositive_scale_guard_is_current(monkeypatch):
    """Detector for NONPOSITIVE_SCALE_NAN_FIXED_IN: with the guard lifted, the guarded engines' plans run the unmasked
    partial-tile graph at attn_scale 0 and -0.1. While no fix version is recorded they must still be wrong (right
    gradients fail with the version to record); at or above a recorded version they must be right."""
    cc = _guarded_part()
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    recorded = guard.NONPOSITIVE_SCALE_NAN_FIXED_IN
    monkeypatch.setattr(guard, "NONPOSITIVE_SCALE_NAN_FIXED_IN", 0)  # lift the guard
    engines = set(guard.NONPOSITIVE_SCALE_NAN_NATIVE_ENGINES.get(cc, ())) | set(guard.NONPOSITIVE_SCALE_NAN_TAIL_ENGINES[cc])
    outcomes = []
    for scale in (0.0, -0.1):
        graph, pack, tensors, want, _ = _nonpositive_scale_case(scale, False)
        graph.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
        seen = set()
        for index, plan in enumerate(graph.plans):
            engine = int(plan.engine_id)
            if engine in engines and engine not in seen:
                try:
                    _run_backend_plan(graph, pack, tensors, index)
                except RuntimeError as error:
                    message = str(error)
                    if "SDPA requires a finite, positive attention scale" in message and "CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND" in message:
                        continue
                    raise
                seen.add(engine)
                outcomes.append((scale, engine, _gradients_wrong(tensors, want)))
    if not outcomes:
        pytest.skip(f"cuDNN {cudnn.backend_version()} offers no executable guarded plans from engines {sorted(engines)} for this graph")
    wrong = [outcome for outcome in outcomes if outcome[2]]
    if recorded is None:
        assert len(wrong) == len(outcomes), (
            f"cuDNN {cudnn.backend_version()} (scale, engine, wrong) {outcomes}: some guarded plans return the right gradients; narrow "
            f"the guard to the wrong ones or record NONPOSITIVE_SCALE_NAN_FIXED_IN = {cudnn.backend_version()} in sdpa/bwd/backend_guard.py"
        )
    elif cudnn.backend_version() >= recorded:
        assert not wrong, f"cuDNN {cudnn.backend_version()} (scale, engine, wrong) {outcomes} at or above the recorded fix {recorded}"


@pytest.fixture
def nonpositive_scale_plan_samples(monkeypatch):
    from types import SimpleNamespace

    cc = (10, 7)
    monkeypatch.setattr(sys.modules[__name__], "_guarded_part", lambda: cc)
    monkeypatch.setattr(guard, "NONPOSITIVE_SCALE_NAN_FIXED_IN", None)
    monkeypatch.setattr(guard, "NONPOSITIVE_SCALE_NAN_NATIVE_ENGINES", {cc: (1,)})
    monkeypatch.setattr(guard, "NONPOSITIVE_SCALE_NAN_TAIL_ENGINES", {cc: (1,)})
    monkeypatch.setattr(guard, "backend_engine_guard", lambda *args: {})
    graph = SimpleNamespace(
        plans=[SimpleNamespace(engine_id=1) for _ in range(3)],
        create_execution_plans=lambda *args: None,
        _facts_for=lambda *args: None,
        get_plan_name_at_index=lambda index: f"engine-1-config-{index}",
    )
    monkeypatch.setattr(sys.modules[__name__], "_nonpositive_scale_case", lambda *args: (graph, {}, {}, (), None))
    return graph


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("numerically_wrong", [True, False], ids=["still-wrong", "numerically-fixed"])
def test_nonpositive_scale_detector_samples_after_refused_config(monkeypatch, nonpositive_scale_plan_samples, numerically_wrong):
    calls, checked = [], []

    def execute(*args):
        index = args[-1]
        calls.append(index)
        if index == 0:
            raise RuntimeError("SDPA requires a finite, positive attention scale; CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND")

    def wrong(*args):
        checked.append(True)
        return numerically_wrong

    monkeypatch.setattr(sys.modules[__name__], "_run_backend_plan", execute)
    monkeypatch.setattr(sys.modules[__name__], "_gradients_wrong", wrong)
    try:
        if numerically_wrong:
            test_nonpositive_scale_guard_is_current(monkeypatch)
        else:
            with pytest.raises(AssertionError, match="some guarded plans return the right gradients"):
                test_nonpositive_scale_guard_is_current(monkeypatch)
    except pytest.skip.Exception as error:
        pytest.fail(f"the second configuration must run: {error}")
    assert calls == [0, 1, 0, 1]
    assert len(checked) == 2


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("executable", [False, True], ids=["all-refused", "refused-and-executable"])
def test_nonpositive_scale_ranked_plans_require_executable_comparison(monkeypatch, nonpositive_scale_plan_samples, executable):
    calls, checked = [], []

    def execute(*args):
        index = args[-1]
        calls.append(index)
        if index == 0 or not executable:
            raise RuntimeError("SDPA requires a finite, positive attention scale; CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND")

    def wrong(*args):
        checked.append(True)
        return False

    monkeypatch.setattr(sys.modules[__name__], "_run_backend_plan", execute)
    monkeypatch.setattr(sys.modules[__name__], "_gradients_wrong", wrong)
    if executable:
        test_nonpositive_scale_backend_plans_are_right_or_withheld(monkeypatch, 0.0, False)
    else:
        with pytest.raises(pytest.skip.Exception, match="no executable backend plans"):
            test_nonpositive_scale_backend_plans_are_right_or_withheld(monkeypatch, 0.0, False)
    assert calls == [0, 1, 2]
    assert len(checked) == (2 if executable else 0)


# Backend engine 6 on cc 9.0 returns a wrong dQ for a deterministic dense backward at head pairs inside
# 128 < D_QK <= 192, 64 < D_V <= 128 other than (192, 128), unless the mask is causal on the top-left diagonal.

_DET_DENSE = dict(thd=False, deterministic=True, d_qk=192, d_v=96, s_q=300, s_kv=300, device_cc=(9, 0))


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "over",
    [
        dict(),
        dict(d_qk=136, d_v=72),
        dict(d_qk=160, d_v=128),
        dict(d_qk=184, d_v=128),
        dict(d_qk=192, d_v=120),
        dict(dtype=cudnn.data_type.HALF),
        dict(causal=True, bottom_right=True, s_q=200),
        dict(right_band_widening=True),
        dict(window_left=64),  # a left window without a causal bound
        dict(h_q=8, h_kv=2),
        dict(padded=True),
    ],
)
def test_deterministic_dense_dq_guard_arms(monkeypatch, over):
    monkeypatch.setattr(cudnn, "backend_version", lambda: 92900)
    result = guard.backend_engine_guard(None, _facts(**{**_DET_DENSE, **over}))
    assert set(result) == {6} and all("deterministic" in reason for reason in result.values())


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "over",
    [
        dict(deterministic=False),
        dict(thd=True),
        dict(causal=True),
        dict(causal=True, s_q=200),  # top-left diagonal, unequal lengths
        dict(causal=True, bottom_right=True),  # a square graph: the two alignments are one mask
        dict(causal=True, window_left=64),
        dict(d_qk=192, d_v=128),
        dict(d_qk=128, d_v=96),
        dict(d_qk=200, d_v=96),
        dict(d_qk=192, d_v=64),
        dict(d_qk=192, d_v=136),
        dict(device_cc=(8, 0)),
        dict(device_cc=(10, 0)),
        dict(device_cc=(12, 0)),
        dict(is_backward=False),
        dict(is_fp8=True),
        dict(is_mxfp8=True),
        dict(dtype=cudnn.data_type.FLOAT),
    ],
)
def test_deterministic_dense_dq_guard_preserves_other_domains(monkeypatch, over):
    monkeypatch.setattr(cudnn, "backend_version", lambda: 92900)
    assert guard.backend_engine_guard(None, _facts(**{**_DET_DENSE, **over})) == {}


@pytest.mark.cpu_only_test
def test_deterministic_dense_dq_guard_version_bound(monkeypatch):
    facts = _facts(**_DET_DENSE)
    monkeypatch.setattr(cudnn, "backend_version", lambda: 93100)
    monkeypatch.setattr(guard, "DETERMINISTIC_DENSE_DQ_FIXED_IN", 93100)
    assert guard.backend_engine_guard(None, facts) == {}
    monkeypatch.setattr(guard, "DETERMINISTIC_DENSE_DQ_FIXED_IN", 93101)
    assert set(guard.backend_engine_guard(None, facts)) == {6}


def _deterministic_dense_part():
    import torch

    cc = tuple(torch.cuda.get_device_capability()) if torch.cuda.is_available() else None
    if cc not in guard.DETERMINISTIC_DENSE_DQ_ENGINES:
        pytest.skip("the deterministic dense backward guard covers cc 9.0 devices")
    return cc


def _deterministic_dense_case(dq, dv, *, causal=False, hkv=4):
    """Deterministic dense bf16 backward at a head pair of the guarded domain; gradients against the fp64 reference."""
    import torch

    import test_sdpa_bwd_dsl_sm107 as helper

    b, h, s, dt = 2, 4, 300, torch.bfloat16
    gen = torch.Generator(device="cpu").manual_seed(23)

    def operand(heads, d):
        return torch.randn(b, s, heads, d, generator=gen).to(device="cuda", dtype=dt).permute(0, 2, 1, 3)

    q, k, v, do = operand(h, dq), operand(hkv, dq), operand(hkv, dv), operand(h, dv)
    o64, lse, _, *want = helper._reference64(q, k, v, do, helper._causal_keep(s, s) if causal else None, h // hkv)
    tensors = dict(q=q, k=k, v=v, do=do, o=helper._bshd_empty(b, s, h, dv, dt).copy_(o64), stats=lse.float().unsqueeze(-1).contiguous())
    for name, heads, d in (("dq", h, dq), ("dk", hkv, dq), ("dv", hkv, dv)):
        tensors[name] = helper._bshd_empty(b, s, heads, d, dt, fill=float("nan"))
    graph, refs, outputs = helper._half_bwd_graph(
        b=b, hq=h, hkv=hkv, sq=s, skv=s, d=dq, d_v=dv, dt=dt, use_causal_mask=causal, use_deterministic_algorithm=True
    )
    graph.validate()
    graph.build_operation_graph()
    refs.update(zip(("dq", "dk", "dv"), outputs))
    return graph, {refs[name]: value for name, value in tensors.items()}, tensors, want


@pytest.mark.parametrize("dims", [(192, 96), (160, 128), (136, 72)], ids=lambda dims: f"d{dims[0]}x{dims[1]}")
@pytest.mark.parametrize("causal,hkv", [(False, 4), (False, 1), (True, 4)], ids=["unmasked", "unmasked-mqa", "causal"])
def test_deterministic_dense_backend_plans_are_right_or_withheld(monkeypatch, dims, causal, hkv):
    """Default rank: every backend plan offered for the graph returns the reference gradients, and so does the plan the
    graph selects."""
    from cudnn.engines.engine_ids import is_python_engine

    _deterministic_dense_part()
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    graph, pack, tensors, want = _deterministic_dense_case(*dims, causal=causal, hkv=hkv)
    graph.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    excluded = guard.backend_engine_guard(graph, graph._facts_for(graph_analyzer.analyze))
    assert set(excluded) == (set() if causal else {6})
    backend = [i for i, plan in enumerate(graph.plans) if not is_python_engine(plan.engine_id)]
    assert not {int(graph.plans[i].engine_id) for i in backend} & set(excluded)
    for index in [0] + backend:
        _run_backend_plan(graph, pack, tensors, index)
        assert not _gradients_wrong(tensors, want), graph.get_plan_name_at_index(index)


def test_deterministic_dense_dq_guard_is_current(monkeypatch):
    """Detector for DETERMINISTIC_DENSE_DQ_FIXED_IN: with the guard lifted, the guarded engine's plan runs the unmasked
    deterministic graph at two head pairs of the domain. While no fix version is recorded it must still be wrong (right
    gradients fail with the version to record); at or above a recorded version it must be right."""
    cc = _deterministic_dense_part()
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    recorded = guard.DETERMINISTIC_DENSE_DQ_FIXED_IN
    monkeypatch.setattr(guard, "DETERMINISTIC_DENSE_DQ_FIXED_IN", 0)  # lift the guard
    engines = set(guard.DETERMINISTIC_DENSE_DQ_ENGINES[cc])
    outcomes = []
    for dims in ((192, 96), (160, 128)):
        graph, pack, tensors, want = _deterministic_dense_case(*dims)
        graph.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
        seen = set()
        for index, plan in enumerate(graph.plans):
            engine = int(plan.engine_id)
            if engine in engines and engine not in seen:
                seen.add(engine)
                _run_backend_plan(graph, pack, tensors, index)
                outcomes.append((dims, engine, _gradients_wrong(tensors, want)))
    if not outcomes:
        pytest.skip(f"cuDNN {cudnn.backend_version()} offers none of engines {sorted(engines)} for this graph")
    wrong = [outcome for outcome in outcomes if outcome[2]]
    if recorded is None:
        assert len(wrong) == len(outcomes), (
            f"cuDNN {cudnn.backend_version()} (head pair, engine, wrong) {outcomes}: some guarded plans return the right gradients; narrow "
            f"the guard to the wrong ones or record DETERMINISTIC_DENSE_DQ_FIXED_IN = {cudnn.backend_version()} in sdpa/bwd/backend_guard.py"
        )
    elif cudnn.backend_version() >= recorded:
        assert not wrong, f"cuDNN {cudnn.backend_version()} (head pair, engine, wrong) {outcomes} at or above the recorded fix {recorded}"


# ------------------------------------------------------------------------------- SM120 MXFP8 backward NVRTC guard
# Backend engine 7 on cc 12.0 is proposed for MXFP8 backward with d_qk <= 128 and d_v <= 128, then fails NVRTC
# compilation during cudnnFinalize (CUDNN_STATUS_INTERNAL_ERROR_COMPILATION_FAILED).

_SM120_MXFP8 = dict(thd=False, is_mxfp8=True, is_fp8=False, d_qk=128, d_v=128, device_cc=(12, 0), dtype=cudnn.data_type.FP8_E4M3)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "over",
    [
        dict(),
        dict(d_qk=32, d_v=32),
        dict(d_qk=64, d_v=64),
        dict(d_qk=80, d_v=80),
        dict(d_qk=128, d_v=64),
        dict(d_qk=64, d_v=128),
        dict(causal=True),
        dict(causal=True, bottom_right=True),
        dict(thd=True),
        dict(dtype=cudnn.data_type.FP8_E5M2),
        dict(deterministic=True),
    ],
)
def test_sm120_mxfp8_nvrtc_guard_arms(monkeypatch, over):
    monkeypatch.setattr(cudnn, "backend_version", lambda: 92600)
    result = guard.backend_engine_guard(None, _facts(**{**_SM120_MXFP8, **over}))
    assert set(result) == {7} and "fails NVRTC compilation" in result[7]


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "over",
    [
        dict(is_mxfp8=False),
        dict(is_mxfp8=False, is_fp8=True),
        dict(d_qk=136),
        dict(d_v=136),
        dict(d_qk=192, d_v=128),
        dict(d_qk=192, d_v=192),
        dict(d_qk=256, d_v=256),
        dict(device_cc=(8, 0)),
        dict(device_cc=(9, 0)),
        dict(device_cc=(10, 0)),
        dict(device_cc=(10, 7)),
        dict(device_cc=(12, 1)),
        dict(is_backward=False),
        dict(invalid="bad graph"),
    ],
)
def test_sm120_mxfp8_nvrtc_guard_preserves_other_domains(monkeypatch, over):
    monkeypatch.setattr(cudnn, "backend_version", lambda: 92600)
    assert guard.backend_engine_guard(None, _facts(**{**_SM120_MXFP8, **over})) == {}


@pytest.mark.cpu_only_test
def test_sm120_mxfp8_nvrtc_guard_version_bound(monkeypatch):
    facts = _facts(**_SM120_MXFP8)
    monkeypatch.setattr(cudnn, "backend_version", lambda: 93100)
    monkeypatch.setattr(guard, "SM120_MXFP8_BWD_NVRTC_FIXED_IN", 93100)
    assert guard.backend_engine_guard(None, facts) == {}
    monkeypatch.setattr(guard, "SM120_MXFP8_BWD_NVRTC_FIXED_IN", 93101)
    assert set(guard.backend_engine_guard(None, facts)) == {7}


def _sm120_mxfp8_part():
    import torch

    cc = tuple(torch.cuda.get_device_capability()) if torch.cuda.is_available() else None
    if cc not in guard.SM120_MXFP8_BWD_NVRTC_ENGINES:
        pytest.skip("the SM120 MXFP8 backward NVRTC guard covers cc 12.0 devices")
    return cc


def _sm120_mxfp8_graph(d, *, stride_fn=None):
    import torch
    import test_sdpa_bwd_mxfp8_sm100 as mx

    kwargs = dict(d=d, dv=d, out_dt=torch.bfloat16, fp8=cudnn.data_type.FP8_E4M3, scale=d**-0.5)
    if stride_fn is not None:
        kwargs["stride_fn"] = stride_fn
    graph, _, _ = mx._build_graph(2, 4, 2, 256, 256, **kwargs)
    return graph


@pytest.mark.parametrize("d", [64, 128])
def test_sm120_mxfp8_default_has_no_eng7_and_builds_frost(monkeypatch, d):
    _sm120_mxfp8_part()
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    graph = _sm120_mxfp8_graph(d)
    graph.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    assert all(plan.engine_id != 7 for plan in graph.plans)
    assert graph.backend_plan_entries() == []
    graph.check_support()
    graph.build_plans()
    assert graph.selected_engine is not None and graph.selected_engine.name == "sdpa_bwd_sm120_mxfp8"


@pytest.mark.parametrize("d", [64, 128])
def test_sm120_mxfp8_without_frost_declines_cleanly(monkeypatch, d):
    _sm120_mxfp8_part()
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    # Deselect FROST on a BSHD graph: engine 7 must be withheld and build_plans must decline without NVRTC failure.
    graph = _sm120_mxfp8_graph(d)
    graph.deselect_engines(["sdpa_bwd_sm120_mxfp8"])
    graph.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    assert all(plan.engine_id != 7 for plan in graph.plans)
    assert graph.backend_plan_entries() == []
    with pytest.raises(cudnn.cudnnGraphNotSupportedError) as exc_info:
        graph.build_plans()
    assert "COMPILATION_FAILED" not in str(exc_info.value)

    # On a BHSD graph that FROST declines, planning itself declines. The guard's message appears only where the backend
    # proposes engine 7; later backends decline MXFP8 backward on cc 12.0 themselves.
    bhsd_strides = lambda sh: [sh[1] * sh[2] * sh[3], sh[2] * sh[3], sh[3], 1]
    with monkeypatch.context() as lifted:
        lifted.setattr(guard, "SM120_MXFP8_BWD_NVRTC_FIXED_IN", 0)
        probe = _sm120_mxfp8_graph(d, stride_fn=bhsd_strides)
        try:
            probe.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
            backend_offers_eng7 = any(int(plan.engine_id) == 7 for plan in probe.plans)
        except cudnn.cudnnGraphNotSupportedError:
            backend_offers_eng7 = False
    bhsd_graph = _sm120_mxfp8_graph(d, stride_fn=bhsd_strides)
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="fails NVRTC compilation" if backend_offers_eng7 else None) as bhsd_exc:
        bhsd_graph.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    assert "COMPILATION_FAILED" not in str(bhsd_exc.value)


@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("knobs", [{}, {cudnn.knob_type.STREAM_K: 1}])
def test_sm120_mxfp8_explicit_eng7_declines_before_lowering(monkeypatch, d, knobs):
    _sm120_mxfp8_part()
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    graph = _sm120_mxfp8_graph(d)
    monkeypatch.setattr(graph, "_lower_backend_graph", lambda: pytest.fail("an excluded engine must not be lowered"))
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="fails NVRTC compilation"):
        graph.create_execution_plan(7, knobs)


def test_sm120_mxfp8_nvrtc_guard_is_current(monkeypatch):
    """Detector for SM120_MXFP8_BWD_NVRTC_FIXED_IN: with the guard lifted, build engine 7 on D64 and D128. While no fix
    version is recorded it must still fail NVRTC compilation (a clean build fails with the version to record); at or
    above a recorded version it must build cleanly."""
    cc = _sm120_mxfp8_part()
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    recorded = guard.SM120_MXFP8_BWD_NVRTC_FIXED_IN
    monkeypatch.setattr(guard, "SM120_MXFP8_BWD_NVRTC_FIXED_IN", 0)  # lift the guard
    engines = set(guard.SM120_MXFP8_BWD_NVRTC_ENGINES[cc])
    outcomes = []
    for d in (64, 128):
        graph = _sm120_mxfp8_graph(d)
        graph.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
        seen = set()
        for index, plan in enumerate(graph.plans):
            engine = int(plan.engine_id)
            if engine in engines and engine not in seen:
                seen.add(engine)
                graph.select_plan(index)
                graph.check_support()
                try:
                    graph.build_plans()
                except cudnn.cudnnGraphNotSupportedError as error:
                    if "CUDNN_STATUS_INTERNAL_ERROR_COMPILATION_FAILED" not in str(error):
                        raise
                    outcomes.append((d, engine, True))
                else:
                    outcomes.append((d, engine, False))
    if not outcomes:
        pytest.skip(f"cuDNN {cudnn.backend_version()} offers none of engines {sorted(engines)} for this graph")
    failed = [outcome for outcome in outcomes if outcome[2]]
    if recorded is None:
        assert len(failed) == len(outcomes), (
            f"cuDNN {cudnn.backend_version()} (d, engine, nvrtc_failed) {outcomes}: some guarded plans build cleanly; narrow "
            f"the guard or record SM120_MXFP8_BWD_NVRTC_FIXED_IN = {cudnn.backend_version()} in sdpa/bwd/backend_guard.py"
        )
    elif cudnn.backend_version() >= recorded:
        assert not failed, f"cuDNN {cudnn.backend_version()} (d, engine, nvrtc_failed) {outcomes} at or above the recorded fix {recorded}"
