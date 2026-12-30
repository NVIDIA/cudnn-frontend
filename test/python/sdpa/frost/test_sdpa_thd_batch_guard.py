# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ragged SDPA with more than 4096 sequences: the native SM100 engines refuse it at execute (sdpa/{fwd,bwd}/backend_guard.py)."""

import math
import re

import cudnn

import pytest
from cudnn.sdpa import graph_analyzer
from cudnn.sdpa.bwd import backend_guard as bwd
from cudnn.sdpa.fwd import backend_guard as fwd
from cudnn.sdpa.graph_analyzer import SdpaGraphFacts

pytestmark = pytest.mark.L0

PASSES = {"forward": (fwd, 10), "composite": (fwd, 3), "backward": (bwd, 5)}
H, D = 2, 64


def _facts(way, **over):
    base = dict(is_backward=way == "backward", device_cc=(10, 0), thd=True, b=4097, h_q=H, h_kv=H, s_q=136, s_kv=136, d_qk=D, d_v=D)
    return SdpaGraphFacts(**{**base, "dtype": cudnn.data_type.BFLOAT16, **over})


@pytest.fixture
def limited_backend(monkeypatch):
    monkeypatch.setattr(cudnn, "backend_version", lambda: 92900)
    for module in (fwd, bwd):
        monkeypatch.setattr(module, "THD_REMAP_BATCH_FIXED_IN", None)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("way", PASSES)
@pytest.mark.parametrize("cc", [(10, 0), (10, 3)])
@pytest.mark.parametrize("b,limited", [(4096, False), (4097, True), (65536, True)])
def test_guard_arms_past_the_limit(limited_backend, way, cc, b, limited):
    module, engine = PASSES[way]
    excluded = module.backend_engine_guard(None, _facts(way, device_cc=cc, b=b))
    assert (engine in excluded) if limited else not excluded
    assert not limited or f"this one has {b}" in excluded[engine]


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("way", PASSES)
@pytest.mark.parametrize(
    "over",
    [
        dict(thd=False),
        dict(device_cc=(9, 0)),
        dict(device_cc=(8, 0)),
        dict(is_fp8=True),
        dict(is_mxfp8=True),
        dict(shape_overrides=True),
        dict(invalid="bad graph"),
    ],
)
def test_guard_leaves_other_graphs_alone(limited_backend, way, over):
    assert not PASSES[way][0].backend_engine_guard(None, _facts(way, **over))


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("s_q,h_q,limited", [(1, H, False), (2, H, True), (1, 4 * H, True)])
def test_forward_with_one_query_token_is_limited_for_grouped_heads_only(limited_backend, s_q, h_q, limited):
    assert (10 in fwd.backend_engine_guard(None, _facts("forward", s_q=s_q, h_q=h_q))) is limited


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("way", PASSES)
@pytest.mark.parametrize(
    "version,fixed_in,limited", [(92401, None, False), (92500, None, True), (93200, None, True), (93100, 93200, True), (93200, 93200, False)]
)
def test_guard_version_bounds(monkeypatch, way, version, fixed_in, limited):
    module, engine = PASSES[way]
    monkeypatch.setattr(cudnn, "backend_version", lambda: version)
    monkeypatch.setattr(module, "THD_REMAP_BATCH_FIXED_IN", fixed_in)
    assert (engine in module.backend_engine_guard(None, _facts(way))) is limited


def _case(way, b, s, handle, totals=True, device="cuda"):
    """A packed BF16 graph without a mask, its operands, and fp32 references for the outputs."""
    import torch

    gen = torch.Generator(device=device).manual_seed(0)
    total, backward = b * s, way == "backward"
    q, k, v, dO = (torch.randn(total, H, D, device=device, dtype=torch.bfloat16, generator=gen) for _ in range(4))
    leaves = [t.float().requires_grad_(backward) for t in (q, k, v)]
    rq, rk, rv = (t.view(b, s, H, D).transpose(1, 2) for t in leaves)
    score = rq @ rk.transpose(2, 3) / math.sqrt(D)
    o_ref = (score.softmax(-1) @ rv).transpose(1, 2).reshape(total, H, D)
    stats = score.logsumexp(-1, True).transpose(1, 2).reshape(total, H, 1).detach().contiguous()
    if backward:
        o_ref.backward(dO.float())
    want = [t.grad for t in leaves] if backward else [o_ref.detach(), stats]

    dt = cudnn.data_type
    g = cudnn.pygraph(io_data_type=dt.BFLOAT16, intermediate_data_type=dt.FLOAT, compute_data_type=dt.FLOAT, handle=handle)
    starts, pack = torch.arange(b + 1, device=device, dtype=torch.int64) * s, {}

    def bind(value, **kw):
        t = g.tensor(**kw)
        pack[t] = value
        return t

    offset = bind(starts * H * D, dim=[b + 1], stride=[1], data_type=dt.INT64)
    stats_offset = bind(starts * H, dim=[b + 1], stride=[1], data_type=dt.INT64)
    lengths = [bind(torch.full((b,), s, device=device, dtype=torch.int32), dim=[b], stride=[1], data_type=dt.INT32) for _ in range(2)]
    layout = dict(dim=[b, H, s, D], stride=[s * H * D, D, H * D, 1])
    stats_layout = dict(dim=[b, H, s, 1], stride=[s * H, 1, H, 1])

    def operand(value):
        t = bind(value, data_type=dt.BFLOAT16, **layout)
        t.set_ragged_offset(offset)
        return t

    common = dict(name="sdpa", q=operand(q), k=operand(k), v=operand(v), attn_scale=1 / math.sqrt(D), use_padding_mask=True)
    common.update(seq_len_q=lengths[0], seq_len_kv=lengths[1])
    if totals:
        common.update(max_total_seq_len_q=total, max_total_seq_len_kv=total)
    if backward:
        stats_in = bind(stats, data_type=dt.FLOAT, **stats_layout)
        stats_in.set_ragged_offset(stats_offset)
        outputs = g.sdpa_backward(o=operand(o_ref.detach().to(torch.bfloat16)), dO=operand(dO), stats=stats_in, **common)[:3]
    else:
        impl = cudnn.attention_implementation
        outputs = g.sdpa(generate_stats=True, implementation=impl.COMPOSITE if way == "composite" else impl.AUTO, **common)[:2]
    for i, t in enumerate(outputs):
        is_stats = not backward and i == 1
        shape = stats_layout if is_stats else layout
        t.set_output(True).set_dim(shape["dim"]).set_stride(shape["stride"]).set_data_type(dt.FLOAT if is_stats else dt.BFLOAT16)
        t.set_ragged_offset(stats_offset if is_stats else offset)
    return g, pack, outputs, want


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("way", PASSES)
@pytest.mark.parametrize("b,limited", [(4096, False), (4097, True)])
def test_explicit_replay_is_refused_before_lowering(limited_backend, monkeypatch, way, b, limited):
    class Lowered(Exception):
        pass

    def lower():
        raise Lowered

    monkeypatch.setattr(graph_analyzer, "_device_cc", lambda: (10, 0))
    g = _case(way, b, 4, None, device="cpu")[0]
    g.validate()
    g.build_operation_graph()
    monkeypatch.setattr(g, "_lower_backend_graph", lower)
    with pytest.raises(cudnn.cudnnGraphNotSupportedError if limited else Lowered, match="at most 4096 sequences" if limited else None):
        g.create_execution_plan(PASSES[way][1], {})


def _errors(g, pack, outputs, want, index=None):
    import torch

    got = [torch.full(w.shape, float("nan"), device="cuda", dtype=torch.float32 if w.shape[-1] == 1 else torch.bfloat16) for w in want]
    size = g.get_workspace_size() if index is None else g.get_workspace_size_plan_at_index(index)
    workspace, bound = torch.empty(max(1, size), device="cuda", dtype=torch.uint8), {**pack, **dict(zip(outputs, got))}
    torch.cuda.synchronize()  # the handle's stream does not wait for the fills above
    g.execute(bound, workspace) if index is None else g.execute_plan_at_index(bound, workspace, index)
    torch.cuda.synchronize()
    return [((a.float() - w).abs().max() / w.abs().max()).nan_to_num(float("inf")).item() for a, w in zip(got, want)]


def _limited_by_the_record(module):
    fixed_in = module.THD_REMAP_BATCH_FIXED_IN
    return cudnn.backend_version() >= module.THD_REMAP_BATCH_SINCE and (fixed_in is None or cudnn.backend_version() < fixed_in)


def _requires_measured_device():
    import torch

    if torch.cuda.get_device_capability() not in fwd.THD_REMAP_BATCH_ENGINES:
        pytest.skip("the limit is known on cc 10.0 and 10.3")


@pytest.mark.parametrize("way", PASSES)
def test_default_plan_runs_past_the_limit(cudnn_handle, monkeypatch, way):
    _requires_measured_device()
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    g, pack, outputs, want = _case(way, 4097, 136, cudnn_handle)
    g.build([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    errors = _errors(g, pack, outputs, want)
    assert max(errors) < 0.03, (g.get_plan_name(), errors)


def test_backward_without_totals_is_refused_with_the_limit(cudnn_handle, monkeypatch):
    """No FROST row takes this graph, so nothing is left; the planning error says why."""
    _requires_measured_device()
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    if not _limited_by_the_record(bwd):
        pytest.skip("this cuDNN serves the graph")
    g = _case("backward", 4097, 4, cudnn_handle, totals=False)[0]
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="at most 4096 sequences"):
        g.build([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])


@pytest.mark.parametrize("way", PASSES)
def test_limit_is_current(cudnn_handle, monkeypatch, way):
    """The version bounds of the guard agree with what the engine does, on every cuDNN that offers it."""
    _requires_measured_device()
    module, engine = PASSES[way]
    recorded = _limited_by_the_record(module)
    # The fix landed inside 9.30.0, whose builds all report 93000; the bound is the next version, and a 9.30.0 build may
    # measure either way.
    straddles = module.THD_REMAP_BATCH_FIXED_IN == cudnn.backend_version() + 1
    monkeypatch.setattr(module, "THD_REMAP_BATCH_FIXED_IN", 0)  # lifts the guard
    g, pack, outputs, want = _case(way, 4097, 4, cudnn_handle)
    g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    native = [i for i, p in enumerate(g.plans) if int(p.engine_id) == engine]
    if not native:
        pytest.skip(f"cuDNN {cudnn.backend_version()} does not offer engine {engine} for this graph")
    for index in native:
        g.build_plan_at_index(index)
        try:
            errors = _errors(g, pack, outputs, want, index)
        except RuntimeError as e:
            assert "REMAP_MAX_BATCH" in str(e)
            limited = True
        else:
            assert max(errors) < 0.03, errors
            limited = False
        assert (
            straddles or limited == recorded
        ), f"engine {engine} on cuDNN {cudnn.backend_version()}: limited is {limited}, THD_REMAP_BATCH_SINCE / _FIXED_IN say {recorded}"


# More than 65535 sequences: engine 8 (composite: 1) and engine 12 fail at launch on every device, dense or packed.
_LAUNCH = fwd.LARGE_BATCH_LAUNCH_ENGINES


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("cc", [(8, 0), (8, 9), (9, 0), (10, 0), (12, 0)])
@pytest.mark.parametrize("thd", [True, False])
@pytest.mark.parametrize("b,limited", [(65535, False), (65536, True)])
def test_large_batch_guard_arms_past_the_grid_limit(monkeypatch, cc, thd, b, limited):
    monkeypatch.setattr(cudnn, "backend_version", lambda: 93000)
    excluded = fwd.backend_engine_guard(None, _facts("forward", device_cc=cc, thd=thd, b=b))
    assert (set(_LAUNCH) <= set(excluded)) if limited else not set(_LAUNCH) & set(excluded)
    assert not limited or "more than 65535 sequences" in excluded[8]
    assert not set(_LAUNCH) & set(bwd.backend_engine_guard(None, _facts("backward", device_cc=cc, thd=thd, b=b)))


@pytest.mark.cpu_only_test
def test_large_batch_recorded_fix_lifts_the_guard(monkeypatch):
    monkeypatch.setattr(fwd, "LARGE_BATCH_LAUNCH_FIXED_IN", 93100)
    monkeypatch.setattr(cudnn, "backend_version", lambda: 93000)
    assert 8 in fwd.backend_engine_guard(None, _facts("forward", device_cc=(8, 0), b=65536))
    monkeypatch.setattr(cudnn, "backend_version", lambda: 93100)
    assert 8 not in fwd.backend_engine_guard(None, _facts("forward", device_cc=(8, 0), b=65536))


@pytest.mark.parametrize("way", ["forward", "composite"])
def test_large_batch_default_runs_or_declines(cudnn_handle, monkeypatch, way):
    """Past 65535 sequences the default walk runs an engine that serves the graph, or the graph is declined by name."""
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    g, pack, outputs, want = _case(way, 65536, 4, cudnn_handle)
    try:
        g.build([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    except cudnn.cudnnGraphNotSupportedError as e:
        assert fwd.LARGE_BATCH_LAUNCH_FIXED_IN is None and "more than 65535 sequences" in str(e)
        return
    errors = _errors(g, pack, outputs, want)
    assert max(errors) < 0.03, (g.get_plan_name(), errors)


@pytest.mark.parametrize("way", ["forward", "composite"])
def test_large_batch_limit_is_current(cudnn_handle, monkeypatch, way):
    """With the guard lifted, engines 8 / 1 / 12 fail at launch past 65535 sequences until LARGE_BATCH_LAUNCH_FIXED_IN."""
    fixed_in = fwd.LARGE_BATCH_LAUNCH_FIXED_IN
    recorded = fixed_in is None or cudnn.backend_version() < fixed_in
    monkeypatch.setattr(fwd, "LARGE_BATCH_LAUNCH_FIXED_IN", 0)
    for module in (fwd, bwd):
        monkeypatch.setattr(module, "THD_REMAP_BATCH_FIXED_IN", 0)
    g, pack, outputs, want = _case(way, 65536, 4, cudnn_handle)
    g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    listed = [i for i, p in enumerate(g.plans) if int(p.engine_id) in _LAUNCH]
    if not listed:
        pytest.skip(f"cuDNN {cudnn.backend_version()} offers none of engines {_LAUNCH} for this graph")
    for index in listed:
        g.build_plan_at_index(index)
        try:
            errors = _errors(g, pack, outputs, want, index)
        except RuntimeError as e:
            # The recorded failure: the launch is refused (CUDA_ERROR_INVALID_VALUE for the grid), not a memory or other error.
            assert re.search(r"err 1 != CUDA_SUCCESS.*LaunchKernel", str(e)) and "EXECUTION_FAILED_CUDA_DRIVER" in str(e), e
            limited = True
        else:
            assert max(errors) < 0.03, errors
            limited = False
        assert (
            limited == recorded
        ), f"{g.get_plan_name_at_index(index)} on cuDNN {cudnn.backend_version()}: limited is {limited}, update LARGE_BATCH_LAUNCH_FIXED_IN"
