# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The backend plan guard for FP16 / BF16 forward graphs with an FP32 bias.

On cc 10.0 / 10.3 / 10.7 the backend's native engines (10 and 18) at their 64-wide KV tile (TILE_N=1) end such a launch
in a misaligned-address fault (``sdpa/fwd/backend_guard.py``). The guard withholds those configurations; the graph keeps
the backend's other plans. The host-only tests pin the guard's domain and the device test runs every plan the guarded
graph is offered. The detector that runs the withheld configurations in a child interpreter is off unless
``CUDNN_TEST_BACKEND_FAULT_DETECTOR=1``: on an affected backend its launch ends in a device fault.
"""

from dataclasses import replace
import os
import subprocess
import sys

import cudnn
import pytest

from cudnn.engines import manifest
from cudnn.engines.engine_ids import BACKEND_HEURISTIC_ENGINE_ID, is_python_engine
from cudnn.sdpa import graph_analyzer
from cudnn.sdpa.fwd import backend_guard as guard
from cudnn.sdpa.graph_analyzer import SdpaGraphFacts

pytestmark = pytest.mark.L0

_BAD = {cudnn.knob_type.TILE_N: 1, cudnn.knob_type.TILE_M: 3}
_GOOD = {cudnn.knob_type.TILE_N: 2, cudnn.knob_type.TILE_M: 3}
_B, _H, _S, _D = 2, 4, 256, 64
_ENGINES = guard.HALF_FP32_BIAS_TILE_N64_FAULT_ENGINES
_DETECTOR_OPT_IN = "CUDNN_TEST_BACKEND_FAULT_DETECTOR"
_SINCE = guard.HALF_FP32_BIAS_TILE_N64_FAULT_SINCE


def _facts(**changes):
    return replace(
        SdpaGraphFacts(
            b=_B,
            h_q=_H,
            h_kv=_H,
            s_q=_S,
            s_kv=_S,
            d_qk=_D,
            d_v=_D,
            dtype=cudnn.data_type.BFLOAT16,
            dtype_o=cudnn.data_type.BFLOAT16,
            has_bias=True,
            bias_dim=(_B, 1, _S, _S),
            bias_stride=(_S * _S, _S * _S, _S, 1),
            bias_dtype=cudnn.data_type.FLOAT,
            device_cc=(10, 0),
        ),
        **changes,
    )


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("version,blocked", [(_SINCE - 1, False), (_SINCE, True), (_SINCE + 1, True)])
@pytest.mark.parametrize("dtype", [cudnn.data_type.HALF, cudnn.data_type.BFLOAT16])
@pytest.mark.parametrize("engine", [10, 18])
def test_fp32_bias_tile_n64_version_boundary(monkeypatch, version, blocked, dtype, engine):
    monkeypatch.setattr(cudnn, "backend_version", lambda: version)
    facts = _facts(dtype=dtype, dtype_o=dtype)
    reason = guard.backend_plan_guard(None, facts, engine, _BAD)
    assert (reason is not None) == blocked
    if reason:
        assert "TILE_N=1" in reason and "TILE_N=2" in reason and "FP32 bias" in reason
    assert guard.backend_plan_guard(None, facts, engine, _GOOD) is None


@pytest.mark.cpu_only_test
def test_fp32_bias_tile_n64_recorded_fix_lifts_the_guard(monkeypatch):
    monkeypatch.setattr(guard, "HALF_FP32_BIAS_TILE_N64_FAULT_FIXED_IN", _SINCE + 2)
    monkeypatch.setattr(cudnn, "backend_version", lambda: _SINCE + 1)
    assert guard.backend_plan_guard(None, _facts(), 10, _BAD) is not None
    monkeypatch.setattr(cudnn, "backend_version", lambda: _SINCE + 2)
    assert guard.backend_plan_guard(None, _facts(), 10, _BAD) is None


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "changes",
    [
        {"is_backward": True},
        {"invalid": "invalid graph"},
        {"is_mxfp8": True},
        {"is_fp8": True, "dtype": cudnn.data_type.FP8_E4M3},
        {"has_bias": False, "bias_dtype": None},
        {"bias_dtype": cudnn.data_type.BFLOAT16},
        {"dtype": cudnn.data_type.HALF, "bias_dtype": cudnn.data_type.HALF},
        {"device_cc": (9, 0)},
        {"device_cc": (11, 0)},
        {"device_cc": (12, 0)},
    ],
)
def test_fp32_bias_tile_n64_other_domains(monkeypatch, changes):
    monkeypatch.setattr(cudnn, "backend_version", lambda: _SINCE)
    facts = _facts(**changes)
    for engine in (10, 18, BACKEND_HEURISTIC_ENGINE_ID):
        assert guard.backend_plan_guard(None, facts, engine, _BAD) is None


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("cc", [(10, 0), (10, 3), (10, 7)])
def test_fp32_bias_tile_n64_preserves_unrelated_plans(monkeypatch, cc):
    monkeypatch.setattr(cudnn, "backend_version", lambda: _SINCE)
    facts = _facts(device_cc=cc)
    assert guard.backend_plan_guard(None, facts, 8, _BAD) is None  # the SM80 engine at the same tile
    assert guard.backend_plan_guard(None, facts, 20535, _BAD) is None  # a FROST row
    assert guard.backend_plan_guard(None, facts, 18, {}) is None  # unresolved knobs: asked again once the backend resolves them
    assert guard.backend_plan_guard(None, facts, BACKEND_HEURISTIC_ENGINE_ID, None) is not None
    assert guard.backend_plan_guard(None, None, 10, _BAD) is None


def _declared_graph(bias_dtype):
    """A dense BF16 forward graph with a bias, declared without storage."""
    graph = cudnn.pygraph(io_data_type=cudnn.data_type.BFLOAT16, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    stride = [_S * _H * _D, _D, _H * _D, 1]
    q, k, v = (graph.tensor(dim=[_B, _H, _S, _D], stride=stride, data_type=cudnn.data_type.BFLOAT16, name=name) for name in "qkv")
    bias = graph.tensor(dim=[_B, 1, _S, _S], stride=[_S * _S, _S * _S, _S, 1], data_type=bias_dtype, name="bias")
    o, _ = graph.sdpa(q=q, k=k, v=v, bias=bias, attn_scale=_D**-0.5, generate_stats=False)
    o.set_output(True).set_dim([_B, _H, _S, _D]).set_stride(stride)
    return graph


@pytest.mark.cpu_only_test
def test_fp32_bias_plan_guard_is_registered_and_reads_graph_facts(monkeypatch):
    monkeypatch.setattr(cudnn, "backend_version", lambda: _SINCE)
    monkeypatch.setattr(graph_analyzer, "_device_cc", lambda: (10, 0))
    graph = _declared_graph(cudnn.data_type.FLOAT)
    assert manifest.resolve_backend_plan_guard(manifest.family_for(graph)) is guard.backend_plan_guard
    assert graph._backend_plan_guard()(10, _BAD) is not None
    assert graph._backend_plan_guard()(10, _GOOD) is None
    assert _declared_graph(cudnn.data_type.BFLOAT16)._backend_plan_guard()(10, _BAD) is None


def _native_device():
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in guard.HALF_FP32_BIAS_TILE_N64_FAULT_DEVICES:
        pytest.skip("the FP32-bias plan guard covers cc 10.0 / 10.3 / 10.7 devices")
    if cudnn.backend_version() < _SINCE:
        pytest.skip(f"cuDNN {cudnn.backend_version()} predates the configuration")
    return torch


def _live_graph(torch):
    """The dense causal-free BF16 graph with an FP32 bias on device, its variant pack, O storage and an FP64 reference."""
    generator = torch.Generator().manual_seed(7)
    q, k, v = ((torch.randn(_B, _S, _H, _D, generator=generator) * 0.5).to(torch.bfloat16).cuda().transpose(1, 2) for _ in range(3))
    bias = (torch.randn(_B, 1, _S, _S, generator=generator) * 0.5).cuda()
    bias.masked_fill_(torch.ones(_S, _S, dtype=torch.bool, device="cuda").triu(1), float("-inf"))
    graph = cudnn.pygraph(io_data_type=cudnn.data_type.BFLOAT16, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    tq, tk, tv, tb = (graph.tensor_like(tensor) for tensor in (q, k, v, bias))
    o_gpu = torch.empty(_B, _S, _H, _D, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    o, _ = graph.sdpa(q=tq, k=tk, v=tv, bias=tb, attn_scale=_D**-0.5, generate_stats=False)
    o.set_output(True).set_dim(o_gpu.shape).set_stride(o_gpu.stride())
    graph.validate()
    graph.build_operation_graph()
    reference = torch.softmax(q.double() @ k.double().transpose(-1, -2) * _D**-0.5 + bias.double(), dim=-1) @ v.double()
    return graph, {tq: q, tk: k, tv: v, tb: bias, o: o_gpu}, o_gpu, reference


def _run_plan(torch, graph, pack, o, index):
    graph.select_plan(index)
    graph.check_support()
    graph.build_plans()
    o.fill_(float("nan"))
    graph.execute(pack, torch.empty(max(graph.get_workspace_size(), 1), device="cuda", dtype=torch.uint8))
    torch.cuda.synchronize()


def test_fp32_bias_graph_keeps_the_backend_without_the_faulting_configuration(monkeypatch):
    """On an armed backend the graph is offered no engine 10 / 18 plan at TILE_N=1, every backend plan it is offered
    returns the right O, and an explicit pin of a withheld configuration is a typed decline."""
    torch = _native_device()
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    graph, pack, o, reference = _live_graph(torch)
    graph.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    if guard.backend_plan_guard(graph, graph._facts_for(graph_analyzer.analyze), 10, _BAD) is None:
        pytest.skip(f"the FP32-bias plan guard is not armed on cuDNN {cudnn.backend_version()}")
    backend = [index for index, plan in enumerate(graph.plans) if not is_python_engine(plan.engine_id)]
    assert backend, "the backend keeps its other plans"
    records = {index: graph.get_engine_and_knobs_at_index(index) for index in backend}
    for index, (engine, knobs) in records.items():
        assert not (int(engine) in _ENGINES and knobs.get(cudnn.knob_type.TILE_N) == 1), graph.get_plan_name_at_index(index)
    for index in backend:
        _run_plan(torch, graph, pack, o, index)
        assert (o.double() - reference).abs().max().item() < 0.05, graph.get_plan_name_at_index(index)
    for engine in _ENGINES:
        sibling = next((dict(knobs) for offered, knobs in records.values() if int(offered) == engine), None)
        if sibling is not None:
            with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="TILE_N=1"):
                graph.create_execution_plan(engine, {**sibling, cudnn.knob_type.TILE_N: 1})


_CHILD = r"""
import faulthandler
import sys

faulthandler.dump_traceback_later(540, exit=True)
sys.path[:0] = {paths!r}
import torch

import cudnn
from cudnn.sdpa.fwd import backend_guard as guard

guard.HALF_FP32_BIAS_TILE_N64_FAULT_FIXED_IN = 0  # lift the guard
import test_sdpa_fp32_bias_backend_guard as suite

graph, pack, o, reference = suite._live_graph(torch)
graph.create_execution_plans([cudnn.heur_mode.A])
records = [graph.get_engine_and_knobs_at_index(index) for index in range(graph.get_execution_plan_count())]
withheld = [i for i, (engine, knobs) in enumerate(records) if int(engine) in suite._ENGINES and knobs.get(cudnn.knob_type.TILE_N) == 1]
if not withheld:
    print("RESULT not-offered", flush=True)
    sys.exit(0)
worst = 0.0
for index in withheld:  # the first fault ends the child: a clean exit means every configuration ran
    suite._run_plan(torch, graph, pack, o, index)
    worst = max(worst, (o.double() - reference).abs().max().item())
print("RESULT error", worst, flush=True)
"""


def test_fp32_bias_plan_guard_is_current(monkeypatch):
    """Detector for HALF_FP32_BIAS_TILE_N64_FAULT_FIXED_IN: with the guard lifted in a child interpreter, the installed
    backend's engines 10 / 18 run the graph at TILE_N=1. While no fix version is recorded a launch must still fault or
    return a wrong O (right Os fail with the version to record); at or above a recorded version every one must be right.

    Off by default: the probe faults the device on an affected backend, so ordinary CI must not run it."""
    if os.environ.get(_DETECTOR_OPT_IN) != "1":
        pytest.skip(f"maintenance detector: set {_DETECTOR_OPT_IN}=1 to fault-probe the installed backend")
    _native_device()
    here = os.path.dirname(os.path.abspath(__file__))
    paths = [os.path.dirname(os.path.dirname(os.path.abspath(cudnn.__file__))), here, os.path.dirname(os.path.dirname(here))]
    env = {name: value for name, value in os.environ.items() if name != "CUDNN_FRONTEND_ENABLE_FROST_ENGINES"}
    try:
        child = subprocess.run([sys.executable, "-c", _CHILD.format(paths=paths)], cwd=paths[2], capture_output=True, text=True, timeout=600, env=env)
    except subprocess.TimeoutExpired as expired:
        pytest.fail(f"the probe did not finish:\n{expired.stdout}\n{expired.stderr}")
    text = child.stdout + child.stderr
    result = next((line for line in child.stdout.splitlines() if line.startswith("RESULT ")), None)
    if result == "RESULT not-offered":
        pytest.skip(f"cuDNN {cudnn.backend_version()} offers neither engine 10 nor 18 at TILE_N=1 for this graph")
    faulted = child.returncode != 0 and "misaligned address" in text
    assert faulted or result is not None, f"probe error, neither a fault nor a result (rc {child.returncode}):\n{text[-2000:]}"
    right = result is not None and float(result.split()[2]) < 0.05
    version, recorded = cudnn.backend_version(), guard.HALF_FP32_BIAS_TILE_N64_FAULT_FIXED_IN
    if recorded is None or version < recorded:
        assert not right, (
            f"cuDNN {version} runs engines 10 / 18 at TILE_N=1 right under an FP32 bias ({result}): record "
            f"HALF_FP32_BIAS_TILE_N64_FAULT_FIXED_IN = {version} in sdpa/fwd/backend_guard.py"
        )
    else:
        assert right, f"cuDNN {version} at or above the recorded fix {recorded} still fails: {result or text[-600:]}"


@pytest.mark.cpu_only_test
def test_fp32_bias_fault_detector_is_off_by_default(monkeypatch):
    """Without the opt-in the detector starts no probe: it skips before it looks at the device or spawns a child."""
    monkeypatch.delenv(_DETECTOR_OPT_IN, raising=False)
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: pytest.fail("the fault probe ran without the opt-in"))
    with pytest.raises(pytest.skip.Exception, match=_DETECTOR_OPT_IN):
        test_fp32_bias_plan_guard_is_current(monkeypatch)
