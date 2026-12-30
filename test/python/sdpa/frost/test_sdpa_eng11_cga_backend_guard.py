# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The backend plan guard for engine 11 at KERNEL_CFG=1 / TILE_CGA_M=1 on FP16 / BF16 SDPA forward with paged K/V.

On cc 10.0 / 10.3 that configuration passes support and build but its launch never completes
(``sdpa/fwd/backend_guard.py``). The guard withholds it; engine 11 at TILE_CGA_M=0 and the other engines stay. The
host-only tests pin the guard's domain; the device test pins the configuration away and runs its sibling. The detector
that launches the withheld configuration runs in a child interpreter under a timeout and is off unless
``CUDNN_TEST_BACKEND_FAULT_DETECTOR=1``: on an affected backend the child hangs its GPU until it is killed.
"""

from dataclasses import replace
import os
import subprocess
import sys

import cudnn
import pytest

from cudnn.engines import manifest
from cudnn.engines.engine_ids import BACKEND_HEURISTIC_ENGINE_ID
from cudnn.sdpa import graph_analyzer
from cudnn.sdpa.fwd import backend_guard as guard
from cudnn.sdpa.graph_analyzer import SdpaGraphFacts

pytestmark = pytest.mark.L0

_K = cudnn.knob_type
_BAD = {_K.KERNEL_CFG: 1, _K.TILE_CGA_M: 1, _K.STREAM_K: 0, _K.TILE_M: 2, _K.TILE_N: 1}
_GOOD = {**_BAD, _K.TILE_CGA_M: 0}
_ENGINE = guard.ENG11_CGA_HANG_ENGINE
_DETECTOR_OPT_IN = "CUDNN_TEST_BACKEND_FAULT_DETECTOR"
_B, _HQ, _HKV, _SQ, _SKV, _D, _PAGE = 2, 8, 2, 256, 1024, 128, 16


def _facts(**changes):
    return replace(
        SdpaGraphFacts(
            b=_B,
            h_q=_HQ,
            h_kv=_HKV,
            s_q=_SQ,
            s_kv=_SKV,
            d_qk=_D,
            d_v=_D,
            dtype=cudnn.data_type.BFLOAT16,
            dtype_o=cudnn.data_type.BFLOAT16,
            has_paged_kv=True,
            page_size=_PAGE,
            device_cc=(10, 0),
        ),
        **changes,
    )


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("cc", sorted(guard.ENG11_CGA_HANG_DEVICES))
@pytest.mark.parametrize("dtype", [cudnn.data_type.HALF, cudnn.data_type.BFLOAT16])
def test_eng11_cga_plan_guard_arms(monkeypatch, cc, dtype):
    monkeypatch.setattr(cudnn, "backend_version", lambda: 93000)
    facts = _facts(device_cc=cc, dtype=dtype, dtype_o=dtype)
    reason = guard.backend_plan_guard(None, facts, _ENGINE, _BAD)
    assert reason is not None and "TILE_CGA_M=1" in reason and "TILE_CGA_M=0" in reason
    assert guard.backend_plan_guard(None, facts, _ENGINE, _GOOD) is None


@pytest.mark.cpu_only_test
def test_eng11_cga_recorded_fix_lifts_the_guard(monkeypatch):
    monkeypatch.setattr(guard, "ENG11_CGA_HANG_FIXED_IN", 93100)
    monkeypatch.setattr(cudnn, "backend_version", lambda: 93000)
    assert guard.backend_plan_guard(None, _facts(), _ENGINE, _BAD) is not None
    monkeypatch.setattr(cudnn, "backend_version", lambda: 93100)
    assert guard.backend_plan_guard(None, _facts(), _ENGINE, _BAD) is None


@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "engine, knobs, changes",
    [
        (_ENGINE, {**_BAD, _K.KERNEL_CFG: 0}, {}),
        (_ENGINE, {**_BAD, _K.KERNEL_CFG: 2}, {}),
        (_ENGINE, {}, {}),  # unresolved knobs: asked again once the backend resolves them
        (10, _BAD, {}),
        (20535, _BAD, {}),  # a FROST row
        (BACKEND_HEURISTIC_ENGINE_ID, None, {}),  # the heuristic lists only TILE_CGA_M=0
        (_ENGINE, _BAD, {"has_paged_kv": False, "page_size": 0}),  # dense K/V does not build the configuration
        (_ENGINE, _BAD, {"is_backward": True}),
        (_ENGINE, _BAD, {"invalid": "invalid graph"}),
        (_ENGINE, _BAD, {"is_fp8": True, "dtype": cudnn.data_type.FP8_E4M3}),
        (_ENGINE, _BAD, {"device_cc": (9, 0)}),
        (_ENGINE, _BAD, {"device_cc": (10, 7)}),
        (_ENGINE, _BAD, {"device_cc": (12, 0)}),
    ],
)
def test_eng11_cga_plan_guard_leaves_other_plans_alone(monkeypatch, engine, knobs, changes):
    monkeypatch.setattr(cudnn, "backend_version", lambda: 93000)
    assert guard.backend_plan_guard(None, _facts(**changes), engine, knobs) is None
    assert guard.backend_plan_guard(None, None, _ENGINE, _BAD) is None


def _declared_graph():
    """The paged BF16 causal (bottom-right) forward graph, declared without storage."""
    graph = cudnn.pygraph(io_data_type=cudnn.data_type.BFLOAT16, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    q_stride = [_SQ * _HQ * _D, _D, _HQ * _D, 1]
    pages = _SKV // _PAGE
    q = graph.tensor(dim=[_B, _HQ, _SQ, _D], stride=q_stride, data_type=cudnn.data_type.BFLOAT16, name="q")
    pool = [_B * pages, _HKV, _PAGE, _D]
    pool_stride = [_HKV * _PAGE * _D, _PAGE * _D, _D, 1]
    k, v = (graph.tensor(dim=pool, stride=pool_stride, data_type=cudnn.data_type.BFLOAT16, name=name) for name in "kv")
    table = [graph.tensor(dim=[_B, 1, pages, 1], stride=[pages, pages, 1, 1], data_type=cudnn.data_type.INT32, name=name) for name in ("kt", "vt")]
    lens = [graph.tensor(dim=[_B, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.INT32, name=name) for name in ("sq", "skv")]
    o, _ = graph.sdpa(
        q=q, k=k, v=v, attn_scale=_D**-0.5, generate_stats=False, use_padding_mask=True, seq_len_q=lens[0], seq_len_kv=lens[1],
        paged_attention_k_table=table[0], paged_attention_v_table=table[1], paged_attention_max_seq_len_kv=_SKV,
        diagonal_band_right_bound=0, diagonal_alignment=cudnn.diagonal_alignment.BOTTOM_RIGHT,
    )  # fmt: skip
    o.set_output(True).set_dim([_B, _HQ, _SQ, _D]).set_stride(q_stride)
    return graph


@pytest.mark.cpu_only_test
def test_eng11_cga_plan_guard_is_registered_and_reads_graph_facts(monkeypatch):
    monkeypatch.setattr(cudnn, "backend_version", lambda: 93000)
    monkeypatch.setattr(graph_analyzer, "_device_cc", lambda: (10, 0))
    graph = _declared_graph()
    assert manifest.resolve_backend_plan_guard(manifest.family_for(graph)) is guard.backend_plan_guard
    assert graph._backend_plan_guard()(_ENGINE, _BAD) is not None
    assert graph._backend_plan_guard()(_ENGINE, _GOOD) is None


def _native_device():
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in guard.ENG11_CGA_HANG_DEVICES:
        pytest.skip("the engine 11 cluster plan guard covers cc 10.0 / 10.3 devices")
    return torch


def _live_graph(torch):
    """The paged graph on device (identity page table, full lengths), its variant pack, O storage and an FP64 reference."""
    generator = torch.Generator().manual_seed(11)
    pages = _SKV // _PAGE
    q = (torch.randn(_B, _SQ, _HQ, _D, generator=generator) * 0.5).to(torch.bfloat16).cuda().transpose(1, 2)
    k, v = ((torch.randn(_B, _HKV, _SKV, _D, generator=generator) * 0.5).to(torch.bfloat16).cuda() for _ in range(2))
    k_pool, v_pool = (t.view(_B, _HKV, pages, _PAGE, _D).transpose(1, 2).reshape(_B * pages, _HKV, _PAGE, _D).contiguous() for t in (k, v))
    table = torch.arange(_B * pages, dtype=torch.int32, device="cuda").view(_B, 1, pages, 1)
    seq_q = torch.full((_B, 1, 1, 1), _SQ, dtype=torch.int32, device="cuda")
    seq_kv = torch.full((_B, 1, 1, 1), _SKV, dtype=torch.int32, device="cuda")
    graph = cudnn.pygraph(io_data_type=cudnn.data_type.BFLOAT16, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    tq, tk, tv, tkt, tvt, tsq, tskv = (graph.tensor_like(t) for t in (q, k_pool, v_pool, table, table.clone(), seq_q, seq_kv))
    o_gpu = torch.empty(_B, _SQ, _HQ, _D, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    o, _ = graph.sdpa(
        q=tq, k=tk, v=tv, attn_scale=_D**-0.5, generate_stats=False, use_padding_mask=True, seq_len_q=tsq, seq_len_kv=tskv,
        paged_attention_k_table=tkt, paged_attention_v_table=tvt, paged_attention_max_seq_len_kv=_SKV,
        diagonal_band_right_bound=0, diagonal_alignment=cudnn.diagonal_alignment.BOTTOM_RIGHT,
    )  # fmt: skip
    o.set_output(True).set_dim(o_gpu.shape).set_stride(o_gpu.stride())
    graph.validate()
    graph.build_operation_graph()
    group = _HQ // _HKV
    kd, vd = (t.double().repeat_interleave(group, dim=1) for t in (k, v))
    scores = q.double() @ kd.transpose(-1, -2) * _D**-0.5
    rows = torch.arange(_SQ, device="cuda").view(-1, 1)
    scores.masked_fill_(torch.arange(_SKV, device="cuda").view(1, -1) > rows + (_SKV - _SQ), float("-inf"))
    reference = torch.softmax(scores, dim=-1) @ vd
    pack = {tq: q, tk: k_pool, tv: v_pool, tkt: table, tvt: table, tsq: seq_q, tskv: seq_kv, o: o_gpu}
    return graph, pack, o_gpu, reference


def test_eng11_cga_pin_is_a_typed_decline_and_its_sibling_runs(monkeypatch):
    """Below ENG11_CGA_HANG_FIXED_IN the guard arms on the live graph and an explicit pin of the withheld configuration is
    a typed decline; engine 11 at TILE_CGA_M=0 runs the same graph right."""
    torch = _native_device()
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    graph, pack, o, reference = _live_graph(torch)
    fixed_in = guard.ENG11_CGA_HANG_FIXED_IN
    armed = fixed_in is None or cudnn.backend_version() < fixed_in
    assert (graph._backend_plan_guard()(_ENGINE, _BAD) is not None) == armed
    if armed:
        with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="TILE_CGA_M=1"):
            graph.create_execution_plan(_ENGINE, _BAD)
    graph, pack, o, reference = _live_graph(torch)
    try:
        graph.create_execution_plan(_ENGINE, _GOOD)
        graph.check_support()
    except cudnn.cudnnGraphNotSupportedError:
        pytest.skip(f"cuDNN {cudnn.backend_version()} does not offer engine 11 for this graph")
    graph.build_plans()
    o.fill_(float("nan"))
    graph.execute(pack, torch.empty(max(graph.get_workspace_size(), 1), device="cuda", dtype=torch.uint8))
    torch.cuda.synchronize()
    assert (o.double() - reference).abs().max().item() < 0.05


_CHILD = r"""
import sys

sys.path[:0] = {paths!r}
import torch

import cudnn
from cudnn.sdpa.fwd import backend_guard as guard

guard.ENG11_CGA_HANG_FIXED_IN = 0  # lift the guard
import test_sdpa_eng11_cga_backend_guard as suite

graph, pack, o, reference = suite._live_graph(torch)
try:
    graph.create_execution_plan(suite._ENGINE, suite._BAD)
    graph.check_support()
    graph.build_plans()
except cudnn.cudnnGraphNotSupportedError as error:
    print("RESULT not-offered", str(error).splitlines()[0], flush=True)
    sys.exit(0)
print("LAUNCH", flush=True)
graph.execute(pack, torch.empty(max(graph.get_workspace_size(), 1), device="cuda", dtype=torch.uint8))
torch.cuda.synchronize()
print("RESULT completed", (o.double() - reference).abs().max().item(), flush=True)
"""


@pytest.mark.gpu_exclusive(own_device=True)
def test_eng11_cga_plan_guard_is_current(monkeypatch):
    """Detector for ENG11_CGA_HANG_FIXED_IN: with the guard lifted in a child interpreter, the installed backend launches
    engine 11 at KERNEL_CFG=1 / TILE_CGA_M=1. While no fix version is recorded the launch must still hang (the child is
    killed at the timeout), fail or return a wrong O; a right O fails with the version to record. At or above a recorded
    version it must complete with the right O.

    Off by default: on an affected backend the probe holds its GPU until the timeout kills it."""
    if os.environ.get(_DETECTOR_OPT_IN) != "1":
        pytest.skip(f"maintenance detector: set {_DETECTOR_OPT_IN}=1 to hang-probe the installed backend")
    _native_device()
    here = os.path.dirname(os.path.abspath(__file__))
    paths = [os.path.dirname(os.path.dirname(os.path.abspath(cudnn.__file__))), here, os.path.dirname(os.path.dirname(here))]
    env = {name: value for name, value in os.environ.items() if name != "CUDNN_FRONTEND_ENABLE_FROST_ENGINES"}
    try:
        child = subprocess.run([sys.executable, "-c", _CHILD.format(paths=paths)], cwd=paths[2], capture_output=True, text=True, timeout=180, env=env)
        out, text, hung = child.stdout, child.stdout + child.stderr, False
    except subprocess.TimeoutExpired as expired:  # subprocess.run kills the child
        out = expired.stdout.decode() if isinstance(expired.stdout, bytes) else (expired.stdout or "")
        text, hung = out, True
    result = next((line for line in out.splitlines() if line.startswith("RESULT ")), None)
    if result is not None and result.startswith("RESULT not-offered"):
        pytest.skip(f"cuDNN {cudnn.backend_version()} does not offer the configuration for this graph: {result}")
    assert "LAUNCH" in out, f"the probe did not reach its launch:\n{text[-2000:]}"
    right = result is not None and float(result.split()[2]) < 0.05
    version, recorded = cudnn.backend_version(), guard.ENG11_CGA_HANG_FIXED_IN
    if recorded is None or version < recorded:
        assert not right, (
            f"cuDNN {version} runs engine 11 at KERNEL_CFG=1 / TILE_CGA_M=1 to completion with the right O ({result}): record "
            f"ENG11_CGA_HANG_FIXED_IN = {version} in sdpa/fwd/backend_guard.py"
        )
    else:
        assert right, f"cuDNN {version} at or above the recorded fix {recorded} still fails: {'hung' if hung else result or text[-600:]}"


@pytest.mark.cpu_only_test
def test_eng11_cga_hang_detector_is_off_by_default(monkeypatch):
    """Without the opt-in the detector starts no probe: it skips before it looks at the device or spawns a child."""
    monkeypatch.delenv(_DETECTOR_OPT_IN, raising=False)
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: pytest.fail("the hang probe ran without the opt-in"))
    with pytest.raises(pytest.skip.Exception, match=_DETECTOR_OPT_IN):
        test_eng11_cga_plan_guard_is_current(monkeypatch)
