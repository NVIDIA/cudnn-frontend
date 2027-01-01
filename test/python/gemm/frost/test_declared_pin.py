# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The FROST GEMM slot declares that an explicit plan may name its engine id with the opt-in flag unset.

The contract of the declaration itself is held with stand-in engines in ``core/test_dispatch.py``. These cells
run the real engine: what the pin leaves on a graph, what the engine declines when the plan is built, and on a
GPU that the pinned plan computes what the same pin computes with the flag set.
"""

import dataclasses

import pytest
import torch

import cudnn
from cudnn.engines import is_backend_engine, manifest
from gemm_test_utils import requires_sm100, requires_sm100_tree
from test_block_scale_matmul_swiglu import _build_dual_bs_graph, _dual_bs_runtime

pytestmark = pytest.mark.L0

_FAMILY = next(family for family in manifest.MANIFEST if family.name == "frost_gemm")
_PIN = _FAMILY.engine_id + _FAMILY.slots["frost_gemm"].slot
_LOWERED = "not lowered for the backend"
_M, _K, _N = 128, 256, 128


def _flag(monkeypatch, enabled):
    if enabled:
        monkeypatch.setenv(manifest._ENABLE_ENV, "1")
    else:
        monkeypatch.delenv(manifest._ENABLE_ENV, raising=False)


def _matmul_graph(reshape=False):
    """``C[1, M, N] = A[1, M, K] x B[1, K, N]`` in bf16, with the uids of A, B and the output; with ``reshape`` the product
    feeds a reshape, which no GEMM kernel fuses."""
    g = cudnn.pygraph(io_data_type=cudnn.data_type.BFLOAT16, compute_data_type=cudnn.data_type.FLOAT)
    A = g.tensor(name="A", dim=[1, _M, _K], stride=[_M * _K, _K, 1], data_type=cudnn.data_type.BFLOAT16)
    B = g.tensor(name="B", dim=[1, _K, _N], stride=[_K * _N, _N, 1], data_type=cudnn.data_type.BFLOAT16)
    C = g.matmul(A, B, name="mm")
    if reshape:
        C = g.reshape(C).set_dim([1, _M * _N, 1])
    C.set_output(True).set_data_type(cudnn.data_type.BFLOAT16)
    return g, (A.get_uid(), B.get_uid(), C.get_uid())


def _dual_graph(rows):
    """Two 4-bit block-scaled products of one operand, SiLU(first) x second: one fused kernel of the engine."""
    return _build_dual_bs_graph(rows, 128, 512, combo="nvfp4")


def _state(g):
    return {
        "plans": [(cfg.engine_id, g.get_engine_and_knobs_at_index(i)[1], g.get_plan_name_at_index(i)) for i, cfg in enumerate(g.plans)],
        "candidates": [engine.name for engine in g._candidate_engines()],
        "validated": g._is_validated,
        "lowered": g._lowered_graph is not None,
        "frozen": g._frozen,
    }


def _state_device(monkeypatch, arch, sm_count):
    """Plan as on a GPU of compute capability ``arch``: the engine's verdict on stated device facts, no kernel compiled."""
    from cudnn.gemm.frost import compiler as active, planning, tile_config
    from cudnn.gemm.frost.sm100 import compiler as sm100

    properties = planning.DeviceProperties(arch=arch, name=f"sm_{arch}", sm_count=sm_count, l2_bytes=132644864)
    monkeypatch.setattr(planning, "current_device_properties", lambda *args, **kwargs: properties)
    monkeypatch.setattr(tile_config, "_sm_count", lambda *args, **kwargs: sm_count)
    for module in {id(sm100): sm100, id(active): active}.values():
        monkeypatch.setattr(module, "_sm_count", lambda *args, **kwargs: sm_count)
        monkeypatch.setattr(module, "_current_arch", lambda *args, **kwargs: arch)


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("graph", ["matmul", "dual_65_rows", "dual_256_rows"])
def test_declared_pin_leaves_the_state_of_a_pin_under_the_opt_in_flag(monkeypatch, graph):
    """With the flag unset the engine id alone appends the engine's plan: one plan with no knob recorded, the
    graph validated by the family's python rules and never lowered for the backend. The same call with the flag
    set leaves the same state."""
    states = {}
    for enabled in (False, True):
        _flag(monkeypatch, enabled)
        g = _matmul_graph()[0] if graph == "matmul" else _dual_graph(65 if graph == "dual_65_rows" else 256)
        assert g.create_execution_plan(_PIN) is g
        states[enabled] = _state(g)
    assert states[False] == {"plans": [(_PIN, {}, "frost_gemm")], "candidates": ["frost_gemm"], "validated": True, "lowered": False, "frozen": True}
    assert states[False] == states[True]


@pytest.mark.cpu_only_test
def test_declared_pin_replays_a_full_knob_record(monkeypatch):
    """A recorded ``(engine_id, knobs)`` names one kernel; the pin carries the record and reports it back."""
    from cudnn.gemm.frost.knobs import GemmKnobs
    from cudnn.gemm.frost.tile_config import by_name

    _flag(monkeypatch, False)
    record = GemmKnobs.from_config(by_name("CONFIG_sm100_128x128x128_128x128x32_cluster2x1_2ctamma")).to_public()
    g = _dual_graph(256)
    g.create_execution_plan(_PIN, record)
    assert g.get_engine_and_knobs_at_index(0) == (_PIN, record)
    assert g.get_plan_name_at_index(0).startswith("frost_gemm[")


@pytest.mark.cpu_only_test
def test_a_malformed_knob_record_is_refused_and_leaves_no_trace(monkeypatch):
    """The engine refuses a record that names one axis of its tile; the graph is then as it was before the call."""
    _flag(monkeypatch, False)
    g, _ = _matmul_graph()
    with pytest.raises(ValueError, match="missing required axes"):
        g.create_execution_plan(_PIN, {cudnn.knob_type.TILE_M: 128})
    assert _state(g) == {"plans": [], "candidates": [], "validated": False, "lowered": False, "frozen": False}
    assert g._python_native_validator() is None


@pytest.mark.cpu_only_test
@requires_sm100_tree
@pytest.mark.parametrize(
    "arch, sm_count, graph, reason",
    [
        pytest.param(100, 152, "reshape", "operand-only", id="sm100-matmul-reshape"),
        pytest.param(80, 108, "matmul", "sm_80", id="sm80-matmul"),
        pytest.param(80, 108, "dual", "sm_80", id="sm80-dual-block-scale"),
        pytest.param(90, 132, "matmul", "sm_90", id="sm90-matmul"),
        pytest.param(90, 132, "dual", "sm_90", id="sm90-dual-block-scale"),
        pytest.param(120, 170, "dual", "multi-GEMM", id="sm120-dual-block-scale"),
    ],
)
def test_a_pinned_plan_the_engine_cannot_build_declines_typed(monkeypatch, arch, sm_count, graph, reason):
    """The pin names the engine; what the engine serves is still its own verdict. With the flag unset the id
    resolves on every GPU, and a graph or a GPU the engine does not serve is its typed decline when the plan is
    built, never a kernel launched."""
    _flag(monkeypatch, False)
    _state_device(monkeypatch, arch, sm_count)
    g = _dual_graph(256) if graph == "dual" else _matmul_graph(reshape=graph == "reshape")[0]
    g.create_execution_plan(_PIN)
    assert g.get_execution_plan_count() == 1
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match=r"frost_gemm: .*" + reason):
        g.build_plans()


def _run(g, pack, out, handle):
    workspace = torch.empty(max(1, g.get_workspace_size()), device="cuda", dtype=torch.uint8)
    out.fill_(float("nan"))
    # The handle launches on its own stream, which does not wait for torch's: order it behind the operand writes
    # and the fill above. The synchronize below orders the read behind the launch.
    torch.cuda.ExternalStream(cudnn.get_stream(handle)).wait_stream(torch.cuda.current_stream())
    g.execute(pack, workspace, handle=handle)
    torch.cuda.synchronize()
    return out.clone()


def _same_bytes(a, b):
    return torch.equal(a.view(torch.int16 if a.element_size() == 2 else torch.int32), b.view(torch.int16 if b.element_size() == 2 else torch.int32))


def _matmul_operands():
    torch.manual_seed(20400)
    a = torch.randn(1, _M, _K, device="cuda").to(torch.bfloat16)
    b = torch.randn(1, _K, _N, device="cuda").to(torch.bfloat16)
    return a, b, (a.double() @ b.double()).float()


@requires_sm100
def test_declared_pin_executes_and_matches_the_pin_under_the_opt_in_flag(monkeypatch, cudnn_handle):
    """The dual block-scaled product, pinned by engine id with the flag unset: it builds and runs the engine's
    kernel, and its output is byte-equal to the same pin with the flag set."""
    rows, n, k = 256, 128, 512
    pairs, reference = _dual_bs_runtime("nvfp4", rows, n, k)
    ((a, sfa), (b0, sfb0)), (_, (b1, sfb1)) = pairs
    outputs = {}
    for enabled in (False, True):
        _flag(monkeypatch, enabled)
        g = _dual_graph(rows)
        g.create_execution_plan(_PIN)
        g.build_plans()
        assert g.selected_engine.name == "frost_gemm" and g.get_engine_and_knobs_at_index(0)[0] == _PIN
        y = next(t for node in g.nodes for t in node.outputs.values() if t is not None and not t.get_is_virtual())
        out = torch.empty((1, rows, n), device="cuda", dtype=torch.float32)
        outputs[enabled] = _run(g, {"A": a, "SFA": sfa, "B0": b0, "SFB0": sfb0, "B1": b1, "SFB1": sfb1, y: out}, out, cudnn_handle)
    assert _same_bytes(outputs[False], outputs[True])
    torch.testing.assert_close(outputs[False][0], reference, rtol=2e-2, atol=2e-1)


@requires_sm100
def test_declared_pin_of_a_plain_matmul_executes_and_restores_under_the_flag(monkeypatch, cudnn_handle):
    """A bf16 matmul pinned by engine id with the flag unset computes what the pin computes with the flag set.
    Its serialized plan is restored with the flag set; with the flag unset ``deserialize()`` validates the graph
    first, so the restore declines by the order rule and the receiving graph stays empty."""
    a, b, reference = _matmul_operands()
    outputs, record = {}, None
    for enabled in (False, True):
        _flag(monkeypatch, enabled)
        g, uids = _matmul_graph()
        g.create_execution_plan(_PIN)
        g.build_plans()
        assert g.selected_engine.name == "frost_gemm"
        out = torch.empty((1, _M, _N), device="cuda", dtype=torch.bfloat16)
        outputs[enabled] = _run(g, dict(zip(uids, (a, b, out))), out, cudnn_handle)
        if not enabled:
            record = g.serialize(as_bytes=True, include_kernels=False)
    assert _same_bytes(outputs[False], outputs[True])
    torch.testing.assert_close(outputs[False].float(), reference, rtol=2e-2, atol=2e-1)

    _flag(monkeypatch, False)
    restored = cudnn.pygraph()
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match=_LOWERED):
        restored.deserialize(record)
    assert restored.nodes == [] and restored.get_execution_plan_count() == 0
    _flag(monkeypatch, True)
    restored.deserialize(record)
    assert restored.selected_engine.name == "frost_gemm"
    out = torch.empty((1, _M, _N), device="cuda", dtype=torch.bfloat16)
    assert _same_bytes(_run(restored, dict(zip(uids, (a, b, out))), out, cudnn_handle), outputs[False])


@requires_sm100
@pytest.mark.parametrize("order", ["validate", "build_operation_graph"])
def test_declared_pin_declines_a_graph_the_backend_lowered(monkeypatch, cudnn_handle, order):
    """With the flag unset the pin is asked for before the graph is lowered. After ``validate()`` or
    ``build_operation_graph()`` it declines typed, and the graph keeps planning and running on the backend."""
    _flag(monkeypatch, False)
    a, b, reference = _matmul_operands()
    g, uids = _matmul_graph()
    g.validate()
    if order == "build_operation_graph":
        g.build_operation_graph()
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match=_LOWERED):
        g.create_execution_plan(_PIN)
    assert g.get_execution_plan_count() == 0
    g.create_execution_plans([cudnn.heur_mode.A])
    assert g.get_execution_plan_count() > 0 and all(is_backend_engine(cfg.engine_id) for cfg in g.plans)
    g.build_plans()
    assert g.selected_engine is None
    out = torch.empty((1, _M, _N), device="cuda", dtype=torch.bfloat16)
    torch.testing.assert_close(_run(g, dict(zip(uids, (a, b, out))), out, cudnn_handle).float(), reference, rtol=2e-2, atol=2e-1)


@requires_sm100
def test_a_graph_that_names_no_engine_plans_as_without_the_declaration(monkeypatch):
    """The declaration serves nothing unasked: with the flag unset the ranked list of a matmul graph holds
    backend plans only, and it is the list of a table in which no slot declares the pin. In that table the id is
    declined at ``create_execution_plan``."""
    _flag(monkeypatch, False)

    def ranked():
        g, _ = _matmul_graph()
        g.create_execution_plans([cudnn.heur_mode.A])
        return [(cfg.engine_id, g.get_plan_name_at_index(i)) for i, cfg in enumerate(g.plans)]

    declared = ranked()
    assert declared and all(is_backend_engine(engine_id) for engine_id, _ in declared)
    slots = {name: dataclasses.replace(slot, pin_without_opt_in=False) for name, slot in _FAMILY.slots.items()}
    undeclared = dataclasses.replace(_FAMILY, slots=slots)
    monkeypatch.setattr(manifest, "MANIFEST", tuple(undeclared if family is _FAMILY else family for family in manifest.MANIFEST))
    assert ranked() == declared
    g, _ = _matmul_graph()
    with pytest.raises(ValueError, match=f"no python engine on this graph owns engine_id {_PIN}"):
        g.create_execution_plan(_PIN)


@requires_sm100
def test_a_pinned_reshape_tail_is_the_engines_decline_on_a_gpu(monkeypatch):
    """On a GPU the engine serves, a graph it does not fuse is still its own typed decline at the build."""
    _flag(monkeypatch, False)
    g, _ = _matmul_graph(reshape=True)
    g.create_execution_plan(_PIN)
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="frost_gemm: "):
        g.build_plans()
