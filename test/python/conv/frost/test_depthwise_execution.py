# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import gc
from math import prod
import warnings
import pytest
import torch
import cudnn
from depthwise_test_utils import build_depthwise, bindings, check
from test_shared_engine import resource_detector
from test_depthwise_numerics import depthwise_lane

pytestmark = pytest.mark.L0


@pytest.fixture
def caller_handle(cudnn_handle):
    previous = cudnn.get_stream(cudnn_handle)
    try:
        yield cudnn_handle
    finally:
        cudnn.set_stream(cudnn_handle, previous)


def test_build_and_execute_own_no_device_memory(monkeypatch, caller_handle):
    # The caller owns the handle; a fresh process must not lazily create the
    # generic backend-lowering handle inside the depthwise build detector.
    from cudnn.conv.frost import depthwise_compiler
    import cutlass.cute

    with resource_detector(monkeypatch, phase="build"):
        graph = build_depthwise(monkeypatch, handle=caller_handle)
    pack, expected = bindings(graph)
    cudnn.set_stream(caller_handle, torch.cuda.current_stream().cuda_stream)
    graph.execute(pack, None, handle=caller_handle)
    with resource_detector(monkeypatch):
        graph.execute(pack, None, handle=caller_handle)
    check(list(pack.values())[-1], expected)


@pytest.mark.parametrize("raw_default", [False, True])
def test_caller_stream_and_new_input_capture_replay(monkeypatch, caller_handle, raw_default):
    graph = build_depthwise(monkeypatch)
    pack, expected = bindings(graph)
    stream = torch.cuda.Stream()
    current = torch.cuda.current_stream()
    stream.wait_stream(current)
    cudnn.set_stream(caller_handle, 0 if raw_default else stream.cuda_stream)
    if raw_default:
        torch.cuda.default_stream().wait_stream(current)
    graph.execute(pack, None, handle=caller_handle)
    current.wait_stream(torch.cuda.default_stream() if raw_default else stream)
    check(list(pack.values())[-1], expected)
    cudnn.set_stream(caller_handle, stream.cuda_stream)
    captured = torch.cuda.CUDAGraph()
    stream.wait_stream(current)
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*CUDA Graph is empty.*")
            with torch.cuda.graph(captured, stream=stream):
                with resource_detector(monkeypatch):
                    graph.execute(pack, None, handle=caller_handle)
                gc.collect()
        for seed in (191009, 191021):
            fresh, expected = bindings(graph, seed=seed)
            for old, new in zip(pack.values(), fresh.values()):
                old.copy_(new)
            captured.replay()
            check(list(pack.values())[-1], expected)
        fresh, expected = bindings(graph, seed=191033)
        stream.wait_stream(current)
        graph.execute(fresh, None, handle=caller_handle)
        current.wait_stream(stream)
        check(list(fresh.values())[-1], expected)
    finally:
        captured.reset()


@pytest.mark.parametrize("slot", [0, 1, 2])
def test_each_binding_checks_sixteen_byte_alignment(monkeypatch, caller_handle, slot):
    from cudnn.conv.frost import depthwise_compiler

    graph = build_depthwise(monkeypatch)
    pack, _ = bindings(graph)
    tensor = list(pack)[slot]
    storage = torch.empty(prod(tensor.dim) + 8, device="cuda", dtype=list(pack.values())[slot].dtype)
    pack[tensor] = torch.as_strided(storage, tensor.dim, tensor.stride, storage_offset=1)
    with pytest.raises(ValueError, match="16-byte"):
        graph.execute(pack, None, handle=caller_handle)


@pytest.mark.parametrize("stream", [None, 0, 17])
def test_plan_requires_a_resolved_stream(stream):
    from types import SimpleNamespace
    from cudnn.conv.frost.engine_base import ConvFamilyPlan
    from cudnn.engines.base import ExecutionContext
    from cudnn.frost.device import current_device

    launched = []
    plan = ConvFamilyPlan("conv_depthwise", lambda *args: launched.append(args[-1]), SimpleNamespace(bindings=()), None, current_device(), 0, 1)
    pack = SimpleNamespace(overridden=False, operands=lambda indices: [])
    if stream is None:
        with pytest.raises(ValueError, match="stream"):
            plan.execute(None, pack, ExecutionContext(stream=stream))
        assert launched == []
    else:
        plan.execute(None, pack, ExecutionContext(stream=stream))
        assert launched == [stream]


def test_graph_rejects_unused_context_before_depthwise_launch(monkeypatch):
    graph = build_depthwise(monkeypatch)
    pack, _ = bindings(graph)
    plan = graph._compiled_plans[graph._plan_index]
    monkeypatch.setattr(plan, "_launch", lambda *args: pytest.fail("unused context reached depthwise launch"))
    with pytest.raises(ValueError, match="context"):
        graph.execute(pack, None, context=1)


def test_handleless_graph_uses_current_stream_and_replays_new_inputs(monkeypatch):
    graph = build_depthwise(monkeypatch)
    assert graph._handle is None
    pack, expected = bindings(graph)
    plan = graph._compiled_plans[graph._plan_index]
    launch = plan._launch
    stream = torch.cuda.Stream()
    current = torch.cuda.current_stream()

    def record_stream(operands, workspace, raw_stream):
        assert int(raw_stream) == stream.cuda_stream
        return launch(operands, workspace, raw_stream)

    monkeypatch.setattr(plan, "_launch", record_stream)
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        graph.execute(pack, None)
    current.wait_stream(stream)
    check(list(pack.values())[-1], expected)
    captured = torch.cuda.CUDAGraph()
    stream.wait_stream(current)
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*CUDA Graph is empty.*")
            with torch.cuda.graph(captured, stream=stream):
                graph.execute(pack, None)
        for seed in (191009, 191021):
            fresh, expected = bindings(graph, seed=seed)
            for old, new in zip(pack.values(), fresh.values()):
                old.copy_(new)
            captured.replay()
            check(list(pack.values())[-1], expected)
    finally:
        captured.reset()


def test_replan_loads_persistent_artifact(monkeypatch, caller_handle, tmp_path):
    from cudnn.frost import compiled_cache
    import cutlass.cute as cute

    monkeypatch.setenv("CUDNN_FRONTEND_COMPILED_CACHE_INPROCESS_MEMO", "0")
    monkeypatch.setenv("CUDNN_FRONTEND_COMPILED_CACHE", str(tmp_path))
    compiled_cache.reset_stats()
    build_depthwise(monkeypatch, h=13, w=17)
    assert compiled_cache.stats()["misses"] > 0
    assert compiled_cache.stats()["export_failed"] == 0
    assert list(tmp_path.rglob("kernel.o"))
    monkeypatch.setattr(cute, "compile", lambda *a, **k: pytest.fail("replan compiled instead of loading its artifact"))
    graph = build_depthwise(monkeypatch, h=13, w=17)
    assert compiled_cache.stats()["hits"] > 0
    pack, expected = bindings(graph)
    cudnn.set_stream(caller_handle, torch.cuda.current_stream().cuda_stream)
    graph.execute(pack, None, handle=caller_handle)
    check(list(pack.values())[-1], expected)
