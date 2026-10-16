# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ordinary FE graph contract driven by a temporary, test-only engine."""

from contextlib import contextmanager
import gc
from math import prod

import cudnn
import pytest
import torch

from shared_engine_utils import make_graph, fixture_engine, build_fixture, bindings

pytestmark = pytest.mark.L0


@pytest.fixture
def caller_handle(cudnn_handle):
    previous = cudnn.get_stream(cudnn_handle)
    try:
        yield cudnn_handle
    finally:
        cudnn.set_stream(cudnn_handle, previous)


@contextmanager
def hot_path_detector(monkeypatch):
    """Rules 1–4: allocation count, conversion/copy traps and sync-debug."""
    import cutlass.cute as cute

    def forbidden(*args, **kwargs):
        raise AssertionError("execute attempted allocation, copy, conversion or compilation")

    # Compile first; counters are cumulative, so even a freed temporary counts.
    before = torch.cuda.memory_stats()["allocation.all.allocated"]
    previous = torch.cuda.get_sync_debug_mode()
    with monkeypatch.context() as scoped:
        for method in ("empty", "zeros", "empty_like", "zeros_like", "tensor"):
            scoped.setattr(torch, method, forbidden)
        for method in ("to", "contiguous", "copy_", "clone", "cpu", "item", "tolist", "numpy", "__float__", "__int__", "__bool__"):
            scoped.setattr(torch.Tensor, method, forbidden)
        scoped.setattr(torch.cuda, "synchronize", forbidden)
        scoped.setattr(torch.cuda.Stream, "synchronize", forbidden)
        scoped.setattr(torch.cuda.Event, "synchronize", forbidden)
        from cuda.bindings import driver, runtime

        for module, names in (
            (driver, ("cuCtxSynchronize", "cuStreamSynchronize", "cuEventSynchronize", "cuMemcpyDtoH", "cuMemcpyDtoHAsync")),
            (runtime, ("cudaDeviceSynchronize", "cudaStreamSynchronize", "cudaEventSynchronize", "cudaMemcpy", "cudaMemcpyAsync")),
        ):
            for method in names:
                if hasattr(module, method):
                    scoped.setattr(module, method, forbidden)
        scoped.setattr(cute, "compile", forbidden)
        torch.cuda.set_sync_debug_mode("error")
        try:
            yield
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == before, "execute allocated device storage"
        finally:
            torch.cuda.set_sync_debug_mode(previous)


@pytest.mark.parametrize("dtype", [cudnn.data_type.HALF, cudnn.data_type.BFLOAT16])
@pytest.mark.parametrize("block_size", [64, 128])
def test_public_plan_replays_complete_knobs_and_current_bindings(monkeypatch, dtype, block_size):
    knobs = {cudnn.knob_type.KERNEL_CFG: 0, cudnn.knob_type.BLOCK_SIZE: block_size}
    graph, engine = build_fixture(monkeypatch, dtype=dtype, knobs=knobs)
    assert graph.get_engine_and_knobs_at_index(0) == (engine.engine_id, knobs)
    assert graph.get_workspace_size() >= 7 * 9 * 2
    for scale in (1, 2):
        pack, expected = bindings(graph, scale=scale)
        workspace = torch.empty(graph.get_workspace_size(), device="cuda", dtype=torch.uint8)
        graph.execute(pack, workspace)
        torch.cuda.synchronize()
        torch.testing.assert_close(list(pack.values())[-1], expected, atol=0, rtol=0)


def test_execute_has_no_allocation_conversion_copy_sync_or_compile(monkeypatch):
    graph, _ = build_fixture(monkeypatch)
    pack, expected = bindings(graph)
    workspace = torch.empty(graph.get_workspace_size(), device="cuda", dtype=torch.uint8)
    graph.execute(pack, workspace)
    with hot_path_detector(monkeypatch):
        for _ in range(3):
            graph.execute(pack, workspace)
    torch.cuda.synchronize()
    torch.testing.assert_close(list(pack.values())[-1], expected, atol=0, rtol=0)


@pytest.mark.parametrize("bad", ["none", "short", "misaligned", "cpu"])
def test_workspace_is_caller_owned_and_checked_before_launch(monkeypatch, bad):
    graph, _ = build_fixture(monkeypatch)
    pack, _ = bindings(graph)
    size = graph.get_workspace_size()
    workspace = None if bad == "none" else torch.empty(size + 128, device="cpu" if bad == "cpu" else "cuda", dtype=torch.uint8)
    if bad == "short":
        workspace = workspace[: size - 1]
    elif bad == "misaligned":
        workspace = workspace[1 : 1 + size]
    plan = graph._compiled_plans[0]
    monkeypatch.setattr(plan, "_launch", lambda *args: pytest.fail("invalid workspace reached launch"))
    with pytest.raises(ValueError, match="workspace|CUDA|cuda"):
        graph.execute(pack, workspace)


@pytest.mark.parametrize("bad", ["stride", "dtype", "short", "override", "null", "unaligned", "cpu"])
def test_fixed_declaration_metadata_declines_before_launch(monkeypatch, bad):
    graph, _ = build_fixture(monkeypatch)
    pack, _ = bindings(graph)
    workspace = torch.empty(graph.get_workspace_size(), device="cuda", dtype=torch.uint8)
    x = next(iter(pack))
    args = {}
    if bad == "stride":
        pack[x] = torch.empty_strided(x.dim, (63, 1, 1, 7), device="cuda", dtype=torch.float16)
    elif bad == "dtype":
        pack[x] = pack[x].to(torch.float32)
    elif bad == "short":
        pack[x] = pack[x][:, :, :1, :]
    elif bad == "override":
        args = dict(override_uids=[x.uid], override_shapes=[list(x.dim)], override_strides=[list(x.stride)])
    elif bad in ("null", "unaligned"):
        pack[x] = 0 if bad == "null" else pack[x].data_ptr() + 1
    elif bad == "cpu":
        pack[x] = pack[x].cpu()
    monkeypatch.setattr(graph._compiled_plans[0], "_launch", lambda *args: pytest.fail("invalid binding reached launch"))
    with pytest.raises(ValueError):
        graph.execute(pack, workspace, **args)


def test_build_compiles_storage_free_declarations(monkeypatch):
    # Initialize context before counting, but forbid allocation/handle ownership
    # through the entire first build, not merely a warmed cache hit.
    torch.cuda.init()
    from cudnn._pygraph import _default_backend_handle

    _default_backend_handle()
    before = torch.cuda.memory_stats()["allocation.all.allocated"]

    def forbidden(*args, **kwargs):
        raise AssertionError("build allocated caller-owned resources")

    with monkeypatch.context() as scoped:
        scoped.setattr(torch, "empty", forbidden)
        scoped.setattr(cudnn, "create_handle", forbidden)
        from cudnn.frost import buffers

        scoped.setattr(buffers.DeviceBuffer, "__init__", forbidden)
        build_fixture(scoped)
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == before


def test_new_plan_reloads_artifact_without_process_memo(monkeypatch, tmp_path):
    import cutlass.cute as cute
    from cudnn.frost import compiled_cache

    monkeypatch.setenv("CUDNN_FRONTEND_COMPILED_CACHE", str(tmp_path))
    monkeypatch.setenv("CUDNN_FRONTEND_COMPILED_CACHE_INPROCESS_MEMO", "0")
    compiled_cache.clear_memo()
    compiled_cache.reset_stats()
    first, _ = build_fixture(monkeypatch)
    assert list(tmp_path.rglob("kernel.o")), "first build must export a real artifact"
    hits = compiled_cache.stats()["hits"]
    monkeypatch.setattr(cute, "compile", lambda *a, **k: pytest.fail("fresh plan recompiled instead of reloading"))
    second, _ = build_fixture(monkeypatch)
    assert compiled_cache.stats()["hits"] > hits
    assert compiled_cache.stats()["memo_hits"] == 0
    pack, expected = bindings(second, scale=2)
    workspace = torch.empty(second.get_workspace_size(), device="cuda", dtype=torch.uint8)
    second.execute(pack, workspace)
    torch.cuda.synchronize()
    torch.testing.assert_close(list(pack.values())[-1], expected, atol=0, rtol=0)


def test_compile_context_is_per_plan_device_and_foreign_launch_declines(monkeypatch):
    from types import SimpleNamespace
    from cudnn.conv.frost import engine_base
    from cudnn.engines.base import ExecutionContext, PlanConfig

    engine = fixture_engine()
    from cudnn.frost import device as device_utils

    calls = []
    monkeypatch.setattr(device_utils, "ambient_device", lambda: 0)
    monkeypatch.setattr(engine_base, "compute_capability", lambda d: (10, 0))
    monkeypatch.setattr(engine, "compile", lambda *a: calls.append(device_utils.current_device()) or (lambda *a: None))
    graph = make_graph(image=(1, 1, 7, 9), weight=(1, 1, 1, 1), padding=(0, 0))
    monkeypatch.setattr(graph, "build_operation_graph", lambda: None)
    graph._plans = [PlanConfig(engine.engine_id)]
    plans = [
        graph._compile_python_plan(0, engine, ExecutionContext(handle=SimpleNamespace(device=SimpleNamespace(ordinal=d)), stream=0))
        for d in (0, 1)
    ]
    assert calls == [0, 1] and device_utils.current_device() == 0
    with device_utils.build_device(1), pytest.raises(ValueError, match="built for cuda:0"):
        plans[0].execute(graph, None, ExecutionContext(stream=0))


def test_override_workloads_decline_and_backend_control_executes(monkeypatch, caller_handle):
    from cudnn.engines import manifest
    from core.graph.test_execute_workspace import test_required_backend_workspace_rejects_null_and_recovers

    graph = make_graph(image=(1, 1, 7, 9), weight=(1, 1, 1, 1), padding=(0, 0), override=True)
    engine = fixture_engine()
    with pytest.raises(NotImplementedError, match="override"):
        engine.check_support(graph)
    # The backend's advertised ALiBi override contract is the positive control.
    # Reuse its bounded storage, real effective-shape change and output checks;
    # ordinary fixed convolution plans do not advertise this capability.
    monkeypatch.setattr(manifest, "engines_for", lambda g: [])
    test_required_backend_workspace_rejects_null_and_recovers("mapping", True, caller_handle)


def test_same_graph_caller_contract_for_backend_and_shared_plan(monkeypatch, caller_handle):
    # The selected implementation changes; the caller's preparation, bindings,
    # workspace and stream handling are the same.
    from cudnn.engines import manifest

    fixture = fixture_engine()
    side = torch.cuda.Stream()
    cudnn_handle = caller_handle
    cudnn.set_stream(cudnn_handle, side.cuda_stream)
    for provider in ("shared", "backend"):
        monkeypatch.setattr(manifest, "engines_for", lambda g: [fixture] if provider == "shared" else [])
        graph = make_graph(image=(1, 1, 7, 9), weight=(1, 1, 1, 1), padding=(0, 0))
        graph._handle = cudnn_handle
        graph.validate()
        graph.build_operation_graph()
        if provider == "shared":
            graph.create_execution_plan(fixture.engine_id, {cudnn.knob_type.KERNEL_CFG: 0, cudnn.knob_type.BLOCK_SIZE: 64})
            graph.select_plan(0)
        else:
            graph.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
        graph.check_support()
        graph.build_plans()
        assert (graph.selected_engine is None) == (provider == "backend")
        for scale in (1, 2):
            pack, expected = bindings(graph, scale=scale)
            workspace = torch.empty(max(graph.get_workspace_size(), 1), device="cuda", dtype=torch.uint8)
            side.wait_stream(torch.cuda.current_stream())
            graph.execute(pack, workspace, handle=cudnn_handle)
            side.synchronize()
            torch.testing.assert_close(list(pack.values())[-1], expected, atol=0, rtol=0)
        # Same changed-input replay and caller-owned resource lifetime.
        capture = torch.cuda.CUDAGraph()
        with torch.cuda.graph(capture, stream=side, capture_error_mode="global"):
            graph.execute(pack, workspace, handle=cudnn_handle)
            gc.collect()
        x, w, y = pack.values()
        x.mul_(2)
        y.fill_(float("nan"))
        capture.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(y, (x.float() * w.float()).to(y.dtype), atol=0, rtol=0)


@pytest.mark.parametrize("stream_kind", ["default", "legacy", "side"])
def test_handle_stream_and_changed_input_global_capture(monkeypatch, stream_kind, caller_handle):
    stream = torch.cuda.default_stream() if stream_kind != "side" else torch.cuda.Stream()
    handle = caller_handle
    cudnn.set_stream(handle, 1 if stream_kind == "legacy" else stream.cuda_stream)
    graph, _ = build_fixture(monkeypatch, handle=handle)
    plan = graph._compiled_plans[0]
    launch = plan._launch

    def on_caller_stream(operands, workspace, raw_stream):
        assert int(raw_stream) == int(handle.stream), "kernel launched on a different stream than the caller"
        return launch(operands, workspace, raw_stream)

    monkeypatch.setattr(plan, "_launch", on_caller_stream)
    pack, expected = bindings(graph)
    workspace = torch.empty(graph.get_workspace_size(), device="cuda", dtype=torch.uint8)
    ambient = torch.cuda.current_stream()
    stream.wait_stream(ambient)
    graph.execute(pack, workspace, handle=handle)
    stream.synchronize()
    torch.testing.assert_close(list(pack.values())[-1], expected, atol=0, rtol=0)
    # Kernel and graph must keep the caller's stream; ExternalStream(0) is a
    # tripwire for a silent ambient/default-stream substitution.
    monkeypatch.setattr(torch.cuda, "ExternalStream", lambda *a, **k: pytest.fail("unnecessary external stream wrapper"))
    capture_stream = torch.cuda.Stream()
    capture_stream.wait_stream(ambient)
    cudnn.set_stream(handle, capture_stream.cuda_stream)
    capture = torch.cuda.CUDAGraph()
    gc.collect()
    with torch.cuda.graph(capture, stream=capture_stream, capture_error_mode="global"):
        graph.execute(pack, workspace, handle=handle)
        gc.collect()
    x, w, y = pack.values()
    x.mul_(2)
    y.fill_(float("nan"))
    capture.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(y, (x.float() * w.float()).to(y.dtype), atol=0, rtol=0)
