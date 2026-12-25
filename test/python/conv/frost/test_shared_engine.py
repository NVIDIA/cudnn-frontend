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


@pytest.fixture(autouse=True)
def shared_engine_lane():
    """Only live shared-engine tests need this lane; gate/host tests stay separate."""
    from cudnn.conv.frost.engine_base import _require_runtime, current_device, compute_capability

    engine = fixture_engine()
    # Gate deployment requirements only. A failing analyzer or selector on a
    # supported lane must fail the tests rather than turn them all into skips.
    try:
        _require_runtime(engine.name)
        cc = compute_capability(current_device())
        _require_runtime(engine.name, cc)
    except NotImplementedError as exc:
        pytest.skip(str(exc))
    sm = cc[0] * 10 + cc[1]
    if sm not in engine.supported_sms:
        pytest.skip(f"{engine.name}: unsupported SM{sm}")


@pytest.fixture
def caller_handle(cudnn_handle):
    previous = cudnn.get_stream(cudnn_handle)
    try:
        yield cudnn_handle
    finally:
        cudnn.set_stream(cudnn_handle, previous)


@contextmanager
def resource_detector(monkeypatch, *, phase="execute"):
    """Rules 1–4/8 at both resource boundaries, including raw CUDA APIs."""
    import cutlass.cute as cute

    def forbidden(*args, **kwargs):
        raise AssertionError(f"{phase} attempted allocation, copy, conversion, synchronization or compilation")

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
        from cudnn.frost import buffers

        scoped.setattr(buffers.DeviceBuffer, "__init__", forbidden)
        scoped.setattr(cudnn, "create_handle", forbidden)

        for module, names in (
            (
                driver,
                (
                    "cuCtxSynchronize",
                    "cuStreamSynchronize",
                    "cuEventSynchronize",
                    "cuMemcpyDtoH",
                    "cuMemcpyDtoHAsync",
                    "cuMemAlloc",
                    "cuMemAllocAsync",
                    "cuMemAllocManaged",
                    "cuMemAllocPitch",
                    "cuMemCreate",
                    "cuMemFree",
                    "cuMemFreeAsync",
                ),
            ),
            (
                runtime,
                (
                    "cudaDeviceSynchronize",
                    "cudaStreamSynchronize",
                    "cudaEventSynchronize",
                    "cudaMemcpy",
                    "cudaMemcpyAsync",
                    "cudaMalloc",
                    "cudaMallocAsync",
                    "cudaMallocManaged",
                    "cudaFree",
                    "cudaFreeAsync",
                ),
            ),
        ):
            for method in names:
                if hasattr(module, method):
                    scoped.setattr(module, method, forbidden)
        if phase == "execute":
            from cudnn.frost import compiled_cache
            import shared_test_kernel

            scoped.setattr(cute, "compile", forbidden)
            scoped.setattr(compiled_cache, "compile_cached", forbidden)
            scoped.setattr(shared_test_kernel, "compile_cached", forbidden)
            scoped.setattr(shared_test_kernel, "compile_fixture", forbidden)
        torch.cuda.set_sync_debug_mode("error")
        try:
            yield
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == before, f"{phase} allocated device storage"
        finally:
            torch.cuda.set_sync_debug_mode(previous)


@pytest.mark.parametrize("dtype", [cudnn.data_type.HALF, cudnn.data_type.BFLOAT16])
@pytest.mark.parametrize("block_size", [64, 128])
def test_public_plan_replays_complete_knobs_and_current_bindings(monkeypatch, dtype, block_size):
    import shared_test_kernel

    blocks = []
    compile_cached = shared_test_kernel.compile_cached

    def observe_compilation(*args, **kwargs):
        # Inspect the actual host specialization argument even on a cache hit.
        blocks.append(args[6])
        return compile_cached(*args, **kwargs)

    monkeypatch.setattr(shared_test_kernel, "compile_cached", observe_compilation)
    knobs = {cudnn.knob_type.KERNEL_CFG: 0, cudnn.knob_type.BLOCK_SIZE: block_size}
    graph, engine = build_fixture(monkeypatch, dtype=dtype, knobs=knobs)
    assert blocks == [block_size], "build ignored pinned knobs at the compiler boundary"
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
    with resource_detector(monkeypatch):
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


@pytest.mark.parametrize("alias", ["image", "weight", "output", "disjoint"])
def test_workspace_byte_ranges_reject_operand_overlap(monkeypatch, alias):
    graph, _ = build_fixture(monkeypatch)
    pack, _ = bindings(graph)
    storage = torch.full((4096,), 17, device="cuda", dtype=torch.uint8)
    half = storage.view(torch.float16)
    offsets = (0, 256, 512)
    for (tensor, original), offset in zip(list(pack.items()), offsets):
        view = torch.as_strided(half, tensor.dim, tensor.stride, offset)
        view.copy_(original)
        pack[tensor] = view
    ws_offset = {"image": 0, "weight": 512, "output": 1024, "disjoint": 2048}[alias]
    workspace = storage[ws_offset : ws_offset + graph.get_workspace_size()]
    before = storage.clone()
    if alias != "disjoint":
        monkeypatch.setattr(graph._compiled_plans[0], "_launch", lambda *a: pytest.fail("overlapping workspace reached launch"))
        with pytest.raises(ValueError, match="workspace.*overlap"):
            graph.execute(pack, workspace)
        torch.testing.assert_close(storage, before, atol=0, rtol=0)
    else:
        graph.execute(pack, workspace)
        torch.cuda.synchronize()
        x, w, y = pack.values()
        torch.testing.assert_close(y, (x.float() * w.float()).to(y.dtype), atol=0, rtol=0)


@pytest.mark.parametrize("alias", ["bias", "residual", "disjoint"])
def test_epilogue_bindings_and_caller_scratch_reach_the_compiler_contract(monkeypatch, alias):
    from cudnn.conv.frost.selector import FamilySelector
    from cudnn.engines import manifest

    engine = fixture_engine()
    engine.selector = FamilySelector(engine.selector.schema, engine.selector.choose, lambda f, c: True)
    launches = []

    def compile_recording(facts, config, layout):
        offset = layout.add(256)

        def record(operands, workspace, stream):
            launches.append(([operand.data_ptr() for operand in operands], workspace.view(offset, "float32", (64,)).data_ptr()))

        return record

    # A launch recorder isolates the shared binding contract from device math.
    monkeypatch.setattr(engine, "compile", compile_recording)
    monkeypatch.setattr(manifest, "engines_for", lambda g: [engine])
    graph = make_graph(suffix=("bias", "residual", "relu"))
    graph.create_execution_plan(engine.engine_id, {cudnn.knob_type.KERNEL_CFG: 0, cudnn.knob_type.BLOCK_SIZE: 64})
    graph.select_plan(0)
    graph.check_support()
    graph.build_plans()
    plan = graph._compiled_plans[0]
    assert graph.get_workspace_size() == 256
    storage = torch.full((32768,), 17, device="cuda", dtype=torch.uint8)
    pack = {graph.tensors[t.name]: torch.as_strided(storage.view(torch.float16), t.dim, t.stride, i * 2048) for i, t in enumerate(plan.facts.bindings)}
    offset = {"bias": 8192, "residual": 12288, "disjoint": 24576}[alias]
    workspace = storage[offset : offset + graph.get_workspace_size()]
    before = storage.clone()
    if alias == "disjoint":
        graph.execute(pack, workspace)
        assert launches == [([value.data_ptr() for value in pack.values()], workspace.data_ptr())]
    else:
        with pytest.raises(ValueError, match=f"workspace overlaps {alias}"):
            graph.execute(pack, workspace)
        assert not launches
    torch.testing.assert_close(storage, before, atol=0, rtol=0)


@pytest.mark.parametrize("prepare_bog", [False, True])
@pytest.mark.parametrize("binding_layout", ["declared", "contiguous_singletons"])
def test_explicit_replay_infers_layout_through_same_public_calls(monkeypatch, caller_handle, prepare_bog, binding_layout):
    from cudnn.engines import manifest

    cudnn.set_stream(caller_handle, torch.cuda.current_stream().cuda_stream)
    fixture = fixture_engine()

    def user_graph():
        graph = cudnn.pygraph(
            handle=caller_handle, io_data_type=cudnn.data_type.HALF, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT
        )
        x = graph.tensor(dim=(1, 1, 7, 9), stride=(63, 1, 9, 1), name="image")
        w = graph.tensor(dim=(1, 1, 1, 1), stride=(1, 1, 1, 1), name="weight")
        graph.conv_fprop(x, w, padding=(0, 0), stride=(1, 1), dilation=(1, 1)).set_output(True).set_data_type(cudnn.data_type.HALF)
        return graph

    monkeypatch.setattr(manifest, "engines_for", lambda g: [])
    reference = user_graph()
    reference.validate()
    reference.build_operation_graph()
    reference.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    backend_pin = reference.get_engine_and_knobs_at_index(0)
    for provider in ("backend", "shared"):
        monkeypatch.setattr(manifest, "engines_for", lambda g: [fixture] if provider == "shared" else [])
        graph = user_graph()
        graph.validate()
        if prepare_bog:
            graph.build_operation_graph()
        # A direct fact lookup must not poison support with provisional layouts.
        from cudnn.conv.frost.fprop_heuristics import analyze_facts as analyze

        graph._facts_for(analyze)
        pin = (fixture.engine_id, {cudnn.knob_type.KERNEL_CFG: 0, cudnn.knob_type.BLOCK_SIZE: 128}) if provider == "shared" else backend_pin
        graph.create_execution_plan(*pin)
        graph._facts_for(analyze)
        graph.select_plan(0)
        graph.check_support()
        graph.build_plans()
        pack, expected = bindings(graph)
        workspace = torch.empty(max(graph.get_workspace_size(), 1), device="cuda", dtype=torch.uint8)
        if binding_layout == "contiguous_singletons":
            pack = {tensor: torch.empty(tensor.dim, device="cuda", dtype=value.dtype).copy_(value) for tensor, value in pack.items()}
        graph.execute(pack, workspace, handle=caller_handle)
        torch.cuda.synchronize()
        torch.testing.assert_close(list(pack.values())[-1], expected, atol=0, rtol=0)


@pytest.mark.parametrize("inference", ["family", "public_bog", "backend_pin"])
def test_multichannel_support_refreshes_facts_after_any_public_layout_inference(monkeypatch, caller_handle, inference):
    from cudnn.conv.frost.fprop_heuristics import analyze_facts as analyze
    from cudnn.conv.frost.selector import FamilySelector
    from cudnn.engines import manifest
    from shared_engine_utils import channels_last

    engine = fixture_engine()
    engine.selector = FamilySelector(engine.selector.schema, engine.selector.choose, lambda facts, config: True)

    def user_graph():
        graph = cudnn.pygraph(
            handle=caller_handle, io_data_type=cudnn.data_type.HALF, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT
        )
        x = graph.tensor(dim=(1, 4, 7, 9), stride=channels_last((1, 4, 7, 9)), name="image")
        w = graph.tensor(dim=(8, 4, 1, 1), stride=channels_last((8, 4, 1, 1)), name="weight")
        y = graph.conv_fprop(x, w, padding=(0, 0), stride=(1, 1), dilation=(1, 1))
        y.set_output(True).set_data_type(cudnn.data_type.HALF)
        return graph, y

    monkeypatch.setattr(manifest, "engines_for", lambda graph: [])
    reference, _ = user_graph()
    reference.validate()
    reference.build_operation_graph()
    reference.create_execution_plans([cudnn.heur_mode.A])
    # A newer backend can expose knobs this FE cannot represent. Choose a
    # complete replayable config, rather than tying layout coverage to rank 0.
    backend_pins = [reference.get_engine_and_knobs_at_index(i) for i in range(reference.get_execution_plan_count())]
    backend_pin = next((pin for pin in backend_pins if cudnn.knob_type.NOT_SET not in pin[1]), None)
    assert backend_pin is not None, "No backend config has fully representable knobs"
    monkeypatch.setattr(manifest, "engines_for", lambda graph: [engine])
    graph, y = user_graph()
    graph.validate()
    graph.create_execution_plan(engine.engine_id, None)
    # Cache provisional 2D declarations before any shared engine support.
    stale = graph._facts_for(analyze)
    assert stale.conv2d is None and "channels-last" in stale.reason
    if inference == "public_bog":
        graph.build_operation_graph()
    elif inference == "backend_pin":
        graph.create_execution_plan(*backend_pin)
    graph.select_plan(0)
    graph.check_support()
    current = graph._facts_for(analyze).require_2d()
    assert current.output.dim == (1, 8, 7, 9)
    assert current.output.stride == tuple(y.stride) == channels_last((1, 8, 7, 9))
    # Support/build reads share the final snapshot once inference is complete.
    cached = graph._facts_for(analyze)
    graph.check_support()
    assert graph._facts_for(analyze) is cached


@pytest.mark.parametrize("planning", ["automatic", "explicit"])
def test_backend_operation_graph_decline_preserves_shared_public_plan(monkeypatch, caller_handle, planning):
    from cudnn.engines import manifest

    engine = fixture_engine()
    original = manifest.engine_for_id
    monkeypatch.setattr(manifest, "engines_for", lambda graph: [engine])
    monkeypatch.setattr(manifest, "engine_for_id", lambda engine_id: engine if engine_id == engine.engine_id else original(engine_id))
    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    graph = make_graph(image=(1, 1, 7, 9), weight=(1, 1, 1, 1), padding=(0, 0))
    graph._handle = caller_handle
    graph.validate()
    inner = graph._lowered_graph
    attempted = []

    class DecliningBackend:
        def build_operation_graph(self):
            attempted.append(True)
            raise RuntimeError("injected backend operation graph decline")

        def __getattr__(self, name):
            return getattr(inner, name)

    graph._lowered_graph = DecliningBackend()
    if planning == "automatic":
        graph.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
        index = next(i for i in range(graph.get_execution_plan_count()) if graph.get_engine_and_knobs_at_index(i)[0] == engine.engine_id)
    else:
        graph.create_execution_plan(engine.engine_id, None)
        index = 0
    graph.select_plan(index)
    graph.check_support()
    graph.build_plans()
    assert attempted, "fault injection must reach backend operation-graph build"
    assert "injected backend operation graph decline" in str(graph._backend_declined)
    pack, expected = bindings(graph)
    workspace = torch.empty(graph.get_workspace_size(), device="cuda", dtype=torch.uint8)
    cudnn.set_stream(caller_handle, torch.cuda.current_stream().cuda_stream)
    graph.execute(pack, workspace, handle=caller_handle)
    torch.cuda.synchronize()
    torch.testing.assert_close(list(pack.values())[-1], expected, atol=0, rtol=0)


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
    reason = {
        "stride": "declared shape, strides and dtype",
        "dtype": "declared shape, strides and dtype",
        "short": "storage is smaller",
        "override": "override",
        "null": "nonnull",
        "unaligned": "aligned",
        "cpu": "CUDA storage",
    }[bad]
    with pytest.raises(ValueError, match=reason):
        graph.execute(pack, workspace, **args)


def test_short_observed_storage_is_checked_with_valid_geometry(monkeypatch):
    from cudnn.engines.base import VariantPack

    graph, _ = build_fixture(monkeypatch)
    pack, _ = bindings(graph)
    workspace = torch.empty(graph.get_workspace_size(), device="cuda", dtype=torch.uint8)
    x = next(iter(pack))
    observed_bytes = VariantPack.observed_bytes

    def short_span(self, index):
        return prod(x.dim) * 2 - 1 if self.uids[index] == x.uid else observed_bytes(self, index)

    # Change only the observation, keeping current pointers/shape/strides/dtype
    # valid and safely backed. Interception prevents any invalid launch.
    monkeypatch.setattr(VariantPack, "observed_bytes", short_span)
    monkeypatch.setattr(graph._compiled_plans[0], "_launch", lambda *a: pytest.fail("short observed span reached launch"))
    with pytest.raises(ValueError, match="image storage is smaller"):
        graph.execute(pack, workspace)


def test_build_compiles_storage_free_declarations(monkeypatch, tmp_path):
    # Initialize context before counting, but forbid allocation/handle ownership
    # through the entire first build, not merely a warmed cache hit.
    torch.cuda.init()
    from cudnn._pygraph import _default_backend_handle

    _default_backend_handle()
    monkeypatch.setenv("CUDNN_FRONTEND_COMPILED_CACHE", str(tmp_path))
    monkeypatch.setenv("CUDNN_FRONTEND_COMPILED_CACHE_INPROCESS_MEMO", "0")
    with resource_detector(monkeypatch, phase="build"):
        build_fixture(monkeypatch)


def test_first_lazy_build_and_execute_are_safe_under_global_capture(monkeypatch, caller_handle, tmp_path):
    from cudnn.engines import manifest
    from cudnn.frost.workspace import WorkspaceLayout

    monkeypatch.setenv("CUDNN_FRONTEND_COMPILED_CACHE", str(tmp_path))
    monkeypatch.setenv("CUDNN_FRONTEND_COMPILED_CACHE_INPROCESS_MEMO", "0")
    engine = fixture_engine()
    builds = []
    compile_family = engine.compile

    def record_first_build(*args):
        assert torch.cuda.is_current_stream_capturing(), "the lazy build ran before capture"
        builds.append(True)
        return compile_family(*args)

    monkeypatch.setattr(engine, "compile", record_first_build)
    monkeypatch.setattr(manifest, "engines_for", lambda g: [engine])
    graph = make_graph(image=(1, 1, 5, 13), weight=(1, 1, 1, 1), padding=(0, 0))
    graph._handle = caller_handle
    graph.create_execution_plan(engine.engine_id, {cudnn.knob_type.KERNEL_CFG: 0, cudnn.knob_type.BLOCK_SIZE: 128})
    graph.select_plan(0)
    graph.check_support()
    pack, expected = bindings(graph)
    layout = WorkspaceLayout()
    layout.add(5 * 13 * 2)
    workspace = torch.empty(layout.size, device="cuda", dtype=torch.uint8)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    cudnn.set_stream(caller_handle, side.cuda_stream)
    capture = torch.cuda.CUDAGraph()
    try:
        assert not builds
        with torch.cuda.graph(capture, stream=side, capture_error_mode="global"):
            with resource_detector(monkeypatch, phase="build"):
                graph.execute(pack, workspace, handle=caller_handle)
        assert builds == [True]
        capture.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(list(pack.values())[-1], expected, atol=0, rtol=0)
        x, w, y = pack.values()
        x.mul_(2)
        y.fill_(float("nan"))
        capture.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(y, (x.float() * w.float()).to(y.dtype), atol=0, rtol=0)
    finally:
        capture.reset()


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


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires at least two CUDA devices")
def test_compile_context_is_per_plan_device_and_foreign_launch_declines(monkeypatch):
    from types import SimpleNamespace
    from cudnn.conv.frost import engine_base
    from cudnn.engines.base import ExecutionContext, PlanConfig

    engine = fixture_engine()
    from cudnn.frost import device as device_utils

    calls = []
    monkeypatch.setattr("cudnn._device.execution_partition", lambda stream, ordinal: None)
    monkeypatch.setattr(device_utils, "ambient_device", lambda: 0)
    monkeypatch.setattr(engine_base, "compute_capability", lambda d: (10, 0))
    monkeypatch.setattr("cudnn.frost.device.compute_capability", lambda d: (10, 0))
    monkeypatch.setattr(engine, "compile", lambda *a: calls.append(device_utils.current_device()) or (lambda *a: None))
    graph = make_graph(image=(1, 1, 7, 9), weight=(1, 1, 1, 1), padding=(0, 0))
    monkeypatch.setattr(graph, "build_operation_graph", lambda: None)
    graph._plans = [PlanConfig(engine.engine_id)]
    plans = [graph._compile_python_plan(0, engine, ExecutionContext(handle=SimpleNamespace(device=SimpleNamespace(ordinal=d)), stream=0)) for d in (0, 1)]
    assert calls == [0, 1] and device_utils.current_device() == 0
    with device_utils.build_device(1), pytest.raises(ValueError, match="built for cuda:0"):
        plans[0].execute(graph, None, ExecutionContext(stream=0))


def test_override_workloads_decline_and_backend_control_executes(monkeypatch, caller_handle):
    from cudnn.engines import manifest

    cudnn.set_stream(caller_handle, torch.cuda.current_stream().cuda_stream)
    graph = make_graph(image=(1, 1, 7, 9), weight=(1, 1, 1, 1), padding=(0, 0), override=True)
    engine = fixture_engine()
    with pytest.raises(NotImplementedError, match="override"):
        engine.check_support(graph)
    # Use this convolution's fixed declaration as the positive backend control.
    # Backend override capability is tested separately by the core graph suite;
    # accepting a fixed conv does not promise dynamic convolution support.
    monkeypatch.setattr(manifest, "engines_for", lambda g: [])
    control = make_graph(image=(1, 1, 7, 9), weight=(1, 1, 1, 1), padding=(0, 0))
    control._handle = caller_handle
    control.validate()
    control.build_operation_graph()
    control.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    control.check_support()
    control.build_plans()
    assert control.selected_engine is None
    for scale in (1, 2):
        pack, expected = bindings(control, scale=scale)
        workspace = torch.empty(max(control.get_workspace_size(), 1), device="cuda", dtype=torch.uint8)
        control.execute(pack, workspace, handle=caller_handle)
        torch.cuda.synchronize()
        torch.testing.assert_close(list(pack.values())[-1], expected, atol=0, rtol=0)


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
        try:
            with torch.cuda.graph(capture, stream=side, capture_error_mode="global"):
                graph.execute(pack, workspace, handle=cudnn_handle)
                gc.collect()
            x, w, y = pack.values()
            x.mul_(2)
            y.fill_(float("nan"))
            capture.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(y, (x.float() * w.float()).to(y.dtype), atol=0, rtol=0)
        finally:
            capture.reset()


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
    monkeypatch.setattr(torch.cuda, "ExternalStream", lambda *a, **k: pytest.fail("unnecessary external stream wrapper"))
    graph.execute(pack, workspace, handle=handle)
    stream.synchronize()
    torch.testing.assert_close(list(pack.values())[-1], expected, atol=0, rtol=0)
    # Kernel and graph must keep the caller's stream; ExternalStream(0) is a
    # tripwire for a silent ambient/default-stream substitution.
    capture_stream = torch.cuda.Stream()
    capture_stream.wait_stream(ambient)
    cudnn.set_stream(handle, capture_stream.cuda_stream)
    capture = torch.cuda.CUDAGraph()
    gc.collect()
    try:
        with torch.cuda.graph(capture, stream=capture_stream, capture_error_mode="global"):
            graph.execute(pack, workspace, handle=handle)
            gc.collect()
        x, w, y = pack.values()
        x.mul_(2)
        y.fill_(float("nan"))
        capture.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(y, (x.float() * w.float()).to(y.dtype), atol=0, rtol=0)
    finally:
        capture.reset()
