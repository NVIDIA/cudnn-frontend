# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from math import prod
import warnings
import pytest
import torch
import cudnn
from small_dense_test_utils import FAMILY, knobs_for, kernel_spec, bindings, build_small_dense, check, require_config, small_dense_runtime, workspace
from small_dense_test_utils import config_id, TREE_ROWS16_LOAD4, SPLIT16_LOAD1, SPLIT8_LOAD2
from test_shared_engine import resource_detector
from conv_family_test_utils import assert_resource_contract, assert_capture_replay, assert_aligned_binding, assert_persistent_reload
from conv_family_test_utils import assert_context_rejected, assert_handleless_replay, assert_resolved_stream

pytestmark = pytest.mark.L0


@pytest.mark.parametrize("config", [TREE_ROWS16_LOAD4, SPLIT16_LOAD1, SPLIT8_LOAD2], ids=config_id)
def test_caller_storage_and_resource_contract(monkeypatch, cudnn_handle, small_dense_runtime, config):
    require_config(config)
    graph = assert_resource_contract(
        FAMILY, monkeypatch, cudnn_handle, build_kwargs=dict(knobs=knobs_for(config), suffix=("bias", "residual", "relu")), poisons=(0, 255), seed=2088003
    )
    assert (graph.get_workspace_size() > 0) == (kernel_spec(config)[0] == "implicit_gemm_split_k")


@pytest.mark.parametrize("raw_default", [False, True])
def test_split_capture_rebind_and_stream(monkeypatch, cudnn_handle, small_dense_runtime, raw_default):
    assert_capture_replay(
        FAMILY,
        monkeypatch,
        cudnn_handle,
        raw_default,
        build_kwargs=dict(handle=cudnn_handle, knobs=knobs_for(SPLIT16_LOAD1), suffix=("bias", "residual", "relu")),
        seeds=(2088009, 2088011, 2088017),
    )


@pytest.mark.parametrize("stream", [None, 0, 17])
def test_plan_requires_a_resolved_stream(stream):
    assert_resolved_stream(FAMILY, stream)


def test_graph_rejects_unused_context_before_launch(monkeypatch, small_dense_runtime):
    assert_context_rejected(FAMILY, monkeypatch, build_kwargs=dict(knobs=knobs_for(SPLIT16_LOAD1)))


def test_handleless_graph_uses_current_stream_and_replays_new_inputs(monkeypatch, small_dense_runtime):
    assert_handleless_replay(FAMILY, monkeypatch, build_kwargs=dict(knobs=knobs_for(SPLIT16_LOAD1)), seeds=(2088009, 2088011))


@pytest.mark.parametrize("invalid", ["missing", "short", "unaligned", "overlap"])
def test_invalid_scratch_rejects_before_any_write(monkeypatch, cudnn_handle, small_dense_runtime, invalid):
    graph = build_small_dense(monkeypatch, handle=cudnn_handle, suffix=("bias", "residual"))
    pack, _ = bindings(graph)
    size = graph.get_workspace_size()
    assert size > 0
    backing = torch.full((size + 128,), 173, dtype=torch.uint8, device="cuda")
    if invalid == "missing":
        scratch = None
    elif invalid == "short":
        scratch = backing[: size - 1]
    elif invalid == "unaligned":
        scratch = backing[1 : size + 1]
    else:
        output = list(pack)[-1]
        storage = torch.full((size + 2 * prod(output.dim),), 173, dtype=torch.uint8, device="cuda")
        backing = storage
        pack[output] = storage[: 2 * prod(output.dim)].view(list(pack.values())[-1].dtype).as_strided(output.dim, output.stride)
        scratch = storage[:size]
    before = {tensor: value.clone() for tensor, value in pack.items()}
    before_scratch = backing.clone()
    with pytest.raises(ValueError, match="workspace"):
        graph.execute(pack, scratch, handle=cudnn_handle)
    assert torch.equal(backing, before_scratch)
    for tensor, value in pack.items():
        assert torch.equal(value.view(torch.int16), before[tensor].view(torch.int16))


@pytest.mark.parametrize("slot", range(5))
def test_all_operands_validate_before_launch(monkeypatch, cudnn_handle, small_dense_runtime, slot):
    assert_aligned_binding(
        FAMILY, monkeypatch, cudnn_handle, slot, build_kwargs=dict(handle=cudnn_handle, knobs=knobs_for(SPLIT16_LOAD1), suffix=("bias", "residual"))
    )


def test_persistent_split_artifact_reloads(monkeypatch, cudnn_handle, small_dense_runtime, tmp_path):
    assert_persistent_reload(FAMILY, monkeypatch, cudnn_handle, tmp_path, build_kwargs=dict(knobs=knobs_for(SPLIT8_LOAD2), h=11, w=13, suffix=("bias", "relu")))


@pytest.mark.parametrize("reverse", [False, True], ids=["forward", "reverse"])
def test_cache_separates_config_geometry_suffix_and_pipeline(monkeypatch, cudnn_handle, small_dense_runtime, tmp_path, reverse):
    from cudnn.frost import compiled_cache
    import cutlass.cute as cute

    monkeypatch.setenv("CUDNN_FRONTEND_COMPILED_CACHE_INPROCESS_MEMO", "0")
    monkeypatch.setenv("CUDNN_FRONTEND_COMPILED_CACHE", str(tmp_path))
    compiled_cache.reset_stats()
    base = dict(config=SPLIT16_LOAD1, ci=64, r=3, pad=1, h=7, w=9, suffix=("bias", "residual"))
    cases = [base, dict(base, config=SPLIT8_LOAD2), dict(base, h=9, w=7), dict(base, suffix=("bias", "residual", "relu"))]
    if torch.cuda.get_device_capability() != (9, 0):
        cases.append(dict(base, config=TREE_ROWS16_LOAD4))
    if reverse:
        cases.reverse()

    def execute(case):
        graph = build_small_dense(monkeypatch, handle=cudnn_handle, **case)
        pack, expected = bindings(graph)
        graph.execute(pack, workspace(graph), handle=cudnn_handle)
        check(list(pack.values())[-1], expected)

    for case in cases:
        misses = compiled_cache.stats()["misses"]
        execute(case)
        assert compiled_cache.stats()["misses"] > misses, "different declaration reused an incompatible artifact"
    assert compiled_cache.stats()["export_failed"] == 0
    monkeypatch.setattr(cute, "compile", lambda *a, **k: pytest.fail("saved artifact was not reused"))
    for case in reversed(cases):
        hits = compiled_cache.stats()["hits"]
        execute(case)
        assert compiled_cache.stats()["hits"] > hits


@pytest.mark.parametrize("config", [TREE_ROWS16_LOAD4, SPLIT16_LOAD1], ids=config_id)
def test_cold_build_and_first_execute_inside_capture(monkeypatch, cudnn_handle, small_dense_runtime, tmp_path, config):
    from cudnn.conv.frost.small_dense_engine import ConvSmallDenseEngine
    from small_dense_test_utils import declarations, graph_for, knobs_for

    require_config(config)
    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    monkeypatch.setenv("CUDNN_FRONTEND_COMPILED_CACHE_INPROCESS_MEMO", "0")
    monkeypatch.setenv("CUDNN_FRONTEND_COMPILED_CACHE", str(tmp_path))
    compile_family, builds = ConvSmallDenseEngine.compile, []

    def captured_compile(self, *args):
        assert torch.cuda.is_current_stream_capturing(), "first build happened before capture"
        builds.append(True)
        return compile_family(self, *args)

    monkeypatch.setattr(ConvSmallDenseEngine, "compile", captured_compile)
    graph = graph_for(suffix=("bias", "residual", "relu"))
    graph._handle = cudnn_handle
    graph.create_execution_plan(20802, knobs_for(config))
    graph.select_plan(0)
    graph.check_support()
    pack, expected = bindings(graph)
    # Allocate the exact split-K FP32 partial capacity before a plan exists.
    size = 4 * config.get("split") * prod(declarations(graph)[-1].dim) if kernel_spec(config)[0] == "implicit_gemm_split_k" else 0
    size = ((size + 127) // 128) * 128
    scratch = torch.full((size,), 255, device="cuda", dtype=torch.uint8) if size else None
    current, side = torch.cuda.current_stream(), torch.cuda.Stream()
    side.wait_stream(current)
    cudnn.set_stream(cudnn_handle, side.cuda_stream)
    captured = torch.cuda.CUDAGraph()
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*CUDA Graph is empty.*")
            with torch.cuda.graph(captured, stream=side, capture_error_mode="global"):
                with resource_detector(monkeypatch, phase="build"):
                    graph.execute(pack, scratch, handle=cudnn_handle)
        assert builds == [True]
        assert graph.get_workspace_size() == size
        captured.replay()
        check(list(pack.values())[-1], expected)
        fresh, expected = bindings(graph, seed=2088023)
        for old, new in zip(pack.values(), fresh.values()):
            old.copy_(new)
        captured.replay()
        check(list(pack.values())[-1], expected)
    finally:
        captured.reset()


@pytest.mark.parametrize("name", ["image", "weight", "bias", "residual"])
def test_output_partial_input_overlap_rejects_before_writes(monkeypatch, cudnn_handle, small_dense_runtime, name):
    graph = build_small_dense(monkeypatch, handle=cudnn_handle, suffix=("bias", "residual"))
    pack, _ = bindings(graph)
    tensor = next(t for t in pack if t.name == name)
    output = list(pack)[-1]
    # Both bindings have valid aligned declarations and ample storage. Their
    # ranges overlap by a nonzero offset, so equality-only pointer guards fail.
    storage = torch.full((max(prod(tensor.dim), prod(output.dim) + 8),), 0.25, device="cuda", dtype=pack[output].dtype)
    pack[tensor] = storage.as_strided(tensor.dim, tensor.stride)
    pack[output] = storage.as_strided(output.dim, output.stride, storage_offset=8)
    scratch = workspace(graph)
    before_scratch = scratch.clone()
    before = {t: value.clone() for t, value in pack.items()}
    with pytest.raises(ValueError, match="output.*overlap"):
        graph.execute(pack, scratch, handle=cudnn_handle)
    assert torch.equal(scratch, before_scratch)
    for tensor, value in pack.items():
        assert torch.equal(value.view(torch.int16), before[tensor].view(torch.int16))
