# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Plain depthwise fprop: immutable X/W, one Y, no saved state or backward.

Pin conv_depthwise through the public graph plan API. There is no separate
determinism mode. FP32 spatial references and raw-byte comparisons are separate.
"""

import math

import cudnn
import pytest
import torch

from depthwise_test_utils import assignments, bindings, build_depthwise, check, graph_for
from determinism_utils import assert_bitwise, assert_golden, assert_replays, snapshot

CONFIGS = list(assignments())
VARIANTS = [CONFIGS[i] for i in (0, 24, 48, 52)]
DTYPES = [cudnn.data_type.HALF, cudnn.data_type.BFLOAT16]
GEOMETRIES = [(3, 1, 1), (3, 2, 0), (5, 1, 2), (5, 2, 1)]


def config_id(knobs):
    if knobs is None:
        return "auto"
    return "-".join(f"{key.name.lower()}{value}" for key, value in knobs.items())


@pytest.fixture
def depthwise_runtime(cudnn_handle):
    from cudnn.conv.frost.engine_base import _require_runtime

    cc = torch.cuda.get_device_capability()
    if cc not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip(f"depthwise requires SM100/103/107, got {cc}")
    try:
        _require_runtime("conv_depthwise", cc)
    except NotImplementedError as exc:
        pytest.skip(str(exc))
    from cudnn.conv.frost.depthwise_engine import dsl_compiler_error

    error = dsl_compiler_error(cc)
    if error:
        pytest.skip(error)
    previous = cudnn.get_stream(cudnn_handle)
    try:
        cudnn.set_stream(cudnn_handle, torch.cuda.current_stream().cuda_stream)
        yield
    finally:
        cudnn.set_stream(cudnn_handle, previous)


def _plan(monkeypatch, handle, knobs, **geometry):
    graph = build_depthwise(monkeypatch, handle=handle, knobs=knobs, **geometry)
    if knobs is not None:
        assert graph.get_engine_and_knobs_at_index(0)[1] == knobs
    return graph


def _run(graph, handle, x, w, reference):
    tensors = sorted((t for t in graph.tensors.values() if not t.is_virtual), key=lambda t: t.uid)
    before = snapshot({"x": x, "w": w})
    y = torch.empty_strided(tensors[-1].dim, tensors[-1].stride, device=x.device, dtype=x.dtype).fill_(float("nan"))
    graph.execute(dict(zip(tensors, (x, w, y))), None, handle=handle)
    check(y, reference)
    assert_bitwise({"x": x, "w": w}, before, "input immutability")
    return {"y": y}


def _replay(monkeypatch, handle, knobs, dtype, **geometry):
    graph = _plan(monkeypatch, handle, knobs, dtype=dtype, **geometry)
    pack, reference = bindings(graph)
    x, w, _ = pack.values()
    output = assert_replays(lambda: _run(graph, handle, x, w, reference), repeats=8)
    return graph, {"x": x, "w": w}, output, reference


@pytest.mark.L1
@pytest.mark.parametrize("knobs", CONFIGS, ids=config_id)
@pytest.mark.parametrize("dtype", DTYPES, ids=["fprop-fp16", "fprop-bf16"])
def test_every_config_replays(monkeypatch, cudnn_handle, depthwise_runtime, knobs, dtype):
    _replay(monkeypatch, cudnn_handle, knobs, dtype, n=2, c=32, h=9, w=11)


@pytest.mark.L0
@pytest.mark.parametrize("dtype", DTYPES, ids=["fprop-fp16", "fprop-bf16"])
def test_variants_are_byte_equal(monkeypatch, cudnn_handle, depthwise_runtime, dtype):
    graph = _plan(monkeypatch, cudnn_handle, VARIANTS[0], dtype=dtype, n=2, c=32, h=9, w=11)
    pack, reference = bindings(graph)
    x, w, _ = pack.values()
    expected = snapshot(_run(graph, cudnn_handle, x, w, reference))
    for knobs in VARIANTS[1:]:
        graph = _plan(monkeypatch, cudnn_handle, knobs, dtype=dtype, n=2, c=32, h=9, w=11)
        actual = snapshot(_run(graph, cudnn_handle, x, w, reference))
        assert_bitwise(actual, expected, "depthwise variant equality")


def _batch_checks(monkeypatch, handle, knobs, dtype, geometry, c=32):
    r, stride, pad = geometry
    shape = dict(c=c, h=9, w=11, r=r, stride=stride, pad=pad, dtype=dtype)
    # Generate once on CPU, cast once. Every layout preserves these exact bytes.
    graph = _plan(monkeypatch, handle, knobs, n=32, **shape)
    pack, reference = bindings(graph)
    pool, w, _ = pack.values()
    original = snapshot({"x": pool, "w": w})
    plans = {32: graph}

    def run(indices, changed_neighbors=False):
        if len(indices) not in plans:
            plans[len(indices)] = _plan(monkeypatch, handle, knobs, n=len(indices), **shape)
        x = pool[indices].contiguous(memory_format=torch.channels_last)
        expected = reference[indices].clone()
        if changed_neighbors:
            # Sign reversal preserves magnitudes and the target's exact bytes.
            x[1:].neg_()
            expected[1:].neg_()
        result = snapshot(_run(plans[len(indices)], handle, x, w, expected))
        assert_bitwise({"x": pool, "w": w}, original, "source pool immutability")
        return result

    alone = run([0])
    for indices in ([0, 1], [0, 1, 2, 3], list(range(32)), [3, 2, 1, 0], [0, 1, 0, 2]):
        actual = run(indices)
        for position, source in enumerate(indices):
            if source == 0:
                assert_bitwise({"y": actual["y"][position : position + 1]}, alone, f"batch {indices}, target {position}")
    changed = run([0, 1, 2, 3], changed_neighbors=True)
    assert_bitwise({"y": changed["y"][:1]}, alone, "changed neighbors")


@pytest.mark.parametrize("knobs", [*VARIANTS, None], ids=config_id)
@pytest.mark.parametrize("dtype", DTYPES, ids=["fprop-fp16", "fprop-bf16"])
@pytest.mark.parametrize("geometry", GEOMETRIES, ids=["r3-s1-p1", "r3-s2-p0", "r5-s1-p2", "r5-s2-p1"])
@pytest.mark.L0
def test_batch_invariance(monkeypatch, cudnn_handle, depthwise_runtime, knobs, dtype, geometry):
    _batch_checks(monkeypatch, cudnn_handle, knobs, dtype, geometry)


@pytest.mark.parametrize("knobs", [VARIANTS[-1], None], ids=config_id)
@pytest.mark.parametrize("dtype", DTYPES, ids=["fprop-fp16", "fprop-bf16"])
@pytest.mark.parametrize("c", [33, 34], ids=["c33", "c34"])
@pytest.mark.L0
def test_channel_tails_batch_invariance(monkeypatch, cudnn_handle, depthwise_runtime, knobs, dtype, c):
    _batch_checks(monkeypatch, cudnn_handle, knobs, dtype, (5, 2, 1), c=c)


@pytest.mark.parametrize("knobs", VARIANTS, ids=config_id)
@pytest.mark.parametrize("dtype", DTYPES, ids=["fprop-fp16", "fprop-bf16"])
@pytest.mark.L0
def test_many_scheduling_waves(monkeypatch, cudnn_handle, depthwise_runtime, knobs, dtype):
    _, inputs, output, reference = _replay(monkeypatch, cudnn_handle, knobs, dtype, n=32, c=64, h=65, w=67)
    k = cudnn.knob_type
    if knobs[k.KERNEL_CFG] == 3:
        ctas = math.ceil(output["y"].numel() / (knobs[k.BLOCK_SIZE] * knobs[k.ARRAY_SIZE_PER_THREAD]))
    else:
        work = 32 * math.ceil(65 / knobs[k.TILE_ROWS]) * math.ceil(67 / knobs[k.TILE_COLS]) * (64 // knobs[k.LOAD_SIZE])
        ctas = math.ceil(work / knobs[k.BLOCK_SIZE])
    assert ctas > 2 * torch.cuda.get_device_properties(0).multi_processor_count
    # The same target also crosses the single-batch/many-wave scheduling boundary.
    single = _plan(monkeypatch, cudnn_handle, knobs, dtype=dtype, n=1, c=64, h=65, w=67)
    x = inputs["x"][:1].clone(memory_format=torch.channels_last)
    actual = snapshot(_run(single, cudnn_handle, x, inputs["w"], reference[:1]))
    assert_bitwise(actual, {"y": output["y"][:1]}, "many-wave batch invariance")


@pytest.mark.parametrize("knobs", [VARIANTS[0]], ids=config_id)
@pytest.mark.parametrize("dtype", DTYPES, ids=["fprop-fp16", "fprop-bf16"])
@pytest.mark.L0
def test_golden(monkeypatch, cudnn_handle, depthwise_runtime, knobs, dtype):
    _, inputs, output, _ = _replay(monkeypatch, cudnn_handle, knobs, dtype, n=2, c=32, h=9, w=11)
    variant = knobs[cudnn.knob_type.KERNEL_CFG]
    name = "fp16" if dtype == cudnn.data_type.HALF else "bf16"
    assert_golden(f"conv-depthwise-{variant}-{name}", inputs, output)


@pytest.mark.L0
def test_hopper_explicit_refusal():
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("actual Hopper refusal is measured only on SM90")
    from cudnn.conv.frost.depthwise_engine import ConvDepthwiseEngine

    with pytest.raises(NotImplementedError, match="unsupported SM90"):
        ConvDepthwiseEngine().check_support(graph_for())
