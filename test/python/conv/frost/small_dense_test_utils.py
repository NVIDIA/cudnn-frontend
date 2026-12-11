# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public small-dense declarations, CPU-generated inputs and independent reference."""

import pytest
import torch
import cudnn

from shared_engine_utils import make_graph

DTYPES = (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16)
MODULE_VARIANTS = (0, 3, 6, 7, 9)


def graph_for(*, n=2, ci=256, co=24, h=7, w=9, r=1, stride=1, pad=0, dtype=cudnn.data_type.HALF, suffix=()):
    padding = (pad, pad) if isinstance(pad, int) else pad
    return make_graph(image=(n, ci, h, w), weight=(co, ci, r, r), stride=(stride, stride), padding=padding, dtype=dtype, suffix=suffix)


def facts_for(**kwargs):
    from cudnn.conv.frost.fprop_heuristics import analyze_facts

    return analyze_facts(graph_for(**kwargs)).require_2d()


def knobs_for(variant):
    from cudnn.conv.frost.small_dense_configs import ADMITTED_CONFIGS, SCHEMA

    return SCHEMA.to_knobs(ADMITTED_CONFIGS[variant])


def require_variant(variant):
    if torch.cuda.get_device_capability() == (9, 0) and variant not in (7, 8):
        pytest.skip("this native module requires SM100/103/107")


@pytest.fixture
def small_dense_runtime(cudnn_handle):
    from cudnn.conv.frost.engine_base import _require_runtime
    from cudnn.conv.frost.small_dense_engine import dsl_compiler_error

    cc = torch.cuda.get_device_capability()
    if cc not in ((9, 0), (10, 0), (10, 3), (10, 7)):
        pytest.skip(f"small-dense requires SM90/100/103/107, got {cc}")
    try:
        _require_runtime("conv_small_dense", cc)
    except NotImplementedError as exc:
        pytest.skip(str(exc))
    error = dsl_compiler_error(cc)
    if error:
        pytest.skip(error)
    previous = cudnn.get_stream(cudnn_handle)
    try:
        cudnn.set_stream(cudnn_handle, torch.cuda.current_stream().cuda_stream)
        yield
    finally:
        cudnn.set_stream(cudnn_handle, previous)


def build_small_dense(monkeypatch, *, variant=7, handle=None, **kwargs):
    from cudnn.engines import manifest
    from cudnn.engines.engine_ids import FROST_CONV_FPROP_ID_BASE

    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    graph = graph_for(**kwargs)
    if handle is not None:
        graph._handle = handle
    engine_id = FROST_CONV_FPROP_ID_BASE + 2
    assert manifest.engine_for_id(engine_id).name == "conv_small_dense"
    knobs = None if variant is None else knobs_for(variant)
    graph.create_execution_plan(engine_id, knobs)
    graph.select_plan(0)
    graph.check_support()
    graph.build_plans()
    assert graph.selected_engine.name == "conv_small_dense"
    if knobs is not None:
        assert graph.get_engine_and_knobs_at_index(0)[1] == knobs
    return graph


def declarations(graph):
    output = next(t for node in reversed(graph.nodes) for t in node.outputs.values() if not t.is_virtual)
    inputs = sorted((t for t in graph.tensors.values() if not t.is_virtual and t.uid != output.uid), key=lambda t: t.uid)
    return (*inputs, output)


def reference(graph, pack):
    by_name = {t.name: value.detach().cpu().float() for t, value in pack.items()}
    node = graph.nodes[0]
    # CPU FP64 convolution avoids the native kernel's reduction tree and GPU TF32.
    value = torch.nn.functional.conv2d(
        by_name["image"].double(), by_name["weight"].double(), stride=node.params["stride"], padding=node.params["padding"]
    ).float()
    for node in graph.nodes[1:]:
        if node.name in ("bias", "residual"):
            value = value + by_name[node.name]
        else:
            assert node.name == "relu"
            value = value.relu()
    return value


def bindings(graph, *, seed=2088003, pattern="random", magnitude=0.2):
    tensors = declarations(graph)
    dtype = torch.float16 if graph.context.io_data_type == cudnn.data_type.HALF else torch.bfloat16
    generator = torch.Generator(device="cpu").manual_seed(seed)
    pack = {}
    for tensor in tensors[:-1]:
        value = torch.randn(tuple(tensor.dim), generator=generator) * magnitude
        if pattern == "zeros":
            value.zero_()
        elif pattern == "constant":
            value.fill_(magnitude)
        elif pattern == "border" and tensor.name == "image":
            value.zero_()
            value[:, :, 0, 0] = magnitude
            value[:, :, -1, -1] = -magnitude
        pack[tensor] = value.to(device="cuda", dtype=dtype, memory_format=torch.channels_last)
    output = tensors[-1]
    pack[output] = torch.empty_strided(output.dim, output.stride, device="cuda", dtype=dtype).fill_(float("nan"))
    return pack, reference(graph, pack)


def workspace(graph, poison=0xFF):
    size = graph.get_workspace_size()
    return torch.full((size,), poison, dtype=torch.uint8, device="cuda") if size else None


def check(actual, expected):
    assert torch.isfinite(actual).all(), "nonfinite or unwritten small-dense output"
    # Independent accumulation orders can differ near the output rounding boundary.
    tolerance = 2e-3 if actual.dtype == torch.float16 else 2e-2
    torch.testing.assert_close(actual.cpu().float(), expected.float(), atol=tolerance, rtol=tolerance)
