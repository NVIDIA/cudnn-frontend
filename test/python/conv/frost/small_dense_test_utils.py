# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public small-dense declarations, CPU-generated inputs and independent reference."""

import pytest
import torch
import cudnn

from shared_engine_utils import make_graph
from conv_family_test_utils import ConvFamilyHarness
from cudnn.conv.frost.small_dense_configs import ADMITTED_CONFIGS, MODULES, SCHEMA, kernel_spec

DTYPES = (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16)


def config_for(module, **knobs):
    """Name a native module and its public tuning values, independent of enumeration."""
    public = {cudnn.knob_type.KERNEL_CFG: MODULES.index(module)}
    public.update({getattr(cudnn.knob_type, key): value for key, value in knobs.items()})
    return SCHEMA.from_knobs(public)


TREE_ROWS16_LOAD4 = config_for("tree_reduction", TILE_ROWS=16, BLOCK_SIZE=32, LOAD_SIZE=4, ARRAY_SIZE_PER_THREAD=4)
TREE_ROWS16_LOAD8 = config_for("tree_reduction", TILE_ROWS=16, BLOCK_SIZE=32, LOAD_SIZE=8, ARRAY_SIZE_PER_THREAD=4)
TREE_ROWS8_LOAD8 = config_for("tree_reduction", TILE_ROWS=8, BLOCK_SIZE=32, LOAD_SIZE=8, ARRAY_SIZE_PER_THREAD=4)
DIRECT_ROWS16_BLOCK64 = config_for("direct_reduction", TILE_ROWS=16, BLOCK_SIZE=64)
DIRECT_ROWS32_BLOCK128 = config_for("direct_reduction", TILE_ROWS=32, BLOCK_SIZE=128)
DIRECT_ROWS32_BLOCK32 = config_for("direct_reduction", TILE_ROWS=32, BLOCK_SIZE=32)
VECTORIZED_ROWS32_LOAD8 = config_for("vectorized_direct_reduction", TILE_ROWS=32, BLOCK_SIZE=32, LOAD_SIZE=8)
SPLIT16_LOAD1 = config_for("implicit_gemm_split_k", WARPS_M=1, WARPS_N=1, TILE_ROWS=16, TILE_COLS=32, SPLIT_K=16, LOAD_SIZE=1, BLOCK_SIZE=128)
SPLIT8_LOAD2 = config_for("implicit_gemm_split_k", WARPS_M=1, WARPS_N=2, TILE_ROWS=16, TILE_COLS=16, SPLIT_K=8, LOAD_SIZE=2, BLOCK_SIZE=128)
POINTWISE_ROWS16_LOAD4 = config_for("pointwise_prefetch", TILE_ROWS=16, BLOCK_SIZE=128, LOAD_SIZE=4)
POINTWISE_ROWS4_LOAD8 = config_for("pointwise_prefetch", TILE_ROWS=4, BLOCK_SIZE=128, LOAD_SIZE=8)
MODULE_CONFIGS = (TREE_ROWS16_LOAD4, DIRECT_ROWS16_BLOCK64, VECTORIZED_ROWS32_LOAD8, SPLIT16_LOAD1, POINTWISE_ROWS16_LOAD4)


def config_id(config):
    if config is None:
        return "auto"
    knobs = SCHEMA.to_knobs(config)
    values = "-".join(f"{key.name.lower()}{value}" for key, value in sorted(knobs.items(), key=lambda pair: pair[0].name))
    return f"{kernel_spec(config)[0]}-{values}"


def graph_for(*, n=2, ci=256, co=24, h=7, w=9, r=1, stride=1, pad=0, dtype=cudnn.data_type.HALF, suffix=()):
    padding = (pad, pad) if isinstance(pad, int) else pad
    return make_graph(image=(n, ci, h, w), weight=(co, ci, r, r), stride=(stride, stride), padding=padding, dtype=dtype, suffix=suffix)


def facts_for(**kwargs):
    from cudnn.conv.frost.fprop_heuristics import analyze_facts

    return analyze_facts(graph_for(**kwargs)).require_2d()


def knobs_for(config):
    return SCHEMA.to_knobs(config)


def require_config(config):
    if torch.cuda.get_device_capability() == (9, 0) and kernel_spec(config)[0] != "implicit_gemm_split_k":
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


def build_small_dense(monkeypatch, *, config=SPLIT16_LOAD1, handle=None, **kwargs):
    knobs = None if config is None else knobs_for(config)
    return FAMILY.build(monkeypatch, knobs=knobs, handle=handle, **kwargs)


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
    return FAMILY.workspace(graph, poison)


def check(actual, expected):
    assert torch.isfinite(actual).all(), "nonfinite or unwritten small-dense output"
    # Independent accumulation orders can differ near the output rounding boundary.
    tolerance = 2e-3 if actual.dtype == torch.float16 else 2e-2
    torch.testing.assert_close(actual.cpu().float(), expected.float(), atol=tolerance, rtol=tolerance)


FAMILY = ConvFamilyHarness("conv_small_dense", 20802, graph_for, bindings, check, "cudnn.conv.frost.small_dense_engine", "ConvSmallDenseEngine", SCHEMA)
