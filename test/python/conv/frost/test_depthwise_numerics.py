# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import cudnn
from depthwise_test_utils import assignments, build_depthwise, bindings, check


@pytest.fixture(autouse=True)
def depthwise_lane():
    from cudnn.conv.frost.engine_base import _require_runtime

    cc = torch.cuda.get_device_capability()
    try:
        _require_runtime("conv_depthwise", cc)
    except NotImplementedError as exc:
        pytest.skip(str(exc))
    if cc not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip(f"depthwise requires SM100/103/107, got {cc}")
    from cutlass.base_dsl.version_info import CUDA_VERSION

    if CUDA_VERSION.major != 13:
        pytest.skip(f"depthwise requires the CUDA 13 DSL compiler, got {CUDA_VERSION}")


def run_case(monkeypatch, cudnn_handle, knobs, dtype, geometry, patterns):
    r, stride, pad = geometry
    graph = build_depthwise(monkeypatch, knobs=knobs, dtype=dtype, r=r, stride=stride, pad=pad)
    assert graph.get_engine_and_knobs_at_index(0)[1] == knobs
    previous = cudnn.get_stream(cudnn_handle)
    try:
        cudnn.set_stream(cudnn_handle, torch.cuda.current_stream().cuda_stream)
        for seed, magnitude, pattern in patterns:
            pack, expected = bindings(graph, seed=seed, magnitude=magnitude, pattern=pattern)
            graph.execute(pack, None, handle=cudnn_handle)
            check(list(pack.values())[-1], expected)
    finally:
        cudnn.set_stream(cudnn_handle, previous)


@pytest.mark.L0
@pytest.mark.parametrize("knobs", [list(assignments())[i] for i in (0, 24, 48, 52)])
@pytest.mark.parametrize("dtype", [cudnn.data_type.HALF, cudnn.data_type.BFLOAT16])
def test_depthwise_each_variant_smoke(monkeypatch, cudnn_handle, knobs, dtype):
    run_case(monkeypatch, cudnn_handle, knobs, dtype, (3, 1, 1), [(191003, 0.2, "random")])


@pytest.mark.L1
@pytest.mark.parametrize("c", [33, 34, 1152])
@pytest.mark.parametrize("dtype", [cudnn.data_type.HALF, cudnn.data_type.BFLOAT16])
def test_channel_tails_and_boundary(monkeypatch, cudnn_handle, c, dtype):
    knobs = list(assignments())[-1]
    graph = build_depthwise(monkeypatch, c=c, dtype=dtype, knobs=knobs, h=7, w=13, r=5, stride=2, pad=2)
    pack, expected = bindings(graph)
    previous = cudnn.get_stream(cudnn_handle)
    try:
        cudnn.set_stream(cudnn_handle, torch.cuda.current_stream().cuda_stream)
        graph.execute(pack, None, handle=cudnn_handle)
        check(list(pack.values())[-1], expected)
    finally:
        cudnn.set_stream(cudnn_handle, previous)


@pytest.mark.L1
@pytest.mark.parametrize("knobs", list(assignments()))
@pytest.mark.parametrize("dtype", [cudnn.data_type.HALF, cudnn.data_type.BFLOAT16])
@pytest.mark.parametrize("geometry", [(3, 1, 1), (3, 2, 0), (5, 1, 2), (5, 2, 1)])
def test_depthwise_every_selectable_config(monkeypatch, cudnn_handle, knobs, dtype, geometry):
    run_case(
        monkeypatch,
        cudnn_handle,
        knobs,
        dtype,
        geometry,
        [
            (191003, 0.2, "random"),
            (191009, 0.2, "random"),
            (191021, 0.2, "border"),
            (191033, 1.0, "random"),
            (191039, 3.0, "random"),
            (191041, 0.2, "zeros"),
            (191051, 0.2, "constant"),
            (191057, 0.2, "unbalanced"),
        ],
    )


@pytest.mark.L1
@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
@pytest.mark.parametrize("dtype", [cudnn.data_type.HALF, cudnn.data_type.BFLOAT16])
def test_single_legal_configuration_public_pin(monkeypatch, cudnn_handle, dtype):
    # Public synthetic declaration with only scalar repeat=1 inside the safe
    # address domain. Keep the FP32 oracle batch-local to bound scratch memory.
    knobs = list(assignments())[-2]
    graph = build_depthwise(monkeypatch, knobs=knobs, dtype=dtype, n=12, c=1149, h=344, w=452)
    assert graph.get_engine_and_knobs_at_index(0)[1] == knobs
    tensors = sorted((t for t in graph.tensors.values() if not t.is_virtual), key=lambda t: t.uid)
    torch_dtype = torch.float16 if dtype == cudnn.data_type.HALF else torch.bfloat16
    try:
        x, weight, y = [torch.empty_strided(t.dim, t.stride, device="cuda", dtype=torch_dtype) for t in tensors]
    except torch.OutOfMemoryError:
        pytest.skip("insufficient memory for near-index-limit regression storage")
    generator = torch.Generator(device="cuda").manual_seed(191003)
    x.normal_(std=0.2, generator=generator)
    weight.normal_(std=0.2, generator=generator)
    y.fill_(float("nan"))
    previous = cudnn.get_stream(cudnn_handle)
    try:
        cudnn.set_stream(cudnn_handle, torch.cuda.current_stream().cuda_stream)
        graph.execute(dict(zip(tensors, (x, weight, y))), None, handle=cudnn_handle)
        for batch in range(x.shape[0]):
            padded = torch.nn.functional.pad(x[batch : batch + 1].float(), (1, 1, 1, 1))
            expected = torch.zeros((1, *y.shape[1:]), device="cuda", dtype=torch.float32)
            for kh in range(3):
                for kw in range(3):
                    expected += padded[:, :, kh : kh + y.shape[2], kw : kw + y.shape[3]] * weight[:, 0, kh, kw].float()[None, :, None, None]
            check(y[batch : batch + 1], expected)
    finally:
        cudnn.set_stream(cudnn_handle, previous)


@pytest.mark.L1
@pytest.mark.parametrize("knobs", [list(assignments())[i] for i in (0, 24, 48, 52)])
@pytest.mark.parametrize("dtype", [cudnn.data_type.HALF, cudnn.data_type.BFLOAT16])
def test_unequal_spatial_padding(monkeypatch, cudnn_handle, knobs, dtype):
    from cudnn.engines.engine_ids import FROST_CONV_FPROP_ID_BASE
    from shared_engine_utils import make_graph

    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    graph = make_graph(image=(2, 32, 9, 11), weight=(32, 1, 3, 3), padding=(0, 2), dtype=dtype)
    graph.create_execution_plan(FROST_CONV_FPROP_ID_BASE + 1, knobs)
    graph.select_plan(0)
    graph.check_support()
    graph.build_plans()
    assert graph.selected_engine.name == "conv_depthwise"
    pack, expected = bindings(graph)
    previous = cudnn.get_stream(cudnn_handle)
    try:
        cudnn.set_stream(cudnn_handle, torch.cuda.current_stream().cuda_stream)
        graph.execute(pack, None, handle=cudnn_handle)
        check(list(pack.values())[-1], expected)
    finally:
        cudnn.set_stream(cudnn_handle, previous)
