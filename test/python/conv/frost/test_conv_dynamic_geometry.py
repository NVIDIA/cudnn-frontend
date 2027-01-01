# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dynamic artifact reuse, specialization boundaries and shape-specific replay."""

from contextlib import nullcontext
from dataclasses import replace

import pytest

from cudnn.conv.frost.utils import _channels_last_3d_stride

from utils import make_input, requires_dense_cutedsl, requires_dense_frost_conv_sm, requires_sm107, select_and_build_frost_plan
from test_conv_shapes import ConvCase, _SHAPE_CASES, test_frost_conv_supported_shapes_and_geometry as run_shape

pytestmark = [requires_dense_cutedsl]


@pytest.fixture
def dynamic():
    from cudnn.conv.frost.templates import sm100_conv_fprop as module

    module._compile_cached.cache_clear()
    yield module
    module._compile_cached.cache_clear()


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_dense_rejects_unsupported_build_device(monkeypatch):
    from cudnn.conv.frost.checks import _check_dense_fprop_sm
    from cudnn.frost import buffers, device

    monkeypatch.setattr(buffers, "current_sm", lambda: 107)
    monkeypatch.setattr(device, "ambient_device", lambda: 0)
    monkeypatch.setattr(device, "compute_capability", lambda ordinal: (10, 7) if ordinal == 0 else (9, 0))
    with device.build_device(1), pytest.raises(NotImplementedError, match="found SM90"):
        _check_dense_fprop_sm()
    monkeypatch.setattr(buffers, "cutedsl_compiler_version", lambda: (13, 4))
    monkeypatch.setattr(buffers, "_cutedsl_has_target", lambda target: False)
    with pytest.raises(NotImplementedError, match="sm_100f"):
        _check_dense_fprop_sm()


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_geometry_cache_boundaries(monkeypatch, dynamic):
    import cutlass
    from cudnn.conv.frost.tile_config import ConvTileConfig

    calls = []
    monkeypatch.setattr(dynamic, "build_target", lambda targets: (0, "sm_100a"))
    monkeypatch.setattr(dynamic, "device_context", lambda device: nullcontext())
    monkeypatch.setattr(dynamic.occupancy, "max_active_clusters", lambda size, device: 64)
    monkeypatch.setattr(cutlass.memory, "get_smem_capacity_in_bytes", lambda: 232448)

    def compile_spy(*args, **kwargs):
        calls.append(args)
        return object()

    monkeypatch.setattr(dynamic.cute, "compile", compile_spy)
    tile = ConvTileConfig(128, 128, 128, 1)
    a = dict(ncdhw=(1, 64, 3, 5, 7), ktrs=(40, 1, 2, 3), tile_config=tile)
    b = dict(
        ncdhw=(2, 512, 5, 7, 9),
        ktrs=(128, 2, 3, 1),
        tile_config=tile,
        upper_padding_dhw=(1, 0, 2),
        lower_padding_dhw=(0, 1, 0),
        stride_dhw=(2, 1, 2),
        dilation_dhw=(1, 2, 1),
    )
    first = dynamic.compile(**a)
    assert dynamic.compile(**b) is first
    assert dynamic.compile(**a) is first
    assert len(calls) == 1
    _, fa, fb, fc, *_ = calls[0]
    assert fa.shape[0] is fc.shape[0]
    assert fa.shape[4] is fb.shape[4]
    assert fb.shape[0] is fc.shape[4]
    assert all(not isinstance(extent, int) and extent.divisibility == 1 for extent in fb.shape[1:4])
    assert dynamic.compile(**(a | dict(ktrs=(40, 1, 1, 1)))) is first
    assert fa.shape[4].divisibility == 8
    assert fc.shape[4].divisibility == 8
    assert fa.stride[0].width == fb.stride[0].width == fc.stride[0].width == 64
    for change in (
        dict(tile_config=replace(tile, cta_tile_n=64)),
        dict(ab_dtype=cutlass.Float16),
        dict(c_dtype=cutlass.Float32),
        dict(epilogue="relu"),
    ):
        assert dynamic.compile(**(a | change)) is not first
    assert len(calls) == 5
    assert dynamic.compile(**a) is first
    # Partial final channel tiles reuse the existing artifact (16-byte row promise).
    assert dynamic.compile(**(a | dict(ncdhw=(1, 40, 3, 5, 7)))) is first
    assert dynamic.compile(**(b | dict(ncdhw=(2, 24, 5, 7, 9)))) is first
    assert dynamic.compile(**(a | dict(ncdhw=(1, 72, 3, 5, 7)))) is first
    assert dynamic.compile(**(b | dict(ncdhw=(2, 128, 5, 7, 9)))) is first
    fp32 = dynamic.compile(**(a | dict(ncdhw=(1, 36, 3, 5, 7), ab_dtype=cutlass.Float32)))
    assert fp32 is not first
    assert calls[-1][1].shape[4].divisibility == 4
    assert dynamic.compile(**(a | dict(ncdhw=(1, 32, 3, 5, 7), ab_dtype=cutlass.Float32))) is fp32
    assert len(calls) == 6
    monkeypatch.setattr(dynamic, "build_target", lambda targets: (1, "sm_100a"))
    assert dynamic.compile(**a) is not first
    monkeypatch.setattr(dynamic, "build_target", lambda targets: (0, "sm_103a"))
    assert dynamic.compile(**a) is not first
    monkeypatch.setattr(dynamic, "build_target", lambda targets: (0, "sm_100a"))
    assert dynamic.compile(**a) is first


@pytest.fixture
def torch_on_fprop_stream(cudnn_handle):
    # Order input writes and output checks with the session handle's nonblocking stream.
    import cudnn
    import torch

    from cudnn._torch_stream import stream_context

    with stream_context(cudnn.get_stream(cudnn_handle), torch.cuda.current_device()):
        yield


@pytest.fixture(params=["float16", "bfloat16"])
def sm107_dense(request, monkeypatch, cudnn_handle, torch_on_fprop_stream):
    """Build the selected dense plan on the same stream as the reference."""
    import cudnn
    import torch

    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    dtype = getattr(torch, request.param)
    fe_dtype = cudnn.data_type.HALF if dtype == torch.float16 else cudnn.data_type.BFLOAT16

    def make_plan(x, weight, expected):
        graph = cudnn.pygraph(handle=cudnn_handle, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
        gx, gw = graph.tensor_like(x), graph.tensor_like(weight)
        gy = graph.conv_fprop(gx, gw, pre_padding=(0, 0, 0), post_padding=(0, 0, 0), stride=(1, 1, 1), dilation=(1, 1, 1))
        y = torch.empty_like(expected, memory_format=torch.channels_last_3d)
        gy.set_output(True).set_data_type(fe_dtype).set_dim(y.shape).set_stride(y.stride())
        select_and_build_frost_plan(graph, "frost_conv_fprop")
        workspace = torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device=x.device)

        def execute(inputs, output):
            graph.execute({gx: inputs, gw: weight, gy: output}, workspace)
            return {"y": output}

        return execute, y

    return request.param, dtype, make_plan


def _dense_inputs(dtype, cta_group, *, stress=False):
    import torch

    spatial = (146, 146) if stress else (5, 7) if cta_group == 1 else (10, 10)
    channels = 128 if stress else 256
    image = make_input((2, channels, 4, *spatial), dtype, 11)
    weight = make_input((128, channels, 3, 3, 3), dtype, 31)
    return image, weight, torch.nn.functional.conv3d(image.float(), weight.float()).to(dtype)


def _pin_tile(monkeypatch, cta_group):
    from cudnn.conv.frost.templates import sm100_conv_fprop as fprop
    from cudnn.conv.frost.tile_config import ConvTileConfig

    tile = ConvTileConfig(128, 128, 128, cta_group)
    monkeypatch.setattr(fprop, "_get_config", lambda *args, **kwargs: tile)
    return tile


@pytest.mark.L0
@requires_sm107
@pytest.mark.parametrize("cta_group", [1, 2, None], ids=["1cta", "2cta", "auto-2cta-to-1cta"])
def test_sm107_dense_fprop_determinism(monkeypatch, sm107_dense, cta_group):
    import torch
    from determinism_utils import assert_bitwise, assert_replays, snapshot

    _, dtype, make_plan = sm107_dense
    # Automatic selection crosses the paired-CTA boundary at M=256 (batch) vs M=128 (alone).
    if cta_group is not None:
        _pin_tile(monkeypatch, cta_group)
    image, weight, want = _dense_inputs(dtype, cta_group)
    original = snapshot({"image": image, "weight": weight})
    execute, y = make_plan(image, weight, want)

    def run(inputs):
        # An unwritten row can otherwise match a previous batch's output.
        return execute(inputs, torch.full_like(y, torch.nan))

    baseline = assert_replays(lambda: run(image))
    torch.testing.assert_close(baseline["y"], want, atol=0, rtol=0)
    single, y_single = make_plan(image[:1], weight, want[:1])
    assert_bitwise(snapshot(single(image[:1], y_single.fill_(torch.nan))), {"y": baseline["y"][:1]}, "alone")
    assert_bitwise(snapshot(run(image.flip(0))), {"y": baseline["y"].flip(0)}, "reordered")
    duplicate = image[:1].expand_as(image).contiguous(memory_format=torch.channels_last_3d)
    assert_bitwise(snapshot(run(duplicate)), {"y": baseline["y"][:1].expand_as(y)}, "duplicated")
    changed = make_input(image.shape, dtype, 53)
    changed[0].copy_(image[0])
    assert_bitwise({"y": snapshot(run(changed))["y"][:1]}, {"y": baseline["y"][:1]}, "changed neighbors")
    assert_bitwise(snapshot({"image": image, "weight": weight}), original)


@pytest.mark.L0
@requires_sm107
@pytest.mark.parametrize("cta_group", [1, 2], ids=["1cta", "2cta"])
def test_sm107_dense_fprop_golden(monkeypatch, sm107_dense, cta_group):
    import torch
    from determinism_utils import assert_golden, snapshot

    dtype_name, dtype, make_plan = sm107_dense
    _pin_tile(monkeypatch, cta_group)
    image, weight, want = _dense_inputs(dtype, cta_group)
    execute, y = make_plan(image, weight, want)
    prefix = "frost_conv_fprop_sm107" if cta_group == 1 else "frost_conv_fprop_sm107_2cta"
    inputs = snapshot({"image": image, "weight": weight})
    outputs = execute(image, y.fill_(torch.nan))
    torch.testing.assert_close(outputs["y"], want, atol=0, rtol=0)
    assert_golden(f"{prefix}_{dtype_name}", inputs, outputs)


@pytest.mark.L0
@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
@requires_sm107
@pytest.mark.parametrize("cta_group", [1, 2], ids=["1cta", "2cta"])
def test_sm107_dense_fprop_refill(monkeypatch, sm107_dense, cta_group):
    import cutlass
    import torch
    from cudnn.conv.frost.templates import sm100_conv_fprop as fprop
    from cudnn.frost.occupancy import max_active_clusters
    from warm_stress import StressCase, assert_warm_stress, stress_validation

    _, dtype, make_plan = sm107_dense
    tile = _pin_tile(monkeypatch, cta_group)
    image, weight, want = _dense_inputs(dtype, cta_group, stress=True)
    execute, y = make_plan(image, weight, want)
    dsl_dtype = cutlass.Float16 if dtype == torch.float16 else cutlass.BFloat16
    # The sm_100f JIT uses the SM100 shared-memory budget on SM107.
    _, stages, _ = fprop._PersistentConvSetup(cutlass.Float32, tile)._stage_counts(dsl_dtype, dsl_dtype, cutlass.memory.get_smem_capacity_in_bytes("sm_100"))
    # The persistent grid is capped at resident clusters even with 648 output tiles.
    blocks = min(648, cta_group * max_active_clusters(cta_group))
    k_tiles = 27 * image.shape[1] // tile.cta_tile_k(dtype.itemsize * 8)
    assert_warm_stress(
        StressCase(
            f"frost_conv_fprop_sm107_{cta_group}cta_{dtype}",
            lambda: execute(image, y),
            {"y": y.permute(0, 2, 3, 4, 1)},
            blocks,
            k_tiles - stages,
            {"y": want.permute(0, 2, 3, 4, 1).contiguous()},
        ),
        validation=stress_validation(cluster=cta_group),
    )


@pytest.mark.L1
@requires_dense_frost_conv_sm
@pytest.mark.parametrize("case", _SHAPE_CASES, ids=lambda case: case.name)
def test_dynamic_shapes(monkeypatch, case):
    run_shape(monkeypatch, case)


@pytest.mark.L1
@requires_dense_frost_conv_sm
@pytest.mark.parametrize("cta_group", [1, 2])
@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
def test_separate_graphs_reuse_and_replay(monkeypatch, dynamic, cta_group, dtype_name):
    import cudnn
    import torch
    from cudnn.conv.frost.tile_config import ConvTileConfig

    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    monkeypatch.setattr(dynamic, "_get_config", lambda *args, **kwargs: ConvTileConfig(128, 128, 128, cta_group))
    dtype = getattr(torch, dtype_name)
    fe_dtype = cudnn.data_type.HALF if dtype == torch.float16 else cudnn.data_type.BFLOAT16
    cases = [
        ConvCase("a", (1, 64, 3, 5, 7), (40, 64, 1, 2, 3)),
        ConvCase("b", (2, 512, 5, 7, 9), (128, 512, 2, 3, 1), pre_padding=(0, 1, 0), post_padding=(1, 0, 2), stride=(2, 1, 2), dilation=(1, 2, 1)),
        ConvCase("unit", (1, 128, 3, 4, 5), (64, 128, 1, 1, 1)),
    ]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    handle = cudnn.create_handle()
    cudnn.set_stream(handle, stream.cuda_stream)
    with torch.cuda.stream(stream):
        for index, case in enumerate((cases[0], cases[1], cases[2], cases[0])):
            x = make_input(case.image_shape, dtype, 11 + index)
            w = make_input(case.weight_shape, dtype, 31 + index)
            pad = tuple(v for pair in zip(reversed(case.pre_padding), reversed(case.post_padding)) for v in pair)
            ref = torch.nn.functional.conv3d(torch.nn.functional.pad(x.float(), pad), w.float(), stride=case.stride, dilation=case.dilation).to(dtype)
            y = torch.empty(ref.shape, dtype=dtype, device="cuda", memory_format=torch.channels_last_3d)
            graph = cudnn.pygraph(handle=handle, io_data_type=fe_dtype, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
            gx, gw = graph.tensor_like(x), graph.tensor_like(w)
            gy = graph.conv_fprop(gx, gw, pre_padding=case.pre_padding, post_padding=case.post_padding, stride=case.stride, dilation=case.dilation)
            gy.set_output(True).set_data_type(fe_dtype).set_dim(y.shape).set_stride(y.stride())
            select_and_build_frost_plan(graph, "frost_conv_fprop")
            if index == 0:
                monkeypatch.setattr(dynamic.cute, "compile", lambda *a, **k: pytest.fail("runtime geometry recompiled"))
            workspace = torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
            pack = {gx: x, gw: w, gy: y}
            graph.execute(pack, workspace)
            capture = torch.cuda.CUDAGraph()
            with torch.cuda.graph(capture, stream=stream):
                graph.execute(pack, workspace)
            x.mul_(0.5)
            capture.replay()
            stream.synchronize()
            eps = torch.finfo(dtype).eps
            torch.testing.assert_close(y.float(), (ref * 0.5).float(), atol=2 * eps, rtol=2 * eps)
    torch.cuda.current_stream().wait_stream(stream)

    cudnn.destroy_handle(handle)


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("bad_role", [0, 1, 2])
@pytest.mark.parametrize("bad_field", ["shape", "stride", "dtype", "alignment"])
def test_dynamic_plan_rejects_changed_binding_before_launch(monkeypatch, bad_role, bad_field):
    from types import SimpleNamespace
    import cudnn
    from cudnn.conv.frost import fprop_engine as engine
    from cudnn.engines.base import ExecutionContext

    shapes = [(1, 64, 3, 5, 7), (40, 64, 1, 2, 3), (1, 40, 3, 4, 5)]
    declarations = [SimpleNamespace(dim=s, data_type=cudnn.data_type.BFLOAT16, uid=i) for i, s in enumerate(shapes)]
    calls = []
    monkeypatch.setattr(engine, "current_device", lambda: 0)
    plan = engine._Sm100FrostConvFpropPlan(lambda *a: calls.append(a), declarations, 0, ((0, 0, 0), (0, 0, 0), (1, 1, 1), (1, 1, 1)))
    operands = []
    for index, shape in enumerate(shapes):
        stride = _channels_last_3d_stride(shape)
        operand = SimpleNamespace(shape=shape, dtype="bfloat16", stride=lambda stride=stride: stride, data_ptr=lambda: 16, permute=lambda *a: object())
        if index == bad_role:
            if bad_field == "shape":
                operand.shape = (shape[0], shape[1] + 8, *shape[2:])
            elif bad_field == "stride":
                operand.stride = lambda: (1, 1, 1, 1, 1)
            elif bad_field == "dtype":
                operand.dtype = "float16"
            else:
                operand.data_ptr = lambda: 17
        operands.append(operand)
    pack = SimpleNamespace(index_of=lambda uid: uid, operands=lambda indices: operands)
    with pytest.raises(ValueError):
        plan.execute(None, pack, ExecutionContext(stream=0))
    assert not calls
