# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NVFP4 artifact reuse across geometry, with fixed graph bindings and captures."""

from contextlib import nullcontext
from dataclasses import replace

import pytest

from utils import requires_block_scale_cutedsl, requires_frost_conv_sm, select_and_build_frost_plan
from test_block_scale_conv import _build_graph, _reorder_f8_128x4, _unpack_fp4

pytestmark = [requires_block_scale_cutedsl]


@pytest.fixture
def dynamic():
    from cudnn.conv.frost.templates import sm100_block_scale_conv_fprop as module

    module._compile_cached.cache_clear()
    yield module
    module._compile_cached.cache_clear()


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("fp4_output", [False, True])
def test_geometry_cache_boundaries(monkeypatch, dynamic, fp4_output):
    import cutlass
    from cudnn.conv.frost.tile_config import ConvTileConfig

    calls = []
    monkeypatch.setattr(dynamic, "build_target", lambda: (0, "sm_100a"))
    monkeypatch.setattr(dynamic, "device_context", lambda device: nullcontext())

    def compile_spy(*args, **kwargs):
        calls.append(args)
        return object()

    monkeypatch.setattr(dynamic.cute, "compile", compile_spy)
    tile = ConvTileConfig(128, 128, 128, 1)
    dtype = cutlass.Float4E2M1FN if fp4_output else cutlass.BFloat16
    a = dict(ncdhw=(1, 256, 5, 7, 9), ktrs=(64, 2, 2, 2), tile_config=tile, d_dtype=dtype)
    first = dynamic.compile(**a)
    # Vary every axis independently, including C's reduction length. Keep the
    # tile fixed so heuristic selection cannot hide an unwanted specialization.
    changes = [dict(ncdhw=a["ncdhw"][:i] + (v,) + a["ncdhw"][i + 1 :]) for i, v in enumerate((2, 512, 6, 8, 10))]
    changes += [dict(ktrs=a["ktrs"][:i] + (v,) + a["ktrs"][i + 1 :]) for i, v in enumerate((192, 3, 3, 3))]
    changes += [dict(ncdhw=(2, 768, 3, 5, 7), ktrs=(320, 1, 1, 1))]
    changes += [dict(upper_padding_dhw=(1, 0, 2)), dict(lower_padding_dhw=(0, 1, 0)), dict(stride_dhw=(2, 1, 2)), dict(dilation_dhw=(1, 2, 1))]
    for change in changes:
        assert dynamic.compile(**(a | change)) is first
    assert dynamic.compile(**a) is first
    assert len(calls) == 1
    _, fa, fb, fd, fsfa, fsfb, _, _, fsfd, *_ = calls[0]
    assert fa.shape[0] is fd.shape[0]
    assert fa.shape[4] is fb.shape[4]
    assert fb.shape[0] is fd.shape[4]
    assert fa.shape[4].divisibility == 256
    assert fd.shape[4].divisibility == (64 if fp4_output else 8)
    for tensor in (fa, fb, fd):
        assert all(not isinstance(extent, int) for extent in tensor.shape)
        assert tensor.stride[0].width == 64
    assert fsfa.shape[0].divisibility == 1
    assert fsfa.shape[1].divisibility == 4
    assert fsfb.shape[0].divisibility == 512
    if fp4_output:
        assert fsfd.shape[0].divisibility == 1
        assert fsfd.shape[1].divisibility == 4
    else:
        assert fsfd is None

    for change in (
        dict(tile_config=replace(tile, cta_tile_n=64)),
        dict(tile_config=replace(tile, cta_group=2)),
        dict(d_dtype=cutlass.Float32),
        dict(epilogue="relu"),
        dict(epilogue="swish", epilogue_attrs=(("swish_beta", 2.0),)),
    ):
        assert dynamic.compile(**(a | change)) is not first
    for channels, k_bytes in ((64, 32), (128, 64), (192, 96)):
        small = a | dict(ncdhw=(1, channels, 5, 7, 9), tile_config=replace(tile, cta_tile_k_bytes=k_bytes))
        artifact = dynamic.compile(**small)
        assert artifact is not first
        assert dynamic.compile(**small) is artifact
    assert len(calls) == 9
    for target in ((1, "sm_100a"), (0, "sm_103a")):
        monkeypatch.setattr(dynamic, "build_target", lambda target=target: target)
        assert dynamic.compile(**a) is not first
    monkeypatch.setattr(dynamic, "build_target", lambda: (0, "sm_100a"))
    assert dynamic.compile(**a) is first
    assert len(calls) == 11
    # Tile compatibility still applies before a cache hit.
    with pytest.raises(ValueError, match="incompatible"):
        dynamic.compile(**(a | dict(ncdhw=(1, 128, 5, 7, 9))))
    assert len(calls) == 11


def _operands(ncdhw, ktrs, pre, post, stride, dilation, fp4_output, seed):
    import torch

    n, c, d, h, w = ncdhw
    k, t, r, s = ktrs
    generator = torch.Generator(device="cuda").manual_seed(seed)
    image_bytes = torch.randint(0, 256, (n, d, h, w, c // 2), dtype=torch.uint8, device="cuda", generator=generator)
    weight_bytes = torch.randint(0, 256, (k, t, r, s, c // 2), dtype=torch.uint8, device="cuda", generator=generator)
    image = image_bytes.view(torch.float4_e2m1fn_x2).permute(0, 4, 1, 2, 3)
    weight = weight_bytes.view(torch.float4_e2m1fn_x2).permute(0, 4, 1, 2, 3)
    sf_c = c // 16
    sfa_logical = (torch.randint(1, 5, (n, d, h, w, sf_c), device="cuda", generator=generator) / 32).to(torch.float8_e4m3fn)
    sfb_logical = (torch.randint(1, 5, (k, t, r, s, sf_c), device="cuda", generator=generator) / 32).to(torch.float8_e4m3fn)
    sfa = sfa_logical.view(-1, sf_c, 1)
    sfb = _reorder_f8_128x4(sfb_logical.reshape(k, -1))
    x = (_unpack_fp4(image_bytes) * sfa_logical.float().repeat_interleave(16, dim=-1)).permute(0, 4, 1, 2, 3)
    weight_ref = (_unpack_fp4(weight_bytes) * sfb_logical.float().repeat_interleave(16, dim=-1)).permute(0, 4, 1, 2, 3)
    padding = tuple(v for pair in zip(reversed(pre), reversed(post)) for v in pair)
    reference = torch.nn.functional.conv3d(torch.nn.functional.pad(x, padding), weight_ref, stride=stride, dilation=dilation)
    _, _, z, p, q = reference.shape
    if fp4_output:
        output = torch.empty((n, z, p, q, k // 2), dtype=torch.uint8, device="cuda").view(torch.float4_e2m1fn_x2).permute(0, 4, 1, 2, 3)
        sfd = torch.empty((n * z * p * q, k // 16, 1), dtype=torch.float8_e4m3fn, device="cuda")
    else:
        output = torch.empty(reference.shape, dtype=torch.bfloat16, device="cuda", memory_format=torch.channels_last_3d)
        sfd = None
    return image_bytes, (image, weight, sfa, sfb, output, sfd), reference


def _check_output(operands, reference, fp4_output):
    import torch

    output, sfd = operands[-2:]
    if fp4_output:
        n, k, z, p, q = reference.shape
        actual = _unpack_fp4(output.permute(0, 2, 3, 4, 1).view(torch.uint8))
        actual *= sfd.view(n, z, p, q, k // 16).float().repeat_interleave(16, dim=-1)
        actual = actual.permute(0, 4, 1, 2, 3)
        assert torch.isfinite(actual).all()
        error = (actual - reference).abs()
        tolerance = 0.34 * reference.abs() + 0.05 * reference.abs().max()
        assert (error <= tolerance).float().mean().item() > 0.999
    else:
        torch.testing.assert_close(output.float(), reference.to(torch.bfloat16).float(), atol=0.015625, rtol=0.015625)


@pytest.mark.L1
@requires_frost_conv_sm
@pytest.mark.parametrize("cta_group", [1, 2])
@pytest.mark.parametrize("cta_n", [64, 192, 256])
@pytest.mark.parametrize("fp4_output", [False, True], ids=["bf16", "fp4"])
def test_separate_graphs_reuse_and_replay(monkeypatch, dynamic, cudnn_handle, cta_group, cta_n, fp4_output):
    import cudnn
    import torch
    from cudnn.conv.frost.tile_config import ConvTileConfig

    if not hasattr(torch, "float4_e2m1fn_x2"):
        pytest.skip("PyTorch lacks native float4_e2m1fn_x2")
    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    tile = ConvTileConfig(128, cta_n, 128, cta_group)
    monkeypatch.setattr(dynamic, "_get_config", lambda *a, **k: tile)
    cases = (
        ((1, 256, 3, 5, 7), (64, 1, 2, 3), (0, 1, 0), (0, 0, 1), (1, 1, 1), (1, 2, 1)),
        ((2, 512, 5, 7, 9), (192, 2, 3, 1), (0, 1, 0), (1, 0, 2), (2, 1, 2), (1, 2, 1)),
        ((3, 768, 2, 3, 5), (320, 1, 1, 1), (0, 0, 0), (0, 0, 0), (1, 1, 1), (1, 1, 1)),
        # Unit depth and a partial N tile also exercise degenerate TMA axes.
        ((1, 256, 1, 17, 19), (128, 1, 3, 3), (0, 1, 1), (0, 1, 1), (1, 1, 1), (1, 1, 1)),
    )
    dtype = cudnn.data_type.FP4_E2M1 if fp4_output else cudnn.data_type.BFLOAT16
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    original_stream = cudnn.get_stream(cudnn_handle)
    captures, bindings = [], []
    try:
        cudnn.set_stream(cudnn_handle, stream.cuda_stream)
        with torch.cuda.stream(stream):
            for index, (ncdhw, ktrs, pre, post, stride, dilation) in enumerate((*cases, cases[0])):
                image_bytes, operands, reference = _operands(ncdhw, ktrs, pre, post, stride, dilation, fp4_output, 2026 + index)
                kctrs = (ktrs[0], ncdhw[1], *ktrs[1:])
                graph, descs = _build_graph(reference.shape, dtype, "implicit_identity", ncdhw, kctrs, pre, post, stride, dilation)
                select_and_build_frost_plan(graph, "frost_conv_fprop")
                if index == 0:
                    monkeypatch.setattr(dynamic.cute, "compile", lambda *a, **k: pytest.fail("geometry triggered recompilation"))
                assert dynamic._compile_cached.cache_info().misses == 1
                workspace = torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
                pack = {desc: operand for desc, operand in zip(descs, operands) if desc is not None}
                graph.execute(pack, workspace, handle=cudnn_handle)
                _check_output(operands, reference, fp4_output)
                capture = torch.cuda.CUDAGraph()
                captures.append(capture)
                with torch.cuda.graph(capture, stream=stream):
                    graph.execute(pack, workspace, handle=cudnn_handle)
                bindings.append((graph, pack, workspace, image_bytes, operands, reference))

            # Return to an earlier capture after different shapes have launched.
            # Sign flips change the actual packed FP4 input without rebinding it.
            for index in (0, 1, 2, 3, 4, 0):
                graph, pack, workspace, image_bytes, operands, reference = bindings[index]
                image_bytes.bitwise_xor_(0x88)
                reference.neg_()
                if fp4_output:
                    operands[-1].view(torch.uint8).fill_(0x7F)  # NaN scales expose missing tail stores.
                else:
                    operands[-2].fill_(float("nan"))
                captures[index].replay()
                _check_output(operands, reference, fp4_output)
    finally:
        for capture in captures:
            capture.reset()
        torch.cuda.current_stream().wait_stream(stream)
        cudnn.set_stream(cudnn_handle, original_stream)


@pytest.mark.L0
@requires_frost_conv_sm
def test_warm_artifact_preserves_plan_validation(monkeypatch, dynamic):
    from copy import copy
    from math import prod
    from types import SimpleNamespace

    import cudnn
    from cudnn.conv.frost import fprop_engine
    from cudnn.conv.frost import graph_analyzer
    from cudnn.conv.frost.tile_config import ConvTileConfig
    from cudnn.engines.base import ExecutionContext

    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    monkeypatch.setattr(dynamic, "_get_config", lambda *a, **k: ConvTileConfig(128, 128, 128, 1))
    launches = []
    monkeypatch.setattr(dynamic.cute, "compile", lambda *a, **k: lambda *args: launches.append(args))
    graph, _ = _build_graph((1, 64, 2, 4, 6), cudnn.data_type.FP4_E2M1, "implicit_identity", (1, 256, 3, 5, 7), (64, 256, 2, 2, 2), (0, 0, 0), (0, 0, 0))
    graph.validate()
    analysis = graph_analyzer.analyze_fprop(graph)
    provider = fprop_engine.FrostConvFpropEngine()
    provider.check_support(graph)
    first = provider.build_plan(graph, None)
    plan = provider.build_plan(graph, None)
    assert plan._compiled is first._compiled
    assert dynamic._compile_cached.cache_info().misses == 1
    assert dynamic._compile_cached.cache_info().hits == 1

    # Geometry validation belongs to the plan, even with a warm artifact cache.
    for params, error in (
        ({"stride": (0, 1, 1)}, "positive stride"),
        ({"stride": (9, 1, 1)}, "at most 8"),
        ({"pre_padding": (-1, 0, 0)}, "non-negative padding"),
        ({"pre_padding": (17, 0, 0)}, "corners"),
        ({"dilation": (4, 1, 1)}, "invalid output shape"),
    ):
        node = copy(analysis.conv_node)
        node.params = node.params | params
        with pytest.raises(NotImplementedError, match=error):
            plan._check_graph_support(replace(analysis, conv_node=node))
    bad_layout = replace(analysis.image, stride=(1, 1, 1, 1, 1))
    with pytest.raises(NotImplementedError, match="channels-last"):
        plan._check_graph_support(replace(analysis, image=bad_layout))
    bad_scales = replace(analysis.block_scale_data, sfb=replace(analysis.block_scale_data.sfb, dim=(64, 8, 2, 2, 2)))
    with pytest.raises(NotImplementedError, match="scale shapes"):
        plan._check_graph_support(replace(analysis, block_scale_data=bad_scales))

    # Use launch recorders for invalid bindings: no malformed pointer reaches a GPU.
    def operands():
        result = []
        for role, shape, stride, dtypes, required_bytes in plan._expected:
            count = prod(shape)
            result.append(
                SimpleNamespace(
                    shape=shape,
                    dtype=next(iter(dtypes)),
                    stride=lambda stride=stride: stride,
                    numel=lambda count=count: count,
                    element_size=lambda: 1,
                    data_ptr=lambda: 16,
                    permute=lambda *axes: object(),
                )
            )
        return result

    pack = SimpleNamespace(index_of=lambda uid: [t.uid for t in plan._tensors].index(uid), operands=lambda indices: operands())
    plan.execute(None, pack, ExecutionContext(stream=0))
    assert len(launches) == 1
    for index, (role, *_) in enumerate(plan._expected):
        for field in ("shape", "stride", "dtype", "alignment", "capacity"):
            invalid = operands()
            operand = invalid[index]
            if field == "shape":
                operand.shape = (operand.shape[0] + 1, *operand.shape[1:])
            elif field == "stride":
                operand.stride = lambda: (1,) * len(operand.shape)
            elif field == "dtype":
                operand.dtype = "float32"
            elif field == "alignment":
                operand.data_ptr = lambda: 17
            else:
                operand.numel = lambda: 1
            # The flat SFB stride is already (1,); use a genuinely invalid stride.
            if role == "SFB" and field == "stride":
                operand.stride = lambda: (2,)
            pack.operands = lambda indices: invalid
            with pytest.raises(ValueError, match=role):
                plan.execute(None, pack, ExecutionContext(stream=0))
    assert len(launches) == 1
