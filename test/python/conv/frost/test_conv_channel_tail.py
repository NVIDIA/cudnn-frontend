# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dense FROST convolution whose input channels end in a partial mainloop tile."""

from __future__ import annotations

from dataclasses import dataclass

import cudnn
import pytest
import torch

from utils import make_input, requires_dense_cutedsl, requires_dense_frost_conv_sm, select_and_build_frost_plan

pytestmark = [requires_dense_frost_conv_sm, requires_dense_cutedsl]


@dataclass(frozen=True)
class _Dtype:
    name: str
    torch_dtype: torch.dtype
    cudnn_dtype: object
    channel_tile: int  # input channels in the 128-byte mainloop tile


_BF16 = _Dtype("bf16", torch.bfloat16, cudnn.data_type.BFLOAT16, 64)
_FP16 = _Dtype("fp16", torch.float16, cudnn.data_type.HALF, 64)
_FP32 = _Dtype("fp32", torch.float32, cudnn.data_type.FLOAT, 32)
_FP8 = _Dtype("fp8_e4m3", torch.float8_e4m3fn, cudnn.data_type.FP8_E4M3, 128)


def _output_dtype(dtype: _Dtype) -> _Dtype:
    # FP8 inputs write BF16 so the comparison is not dominated by FP8 output rounding.
    return _BF16 if dtype is _FP8 else dtype


# Per dtype: the narrowest 16-byte row, partial single tiles, and one or two
# full tiles followed by a partial one.
_CHANNEL_CASES = (
    (_BF16, 8),
    (_BF16, 40),
    (_BF16, 72),
    (_BF16, 136),
    (_FP16, 8),
    (_FP16, 24),
    (_FP16, 104),
    (_FP32, 4),
    (_FP32, 12),
    (_FP32, 36),
    (_FP32, 100),
    (_FP8, 16),
    (_FP8, 48),
    (_FP8, 144),
)


@dataclass(frozen=True)
class _Geometry:
    name: str
    spatial: tuple[int, int, int]
    filter: tuple[int, int, int]
    pre_padding: tuple[int, int, int]
    post_padding: tuple[int, int, int]
    stride: tuple[int, int, int] = (1, 1, 1)
    batch: int = 2
    k: int = 40


_GEOMETRIES = (
    # 3x3x3 with padding at every filter position; 210 output pixels select two CTAs.
    _Geometry("3d-3x3x3-pad1", (3, 5, 7), (3, 3, 3), (1, 1, 1), (1, 1, 1)),
    # A 2D convolution expressed with D=T=1, strided, with a partial output tile.
    _Geometry("2d-3x3-stride2", (1, 9, 11), (1, 3, 3), (0, 1, 1), (0, 1, 1), stride=(1, 2, 2), batch=1, k=24),
)


def _output_shape(geometry: _Geometry) -> tuple[int, ...]:
    spatial = tuple(
        (size + lo + hi - extent) // step + 1
        for size, extent, lo, hi, step in zip(geometry.spatial, geometry.filter, geometry.pre_padding, geometry.post_padding, geometry.stride)
    )
    return (geometry.batch, geometry.k, *spatial)


def _graph(image: torch.Tensor, weight: torch.Tensor, geometry: _Geometry, dtype: _Dtype):
    output_shape = _output_shape(geometry)
    out_dtype = _output_dtype(dtype)
    output = torch.empty(output_shape, dtype=out_dtype.torch_dtype, device="cuda", memory_format=torch.channels_last_3d)
    graph = cudnn.pygraph(io_data_type=dtype.cudnn_dtype, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    x, w = graph.tensor_like(image, name="image"), graph.tensor_like(weight, name="weight")
    y = graph.conv_fprop(x, w, pre_padding=geometry.pre_padding, post_padding=geometry.post_padding, stride=geometry.stride, dilation=(1, 1, 1))
    y.set_output(True).set_data_type(out_dtype.cudnn_dtype).set_dim(output.shape).set_stride(output.stride())
    return graph, (x, w, y), output


def _run(image: torch.Tensor, weight: torch.Tensor, geometry: _Geometry, dtype: _Dtype) -> torch.Tensor:
    graph, (x, w, y), output = _graph(image, weight, geometry, dtype)
    select_and_build_frost_plan(graph, "frost_conv_fprop")
    workspace = torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    output.fill_(float("nan"))
    graph.execute({x: image, w: weight, y: output}, workspace)
    torch.cuda.synchronize()
    return output


def _reference(image: torch.Tensor, weight: torch.Tensor, geometry: _Geometry) -> torch.Tensor:
    pre, post = geometry.pre_padding, geometry.post_padding
    padded = torch.nn.functional.pad(image.double(), (pre[2], post[2], pre[1], post[1], pre[0], post[0]))
    return torch.nn.functional.conv3d(padded, weight.double(), stride=geometry.stride)


@pytest.mark.L1
@pytest.mark.parametrize("geometry", _GEOMETRIES, ids=lambda geometry: geometry.name)
@pytest.mark.parametrize("dtype,channels", _CHANNEL_CASES, ids=[f"{dtype.name}-c{channels}" for dtype, channels in _CHANNEL_CASES])
def test_frost_conv_channel_tail_matches_reference(monkeypatch, dtype: _Dtype, channels: int, geometry: _Geometry) -> None:
    """Every input dtype reduces a partial final channel tile like a float64 convolution."""
    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    assert channels % dtype.channel_tile, "cases must end in a partial channel tile"

    image = make_input((geometry.batch, channels, *geometry.spatial), dtype.torch_dtype, seed=1234)
    weight = make_input((geometry.k, channels, *geometry.filter), dtype.torch_dtype, seed=5678)
    reference = _reference(image, weight, geometry)
    assert tuple(reference.shape) == _output_shape(geometry)
    output = _run(image, weight, geometry, dtype)

    out_dtype = _output_dtype(dtype).torch_dtype
    epsilon = float(torch.finfo(out_dtype).eps)
    # Quarter-integer inputs make every product and FP32 partial sum exact, so
    # the result is the reference rounded once to the output dtype.
    torch.testing.assert_close(output.float(), reference.to(out_dtype).float(), atol=2 * epsilon, rtol=2 * epsilon)


def _poisoned_channels_last(ndhwc: torch.Tensor) -> torch.Tensor:
    """Copy NDHWC data into storage followed by NaN; return the NCDHW channels-last view."""
    storage = torch.full((ndhwc.numel() + 256,), float("nan"), device=ndhwc.device).to(ndhwc.dtype)
    view = storage[: ndhwc.numel()].view(ndhwc.shape)
    view.copy_(ndhwc)
    return view.permute(0, 4, 1, 2, 3)


@pytest.mark.L0
@pytest.mark.parametrize("dtype,channels", [(_BF16, 40), (_BF16, 72), (_FP32, 12), (_FP8, 48)], ids=["bf16-c40", "bf16-c72", "fp32-c12", "fp8_e4m3-c48"])
def test_frost_conv_channel_tail_matches_explicit_zero_padding(monkeypatch, dtype: _Dtype, channels: int) -> None:
    """A partial tile reuses the aligned artifact, is bit-identical to zero-padding C, and reads nothing past C.

    Inside the tensor, lanes past C would read the next pixel's or filter
    position's channels; after the last row they would read NaN.
    """
    from cudnn.conv.frost.templates import sm100_conv_fprop

    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    geometry = _GEOMETRIES[0]
    padded_channels = -(-channels // dtype.channel_tile) * dtype.channel_tile
    generator = torch.Generator(device="cuda").manual_seed(4321)
    image = torch.randn((geometry.batch, *geometry.spatial, channels), generator=generator, device="cuda").to(dtype.torch_dtype)
    weight = (torch.randn((geometry.k, *geometry.filter, channels), generator=generator, device="cuda") * 0.25).to(dtype.torch_dtype)

    tail = _run(_poisoned_channels_last(image), _poisoned_channels_last(weight), geometry, dtype)
    # The aligned zero-padded shape must reuse the artifact compiled for the tail.
    monkeypatch.setattr(sm100_conv_fprop.cute, "compile", lambda *a, **k: pytest.fail("aligned C recompiled instead of reusing the channel-tail artifact"))
    extra = padded_channels - channels
    zero_padded = _run(
        _poisoned_channels_last(torch.nn.functional.pad(image.float(), (0, extra)).to(dtype.torch_dtype)),
        _poisoned_channels_last(torch.nn.functional.pad(weight.float(), (0, extra)).to(dtype.torch_dtype)),
        geometry,
        dtype,
    )

    assert torch.isfinite(tail.float()).all()
    assert torch.equal(tail, zero_padded)


@pytest.mark.L1
@pytest.mark.parametrize("channels", [40, 64])
@pytest.mark.parametrize("mode", [cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK, cudnn.heur_mode.OPENSOURCE])
def test_frost_conv_channel_tail_stays_behind_cudnn_by_default(monkeypatch, channels: int, mode) -> None:
    """Prefer cuDNN for partial channel tiles and all dense SM107 shapes."""
    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    geometry = _GEOMETRIES[0]
    image = make_input((geometry.batch, channels, *geometry.spatial), torch.bfloat16, seed=610)
    weight = make_input((geometry.k, channels, *geometry.filter), torch.bfloat16, seed=611)
    reference = _reference(image, weight, geometry)
    graph, (x, w, y), output = _graph(image, weight, geometry, _BF16)
    graph.validate()
    graph.build_operation_graph()
    graph.create_execution_plans([mode])
    names = [graph.get_plan_name_at_index(i) for i in range(len(graph.plans))]
    index = names.index("frost_conv_fprop")
    if mode == cudnn.heur_mode.OPENSOURCE or (channels == 64 and torch.cuda.get_device_capability() != (10, 7)):
        assert index == 0, names
    else:
        assert index > 0, names

    graph.select_plan(index)
    graph.check_support()
    graph.build_plans()
    workspace = torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    graph.execute({x: image, w: weight, y: output}, workspace)
    torch.cuda.synchronize()
    epsilon = float(torch.finfo(torch.bfloat16).eps)
    torch.testing.assert_close(output.float(), reference.to(torch.bfloat16).float(), atol=2 * epsilon, rtol=2 * epsilon)
