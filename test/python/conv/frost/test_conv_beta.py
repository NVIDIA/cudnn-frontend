# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dense FROST convolution forward that adds a scaled source tensor (beta).

The kernel writes epilogue(alpha * acc + beta * source), where the source is the
previous output or a separate tensor. The graph engine does not pass beta yet,
so these tests compile the template directly, the way an ahead-of-time build does.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import pytest
import torch
from cuda.bindings import driver as cuda_driver
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream

from cudnn.conv.frost.templates import sm100_conv_fprop as conv
from cudnn.conv.frost.templates.epilogue import get_epilogue_op
from cudnn.conv.frost.tile_config import ConvTileConfig
from cudnn.frost.device import build_target, device_context

from utils import make_input, requires_dense_cutedsl, requires_frost_conv_sm

pytestmark = [pytest.mark.L0, requires_frost_conv_sm, requires_dense_cutedsl]

_DTYPES = {"bf16": (torch.bfloat16, cutlass.BFloat16), "fp16": (torch.float16, cutlass.Float16)}
# Three tiles store through the 32-column swizzled epilogue: one CTA, two CTAs
# with 128 rows each, and two CTAs with 64 rows split into two 64-channel bands.
# A 64-row single-CTA tile stores 16-byte stmatrix fragments, two rows apart.
_TILES = {
    "m128-1cta": ConvTileConfig(128, 128, 128, 1),
    "m128-2cta": ConvTileConfig(128, 128, 128, 2),
    "m64-2cta-banded": ConvTileConfig(64, 128, 128, 2),
    "m64-1cta-stmatrix": ConvTileConfig(64, 128, 128, 1),
}
# 3x3x3 with padding at every filter position. 210 output pixels leave partial
# M tiles, and K = 72 leaves one 8-channel vector in the second 64-channel band
# (half of the last 16-channel stmatrix subtile).
_BATCH, _CHANNELS, _SPATIAL, _FILTER, _PAD, _K = 2, 64, (3, 5, 7), (3, 3, 3), (1, 1, 1), 72
_OUTPUT_SPATIAL = tuple(size + 2 * pad - extent + 1 for size, extent, pad in zip(_SPATIAL, _FILTER, _PAD))
_ALPHA = 2.0


def _fake(dtype, n, k):
    shape = (n, cute.sym_int(), cute.sym_int(), cute.sym_int(), k)
    return make_fake_compact_tensor(dtype, shape, stride_order=(4, 3, 2, 1, 0), assumed_align=16)


def _compile(dtype, tile: ConvTileConfig, epilogue: str, *, beta: bool, separate_source: bool = False, channel_tail: bool = False):
    """Compile with runtime alpha, and runtime beta when ``beta`` is set.

    ``channel_tail`` admits any C with 16-byte rows instead of whole channel tiles.
    """
    device, gpu_arch = build_target()
    with device_context(device):
        kernel = conv._FpropKernel(cutlass.Float32, tile)
        fake_n, fake_k = cute.sym_int(), cute.sym_int(divisibility=128 // dtype.width)
        fake_c = cute.sym_int(divisibility=128 // dtype.width if channel_tail else tile.cta_tile_k(dtype.width))
        image = make_fake_compact_tensor(
            dtype, (fake_n, cute.sym_int(), cute.sym_int(), cute.sym_int(), fake_c), stride_order=(4, 3, 2, 1, 0), assumed_align=16
        )
        weight = make_fake_compact_tensor(
            dtype, (fake_k, cute.sym_int(), cute.sym_int(), cute.sym_int(), fake_c), stride_order=(4, 3, 2, 1, 0), assumed_align=16
        )
        geometry = (cutlass.Int32(0),) * 3
        clusters = utils.HardwareInfo().get_max_active_clusters(tile.cluster_shape_mn[0] * tile.cluster_shape_mn[1])
        scales = (cutlass.Float32(1.0),)
        if beta:
            scales += (cutlass.Float32(0.0),)
            if separate_source:
                scales += (_fake(dtype, fake_n, fake_k),)
        launch = cute.compile(
            kernel,
            image,
            weight,
            _fake(dtype, fake_n, fake_k),
            cutlass.Int32(clusters),
            make_fake_stream(),
            geometry,
            geometry,
            geometry,
            geometry,
            get_epilogue_op(epilogue, ()),
            None,
            *scales,
            options=f"--enable-tvm-ffi --gpu-arch {gpu_arch}",
        )
    return launch, clusters


def _run(compiled, image: torch.Tensor, weight: torch.Tensor, output: torch.Tensor, *scales) -> torch.Tensor:
    """Launch into ``output`` (NCDHW, channels-last memory) and return it."""
    launch, clusters = compiled
    stream = cuda_driver.CUstream(torch.cuda.current_stream().cuda_stream)
    pad = tuple(cutlass.Int32(v) for v in _PAD)
    ones = (cutlass.Int32(1),) * 3
    to_ndhwc = lambda t: t.permute(0, 2, 3, 4, 1)  # noqa: E731
    launch(
        to_ndhwc(image),
        to_ndhwc(weight),
        to_ndhwc(output),
        clusters,
        stream,
        pad,
        pad,
        ones,
        ones,
        # The launcher keeps a positional slot for the absent padded-plane flags.
        None,
        *(to_ndhwc(s) if isinstance(s, torch.Tensor) else s for s in scales),
    )
    torch.cuda.synchronize()
    return output


def _inputs(torch_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    image = make_input((_BATCH, _CHANNELS, *_SPATIAL), torch_dtype, seed=2468)
    weight = make_input((_K, _CHANNELS, *_FILTER), torch_dtype, seed=1357)
    source = make_input((_BATCH, _K, *_OUTPUT_SPATIAL), torch_dtype, seed=8642)
    return image, weight, source


def _nan_output(torch_dtype: torch.dtype) -> torch.Tensor:
    shape = (_BATCH, _K, *_OUTPUT_SPATIAL)
    return torch.full(shape, float("nan"), dtype=torch_dtype, device="cuda").contiguous(memory_format=torch.channels_last_3d)


def _reference(image: torch.Tensor, weight: torch.Tensor, source: torch.Tensor, beta: float, epilogue: str) -> torch.Tensor:
    accumulator = torch.nn.functional.conv3d(image.double(), weight.double(), padding=_PAD)
    blended = _ALPHA * accumulator + beta * source.double()
    return blended.clamp_min(0.0) if epilogue == "relu" else blended


def _assert_matches(output: torch.Tensor, expected: torch.Tensor) -> None:
    # Quarter-integer inputs and power-of-two scales keep every FP32 step exact,
    # so the result is the reference rounded once to the output dtype.
    epsilon = float(torch.finfo(output.dtype).eps)
    torch.testing.assert_close(output.float(), expected.to(output.dtype).float(), atol=2 * epsilon, rtol=2 * epsilon)


@pytest.mark.parametrize("tile_name", sorted(_TILES))
@pytest.mark.parametrize("dtype_name", sorted(_DTYPES))
def test_frost_conv_beta_adds_previous_output_before_epilogue(dtype_name: str, tile_name: str) -> None:
    """In place: relu(alpha * acc + beta * y) overwrites y for each runtime beta."""
    torch_dtype, dtype = _DTYPES[dtype_name]
    compiled = _compile(dtype, _TILES[tile_name], "relu", beta=True)
    image, weight, source = _inputs(torch_dtype)
    for beta in (1.0, -0.5):
        output = _run(compiled, image, weight, source.clone(), cutlass.Float32(_ALPHA), cutlass.Float32(beta))
        _assert_matches(output, _reference(image, weight, source, beta, "relu"))


@pytest.mark.parametrize("dtype_name", sorted(_DTYPES))
def test_frost_conv_beta_stmatrix_source_ring_spans_tiles(dtype_name: str) -> None:
    """One CTA runs all eight tiles, so the source ring carries its stages across tiles.

    A 64-channel 16-bit tile has four subtiles, one per ring stage, so every
    stage's barrier phase flips once per tile. K = 72 gives two N tiles, the
    second with eight valid channels, over four M tiles.
    """
    torch_dtype, dtype = _DTYPES[dtype_name]
    launch, _ = _compile(dtype, ConvTileConfig(64, 64, 128, 1), "relu", beta=True)
    image, weight, source = _inputs(torch_dtype)
    for beta in (1.0, -0.5):
        output = _run((launch, 1), image, weight, source.clone(), cutlass.Float32(_ALPHA), cutlass.Float32(beta))
        _assert_matches(output, _reference(image, weight, source, beta, "relu"))


@pytest.mark.parametrize("tile_name", ["m128-1cta", "m64-1cta-stmatrix"])
def test_frost_conv_beta_reads_separate_source(tile_name: str) -> None:
    """A separate source tensor leaves the output's previous contents unread."""
    torch_dtype, dtype = _DTYPES["bf16"]
    compiled = _compile(dtype, _TILES[tile_name], "identity", beta=True, separate_source=True)
    image, weight, source = _inputs(torch_dtype)
    output = _run(compiled, image, weight, _nan_output(torch_dtype), cutlass.Float32(_ALPHA), cutlass.Float32(-0.5), source)
    _assert_matches(output, _reference(image, weight, source, -0.5, "identity"))


@pytest.mark.parametrize("tile_name", ["m128-1cta", "m64-2cta-banded", "m64-1cta-stmatrix"])
def test_frost_conv_beta_zero_matches_kernel_without_beta(tile_name: str) -> None:
    """beta = 0 never reads the source and is bit-identical to the beta-free artifact."""
    torch_dtype, dtype = _DTYPES["bf16"]
    tile = _TILES[tile_name]
    generator = torch.Generator(device="cuda").manual_seed(97)
    image = torch.randn((_BATCH, _CHANNELS, *_SPATIAL), generator=generator, device="cuda").to(torch_dtype)
    weight = torch.randn((_K, _CHANNELS, *_FILTER), generator=generator, device="cuda").to(torch_dtype)
    image = image.contiguous(memory_format=torch.channels_last_3d)
    weight = weight.contiguous(memory_format=torch.channels_last_3d)
    alpha = cutlass.Float32(_ALPHA)

    # The in-place source is all NaN, so any read would show up in the output.
    with_beta = _run(_compile(dtype, tile, "identity", beta=True), image, weight, _nan_output(torch_dtype), alpha, cutlass.Float32(0.0))
    without_beta = _run(_compile(dtype, tile, "identity", beta=False), image, weight, _nan_output(torch_dtype), alpha)

    assert torch.isfinite(with_beta.float()).all()
    assert torch.equal(with_beta, without_beta)


def test_frost_conv_beta_fp8_simt_epilogue_adds_previous_output() -> None:
    """A 64-row single-CTA tile with an 8-bit output stores through the SIMT epilogue.

    Each thread reads the 32 source channels it stores. FP8 rows are 16 bytes,
    so K = 80 (a partial N tile) replaces K = 72, and C = 64 is a partial
    128-channel tile.
    """
    torch_dtype, dtype = torch.float8_e4m3fn, cutlass.Float8E4M3FN
    compiled = _compile(dtype, ConvTileConfig(64, 128, 128, 1), "relu", beta=True, channel_tail=True)
    k = 80
    output_shape = (_BATCH, k, *_OUTPUT_SPATIAL)
    image = make_input((_BATCH, _CHANNELS, *_SPATIAL), torch_dtype, seed=2468)
    weight = make_input((k, _CHANNELS, *_FILTER), torch_dtype, seed=1357)
    source = make_input(output_shape, torch_dtype, seed=8642)
    for beta in (1.0, -0.5):
        output = _run(compiled, image, weight, source.clone(), cutlass.Float32(_ALPHA), cutlass.Float32(beta))
        _assert_matches(output, _reference(image, weight, source, beta, "relu"))
