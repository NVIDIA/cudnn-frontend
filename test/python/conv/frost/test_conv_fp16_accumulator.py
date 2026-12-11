# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dense FROST convolution forward with an FP16 accumulator.

The tensor cores sum FP16 products into FP16 partial sums; the epilogue widens
them to FP32 for alpha, beta and the activation. The graph engine computes in
FP32 only, so these tests compile the template directly, the way an
ahead-of-time build does.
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

# The three tiles that store through the 32-column swizzled epilogue: one CTA,
# two CTAs with 128 rows each, and two CTAs with 64 rows split into two
# 64-channel bands.
_TILES = {
    "m128-1cta": ConvTileConfig(128, 128, 128, 1),
    "m128-2cta": ConvTileConfig(128, 128, 128, 2),
    "m64-2cta-banded": ConvTileConfig(64, 128, 128, 2),
}
# 3x3x3 with padding at every filter position. 210 output pixels leave partial
# M tiles, and K = 72 leaves one 8-channel vector in the second 64-channel band.
_BATCH, _CHANNELS, _SPATIAL, _FILTER, _PAD, _K = 2, 64, (3, 5, 7), (3, 3, 3), (1, 1, 1), 72
_OUTPUT_SPATIAL = tuple(size + 2 * pad - extent + 1 for size, extent, pad in zip(_SPATIAL, _FILTER, _PAD))
_ALPHA = 2.0


def _fake(n, k):
    shape = (n, cute.sym_int(), cute.sym_int(), cute.sym_int(), k)
    return make_fake_compact_tensor(cutlass.Float16, shape, stride_order=(4, 3, 2, 1, 0), assumed_align=16)


def _compile(accumulator, tile: ConvTileConfig, epilogue: str):
    """Compile an FP16 kernel with runtime alpha and beta (the source is the output)."""
    device, gpu_arch = build_target()
    with device_context(device):
        kernel = conv._FpropKernel(accumulator, tile)
        fake_n, fake_k = cute.sym_int(), cute.sym_int(divisibility=8)
        fake_c = cute.sym_int(divisibility=tile.cta_tile_k(16))
        geometry = (cutlass.Int32(0),) * 3
        clusters = utils.HardwareInfo().get_max_active_clusters(tile.cluster_shape_mn[0] * tile.cluster_shape_mn[1])
        launch = cute.compile(
            kernel,
            _fake(fake_n, fake_c),
            _fake(fake_k, fake_c),
            _fake(fake_n, fake_k),
            cutlass.Int32(clusters),
            make_fake_stream(),
            geometry,
            geometry,
            geometry,
            geometry,
            get_epilogue_op(epilogue, ()),
            None,
            cutlass.Float32(1.0),
            cutlass.Float32(0.0),
            options=f"--enable-tvm-ffi --gpu-arch {gpu_arch}",
        )
    return launch, clusters


def _run(compiled, image: torch.Tensor, weight: torch.Tensor, output: torch.Tensor, beta: float) -> torch.Tensor:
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
        cutlass.Float32(_ALPHA),
        cutlass.Float32(beta),
    )
    torch.cuda.synchronize()
    return output


def _half_steps(shape: tuple[int, ...], seed: int) -> torch.Tensor:
    """Values in {-0.5, 0, 0.5}, in channels-last memory."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    values = torch.randint(-1, 2, shape, dtype=torch.int32, device="cuda", generator=generator).to(torch.float32) * 0.5
    output = torch.empty(shape, dtype=torch.float16, device="cuda", memory_format=torch.channels_last_3d)
    return output.copy_(values)


def _convolution(image: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.conv3d(image.double().cpu(), weight.double().cpu(), padding=_PAD).to(image.device)


def _nan_output() -> torch.Tensor:
    shape = (_BATCH, _K, *_OUTPUT_SPATIAL)
    return torch.full(shape, float("nan"), dtype=torch.float16, device="cuda").contiguous(memory_format=torch.channels_last_3d)


@pytest.mark.parametrize("tile_name", sorted(_TILES))
def test_frost_conv_fp16_accumulator_exact_sums(tile_name: str) -> None:
    """relu(alpha * acc + beta * y) is exact when every FP16 partial sum is.

    Each product is 0 or +-0.25 and there are 1728 per output, so every partial
    sum is a multiple of 0.25 below 512 in magnitude, which FP16 holds exactly in
    any summation order. The scaling and blend are exact in FP32, so the output is
    the reference rounded once. An accumulator read as the wrong type gives zeros.
    """
    compiled = _compile(cutlass.Float16, _TILES[tile_name], "relu")
    image = _half_steps((_BATCH, _CHANNELS, *_SPATIAL), seed=2468)
    weight = _half_steps((_K, _CHANNELS, *_FILTER), seed=1357)
    source = make_input((_BATCH, _K, *_OUTPUT_SPATIAL), torch.float16, seed=8642)
    accumulator = _convolution(image, weight)
    assert accumulator.abs().max() > 2.0
    for beta in (0.0, 1.0, -0.5):
        output = _run(compiled, image, weight, source.clone(), beta)
        expected = (_ALPHA * accumulator + beta * source.double()).clamp_min(0.0)
        epsilon = float(torch.finfo(torch.float16).eps)
        torch.testing.assert_close(output.float(), expected.half().float(), atol=2 * epsilon, rtol=2 * epsilon)


def test_frost_conv_fp16_accumulator_rounds_partial_sums() -> None:
    """With general inputs the FP16 build rounds its partial sums, unlike the FP32 build.

    Both builds stay close to a float64 reference, the FP16 one within a few FP16
    ulps, and they differ on most outputs.
    """
    tile = _TILES["m128-1cta"]
    generator = torch.Generator(device="cuda").manual_seed(97)
    image = (torch.randn((_BATCH, _CHANNELS, *_SPATIAL), generator=generator, device="cuda") * 0.5).half()
    weight = (torch.randn((_K, _CHANNELS, *_FILTER), generator=generator, device="cuda") * 0.5).half()
    image = image.contiguous(memory_format=torch.channels_last_3d)
    weight = weight.contiguous(memory_format=torch.channels_last_3d)
    expected = _ALPHA * _convolution(image, weight)

    def relative_error(output: torch.Tensor) -> float:
        return float((output.double() - expected).norm() / expected.norm())

    acc16 = _run(_compile(cutlass.Float16, tile, "identity"), image, weight, _nan_output(), 0.0)
    acc32 = _run(_compile(cutlass.Float32, tile, "identity"), image, weight, _nan_output(), 0.0)

    assert torch.isfinite(acc16.float()).all()
    assert relative_error(acc16) < 4e-3
    assert relative_error(acc32) < relative_error(acc16) / 2
    assert (acc16 != acc32).double().mean() > 0.5


@pytest.mark.host_only(100)
def test_frost_conv_fp16_accumulator_refuses_tiles_without_the_swizzled_epilogue() -> None:
    """A 64-row single-CTA tile stores through stmatrix, which reads FP32 accumulators only."""
    with pytest.raises(ValueError, match="FP16 accumulator needs the swizzled epilogue"):
        _compile(cutlass.Float16, ConvTileConfig(64, 128, 128, 1), "identity")
