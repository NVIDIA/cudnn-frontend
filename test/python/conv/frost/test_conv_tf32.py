# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dense FROST convolution forward on FP32 data, which the tensor cores multiply as TF32.

These tests compile the template directly, the way an ahead-of-time build does:
FP32 input, filter and output, an FP32 accumulator, runtime alpha and beta, and
an input-channel count that ends in a partial channel tile.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import pytest
import torch
from cuda.bindings import driver as cuda_driver
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream

from cudnn.conv.frost import ConvVariantConfig
from cudnn.conv.frost.templates import sm100_conv_fprop as conv
from cudnn.conv.frost.templates.epilogue import get_epilogue_op
from cudnn.conv.frost.tile_config import ConvTileConfig
from cudnn.frost.device import build_target, device_context

from utils import make_input, requires_dense_cutedsl, requires_frost_conv_sm

pytestmark = [pytest.mark.L0, requires_frost_conv_sm, requires_dense_cutedsl]

# Every epilogue datapath: three tiles store through the 32-column swizzled
# epilogue and take beta; 64 rows on one CTA store through stmatrix and take
# alpha only.
_TILES = {
    "m128-1cta": ConvTileConfig(128, 128, 128, 1),
    "m128-2cta": ConvTileConfig(128, 128, 128, 2),
    "m64-2cta-banded": ConvTileConfig(64, 128, 128, 2),
    "m64-1cta-stmatrix": ConvTileConfig(64, 128, 128, 1),
}
_TAKES_BETA = {"m128-1cta", "m128-2cta", "m64-2cta-banded"}
# A 128-byte channel tile holds 32 FP32 channels, so C = 36 is one whole tile
# plus a 4-channel tail. K = 60 is a multiple of the 4-element (16-byte) vector
# but not of 8, and leaves a partial N tile.
_BATCH, _CHANNELS, _SPATIAL, _FILTER, _PAD, _K = 2, 36, (3, 5, 7), (3, 3, 3), (1, 1, 1), 60
_OUTPUT_SPATIAL = tuple(size + 2 * pad - extent + 1 for size, extent, pad in zip(_SPATIAL, _FILTER, _PAD))
_ALPHA = 2.0
_VECTOR = 128 // 32


def _fake(n, k):
    shape = (n, cute.sym_int(), cute.sym_int(), cute.sym_int(), k)
    return make_fake_compact_tensor(cutlass.Float32, shape, stride_order=(4, 3, 2, 1, 0), assumed_align=16)


def _compile(tile: ConvTileConfig, epilogue: str, with_beta: bool):
    """Compile an FP32 kernel with runtime alpha, and beta when the tile takes it (the source is the output)."""
    device, gpu_arch = build_target()
    with device_context(device):
        kernel = conv._FpropKernel(cutlass.Float32, tile)
        # The channel-tail promise: 16-byte channel rows, not whole channel tiles.
        fake_n, fake_k, fake_c = cute.sym_int(), cute.sym_int(divisibility=_VECTOR), cute.sym_int(divisibility=_VECTOR)
        geometry = (cutlass.Int32(0),) * 3
        clusters = utils.HardwareInfo().get_max_active_clusters(tile.cluster_shape_mn[0] * tile.cluster_shape_mn[1])
        beta = (cutlass.Float32(0.0),) if with_beta else ()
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
            *beta,
            options=f"--enable-tvm-ffi --gpu-arch {gpu_arch}",
        )
    return launch, clusters, with_beta


def _run(compiled, image: torch.Tensor, weight: torch.Tensor, output: torch.Tensor, beta: float = 0.0) -> torch.Tensor:
    """Launch into ``output`` (NCDHW, channels-last memory) and return it."""
    launch, clusters, with_beta = compiled
    stream = cuda_driver.CUstream(torch.cuda.current_stream().cuda_stream)
    pad = tuple(cutlass.Int32(v) for v in _PAD)
    ones = (cutlass.Int32(1),) * 3
    to_ndhwc = lambda t: t.permute(0, 2, 3, 4, 1)  # noqa: E731
    beta_args = (cutlass.Float32(beta),) if with_beta else ()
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
        *beta_args,
    )
    torch.cuda.synchronize()
    return output


def _channels_last(values: torch.Tensor) -> torch.Tensor:
    output = torch.empty(values.shape, dtype=torch.float32, device="cuda", memory_format=torch.channels_last_3d)
    return output.copy_(values)


def _half_steps(shape: tuple[int, ...], seed: int) -> torch.Tensor:
    """Values in {-1, -0.5, 0, 0.5, 1}: exact in TF32."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    values = torch.randint(-2, 3, shape, dtype=torch.int32, device="cuda", generator=generator).to(torch.float32) * 0.5
    return _channels_last(values)


def _convolution(image: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.conv3d(image.double().cpu(), weight.double().cpu(), padding=_PAD).to(image.device)


def _nan_output() -> torch.Tensor:
    return _channels_last(torch.full((_BATCH, _K, *_OUTPUT_SPATIAL), float("nan"), device="cuda"))


def _truncate_to_tf32(values: torch.Tensor) -> torch.Tensor:
    """Clear the 13 low mantissa bits, which TF32 multiplication ignores."""
    return (values.view(torch.int32) & ~0x1FFF).view(torch.float32)


@pytest.mark.host_only(100)
def test_conv_variant_config_fp32_describes_a_tf32_kernel() -> None:
    """FP32 data takes 32 channels per 128-byte tile, the 8-deep TF32 instruction, and its own symbol."""
    tile = _TILES["m128-1cta"]
    for channel_tail in (False, True):
        config = ConvVariantConfig(tile=tile, ab_dtype="fp32", epilogue="relu", channel_tail=channel_tail)
        assert config.k == 32
        assert config.mma_inst_shape_mnk == (128, 128, 8)
        assert config.channel_divisibility == (4 if channel_tail else 32)
    assert ConvVariantConfig(tile=tile, ab_dtype="fp32").symbol == "frost_fp32_128x128x128_1cta_identity"
    assert ConvVariantConfig(tile=tile, ab_dtype="fp32", channel_tail=True).symbol == "frost_conv_fprop_fp32_128x128x128_1cta_identity_ctail"


@pytest.mark.parametrize("tile_name", sorted(_TILES))
def test_frost_conv_fp32_exact_sums_with_a_channel_tail(tile_name: str) -> None:
    """relu(alpha * acc + beta * y) is exact when the inputs are exact in TF32.

    Each product is 0, +-0.25, +-0.5 or +-1 and there are 972 per output, so every
    partial sum is a multiple of 0.25 below 1024, which FP32 holds exactly in any
    order. The scaled sum and the blend with a quarter-integer source are exact
    too, so the output must equal the reference bit for bit. A dropped channel
    tail, a misread accumulator or a wrong store width all break that.
    """
    with_beta = tile_name in _TAKES_BETA
    compiled = _compile(_TILES[tile_name], "relu", with_beta)
    image = _half_steps((_BATCH, _CHANNELS, *_SPATIAL), seed=2468)
    weight = _half_steps((_K, _CHANNELS, *_FILTER), seed=1357)
    accumulator = _convolution(image, weight)
    assert accumulator.abs().max() > 4.0
    # Without beta, or at beta == 0, the source is never read: a NaN output buffer stays harmless.
    output = _run(compiled, image, weight, _nan_output())
    torch.testing.assert_close(output.double(), (_ALPHA * accumulator).clamp_min(0.0), atol=0.0, rtol=0.0)
    if with_beta:
        source = make_input((_BATCH, _K, *_OUTPUT_SPATIAL), torch.float32, seed=8642)
        for beta in (1.0, -0.5):
            output = _run(compiled, image, weight, source.clone(), beta)
            expected = (_ALPHA * accumulator + beta * source.double()).clamp_min(0.0)
            torch.testing.assert_close(output.double(), expected, atol=0.0, rtol=0.0)


def test_frost_conv_fp32_multiplies_in_tf32() -> None:
    """General FP32 inputs are multiplied as TF32: the low 13 mantissa bits are dropped.

    The output matches a reference built from truncated inputs up to FP32
    summation order, and differs from the full-FP32 reference by TF32's
    precision.
    """
    compiled = _compile(_TILES["m128-1cta"], "identity", with_beta=True)
    generator = torch.Generator(device="cuda").manual_seed(97)
    image = _channels_last(torch.randn((_BATCH, _CHANNELS, *_SPATIAL), generator=generator, device="cuda"))
    weight = _channels_last(torch.randn((_K, _CHANNELS, *_FILTER), generator=generator, device="cuda"))
    output = _run(compiled, image, weight, _nan_output()).double()

    def relative_error(expected: torch.Tensor) -> float:
        expected = _ALPHA * expected
        return float((output - expected).norm() / expected.norm())

    assert torch.isfinite(output).all()
    assert relative_error(_convolution(_truncate_to_tf32(image), _truncate_to_tf32(weight))) < 1e-5
    assert 1e-4 < relative_error(_convolution(image, weight)) < 2e-3
