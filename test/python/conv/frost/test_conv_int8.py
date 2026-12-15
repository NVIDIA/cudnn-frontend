# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dense FROST convolution forward with INT8 image, filter and output.

The MMA accumulates in INT32. The epilogue converts the accumulator to FP32,
computes epilogue(alpha * acc + beta * source) in FP32, then rounds to nearest
even and saturates to INT8. The graph engine does not offer INT8 yet, so these
tests compile the template directly, the way an ahead-of-time build does.

Small integer inputs keep the accumulator exact in FP32, and power-of-two scales
keep every FP32 step exact, so the output must equal the reference bit for bit.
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

from utils import requires_dense_cutedsl, requires_frost_conv_sm

pytestmark = [pytest.mark.L0, requires_frost_conv_sm, requires_dense_cutedsl]

# Three tiles store through the 32-column swizzled epilogue. A 64-row single-CTA
# tile with an 8-bit output stores through the SIMT epilogue: each thread holds
# 32 contiguous channels of one row.
_TILES = {
    "m128-1cta": ConvTileConfig(128, 128, 128, 1),
    "m128-2cta": ConvTileConfig(128, 128, 128, 2),
    "m64-2cta-banded": ConvTileConfig(64, 128, 128, 2),
    "m64-1cta-simt": ConvTileConfig(64, 128, 128, 1),
}
# C = 48 is a partial 128-channel tile (16-byte rows), as in the INT8 instances
# cuDNN routes to its INT8 implicit-GEMM engine. K = 80 leaves a partial N tile.
# 3x3x3 with padding at every filter position; 210 output pixels leave partial M tiles.
_BATCH, _CHANNELS, _SPATIAL, _FILTER, _PAD, _K = 2, 48, (3, 5, 7), (3, 3, 3), (1, 1, 1), 80
_OUTPUT_SPATIAL = tuple(size + 2 * pad - extent + 1 for size, extent, pad in zip(_SPATIAL, _FILTER, _PAD))
# Accumulators are multiples of 1, so alpha = 1/16 lands on halves (ties) and
# beyond +-127 (saturation) often enough to test both.
_ALPHA = 0.0625


def _fake(n, k):
    shape = (n, cute.sym_int(), cute.sym_int(), cute.sym_int(), k)
    return make_fake_compact_tensor(cutlass.Int8, shape, stride_order=(4, 3, 2, 1, 0), assumed_align=16)


def _compile(tile: ConvTileConfig, epilogue: str, *, beta: bool, separate_source: bool = False):
    """Compile with runtime alpha, and runtime beta when ``beta`` is set."""
    device, gpu_arch = build_target()
    with device_context(device):
        kernel = conv._FpropKernel(cutlass.Int32, tile)
        # 16-byte rows: C and K are multiples of 16 INT8 channels.
        fake_n, fake_k, fake_c = cute.sym_int(), cute.sym_int(divisibility=16), cute.sym_int(divisibility=16)
        image = make_fake_compact_tensor(
            cutlass.Int8, (fake_n, cute.sym_int(), cute.sym_int(), cute.sym_int(), fake_c), stride_order=(4, 3, 2, 1, 0), assumed_align=16
        )
        weight = make_fake_compact_tensor(
            cutlass.Int8, (fake_k, cute.sym_int(), cute.sym_int(), cute.sym_int(), fake_c), stride_order=(4, 3, 2, 1, 0), assumed_align=16
        )
        geometry = (cutlass.Int32(0),) * 3
        clusters = utils.HardwareInfo().get_max_active_clusters(tile.cluster_shape_mn[0] * tile.cluster_shape_mn[1])
        scales = (cutlass.Float32(1.0),)
        if beta:
            scales += (cutlass.Float32(0.0),)
            if separate_source:
                scales += (_fake(fake_n, fake_k),)
        launch = cute.compile(
            kernel,
            image,
            weight,
            _fake(fake_n, fake_k),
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


def _int8(shape: tuple[int, ...], seed: int, low: int = -8, high: int = 8) -> torch.Tensor:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    values = torch.randint(low, high + 1, shape, dtype=torch.int8, device="cuda", generator=generator)
    # Allocate channels-last explicitly so degenerate extents keep compact strides.
    output = torch.empty(shape, dtype=torch.int8, device="cuda", memory_format=torch.channels_last_3d)
    return output.copy_(values)


def _inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    image = _int8((_BATCH, _CHANNELS, *_SPATIAL), seed=2468)
    weight = _int8((_K, _CHANNELS, *_FILTER), seed=1357)
    source = _int8((_BATCH, _K, *_OUTPUT_SPATIAL), seed=8642, low=-128, high=127)
    return image, weight, source


def _filled_output(value: int) -> torch.Tensor:
    shape = (_BATCH, _K, *_OUTPUT_SPATIAL)
    return torch.full(shape, value, dtype=torch.int8, device="cuda").contiguous(memory_format=torch.channels_last_3d)


def _reference(image, weight, source, alpha: float, beta: float, epilogue: str) -> torch.Tensor:
    """FP32 epilogue over the exact accumulator, then round half to even and saturate."""
    accumulator = torch.nn.functional.conv3d(image.double(), weight.double(), padding=_PAD)
    assert accumulator.abs().max() < 2**24, "the accumulator must convert to FP32 exactly"
    value = accumulator.float() * alpha
    if beta != 0.0:
        value = value + beta * source.float()
    if epilogue == "relu":
        value = value.clamp_min(0.0)
    return torch.round(value).clamp(-128, 127).to(torch.int8)


def _assert_exercises_rounding(image, weight, source, alpha: float, beta: float) -> None:
    """Guard the data: some results must be ties and some must saturate."""
    value = torch.nn.functional.conv3d(image.double(), weight.double(), padding=_PAD) * alpha + beta * source.double()
    assert ((value - value.floor()) == 0.5).any(), "no ties: round-half-even is untested"
    assert (value.abs() > 128).any(), "nothing saturates"


@pytest.mark.parametrize("tile_name", sorted(_TILES))
def test_frost_conv_int8_rounds_half_to_even_and_saturates(tile_name: str) -> None:
    """alpha * acc is rounded half to even and clamped to [-128, 127]."""
    compiled = _compile(_TILES[tile_name], "identity", beta=False)
    image, weight, source = _inputs()
    _assert_exercises_rounding(image, weight, source, _ALPHA, 0.0)
    output = _run(compiled, image, weight, _filled_output(0), cutlass.Float32(_ALPHA))
    assert torch.equal(output, _reference(image, weight, source, _ALPHA, 0.0, "identity"))


@pytest.mark.parametrize("tile_name", sorted(_TILES))
def test_frost_conv_int8_beta_adds_previous_output_before_epilogue(tile_name: str) -> None:
    """In place: relu(alpha * acc + beta * y) overwrites y for each runtime beta."""
    compiled = _compile(_TILES[tile_name], "relu", beta=True)
    image, weight, source = _inputs()
    for beta in (1.0, -0.5):
        output = _run(compiled, image, weight, source.clone(), cutlass.Float32(_ALPHA), cutlass.Float32(beta))
        assert torch.equal(output, _reference(image, weight, source, _ALPHA, beta, "relu"))


@pytest.mark.parametrize("tile_name", ["m128-1cta", "m64-1cta-simt"])
def test_frost_conv_int8_beta_reads_separate_source(tile_name: str) -> None:
    """A separate source tensor leaves the output's previous contents unread."""
    compiled = _compile(_TILES[tile_name], "identity", beta=True, separate_source=True)
    image, weight, source = _inputs()
    output = _run(compiled, image, weight, _filled_output(127), cutlass.Float32(_ALPHA), cutlass.Float32(-0.5), source)
    assert torch.equal(output, _reference(image, weight, source, _ALPHA, -0.5, "identity"))


@pytest.mark.parametrize("tile_name", ["m128-1cta", "m64-2cta-banded", "m64-1cta-simt"])
def test_frost_conv_int8_beta_zero_matches_kernel_without_beta(tile_name: str) -> None:
    """beta = 0 never reads the source and is bit-identical to the beta-free artifact."""
    tile = _TILES[tile_name]
    image, weight, _ = _inputs()
    alpha = cutlass.Float32(_ALPHA)
    # The in-place source is all 127, so a read would change the output.
    with_beta = _run(_compile(tile, "identity", beta=True), image, weight, _filled_output(127), alpha, cutlass.Float32(0.0))
    without_beta = _run(_compile(tile, "identity", beta=False), image, weight, _filled_output(127), alpha)
    assert torch.equal(with_beta, without_beta)
