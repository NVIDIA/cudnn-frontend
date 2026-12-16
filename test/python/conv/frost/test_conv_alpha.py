# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dense FROST convolution forward with a runtime FP32 accumulator scale (alpha).

The graph engine does not pass alpha yet, so these tests compile the template
directly, the way an ahead-of-time build does.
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

_TILE = ConvTileConfig(128, 128, 128, 1)
_DTYPES = {"bf16": (torch.bfloat16, cutlass.BFloat16), "fp16": (torch.float16, cutlass.Float16)}
# 3x3x3 with padding at every filter position; 210 output pixels span two M tiles.
_BATCH, _SPATIAL, _FILTER, _PAD, _K = 2, (3, 5, 7), (3, 3, 3), (1, 1, 1), 40
_NO_SCALE = object()


def _compile(dtype, channel_tail: bool, epilogue: str, alpha):
    """Compile the template; ``alpha`` is a runtime ``Float32`` or ``_NO_SCALE``."""
    device, gpu_arch = build_target()
    with device_context(device):
        kernel = conv._FpropKernel(cutlass.Float32, _TILE)
        channel_div = 128 // dtype.width if channel_tail else _TILE.cta_tile_k(dtype.width)
        fake_n, fake_c, fake_k = cute.sym_int(), cute.sym_int(divisibility=channel_div), cute.sym_int(divisibility=128 // dtype.width)
        image = make_fake_compact_tensor(
            dtype, (fake_n, cute.sym_int(), cute.sym_int(), cute.sym_int(), fake_c), stride_order=(4, 3, 2, 1, 0), assumed_align=16
        )
        weight = make_fake_compact_tensor(
            dtype, (fake_k, cute.sym_int(), cute.sym_int(), cute.sym_int(), fake_c), stride_order=(4, 3, 2, 1, 0), assumed_align=16
        )
        output = make_fake_compact_tensor(
            dtype, (fake_n, cute.sym_int(), cute.sym_int(), cute.sym_int(), fake_k), stride_order=(4, 3, 2, 1, 0), assumed_align=16
        )
        geometry = (cutlass.Int32(0),) * 3
        clusters = utils.HardwareInfo().get_max_active_clusters(_TILE.cluster_shape_mn[0] * _TILE.cluster_shape_mn[1])
        scale = () if alpha is _NO_SCALE else (alpha,)
        launch = cute.compile(
            kernel,
            image,
            weight,
            output,
            cutlass.Int32(clusters),
            make_fake_stream(),
            geometry,
            geometry,
            geometry,
            geometry,
            get_epilogue_op(epilogue, ()),
            None,
            *scale,
            options=f"--enable-tvm-ffi --gpu-arch {gpu_arch}",
        )
    return launch, clusters


def _run(compiled, image: torch.Tensor, weight: torch.Tensor, *alpha) -> torch.Tensor:
    launch, clusters = compiled
    out_dtype = image.dtype
    spatial = tuple(size + 2 * pad - extent + 1 for size, extent, pad in zip(_SPATIAL, _FILTER, _PAD))
    output = torch.full((_BATCH, _K, *spatial), float("nan"), dtype=out_dtype, device="cuda").contiguous(memory_format=torch.channels_last_3d)
    stream = cuda_driver.CUstream(torch.cuda.current_stream().cuda_stream)
    pad = tuple(cutlass.Int32(v) for v in _PAD)
    ones = (cutlass.Int32(1),) * 3
    launch(
        image.permute(0, 2, 3, 4, 1),
        weight.permute(0, 2, 3, 4, 1),
        output.permute(0, 2, 3, 4, 1),
        clusters,
        stream,
        pad,
        pad,
        ones,
        ones,
        # The launcher keeps a positional slot for the absent padded-plane flags.
        *((None, *alpha) if alpha else ()),
    )
    torch.cuda.synchronize()
    return output


def _inputs(torch_dtype: torch.dtype, channels: int) -> tuple[torch.Tensor, torch.Tensor]:
    image = make_input((_BATCH, channels, *_SPATIAL), torch_dtype, seed=2468)
    weight = make_input((_K, channels, *_FILTER), torch_dtype, seed=1357)
    return image, weight


def _reference(image: torch.Tensor, weight: torch.Tensor, alpha: float, epilogue: str) -> torch.Tensor:
    accumulator = torch.nn.functional.conv3d(image.double(), weight.double(), padding=_PAD)
    scaled = alpha * accumulator
    return scaled.clamp_min(0.0) if epilogue == "relu" else scaled


@pytest.mark.parametrize("epilogue", ["identity", "relu"])
@pytest.mark.parametrize("channels", [64, 40], ids=["c64-whole-tile", "c40-channel-tail"])
@pytest.mark.parametrize("dtype_name", sorted(_DTYPES))
def test_frost_conv_alpha_scales_accumulator_before_epilogue(dtype_name: str, channels: int, epilogue: str) -> None:
    """One artifact applies each runtime alpha as epilogue(alpha * acc)."""
    torch_dtype, dtype = _DTYPES[dtype_name]
    compiled = _compile(dtype, channel_tail=channels % 64 != 0, epilogue=epilogue, alpha=cutlass.Float32(1.0))
    image, weight = _inputs(torch_dtype, channels)
    epsilon = float(torch.finfo(torch_dtype).eps)
    for alpha in (2.0, -0.5):
        output = _run(compiled, image, weight, cutlass.Float32(alpha))
        expected = _reference(image, weight, alpha, epilogue).to(torch_dtype)
        # Quarter-integer inputs and power-of-two alphas keep every FP32 step
        # exact, so the result is the reference rounded once to the output dtype.
        torch.testing.assert_close(output.float(), expected.float(), atol=2 * epsilon, rtol=2 * epsilon)


@pytest.mark.parametrize("channels", [64, 40], ids=["c64-whole-tile", "c40-channel-tail"])
def test_frost_conv_alpha_one_matches_unscaled_kernel(channels: int) -> None:
    """alpha = 1 is bit-identical to the artifact compiled without alpha."""
    torch_dtype, dtype = _DTYPES["bf16"]
    channel_tail = channels % 64 != 0
    generator = torch.Generator(device="cuda").manual_seed(97)
    image = torch.randn((_BATCH, channels, *_SPATIAL), generator=generator, device="cuda").to(torch_dtype)
    weight = torch.randn((_K, channels, *_FILTER), generator=generator, device="cuda").to(torch_dtype)
    image = image.contiguous(memory_format=torch.channels_last_3d)
    weight = weight.contiguous(memory_format=torch.channels_last_3d)

    scaled = _run(_compile(dtype, channel_tail, "identity", cutlass.Float32(1.0)), image, weight, cutlass.Float32(1.0))
    unscaled = _run(_compile(dtype, channel_tail, "identity", _NO_SCALE), image, weight)

    assert torch.isfinite(scaled.float()).all()
    assert torch.equal(scaled, unscaled)
