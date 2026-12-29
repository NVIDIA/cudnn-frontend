# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct-template coverage for dense FROST convolution forward with runtime beta.

The kernel writes epilogue(alpha * acc + beta * source), where a dedicated
epilogue-load warp streams the source into shared memory through TMA. Leaving
beta None compiles out the epilogue-load warp and source SMEM stages. These
tests compile the template directly to cover explicit tile configurations and
compile-factory contracts independently of graph planning.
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
from cudnn.conv.frost.templates.epilogue import get_unary_epilogue_op
from cudnn.conv.frost.tile_config import ConvTileConfig, by_name
from cudnn.frost.device import build_target, device_context

from utils import _active_sm, make_input, requires_dense_cutedsl, requires_frost_conv_sm

pytestmark = [pytest.mark.L0, requires_frost_conv_sm, requires_dense_cutedsl]

_DTYPES = {
    "bf16": (torch.bfloat16, cutlass.BFloat16),
    "fp16": (torch.float16, cutlass.Float16),
    "fp32": (torch.float32, cutlass.Float32),
    "fp8": (torch.float8_e4m3fn, cutlass.Float8E4M3FN),
}
# All epilogue datapaths: 128-row one/two CTA, 64-row two-CTA banded (cfgC),
# and 64-row single-CTA half-row-split (cfgB).
_TILES = {
    "m128-1cta": ConvTileConfig(128, 128, 128, 1),
    "m128-2cta": ConvTileConfig(128, 128, 128, 2),
    "m64-2cta-banded": ConvTileConfig(64, 128, 128, 2),
    "m64-1cta-half-row": ConvTileConfig(64, 128, 128, 1),
}
# 3x3x3 with padding at every filter position. 210 output pixels leave partial
# M tiles, and K leaves a partial vector in the second 64-channel band.
_BATCH, _SPATIAL, _FILTER, _PAD = 2, (3, 5, 7), (3, 3, 3), (1, 1, 1)
_OUTPUT_SPATIAL = tuple(size + 2 * pad - extent + 1 for size, extent, pad in zip(_SPATIAL, _FILTER, _PAD))
_ALPHA = 2.0


def _channels_for(dtype_name: str) -> tuple[int, int]:
    """Return (C, K) divisible by the dtype's mainloop tile and 16-byte TMA row."""
    if dtype_name == "fp8":
        return 128, 80
    return 64, 72


def _fake(dtype, n, k):
    shape = (n, cute.sym_int(), cute.sym_int(), cute.sym_int(), k)
    return make_fake_compact_tensor(dtype, shape, stride_order=(4, 3, 2, 1, 0), assumed_align=16)


def _compile(
    dtype,
    tile: ConvTileConfig,
    epilogue: str,
    *,
    alpha=cutlass.Float32(1.0),
    beta=cutlass.Float32(0.0),
    separate_source: bool = False,
):
    """Compile the template with optional runtime alpha, beta, and source tensor."""
    device, gpu_arch = build_target()
    with device_context(device):
        kernel = conv._FpropKernel(cutlass.Float32, tile)
        fake_n, fake_k = cute.sym_int(), cute.sym_int(divisibility=128 // dtype.width)
        fake_c = cute.sym_int(divisibility=tile.cta_tile_k(dtype.width))
        image = make_fake_compact_tensor(
            dtype, (fake_n, cute.sym_int(), cute.sym_int(), cute.sym_int(), fake_c), stride_order=(4, 3, 2, 1, 0), assumed_align=16
        )
        weight = make_fake_compact_tensor(
            dtype, (fake_k, cute.sym_int(), cute.sym_int(), cute.sym_int(), fake_c), stride_order=(4, 3, 2, 1, 0), assumed_align=16
        )
        geometry = (cutlass.Int32(0),) * 3
        clusters = utils.HardwareInfo().get_max_active_clusters(tile.cluster_shape_mn[0] * tile.cluster_shape_mn[1])
        extra = (alpha, beta)
        if separate_source:
            extra += (_fake(dtype, fake_n, fake_k),)
        launch = cute.compile(
            kernel,
            image,
            weight,
            _fake(dtype, fake_n, fake_k),
            clusters,
            make_fake_stream(),
            geometry,
            geometry,
            geometry,
            geometry,
            get_unary_epilogue_op(epilogue, ()),
            None,
            *extra,
            options=f"--enable-tvm-ffi --gpu-arch {gpu_arch}",
        )
    return launch, clusters


def _run(compiled, image: torch.Tensor, weight: torch.Tensor, output: torch.Tensor, *scales) -> torch.Tensor:
    """Launch into ``output`` (NCDHW, channels-last memory) and return it."""
    launch, _clusters = compiled
    stream = cuda_driver.CUstream(torch.cuda.current_stream().cuda_stream)
    pad = tuple(cutlass.Int32(v) for v in _PAD)
    ones = (cutlass.Int32(1),) * 3
    to_ndhwc = lambda t: t.permute(0, 2, 3, 4, 1)  # noqa: E731
    launch(
        to_ndhwc(image),
        to_ndhwc(weight),
        to_ndhwc(output),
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


def _inputs(torch_dtype: torch.dtype, channels: int, k: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    image = make_input((_BATCH, channels, *_SPATIAL), torch_dtype, seed=2468)
    weight = make_input((k, channels, *_FILTER), torch_dtype, seed=1357)
    source = make_input((_BATCH, k, *_OUTPUT_SPATIAL), torch_dtype, seed=8642)
    return image, weight, source


def _nan_output(torch_dtype: torch.dtype, k: int) -> torch.Tensor:
    shape = (_BATCH, k, *_OUTPUT_SPATIAL)
    return torch.full(shape, float("nan"), dtype=torch_dtype, device="cuda").contiguous(memory_format=torch.channels_last_3d)


def _reference(image: torch.Tensor, weight: torch.Tensor, source: torch.Tensor, beta: float, epilogue: str, *, alpha: float = _ALPHA) -> torch.Tensor:
    accumulator = torch.nn.functional.conv3d(image.double(), weight.double(), padding=_PAD)
    blended = alpha * accumulator + beta * source.double()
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
    channels, k = _channels_for(dtype_name)
    compiled = _compile(dtype, _TILES[tile_name], "relu")
    image, weight, source = _inputs(torch_dtype, channels, k)
    for beta in (1.0, -0.5):
        output = _run(compiled, image, weight, source.clone(), cutlass.Float32(_ALPHA), cutlass.Float32(beta))
        _assert_matches(output, _reference(image, weight, source, beta, "relu"))


@pytest.mark.parametrize("tile_name", ["m128-1cta", "m64-2cta-banded"])
def test_frost_conv_beta_reads_separate_source(tile_name: str) -> None:
    """A separate source tensor leaves the output's previous contents unread."""
    torch_dtype, dtype = _DTYPES["bf16"]
    channels, k = _channels_for("bf16")
    compiled = _compile(dtype, _TILES[tile_name], "identity", separate_source=True)
    image, weight, source = _inputs(torch_dtype, channels, k)
    output = _run(compiled, image, weight, _nan_output(torch_dtype, k), cutlass.Float32(_ALPHA), cutlass.Float32(-0.5), source)
    _assert_matches(output, _reference(image, weight, source, -0.5, "identity"))


def test_frost_conv_beta_without_alpha() -> None:
    """Optional beta works independently when alpha is compiled out (None)."""
    torch_dtype, dtype = _DTYPES["bf16"]
    channels, k = _channels_for("bf16")
    compiled = _compile(dtype, _TILES["m128-1cta"], "relu", alpha=None, beta=cutlass.Float32(0.0))
    image, weight, source = _inputs(torch_dtype, channels, k)
    output = _run(compiled, image, weight, source.clone(), None, cutlass.Float32(-0.5))
    _assert_matches(output, _reference(image, weight, source, -0.5, "relu", alpha=1.0))


@pytest.mark.parametrize("tile_name", ["m128-1cta", "m64-2cta-banded", "m64-1cta-half-row"])
def test_frost_conv_beta_zero_follows_ieee_pointwise_semantics(tile_name: str) -> None:
    """beta = 0 multiplies the source (0 * NaN = NaN), while beta = None never reads it."""
    torch_dtype, dtype = _DTYPES["bf16"]
    channels, k = _channels_for("bf16")
    tile = _TILES[tile_name]
    generator = torch.Generator(device="cuda").manual_seed(97)
    image = torch.randn((_BATCH, channels, *_SPATIAL), generator=generator, device="cuda").to(torch_dtype)
    weight = torch.randn((k, channels, *_FILTER), generator=generator, device="cuda").to(torch_dtype)
    source = torch.randn((_BATCH, k, *_OUTPUT_SPATIAL), generator=generator, device="cuda").to(torch_dtype)
    image = image.contiguous(memory_format=torch.channels_last_3d)
    weight = weight.contiguous(memory_format=torch.channels_last_3d)
    source = source.contiguous(memory_format=torch.channels_last_3d)
    alpha = cutlass.Float32(_ALPHA)

    compiled_with_beta = _compile(dtype, tile, "identity", alpha=cutlass.Float32(1.0), beta=cutlass.Float32(0.0))
    compiled_no_beta = _compile(dtype, tile, "identity", alpha=cutlass.Float32(1.0), beta=None)

    # On finite source, beta = 0 matches the beta = None kernel bit-for-bit.
    with_beta_finite = _run(compiled_with_beta, image, weight, source.clone(), alpha, cutlass.Float32(0.0))
    without_beta = _run(compiled_no_beta, image, weight, _nan_output(torch_dtype, k), alpha, None)
    assert torch.isfinite(without_beta.float()).all()
    assert torch.equal(with_beta_finite, without_beta)

    # On NaN source, beta = 0 still reads and multiplies (0.0 * NaN = NaN).
    with_beta_nan = _run(compiled_with_beta, image, weight, _nan_output(torch_dtype, k), alpha, cutlass.Float32(0.0))
    assert torch.isnan(with_beta_nan.float()).all()


@pytest.mark.skipif(_active_sm() != 100, reason="BF16 C96 causal convolution is qualified only on SM100")
@pytest.mark.parametrize("depth", [1, 8], ids=["single-frame-scan", "multi-frame-4out"])
def test_frost_conv_beta_c96_schedules(depth: int) -> None:
    """C96 single-frame padded-plane scan and four-output schedules honor runtime beta."""
    ncdhw = (2, 96, depth, 16, 16)
    lower_pad = (2, 1, 1)
    upper_pad = (0, 1, 1)
    tile = by_name("CONFIG_sm100_128x96x64_128x96x32_cluster2x1_2ctamma")
    m_tiles_per_work = 4 if depth > 1 else 1

    device, gpu_arch = build_target()
    with device_context(device):
        kernel = conv._FpropKernel(cutlass.Float32, tile, m_tiles_per_work=m_tiles_per_work)
        fake_n = cute.sym_int()
        fake_a = make_fake_compact_tensor(
            cutlass.BFloat16, (fake_n, cute.sym_int(), cute.sym_int(), cute.sym_int(), 96), stride_order=(4, 3, 2, 1, 0), assumed_align=16
        )
        fake_b = make_fake_compact_tensor(
            cutlass.BFloat16, (96, cute.sym_int(), cute.sym_int(), cute.sym_int(), 96), stride_order=(4, 3, 2, 1, 0), assumed_align=16
        )
        fake_c = make_fake_compact_tensor(
            cutlass.BFloat16, (fake_n, cute.sym_int(), cute.sym_int(), cute.sym_int(), 96), stride_order=(4, 3, 2, 1, 0), assumed_align=16
        )
        geom = (cutlass.Int32(0),) * 3
        max_clusters = utils.HardwareInfo().get_max_active_clusters(2)
        fake_flags = make_fake_compact_tensor(cutlass.Int32, (96,), assumed_align=16) if depth == 1 else None
        launch = cute.compile(
            kernel,
            fake_a,
            fake_b,
            fake_c,
            max_clusters,
            make_fake_stream(),
            geom,
            geom,
            geom,
            geom,
            get_unary_epilogue_op("identity", ()),
            fake_flags,
            cutlass.Float32(1.0),
            cutlass.Float32(0.0),
            options=f"--enable-tvm-ffi --gpu-arch {gpu_arch}",
        )

    image = make_input(ncdhw, torch.bfloat16, seed=404 + depth)
    weight = make_input((96, 96, 3, 3, 3), torch.bfloat16, seed=505 + depth)
    source = make_input(ncdhw, torch.bfloat16, seed=606 + depth)
    output = source.clone()

    stream = cuda_driver.CUstream(torch.cuda.current_stream().cuda_stream)
    to_ndhwc = lambda t: t.permute(0, 2, 3, 4, 1)  # noqa: E731
    upad = tuple(cutlass.Int32(v) for v in upper_pad)
    lpad = tuple(cutlass.Int32(v) for v in lower_pad)
    ones = (cutlass.Int32(1),) * 3
    flags = torch.zeros((96,), dtype=torch.int32, device="cuda") if depth == 1 else None

    launch(to_ndhwc(image), to_ndhwc(weight), to_ndhwc(output), stream, upad, lpad, ones, ones, flags, cutlass.Float32(_ALPHA), cutlass.Float32(-0.5))
    torch.cuda.synchronize()

    padded = torch.nn.functional.pad(image.double(), (1, 1, 1, 1, 2, 0))
    expected = _ALPHA * torch.nn.functional.conv3d(padded, weight.double()) - 0.5 * source.double()
    _assert_matches(output, expected)


@pytest.mark.host_only(100)
def test_frost_conv_c_input_requires_beta() -> None:
    """Supplying c_input when beta is None is rejected at compile time."""
    with pytest.raises(ValueError, match="beta"):
        _compile(cutlass.BFloat16, _TILES["m128-1cta"], "identity", beta=None, separate_source=True)


def test_frost_conv_compile_factory_alpha_beta() -> None:
    """compile() exposes has_alpha/has_beta for both in-place and separate c_input."""
    torch_dtype, dtype = _DTYPES["bf16"]
    channels, k = _channels_for("bf16")
    image, weight, source = _inputs(torch_dtype, channels, k)
    compiled = conv.compile(
        ncdhw=(_BATCH, channels, *_SPATIAL),
        ktrs=(k, *_FILTER),
        upper_padding_dhw=_PAD,
        lower_padding_dhw=_PAD,
        epilogue="relu",
        ab_dtype=dtype,
        c_dtype=dtype,
        tile_config=_TILES["m128-1cta"],
        has_alpha=True,
        has_beta=True,
    )
    # Out-of-place: explicit separate c_input.
    output_oop = _run((compiled, 0), image, weight, _nan_output(torch_dtype, k), cutlass.Float32(_ALPHA), cutlass.Float32(-0.5), source)
    _assert_matches(output_oop, _reference(image, weight, source, -0.5, "relu"))
    # In-place: bind output as c_input using the same compiled artifact.
    in_place = source.clone()
    output_ip = _run((compiled, 0), image, weight, in_place, cutlass.Float32(_ALPHA), cutlass.Float32(-0.5), in_place)
    _assert_matches(output_ip, _reference(image, weight, source, -0.5, "relu"))

    if _active_sm() == 100:
        ncdhw = (2, 96, 1, 16, 16)
        lower_pad = (2, 1, 1)
        upper_pad = (0, 1, 1)
        compiled_c96 = conv.compile(
            ncdhw=ncdhw,
            ktrs=(96, 3, 3, 3),
            upper_padding_dhw=upper_pad,
            lower_padding_dhw=lower_pad,
            ab_dtype=cutlass.BFloat16,
            c_dtype=cutlass.BFloat16,
            has_alpha=True,
            has_beta=True,
        )
        assert isinstance(compiled_c96, conv._PaddedFrameConv)
        img_c96 = make_input(ncdhw, torch.bfloat16, seed=701)
        w_c96 = make_input((96, 96, 3, 3, 3), torch.bfloat16, seed=702)
        src_c96 = make_input(ncdhw, torch.bfloat16, seed=703)
        out_c96 = torch.full(ncdhw, float("nan"), dtype=torch.bfloat16, device="cuda").contiguous(memory_format=torch.channels_last_3d)
        flags = torch.zeros((96,), dtype=torch.int32, device="cuda")
        stream = cuda_driver.CUstream(torch.cuda.current_stream().cuda_stream)
        to_ndhwc = lambda t: t.permute(0, 2, 3, 4, 1)  # noqa: E731
        compiled_c96(
            to_ndhwc(img_c96),
            to_ndhwc(w_c96),
            to_ndhwc(out_c96),
            stream,
            tuple(cutlass.Int32(v) for v in upper_pad),
            tuple(cutlass.Int32(v) for v in lower_pad),
            (cutlass.Int32(1),) * 3,
            (cutlass.Int32(1),) * 3,
            flags,
            cutlass.Float32(_ALPHA),
            cutlass.Float32(-0.5),
            to_ndhwc(src_c96),
        )
        torch.cuda.synchronize()
        padded = torch.nn.functional.pad(img_c96.double(), (1, 1, 1, 1, 2, 0))
        expected = _ALPHA * torch.nn.functional.conv3d(padded, w_c96.double()) - 0.5 * src_c96.double()
        _assert_matches(out_c96, expected)
