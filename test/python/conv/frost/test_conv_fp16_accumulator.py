# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dense FROST convolution forward with an FP16 accumulator.

The tensor cores sum FP16 products into FP16 partial sums; the epilogue widens
them to FP32 before the activation. The graph engine computes in FP32 only, so
these tests compile the template directly, the way an ahead-of-time build does.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import cudnn
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import pytest
import torch
from cuda.bindings import driver as cuda_driver
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream

from cudnn.conv.frost.templates import sm100_conv_fprop as conv
from cudnn.conv.frost.templates.epilogue import get_unary_epilogue_op
from cudnn.conv.frost.tile_config import ConvTileConfig
from cudnn.frost.device import build_target, device_context

from utils import requires_dense_cutedsl, requires_frost_conv_sm
from warm_stress import assert_release_dependence

pytestmark = [pytest.mark.L0, requires_frost_conv_sm, requires_dense_cutedsl]

# All four epilogue datapaths store through the 32-column swizzled epilogue:
# 128-row 1-CTA / 2-CTA (32x32b), 64-row 2-CTA split into two 64-channel bands
# (32x32b), and 64-row 1-CTA half-row split (16x32bx2).
_TILES = {
    "m128-1cta": ConvTileConfig(128, 128, 128, 1),
    "m128-2cta": ConvTileConfig(128, 128, 128, 2),
    "m64-2cta-banded": ConvTileConfig(64, 128, 128, 2),
    "m64-1cta": ConvTileConfig(64, 128, 128, 1),
}
# 3x3x3 with padding at every filter position. 210 output pixels leave partial
# M tiles, and K = 72 leaves one 8-channel vector in the second 64-channel band.
_BATCH, _CHANNELS, _SPATIAL, _FILTER, _PAD, _K = 2, 64, (3, 5, 7), (3, 3, 3), (1, 1, 1), 72
_OUTPUT_SPATIAL = tuple(size + 2 * pad - extent + 1 for size, extent, pad in zip(_SPATIAL, _FILTER, _PAD))


def _fake(n, k):
    shape = (n, cute.sym_int(), cute.sym_int(), cute.sym_int(), k)
    return make_fake_compact_tensor(cutlass.Float16, shape, stride_order=(4, 3, 2, 1, 0), assumed_align=16)


def _compile(accumulator, tile: ConvTileConfig, epilogue: str):
    """Compile an FP16 convolution kernel with the requested accumulator dtype."""
    device, gpu_arch = build_target()
    with device_context(device):
        kernel = conv._FpropKernel(accumulator, tile)
        fake_n, fake_k = cute.sym_int(), cute.sym_int(divisibility=8)
        fake_c = cute.sym_int(divisibility=8)
        geometry = (cutlass.Int32(0),) * 3
        clusters = utils.HardwareInfo().get_max_active_clusters(tile.cluster_shape_mn[0] * tile.cluster_shape_mn[1])
        launch = cute.compile(
            kernel,
            _fake(fake_n, fake_c),
            _fake(fake_k, fake_c),
            _fake(fake_n, fake_k),
            clusters,
            make_fake_stream(),
            geometry,
            geometry,
            geometry,
            geometry,
            get_unary_epilogue_op(epilogue, ()),
            options=f"--enable-tvm-ffi --gpu-arch {gpu_arch}",
        )
    return launch


def _run(compiled, image: torch.Tensor, weight: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
    """Launch into ``output`` (NCDHW, channels-last memory) and return it."""
    stream = cuda_driver.CUstream(torch.cuda.current_stream().cuda_stream)
    pad = tuple(cutlass.Int32(v) for v in _PAD)
    ones = (cutlass.Int32(1),) * 3
    to_ndhwc = lambda t: t.permute(0, 2, 3, 4, 1)  # noqa: E731
    compiled(
        to_ndhwc(image),
        to_ndhwc(weight),
        to_ndhwc(output),
        stream,
        pad,
        pad,
        ones,
        ones,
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


def _dump_fp16_acc_ptx(dump_dir: Path, tile: ConvTileConfig) -> str:
    """Compile an FP16-accumulator template in a fresh subprocess and return its PTX."""
    source = (
        "import cudnn, cutlass, cutlass.cute as cute\n"
        f"assert cudnn.__file__ == {cudnn.__file__!r}\n"
        "from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream\n"
        "from cudnn.conv.frost.templates import sm100_conv_fprop as conv\n"
        "from cudnn.conv.frost.templates.epilogue import get_unary_epilogue_op\n"
        "from cudnn.conv.frost.tile_config import ConvTileConfig\n"
        f"tile = ConvTileConfig({tile.cta_tile_m}, {tile.cta_tile_n}, {tile.cta_tile_k_bytes}, {tile.cta_group})\n"
        "fake = lambda n, k: make_fake_compact_tensor(cutlass.Float16, (n, cute.sym_int(), cute.sym_int(), cute.sym_int(), k), stride_order=(4, 3, 2, 1, 0), assumed_align=16)\n"
        "fake_n, fake_k, fake_c = cute.sym_int(), cute.sym_int(divisibility=8), cute.sym_int(divisibility=8)\n"
        "geom = (cutlass.Int32(0),) * 3\n"
        "cute.compile(\n"
        "    conv._FpropKernel(cutlass.Float16, tile),\n"
        "    fake(fake_n, fake_c), fake(fake_k, fake_c), fake(fake_n, fake_k),\n"
        "    128, make_fake_stream(), geom, geom, geom, geom,\n"
        "    get_unary_epilogue_op('relu', ()),\n"
        "    options='--enable-tvm-ffi --gpu-arch sm_100a',\n"
        ")\n"
    )
    env = dict(
        os.environ,
        CUTE_DSL_ARCH="sm_100a",
        CUTE_DSL_KEEP="ptx",
        CUTE_DSL_DUMP_DIR=str(dump_dir),
        CUTE_DSL_CACHE_DIR=str(dump_dir / "cache"),
    )
    result = subprocess.run([sys.executable, "-c", source], env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    renders = list(dump_dir.glob("*.ptx"))
    assert len(renders) == 1
    return renders[0].read_text()


@pytest.mark.parametrize("tile_name", sorted(_TILES))
def test_frost_conv_fp16_accumulator_exact_sums(tile_name: str) -> None:
    """relu(acc) is exact when every FP16 partial sum is.

    Each product is 0 or +-0.25 and there are 1728 per output, so every partial
    sum is a multiple of 0.25 below 512 in magnitude, which FP16 holds exactly in
    any summation order. An accumulator read as the wrong type gives zeros.
    """
    compiled = _compile(cutlass.Float16, _TILES[tile_name], "relu")
    image = _half_steps((_BATCH, _CHANNELS, *_SPATIAL), seed=2468)
    weight = _half_steps((_K, _CHANNELS, *_FILTER), seed=1357)
    accumulator = _convolution(image, weight)
    assert accumulator.abs().max() > 2.0
    output = _run(compiled, image, weight, _nan_output())
    expected = accumulator.clamp_min(0.0)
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
    expected = _convolution(image, weight)

    def relative_error(output: torch.Tensor) -> float:
        return float((output.double() - expected).norm() / expected.norm())

    acc16 = _run(_compile(cutlass.Float16, tile, "identity"), image, weight, _nan_output())
    acc32 = _run(_compile(cutlass.Float32, tile, "identity"), image, weight, _nan_output())

    assert torch.isfinite(acc16.float()).all()
    assert relative_error(acc16) < 4e-3
    assert relative_error(acc32) < relative_error(acc16) / 2
    assert (acc16 != acc32).double().mean() > 0.5


@pytest.mark.host_only(100)
@pytest.mark.parametrize(
    ("tile_name", "expected_ld", "expected_words"),
    [
        ("m128-1cta", "tcgen05.ld.sync.aligned.32x32b.x16.pack::16b.b32", 16),
        ("m128-2cta", "tcgen05.ld.sync.aligned.32x32b.x16.pack::16b.b32", 16),
        ("m64-2cta-banded", "tcgen05.ld.sync.aligned.32x32b.x16.pack::16b.b32", 16),
        ("m64-1cta", "tcgen05.ld.sync.aligned.16x32bx2.x8.pack::16b.b32", 8),
    ],
)
def test_frost_conv_fp16_accumulator_ptx_rendering(tmp_path: Path, tile_name: str, expected_ld: str, expected_words: int) -> None:
    """Every epilogue datapath reads FP16 accumulators with .pack::16b and preserves Rule 11 ordering."""
    ptx = _dump_fp16_acc_ptx(tmp_path, _TILES[tile_name])
    assert expected_ld in ptx
    lines = ptx.splitlines()
    dependent = [s for s in assert_release_dependence(ptx, sites=1, words=expected_words) if s.dependent]
    assert len(dependent) == 1
    site = dependent[0]
    ld_lines = [i for i in range(1, site.line) if expected_ld in lines[i - 1]]
    assert ld_lines
    ld_line = ld_lines[-1]
    wait_lines = [i for i in range(ld_line + 1, site.line) if "tcgen05.wait::ld.sync.aligned;" in lines[i - 1]]
    assert wait_lines
    assert any("tcgen05.fence::before_thread_sync;" in lines[i - 1] for i in range(wait_lines[0] + 1, site.line))
